"""Read-only access to the 2026 V1 predictions, their inputs, 2026 YTD crashes and FMCSA census details."""

from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd

from .scoring import CONTRIB_COLUMNS, FEATURE_COLUMNS

STATUS_LABELS = {"A": "Active", "I": "Inactive", "P": "Pending"}
CENSUS_COLUMNS = ["legal_name", "dba_name", "phy_city", "phy_state", "status_code", "power_units", "total_drivers"]


class CarrierData:
    def __init__(self, data_dir, driver_cache):
        data_dir = Path(data_dir)
        self.paths = {
            "predictions": data_dir / "crash_predictions_2026.parquet",
            "features": data_dir / "features_2025_for_2026.parquet",
            "ytd": data_dir / "validation_2026_ytd.parquet",
            "crashes_2026": data_dir / "crashes_2026_ytd.parquet",
            "census": data_dir / "census.parquet",
            "drivers": Path(driver_cache),
        }
        missing = [str(p) for p in self.paths.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing data files: {', '.join(missing)}")
        src = {name: f"read_parquet('{path.as_posix()}')" for name, path in self.paths.items()}

        self.con = duckdb.connect()
        self.con.execute(f"""
            CREATE TABLE scored AS
            SELECT p.dot_id,
                   CAST(p.predicted_probability_2026 AS DOUBLE) AS probability,
                   {', '.join(f'f.{c}' for c in FEATURE_COLUMNS)},
                   coalesce(v.crashes_2026_ytd, 0) AS crashes_2026_ytd,
                   {', '.join(f'd.{c}' for c in CONTRIB_COLUMNS)}, d.c_bias
            FROM {src['predictions']} p
            JOIN {src['features']} f USING (dot_id)
            JOIN {src['drivers']} d USING (dot_id)
            LEFT JOIN {src['ytd']} v USING (dot_id)
        """)
        self.con.execute(f"""
            CREATE VIEW census AS
            SELECT dot_number, {', '.join(CENSUS_COLUMNS)} FROM {src['census']}
        """)
        self.scored_count = self.con.execute("SELECT count(*) FROM scored").fetchone()[0]
        self.predictions_count = self.con.execute(f"SELECT count(*) FROM {src['predictions']}").fetchone()[0]
        if self.scored_count != self.predictions_count:
            raise RuntimeError(
                f"Only {self.scored_count:,} of {self.predictions_count:,} predictions have inputs and "
                "cached contributions; delete instance/cache and restart to rebuild the cache."
            )
        self.crashes_through = self.con.execute(f"SELECT max(crash_date) FROM {src['crashes_2026']}").fetchone()[0]

    @contextmanager
    def cursor(self):
        cur = self.con.cursor()
        try:
            yield cur
        finally:
            cur.close()

    def carrier(self, dot_id):
        """Census details and (if in the scored cohort) the score record for one USDOT number."""
        with self.cursor() as cur:
            census = cur.execute(
                f"SELECT {', '.join(CENSUS_COLUMNS)} FROM census WHERE dot_number = ?", [str(dot_id)]
            ).df()
            score = cur.execute("SELECT * FROM scored WHERE dot_id = ?", [dot_id]).df()
        census_record = census.iloc[0].to_dict() if len(census) else None
        if census_record:
            census_record["status_label"] = STATUS_LABELS.get(census_record["status_code"], census_record["status_code"])
        return {
            "dot_id": dot_id,
            "census": census_record,
            "score": score.iloc[0].to_dict() if len(score) else None,
        }

    def match(self, dot_ids):
        """For a list of unique USDOT numbers: score record (if scored) plus census details (if known)."""
        ids = pd.DataFrame({"dot_id": pd.Series(dot_ids, dtype="int64")})
        with self.cursor() as cur:
            cur.register("ids", ids)
            return cur.execute(f"""
                SELECT ids.dot_id,
                       s.dot_id IS NOT NULL AS is_scored,
                       c.dot_number IS NOT NULL AS in_census,
                       {', '.join(f'c.{col}' for col in CENSUS_COLUMNS)},
                       s.* EXCLUDE (dot_id)
                FROM ids
                LEFT JOIN scored s USING (dot_id)
                LEFT JOIN census c ON c.dot_number = CAST(ids.dot_id AS VARCHAR)
            """).df()
