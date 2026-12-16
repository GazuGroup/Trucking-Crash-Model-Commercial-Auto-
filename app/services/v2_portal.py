"""V2 small-fleet scoring for the portal: live lookup and parquet-backed batch joins."""

import json
import logging
import re
import sys
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .data import CENSUS_COLUMNS, STATUS_LABELS

log = logging.getLogger(__name__)

_FACTOR_PART = re.compile(
    r"^(.+?)\s*=\s*(.+?)\s*\((raises|lowers)\s+risk\)\s*$", re.IGNORECASE
)
V2_CATEGORY_ORDER = ("Low", "Moderate", "Elevated", "High")

SUMMARY_FEATURES = (
    ("insp_12m", "Inspections in last 12 months"),
    ("crashes_12m", "Crashes in last 12 months"),
    ("crashes_36m", "Crashes in last 36 months"),
    ("veh_viol_12m", "Vehicle violations in last 12 months"),
    ("drv_viol_12m", "Driver violations in last 12 months"),
)


def _ensure_src_importable(root):
    root = str(Path(root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def parse_top_factors(text):
    """Turn V2 top_risk_factors string into rows for the driver bar template."""
    if not text or (isinstance(text, float) and np.isnan(text)):
        return []
    rows = []
    for part in str(text).split(";"):
        part = part.strip()
        if not part:
            continue
        match = _FACTOR_PART.match(part)
        if match:
            label, value_text, direction = match.groups()
            direction = "raises" if direction.lower() == "raises" else "lowers"
            rows.append({
                "label": label.strip(),
                "text": f"{label.strip()} = {value_text.strip()}",
                "contribution": 1.0 if direction == "raises" else -1.0,
                "direction": direction,
                "width": 0,
            })
        else:
            rows.append({
                "label": part[:80],
                "text": part,
                "contribution": 1.0,
                "direction": "raises",
                "width": 0,
            })
    if rows:
        largest = max(abs(r["contribution"]) for r in rows) or 1
        for r in rows:
            r["width"] = round(100 * abs(r["contribution"]) / largest)
    return rows


class V2PortalService:
    def __init__(self, root_dir, data_dir, scores_path, prediction_year, census_provider):
        _ensure_src_importable(root_dir)
        from src.v2.scoring import score_batch, score_carrier
        from src.v2.train import load_pathways

        self._score_carrier = score_carrier
        self._score_batch = score_batch
        self.prediction_year = int(prediction_year)
        self.scores_path = Path(scores_path)
        self.census_provider = census_provider
        if not self.scores_path.exists():
            raise FileNotFoundError(f"V2 scores file not found: {self.scores_path}")
        rules_path = Path(root_dir) / "models" / "v2" / "decision_rules.json"
        rules = json.loads(rules_path.read_text())
        self.review_percentile = 100 * (1 - rules["default_review_share"])

        load_pathways()
        self.scores_date = self._read_scores_meta(data_dir)
        self._ytd_path = Path(census_provider.paths["ytd"])
        log.info("V2 portal ready; scores %s", self.scores_path.name)

    def _read_scores_meta(self, data_dir):
        try:
            frame = pd.read_parquet(self.scores_path, columns=["scoring_date", "last_data_update"])
            if len(frame) and frame["scoring_date"].notna().any():
                return frame["scoring_date"].dropna().iloc[0]
        except (KeyError, OSError):
            pass
        return date.today().isoformat()

    def _ytd_count(self, dot_id):
        con = duckdb.connect()
        try:
            row = con.execute(
                f"SELECT coalesce(crashes_2026_ytd, 0) FROM read_parquet('{self._ytd_path.as_posix()}') "
                "WHERE dot_id = ?",
                [int(dot_id)],
            ).fetchone()
            return int(row[0]) if row else 0
        finally:
            con.close()

    def _safety_summary(self, dot_id):
        from src.v2.features import build_features, load_priors

        as_of = date(self.prediction_year, 1, 1).isoformat()
        con = duckdb.connect()
        try:
            frame, _ = build_features(as_of, dots=[int(dot_id)], priors=load_priors(), con=con)
        finally:
            con.close()
        if frame.empty:
            return []
        row = frame.iloc[0]
        out = []
        for col, label in SUMMARY_FEATURES:
            val = row.get(col)
            if pd.isna(val):
                continue
            if isinstance(val, (float, np.floating)):
                out.append((label, f"{int(round(val)):,}" if val == int(val) else f"{val:.2f}"))
            else:
                out.append((label, f"{int(val):,}"))
        return out

    def carrier_detail(self, dot_id):
        info = self.census_provider.carrier(dot_id)
        if info["census"] is None:
            return None

        score = self._score_carrier(int(dot_id), self.prediction_year)
        census = info["census"]
        scored = score["scoring_status"] == "scored"
        drivers = parse_top_factors(score.get("top_risk_factors")) if scored else []

        detail = {
            "dot_id": dot_id,
            "census": census,
            "scored": scored,
            "scoring_status": score["scoring_status"],
            "scoring_method": score["scoring_method"],
            "data_sufficiency": score["data_sufficiency"],
            "fleet_size": score.get("fleet_size"),
            "fleet_size_band": score.get("fleet_size_band"),
            "crashes_2026_ytd": self._ytd_count(dot_id),
        }
        if scored:
            detail.update(
                probability=float(score["crash_probability"]),
                percentile=float(score["risk_percentile"]),
                category=score["risk_category"],
                alert=bool(score["review_flag"]),
                drivers=drivers,
                record=self._safety_summary(dot_id),
            )
        return detail

    def match_scores(self, dot_ids):
        """Join uploaded DOTs to frozen V2 scores, census, and YTD; score missing DOTs live."""
        ids = pd.DataFrame({"dot_id": pd.Series(dot_ids, dtype="int64")})
        census_src = f"read_parquet('{self.census_provider.paths['census'].as_posix()}')"
        scores_src = f"read_parquet('{self.scores_path.as_posix()}')"
        ytd_src = f"read_parquet('{self._ytd_path.as_posix()}')"

        con = duckdb.connect()
        try:
            con.register("ids", ids)
            matched = con.execute(f"""
                SELECT ids.dot_id,
                       s.usdot_number IS NOT NULL AS in_scores,
                       c.dot_number IS NOT NULL AS in_census,
                       {', '.join(f'c.{col}' for col in CENSUS_COLUMNS)},
                       s.crash_probability AS probability,
                       s.risk_percentile,
                       s.risk_category,
                       s.review_flag,
                       s.scoring_status,
                       s.scoring_method,
                       s.data_sufficiency,
                       s.fleet_size,
                       s.fleet_size_band,
                       s.top_risk_factors
                FROM ids
                LEFT JOIN {scores_src} s ON s.usdot_number = ids.dot_id
                LEFT JOIN {census_src} c ON c.dot_number = CAST(ids.dot_id AS VARCHAR)
            """).df()
            ytd = con.execute(f"SELECT dot_id, coalesce(crashes_2026_ytd, 0) AS crashes_2026_ytd FROM {ytd_src}").df()
        finally:
            con.close()

        matched = matched.merge(ytd, on="dot_id", how="left")
        matched["crashes_2026_ytd"] = matched["crashes_2026_ytd"].fillna(0).astype(int)
        matched["is_scored"] = matched["scoring_status"] == "scored"

        missing = matched.loc[~matched["in_scores"].fillna(False), "dot_id"].astype(int).tolist()
        if missing:
            live = self._score_batch(missing, self.prediction_year)
            for _, row in live.iterrows():
                mask = matched["dot_id"] == int(row["usdot_number"])
                if not mask.any():
                    continue
                for col in ("probability", "risk_percentile", "risk_category", "review_flag", "scoring_status",
                            "scoring_method", "data_sufficiency", "fleet_size", "fleet_size_band", "top_risk_factors"):
                    if col in row.index:
                        matched.loc[mask, col] = row[col]
                matched.loc[mask, "in_scores"] = True
                matched.loc[mask, "is_scored"] = row["scoring_status"] == "scored"

        matched["status_label"] = matched["status_code"].map(
            lambda c: STATUS_LABELS.get(c, c) if pd.notna(c) else None
        )
        matched["top_driver"] = matched["top_risk_factors"].map(
            lambda t: str(t).split(";")[0].strip() if pd.notna(t) and str(t) else ""
        )
        return matched


def try_load_v2(app_config, census_provider):
    try:
        return V2PortalService(
            app_config.get("BASE_DIR", Path(__file__).resolve().parents[2]),
            app_config["V2_DATA_DIR"],
            app_config["V2_SCORES_PATH"],
            app_config["PREDICTION_YEAR"],
            census_provider,
        )
    except Exception as error:
        log.warning("V2 portal service not loaded: %s", error)
        return None