"""V2 feature tests against the local FMCSA extracts (skipped when the data is not present)."""

import duckdb
import numpy as np
import pytest

from src.v2.config import PROCESSED, processed

pytestmark = pytest.mark.skipif(not (PROCESSED / "inspections.parquet").exists(), reason="FMCSA extracts not present")

AS_OF = "2025-06-02"
INSP_DATE = f"TRY_STRPTIME(trim(insp_date), '%Y%m%d')::DATE"
CRASH_DATE = f"TRY_STRPTIME(trim(report_date), '%Y%m%d')::DATE"


@pytest.fixture(scope="module")
def con():
    return duckdb.connect()


@pytest.fixture(scope="module")
def sample(con):
    """Eligible small fleets with an inspection or a crash dated exactly on the as-of date, plus a
    fixed random sample of other eligible carriers."""
    eligible = f"""
        SELECT TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id FROM {processed('census')}
        WHERE trim(status_code) = 'A' AND TRY_CAST(trim(power_units) AS INT) BETWEEN 1 AND 10
          AND TRY_STRPTIME(trim(add_date), '%Y%m%d')::DATE < DATE '{AS_OF}'
    """
    on_day_insp = con.execute(f"""
        SELECT DISTINCT TRY_CAST(trim(dot_number) AS BIGINT) FROM {processed('inspections')}
        WHERE {INSP_DATE} = DATE '{AS_OF}' AND TRY_CAST(trim(dot_number) AS BIGINT) IN ({eligible})
        ORDER BY 1 LIMIT 15
    """).fetchall()
    on_day_crash = con.execute(f"""
        SELECT DISTINCT TRY_CAST(trim(dot_number) AS BIGINT) FROM {processed('crashes_2016_2025')}
        WHERE {CRASH_DATE} = DATE '{AS_OF}' AND TRY_CAST(trim(dot_number) AS BIGINT) IN ({eligible})
        ORDER BY 1 LIMIT 15
    """).fetchall()
    random = con.execute(f"SELECT dot_id FROM ({eligible}) ORDER BY hash(dot_id) LIMIT 30").fetchall()
    dots = sorted({r[0] for r in on_day_insp + on_day_crash + random})
    assert on_day_insp and on_day_crash
    from src.v2.features import build_features
    frame, _ = build_features(AS_OF, target_year=2025, dots=dots)
    return frame.set_index("dot_id"), [r[0] for r in on_day_insp], [r[0] for r in on_day_crash]


def raw_count(con, table, date_expr, dot, start, end="DATE '" + AS_OF + "'"):
    return con.execute(f"""
        SELECT count(*) FROM {processed(table)}
        WHERE TRY_CAST(trim(dot_number) AS BIGINT) = {dot} AND {date_expr} >= {start} AND {date_expr} < {end}
    """).fetchone()[0]


def test_inspection_on_as_of_date_is_excluded(con, sample):
    frame, on_day, _ = sample
    for dot in on_day:
        expected = raw_count(con, "inspections", INSP_DATE, dot, f"DATE '{AS_OF}' - INTERVAL 12 MONTH")
        assert frame.at[dot, "insp_12m"] == expected
        assert np.isnan(frame.at[dot, "days_since_insp"]) or frame.at[dot, "days_since_insp"] >= 1


def test_crash_on_as_of_date_is_excluded(con, sample):
    frame, _, on_day = sample
    for dot in on_day:
        expected = raw_count(con, "crashes_2016_2025", CRASH_DATE, dot, f"DATE '{AS_OF}' - INTERVAL 36 MONTH")
        assert frame.at[dot, "crashes_36m"] == expected
        assert np.isnan(frame.at[dot, "days_since_crash"]) or frame.at[dot, "days_since_crash"] >= 1


def test_counts_match_raw_records(con, sample):
    frame, _, _ = sample
    for dot in frame.index:
        assert frame.at[dot, "insp_12m"] == raw_count(con, "inspections", INSP_DATE, dot,
                                                      f"DATE '{AS_OF}' - INTERVAL 12 MONTH")
        assert frame.at[dot, "crashes_12m"] == raw_count(con, "crashes_2016_2025", CRASH_DATE, dot,
                                                         f"DATE '{AS_OF}' - INTERVAL 12 MONTH")
        viol = con.execute(f"""
            SELECT coalesce(sum(TRY_CAST(vehicle_viol_total AS DOUBLE)), 0) FROM {processed('inspections')}
            WHERE TRY_CAST(trim(dot_number) AS BIGINT) = {dot}
              AND {INSP_DATE} >= DATE '{AS_OF}' - INTERVAL 12 MONTH AND {INSP_DATE} < DATE '{AS_OF}'
        """).fetchone()[0]
        assert frame.at[dot, "veh_viol_12m"] == viol


def test_target_counts_target_year_only(con, sample):
    frame, _, _ = sample
    for dot in frame.index[:20]:
        expected = raw_count(con, "crashes_2016_2025", CRASH_DATE, dot, "DATE '2025-01-01'", "DATE '2026-01-01'")
        assert frame.at[dot, "crash_count_target"] == expected
        assert frame.at[dot, "crash_target"] == int(expected > 0)


def test_smoothed_rates_bounded(sample):
    frame, _, _ = sample
    for col in ("veh_oos_rate_s", "drv_oos_rate_s", "any_oos_rate_s"):
        values = frame[col].dropna()
        assert ((values >= 0) & (values <= 1)).all()
