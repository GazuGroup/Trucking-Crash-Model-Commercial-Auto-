"""As-of-date carrier features for the V2 small-fleet model.

Every predictor uses only records dated strictly before ``as_of``. Inspection and violation
features use a 12-month window, because the inspection extract starts on 2023-11-19 and a
longer window would mean something different in the development year (target 2025) than in
the test year (target 2026). Crash features use 12, 24 and 36 months (crash history from 2016).

Census fields (power units, drivers, mileage, cargo, status) are the latest MCS-150 filing,
not values as of ``as_of``. They are look-ahead for any historical year, so every V2 result
that uses them is exploratory.
"""

import json
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from .config import (DATABASE, DRIVER_LEVELS, MODELS, SMOOTHING_K, V2_DATA, VEHICLE_LEVELS,
                     parquet, processed)

HAULING_PATH = V2_DATA / "hauling_flags.parquet"
VIOLATIONS_PATH = V2_DATA / "inspection_violations.parquet"
PRIORS_PATH = MODELS / "feature_priors.json"

HAULING = (
    "auto_or_boat_hauling", "container_intermodal", "courier_specialized_delivery", "driveaway",
    "drybulk_hopper_farm", "dry_van_box", "dumping_coal", "flatbed", "longhaul", "mobile_home_haul",
    "refrigerated", "service_truck", "tanker_fuel", "taxi", "van", "waste_hauling",
)

FEATURE_GROUPS = {
    "inspection_history": [
        "insp_12m", "veh_insp_12m", "drv_insp_12m", "insp_with_viol_12m", "pct_insp_with_viol",
        "days_since_insp", "insp_per_pu",
    ],
    "out_of_service": [
        "veh_oos_insp_12m", "drv_oos_insp_12m", "veh_oos_rate_s", "drv_oos_rate_s", "any_oos_rate_s",
        "oos_viol_12m", "repeat_oos_insp",
    ],
    "violation_detail": [
        "veh_viol_12m", "drv_viol_12m", "veh_viol_per_insp_s", "drv_viol_per_insp_s", "severity_12m",
        "severity_per_insp", "unsafe_viol_12m", "speeding_viol_12m", "hos_viol_12m", "drug_alc_viol_12m",
        "driver_fitness_viol_12m", "brake_viol_12m", "tire_viol_12m", "hazmat_viol_12m",
        "distinct_viol_codes_12m", "repeat_viol_types_12m", "days_since_viol",
    ],
    "crash_history": [
        "crashes_12m", "crashes_24m", "crashes_36m", "fatal_crashes_36m", "injury_crashes_36m",
        "tow_crashes_36m", "days_since_crash", "repeat_crash_36m",
    ],
    "fleet": ["power_units", "drivers", "driver_ratio", "carrier_age_years"],
    "operations": ["mileage", "mileage_per_pu", "interstate", "hazmat_carrier", *HAULING],
    "safety_trends": ["insp_trend_h2_h1", "oos_trend_h2_h1", "viol_trend_h2_h1", "crash_trend"],
    "data_sufficiency": [
        "no_insp_12m", "limited_history", "missing_mileage", "missing_drivers", "no_veh_insp_12m",
        "no_drv_insp_12m",
    ],
}
FULL_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]
REDUCED_FEATURES = (
    FEATURE_GROUPS["crash_history"] + FEATURE_GROUPS["fleet"] + FEATURE_GROUPS["operations"]
    + ["missing_mileage", "missing_drivers", "crash_trend"]
)
ID_COLUMNS = ["dot_id", "fleet_band", "eligible", "status_code", "has_census", "census_after_as_of"]


def ensure_hauling_flags():
    """Export the existing carrier_hauling_flags view (V1 project logic) to parquet once."""
    if HAULING_PATH.exists():
        return
    HAULING_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect(str(DATABASE), read_only=True)
    cols = ", ".join(HAULING)
    db.execute(f"""
        COPY (SELECT TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id, {cols} FROM carrier_hauling_flags)
        TO '{HAULING_PATH.as_posix()}' (FORMAT PARQUET)
    """)
    db.close()


def _quoted(values):
    return "(" + ", ".join(f"'{v}'" for v in values) + ")"


def _population_sql(as_of, dots_table, all_statuses=False):
    restrict = f"WHERE dot_id IN (SELECT dot_id FROM {dots_table})" if dots_table else ""
    status = "status_code IS NOT NULL" if all_statuses else "status_code = 'A'"
    return f"""
        WITH c AS (
            SELECT TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id,
                   nullif(trim(status_code), '') AS status_code,
                   TRY_CAST(trim(power_units) AS INT) AS power_units,
                   TRY_CAST(trim(total_drivers) AS INT) AS drivers,
                   nullif(TRY_CAST(trim(mcs150_mileage) AS DOUBLE), 0) AS mileage,
                   TRY_STRPTIME(trim(add_date), '%Y%m%d')::DATE AS add_date,
                   TRY_STRPTIME(trim(mcs150_date), '%Y%m%d')::DATE AS mcs150_date,
                   nullif(trim(carrier_operation), '') AS carrier_operation,
                   nullif(trim(hm_ind), '') AS hm_ind
            FROM {processed('census')}
        )
        SELECT c.*,
               TRUE AS has_census,
               coalesce(mcs150_date >= DATE '{as_of}', FALSE) AS census_after_as_of,
               ({status} AND power_units BETWEEN 1 AND 10 AND add_date < DATE '{as_of}') AS eligible,
               CASE WHEN power_units = 1 THEN '1'
                    WHEN power_units BETWEEN 2 AND 3 THEN '2-3'
                    WHEN power_units BETWEEN 4 AND 5 THEN '4-5'
                    WHEN power_units BETWEEN 6 AND 10 THEN '6-10'
                    WHEN power_units >= 11 THEN '11+'
                    ELSE 'unknown' END AS fleet_band
        FROM c
        {restrict}
    """


def build_features(as_of, target_year=None, dots=None, priors=None, con=None, all_statuses=False):
    """Return (features DataFrame, priors dict).

    as_of: 'YYYY-MM-DD'. Predictors use records dated before this date.
    target_year: adds crash_target / crash_count_target for that calendar year when given.
    dots: optional iterable of USDOT numbers. When given, all of them are returned with an
          ``eligible`` flag; otherwise only the eligible small-fleet population is returned.
    priors: band-level smoothing priors. Pass the development-year priors when scoring later
            years so smoothed rates are on the same scale.
    all_statuses: sensitivity option; eligibility accepts any census status instead of active only.

    ``insp_24m`` / ``no_insp_24m`` are routing columns, not model features: the extract starts on
    2023-11-19, so a 24-month window is incomplete for the 2025 development year.
    """
    ensure_hauling_flags()
    con = con or duckdb.connect()
    as_of = str(as_of)
    dots_table = None
    if dots is not None:
        con.register("dots_in", pd.DataFrame({"dot_id": pd.Series(list(dots), dtype="int64")}))
        dots_table = "dots_in"

    con.execute(f"CREATE OR REPLACE TEMP TABLE pop AS {_population_sql(as_of, dots_table, all_statuses)}")
    if dots is None:
        con.execute("DELETE FROM pop WHERE NOT coalesce(eligible, FALSE)")
    else:
        con.execute("""
            INSERT INTO pop (dot_id, has_census, eligible, fleet_band)
            SELECT dot_id, FALSE, FALSE, 'unknown' FROM dots_in WHERE dot_id NOT IN (SELECT dot_id FROM pop)
        """)

    start12 = f"DATE '{as_of}' - INTERVAL 12 MONTH"
    mid = f"DATE '{as_of}' - INTERVAL 6 MONTH"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE insp AS
        SELECT TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id,
               TRY_CAST(inspection_id AS BIGINT) AS inspection_id,
               TRY_STRPTIME(trim(insp_date), '%Y%m%d')::DATE AS d,
               trim(insp_level_id) AS lvl,
               coalesce(TRY_CAST(vehicle_viol_total AS DOUBLE), 0) AS vv,
               coalesce(TRY_CAST(driver_viol_total AS DOUBLE), 0) AS dv,
               coalesce(TRY_CAST(vehicle_oos_total AS DOUBLE), 0) AS vo,
               coalesce(TRY_CAST(driver_oos_total AS DOUBLE), 0) AS do_,
               coalesce(TRY_CAST(viol_total AS DOUBLE), 0) AS vt,
               coalesce(TRY_CAST(oos_total AS DOUBLE), 0) AS ot
        FROM {processed('inspections')}
        WHERE TRY_CAST(trim(dot_number) AS BIGINT) IN (SELECT dot_id FROM pop)
          AND TRY_STRPTIME(trim(insp_date), '%Y%m%d')::DATE >= {start12}
          AND TRY_STRPTIME(trim(insp_date), '%Y%m%d')::DATE < DATE '{as_of}'
    """)

    V, D = _quoted(VEHICLE_LEVELS), _quoted(DRIVER_LEVELS)
    insp_agg = con.execute(f"""
        SELECT dot_id,
               count(*) AS insp_12m,
               count(*) FILTER (WHERE lvl IN {V}) AS veh_insp_12m,
               count(*) FILTER (WHERE lvl IN {D}) AS drv_insp_12m,
               count(*) FILTER (WHERE vt > 0) AS insp_with_viol_12m,
               sum(vv) AS veh_viol_12m,
               sum(dv) AS drv_viol_12m,
               count(*) FILTER (WHERE lvl IN {V} AND vo > 0) AS veh_oos_insp_12m,
               count(*) FILTER (WHERE lvl IN {D} AND do_ > 0) AS drv_oos_insp_12m,
               count(*) FILTER (WHERE ot > 0) AS any_oos_insp_12m,
               date_diff('day', max(d), DATE '{as_of}') AS days_since_insp,
               date_diff('day', max(d) FILTER (WHERE vt > 0), DATE '{as_of}') AS days_since_viol,
               count(*) FILTER (WHERE d >= {mid}) AS insp_h2,
               count(*) FILTER (WHERE d < {mid}) AS insp_h1,
               count(*) FILTER (WHERE d >= {mid} AND ot > 0) AS oos_h2,
               count(*) FILTER (WHERE d < {mid} AND ot > 0) AS oos_h1,
               sum(vt) FILTER (WHERE d >= {mid}) AS viol_h2,
               sum(vt) FILTER (WHERE d < {mid}) AS viol_h1
        FROM insp GROUP BY 1
    """).df()

    insp24 = con.execute(f"""
        SELECT TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id, count(*) AS insp_24m
        FROM {processed('inspections')}
        WHERE TRY_CAST(trim(dot_number) AS BIGINT) IN (SELECT dot_id FROM pop)
          AND TRY_STRPTIME(trim(insp_date), '%Y%m%d')::DATE >= DATE '{as_of}' - INTERVAL 24 MONTH
          AND TRY_STRPTIME(trim(insp_date), '%Y%m%d')::DATE < DATE '{as_of}'
        GROUP BY 1
    """).df()

    viol_agg = con.execute(f"""
        WITH v AS (
            SELECT i.dot_id, i.inspection_id, x.*
            FROM insp i JOIN {parquet(VIOLATIONS_PATH)} x USING (inspection_id)
        ),
        repeats AS (
            SELECT dot_id, count(*) AS n FROM (
                SELECT dot_id, code_key FROM v GROUP BY 1, 2 HAVING count(DISTINCT inspection_id) >= 2
            ) GROUP BY 1
        )
        SELECT v.dot_id,
               sum(v.oos) AS oos_viol_12m,
               sum(coalesce(v.severity_weight, 0)) AS severity_12m,
               sum(v.unsafe_driving) AS unsafe_viol_12m,
               sum(v.speeding) AS speeding_viol_12m,
               sum(v.hos) AS hos_viol_12m,
               sum(v.drug_alcohol) AS drug_alc_viol_12m,
               sum(v.driver_fitness) AS driver_fitness_viol_12m,
               sum(v.brakes) AS brake_viol_12m,
               sum(v.tires) AS tire_viol_12m,
               sum(v.hazmat) AS hazmat_viol_12m,
               count(DISTINCT v.code_key) AS distinct_viol_codes_12m,
               coalesce(any_value(r.n), 0) AS repeat_viol_types_12m
        FROM v LEFT JOIN repeats r USING (dot_id)
        GROUP BY v.dot_id
    """).df()

    crash_agg = con.execute(f"""
        WITH c AS (
            SELECT TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id,
                   TRY_STRPTIME(trim(report_date), '%Y%m%d')::DATE AS d,
                   coalesce(TRY_CAST(fatalities AS DOUBLE), 0) AS fat,
                   coalesce(TRY_CAST(injuries AS DOUBLE), 0) AS inj,
                   upper(trim(tow_away)) = 'Y' AS tow
            FROM {processed('crashes_2016_2025')}
            UNION ALL
            SELECT TRY_CAST(trim(dot_number) AS BIGINT), TRY_STRPTIME(trim(report_date), '%Y%m%d')::DATE,
                   coalesce(TRY_CAST(fatalities AS DOUBLE), 0), coalesce(TRY_CAST(injuries AS DOUBLE), 0),
                   upper(trim(tow_away)) = 'Y'
            FROM {processed('crashes_2026_ytd')}
        )
        SELECT dot_id,
               count(*) FILTER (WHERE d >= DATE '{as_of}' - INTERVAL 12 MONTH) AS crashes_12m,
               count(*) FILTER (WHERE d >= DATE '{as_of}' - INTERVAL 24 MONTH) AS crashes_24m,
               count(*) AS crashes_36m,
               count(*) FILTER (WHERE fat > 0) AS fatal_crashes_36m,
               count(*) FILTER (WHERE inj > 0) AS injury_crashes_36m,
               count(*) FILTER (WHERE tow) AS tow_crashes_36m,
               date_diff('day', max(d), DATE '{as_of}') AS days_since_crash
        FROM c
        WHERE dot_id IN (SELECT dot_id FROM pop)
          AND d >= DATE '{as_of}' - INTERVAL 36 MONTH AND d < DATE '{as_of}'
        GROUP BY 1
    """).df()

    target = None
    if target_year is not None:
        source = processed("crashes_2026_ytd") if int(target_year) == 2026 else processed("crashes_2016_2025")
        target = con.execute(f"""
            SELECT TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id, count(*) AS crash_count_target
            FROM {source}
            WHERE left(trim(report_date), 4) = '{int(target_year)}'
              AND TRY_CAST(trim(dot_number) AS BIGINT) IN (SELECT dot_id FROM pop)
            GROUP BY 1
        """).df()

    pop = con.execute(f"""
        SELECT p.*, {', '.join(f'coalesce(h.{c}, 0) AS {c}' for c in HAULING)}
        FROM pop p LEFT JOIN {parquet(HAULING_PATH)} h USING (dot_id)
    """).df()

    frame = pop.merge(insp_agg, on="dot_id", how="left").merge(viol_agg, on="dot_id", how="left")
    frame = frame.merge(crash_agg, on="dot_id", how="left").merge(insp24, on="dot_id", how="left")
    if target is not None:
        frame = frame.merge(target, on="dot_id", how="left")
        frame["crash_count_target"] = frame["crash_count_target"].fillna(0).astype(int)
        frame["crash_target"] = (frame["crash_count_target"] > 0).astype(int)

    frame, priors = _derive(frame, as_of, priors)
    frame["as_of"] = as_of
    frame["prediction_year"] = int(as_of[:4])
    return frame, priors


def _derive(f, as_of, priors):
    count_cols = [
        "insp_12m", "veh_insp_12m", "drv_insp_12m", "insp_with_viol_12m", "veh_viol_12m", "drv_viol_12m",
        "veh_oos_insp_12m", "drv_oos_insp_12m", "any_oos_insp_12m", "insp_h2", "insp_h1", "oos_h2", "oos_h1",
        "viol_h2", "viol_h1", "oos_viol_12m", "severity_12m", "unsafe_viol_12m", "speeding_viol_12m",
        "hos_viol_12m", "drug_alc_viol_12m", "driver_fitness_viol_12m", "brake_viol_12m", "tire_viol_12m",
        "hazmat_viol_12m", "distinct_viol_codes_12m", "repeat_viol_types_12m", "crashes_12m", "crashes_24m",
        "crashes_36m", "fatal_crashes_36m", "injury_crashes_36m", "tow_crashes_36m", "insp_24m",
    ]
    for c in count_cols:
        f[c] = f[c].fillna(0).astype(float)

    def ratio(a, b):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)

    f["pct_insp_with_viol"] = ratio(f["insp_with_viol_12m"], f["insp_12m"])
    f["veh_oos_rate"] = ratio(f["veh_oos_insp_12m"], f["veh_insp_12m"])
    f["drv_oos_rate"] = ratio(f["drv_oos_insp_12m"], f["drv_insp_12m"])
    f["any_oos_rate"] = ratio(f["any_oos_insp_12m"], f["insp_12m"])
    f["veh_viol_per_insp"] = ratio(f["veh_viol_12m"], f["veh_insp_12m"])
    f["drv_viol_per_insp"] = ratio(f["drv_viol_12m"], f["drv_insp_12m"])

    smoothed = {
        "veh_oos_rate_s": ("veh_oos_insp_12m", "veh_insp_12m", "veh_oos_rate"),
        "drv_oos_rate_s": ("drv_oos_insp_12m", "drv_insp_12m", "drv_oos_rate"),
        "any_oos_rate_s": ("any_oos_insp_12m", "insp_12m", "any_oos_rate"),
        "veh_viol_per_insp_s": ("veh_viol_12m", "veh_insp_12m", "veh_viol_per_insp"),
        "drv_viol_per_insp_s": ("drv_viol_12m", "drv_insp_12m", "drv_viol_per_insp"),
    }
    if priors is None:
        priors = {}
        for name, (num, den, _) in smoothed.items():
            grouped = f[f[den] > 0].groupby("fleet_band")
            priors[name] = (grouped[num].sum() / grouped[den].sum()).to_dict()
    for name, (num, den, _) in smoothed.items():
        overall = float(np.mean(list(priors[name].values()))) if priors[name] else 0.0
        prior = f["fleet_band"].map(priors[name]).fillna(overall).astype(float)
        f[name] = np.where(f[den] > 0, (f[num] + SMOOTHING_K * prior) / (f[den] + SMOOTHING_K), np.nan)

    f["severity_per_insp"] = ratio(f["severity_12m"], f["insp_12m"])
    f["repeat_oos_insp"] = (f["any_oos_insp_12m"] >= 2).astype(int)
    f["insp_per_pu"] = ratio(f["insp_12m"], f["power_units"].astype(float))
    f["repeat_crash_36m"] = (f["crashes_36m"] >= 2).astype(int)

    f["drivers"] = f["drivers"].astype(float)
    f["power_units"] = f["power_units"].astype(float)
    f["driver_ratio"] = ratio(f["drivers"].fillna(0), f["power_units"].fillna(0))
    f.loc[f["drivers"].isna(), "driver_ratio"] = np.nan
    as_of_date = pd.Timestamp(as_of)
    f["carrier_age_years"] = (as_of_date - pd.to_datetime(f["add_date"])).dt.days / 365.25
    f["mileage"] = f["mileage"].astype(float)
    f["mileage_per_pu"] = ratio(f["mileage"].fillna(0), f["power_units"].fillna(0))
    f.loc[f["mileage"].isna(), "mileage_per_pu"] = np.nan
    f["interstate"] = (f["carrier_operation"] == "A").astype(int)
    f["hazmat_carrier"] = (f["hm_ind"] == "Y").astype(int)

    f["insp_trend_h2_h1"] = f["insp_h2"] - f["insp_h1"]
    h2_rate = ratio(f["oos_h2"], f["insp_h2"])
    h1_rate = ratio(f["oos_h1"], f["insp_h1"])
    f["oos_trend_h2_h1"] = np.where((f["insp_h2"] > 0) & (f["insp_h1"] > 0), h2_rate - h1_rate, np.nan)
    v2_rate = ratio(f["viol_h2"], f["insp_h2"])
    v1_rate = ratio(f["viol_h1"], f["insp_h1"])
    f["viol_trend_h2_h1"] = np.where((f["insp_h2"] > 0) & (f["insp_h1"] > 0), v2_rate - v1_rate, np.nan)
    f["crash_trend"] = f["crashes_12m"] - (f["crashes_24m"] - f["crashes_12m"])

    f["census_after_as_of"] = f["census_after_as_of"].fillna(False).astype(bool)
    f["no_insp_12m"] = (f["insp_12m"] == 0).astype(int)
    f["limited_history"] = f["insp_12m"].between(1, 2).astype(int)
    f["missing_mileage"] = f["mileage"].isna().astype(int)
    f["missing_drivers"] = f["drivers"].isna().astype(int)
    f["no_insp_24m"] = (f["insp_24m"] == 0).astype(int)
    f["no_veh_insp_12m"] = (f["veh_insp_12m"] == 0).astype(int)
    f["no_drv_insp_12m"] = (f["drv_insp_12m"] == 0).astype(int)

    f["insp_band"] = pd.cut(f["insp_12m"], bins=[-0.1, 0, 2, 5, np.inf], labels=["0", "1-2", "3-5", "6+"]).astype(str)
    return f, priors


def save_priors(priors):
    PRIORS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PRIORS_PATH.write_text(json.dumps(priors, indent=2))


def load_priors():
    return json.loads(PRIORS_PATH.read_text())


def as_of_for(target_year):
    return date(int(target_year), 1, 1).isoformat()
