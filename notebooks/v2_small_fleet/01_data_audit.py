# %% [markdown]
# # V2 Phase 1: data audit and small-fleet exploration
#
# Read-only. Does not modify V1 files, predictions, or model artifacts.
# Writes summary tables under data/processed/v2/audit and prints the figures used in the Phase 1 report.
#
# Fleet-size bands use the current MCS-150 power-unit count. That count is the latest filing, not the
# fleet size at the start of 2024, 2025, or 2026. Every result that uses it is exploratory.

# %%
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
OUT = PROCESSED / "v2" / "audit"
OUT.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()


def pq(name):
    return f"read_parquet('{(PROCESSED / f'{name}.parquet').as_posix()}')"


def save(frame, name):
    frame.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n== {name} ==")
    print(frame.to_string(index=False))
    return frame


# %% [markdown]
# ## Dataset inventory

# %%
inventory = con.execute(f"""
    SELECT 'census' AS dataset, count(*) AS rows, count(DISTINCT dot_number) AS distinct_dot,
           count(*) - count(DISTINCT dot_number) AS duplicate_dot_rows,
           min(add_date) AS min_add_date, max(add_date) AS max_add_date,
           min(mcs150_date) AS min_mcs150, max(mcs150_date) AS max_mcs150
    FROM {pq('census')}
    UNION ALL
    SELECT 'inspections', count(*), count(DISTINCT dot_number),
           count(*) - count(DISTINCT inspection_id),
           min(insp_date), max(insp_date), NULL, NULL
    FROM {pq('inspections')}
    UNION ALL
    SELECT 'crashes_2016_2025', count(*), count(DISTINCT dot_number),
           count(*) - count(DISTINCT crash_id),
           min(report_date), max(report_date), NULL, NULL
    FROM {pq('crashes_2016_2025')}
    UNION ALL
    SELECT 'crashes_2026_ytd', count(*), count(DISTINCT dot_number),
           count(*) - count(DISTINCT crash_id),
           min(report_date), max(report_date), NULL, NULL
    FROM {pq('crashes_2026_ytd')}
    UNION ALL
    SELECT 'sms_violations', count(*), count(DISTINCT dot_number),
           count(*) - count(DISTINCT unique_id),
           min(insp_date), max(insp_date), NULL, NULL
    FROM {pq('sms_violations')}
""").df()
# duplicate_dot_rows is the extra row count on the dataset key: dot_number for census,
# inspection_id for inspections, crash_id for crashes. For SMS, unique_id is the
# inspection id and repeats once per violation code. Those repeats are not duplicate rows.
save(inventory, "inventory")

inspection_years = con.execute(f"""
    SELECT left(trim(insp_date), 4) AS year, count(*) AS inspections,
           count(DISTINCT dot_number) AS carriers
    FROM {pq('inspections')} GROUP BY 1 ORDER BY 1
""").df()
save(inspection_years, "inspection_years")

crash_years = con.execute(f"""
    SELECT '2016_2025' AS source, left(trim(report_date), 4) AS year, count(*) AS crashes,
           count(DISTINCT dot_number) AS carriers,
           count(*) FILTER (WHERE TRY_CAST(fatalities AS DOUBLE) > 0) AS fatal_crashes,
           count(*) FILTER (WHERE TRY_CAST(injuries AS DOUBLE) > 0) AS injury_crashes,
           count(*) FILTER (WHERE upper(trim(tow_away)) IN ('Y', 'YES', '1', 'TRUE')) AS tow_yes
    FROM {pq('crashes_2016_2025')} GROUP BY 1, 2
    UNION ALL
    SELECT '2026_ytd', left(trim(report_date), 4), count(*), count(DISTINCT dot_number),
           count(*) FILTER (WHERE TRY_CAST(fatalities AS DOUBLE) > 0),
           count(*) FILTER (WHERE TRY_CAST(injuries AS DOUBLE) > 0),
           count(*) FILTER (WHERE upper(trim(tow_away)) IN ('Y', 'YES', '1', 'TRUE'))
    FROM {pq('crashes_2026_ytd')} GROUP BY 1, 2
    ORDER BY 1, 2
""").df()
save(crash_years, "crash_years")

sms_span = con.execute(f"""
    SELECT min(strptime(trim(insp_date), '%d-%b-%y')) AS min_date,
           max(strptime(trim(insp_date), '%d-%b-%y')) AS max_date,
           count(*) FILTER (WHERE severity_weight IS NULL OR trim(severity_weight) = '') AS severity_blank,
           count(*) FILTER (WHERE basic_desc IS NULL OR trim(basic_desc) = '') AS basic_blank,
           count(DISTINCT basic_desc) AS basic_categories,
           count(DISTINCT viol_code) AS violation_codes
    FROM {pq('sms_violations')}
""").df()
save(sms_span, "sms_span")

sms_basic = con.execute(f"""
    SELECT coalesce(nullif(trim(basic_desc), ''), '(blank)') AS basic_desc, count(*) AS violations
    FROM {pq('sms_violations')} GROUP BY 1 ORDER BY 2 DESC
""").df()
save(sms_basic, "sms_basic")

# %% [markdown]
# ## Census: one current snapshot, not a history
#
# `mcs150_date` is the date of each carrier's latest filing. `add_date` is the original registration date.
# There is one row per USDOT and no snapshot vintage, so power units, drivers, and mileage cannot be
# reconstructed as of 2023, 2024, or 2025.

# %%
census_filing = con.execute(f"""
    SELECT left(trim(mcs150_date), 4) AS mcs150_year, count(*) AS carriers
    FROM {pq('census')} GROUP BY 1 ORDER BY 1
""").df()
save(census_filing, "census_filing_year")

power_parse = con.execute(f"""
    SELECT
        count(*) AS carriers,
        count(*) FILTER (WHERE power_units IS NULL OR trim(power_units) = '') AS power_blank,
        count(*) FILTER (WHERE TRY_CAST(trim(power_units) AS INT) IS NULL
                           AND power_units IS NOT NULL AND trim(power_units) <> '') AS power_unparsed,
        count(*) FILTER (WHERE TRY_CAST(trim(power_units) AS INT) = 0) AS power_zero,
        count(*) FILTER (WHERE TRY_CAST(trim(power_units) AS INT) BETWEEN 1 AND 10) AS power_1_to_10,
        count(*) FILTER (WHERE TRY_CAST(trim(power_units) AS INT) >= 11) AS power_11_plus,
        count(*) FILTER (WHERE mcs150_mileage IS NULL OR trim(mcs150_mileage) = '') AS mileage_blank,
        count(*) FILTER (WHERE total_drivers IS NULL OR trim(total_drivers) = '') AS drivers_blank
    FROM {pq('census')}
""").df()
save(power_parse, "census_power_parse")

status_codes = con.execute(f"""
    SELECT coalesce(nullif(trim(status_code), ''), '(blank)') AS status_code, count(*) AS carriers
    FROM {pq('census')} GROUP BY 1 ORDER BY 2 DESC
""").df()
save(status_codes, "census_status")

# %% [markdown]
# ## Small-fleet population (exploratory: current power units)

# %%
con.execute(f"""
    CREATE OR REPLACE TEMP TABLE small AS
    SELECT TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id,
           any_value(TRY_CAST(trim(power_units) AS INT)) AS power_units,
           any_value(TRY_CAST(trim(total_drivers) AS INT)) AS drivers,
           any_value(TRY_CAST(trim(mcs150_mileage) AS DOUBLE)) AS mileage,
           any_value(nullif(trim(mcs150_mileage_year), '')) AS mileage_year,
           any_value(nullif(trim(add_date), '')) AS add_date,
           any_value(nullif(trim(mcs150_date), '')) AS mcs150_date,
           any_value(nullif(trim(status_code), '')) AS status_code,
           any_value(nullif(trim(hm_ind), '')) AS hm_ind,
           any_value(nullif(trim(carrier_operation), '')) AS carrier_operation,
           CASE
               WHEN any_value(TRY_CAST(trim(power_units) AS INT)) = 1 THEN '1'
               WHEN any_value(TRY_CAST(trim(power_units) AS INT)) BETWEEN 2 AND 3 THEN '2-3'
               WHEN any_value(TRY_CAST(trim(power_units) AS INT)) BETWEEN 4 AND 5 THEN '4-5'
               ELSE '6-10'
           END AS fleet_band
    FROM {pq('census')}
    WHERE TRY_CAST(trim(power_units) AS INT) BETWEEN 1 AND 10
    GROUP BY 1
""")

bands = con.execute("""
    SELECT fleet_band, count(*) AS carriers,
           count(*) FILTER (WHERE status_code = 'A') AS status_active,
           median(power_units) AS median_power_units,
           count(*) FILTER (WHERE mileage IS NULL) AS mileage_missing,
           count(*) FILTER (WHERE drivers IS NULL) AS drivers_missing,
           count(*) FILTER (WHERE add_date IS NULL) AS add_date_missing
    FROM small GROUP BY 1 ORDER BY 1
""").df()
save(bands, "small_fleet_bands")

insp_by_carrier = con.execute(f"""
    CREATE OR REPLACE TEMP TABLE insp_year AS
    SELECT TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id,
           left(trim(insp_date), 4) AS year,
           count(*) AS inspections
    FROM {pq('inspections')}
    WHERE TRY_CAST(trim(dot_number) AS BIGINT) IN (SELECT dot_id FROM small)
    GROUP BY 1, 2
""")

crash_by_carrier = con.execute(f"""
    CREATE OR REPLACE TEMP TABLE crash_year AS
    SELECT dot_id, year, count(*) AS crashes FROM (
        SELECT TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id, left(trim(report_date), 4) AS year
        FROM {pq('crashes_2016_2025')}
        UNION ALL
        SELECT TRY_CAST(trim(dot_number) AS BIGINT), left(trim(report_date), 4)
        FROM {pq('crashes_2026_ytd')}
    )
    WHERE dot_id IN (SELECT dot_id FROM small)
    GROUP BY 1, 2
""")

coverage = con.execute("""
    WITH flags AS (
        SELECT s.dot_id, s.fleet_band,
               coalesce(i24.inspections, 0) AS insp_2024,
               coalesce(i25.inspections, 0) AS insp_2025,
               coalesce(i26.inspections, 0) AS insp_2026,
               (i24.dot_id IS NOT NULL OR i25.dot_id IS NOT NULL OR i26.dot_id IS NOT NULL) AS any_local_inspection
        FROM small s
        LEFT JOIN insp_year i24 ON i24.dot_id = s.dot_id AND i24.year = '2024'
        LEFT JOIN insp_year i25 ON i25.dot_id = s.dot_id AND i25.year = '2025'
        LEFT JOIN insp_year i26 ON i26.dot_id = s.dot_id AND i26.year = '2026'
    )
    SELECT fleet_band, count(*) AS carriers,
           count(*) FILTER (WHERE insp_2024 > 0) AS inspected_2024,
           count(*) FILTER (WHERE insp_2025 > 0) AS inspected_2025,
           count(*) FILTER (WHERE insp_2024 > 0 OR insp_2025 > 0) AS inspected_2024_or_2025,
           count(*) FILTER (WHERE any_local_inspection) AS any_inspection_in_extract,
           count(*) FILTER (WHERE insp_2025 = 0) AS no_2025_inspection
    FROM flags GROUP BY 1 ORDER BY 1
""").df()
save(coverage, "small_fleet_inspection_coverage")

crash_rates = con.execute("""
    WITH y AS (
        SELECT s.dot_id, s.fleet_band, yr.year,
               coalesce(c.crashes, 0) > 0 AS crashed
        FROM small s
        CROSS JOIN (SELECT * FROM (VALUES ('2024'), ('2025'), ('2026')) t(year)) yr
        LEFT JOIN crash_year c ON c.dot_id = s.dot_id AND c.year = yr.year
    )
    SELECT fleet_band, year, count(*) AS carriers,
           count(*) FILTER (WHERE crashed) AS crash_carriers,
           count(*) FILTER (WHERE crashed) * 1.0 / count(*) AS crash_rate
    FROM y GROUP BY 1, 2 ORDER BY 2, 1
""").df()
save(crash_rates, "small_fleet_crash_rates")

insp_bands = con.execute("""
    WITH f AS (
        SELECT s.dot_id, s.fleet_band, coalesce(i.inspections, 0) AS inspections,
               coalesce(c.crashes, 0) > 0 AS crashed_2025
        FROM small s
        LEFT JOIN insp_year i ON i.dot_id = s.dot_id AND i.year = '2025'
        LEFT JOIN crash_year c ON c.dot_id = s.dot_id AND c.year = '2025'
    )
    SELECT fleet_band,
           CASE WHEN inspections = 0 THEN '0'
                WHEN inspections <= 2 THEN '1-2'
                WHEN inspections <= 5 THEN '3-5'
                ELSE '6+' END AS inspection_band,
           count(*) AS carriers,
           count(*) FILTER (WHERE crashed_2025) AS crash_carriers_2025,
           count(*) FILTER (WHERE crashed_2025) * 1.0 / count(*) AS crash_rate_2025
    FROM f GROUP BY 1, 2 ORDER BY 1, 2
""").df()
save(insp_bands, "crash_rate_by_inspection_band")

age_rates = con.execute("""
    WITH f AS (
        SELECT s.dot_id,
               date_diff('year', strptime(s.add_date, '%Y%m%d'), DATE '2025-01-01') AS age_years,
               coalesce(c.crashes, 0) > 0 AS crashed_2025
        FROM small s
        LEFT JOIN crash_year c ON c.dot_id = s.dot_id AND c.year = '2025'
        WHERE s.status_code = 'A'
    )
    SELECT CASE
               WHEN age_years IS NULL OR age_years < 0 THEN 'unknown'
               WHEN age_years < 2 THEN '0-1'
               WHEN age_years < 5 THEN '2-4'
               WHEN age_years < 10 THEN '5-9'
               ELSE '10+' END AS age_band,
           count(*) AS active_carriers,
           count(*) FILTER (WHERE crashed_2025) * 1.0 / count(*) AS crash_rate_2025
    FROM f GROUP BY 1 ORDER BY 1
""").df()
save(age_rates, "crash_rate_by_carrier_age")

# %% [markdown]
# ## V1 on the small-fleet slice of the 2026 scored cohort
#
# Same 2026 YTD labels V1 was validated against. Provisional, because 2026 is not a full year.
# Carriers V1 did not score are reported as coverage, not given a probability.

# %%
v1 = con.execute(f"""
    SELECT s.dot_id, s.fleet_band, s.power_units, s.status_code,
           p.predicted_probability_2026 AS probability,
           f.inspections_2025, f.crashes_2025,
           v.actual_crash_2026_ytd AS crashed
    FROM small s
    LEFT JOIN {pq('crash_predictions_2026')} p ON p.dot_id = s.dot_id
    LEFT JOIN {pq('features_2025_for_2026')} f ON f.dot_id = s.dot_id
    LEFT JOIN {pq('validation_2026_ytd')} v ON v.dot_id = s.dot_id
""").df()
v1.to_parquet(OUT / "v1_small_fleet_slice.parquet", index=False)

scored = v1[v1["probability"].notna() & v1["crashed"].notna()].copy()
print(f"small fleets {len(v1):,}  V1 scored with a 2026 label {len(scored):,}")


def auc(y, p):
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, p))


def metrics_row(label, frame):
    y = frame["crashed"].astype(int)
    p = frame["probability"].astype(float)
    flagged = p >= 0.25
    tp = int(((flagged) & (y == 1)).sum())
    fp = int(((flagged) & (y == 0)).sum())
    positives = int((y == 1).sum())
    return {
        "segment": label,
        "carriers": int(len(frame)),
        "crash_carriers": positives,
        "observed_rate": float(y.mean()),
        "roc_auc": auc(y, p),
        "gini": 2 * auc(y, p) - 1,
        "pr_auc": float(average_precision_score(y, p)) if positives else np.nan,
        "brier": float(brier_score_loss(y, p)),
        "mean_probability": float(p.mean()),
        "flagged_25": int(flagged.sum()),
        "flag_share_25": float(flagged.mean()),
        "recall_25": tp / positives if positives else np.nan,
        "precision_25": tp / (tp + fp) if (tp + fp) else np.nan,
        "auc_inspections_only": auc(y, frame["inspections_2025"].fillna(0)),
        "auc_prior_crashes_only": auc(y, frame["crashes_2025"].fillna(0)),
        "auc_power_units_only": auc(y, frame["power_units"].fillna(0)),
    }


rows = [metrics_row("all V1-scored small fleets", scored)]
for band in ["1", "2-3", "4-5", "6-10"]:
    rows.append(metrics_row(f"fleet {band}", scored[scored["fleet_band"] == band]))

scored["insp_band"] = pd.cut(
    scored["inspections_2025"].fillna(0),
    bins=[-0.1, 0, 2, 5, 10_000],
    labels=["0", "1-2", "3-5", "6+"],
)
for band in ["0", "1-2", "3-5", "6+"]:
    part = scored[scored["insp_band"] == band]
    if len(part):
        rows.append(metrics_row(f"inspections {band}", part))

v1_metrics = pd.DataFrame(rows)
save(v1_metrics, "v1_small_fleet_metrics")

ranked = scored["probability"].rank(method="first")
scored = scored.assign(decile=pd.qcut(ranked, 10, labels=False) + 1)
deciles = (
    scored.groupby("decile", as_index=False)
    .agg(carriers=("crashed", "size"), crash_rate=("crashed", "mean"), mean_probability=("probability", "mean"))
)
base = float(scored["crashed"].mean())
deciles["lift"] = deciles["crash_rate"] / base
save(deciles, "v1_small_fleet_deciles")

summary = {
    "small_fleet_carriers": int(len(v1)),
    "v1_scored": int(scored["dot_id"].nunique()) if len(scored) else 0,
    "v1_coverage": float(len(scored) / len(v1)) if len(v1) else None,
    "note": "Fleet size is the current MCS-150 filing, so this segmentation is exploratory.",
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
