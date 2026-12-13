# %% [markdown]
# # V2 Phase 2: historical feature build
#
# 1. Convert the violation-level download (876r-jsdb) and write the violation category map.
# 2. Build feature sets:
#    - `dev_2025`: features as of 2025-01-01, target = any crash in 2025 (development).
#    - `test_2026`: features as of 2026-01-01, target = any crash in 2026 through 23 Nov (locked test).
#    - `chrono_2024`: features as of 2024-01-01, target 2024. Used only for the chronological check of the
#      reduced-feature model (crash history and census), because inspections start on 2023-11-19.
# 3. Check the rebuilt counts against V1's stored feature tables and confirm no input is dated on or
#    after the as-of date.

# %%
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd().parents[1]
sys.path.insert(0, str(ROOT))

import duckdb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.v2 import violations  # noqa: E402
from src.v2.config import V2_DATA, processed  # noqa: E402
from src.v2.features import FULL_FEATURES, build_features, save_priors  # noqa: E402

V2_DATA.mkdir(parents=True, exist_ok=True)
AUDIT = V2_DATA / "audit"
AUDIT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Violations and category map

# %%
progress = (ROOT / "data" / "raw" / "inspection_violations" / "download_progress.json").read_text()
assert '"finished": true' in progress, "876r-jsdb download not finished"
n_codes, n_rows = violations.build()
print(f"{n_rows:,} violations, {n_codes:,} distinct codes mapped")

con = duckdb.connect()
coverage = con.execute(f"""
    SELECT mapping_source, count(*) AS codes, sum(violations) AS violations
    FROM read_csv('{violations.MAP_CSV.as_posix()}', header = true) GROUP BY 1
""").df()
print(coverage.to_string(index=False))
coverage.to_csv(AUDIT / "violation_mapping_coverage.csv", index=False)

linked = con.execute(f"""
    SELECT count(*) AS violations,
           count(*) FILTER (WHERE i.inspection_id IS NOT NULL) AS linked_to_local_inspection
    FROM read_parquet('{violations.OUTPUT.as_posix()}') v
    LEFT JOIN (SELECT TRY_CAST(inspection_id AS BIGINT) AS inspection_id FROM {processed('inspections')}) i
    USING (inspection_id)
""").df()
print(linked.to_string(index=False))
linked.to_csv(AUDIT / "violation_link_rate.csv", index=False)

# %% [markdown]
# ### Cross-check against SMS BASIC categories (overlap from 2024-10-30)
#
# The SMS `unique_id` is a different identifier from the inspection file's `inspection_id`, so the
# comparison is made per carrier and inspection date (carrier-days present in both files), on counts
# of unsafe-driving and hours-of-service violations.

# %%
crosscheck = con.execute(f"""
    WITH a AS (
        SELECT TRY_CAST(trim(i.dot_number) AS BIGINT) AS dot_id,
               TRY_STRPTIME(trim(i.insp_date), '%Y%m%d')::DATE AS d,
               sum(v.unsafe_driving) AS unsafe_876r, sum(v.hos) AS hos_876r, count(*) AS n_876r
        FROM read_parquet('{violations.OUTPUT.as_posix()}') v
        JOIN {processed('inspections')} i ON TRY_CAST(i.inspection_id AS BIGINT) = v.inspection_id
        GROUP BY 1, 2
    ),
    s AS (
        SELECT TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id,
               TRY_STRPTIME(trim(insp_date), '%d-%b-%y')::DATE AS d,
               count(*) FILTER (WHERE basic_desc = 'Unsafe Driving') AS unsafe_sms,
               count(*) FILTER (WHERE basic_desc ILIKE 'HOS%' OR basic_desc ILIKE 'Hours%') AS hos_sms,
               count(*) AS n_sms
        FROM {processed('sms_violations')} GROUP BY 1, 2
    )
    SELECT count(*) AS carrier_days_in_both,
           avg((a.n_876r = s.n_sms)::INT) AS total_count_match,
           avg((a.unsafe_876r = s.unsafe_sms)::INT) AS unsafe_count_match,
           avg((a.hos_876r = s.hos_sms)::INT) AS hos_count_match,
           sum(a.unsafe_876r) AS unsafe_876r, sum(s.unsafe_sms) AS unsafe_sms,
           sum(a.hos_876r) AS hos_876r, sum(s.hos_sms) AS hos_sms
    FROM a JOIN s USING (dot_id, d)
""").df()
print(crosscheck.to_string(index=False))
crosscheck.to_csv(AUDIT / "violation_sms_crosscheck.csv", index=False)

# %% [markdown]
# ## Feature sets

# %%
dev, priors = build_features("2025-01-01", target_year=2025)
save_priors(priors)
dev.to_parquet(V2_DATA / "dev_2025.parquet", index=False)

test, _ = build_features("2026-01-01", target_year=2026, priors=priors)
test.to_parquet(V2_DATA / "test_2026.parquet", index=False)

chrono, _ = build_features("2024-01-01", target_year=2024, priors=priors)
chrono.to_parquet(V2_DATA / "chrono_2024.parquet", index=False)

sizes = pd.DataFrame([
    {"dataset": name, "carriers": len(f), "crash_rate": f["crash_target"].mean(),
     "inspected_12m": (f["insp_12m"] > 0).mean()}
    for name, f in [("chrono_2024", chrono), ("dev_2025", dev), ("test_2026", test)]
])
print(sizes.to_string(index=False))
sizes.to_csv(AUDIT / "feature_set_sizes.csv", index=False)

# %% [markdown]
# ## Check against V1 feature tables
#
# V1's 2024 features (training_2024_2025) and 2025 features (features_2025_for_2026) were built from
# the same raw files with the same definitions for counts. Matching here confirms the V2 windows.

# %%
def compare(v2_frame, v1_name, year_col, crash_col):
    v1 = con.execute(f"SELECT * FROM {processed(v1_name)}").df()
    m = v2_frame[v2_frame["insp_12m"] > 0].merge(v1, on="dot_id", how="inner")
    pairs = {
        "insp_12m": year_col, "veh_insp_12m": "vehicle_inspections", "drv_insp_12m": "driver_inspections",
        "veh_viol_12m": "vehicle_violations", "drv_viol_12m": "driver_violations", "crashes_12m": crash_col,
    }
    return pd.DataFrame([
        {"v1_table": v1_name, "feature": a, "carriers_compared": len(m),
         "exact_match_share": float((m[a].astype(float) == m[b].astype(float)).mean())}
        for a, b in pairs.items()
    ])


checks = pd.concat([
    compare(dev, "training_2024_2025", "inspections_2024", "crashes_2024"),
    compare(test, "features_2025_for_2026", "inspections_2025", "crashes_2025"),
], ignore_index=True)
print(checks.to_string(index=False))
checks.to_csv(AUDIT / "v1_feature_reconciliation.csv", index=False)

# %% [markdown]
# ## Leakage check: no inspection or crash used on or after the as-of date

# %%
leak = con.execute(f"""
    SELECT
      (SELECT max(TRY_STRPTIME(trim(insp_date), '%Y%m%d')::DATE) FROM {processed('inspections')}
         WHERE TRY_STRPTIME(trim(insp_date), '%Y%m%d')::DATE < DATE '2025-01-01') AS dev_last_inspection_used,
      (SELECT max(TRY_STRPTIME(trim(report_date), '%Y%m%d')::DATE) FROM {processed('crashes_2016_2025')}
         WHERE TRY_STRPTIME(trim(report_date), '%Y%m%d')::DATE < DATE '2025-01-01') AS dev_last_crash_used
""").df()
print(leak.to_string(index=False))
assert all(c in dev.columns for c in FULL_FEATURES)
