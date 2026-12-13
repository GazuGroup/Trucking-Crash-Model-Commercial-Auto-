"""Follow-up checks for the Phase 1 audit. Read-only."""
import duckdb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "data" / "processed"
OUT = P / "v2" / "audit"


def pq(name):
    return f"read_parquet('{(P / f'{name}.parquet').as_posix()}')"


con = duckdb.connect()
con.execute(f"""
    CREATE OR REPLACE TEMP TABLE small AS
    SELECT TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id,
           any_value(nullif(trim(status_code), '')) AS status_code,
           CASE
               WHEN any_value(TRY_CAST(trim(power_units) AS INT)) = 1 THEN '1'
               WHEN any_value(TRY_CAST(trim(power_units) AS INT)) BETWEEN 2 AND 3 THEN '2-3'
               WHEN any_value(TRY_CAST(trim(power_units) AS INT)) BETWEEN 4 AND 5 THEN '4-5'
               ELSE '6-10'
           END AS fleet_band,
           any_value(CASE WHEN upper(trim(crgo_genfreight)) = 'X' THEN 1 ELSE 0 END) AS genfreight,
           any_value(CASE WHEN upper(trim(crgo_household)) = 'X' THEN 1 ELSE 0 END) AS household,
           any_value(CASE WHEN upper(trim(crgo_motoveh)) = 'X' THEN 1 ELSE 0 END) AS motoveh,
           any_value(CASE WHEN upper(trim(crgo_coldfood)) = 'X' THEN 1 ELSE 0 END) AS coldfood,
           any_value(CASE WHEN upper(trim(crgo_produce)) = 'X' THEN 1 ELSE 0 END) AS produce,
           any_value(CASE WHEN upper(trim(crgo_meat)) = 'X' THEN 1 ELSE 0 END) AS meat,
           any_value(CASE WHEN upper(trim(crgo_metalsheet)) = 'X' THEN 1 ELSE 0 END) AS metalsheet,
           any_value(CASE WHEN upper(trim(crgo_bldgmat)) = 'X' THEN 1 ELSE 0 END) AS bldgmat,
           any_value(CASE WHEN upper(trim(crgo_drybulk)) = 'X' THEN 1 ELSE 0 END) AS drybulk,
           any_value(CASE WHEN upper(trim(crgo_livestock)) = 'X' THEN 1 ELSE 0 END) AS livestock,
           any_value(CASE WHEN upper(trim(crgo_grainfeed)) = 'X' THEN 1 ELSE 0 END) AS grainfeed,
           any_value(CASE WHEN upper(trim(crgo_passengers)) = 'X' THEN 1 ELSE 0 END) AS passengers,
           any_value(CASE WHEN upper(trim(hm_ind)) = 'Y' THEN 1 ELSE 0 END) AS hazmat
    FROM {pq('census')}
    WHERE TRY_CAST(trim(power_units) AS INT) BETWEEN 1 AND 10
      AND trim(status_code) = 'A'
    GROUP BY 1
""")
print("active small", con.execute("SELECT count(*) FROM small").fetchone()[0])

con.execute(f"""
    CREATE OR REPLACE TEMP TABLE crash_2025 AS
    SELECT TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id, count(*) AS crashes
    FROM {pq('crashes_2016_2025')}
    WHERE left(trim(report_date), 4) = '2025'
    GROUP BY 1
""")
con.execute(f"""
    CREATE OR REPLACE TEMP TABLE insp_2025 AS
    SELECT TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id, count(*) AS inspections
    FROM {pq('inspections')}
    WHERE left(trim(insp_date), 4) = '2025'
      AND TRY_CAST(trim(dot_number) AS BIGINT) IN (SELECT dot_id FROM small)
    GROUP BY 1
""")

active = con.execute("""
    SELECT s.fleet_band, count(*) AS active_carriers,
           count(*) FILTER (WHERE i.dot_id IS NOT NULL) AS inspected_2025,
           count(*) FILTER (WHERE coalesce(c.crashes, 0) > 0) AS crash_carriers_2025,
           count(*) FILTER (WHERE coalesce(c.crashes, 0) > 0) * 1.0 / count(*) AS crash_rate_2025
    FROM small s
    LEFT JOIN insp_2025 i ON i.dot_id = s.dot_id
    LEFT JOIN crash_2025 c ON c.dot_id = s.dot_id
    GROUP BY 1 ORDER BY 1
""").df()
print(active.to_string(index=False))
active.to_csv(OUT / "active_small_fleet.csv", index=False)

haul_cols = ["genfreight", "household", "motoveh", "coldfood", "produce", "meat", "metalsheet",
             "bldgmat", "drybulk", "livestock", "grainfeed", "passengers", "hazmat"]
parts = []
for col in haul_cols:
    part = con.execute(f"""
        SELECT '{col}' AS cargo, count(*) FILTER (WHERE {col} = 1) AS carriers,
               count(*) FILTER (WHERE {col} = 1 AND coalesce(c.crashes, 0) > 0) AS crash_carriers
        FROM small s LEFT JOIN crash_2025 c ON c.dot_id = s.dot_id
    """).df()
    parts.append(part)
haul = __import__("pandas").concat(parts, ignore_index=True)
haul["crash_rate_2025"] = haul["crash_carriers"] / haul["carriers"]
haul = haul.sort_values("carriers", ascending=False)
print(haul.to_string(index=False))
haul.to_csv(OUT / "active_crash_by_cargo.csv", index=False)

sms = con.execute(f"""
    SELECT count(*) AS rows,
           count(DISTINCT unique_id) AS distinct_unique_id,
           count(DISTINCT concat_ws('|', coalesce(unique_id, ''), coalesce(dot_number, ''), coalesce(insp_date, ''), coalesce(viol_code, ''))) AS distinct_event
    FROM {pq('sms_violations')}
""").df()
print(sms.to_string(index=False))

sample_dup = con.execute(f"""
    WITH d AS (
        SELECT unique_id FROM {pq('sms_violations')} GROUP BY 1 HAVING count(*) > 1 LIMIT 1
    )
    SELECT unique_id, dot_number, insp_date, viol_code, severity_weight, basic_desc, count(*) AS copies
    FROM {pq('sms_violations')}
    WHERE unique_id IN (SELECT unique_id FROM d)
    GROUP BY 1, 2, 3, 4, 5, 6
""").df()
print(sample_dup.to_string(index=False))

tow = con.execute(f"""
    SELECT coalesce(nullif(trim(tow_away), ''), '(blank)') AS tow_away, count(*) AS n
    FROM {pq('crashes_2016_2025')} GROUP BY 1 ORDER BY 2 DESC LIMIT 8
""").df()
print(tow.to_string(index=False))

db = duckdb.connect(str(ROOT / "database" / "trucking_risk.duckdb"), read_only=True)
print(db.execute("SELECT table_schema, table_name FROM information_schema.tables ORDER BY 1, 2").fetchall()[:40])
