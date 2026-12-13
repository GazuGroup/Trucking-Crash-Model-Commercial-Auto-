"""Violation-level data for V2: convert the 876r-jsdb download and assign violation categories.

Category rules, in priority order:
1. Join the violation code (letters and digits only, upper case) to the SMS violation file
   (8mt8-2mdr). SMS gives the BASIC category and the severity weight for a code. Both are
   properties of the code in FMCSA's SMS methodology, not of the inspection date, so the
   mapping can be applied to 2024 violations even though the SMS file starts in October 2024.
2. Codes without an SMS match fall back to the federal regulation part and the description.

The resulting code-level table is written to documentation/v2/violation_category_map.csv.
"""

import duckdb

from .config import DOCS, RAW, V2_DATA, processed

RAW_GLOB = (RAW / "inspection_violations" / "part_*.csv").as_posix()
OUTPUT = V2_DATA / "inspection_violations.parquet"
MAP_CSV = DOCS / "violation_category_map.csv"

CATEGORIES = (
    "unsafe_driving", "speeding", "hos", "drug_alcohol", "driver_fitness",
    "vehicle_maint", "brakes", "tires", "hazmat",
)

CODE_KEY = "upper(regexp_replace(coalesce(viol_code, ''), '[^A-Za-z0-9]', '', 'g'))"

CATEGORY_SQL = f"""
    WITH sms AS (
        SELECT {CODE_KEY} AS code_key,
               mode(replace(basic_desc, '/&#8203;', '/')) AS sms_basic,
               mode(TRY_CAST(severity_weight AS DOUBLE)) AS severity_weight
        FROM {processed('sms_violations')}
        GROUP BY 1
    ),
    codes AS (
        SELECT {CODE_KEY} AS code_key,
               any_value(viol_code) AS viol_code,
               any_value(trim(part_no)) AS part_no,
               any_value(trim(part_no_section)) AS part_no_section,
               any_value(viol_desc) AS viol_desc,
               count(*) AS violations
        FROM read_csv('{RAW_GLOB}', all_varchar = true, header = true)
        GROUP BY 1
    ),
    joined AS (
        SELECT c.*, s.sms_basic, s.severity_weight,
               lower(coalesce(c.viol_desc, '')) AS d
        FROM codes c LEFT JOIN sms s USING (code_key)
    )
    SELECT code_key, viol_code, part_no, part_no_section, viol_desc, violations, sms_basic, severity_weight,
           (d LIKE '%speeding%' OR d LIKE '%miles per hour over%' OR code_key LIKE '3922SLLS%')::INT AS speeding,
           (sms_basic = 'Unsafe Driving'
            OR d LIKE '%speeding%' OR d LIKE '%miles per hour over%'
            OR (sms_basic IS NULL AND part_no = '392' AND (
                d LIKE '%lane%' OR d LIKE '%traffic control%' OR d LIKE '%following too close%'
                OR d LIKE '%reckless%' OR d LIKE '%seat belt%' OR d LIKE '%texting%' OR d LIKE '%mobile telephone%'
                OR d LIKE '%improper turn%' OR d LIKE '%improper passing%' OR d LIKE '%careless%')))::INT AS unsafe_driving,
           (sms_basic = 'Hours-of-Service Compliance' OR part_no = '395')::INT AS hos,
           (sms_basic LIKE 'Controlled Substances%' OR part_no = '382'
            OR (part_no = '392' AND regexp_matches(coalesce(part_no_section, ''), '^[45]($|[^0-9])'))
            OR d LIKE '%alcohol%' OR d LIKE '%controlled substance%' OR d LIKE '%marijuana%' OR d LIKE '%drug%')::INT AS drug_alcohol,
           (sms_basic = 'Driver Fitness' OR (sms_basic IS NULL AND part_no IN ('391', '383')))::INT AS driver_fitness,
           (sms_basic = 'Vehicle Maintenance' OR (sms_basic IS NULL AND part_no IN ('393', '396')))::INT AS vehicle_maint,
           ((d LIKE '%brake%' AND d NOT LIKE '%brake lamp%' AND d NOT LIKE '%brake light%')
            OR (part_no = '393' AND regexp_matches(coalesce(part_no_section, ''), '^(4[0-9]|5[0-5])($|[^0-9])')))::INT AS brakes,
           (d LIKE '%tire%' OR (part_no = '393' AND regexp_matches(coalesce(part_no_section, ''), '^75($|[^0-9])')))::INT AS tires,
           (sms_basic LIKE 'Hazardous%' OR part_no IN ('107', '171', '172', '173', '177', '178', '180', '397'))::INT AS hazmat,
           CASE WHEN sms_basic IS NOT NULL THEN 'SMS code match' ELSE 'regulation part / description rule' END AS mapping_source
    FROM joined
"""


def build(con=None):
    """Write the category map and the violation parquet. Returns (map rows, violation rows)."""
    con = con or duckdb.connect()
    V2_DATA.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    con.execute(f"CREATE OR REPLACE TEMP TABLE code_map AS {CATEGORY_SQL}")
    con.execute(f"COPY (SELECT * FROM code_map ORDER BY violations DESC) TO '{MAP_CSV.as_posix()}' (HEADER, DELIMITER ',')")
    flags = ", ".join(f"m.{c}" for c in CATEGORIES)
    con.execute(f"""
        COPY (
            SELECT TRY_CAST(v.inspection_id AS BIGINT) AS inspection_id,
                   TRY_CAST(v.insp_violation_id AS BIGINT) AS insp_violation_id,
                   m.code_key, v.viol_code,
                   (upper(trim(v.out_of_service_indicator)) = 'Y')::INT AS oos,
                   m.severity_weight, m.sms_basic, {flags}
            FROM read_csv('{RAW_GLOB}', all_varchar = true, header = true) v
            JOIN code_map m ON m.code_key = {CODE_KEY.replace('viol_code', 'v.viol_code')}
        ) TO '{OUTPUT.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    n_codes = con.execute("SELECT count(*) FROM code_map").fetchone()[0]
    n_rows = con.execute(f"SELECT count(*) FROM read_parquet('{OUTPUT.as_posix()}')").fetchone()[0]
    return n_codes, n_rows
