# %% [markdown]
# # Standardize FMCSA DuckDB datasets for analysis
#
# Converts the columns of `E:\TruckingRisk\database\trucking_risk.duckdb` **in place**, so the database keeps a small,
# easy-to-follow set of 11 views:
#
# | View | Purpose |
# |---|---|
# | `census`, `crashes`, `inspections`, `sms_violations` | The 4 FMCSA datasets, read from `data/processed/*.parquet`, with columns converted in place |
# | `carrier_features` | Carrier attributes for modelling (unchanged) |
# | `carrier_hauling_flags` | 17 hauling categories: 1/0/NULL indicator plus DIRECT/PROXY evidence per category |
# | `carrier_hauling_matches`, `hauling_class_catalog` | Category-level hauling matches and the category catalog |
# | `crash_history_yearly`, `inspection_history_yearly`, `violation_history_yearly` | Yearly history per carrier |
#
# What is converted:
# 1. **Dates**: every date column becomes a real `DATE` (or `TIMESTAMP` where the source carries a time,
#    `YYYYMMDD HHMM`). Missing or invalid dates become `NULL`.
# 2. **Census cargo**: every `crgo_*` classification column becomes `1` (`X`), `0` (blank) or `NULL` (unexpected value).
# 3. **Hauling**: `carrier_hauling_flags` holds a binary indicator and the DIRECT/PROXY evidence level per category.
# 4. **Descriptions**: column comments (hover in the DuckDB UI) plus `carship_desc` next to `carship`.
# 5. **Driver counts**: `total_cdl` / `total_drivers` become integers (values as reported) and
#    `driver_count_inconsistent` flags `total_cdl > total_drivers`.
#
# Nothing is copied and the Parquet/CSV files are never modified, so the original values stay available in
# `data/processed`. Before the first change, all previous view definitions are saved to
# `database/view_definitions_backup.sql`.
#
# The notebook can be re-run safely. Close any other DuckDB session on this database first (or run the DuckDB UI cell
# at the end of this notebook instead), because DuckDB allows only one writer.

# %%
import re
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

try:
    from IPython.display import display
except ImportError:
    display = print

PROJECT_DIR = Path(r"E:\TruckingRisk")
DB_PATH = PROJECT_DIR / "database" / "trucking_risk.duckdb"
BACKUP_PATH = DB_PATH.with_name("view_definitions_backup.sql")
DATA_DIRS = [PROJECT_DIR / "data" / "processed", PROJECT_DIR / "data" / "raw"]
PARQUET = {
    "census": PROJECT_DIR / "data" / "processed" / "census.parquet",
    "crashes": PROJECT_DIR / "data" / "processed" / "crashes_2016_2025.parquet",
    "inspections": PROJECT_DIR / "data" / "processed" / "inspections.parquet",
    "sms_violations": PROJECT_DIR / "data" / "processed" / "sms_violations.parquet",
}

# Parsed dates outside this window are treated as invalid (e.g. inspection registration_date '02240213').
DATE_MIN, DATE_MAX = "1900-01-01", "2100-12-31"

EXPECTED_ROWS = {
    "census": 4_533_061,
    "crashes": 1_869_246,
    "inspections": 8_286_107,
    "sms_violations": 6_664_936,
}
EXPECTED_DRIVER_INCONSISTENT = 7_240
EXPECTED_HAULING_CATEGORIES = 17
EXPECTED_HAULING_MATCHES = 9_366_945

FINAL_VIEWS = {
    "census", "crashes", "inspections", "sms_violations",
    "carrier_features", "carrier_hauling_flags", "carrier_hauling_matches", "hauling_class_catalog",
    "crash_history_yearly", "inspection_history_yearly", "violation_history_yearly",
}
EXTRA_VIEWS = [
    "census_driver_count_review", "census_cargo_unexpected_values", "date_conversion_issues", "field_dictionary",
    "carrier_hauling_evidence", "carrier_hauling_binary", "hauling_evidence_levels", "carship_lookup",
    "census_std", "crashes_std", "inspections_std", "sms_violations_std",
]
OLD_MACROS = ["fmt_mdy", "fmcsa_date_in_range", "fmcsa_raw_ymd_date", "fmcsa_raw_dmy_date"]

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 80)


def snapshot_files():
    return {
        str(p): (p.stat().st_size, p.stat().st_mtime_ns)
        for d in DATA_DIRS
        for p in d.rglob("*")
        if p.is_file()
    }


files_before = snapshot_files()

try:
    con = duckdb.connect(str(DB_PATH))
except duckdb.IOException as exc:
    raise RuntimeError(
        f"Could not open {DB_PATH} for writing. Another process holds the lock, usually a DuckDB CLI "
        "or a standalone `duckdb -ui` session with this file attached. Close it (or DETACH the database in the UI) "
        "and re-run this cell. To browse while working, use the DuckDB UI cell at the end of this notebook."
    ) from exc


def q(sql):
    return con.execute(sql).df()


def scalar(sql):
    return con.execute(sql).fetchone()[0]


def sql_str(text):
    return "'" + str(text).replace("'", "''") + "'"


def quote_ident(name):
    return '"' + name.replace('"', '""') + '"'


def parquet_source(dataset):
    return f"read_parquet({sql_str(PARQUET[dataset].as_posix())})"


def describe(relation):
    return q(f"DESCRIBE {relation}")[["column_name", "column_type"]]


def view_catalog():
    df = q("SELECT view_name, sql FROM duckdb_views() WHERE NOT internal AND schema_name = 'main'")
    return dict(zip(df["view_name"], df["sql"]))


def dependency_order(definitions):
    """Order (name, sql) pairs so every object comes after the other objects its SQL refers to."""
    remaining, ordered = dict(definitions), []
    while remaining:
        ready = [
            name for name, sql in remaining.items()
            if not any(re.search(rf"\b{re.escape(other)}\b", sql) for other in remaining if other != name)
        ] or list(remaining)
        for name in sorted(ready):
            ordered.append((name, remaining.pop(name)))
    return ordered


print(f"Connected to {DB_PATH} with DuckDB {duckdb.__version__}")

# %% [markdown]
# ## 0. Backup and baseline
# - The first run saves every existing view and macro definition to `view_definitions_backup.sql`, in dependency
#   order, so the previous state can be restored with
#   `duckdb E:/TruckingRisk/database/trucking_risk.duckdb -c ".read E:/TruckingRisk/database/view_definitions_backup.sql"`.
#   Later runs keep that first backup.
# - The baseline captures source row counts and the outputs of the hauling and yearly-history views, so the rewritten
#   views can be checked against them.

# %%
views_before = view_catalog()
missing_views = FINAL_VIEWS - views_before.keys()
assert not missing_views, f"Expected views missing from the database: {sorted(missing_views)}"

if BACKUP_PATH.exists():
    print(f"Keeping the existing backup {BACKUP_PATH} (taken before the first run).")
else:
    macros = dependency_order(
        (name, f"CREATE OR REPLACE MACRO {name}({params}) AS {definition};")
        for name, params, definition in con.execute("""
            SELECT function_name, array_to_string(any_value(parameters), ', '), any_value(macro_definition)
            FROM duckdb_functions() WHERE NOT internal AND function_type = 'macro' GROUP BY function_name
        """).fetchall()
    )
    views = dependency_order(
        (name, sql.replace("CREATE VIEW", "CREATE OR REPLACE VIEW", 1).rstrip(";") + ";")
        for name, sql in view_catalog().items()
    )
    lines = [
        f"-- Backup of view and macro definitions in {DB_PATH.name}, taken {datetime.now():%Y-%m-%d %H:%M}.",
        f'-- Restore with: duckdb {DB_PATH.as_posix()} -c ".read {BACKUP_PATH.as_posix()}"',
        "-- Objects are listed in dependency order, so each one comes after the objects it depends on.",
        "",
    ]
    lines += [sql for _, sql in macros]
    lines.append("")
    for _, sql in views:
        lines += [sql, ""]
    BACKUP_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {len(macros)} macros and {len(views)} views to {BACKUP_PATH}")

tables_before = scalar("SELECT count(*) FROM duckdb_tables()")
source_rows = {ds: scalar(f"SELECT count(*) FROM {parquet_source(ds)}") for ds in PARQUET}
display(pd.DataFrame({"parquet_rows": source_rows, "expected": EXPECTED_ROWS}))

matches_before = q("SELECT hauling_category, evidence_level, count(*) AS carriers FROM carrier_hauling_matches GROUP BY ALL")

HISTORY_VIEWS = {
    "crash_history_yearly": "crash_year",
    "inspection_history_yearly": "inspection_year",
    "violation_history_yearly": "violation_year",
}


def history_summary(view, year_col):
    cols = [c for c in describe(view)["column_name"] if c not in ("dot_id", year_col)]
    sums = ", ".join(f"sum(CAST({c} AS DECIMAL(38, 4))) AS {c}" for c in cols)
    return q(f"SELECT count(*) AS row_count, count(DISTINCT {year_col}) AS years, {sums} FROM {view}").iloc[0].to_dict()


history_before = {v: history_summary(v, y) for v, y in HISTORY_VIEWS.items()}
features_rows_before = scalar("SELECT count(*) FROM carrier_features")
print(f"{len(views_before)} views before:", ", ".join(sorted(views_before)))

# %% [markdown]
# ## 1. Remove the extra views and the old helper macros
# The 12 helper views from the earlier version are dropped. Their content now lives in the main views
# (converted columns, `carship_desc`, `driver_count_inconsistent`) and in `carrier_hauling_flags`.

# %%
for view in EXTRA_VIEWS:
    con.execute(f"DROP VIEW IF EXISTS {view}")
print("Dropped (if present):", ", ".join(EXTRA_VIEWS))

# %% [markdown]
# ## 2. Date functions
# - `fmcsa_ymd_date(s)`: `YYYYMMDD` (or `YYYYMMDD HHMM`) → `DATE`.
# - `fmcsa_ymd_timestamp(s)`: `YYYYMMDD HHMM` → `TIMESTAMP` (a bare `YYYYMMDD` becomes midnight).
# - `fmcsa_dmy_date(s)`: `DD-MON-YY` (e.g. `30-OCT-24`) → `DATE`.
#
# All three return `NULL` for missing, malformed, impossible (`20240231`) or out-of-range values instead of raising errors.

# %%
YMD = "CAST(try_strptime(left(trim(s), 8), '%Y%m%d') AS DATE)"
DMY = "CAST(try_strptime(trim(s), '%d-%b-%y') AS DATE)"
IN_RANGE = f"BETWEEN DATE '{DATE_MIN}' AND DATE '{DATE_MAX}'"

con.execute(f"""
CREATE OR REPLACE MACRO fmcsa_ymd_date(s) AS
    CASE WHEN regexp_full_match(trim(s), '[0-9]{{8}}( [0-9]{{4}})?') AND {YMD} {IN_RANGE} THEN {YMD} END;
CREATE OR REPLACE MACRO fmcsa_ymd_timestamp(s) AS
    CASE WHEN fmcsa_ymd_date(s) IS NULL THEN NULL
         WHEN length(trim(s)) = 8 THEN CAST(fmcsa_ymd_date(s) AS TIMESTAMP)
         ELSE try_strptime(trim(s), '%Y%m%d %H%M') END;
CREATE OR REPLACE MACRO fmcsa_dmy_date(s) AS
    CASE WHEN regexp_full_match(trim(s), '[0-9]{{2}}-[A-Za-z]{{3}}-[0-9]{{2}}') AND {DMY} {IN_RANGE} THEN {DMY} END;
""")
for macro in OLD_MACROS:
    con.execute(f"DROP MACRO IF EXISTS {macro}")

display(q("""
SELECT raw, fmcsa_ymd_date(raw) AS as_date, fmcsa_ymd_timestamp(raw) AS as_timestamp
FROM (VALUES ('20251109'), ('20160104 2140'), ('20240231'), ('02240213'), (''), (NULL)) t(raw)
"""))
display(q("SELECT raw, fmcsa_dmy_date(raw) AS as_date FROM (VALUES ('30-OCT-24'), ('01-apr-25'), ('31-FEB-25')) t(raw)"))

# %% [markdown]
# ## 3. Convert the 4 main views in place
# Each view reads its Parquet file and keeps the original column names and order. Only the converted columns change
# type; `census` gains two columns, `carship_desc` (after `carship`) and `driver_count_inconsistent`
# (after the driver counts).
#
# Columns marked `timestamp` carry a time in the source (`YYYYMMDD HHMM`); the others are plain dates.

# %%
DATE_COLUMNS = {
    "census": {
        "mcs150_date": "date", "add_date": "date", "mcsipdate": "date", "review_date": "date",
        "safety_rating_date": "date", "carrier_mailing_und_date": "date",
    },
    "crashes": {
        "report_date": "date", "final_status_date": "date", "change_date": "timestamp",
        "transaction_date": "timestamp", "upload_date": "timestamp", "add_date": "timestamp",
    },
    "inspections": {
        "insp_date": "date", "registration_date": "date", "snet_search_date": "date",
        "final_status_date": "timestamp", "change_date": "timestamp", "transaction_date": "timestamp",
        "upload_date": "timestamp", "census_search_date": "timestamp", "snet_input_date": "timestamp",
        "mcmis_add_date": "timestamp",
    },
    "sms_violations": {"insp_date": "dmy"},
}
DATE_FUNCTION = {"date": "fmcsa_ymd_date", "timestamp": "fmcsa_ymd_timestamp", "dmy": "fmcsa_dmy_date"}

source_columns = {ds: describe(f"SELECT * FROM {parquet_source(ds)}")["column_name"].tolist() for ds in PARQUET}
for ds, cols in DATE_COLUMNS.items():
    absent = set(cols) - set(source_columns[ds])
    assert not absent, f"{ds} is missing date columns {sorted(absent)}"

census_cols = source_columns["census"]
CARGO_FLAG_COLUMNS = [c for c in census_cols if c.startswith("crgo_") and not c.endswith("_desc")]
CARGO_TEXT_COLUMNS = [c for c in census_cols if c.startswith("crgo_") and c.endswith("_desc")]
DRIVER_COLUMNS = ["total_cdl", "total_drivers"]

CARSHIP_CODES = {
    "C": "Carrier",
    "S": "Shipper (hazardous materials shipper)",
    "B": "Broker",
    "R": "Registrant (registers vehicles but is not a carrier)",
    "F": "Freight Forwarder",
    "I": "Intermodal Equipment Provider",
    "T": "Cargo Tank Facility",
}
carship_case = (
    "CASE trim(code) "
    + " ".join(f"WHEN {sql_str(k)} THEN {sql_str(v)}" for k, v in CARSHIP_CODES.items())
    + " ELSE 'Unrecognized code: ' || trim(code) END"
)


def cargo_flag_expr(col):
    return f"CAST(CASE WHEN nullif(trim({col}), '') IS NULL THEN 0 WHEN trim({col}) = 'X' THEN 1 END AS INTEGER)"


def converted_select(dataset):
    """Select list over the Parquet columns with conversions applied in place and census extras inserted."""
    items = []
    later_driver_col = max(DRIVER_COLUMNS, key=census_cols.index)
    for c in source_columns[dataset]:
        col = quote_ident(c)
        if c in DATE_COLUMNS[dataset]:
            items.append(f"{DATE_FUNCTION[DATE_COLUMNS[dataset][c]]}({col}) AS {col}")
        elif dataset == "census" and c in CARGO_FLAG_COLUMNS:
            items.append(f"{cargo_flag_expr(col)} AS {col}")
        elif dataset == "census" and c in DRIVER_COLUMNS:
            items.append(f"TRY_CAST(trim({col}) AS INTEGER) AS {col}")
        else:
            items.append(col)
        if dataset == "census" and c == "carship":
            items.append(
                "CASE WHEN nullif(trim(carship), '') IS NOT NULL THEN array_to_string("
                f"list_transform(string_split(trim(carship), ';'), lambda code: {carship_case}), '; ') END AS carship_desc"
            )
        if dataset == "census" and c == later_driver_col:
            items.append(
                "CAST(coalesce(TRY_CAST(trim(total_cdl) AS INTEGER) > TRY_CAST(trim(total_drivers) AS INTEGER), false)"
                " AS INTEGER) AS driver_count_inconsistent"
            )
    return ",\n    ".join(items)


for ds in PARQUET:
    con.execute(f"CREATE OR REPLACE VIEW {ds} AS\nSELECT\n    {converted_select(ds)}\nFROM {parquet_source(ds)}")

display(q("""
SELECT dot_number, mcs150_date, add_date, crgo_genfreight, crgo_cargoothr_desc, carship, carship_desc,
       total_cdl, total_drivers, driver_count_inconsistent
FROM census LIMIT 5
"""))
display(q("SELECT crash_id, report_date, change_date FROM crashes LIMIT 3"))
display(q("SELECT unique_id, insp_date FROM sms_violations LIMIT 3"))

# %% [markdown]
# ## 4. Rewrite the views that depend on the old text formats
# - `carrier_hauling_flags`: the same 17 underwriting rules as before, now reading the integer cargo flags. Each category
#   has `<category>` (DIRECT/PROXY = 1, NOT_IDENTIFIED = 0, UNAVAILABLE = NULL) and `<category>_evidence`
#   (the evidence level). **A PROXY match is an indirect signal, not verified hauling**; check `_evidence`.
# - `carrier_hauling_matches`: same columns as before, built from the `_evidence` columns.
# - `*_history_yearly`: use `year(date)` and date comparisons; the year columns are now integers.
# - `carrier_features` and `hauling_class_catalog` are unchanged.

# %%
HAULING_RULES = {
    "auto_or_boat_hauling": ("crgo_motoveh = 1", "PROXY"),
    "container_intermodal": ("crgo_intermodal = 1", "DIRECT"),
    "courier_specialized_delivery": ("crgo_usmail = 1", "PROXY"),
    "driveaway": ("crgo_drivetow = 1", "DIRECT"),
    "drybulk_hopper_farm": ("crgo_drybulk = 1 OR crgo_grainfeed = 1 OR crgo_farmsupp = 1", "PROXY"),
    "dry_van_box": ("crgo_genfreight = 1", "PROXY"),
    "dumping_coal": ("crgo_coalcoke = 1", "PROXY"),
    "flatbed": ("crgo_metalsheet = 1 OR crgo_bldgmat = 1 OR crgo_machlrg = 1 OR crgo_logpole = 1", "PROXY"),
    "longhaul": (
        "COALESCE(TRY_CAST(interstate_beyond_100_miles AS BIGINT), 0) > 0"
        " OR COALESCE(TRY_CAST(intrastate_beyond_100_miles AS BIGINT), 0) > 0",
        "PROXY",
    ),
    "mobile_home_haul": ("crgo_mobilehome = 1", "DIRECT"),
    "non_trucking": (None, "UNAVAILABLE"),
    "refrigerated": ("crgo_coldfood = 1 OR crgo_meat = 1 OR crgo_produce = 1", "PROXY"),
    "service_truck": ("crgo_utility = 1 OR crgo_waterwell = 1", "PROXY"),
    "tanker_fuel": ("crgo_liqgas = 1", "PROXY"),
    "taxi": ("crgo_passengers = 1", "PROXY"),
    "van": (
        " OR ".join(
            f"COALESCE(TRY_CAST({c} AS BIGINT), 0) > 0"
            for c in ["ownvan_1_8", "ownvan_9_15", "trmvan_1_8", "trmvan_9_15", "trpvan_1_8", "trpvan_9_15"]
        ),
        "PROXY",
    ),
    "waste_hauling": ("crgo_garbage = 1", "DIRECT"),
}

hauling_catalog = q("SELECT hauling_field, hauling_category FROM hauling_class_catalog")
assert set(hauling_catalog["hauling_field"]) == set(HAULING_RULES), "hauling_class_catalog does not match HAULING_RULES"
assert len(HAULING_RULES) == EXPECTED_HAULING_CATEGORIES

hauling_items = []
for field, (condition, level) in HAULING_RULES.items():
    if condition is None:
        hauling_items += [f"CAST(NULL AS INTEGER) AS {field}", f"{sql_str(level)} AS {field}_evidence"]
    else:
        hauling_items += [
            f"CAST(CASE WHEN {condition} THEN 1 ELSE 0 END AS INTEGER) AS {field}",
            f"CASE WHEN {condition} THEN {sql_str(level)} ELSE 'NOT_IDENTIFIED' END AS {field}_evidence",
        ]
hauling_cols_sql = ",\n    ".join(hauling_items)
con.execute(f"""
CREATE OR REPLACE VIEW carrier_hauling_flags AS
SELECT
    dot_number,
    legal_name,
    status_code,
    {hauling_cols_sql}
FROM census
""")

evidence_cols = ", ".join(f"{f}_evidence" for f in HAULING_RULES)
con.execute(f"""
CREATE OR REPLACE VIEW carrier_hauling_matches AS
SELECT u.dot_number, u.legal_name, u.status_code, c.hauling_category, u.evidence_level, c.classification_note
FROM (
    UNPIVOT (SELECT dot_number, legal_name, status_code, {evidence_cols} FROM carrier_hauling_flags)
    ON {evidence_cols}
    INTO NAME evidence_field VALUE evidence_level
) AS u
JOIN hauling_class_catalog AS c ON u.evidence_field = c.hauling_field || '_evidence'
WHERE u.evidence_level IN ('DIRECT', 'PROXY')
""")

con.execute("""
CREATE OR REPLACE VIEW crash_history_yearly AS
SELECT
    TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id,
    year(report_date) AS crash_year,
    count(*) AS total_crashes,
    count(*) FILTER (WHERE TRY_CAST(fatalities AS INTEGER) > 0) AS fatal_crashes,
    count(*) FILTER (WHERE TRY_CAST(injuries AS INTEGER) > 0) AS injury_crashes,
    count(*) FILTER (WHERE upper(trim(tow_away)) = 'Y') AS towaway_crashes,
    sum(COALESCE(TRY_CAST(fatalities AS INTEGER), 0)) AS total_fatalities,
    sum(COALESCE(TRY_CAST(injuries AS INTEGER), 0)) AS total_injuries
FROM crashes
WHERE TRY_CAST(trim(dot_number) AS BIGINT) > 0
  AND report_date BETWEEN DATE '2016-01-01' AND DATE '2025-12-31'
GROUP BY 1, 2
""")

con.execute("""
CREATE OR REPLACE VIEW inspection_history_yearly AS
WITH base AS (
    SELECT
        TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id,
        year(insp_date) AS inspection_year,
        trim(insp_level_id) AS inspection_level,
        TRY_CAST(vehicle_oos_total AS INTEGER) AS vehicle_oos,
        TRY_CAST(driver_oos_total AS INTEGER) AS driver_oos,
        TRY_CAST(vehicle_viol_total AS INTEGER) AS vehicle_violations,
        TRY_CAST(driver_viol_total AS INTEGER) AS driver_violations
    FROM inspections
)
SELECT
    dot_id,
    inspection_year,
    count(*) AS total_inspections,
    count(*) FILTER (WHERE inspection_level IN ('1', '2', '5', '6')) AS vehicle_inspections,
    count(*) FILTER (WHERE inspection_level IN ('1', '2', '3', '6')) AS driver_inspections,
    count(*) FILTER (WHERE inspection_level IN ('1', '2', '5', '6') AND vehicle_oos > 0) AS vehicle_oos_inspections,
    count(*) FILTER (WHERE inspection_level IN ('1', '2', '3', '6') AND driver_oos > 0) AS driver_oos_inspections,
    sum(CASE WHEN inspection_level IN ('1', '2', '5', '6') THEN COALESCE(vehicle_violations, 0) ELSE 0 END)
        AS total_vehicle_violations,
    sum(CASE WHEN inspection_level IN ('1', '2', '3', '6') THEN COALESCE(driver_violations, 0) ELSE 0 END)
        AS total_driver_violations,
    round(100.0 * count(*) FILTER (WHERE inspection_level IN ('1', '2', '5', '6') AND vehicle_oos > 0)
          / nullif(count(*) FILTER (WHERE inspection_level IN ('1', '2', '5', '6')), 0), 2) AS vehicle_oos_rate,
    round(100.0 * count(*) FILTER (WHERE inspection_level IN ('1', '2', '3', '6') AND driver_oos > 0)
          / nullif(count(*) FILTER (WHERE inspection_level IN ('1', '2', '3', '6')), 0), 2) AS driver_oos_rate
FROM base
WHERE dot_id > 0
GROUP BY dot_id, inspection_year
""")

con.execute("""
CREATE OR REPLACE VIEW violation_history_yearly AS
WITH base AS (
    SELECT
        TRY_CAST(trim(dot_number) AS BIGINT) AS dot_id,
        year(insp_date) AS violation_year,
        unique_id,
        basic_desc,
        lower(trim(oos_indicator)) AS oos_flag,
        TRY_CAST(total_severity_wght AS DOUBLE) AS severity_weight
    FROM sms_violations
)
SELECT
    dot_id,
    violation_year,
    count(*) AS total_violations,
    count(DISTINCT unique_id) AS inspections_with_violations,
    count(*) FILTER (WHERE oos_flag = 'true') AS oos_violations,
    count(*) FILTER (WHERE basic_desc = 'Vehicle Maintenance') AS maintenance_violations,
    count(*) FILTER (WHERE basic_desc = 'Unsafe Driving') AS unsafe_driving_violations,
    count(*) FILTER (WHERE basic_desc = 'Hours-of-Service Compliance') AS hos_violations,
    count(*) FILTER (WHERE basic_desc = 'Driver Fitness') AS driver_fitness_violations,
    sum(COALESCE(severity_weight, 0)) AS total_severity_weight
FROM base
WHERE dot_id > 0
GROUP BY dot_id, violation_year
""")

display(q("SELECT dot_number, legal_name, dry_van_box, dry_van_box_evidence, waste_hauling, waste_hauling_evidence, "
          "non_trucking, non_trucking_evidence FROM carrier_hauling_flags LIMIT 5"))
display(q("SELECT * FROM crash_history_yearly ORDER BY total_crashes DESC LIMIT 3"))

# %% [markdown]
# ## 5. Column descriptions
# Stored as DuckDB comments, so they appear when hovering over a view or column in the DuckDB UI and in
# `duckdb_columns()`. Definitions for MCS150_DATE, CARSHIP, TOTAL_DRIVERS and TOTAL_CDL follow the FMCSA MCMIS Company
# Census File Data Dictionary (Rev. 8, 2026-01-23).

# %%
VIEW_DOCS = {
    "census": "FMCSA Company Census, one row per USDOT number (census.parquet). Dates are DATE, CRGO_* cargo columns are 1/0 flags, driver counts are integers.",
    "crashes": "FMCSA crash reports 2016-2025 (crashes_2016_2025.parquet). Date columns converted to DATE/TIMESTAMP.",
    "inspections": "FMCSA roadside inspections (inspections.parquet). Date columns converted to DATE/TIMESTAMP.",
    "sms_violations": "FMCSA SMS inspection violations (sms_violations.parquet). insp_date converted to DATE.",
    "carrier_hauling_flags": "One row per carrier: for each of the 17 hauling underwriting categories, a 1/0/NULL indicator and its evidence level. PROXY = 1 is not verified hauling.",
    "carrier_hauling_matches": "One row per carrier and hauling category with DIRECT or PROXY evidence.",
    "crash_history_yearly": "Crash counts per carrier (dot_id) and year, 2016-2025.",
    "inspection_history_yearly": "Inspection, violation and out-of-service counts and rates per carrier (dot_id) and year.",
    "violation_history_yearly": "SMS violation counts by BASIC category and severity per carrier (dot_id) and year.",
}

MCS150_NOTE = (
    "Latest recorded MCS-150 filing date: the date written on the most recent MCS-150 Motor Carrier Identification "
    "Report used to update this carrier's census record. FMCSA requires an update every 24 months, so an old date "
    "indicates potentially stale registration data."
)
COLUMN_DOCS = [
    ("census", "dot_number", "USDOT number (text as published). Primary carrier identifier."),
    ("census", "carship",
     "CARSHIP entity-type codes as published (semicolon-separated): C=Carrier, S=Shipper, B=Broker, R=Registrant, "
     "F=Freight Forwarder, I=Intermodal Equipment Provider, T=Cargo Tank. Decoded in carship_desc."),
    ("census", "carship_desc", "CARSHIP decoded per the FMCSA data dictionary, in published order, e.g. 'C;B' -> 'Carrier; Broker'."),
    ("census", "total_drivers",
     "TOTAL_DRIVERS: grand total of drivers (interstate + intrastate) the carrier reports, regardless of license type. "
     "Integer, value as reported."),
    ("census", "total_cdl",
     "TOTAL_CDL: number of the carrier's drivers who hold a Commercial Driver's License. A subset of all drivers, so it "
     "should not exceed total_drivers. Integer, value as reported."),
    ("census", "driver_count_inconsistent",
     "1 when reported total_cdl > total_drivers (logically inconsistent), otherwise 0. Records are flagged, not "
     "corrected; review with WHERE driver_count_inconsistent = 1."),
]
for c in CARGO_FLAG_COLUMNS:
    COLUMN_DOCS.append(("census", c,
                        f"{c.upper()} cargo flag: 1 = 'X' (cargo reported), 0 = blank, NULL = unexpected source value "
                        "needing review."))
for c in CARGO_TEXT_COLUMNS:
    COLUMN_DOCS.append(("census", c, f"{c.upper()}: free-text cargo description, kept as text."))
for ds, cols in DATE_COLUMNS.items():
    for c, kind in cols.items():
        target = "TIMESTAMP" if kind == "timestamp" else "DATE"
        source = {"date": "YYYYMMDD", "timestamp": "YYYYMMDD HHMM", "dmy": "DD-MON-YY"}[kind]
        prefix = f"{MCS150_NOTE} " if (ds, c) == ("census", "mcs150_date") else ""
        COLUMN_DOCS.append((ds, c, f"{prefix}{c.upper()} as {target} (source format {source}). NULL when missing or "
                                   "invalid; the original value remains in the Parquet file."))
category_names = dict(zip(hauling_catalog["hauling_field"], hauling_catalog["hauling_category"]))
for field, (_, level) in HAULING_RULES.items():
    name = category_names[field]
    COLUMN_DOCS += [
        ("carrier_hauling_flags", field,
         f"{name}: 1 = DIRECT or PROXY evidence, 0 = NOT_IDENTIFIED, NULL = UNAVAILABLE. 1 does not verify the "
         f"operation; see {field}_evidence."),
        ("carrier_hauling_flags", f"{field}_evidence",
         f"{name}: evidence level. DIRECT = a census cargo field explicitly reports it; PROXY = a related field only "
         "suggests it (not verified); NOT_IDENTIFIED = no evidence; UNAVAILABLE = cannot be determined from the census."),
    ]
COLUMN_DOCS.append(("carrier_hauling_matches", "evidence_level",
                    "DIRECT = explicitly reported in the census; PROXY = suggested by a related field, not verified."))

for view, text in VIEW_DOCS.items():
    con.execute(f"COMMENT ON VIEW {view} IS {sql_str(text)}")
for view, column, text in COLUMN_DOCS:
    con.execute(f"COMMENT ON COLUMN {view}.{quote_ident(column)} IS {sql_str(text)}")
print(f"Applied {len(VIEW_DOCS)} view comments and {len(COLUMN_DOCS)} column comments.")

# %% [markdown]
# ## 6. Data-quality review
# - Carriers reporting more CDL holders than total drivers (flagged, not corrected).
# - Source dates that could not be converted (shown with their original Parquet value).
# - Cargo values other than `X` or blank.

# %%
inconsistent_total = scalar("SELECT count(*) FROM census WHERE driver_count_inconsistent = 1")
print(f"{inconsistent_total:,} carriers with total_cdl > total_drivers. Largest differences:")
display(q("""
SELECT dot_number, legal_name, status_code, phy_state, total_cdl, total_drivers, total_cdl - total_drivers AS difference
FROM census WHERE driver_count_inconsistent = 1 ORDER BY difference DESC LIMIT 10
"""))


def raw_date_errors_sql(ds):
    parts = []
    for c, kind in DATE_COLUMNS[ds].items():
        col = quote_ident(c)
        parts.append(f"""
        SELECT {sql_str(ds)} AS dataset, {sql_str(c)} AS column_name, {col} AS raw_value
        FROM {parquet_source(ds)}
        WHERE nullif(trim({col}), '') IS NOT NULL AND {DATE_FUNCTION[kind]}({col}) IS NULL""")
    return "\nUNION ALL".join(parts)


date_errors = pd.concat([q(raw_date_errors_sql(ds)) for ds in DATE_COLUMNS], ignore_index=True)
print(f"{len(date_errors):,} source dates could not be converted (NULL in the views):")
display(date_errors.groupby(["dataset", "column_name", "raw_value"]).size().rename("rows").reset_index())

unexpected_cargo = q(f"""
SELECT cargo_column, raw_value, count(*) AS rows
FROM (UNPIVOT (SELECT {", ".join(CARGO_FLAG_COLUMNS)} FROM {parquet_source("census")})
      ON {", ".join(CARGO_FLAG_COLUMNS)} INTO NAME cargo_column VALUE raw_value)
WHERE nullif(trim(raw_value), '') IS NOT NULL AND trim(raw_value) <> 'X'
GROUP BY ALL
""")
print(f"{int(unexpected_cargo['rows'].sum()) if len(unexpected_cargo) else 0:,} unexpected cargo values:")
display(unexpected_cargo)

# %% [markdown]
# ## 7. Validation
# Each check is recorded as PASS/FAIL; the summary cell raises an error if any check fails.

# %%
checks = []


def check(name, passed, detail=""):
    checks.append({"check": name, "result": "PASS" if passed else "FAIL", "detail": detail})


for ds, expected in EXPECTED_ROWS.items():
    view_rows = scalar(f"SELECT count(*) FROM {ds}")
    check(f"Row count unchanged: {ds}", view_rows == source_rows[ds] == expected,
          f"view={view_rows:,} parquet={source_rows[ds]:,} expected={expected:,}")

dup_dots = scalar("SELECT count(*) - count(DISTINCT dot_number) FROM census")
check("USDOT numbers unique in census", dup_dots == 0, f"duplicates={dup_dots}")
check("carrier_features still runs", scalar("SELECT count(*) FROM carrier_features") == features_rows_before,
      f"{features_rows_before:,} rows")

# %% [markdown]
# ### Date conversions
# For each converted column: the view type is DATE/TIMESTAMP; every non-blank source value either converts or is
# counted as a conversion error; converted values format back to exactly the source text.

# %%
def date_check_sql(ds):
    parts = []
    for c, kind in DATE_COLUMNS[ds].items():
        col, fn = quote_ident(c), DATE_FUNCTION[kind]
        roundtrip = {
            "date": "strftime(converted, '%Y%m%d') <> left(trim(raw), 8)",
            "timestamp": "CASE WHEN length(trim(raw)) = 8 THEN strftime(converted, '%Y%m%d') "
                         "ELSE strftime(converted, '%Y%m%d %H%M') END <> trim(raw)",
            "dmy": "upper(strftime(converted, '%d-%b-%y')) <> upper(trim(raw))",
        }[kind]
        parts.append(f"""
        SELECT {sql_str(ds)} AS dataset, {sql_str(c)} AS column_name,
               count(*) FILTER (WHERE nullif(trim(raw), '') IS NOT NULL) AS raw_values,
               count(converted) AS converted,
               count(*) FILTER (WHERE nullif(trim(raw), '') IS NOT NULL AND converted IS NULL) AS conversion_errors,
               count(*) FILTER (WHERE converted IS NOT NULL AND {roundtrip}) AS roundtrip_mismatches,
               min(converted)::VARCHAR AS min_value, max(converted)::VARCHAR AS max_value
        FROM (SELECT {col} AS raw, {fn}({col}) AS converted FROM {parquet_source(ds)})""")
    return "\nUNION ALL".join(parts)


date_results = pd.concat([q(date_check_sql(ds)) for ds in DATE_COLUMNS], ignore_index=True)
types = pd.concat([describe(ds).assign(dataset=ds) for ds in DATE_COLUMNS], ignore_index=True)
type_of = {(r.dataset, r.column_name): r.column_type for r in types.itertuples()}
date_results["view_type"] = [type_of[(r.dataset, r.column_name)] for r in date_results.itertuples()]
date_results["view_non_null"] = [
    scalar(f"SELECT count({quote_ident(r.column_name)}) FROM {r.dataset}") for r in date_results.itertuples()
]
display(date_results)

expected_type = {(ds, c): ("TIMESTAMP" if k == "timestamp" else "DATE") for ds, cols in DATE_COLUMNS.items() for c, k in cols.items()}
date_ok = (
    (date_results["converted"] + date_results["conversion_errors"] == date_results["raw_values"])
    & (date_results["roundtrip_mismatches"] == 0)
    & (date_results["view_non_null"] == date_results["converted"])
    & pd.Series([r.view_type == expected_type[(r.dataset, r.column_name)] for r in date_results.itertuples()])
)
total_date_errors = int(date_results["conversion_errors"].sum())
check("Date columns are DATE/TIMESTAMP and convert back to the source text", bool(date_ok.all()),
      f"{len(date_results)} columns; failing: {date_results.loc[~date_ok, 'column_name'].tolist()}")
check("Date conversion errors reported", total_date_errors == len(date_errors),
      f"{total_date_errors:,} unconvertible values set to NULL")

# %% [markdown]
# ### Binary flags, hauling categories, driver counts

# %%
census_types = dict(zip(*describe("census").T.values))
cargo_results = q("\nUNION ALL".join(f"""
    SELECT {sql_str(c)} AS cargo_column,
           count(*) FILTER (WHERE {c} = 1) AS ones,
           count(*) FILTER (WHERE {c} = 0) AS zeros,
           count(*) FILTER (WHERE {c} IS NULL) AS nulls,
           count(*) FILTER (WHERE {c} NOT IN (0, 1)) AS invalid
    FROM census""" for c in CARGO_FLAG_COLUMNS))
source_x = q("\nUNION ALL\n".join(
    f"SELECT {sql_str(c)} AS cargo_column, count(*) FILTER (WHERE trim({c}) = 'X') AS source_x FROM {parquet_source('census')}"
    for c in CARGO_FLAG_COLUMNS))
cargo_results = cargo_results.merge(source_x, on="cargo_column")
unexpected_by_col = unexpected_cargo.groupby("cargo_column")["rows"].sum() if len(unexpected_cargo) else pd.Series(dtype=int)
cargo_results["unexpected"] = cargo_results["cargo_column"].map(unexpected_by_col).fillna(0).astype(int)
cargo_ok = (
    (cargo_results["invalid"] == 0)
    & (cargo_results["ones"] == cargo_results["source_x"])
    & (cargo_results["nulls"] == cargo_results["unexpected"])
    & pd.Series([census_types[c] == "INTEGER" for c in cargo_results["cargo_column"]])
)
check(f"Cargo flags are INTEGER 0/1 (NULL only for unexpected values), {len(CARGO_FLAG_COLUMNS)} columns",
      bool(cargo_ok.all()), f"failing: {cargo_results.loc[~cargo_ok, 'cargo_column'].tolist()}")
check("Cargo text columns kept as text", all(census_types[c] == "VARCHAR" for c in CARGO_TEXT_COLUMNS),
      ", ".join(CARGO_TEXT_COLUMNS))

hauling_results = q("\nUNION ALL".join(f"""
    SELECT {sql_str(f)} AS hauling_field,
           count(*) FILTER (WHERE {f}_evidence = 'DIRECT') AS direct,
           count(*) FILTER (WHERE {f}_evidence = 'PROXY') AS proxy,
           count(*) FILTER (WHERE {f}_evidence = 'NOT_IDENTIFIED') AS not_identified,
           count(*) FILTER (WHERE {f}_evidence = 'UNAVAILABLE') AS unavailable,
           count(*) FILTER (WHERE {f} = 1) AS ones,
           count(*) FILTER (WHERE {f} = 0) AS zeros,
           count(*) FILTER (WHERE {f} IS NULL) AS nulls,
           count(*) FILTER (WHERE {f} NOT IN (0, 1)) AS invalid
    FROM carrier_hauling_flags""" for f in HAULING_RULES))
display(hauling_results)
hauling_ok = (
    (hauling_results["invalid"] == 0)
    & (hauling_results["ones"] == hauling_results["direct"] + hauling_results["proxy"])
    & (hauling_results["zeros"] == hauling_results["not_identified"])
    & (hauling_results["nulls"] == hauling_results["unavailable"])
)
check("Hauling indicators: DIRECT/PROXY=1, NOT_IDENTIFIED=0, UNAVAILABLE=NULL", bool(hauling_ok.all()),
      f"failing: {hauling_results.loc[~hauling_ok, 'hauling_field'].tolist()}")

flag_cols = describe("carrier_hauling_flags")["column_name"].tolist()
indicator_cols = [f for f in HAULING_RULES if f in flag_cols]
evidence_col_names = [f"{f}_evidence" for f in HAULING_RULES if f"{f}_evidence" in flag_cols]
check(f"All {EXPECTED_HAULING_CATEGORIES} hauling categories preserved",
      len(indicator_cols) == len(evidence_col_names) == len(hauling_catalog) == EXPECTED_HAULING_CATEGORIES,
      f"indicators={len(indicator_cols)}, evidence={len(evidence_col_names)}, catalog={len(hauling_catalog)}")

matches_after = q("SELECT hauling_category, evidence_level, count(*) AS carriers FROM carrier_hauling_matches GROUP BY ALL")
merged = matches_before.merge(matches_after, on=["hauling_category", "evidence_level"], how="outer",
                              suffixes=("_before", "_after"))
check("carrier_hauling_matches unchanged per category",
      int(matches_after["carriers"].sum()) == EXPECTED_HAULING_MATCHES
      and (merged["carriers_before"] == merged["carriers_after"]).all(),
      f"{int(matches_after['carriers'].sum()):,} matches across {len(matches_after)} categories")

for view, year_col in HISTORY_VIEWS.items():
    after = history_summary(view, year_col)
    check(f"{view} totals unchanged", after == history_before[view],
          f"rows={after['row_count']:,}, years={after['years']}")

check("Driver counts are integers",
      census_types["total_cdl"] == "INTEGER" and census_types["total_drivers"] == "INTEGER")
lost_counts = scalar(f"""
SELECT count(*) FILTER (WHERE nullif(trim(total_cdl), '') IS NOT NULL AND TRY_CAST(trim(total_cdl) AS INTEGER) IS NULL)
     + count(*) FILTER (WHERE nullif(trim(total_drivers), '') IS NOT NULL AND TRY_CAST(trim(total_drivers) AS INTEGER) IS NULL)
FROM {parquet_source("census")}""")
check("Reported driver counts preserved (no values lost in conversion)", lost_counts == 0, f"lost={lost_counts}")
raw_inconsistent = scalar(f"""
SELECT count(*) FROM {parquet_source("census")}
WHERE TRY_CAST(trim(total_cdl) AS BIGINT) > TRY_CAST(trim(total_drivers) AS BIGINT)""")
flag_values_ok = scalar("SELECT count(*) FROM census WHERE driver_count_inconsistent IS NULL OR driver_count_inconsistent NOT IN (0, 1)") == 0
check(f"{EXPECTED_DRIVER_INCONSISTENT:,} driver-count inconsistencies identifiable",
      inconsistent_total == raw_inconsistent == EXPECTED_DRIVER_INCONSISTENT and flag_values_ok,
      f"flagged={inconsistent_total:,}, recomputed from Parquet={raw_inconsistent:,}")

# %% [markdown]
# ### Database and file integrity

# %%
views_after = view_catalog()
check("Database has exactly the 11 expected views", set(views_after) == FINAL_VIEWS,
      f"extra: {sorted(set(views_after) - FINAL_VIEWS)}, missing: {sorted(FINAL_VIEWS - set(views_after))}")
tables_after = scalar("SELECT count(*) FROM duckdb_tables()")
check("No tables created (views only, no duplicated records)", tables_after == tables_before,
      f"tables before={tables_before}, after={tables_after}")
macros_after = sorted(q("SELECT DISTINCT function_name FROM duckdb_functions() WHERE NOT internal AND function_type = 'macro'")["function_name"])
check("Only the 3 date functions remain", macros_after == ["fmcsa_dmy_date", "fmcsa_ymd_date", "fmcsa_ymd_timestamp"],
      ", ".join(macros_after))
check("Backup of previous view definitions exists", BACKUP_PATH.exists(), str(BACKUP_PATH))

con.close()

files_after = snapshot_files()
changed_files = [p for p in files_before if files_after.get(p) != files_before[p]]
check("Raw CSV and Parquet files unchanged",
      not changed_files and files_before.keys() == files_after.keys(),
      f"{len(files_before):,} files checked; changed: {changed_files[:5]}")

# %% [markdown]
# ## Summary

# %%
results = pd.DataFrame(checks)
print("Views in the database:", ", ".join(sorted(views_after)))
print("Removed views:", ", ".join(v for v in EXTRA_VIEWS if v in views_before) or "none (already removed)")
print(f"Date conversion errors (set to NULL): {total_date_errors:,}")
display(results)

failed = results[results["result"] == "FAIL"]
if failed.empty:
    print(f"All {len(results)} validation checks passed.")
else:
    raise AssertionError(f"{len(failed)} validation check(s) failed:\n{failed.to_string(index=False)}")

# %% [markdown]
# ## Browse the database in the DuckDB UI
# Only one process can open the database file for writing. A standalone `duckdb -ui` session with this file
# attached blocks this notebook, and this notebook blocks it.
#
# This cell starts the DuckDB UI **inside this notebook's Python process** instead, at http://localhost:4213. All
# views and column comments are then browsable while you keep working. Connections in the same process share the
# database, so the notebook can be re-run while the UI is open. The UI stops when the kernel is restarted or shut
# down, or when you run `ui_con.execute("CALL stop_ui_server()")`.
#
# Close any other `duckdb -ui` window first, because it uses the same port.

# %%
ui_con = duckdb.connect(str(DB_PATH))
ui_status = ui_con.execute("CALL start_ui()").fetchone()[0]
print(ui_status)

if "different DuckDB instance" in ui_status:
    ui_con.close()
    print(
        "A standalone `duckdb -ui` session is already using the UI port. Either close it and re-run this cell, "
        "or attach the database in that session with:\n"
        f"    ATTACH '{DB_PATH.as_posix()}' AS trucking_risk (READ_ONLY);\n"
        "and run `DETACH trucking_risk;` there before re-running this notebook."
    )
