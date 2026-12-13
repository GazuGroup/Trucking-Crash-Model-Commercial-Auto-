"""List screening: parse an uploaded or pasted USDOT list, score it, and query or export the results."""

import io
import re
import uuid
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .scoring import CATEGORY_ORDER, CONTRIB_COLUMNS, FEATURE_COLUMNS, category_sql, top_driver_texts

DOT_COLUMN_NAMES = {"usdot", "usdotnumber", "usdotno", "dot", "dotnumber", "dotno", "dotid"}
DOT_PATTERN = re.compile(r"^(?:US\s*DOT|DOT)?[\s#:-]*0*([1-9]\d{0,7})(?:\.0+)?$", re.IGNORECASE)

SORT_COLUMNS = {
    "dot_id": "dot_id",
    "legal_name": "legal_name",
    "phy_state": "phy_state",
    "probability": "probability",
    "category": "probability",
    "alert": "probability",
    "crashes_2026_ytd": "crashes_2026_ytd",
}

ISSUE_INVALID = "Not a valid USDOT number"
ISSUE_NOT_SCORED = "Not scored: no 2025 inspection, so the carrier is outside the model's cohort"
ISSUE_NOT_FOUND = "Not scored: USDOT number not found in the FMCSA census extract"


class InputError(ValueError):
    pass


def parse_dot(value):
    match = DOT_PATTERN.match(str(value).strip().replace(",", ""))
    return int(match.group(1)) if match else None


def _normalize(name):
    return re.sub(r"[^a-z]", "", name.lower())


def read_upload(raw_bytes, max_rows):
    """Return (rows, dot_column) from CSV bytes. Every column is kept as text."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise InputError("The file is not readable text. Save it as CSV (UTF-8) and try again.")
    if not text.strip():
        raise InputError("The file is empty.")
    try:
        frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, skipinitialspace=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise InputError(f"The file could not be read as CSV: {error}") from error

    candidates = [c for c in frame.columns if _normalize(c) in DOT_COLUMN_NAMES]
    if candidates:
        dot_column = candidates[0]
    elif len(frame.columns) == 1:
        dot_column = frame.columns[0]
        if parse_dot(dot_column) is not None:
            frame = pd.concat([pd.DataFrame({dot_column: [dot_column]}), frame], ignore_index=True)
            frame.columns = ["usdot"]
            dot_column = "usdot"
    else:
        raise InputError("No USDOT column found. Name the column 'USDOT' (see the template).")
    if frame.empty:
        raise InputError("The file has a header but no rows.")
    if len(frame) > max_rows:
        raise InputError(f"The file has {len(frame):,} rows; the limit is {max_rows:,}.")
    return frame, dot_column


def read_pasted(text, max_rows):
    values = [v for v in re.split(r"[\s,;]+", text or "") if v]
    if not values:
        raise InputError("Paste at least one USDOT number.")
    if len(values) > max_rows:
        raise InputError(f"{len(values):,} numbers were pasted; the limit is {max_rows:,}.")
    return pd.DataFrame({"usdot": values}), "usdot"


def run_job(data, frame, dot_column, first_row_number, jobs_dir):
    """Score a list. Writes <id>.parquet (scored carriers) and <id>_issues.parquet; returns (id, counts)."""
    frame = frame.reset_index(drop=True)
    rows = pd.DataFrame({
        "row_number": frame.index + first_row_number,
        "input_value": frame[dot_column].astype(str),
        "dot_id": frame[dot_column].map(parse_dot).astype("Int64"),
    })
    valid = rows["dot_id"].notna()
    duplicate = valid & rows["dot_id"].duplicated(keep="first")
    first_rows = rows[valid & ~duplicate].set_index("dot_id")["row_number"]

    matched = data.match(rows.loc[valid & ~duplicate, "dot_id"].astype("int64").tolist())
    matched = matched.merge(first_rows.rename("row_number"), left_on="dot_id", right_index=True)

    scored = matched[matched["is_scored"]].copy()
    scored["top_driver"] = top_driver_texts(scored)
    extra_columns = [c for c in frame.columns if c != dot_column]
    if extra_columns:
        extras = frame[extra_columns].add_prefix("input: ")
        extras["row_number"] = frame.index + first_row_number
        scored = scored.merge(extras, on="row_number", how="left")
    keep = ["row_number", "dot_id", "legal_name", "dba_name", "phy_city", "phy_state", "status_code",
            "probability", *FEATURE_COLUMNS, "crashes_2026_ytd", *CONTRIB_COLUMNS, "top_driver",
            *[c for c in scored.columns if c.startswith("input: ")]]
    scored = scored[keep]

    not_scored = matched[~matched["is_scored"]][["row_number", "in_census"]].merge(
        rows[["row_number", "input_value"]], on="row_number"
    )
    not_scored["issue"] = np.where(not_scored["in_census"], ISSUE_NOT_SCORED, ISSUE_NOT_FOUND)
    duplicates = rows.loc[duplicate, ["row_number", "input_value"]].copy()
    duplicates["issue"] = "Duplicate of row " + rows.loc[duplicate, "dot_id"].map(first_rows).astype(str)
    invalid = rows.loc[~valid, ["row_number", "input_value"]].assign(issue=ISSUE_INVALID)
    issues = pd.concat(
        [invalid, duplicates, not_scored[["row_number", "input_value", "issue"]]], ignore_index=True
    ).sort_values("row_number")

    job_id = uuid.uuid4().hex[:16]
    jobs_dir = Path(jobs_dir)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(result_path(jobs_dir, job_id), index=False)
    issues.to_parquet(issues_path(jobs_dir, job_id), index=False)
    counts = {
        "total_rows": len(rows),
        "scored_rows": len(scored),
        "not_scored_rows": len(not_scored),
        "invalid_rows": int((~valid).sum()),
        "duplicate_rows": int(duplicate.sum()),
    }
    return job_id, counts


def result_path(jobs_dir, job_id):
    return Path(jobs_dir) / f"{job_id}.parquet"


def issues_path(jobs_dir, job_id):
    return Path(jobs_dir) / f"{job_id}_issues.parquet"


def _source(path):
    return f"read_parquet('{Path(path).as_posix()}')"


def query_rows(path, threshold, page=1, per_page=25, sort="probability", direction="desc",
               search="", category="", alert=""):
    where, params = [], []
    search = (search or "").strip()
    if search:
        if search.isdigit():
            where.append("CAST(dot_id AS VARCHAR) LIKE ?")
            params.append(f"{search}%")
        else:
            where.append("(legal_name ILIKE ? OR dba_name ILIKE ?)")
            params += [f"%{search}%"] * 2
    if category in CATEGORY_ORDER:
        where.append(f"{category_sql()} = ?")
        params.append(category)
    if alert == "yes":
        where.append("probability >= ?")
        params.append(threshold)
    elif alert == "no":
        where.append("probability < ?")
        params.append(threshold)
    clause = f"WHERE {' AND '.join(where)}" if where else ""
    order = SORT_COLUMNS.get(sort, "probability")
    direction = "ASC" if direction == "asc" else "DESC"
    per_page = max(10, min(int(per_page), 100))
    con = duckdb.connect()
    try:
        total = con.execute(f"SELECT count(*) FROM {_source(path)} {clause}", params).fetchone()[0]
        pages = max(1, -(-total // per_page))
        page = max(1, min(int(page), pages))
        frame = con.execute(f"""
            SELECT dot_id, legal_name, dba_name, phy_state, probability, {category_sql()} AS category,
                   probability >= ? AS alert, top_driver, crashes_2026_ytd
            FROM {_source(path)} {clause}
            ORDER BY {order} {direction} NULLS LAST, dot_id
            LIMIT ? OFFSET ?
        """, [threshold, *params, per_page, (page - 1) * per_page]).df()
    finally:
        con.close()
    return {"total": int(total), "page": page, "pages": pages, "per_page": per_page,
            "rows": frame.astype(object).where(frame.notna(), None).to_dict("records")}


def summary(path, threshold):
    con = duckdb.connect()
    try:
        total, flagged = con.execute(
            f"SELECT count(*), count(*) FILTER (WHERE probability >= ?) FROM {_source(path)}", [threshold]
        ).fetchone()
        counts = dict(con.execute(
            f"SELECT {category_sql()} AS category, count(*) FROM {_source(path)} GROUP BY 1"
        ).fetchall())
    finally:
        con.close()
    return {
        "total": total,
        "flagged": flagged,
        "flagged_share": flagged / total if total else 0,
        "categories": [{"name": name, "count": counts.get(name, 0),
                        "share": counts.get(name, 0) / total if total else 0} for name in CATEGORY_ORDER],
    }


def export_frame(path, threshold):
    con = duckdb.connect()
    try:
        input_columns = [
            name for name, *_ in con.execute(f"DESCRIBE SELECT * FROM {_source(path)}").fetchall()
            if name.startswith("input: ")
        ]
        inputs = "".join(f', "{name}"' for name in (c.replace('"', '""') for c in input_columns))
        frame = con.execute(f"""
            SELECT dot_id AS "USDOT", legal_name AS "Legal name", dba_name AS "DBA name",
                   phy_city AS "City", phy_state AS "State", status_code AS "Census status",
                   floor(probability * 10000) / 100 AS "Estimated chance of a recorded 2026 crash (%)",
                   {category_sql()} AS "Risk category",
                   CASE WHEN probability >= ? THEN 'Yes' ELSE 'No' END AS "Review alert",
                   top_driver AS "Top driver",
                   inspections_2025 AS "Inspections 2025", vehicle_inspections AS "Vehicle inspections",
                   driver_inspections AS "Driver inspections",
                   CAST(vehicle_violations AS BIGINT) AS "Vehicle violations",
                   CAST(driver_violations AS BIGINT) AS "Driver violations",
                   round(vehicle_oos_rate * 100, 2) AS "Vehicle OOS rate (%)",
                   round(driver_oos_rate * 100, 2) AS "Driver OOS rate (%)",
                   crashes_2025 AS "Recorded crashes 2025",
                   crashes_2026_ytd AS "Recorded crashes 2026 YTD"{inputs}
            FROM {_source(path)}
            ORDER BY probability DESC, dot_id
        """, [threshold]).df()
    finally:
        con.close()
    return frame


def issues_frame(path):
    con = duckdb.connect()
    try:
        return con.execute(
            f'SELECT row_number AS "Row", input_value AS "Input", issue AS "Issue" FROM {_source(path)} ORDER BY 1'
        ).df()
    finally:
        con.close()
