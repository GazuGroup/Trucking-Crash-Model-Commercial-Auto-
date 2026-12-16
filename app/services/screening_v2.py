"""V2 list screening: parquet join and job query/export (percentile-based review flag)."""

import uuid
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .screening import (
    ISSUE_INVALID,
    ISSUE_NOT_FOUND,
    InputError,
    issues_path,
    parse_dot,
    read_pasted,
    read_upload,
    result_path,
)
from .v2_portal import V2_CATEGORY_ORDER

ISSUE_OUT_OF_SCOPE = "Not scored: outside V2 cohort (not active 1–10 power units)"
ISSUE_INSUFFICIENT = "Not scored: insufficient FMCSA/census data"

SORT_COLUMNS = {
    "dot_id": "dot_id",
    "legal_name": "legal_name",
    "phy_state": "phy_state",
    "probability": "probability",
    "percentile": "risk_percentile",
    "category": "risk_percentile",
    "alert": "review_flag",
    "crashes_2026_ytd": "crashes_2026_ytd",
}


def category_sql(column="risk_category"):
    cases = " ".join(f"WHEN {column} = '{name}' THEN {i}" for i, name in enumerate(V2_CATEGORY_ORDER))
    return f"CASE {cases} ELSE 99 END"


def run_job(v2_service, frame, dot_column, first_row_number, jobs_dir):
    frame = frame.reset_index(drop=True)
    rows = pd.DataFrame({
        "row_number": frame.index + first_row_number,
        "input_value": frame[dot_column].astype(str),
        "dot_id": frame[dot_column].map(parse_dot).astype("Int64"),
    })
    valid = rows["dot_id"].notna()
    duplicate = valid & rows["dot_id"].duplicated(keep="first")
    first_rows = rows[valid & ~duplicate].set_index("dot_id")["row_number"]

    matched = v2_service.match_scores(rows.loc[valid & ~duplicate, "dot_id"].astype("int64").tolist())
    matched = matched.merge(first_rows.rename("row_number"), left_on="dot_id", right_index=True)

    scored = matched[matched["is_scored"]].copy()
    extra_columns = [c for c in frame.columns if c != dot_column]
    if extra_columns:
        extras = frame[extra_columns].add_prefix("input: ")
        extras["row_number"] = frame.index + first_row_number
        scored = scored.merge(extras, on="row_number", how="left")
    keep = [
        "row_number", "dot_id", "legal_name", "dba_name", "phy_city", "phy_state", "status_code",
        "probability", "risk_percentile", "risk_category", "review_flag", "scoring_method",
        "data_sufficiency", "fleet_size", "fleet_size_band", "crashes_2026_ytd", "top_driver",
        *[c for c in scored.columns if c.startswith("input: ")],
    ]
    scored = scored[[c for c in keep if c in scored.columns]]

    not_scored = matched[~matched["is_scored"]][["row_number", "in_census", "scoring_status"]].merge(
        rows[["row_number", "input_value"]], on="row_number"
    )

    def issue_for(row):
        if not row["in_census"]:
            return ISSUE_NOT_FOUND
        status = row.get("scoring_status")
        if status == "out_of_scope":
            return ISSUE_OUT_OF_SCOPE
        if status == "insufficient_data":
            return ISSUE_INSUFFICIENT
        return ISSUE_INSUFFICIENT

    not_scored["issue"] = not_scored.apply(issue_for, axis=1)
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


def _source(path):
    return f"read_parquet('{Path(path).as_posix()}')"


def query_rows(path, threshold=None, page=1, per_page=25, sort="probability", direction="desc",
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
    if category in V2_CATEGORY_ORDER:
        where.append("risk_category = ?")
        params.append(category)
    if alert == "yes":
        where.append("review_flag = 1")
    elif alert == "no":
        where.append("coalesce(review_flag, 0) = 0")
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
            SELECT dot_id, legal_name, dba_name, phy_state, probability, risk_percentile AS percentile,
                   risk_category AS category, review_flag = 1 AS alert, scoring_method, top_driver,
                   crashes_2026_ytd
            FROM {_source(path)} {clause}
            ORDER BY {order} {direction} NULLS LAST, dot_id
            LIMIT ? OFFSET ?
        """, [*params, per_page, (page - 1) * per_page]).df()
    finally:
        con.close()
    return {"total": int(total), "page": page, "pages": pages, "per_page": per_page,
            "rows": frame.astype(object).where(frame.notna(), None).to_dict("records")}


def summary(path, threshold=None):
    con = duckdb.connect()
    try:
        total, flagged = con.execute(
            f"SELECT count(*), count(*) FILTER (WHERE review_flag = 1) FROM {_source(path)}"
        ).fetchone()
        counts = dict(con.execute(
            f"SELECT risk_category AS category, count(*) FROM {_source(path)} GROUP BY 1"
        ).fetchall())
    finally:
        con.close()
    return {
        "total": total,
        "flagged": flagged,
        "flagged_share": flagged / total if total else 0,
        "categories": [{"name": name, "count": counts.get(name, 0),
                        "share": counts.get(name, 0) / total if total else 0} for name in V2_CATEGORY_ORDER],
        "v2": True,
    }


def export_frame(path, threshold=None):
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
                   fleet_size AS "Power units", fleet_size_band AS "Fleet band",
                   floor(probability * 10000) / 100 AS "Estimated chance of a recorded 2026 crash (%)",
                   risk_percentile AS "Risk percentile",
                   risk_category AS "Risk category",
                   CASE WHEN review_flag = 1 THEN 'Yes' ELSE 'No' END AS "Review alert",
                   scoring_method AS "Scoring pathway",
                   data_sufficiency AS "Data sufficiency",
                   top_driver AS "Top factor",
                   crashes_2026_ytd AS "Recorded crashes 2026 YTD"{inputs}
            FROM {_source(path)}
            ORDER BY risk_percentile DESC NULLS LAST, dot_id
        """).df()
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