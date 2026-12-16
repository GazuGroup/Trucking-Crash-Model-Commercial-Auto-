"""V2 small-fleet scoring: single carrier, batch, and whole-population.

Usage:
    python -m src.v2.scoring --dot 123456
    python -m src.v2.scoring --file carriers.csv [--out scores.csv]
    python -m src.v2.scoring --population            # writes data/processed/v2/scores_2026.parquet

Routing:
    full           inspected at least once in the 12 months before the as-of date
    reduced        no inspection in 12 months (crash history and census fields only)
    insufficient   no census record, missing power units or registration date, or registered
                   less than 12 months before the as-of date with no inspection or crash on record
    out_of_scope   census record present but not an active 1-10 power-unit carrier

Scores are relative crash-risk rankings from FMCSA records. They are not findings of unsafe
operation, crash causes, or claim probabilities.
"""

import argparse
import json
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from .config import MODEL_VERSION, MODELS, V2_DATA, processed
from .features import FULL_FEATURES, build_features, load_priors
from .train import contributions_pathway, load_pathways, predict_pathway

RULES_PATH = MODELS / "decision_rules.json"
REFERENCE_PATH = MODELS / "percentile_reference.json"
DEFAULT_YEAR = 2026
TOP_FACTORS = 3

OUTPUT_COLUMNS = [
    "usdot_number", "model_version", "prediction_year", "fleet_size", "fleet_size_band",
    "crash_probability", "risk_percentile", "risk_category", "review_flag", "data_sufficiency",
    "scoring_status", "scoring_method", "top_risk_factors", "last_data_update", "scoring_date",
]

FEATURE_LABELS = {
    "insp_12m": "Inspections in last 12 months",
    "veh_insp_12m": "Vehicle inspections in last 12 months",
    "drv_insp_12m": "Driver inspections in last 12 months",
    "insp_with_viol_12m": "Inspections with a violation",
    "pct_insp_with_viol": "Share of inspections with a violation",
    "days_since_insp": "Days since last inspection",
    "insp_per_pu": "Inspections per power unit",
    "veh_oos_insp_12m": "Vehicle out-of-service inspections",
    "drv_oos_insp_12m": "Driver out-of-service inspections",
    "veh_oos_rate_s": "Vehicle out-of-service rate (smoothed)",
    "drv_oos_rate_s": "Driver out-of-service rate (smoothed)",
    "any_oos_rate_s": "Out-of-service rate (smoothed)",
    "oos_viol_12m": "Out-of-service violations",
    "repeat_oos_insp": "Repeated out-of-service inspections",
    "veh_viol_12m": "Vehicle violations",
    "drv_viol_12m": "Driver violations",
    "veh_viol_per_insp_s": "Vehicle violations per inspection (smoothed)",
    "drv_viol_per_insp_s": "Driver violations per inspection (smoothed)",
    "severity_12m": "Severity-weighted violations",
    "severity_per_insp": "Severity-weighted violations per inspection",
    "unsafe_viol_12m": "Unsafe-driving violations",
    "speeding_viol_12m": "Speeding violations",
    "hos_viol_12m": "Hours-of-service violations",
    "drug_alc_viol_12m": "Drug and alcohol violations",
    "driver_fitness_viol_12m": "Driver-fitness violations",
    "brake_viol_12m": "Brake violations",
    "tire_viol_12m": "Tire violations",
    "hazmat_viol_12m": "Hazmat violations",
    "distinct_viol_codes_12m": "Distinct violation types",
    "repeat_viol_types_12m": "Violation types repeated across inspections",
    "days_since_viol": "Days since last violation",
    "crashes_12m": "Crashes in last 12 months",
    "crashes_24m": "Crashes in last 24 months",
    "crashes_36m": "Crashes in last 36 months",
    "fatal_crashes_36m": "Fatal crashes in last 36 months",
    "injury_crashes_36m": "Injury crashes in last 36 months",
    "tow_crashes_36m": "Tow-away crashes in last 36 months",
    "days_since_crash": "Days since last crash",
    "repeat_crash_36m": "Two or more crashes in 36 months",
    "power_units": "Power units",
    "drivers": "Drivers",
    "driver_ratio": "Drivers per power unit",
    "carrier_age_years": "Years since USDOT registration",
    "mileage": "Reported annual mileage",
    "mileage_per_pu": "Reported mileage per power unit",
    "interstate": "Interstate operation",
    "hazmat_carrier": "Hazmat carrier",
    "insp_trend_h2_h1": "Inspection trend (last 6 vs prior 6 months)",
    "oos_trend_h2_h1": "Out-of-service trend (last 6 vs prior 6 months)",
    "viol_trend_h2_h1": "Violation trend (last 6 vs prior 6 months)",
    "crash_trend": "Crash trend (last 12 vs prior 12 months)",
    "no_insp_12m": "No inspection in 12 months",
    "limited_history": "Only 1-2 inspections",
    "missing_mileage": "Mileage not reported",
    "missing_drivers": "Driver count not reported",
    "no_veh_insp_12m": "No vehicle inspection",
    "no_drv_insp_12m": "No driver inspection",
}


def _rules():
    return json.loads(RULES_PATH.read_text())


def risk_category(percentile, rules=None):
    rules = rules or _rules()
    for name, (lo, hi) in rules["risk_categories"].items():
        if lo <= percentile < hi or (hi == 100 and percentile >= 100):
            return name
    return None


def _fmt(value):
    if pd.isna(value):
        return "n/a"
    value = float(value)
    return f"{value:.0f}" if value == int(value) else f"{value:.2f}"


def top_factors(contribs, frame, n=TOP_FACTORS):
    """Top features pushing each carrier's score up (largest positive SHAP contributions on the log-odds
    scale). Falls back to the largest absolute contributions when none are positive."""
    cols = [c for c in contribs.columns if c != "bias"]
    values = contribs[cols].to_numpy()
    out = []
    for i, idx in enumerate(contribs.index):
        row = values[i]
        order = [j for j in np.argsort(-row) if row[j] > 0][:n] or list(np.argsort(-np.abs(row))[:n])
        out.append("; ".join(
            f"{FEATURE_LABELS.get(cols[j], cols[j])} = {_fmt(frame.at[idx, cols[j]])} "
            f"({'raises' if row[j] > 0 else 'lowers'} risk)" for j in order))
    return out


def _last_data_update(as_of, con):
    row = con.execute(f"""
        SELECT greatest(
            (SELECT max(TRY_STRPTIME(trim(insp_date), '%Y%m%d')::DATE) FROM {processed('inspections')}
               WHERE TRY_STRPTIME(trim(insp_date), '%Y%m%d')::DATE < DATE '{as_of}'),
            (SELECT max(TRY_STRPTIME(trim(report_date), '%Y%m%d')::DATE) FROM {processed('crashes_2026_ytd')}
               WHERE TRY_STRPTIME(trim(report_date), '%Y%m%d')::DATE < DATE '{as_of}'),
            (SELECT max(TRY_STRPTIME(trim(report_date), '%Y%m%d')::DATE) FROM {processed('crashes_2016_2025')}
               WHERE TRY_STRPTIME(trim(report_date), '%Y%m%d')::DATE < DATE '{as_of}'))
    """).fetchone()
    return str(row[0]) if row and row[0] else None


def _sufficiency(f):
    return np.select(
        [f["scoring_status"] != "scored", f["insp_12m"] >= 3, f["insp_12m"] >= 1, f["insp_24m"] > 0],
        ["insufficient", "full_history", "limited_history", "older_inspections_only"],
        default="no_inspections",
    )


def _route(f):
    no_census = ~f["has_census"].astype(bool) | f["power_units"].isna() | f["add_date"].isna()
    new_no_record = (f["carrier_age_years"] < 1) & (f["insp_12m"] == 0) & (f["crashes_36m"] == 0)
    status = np.where(no_census | new_no_record, "insufficient_data",
                      np.where(~f["eligible"].astype(bool), "out_of_scope", "scored"))
    method = np.where(status != "scored", "none", np.where(f["insp_12m"] > 0, "full", "reduced"))
    return status, method


def _percentile_from_reference(p):
    ref = json.loads(REFERENCE_PATH.read_text())
    q = np.asarray(ref["quantiles"])
    levels = np.asarray(ref["levels"]) * 100
    return np.interp(np.asarray(p, dtype=float), q, levels)


def score_frame(frame, prediction_year, population_percentiles=False, explain=True):
    """Score a feature frame from build_features. Returns the spec output columns."""
    rules = _rules()
    pathways = load_pathways()
    f = frame.copy()
    f["scoring_status"], f["scoring_method"] = _route(f)
    f["crash_probability"] = np.nan
    f["top_risk_factors"] = None
    for method in ("full", "reduced"):
        mask = (f["scoring_method"] == method).to_numpy()
        if not mask.any():
            continue
        part = f[mask]
        f.loc[mask, "crash_probability"] = predict_pathway(pathways[method], part)
        if explain:
            f.loc[mask, "top_risk_factors"] = top_factors(contributions_pathway(pathways[method], part), part)

    scored = f["scoring_status"] == "scored"
    f["risk_percentile"] = np.nan
    if population_percentiles:
        f.loc[scored, "risk_percentile"] = f.loc[scored, "crash_probability"].rank(pct=True, method="average") * 100
    elif scored.any():
        f.loc[scored, "risk_percentile"] = _percentile_from_reference(f.loc[scored, "crash_probability"])
    f["risk_percentile"] = f["risk_percentile"].round(1)
    f["risk_category"] = [risk_category(p, rules) if not pd.isna(p) else None for p in f["risk_percentile"]]
    review_cut = 100 * (1 - rules["default_review_share"])
    f["review_flag"] = np.where(scored, (f["risk_percentile"] >= review_cut).astype(int), 0)
    f["data_sufficiency"] = _sufficiency(f)

    out = pd.DataFrame({
        "usdot_number": f["dot_id"].astype("int64"),
        "model_version": MODEL_VERSION,
        "prediction_year": int(prediction_year),
        "fleet_size": f["power_units"],
        "fleet_size_band": f["fleet_band"],
        "crash_probability": f["crash_probability"].round(6),
        "risk_percentile": f["risk_percentile"],
        "risk_category": f["risk_category"],
        "review_flag": f["review_flag"].astype(int),
        "data_sufficiency": f["data_sufficiency"],
        "scoring_status": f["scoring_status"],
        "scoring_method": f["scoring_method"],
        "top_risk_factors": f["top_risk_factors"],
    })
    return out


def _features(dots, prediction_year, con):
    as_of = date(int(prediction_year), 1, 1).isoformat()
    frame, _ = build_features(as_of, dots=dots, priors=load_priors(), con=con)
    return frame, as_of


def score_batch(path_or_list, prediction_year=DEFAULT_YEAR, explain=True):
    """Score a list of USDOT numbers, or a CSV/Excel file with a usdot / dot_number / dot_id column."""
    if isinstance(path_or_list, (str, bytes)) or hasattr(path_or_list, "suffix"):
        path = str(path_or_list)
        table = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
        aliases = ("usdot", "usdot_number", "dot_number", "dot_id", "dot", "usdot_no", "dotnr")
        col = next(c for c in table.columns if c.lower().replace(" ", "_") in aliases)
        dots = pd.to_numeric(table[col], errors="coerce").dropna().astype("int64").tolist()
    else:
        dots = [int(d) for d in path_or_list]
    dots = list(dict.fromkeys(dots))
    con = duckdb.connect()
    frame, as_of = _features(dots, prediction_year, con)
    out = score_frame(frame, prediction_year, explain=explain)
    out["last_data_update"] = _last_data_update(as_of, con)
    out["scoring_date"] = date.today().isoformat()
    order = {d: i for i, d in enumerate(dots)}
    out = out.sort_values("usdot_number", key=lambda s: s.map(order)).reset_index(drop=True)
    return out[OUTPUT_COLUMNS]


def score_carrier(usdot, prediction_year=DEFAULT_YEAR):
    return score_batch([usdot], prediction_year).iloc[0].to_dict()


def score_population(prediction_year=DEFAULT_YEAR, explain=True):
    """Score every eligible small-fleet carrier, write scores_<year>.parquet and the percentile reference."""
    con = duckdb.connect()
    as_of = date(int(prediction_year), 1, 1).isoformat()
    frame, _ = build_features(as_of, priors=load_priors(), con=con)
    out = score_frame(frame, prediction_year, population_percentiles=True, explain=explain)
    scored = out.loc[out["scoring_status"] == "scored", "crash_probability"].to_numpy()
    levels = np.linspace(0, 1, 1001)
    REFERENCE_PATH.write_text(json.dumps({
        "prediction_year": int(prediction_year), "carriers": int(len(scored)),
        "levels": levels.round(4).tolist(), "quantiles": np.quantile(scored, levels).tolist(),
    }))
    out["last_data_update"] = _last_data_update(as_of, con)
    out["scoring_date"] = date.today().isoformat()
    out = out[OUTPUT_COLUMNS]
    out.to_parquet(V2_DATA / f"scores_{prediction_year}.parquet", index=False)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Trucking Crash Risk V2 small-fleet scoring")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dot", type=int, action="append", help="USDOT number (repeatable)")
    group.add_argument("--file", help="CSV or Excel file with a USDOT column")
    group.add_argument("--population", action="store_true", help="score all eligible carriers")
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    parser.add_argument("--out", help="write results to this CSV path")
    args = parser.parse_args(argv)

    if args.population:
        out = score_population(args.year)
        print(f"scored {len(out):,} carriers -> {V2_DATA / f'scores_{args.year}.parquet'}")
        return
    out = score_batch(args.dot if args.dot else args.file, args.year)
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"wrote {len(out):,} rows to {args.out}")
    else:
        with pd.option_context("display.max_colwidth", 200, "display.width", 250):
            print(out.T.to_string() if len(out) == 1 else out.to_string(index=False))


if __name__ == "__main__":
    main()
