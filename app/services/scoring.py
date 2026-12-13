"""XGBoost V1 model: driver contributions, the cached explanation table and plain-language labels."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb

log = logging.getLogger(__name__)

RISK_BANDS = (  # (lower bound, label, observed 2026 YTD crash rate) from model documentation section 7
    (0.00, "Very Low", "3.35%"),
    (0.05, "Low", "5.51%"),
    (0.10, "Moderate", "12.34%"),
    (0.25, "High", "28.54%"),
    (0.50, "Very High", "66.90%"),
)
CATEGORY_ORDER = [label for _, label, _ in RISK_BANDS]

THRESHOLD_SENSITIVITY = (  # model documentation section 8
    (0.10, "148,949", "35.28%", "22.00%", "72.01%"),
    (0.15, "90,143", "21.35%", "29.97%", "59.36%"),
    (0.20, "64,171", "15.20%", "36.32%", "51.21%"),
    (0.25, "48,231", "11.42%", "42.17%", "44.69%"),
    (0.30, "37,848", "8.96%", "47.67%", "39.64%"),
    (0.40, "25,359", "6.01%", "57.17%", "31.86%"),
    (0.50, "17,140", "4.06%", "66.90%", "25.20%"),
)


@dataclass(frozen=True)
class Feature:
    model_name: str
    column: str
    label: str


FEATURES = (
    Feature("inspections_2024", "inspections_2025", "Inspections in 2025"),
    Feature("vehicle_inspections", "vehicle_inspections", "Vehicle inspections (levels 1, 2, 5, 6)"),
    Feature("driver_inspections", "driver_inspections", "Driver inspections (levels 1, 2, 3, 6)"),
    Feature("vehicle_violations", "vehicle_violations", "Vehicle violations"),
    Feature("driver_violations", "driver_violations", "Driver violations"),
    Feature("vehicle_oos_rate", "vehicle_oos_rate", "Vehicle out-of-service rate"),
    Feature("driver_oos_rate", "driver_oos_rate", "Driver out-of-service rate"),
    Feature("crashes_2024", "crashes_2025", "Recorded crashes in 2025"),
    Feature("vehicle_oos_missing", "vehicle_oos_missing", "No eligible vehicle inspection"),
    Feature("driver_oos_missing", "driver_oos_missing", "No eligible driver inspection"),
)
FEATURE_COLUMNS = [f.column for f in FEATURES]
CONTRIB_COLUMNS = [f"c_{f.column}" for f in FEATURES]


def category_for(probability):
    label = RISK_BANDS[0][1]
    for lower, name, _ in RISK_BANDS:
        if probability >= lower:
            label = name
    return label


def category_sql(column="probability"):
    cases = " ".join(f"WHEN {column} >= {lower} THEN '{name}'" for lower, name, _ in reversed(RISK_BANDS))
    return f"CASE {cases} END"


def _count(value):
    return f"{int(round(value)):,}"


def describe_feature(column, value, record):
    """Plain-language statement of one model input for one carrier."""
    if column == "inspections_2025":
        return f"{_count(value)} inspection{'s' if value != 1 else ''} in 2025"
    if column == "vehicle_inspections":
        return f"{_count(value)} vehicle inspection{'s' if value != 1 else ''}"
    if column == "driver_inspections":
        return f"{_count(value)} driver inspection{'s' if value != 1 else ''}"
    if column == "vehicle_violations":
        return f"{_count(value)} vehicle violation{'s' if value != 1 else ''}"
    if column == "driver_violations":
        return f"{_count(value)} driver violation{'s' if value != 1 else ''}"
    if column in ("vehicle_oos_rate", "driver_oos_rate"):
        kind = column.split("_")[0]
        if record.get(f"{kind}_oos_missing") == 1:
            return f"No {kind} out-of-service rate (no eligible {kind} inspection)"
        return f"{kind.capitalize()} out-of-service rate {value:.1%}"
    if column == "crashes_2025":
        return f"{_count(value)} recorded crash{'es' if value != 1 else ''} in 2025"
    if column in ("vehicle_oos_missing", "driver_oos_missing"):
        kind = column.split("_")[0]
        return f"No eligible {kind} inspection" if value == 1 else f"Has eligible {kind} inspections"
    raise KeyError(column)


def drivers_for(record, limit=None):
    """Contributions for one carrier, largest effect first."""
    rows = []
    for feature in FEATURES:
        contribution = float(record[f"c_{feature.column}"])
        rows.append({
            "column": feature.column,
            "label": feature.label,
            "text": describe_feature(feature.column, record[feature.column], record),
            "contribution": contribution,
            "direction": "raises" if contribution > 0 else "lowers",
        })
    rows.sort(key=lambda r: abs(r["contribution"]), reverse=True)
    rows = rows[:limit] if limit else rows
    largest = max((abs(r["contribution"]) for r in rows), default=0) or 1
    for r in rows:
        r["width"] = round(100 * abs(r["contribution"]) / largest)
    return rows


def top_driver_texts(frame):
    """Short 'Raises: ...' / 'Lowers: ...' text for each row's largest contribution."""
    if frame.empty:
        return pd.Series([], dtype=str)
    contribs = frame[CONTRIB_COLUMNS].to_numpy()
    top = np.abs(contribs).argmax(axis=1)
    records = frame[FEATURE_COLUMNS].to_dict("records")
    texts = []
    for record, index, row in zip(records, top, contribs):
        column = FEATURE_COLUMNS[index]
        verb = "Raises" if row[index] > 0 else "Lowers"
        texts.append(f"{verb}: {describe_feature(column, record[column], record)}")
    return pd.Series(texts, index=frame.index)


class CrashModel:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.model_path = model_dir / "crash_risk_v1.json"
        self.info = json.loads((model_dir / "model_info_v1.json").read_text())
        self.booster = xgb.Booster()
        self.booster.load_model(self.model_path)
        expected = [f.model_name for f in FEATURES]
        if self.booster.feature_names != expected:
            raise RuntimeError(f"Model features {self.booster.feature_names} do not match {expected}")
        best = self.booster.attributes().get("best_iteration")
        self.iteration_range = (0, int(best) + 1) if best is not None else (0, 0)

    def _matrix(self, frame):
        return xgb.DMatrix(frame[FEATURE_COLUMNS].to_numpy(dtype=float), feature_names=self.booster.feature_names)

    def predict(self, frame):
        return self.booster.predict(self._matrix(frame), iteration_range=self.iteration_range)

    def contributions(self, frame):
        return self.booster.predict(self._matrix(frame), pred_contribs=True, iteration_range=self.iteration_range)


def driver_cache_path(cache_dir):
    return Path(cache_dir) / "drivers_2026.parquet"


def cache_is_current(cache_path, model, features_path):
    if not cache_path.exists():
        return False
    built = cache_path.stat().st_mtime
    return built >= model.model_path.stat().st_mtime and built >= Path(features_path).stat().st_mtime


def build_driver_cache(model, features_path, cache_path, chunk_rows=100_000):
    """Write per-carrier contributions for every scored carrier (about a minute for 422k carriers)."""
    log.info("Building driver contribution cache at %s", cache_path)
    features = duckdb.sql(f"SELECT * FROM read_parquet('{Path(features_path).as_posix()}') ORDER BY dot_id").df()
    parts = []
    for start in range(0, len(features), chunk_rows):
        chunk = features.iloc[start:start + chunk_rows]
        contribs = model.contributions(chunk)
        part = pd.DataFrame(contribs[:, :-1].astype("float32"), columns=CONTRIB_COLUMNS)
        part.insert(0, "dot_id", chunk["dot_id"].to_numpy())
        part["c_bias"] = contribs[:, -1].astype("float32")
        parts.append(part)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    pd.concat(parts, ignore_index=True).to_parquet(tmp, index=False)
    tmp.replace(cache_path)


def self_check(model, con, sample_rows=2_000, tolerance=1e-5):
    """Confirm the loaded model reproduces the stored 2026 probabilities."""
    sample = con.execute(
        f"SELECT dot_id, probability, {', '.join(FEATURE_COLUMNS)} FROM scored USING SAMPLE {sample_rows} ROWS"
    ).df()
    difference = float(np.abs(model.predict(sample) - sample["probability"].to_numpy()).max())
    if difference > tolerance:
        raise RuntimeError(
            f"Model output differs from stored 2026 predictions by up to {difference:.6f}; "
            "check that models/ and data/processed/ come from the same V1 run."
        )
    return difference
