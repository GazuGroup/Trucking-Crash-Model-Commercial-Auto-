"""Paths and fixed definitions shared by the V2 pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
V2_DATA = PROCESSED / "v2"
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models" / "v2"
DOCS = ROOT / "documentation" / "v2"
DATABASE = ROOT / "database" / "trucking_risk.duckdb"

MODEL_VERSION = "v2.0-small-fleet"
SEED = 42

FLEET_BANDS = ("1", "2-3", "4-5", "6-10")
INSPECTION_BANDS = ("0", "1-2", "3-5", "6+")

VEHICLE_LEVELS = ("1", "2", "5", "6")
DRIVER_LEVELS = ("1", "2", "3", "6")

# Bayesian smoothing weight for rates: a carrier's rate is pulled toward its fleet-band mean
# as if it had this many extra inspections at the band rate.
SMOOTHING_K = 3.0

V1_MODEL = ROOT / "models" / "crash_risk_v1.json"


def parquet(path):
    """DuckDB read_parquet expression for a path."""
    return f"read_parquet('{Path(path).as_posix()}')"


def processed(name):
    return parquet(PROCESSED / f"{name}.parquet")


def v2(name):
    return parquet(V2_DATA / f"{name}.parquet")
