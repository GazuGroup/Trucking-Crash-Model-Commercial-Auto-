"""V2 work must not modify the V1 model artifacts."""

import hashlib

from src.v2.config import ROOT

V1_SHA256 = {
    "crash_risk_v1.json": "aa55a78f2061f39e7cfee20cfd9e7dfc1d23bac543bc5f1034aed5f6c4b62841",
    "model_info_v1.json": "2736b180b6e02ca3fe20361779dcc9c2078c6eab1a2fbda669869cb72989c3b7",
}


def test_v1_model_files_unchanged():
    for name, digest in V1_SHA256.items():
        assert hashlib.sha256((ROOT / "models" / name).read_bytes()).hexdigest() == digest


def test_v2_artifacts_are_separate():
    v2_models = ROOT / "models" / "v2"
    if v2_models.exists():
        assert not any(p.name.startswith("crash_risk_v1") for p in v2_models.iterdir())
