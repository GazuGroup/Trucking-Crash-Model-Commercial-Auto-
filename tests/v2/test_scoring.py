"""V2 scoring: routing logic, output schema, determinism."""

import numpy as np
import pandas as pd
import pytest

from src.v2 import scoring
from src.v2.config import MODELS, PROCESSED

RULES = {"risk_categories": {"Low": [0, 50], "Moderate": [50, 75], "Elevated": [75, 90], "High": [90, 100]}}
MODELS_READY = all((MODELS / n).exists() for n in ("selection.json", "decision_rules.json",
                                                    "percentile_reference.json"))
DATA_READY = (PROCESSED / "inspections.parquet").exists()


def frame(**overrides):
    base = {"has_census": True, "eligible": True, "power_units": 3.0, "add_date": pd.Timestamp("2015-01-01"),
            "carrier_age_years": 10.0, "insp_12m": 2.0, "insp_24m": 2.0, "crashes_36m": 0.0}
    base.update(overrides)
    return pd.DataFrame([base])


@pytest.mark.parametrize("overrides, status, method", [
    ({}, "scored", "full"),
    ({"insp_12m": 0.0, "insp_24m": 0.0}, "scored", "reduced"),
    ({"has_census": False, "power_units": np.nan, "add_date": pd.NaT}, "insufficient_data", "none"),
    ({"power_units": np.nan}, "insufficient_data", "none"),
    ({"carrier_age_years": 0.5, "insp_12m": 0.0, "insp_24m": 0.0}, "insufficient_data", "none"),
    ({"carrier_age_years": 0.5, "insp_12m": 1.0}, "scored", "full"),
    ({"eligible": False, "power_units": 25.0}, "out_of_scope", "none"),
])
def test_routing(overrides, status, method):
    s, m = scoring._route(frame(**overrides))
    assert (s[0], m[0]) == (status, method)


@pytest.mark.parametrize("pct, category", [(0, "Low"), (49.9, "Low"), (50, "Moderate"), (75, "Elevated"),
                                           (89.9, "Elevated"), (90, "High"), (100, "High")])
def test_risk_category(pct, category):
    assert scoring.risk_category(pct, RULES) == category


def test_sufficiency_labels():
    f = pd.concat([frame(insp_12m=5.0), frame(insp_12m=1.0), frame(insp_12m=0.0, insp_24m=3.0),
                   frame(insp_12m=0.0, insp_24m=0.0)], ignore_index=True)
    f["scoring_status"] = ["scored", "scored", "scored", "insufficient_data"]
    assert list(scoring._sufficiency(f)) == ["full_history", "limited_history", "older_inspections_only",
                                             "insufficient"]


def test_score_batch_accepts_dotnr_column(tmp_path):
    table = pd.DataFrame({"DOTNr": [368297, 999999999]})
    path = tmp_path / "dots.xlsx"
    table.to_excel(path, index=False)
    if not (MODELS_READY and DATA_READY):
        pytest.skip("V2 models or FMCSA data not present")
    out = scoring.score_batch(path, 2026, explain=False)
    assert list(out["usdot_number"]) == [368297, 999999999]


@pytest.mark.skipif(not (MODELS_READY and DATA_READY), reason="V2 models or FMCSA data not present")
class TestEndToEnd:
    DOTS = [368297, 357283, 809244, 999999999]  # small fleets, an 11+ fleet, an unknown USDOT

    @pytest.fixture(scope="class")
    def scored(self):
        return scoring.score_batch(self.DOTS, 2026)

    def test_schema(self, scored):
        assert list(scored.columns) == scoring.OUTPUT_COLUMNS
        assert list(scored["usdot_number"]) == self.DOTS
        assert (scored["model_version"] == scoring.MODEL_VERSION).all()

    def test_unknown_and_out_of_scope(self, scored):
        by_dot = scored.set_index("usdot_number")
        assert by_dot.at[999999999, "scoring_status"] == "insufficient_data"
        assert pd.isna(by_dot.at[999999999, "crash_probability"])
        assert by_dot.at[809244, "scoring_status"] == "out_of_scope"
        assert by_dot.at[809244, "review_flag"] == 0

    def test_scored_rows_complete(self, scored):
        ok = scored[scored["scoring_status"] == "scored"]
        assert ok["crash_probability"].between(0, 1).all()
        assert ok["risk_percentile"].between(0, 100).all()
        assert ok["risk_category"].notna().all()
        assert ok["top_risk_factors"].str.len().gt(0).all()
        assert set(ok["scoring_method"]) <= {"full", "reduced"}

    def test_deterministic(self, scored):
        again = scoring.score_batch(self.DOTS, 2026)
        pd.testing.assert_frame_equal(scored.drop(columns="scoring_date"), again.drop(columns="scoring_date"))
