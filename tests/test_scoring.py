import math

import pytest

from app.models import set_threshold
from app.services import services
from app.services.scoring import CONTRIB_COLUMNS, category_for, self_check
from app.views.lookup import carrier_detail


def test_model_reproduces_stored_predictions(ctx):
    loaded = services()
    assert self_check(loaded.model, loaded.data.con, sample_rows=5_000) == 0


def test_every_prediction_has_inputs_and_contributions(ctx):
    assert services().data.scored_count == 422_208


def test_contributions_add_up_to_the_stored_log_odds(ctx):
    score = services().data.carrier(299073)["score"]
    total = sum(score[c] for c in CONTRIB_COLUMNS) + score["c_bias"]
    assert total == pytest.approx(math.log(score["probability"] / (1 - score["probability"])), abs=1e-4)


@pytest.mark.parametrize("probability, category", [
    (0.0, "Very Low"), (0.0499, "Very Low"), (0.05, "Low"), (0.0999, "Low"), (0.10, "Moderate"),
    (0.2499, "Moderate"), (0.25, "High"), (0.4999, "High"), (0.50, "Very High"), (0.99, "Very High"),
])
def test_risk_bands(probability, category):
    assert category_for(probability) == category


def test_scored_carrier(ctx):
    detail = carrier_detail(2909719)
    assert detail["scored"]
    assert detail["census"]["legal_name"] == "MILLENNIUM TOWING AT LAKELAND INC"
    assert detail["probability"] == pytest.approx(0.04719, abs=1e-5)
    assert detail["category"] == "Very Low"
    assert detail["alert"] is False
    assert len(detail["drivers"]) == 10
    assert detail["crashes_2026_ytd"] == 0


def test_carrier_outside_the_cohort_is_not_scored(ctx):
    detail = carrier_detail(1000004)
    assert detail["census"]["legal_name"] == "RAY TRUCKING LLC"
    assert detail["scored"] is False


def test_unknown_usdot(ctx):
    assert carrier_detail(99999998) is None


def test_threshold_change_flips_the_alert(ctx):
    assert carrier_detail(2909719)["alert"] is False
    set_threshold(0.04, "test")
    assert carrier_detail(2909719)["alert"] is True
    set_threshold(0.25, "test")
    assert carrier_detail(299073)["alert"] is True
