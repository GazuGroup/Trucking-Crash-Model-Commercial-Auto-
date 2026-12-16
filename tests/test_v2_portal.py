from pathlib import Path

import pytest

from app import create_app
from app.extensions import db
from app.models import User
from tests.conftest import PASSWORD, login

ROOT = Path(__file__).resolve().parents[1]
V2_SCORES = ROOT / "data" / "processed" / "v2" / "scores_2026.parquet"
V2_MODELS = ROOT / "models" / "v2" / "decision_rules.json"

skip_no_v2 = pytest.mark.skipif(not V2_SCORES.exists() or not V2_MODELS.exists(), reason="V2 data not present locally")


@pytest.fixture(scope="module")
def v2_app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("portal_v2")
    app = create_app({
        "TESTING": True,
        "WTF_CSRF_ENABLED": False,
        "SQLALCHEMY_DATABASE_URI": f"sqlite:///{(tmp / 'portal.db').as_posix()}",
        "JOBS_DIR": tmp / "jobs",
        "DEFAULT_MODEL": "v2",
    })
    with app.app_context():
        user = User(username="v2viewer", display_name="V2", role="viewer")
        user.set_password(PASSWORD)
        db.session.add(user)
        db.session.commit()
    from app.services import load_services

    load_services(app)
    return app


@skip_no_v2
def test_v2_lookup_shows_percentile(v2_app):
    client = login(v2_app.test_client(), "v2viewer")
    response = client.get("/?dot=299073")
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert "Risk percentile" in body or "percentile" in body.lower()


@skip_no_v2
def test_v2_model_toggle_link(v2_app):
    client = login(v2_app.test_client(), "v2viewer")
    response = client.get("/")
    assert "V2 · small fleet" in response.get_data(as_text=True)