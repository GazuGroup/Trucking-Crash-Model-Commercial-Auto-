import pytest

from tests.conftest import PASSWORD, login


def test_pages_require_sign_in(app):
    client = app.test_client()
    for url in ("/", "/screening", "/admin/users", "/carrier/2909719/panel"):
        response = client.get(url)
        assert response.status_code == 302 and "/login" in response.headers["Location"]


def test_wrong_password_is_rejected_and_logged(app, reset):
    client = app.test_client()
    response = client.post("/login", data={"username": "wendy", "password": "nope"})
    assert response.status_code == 401
    assert "Incorrect username or password" in response.get_data(as_text=True)


def test_repeated_failures_lock_the_account(app, reset):
    client = app.test_client()
    for _ in range(5):
        client.post("/login", data={"username": "nobody", "password": "wrong"})
    response = client.post("/login", data={"username": "nobody", "password": "wrong"})
    assert response.status_code == 429


def test_login_ignores_external_next(app, reset):
    client = app.test_client()
    response = client.post("/login?next=https://evil.example/", data={"username": "wendy", "password": PASSWORD})
    assert response.headers["Location"] == "/"


@pytest.mark.parametrize("url, text", [
    ("/", "Look up a carrier"),
    ("/?dot=2909719", "MILLENNIUM TOWING AT LAKELAND INC"),
    ("/?dot=299073", "Review"),
    ("/?dot=1000004", "Not scored: no 2025 inspection"),
    ("/?dot=99999998", "is not in the FMCSA census extract"),
    ("/?dot=abc", "digits only"),
    ("/carrier/299073/panel", "What drove this estimate"),
    ("/screening", "Screen a list"),
    ("/account/password", "Change password"),
])
def test_viewer_pages_render(viewer_client, url, text):
    response = viewer_client.get(url)
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert text in body
    if url != "/carrier/299073/panel":
        assert "not for live underwriting or pricing" in body


def test_viewer_cannot_open_admin(viewer_client):
    assert viewer_client.get("/admin/users").status_code == 403
    assert viewer_client.post("/admin/settings", data={"threshold": "0.10"}).status_code == 403


@pytest.mark.parametrize("url, text", [
    ("/admin/users", "Add a user"),
    ("/admin/settings", "How each threshold would have worked in 2026"),
    ("/admin/activity", "Activity"),
])
def test_admin_pages_render(admin_client, url, text):
    response = admin_client.get(url)
    assert response.status_code == 200
    assert text in response.get_data(as_text=True)


def test_admin_user_lifecycle(app, admin_client):
    admin_client.post("/admin/users", data={"username": "newbie", "display_name": "New Person",
                                            "role": "viewer", "password": "temporary-pass"})
    client = app.test_client()
    assert client.post("/login", data={"username": "newbie", "password": "temporary-pass"}).status_code == 302

    from app.models import User

    with app.app_context():
        user = User.query.filter_by(username="newbie").one()
    admin_client.post(f"/admin/users/{user.id}/active")
    blocked = app.test_client().post("/login", data={"username": "newbie", "password": "temporary-pass"})
    assert blocked.status_code == 401
    activity = admin_client.get("/admin/activity?action=user_deactivated").get_data(as_text=True)
    assert "newbie" in activity


def test_last_admin_cannot_be_demoted(app, admin_client):
    from app.models import User

    with app.app_context():
        alice = User.query.filter_by(username="alice").one()
    response = admin_client.post(f"/admin/users/{alice.id}/role", data={"role": "viewer"}, follow_redirects=True)
    assert "At least one active administrator is required" in response.get_data(as_text=True)


def test_threshold_must_be_a_listed_choice(admin_client):
    response = admin_client.post("/admin/settings", data={"threshold": "0.33"}, follow_redirects=True)
    assert "Choose one of the listed thresholds" in response.get_data(as_text=True)
