import pytest

from app import create_app
from app.extensions import db
from app.models import User, set_threshold
from app.services import load_services

PASSWORD = "correct-horse-1"


@pytest.fixture(scope="session")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("portal")
    app = create_app({
        "TESTING": True,
        "WTF_CSRF_ENABLED": False,
        "SQLALCHEMY_DATABASE_URI": f"sqlite:///{(tmp / 'portal.db').as_posix()}",
        "JOBS_DIR": tmp / "jobs",
        "DEFAULT_MODEL": "v1",
    })
    with app.app_context():
        for username, role in (("alice", "admin"), ("victor", "viewer"), ("wendy", "viewer")):
            user = User(username=username, display_name=username.title(), role=role)
            user.set_password(PASSWORD)
            db.session.add(user)
        db.session.commit()
    load_services(app)
    return app


@pytest.fixture
def reset(app):
    """Default threshold, set in a short-lived context so test-client requests get their own app context."""
    with app.app_context():
        set_threshold(0.25, "test")


@pytest.fixture
def ctx(app, reset):
    with app.app_context():
        yield


def login(client, username):
    response = client.post("/login", data={"username": username, "password": PASSWORD})
    assert response.status_code == 302, response.data
    return client


@pytest.fixture
def admin_client(app, reset):
    return login(app.test_client(), "alice")


@pytest.fixture
def viewer_client(app, reset):
    return login(app.test_client(), "victor")
