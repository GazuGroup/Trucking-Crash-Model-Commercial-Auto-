import os
import secrets
from datetime import timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _path(name, default):
    return Path(os.environ.get(name, default)).resolve()


def _secret_key(instance_dir):
    if os.environ.get("PORTAL_SECRET_KEY"):
        return os.environ["PORTAL_SECRET_KEY"]
    key_file = instance_dir / "secret_key"
    if not key_file.exists():
        instance_dir.mkdir(parents=True, exist_ok=True)
        key_file.write_text(secrets.token_hex(32))
    return key_file.read_text().strip()


class Config:
    def __init__(self):
        self.BASE_DIR = BASE_DIR
        self.INSTANCE_DIR = _path("PORTAL_INSTANCE_DIR", BASE_DIR / "instance")
        self.DATA_DIR = _path("PORTAL_DATA_DIR", BASE_DIR / "data" / "processed")
        self.MODEL_DIR = _path("PORTAL_MODEL_DIR", BASE_DIR / "models")
        self.JOBS_DIR = self.INSTANCE_DIR / "jobs"
        self.CACHE_DIR = self.INSTANCE_DIR / "cache"

        self.ORG_NAME = os.environ.get("PORTAL_ORG_NAME", "Underwriting")
        self.HOST = os.environ.get("PORTAL_HOST", "127.0.0.1")
        self.PORT = int(os.environ.get("PORTAL_PORT", "8080"))

        self.SECRET_KEY = _secret_key(self.INSTANCE_DIR)
        self.SQLALCHEMY_DATABASE_URI = f"sqlite:///{(self.INSTANCE_DIR / 'portal.db').as_posix()}"
        self.PERMANENT_SESSION_LIFETIME = timedelta(hours=8)
        self.SESSION_COOKIE_HTTPONLY = True
        self.SESSION_COOKIE_SAMESITE = "Lax"
        self.REMEMBER_COOKIE_DURATION = timedelta(hours=8)
        self.MAX_CONTENT_LENGTH = 50 * 1024 * 1024
        self.MAX_UPLOAD_ROWS = 250_000
        self.WTF_CSRF_TIME_LIMIT = None
        self.BUILD_CACHE_ON_START = True

        self.V2_DATA_DIR = _path("PORTAL_V2_DATA_DIR", BASE_DIR / "data" / "processed" / "v2")
        self.V2_MODEL_DIR = _path("PORTAL_V2_MODEL_DIR", BASE_DIR / "models" / "v2")
        self.PREDICTION_YEAR = int(os.environ.get("PORTAL_PREDICTION_YEAR", "2026"))
        self.V2_SCORES_PATH = self.V2_DATA_DIR / f"scores_{self.PREDICTION_YEAR}.parquet"
        default_model = os.environ.get("PORTAL_DEFAULT_MODEL", "v2").strip().lower()
        self.DEFAULT_MODEL = default_model if default_model in ("v1", "v2") else "v2"
