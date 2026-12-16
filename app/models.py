from datetime import datetime

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from .extensions import db

ROLES = ("admin", "viewer")
MIN_PASSWORD_LENGTH = 10

DEFAULT_THRESHOLD = 0.25
THRESHOLD_CHOICES = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)


def now():
    return datetime.now().replace(microsecond=0)


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False)
    display_name = db.Column(db.String(120), nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(16), nullable=False, default="viewer")
    active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime, nullable=False, default=now)
    last_login_at = db.Column(db.DateTime)

    @property
    def is_active(self):
        return self.active

    @property
    def is_admin(self):
        return self.role == "admin"

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class Setting(db.Model):
    key = db.Column(db.String(64), primary_key=True)
    value = db.Column(db.String(256), nullable=False)
    updated_at = db.Column(db.DateTime, nullable=False, default=now, onupdate=now)
    updated_by = db.Column(db.String(64))


class ScreeningJob(db.Model):
    id = db.Column(db.String(32), primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    name = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=now)
    total_rows = db.Column(db.Integer, nullable=False, default=0)
    scored_rows = db.Column(db.Integer, nullable=False, default=0)
    not_scored_rows = db.Column(db.Integer, nullable=False, default=0)
    invalid_rows = db.Column(db.Integer, nullable=False, default=0)
    duplicate_rows = db.Column(db.Integer, nullable=False, default=0)
    model = db.Column(db.String(8), nullable=False, default="v1")

    user = db.relationship("User")

    @property
    def issue_rows(self):
        return self.not_scored_rows + self.invalid_rows + self.duplicate_rows


class AuditEntry(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    at = db.Column(db.DateTime, nullable=False, default=now, index=True)
    username = db.Column(db.String(64), index=True)
    action = db.Column(db.String(32), nullable=False, index=True)
    detail = db.Column(db.String(500))


def get_threshold():
    setting = db.session.get(Setting, "alert_threshold")
    return float(setting.value) if setting else DEFAULT_THRESHOLD


def set_threshold(value, username):
    setting = db.session.get(Setting, "alert_threshold") or Setting(key="alert_threshold")
    setting.value = f"{value:.2f}"
    setting.updated_by = username
    db.session.add(setting)
    db.session.commit()


def audit(action, detail="", username=None):
    if username is None:
        from flask_login import current_user

        username = current_user.username if current_user and current_user.is_authenticated else None
    db.session.add(AuditEntry(username=username, action=action, detail=detail[:500]))
    db.session.commit()
