from datetime import timedelta

from flask import Blueprint, flash, redirect, render_template, request, session, url_for
from flask_login import current_user, login_required, login_user, logout_user

from ..extensions import db
from ..models import AuditEntry, User, audit, now

bp = Blueprint("auth", __name__)

MAX_FAILED_LOGINS = 5
LOCKOUT = timedelta(minutes=15)


def _safe_next(target):
    return target if target and target.startswith("/") and not target.startswith("//") else url_for("lookup.index")


def _recent_failures(username):
    return AuditEntry.query.filter(
        AuditEntry.action == "login_failed",
        AuditEntry.username == username,
        AuditEntry.at >= now() - LOCKOUT,
    ).count()


@bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("lookup.index"))
    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        if _recent_failures(username) >= MAX_FAILED_LOGINS:
            flash("Too many failed sign-in attempts. Try again in 15 minutes or ask your administrator.", "error")
            return render_template("login.html", username=username), 429
        user = User.query.filter_by(username=username).first()
        if user and user.active and user.check_password(password):
            session.permanent = True
            login_user(user)
            user.last_login_at = now()
            db.session.commit()
            audit("login", username=user.username)
            return redirect(_safe_next(request.args.get("next")))
        audit("login_failed", "inactive account" if user and not user.active else "", username=username)
        flash("Incorrect username or password.", "error")
        return render_template("login.html", username=username), 401
    return render_template("login.html", username="")


@bp.post("/logout")
@login_required
def logout():
    audit("logout")
    logout_user()
    return redirect(url_for("auth.login"))
