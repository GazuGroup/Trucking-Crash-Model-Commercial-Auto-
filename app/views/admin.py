from datetime import datetime, timedelta

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user

from ..extensions import db
from ..models import (MIN_PASSWORD_LENGTH, ROLES, THRESHOLD_CHOICES, AuditEntry, Setting, User, audit,
                      get_threshold, set_threshold)
from ..services.scoring import THRESHOLD_SENSITIVITY
from . import admin_required

bp = Blueprint("admin", __name__, url_prefix="/admin")

ACTIVITY_PAGE_SIZE = 100


def _other_active_admins(user):
    return User.query.filter(User.role == "admin", User.active.is_(True), User.id != user.id).count()


def _user_or_404(user_id):
    return db.get_or_404(User, user_id)


@bp.get("")
@admin_required
def index():
    return redirect(url_for("admin.users"))


@bp.get("/users")
@admin_required
def users():
    return render_template("admin/users.html", users=User.query.order_by(User.username).all(),
                           roles=ROLES, min_length=MIN_PASSWORD_LENGTH)


@bp.post("/users")
@admin_required
def create_user():
    username = request.form.get("username", "").strip().lower()
    display_name = request.form.get("display_name", "").strip()
    role = request.form.get("role", "viewer")
    password = request.form.get("password", "")
    if not username or not username.replace(".", "").replace("_", "").replace("-", "").isalnum():
        flash("Usernames may contain letters, digits, dots, dashes and underscores.", "error")
    elif User.query.filter_by(username=username).first():
        flash(f"User '{username}' already exists.", "error")
    elif role not in ROLES:
        flash("Choose a valid role.", "error")
    elif len(password) < MIN_PASSWORD_LENGTH:
        flash(f"The temporary password must be at least {MIN_PASSWORD_LENGTH} characters.", "error")
    else:
        user = User(username=username, display_name=display_name or username, role=role)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        audit("user_created", f"{username} ({role})")
        flash(f"Created {role} '{username}'. Share the temporary password with them securely.", "success")
    return redirect(url_for("admin.users"))


@bp.post("/users/<int:user_id>/role")
@admin_required
def change_role(user_id):
    user = _user_or_404(user_id)
    role = request.form.get("role")
    if role not in ROLES:
        flash("Choose a valid role.", "error")
    elif user.role == "admin" and role != "admin" and _other_active_admins(user) == 0:
        flash("At least one active administrator is required.", "error")
    else:
        user.role = role
        db.session.commit()
        audit("role_changed", f"{user.username} -> {role}")
        flash(f"'{user.username}' is now {role}.", "success")
    return redirect(url_for("admin.users"))


@bp.post("/users/<int:user_id>/password")
@admin_required
def reset_password(user_id):
    user = _user_or_404(user_id)
    password = request.form.get("password", "")
    if len(password) < MIN_PASSWORD_LENGTH:
        flash(f"The new password must be at least {MIN_PASSWORD_LENGTH} characters.", "error")
    else:
        user.set_password(password)
        db.session.commit()
        audit("password_reset", user.username)
        flash(f"Password reset for '{user.username}'.", "success")
    return redirect(url_for("admin.users"))


@bp.post("/users/<int:user_id>/active")
@admin_required
def toggle_active(user_id):
    user = _user_or_404(user_id)
    if user.id == current_user.id:
        flash("You cannot deactivate your own account.", "error")
    elif user.active and user.role == "admin" and _other_active_admins(user) == 0:
        flash("At least one active administrator is required.", "error")
    else:
        user.active = not user.active
        db.session.commit()
        state = "activated" if user.active else "deactivated"
        audit("user_" + state, user.username)
        flash(f"'{user.username}' {state}.", "success")
    return redirect(url_for("admin.users"))


@bp.route("/settings", methods=["GET", "POST"])
@admin_required
def settings():
    if request.method == "POST":
        try:
            value = float(request.form.get("threshold", ""))
        except ValueError:
            value = None
        if value not in THRESHOLD_CHOICES:
            flash("Choose one of the listed thresholds.", "error")
        else:
            previous = get_threshold()
            set_threshold(value, current_user.username)
            audit("threshold_changed", f"{previous:.0%} -> {value:.0%}")
            flash(f"Review threshold set to {value:.0%}. It applies to lookups and all lists immediately.", "success")
        return redirect(url_for("admin.settings"))
    return render_template("admin/settings.html", choices=THRESHOLD_CHOICES, sensitivity=THRESHOLD_SENSITIVITY,
                           setting=db.session.get(Setting, "alert_threshold"))


@bp.get("/activity")
@admin_required
def activity():
    args = request.args
    query = AuditEntry.query
    if args.get("user"):
        query = query.filter(AuditEntry.username == args["user"])
    if args.get("action"):
        query = query.filter(AuditEntry.action == args["action"])
    for name, op in (("from", "__ge__"), ("to", "__lt__")):
        if args.get(name):
            try:
                day = datetime.strptime(args[name], "%Y-%m-%d")
            except ValueError:
                continue
            query = query.filter(getattr(AuditEntry.at, op)(day if name == "from" else day + timedelta(days=1)))
    page = query.order_by(AuditEntry.at.desc(), AuditEntry.id.desc()).paginate(
        page=args.get("page", 1, type=int), per_page=ACTIVITY_PAGE_SIZE, error_out=False
    )
    usernames = [u for (u,) in db.session.query(AuditEntry.username).distinct().order_by(AuditEntry.username) if u]
    actions = [a for (a,) in db.session.query(AuditEntry.action).distinct().order_by(AuditEntry.action)]
    return render_template("admin/activity.html", page=page, usernames=usernames, actions=actions, args=args)
