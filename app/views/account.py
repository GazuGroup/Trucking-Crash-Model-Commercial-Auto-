from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from ..extensions import db
from ..models import MIN_PASSWORD_LENGTH, audit

bp = Blueprint("account", __name__, url_prefix="/account")


@bp.route("/password", methods=["GET", "POST"])
@login_required
def password():
    if request.method == "POST":
        current = request.form.get("current_password", "")
        new = request.form.get("new_password", "")
        confirm = request.form.get("confirm_password", "")
        if not current_user.check_password(current):
            flash("Your current password is incorrect.", "error")
        elif len(new) < MIN_PASSWORD_LENGTH:
            flash(f"The new password must be at least {MIN_PASSWORD_LENGTH} characters.", "error")
        elif new != confirm:
            flash("The new passwords do not match.", "error")
        else:
            current_user.set_password(new)
            db.session.commit()
            audit("password_changed", "own password")
            flash("Your password has been changed.", "success")
            return redirect(url_for("lookup.index"))
    return render_template("account_password.html", min_length=MIN_PASSWORD_LENGTH)
