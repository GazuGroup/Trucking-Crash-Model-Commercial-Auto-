import logging
import math
from datetime import datetime

import click
from dotenv import load_dotenv
from flask import Flask, render_template

from .config import BASE_DIR, Config
from .extensions import csrf, db, login_manager
from .models import MIN_PASSWORD_LENGTH, ROLES, User, audit, get_threshold

CAVEAT = "Experimental FMCSA crash-occurrence model — not for live underwriting or pricing."
V2_REVIEW_RULE = "Review alert when risk percentile is in the top 10% of the eligible small-fleet population (percentile at or above 90)."


def create_app(overrides=None):
    load_dotenv(BASE_DIR / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    app = Flask(__name__)
    app.config.from_object(Config())
    app.config.update(overrides or {})
    for folder in (app.config["INSTANCE_DIR"], app.config["JOBS_DIR"], app.config["CACHE_DIR"]):
        folder.mkdir(parents=True, exist_ok=True)

    db.init_app(app)
    csrf.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view = "auth.login"
    login_manager.login_message = None
    login_manager.session_protection = "strong"

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, int(user_id))

    from .views import account, admin, auth, lookup, screening

    for module in (auth, account, lookup, screening, admin):
        app.register_blueprint(module.bp)

    @app.context_processor
    def portal_context():
        from flask import has_request_context

        from .model_mode import get_model
        from .services import services

        portal_model = get_model() if has_request_context() else app.config["DEFAULT_MODEL"]
        loaded = services()
        ctx = {
            "org_name": app.config["ORG_NAME"],
            "caveat": CAVEAT,
            "crashes_through": loaded.data.crashes_through,
            "threshold": get_threshold(),
            "portal_model": portal_model,
            "is_v2": portal_model == "v2",
            "v2_review_rule": V2_REVIEW_RULE,
            "v2_available": loaded.v2 is not None,
            "prediction_year": app.config["PREDICTION_YEAR"],
        }
        if loaded.v2 is not None:
            ctx["v2_scores_through"] = loaded.v2.scores_date
        return ctx

    @app.template_filter("pct")
    def pct(value, digits=1):
        return "—" if value is None else f"{value * 100:.{digits}f}%"

    @app.template_filter("prob")
    def prob(value):
        """Probabilities are truncated so a value just under a band edge never displays as the edge."""
        return "—" if value is None else f"{math.floor(value * 1000) / 10:.1f}%"

    @app.template_filter("num")
    def num(value):
        return "—" if value is None else f"{int(round(value)):,}"

    @app.template_filter("percentile")
    def percentile(value):
        return "—" if value is None else f"{float(value):.1f}"

    @app.template_filter("when")
    def when(value):
        return value.strftime("%b %d, %Y %H:%M") if isinstance(value, datetime) else ""

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:",
        )
        return response

    for code in (403, 404, 413):
        app.register_error_handler(code, lambda error, code=code: (render_template("error.html", code=code), code))

    with app.app_context():
        db.create_all()
        from sqlalchemy import inspect, text

        if "screening_job" in inspect(db.engine).get_table_names():
            names = {column["name"] for column in inspect(db.engine).get_columns("screening_job")}
            if "model" not in names:
                db.session.execute(text("ALTER TABLE screening_job ADD COLUMN model VARCHAR(8) NOT NULL DEFAULT 'v1'"))
                db.session.commit()

    register_cli(app)
    return app


def register_cli(app):
    @app.cli.command("create-admin")
    @click.option("--username", prompt=True)
    @click.option("--name", "display_name", prompt="Display name")
    @click.option("--password", prompt=True, hide_input=True, confirmation_prompt=True)
    def create_admin(username, display_name, password):
        """Create an administrator account (the portal has no self sign-up)."""
        username = username.strip().lower()
        if len(password) < MIN_PASSWORD_LENGTH:
            raise click.ClickException(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
        if User.query.filter_by(username=username).first():
            raise click.ClickException(f"User '{username}' already exists.")
        user = User(username=username, display_name=display_name.strip(), role=ROLES[0])
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        audit("user_created", f"{username} (admin) via command line", username="system")
        click.echo(f"Created admin '{username}'.")

    @app.cli.command("build-cache")
    def build_cache():
        """Rebuild the driver contribution cache and check the model against stored predictions."""
        from .services import load_services
        from .services.scoring import driver_cache_path

        driver_cache_path(app.config["CACHE_DIR"]).unlink(missing_ok=True)
        loaded = load_services(app)
        click.echo(f"Cache ready for {loaded.data.scored_count:,} carriers.")
