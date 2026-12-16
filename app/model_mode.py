"""Which scoring model the portal uses for lookup and screening (V1 legacy or V2 small-fleet)."""

import hmac
from hashlib import sha256

from flask import current_app, has_request_context, request

COOKIE_NAME = "portal_model"
MODELS = ("v1", "v2")


def _sign(mode):
    key = current_app.config["SECRET_KEY"].encode()
    return hmac.new(key, mode.encode(), sha256).hexdigest()[:16]


def get_model(req=None):
    if req is None and has_request_context():
        req = request
    if req is not None:
        raw = req.cookies.get(COOKIE_NAME, "")
        if "|" in raw:
            mode, sig = raw.split("|", 1)
            if mode in MODELS and hmac.compare_digest(sig, _sign(mode)):
                return mode
    return current_app.config["DEFAULT_MODEL"]


def set_model(response, mode):
    if mode not in MODELS:
        mode = current_app.config["DEFAULT_MODEL"]
    response.set_cookie(
        COOKIE_NAME,
        f"{mode}|{_sign(mode)}",
        max_age=60 * 60 * 24 * 365,
        httponly=True,
        samesite="Lax",
    )
    return response