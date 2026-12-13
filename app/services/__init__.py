import logging
import threading
from dataclasses import dataclass

from flask import current_app

from .data import CarrierData
from .scoring import CrashModel, build_driver_cache, cache_is_current, driver_cache_path, self_check

log = logging.getLogger(__name__)
_lock = threading.Lock()


@dataclass
class Services:
    model: CrashModel
    data: CarrierData


def load_services(app):
    """Load the model and data once per process; builds the contribution cache when it is missing or stale."""
    with _lock:
        if "portal_services" in app.extensions:
            return app.extensions["portal_services"]
        cfg = app.config
        model = CrashModel(cfg["MODEL_DIR"])
        cache = driver_cache_path(cfg["CACHE_DIR"])
        features = cfg["DATA_DIR"] / "features_2025_for_2026.parquet"
        if not cache_is_current(cache, model, features):
            build_driver_cache(model, features, cache)
        data = CarrierData(cfg["DATA_DIR"], cache)
        difference = self_check(model, data.con)
        log.info("Loaded %s scored carriers; model self-check max difference %.2e", f"{data.scored_count:,}", difference)
        app.extensions["portal_services"] = Services(model=model, data=data)
        return app.extensions["portal_services"]


def services():
    return load_services(current_app._get_current_object())
