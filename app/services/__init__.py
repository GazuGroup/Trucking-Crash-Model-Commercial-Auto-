import logging
import threading
from dataclasses import dataclass

from flask import current_app

from .data import CarrierData
from .scoring import CrashModel, build_driver_cache, cache_is_current, driver_cache_path, self_check
from .v2_portal import try_load_v2

log = logging.getLogger(__name__)
_lock = threading.Lock()


@dataclass
class Services:
    model: CrashModel
    data: CarrierData
    v2: object | None = None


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
        v2 = try_load_v2(cfg, data) if cfg.get("V2_SCORES_PATH") else None
        if cfg.get("DEFAULT_MODEL") == "v2" and v2 is None:
            log.error(
                "PORTAL_DEFAULT_MODEL is v2 but V2 scores/models are missing at %s",
                cfg.get("V2_SCORES_PATH"),
            )
        app.extensions["portal_services"] = Services(model=model, data=data, v2=v2)
        return app.extensions["portal_services"]


def services():
    return load_services(current_app._get_current_object())
