from flask import Blueprint, redirect, render_template, request, url_for
from flask_login import login_required

from ..model_mode import get_model, set_model
from ..models import audit, get_threshold
from ..services import services
from ..services.scoring import category_for, drivers_for
from ..services.screening import parse_dot

bp = Blueprint("lookup", __name__)


def safety_record(score):
    def oos(kind):
        if score[f"{kind}_oos_missing"] == 1:
            return f"Not available (no eligible {kind} inspection)"
        return f"{score[f'{kind}_oos_rate']:.1%}"

    return [
        ("Inspections", f"{int(score['inspections_2025']):,}"),
        ("Vehicle inspections (levels 1, 2, 5, 6)", f"{int(score['vehicle_inspections']):,}"),
        ("Driver inspections (levels 1, 2, 3, 6)", f"{int(score['driver_inspections']):,}"),
        ("Vehicle violations", f"{int(score['vehicle_violations']):,}"),
        ("Driver violations", f"{int(score['driver_violations']):,}"),
        ("Vehicle out-of-service rate", oos("vehicle")),
        ("Driver out-of-service rate", oos("driver")),
        ("Recorded crashes", f"{int(score['crashes_2025']):,}"),
    ]


def carrier_detail_v1(dot_id):
    info = services().data.carrier(dot_id)
    if info["census"] is None and info["score"] is None:
        return None
    detail = {"dot_id": dot_id, "census": info["census"], "scored": info["score"] is not None, "model": "v1"}
    score = info["score"]
    if score is not None:
        threshold = get_threshold()
        detail.update(
            probability=score["probability"],
            category=category_for(score["probability"]),
            alert=score["probability"] >= threshold,
            drivers=drivers_for(score),
            record=safety_record(score),
            crashes_2026_ytd=int(score["crashes_2026_ytd"]),
        )
    return detail


def carrier_detail(dot_id, model=None):
    model = model or get_model()
    if model == "v2":
        v2 = services().v2
        if v2 is None:
            return {"dot_id": dot_id, "model": "v2", "v2_unavailable": True}
        detail = v2.carrier_detail(dot_id)
        if detail is None:
            return None
        detail["model"] = "v2"
        return detail
    return carrier_detail_v1(dot_id)


def _not_found_message(dot_id, model):
    if model == "v2":
        return f"USDOT {dot_id} is not in the FMCSA census extract."
    return f"USDOT {dot_id} is not in the FMCSA census extract or the scored cohort."


@bp.get("/model/<mode>")
@login_required
def set_portal_model(mode):
    next_url = request.args.get("next") or url_for("lookup.index")
    if not next_url.startswith("/"):
        next_url = url_for("lookup.index")
    if mode not in ("v1", "v2"):
        return redirect(next_url)
    response = redirect(next_url)
    return set_model(response, mode)


@bp.get("/")
@login_required
def index():
    query = request.args.get("dot", "").strip()
    model = get_model()
    detail = error = None
    if query:
        dot_id = parse_dot(query)
        if dot_id is None:
            error = "Enter a USDOT number: digits only, up to 8 digits."
        else:
            detail = carrier_detail(dot_id, model)
            audit("lookup", f"USDOT {dot_id} ({model})" + ("" if detail else " (not found)"))
            if detail and detail.get("v2_unavailable"):
                error = "V2 scoring is not available on this server (missing scores or model files)."
                detail = None
            elif detail is None:
                error = _not_found_message(dot_id, model)
    return render_template("lookup.html", query=query, detail=detail, error=error)


@bp.get("/carrier/<int:dot_id>/panel")
@login_required
def panel(dot_id):
    model = get_model()
    detail = carrier_detail(dot_id, model)
    audit("lookup", f"USDOT {dot_id} (from list, {model})")
    if detail is None or detail.get("v2_unavailable"):
        return render_template("_not_found.html", dot_id=dot_id), 404
    return render_template("_carrier_detail.html", detail=detail, in_panel=True)