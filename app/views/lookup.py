from flask import Blueprint, render_template, request
from flask_login import login_required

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


def carrier_detail(dot_id):
    """Everything the carrier detail template needs for one USDOT number, or None if unknown."""
    info = services().data.carrier(dot_id)
    if info["census"] is None and info["score"] is None:
        return None
    detail = {"dot_id": dot_id, "census": info["census"], "scored": info["score"] is not None}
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


@bp.get("/")
@login_required
def index():
    query = request.args.get("dot", "").strip()
    detail = error = None
    if query:
        dot_id = parse_dot(query)
        if dot_id is None:
            error = "Enter a USDOT number: digits only, up to 8 digits."
        else:
            detail = carrier_detail(dot_id)
            audit("lookup", f"USDOT {dot_id}" + ("" if detail else " (not found)"))
            if detail is None:
                error = f"USDOT {dot_id} is not in the FMCSA census extract or the scored cohort."
    return render_template("lookup.html", query=query, detail=detail, error=error)


@bp.get("/carrier/<int:dot_id>/panel")
@login_required
def panel(dot_id):
    detail = carrier_detail(dot_id)
    audit("lookup", f"USDOT {dot_id} (from list)")
    if detail is None:
        return render_template("_not_found.html", dot_id=dot_id), 404
    return render_template("_carrier_detail.html", detail=detail, in_panel=True)
