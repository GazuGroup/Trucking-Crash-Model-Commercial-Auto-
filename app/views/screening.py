import io
from datetime import datetime
from pathlib import Path

from flask import (Blueprint, Response, abort, current_app, flash, jsonify, redirect, render_template, request,
                   url_for)
from flask_login import current_user, login_required

from ..extensions import db
from ..model_mode import get_model
from ..models import ScreeningJob, audit, get_threshold
from ..services import screening as svc
from ..services import screening_v2 as svc2
from ..services import services

bp = Blueprint("screening", __name__, url_prefix="/screening")

TEMPLATE_CSV = "USDOT,Your reference\n2909719,Example A\n299073,Example B\n"


def _job_module(job):
    return svc2 if job.model == "v2" else svc


def _job_or_404(job_id):
    job = db.session.get(ScreeningJob, job_id)
    if job is None or (job.user_id != current_user.id and not current_user.is_admin):
        abort(404)
    if not svc.result_path(current_app.config["JOBS_DIR"], job.id).exists():
        abort(404)
    return job


def _recent_jobs():
    return (ScreeningJob.query.filter_by(user_id=current_user.id)
            .order_by(ScreeningJob.created_at.desc()).limit(10).all())


@bp.get("")
@login_required
def index():
    return render_template("screening.html", recent=_recent_jobs(),
                           max_rows=current_app.config["MAX_UPLOAD_ROWS"])


@bp.post("")
@login_required
def create():
    max_rows = current_app.config["MAX_UPLOAD_ROWS"]
    model = get_model()
    upload = request.files.get("file")
    try:
        if upload and upload.filename:
            if not upload.filename.lower().endswith((".csv", ".txt")):
                raise svc.InputError("Upload a .csv file.")
            frame, dot_column = svc.read_upload(upload.read(), max_rows)
            name, first_row = Path(upload.filename).name[:255], 2
        else:
            frame, dot_column = svc.read_pasted(request.form.get("dots", ""), max_rows)
            name, first_row = f"Pasted list {datetime.now():%b %d %H:%M}", 1
        if model == "v2":
            v2 = services().v2
            if v2 is None:
                raise svc.InputError("V2 scoring is not available on this server.")
            job_id, counts = svc2.run_job(v2, frame, dot_column, first_row, current_app.config["JOBS_DIR"])
        else:
            job_id, counts = svc.run_job(services().data, frame, dot_column, first_row, current_app.config["JOBS_DIR"])
    except svc.InputError as error:
        flash(str(error), "error")
        return render_template("screening.html", recent=_recent_jobs(), max_rows=max_rows,
                               pasted=request.form.get("dots", "")), 400
    job = ScreeningJob(id=job_id, user_id=current_user.id, name=name, model=model, **counts)
    db.session.add(job)
    db.session.commit()
    audit("screening", f"{name} ({model}): {counts['total_rows']:,} rows, {counts['scored_rows']:,} scored")
    return redirect(url_for("screening.job", job_id=job_id))


@bp.get("/<job_id>")
@login_required
def job(job_id):
    job = _job_or_404(job_id)
    path = svc.result_path(current_app.config["JOBS_DIR"], job.id)
    module = _job_module(job)
    threshold = None if job.model == "v2" else get_threshold()
    return render_template("screening_job.html", job=job, summary=module.summary(path, threshold))


@bp.get("/<job_id>/rows")
@login_required
def rows(job_id):
    job = _job_or_404(job_id)
    args = request.args
    module = _job_module(job)
    threshold = None if job.model == "v2" else get_threshold()
    result = module.query_rows(
        svc.result_path(current_app.config["JOBS_DIR"], job.id), threshold,
        page=args.get("page", 1, type=int), per_page=args.get("per_page", 25, type=int),
        sort=args.get("sort", "probability"), direction=args.get("dir", "desc"),
        search=args.get("q", ""), category=args.get("category", ""), alert=args.get("alert", ""),
    )
    return jsonify(result)


def _csv_response(frame, filename, first_line=None):
    buffer = io.StringIO()
    if first_line:
        buffer.write(first_line + "\n")
    frame.to_csv(buffer, index=False)
    return Response(
        "\ufeff" + buffer.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _stem(job):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(job.name).stem)[:60] or "list"


@bp.get("/<job_id>/export.csv")
@login_required
def export(job_id):
    from .. import CAVEAT, V2_REVIEW_RULE

    job = _job_or_404(job_id)
    module = _job_module(job)
    threshold = None if job.model == "v2" else get_threshold()
    frame = module.export_frame(svc.result_path(current_app.config["JOBS_DIR"], job.id), threshold)
    audit("export", f"{job.name}: {len(frame):,} rows")
    if job.model == "v2":
        note = (f'"{CAVEAT} {V2_REVIEW_RULE} '
                f'Exported {datetime.now():%Y-%m-%d %H:%M} by {current_user.username}."')
    else:
        note = (f'"{CAVEAT} Review alert = estimated chance >= {threshold:.0%}. '
                f'Exported {datetime.now():%Y-%m-%d %H:%M} by {current_user.username}."')
    return _csv_response(frame, f"{_stem(job)}_scored.csv", note)


@bp.get("/<job_id>/issues.csv")
@login_required
def issues(job_id):
    job = _job_or_404(job_id)
    module = _job_module(job)
    frame = module.issues_frame(svc.issues_path(current_app.config["JOBS_DIR"], job.id))
    return _csv_response(frame, f"{_stem(job)}_issues.csv")


@bp.get("/template.csv")
@login_required
def template():
    return Response(TEMPLATE_CSV, mimetype="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="usdot_list_template.csv"'})