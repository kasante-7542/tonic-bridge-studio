"""Runs the pipeline for one job, recording status, confidence and provenance after every stage."""

import logging
import traceback
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select, update

from ..db import SessionLocal
from ..models import Artifact, Job, StageRun
from .. import media
from ..separation import Cancelled
from ..storage import stage_dir
from .stage import StageContext
from .stages import pipeline_for

log = logging.getLogger(__name__)


def _now():
    return datetime.now(timezone.utc)


def run_pipeline(job_id: str) -> None:
    try:
        _run(job_id)
    except Exception as exc:  # anything outside a stage (e.g. saving results) must still fail the job
        log.exception("pipeline crashed for job %s", job_id)
        with SessionLocal() as db:
            job = db.get(Job, job_id)
            if job is not None and job.status not in ("done", "failed", "cancelled"):
                job.status, job.error = "failed", f"Internal error: {type(exc).__name__}: {exc}"[:2000]
                for run in job.stages:
                    if run.status == "running":
                        run.status, run.finished_at, run.message = "failed", _now(), "Internal error"
                db.commit()
    finally:
        _release_models()


def _fail_stage(db, job: Job, run: StageRun, label: str, exc: Exception) -> None:
    db.rollback()
    run.status, run.finished_at = "failed", _now()
    run.message = f"{type(exc).__name__}: {exc}"[:2000]
    run.provenance = {"traceback": traceback.format_exc(limit=3)}
    job.status, job.error, job.current_stage = "failed", f"{label}: {exc}"[:2000], run.name
    db.commit()


def claim(job_id: str) -> bool:
    """Atomically move a queued job to running. False if it is gone, finished, cancelled or already taken,
    so a duplicate delivery of the same task (e.g. after a worker restart) does nothing."""
    with SessionLocal() as db:
        res = db.execute(update(Job).where(Job.id == job_id, Job.status == "queued").values(status="running"))
        db.commit()
        return res.rowcount == 1


def is_cancelled(job_id: str) -> bool:
    """True once the user cancelled the job, or deleted it (then there is nothing left to work for)."""
    with SessionLocal() as db:
        return db.scalar(select(Job.status).where(Job.id == job_id)) in ("cancelled", None)


def _run(job_id: str) -> None:
    if not claim(job_id):
        log.info("job %s is not queued; skipping", job_id)
        return
    with SessionLocal() as db:
        job = db.get(Job, job_id)
        available: dict[str, Path] = {"source": Path(job.input_path)}
        runs = {r.name: r for r in job.stages}
        finished = {r.name for r in job.stages if r.status == "done"}
        for art in job.artifacts:  # resuming: outputs of stages that already finished
            if art.stage in finished:
                available[art.role] = Path(art.path)

        pipeline = pipeline_for(job.options or {})
        for i, stage in enumerate(pipeline):
            run = runs[stage.name]
            if run.status == "done":
                continue
            if is_cancelled(job_id):
                _cancel_stage(db, job, run)
                return
            for art in [a for a in job.artifacts if a.stage == stage.name]:  # left by an interrupted attempt
                db.delete(art)
            job.current_stage, run.status, run.started_at = stage.name, "running", _now()
            run.finished_at, run.message = None, None
            job.progress = i / len(pipeline)
            db.commit()

            def report(msg: str, frac: float | None = None, run=run, i=i) -> None:
                run.message = msg
                if frac is not None:
                    job.progress = (i + min(max(frac, 0.0), 1.0)) / len(pipeline)
                db.commit()

            ctx = StageContext(job_id, stage_dir(job_id, stage.name), dict(available), report,
                               lambda: is_cancelled(job_id), dict(job.options or {}))
            try:
                out = stage.run(ctx)
                for role, path in out.artifacts.items():
                    db.add(Artifact(job_id=job_id, stage=stage.name, kind=out.kind, role=role,
                                    path=str(path), provenance=out.provenance))
                run.status, run.finished_at = "done", _now()
                run.confidence, run.provenance, run.message = out.confidence, out.provenance, out.message
                job.progress = (i + 1) / len(pipeline)
                db.commit()
                if out.kind == "audio":
                    media.prepare_async(list(out.artifacts.values()))
            except Cancelled:
                _cancel_stage(db, job, run)
                return
            except Exception as exc:  # stage failure (or failure saving its results) fails the job
                log.exception("stage %s failed for job %s", stage.name, job_id)
                _fail_stage(db, job, run, stage.label, exc)
                return
            available.update(out.artifacts)

        db.refresh(job)
        if job.status == "cancelled":  # cancelled while the last stage was saving
            return
        job.status, job.current_stage = "done", None
        db.commit()


def _cancel_stage(db, job: Job, run: StageRun) -> None:
    db.rollback()
    if db.get(Job, job.id) is None:  # deleted while running: its rows and files are already gone
        log.info("job %s was deleted while running; stopped", job.id)
        return
    run.status, run.finished_at, run.message = "cancelled", _now(), "Cancelled — finished chunks are kept for Resume"
    job.current_stage = run.name
    db.commit()


def _release_models() -> None:
    """Free GPU memory between jobs, so an idle worker does not hold VRAM other programs (and the next
    model) need. Reloading costs about a minute per model, small next to a job."""
    from .. import harmony, separation

    separation.unload()
    harmony.unload()
