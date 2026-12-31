from celery import Celery
from celery.signals import worker_ready

from .config import queue_url, settings

# The queue is a SQLite file by default (data/queue.db): no Redis or other server to run.
# A job interrupted by a stopped worker is queued again from the database when the worker starts
# (resume_interrupted_jobs), so the queue only has to carry new and resumed jobs.
celery = Celery("tonicbridge", broker=queue_url())
celery.conf.update(
    task_always_eager=settings.celery_eager,
    broker_connection_retry_on_startup=True,
    worker_prefetch_multiplier=1,   # one GPU-heavy job per worker at a time
    task_ignore_result=True,        # job state lives in the database, not the result backend
)


@celery.task(name="pipeline.run")
def run_job(job_id: str) -> None:
    from .pipeline.runner import run_pipeline

    run_pipeline(job_id)


def requeue(job) -> None:
    """Mark a job and its unfinished stages queued again (finished stages and chunks are kept)."""
    job.status, job.error = "queued", None
    for run in job.stages:
        if run.status != "done":
            run.status, run.finished_at, run.confidence = "queued", None, None


def resume_interrupted_jobs() -> list[str]:
    """Jobs left "running" by a worker that stopped mid-job are queued again; they continue from the
    last finished stage, and inside it from the last finished chunk."""
    from sqlalchemy import select

    from .db import SessionLocal, init_db
    from .models import Job

    init_db()
    with SessionLocal() as db:
        jobs = list(db.scalars(select(Job).where(Job.status == "running")))
        for job in jobs:
            requeue(job)
            for run in job.stages:
                if run.status == "queued" and run.started_at is not None:
                    run.message = "Resuming after a restart"
        db.commit()
        ids = [job.id for job in jobs]
    for job_id in ids:
        run_job.delay(job_id)
    return ids


@worker_ready.connect
def _on_worker_ready(**_):
    resume_interrupted_jobs()
