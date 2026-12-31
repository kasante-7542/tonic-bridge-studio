import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import __doc__ as _doc
from . import media, registry
from .config import settings
from .db import SessionLocal, get_session, init_db
from .models import Artifact, Job, StageRun
from .pipeline import pipeline_for
from .schemas import ArtifactOut, Health, JobDetail, JobOut, ModelEntryOut
from .storage import delete_job_files, job_dir

VERSION = "0.1.0"
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg"}
FINAL_STATES = {"done", "failed", "cancelled"}
# An artifact's id names one file that never changes (a re-run makes new artifacts), so browsers may keep it.
IMMUTABLE = {"Cache-Control": "private, max-age=31536000, immutable"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="TonicBridge BGV Studio API", version=VERSION, description=_doc, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"]
)


def _get_job(db: Session, job_id: str) -> Job:
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return job


@app.get("/health", response_model=Health)
def health() -> Health:
    return Health(status="ok", version=VERSION)


@app.post("/jobs", response_model=JobOut, status_code=201)
async def create_job(
    file: UploadFile = File(...),
    consent_training: bool = Form(False),
    arrangement: Literal["backing", "choir"] = Form("backing", description="Split the backing stack or all choir vocals"),
    quality: str = Form("fast", description='"fast" (default) or "best": best is about 2x slower on lead/backing'),
    preview_start: float | None = Form(None, ge=0, description="Process only part of the song: start, seconds"),
    preview_length: float | None = Form(None, ge=5, le=600, description="…and its length in seconds"),
    db: Session = Depends(get_session),
) -> Job:
    name = Path(file.filename or "upload").name
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(415, f"Unsupported file type {ext or '(none)'}; use {', '.join(sorted(ALLOWED_EXTENSIONS))}")
    if quality not in ("fast", "best"):
        raise HTTPException(422, 'quality must be "fast" or "best"')
    options: dict = {"quality": quality, "arrangement": arrangement}
    if preview_length:
        options.update(preview_start=preview_start or 0.0, preview_length=preview_length)

    job = Job(filename=name, input_path="", consent_training=consent_training, options=options)
    db.add(job)
    db.flush()  # assigns job.id

    dest = job_dir(job.id) / "input" / f"source{ext}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    limit, size = settings.max_upload_mb * 1024 * 1024, 0
    with dest.open("wb") as out:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > limit:
                out.close()
                delete_job_files(job.id)
                db.rollback()
                raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
            out.write(chunk)
    if size == 0:
        delete_job_files(job.id)
        db.rollback()
        raise HTTPException(400, "Empty file")

    job.input_path = str(dest)
    for pos, stage in enumerate(pipeline_for(options)):
        db.add(StageRun(job_id=job.id, position=pos, name=stage.name, label=stage.label))
    db.commit()

    from .celery_app import run_job

    try:
        run_job.delay(job.id)
    except Exception as exc:  # broker unreachable
        job.status, job.error = "failed", f"Could not queue job: {exc}"
        db.commit()
        raise HTTPException(503, "Job queue unavailable — could not open the queue in the data folder") from exc

    db.refresh(job)
    return job


@app.get("/jobs", response_model=list[JobOut])
def list_jobs(db: Session = Depends(get_session)) -> list[Job]:
    return list(db.scalars(select(Job).order_by(Job.created_at.desc()).limit(100)))


@app.get("/jobs/{job_id}", response_model=JobDetail)
def get_job(job_id: str, db: Session = Depends(get_session)) -> Job:
    return _get_job(db, job_id)


@app.get("/jobs/{job_id}/events")
async def job_events(job_id: str, request: Request) -> StreamingResponse:
    """Server-Sent Events: the job's full state every time it changes, until it finishes."""
    with SessionLocal() as db:
        _get_job(db, job_id)

    async def stream():
        last = None
        while not await request.is_disconnected():
            with SessionLocal() as db:
                job = db.get(Job, job_id)
                if job is None:
                    yield "event: deleted\ndata: {}\n\n"
                    return
                payload = JobDetail.model_validate(job).model_dump_json()
                # a cancelled job is final once the worker has noticed and stopped its stage
                final = job.status in FINAL_STATES and not any(r.status == "running" for r in job.stages)
            if payload != last:
                yield f"data: {payload}\n\n"
                last = payload
            if final:
                return
            await asyncio.sleep(0.5)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/jobs/{job_id}/cancel", response_model=JobOut)
def cancel_job(job_id: str, db: Session = Depends(get_session)) -> Job:
    """Stop a queued or running job. The worker stops within seconds; finished work is kept for resume."""
    job = _get_job(db, job_id)
    if job.status not in ("queued", "running"):
        raise HTTPException(409, f"Job is {job.status}; only queued or running jobs can be cancelled")
    job.status = "cancelled"
    for run in job.stages:
        if run.status == "queued":
            run.status = "cancelled"
    db.commit()
    return job


@app.post("/jobs/{job_id}/resume", response_model=JobOut)
def resume_job(job_id: str, db: Session = Depends(get_session)) -> Job:
    """Run a cancelled or failed job again, continuing from the last finished stage and chunk."""
    job = _get_job(db, job_id)
    if job.status not in ("cancelled", "failed"):
        raise HTTPException(409, f"Job is {job.status}; only cancelled or failed jobs can be resumed")
    from .celery_app import requeue, run_job

    requeue(job)
    db.commit()
    try:
        run_job.delay(job.id)
    except Exception as exc:
        job.status, job.error = "failed", f"Could not queue job: {exc}"
        db.commit()
        raise HTTPException(503, "Job queue unavailable — could not open the queue in the data folder") from exc
    db.refresh(job)
    return job


@app.get("/jobs/{job_id}/parts", response_model=list[ArtifactOut])
def job_parts(job_id: str, db: Session = Depends(get_session)) -> list[Artifact]:
    job = _get_job(db, job_id)
    return [a for a in job.artifacts if a.stage in {"lead_backing", "harmonies"}]


@app.get("/artifacts/{artifact_id}/file")
def artifact_file(artifact_id: str, db: Session = Depends(get_session)) -> FileResponse:
    art = _get_artifact(db, artifact_id)
    types = {"audio": "audio/wav", "midi": "audio/midi", "musicxml": "application/vnd.recordare.musicxml+xml"}
    return FileResponse(art.path, media_type=types.get(art.kind, "application/octet-stream"),
                        filename=f"{art.role}{Path(art.path).suffix}", headers=IMMUTABLE)


@app.get("/artifacts/{artifact_id}/preview")
def artifact_preview(artifact_id: str, db: Session = Depends(get_session)) -> FileResponse:
    """Compressed AAC copy of an audio artifact for in-browser playback (~10x smaller than the WAV)."""
    art = _get_artifact(db, artifact_id, audio=True)
    return FileResponse(media.make_preview(Path(art.path)), media_type="audio/mp4", headers=IMMUTABLE)


@app.get("/artifacts/{artifact_id}/peaks")
def artifact_peaks(artifact_id: str, db: Session = Depends(get_session)) -> FileResponse:
    """Waveform overview: {duration, peaks[2000]} with max |amplitude| per bucket."""
    art = _get_artifact(db, artifact_id, audio=True)
    return FileResponse(media.make_peaks(Path(art.path)), media_type="application/json", headers=IMMUTABLE)


def _get_artifact(db: Session, artifact_id: str, audio: bool = False) -> Artifact:
    art = db.get(Artifact, artifact_id)
    if art is None or not Path(art.path).is_file() or (audio and art.kind != "audio"):
        raise HTTPException(404, "Artifact not found")
    return art


@app.delete("/jobs/{job_id}", status_code=204)
def delete_job(job_id: str, db: Session = Depends(get_session)) -> None:
    """Deletion control: removes the job, its upload and every output."""
    job = _get_job(db, job_id)
    db.delete(job)
    db.commit()
    delete_job_files(job_id)


@app.get("/models", response_model=list[ModelEntryOut])
def list_models() -> list[ModelEntryOut]:
    return [ModelEntryOut(**e.model_dump()) for e in registry.load_registry().values()]


def export_openapi() -> None:
    """Print the OpenAPI schema (used to generate the TypeScript client)."""
    print(json.dumps(app.openapi(), indent=2))


if __name__ == "__main__":
    export_openapi()
