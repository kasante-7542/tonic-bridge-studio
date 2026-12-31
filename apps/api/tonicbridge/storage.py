"""File storage for uploads and pipeline outputs. Local disk now; MinIO/S3 later behind the same functions."""

import shutil
from pathlib import Path

from .config import settings


def job_dir(job_id: str) -> Path:
    d = settings.data_dir / "jobs" / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def stage_dir(job_id: str, stage: str) -> Path:
    d = job_dir(job_id) / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


def delete_job_files(job_id: str) -> None:
    shutil.rmtree(settings.data_dir / "jobs" / job_id, ignore_errors=True)
