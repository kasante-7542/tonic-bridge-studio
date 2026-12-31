"""Model registry & licence gate: no checkpoint runs unless the registry allows it."""

import hashlib
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

from .config import settings


class Licence(BaseModel):
    code: str
    weights: str
    data: str


class ModelEntry(BaseModel):
    id: str
    stage: str
    name: str
    source: str
    filename: str | None = None
    config: str | None = None
    runner: str
    stems: dict[str, str] = {}  # model stem name (lower-case) -> TonicBridge role
    params: dict[str, float | int | str] = {}  # inference overrides passed to the runner (e.g. overlap)
    sha256: str | None = None
    status: str  # allowed | dev_only | benchmark | blocked
    licence: Licence
    notes: str = ""


class ModelNotAllowed(Exception):
    pass


class ChecksumMismatch(Exception):
    pass


@lru_cache
def load_registry(path: Path | None = None) -> dict[str, ModelEntry]:
    raw = yaml.safe_load((path or settings.registry_path).read_text())
    entries = [ModelEntry(**m) for m in raw["models"]]
    return {e.id: e for e in entries}


def require(model_id: str, *, allow_dev_only: bool | None = None) -> ModelEntry:
    """Return the entry if the product pipeline may run this model, else raise ModelNotAllowed."""
    allow_dev_only = settings.allow_dev_only_models if allow_dev_only is None else allow_dev_only
    entry = load_registry().get(model_id)
    if entry is None:
        raise ModelNotAllowed(f"{model_id!r} is not in the model registry")
    if entry.status == "allowed":
        return entry
    if entry.status == "dev_only" and allow_dev_only:
        return entry
    raise ModelNotAllowed(f"{model_id!r} has status {entry.status!r} and may not run here")


_verified: set[tuple[str, int, int, str]] = set()  # (path, size, mtime_ns, sha256) already checked


def verify_file(entry: ModelEntry, path: Path) -> None:
    """Check a downloaded checkpoint against its pinned sha256 (when one is recorded).

    Hashing a 913 MB checkpoint takes seconds and models load several times per job, so a file is hashed
    once per process and re-hashed only if its size or modification time changes.
    """
    if entry.sha256 is None:
        return
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns, entry.sha256)
    if key in _verified:
        return
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != entry.sha256:
        raise ChecksumMismatch(f"{path.name}: sha256 does not match the registry pin for {entry.id}")
    _verified.add(key)
