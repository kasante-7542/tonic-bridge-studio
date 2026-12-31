"""Browser-friendly copies of audio artifacts: a compressed preview for the mixer and waveform peaks.

A 12-minute stereo WAV is ~127 MB; the browser mixer would download and decode seven of them. Instead it
gets an AAC preview (~10x smaller) and a precomputed peaks JSON, so it never scans millions of samples on
the main thread. The WAVs stay the download format. Both files sit next to the artifact and are made in
the background by the worker after each stage, or on first request by the API for older jobs.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

log = logging.getLogger(__name__)

PEAK_BUCKETS = 2000
_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="media")
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _low_priority() -> None:
    os.nice(10)  # in the worker, encoding must not slow the CPU lane separating the next stage


def _tag() -> str:
    return f"{os.getpid()}-{threading.get_ident()}"


def preview_path(wav: Path) -> Path:
    return wav.with_name(wav.stem + ".preview.m4a")


def peaks_path(wav: Path) -> Path:
    return wav.with_name(wav.stem + ".peaks.json")


def _lock(path: Path) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(str(path), threading.Lock())


def make_preview(wav: Path) -> Path:
    """AAC in MP4 (plays and decodes in every browser), mono kept mono. ~1.2 MB per minute in stereo."""
    import soundfile as sf

    out = preview_path(wav)
    with _lock(out):
        if out.exists():
            return out
        channels = sf.info(str(wav)).channels
        tmp = out.with_name(f"{out.stem}.{_tag()}.part.m4a")  # worker and API may both make it: own temp files
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(wav), "-c:a", "aac",
             "-b:a", "160k" if channels > 1 else "96k", "-movflags", "+faststart", str(tmp)],
            check=True,
            preexec_fn=_low_priority if os.name == "posix" else None,
        )
        tmp.replace(out)
    return out


def compute_peaks(wav: Path, buckets: int = PEAK_BUCKETS) -> dict:
    """Max |amplitude| per bucket, streamed in blocks (a 12-minute stem is never fully in memory)."""
    import numpy as np
    import soundfile as sf

    info = sf.info(str(wav))
    frames = info.frames
    if frames == 0:
        return {"duration": 0.0, "peaks": []}
    n = max(1, min(buckets, frames))
    size = frames / n
    peaks = np.zeros(n, dtype=np.float32)
    pos = 0
    for block in sf.blocks(str(wav), blocksize=1 << 18, dtype="float32", always_2d=True):
        amp = np.abs(block).max(axis=1)
        idx = np.minimum(((pos + np.arange(len(amp))) / size).astype(np.int64), n - 1)
        starts = np.concatenate(([0], np.flatnonzero(np.diff(idx)) + 1))  # idx is sorted: one run per bucket
        b = idx[starts]
        peaks[b] = np.maximum(peaks[b], np.maximum.reduceat(amp, starts))
        pos += len(amp)
    return {"duration": frames / info.samplerate, "peaks": [round(float(p), 4) for p in peaks]}


def make_peaks(wav: Path) -> Path:
    out = peaks_path(wav)
    with _lock(out):
        if not out.exists():
            tmp = out.with_name(f"{out.stem}.{_tag()}.part.json")
            tmp.write_text(json.dumps(compute_peaks(wav), separators=(",", ":")))
            tmp.replace(out)
    return out


def _prepare(wav: Path) -> None:
    try:
        make_peaks(wav)
        make_preview(wav)
    except Exception:  # the API makes them on demand if this failed
        log.exception("could not make browser copies of %s", wav)


def prepare_async(paths: list[Path]) -> list[Future]:
    """Make previews and peaks in background threads (ffmpeg on CPU while the next stage uses the GPU)."""
    return [_pool.submit(_prepare, p) for p in paths if p.suffix.lower() == ".wav" and p.exists()]
