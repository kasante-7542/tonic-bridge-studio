"""Cheap measurements on stems, used for messages, confidence hints and silence detection."""

import math
from pathlib import Path

SILENT_DBFS = -50.0  # below this a stem is treated as empty
FLOOR_DBFS = -120.0  # digital silence is reported as this (JSON/Postgres cannot store -inf)


def rms_dbfs(path: Path, block: int = 1 << 16) -> float:
    import numpy as np
    import soundfile as sf

    total, count = 0.0, 0
    for chunk in sf.blocks(str(path), blocksize=block, dtype="float32", always_2d=True):
        total += float(np.square(chunk, dtype=np.float64).sum())
        count += chunk.size
    if count == 0 or total == 0:
        return FLOOR_DBFS
    return max(FLOOR_DBFS, 10 * math.log10(total / count))


def duration_s(path: Path) -> float:
    import soundfile as sf

    info = sf.info(str(path))
    return info.frames / info.samplerate


def levels(stems: dict[str, Path]) -> dict[str, float]:
    return {role: round(rms_dbfs(p), 1) for role, p in stems.items()}
