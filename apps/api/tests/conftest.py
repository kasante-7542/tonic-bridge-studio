import io
import math
import os
import shutil
import struct
import tempfile
import wave
from pathlib import Path

import pytest

_tmp = Path(tempfile.mkdtemp(prefix="tb-test-"))
os.environ.update(
    TB_DATA_DIR=str(_tmp),
    TB_DATABASE_URL=f"sqlite:///{_tmp / 'test.db'}",
    TB_CELERY_EAGER="true",
    TB_QUEUE_URL="memory://",
)

from fastapi.testclient import TestClient  # noqa: E402

from tonicbridge import registry, separation  # noqa: E402
from tonicbridge.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


CALLS: list[Path] = []  # inputs the fake separation model was run on, for tests that count model calls
HARMONY_CALLS: list[int] = []  # window lengths the fake SepACap was run on


def fake_run_model(entry, audio, out_dir, device, on_window, overlap=None):
    """Stands in for one model call: every output stem is a copy of the input."""
    CALLS.append(audio)
    on_window(0, 1)
    stems = {}
    for role in set(entry.stems.values()):
        stems[role] = out_dir / f"{role}.wav"
        shutil.copyfile(audio, stems[role])
    return stems


# Frequency bands the fake SepACap splits into (Hz): one voice per band in the synthetic test choirs.
FAKE_BANDS = [(0, 200), (200, 300), (300, 420), (420, 12000)]


def fake_run_window(model, seg, device):
    """Stands in for SepACap: splits by frequency band (exact for sums of sines), returns 7 outputs
    in a random order on every call — like the real model, whose outputs have no fixed meaning."""
    import numpy as np

    HARMONY_CALLS.append(len(seg))
    spec = np.fft.rfft(seg)
    freqs = np.fft.rfftfreq(len(seg), 1 / 24000)
    outs = [np.fft.irfft(np.where((freqs >= lo) & (freqs < hi), spec, 0), len(seg)) for lo, hi in FAKE_BANDS]
    outs += [np.zeros(len(seg))] * (7 - len(outs))
    order = np.random.default_rng(len(HARMONY_CALLS)).permutation(7)
    return np.stack(outs)[order].astype("float32")


@pytest.fixture(autouse=True)
def fake_separator(request, monkeypatch):
    """Replace the model call with a pass-through so tests run in a second, without GPU or downloads.
    Chunking, stitching, resume and cancellation around it are the real code.

    Tests marked `real_models` keep the real model.
    """
    # pytest loads this file as `conftest`, tests import it as `tests.conftest`: use one copy of CALLS.
    from tests import conftest as shared

    shared.CALLS.clear()
    shared.HARMONY_CALLS.clear()
    if request.node.get_closest_marker("real_models"):
        return
    monkeypatch.setattr(separation, "_run_model", shared.fake_run_model)
    from tonicbridge import harmony

    monkeypatch.setattr(harmony, "_load", lambda entry, device: None)
    monkeypatch.setattr(harmony, "_run_window", shared.fake_run_window)
    monkeypatch.setattr(separation, "_pick_device", lambda: "cpu")
    monkeypatch.setattr(separation, "_compact_cuda", lambda device: False)


def make_wav(seconds: float = 1.0, freq: float = 440.0, amp: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        n = int(44100 * seconds)
        w.writeframes(b"".join(struct.pack("<h", int(amp * math.sin(2 * math.pi * freq * i / 44100)))
                               for i in range(n)))
    return buf.getvalue()


@pytest.fixture
def wav_bytes() -> bytes:
    """One second of a 440 Hz sine, 44.1 kHz mono."""
    return make_wav()
