"""Source separation via python-audio-separator, driven by the model registry.

Long songs are processed in chunks of CHUNK_S seconds, with PAD_S seconds of extra context on each
side, then stitched back together with a short crossfade. Working in chunks means:

* GPU memory stays bounded. audio-separator keeps whole-track overlap-add buffers on the GPU, which
  for a 12-minute song is 0.5–1 GB on top of a ~900 MB model: more than a 2 GB card holds.
* Work survives a restart. Finished chunks are kept on disk and reused when the job resumes.
* Progress and the time estimate are measured, not guessed, and cancelling takes effect within
  seconds (between the model's own ~8 s windows).
* Chunks with no sound at all (instrumental intros, breaks in the vocal stem) are skipped.

Heavy imports (torch, audio_separator) happen inside functions so the API process never loads them.
One model is kept loaded per worker process: small GPUs cannot hold two RoFormers at once.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import re
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import registry
from .config import settings

log = logging.getLogger(__name__)

_STEM_IN_NAME = re.compile(r"\(([^)]+)\)")

# 44 s + 2 x 2 s of context = 48 s = exactly six of the RoFormers' 8 s windows (no partial window wasted),
# and short enough that the GPU and the CPU helper can share even a 3-minute song.
CHUNK_S = 44.0         # audio per chunk
PAD_S = 2.0            # extra context either side of a chunk; neighbours crossfade over 2 * PAD_S
SKIP_PEAK_DBFS = -40.0  # a chunk whose loudest sample is below this has nothing to separate
REPORT_EVERY_S = 3.0   # throttle progress writes to the database


class Cancelled(Exception):
    """The job was cancelled while this model was running."""


@dataclass
class SeparationResult:
    stems: dict[str, Path]  # role -> file
    device: str
    chunks: dict = field(default_factory=dict)  # total / computed / reused / silent
    overlap: int | None = None


class _Slot:
    """The model loaded on one device. A worker keeps at most one model per device (GPU and CPU)."""

    def __init__(self):
        self.separator = None
        self.model_id: str | None = None
        self.overlap: int | None = None


_slots: dict[str, _Slot] = {"cuda": _Slot(), "cpu": _Slot()}


# Minutes of compute per minute of audio *per unit of overlap*, NVIDIA T500 (2 GB) and an 8-core CPU, measured
# 2026-12-29: GPU on a 3:06 song through the app (Kim 4.5, karaoke 3.8 after loading), CPU on a 70 s clip.
# The CPU is about as fast as this GPU, which is why both work at once (see CPU helper below).
# Every job replaces these with its own measured rates after the first chunks.
_SPEED = {
    "kim-melband-roformer-vocals": {"cuda": 4.2, "cpu": 5.2},
    "aufr33-viperx-karaoke-melroformer": {"cuda": 3.8, "cpu": 3.9},
}
# Measured on the 2 GiB T500 after keeping the full attention context in local VRAM.
_COMPACT_SPEED = {"kim-melband-roformer-vocals": 1.73, "aufr33-viperx-karaoke-melroformer": 1.8}
_GPU_SLOWDOWN_WITH_HELPER = 1.35  # measured: GPU lane 4.17 -> 5.68 s per audio second while the CPU lane runs
_LOAD_MINUTES = 0.15  # reading ~900 MB of weights and moving them to the device: ~5 s in the worker log


def overlap_for(entry: registry.ModelEntry, fast: bool) -> int | None:
    """The model's window overlap for this quality: compute time grows linearly with it."""
    ov = entry.params.get("fast_overlap") if fast else None
    ov = ov if ov is not None else entry.params.get("overlap")
    return int(ov) if ov is not None else None


def estimate_minutes(model_id: str, audio_seconds: float, device: str, loaded: bool = False,
                     fast: bool = False, helper_threads: int = 0) -> float:
    """Expected minutes; with helper_threads, a CPU lane shares the chunks with the GPU."""
    entry = registry.load_registry().get(model_id)
    overlap = (overlap_for(entry, fast) if entry else None) or 1
    speed = _initial_rate(model_id, device) * overlap
    if helper_threads:
        cpu = _SPEED.get(model_id, {}).get("cpu", 7.5) * overlap * (os.cpu_count() or 1) / helper_threads
        speed = 1 / (1 / (speed * _GPU_SLOWDOWN_WITH_HELPER) + 1 / cpu)
    return speed * audio_seconds / 60 + (0 if loaded else _LOAD_MINUTES)


# --- model loading -----------------------------------------------------------------------------

def _make_separator(entry: registry.ModelEntry, out_dir: Path, device: str, overlap: int | None):
    import torch
    from audio_separator.separator import Separator

    settings.model_dir.mkdir(parents=True, exist_ok=True)
    sep = Separator(
        log_level=logging.WARNING,
        model_file_dir=str(settings.model_dir),
        output_dir=str(out_dir),
        output_format="WAV",
        use_autocast=device == "cuda",  # mixed precision on GPU (native fp16 measured slower on a T500)
        mdxc_params={"segment_size": 256, "override_model_segment_size": False, "batch_size": 1,
                     "overlap": overlap,  # None = the model config's num_overlap
                     "pitch_shift": 0},
    )
    if device == "cpu":
        sep.torch_device = torch.device("cpu")
    return sep


def _pick_device() -> str:
    if settings.device in ("cpu", "cuda"):
        return settings.device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _compact_cuda(device: str) -> bool:
    if device != "cuda" or not settings.compact_cuda:
        return False
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory <= 3 * 1024**3


def _initial_rate(model_id: str, device: str) -> float:
    if model_id in _COMPACT_SPEED and _compact_cuda(device):
        return _COMPACT_SPEED[model_id]
    return _SPEED.get(model_id, {}).get(device, 7.5)


def _load(entry: registry.ModelEntry, out_dir: Path, device: str, overlap: int | None):
    slot = _slots[device]
    if slot.separator is not None and slot.model_id == entry.id and slot.overlap == overlap:
        slot.separator.output_dir = str(out_dir)
        if getattr(slot.separator, "model_instance", None) is not None:
            slot.separator.model_instance.output_dir = str(out_dir)
        return slot.separator
    unload(device)
    if device == "cuda":
        from . import harmony

        harmony.unload()  # one model on a small GPU at a time
    sep = _make_separator(entry, out_dir, device, overlap)
    sep.load_model(model_filename=entry.filename)
    registry.verify_file(entry, settings.model_dir / entry.filename)
    if _compact_cuda(device):
        from .compact_roformer import configure

        if configure(sep):
            log.info("Using compact CUDA inference for %s", entry.id)
    slot.separator, slot.model_id, slot.overlap = sep, entry.id, overlap
    return sep


def is_loaded(model_id: str, device: str, overlap: int | None) -> bool:
    slot = _slots[device]
    return slot.separator is not None and slot.model_id == model_id and slot.overlap == overlap


def unload(device: str | None = None) -> None:
    """Free the model on one device, or on all devices."""
    freed = False
    for dev in ([device] if device else list(_slots)):
        slot = _slots[dev]
        if slot.separator is not None:
            slot.separator = slot.model_id = slot.overlap = None
            freed = True
    if not freed:
        return
    # The separator holds reference cycles; collect them so the weights really leave the GPU
    # before the next model loads (two RoFormers do not fit in 2 GB).
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _collect(entry: registry.ModelEntry, files: list[str], out_dir: Path) -> dict[str, Path]:
    stems: dict[str, Path] = {}
    for name in files:
        path = Path(name)
        if not path.is_absolute():
            path = out_dir / path
        match = _STEM_IN_NAME.findall(path.stem)
        stem = match[-1].lower() if match else path.stem.lower()
        role = entry.stems.get(stem)
        if role is None:
            log.warning("model %s produced unmapped stem %r (%s)", entry.id, stem, path.name)
            continue
        target = out_dir / f"{role}.wav"
        path.replace(target)
        stems[role] = target
    missing = set(entry.stems.values()) - stems.keys()
    if missing:
        raise RuntimeError(f"{entry.id} did not produce {sorted(missing)}; got files {files}")
    return stems


_hook = threading.local()  # per-thread on_window callback: GPU and CPU lanes run models at the same time
_hook_lock = threading.Lock()
_hook_installed = False


def _install_window_hook() -> None:
    """audio-separator has no progress callback: swap its module-level tqdm (once) for a wrapper that calls
    the current thread's on_window(done, total) at each of the model's ~8 s windows. If a future version
    moves tqdm, progress just becomes per chunk."""
    global _hook_installed
    with _hook_lock:
        if _hook_installed:
            return
        try:
            from audio_separator.separator.architectures import mdxc_separator as mod
        except ImportError:
            return
        if not hasattr(mod, "tqdm"):
            return
        original = mod.tqdm

        def wrapped(iterable, *a, **k):
            cb = getattr(_hook, "on_window", None)
            if cb is None:
                yield from original(iterable, *a, **k)
                return
            items = list(iterable)
            for i, item in enumerate(items):
                cb(i, len(items))  # may raise Cancelled
                yield item

        mod.tqdm = wrapped
        _hook_installed = True


@contextlib.contextmanager
def _window_hook(on_window: Callable[[int, int], None]):
    _install_window_hook()
    _hook.on_window = on_window
    try:
        yield
    finally:
        _hook.on_window = None


def _run_model(entry: registry.ModelEntry, audio: Path, out_dir: Path, device: str,
               on_window: Callable[[int, int], None], overlap: int | None = None) -> dict[str, Path]:
    """Separate one file with the loaded model; returns role -> file in out_dir. Tests replace this."""
    with _window_hook(on_window):
        files = _load(entry, out_dir, device, overlap).separate(str(audio))
    return _collect(entry, files, out_dir)


# --- chunking ----------------------------------------------------------------------------------

def plan_chunks(frames: int, sr: int, chunk_s: float | None = None, pad_s: float | None = None) -> list[tuple[int, int]]:
    """Windows (start, stop) in frames: each covers one chunk plus pad_s of context either side."""
    chunk_s = CHUNK_S if chunk_s is None else chunk_s
    pad_s = PAD_S if pad_s is None else pad_s
    hop, pad = int(chunk_s * sr), int(pad_s * sr)
    if hop < 2 * pad:
        raise ValueError("chunk must be at least twice the pad")
    n = max(1, math.ceil(frames / hop))
    return [(max(0, i * hop - pad), min(frames, (i + 1) * hop + pad)) for i in range(n)]


def _read(path: Path, start: int, stop: int, channels: int = 2):
    import numpy as np
    import soundfile as sf

    data, _ = sf.read(str(path), start=start, stop=stop, dtype="float32", always_2d=True)
    if data.shape[1] == 1 and channels == 2:
        data = np.repeat(data, 2, axis=1)
    return data[:, :channels]


def _fit(data, length: int):
    import numpy as np

    if len(data) >= length:
        return data[:length]
    return np.pad(data, ((0, length - len(data)), (0, 0)))


def stitch(windows: list[tuple[int, int]], parts: list[Path | None], out: Path, sr: int, channels: int = 2) -> None:
    """Join per-window outputs into one file, crossfading linearly where neighbouring windows overlap.

    parts[i] is window i's audio, or None for a skipped (silent) window. Only one window is held in memory.
    """
    import numpy as np
    import soundfile as sf

    tmp = out.with_suffix(".partial.wav")
    with sf.SoundFile(str(tmp), "w", samplerate=sr, channels=channels, subtype="PCM_16") as f:
        tail = None  # previous window's audio over its overlap with this one
        for i, ((a, b), part) in enumerate(zip(windows, parts)):
            y = np.zeros((b - a, channels), np.float32) if part is None else _fit(_read(part, 0, None, channels), b - a)
            head = 0
            if tail is not None:
                head = len(tail)
                fade = np.linspace(0.0, 1.0, head, dtype=np.float32)[:, None]
                f.write(np.clip(tail * (1 - fade) + y[:head] * fade, -1, 1))
            if i + 1 < len(windows):
                keep = windows[i + 1][0] - a  # where the next window starts, relative to this one
                f.write(np.clip(y[head:keep], -1, 1))
                tail = y[keep:]
            else:
                f.write(np.clip(y[head:], -1, 1))
    tmp.replace(out)


def _peak_dbfs(path: Path, start: int, stop: int) -> float:
    import numpy as np

    peak = float(np.abs(_read(path, start, stop)).max(initial=0.0))
    return 20 * math.log10(peak) if peak > 0 else -120.0


def _mem_available_gb() -> float:
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total_phys", ctypes.c_ulonglong),
                        ("avail_phys", ctypes.c_ulonglong), ("total_page", ctypes.c_ulonglong),
                        ("avail_page", ctypes.c_ulonglong), ("total_virtual", ctypes.c_ulonglong),
                        ("avail_virtual", ctypes.c_ulonglong), ("avail_ext", ctypes.c_ulonglong)]

        status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.avail_phys / 1024 ** 3
        return 0.0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return 0.0


def cpu_helper_threads(primary: str) -> int:
    """Threads for a CPU lane working alongside the GPU, or 0 when it should not run.

    The helper is useful when CPU and GPU have comparable throughput. A second model costs about 3 GiB RAM.
    Auto skips it on the compact CUDA path; TB_CPU_HELPER=on still forces it.
    """
    if primary != "cuda" or settings.cpu_helper == "off":
        return 0
    cores = os.cpu_count() or 1
    threads = settings.cpu_threads or max(1, cores - 2)
    if settings.cpu_helper == "on":
        return threads
    # With the model now fitting in local VRAM this GPU finishes several chunks in the time the
    # CPU takes for one. A competing copy costs RAM and leaves a slow last chunk on the CPU.
    return threads if not _compact_cuda(primary) and cores >= 6 and _mem_available_gb() >= 5.0 else 0


class _Lane:
    """One device working through chunks: the GPU, or the CPU helper."""

    def __init__(self, device: str, rate: float, loaded: bool):
        self.device = device
        self.rate = rate                 # compute seconds per audio second (measured as chunks finish)
        self.measured_s = self.measured_audio = 0.0
        self.load_s = 0.0 if loaded else _LOAD_MINUTES * 60
        self.chunk: int | None = None    # chunk in progress
        self.frac = 0.0                  # progress through it
        self.busy_until = 0.0            # estimated monotonic time it finishes the current chunk
        self.done = 0
        self.thread: threading.Thread | None = None
        self.error: BaseException | None = None

    def learn(self, compute_s: float, audio_s: float) -> None:
        self.measured_s += compute_s
        self.measured_audio += audio_s
        self.rate = self.measured_s / self.measured_audio


def separate(model_id: str, audio: Path, out_dir: Path, report=None,
             cancelled: Callable[[], bool] | None = None, fast: bool = False) -> SeparationResult:
    """Run one registered model on `audio`, writing `<role>.wav` files into `out_dir`.

    `report(message, fraction)` (optional) receives progress text and 0..1 completion.
    `cancelled()` (optional) is polled about once a second; when it returns True, Cancelled is raised.
    `fast` uses the model's fast_overlap (fewer overlapping windows: quicker, slightly rougher).
    Finished chunks are cached in out_dir/.chunks, so calling again after an interruption resumes.
    report() and cancelled() are only ever called from the calling thread (they use its DB session).
    """
    import soundfile as sf

    entry = registry.require(model_id)
    if entry.runner != "audio-separator" or not entry.filename:
        raise ValueError(f"{model_id} is not an audio-separator model")
    out_dir.mkdir(parents=True, exist_ok=True)

    info = sf.info(str(audio))
    sr = info.samplerate
    windows = plan_chunks(info.frames, sr)
    overlap = overlap_for(entry, fast)
    cache = out_dir / ".chunks" / f"{model_id}-o{overlap or 'cfg'}"
    cache.mkdir(parents=True, exist_ok=True)
    roles = sorted(set(entry.stems.values()))

    def done(i: int) -> bool:
        return (cache / f"{i:04d}.done").exists()

    def secs(i: int) -> float:
        return (windows[i][1] - windows[i][0]) / sr

    silent = [_peak_dbfs(audio, a, b) < SKIP_PEAK_DBFS for a, b in windows]
    pending = [i for i in range(len(windows)) if not silent[i] and not done(i)]
    computed, reused = len(pending), sum(1 for i in range(len(windows)) if done(i) and not silent[i])

    primary = _pick_device()
    speed = _SPEED.get(model_id, {})
    unit = overlap or 1
    lanes = [_Lane(primary, _initial_rate(model_id, primary) * unit, is_loaded(model_id, primary, overlap))]
    helper_threads = cpu_helper_threads(primary) if len(pending) > 1 else 0
    if helper_threads:
        lanes[0].rate *= _GPU_SLOWDOWN_WITH_HELPER
        cores = os.cpu_count() or 1
        lanes.append(_Lane("cpu", speed.get("cpu", 7.5) * unit * cores / helper_threads,
                           is_loaded(model_id, "cpu", overlap)))

    lock = threading.Lock()
    stop = threading.Event()

    def take(lane: _Lane) -> int | None:
        """Next chunk for this lane, or None. A helper only takes one if it would finish it before the GPU
        could, so a slower CPU never holds up the end of the stage."""
        with lock:
            if not pending or stop.is_set():
                return None
            now = time.monotonic()
            i = pending[0]
            if lane is not lanes[0] and lanes[0].error is None:
                gpu = lanes[0]
                mine = now + lane.load_s + secs(i) * lane.rate
                gpu_free = max(now, gpu.busy_until) + gpu.load_s
                without_me = gpu_free + sum(secs(k) for k in pending) * gpu.rate
                if mine >= without_me:
                    return None
            pending.pop(0)
            lane.chunk, lane.frac = i, 0.0
            lane.busy_until = now + lane.load_s + secs(i) * lane.rate
            return i

    def run_lane(lane: _Lane) -> None:
        if lane.device == "cpu" and helper_threads:
            import torch

            torch.set_num_threads(helper_threads)
        try:
            while (i := take(lane)) is not None:
                a, b = windows[i]
                work = cache / f"{i:04d}.{lane.device}.work"
                shutil.rmtree(work, ignore_errors=True)
                work.mkdir()
                sf.write(str(work / "in.wav"), _read(audio, a, b), sr, subtype="FLOAT")
                started, first = time.monotonic(), [None]

                def on_window(k: int, n: int, lane=lane, first=first) -> None:
                    if stop.is_set():
                        raise Cancelled()
                    if k == 0:  # the model is loaded by now: loading is not counted as speed
                        first[0] = time.monotonic()
                        lane.load_s = 0.0
                    lane.frac = k / max(n, 1)

                try:
                    stems = _run_model(entry, work / "in.wav", work, lane.device, on_window, overlap)
                except Exception as exc:
                    if _is_oom(exc) and lane.device == "cuda" and settings.device != "cuda":
                        with lock:  # give the chunk back; the CPU carries on alone
                            pending.insert(0, i)
                        lane.error = exc
                        unload("cuda")
                        return
                    raise
                for role in roles:
                    stems[role].replace(cache / f"{i:04d}.{role}.wav")
                (cache / f"{i:04d}.done").touch()
                shutil.rmtree(work, ignore_errors=True)
                lane.learn(time.monotonic() - (first[0] or started), secs(i))
                lane.done += 1
                lane.chunk, lane.frac = None, 0.0
        except Cancelled:
            pass
        except BaseException as exc:  # surfaced by the calling thread
            lane.error = exc
            stop.set()

    def start(lane: _Lane) -> None:
        lane.thread = threading.Thread(target=run_lane, args=(lane,), name=f"separate-{lane.device}", daemon=True)
        lane.thread.start()

    last_report = 0.0

    def progress(force: bool = False) -> None:
        nonlocal last_report
        if not report:
            return
        now = time.monotonic()
        if not force and now - last_report < REPORT_EVERY_S:
            return
        last_report = now
        finished = sum(1 for k in range(len(windows)) if silent[k] or done(k))
        active = [ln for ln in lanes if ln.thread and ln.thread.is_alive() and ln.error is None]
        in_flight = sum(ln.frac for ln in active if ln.chunk is not None)
        overall = min(1.0, (finished + in_flight) / len(windows))
        with lock:
            left_s = sum(secs(k) for k in pending)
        left_s += sum(secs(ln.chunk) * (1 - ln.frac) for ln in active if ln.chunk is not None)
        throughput = sum(1 / ln.rate for ln in (active or lanes[:1]))  # audio seconds per second
        mins = left_s / throughput / 60 + max((ln.load_s for ln in (active or lanes[:1])), default=0) / 60
        names = " + ".join(ln.device.upper() for ln in (active or lanes[:1]))
        eta = "almost done" if mins < 1 else f"about {round(mins)} min left"
        report(f"Separating on {names} · {finished}/{len(windows)} chunks · {eta}", overall)

    if pending:
        progress(force=True)
        for lane in lanes:
            start(lane)
        try:
            while any(ln.thread.is_alive() for ln in lanes):
                for ln in lanes:
                    ln.thread.join(timeout=1.0 / len(lanes))
                if cancelled and cancelled():
                    stop.set()
                    for ln in lanes:
                        ln.thread.join()
                    raise Cancelled()
                gpu = lanes[0]
                if gpu.error is not None and _is_oom(gpu.error) and len(lanes) == 1 and pending:
                    log.warning("GPU out of memory running %s; continuing on CPU", model_id)
                    if report:
                        report("GPU ran out of memory — continuing on CPU (slower)", None)
                    lanes.append(_Lane("cpu", speed.get("cpu", 7.5) * unit, is_loaded(model_id, "cpu", overlap)))
                    start(lanes[-1])
                progress()
        finally:
            stop.set()
            for ln in lanes:
                if ln.thread:
                    ln.thread.join()
            if helper_threads:
                import torch

                torch.set_num_threads(os.cpu_count() or 1)
        for ln in lanes:
            if ln.error is not None and not _is_oom(ln.error):
                raise ln.error
        if any(not silent[i] and not done(i) for i in range(len(windows))):
            raise RuntimeError("separation stopped before every chunk was done")
        unload("cpu")  # the helper's copy is not needed by the next stage; free the RAM
        progress(force=True)

    outputs = {}
    for role in roles:
        parts = [None if silent[i] else cache / f"{i:04d}.{role}.wav" for i in range(len(windows))]
        outputs[role] = out_dir / f"{role}.wav"
        stitch(windows, parts, outputs[role], sr)
    shutil.rmtree(out_dir / ".chunks", ignore_errors=True)
    used = [ln for ln in lanes if ln.done]
    device = "+".join(ln.device for ln in used) if used else primary
    stats = {"total": len(windows), "computed": computed, "reused": reused, "silent": sum(silent),
             "by_device": {ln.device: ln.done for ln in lanes},
             # measured compute seconds per audio second, per device (diagnostics for the speed table)
             "rate": {ln.device: round(ln.rate, 2) for ln in lanes if ln.measured_audio}}
    return SeparationResult(outputs, device, stats, overlap)


def _is_oom(exc: BaseException) -> bool:
    try:
        import torch
    except ImportError:
        return False
    return isinstance(exc, torch.OutOfMemoryError)
