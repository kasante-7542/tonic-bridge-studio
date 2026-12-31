"""Recover pitch-ordered harmony parts from full choir vocals or a backing stack with SepACap.

SepACap (a SepReformer, see vendor/sepreformer) works on 24 kHz mono and was trained on 4 s clips. It has
7 outputs with no fixed meaning, so this module:

1. runs it on overlapping 4 s windows (resumable, cancellable, silent windows skipped);
2. names the parts in every window on its own, by pitch: outputs on the same pitch are one line (SepACap
   often spreads a voice, or a doubled section, over several outputs) and the loudest lines, highest first,
   are soprano, alto, tenor and bass (baritone for a backing stack). When some parts rest, the lines are
   matched to each part's recent pitch. Noisy outputs (vocal percussion), extra lines and whatever the model
   left out are kept together as "unassigned" so nothing is thrown away;
3. stitches each part across windows with crossfades;
4. rebuilds every part from the original 44.1 kHz stereo audio: the model's outputs only decide each part's
   share of every time-frequency cell (Wiener masks). The parts keep the highs SepACap cannot produce, lose its
   decoder's grainy texture, and add back up to the input.

Confidence comes from how well the model's outputs add up to the input, lowered when two parts sit on the
same pitch (a sign one voice was split in two).
"""

from __future__ import annotations

import logging
import math
import shutil
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from . import registry
from .audio_analysis import SILENT_DBFS
from .config import settings
from .separation import REPORT_EVERY_S, SKIP_PEAK_DBFS, Cancelled, _pick_device

log = logging.getLogger(__name__)

MODEL_ID = "sepacap"
MODEL_SR = 24000
OUT_SR = 44100
# Ordered high to low. Centres are pitch priors only for clips with fewer than four detected lines.
BACKING_CENTRES = {"soprano": 494.0, "alto": 370.0, "tenor": 262.0, "baritone": 165.0}
SATB_CENTRES = {"soprano": 440.0, "alto": 330.0, "tenor": 220.0, "bass": 131.0}
NOISY_FLATNESS = 0.25   # median spectral flatness above this = unpitched (vocal percussion, breath, noise)
ACTIVE_WITHIN_DB = 25.0  # outputs quieter than a window's loudest by more than this are not treated as a part
LINE_SEMITONES = 1.0     # outputs this close in pitch within one window carry the same line: merged into one part
MODEL_SHARE = 0.95       # share of the stage's progress bar spent running the model

# Full-band rebuild (render_full_band): masks from the model's 24 kHz outputs, applied to the original audio.
STFT_SIZE, STFT_HOP = 4096, 1024   # 93 ms / 23 ms at 44.1 kHz: ~11 Hz bins separate close harmony
FULL_BAND_FROM_HZ = 11000.0        # SepACap has nothing above 12 kHz: above this, highs follow the 5-11 kHz band
HF_REF_HZ = 5000.0
RENDER_BLOCK_S, RENDER_PAD_S = 20.0, 1.0  # bounded memory; padding >> STFT window, so blocks join seamlessly

# Minutes of compute per minute of audio, T500: 4.1 s per 4 s window every 3 s of audio (after the
# vendor/sepreformer speed-ups) = 1.4. CPU: ~10 s per window. Replaced by measured rates as a job runs.
_SPEED = {"cuda": 1.4, "cpu": 13.0}
_LOAD_MINUTES = 0.3


@dataclass
class PartsResult:
    parts: dict[str, Path]                       # part -> 44.1 kHz WAV
    unassigned: Path | None
    device: str
    details: dict = field(default_factory=dict)  # per part: slot, median_hz, note, rms_dbfs
    consistency_db: float = 0.0
    confidence: float = 0.0
    warnings: list[str] = field(default_factory=list)
    windows: dict = field(default_factory=dict)


# --- model files and loading -------------------------------------------------------------------

def _download(url: str, dest: Path, sha256: str | None) -> None:
    from .modelstore import sha256 as file_sha

    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("downloading %s", url)
    req = urllib.request.Request(url, headers={"User-Agent": "tonicbridge-modelstore"})
    with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    if sha256 and file_sha(tmp) != sha256:
        tmp.unlink()
        raise RuntimeError(f"{dest.name}: sha256 mismatch after download (expected {sha256})")
    tmp.replace(dest)


def ensure_files(entry: registry.ModelEntry) -> tuple[Path, Path]:
    """Download the pinned revision's weights and config if missing; verify both by sha256."""
    base = f"{entry.source.rstrip('/')}/resolve/{entry.params['revision']}"
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    weights, config = settings.model_dir / entry.filename, settings.model_dir / entry.config
    for path, digest in ((weights, entry.sha256), (config, entry.params.get("config_sha256"))):
        if not path.exists():
            _download(f"{base}/{path.name}", path, str(digest) if digest else None)
    registry.verify_file(entry, weights)
    if entry.params.get("config_sha256"):
        from .modelstore import sha256 as file_sha

        if file_sha(config) != entry.params["config_sha256"]:
            raise RuntimeError(f"{config.name}: sha256 does not match the registry pin")
    return weights, config


class _Loaded:
    model = None
    device: str | None = None


_loaded = _Loaded()


def _load(entry: registry.ModelEntry, device: str):
    if _loaded.model is not None and _loaded.device == device:
        return _loaded.model
    import yaml

    from . import separation
    from .vendor import sepreformer

    separation.unload()  # one model on a small GPU at a time
    unload()
    weights, config = ensure_files(entry)
    cfg = yaml.safe_load(config.read_text())["config"]["model"]
    _loaded.model, _loaded.device = sepreformer.load(str(weights), cfg, device), device
    return _loaded.model


def unload() -> None:
    if _loaded.model is None:
        return
    _loaded.model = _loaded.device = None
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _run_window(model, seg, device: str):
    """One window through SepACap: (n,) float32 at 24 kHz -> (7, n). Tests replace this."""
    import torch

    with torch.no_grad():
        y = model(torch.from_numpy(seg)[None].to(device))[0]
    return y.float().cpu().numpy()


# --- signal helpers ----------------------------------------------------------------------------

def _resample(x, sr_from: int, sr_to: int):
    from scipy.signal import resample_poly

    if sr_from == sr_to:
        return x
    r = Fraction(sr_to, sr_from).limit_denominator(1000)
    return resample_poly(x, r.numerator, r.denominator, axis=-1).astype("float32")


def _load_mono(path: Path):
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return _resample(data.mean(axis=1), sr, MODEL_SR)


def plan_windows(n: int, window: int, hop: int) -> list[tuple[int, int]]:
    if n <= window:
        return [(0, n)]
    starts = list(range(0, n - window, hop)) + [n - window]  # last window ends exactly at the end
    return [(s, s + window) for s in dict.fromkeys(starts)]


def _note(hz: float) -> str:
    if hz <= 0:
        return "-"
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    midi = round(69 + 12 * math.log2(hz / 440))
    return f"{names[midi % 12]}{midi // 12 - 1}"


ANALYSIS_SR = 8000  # pitch up to ~1.1 kHz and flatness need no more; 3x fewer samples than 24 kHz


def describe(y, sr: int = MODEL_SR) -> dict:
    """Level, median pitch and noisiness of one output (analysed at 8 kHz: ~10x faster than at 24 kHz)."""
    import numpy as np
    import librosa

    rms_db = float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)) if len(y) else -120.0
    info = {"rms_dbfs": round(max(rms_db, -120.0), 1), "median_hz": 0.0, "flatness": 1.0}
    if rms_db < SILENT_DBFS or len(y) < 4096:
        return info
    y = _resample(np.asarray(y, dtype="float32"), sr, ANALYSIS_SR)
    frame, hop = 1024, 256  # 128 ms / 32 ms: two periods of the lowest pitch (65 Hz) fit in a frame
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
    f0 = librosa.yin(y, fmin=65, fmax=1100, sr=ANALYSIS_SR, frame_length=frame, hop_length=hop)
    flat = librosa.feature.spectral_flatness(y=y, n_fft=frame, hop_length=hop)[0]
    n = min(len(rms), len(f0), len(flat))
    loud = (rms[:n] > rms.max() * 0.1) & (rms[:n] > 10 ** (SILENT_DBFS / 20))
    if loud.any():
        info["median_hz"] = round(float(np.median(f0[:n][loud])), 1)
        info["flatness"] = round(float(np.median(flat[:n][loud])), 3)
    return info


def window_lines(descs: list[dict]) -> tuple[list[dict], list[int]]:
    """Group one window's outputs into vocal lines. Returns (lines, other audible outputs).

    SepACap often spreads one voice (or a doubled section) over several outputs: outputs within
    LINE_SEMITONES of each other are one line. A line is {"outputs": [...], "hz": pitch of its loudest
    output, "power": summed power}. Noisy, unpitched and much quieter outputs are "other".
    """
    audible = [k for k, d in enumerate(descs) if d["rms_dbfs"] > SILENT_DBFS]
    pitched = [k for k in audible if descs[k]["median_hz"] > 0 and descs[k]["flatness"] <= NOISY_FLATNESS]
    if pitched:
        loudest = max(descs[k]["rms_dbfs"] for k in pitched)
        pitched = [k for k in pitched if descs[k]["rms_dbfs"] > loudest - ACTIVE_WITHIN_DB]
    lines: list[dict] = []
    for k in sorted(pitched, key=lambda k: -descs[k]["rms_dbfs"]):
        hz, power = descs[k]["median_hz"], 10 ** (descs[k]["rms_dbfs"] / 10)
        near = next((ln for ln in lines if abs(12 * math.log2(hz / ln["hz"])) < LINE_SEMITONES), None)
        if near:
            near["outputs"].append(k)
            near["power"] += power
        else:
            lines.append({"outputs": [k], "hz": hz, "power": power})
    used = {k for ln in lines for k in ln["outputs"]}
    return lines, [k for k in audible if k not in used]


def name_lines(lines: list[dict], refs: dict[str, float]) -> tuple[dict[str, int], list[int]]:
    """Name one window's lines. refs: expected pitch per part, high to low. Returns (part -> line, extra lines)."""
    from scipy.optimize import linear_sum_assignment

    parts = list(refs)
    if len(lines) >= len(parts):  # every part sings: the loudest lines, highest pitch first
        chosen = sorted(range(len(lines)), key=lambda i: -lines[i]["power"])[: len(parts)]
        chosen.sort(key=lambda i: -lines[i]["hz"])
        mapping = dict(zip(parts, chosen))
    elif lines:  # some parts rest: decide which ones sing from their pitch
        cost = [[abs(math.log2(ln["hz"] / hz)) for hz in refs.values()] for ln in lines]
        rows, cols = linear_sum_assignment(cost)
        mapping = {parts[c]: int(r) for r, c in zip(rows, cols)}
    else:
        mapping = {}
    used = set(mapping.values())
    return mapping, [i for i in range(len(lines)) if i not in used]


def song_refs(all_lines: list[list[dict]], centres=BACKING_CENTRES) -> dict[str, float]:
    """Each part's typical pitch in this song, from the windows where every part sings (else the priors)."""
    import numpy as np

    n = len(centres)
    full = [sorted(sorted(ls, key=lambda ln: -ln["power"])[:n], key=lambda ln: -ln["hz"])
            for ls in all_lines if len(ls) >= n]
    if not full:
        return dict(centres)
    return {p: float(np.median([w[j]["hz"] for w in full])) for j, p in enumerate(centres)}


def plan_parts(window_descs: list[list[dict] | None], centres=BACKING_CENTRES):
    """Per window: (part -> outputs to sum, outputs for "unassigned"), or None for a silent window.

    Parts are named in every window on its own, so a voice that moves to another output, or is spread over
    several, still lands in the right part. Where some parts rest, the singing lines are matched to each
    part's pitch in the previous window (or its typical pitch in the song).
    """
    grouped = [window_lines(d) if d is not None else None for d in window_descs]
    refs = song_refs([g[0] for g in grouped if g], centres)
    plans, prev = [], {}
    for g in grouped:
        if g is None:
            plans.append(None)
            prev = {}
            continue
        lines, other = g
        mapping, extra = name_lines(lines, {p: prev.get(p, hz) for p, hz in refs.items()})
        plans.append(({p: lines[i]["outputs"] for p, i in mapping.items()},
                      other + [k for i in extra for k in lines[i]["outputs"]]))
        prev = {p: lines[i]["hz"] for p, i in mapping.items()}
    return plans


def render_full_band(src: Path, sources, out_paths: list[Path], progress=None) -> list[float]:
    """Cut each source out of the original audio at full quality; returns each output's RMS in dBFS.

    sources: (S, n) model-rate signals that together explain the input. Each one's share of every
    time-frequency cell (Wiener masks) is applied to the original 44.1 kHz audio, stereo kept, with its own
    phase. This keeps everything above SepACap's 12 kHz limit, drops the model decoder's own texture, and the
    outputs add back up to the input. Above FULL_BAND_FROM_HZ, where the model has nothing, the highs are
    shared out like each source's 5-11 kHz band. Done in blocks, so memory does not grow with song length.
    """
    import numpy as np
    import soundfile as sf
    from scipy.signal import istft, stft

    info = sf.info(str(src))
    whole = None
    if info.samplerate != OUT_SR:
        data, sr = sf.read(str(src), dtype="float32", always_2d=True)
        whole = _resample(data.T, sr, OUT_SR)
    n = whole.shape[1] if whole is not None else info.frames
    channels = info.channels
    reader = sf.SoundFile(str(src)) if whole is None else None

    def read(a: int, b: int):
        if whole is not None:
            return whole[:, a:b]
        reader.seek(a)
        return reader.read(b - a, dtype="float32", always_2d=True).T

    def fit(y, length: int):
        return y[:, :length] if y.shape[1] >= length else np.pad(y, ((0, 0), (0, length - y.shape[1])))

    kw = {"fs": OUT_SR, "nperseg": STFT_SIZE, "noverlap": STFT_SIZE - STFT_HOP}
    block, pad = int(RENDER_BLOCK_S * OUT_SR), int(RENDER_PAD_S * OUT_SR)
    writers = [sf.SoundFile(str(p), "w", OUT_SR, channels, subtype="PCM_16") for p in out_paths]
    sumsq = np.zeros(len(out_paths))
    starts = list(range(0, n, block))
    try:
        for bi, start in enumerate(starts):
            if progress:
                progress(bi, len(starts))
            stop = min(n, start + block)
            a, b = max(0, start - pad), min(n, stop + pad)
            x = read(a, b)
            a24, b24 = round(a * MODEL_SR / OUT_SR), round(b * MODEL_SR / OUT_SR)
            p = fit(_resample(np.asarray(sources[:, a24:b24], dtype="float32"), MODEL_SR, OUT_SR), x.shape[1])
            f, _, zx = stft(x, **kw)
            _, _, zp = stft(p, **kw)
            power = (zp.real ** 2 + zp.imag ** 2).astype("float32")
            del zp
            hi = f > FULL_BAND_FROM_HZ
            if hi.any():
                band = (f >= HF_REF_HZ) & ~hi
                # each source's 5-11 kHz power, plus a trace of its overall power for frames with no 5-11 kHz content
                share = power[:, band, :].sum(1, keepdims=True) + 1e-4 * power[:, ~hi, :].sum(1, keepdims=True)
                power[:, hi, :] = share
            power /= power.sum(0, keepdims=True) + 1e-12
            keep = slice(start - a, start - a + stop - start)
            for s, w in enumerate(writers):
                _, y = istft(power[s][None] * zx, **kw)
                y = np.clip(fit(y, x.shape[1])[:, keep], -1, 1)
                sumsq[s] += float((y ** 2).sum())
                w.write(y.T)
    finally:
        for w in writers:
            w.close()
        if reader is not None:
            reader.close()
    total = max(n * channels, 1)
    return [round(max(10 * math.log10(s / total + 1e-12), -120.0), 1) for s in sumsq]


def part_warnings(details: dict[str, dict], centres=BACKING_CENTRES) -> list[str]:
    """Cross-checks on the named parts: neighbours on the same pitch, and parts not found."""
    warnings = []
    names = list(details)
    for p, q in zip(names, names[1:]):
        hp, hq = details[p]["median_hz"], details[q]["median_hz"]
        if hp and hq and abs(12 * math.log2(hp / hq)) < 1:
            warnings.append(f"{p} and {q} sit on the same pitch — one voice may have been split in two")
    missing = [p for p in centres if p not in details]
    if missing:
        warnings.append(f"no {', '.join(missing)} line found")
    return warnings


def estimate_minutes(audio_seconds: float, device: str, loaded: bool = False) -> float:
    return _SPEED.get(device, 13.0) * audio_seconds / 60 + (0 if loaded else _LOAD_MINUTES)


# --- the stage ---------------------------------------------------------------------------------

def separate_parts(audio: Path, out_dir: Path, report=None,
                   cancelled: Callable[[], bool] | None = None, *, centres=BACKING_CENTRES) -> PartsResult:
    """Split a vocal WAV into part files in out_dir. Resumes from out_dir/.chunks if interrupted."""
    import numpy as np

    entry = registry.require(MODEL_ID)
    out_dir.mkdir(parents=True, exist_ok=True)
    x = _load_mono(audio)
    window = int(float(entry.params.get("window_s", 4)) * MODEL_SR)
    hop = int(float(entry.params.get("hop_s", 3)) * MODEL_SR)
    windows = plan_windows(len(x), window, hop)
    cache = out_dir / ".chunks" / f"{MODEL_ID}-w{window}-h{hop}"
    cache.mkdir(parents=True, exist_ok=True)

    def cached(i: int) -> Path:
        return cache / f"{i:05d}.npy"

    quiet = 10 ** (SKIP_PEAK_DBFS / 20)
    silent = [float(np.abs(x[a:b]).max(initial=0)) < quiet for a, b in windows]
    todo = [i for i in range(len(windows)) if not silent[i] and not cached(i).exists()]
    reused = sum(1 for i in range(len(windows)) if not silent[i] and cached(i).exists())
    device = _pick_device()
    state = {"spent": 0.0, "done": 0, "last": 0.0}

    def check_cancel() -> None:
        if cancelled and cancelled():
            raise Cancelled()

    def progress(i: int, force: bool = False) -> None:
        check_cancel()
        now = time.monotonic()
        if not report or (not force and now - state["last"] < REPORT_EVERY_S):
            return
        state["last"] = now
        left = len(todo) - state["done"]
        if state["done"]:
            mins = left * state["spent"] / state["done"] / 60
        else:
            mins = estimate_minutes(left * hop / MODEL_SR, device, _loaded.model is not None)
        eta = "almost done" if mins < 1 else f"about {round(mins)} min left"
        frac = (len(windows) - left) / len(windows)
        report(f"Splitting harmonies on {device.upper()} · window {i + 1}/{len(windows)} · {eta}", MODEL_SHARE * frac)

    # Pass 1: run the model on every window. Outputs come in no fixed order; cached as we go.
    progress(todo[0] if todo else 0, force=True)
    model = _load(entry, device) if todo else None
    for i, (a, b) in enumerate(windows):
        if silent[i] or cached(i).exists():
            continue
        progress(i)
        seg = x[a:b]
        peak = float(np.abs(seg).max())
        started = time.monotonic()
        try:
            y = _run_window(model, seg / peak, device) * peak
        except Exception as exc:
            import torch

            if device != "cuda" or not isinstance(exc, torch.OutOfMemoryError) or settings.device == "cuda":
                raise
            log.warning("GPU out of memory in SepACap; continuing on CPU")
            unload()
            device = "cpu"
            model = _load(entry, device)
            y = _run_window(model, seg / peak, device) * peak
        np.save(cached(i), y.astype("float32"))
        state["spent"] += time.monotonic() - started
        state["done"] += 1
    progress(len(windows) - 1, force=True)

    # Pass 2: name the parts in each window by pitch, merging outputs that carry the same line.
    if report:
        report("Naming the parts by pitch", MODEL_SHARE)
    descs: list[list[dict] | None] = []
    for i, (a, b) in enumerate(windows):
        check_cancel()
        descs.append(None if silent[i] else [describe(o) for o in np.load(cached(i))])
    plans = plan_parts(descs, centres)

    # Pass 3: stitch each part (and the leftovers) across windows, crossfading the overlaps.
    names = list(centres)
    stitched = np.zeros((len(names) + 1, len(x)), dtype="float32")  # parts..., unassigned
    total = np.zeros(len(x), dtype="float32")  # everything the model returned, to check it adds up
    weight = np.zeros(len(x), dtype="float32")
    sung = dict.fromkeys(names, 0)
    for i, (a, b) in enumerate(windows):
        ramp = np.ones(b - a, dtype="float32")
        if i > 0:
            ov = max(0, windows[i - 1][1] - a)
            ramp[:ov] = np.linspace(0, 1, ov, dtype="float32")
        if i + 1 < len(windows):
            ov = max(0, b - windows[i + 1][0])
            if ov:
                ramp[-ov:] = np.minimum(ramp[-ov:], np.linspace(1, 0, ov, dtype="float32"))
        weight[a:b] += ramp
        if plans[i] is None:
            continue
        y = np.load(cached(i))[:, : b - a]
        plan, rest = plans[i]
        for j, part in enumerate(names):
            if part in plan:
                stitched[j, a:b] += y[plan[part]].sum(0) * ramp
                sung[part] += 1
        if rest:
            stitched[-1, a:b] += y[rest].sum(0) * ramp
        total[a:b] += y.sum(0) * ramp
    stitched /= np.maximum(weight, 1e-6)
    total /= np.maximum(weight, 1e-6)

    residual = x - total
    consistency = float(10 * np.log10((x ** 2).sum() / max((residual ** 2).sum(), 1e-12))) if (x ** 2).sum() else 0.0
    details: dict[str, dict] = {}
    for j, part in enumerate(names):
        info = describe(stitched[j])
        if sung[part] and info["rms_dbfs"] > SILENT_DBFS and info["median_hz"] > 0:
            details[part] = {**info, "note": _note(info["median_hz"]), "windows": sung[part]}
        else:
            stitched[-1] += stitched[j]  # too faint to be a part: keep it with the leftovers
    # What the model left out goes with the leftovers, so the parts stay clean and everything adds up.
    stitched[-1] += residual
    del total, residual

    # Pass 4: cut every part out of the original audio at full quality (stereo, 44.1 kHz).
    kept = [names.index(p) for p in details] + [len(names)]
    paths = [out_dir / f"{p}.wav" for p in details] + [out_dir / "unassigned.wav"]

    def render_progress(bi: int, n: int) -> None:
        check_cancel()
        if report:
            report(f"Rebuilding the parts at full quality · block {bi + 1}/{n}",
                   MODEL_SHARE + (1 - MODEL_SHARE) * bi / n)

    levels = render_full_band(audio, stitched[kept], paths, render_progress)
    parts = {p: paths[i] for i, p in enumerate(details)}
    extra = paths[-1]
    if levels[-1] <= SILENT_DBFS:
        extra.unlink()
        extra = None

    warnings = part_warnings(details, centres)
    confidence = max(0.0, min(1.0, consistency / 20)) * (0.7 if any("same pitch" in w for w in warnings) else 1.0)

    shutil.rmtree(out_dir / ".chunks", ignore_errors=True)
    stats = {"total": len(windows), "computed": len(todo), "reused": reused, "silent": sum(silent)}
    return PartsResult(parts, extra, device, details, round(consistency, 1), round(confidence, 2), warnings, stats)
