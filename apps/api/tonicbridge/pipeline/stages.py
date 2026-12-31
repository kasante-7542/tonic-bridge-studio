"""Audio separation stages for full choir vocals and lead/backing arrangements."""

import shutil
import subprocess
from pathlib import Path

from .. import harmony, registry
from ..audio_analysis import SILENT_DBFS
from .stage import Stage, StageContext, StageOutput


def _placeholder(src: Path, dst: Path) -> Path:
    shutil.copyfile(src, dst)
    return dst


def _trim(path: Path, start_s: float, length_s: float) -> None:
    """Keep only [start_s, start_s + length_s) of a WAV, in place."""
    import soundfile as sf

    info = sf.info(str(path))
    start = min(int(start_s * info.samplerate), info.frames)
    data, sr = sf.read(str(path), start=start, frames=int(length_s * info.samplerate), always_2d=True)
    if len(data) == 0:
        raise ValueError(f"Preview starts at {start_s:.0f} s but the song is only {info.frames / sr:.0f} s long")
    sf.write(str(path), data, sr, subtype="PCM_16")


def _fmt_minutes(m: float) -> str:
    m = max(1, round(m))
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def estimate_job_minutes(audio_s: float, fast: bool, device: str, options: dict) -> float:
    from ..separation import cpu_helper_threads, estimate_minutes

    helper = cpu_helper_threads(device)
    sep = sum(estimate_minutes(s.model_id, audio_s, device, fast=fast, helper_threads=helper)
              for s in pipeline_for(options) if isinstance(s, (SeparateVocals, LeadBacking)))
    return sep + harmony.estimate_minutes(audio_s, device)


class Prepare:
    name, label = "prepare", "Prepare audio"

    def run(self, ctx: StageContext) -> StageOutput:
        src = ctx.inputs["source"]
        out = ctx.workdir / "mix.wav"
        if shutil.which("ffmpeg"):
            subprocess.run(
                ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
                 "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(out)],
                check=True,
            )
            prov, msg = {"engine": "ffmpeg", "format": "wav/44.1k/stereo"}, "Decoded to 44.1 kHz stereo WAV"
        elif src.suffix.lower() != ".wav":
            raise RuntimeError("ffmpeg is required to decode this file — install it (winget install Gyan.FFmpeg), then open a new terminal")
        else:
            _placeholder(src, out)
            prov, msg = {"engine": "copy", "placeholder": True}, "ffmpeg not found: WAV used as-is"

        from ..audio_analysis import duration_s
        from ..separation import _pick_device

        length = ctx.options.get("preview_length")
        if length:
            start = float(ctx.options.get("preview_start") or 0)
            _trim(out, start, float(length))
            prov["preview"] = {"start_s": start, "length_s": float(length)}
            msg += f" · preview {int(start) // 60}:{int(start) % 60:02d} + {float(length):.0f} s"
        secs = duration_s(out)
        device = _pick_device()
        mins = estimate_job_minutes(secs, ctx.fast, device, ctx.options)
        prov.update(duration_s=round(secs, 1), quality="fast" if ctx.fast else "best")
        msg += f" · {int(secs) // 60}:{int(secs) % 60:02d} long · expect about {_fmt_minutes(mins)} on {device.upper()}"
        return StageOutput({"mix": out}, provenance=prov, message=msg)


def _run_separator(model_id: str, audio: Path, ctx: StageContext) -> tuple[dict[str, Path], dict]:
    from .. import separation
    from ..audio_analysis import levels

    result = separation.separate(model_id, audio, ctx.workdir, report=ctx.report, cancelled=ctx.cancelled,
                                 fast=ctx.fast)
    lv = levels(result.stems)
    return result.stems, {"model": model_id, "device": result.device, "origin": "recovered", "levels_dbfs": lv,
                          "chunks": result.chunks, "overlap": result.overlap}


def _level(path: Path) -> float:
    from ..audio_analysis import rms_dbfs

    return rms_dbfs(path)


def _done_message(prov: dict) -> str:
    msg = f"Separated on {prov['device'].upper()}"
    c = prov.get("chunks") or {}
    extra = []
    if c.get("silent"):
        extra.append(f"{c['silent']} silent chunk{'s' * (c['silent'] != 1)} skipped")
    if c.get("reused"):
        extra.append(f"resumed: {c['reused']} chunk{'s' * (c['reused'] != 1)} reused")
    return msg + (f" ({', '.join(extra)})" if extra else "")


class SeparateVocals:
    name, label = "separate", "Vocals / instrumental"
    model_id = "kim-melband-roformer-vocals"

    def run(self, ctx: StageContext) -> StageOutput:
        stems, prov = _run_separator(self.model_id, ctx.inputs["mix"], ctx)
        msg = _done_message(prov)
        if prov["levels_dbfs"]["vocals"] < SILENT_DBFS:
            msg += " — no vocals detected (instrumental track?)"
        return StageOutput(stems, provenance=prov, message=msg)


class LeadBacking:
    name, label = "lead_backing", "Lead / backing stack"
    model_id = "aufr33-viperx-karaoke-melroformer"

    def run(self, ctx: StageContext) -> StageOutput:
        stems, prov = _run_separator(self.model_id, ctx.inputs["vocals"], ctx)
        msg = _done_message(prov)
        if prov["levels_dbfs"]["backing"] < SILENT_DBFS:
            msg += " — backing stack is near-silent: this song may have no harmonies"
        return StageOutput(stems, provenance=prov, message=msg)


class Harmonies:
    name, label = "harmonies", "Harmony parts (S / A / T / Bar)"
    model_id = "sepacap"
    source = "backing"
    centres = harmony.BACKING_CENTRES

    def run(self, ctx: StageContext) -> StageOutput:
        audio = ctx.inputs[self.source]
        prov = {"model": self.model_id, "voice_map": dict(zip(harmony.SATB_CENTRES, self.centres)),
                "origin": "recovered", "source": self.source}
        if _level(audio) < SILENT_DBFS:
            return StageOutput({}, confidence=0.0, provenance={**prov, "skipped": f"silent {self.source}"},
                               message=f"Skipped: the {self.source} stem is silent, so there are no harmonies to split")
        res = harmony.separate_parts(audio, ctx.workdir, report=ctx.report, cancelled=ctx.cancelled, centres=self.centres)
        arts = dict(res.parts)
        if res.unassigned:
            arts["unassigned"] = res.unassigned
        prov.update(device=res.device, parts=res.details, consistency_db=res.consistency_db,
                    warnings=res.warnings, chunks=res.windows)
        found = " · ".join(f"{p[:3].title()} {d['note']}" for p, d in res.details.items()) or "no pitched voices found"
        msg = f"{found} (parts add up to the {self.source} within {res.consistency_db:.0f} dB)"
        if res.warnings:
            msg += " — " + "; ".join(res.warnings)
        return StageOutput(arts, confidence=res.confidence, provenance=prov, message=msg)


class ChoirHarmonies(Harmonies):
    label = "Choir parts (S / A / T / B)"
    source = "vocals"
    centres = harmony.SATB_CENTRES


class Transcribe:
    name, label = "transcribe", "Transcribe notes"
    model_id = "basic-pitch"

    def run(self, ctx: StageContext) -> StageOutput:
        registry.require(self.model_id)
        return StageOutput(kind="midi", provenance={"model": self.model_id, "placeholder": True},
                           message="Placeholder: transcription runs in Phase 3")


def pipeline_for(options: dict) -> list[Stage]:
    if options.get("arrangement") == "choir":
        return [Prepare(), SeparateVocals(), ChoirHarmonies()]
    # Jobs created before arrangement was introduced also resume on this path.
    return [Prepare(), SeparateVocals(), LeadBacking(), Harmonies(), Transcribe()]
