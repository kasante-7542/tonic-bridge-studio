import os
import shutil
from pathlib import Path

import pytest

from tonicbridge import registry, separation


def test_collect_maps_model_stems_to_roles(tmp_path):
    entry = registry.load_registry()["aufr33-viperx-karaoke-melroformer"]
    names = [
        "vocals_(Vocals)_mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.wav",
        "vocals_(Instrumental)_mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.wav",
    ]
    for n in names:
        (tmp_path / n).write_bytes(b"RIFF")
    stems = separation._collect(entry, names, tmp_path)
    assert stems == {"lead": tmp_path / "lead.wav", "backing": tmp_path / "backing.wav"}
    assert (tmp_path / "lead.wav").exists() and not (tmp_path / names[0]).exists()


def test_collect_fails_when_a_stem_is_missing(tmp_path):
    entry = registry.load_registry()["kim-melband-roformer-vocals"]
    (tmp_path / "mix_(Vocals)_x.wav").write_bytes(b"RIFF")
    with pytest.raises(RuntimeError, match="instrumental"):
        separation._collect(entry, ["mix_(Vocals)_x.wav"], tmp_path)


@pytest.mark.real_models  # keeps the real separate(); the gate check runs before any model loads
def test_separate_refuses_models_outside_the_gate(tmp_path):
    with pytest.raises(registry.ModelNotAllowed):
        separation.separate("demucs", tmp_path / "x.wav", tmp_path)


SONG = os.environ.get("TB_TEST_SONG")


@pytest.mark.real_models
@pytest.mark.skipif(not (os.environ.get("TB_RUN_MODEL_TESTS") and shutil.which("ffmpeg")),
                    reason="set TB_RUN_MODEL_TESTS=1 (needs ffmpeg + model downloads)")
def test_real_models_separate_a_song(tmp_path):
    from tests.conftest import make_wav

    song = Path(SONG) if SONG else tmp_path / "tone.wav"
    if not SONG:
        song.write_bytes(make_wav(seconds=10))
    vocals = separation.separate("kim-melband-roformer-vocals", song, tmp_path / "sep")
    assert set(vocals.stems) == {"vocals", "instrumental"}
    split = separation.separate("aufr33-viperx-karaoke-melroformer", vocals.stems["vocals"], tmp_path / "lb")
    assert set(split.stems) == {"lead", "backing"}


def test_estimates_use_measured_speeds():
    kim = separation.estimate_minutes("kim-melband-roformer-vocals", 240, "cuda", loaded=True)
    assert kim == 16.8  # 4.2 min per audio minute on the T500
    assert separation.estimate_minutes("kim-melband-roformer-vocals", 240, "cuda") == 16.95  # + model load
    both = separation.estimate_minutes("kim-melband-roformer-vocals", 240, "cuda", loaded=True, helper_threads=6)
    assert 11 < both < 14  # GPU (slowed by contention) and a 6-thread CPU lane together
    assert separation.estimate_minutes("kim-melband-roformer-vocals", 240, "cpu", loaded=True) > kim
    karaoke = "aufr33-viperx-karaoke-melroformer"
    best = separation.estimate_minutes(karaoke, 240, "cuda", loaded=True)
    assert best == 2 * separation.estimate_minutes(karaoke, 240, "cuda", loaded=True, fast=True)


def test_fast_quality_halves_the_karaoke_overlap():
    reg = registry.load_registry()
    karaoke = reg["aufr33-viperx-karaoke-melroformer"]
    assert separation.overlap_for(karaoke, fast=False) == 2
    assert separation.overlap_for(karaoke, fast=True) == 1
    assert separation.overlap_for(reg["kim-melband-roformer-vocals"], fast=True) == 1  # already minimal


def test_compact_gpu_estimate_and_helper_policy(monkeypatch):
    from tonicbridge.config import settings

    monkeypatch.setattr(separation, "_compact_cuda", lambda device: device == "cuda")
    monkeypatch.setattr(separation, "_mem_available_gb", lambda: 12.0)
    monkeypatch.setattr(separation.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(settings, "cpu_helper", "auto")
    assert separation.cpu_helper_threads("cuda") == 0
    assert separation.estimate_minutes("kim-melband-roformer-vocals", 60, "cuda", loaded=True) == 1.73
    monkeypatch.setattr(settings, "cpu_helper", "on")
    assert separation.cpu_helper_threads("cuda") > 0


def test_fast_and_best_results_are_cached_separately(tmp_path, monkeypatch):
    from tests.conftest import CALLS, fake_run_model

    _small_chunks(monkeypatch)
    _noise(tmp_path / "in.wav", 2.0)
    seen = []

    def record_overlap(entry, audio, out_dir, device, on_window, overlap=None):
        seen.append(overlap)
        return fake_run_model(entry, audio, out_dir, device, on_window)

    monkeypatch.setattr(separation, "_run_model", record_overlap)
    separation.separate("aufr33-viperx-karaoke-melroformer", tmp_path / "in.wav", tmp_path / "out", fast=True)
    assert set(seen) == {1}
    seen.clear()
    separation.separate("aufr33-viperx-karaoke-melroformer", tmp_path / "in.wav", tmp_path / "out")
    assert set(seen) == {2}
    assert CALLS  # the fake model really ran


# --- chunked separation -------------------------------------------------------------------------

def _noise(path, seconds, sr=44100, silent=None):
    import numpy as np
    import soundfile as sf

    rng = np.random.default_rng(0)
    data = (rng.uniform(-0.5, 0.5, (int(seconds * sr), 2))).astype("float32")
    if silent:
        data[int(silent[0] * sr):int(silent[1] * sr)] = 0
    sf.write(str(path), data, sr, subtype="FLOAT")
    return data


def _small_chunks(monkeypatch):
    monkeypatch.setattr(separation, "CHUNK_S", 1.0)
    monkeypatch.setattr(separation, "PAD_S", 0.25)


def test_plan_chunks_covers_the_track_with_padded_windows():
    windows = separation.plan_chunks(10 * 100, 100, chunk_s=3, pad_s=0.5)
    assert windows == [(0, 350), (250, 650), (550, 950), (850, 1000)]
    assert separation.plan_chunks(0, 100) == [(0, 0)]


def test_chunked_identity_model_reproduces_the_input(tmp_path, monkeypatch):
    """With a pass-through model, chunking + crossfaded stitching must give back the input exactly."""
    import numpy as np
    import soundfile as sf
    from tests.conftest import CALLS

    _small_chunks(monkeypatch)
    src = _noise(tmp_path / "in.wav", 4.3)
    res = separation.separate("kim-melband-roformer-vocals", tmp_path / "in.wav", tmp_path / "out")
    assert res.chunks == {"total": 5, "computed": 5, "reused": 0, "silent": 0, "by_device": {"cpu": 5}, "rate": res.chunks["rate"]}
    assert len(CALLS) == 5
    for role in ("vocals", "instrumental"):
        out, sr = sf.read(str(res.stems[role]), dtype="float32")
        assert sr == 44100 and out.shape == src.shape
        assert np.abs(out - src).max() < 2 / 32768  # PCM-16 rounding only
    assert not (tmp_path / "out" / ".chunks").exists()  # cache removed once the stem is written


def test_silent_chunks_are_skipped(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    from tests.conftest import CALLS

    _small_chunks(monkeypatch)
    _noise(tmp_path / "in.wav", 5.0, silent=(0.5, 3.5))  # windows 1 and 2 (0.75 s – 3.25 s) are silent
    res = separation.separate("kim-melband-roformer-vocals", tmp_path / "in.wav", tmp_path / "out")
    assert res.chunks["silent"] == 2 and len(CALLS) == 3
    out, sr = sf.read(str(res.stems["vocals"]), dtype="float32")
    assert np.abs(out[int(1.5 * sr):int(2.5 * sr)]).max() == 0


def test_interrupted_separation_resumes_from_finished_chunks(tmp_path, monkeypatch):
    from tests.conftest import CALLS, fake_run_model

    _small_chunks(monkeypatch)
    _noise(tmp_path / "in.wav", 4.3)

    def crash_on_fourth(entry, audio, out_dir, device, on_window, overlap=None):
        if len(CALLS) == 3:
            CALLS.append(audio)
            raise RuntimeError("worker killed")
        return fake_run_model(entry, audio, out_dir, device, on_window)

    monkeypatch.setattr(separation, "_run_model", crash_on_fourth)
    with pytest.raises(RuntimeError, match="killed"):
        separation.separate("kim-melband-roformer-vocals", tmp_path / "in.wav", tmp_path / "out")

    monkeypatch.setattr(separation, "_run_model", fake_run_model)
    CALLS.clear()
    res = separation.separate("kim-melband-roformer-vocals", tmp_path / "in.wav", tmp_path / "out")
    assert len(CALLS) == 2 and res.chunks["reused"] == 3


def _slow_fake(seconds_by_device):
    import time

    from tests.conftest import fake_run_model

    def slow(entry, audio, out_dir, device, on_window, overlap=None):
        time.sleep(seconds_by_device[device])
        return fake_run_model(entry, audio, out_dir, device, on_window)
    return slow


def test_cancel_stops_between_windows(tmp_path, monkeypatch):
    from tests.conftest import CALLS

    _small_chunks(monkeypatch)
    monkeypatch.setattr(separation, "_run_model", _slow_fake({"cpu": 0.4}))
    _noise(tmp_path / "in.wav", 4.3)
    with pytest.raises(separation.Cancelled):
        separation.separate("kim-melband-roformer-vocals", tmp_path / "in.wav", tmp_path / "out",
                            cancelled=lambda: len(CALLS) >= 2)
    assert 2 <= len(CALLS) <= 3  # polled about once a second: stops within a chunk or so


def test_gpu_and_cpu_helper_share_the_chunks(tmp_path, monkeypatch):
    """The CPU helper takes chunks the GPU would not reach sooner; the result is identical."""
    import numpy as np
    import soundfile as sf

    from tonicbridge.config import settings

    _small_chunks(monkeypatch)
    monkeypatch.setattr(separation, "_pick_device", lambda: "cuda")
    monkeypatch.setattr(settings, "cpu_helper", "on")
    monkeypatch.setattr(separation, "_SPEED", {"kim-melband-roformer-vocals": {"cuda": 0.15, "cpu": 0.2}})
    monkeypatch.setattr(separation, "_LOAD_MINUTES", 0.0)
    monkeypatch.setattr(separation, "_run_model", _slow_fake({"cuda": 0.15, "cpu": 0.2}))
    src = _noise(tmp_path / "in.wav", 8.3)
    res = separation.separate("kim-melband-roformer-vocals", tmp_path / "in.wav", tmp_path / "out")
    by = res.chunks["by_device"]
    assert by["cuda"] >= 1 and by["cpu"] >= 1 and by["cuda"] + by["cpu"] == 9
    assert res.device == "cuda+cpu"
    out, _ = sf.read(str(res.stems["vocals"]), dtype="float32")
    assert np.abs(out - src).max() < 2 / 32768


def test_slow_helper_is_not_given_the_last_chunk(tmp_path, monkeypatch):
    from tonicbridge.config import settings

    _small_chunks(monkeypatch)
    monkeypatch.setattr(separation, "_pick_device", lambda: "cuda")
    monkeypatch.setattr(settings, "cpu_helper", "on")
    monkeypatch.setattr(separation, "_SPEED", {"kim-melband-roformer-vocals": {"cuda": 0.05, "cpu": 50.0}})
    monkeypatch.setattr(separation, "_LOAD_MINUTES", 0.0)
    _noise(tmp_path / "in.wav", 3.3)
    res = separation.separate("kim-melband-roformer-vocals", tmp_path / "in.wav", tmp_path / "out")
    assert res.chunks["by_device"] == {"cuda": 4, "cpu": 0}  # 1000x slower CPU: GPU keeps everything


def test_gpu_out_of_memory_hands_over_to_cpu(tmp_path, monkeypatch):
    import torch

    from tests.conftest import fake_run_model
    from tonicbridge.config import settings

    _small_chunks(monkeypatch)
    monkeypatch.setattr(separation, "_pick_device", lambda: "cuda")
    monkeypatch.setattr(settings, "cpu_helper", "off")

    def oom_on_gpu(entry, audio, out_dir, device, on_window, overlap=None):
        if device == "cuda":
            raise torch.OutOfMemoryError("CUDA out of memory")
        return fake_run_model(entry, audio, out_dir, device, on_window)

    monkeypatch.setattr(separation, "_run_model", oom_on_gpu)
    _noise(tmp_path / "in.wav", 2.3)
    msgs = []
    res = separation.separate("kim-melband-roformer-vocals", tmp_path / "in.wav", tmp_path / "out",
                              report=lambda m, f=None: msgs.append(m))
    assert res.chunks["by_device"] == {"cuda": 0, "cpu": 3} and res.device == "cpu"
    assert any("out of memory" in m for m in msgs)


def test_failure_in_a_lane_is_raised(tmp_path, monkeypatch):
    _small_chunks(monkeypatch)

    def broken(entry, audio, out_dir, device, on_window, overlap=None):
        raise ValueError("bad model output")

    monkeypatch.setattr(separation, "_run_model", broken)
    _noise(tmp_path / "in.wav", 2.3)
    with pytest.raises(ValueError, match="bad model output"):
        separation.separate("kim-melband-roformer-vocals", tmp_path / "in.wav", tmp_path / "out")


def test_progress_reports_fraction_and_time_left(tmp_path, monkeypatch):
    _small_chunks(monkeypatch)
    monkeypatch.setattr(separation, "REPORT_EVERY_S", 0)
    _noise(tmp_path / "in.wav", 30.0)
    seen = []
    separation.separate("kim-melband-roformer-vocals", tmp_path / "in.wav", tmp_path / "out",
                        report=lambda msg, frac=None: seen.append((msg, frac)))
    fracs = [f for _, f in seen if f is not None]
    assert fracs[0] == 0 and fracs[-1] == 1 and fracs == sorted(fracs)
    assert "0/30 chunks" in seen[0][0] and "about 4 min left" in seen[0][0]  # 44.5 s of windows x 5.2
