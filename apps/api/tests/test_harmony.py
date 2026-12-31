"""Harmony splitting around SepACap: windows, voice tracking across windows, naming parts by pitch.
The model itself is faked (see conftest.fake_run_window): it splits by frequency band and shuffles its
outputs on every window, as the real model's outputs have no fixed order."""

import numpy as np
import pytest
import soundfile as sf

from tonicbridge import harmony, separation

# One sine per part, inside the fake model's bands: baritone < 200 Hz < tenor < 300 < alto < 420 < soprano
CHOIR = {"soprano": 523.25, "alto": 349.23, "tenor": 246.94, "baritone": 130.81}


def _choir(path, seconds=10.5, sr=44100, parts=CHOIR, silent=None):
    t = np.arange(int(seconds * sr)) / sr
    voices = {p: 0.1 * np.sin(2 * np.pi * f * t) for p, f in parts.items()}
    mix = sum(voices.values())
    if silent:
        mix[int(silent[0] * sr):int(silent[1] * sr)] = 0
    sf.write(str(path), np.stack([mix, mix], 1), sr, subtype="FLOAT")
    return voices


def test_plan_windows_overlap_and_end_exactly():
    assert harmony.plan_windows(10, 4, 3) == [(0, 4), (3, 7), (6, 10)]
    assert harmony.plan_windows(11, 4, 3) == [(0, 4), (3, 7), (6, 10), (7, 11)]
    assert harmony.plan_windows(3, 4, 3) == [(0, 3)]


def test_four_part_choir_is_split_tracked_and_named(tmp_path):
    from tests.conftest import HARMONY_CALLS

    voices = _choir(tmp_path / "backing.wav")
    res = harmony.separate_parts(tmp_path / "backing.wav", tmp_path / "out")
    assert len(HARMONY_CALLS) == 4  # 10.5 s in 4 s windows, 3 s apart
    assert list(res.parts) == ["soprano", "alto", "tenor", "baritone"]
    assert {p: d["note"] for p, d in res.details.items()} == {
        "soprano": "C5", "alto": "F4", "tenor": "B3", "baritone": "C3"}
    for part, ref in voices.items():
        y, sr = sf.read(str(res.parts[part]))
        assert sr == 44100 and y.shape[1] == 2 and abs(len(y) - len(ref)) <= 2
        y = y.mean(1)
        n = min(len(y), len(ref))
        err = y[int(0.5 * sr):n - int(0.5 * sr)] - ref[int(0.5 * sr):n - int(0.5 * sr)]
        # each part matches its own voice all the way through: tracking never swapped voices between windows
        assert 10 * np.log10(np.mean(ref ** 2) / np.mean(err ** 2)) > 20, part
    assert res.consistency_db > 20 and res.confidence == 1.0 and not res.warnings
    assert res.unassigned is None
    assert not (tmp_path / "out" / ".chunks").exists()


def test_three_voices_are_named_by_range(tmp_path):
    _choir(tmp_path / "b.wav", parts={"soprano": 523.25, "alto": 349.23, "tenor": 246.94})
    res = harmony.separate_parts(tmp_path / "b.wav", tmp_path / "out")
    assert list(res.parts) == ["soprano", "alto", "tenor"]
    assert res.warnings == ["no baritone line found"]


def test_silent_windows_are_skipped(tmp_path):
    from tests.conftest import HARMONY_CALLS

    _choir(tmp_path / "b.wav", seconds=13, silent=(2.9, 10.1))  # windows 3-7 s and 6-10 s are silent
    res = harmony.separate_parts(tmp_path / "b.wav", tmp_path / "out")
    assert res.windows["silent"] == 2 and len(HARMONY_CALLS) == 2
    y, sr = sf.read(str(res.parts["soprano"]))
    assert np.abs(y[int(6.2 * sr):int(6.8 * sr)]).max() < 1e-3


def test_resume_reuses_finished_windows(tmp_path, monkeypatch):
    from tests.conftest import HARMONY_CALLS, fake_run_window

    _choir(tmp_path / "b.wav")

    def crash_third(model, seg, device):
        if len(HARMONY_CALLS) == 2:
            raise RuntimeError("worker killed")
        return fake_run_window(model, seg, device)

    monkeypatch.setattr(harmony, "_run_window", crash_third)
    with pytest.raises(RuntimeError):
        harmony.separate_parts(tmp_path / "b.wav", tmp_path / "out")
    monkeypatch.setattr(harmony, "_run_window", fake_run_window)
    res = harmony.separate_parts(tmp_path / "b.wav", tmp_path / "out")
    assert res.windows["reused"] == 2 and res.windows["computed"] == 2
    assert list(res.parts) == ["soprano", "alto", "tenor", "baritone"]


def test_cancel_stops_between_windows(tmp_path):
    from tests.conftest import HARMONY_CALLS

    _choir(tmp_path / "b.wav")
    with pytest.raises(separation.Cancelled):
        harmony.separate_parts(tmp_path / "b.wav", tmp_path / "out", cancelled=lambda: len(HARMONY_CALLS) >= 2)
    assert len(HARMONY_CALLS) == 2


def _d(rms, hz, flat=0.01):
    return {"rms_dbfs": rms, "median_hz": hz, "flatness": flat}


def test_noisy_output_is_not_a_part():
    lines, other = harmony.window_lines([_d(-20, 500), _d(-22, 300, flat=0.6), _d(-120, 0, flat=1)])
    assert [ln["outputs"] for ln in lines] == [[0]] and other == [1]  # vocal percussion is left over
    mapping, extra = harmony.name_lines(lines, harmony.BACKING_CENTRES)
    assert mapping == {"soprano": 0} and extra == []


def test_outputs_on_one_pitch_are_one_line():
    lines, other = harmony.window_lines([_d(-20, 440), _d(-26, 445), _d(-21, 330), _d(-22, 220), _d(-23, 147)])
    assert [ln["outputs"] for ln in lines] == [[0, 1], [2], [3], [4]] and other == []


def test_resting_parts_follow_the_song():
    full = [_d(-20, 600), _d(-20, 500), _d(-20, 400), _d(-20, 300)]  # a high arrangement
    plans = harmony.plan_parts([full, None, [_d(-20, 405)]])
    assert plans[0][0] == {"soprano": [0], "alto": [1], "tenor": [2], "baritone": [3]}
    assert plans[1] is None
    # 405 Hz is near this song's tenor, though it would be an alto by the fixed priors (alto 370, tenor 262)
    assert plans[2] == ({"tenor": [0]}, [])


def test_a_voice_spread_over_outputs_stays_whole(tmp_path, monkeypatch):
    from tests.conftest import fake_run_window

    def spread_soprano(model, seg, device):
        y = fake_run_window(model, seg, device)
        top = int(np.argmax([np.abs(np.fft.rfft(o))[400 * len(seg) // 24000:].sum() for o in y]))
        spare = int(np.flatnonzero(np.abs(y).max(1) == 0)[0])
        y[spare], y[top] = 0.3 * y[top], 0.7 * y[top]  # as SepACap does with doubled singers
        return y

    monkeypatch.setattr(harmony, "_run_window", spread_soprano)
    voices = _choir(tmp_path / "b.wav")
    res = harmony.separate_parts(tmp_path / "b.wav", tmp_path / "out")
    assert list(res.parts) == ["soprano", "alto", "tenor", "baritone"] and res.unassigned is None
    y, sr = sf.read(str(res.parts["soprano"]))
    ref, y = voices["soprano"][sr:-sr], y.mean(1)[sr:-sr]
    assert 10 * np.log10(np.mean(ref ** 2) / np.mean((y - ref) ** 2)) > 20


def test_parts_keep_highs_and_stereo_and_add_up(tmp_path):
    sr = 44100
    t = np.arange(int(10.5 * sr)) / sr
    mix = sum(0.1 * np.sin(2 * np.pi * f * t) for f in CHOIR.values())
    air = 0.02 * np.sin(2 * np.pi * 14000 * t)  # above SepACap's 12 kHz limit
    left, right = mix + air, 0.5 * mix + air     # parts panned left of centre
    sf.write(str(tmp_path / "b.wav"), np.stack([left, right], 1), sr, subtype="FLOAT")
    res = harmony.separate_parts(tmp_path / "b.wav", tmp_path / "out")
    outs = [sf.read(str(p))[0] for p in res.parts.values()] + ([sf.read(str(res.unassigned))[0]] if res.unassigned else [])
    total = sum(outs)
    src = np.stack([left, right], 1)
    inner = slice(sr, -sr)
    err = total[inner] - src[inner]
    assert 10 * np.log10(np.mean(src[inner] ** 2) / np.mean(err ** 2)) > 30  # nothing lost, highs included
    spec = np.abs(np.fft.rfft(total[inner, 0]))
    k = round(14000 * len(total[inner]) / sr)
    assert spec[k - 2:k + 3].max() > 0.5 * np.abs(np.fft.rfft(src[inner, 0]))[k - 2:k + 3].max()
    alto = sf.read(str(res.parts["alto"]))[0][inner]
    ratio = np.sqrt(np.mean(alto[:, 1] ** 2) / np.mean(alto[:, 0] ** 2))
    assert 0.45 < ratio < 0.6  # the part keeps its place in the stereo image


def test_unison_parts_are_flagged():
    details = {"soprano": {"median_hz": 440.0}, "alto": {"median_hz": 445.0},
               "tenor": {"median_hz": 262.0}, "baritone": {"median_hz": 165.0}}
    assert harmony.part_warnings(details) == [
        "soprano and alto sit on the same pitch — one voice may have been split in two"]


def test_download_is_verified(tmp_path, monkeypatch):
    from tonicbridge import registry
    from tonicbridge.config import settings

    monkeypatch.setattr(settings, "model_dir", tmp_path)
    entry = registry.load_registry()["sepacap"]

    def fake_download(url, dest, sha):
        assert "/resolve/15aa140133f29e4358900f8ab0f3a3732c450fc5/" in url and sha
        dest.write_bytes(b"tampered")

    monkeypatch.setattr(harmony, "_download", fake_download)
    with pytest.raises(Exception, match="sha256|mismatch"):
        harmony.ensure_files(entry)


@pytest.mark.real_models
@pytest.mark.skipif(not __import__("os").environ.get("TB_RUN_MODEL_TESTS"), reason="set TB_RUN_MODEL_TESTS=1")
def test_real_sepacap_loads_strictly_and_runs(tmp_path):
    _choir(tmp_path / "b.wav", seconds=5)
    res = harmony.separate_parts(tmp_path / "b.wav", tmp_path / "out")
    assert res.windows["computed"] == 2 and res.consistency_db > 3
