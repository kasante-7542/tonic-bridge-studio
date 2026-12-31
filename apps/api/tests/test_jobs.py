from pathlib import Path

import pytest


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_job_runs_end_to_end(client, wav_bytes):
    r = client.post("/jobs", files={"file": ("song.wav", wav_bytes, "audio/wav")})
    assert r.status_code == 201, r.text
    job_id = r.json()["id"]

    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "done", job
    assert job["progress"] == 1.0
    assert job["consent_training"] is False  # uploads never train models by default
    assert [s["name"] for s in job["stages"]] == ["prepare", "separate", "lead_backing", "harmonies", "transcribe"]
    assert all(s["status"] == "done" for s in job["stages"])

    roles = {a["role"] for a in job["artifacts"]}
    assert {"mix", "vocals", "instrumental", "lead", "backing", "soprano"} <= roles  # a 440 Hz tone = one soprano

    sep = next(s for s in job["stages"] if s["name"] == "separate")
    assert sep["provenance"]["model"] == "kim-melband-roformer-vocals"
    assert sep["provenance"]["origin"] == "recovered"
    assert set(sep["provenance"]["levels_dbfs"]) == {"vocals", "instrumental"}
    assert "placeholder" not in sep["provenance"]

    harmony = next(s for s in job["stages"] if s["name"] == "harmonies")
    assert harmony["provenance"]["model"] == "sepacap"
    assert harmony["provenance"]["voice_map"]["bass"] == "baritone"
    assert "placeholder" not in harmony["provenance"]
    assert harmony["provenance"]["parts"]["soprano"]["note"] == "A4"
    assert "no alto, tenor, baritone line found" in harmony["message"]

    parts = client.get(f"/jobs/{job_id}/parts").json()
    assert {p["role"] for p in parts} == {"lead", "backing", "soprano"}

    audio = client.get(f"/artifacts/{parts[0]['id']}/file")
    assert audio.status_code == 200 and audio.content[:4] == b"RIFF"


def test_events_stream_reports_final_state(client, wav_bytes):
    job_id = client.post("/jobs", files={"file": ("a.wav", wav_bytes)}).json()["id"]
    with client.stream("GET", f"/jobs/{job_id}/events") as r:
        body = "".join(r.iter_text())
    assert '"status":"done"' in body


@pytest.mark.parametrize("tones", [{"soprano": 520, "alto": 350, "tenor": 245, "bass": 130}, {"bass": 130}, {}])
def test_full_choir_upload_recovers_only_present_parts(client, tones):
    import io

    import numpy as np
    import soundfile as sf

    from tests.conftest import CALLS

    t = np.arange(44100) / 44100
    signal = sum((0.1 * np.sin(2 * np.pi * hz * t) for hz in tones.values()), np.zeros_like(t))
    wav = io.BytesIO()
    sf.write(wav, signal, 44100, format="WAV")
    r = client.post("/jobs", files={"file": ("choir.wav", wav.getvalue())}, data={"arrangement": "choir"})
    assert r.status_code == 201, r.text
    job_id = r.json()["id"]
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "done" and job["progress"] == 1, job
    assert job["options"]["arrangement"] == "choir"
    assert [s["name"] for s in job["stages"]] == ["prepare", "separate", "harmonies"]
    assert len(CALLS) == int(bool(tones))  # one vocal separator pass; no karaoke pass
    assert {a["role"] for a in job["artifacts"]} == {"mix", "vocals", "instrumental", *tones}
    stage = _stage(job, "harmonies")
    assert stage["provenance"]["source"] == "vocals"
    parts = client.get(f"/jobs/{job_id}/parts").json()
    assert {p["role"] for p in parts} == set(tones)
    if not tones:
        assert stage["provenance"]["skipped"] == "silent vocals"
        return
    if len(tones) == 1:
        assert "no soprano, alto, tenor line found" in stage["message"]
    bass = next(p for p in parts if p["role"] == "bass")
    audio = client.get(f"/artifacts/{bass['id']}/file")
    assert audio.status_code == 200 and 'bass.wav' in audio.headers['content-disposition']
    samples, rate = sf.read(io.BytesIO(audio.content))
    samples = samples.mean(1) if samples.ndim == 2 else samples  # parts keep the source's stereo
    peak_hz = np.argmax(abs(np.fft.rfft(samples))) * rate / len(samples)
    assert abs(peak_hz - tones["bass"]) < 2


def test_rejects_bad_uploads(client):
    assert client.post("/jobs", files={"file": ("notes.txt", b"hello")}).status_code == 415
    assert client.post("/jobs", files={"file": ("empty.wav", b"")}).status_code == 400


def test_delete_removes_job_and_files(client, wav_bytes):
    job_id = client.post("/jobs", files={"file": ("b.wav", wav_bytes)}).json()["id"]
    from tonicbridge.config import settings

    folder = Path(settings.data_dir) / "jobs" / job_id
    assert folder.exists()
    assert client.delete(f"/jobs/{job_id}").status_code == 204
    assert client.get(f"/jobs/{job_id}").status_code == 404
    assert not folder.exists()


def test_models_endpoint_lists_registry(client):
    models = {m["id"]: m for m in client.get("/models").json()}
    assert models["sepacap"]["status"] == "dev_only"
    assert "jaCappella" in models["sepacap"]["licence"]["data"]


def test_silent_backing_is_reported(client, wav_bytes, monkeypatch):
    import numpy as np
    import soundfile as sf

    from tests.conftest import fake_run_model
    from tonicbridge import separation

    def silent_backing(entry, audio, out_dir, device, on_window, overlap=None):
        stems = fake_run_model(entry, audio, out_dir, device, on_window)
        if "backing" in stems:
            data, sr = sf.read(stems["backing"])
            sf.write(stems["backing"], np.zeros_like(data), sr)
        return stems

    monkeypatch.setattr(separation, "_run_model", silent_backing)
    job_id = client.post("/jobs", files={"file": ("solo.wav", wav_bytes)}).json()["id"]
    stage = next(s for s in client.get(f"/jobs/{job_id}").json()["stages"] if s["name"] == "lead_backing")
    assert "no harmonies" in stage["message"]
    # Postgres JSON rejects NaN/Infinity: silence must be stored as a finite floor.
    import json
    json.dumps(stage["provenance"], allow_nan=False)
    assert stage["provenance"]["levels_dbfs"]["backing"] == -120.0


def test_failure_while_saving_results_still_fails_the_job(client, wav_bytes, monkeypatch):
    """Reproduces the Postgres -Infinity crash: the stage succeeds but committing its provenance fails."""
    from tonicbridge.pipeline import stages

    original = stages.Transcribe.run

    def bad_run(self, ctx):
        out = original(self, ctx)
        out.provenance = {"unserialisable": object()}  # JSON encoding fails at commit time
        return out

    monkeypatch.setattr(stages.Transcribe, "run", bad_run)
    job_id = client.post("/jobs", files={"file": ("c.wav", wav_bytes)}).json()["id"]
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "failed"
    transcribe = next(s for s in job["stages"] if s["name"] == "transcribe")
    assert transcribe["status"] == "failed"
    assert job["stages"][0]["status"] == "done"  # earlier stages keep their results


def test_mp3_without_ffmpeg_fails_clearly(client, monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "which", lambda _: None)
    job = client.post("/jobs", files={"file": ("song.mp3", b"ID3fake")}).json()
    job = client.get(f"/jobs/{job['id']}").json()
    assert job["status"] == "failed"
    assert "ffmpeg" in job["error"]


def _stage(job: dict, name: str) -> dict:
    return next(s for s in job["stages"] if s["name"] == name)


def test_worker_start_resumes_interrupted_jobs(client, wav_bytes):
    from tests.conftest import CALLS
    from tonicbridge.celery_app import resume_interrupted_jobs
    from tonicbridge.db import SessionLocal
    from tonicbridge.models import Job

    job_id = client.post("/jobs", files={"file": ("d.wav", wav_bytes)}).json()["id"]
    with SessionLocal() as db:  # simulate a worker killed during lead_backing
        job = db.get(Job, job_id)
        job.status = "running"
        job.options = {"quality": "fast"}  # persisted before the arrangement option existed
        for run in job.stages[2:]:
            run.status = "queued"
        job.stages[2].status = "running"
        db.commit()
    CALLS.clear()
    assert job_id in resume_interrupted_jobs()  # eager mode: the resumed job runs right here
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "done"
    assert len(CALLS) == 1  # only lead_backing (and the stages after it) ran again, not vocal separation
    roles = [a["role"] for a in job["artifacts"]]
    assert sorted(roles) == sorted(set(roles))  # no duplicate artifacts from the interrupted attempt


def test_duplicate_delivery_does_not_rerun_a_finished_job(client, wav_bytes):
    from tests.conftest import CALLS
    from tonicbridge.pipeline.runner import run_pipeline

    job_id = client.post("/jobs", files={"file": ("e.wav", wav_bytes)}).json()["id"]
    CALLS.clear()
    run_pipeline(job_id)
    assert CALLS == [] and client.get(f"/jobs/{job_id}").json()["status"] == "done"


def test_cancel_mid_stage_then_resume(client, wav_bytes, monkeypatch):
    from tests.conftest import CALLS, fake_run_model
    from tonicbridge import separation
    from tonicbridge.db import SessionLocal
    from tonicbridge.models import Job

    state = {"job": None}

    def cancel_during_lead_backing(entry, audio, out_dir, device, on_window, overlap=None):
        if entry.id.startswith("aufr33"):  # the user presses Cancel while lead/backing runs
            with SessionLocal() as db:
                db.get(Job, state["job"]).status = "cancelled"
                db.commit()
        return fake_run_model(entry, audio, out_dir, device, on_window)

    monkeypatch.setattr(separation, "_run_model", cancel_during_lead_backing)

    # Create the job without running it, so the test knows its id before the worker starts.
    from tonicbridge.celery_app import run_job
    monkeypatch.setattr(run_job, "delay", lambda _id: None)
    job_id = client.post("/jobs", files={"file": ("f.wav", wav_bytes)}).json()["id"]
    state["job"] = job_id
    run_job(job_id)

    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "cancelled"
    assert _stage(job, "separate")["status"] == "done"
    # the fake finishes lead/backing's only chunk instantly, so the cancel lands at the next stage boundary
    stopped = [s["name"] for s in job["stages"] if s["status"] == "cancelled"]
    assert stopped and stopped[0] in ("lead_backing", "harmonies")
    assert _stage(job, "transcribe")["status"] == "queued"

    monkeypatch.setattr(separation, "_run_model", fake_run_model)
    monkeypatch.setattr(run_job, "delay", lambda _id: run_job(_id))
    CALLS.clear()
    r = client.post(f"/jobs/{job_id}/resume")
    assert r.status_code == 200, r.text
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "done"
    assert len(CALLS) <= 1  # separate is not rerun; at most lead/backing's chunk is redone


def test_cancel_and_resume_refuse_wrong_states(client, wav_bytes):
    job_id = client.post("/jobs", files={"file": ("g.wav", wav_bytes)}).json()["id"]  # runs to done
    assert client.post(f"/jobs/{job_id}/cancel").status_code == 409
    assert client.post(f"/jobs/{job_id}/resume").status_code == 409


def test_cancel_a_queued_job(client, wav_bytes, monkeypatch):
    from tonicbridge.celery_app import run_job

    monkeypatch.setattr(run_job, "delay", lambda _id: None)
    job_id = client.post("/jobs", files={"file": ("h.wav", wav_bytes)}).json()["id"]
    assert client.post(f"/jobs/{job_id}/cancel").json()["status"] == "cancelled"
    run_job(job_id)  # the queued task arrives later: it must not start
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "cancelled" and _stage(job, "prepare")["status"] == "cancelled"


def test_upload_options_preview_and_quality(client, monkeypatch):
    from tests.conftest import make_wav

    r = client.post("/jobs", files={"file": ("long.wav", make_wav(seconds=12))},
                    data={"quality": "best", "preview_start": "3", "preview_length": "5"})
    assert r.status_code == 201, r.text
    job = client.get(f"/jobs/{r.json()['id']}").json()
    assert job["status"] == "done", job
    assert job["options"] == {"quality": "best", "arrangement": "backing", "preview_start": 3.0, "preview_length": 5.0}
    prep = _stage(job, "prepare")
    assert prep["provenance"]["duration_s"] == 5.0 and prep["provenance"]["quality"] == "best"
    assert "preview 0:03" in prep["message"] and "expect about" in prep["message"]
    assert _stage(job, "lead_backing")["provenance"]["overlap"] == 2


def test_default_quality_is_fast(client, wav_bytes):
    job = client.get(f"/jobs/{client.post('/jobs', files={'file': ('q.wav', wav_bytes)}).json()['id']}").json()
    assert job["options"] == {"quality": "fast", "arrangement": "backing"}
    assert _stage(job, "lead_backing")["provenance"]["overlap"] == 1


def test_bad_options_are_rejected(client, wav_bytes):
    assert client.post("/jobs", files={"file": ("a.wav", wav_bytes)}, data={"arrangement": "trio"}).status_code == 422
    assert client.post("/jobs", files={"file": ("a.wav", wav_bytes)}, data={"quality": "turbo"}).status_code == 422
    assert client.post("/jobs", files={"file": ("a.wav", wav_bytes)}, data={"preview_length": "1"}).status_code == 422


def test_preview_past_the_end_fails_clearly(client, wav_bytes):
    job_id = client.post("/jobs", files={"file": ("s.wav", wav_bytes)},
                         data={"preview_start": "60", "preview_length": "30"}).json()["id"]
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "failed" and "only 1 s long" in job["error"]


def test_deleting_a_running_job_stops_the_worker(client, wav_bytes, monkeypatch):
    from tests.conftest import fake_run_model
    from tonicbridge import separation
    from tonicbridge.celery_app import run_job

    monkeypatch.setattr(run_job, "delay", lambda _id: None)
    job_id = client.post("/jobs", files={"file": ("del.wav", wav_bytes)}).json()["id"]

    def delete_mid_run(entry, audio, out_dir, device, on_window, overlap=None):
        client.delete(f"/jobs/{job_id}")
        return fake_run_model(entry, audio, out_dir, device, on_window)

    monkeypatch.setattr(separation, "_run_model", delete_mid_run)
    run_job(job_id)  # must return quietly, not crash or keep processing
    assert client.get(f"/jobs/{job_id}").status_code == 404


def test_silent_backing_skips_harmonies(client, wav_bytes, monkeypatch):
    import numpy as np
    import soundfile as sf

    from tests.conftest import HARMONY_CALLS, fake_run_model
    from tonicbridge import separation

    def silent_backing(entry, audio, out_dir, device, on_window, overlap=None):
        stems = fake_run_model(entry, audio, out_dir, device, on_window)
        if "backing" in stems:
            data, sr = sf.read(stems["backing"])
            sf.write(stems["backing"], np.zeros_like(data), sr)
        return stems

    monkeypatch.setattr(separation, "_run_model", silent_backing)
    job = client.get(f"/jobs/{client.post('/jobs', files={'file': ('x.wav', wav_bytes)}).json()['id']}").json()
    stage = _stage(job, "harmonies")
    assert stage["status"] == "done" and "Skipped" in stage["message"] and HARMONY_CALLS == []


def test_preview_and_peaks_for_the_mixer(client, monkeypatch):
    from tests.conftest import make_wav

    job_id = client.post("/jobs", files={"file": ("p.wav", make_wav(seconds=3))}).json()["id"]
    art = next(a for a in client.get(f"/jobs/{job_id}").json()["artifacts"] if a["role"] == "instrumental")
    full = client.get(f"/artifacts/{art['id']}/file")
    prev = client.get(f"/artifacts/{art['id']}/preview")
    assert prev.status_code == 200 and prev.headers["content-type"] == "audio/mp4"
    assert prev.content[4:8] == b"ftyp" and len(prev.content) < len(full.content) / 4
    assert "immutable" in prev.headers["cache-control"]
    peaks = client.get(f"/artifacts/{art['id']}/peaks").json()
    assert abs(peaks["duration"] - 3.0) < 0.01 and len(peaks["peaks"]) == 2000
    assert 0.1 < max(peaks["peaks"]) < 0.3
    assert client.get("/artifacts/nope/preview").status_code == 404


def test_peaks_match_a_direct_scan(tmp_path):
    import numpy as np
    import soundfile as sf

    from tonicbridge import media

    rng = np.random.default_rng(3)
    data = rng.uniform(-1, 1, (300_001, 2)).astype("float32") * np.linspace(0, 1, 300_001)[:, None]
    sf.write(str(tmp_path / "x.wav"), data, 44100, subtype="FLOAT")
    got = np.array(media.compute_peaks(tmp_path / "x.wav", buckets=1000)["peaks"])
    amp = np.abs(data).max(1)
    edges = np.ceil(np.arange(1001) * len(amp) / 1000).astype(int)
    want = np.array([amp[edges[i]:edges[i + 1]].max() for i in range(1000)])
    assert np.allclose(got, want, atol=1e-4)
