# TonicBridge BGV Studio — Implementation Plan (v2, with SepACap)

_Updated 2026-12-28. Source: "TonicBridge BGV Studio Architecture" + model research below. Re-check licences before any release._

**Core:** a song goes in → vocals / instrumental → lead / backing stack → **soprano, alto, tenor, baritone** — each its own part.
**Features (after the core):** notation, tonic sol-fa, rehearsal tracks, fitting parts to your singers.

---

## 1. What changed in v2

The architecture document said no free tool recovers individual harmony parts. That is out of date:
**SepACap** (ETH Zürich, arXiv 2509.26580, ICASSP 2026) separates a cappella audio into lead, soprano, alto, tenor,
bass and vocal percussion, with **MIT-licensed weights**. It becomes the stage-4 baseline.

It is **dev-only, not yet shippable**: it was trained only on jaCappella, whose terms forbid commercial use
(commercial use is a paid licence), and its code repo has no licence. It was also trained on Japanese a cappella with one
singer per part — gospel BGV stems pulled from a full mix (reverb, doubling, separation residue) will score lower.

## 2. Model selection (verified 2026-12-28)

| Stage | Model | Licence (code / weights / data) | Status |
|---|---|---|---|
| 2 Vocals / instrumental | **Kim Mel-Band RoFormer** (`vocals_mel_band_roformer.ckpt` = HF `KimberleyJSN/melbandroformer` @ `ac9b0614`, sha256-verified) via python-audio-separator | MIT / MIT (HF card) / not stated | **allowed** |
| 2 alt | viperx Mel-RoFormer `ep_3005_sdr_11.4360` (mislabelled as Kim's in v1 of this plan) | MIT / none stated / — | dev_only |
| 3 Lead / backing | **aufr33/viperx karaoke Mel-RoFormer** via python-audio-separator | MIT / none stated / unverified | dev_only |
| 3 alt | MVSEP Mega53 BS-RoFormer (lead-vocal / back-vocal) | MIT / none stated / unverified | dev_only |
| 3 commercial route | becruily karaoke (licence on request) or own MSST model | — | to obtain |
| 4 Harmonies | **SepACap** — SI-SDRi S 13.1 · A 14.6 · T 17.0 · B 23.2 · Lead 13.0 dB | none / MIT / jaCappella NC | **dev_only** |
| 4 benchmark | DPTNet jaCappella (weaker on every part) | ? / CC BY-NC 4.0 / jaCappella NC | benchmark |
| 4 rejected | SCNet masked choir (~6.9 dB, no licence) | — | blocked |
| 5 Transcription | **Basic Pitch** (polyphonic) + **torchcrepe** (per-part f0), pYIN fallback | Apache-2.0 / MIT | allowed |
| — | Demucs (weights research-only) | — | benchmark |

The registry (`models/registry.yaml`) is enforced in code: a stage calls `registry.require(model_id)`, which refuses
`benchmark`/`blocked`/unknown models, and refuses `dev_only` models when `TB_ALLOW_DEV_ONLY_MODELS=false` (release builds).
Pinned sha256 checksums are verified on load once recorded.

## 3. Stack

| Layer | Choice |
|---|---|
| Frontend | React 19 + TypeScript 7 + Vite 8, Tailwind CSS 4, TanStack Query, react-dropzone |
| Typed API client | FastAPI OpenAPI → `openapi-typescript` → `openapi-fetch` (`npm run gen:api`) |
| Player (Phase 1) | Own Web Audio mixer (decoded buffers started on one clock → sample-accurate sync; canvas waveforms), Zustand. Tempo change without pitch shift needs a time-stretch library (SoundTouch / Rubber Band WASM) — Phase 5 |
| Notation (Phase 5) | Verovio (WASM, LGPL — embed with credit) |
| API | FastAPI (Python 3.12) |
| Queue | Celery with a SQLite queue file (no server), one GPU-heavy job per worker; job state in the database |
| Progress | Server-Sent Events (`GET /jobs/{id}/events`) |
| Database | SQLite, SQLAlchemy 2 |
| Storage | Local disk (`./data`) behind `storage.py`; MinIO/S3 later |
| Inference | PyTorch on our own GPU; ONNX Runtime later |
| Packaging | Runs natively on Windows: `dev.cmd` starts the API, worker and web app; uv + npm for dependencies |

Python is required because every separation/transcription model is PyTorch; the browser and Node cannot run them well.

## 4. Pipeline

```
upload ─► prepare ─► separate ─► lead_backing ─► harmonies ─► transcribe ─► (export, features)
          ffmpeg     Kim RoFormer  karaoke RoFormer  SepACap        Basic Pitch / CREPE
          44.1k WAV  vocals+band   lead+backing      S/A/T/Bar      notes + confidence
```

Contract per stage: `stage(StageContext{inputs: role→file}) → StageOutput{artifacts, confidence, provenance}`.
Every artifact records model, checkpoint and `origin: recovered | generated`.

### Stage 4 — harmony engine
1. Resample the backing stem to SepACap's rate, run SepACap; stems detected as silent are dropped.
2. Map **bass → baritone** (configurable per choir: a group with a true bass keeps "bass").
3. **Cross-check / confidence:** Basic Pitch multi-pitch on the backing stem + Viterbi voice assignment
   (range priors S≈C4–A5, A≈G3–D5, T≈C3–G4, Bar≈A2–F4; voice-leading smoothness; crossing penalty; rests/unisons).
   Agreement between SepACap's per-part pitch and the assignment gives per-note confidence; disagreements are
   flagged for MD correction, never hidden. The assignment also drives a harmonic-mask fallback separator.
4. **v2 (own model, commercially clean):** fine-tune / retrain the SepACap-style model in MSST with power-set
   augmentation on Cantoría (CC BY) + synthetic choirs (public-domain chorales rendered with DiffSinger) + the
   commissioned gospel/CCM corpus. Benchmark against v1 on 30–50 real gospel recordings.

## 5. Phases & gates

| Phase | Delivers | Gate |
|---|---|---|
| **0 Scaffold** ✅ | Monorepo, Compose (Postgres, Redis, API, worker), FastAPI jobs API + SSE, Celery runner, stage contract with placeholder stages, licence gate, React upload / progress / per-part playback, generated TS client, tests | Dummy job runs end to end in Docker ✅ |
| **1 Upload → stems** ✅ (awaiting listening check) | Real stages 2–3 (python-audio-separator, one model resident at a time, GPU→CPU fallback on OOM), stem levels + "no harmonies" detection, `modelstore` fetch with sha256 pins, Web Audio multitrack mixer (sample-synced, solo/mute/volume, waveforms, A–B loop), ML worker image | Clean stems on real gospel recordings |
| **2 Harmonies** 🔨 | SepACap loader (SepReformer reconstructed from the checkpoint — SNAKE activations, learned up-sampling — strict load, `torch.load(weights_only=True)`), 4 s windows with cross-window voice tracking, parts named by pitch (bass→baritone), cross-checks (same-pitch parts, missing lines), confidence from mixture consistency | Parts recognisable on the benchmark set |
| **3 Transcription + export** | Notes + confidence per part, MIDI (pretty_midi), MusicXML (music21) | Individual vocal parts ready — the core result |
| **4 MD correction editor** | Piano-roll editing of notes and voice assignment, re-render part | MDs correct a part faster than by ear |
| **Parallel R&D** | Benchmark set, synthetic-choir builder, MSST training, licence enquiries | Measured gain over v1 |
| **5 Features** | Verovio score, tonic sol-fa, FluidSynth / DiffSinger rehearsal tracks, singer fitting | Only after the original arrangement |

## 6. Hardware

This machine has an **NVIDIA T500 (2 GB VRAM)**. That is enough for Phase 0 and for Basic Pitch / CREPE, but the
RoFormer and SepACap models want ≥ 8 GB. Options at $0: run on CPU with small chunks (several minutes per song per
model — fine for development), or use a free notebook GPU for benchmarking only. A ≥ 8 GB GPU is the first spend to
consider once the gates are passed.

## 7. Risks & actions

| Risk | Action |
|---|---|
| SepACap / karaoke weights not cleared commercially | Email ETH authors (code licence, commercial use); request jaCappella commercial quote; request becruily licence; build own MSST models on owned data |
| Gospel domain gap (reverb, doubling, residue) | Benchmark early; fine-tune on Cantoría + commissioned corpus |
| Alto is the weakest part in every model | Voice-assignment cross-check + MD correction |
| SepACap install points at a deleted repo | Write our own loader from the published config + checkpoint |
| Pickle checkpoints | `weights_only=True`, sha256 pins in the registry |
| GPU passthrough on WSL2 | Install NVIDIA Container Toolkit; CPU fallback works today |

## 8. Excluded (licence)

Demucs weights (research-only), Essentia models (CC BY-NC-SA), MUSDB18 / MedleyVox / ChoralSynth (non-commercial data),
GPL tools (Audacity, Chordino, MuseScore, LilyPond — external/interchange only), paid/freemium services (benchmarks only).

Research summary, not legal advice.
