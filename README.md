# TonicBridge BGV Studio

Upload a recording, separate the **instrumental and vocals**, and listen to or download individual harmony parts as WAV files.

![TonicBridge BGV Studio: a full-choir job split into soprano, alto, tenor, bass and unassigned tracks in the mixer](docs/images/screenshot.png)

Choose the arrangement **before dropping the file**:

- **Full choir (SATB)** — the web default. Split the full vocal stem into **soprano, alto, tenor and bass** without removing a lead first.
- **Lead + backing vocals** — isolate the lead, then split only the backing stack into soprano, alto, tenor and baritone.

The parts are estimates of voices already in the recording. A solo doesn't become a four-part arrangement; missing lines are reported. Try a preview of a chorus and solo each part in the mixer to check it by ear.

See [docs/PLAN.md](docs/PLAN.md) for the full plan, model choices and licence notes.

**Status: Phase 2.** Real vocals/instrumental (Kim Mel-Band RoFormer), lead/backing (aufr33/viperx karaoke
RoFormer) and harmony parts (SepACap, named top to bottom by pitch), a
sample-synced multitrack mixer, model download with checksum pinning. Transcription is still a placeholder (Phase 3).

**Harmony parts.** SepACap runs on the selected vocal stem in 4 s windows (24 kHz mono). Its 7 outputs have no fixed
order, so the parts are named in every window on its own, by pitch: outputs on the same pitch are merged into one
line (the model often spreads a voice or a doubled section over several), and the loudest lines, highest first, are
the parts; when some parts rest, lines are matched to each part's recent pitch. Noisy outputs (vocal percussion,
breaths), extra lines and whatever the model left out go to `unassigned`. The model's outputs then only decide each
part's share of every time-frequency cell: the parts are cut from the original 44.1 kHz stereo stem, so they keep
the highs above SepACap's 12 kHz limit and the stereo image, and add back up to the stem. The stage reports each part's median note, how well the parts add back up to the input stem
(its confidence), and warnings such as two parts on one pitch or a missing line. Weights (161 MB) download
automatically on first use from a pinned Hugging Face revision and are sha256-checked; SepACap is `dev_only`
because its training data (jaCappella) is non-commercial.

## Layout

```
apps/api/      FastAPI + Celery pipeline (Python, uv)
  tonicbridge/pipeline/   stage contract, stages, runner
  tonicbridge/registry.py model licence gate (reads models/registry.yaml)
apps/web/      React + TypeScript + Vite
models/        registry.yaml — the only models a worker may load
docs/PLAN.md   implementation plan
dev.cmd        the dev command (.\dev up, .\dev down, ...): runs scripts/dev.ps1
data/          uploads, outputs, models, SQLite database and job queue (git-ignored)
```

## Run it on Windows

No Docker, database server or Redis needed: the database and the job queue are SQLite files in `data\`.

### What you need

1. **Windows 10 or 11**, 64-bit.
2. **An NVIDIA GPU with a current driver** (recommended). Without one everything runs on the CPU, about 10× slower.
3. **About 10 GB of free disk space**: Python packages including PyTorch with CUDA (~5 GB) plus the models (~2 GB).
4. **Git, uv, Node.js and ffmpeg.** Install the ones you're missing from PowerShell:
   ```powershell
   winget install Git.Git
   winget install astral-sh.uv
   winget install OpenJS.NodeJS.LTS
   winget install Gyan.FFmpeg
   ```
   Then **close and reopen the terminal** so it finds the new commands. Check with `uv --version`, `node --version`
   and `ffmpeg -version`. You don't need to install Python: uv downloads the right version itself.

### First run

1. Get the code and open a terminal (PowerShell or Command Prompt) in the project folder:
   ```powershell
   git clone https://github.com/kasante-7542/tonic-bridge-studio.git
   cd tonic-bridge-studio
   ```
2. Install the Python and web packages and create `.env`. This takes a while the first time (PyTorch is large):
   ```powershell
   .\dev setup
   ```
3. Download and verify the separation models (~1.8 GB, into `data\models`). The harmony model (161 MB) downloads
   by itself the first time it's needed:
   ```powershell
   .\dev models
   ```
4. Start the app: the API, the pipeline worker and the web app run in the background, hidden:
   ```powershell
   .\dev up
   ```
5. Open **http://localhost:5173** in your browser and drop in a song.

### Every day

| Command | What it does |
|---|---|
| `.\dev up` | start everything |
| `.\dev status` | what is running |
| `.\dev logs` | last lines of every log; `.\dev logs worker` (or `api`, `web`) follows one |
| `.\dev down` | stop everything |

Logs and process ids live in `.run\`. To run a service in its own visible window instead, open three terminals:

1. `cd apps\api` then `uv run uvicorn tonicbridge.main:app --reload --port 8000`
2. `cd apps\api` then `uv run celery -A tonicbridge.celery_app worker --loglevel=info --pool=solo`
3. `cd apps\web` then `npm run dev`

### If something goes wrong

- **`'uv' is not recognized`** (or `node`, `ffmpeg`): open a new terminal after installing; winget updates the PATH
  only for new terminals.
- **Running on CPU although you have an NVIDIA GPU**: update the driver (GeForce Experience or nvidia.com), then
  check that `nvidia-smi` works. `TB_DEVICE=cuda` in `.env` makes a job fail instead of falling back to the CPU.
- **"ffmpeg is required to decode this file"**: install ffmpeg (above), open a new terminal, then `.\dev down` and
  `.\dev up`.
- **`.\dev up` says a service stopped**: it prints the last lines of that service's log; the full log is in `.run\`.
- **Port 8000 or 5173 already in use**: another copy is running. Run `.\dev down`, or close whatever uses the port.

**Long songs.** Separation runs in 44-second chunks (2 s of context each side, crossfaded), so GPU memory stays
bounded whatever the song length, progress and time-left are measured as it goes, silent chunks are skipped, and
finished chunks are kept on disk. A job interrupted by `.\dev down` (or a crash) resumes from the last finished chunk
when the worker next starts. **Cancel** stops a job within seconds; **Resume** continues a cancelled or failed one.
Stems play in the mixer as soon as each stage finishes, so you can listen to vocals/instrumental while lead/backing
is still running.

**Processing speed.** On CUDA cards with ≤ 3 GiB VRAM, the worker now runs the RoFormers' independent attention
sequences in smaller batches. Each still sees the full time or frequency window. Linear weights are stored in
the precision already used by CUDA autocast, leaving space for activations. Automatic CPU sharing is disabled
on this path: once the model fits, the T500 is much faster than the CPU. Set `TB_COMPACT_CUDA=false` to use the
original layout; `TB_CPU_HELPER=on|off` still overrides the default scheduling.

Measured on one 3:06 stereo recording, full choir (SATB), NVIDIA T500 (2 GiB) + i7-1165G7, uncached stages:

| Stage | Previous run | Compact CUDA |
|---|---:|---:|
| Prepare | 0:08 | 0:08 |
| Vocals / instrumental | 17:12 | 6:04 |
| Harmonies | 5:38 | 4:50 |
| **Total** | **22:57** | **11:01** |

The comparison is a prior local worker run vs. a timed replay of the same stages, input and options. The
vocal and instrumental WAVs retained their lengths; signal-to-difference ratios against the previous output
were 70 and 73 dB, respectively (agreement, not a separation accuracy score). The harmony model is unchanged.
Times vary with song, available VRAM and laptop load. The mixer streams compressed AAC previews with precomputed
waveforms so completed stems can be heard while later stages are running.

**Upload options.** *Quality*: **Fast** (default) runs the lead/backing model with one window per position instead of
two, about 2× quicker for that stage; **Best** uses two (crossfaded) windows. *Preview*: process only a part of the
song (30 s – 5 min) to check quality in minutes before committing to a whole song.

Lead + backing mode requires an additional RoFormer pass. Use **Preview** to check a section first.

**Device:** `TB_DEVICE=auto` (default) uses the GPU and falls back to CPU if it runs out of memory; set `cpu` or `cuda`
to force one.

## Checks

```powershell
.\dev test          # backend tests (models faked, fast)
.\dev test-models   # real models on a test signal; set TB_TEST_SONG=C:\path\song.mp3 to use a song
.\dev check         # tests + web typecheck and build
.\dev gen-api       # regenerate the web app's API types after changing the API
```

## API

| Method | Path | |
|---|---|---|
| POST | `/jobs` | multipart `file`; `arrangement=choir` for SATB, or `backing` (API default for compatibility); optional `quality` (`fast`/`best`, affects lead/backing), `preview_start` + `preview_length` (s), `consent_training` (default false) |
| GET | `/jobs`, `/jobs/{id}` | job with stages, confidence, provenance, artifacts |
| GET | `/jobs/{id}/events` | Server-Sent Events until done/failed/cancelled |
| POST | `/jobs/{id}/cancel` | stop a queued or running job (finished work is kept) |
| POST | `/jobs/{id}/resume` | continue a cancelled or failed job from the last finished chunk |
| GET | `/jobs/{id}/parts` | detected harmony parts (including bass in choir mode, baritone in backing mode), unassigned audio if present, plus lead/backing when requested |
| GET | `/artifacts/{id}/file` | download a stem/part |
| DELETE | `/jobs/{id}` | delete the job, upload and outputs |
| GET | `/models` | model registry with licences |
