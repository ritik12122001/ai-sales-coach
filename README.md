# AI Sales Coach — OBSERVE & REPORT

Speech AI, Evidence-Grounded Conversation Intelligence, Pre-Decided 10-Question Evaluation, and Instant <30s Coaching Feedback for field sales visits.

## Web Flow (2 Steps)

1. **OBSERVE** — Record a visit conversation in real time via microphone or upload an existing recording (`.m4a`, `.wav`, `.mp3`, `.ogg`, `.flac`, `.webm`), then inspect the speaker-attributed transcript.
2. **REPORT** — Evaluates the transcript against 10 pre-decided sales visit questions via Groq AI (`openai/gpt-oss-120b` with `429` fallback to `openai/gpt-oss-20b`), showing **Answered** vs **Missed** counts, **Conversation Quality %**, **Recommended Next Question**, **Suggested Action**, per-question evidence quotes, and JSON export.

## Deploy on Render (`onrender.com`)

### Option A — Blueprint (`render.yaml` included)
1. Push this repository to GitHub.
2. In Render Dashboard, click **New + -> Blueprint** and select this repository.
3. Enter your **`OPENAI_API_KEY`** (your Groq API key `gsk_...`) when prompted and deploy.
   - `render.yaml` configures `ASR_PROVIDER=groq` (`whisper-large-v3-turbo`) and `OPENAI_MODEL=openai/gpt-oss-120b` so the app starts quickly with ~90 MB RAM inside Render's Free tier.

### Option B — Manual Render Web Service
- **Build Command**: `pip install -r requirements-render.txt && pip install --no-deps -e .`
- **Start Command**: `uvicorn sales_coach.api.main:app --host 0.0.0.0 --port $PORT` (or `uvicorn app:app --host 0.0.0.0 --port $PORT`)
- **Health Check Path**: `/api/health`
- **Environment Variables**:
  - `OPENAI_API_KEY` = your Groq API key (`gsk_...`)
  - `ASR_PROVIDER` = `groq`
  - `OPENAI_BASE_URL` = `https://api.groq.com/openai/v1`
  - `OPENAI_MODEL` = `openai/gpt-oss-120b`

## Local Quick Start

```powershell
# 1. Create & activate environment (Python 3.11+)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps

# 2. (Optional) Configure cloud API keys in .env
copy .env.example .env

# 3. Generate multi-speaker benchmark audio suite (.wav & .m4a)
python scripts/generate_benchmark_audio.py

# 4. Run evaluation benchmark (WER/CER, Entity P/R/F1, Checklist Acc, RTF, Cost)
python scripts/run_benchmark.py

# 5. Launch Interactive Dashboard & API Server
sales-coach serve --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```

## CLI Usage

```powershell
# Analyze a single audio recording (.m4a or .wav)
sales-coach analyze data/sample_audio/visit_01_strong_pharma_en.wav --rep-id REP-101 --store-name "City Care Pharmacy" --out reports/visit_01.json

# Run unit & integration tests
pytest -v
```

## Project Structure

- `configs/` — Configurable sales checklist templates & production cost rate tables
- `src/sales_coach/audio/` — Validation, `ffmpeg` preprocessing, Silero VAD, acoustic speaker attribution
- `src/sales_coach/asr/` — Pluggable `FasterWhisperProvider`, `GeminiAudioASRProvider`, `SarvamASRProvider`
- `src/sales_coach/intelligence/` — Extractor, `EvidenceGrounder`, Checklist Evaluator, Coaching Generator
- `src/sales_coach/supervisor/` — SQLite persistence & Stage 6 closed-loop follow-up tracker
- `src/sales_coach/evaluation/` — WER/CER, Entity P/R/F1, Checklist Accuracy/Macro-F1, and 1k/10k hr cost models
- `src/sales_coach/api/` — FastAPI server & interactive audio-synced Web UI
- `scripts/` — Benchmark audio generator, evaluation runner, Architecture PDF builder, demo video recorder
- `docs/` — Technical Architecture & Solution Design Document (`.md`, `.html`, `.pdf`)
- `demo/` — End-to-end working demonstration video (`sales_coach_demo.mp4`)
