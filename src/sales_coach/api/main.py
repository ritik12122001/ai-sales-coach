"""FastAPI backend serving the 6-stage AI Sales Coach pipeline and interactive dashboard."""

from __future__ import annotations

from contextlib import asynccontextmanager
import asyncio
import json
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ..config import (
    CONFIGS_DIR,
    REPORTS_DIR,
    Settings,
    list_checklist_templates,
    load_checklist_config,
)
from ..evaluation import build_scaling_comparison_table
from ..pipeline import SalesCoachPipeline


STATIC_DIR = Path(__file__).resolve().parent / "static"
BENCHMARK_RESULTS = REPORTS_DIR / "benchmark_results.json"

_settings = Settings()
_pipeline: Optional[SalesCoachPipeline] = None


def get_pipeline() -> SalesCoachPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = SalesCoachPipeline(_settings)
        _pipeline.preload()
    return _pipeline


@asynccontextmanager
async def _lifespan(app: FastAPI):
    get_pipeline()
    yield


app = FastAPI(
    title="Zeex AI – Field Sales Coach POC",
    version="0.1.0",
    description="Speech AI, Conversation Intelligence, 10-Activity Checklist Engine & Closed-Loop Coaching",
    lifespan=_lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health() -> dict:
    is_groq_llm = "groq.com" in _settings.openai_base_url.lower() and bool(_settings.openai_api_key)
    intel_default = (
        f"groq:{_settings.openai_model or 'openai/gpt-oss-120b'}"
        if is_groq_llm
        else (
            "gemini-2.5-flash"
            if _settings.gemini_api_key
            else ("openai-compatible" if _settings.openai_api_key else "local_hybrid_semantic_rule")
        )
    )
    whisper_desc = (
        "groq:whisper-large-v3-turbo"
        if _settings.asr_provider == "groq"
        else f"{_settings.whisper_model_size} ({_settings.whisper_compute_type})"
    )
    return {
        "status": "ok",
        "asr_default": _settings.asr_provider,
        "whisper_model": whisper_desc,
        "intelligence_default": intel_default,
        "optional_keys_configured": {
            "gemini": bool(_settings.gemini_api_key),
            "sarvam": bool(_settings.sarvam_api_key),
            "openai": bool(_settings.openai_api_key),
            "groq": is_groq_llm,
        },
    }


@app.get("/api/checklists")
def get_checklists() -> dict:
    templates = list_checklist_templates()
    detailed = []
    for t in templates:
        cfg = load_checklist_config(t["path"])
        detailed.append(cfg.model_dump())
    return {"templates": detailed}


def _validate_analyze_inputs(checklist_filename: Optional[str], file: UploadFile) -> tuple[Optional[Path], str]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Provide an uploaded audio file.")
    cleaned = (checklist_filename or "").strip()
    if not cleaned or cleaned.lower() == "auto":
        return CONFIGS_DIR / "checklist_pharma.yaml", "ai_predecided"
    if cleaned.lower() == "dynamic":
        return None, "ai_dynamic"
    checklist_path = CONFIGS_DIR / Path(cleaned).name
    if not checklist_path.exists():
        raise HTTPException(status_code=400, detail=f"Checklist template not found: {checklist_filename}")
    return checklist_path, "checklist"


async def _save_upload_temp(file: UploadFile) -> Path:
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
        content = await file.read()
        tf.write(content)
        return Path(tf.name)


@app.post("/api/analyze")
async def analyze_audio(
    file: UploadFile = File(...),
    rep_id: str = Form(default="REP-101"),
    rep_name: str = Form(default="Rahul Verma"),
    store_name: str = Form(default="City Care Pharmacy"),
    language: str = Form(default="auto"),
    checklist_filename: Optional[str] = Form(default=None),
    asr_provider: Optional[str] = Form(default=None),
    persist: bool = Form(default=True),
    seed_simulated_history: Optional[bool] = Form(default=None),
) -> JSONResponse:
    pipe = get_pipeline()
    checklist_path, checklist_mode = _validate_analyze_inputs(checklist_filename, file)
    effective_seed = persist if seed_simulated_history is None else seed_simulated_history

    tmp_file: Optional[Path] = None
    try:
        tmp_file = await _save_upload_temp(file)
        result = pipe.analyze(
            audio_path=tmp_file,
            rep_id=rep_id.strip() or "REP-101",
            rep_name=rep_name.strip() or "Field Rep",
            store_name=store_name.strip() or "Retail Store",
            language=language,
            checklist_path=checklist_path,
            asr_provider_override=asr_provider,
            persist=persist,
            seed_simulated_history=effective_seed,
            checklist_mode=checklist_mode,
        )
        payload = result.model_dump(mode="json")
        payload["audio_playback_url"] = None
        return JSONResponse(payload)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if tmp_file and tmp_file.exists():
            tmp_file.unlink(missing_ok=True)


@app.post("/api/analyze/stream")
async def analyze_audio_stream(
    file: UploadFile = File(...),
    rep_id: str = Form(default="REP-101"),
    rep_name: str = Form(default="Rahul Verma"),
    store_name: str = Form(default="City Care Pharmacy"),
    language: str = Form(default="auto"),
    checklist_filename: Optional[str] = Form(default=None),
    asr_provider: Optional[str] = Form(default=None),
    persist: bool = Form(default=True),
    seed_simulated_history: Optional[bool] = Form(default=None),
) -> StreamingResponse:
    """Streams live per-stage NDJSON progress events followed by the final VisitAnalysisResult."""
    pipe = get_pipeline()
    checklist_path, checklist_mode = _validate_analyze_inputs(checklist_filename, file)
    effective_seed = persist if seed_simulated_history is None else seed_simulated_history
    tmp_file = await _save_upload_temp(file)

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Optional[dict[str, Any]]] = asyncio.Queue()

    def _emit(event: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def _worker() -> None:
        try:
            result = pipe.analyze(
                audio_path=tmp_file,
                rep_id=rep_id.strip() or "REP-101",
                rep_name=rep_name.strip() or "Field Rep",
                store_name=store_name.strip() or "Retail Store",
                language=language,
                checklist_path=checklist_path,
                asr_provider_override=asr_provider,
                persist=persist,
                seed_simulated_history=effective_seed,
                progress_callback=_emit,
                checklist_mode=checklist_mode,
            )
            payload = result.model_dump(mode="json")
            payload["audio_playback_url"] = None
            _emit({"type": "result", "payload": payload})
        except Exception as exc:
            _emit({"type": "error", "detail": str(exc)})
        finally:
            if tmp_file.exists():
                tmp_file.unlink(missing_ok=True)
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=_worker, daemon=True).start()

    async def _event_stream():
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=8.0)
            except asyncio.TimeoutError:
                yield json.dumps({"type": "heartbeat"}) + "\n"
                continue
            if item is None:
                break
            yield json.dumps(item) + "\n"

    return StreamingResponse(
        _event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/visits")
def list_visits() -> dict:
    pipe = get_pipeline()
    return {"visits": pipe.store.get_all_visits()}


@app.get("/api/visits/{visit_id}")
def get_visit(visit_id: str) -> dict:
    pipe = get_pipeline()
    res = pipe.store.get_visit_result(visit_id)
    if not res:
        raise HTTPException(status_code=404, detail="Visit not found")
    return res


@app.get("/api/supervisor/{rep_id}")
def supervisor_view(rep_id: str, rep_name: str = "Rahul Verma") -> dict:
    pipe = get_pipeline()
    pipe.store.ensure_simulated_baseline(rep_id=rep_id, rep_name=rep_name)
    visits = pipe.store.get_rep_visits(rep_id)
    if not visits:
        return {"rep_id": rep_id, "visits": [], "latest_supervisor": None}
    latest_full = pipe.store.get_visit_result(visits[-1]["visit_id"])
    return {
        "rep_id": rep_id,
        "rep_name": visits[-1]["rep_name"],
        "visits": [
            {
                "visit_id": v["visit_id"],
                "visit_date": v["visit_date"],
                "store_name": v["store_name"],
                "visit_score_pct": v["visit_score_pct"],
                "covered_count": v["covered_count"],
                "missed_count": v["missed_count"],
                "is_simulated": bool(v["is_simulated"]),
            }
            for v in visits
        ],
        "latest_supervisor": latest_full.get("supervisor") if latest_full else None,
        "open_actions": pipe.store.get_open_coaching_actions(rep_id),
    }


@app.get("/api/benchmarks")
def get_benchmarks() -> dict:
    bench_data = None
    if BENCHMARK_RESULTS.exists():
        bench_data = json.loads(BENCHMARK_RESULTS.read_text(encoding="utf-8"))
    return {
        "measured_benchmarks": bench_data,
        "cost_scaling_tiers": build_scaling_comparison_table(_settings.pricing_config_path),
    }
