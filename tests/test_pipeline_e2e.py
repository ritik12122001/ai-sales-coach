"""End-to-end integration tests for pipeline & FastAPI endpoints using generated audio."""

from __future__ import annotations

from pathlib import Path
import json
from fastapi.testclient import TestClient

from sales_coach.api import main as api_main
from sales_coach.api.main import app
from sales_coach.config import PROJECT_ROOT, Settings
from sales_coach.pipeline import SalesCoachPipeline


def test_pipeline_end_to_end_m4a_and_overlap_stress(tmp_path: Path) -> None:
    sample_m4a = PROJECT_ROOT / "data" / "sample_audio" / "visit_02_gaps_objection_en.m4a"
    stress_wav = PROJECT_ROOT / "data" / "sample_audio" / "visit_04_noisy_overlap_stress.wav"
    if not sample_m4a.exists() or not stress_wav.exists():
        return

    pipe = SalesCoachPipeline(Settings(db_path=str(tmp_path / "e2e.db"), intelligence_provider="local_hybrid"))
    pipe.preload()

    res_m4a = pipe.analyze(sample_m4a, rep_id="REP-102", rep_name="Sneha Nair", store_name="Sunrise Medicos")
    assert res_m4a.transcript.audio_diagnostics.original_format == "m4a"
    assert len(res_m4a.transcript.segments) >= 4
    assert res_m4a.checklist.total_items == 10
    assert res_m4a.telemetry.total_end_to_end_s > 0.0

    res_stress = pipe.analyze(stress_wav, rep_id="REP-101", rep_name="Rahul Verma", store_name="Janata Chemist")
    assert len(res_stress.transcript.segments) >= 2
    assert res_stress.transcript.unclear_segment_count >= 1
    assert res_stress.checklist.total_items == 10


def test_api_endpoints(tmp_path: Path, monkeypatch) -> None:
    isolated_settings = Settings(db_path=str(tmp_path / "api_test.db"))
    isolated_pipeline = SalesCoachPipeline(isolated_settings)
    isolated_pipeline.preload()
    monkeypatch.setattr(api_main, "_settings", isolated_settings)
    monkeypatch.setattr(api_main, "_pipeline", isolated_pipeline)

    client = TestClient(app)
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "audioUpload" in r_index.text
    assert "recordBtn" in r_index.text
    for removed_text in (
        "<header",
        "sampleSelect",
        "Benchmark Sample Audio",
        "AI-Powered Field Sales Coach",
        "healthBadge",
        'id="repId"',
        'id="repName"',
        'id="storeName"',
        'id="checklistSelect"',
        "Visit Checklist",
        'id="step-3"',
        'id="step-4"',
        'id="step-5"',
        'id="step-6"',
    ):
        assert removed_text not in r_index.text
    assert 'id="step-1"' in r_index.text
    assert 'id="step-2"' in r_index.text
    assert "OBSERVE" in r_index.text
    assert "REPORT" in r_index.text

    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 404

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_chk = client.get("/api/checklists")
    assert r_chk.status_code == 200
    assert len(r_chk.json()["templates"]) >= 2

    r_sup = client.get("/api/supervisor/REP-101")
    assert r_sup.status_code == 200
    assert len(r_sup.json()["visits"]) >= 2

    # /api/analyze requires an uploaded file (sample_filename is no longer supported)
    r_no_file = client.post("/api/analyze", data={"sample_filename": "visit_01_strong_pharma_en.wav"})
    assert r_no_file.status_code == 422

    sample_wav = PROJECT_ROOT / "data" / "sample_audio" / "visit_04_noisy_overlap_stress.wav"
    if sample_wav.exists():
        with sample_wav.open("rb") as f:
            r_upload = client.post(
                "/api/analyze",
                files={"file": (sample_wav.name, f, "audio/wav")},
                data={"rep_id": "REP-999", "persist": "false"},
            )
        assert r_upload.status_code == 200
        payload = r_upload.json()
        assert payload["audio_playback_url"] is None
        assert payload["transcript"]["audio_diagnostics"]["original_format"] == "wav"
        assert payload["checklist"]["evaluation_mode"] == "ai_predecided"
        assert payload["checklist"]["total_items"] == 10

        with sample_wav.open("rb") as f:
            r_stream = client.post(
                "/api/analyze/stream",
                files={"file": (sample_wav.name, f, "audio/wav")},
                data={"rep_id": "REP-998", "persist": "false"},
            )
        assert r_stream.status_code == 200
        events = [json.loads(line) for line in r_stream.text.splitlines() if line.strip()]
        completed_stages = [e["stage"] for e in events if e.get("type") == "stage" and e.get("status") == "completed"]
        assert completed_stages == ["1a", "1b", "1c", "1d", "3", "2_4", "5", "6"]
        assert events[-1]["type"] == "result"
        assert events[-1]["payload"]["transcript"]["audio_diagnostics"]["original_format"] == "wav"
        assert events[-1]["payload"]["checklist"]["evaluation_mode"] == "ai_predecided"

        # Two consecutive session visits with explicit checklist + seed_simulated_history=false verify closed-loop tracking
        for visit_num in (1, 2):
            with sample_wav.open("rb") as f:
                r_sess = client.post(
                    "/api/analyze",
                    files={"file": (sample_wav.name, f, "audio/wav")},
                    data={
                        "rep_id": "SESSION-TEST01",
                        "rep_name": "MR",
                        "checklist_filename": "checklist_pharma.yaml",
                        "persist": "true",
                        "seed_simulated_history": "false",
                    },
                )
            assert r_sess.status_code == 200
            sup = r_sess.json()["supervisor"]
            assert sup["is_simulated_history"] is False
            assert len(sup["visit_history_summary"]) == visit_num
            if visit_num == 2:
                assert len(sup["follow_up_checks"]) >= 1
                assert any(a["consecutive_misses"] >= 2 for a in sup["supervisor_alerts"])
