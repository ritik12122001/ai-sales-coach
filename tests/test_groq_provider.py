"""Tests for Groq Whisper ASR provider, Render auto-configuration, and root ASGI entrypoint."""

from __future__ import annotations

import numpy as np
import soundfile as sf
from pathlib import Path
import httpx

from sales_coach.asr.groq_provider import GroqWhisperASRProvider
from sales_coach.config import Settings
from sales_coach.schemas import AudioDiagnostics


def test_settings_render_and_groq_key_autoconfig(monkeypatch) -> None:
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "gsk_test_dummy_value_12345")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("ASR_PROVIDER", raising=False)

    s = Settings(_env_file=None)
    assert s.openai_base_url == "https://api.groq.com/openai/v1"
    assert s.openai_model == "openai/gpt-oss-120b"
    assert s.asr_provider == "groq"

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_alias_dummy_12345")
    s_alias = Settings(_env_file=None)
    assert s_alias.openai_api_key == "gsk_alias_dummy_12345"
    assert s_alias.asr_provider == "groq"


def test_groq_whisper_provider_and_429_fallback(tmp_path: Path, monkeypatch) -> None:
    wav_path = tmp_path / "sample.wav"
    sr = 16000
    t_quiet = np.zeros(int(sr * 0.4), dtype=np.float32)
    t_tone = np.linspace(0, 1.6, int(sr * 1.6), endpoint=False, dtype=np.float32)
    samples = np.concatenate([t_quiet, 0.25 * np.sin(2 * np.pi * 220 * t_tone)])
    sf.write(str(wav_path), samples, sr)

    diag = AudioDiagnostics(
        original_filename="sample.wav",
        original_format="wav",
        duration_seconds=2.0,
        sample_rate_hz=sr,
        channels=1,
        file_size_bytes=wav_path.stat().st_size,
        estimated_snr_db=22.0,
        peak_dbfs=-12.0,
        rms_dbfs=-15.0,
        clipping_ratio=0.0,
        speech_ratio=0.8,
        silence_ratio=0.2,
        vad_segment_count=1,
        preprocessed_wav_path=str(wav_path),
    )

    called_models: list[str] = []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, data=None, files=None):
            called_models.append(data["model"])
            req = httpx.Request("POST", url)
            if data["model"] == "whisper-large-v3-turbo":
                return httpx.Response(429, request=req, json={"error": {"message": "rate limit"}})
            return httpx.Response(
                200,
                request=req,
                json={
                    "language": "english",
                    "segments": [
                        {
                            "start": 0.5,
                            "end": 1.9,
                            "text": "Good morning sir, how is Cofsils demand this week?",
                            "avg_logprob": -0.21,
                            "no_speech_prob": 0.02,
                        }
                    ],
                },
            )

    monkeypatch.setattr(httpx, "Client", FakeClient)

    provider = GroqWhisperASRProvider(api_key="gsk_test_dummy_12345")
    res = provider.transcribe(str(wav_path), samples, diag, language="auto")
    assert called_models == ["whisper-large-v3-turbo", "whisper-large-v3"]
    assert res.provider == "groq"
    assert res.model_name == "groq-whisper-large-v3"
    assert len(res.segments) == 1
    assert res.segments[0].confidence_flag == "clear"
    assert "Cofsils" in res.segments[0].text


def test_root_app_entrypoint_imports() -> None:
    import app as root_app

    assert root_app.app.title.startswith("Zeex AI")
