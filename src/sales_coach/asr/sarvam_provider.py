"""Optional Sarvam AI Indic ASR provider (Tamil, Telugu, Marathi, Gujarati, Hindi, Bengali, English)."""

from __future__ import annotations

import io
from typing import Optional
import httpx
import numpy as np
import soundfile as sf

from ..audio.vad import VoiceActivityDetector
from ..schemas import AudioDiagnostics, TranscriptResult, TranscriptSegment
from .base import ASRProvider, format_ts_range


SARVAM_LANGUAGE_MAP = {
    "hi": "hi-IN",
    "en": "en-IN",
    "ta": "ta-IN",
    "te": "te-IN",
    "mr": "mr-IN",
    "gu": "gu-IN",
    "bn": "bn-IN",
}


class SarvamASRProvider(ASRProvider):
    """Sarvam AI REST ASR provider with VAD chunking (<=28s chunks) for Indic languages."""

    provider_name = "sarvam"
    endpoint = "https://api.sarvam.ai/speech-to-text"

    def __init__(self, api_key: str, model_name: str = "saarika:v2.5") -> None:
        if not api_key:
            raise ValueError("SARVAM_API_KEY is required for SarvamASRProvider.")
        self.api_key = api_key
        self.model_name = model_name

    def transcribe(
        self,
        wav_path: str,
        samples: np.ndarray,
        diagnostics: AudioDiagnostics,
        language: Optional[str] = None,
    ) -> TranscriptResult:
        vad = VoiceActivityDetector(sample_rate=16000)
        spans, _ = vad.detect(samples)
        if not spans:
            return TranscriptResult(
                provider=self.provider_name,
                model_name=self.model_name,
                detected_language=language or "en",
                language_probability=0.0,
                language_mode="auto",
                duration_seconds=diagnostics.duration_seconds,
                segments=[],
                full_text="",
                unclear_segment_count=0,
                audio_diagnostics=diagnostics,
            )

        # Group VAD spans into <=25s chunks for Sarvam REST API
        chunks: list[tuple[float, float]] = []
        cur_start, cur_end = spans[0].start_s, spans[0].end_s
        for sp in spans[1:]:
            if sp.end_s - cur_start <= 25.0:
                cur_end = sp.end_s
            else:
                chunks.append((cur_start, cur_end))
                cur_start, cur_end = sp.start_s, sp.end_s
        chunks.append((cur_start, cur_end))

        lang_code = SARVAM_LANGUAGE_MAP.get((language or "").lower(), "unknown")
        segments: list[TranscriptSegment] = []
        detected_lang = language or "en-IN"

        with httpx.Client(timeout=60.0) as client:
            for idx, (s_t, e_t) in enumerate(chunks, start=1):
                buf = io.BytesIO()
                chunk_samples = samples[int(s_t * 16000) : int(e_t * 16000)]
                sf.write(buf, chunk_samples, 16000, format="WAV", subtype="PCM_16")
                buf.seek(0)

                data = {"model": self.model_name}
                if lang_code != "unknown":
                    data["language_code"] = lang_code

                resp = client.post(
                    self.endpoint,
                    headers={"api-subscription-key": self.api_key},
                    data=data,
                    files={"file": (f"chunk_{idx}.wav", buf.getvalue(), "audio/wav")},
                )
                resp.raise_for_status()
                res = resp.json()
                text = (res.get("transcript") or "").strip()
                if res.get("language_code"):
                    detected_lang = res["language_code"]
                if not text:
                    continue

                segments.append(
                    TranscriptSegment(
                        segment_id=f"SEG-{len(segments)+1:03d}",
                        start=round(s_t, 2),
                        end=round(e_t, 2),
                        timestamp_label=format_ts_range(s_t, e_t),
                        speaker="Uncertain",
                        speaker_confidence="inferred",
                        text=text,
                        raw_text=text,
                        language=detected_lang,
                        avg_logprob=-0.25,
                        no_speech_prob=0.05,
                        snr_db=diagnostics.estimated_snr_db,
                        confidence_flag="clear",
                    )
                )

        full_text = "\n".join(f"[{s.segment_id} {s.timestamp_label}] {s.text}" for s in segments)
        return TranscriptResult(
            provider=self.provider_name,
            model_name=self.model_name,
            detected_language=detected_lang,
            language_probability=0.9,
            language_mode="explicit" if (language and language != "auto") else "auto",
            duration_seconds=diagnostics.duration_seconds,
            segments=segments,
            full_text=full_text,
            unclear_segment_count=0,
            audio_diagnostics=diagnostics,
        )
