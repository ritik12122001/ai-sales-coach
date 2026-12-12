"""Optional Google Gemini Multimodal Audio ASR provider."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional
import numpy as np

from ..audio.preprocessor import AudioPreprocessor
from ..schemas import AudioDiagnostics, TranscriptResult, TranscriptSegment
from .base import ASRProvider, format_ts_range


class GeminiAudioASRProvider(ASRProvider):
    """Uses Gemini 2.5 Flash native multimodal audio understanding for transcription + diarization."""

    provider_name = "gemini"

    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash") -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiAudioASRProvider.")
        self.api_key = api_key
        self.model_name = model_name

    def transcribe(
        self,
        wav_path: str,
        samples: np.ndarray,
        diagnostics: AudioDiagnostics,
        language: Optional[str] = None,
    ) -> TranscriptResult:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        audio_bytes = Path(wav_path).read_bytes()

        lang_hint = (
            f"The primary spoken language is '{language}' (may include English/regional code-switching)."
            if language and language.lower() != "auto"
            else "Auto-detect the spoken language (supports English, Hindi, Hinglish, and Indian regional languages)."
        )

        prompt = (
            "Transcribe this field sales audio recording accurately as strict JSON.\n"
            f"{lang_hint}\n"
            "Rules:\n"
            "1. Do NOT invent or guess words when speech is muffled, noisy, or overlapping; output '[unclear]' for those spans.\n"
            "2. Identify speaker turns conservatively as 'Sales Rep', 'Retailer', or 'Uncertain'.\n"
            "3. Return JSON with keys: detected_language (ISO code), segments (list of {start_s, end_s, speaker, text, is_unclear})."
        )

        response = client.models.generate_content(
            model=self.model_name,
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        payload = json.loads(response.text)
        detected_lang = payload.get("detected_language", language or "en")

        frame_len = 480
        n_frames = len(samples) // frame_len
        noise_floor = (
            float(np.percentile(np.sqrt(np.mean(samples[: n_frames * frame_len].reshape(n_frames, frame_len) ** 2, axis=1) + 1e-9), 15))
            if n_frames >= 5
            else 1e-4
        )

        segments: list[TranscriptSegment] = []
        unclear_count = 0
        for idx, item in enumerate(payload.get("segments", []), start=1):
            start_s = float(item.get("start_s", 0.0))
            end_s = float(item.get("end_s", min(start_s + 2.0, diagnostics.duration_seconds)))
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            speaker = item.get("speaker", "Uncertain")
            if speaker not in {"Sales Rep", "Retailer", "Uncertain"}:
                speaker = "Uncertain"
            is_unclear = bool(item.get("is_unclear", False)) or "[unclear]" in text.lower()
            if is_unclear:
                unclear_count += 1
            seg_snr = AudioPreprocessor.segment_snr_db(samples, 16000, start_s, end_s, noise_floor)
            segments.append(
                TranscriptSegment(
                    segment_id=f"SEG-{idx:03d}",
                    start=round(start_s, 2),
                    end=round(end_s, 2),
                    timestamp_label=format_ts_range(start_s, end_s),
                    speaker=speaker,
                    speaker_confidence="medium" if speaker != "Uncertain" else "low",
                    text=text,
                    raw_text=text,
                    language=detected_lang,
                    avg_logprob=-0.2 if not is_unclear else -1.3,
                    no_speech_prob=0.05,
                    snr_db=round(seg_snr, 2),
                    confidence_flag="overlapping_or_unclear" if is_unclear else "clear",
                )
            )

        full_text = "\n".join(f"[{s.segment_id} {s.timestamp_label}] {s.speaker}: {s.text}" for s in segments)
        return TranscriptResult(
            provider=self.provider_name,
            model_name=self.model_name,
            detected_language=detected_lang,
            language_probability=0.95,
            language_mode="explicit" if (language and language != "auto") else "auto",
            duration_seconds=diagnostics.duration_seconds,
            segments=segments,
            full_text=full_text,
            unclear_segment_count=unclear_count,
            audio_diagnostics=diagnostics,
        )
