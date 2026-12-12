"""Groq Whisper cloud ASR provider with acoustic SNR diagnostics and [unclear] gating."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import httpx
import imageio_ffmpeg
import numpy as np

from ..audio.preprocessor import AudioPreprocessor
from ..schemas import AudioDiagnostics, TranscriptResult, TranscriptSegment
from .base import ASRProvider, format_ts_range
from .faster_whisper_provider import DEFAULT_DOMAIN_PROMPT, _is_repetition_loop


MAX_GROQ_UPLOAD_BYTES = 24 * 1024 * 1024  # Safe margin under Groq's 25 MB upload limit


class GroqWhisperASRProvider(ASRProvider):
    """Groq OpenAI-compatible Whisper cloud ASR (`whisper-large-v3-turbo`) for fast low-RAM deployment."""

    provider_name = "groq"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.groq.com/openai/v1",
        model_name: str = "whisper-large-v3-turbo",
        min_logprob: float = -1.15,
        max_no_speech_prob: float = 0.65,
        unclear_snr_threshold_db: float = 6.0,
        initial_prompt: str = DEFAULT_DOMAIN_PROMPT,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY / GROQ_API_KEY is required for GroqWhisperASRProvider.")
        self.api_key = api_key.strip()
        self.base_url = (base_url or "https://api.groq.com/openai/v1").rstrip("/")
        self.model_name = model_name
        self.min_logprob = min_logprob
        self.max_no_speech_prob = max_no_speech_prob
        self.unclear_snr_threshold_db = unclear_snr_threshold_db
        self.initial_prompt = initial_prompt

    def _prepare_upload_file(self, wav_path: str) -> tuple[Path, str, bool]:
        """Return (path, mime_type, should_unlink) compressing to MP3 only if WAV exceeds 24 MB."""
        src = Path(wav_path)
        if src.exists() and src.stat().st_size <= MAX_GROQ_UPLOAD_BYTES:
            return src, "audio/wav", False

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        tmp_mp3 = Path(tempfile.gettempdir()) / f"{src.stem}_groq_upload.mp3"
        proc = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "48k",
                str(tmp_mp3),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and tmp_mp3.exists():
            return tmp_mp3, "audio/mpeg", True
        return src, "audio/wav", False

    def transcribe(
        self,
        wav_path: str,
        samples: np.ndarray,
        diagnostics: AudioDiagnostics,
        language: Optional[str] = None,
    ) -> TranscriptResult:
        lang_arg = None if (not language or language.lower() == "auto") else language.lower()
        upload_path, mime_type, cleanup_tmp = self._prepare_upload_file(wav_path)

        candidates = [self.model_name]
        if self.model_name == "whisper-large-v3-turbo":
            candidates.append("whisper-large-v3")

        payload: dict | None = None
        used_model = self.model_name
        try:
            audio_bytes = upload_path.read_bytes()
            with httpx.Client(timeout=90.0) as client:
                last_exc: Exception | None = None
                for cand in candidates:
                    data: dict[str, str] = {
                        "model": cand,
                        "response_format": "verbose_json",
                        "temperature": "0",
                        "prompt": self.initial_prompt,
                    }
                    if lang_arg:
                        data["language"] = lang_arg

                    resp = client.post(
                        f"{self.base_url}/audio/transcriptions",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        data=data,
                        files={"file": (upload_path.name, audio_bytes, mime_type)},
                    )
                    if resp.status_code == 429 and cand != candidates[-1]:
                        last_exc = httpx.HTTPStatusError("429 Too Many Requests", request=resp.request, response=resp)
                        continue
                    resp.raise_for_status()
                    payload = resp.json()
                    used_model = cand
                    break
                if payload is None and last_exc is not None:
                    raise last_exc
        finally:
            if cleanup_tmp and upload_path.exists():
                upload_path.unlink(missing_ok=True)

        assert payload is not None
        detected_lang = str(payload.get("language") or lang_arg or "en").lower()
        lang_prob = 1.0 if lang_arg else 0.92

        frame_len = 480
        n_frames = len(samples) // frame_len
        if n_frames >= 5:
            frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
            frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-9)
            noise_floor_rms = float(np.percentile(frame_rms, 15))
        else:
            noise_floor_rms = 1e-4

        raw_segments = list(payload.get("segments") or [])
        if not raw_segments and str(payload.get("text") or "").strip():
            raw_segments = [
                {
                    "start": 0.0,
                    "end": diagnostics.duration_seconds,
                    "text": str(payload["text"]).strip(),
                    "avg_logprob": -0.25,
                    "no_speech_prob": 0.05,
                }
            ]

        segments: list[TranscriptSegment] = []
        for item in raw_segments:
            raw_text = str(item.get("text") or "").strip()
            if not raw_text:
                continue
            start_s = round(max(0.0, float(item.get("start", 0.0))), 2)
            end_s = round(min(diagnostics.duration_seconds, max(start_s + 0.1, float(item.get("end", start_s + 1.0)))), 2)
            avg_logprob = float(item.get("avg_logprob", -0.25))
            no_speech_prob = float(item.get("no_speech_prob", 0.0))
            seg_snr = AudioPreprocessor.segment_snr_db(samples, 16000, start_s, end_s, noise_floor_rms)

            if no_speech_prob > self.max_no_speech_prob and avg_logprob < -0.9:
                continue

            if _is_repetition_loop(raw_text) or (avg_logprob < -1.40 and seg_snr < self.unclear_snr_threshold_db):
                confidence_flag = "overlapping_or_unclear"
                display_text = "[unclear speech / overlapping audio]"
            elif avg_logprob < self.min_logprob or seg_snr < self.unclear_snr_threshold_db:
                confidence_flag = "low_confidence"
                display_text = raw_text
            else:
                confidence_flag = "clear"
                display_text = raw_text

            segments.append(
                TranscriptSegment(
                    segment_id=f"SEG-{len(segments) + 1:03d}",
                    start=start_s,
                    end=end_s,
                    timestamp_label=format_ts_range(start_s, end_s),
                    speaker="Uncertain",
                    speaker_confidence="inferred",
                    text=display_text,
                    raw_text=raw_text,
                    language=detected_lang,
                    avg_logprob=round(avg_logprob, 3),
                    no_speech_prob=round(no_speech_prob, 3),
                    snr_db=round(seg_snr, 2),
                    confidence_flag=confidence_flag,
                    unclear_tokens=[],
                    words=[],
                )
            )

        unclear_count = sum(
            1 for s in segments if s.confidence_flag == "overlapping_or_unclear" or "[unclear]" in s.text
        )
        full_text = "\n".join(f"[{s.segment_id} {s.timestamp_label}] {s.text}" for s in segments)
        return TranscriptResult(
            provider=self.provider_name,
            model_name=f"groq-{used_model}",
            detected_language=detected_lang,
            language_probability=round(lang_prob, 4),
            language_mode="explicit" if lang_arg else "auto",
            duration_seconds=diagnostics.duration_seconds,
            segments=segments,
            full_text=full_text,
            unclear_segment_count=unclear_count,
            audio_diagnostics=diagnostics,
        )
