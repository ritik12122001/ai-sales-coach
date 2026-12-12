"""Local CPU-optimized Faster-Whisper ASR provider with anti-hallucination and [unclear] gating."""

from __future__ import annotations

import re
import threading
from collections import Counter
from typing import Optional
import numpy as np

from ..audio.preprocessor import AudioPreprocessor
from ..schemas import AudioDiagnostics, TranscriptResult, TranscriptSegment, WordTiming
from .base import ASRProvider, format_ts_range


DEFAULT_DOMAIN_PROMPT = (
    "Field sales pharmacy visit conversation in English and Hindi. "
    "Common brands and terms: Cipla, Azithro 500, Asthalin, Budecort Respules, Montair LC, "
    "Cofsils, Mankind, Sun Pharma, Alkem, Lupin, PTR, MRP, 10 plus 1 scheme, strips, boxes."
)


def _is_repetition_loop(text: str) -> bool:
    """Detect degenerate Whisper decoding loops (e.g. 'We want some. We want some...')."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < 6:
        return False
    unique_ratio = len(set(words)) / len(words)
    if unique_ratio < 0.36:
        return True
    bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
    if bigrams:
        _, top_cnt = Counter(bigrams).most_common(1)[0]
        if top_cnt >= 3 and (top_cnt * 2) / len(words) >= 0.45:
            return True
    return False


class FasterWhisperProvider(ASRProvider):
    """CTranslate2 Whisper INT8 engine with Silero VAD, loop suppression, and [unclear] gating."""

    provider_name = "faster_whisper"
    _model_cache: dict[tuple[str, str], object] = {}
    _lock = threading.Lock()

    def __init__(
        self,
        model_size: str = "base",
        compute_type: str = "int8",
        min_logprob: float = -1.15,
        max_no_speech_prob: float = 0.65,
        unclear_snr_threshold_db: float = 6.0,
        word_unclear_prob_threshold: float = 0.22,
        initial_prompt: str = DEFAULT_DOMAIN_PROMPT,
    ) -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self.min_logprob = min_logprob
        self.max_no_speech_prob = max_no_speech_prob
        self.unclear_snr_threshold_db = unclear_snr_threshold_db
        self.word_unclear_prob_threshold = word_unclear_prob_threshold
        self.initial_prompt = initial_prompt

    def _get_model(self):
        from faster_whisper import WhisperModel

        key = (self.model_size, self.compute_type)
        with self._lock:
            if key not in self._model_cache:
                self._model_cache[key] = WhisperModel(
                    self.model_size,
                    device="cpu",
                    compute_type=self.compute_type,
                    cpu_threads=4,
                )
            return self._model_cache[key]

    def preload(self) -> None:
        """Eagerly load Whisper weights so warm inference latency excludes download/init."""
        self._get_model()

    def transcribe(
        self,
        wav_path: str,
        samples: np.ndarray,
        diagnostics: AudioDiagnostics,
        language: Optional[str] = None,
    ) -> TranscriptResult:
        model = self._get_model()
        lang_arg = None if (not language or language.lower() == "auto") else language.lower()

        frame_len = 480
        n_frames = len(samples) // frame_len
        if n_frames >= 5:
            frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
            frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-9)
            noise_floor_rms = float(np.percentile(frame_rms, 15))
        else:
            noise_floor_rms = 1e-4

        raw_segments, info = model.transcribe(
            wav_path,
            language=lang_arg,
            beam_size=5,
            best_of=3,
            temperature=[0.0, 0.2],
            condition_on_previous_text=False,
            initial_prompt=self.initial_prompt if lang_arg in (None, "en") else None,
            compression_ratio_threshold=2.2,
            log_prob_threshold=-1.35,
            no_speech_threshold=self.max_no_speech_prob,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 350,
                "speech_pad_ms": 140,
            },
            word_timestamps=True,
        )

        detected_lang = getattr(info, "language", lang_arg or "en") or "en"
        lang_prob = float(getattr(info, "language_probability", 1.0 if lang_arg else 0.0))

        prelim_segments: list[TranscriptSegment] = []

        for seg in raw_segments:
            raw_text = (seg.text or "").strip()
            if not raw_text:
                continue

            avg_logprob = float(getattr(seg, "avg_logprob", -0.3))
            no_speech_prob = float(getattr(seg, "no_speech_prob", 0.0))
            seg_snr = AudioPreprocessor.segment_snr_db(samples, 16000, seg.start, seg.end, noise_floor_rms)

            if no_speech_prob > self.max_no_speech_prob and avg_logprob < -0.9:
                continue

            words: list[WordTiming] = []
            unclear_tokens: list[str] = []
            cleaned_tokens: list[str] = []

            raw_words = list(getattr(seg, "words", None) or [])
            for w in raw_words:
                prob = float(getattr(w, "probability", 1.0))
                tok = (w.word or "").strip()
                if not tok:
                    continue
                words.append(
                    WordTiming(
                        word=tok,
                        start=round(float(w.start), 3),
                        end=round(float(w.end), 3),
                        probability=round(prob, 3),
                    )
                )
                if prob < self.word_unclear_prob_threshold and seg_snr < self.unclear_snr_threshold_db + 8.0:
                    unclear_tokens.append(tok)
                    if not cleaned_tokens or cleaned_tokens[-1] != "[unclear]":
                        cleaned_tokens.append("[unclear]")
                else:
                    cleaned_tokens.append(tok)

            low_prob_ratio = (len(unclear_tokens) / max(len(words), 1)) if words else 0.0
            mean_word_prob = float(np.mean([w.probability for w in words])) if words else 1.0
            mid_low_ratio = (sum(1 for w in words if w.probability < 0.55) / len(words)) if words else 0.0
            is_confident_non_en = detected_lang != "en" and (lang_arg is not None or lang_prob >= 0.75)
            wp_unclear_thresh = 0.44 if is_confident_non_en else 0.58
            mid_ratio_thresh = 0.62 if is_confident_non_en else 0.42

            if _is_repetition_loop(raw_text):
                confidence_flag = "overlapping_or_unclear"
                display_text = "[unclear speech / overlapping audio]"
            elif (
                (len(words) >= 5 and mean_word_prob < 0.48)
                or (len(words) >= 5 and (mean_word_prob < wp_unclear_thresh or mid_low_ratio >= mid_ratio_thresh) and avg_logprob < -0.45)
                or (avg_logprob < -1.40 and seg_snr < self.unclear_snr_threshold_db)
                or (low_prob_ratio >= 0.55 and avg_logprob < -1.10)
            ):
                confidence_flag = "overlapping_or_unclear"
                display_text = "[unclear speech / overlapping audio]"
            elif avg_logprob < self.min_logprob or seg_snr < self.unclear_snr_threshold_db or unclear_tokens or (detected_lang == "en" and len(words) >= 5 and mean_word_prob < 0.68):
                confidence_flag = "low_confidence"
                display_text = " ".join(cleaned_tokens) if cleaned_tokens else raw_text
            else:
                confidence_flag = "clear"
                display_text = raw_text

            prelim_segments.append(
                TranscriptSegment(
                    segment_id="SEG-000",
                    start=round(float(seg.start), 2),
                    end=round(float(seg.end), 2),
                    timestamp_label=format_ts_range(seg.start, seg.end),
                    speaker="Uncertain",
                    speaker_confidence="inferred",
                    text=display_text,
                    raw_text=raw_text,
                    language=detected_lang,
                    avg_logprob=round(avg_logprob, 3),
                    no_speech_prob=round(no_speech_prob, 3),
                    snr_db=round(seg_snr, 2),
                    confidence_flag=confidence_flag,
                    unclear_tokens=unclear_tokens,
                    words=words,
                )
            )

        # Collapse cross-segment identical hallucination loops (e.g. 3+ adjacent identical short phrases)
        segments: list[TranscriptSegment] = []
        i = 0
        while i < len(prelim_segments):
            cur = prelim_segments[i]
            cur_norm = re.sub(r"[^\w\s]", "", cur.text.lower()).strip()
            j = i + 1
            while j < len(prelim_segments):
                nxt_norm = re.sub(r"[^\w\s]", "", prelim_segments[j].text.lower()).strip()
                if nxt_norm and nxt_norm == cur_norm and len(cur_norm.split()) <= 5:
                    j += 1
                else:
                    break
            if j - i >= 3 or (cur.confidence_flag == "overlapping_or_unclear" and j - i >= 2):
                end_t = prelim_segments[j - 1].end
                segments.append(
                    TranscriptSegment(
                        segment_id=f"SEG-{len(segments)+1:03d}",
                        start=cur.start,
                        end=end_t,
                        timestamp_label=format_ts_range(cur.start, end_t),
                        speaker="Uncertain",
                        speaker_confidence="low",
                        text="[unclear speech / overlapping audio]",
                        raw_text=" | ".join(s.raw_text for s in prelim_segments[i:j]),
                        language=detected_lang,
                        avg_logprob=min(s.avg_logprob for s in prelim_segments[i:j]),
                        no_speech_prob=max(s.no_speech_prob for s in prelim_segments[i:j]),
                        snr_db=round(float(np.mean([s.snr_db for s in prelim_segments[i:j]])), 2),
                        confidence_flag="overlapping_or_unclear",
                        unclear_tokens=[],
                        words=[],
                    )
                )
                i = j
            else:
                cur.segment_id = f"SEG-{len(segments)+1:03d}"
                segments.append(cur)
                i += 1

        unclear_count = sum(
            1 for s in segments if s.confidence_flag == "overlapping_or_unclear" or "[unclear]" in s.text
        )
        full_text = "\n".join(f"[{s.segment_id} {s.timestamp_label}] {s.text}" for s in segments)
        return TranscriptResult(
            provider=self.provider_name,
            model_name=f"whisper-{self.model_size}-{self.compute_type}",
            detected_language=detected_lang,
            language_probability=round(lang_prob, 4),
            language_mode="explicit" if lang_arg else "auto",
            duration_seconds=diagnostics.duration_seconds,
            segments=segments,
            full_text=full_text,
            unclear_segment_count=unclear_count,
            audio_diagnostics=diagnostics,
        )
