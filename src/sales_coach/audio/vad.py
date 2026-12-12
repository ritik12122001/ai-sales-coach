"""Voice Activity Detection using Silero VAD (via faster-whisper ONNX) with energy fallback."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SpeechSpan:
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


class VoiceActivityDetector:
    """Detects speech spans in 16kHz mono float audio and computes speech/silence ratios."""

    def __init__(self, sample_rate: int = 16000, min_silence_ms: int = 350) -> None:
        self.sample_rate = sample_rate
        self.min_silence_ms = min_silence_ms

    def detect(self, samples: np.ndarray) -> tuple[list[SpeechSpan], dict[str, float]]:
        duration_s = len(samples) / float(self.sample_rate)
        spans = self._detect_silero(samples)
        if spans is None:
            spans = self._detect_energy_adaptive(samples)

        total_speech = sum(sp.duration_s for sp in spans)
        speech_ratio = min(1.0, total_speech / max(duration_s, 1e-6))
        silence_ratio = max(0.0, 1.0 - speech_ratio)
        return spans, {
            "speech_ratio": round(speech_ratio, 4),
            "silence_ratio": round(silence_ratio, 4),
            "vad_segment_count": len(spans),
        }

    def _detect_silero(self, samples: np.ndarray) -> list[SpeechSpan] | None:
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps

            opts = VadOptions(
                threshold=0.45,
                min_speech_duration_ms=200,
                min_silence_duration_ms=self.min_silence_ms,
                speech_pad_ms=120,
            )
            chunks = get_speech_timestamps(samples.astype(np.float32), vad_options=opts, sampling_rate=self.sample_rate)
            return [
                SpeechSpan(
                    start_s=round(c["start"] / float(self.sample_rate), 3),
                    end_s=round(c["end"] / float(self.sample_rate), 3),
                )
                for c in chunks
                if c["end"] > c["start"]
            ]
        except Exception:
            return None

    def _detect_energy_adaptive(self, samples: np.ndarray) -> list[SpeechSpan]:
        frame_len = int(0.03 * self.sample_rate)
        n_frames = len(samples) // frame_len
        if n_frames == 0:
            return [SpeechSpan(0.0, round(len(samples) / float(self.sample_rate), 3))]

        frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-9)
        noise_est = float(np.percentile(rms, 15))
        speech_est = float(np.percentile(rms, 85))
        thresh = max(noise_est * 2.5, noise_est + 0.18 * (speech_est - noise_est), 0.008)

        active = rms > thresh
        min_gap_frames = max(1, int((self.min_silence_ms / 1000.0) / 0.03))
        # Hangover smoothing across brief intra-word pauses
        smoothed = active.copy()
        gap = 0
        last_true = -1
        for i, val in enumerate(active):
            if val:
                if last_true >= 0 and 0 < gap <= min_gap_frames:
                    smoothed[last_true:i] = True
                last_true = i
                gap = 0
            else:
                gap += 1

        spans: list[SpeechSpan] = []
        in_seg = False
        seg_start = 0
        for i, val in enumerate(smoothed):
            if val and not in_seg:
                in_seg = True
                seg_start = i
            elif not val and in_seg:
                in_seg = False
                start_s = max(0.0, seg_start * 0.03 - 0.08)
                end_s = min(len(samples) / float(self.sample_rate), i * 0.03 + 0.08)
                if end_s - start_s >= 0.2:
                    spans.append(SpeechSpan(round(start_s, 3), round(end_s, 3)))
        if in_seg:
            start_s = max(0.0, seg_start * 0.03 - 0.08)
            end_s = len(samples) / float(self.sample_rate)
            if end_s - start_s >= 0.2:
                spans.append(SpeechSpan(round(start_s, 3), round(end_s, 3)))
        return spans
