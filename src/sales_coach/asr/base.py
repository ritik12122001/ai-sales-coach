"""Base interface and shared helpers for ASR providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np

from ..schemas import AudioDiagnostics, TranscriptResult


def format_ts(seconds: float) -> str:
    total = max(0.0, float(seconds))
    mins = int(total // 60)
    secs = total - mins * 60
    return f"{mins:02d}:{secs:04.1f}"


def format_ts_range(start: float, end: float) -> str:
    return f"{format_ts(start)}-{format_ts(end)}"


class ASRProvider(ABC):
    """Abstract base class for local and commercial ASR backends."""

    provider_name: str = "base"

    @abstractmethod
    def transcribe(
        self,
        wav_path: str,
        samples: np.ndarray,
        diagnostics: AudioDiagnostics,
        language: Optional[str] = None,
    ) -> TranscriptResult:
        """Transcribe preprocessed 16kHz mono audio into timestamped segments."""
