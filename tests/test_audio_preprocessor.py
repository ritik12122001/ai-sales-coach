"""Tests for audio validation, ffmpeg transcoding, acoustic diagnostics, and VAD."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

from sales_coach.audio.preprocessor import AudioPreprocessor, AudioValidationError
from sales_coach.audio.vad import VoiceActivityDetector
from sales_coach.config import PROJECT_ROOT


def test_validation_rejects_missing_and_bad_extension(tmp_path: Path) -> None:
    prep = AudioPreprocessor()
    with pytest.raises(AudioValidationError):
        prep.validate(tmp_path / "does_not_exist.wav")

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not audio", encoding="utf-8")
    with pytest.raises(AudioValidationError):
        prep.validate(bad_ext)


def test_preprocess_and_vad_on_synthetic_and_speech(tmp_path: Path) -> None:
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False)
    tone = 0.25 * np.sin(2 * np.pi * 240.0 * t).astype(np.float32)
    silence = np.zeros(int(0.5 * sr), dtype=np.float32)
    wave = np.concatenate([silence, tone, silence, tone, silence])

    src_wav = tmp_path / "tone_test.wav"
    sf.write(str(src_wav), wave, sr, subtype="PCM_16")

    prep = AudioPreprocessor()
    samples, diag = prep.preprocess(src_wav, output_dir=tmp_path / "out")

    assert diag.original_format == "wav"
    assert diag.duration_seconds > 3.0
    assert Path(diag.preprocessed_wav_path).exists()
    assert len(samples) > 48000

    # Adaptive energy VAD detects the 2 acoustic bursts, while Silero neural VAD rejects non-speech sine waves
    vad = VoiceActivityDetector(sample_rate=16000)
    energy_spans = vad._detect_energy_adaptive(samples)
    assert len(energy_spans) == 2

    # Silero neural VAD detects speech on real human-like voice recording
    speech_wav = PROJECT_ROOT / "data" / "sample_audio" / "visit_01_strong_pharma_en.wav"
    if speech_wav.exists():
        sp_samples, _ = prep.preprocess(speech_wav, output_dir=tmp_path / "out_speech")
        spans, stats = vad.detect(sp_samples)
        assert stats["speech_ratio"] > 0.5
        assert len(spans) >= 5
