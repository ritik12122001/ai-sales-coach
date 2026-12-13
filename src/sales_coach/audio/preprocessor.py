"""Audio validation, ffmpeg transcoding, normalization, and acoustic SNR diagnostics."""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import imageio_ffmpeg
import numpy as np
import soundfile as sf

from ..schemas import AudioDiagnostics


SUPPORTED_EXTENSIONS = {".wav", ".m4a", ".mp3", ".ogg", ".flac", ".webm", ".aac", ".mp4"}


class AudioValidationError(ValueError):
    """Raised when an input audio file fails validation."""


class AudioPreprocessor:
    """Validates field recordings, converts to 16kHz mono PCM WAV, and measures SNR."""

    def __init__(self, target_sr: int = 16000, apply_filters: bool = True, fast_mode: bool = False) -> None:
        self.target_sr = target_sr
        self.apply_filters = apply_filters
        self.fast_mode = fast_mode
        self.ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    def validate(self, audio_path: str | Path) -> Path:
        path = Path(audio_path)
        if not path.exists() or not path.is_file():
            raise AudioValidationError(f"Audio file not found: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise AudioValidationError(
                f"Unsupported audio format '{path.suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )
        if path.stat().st_size < 1024:
            raise AudioValidationError(
                f"Audio file is too small ({path.stat().st_size} bytes) to contain valid speech."
            )
        return path

    def _probe_original_metadata(self, path: Path) -> tuple[int, int]:
        """Extract original sample rate and channel count from ffmpeg stderr."""
        cmd = [self.ffmpeg_exe, "-hide_banner", "-i", str(path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        stderr = proc.stderr or ""
        sr_match = re.search(r"(\d+)\s*Hz", stderr)
        sample_rate = int(sr_match.group(1)) if sr_match else self.target_sr
        channels = 1
        if "stereo" in stderr.lower() or "2 channels" in stderr.lower():
            channels = 2
        return sample_rate, channels

    def preprocess(
        self,
        audio_path: str | Path,
        output_dir: Optional[str | Path] = None,
    ) -> tuple[np.ndarray, AudioDiagnostics]:
        src = self.validate(audio_path)
        orig_sr, orig_channels = self._probe_original_metadata(src)

        out_folder = Path(output_dir) if output_dir else Path(tempfile.gettempdir()) / "zeex_sales_coach_audio"
        out_folder.mkdir(parents=True, exist_ok=True)
        out_wav = out_folder / f"{src.stem}_16k_mono.wav"

        filter_chain = "highpass=f=80,lowpass=f=7600" if self.fast_mode else "highpass=f=80,lowpass=f=7600,loudnorm=I=-18:TP=-1.5:LRA=11"
        cmd = [
            self.ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
        ]
        if self.apply_filters:
            cmd.extend(["-af", filter_chain])
        cmd.extend(["-ac", "1", "-ar", str(self.target_sr), "-sample_fmt", "s16", str(out_wav)])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_wav.exists():
            # Graceful fallback without complex audio filters
            fallback_cmd = [
                self.ffmpeg_exe,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-ac",
                "1",
                "-ar",
                str(self.target_sr),
                "-sample_fmt",
                "s16",
                str(out_wav),
            ]
            proc2 = subprocess.run(fallback_cmd, capture_output=True, text=True, check=False)
            if proc2.returncode != 0 or not out_wav.exists():
                raise AudioValidationError(f"ffmpeg failed to decode audio: {proc2.stderr or proc.stderr}")

        samples, sr = sf.read(str(out_wav), dtype="float32")
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1)
        if len(samples) == 0:
            raise AudioValidationError("Decoded audio contains 0 samples.")

        duration_s = float(len(samples) / sr)
        if duration_s < 0.5:
            raise AudioValidationError(f"Audio duration ({duration_s:.2f}s) is too short (<0.5s).")
        if duration_s > 3600.0:
            raise AudioValidationError(f"Audio duration ({duration_s:.1f}s) exceeds 60-min POC limit.")

        metrics = self.compute_signal_metrics(samples, sr)
        warnings: list[str] = []
        if metrics["estimated_snr_db"] < 8.0:
            warnings.append(f"Low SNR ({metrics['estimated_snr_db']:.1f} dB): noisy environment may cause unclear spans.")
        if metrics["clipping_ratio"] > 0.005:
            warnings.append(f"Audio clipping detected ({metrics['clipping_ratio'] * 100:.2f}% samples saturated).")
        if metrics["rms_dbfs"] < -42.0:
            warnings.append(f"Very quiet recording ({metrics['rms_dbfs']:.1f} dBFS).")
        if duration_s < 5.0:
            warnings.append("Short clip (<5s); full sales checklist coverage unlikely.")

        diagnostics = AudioDiagnostics(
            original_filename=src.name,
            original_format=src.suffix.lower().lstrip("."),
            duration_seconds=round(duration_s, 3),
            sample_rate_hz=orig_sr,
            channels=orig_channels,
            file_size_bytes=src.stat().st_size,
            estimated_snr_db=round(metrics["estimated_snr_db"], 2),
            peak_dbfs=round(metrics["peak_dbfs"], 2),
            rms_dbfs=round(metrics["rms_dbfs"], 2),
            clipping_ratio=round(metrics["clipping_ratio"], 5),
            speech_ratio=0.0,
            silence_ratio=1.0,
            vad_segment_count=0,
            quality_warnings=warnings,
            preprocessed_wav_path=str(out_wav),
        )
        return samples, diagnostics

    @staticmethod
    def compute_signal_metrics(samples: np.ndarray, sr: int) -> dict[str, float]:
        eps = 1e-9
        peak = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(samples ** 2)))
        peak_dbfs = 20.0 * np.log10(max(peak, eps))
        rms_dbfs = 20.0 * np.log10(max(rms, eps))
        clipping_ratio = float(np.mean(np.abs(samples) >= 0.985))

        frame_len = max(1, int(0.03 * sr))  # 30ms frames
        n_frames = len(samples) // frame_len
        if n_frames >= 5:
            frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
            frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + eps)
            noise_floor = float(np.percentile(frame_rms, 15))
            speech_level = float(np.percentile(frame_rms, 90))
            snr_db = float(20.0 * np.log10(max(speech_level, eps) / max(noise_floor, eps)))
            snr_db = float(np.clip(snr_db, -5.0, 50.0))
        else:
            snr_db = 20.0

        return {
            "peak_dbfs": peak_dbfs,
            "rms_dbfs": rms_dbfs,
            "clipping_ratio": clipping_ratio,
            "estimated_snr_db": snr_db,
        }

    @staticmethod
    def segment_snr_db(samples: np.ndarray, sr: int, start_s: float, end_s: float, noise_floor_rms: float) -> float:
        eps = 1e-9
        s_idx = max(0, int(start_s * sr))
        e_idx = min(len(samples), int(end_s * sr))
        if e_idx <= s_idx:
            return 0.0
        seg = samples[s_idx:e_idx]
        seg_rms = float(np.sqrt(np.mean(seg ** 2) + eps))
        return float(np.clip(20.0 * np.log10(seg_rms / max(noise_floor_rms, eps)), -5.0, 50.0))
