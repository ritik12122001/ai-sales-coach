# Measured Benchmark Evaluation Report

- **Test Hardware**: CPU-only (12 logical cores, 16 GB RAM, Intel Iris Xe, no CUDA)
- **ASR Engine**: faster-whisper base (int8) (preload 1.394s)
- **Clips Evaluated**: 5 (385.79s total audio)

## Accuracy Summary
- **Clean Mean WER / CER**: 25.80% / 18.63%
- **All Clips Mean WER / CER (incl. overlap stress)**: 23.30% / 16.31%
- **Entity Extraction (Micro P / R / F1)**: 64.15% / 77.27% / 70.10%
- **Checklist Classification Accuracy / Macro-F1 (50 decisions)**: 88.00% / 83.14%
- **Evidence Grounding Rate**: 100.00%

## Latency & Speed Summary
- **Mean ASR Time / RTF**: 5.248s / 0.0715
- **Mean / P50 / P95 End-to-End Time**: 6.958s / 7.305s / 9.396s
- **Mean End-to-End RTF**: 0.0939
