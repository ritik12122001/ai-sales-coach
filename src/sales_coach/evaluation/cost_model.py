"""Production cost modeling per audio minute and at 1,000 / 10,000 audio hours."""

from __future__ import annotations

from ..config import load_pricing_config
from ..schemas import CostBreakdown


def compute_cost_breakdown(
    asr_provider: str,
    intelligence_provider: str,
    duration_seconds: float,
    pricing_path: str | None = None,
) -> CostBreakdown:
    cfg = load_pricing_config(pricing_path).get("models", {})

    if asr_provider == "groq":
        key = "groq_whisper_plus_llm"
    elif asr_provider == "gemini":
        key = "gemini_native_audio"
    elif asr_provider == "sarvam":
        key = "sarvam_plus_gemini"
    elif "gemini" in intelligence_provider or "openai" in intelligence_provider or "groq" in intelligence_provider:
        key = "whisper_plus_gemini_flash"
    else:
        key = "local_hybrid"

    entry = cfg.get(key, {})
    asr_rate = float(entry.get("asr_cost_per_audio_min_usd", 0.0))
    llm_rate = float(entry.get("llm_cost_per_audio_min_usd", 0.0))
    infra_rate = float(entry.get("infra_cost_per_audio_min_usd", 0.0))

    audio_mins = duration_seconds / 60.0
    total_per_min = asr_rate + llm_rate + infra_rate
    measured_api = (asr_rate + llm_rate) * audio_mins if key != "local_hybrid" else 0.0
    est_compute = infra_rate * audio_mins

    return CostBreakdown(
        provider_combo=entry.get("label", key),
        measured_api_cost_usd=round(measured_api, 6),
        estimated_compute_cost_usd=round(est_compute, 6),
        cost_per_audio_min_usd=round(total_per_min, 5),
        projected_1000_hr_usd=round(total_per_min * 60000.0, 2),
        projected_10000_hr_usd=round(total_per_min * 600000.0, 2),
        cost_notes=entry.get("notes", ""),
    )


def build_scaling_comparison_table(pricing_path: str | None = None) -> list[dict]:
    cfg = load_pricing_config(pricing_path).get("models", {})
    rows = []
    for key, entry in cfg.items():
        per_min = (
            float(entry.get("asr_cost_per_audio_min_usd", 0.0))
            + float(entry.get("llm_cost_per_audio_min_usd", 0.0))
            + float(entry.get("infra_cost_per_audio_min_usd", 0.0))
        )
        rows.append(
            {
                "tier_id": key,
                "label": entry.get("label", key),
                "asr_per_min_usd": entry.get("asr_cost_per_audio_min_usd", 0.0),
                "llm_per_min_usd": entry.get("llm_cost_per_audio_min_usd", 0.0),
                "infra_per_min_usd": entry.get("infra_cost_per_audio_min_usd", 0.0),
                "total_per_min_usd": round(per_min, 5),
                "cost_1000_hr_usd": round(per_min * 60000.0, 2),
                "cost_10000_hr_usd": round(per_min * 600000.0, 2),
                "notes": entry.get("notes", ""),
            }
        )
    return rows
