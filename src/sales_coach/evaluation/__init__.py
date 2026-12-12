"""Accuracy, speed/latency, and cost scaling evaluation suite."""

from .metrics import (
    compute_wer_cer,
    compute_entity_prf1,
    compute_checklist_metrics,
    compute_evidence_grounding_rate,
)
from .cost_model import compute_cost_breakdown, build_scaling_comparison_table

__all__ = [
    "compute_wer_cer",
    "compute_entity_prf1",
    "compute_checklist_metrics",
    "compute_evidence_grounding_rate",
    "compute_cost_breakdown",
    "build_scaling_comparison_table",
]
