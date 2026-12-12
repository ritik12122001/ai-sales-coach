"""Evaluation metrics: WER/CER, Entity Precision/Recall/F1, Checklist Accuracy & Evidence Grounding."""

from __future__ import annotations

import re
from collections import Counter
from jiwer import cer, wer
from rapidfuzz import fuzz

from ..schemas import VisitAnalysisResult


def normalize_for_wer(text: str) -> str:
    """Standard ASR normalization preserving [unclear] tokens explicitly."""
    text = text.lower()
    text = re.sub(r"\[seg-\d+\s+[\d:\.\-]+\]", " ", text)
    text = re.sub(r"\b(sales rep|retailer|uncertain)\s*:", " ", text)
    text = text.replace("[unclear speech / overlapping audio]", " unclear ")
    text = text.replace("[unclear]", " unclear ")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_wer_cer(reference_text: str, hypothesis_text: str) -> dict[str, float]:
    ref_n = normalize_for_wer(reference_text)
    hyp_n = normalize_for_wer(hypothesis_text)
    if not ref_n:
        return {"wer": 0.0 if not hyp_n else 1.0, "cer": 0.0 if not hyp_n else 1.0}
    return {
        "wer": round(float(wer(ref_n, hyp_n)), 4),
        "cer": round(float(cer(ref_n, hyp_n)), 4),
    }


def compute_entity_prf1(
    gold_items: list[str],
    pred_items: list[str],
    match_threshold: float = 0.70,
) -> dict[str, float | int]:
    """Greedy bipartite fuzzy matching for extracted entities/topics."""
    g_norm = [re.sub(r"\s+", " ", g.lower().strip()) for g in gold_items if g.strip()]
    p_norm = [re.sub(r"\s+", " ", p.lower().strip()) for p in pred_items if p.strip()]

    if not g_norm and not p_norm:
        return {"tp": 0, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0}

    used_pred: set[int] = set()
    tp = 0
    for g in g_norm:
        best_j = -1
        best_sc = 0.0
        for j, p in enumerate(p_norm):
            if j in used_pred:
                continue
            sc = max(fuzz.token_set_ratio(g, p), fuzz.partial_ratio(g, p)) / 100.0
            if sc >= match_threshold and sc > best_sc:
                best_sc = sc
                best_j = j
        if best_j >= 0:
            used_pred.add(best_j)
            tp += 1

    fp = len(p_norm) - tp
    fn = len(g_norm) - tp
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def compute_checklist_metrics(
    gold_map: dict[str, str],
    pred_map: dict[str, str],
) -> dict:
    keys = sorted(set(gold_map.keys()) & set(pred_map.keys()))
    if not keys:
        return {"accuracy": 0.0, "macro_f1": 0.0, "total": 0, "correct": 0, "confusion": {}}

    correct = sum(1 for k in keys if gold_map[k] == pred_map[k])
    acc = correct / len(keys)

    classes = sorted(set(gold_map.values()) | set(pred_map.values()))
    f1s = []
    confusion: dict[str, int] = Counter()
    for k in keys:
        confusion[f"{gold_map[k]} -> {pred_map[k]}"] += 1
    for c in classes:
        tp = sum(1 for k in keys if gold_map[k] == c and pred_map[k] == c)
        fp = sum(1 for k in keys if gold_map[k] != c and pred_map[k] == c)
        fn = sum(1 for k in keys if gold_map[k] == c and pred_map[k] != c)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2 * p * r / (p + r)) if (p + r) > 0 else 0.0)

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(sum(f1s) / max(len(f1s), 1), 4),
        "total": len(keys),
        "correct": correct,
        "confusion": dict(confusion),
    }


def compute_evidence_grounding_rate(result: VisitAnalysisResult) -> dict[str, float | int]:
    intel = result.intelligence
    total_intel = intel.verified_evidence_count + intel.inferred_review_count
    chk_anchors = [a for item in result.checklist.items for a in item.evidence]
    verified_chk = sum(1 for a in chk_anchors if a.grounding_status in {"verified_verbatim", "verified_fuzzy"})
    total = total_intel + len(chk_anchors)
    verified = intel.verified_evidence_count + verified_chk
    return {
        "total_grounded_claims": total,
        "verified_claims": verified,
        "grounding_rate": round(verified / max(total, 1), 4),
    }
