"""Runs the reproducible end-to-end accuracy, speed, RTF, and cost benchmark suite."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sales_coach.config import REPORTS_DIR, Settings
from sales_coach.evaluation import (
    build_scaling_comparison_table,
    compute_checklist_metrics,
    compute_entity_prf1,
    compute_evidence_grounding_rate,
    compute_wer_cer,
)
from sales_coach.pipeline import SalesCoachPipeline


MANIFEST_PATH = PROJECT_ROOT / "data" / "benchmark_scripts" / "benchmark_manifest.json"


def _flatten_predicted_entities(res) -> list[str]:
    intel = res.intelligence
    items: list[str] = []
    items.extend(p.name for p in intel.product_and_brand_references)
    items.extend(c.competitor_name for c in intel.competitor_mentions)
    items.extend(f"{s.product} {s.status} {s.quantity_detail}" for s in intel.stock_information)
    items.extend(p.detail for p in intel.pricing_and_scheme_discussions)
    items.extend(f"{o.category} {o.summary}" for o in intel.retailer_objections)
    items.extend(c.action for c in intel.commitments)
    return items


def _flatten_gold_entities(gold: dict) -> list[str]:
    items: list[str] = []
    for k in ["products", "competitors", "stock_signals", "pricing_schemes", "objections", "commitments"]:
        items.extend(gold.get(k, []))
    return items


def run_suite() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Use isolated benchmark DB so benchmark doesn't pollute live UI history
    bench_db = REPORTS_DIR / "benchmark_eval.db"
    if bench_db.exists():
        bench_db.unlink()

    settings = Settings(db_path=str(bench_db))
    pipe = SalesCoachPipeline(settings)

    t_cold0 = time.perf_counter()
    pipe.preload()
    cold_preload_s = round(time.perf_counter() - t_cold0, 3)

    per_clip = []
    all_gold_chk: dict[str, str] = {}
    all_pred_chk: dict[str, str] = {}
    total_tp = total_fp = total_fn = 0

    for entry in manifest:
        audio_file = PROJECT_ROOT / entry["audio_path"]
        # Use auto-detect or hint language based on scenario
        lang_hint = entry.get("language", "auto")
        res = pipe.analyze(
            audio_path=audio_file,
            rep_id=entry["rep_id"],
            rep_name=entry["rep_name"],
            store_name=entry["store_name"],
            language=lang_hint,
            persist=True,
            seed_simulated_history=True,
            visit_id=f"BENCH-{entry['id']}",
        )

        hyp_text = " ".join(s.text for s in res.transcript.segments)
        wer_res = compute_wer_cer(entry["reference_transcript"], hyp_text)

        gold_ents = _flatten_gold_entities(entry["gold_entities"])
        pred_ents = _flatten_predicted_entities(res)
        ent_prf = compute_entity_prf1(gold_ents, pred_ents, match_threshold=0.68)
        total_tp += int(ent_prf["tp"])
        total_fp += int(ent_prf["fp"])
        total_fn += int(ent_prf["fn"])

        gold_chk = entry["gold_checklist"]
        pred_chk = {it.item_id: it.status for it in res.checklist.items}
        chk_metrics = compute_checklist_metrics(gold_chk, pred_chk)
        for k, v in gold_chk.items():
            all_gold_chk[f"{entry['id']}::{k}"] = v
            all_pred_chk[f"{entry['id']}::{k}"] = pred_chk.get(k, "missed_not_covered")

        ground_res = compute_evidence_grounding_rate(res)

        per_clip.append(
            {
                "id": entry["id"],
                "audio_file": entry["audio_path"],
                "duration_s": res.transcript.duration_seconds,
                "detected_language": res.transcript.detected_language,
                "snr_db": res.transcript.audio_diagnostics.estimated_snr_db,
                "unclear_segments_flagged": res.transcript.unclear_segment_count,
                "wer": wer_res["wer"],
                "cer": wer_res["cer"],
                "entity_precision": ent_prf["precision"],
                "entity_recall": ent_prf["recall"],
                "entity_f1": ent_prf["f1"],
                "checklist_accuracy": chk_metrics["accuracy"],
                "checklist_macro_f1": chk_metrics["macro_f1"],
                "grounding_rate": ground_res["grounding_rate"],
                "visit_score_pct": res.checklist.visit_score_pct,
                "asr_s": res.telemetry.asr_s,
                "total_e2e_s": res.telemetry.total_end_to_end_s,
                "asr_rtf": res.telemetry.asr_rtf,
                "e2e_rtf": res.telemetry.end_to_end_rtf,
                "hypothesis_preview": hyp_text[:280],
            }
        )
        print(
            f"[{entry['id']}] WER={wer_res['wer']:.3f} | EntF1={ent_prf['f1']:.3f} | "
            f"ChkAcc={chk_metrics['accuracy']:.2f} | ASR={res.telemetry.asr_s}s | E2E={res.telemetry.total_end_to_end_s}s (RTF={res.telemetry.end_to_end_rtf})"
        )

    clean_clips = [c for c in per_clip if "stress" not in c["id"]]
    e2e_times = [c["total_e2e_s"] for c in per_clip]
    asr_times = [c["asr_s"] for c in per_clip]
    overall_chk = compute_checklist_metrics(all_gold_chk, all_pred_chk)

    micro_p = total_tp / max(total_tp + total_fp, 1)
    micro_r = total_tp / max(total_tp + total_fn, 1)
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    summary = {
        "test_conditions": {
            "hardware": "CPU-only (12 logical cores, 16 GB RAM, Intel Iris Xe, no CUDA)",
            "asr_model": f"faster-whisper {settings.whisper_model_size} ({settings.whisper_compute_type})",
            "intelligence_engine": "local_hybrid_semantic_rule + EvidenceGrounder",
            "warm_model_preload_s": cold_preload_s,
            "num_clips": len(per_clip),
            "total_audio_s": round(sum(c["duration_s"] for c in per_clip), 2),
        },
        "clean_mean_wer": round(float(np.mean([c["wer"] for c in clean_clips])), 4),
        "clean_mean_cer": round(float(np.mean([c["cer"] for c in clean_clips])), 4),
        "all_mean_wer": round(float(np.mean([c["wer"] for c in per_clip])), 4),
        "all_mean_cer": round(float(np.mean([c["cer"] for c in per_clip])), 4),
        "mean_entity_precision": round(micro_p, 4),
        "mean_entity_recall": round(micro_r, 4),
        "mean_entity_f1": round(micro_f1, 4),
        "mean_checklist_accuracy": overall_chk["accuracy"],
        "mean_checklist_macro_f1": overall_chk["macro_f1"],
        "checklist_confusion": overall_chk["confusion"],
        "mean_grounding_rate": round(float(np.mean([c["grounding_rate"] for c in per_clip])), 4),
        "mean_asr_s": round(float(np.mean(asr_times)), 3),
        "mean_e2e_s": round(float(np.mean(e2e_times)), 3),
        "p50_e2e_s": round(float(np.percentile(e2e_times, 50)), 3),
        "p95_e2e_s": round(float(np.percentile(e2e_times, 95)), 3),
        "mean_asr_rtf": round(float(np.mean([c["asr_rtf"] for c in per_clip])), 4),
        "mean_e2e_rtf": round(float(np.mean([c["e2e_rtf"] for c in per_clip])), 4),
    }

    payload = {
        "summary": summary,
        "per_clip": per_clip,
        "cost_scaling_tiers": build_scaling_comparison_table(settings.pricing_config_path),
    }

    out_json = REPORTS_DIR / "benchmark_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Also write concise Markdown summary
    md_lines = [
        "# Measured Benchmark Evaluation Report",
        "",
        f"- **Test Hardware**: {summary['test_conditions']['hardware']}",
        f"- **ASR Engine**: {summary['test_conditions']['asr_model']} (preload {cold_preload_s}s)",
        f"- **Clips Evaluated**: {summary['test_conditions']['num_clips']} ({summary['test_conditions']['total_audio_s']}s total audio)",
        "",
        "## Accuracy Summary",
        f"- **Clean Mean WER / CER**: {summary['clean_mean_wer']*100:.2f}% / {summary['clean_mean_cer']*100:.2f}%",
        f"- **All Clips Mean WER / CER (incl. overlap stress)**: {summary['all_mean_wer']*100:.2f}% / {summary['all_mean_cer']*100:.2f}%",
        f"- **Entity Extraction (Micro P / R / F1)**: {summary['mean_entity_precision']*100:.2f}% / {summary['mean_entity_recall']*100:.2f}% / {summary['mean_entity_f1']*100:.2f}%",
        f"- **Checklist Classification Accuracy / Macro-F1 (50 decisions)**: {summary['mean_checklist_accuracy']*100:.2f}% / {summary['mean_checklist_macro_f1']*100:.2f}%",
        f"- **Evidence Grounding Rate**: {summary['mean_grounding_rate']*100:.2f}%",
        "",
        "## Latency & Speed Summary",
        f"- **Mean ASR Time / RTF**: {summary['mean_asr_s']}s / {summary['mean_asr_rtf']}",
        f"- **Mean / P50 / P95 End-to-End Time**: {summary['mean_e2e_s']}s / {summary['p50_e2e_s']}s / {summary['p95_e2e_s']}s",
        f"- **Mean End-to-End RTF**: {summary['mean_e2e_rtf']}",
        "",
    ]
    (REPORTS_DIR / "benchmark_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved measured benchmark outputs to {out_json}")
    return payload


if __name__ == "__main__":
    run_suite()
