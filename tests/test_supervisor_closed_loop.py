"""Tests for Stage 6 closed-loop follow-up tracking, repeated gaps, and supervisor alerts."""

from __future__ import annotations

from pathlib import Path

from sales_coach.config import load_checklist_config
from sales_coach.schemas import ChecklistEvaluation, ChecklistItemResult, EvidenceAnchor
from sales_coach.supervisor import ClosedLoopTracker, VisitStore


def _make_checklist(covered_ids: set[str]) -> ChecklistEvaluation:
    cfg = load_checklist_config()
    items = []
    counts = {
        "covered_and_answered": 0,
        "discussed_but_incomplete": 0,
        "missed_not_covered": 0,
        "not_applicable_or_insufficient_evidence": 0,
    }
    for it in cfg.items:
        st = "covered_and_answered" if it.id in covered_ids else "missed_not_covered"
        counts[st] += 1
        items.append(
            ChecklistItemResult(
                item_id=it.id,
                item_name=it.name,
                priority=it.priority,  # type: ignore[arg-type]
                weight=it.weight,
                status=st,  # type: ignore[arg-type]
                score_points=1.0 if st == "covered_and_answered" else 0.0,
                confidence=0.95,
                finding_summary=f"Status for {it.name}: {st}",
                evidence=[
                    EvidenceAnchor(
                        segment_id="SEG-001",
                        timestamp_range="00:00.0-00:05.0",
                        speaker="Sales Rep",
                        quote="Sample evidence quote",
                    )
                ]
                if st == "covered_and_answered"
                else [],
            )
        )
    return ChecklistEvaluation(
        template_id=cfg.template_id,
        template_name=cfg.template_name,
        total_items=len(items),
        applicable_items=len(items),
        counts=counts,
        visit_score_pct=round(len(covered_ids) * 10.0, 1),
        high_priority_gaps=[i.item_name for i in items if i.priority == "high" and i.status != "covered_and_answered"],
        items=items,
    )


def test_closed_loop_adoption_and_repeated_gap_alert(tmp_path: Path) -> None:
    store = VisitStore(tmp_path / "test_closed_loop.db")
    tracker = ClosedLoopTracker(store)

    # Simulated baseline seeds 2 prior visits for REP-101 where competitor_activity was missed twice
    # and order_replenishment had an open recommendation from SIM-VISIT-001 -> implemented in SIM-VISIT-002.
    # Now simulate Visit 3 where rep STILL misses competitor_activity (3rd consecutive!)
    # and covers promotional_schemes (implemented!).
    chk_v3 = _make_checklist({"business_performance", "current_demand", "stock_availability", "promotional_schemes", "order_replenishment"})
    sup = tracker.evaluate_closed_loop(
        current_visit_id="VISIT-LIVE-003",
        rep_id="REP-101",
        rep_name="Rahul Verma",
        store_name="City Care Pharmacy",
        current_checklist=chk_v3,
        seed_if_empty=True,
    )

    assert sup.is_simulated_history is True
    assert len(sup.visit_history_summary) == 3

    follow_map = {f.target_item_id: f.adoption_status for f in sup.follow_up_checks}
    assert follow_map["promotional_schemes"] == "implemented"
    assert follow_map["competitor_activity"] == "not_implemented"

    alert_targets = {a.repeated_gap_item_id: a.severity for a in sup.supervisor_alerts}
    assert alert_targets.get("competitor_activity") == "critical"
