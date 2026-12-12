"""Stage 6: Closed-loop coaching adoption verification and supervisor alert rules."""

from __future__ import annotations

from ..schemas import (
    ChecklistEvaluation,
    FollowUpAdoptionResult,
    SupervisorAlert,
    SupervisorIntelligence,
    VisitTrendPoint,
)
from .store import VisitStore


class ClosedLoopTracker:
    """Checks prior coaching recommendations against current visits and triggers supervisor alerts."""

    def __init__(self, store: VisitStore) -> None:
        self.store = store

    def evaluate_closed_loop(
        self,
        current_visit_id: str,
        rep_id: str,
        rep_name: str,
        store_name: str,
        current_checklist: ChecklistEvaluation,
        seed_if_empty: bool = True,
    ) -> SupervisorIntelligence:
        if seed_if_empty:
            self.store.ensure_simulated_baseline(rep_id=rep_id, rep_name=rep_name)

        visits = self.store.get_rep_visits(rep_id)
        prior_actions = self.store.get_open_coaching_actions(rep_id, exclude_visit_id=current_visit_id)
        current_map = {item.item_id: item for item in current_checklist.items}

        follow_up_checks: list[FollowUpAdoptionResult] = []
        # Check most recent open/prior recommendations (deduplicated by target_item_id, latest first)
        seen_targets: set[str] = set()
        implemented_cnt = 0
        evaluated_cnt = 0

        for act in prior_actions:
            tid = act["target_item_id"]
            if tid in seen_targets:
                continue
            seen_targets.add(tid)

            cur_item = current_map.get(tid)
            if cur_item is None:
                adoption = "unknown"
                ev_seg = ""
                ev_quote = ""
                expl = f"Checklist item '{tid}' is not present in the active visit template."
            elif cur_item.status == "covered_and_answered":
                adoption = "implemented"
                ev_seg = cur_item.evidence[0].segment_id if cur_item.evidence else ""
                ev_quote = cur_item.evidence[0].quote if cur_item.evidence else cur_item.finding_summary
                expl = f"Rep successfully covered '{cur_item.item_name}' in this visit."
                implemented_cnt += 1
                evaluated_cnt += 1
            elif cur_item.status == "missed_not_covered":
                adoption = "not_implemented"
                ev_seg = ""
                ev_quote = ""
                expl = f"'{cur_item.item_name}' remained missed/not covered despite prior coaching."
                evaluated_cnt += 1
            elif cur_item.status == "discussed_but_incomplete":
                adoption = "not_implemented"
                ev_seg = cur_item.evidence[0].segment_id if cur_item.evidence else ""
                ev_quote = cur_item.evidence[0].quote if cur_item.evidence else cur_item.finding_summary
                expl = f"'{cur_item.item_name}' was raised but remained incomplete without full answer."
                evaluated_cnt += 1
            else:
                adoption = "unknown"
                ev_seg = ""
                ev_quote = ""
                expl = "Insufficient audio evidence in follow-up visit to verify adoption."

            if act["adoption_status"] == "open":
                self.store.update_coaching_adoption(
                    action_id=act["id"],
                    adoption_status=adoption,
                    verified_in_visit_id=current_visit_id,
                    evidence_quote=ev_quote,
                )

            follow_up_checks.append(
                FollowUpAdoptionResult(
                    prior_visit_id=act["visit_id"],
                    prior_visit_date=act["visit_date"],
                    recommendation_id=act["rec_id"],
                    target_item_id=tid,
                    prior_action=act["recommended_action"],
                    adoption_status=adoption,  # type: ignore[arg-type]
                    evidence_segment_id=ev_seg,
                    evidence_quote=ev_quote,
                    explanation=expl,
                )
            )

        # Build visit trend including current visit (if not yet saved, append preview)
        trend: list[VisitTrendPoint] = []
        has_sim = False
        saved_ids = set()
        for v in visits:
            saved_ids.add(v["visit_id"])
            is_sim = bool(v["is_simulated"])
            if is_sim:
                has_sim = True
            trend.append(
                VisitTrendPoint(
                    visit_id=v["visit_id"],
                    visit_date=v["visit_date"],
                    store_name=v["store_name"],
                    visit_score_pct=v["visit_score_pct"],
                    covered_count=v["covered_count"],
                    missed_count=v["missed_count"],
                    is_simulated=is_sim,
                )
            )
        if current_visit_id not in saved_ids:
            trend.append(
                VisitTrendPoint(
                    visit_id=current_visit_id,
                    visit_date="current",
                    store_name=store_name,
                    visit_score_pct=current_checklist.visit_score_pct,
                    covered_count=current_checklist.counts.get("covered_and_answered", 0),
                    missed_count=current_checklist.counts.get("missed_not_covered", 0),
                    is_simulated=False,
                )
            )

        # Detect repeated gaps across prior findings + current checklist
        findings = self.store.get_rep_findings(rep_id)
        by_item: dict[str, list[dict]] = {}
        for f in findings:
            if f["visit_id"] == current_visit_id:
                continue
            by_item.setdefault(f["item_id"], []).append(f)

        repeated_gaps: list[dict] = []
        alerts: list[SupervisorAlert] = []
        alert_idx = 0

        for item in current_checklist.items:
            hist = by_item.get(item.item_id, [])
            statuses = [h["status"] for h in hist] + [item.status]
            consecutive_gaps = 0
            for st in reversed(statuses):
                if st in {"missed_not_covered", "discussed_but_incomplete"}:
                    consecutive_gaps += 1
                else:
                    break
            total_misses = sum(1 for st in statuses if st in {"missed_not_covered", "discussed_but_incomplete"})
            if consecutive_gaps >= 2:
                repeated_gaps.append(
                    {
                        "item_id": item.item_id,
                        "item_name": item.item_name,
                        "priority": item.priority,
                        "consecutive_misses": consecutive_gaps,
                        "total_misses": total_misses,
                        "visits_observed": len(statuses),
                    }
                )
                if (item.priority == "high" and consecutive_gaps >= 2) or consecutive_gaps >= 3:
                    alert_idx += 1
                    sev = "critical" if (item.priority == "high" and consecutive_gaps >= 3) else "warning"
                    actor_label = "MR" if rep_id.startswith("SESSION-") else f"{rep_name} ({rep_id})"
                    alerts.append(
                        SupervisorAlert(
                            alert_id=f"ALERT-{alert_idx:02d}",
                            severity=sev,  # type: ignore[arg-type]
                            rep_id=rep_id,
                            rule_triggered=f"{consecutive_gaps}_consecutive_{item.priority}_priority_gaps",
                            repeated_gap_item_id=item.item_id,
                            consecutive_misses=consecutive_gaps,
                            message=(
                                f"{actor_label} missed or partially covered '{item.item_name}' "
                                f"in {consecutive_gaps} consecutive visits."
                            ),
                            recommended_supervisor_action=(
                                f"Schedule 15-min pre-visit coaching huddle & joint field ride-along focusing on '{item.item_name}'."
                            ),
                        )
                    )

        adoption_pct = round((implemented_cnt / evaluated_cnt) * 100.0, 1) if evaluated_cnt > 0 else None
        if adoption_pct is not None and adoption_pct < 50.0 and evaluated_cnt >= 2:
            alert_idx += 1
            actor_name = "MR" if rep_id.startswith("SESSION-") else rep_name
            alerts.append(
                SupervisorAlert(
                    alert_id=f"ALERT-{alert_idx:02d}",
                    severity="warning",
                    rep_id=rep_id,
                    rule_triggered="low_coaching_adoption_rate",
                    repeated_gap_item_id="overall_adoption",
                    consecutive_misses=evaluated_cnt - implemented_cnt,
                    message=f"Low coaching adoption rate ({adoption_pct}%) for {actor_name} on follow-up visit.",
                    recommended_supervisor_action="Review coaching clarity and verify rep pre-call checklist activation.",
                )
            )

        return SupervisorIntelligence(
            rep_id=rep_id,
            rep_name=rep_name,
            store_name=store_name,
            is_simulated_history=has_sim,
            visit_history_summary=trend,
            follow_up_checks=follow_up_checks,
            repeated_gaps=repeated_gaps,
            supervisor_alerts=alerts,
            adoption_rate_pct=adoption_pct,
        )
