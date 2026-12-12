"""Stage 2 & 4: Configurable 10-activity Checklist Evaluation & Gap Performance Analysis."""

from __future__ import annotations

import re
from typing import Optional

from ..config import ChecklistConfig, ChecklistItemConfig
from ..schemas import (
    ChecklistEvaluation,
    ChecklistItemResult,
    ChecklistStatus,
    ConversationIntelligence,
    EvidenceAnchor,
    TranscriptResult,
    TranscriptSegment,
)
from .grounding import EvidenceGrounder


class ChecklistEvaluator:
    """Evaluates transcript + extracted intelligence against a configurable YAML checklist."""

    def __init__(self, grounder: Optional[EvidenceGrounder] = None) -> None:
        self.grounder = grounder or EvidenceGrounder()

    def evaluate(
        self,
        transcript: TranscriptResult,
        intelligence: ConversationIntelligence,
        checklist_cfg: ChecklistConfig,
    ) -> ChecklistEvaluation:
        segs = transcript.segments
        intelligible_segs = [s for s in segs if s.text.strip() and s.text != "[unclear speech / overlapping audio]"]
        unclear_ratio = transcript.unclear_segment_count / max(len(segs), 1)
        insufficient_audio = len(intelligible_segs) < 2 or transcript.duration_seconds < 8.0 or unclear_ratio > 0.65

        results: list[ChecklistItemResult] = []
        counts = {
            "covered_and_answered": 0,
            "discussed_but_incomplete": 0,
            "missed_not_covered": 0,
            "not_applicable_or_insufficient_evidence": 0,
        }
        weighted_earned = 0.0
        weighted_total = 0.0
        high_priority_gaps: list[str] = []

        for item_cfg in checklist_cfg.items:
            res = self._evaluate_item(
                item_cfg=item_cfg,
                segs=segs,
                intel=intelligence,
                insufficient_audio=insufficient_audio,
                scoring_map=checklist_cfg.scoring,
            )
            results.append(res)
            counts[res.status] += 1
            if res.score_points is not None:
                weighted_earned += res.weight * res.score_points
                weighted_total += res.weight
            if item_cfg.priority == "high" and res.status in {"missed_not_covered", "discussed_but_incomplete"}:
                high_priority_gaps.append(item_cfg.name)

        results = self.grounder.verify_checklist_anchors(results, segs)
        visit_score = round((weighted_earned / weighted_total) * 100.0, 1) if weighted_total > 0 else 0.0

        return ChecklistEvaluation(
            template_id=checklist_cfg.template_id,
            template_name=checklist_cfg.template_name,
            total_items=len(checklist_cfg.items),
            applicable_items=len(checklist_cfg.items) - counts["not_applicable_or_insufficient_evidence"],
            counts=counts,
            visit_score_pct=visit_score,
            high_priority_gaps=high_priority_gaps,
            items=results,
        )

    def _find_matching_segments(self, item_cfg: ChecklistItemConfig, segs: list[TranscriptSegment]) -> list[TranscriptSegment]:
        matched: list[TranscriptSegment] = []
        keywords = [k.lower() for k in item_cfg.expected_keywords]
        for s in segs:
            low = s.text.lower()
            if s.text == "[unclear speech / overlapping audio]":
                continue
            for kw in keywords:
                if " " in kw:
                    if kw in low:
                        matched.append(s)
                        break
                else:
                    # Allow optional plural 's'/'es' suffix (e.g. margin/margins, scheme/schemes)
                    if re.search(rf"\b{re.escape(kw)}(?:e?s)?\b", low):
                        matched.append(s)
                        break
        return matched

    def _evaluate_item(
        self,
        item_cfg: ChecklistItemConfig,
        segs: list[TranscriptSegment],
        intel: ConversationIntelligence,
        insufficient_audio: bool,
        scoring_map: dict[str, Optional[float]],
    ) -> ChecklistItemResult:
        if insufficient_audio:
            return ChecklistItemResult(
                item_id=item_cfg.id,
                item_name=item_cfg.name,
                priority=item_cfg.priority,  # type: ignore[arg-type]
                weight=item_cfg.weight,
                status="not_applicable_or_insufficient_evidence",
                score_points=scoring_map.get("not_applicable_or_insufficient_evidence"),
                confidence=0.4,
                finding_summary="Insufficient intelligible audio to evaluate this checklist activity reliably.",
                gap_reason="Audio clip is too short or heavily degraded/overlapping.",
                evidence=[],
                requires_human_review=True,
            )

        matched_segs = self._find_matching_segments(item_cfg, segs)
        anchors: list[EvidenceAnchor] = [self.grounder.make_anchor(s) for s in matched_segs[:3]]

        status, summary, gap_reason, conf, extra_anchors = self._classify_by_domain_logic(
            item_cfg, matched_segs, segs, intel
        )
        if extra_anchors:
            seen_ids = {a.segment_id for a in anchors}
            for a in extra_anchors:
                if a.segment_id not in seen_ids:
                    anchors.append(a)
                    seen_ids.add(a.segment_id)

        pts = scoring_map.get(status)
        return ChecklistItemResult(
            item_id=item_cfg.id,
            item_name=item_cfg.name,
            priority=item_cfg.priority,  # type: ignore[arg-type]
            weight=item_cfg.weight,
            status=status,
            score_points=pts,
            confidence=round(conf, 2),
            finding_summary=summary,
            gap_reason=gap_reason,
            evidence=anchors[:3],
            requires_human_review=(conf < 0.7 or any(s.confidence_flag != "clear" for s in matched_segs)),
        )

    def _classify_by_domain_logic(
        self,
        item_cfg: ChecklistItemConfig,
        matched_segs: list[TranscriptSegment],
        all_segs: list[TranscriptSegment],
        intel: ConversationIntelligence,
    ) -> tuple[ChecklistStatus, str, str, float, list[EvidenceAnchor]]:
        iid = item_cfg.id
        seg_lookup = {s.segment_id: s for s in all_segs}
        extra_anchors: list[EvidenceAnchor] = []

        def anchors_from_ids(sids: list[str]) -> list[EvidenceAnchor]:
            return [self.grounder.make_anchor(seg_lookup[sid]) for sid in sids if sid in seg_lookup]

        has_rep_turn = any(s.speaker == "Sales Rep" for s in matched_segs)
        has_ret_turn = any(s.speaker == "Retailer" for s in matched_segs)

        # Look ahead up to 2 segments after a Rep prompt to capture split answers
        idx_map = {s.segment_id: idx for idx, s in enumerate(all_segs)}
        for ms in matched_segs:
            pos = idx_map.get(ms.segment_id, -1)
            for offset in (1, 2):
                if 0 <= pos + offset < len(all_segs):
                    nxt = all_segs[pos + offset]
                    if nxt.text != "[unclear speech / overlapping audio]":
                        if nxt.speaker == "Retailer":
                            has_ret_turn = True
                            extra_anchors.append(self.grounder.make_anchor(nxt))
                            break
                        elif "?" in ms.text and not nxt.text.strip().endswith("?") and len(nxt.text.split()) >= 4:
                            # Substantive answer statement even if diarizer mislabeled speaker
                            has_ret_turn = True
                            extra_anchors.append(self.grounder.make_anchor(nxt))
                            break

        if iid == "competitor_activity":
            if intel.competitor_mentions:
                comp = intel.competitor_mentions[0]
                extra_anchors.extend(anchors_from_ids(comp.segment_ids))
                return (
                    "covered_and_answered",
                    f"Competitor activity captured ({', '.join(c.competitor_name for c in intel.competitor_mentions[:3])}).",
                    "",
                    0.9,
                    extra_anchors,
                )
            if matched_segs:
                return (
                    "discussed_but_incomplete",
                    "Competitor topic was raised without specific competitor brand names or activity details.",
                    "Missing specific competing brand names, pricing, or trade scheme details.",
                    0.75,
                    extra_anchors,
                )
            return (
                "missed_not_covered",
                "Competitor activity was not discussed during the visit.",
                "Rep did not ask which competing brands are moving well or running schemes.",
                0.92,
                extra_anchors,
            )

        if iid == "stock_availability":
            if intel.stock_information:
                for st in intel.stock_information:
                    extra_anchors.extend(anchors_from_ids(st.segment_ids))
                has_qty_or_status = any(s.quantity_detail or s.status != "adequate" for s in intel.stock_information)
                if has_qty_or_status and (
                    has_ret_turn
                    or any(re.search(r"\b(\d+|out of stock|stock is over|khatam|running low)\b", s.evidence_quote, re.I) for s in intel.stock_information)
                ):
                    return (
                        "covered_and_answered",
                        f"Stock status confirmed: {', '.join(f'{s.product} ({s.status})' for s in intel.stock_information[:2])}.",
                        "",
                        0.9,
                        extra_anchors,
                    )
                return (
                    "discussed_but_incomplete",
                    "Stock availability mentioned without concrete unit counts or stockout status.",
                    "Confirm unit quantities / days of stock cover per key SKU.",
                    0.76,
                    extra_anchors,
                )
            if matched_segs:
                return (
                    "discussed_but_incomplete",
                    "Stock was briefly inquired without concrete retailer stock count response.",
                    "Missing retailer confirmation on current stock levels.",
                    0.74,
                    extra_anchors,
                )
            return (
                "missed_not_covered",
                "Stock availability audit was missed.",
                "Rep did not verify on-hand stock levels or stockouts.",
                0.91,
                extra_anchors,
            )

        if iid == "promotional_schemes":
            schemes = [p for p in intel.pricing_and_scheme_discussions if p.kind == "scheme"]
            if schemes:
                for sc in schemes:
                    extra_anchors.extend(anchors_from_ids(sc.segment_ids))
                has_terms = any(re.search(r"\d+\s*\+\s*\d+|\d+\s*plus\s*\d+|\d+%|bonus|slab", s.detail, re.I) for s in schemes)
                if has_terms:
                    return (
                        "covered_and_answered",
                        f"Promotional scheme discussed with concrete terms: {schemes[0].detail[:100]}",
                        "",
                        0.89,
                        extra_anchors,
                    )
                return (
                    "discussed_but_incomplete",
                    "Promotional scheme mentioned, but exact slab terms or retailer uptake not confirmed.",
                    "State exact bonus slab terms and confirm retailer enrollment.",
                    0.78,
                    extra_anchors,
                )
            if matched_segs:
                return (
                    "discussed_but_incomplete",
                    "Promotions touched upon without clear scheme mechanics.",
                    "Clarify active bonus/slab scheme terms.",
                    0.74,
                    extra_anchors,
                )
            return (
                "missed_not_covered",
                "Active promotional schemes were not presented.",
                "Rep missed pitching monthly trade/bonus schemes.",
                0.9,
                extra_anchors,
            )

        if iid == "pricing_concerns":
            pricing = [p for p in intel.pricing_and_scheme_discussions if p.kind in {"pricing", "margin"}]
            price_obj = [o for o in intel.retailer_objections if o.category in {"price", "margin"}]
            if pricing or price_obj:
                for p in pricing:
                    extra_anchors.extend(anchors_from_ids(p.segment_ids))
                for o in price_obj:
                    extra_anchors.extend(anchors_from_ids(o.segment_ids))
                has_concrete = any(
                    re.search(r"\b(\d+\s*%|fair|good|comfortable|competitive|extra)\b", p.detail, re.I)
                    for p in pricing
                )
                if has_ret_turn or price_obj or has_concrete:
                    return (
                        "covered_and_answered",
                        "Pricing/margin feedback captured from retailer.",
                        "" if not (price_obj and not price_obj[0].addressed_by_rep) else "Pricing/margin concern raised; follow-up value justification needed.",
                        0.87,
                        extra_anchors,
                    )
                return (
                    "discussed_but_incomplete",
                    "Pricing mentioned without capturing concrete retailer margin feedback.",
                    "Confirm whether PTR/margins are competitive for the retailer.",
                    0.74,
                    extra_anchors,
                )
            if matched_segs:
                return (
                    "discussed_but_incomplete",
                    "Pricing keyword detected without full margin discussion.",
                    "Ask directly about margin satisfaction vs alternatives.",
                    0.72,
                    extra_anchors,
                )
            return (
                "missed_not_covered",
                "Pricing and margin concerns were not checked.",
                "Rep did not verify retailer comfort with PTR/margins.",
                0.88,
                extra_anchors,
            )

        if iid == "objections":
            if intel.retailer_objections:
                for o in intel.retailer_objections:
                    extra_anchors.extend(anchors_from_ids(o.segment_ids))
                all_resolved = all(o.addressed_by_rep for o in intel.retailer_objections)
                if all_resolved:
                    return (
                        "covered_and_answered",
                        f"Retailer objection(s) surfaced and addressed ({intel.retailer_objections[0].category}).",
                        "",
                        0.89,
                        extra_anchors,
                    )
                unresolved = [o for o in intel.retailer_objections if not o.addressed_by_rep]
                return (
                    "discussed_but_incomplete",
                    f"Retailer raised {len(unresolved)} objection(s) ({unresolved[0].category}) without complete rep resolution.",
                    f"Unresolved retailer {unresolved[0].category} objection requires policy/credit/return follow-through.",
                    0.88,
                    extra_anchors,
                )
            no_obj_segs = [s for s in all_segs if re.search(r"\bno objections?\b", s.text, re.I)]
            if no_obj_segs or (matched_segs and (has_rep_turn or has_ret_turn) and len(matched_segs) >= 2):
                for ns in no_obj_segs:
                    extra_anchors.append(self.grounder.make_anchor(ns))
                return (
                    "covered_and_answered",
                    "Rep proactively checked for store concerns and confirmed no blockers.",
                    "",
                    0.86,
                    extra_anchors,
                )
            if matched_segs:
                return (
                    "discussed_but_incomplete",
                    "Potential concern mentioned without structured objection resolution.",
                    "Probe explicitly for delivery, credit, or return concerns.",
                    0.72,
                    extra_anchors,
                )
            return (
                "missed_not_covered",
                "Rep did not probe for retailer objections or operational blockers.",
                "Ask whether credit terms, returns, or distributor delays are holding back orders.",
                0.86,
                extra_anchors,
            )

        if iid == "order_replenishment":
            order_commits = [
                c for c in intel.commitments
                if any(w in c.action.lower() for w in ["order", "book", "deliver", "send", "dispatch", "strips", "boxes", "bottles", "cartons", "cases", "indent"])
            ]
            if order_commits:
                for c in order_commits:
                    extra_anchors.extend(anchors_from_ids(c.segment_ids))
                return (
                    "covered_and_answered",
                    f"Replenishment order/commitment captured: {order_commits[0].action[:100]}",
                    "",
                    0.91,
                    extra_anchors,
                )
            if matched_segs:
                return (
                    "discussed_but_incomplete",
                    "Order/replenishment touched upon without confirmed SKU quantities or delivery commitment.",
                    "No confirmed PO quantity or follow-up order date captured.",
                    0.78,
                    extra_anchors,
                )
            return (
                "missed_not_covered",
                "Order / replenishment close was missed.",
                "Rep exited visit without asking for a replenishment order or next-order date.",
                0.92,
                extra_anchors,
            )

        # General deterministic evaluation (business_performance, current_demand, product_requirements, product_movement)
        if matched_segs:
            has_q = any("?" in s.text for s in matched_segs)
            has_statement = any(not s.text.strip().endswith("?") and len(s.text.split()) >= 5 for s in matched_segs) or has_ret_turn
            if (has_rep_turn and has_ret_turn) or (has_q and has_statement) or len(matched_segs) >= 2:
                return (
                    "covered_and_answered",
                    f"{item_cfg.name} discussed and answered ({matched_segs[0].text[:95]}).",
                    "",
                    0.87,
                    extra_anchors,
                )
            if has_statement and len(matched_segs[0].text.split()) >= 7:
                return (
                    "covered_and_answered",
                    f"Substantive update captured on {item_cfg.name.lower()}: {matched_segs[0].text[:95]}",
                    "",
                    0.82,
                    extra_anchors,
                )
            return (
                "discussed_but_incomplete",
                f"{item_cfg.name} was mentioned briefly without full two-way confirmation.",
                f"Follow up to satisfy completion criteria: {item_cfg.completion_criteria}",
                0.75,
                extra_anchors,
            )

        return (
            "missed_not_covered",
            f"{item_cfg.name} was not covered in the conversation.",
            f"Rep missed probing: {item_cfg.description}",
            0.9,
            extra_anchors,
        )
