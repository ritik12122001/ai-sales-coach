"""Stage 5: Evidence-Backed AI Coaching Recommendations Generator."""

from __future__ import annotations

from ..config import ChecklistConfig
from ..schemas import (
    ChecklistEvaluation,
    CoachingPlan,
    CoachingRecommendation,
    ConversationIntelligence,
    EvidenceAnchor,
    TranscriptResult,
)


IMPACT_BY_ITEM = {
    "business_performance": "Account health visibility & relationship trust",
    "current_demand": "Higher prescription-to-stock alignment",
    "stock_availability": "Prevent immediate stockouts & lost prescriptions",
    "competitor_activity": "Competitive intelligence & share defense",
    "pricing_concerns": "Margin retention & objection preemption",
    "product_requirements": "Portfolio expansion & unmet SKU capture",
    "promotional_schemes": "Higher order volume via trade slab uptake",
    "product_movement": "Faster sell-through & reduced expiry write-offs",
    "objections": "Unblock stalled orders & improve retailer satisfaction",
    "order_replenishment": "Direct order conversion & revenue capture",
}


class CoachingGenerator:
    """Produces specific, evidence-anchored coaching recommendations from checklist & intelligence."""

    def generate(
        self,
        transcript: TranscriptResult,
        intelligence: ConversationIntelligence,
        checklist: ChecklistEvaluation,
        checklist_cfg: ChecklistConfig,
    ) -> CoachingPlan:
        cfg_map = {item.id: item for item in checklist_cfg.items}
        strengths: list[str] = []
        recommendations: list[CoachingRecommendation] = []

        # 1. Highlight genuine evidence-backed strengths
        for item in checklist.items:
            if item.status == "covered_and_answered":
                anchor_txt = f" [{item.evidence[0].segment_id} {item.evidence[0].timestamp_range}]" if item.evidence else ""
                strengths.append(f"{item.item_name}: {item.finding_summary}{anchor_txt}")

        # 2. Rank actionable gaps (high priority + missed/incomplete first)
        gap_items = [
            it for it in checklist.items
            if it.status in {"missed_not_covered", "discussed_but_incomplete"}
        ]
        prio_rank = {"high": 0, "medium": 1, "low": 2}
        status_rank = {"missed_not_covered": 0, "discussed_but_incomplete": 1}
        gap_items.sort(key=lambda x: (prio_rank.get(x.priority, 2), status_rank.get(x.status, 1), -x.weight))

        low_stock_skus = [s for s in intelligence.stock_information if s.status in {"out_of_stock", "low_stock"}]
        unresolved_objs = [o for o in intelligence.retailer_objections if not o.addressed_by_rep]
        top_products = [p.name for p in intelligence.product_and_brand_references if p.role != "competitor"]

        seg_lookup = {s.segment_id: s for s in transcript.segments}

        for idx, gap in enumerate(gap_items, start=1):
            cfg_item = cfg_map.get(gap.item_id)
            anchors: list[EvidenceAnchor] = list(gap.evidence)
            observation = gap.finding_summary
            suggested_script = cfg_item.suggested_question if cfg_item else f"Follow up on {gap.item_name}."
            action = gap.gap_reason or f"Address {gap.item_name} on the next interaction."
            grounding_type = "direct_evidence"

            # Contextualize recommendations using actual transcript facts!
            if gap.item_id == "competitor_activity":
                cat_hint = top_products[0] if top_products else "your fast-moving category"
                action = (
                    f"Probe competing brands gaining share around {cat_hint}, including trade margins or schemes offered."
                )
                suggested_script = (
                    f"\"Since demand is active for {cat_hint}, which competing brands are performing well at your counter "
                    "and what margins or schemes are they offering?\""
                )
            elif gap.item_id == "order_replenishment" and low_stock_skus:
                sku = low_stock_skus[0]
                for sid in sku.segment_ids:
                    if sid in seg_lookup and sid not in {a.segment_id for a in anchors}:
                        s = seg_lookup[sid]
                        anchors.append(
                            EvidenceAnchor(
                                segment_id=s.segment_id,
                                timestamp_range=s.timestamp_label,
                                speaker=s.speaker,
                                quote=sku.evidence_quote or s.text,
                                grounding_status=sku.grounding_status,
                                grounding_score=sku.grounding_score,
                            )
                        )
                observation = (
                    f"Retailer flagged {sku.status.replace('_', ' ')} on '{sku.product}' ({sku.quantity_detail}), "
                    "but no replenishment order was closed."
                )
                action = f"Convert the observed '{sku.product}' stock gap into a confirmed stockist replenishment indent."
                suggested_script = (
                    f"\"Since {sku.product} is currently {sku.status.replace('_', ' ')} ({sku.quantity_detail}), "
                    "shall I book a replenishment order with your stockist for tomorrow morning's delivery?\""
                )
            elif gap.item_id == "objections" and unresolved_objs:
                obj = unresolved_objs[0]
                for sid in obj.segment_ids:
                    if sid in seg_lookup and sid not in {a.segment_id for a in anchors}:
                        s = seg_lookup[sid]
                        anchors.append(
                            EvidenceAnchor(
                                segment_id=s.segment_id,
                                timestamp_range=s.timestamp_label,
                                speaker=s.speaker,
                                quote=obj.evidence_quote or s.text,
                                grounding_status=obj.grounding_status,
                                grounding_score=obj.grounding_score,
                            )
                        )
                observation = f"Retailer raised an unresolved {obj.category} objection: \"{obj.summary}\""
                action = f"Return with a concrete policy/commercial resolution for the {obj.category} objection before pitching extra SKUs."
                suggested_script = (
                    f"\"To address your {obj.category} concern from our last chat, here is the exact credit/return "
                    "support we can activate on this invoice.\""
                )
            elif gap.item_id == "promotional_schemes" and top_products:
                action = f"Present active bonus/slab schemes tied specifically to {top_products[0]} to boost basket size."
                suggested_script = (
                    f"\"On {top_products[0]}, we currently have a bonus trade slab active this month — "
                    "would booking the slab pack help improve your net margin?\""
                )

            if gap.requires_human_review or transcript.unclear_segment_count > 0 and not anchors:
                grounding_type = "inference_review_required"

            recommendations.append(
                CoachingRecommendation(
                    rec_id=f"REC-{idx:02d}",
                    priority=gap.priority,
                    target_item_id=gap.item_id,
                    target_item_name=gap.item_name,
                    gap_status=gap.status,
                    observation=observation,
                    evidence_anchors=anchors[:3],
                    recommended_action=action,
                    suggested_script=suggested_script,
                    expected_impact=IMPACT_BY_ITEM.get(gap.item_id, "Improved visit quality and store conversion"),
                    grounding_type=grounding_type,  # type: ignore[arg-type]
                )
            )

        if not recommendations:
            immediate = "Strong visit execution across all applicable checklist items; send brief WhatsApp order summary to retailer."
        else:
            top = recommendations[0]
            immediate = f"[{top.priority.upper()}] Focus next call/visit on '{top.target_item_name}': {top.recommended_action}"

        return CoachingPlan(
            visit_strengths=strengths[:5],
            recommendations=recommendations,
            immediate_next_step=immediate,
        )
