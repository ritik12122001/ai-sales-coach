"""Anti-fabrication Evidence Grounding Verifier.

Ensures every extracted claim, checklist finding, and coaching recommendation maps back
to exact transcript segments and verbatim/fuzzy-verified quotes, or is explicitly labeled
'inferred_review_required'.
"""

from __future__ import annotations

import re
from rapidfuzz import fuzz

from ..schemas import (
    ChecklistItemResult,
    ConversationIntelligence,
    EvidenceAnchor,
    GroundedItem,
    TranscriptSegment,
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


class EvidenceGrounder:
    """Verifies that extracted quotes and segment references actually exist in the transcript."""

    def __init__(self, fuzzy_threshold: float = 0.72) -> None:
        self.fuzzy_threshold = fuzzy_threshold

    def verify_quote(
        self,
        quote: str,
        segments: list[TranscriptSegment],
        hint_segment_ids: list[str] | None = None,
    ) -> tuple[str, float, list[str], list[str], str]:
        """Returns (grounding_status, score, matched_segment_ids, matched_timestamps, canonical_quote)."""
        if not segments or not (quote or "").strip():
            return "inferred_review_required", 0.0, hint_segment_ids or [], [], quote or ""

        q_norm = _norm(quote)
        if not q_norm:
            return "inferred_review_required", 0.0, hint_segment_ids or [], [], quote

        # Search hinted segments first, then all segments
        seg_map = {s.segment_id: s for s in segments}
        ordered = [seg_map[sid] for sid in (hint_segment_ids or []) if sid in seg_map]
        ordered.extend([s for s in segments if s.segment_id not in set(hint_segment_ids or [])])

        best_seg: TranscriptSegment | None = None
        best_score = 0.0
        exact_hit = False

        for seg in ordered:
            s_norm = _norm(seg.text)
            if not s_norm:
                continue
            if q_norm in s_norm or s_norm in q_norm:
                best_seg = seg
                best_score = 1.0
                exact_hit = True
                break
            score = max(
                fuzz.partial_ratio(q_norm, s_norm) / 100.0,
                fuzz.token_set_ratio(q_norm, s_norm) / 100.0,
            )
            if score > best_score:
                best_score = score
                best_seg = seg

        if best_seg is None:
            return "inferred_review_required", 0.0, [], [], quote

        if exact_hit:
            return (
                "verified_verbatim",
                1.0,
                [best_seg.segment_id],
                [best_seg.timestamp_label],
                quote.strip(),
            )
        if best_score >= self.fuzzy_threshold:
            return (
                "verified_fuzzy",
                round(best_score, 3),
                [best_seg.segment_id],
                [best_seg.timestamp_label],
                best_seg.text,
            )
        return (
            "inferred_review_required",
            round(best_score, 3),
            hint_segment_ids or [],
            [],
            quote.strip(),
        )

    def ground_item(self, item: GroundedItem, segments: list[TranscriptSegment]) -> None:
        status, score, sids, ts_list, canonical_quote = self.verify_quote(
            item.evidence_quote,
            segments,
            hint_segment_ids=item.segment_ids,
        )
        item.grounding_status = status  # type: ignore[assignment]
        item.grounding_score = score
        if sids:
            item.segment_ids = sids
        if ts_list:
            item.timestamps = ts_list
        if canonical_quote and not item.evidence_quote:
            item.evidence_quote = canonical_quote

    def ground_intelligence(
        self,
        intel: ConversationIntelligence,
        segments: list[TranscriptSegment],
    ) -> ConversationIntelligence:
        collections = [
            intel.questions_asked,
            intel.responses_received,
            intel.product_and_brand_references,
            intel.competitor_mentions,
            intel.stock_information,
            intel.pricing_and_scheme_discussions,
            intel.retailer_objections,
            intel.commitments,
            intel.follow_up_requirements,
        ]
        verified = 0
        inferred = 0
        for coll in collections:
            for item in coll:
                self.ground_item(item, segments)
                if item.grounding_status in {"verified_verbatim", "verified_fuzzy"}:
                    verified += 1
                else:
                    inferred += 1
        intel.verified_evidence_count = verified
        intel.inferred_review_count = inferred
        return intel

    def make_anchor(self, seg: TranscriptSegment, quote: str | None = None) -> EvidenceAnchor:
        q = (quote or seg.text).strip()
        status, score, _, _, _ = self.verify_quote(q, [seg], [seg.segment_id])
        return EvidenceAnchor(
            segment_id=seg.segment_id,
            timestamp_range=seg.timestamp_label,
            speaker=seg.speaker,
            quote=q,
            grounding_status=status,  # type: ignore[arg-type]
            grounding_score=score,
        )

    def verify_checklist_anchors(
        self,
        items: list[ChecklistItemResult],
        segments: list[TranscriptSegment],
    ) -> list[ChecklistItemResult]:
        for item in items:
            verified_anchors: list[EvidenceAnchor] = []
            for anc in item.evidence:
                status, score, sids, ts_list, canonical = self.verify_quote(
                    anc.quote, segments, [anc.segment_id] if anc.segment_id else None
                )
                seg_lookup = {s.segment_id: s for s in segments}
                sid = sids[0] if sids else anc.segment_id
                seg = seg_lookup.get(sid)
                verified_anchors.append(
                    EvidenceAnchor(
                        segment_id=sid or "UNKNOWN",
                        timestamp_range=ts_list[0] if ts_list else anc.timestamp_range,
                        speaker=seg.speaker if seg else anc.speaker,
                        quote=canonical or anc.quote,
                        grounding_status=status,  # type: ignore[arg-type]
                        grounding_score=score,
                    )
                )
            item.evidence = verified_anchors
            if any(a.grounding_status == "inferred_review_required" for a in verified_anchors):
                item.requires_human_review = True
        return items
