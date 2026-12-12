"""AI-driven dynamic context discovery, question evaluation, and coaching."""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from ..config import ChecklistConfig
from ..schemas import (
    ChecklistEvaluation,
    ChecklistItemResult,
    ChecklistStatus,
    CoachingPlan,
    CoachingRecommendation,
    ConversationIntelligence,
    EvidenceAnchor,
    TranscriptResult,
    TranscriptSegment,
)
from .checklist_engine import ChecklistEvaluator
from .coach import CoachingGenerator
from .grounding import EvidenceGrounder
from .llm_client import call_openai_json, parse_json_payload

logger = logging.getLogger(__name__)

WEIGHT_BY_PRIORITY = {"high": 1.3, "medium": 1.0, "low": 0.8}
SCORE_BY_STATUS = {
    "covered_and_answered": 1.0,
    "discussed_but_incomplete": 0.5,
    "missed_not_covered": 0.0,
    "not_applicable_or_insufficient_evidence": None,
}


class DynamicContextEvaluator:
    """Infers conversation context from audio transcript and evaluates questions dynamically."""

    def __init__(
        self,
        provider: str = "auto",
        gemini_api_key: str = "",
        openai_api_key: str = "",
        openai_base_url: str = "",
        openai_model: str = "",
        grounder: Optional[EvidenceGrounder] = None,
    ) -> None:
        self.provider = provider
        self.gemini_api_key = gemini_api_key
        self.openai_api_key = openai_api_key
        self.openai_base_url = openai_base_url
        self.openai_model = openai_model
        self.grounder = grounder or EvidenceGrounder()

    def _resolve_provider(self) -> str:
        if self.provider != "auto":
            return self.provider
        if self.gemini_api_key:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        return "local_hybrid"

    def evaluate_predecided_with_ai(
        self,
        transcript: TranscriptResult,
        intelligence: ConversationIntelligence,
        checklist_cfg: ChecklistConfig,
    ) -> tuple[ChecklistEvaluation, CoachingPlan]:
        """Evaluate audio transcript against pre-decided questions using LLM + EvidenceGrounder."""
        segs = transcript.segments
        intelligible_segs = [
            s for s in segs if s.text.strip() and s.text != "[unclear speech / overlapping audio]"
        ]
        unclear_ratio = transcript.unclear_segment_count / max(len(segs), 1)
        insufficient_audio = (
            len(intelligible_segs) < 2 or transcript.duration_seconds < 8.0 or unclear_ratio > 0.65
        )
        if insufficient_audio:
            chk = ChecklistEvaluator(grounder=self.grounder).evaluate(transcript, intelligence, checklist_cfg)
            chk.evaluation_mode = "ai_predecided"
            chk.evaluation_provider = "signal_guard"
            coach = CoachingGenerator().generate(transcript, intelligence, chk, checklist_cfg)
            return chk, coach

        chosen = self._resolve_provider()
        prompt = self._build_predecided_prompt(transcript, intelligence, checklist_cfg)
        if chosen == "gemini" and self.gemini_api_key:
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=self.gemini_api_key)
                resp = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
                )
                raw = parse_json_payload(resp.text)
                return self._build_predecided_from_llm(raw, "gemini-2.5-flash", checklist_cfg, segs)
            except Exception as exc:
                logger.warning("Gemini pre-decided evaluation failed, falling back to local engine: %s", exc)
        elif chosen == "openai" and self.openai_api_key:
            try:
                raw, provider_label = call_openai_json(
                    prompt=prompt,
                    api_key=self.openai_api_key,
                    base_url=self.openai_base_url,
                    model=self.openai_model,
                    timeout=45.0,
                )
                return self._build_predecided_from_llm(raw, provider_label, checklist_cfg, segs)
            except Exception as exc:
                logger.warning("OpenAI/Groq pre-decided evaluation failed, falling back to local engine: %s", exc)

        chk = ChecklistEvaluator(grounder=self.grounder).evaluate(transcript, intelligence, checklist_cfg)
        chk.evaluation_mode = "ai_predecided"
        chk.evaluation_provider = "local_rule_fallback"
        coach = CoachingGenerator().generate(transcript, intelligence, chk, checklist_cfg)
        return chk, coach

    def _build_predecided_prompt(
        self,
        transcript: TranscriptResult,
        intelligence: ConversationIntelligence,
        checklist_cfg: ChecklistConfig,
    ) -> str:
        lines = [
            f"[{s.segment_id} | {s.timestamp_label} | {s.speaker} | conf={s.confidence_flag}] {s.text}"
            for s in transcript.segments
        ]
        transcript_block = "\n".join(lines)
        q_block = "\n".join(
            f"- id={it.id} | priority={it.priority} | question={it.name} | criteria={it.completion_criteria}"
            for it in checklist_cfg.items
        )
        return (
            "You are an AI Conversation Analyst & Coach.\n"
            f"Analyze the transcript below against ALL {len(checklist_cfg.items)} pre-decided questions.\n"
            "RULES:\n"
            "- Evaluate every `item_id` from the list strictly based on what is actually present in the transcript.\n"
            '- Classify `status` strictly as `"covered_and_answered"`, `"discussed_but_incomplete"`, or `"missed_not_covered"`.\n'
            "- ANTI-HALLUCINATION: For `evidence`, cite ONLY exact verbatim substring quotes from the transcript and their `segment_id` (e.g. `SEG-001`). Use `[]` when missed.\n"
            "- Generate concise, personalized coaching recommendations referencing actual products, names, or topics from the audio.\n\n"
            "Return STRICT JSON:\n"
            "{\n"
            '  "evaluations": [\n'
            "    {\n"
            '      "item_id": "exact id from list",\n'
            '      "status": "covered_and_answered" | "discussed_but_incomplete" | "missed_not_covered",\n'
            '      "finding_summary": "1 concise grounded sentence",\n'
            '      "gap_reason": "empty string if covered_and_answered, else brief gap",\n'
            '      "evidence": [{"segment_id": "SEG-001", "quote": "exact substring from transcript"}]\n'
            "    }\n"
            "  ],\n"
            '  "coaching": {\n'
            '    "visit_strengths": ["string"],\n'
            '    "immediate_next_step": "string",\n'
            '    "recommendations": [\n'
            "      {\n"
            '        "item_id": "missed/incomplete item_id",\n'
            '        "observation": "string",\n'
            '        "recommended_action": "string",\n'
            '        "suggested_script": "quoted next question referencing actual context",\n'
            '        "expected_impact": "string",\n'
            '        "evidence": [{"segment_id": "SEG-001", "quote": "exact substring"}]\n'
            "      }\n"
            "    ]\n"
            "  }\n"
            "}\n\n"
            f"PRE-DECIDED QUESTIONS:\n{q_block}\n\n"
            f"EXTRACTED SUMMARY: {intelligence.executive_summary}\n\n"
            f"TRANSCRIPT:\n{transcript_block}"
        )

    def _build_predecided_from_llm(
        self,
        raw: dict[str, Any],
        provider_label: str,
        checklist_cfg: ChecklistConfig,
        segs: list[TranscriptSegment],
    ) -> tuple[ChecklistEvaluation, CoachingPlan]:
        seg_lookup = {s.segment_id: s for s in segs}
        eval_by_id: dict[str, dict[str, Any]] = {}
        for ev in raw.get("evaluations") or []:
            if isinstance(ev, dict) and ev.get("item_id"):
                eval_by_id[str(ev["item_id"]).strip()] = ev

        items: list[ChecklistItemResult] = []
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
            ev = eval_by_id.get(item_cfg.id, {})
            st_raw = str(ev.get("status") or "missed_not_covered").lower().strip()
            status: ChecklistStatus = (
                st_raw  # type: ignore[assignment]
                if st_raw in SCORE_BY_STATUS
                else "missed_not_covered"
            )
            anchors = self._anchors_from_raw(ev.get("evidence"), seg_lookup, segs)
            score_pts = checklist_cfg.scoring.get(status, SCORE_BY_STATUS[status])
            item = ChecklistItemResult(
                item_id=item_cfg.id,
                item_name=item_cfg.name,
                priority=item_cfg.priority,  # type: ignore[arg-type]
                weight=item_cfg.weight,
                status=status,
                score_points=score_pts,
                confidence=0.9 if anchors or status == "missed_not_covered" else 0.74,
                finding_summary=str(ev.get("finding_summary") or "").strip() or f"{item_cfg.name}: {status}.",
                gap_reason=str(ev.get("gap_reason") or "").strip()
                or ("" if status == "covered_and_answered" else f"Not fully covered: {item_cfg.description}"),
                evidence=anchors,
                requires_human_review=any(a.grounding_status == "inferred_review_required" for a in anchors),
                item_type="context_expected",
                suggested_question=item_cfg.suggested_question,
            )
            items.append(item)
            counts[status] += 1
            if score_pts is not None:
                weighted_earned += item_cfg.weight * score_pts
                weighted_total += item_cfg.weight
            if item_cfg.priority == "high" and status in {"missed_not_covered", "discussed_but_incomplete"}:
                high_priority_gaps.append(item_cfg.name)

        items = self.grounder.verify_checklist_anchors(items, segs)
        visit_score = round((weighted_earned / weighted_total) * 100.0, 1) if weighted_total > 0 else 0.0

        chk = ChecklistEvaluation(
            template_id=checklist_cfg.template_id,
            template_name=checklist_cfg.template_name,
            total_items=len(items),
            applicable_items=len(items) - counts["not_applicable_or_insufficient_evidence"],
            counts=counts,
            visit_score_pct=visit_score,
            high_priority_gaps=high_priority_gaps,
            items=items,
            evaluation_mode="ai_predecided",
            detected_context=checklist_cfg.template_name,
            context_summary="",
            questions_asked_count=len(items),
            questions_answered_count=counts["covered_and_answered"],
            evaluation_provider=provider_label,
        )

        raw_coach = raw.get("coaching") if isinstance(raw.get("coaching"), dict) else {}
        # Map item_id -> item_name so _build_coaching_from_llm matches cleanly
        by_id = {it.item_id: it for it in items}
        remapped_recs = []
        for rc in raw_coach.get("recommendations") or []:
            if isinstance(rc, dict):
                rc_copy = dict(rc)
                iid = str(rc_copy.get("item_id") or "").strip()
                if iid in by_id:
                    rc_copy["target_question"] = by_id[iid].item_name
                remapped_recs.append(rc_copy)
        coach_payload = dict(raw_coach)
        coach_payload["recommendations"] = remapped_recs
        coach = self._build_coaching_from_llm(coach_payload, items, seg_lookup, segs)
        return chk, coach

    def evaluate_and_coach(
        self,
        transcript: TranscriptResult,
        intelligence: ConversationIntelligence,
    ) -> tuple[ChecklistEvaluation, CoachingPlan]:
        segs = transcript.segments
        intelligible_segs = [
            s for s in segs if s.text.strip() and s.text != "[unclear speech / overlapping audio]"
        ]
        unclear_ratio = transcript.unclear_segment_count / max(len(segs), 1)
        insufficient_audio = (
            len(intelligible_segs) < 2 or transcript.duration_seconds < 8.0 or unclear_ratio > 0.65
        )
        if insufficient_audio:
            return self._insufficient_audio_result(transcript)

        chosen = self._resolve_provider()
        if chosen == "gemini" and self.gemini_api_key:
            try:
                raw = self._call_gemini(transcript, intelligence)
                return self._build_from_llm(raw, "gemini-2.5-flash", segs)
            except Exception as exc:
                logger.warning("Gemini dynamic evaluation failed, falling back to local heuristic: %s", exc)
        elif chosen == "openai" and self.openai_api_key:
            try:
                raw, provider_label = call_openai_json(
                    prompt=self._build_prompt(transcript, intelligence),
                    api_key=self.openai_api_key,
                    base_url=self.openai_base_url,
                    model=self.openai_model,
                    timeout=45.0,
                )
                return self._build_from_llm(raw, provider_label, segs)
            except Exception as exc:
                logger.warning("OpenAI/Groq dynamic evaluation failed, falling back to local heuristic: %s", exc)

        return self._evaluate_local_fallback(transcript, intelligence)

    def _build_prompt(
        self,
        transcript: TranscriptResult,
        intelligence: ConversationIntelligence,
    ) -> str:
        lines = [
            f"[{s.segment_id} | {s.timestamp_label} | {s.speaker} | conf={s.confidence_flag}] {s.text}"
            for s in transcript.segments
        ]
        transcript_block = "\n".join(lines)
        extracted_summary = intelligence.executive_summary
        return (
            "You are an AI Conversation Analyst & Coach.\n"
            "There is NO fixed checklist. First decide the conversation's real domain & context from the transcript, "
            "then determine which questions/topics matter for this specific conversation and how many got answered vs missed.\n\n"
            "RULES:\n"
            "1. Infer `detected_context` (concise domain/scenario title) and `context_summary` (1-2 sentences).\n"
            "2. Build `evaluated_questions` (typically 4 to 10 items, tailored strictly to this conversation — do NOT force irrelevant topics):\n"
            '   - Include every substantive question/topic actually asked or discussed (`source: "asked_in_conversation"`).\n'
            '   - Include key follow-up questions that SHOULD have been asked given the detected context (`source: "context_expected"`).\n'
            "   - Classify each strictly into one of:\n"
            '     * `"covered_and_answered"` (asked/raised AND clearly answered in the conversation)\n'
            '     * `"discussed_but_incomplete"` (raised, but answer was vague, partial, or unresolved)\n'
            '     * `"missed_not_covered"` (not addressed or went unanswered)\n'
            "3. ANTI-HALLUCINATION: For `evidence`, cite ONLY exact verbatim substring quotes from the transcript and their `segment_id` (e.g. `SEG-001`). Use `[]` when missed.\n"
            "4. Provide actionable `coaching` (`visit_strengths`, `immediate_next_step`, and `recommendations` for missed/incomplete items) tailored to the actual products, people, or topics in this audio.\n\n"
            "Return STRICT JSON matching this exact structure:\n"
            "{\n"
            '  "detected_context": "string",\n'
            '  "context_summary": "string",\n'
            '  "evaluated_questions": [\n'
            "    {\n"
            '      "question": "string",\n'
            '      "source": "asked_in_conversation" | "context_expected",\n'
            '      "priority": "high" | "medium" | "low",\n'
            '      "status": "covered_and_answered" | "discussed_but_incomplete" | "missed_not_covered",\n'
            '      "finding_summary": "1 sentence grounded observation",\n'
            '      "gap_reason": "empty string if covered_and_answered, else brief reason",\n'
            '      "suggested_question": "concrete question to ask next",\n'
            '      "evidence": [{"segment_id": "SEG-001", "quote": "exact verbatim quote"}]\n'
            "    }\n"
            "  ],\n"
            '  "coaching": {\n'
            '    "visit_strengths": ["string"],\n'
            '    "immediate_next_step": "string",\n'
            '    "recommendations": [\n'
            "      {\n"
            '        "target_question": "matching question string from evaluated_questions",\n'
            '        "priority": "high" | "medium" | "low",\n'
            '        "observation": "string",\n'
            '        "recommended_action": "string",\n'
            '        "suggested_script": "quoted next question to ask",\n'
            '        "expected_impact": "string",\n'
            '        "evidence": [{"segment_id": "SEG-001", "quote": "exact verbatim quote"}]\n'
            "      }\n"
            "    ]\n"
            "  }\n"
            "}\n\n"
            f"EXTRACTED SUMMARY: {extracted_summary}\n\n"
            f"TRANSCRIPT:\n{transcript_block}"
        )

    def _call_gemini(
        self,
        transcript: TranscriptResult,
        intelligence: ConversationIntelligence,
    ) -> dict[str, Any]:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.gemini_api_key)
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=self._build_prompt(transcript, intelligence),
            config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
        )
        return parse_json_payload(resp.text)

    def _anchors_from_raw(
        self,
        raw_evidence: Any,
        seg_lookup: dict[str, TranscriptSegment],
        all_segs: list[TranscriptSegment],
    ) -> list[EvidenceAnchor]:
        anchors: list[EvidenceAnchor] = []
        if not isinstance(raw_evidence, list):
            return anchors
        for ev in raw_evidence[:3]:
            if isinstance(ev, dict):
                sid = str(ev.get("segment_id") or "").strip()
                quote = str(ev.get("quote") or "").strip()
            elif isinstance(ev, str):
                sid, quote = "", ev.strip()
            else:
                continue

            if sid in seg_lookup and quote:
                s = seg_lookup[sid]
                anchors.append(
                    EvidenceAnchor(
                        segment_id=s.segment_id,
                        timestamp_range=s.timestamp_label,
                        speaker=s.speaker,
                        quote=quote,
                    )
                )
            elif quote:
                matched_ids, status, score = self.grounder.match_quote_to_segments(quote, all_segs)
                if matched_ids and matched_ids[0] in seg_lookup:
                    s = seg_lookup[matched_ids[0]]
                    anchors.append(
                        EvidenceAnchor(
                            segment_id=s.segment_id,
                            timestamp_range=s.timestamp_label,
                            speaker=s.speaker,
                            quote=quote,
                            grounding_status=status,
                            grounding_score=score,
                        )
                    )
            elif sid in seg_lookup:
                anchors.append(self.grounder.make_anchor(seg_lookup[sid]))
        return anchors

    def _build_from_llm(
        self,
        raw: dict[str, Any],
        provider_label: str,
        segs: list[TranscriptSegment],
    ) -> tuple[ChecklistEvaluation, CoachingPlan]:
        seg_lookup = {s.segment_id: s for s in segs}
        detected_context = str(raw.get("detected_context") or "General Conversation").strip()
        context_summary = str(raw.get("context_summary") or "").strip()

        raw_questions = raw.get("evaluated_questions") or []
        if not isinstance(raw_questions, list) or not raw_questions:
            raise ValueError("LLM returned empty evaluated_questions")

        items: list[ChecklistItemResult] = []
        counts = {
            "covered_and_answered": 0,
            "discussed_but_incomplete": 0,
            "missed_not_covered": 0,
            "not_applicable_or_insufficient_evidence": 0,
        }
        weighted_earned = 0.0
        weighted_total = 0.0
        high_priority_gaps: list[str] = []
        asked_count = 0
        answered_count = 0

        for idx, q in enumerate(raw_questions, start=1):
            if not isinstance(q, dict):
                continue
            q_text = str(q.get("question") or "").strip()
            if not q_text:
                continue

            prio_raw = str(q.get("priority") or "medium").lower().strip()
            priority = prio_raw if prio_raw in WEIGHT_BY_PRIORITY else "medium"
            weight = WEIGHT_BY_PRIORITY[priority]

            st_raw = str(q.get("status") or "missed_not_covered").lower().strip()
            status: ChecklistStatus = (
                st_raw  # type: ignore[assignment]
                if st_raw in SCORE_BY_STATUS
                else "missed_not_covered"
            )
            src_raw = str(q.get("source") or "context_expected").lower().strip()
            item_type = "asked_in_conversation" if "asked" in src_raw else "context_expected"

            anchors = self._anchors_from_raw(q.get("evidence"), seg_lookup, segs)
            score_pts = SCORE_BY_STATUS[status]
            slug = re.sub(r"[^a-z0-9]+", "_", q_text.lower()).strip("_")[:36] or f"q_{idx}"
            item_id = f"ctx_{idx:02d}_{slug}"

            item = ChecklistItemResult(
                item_id=item_id,
                item_name=q_text,
                priority=priority,  # type: ignore[arg-type]
                weight=weight,
                status=status,
                score_points=score_pts,
                confidence=0.9 if anchors or status == "missed_not_covered" else 0.72,
                finding_summary=str(q.get("finding_summary") or "").strip() or q_text,
                gap_reason=str(q.get("gap_reason") or "").strip(),
                evidence=anchors,
                requires_human_review=any(a.grounding_status == "inferred_review_required" for a in anchors),
                item_type=item_type,  # type: ignore[arg-type]
                suggested_question=str(q.get("suggested_question") or "").strip(),
            )
            items.append(item)
            counts[status] += 1
            if item_type == "asked_in_conversation":
                asked_count += 1
            if status == "covered_and_answered":
                answered_count += 1
            if score_pts is not None:
                weighted_earned += weight * score_pts
                weighted_total += weight
            if priority == "high" and status in {"missed_not_covered", "discussed_but_incomplete"}:
                high_priority_gaps.append(q_text)

        if not items:
            raise ValueError("No valid evaluated questions parsed from LLM output")

        items = self.grounder.verify_checklist_anchors(items, segs)
        visit_score = round((weighted_earned / weighted_total) * 100.0, 1) if weighted_total > 0 else 0.0

        checklist_eval = ChecklistEvaluation(
            template_id="ai_dynamic_context",
            template_name=detected_context,
            total_items=len(items),
            applicable_items=len(items) - counts["not_applicable_or_insufficient_evidence"],
            counts=counts,
            visit_score_pct=visit_score,
            high_priority_gaps=high_priority_gaps,
            items=items,
            evaluation_mode="ai_dynamic",
            detected_context=detected_context,
            context_summary=context_summary,
            questions_asked_count=asked_count,
            questions_answered_count=answered_count,
            evaluation_provider=provider_label,
        )

        raw_coach = raw.get("coaching") if isinstance(raw.get("coaching"), dict) else {}
        coaching_plan = self._build_coaching_from_llm(raw_coach, items, seg_lookup, segs)
        return checklist_eval, coaching_plan

    def _build_coaching_from_llm(
        self,
        raw_coach: dict[str, Any],
        items: list[ChecklistItemResult],
        seg_lookup: dict[str, TranscriptSegment],
        segs: list[TranscriptSegment],
    ) -> CoachingPlan:
        strengths = [str(s).strip() for s in (raw_coach.get("visit_strengths") or []) if str(s).strip()]
        if not strengths:
            strengths = [
                f"{it.item_name}: {it.finding_summary}"
                for it in items
                if it.status == "covered_and_answered"
            ][:4]

        item_by_name = {it.item_name.lower(): it for it in items}
        gap_items = [it for it in items if it.status in {"missed_not_covered", "discussed_but_incomplete"}]
        recs: list[CoachingRecommendation] = []
        covered_targets: set[str] = set()

        for idx, rc in enumerate(raw_coach.get("recommendations") or [], start=1):
            if not isinstance(rc, dict):
                continue
            target_q = str(rc.get("target_question") or "").strip()
            matched_item = item_by_name.get(target_q.lower())
            if matched_item is None and gap_items:
                for gi in gap_items:
                    if gi.item_id not in covered_targets and (
                        gi.item_name.lower() in target_q.lower() or target_q.lower() in gi.item_name.lower()
                    ):
                        matched_item = gi
                        break
            if matched_item is not None:
                covered_targets.add(matched_item.item_id)

            prio_raw = str(rc.get("priority") or (matched_item.priority if matched_item else "medium")).lower()
            priority = prio_raw if prio_raw in WEIGHT_BY_PRIORITY else "medium"
            anchors = self._anchors_from_raw(rc.get("evidence"), seg_lookup, segs)
            if not anchors and matched_item:
                anchors = list(matched_item.evidence)

            recs.append(
                CoachingRecommendation(
                    rec_id=f"REC-{idx:02d}",
                    priority=priority,  # type: ignore[arg-type]
                    target_item_id=matched_item.item_id if matched_item else f"ctx_rec_{idx:02d}",
                    target_item_name=target_q or (matched_item.item_name if matched_item else "Follow-Up Question"),
                    gap_status=matched_item.status if matched_item else "missed_not_covered",
                    observation=str(rc.get("observation") or (matched_item.finding_summary if matched_item else "")),
                    evidence_anchors=anchors[:3],
                    recommended_action=str(rc.get("recommended_action") or "Follow up on this topic in the conversation."),
                    suggested_script=str(
                        rc.get("suggested_script")
                        or (matched_item.suggested_question if matched_item else "")
                        or f"Could you clarify {target_q}?"
                    ),
                    expected_impact=str(rc.get("expected_impact") or "More complete discovery and clearer next steps"),
                    grounding_type="direct_evidence" if anchors else "direct_evidence",
                )
            )

        # Ensure any high/medium gaps not explicitly returned by LLM still get concrete recommendations
        for gi in gap_items:
            if gi.item_id in covered_targets:
                continue
            recs.append(
                CoachingRecommendation(
                    rec_id=f"REC-{len(recs) + 1:02d}",
                    priority=gi.priority,
                    target_item_id=gi.item_id,
                    target_item_name=gi.item_name,
                    gap_status=gi.status,
                    observation=gi.finding_summary,
                    evidence_anchors=list(gi.evidence)[:3],
                    recommended_action=gi.gap_reason or f"Address '{gi.item_name}' directly.",
                    suggested_script=gi.suggested_question or f'"{gi.item_name}"',
                    expected_impact="Closes identified conversation gap",
                    grounding_type="direct_evidence",
                )
            )

        immediate = str(raw_coach.get("immediate_next_step") or "").strip()
        if not immediate:
            if recs:
                immediate = f"[{recs[0].priority.upper()}] {recs[0].recommended_action}"
            else:
                immediate = "Strong conversation execution across all context questions."

        return CoachingPlan(
            visit_strengths=strengths[:5],
            recommendations=recs,
            immediate_next_step=immediate,
        )

    def _insufficient_audio_result(self, transcript: TranscriptResult) -> tuple[ChecklistEvaluation, CoachingPlan]:
        item = ChecklistItemResult(
            item_id="ctx_01_audio_quality",
            item_name="Sufficient intelligible speech for context evaluation",
            priority="high",
            weight=1.0,
            status="not_applicable_or_insufficient_evidence",
            score_points=None,
            confidence=0.4,
            finding_summary="Audio clip is too short or heavily degraded/overlapping to evaluate questions reliably.",
            gap_reason="Record clearer audio with less overlap before scoring.",
            evidence=[],
            requires_human_review=True,
            item_type="context_expected",
            suggested_question="Please re-record in a quieter environment so key questions can be evaluated.",
        )
        chk = ChecklistEvaluation(
            template_id="ai_dynamic_context",
            template_name="Insufficient Audio Quality",
            total_items=1,
            applicable_items=0,
            counts={
                "covered_and_answered": 0,
                "discussed_but_incomplete": 0,
                "missed_not_covered": 0,
                "not_applicable_or_insufficient_evidence": 1,
            },
            visit_score_pct=0.0,
            high_priority_gaps=[],
            items=[item],
            evaluation_mode="ai_dynamic",
            detected_context="Insufficient Intelligible Audio",
            context_summary="Too few clear speech segments were detected to determine conversation context reliably.",
            questions_asked_count=0,
            questions_answered_count=0,
            evaluation_provider="signal_guard",
        )
        coach = CoachingPlan(
            visit_strengths=[],
            recommendations=[],
            immediate_next_step="Re-record or upload a clearer conversation recording (at least 8 seconds with intelligible speech).",
        )
        return chk, coach

    def _evaluate_local_fallback(
        self,
        transcript: TranscriptResult,
        intelligence: ConversationIntelligence,
    ) -> tuple[ChecklistEvaluation, CoachingPlan]:
        segs = transcript.segments
        seg_lookup = {s.segment_id: s for s in segs}
        has_retail_cues = bool(
            intelligence.stock_information
            or intelligence.pricing_and_scheme_discussions
            or intelligence.competitor_mentions
        )
        context_name = "Retail / Pharmacy Visit Conversation" if has_retail_cues else "Business / Discovery Conversation"

        items: list[ChecklistItemResult] = []
        counts = {
            "covered_and_answered": 0,
            "discussed_but_incomplete": 0,
            "missed_not_covered": 0,
            "not_applicable_or_insufficient_evidence": 0,
        }

        for idx, q in enumerate(intelligence.questions_asked, start=1):
            st: ChecklistStatus = "covered_and_answered" if q.answered else "discussed_but_incomplete"
            anchors = [
                self.grounder.make_anchor(seg_lookup[sid])
                for sid in q.segment_ids
                if sid in seg_lookup
            ]
            items.append(
                ChecklistItemResult(
                    item_id=f"ctx_q_{idx:02d}",
                    item_name=q.question,
                    priority="high" if idx <= 2 else "medium",
                    weight=1.3 if idx <= 2 else 1.0,
                    status=st,
                    score_points=SCORE_BY_STATUS[st],
                    confidence=0.82,
                    finding_summary=q.answer_summary or "Raised during conversation.",
                    gap_reason="" if q.answered else "Question did not receive a clear answer.",
                    evidence=anchors[:3],
                    item_type="asked_in_conversation",
                    suggested_question=q.question,
                )
            )
            counts[st] += 1

        if not items:
            items.append(
                ChecklistItemResult(
                    item_id="ctx_01_discovery",
                    item_name="Open discovery questions asked",
                    priority="high",
                    weight=1.3,
                    status="missed_not_covered",
                    score_points=0.0,
                    confidence=0.8,
                    finding_summary="No direct discovery questions were detected in the transcript.",
                    gap_reason="Ask open-ended questions to uncover needs and requirements.",
                    evidence=[],
                    item_type="context_expected",
                    suggested_question="What are your top priorities or challenges right now?",
                )
            )
            counts["missed_not_covered"] += 1

        if not intelligence.commitments:
            items.append(
                ChecklistItemResult(
                    item_id=f"ctx_{len(items) + 1:02d}_next_steps",
                    item_name="Clear next step or order commitment confirmed",
                    priority="high",
                    weight=1.3,
                    status="missed_not_covered",
                    score_points=0.0,
                    confidence=0.82,
                    finding_summary="No concrete commitment or next action timeline was confirmed.",
                    gap_reason="Confirm a specific follow-up date or next action before ending the conversation.",
                    evidence=[],
                    item_type="context_expected",
                    suggested_question="What specific next step and timeline would work best for you?",
                )
            )
            counts["missed_not_covered"] += 1

        weighted_earned = sum(it.weight * (it.score_points or 0.0) for it in items if it.score_points is not None)
        weighted_total = sum(it.weight for it in items if it.score_points is not None)
        score = round((weighted_earned / weighted_total) * 100.0, 1) if weighted_total > 0 else 0.0
        high_gaps = [it.item_name for it in items if it.priority == "high" and it.status != "covered_and_answered"]

        chk = ChecklistEvaluation(
            template_id="ai_dynamic_context",
            template_name=context_name,
            total_items=len(items),
            applicable_items=len(items),
            counts=counts,
            visit_score_pct=score,
            high_priority_gaps=high_gaps,
            items=items,
            evaluation_mode="ai_dynamic",
            detected_context=context_name,
            context_summary=intelligence.executive_summary,
            questions_asked_count=len(intelligence.questions_asked),
            questions_answered_count=counts["covered_and_answered"],
            evaluation_provider="local_hybrid_fallback",
        )

        recs = [
            CoachingRecommendation(
                rec_id=f"REC-{i + 1:02d}",
                priority=gi.priority,
                target_item_id=gi.item_id,
                target_item_name=gi.item_name,
                gap_status=gi.status,
                observation=gi.finding_summary,
                evidence_anchors=gi.evidence,
                recommended_action=gi.gap_reason or f"Follow up on '{gi.item_name}'.",
                suggested_script=gi.suggested_question or gi.item_name,
                expected_impact="Improves clarity and conversation outcomes",
            )
            for i, gi in enumerate(items)
            if gi.status in {"missed_not_covered", "discussed_but_incomplete"}
        ]
        coach = CoachingPlan(
            visit_strengths=[f"{it.item_name}: {it.finding_summary}" for it in items if it.status == "covered_and_answered"][:4],
            recommendations=recs,
            immediate_next_step=recs[0].recommended_action if recs else "Strong conversation execution across observed questions.",
        )
        return chk, coach
