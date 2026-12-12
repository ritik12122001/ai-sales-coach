"""Tests for anti-hallucination evidence grounding and 10-point checklist scoring."""

from __future__ import annotations

from sales_coach.config import load_checklist_config
from sales_coach.intelligence import (
    ChecklistEvaluator,
    CoachingGenerator,
    ConversationIntelligenceExtractor,
    DynamicContextEvaluator,
    EvidenceGrounder,
)
from sales_coach.schemas import (
    AudioDiagnostics,
    CompetitorMention,
    TranscriptResult,
    TranscriptSegment,
)


def _sample_transcript() -> TranscriptResult:
    diag = AudioDiagnostics(
        original_filename="test.wav",
        original_format="wav",
        duration_seconds=45.0,
        sample_rate_hz=16000,
        channels=1,
        file_size_bytes=50000,
        estimated_snr_db=22.0,
        peak_dbfs=-3.0,
        rms_dbfs=-18.0,
        clipping_ratio=0.0,
        speech_ratio=0.8,
        silence_ratio=0.2,
        vad_segment_count=6,
        preprocessed_wav_path="test.wav",
    )
    segs = [
        TranscriptSegment(
            segment_id="SEG-001",
            start=0.0,
            end=5.0,
            timestamp_label="00:00.0-00:05.0",
            speaker="Sales Rep",
            speaker_confidence="high",
            text="Good morning sir, how has monthly business performance been?",
            raw_text="Good morning sir, how has monthly business performance been?",
            language="en",
            avg_logprob=-0.2,
            no_speech_prob=0.01,
            snr_db=22.0,
        ),
        TranscriptSegment(
            segment_id="SEG-002",
            start=5.5,
            end=11.0,
            timestamp_label="00:05.5-00:11.0",
            speaker="Retailer",
            speaker_confidence="high",
            text="Business is good, respiratory demand is high and Azithro 500 is running low with only 4 strips left.",
            raw_text="Business is good, respiratory demand is high and Azithro 500 is running low with only 4 strips left.",
            language="en",
            avg_logprob=-0.2,
            no_speech_prob=0.01,
            snr_db=22.0,
        ),
        TranscriptSegment(
            segment_id="SEG-003",
            start=11.5,
            end=17.0,
            timestamp_label="00:11.5-00:17.0",
            speaker="Sales Rep",
            speaker_confidence="high",
            text="Shall we book 25 strips of Azithro 500 for tomorrow morning delivery?",
            raw_text="Shall we book 25 strips of Azithro 500 for tomorrow morning delivery?",
            language="en",
            avg_logprob=-0.2,
            no_speech_prob=0.01,
            snr_db=22.0,
        ),
        TranscriptSegment(
            segment_id="SEG-004",
            start=17.5,
            end=21.0,
            timestamp_label="00:17.5-00:21.0",
            speaker="Retailer",
            speaker_confidence="high",
            text="Yes, please book 25 strips for tomorrow morning.",
            raw_text="Yes, please book 25 strips for tomorrow morning.",
            language="en",
            avg_logprob=-0.2,
            no_speech_prob=0.01,
            snr_db=22.0,
        ),
    ]
    return TranscriptResult(
        provider="faster_whisper",
        model_name="base-int8",
        detected_language="en",
        language_probability=0.99,
        language_mode="auto",
        duration_seconds=45.0,
        segments=segs,
        full_text="\n".join(s.text for s in segs),
        audio_diagnostics=diag,
    )


def test_grounder_flags_fabricated_claims() -> None:
    tr = _sample_transcript()
    grounder = EvidenceGrounder()
    fabricated = CompetitorMention(
        competitor_name="FakePharma",
        detail="Giving 50% off",
        evidence_quote="FakePharma is giving fifty percent discount on everything",
    )
    grounder.ground_item(fabricated, tr.segments)
    assert fabricated.grounding_status == "inferred_review_required"

    real_claim = CompetitorMention(
        competitor_name="Azithro",
        detail="Low stock",
        evidence_quote="Azithro 500 is running low with only 4 strips left",
    )
    grounder.ground_item(real_claim, tr.segments)
    assert real_claim.grounding_status == "verified_verbatim"
    assert real_claim.segment_ids == ["SEG-002"]


def test_checklist_and_coaching_grounding() -> None:
    tr = _sample_transcript()
    cfg = load_checklist_config()
    intel = ConversationIntelligenceExtractor(provider="local_hybrid").extract(tr)
    chk = ChecklistEvaluator().evaluate(tr, intel, cfg)
    coaching = CoachingGenerator().generate(tr, intel, chk, cfg)

    status_map = {it.item_id: it.status for it in chk.items}
    assert status_map["business_performance"] == "covered_and_answered"
    assert status_map["stock_availability"] == "covered_and_answered"
    assert status_map["order_replenishment"] == "covered_and_answered"
    assert status_map["competitor_activity"] == "missed_not_covered"
    assert 0.0 < chk.visit_score_pct < 100.0
    assert any(r.target_item_id == "competitor_activity" for r in coaching.recommendations)


def test_dynamic_context_evaluator_and_grounding() -> None:
    tr = _sample_transcript()
    intel = ConversationIntelligenceExtractor(provider="local_hybrid").extract(tr)
    dyn = DynamicContextEvaluator(provider="local_hybrid")
    chk, coaching = dyn.evaluate_and_coach(tr, intel)

    assert chk.evaluation_mode == "ai_dynamic"
    assert chk.detected_context
    assert chk.total_items >= 2
    assert chk.counts["covered_and_answered"] >= 1
    assert 0.0 <= chk.visit_score_pct <= 100.0

    # Also verify LLM JSON coercion + EvidenceGrounder anchor validation
    llm_payload = {
        "detected_context": "Pharmacy Replenishment Call",
        "context_summary": "Checking respiratory demand and booking Azithro 500 replenishment.",
        "evaluated_questions": [
            {
                "question": "How has monthly business performance been?",
                "source": "asked_in_conversation",
                "priority": "high",
                "status": "covered_and_answered",
                "finding_summary": "Retailer confirmed good business and high respiratory demand.",
                "gap_reason": "",
                "suggested_question": "Which categories are growing fastest?",
                "evidence": [{"segment_id": "SEG-002", "quote": "Business is good, respiratory demand is high"}],
            },
            {
                "question": "Which competing brands are gaining traction?",
                "source": "context_expected",
                "priority": "high",
                "status": "missed_not_covered",
                "finding_summary": "No competitor brands were discussed.",
                "gap_reason": "Missed checking competitor activity.",
                "suggested_question": "Which competing brands are moving well?",
                "evidence": [],
            },
        ],
        "coaching": {
            "visit_strengths": ["Confirmed Azithro 500 replenishment order"],
            "immediate_next_step": "Ask about competing brands next visit.",
            "recommendations": [
                {
                    "target_question": "Which competing brands are gaining traction?",
                    "priority": "high",
                    "observation": "Competitor brands were not checked.",
                    "recommended_action": "Ask about competitor margins.",
                    "suggested_script": '"Which competing brands are performing best in your store?"',
                    "expected_impact": "Better competitive defense",
                    "evidence": [],
                }
            ],
        },
    }
    chk_llm, coach_llm = dyn._build_from_llm(llm_payload, "groq:test", tr.segments)
    assert chk_llm.detected_context == "Pharmacy Replenishment Call"
    assert chk_llm.counts["covered_and_answered"] == 1
    assert chk_llm.counts["missed_not_covered"] == 1
    assert chk_llm.visit_score_pct == 50.0
    assert chk_llm.items[0].evidence[0].grounding_status == "verified_verbatim"
    assert coach_llm.recommendations[0].suggested_script.startswith('"Which competing')

    # Also verify pre-decided question evaluation with LLM response mapping
    cfg = load_checklist_config()
    pre_payload = {
        "evaluations": [
            {
                "item_id": "business_performance",
                "status": "covered_and_answered",
                "finding_summary": "Monthly business performance confirmed.",
                "gap_reason": "",
                "evidence": [{"segment_id": "SEG-001", "quote": "how has monthly business performance been?"}],
            },
            {
                "item_id": "stock_availability",
                "status": "covered_and_answered",
                "finding_summary": "4 strips of Azithro 500 remaining.",
                "gap_reason": "",
                "evidence": [{"segment_id": "SEG-002", "quote": "Azithro 500 is running low with only 4 strips left."}],
            },
        ],
        "coaching": {
            "visit_strengths": ["Checked business performance and Azithro 500 stock"],
            "immediate_next_step": "Ask about competitor brands next.",
            "recommendations": [
                {
                    "item_id": "competitor_activity",
                    "observation": "Competitors were not discussed.",
                    "recommended_action": "Ask about rival brand traction.",
                    "suggested_script": '"Which competing brands are moving well here?"',
                    "expected_impact": "Competitive insight",
                }
            ],
        },
    }
    chk_pre, coach_pre = dyn._build_predecided_from_llm(pre_payload, "groq:test", cfg, tr.segments)
    assert chk_pre.evaluation_mode == "ai_predecided"
    assert chk_pre.total_items == 10
    assert chk_pre.counts["covered_and_answered"] == 2
    assert chk_pre.counts["missed_not_covered"] == 8
    assert coach_pre.immediate_next_step == "Ask about competitor brands next."
