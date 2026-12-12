"""Typed Pydantic schemas for all 6 stages of the AI Sales Coach pipeline."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, Field


GroundingStatus = Literal[
    "verified_verbatim",
    "verified_fuzzy",
    "inferred_review_required",
]

ChecklistStatus = Literal[
    "covered_and_answered",
    "discussed_but_incomplete",
    "missed_not_covered",
    "not_applicable_or_insufficient_evidence",
]

ConfidenceFlag = Literal["clear", "low_confidence", "overlapping_or_unclear"]


class EvidenceAnchor(BaseModel):
    segment_id: str
    timestamp_range: str
    speaker: str
    quote: str
    grounding_status: GroundingStatus = "verified_verbatim"
    grounding_score: float = 1.0


class AudioDiagnostics(BaseModel):
    original_filename: str
    original_format: str
    duration_seconds: float
    sample_rate_hz: int
    channels: int
    file_size_bytes: int
    estimated_snr_db: float
    peak_dbfs: float
    rms_dbfs: float
    clipping_ratio: float
    speech_ratio: float
    silence_ratio: float
    vad_segment_count: int
    quality_warnings: list[str] = Field(default_factory=list)
    preprocessed_wav_path: str


class WordTiming(BaseModel):
    word: str
    start: float
    end: float
    probability: float


class TranscriptSegment(BaseModel):
    segment_id: str
    start: float
    end: float
    timestamp_label: str
    speaker: Literal["Sales Rep", "Retailer", "Uncertain"] = "Uncertain"
    speaker_confidence: Literal["high", "medium", "low", "inferred"] = "inferred"
    text: str
    raw_text: str
    language: str
    avg_logprob: float
    no_speech_prob: float
    snr_db: float
    confidence_flag: ConfidenceFlag = "clear"
    unclear_tokens: list[str] = Field(default_factory=list)
    words: list[WordTiming] = Field(default_factory=list)


class TranscriptResult(BaseModel):
    provider: str
    model_name: str
    detected_language: str
    language_probability: float
    language_mode: Literal["auto", "explicit"]
    duration_seconds: float
    segments: list[TranscriptSegment]
    full_text: str
    unclear_segment_count: int = 0
    audio_diagnostics: AudioDiagnostics


class GroundedItem(BaseModel):
    segment_ids: list[str] = Field(default_factory=list)
    timestamps: list[str] = Field(default_factory=list)
    evidence_quote: str = ""
    grounding_status: GroundingStatus = "inferred_review_required"
    grounding_score: float = 0.0


class ExtractedQuestion(GroundedItem):
    question: str
    asked_by: Literal["Sales Rep", "Retailer", "Uncertain"] = "Sales Rep"
    answered: bool = False
    answer_summary: str = ""


class ExtractedResponse(GroundedItem):
    topic: str
    speaker: Literal["Sales Rep", "Retailer", "Uncertain"] = "Retailer"
    summary: str


class ProductReference(GroundedItem):
    name: str
    category: str = "general"
    role: Literal["own_brand", "competitor", "general_sku"] = "general_sku"
    context: str = ""


class CompetitorMention(GroundedItem):
    competitor_name: str
    activity_type: str = "general"
    detail: str
    sentiment: Literal["positive", "neutral", "threat", "negative"] = "neutral"


class StockSignal(GroundedItem):
    product: str
    status: Literal["adequate", "low_stock", "out_of_stock", "overstocked"]
    quantity_detail: str = ""


class PricingSchemeItem(GroundedItem):
    topic: str
    kind: Literal["pricing", "margin", "scheme", "discount"] = "pricing"
    detail: str


class RetailerObjection(GroundedItem):
    category: Literal["price", "margin", "demand", "credit", "expiry", "stock", "delivery", "other"]
    summary: str
    severity: Literal["high", "medium", "low"] = "medium"
    addressed_by_rep: bool = False
    resolution_summary: str = ""


class CommitmentItem(GroundedItem):
    owner: Literal["Sales Rep", "Retailer", "Joint"] = "Sales Rep"
    action: str
    timeline: str = "unspecified"


class FollowUpItem(GroundedItem):
    owner: Literal["Sales Rep", "Supervisor", "Distributor"] = "Sales Rep"
    action: str
    priority: Literal["high", "medium", "low"] = "medium"


class ConversationIntelligence(BaseModel):
    extraction_provider: str
    executive_summary: str
    retailer_sentiment: Literal["positive", "neutral", "cautious", "frustrated", "mixed"] = "neutral"
    questions_asked: list[ExtractedQuestion] = Field(default_factory=list)
    responses_received: list[ExtractedResponse] = Field(default_factory=list)
    product_and_brand_references: list[ProductReference] = Field(default_factory=list)
    competitor_mentions: list[CompetitorMention] = Field(default_factory=list)
    stock_information: list[StockSignal] = Field(default_factory=list)
    pricing_and_scheme_discussions: list[PricingSchemeItem] = Field(default_factory=list)
    retailer_objections: list[RetailerObjection] = Field(default_factory=list)
    commitments: list[CommitmentItem] = Field(default_factory=list)
    follow_up_requirements: list[FollowUpItem] = Field(default_factory=list)
    verified_evidence_count: int = 0
    inferred_review_count: int = 0


class ChecklistItemResult(BaseModel):
    item_id: str
    item_name: str
    priority: Literal["high", "medium", "low"]
    weight: float
    status: ChecklistStatus
    score_points: Optional[float] = None
    confidence: float
    finding_summary: str
    gap_reason: str = ""
    evidence: list[EvidenceAnchor] = Field(default_factory=list)
    requires_human_review: bool = False
    item_type: Literal["asked_in_conversation", "context_expected"] = "context_expected"
    suggested_question: str = ""


class ChecklistEvaluation(BaseModel):
    template_id: str
    template_name: str
    total_items: int
    applicable_items: int
    counts: dict[str, int]
    visit_score_pct: float
    high_priority_gaps: list[str] = Field(default_factory=list)
    items: list[ChecklistItemResult] = Field(default_factory=list)
    evaluation_mode: Literal["checklist", "ai_dynamic", "ai_predecided"] = "checklist"
    detected_context: str = ""
    context_summary: str = ""
    questions_asked_count: int = 0
    questions_answered_count: int = 0
    evaluation_provider: str = "rule_engine"


class CoachingRecommendation(BaseModel):
    rec_id: str
    priority: Literal["high", "medium", "low"]
    target_item_id: str
    target_item_name: str
    gap_status: ChecklistStatus
    observation: str
    evidence_anchors: list[EvidenceAnchor] = Field(default_factory=list)
    recommended_action: str
    suggested_script: str
    expected_impact: str
    grounding_type: Literal["direct_evidence", "inference_review_required"] = "direct_evidence"


class CoachingPlan(BaseModel):
    visit_strengths: list[str] = Field(default_factory=list)
    recommendations: list[CoachingRecommendation] = Field(default_factory=list)
    immediate_next_step: str


class FollowUpAdoptionResult(BaseModel):
    prior_visit_id: str
    prior_visit_date: str
    recommendation_id: str
    target_item_id: str
    prior_action: str
    adoption_status: Literal["implemented", "not_implemented", "unknown"]
    evidence_segment_id: str = ""
    evidence_quote: str = ""
    explanation: str


class SupervisorAlert(BaseModel):
    alert_id: str
    severity: Literal["critical", "warning", "info"]
    rep_id: str
    rule_triggered: str
    repeated_gap_item_id: str
    consecutive_misses: int
    message: str
    recommended_supervisor_action: str


class VisitTrendPoint(BaseModel):
    visit_id: str
    visit_date: str
    store_name: str
    visit_score_pct: float
    covered_count: int
    missed_count: int
    is_simulated: bool = False


class SupervisorIntelligence(BaseModel):
    rep_id: str
    rep_name: str
    store_name: str
    is_simulated_history: bool = True
    simulation_notice: str = (
        "SIMULATED FOLLOW-UP DATA: Historical baseline visits and closed-loop tracking "
        "below include simulated follow-up records clearly labeled per assessment guidelines."
    )
    visit_history_summary: list[VisitTrendPoint] = Field(default_factory=list)
    follow_up_checks: list[FollowUpAdoptionResult] = Field(default_factory=list)
    repeated_gaps: list[dict] = Field(default_factory=list)
    supervisor_alerts: list[SupervisorAlert] = Field(default_factory=list)
    adoption_rate_pct: Optional[float] = None


class StageTiming(BaseModel):
    audio_preprocess_s: float
    vad_s: float
    diarization_s: float
    asr_s: float
    intelligence_extraction_s: float
    checklist_and_grounding_s: float
    coaching_s: float
    supervisor_tracking_s: float
    total_end_to_end_s: float
    asr_rtf: float
    end_to_end_rtf: float


class CostBreakdown(BaseModel):
    provider_combo: str
    measured_api_cost_usd: float
    estimated_compute_cost_usd: float
    cost_per_audio_min_usd: float
    projected_1000_hr_usd: float
    projected_10000_hr_usd: float
    cost_notes: str


class VisitAnalysisResult(BaseModel):
    visit_id: str
    analyzed_at: datetime
    rep_id: str
    rep_name: str
    store_name: str
    transcript: TranscriptResult
    intelligence: ConversationIntelligence
    checklist: ChecklistEvaluation
    coaching: CoachingPlan
    supervisor: SupervisorIntelligence
    telemetry: StageTiming
    cost: CostBreakdown
