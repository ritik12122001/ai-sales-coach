"""End-to-end 6-stage AI Sales Coach pipeline orchestrator."""

from __future__ import annotations

import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from .asr import (
    ASRProvider,
    FasterWhisperProvider,
    GeminiAudioASRProvider,
    GroqWhisperASRProvider,
    SarvamASRProvider,
)
from .audio import AcousticSpeakerAttributor, AudioPreprocessor, VoiceActivityDetector
from .config import ChecklistConfig, Settings, load_checklist_config
from .evaluation import compute_cost_breakdown
from .intelligence import (
    ChecklistEvaluator,
    CoachingGenerator,
    ConversationIntelligenceExtractor,
    DynamicContextEvaluator,
    EvidenceGrounder,
)
from .schemas import StageTiming, VisitAnalysisResult
from .supervisor import ClosedLoopTracker, VisitStore


class SalesCoachPipeline:
    """Orchestrates Audio -> VAD -> ASR -> Diarization -> Intelligence -> Checklist -> Coaching -> Closed-Loop."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        asr_provider: Optional[ASRProvider] = None,
        checklist_path: Optional[str | Path] = None,
    ) -> None:
        self.settings = settings or Settings()
        is_render = os.getenv("RENDER", "").strip().lower() in {"1", "true", "yes"}
        fast_preprocess = is_render or self.settings.asr_provider.strip().lower() == "groq"
        self.preprocessor = AudioPreprocessor(target_sr=16000, apply_filters=True, fast_mode=fast_preprocess)
        self.vad = VoiceActivityDetector(sample_rate=16000)
        self.diarizer = AcousticSpeakerAttributor(sample_rate=16000)
        self.grounder = EvidenceGrounder(fuzzy_threshold=self.settings.grounding_fuzzy_threshold)
        self.extractor = ConversationIntelligenceExtractor(
            provider=self.settings.intelligence_provider,
            gemini_api_key=self.settings.gemini_api_key,
            openai_api_key=self.settings.openai_api_key,
            openai_base_url=self.settings.openai_base_url,
            openai_model=self.settings.openai_model,
            grounder=self.grounder,
        )
        self.checklist_evaluator = ChecklistEvaluator(grounder=self.grounder)
        self.dynamic_evaluator = DynamicContextEvaluator(
            provider=self.settings.intelligence_provider,
            gemini_api_key=self.settings.gemini_api_key,
            openai_api_key=self.settings.openai_api_key,
            openai_base_url=self.settings.openai_base_url,
            openai_model=self.settings.openai_model,
            grounder=self.grounder,
        )
        self.coach = CoachingGenerator()
        self.store = VisitStore(self.settings.db_path)
        self.tracker = ClosedLoopTracker(self.store)
        self.default_checklist_path = checklist_path or self.settings.default_checklist_path
        self._asr = asr_provider or self._build_asr_provider(self.settings.asr_provider)

    def _build_asr_provider(self, provider_name: str) -> ASRProvider:
        name = provider_name.lower().strip()
        if name == "groq":
            return GroqWhisperASRProvider(
                api_key=self.settings.openai_api_key or self.settings.groq_api_key,
                base_url=self.settings.openai_base_url or "https://api.groq.com/openai/v1",
                min_logprob=self.settings.asr_min_logprob,
                max_no_speech_prob=self.settings.asr_max_no_speech_prob,
                unclear_snr_threshold_db=self.settings.unclear_snr_threshold_db,
            )
        if name == "gemini":
            return GeminiAudioASRProvider(api_key=self.settings.gemini_api_key)
        if name == "sarvam":
            return SarvamASRProvider(api_key=self.settings.sarvam_api_key)
        return FasterWhisperProvider(
            model_size=self.settings.whisper_model_size,
            compute_type=self.settings.whisper_compute_type,
            min_logprob=self.settings.asr_min_logprob,
            max_no_speech_prob=self.settings.asr_max_no_speech_prob,
            unclear_snr_threshold_db=self.settings.unclear_snr_threshold_db,
        )

    def preload(self) -> None:
        if isinstance(self._asr, FasterWhisperProvider):
            self._asr.preload()

    def analyze(
        self,
        audio_path: str | Path,
        rep_id: str = "REP-101",
        rep_name: str = "Rahul Verma",
        store_name: str = "City Care Pharmacy",
        language: Optional[str] = None,
        checklist_path: Optional[str | Path] = None,
        checklist_config: Optional[ChecklistConfig] = None,
        asr_provider_override: Optional[str] = None,
        persist: bool = True,
        seed_simulated_history: bool = True,
        visit_id: Optional[str] = None,
        progress_callback: Optional[Callable[[dict[str, Any]], None]] = None,
        checklist_mode: str = "checklist",
    ) -> VisitAnalysisResult:
        t_start = time.perf_counter()

        def _emit(stage: str, status: str, **details: Any) -> None:
            if progress_callback is not None:
                progress_callback({"type": "stage", "stage": stage, "status": status, **details})

        use_dynamic = checklist_mode == "ai_dynamic"
        use_ai_predecided = checklist_mode == "ai_predecided"
        cfg = None if use_dynamic else (checklist_config or load_checklist_config(checklist_path or self.default_checklist_path))
        asr_engine = self._build_asr_provider(asr_provider_override) if asr_provider_override else self._asr

        # Stage 1a: Audio Validation & Preprocessing
        _emit("1a", "running", label="Audio Validation, Transcoding & Acoustic Diagnostics")
        t0 = time.perf_counter()
        samples, diagnostics = self.preprocessor.preprocess(audio_path)
        t_prep = time.perf_counter() - t0
        _emit(
            "1a",
            "completed",
            duration_s=round(t_prep, 4),
            summary=f"{diagnostics.original_format.upper()} · {diagnostics.duration_seconds}s · SNR {diagnostics.estimated_snr_db} dB",
            data=diagnostics.model_dump(mode="json"),
        )

        # Stage 1b: Voice Activity Detection
        _emit("1b", "running", label="Voice Activity Detection (Silero VAD)")
        t0 = time.perf_counter()
        _, vad_stats = self.vad.detect(samples)
        diagnostics.speech_ratio = vad_stats["speech_ratio"]
        diagnostics.silence_ratio = vad_stats["silence_ratio"]
        diagnostics.vad_segment_count = int(vad_stats["vad_segment_count"])
        t_vad = time.perf_counter() - t0
        _emit(
            "1b",
            "completed",
            duration_s=round(t_vad, 4),
            summary=f"{diagnostics.vad_segment_count} speech spans · {diagnostics.speech_ratio * 100:.1f}% speech",
            data=vad_stats,
        )

        # Stage 1c: Automatic Speech Recognition
        _emit("1c", "running", label="Speech-to-Text Transcription & [unclear] Gating")
        t0 = time.perf_counter()
        transcript = asr_engine.transcribe(
            wav_path=diagnostics.preprocessed_wav_path,
            samples=samples,
            diagnostics=diagnostics,
            language=language,
        )
        t_asr = time.perf_counter() - t0
        asr_rtf = round(t_asr / max(diagnostics.duration_seconds, 1e-3), 4)
        _emit(
            "1c",
            "completed",
            duration_s=round(t_asr, 4),
            asr_rtf=asr_rtf,
            summary=f"{len(transcript.segments)} segments · lang={transcript.detected_language} · RTF {asr_rtf}",
        )

        # Stage 1d: Acoustic Speaker Attribution (unless Gemini already labeled turns)
        _emit("1d", "running", label="Acoustic Speaker Attribution")
        t0 = time.perf_counter()
        if asr_engine.provider_name != "gemini":
            transcript.segments = self.diarizer.attribute(samples, transcript.segments)
            transcript.full_text = "\n".join(
                f"[{s.segment_id} {s.timestamp_label}] {s.speaker} ({s.speaker_confidence}): {s.text}"
                for s in transcript.segments
            )
        t_diar = time.perf_counter() - t0
        _emit(
            "1d",
            "completed",
            duration_s=round(t_diar, 4),
            summary=f"{len(transcript.segments)} turns attributed ({transcript.unclear_segment_count} unclear)",
            data=transcript.model_dump(mode="json"),
        )

        # Stage 3: Conversation Intelligence Extraction + Grounding Verification
        # In ai_predecided mode, keep Stage 3 fast/local so Groq handles pre-decided question evaluation & coaching in 1 call.
        _emit("3", "running", label="Conversation Intelligence & Evidence Grounding")
        t0 = time.perf_counter()
        if use_ai_predecided:
            intelligence = self.grounder.ground_intelligence(
                self.extractor._extract_local_hybrid(transcript), transcript.segments
            )
        else:
            intelligence = self.extractor.extract(transcript)
        t_intel = time.perf_counter() - t0
        _emit(
            "3",
            "completed",
            duration_s=round(t_intel, 4),
            summary=f"{intelligence.verified_evidence_count} verified claims · Sentiment: {intelligence.retailer_sentiment}",
            data=intelligence.model_dump(mode="json"),
        )

        if use_dynamic or use_ai_predecided:
            # Stage 2 & 4 + Stage 5: AI Evaluation (dynamic or pre-decided questions) & Coaching
            _emit(
                "2_4",
                "running",
                label="AI Evaluation of Pre-Decided Questions" if use_ai_predecided else "AI Context Discovery & Question Evaluation",
            )
            t0 = time.perf_counter()
            if use_ai_predecided:
                checklist, dynamic_coaching = self.dynamic_evaluator.evaluate_predecided_with_ai(
                    transcript, intelligence, cfg  # type: ignore[arg-type]
                )
            else:
                checklist, dynamic_coaching = self.dynamic_evaluator.evaluate_and_coach(transcript, intelligence)
            t_chk = time.perf_counter() - t0
            _emit(
                "2_4",
                "completed",
                duration_s=round(t_chk, 4),
                summary=f"{checklist.questions_answered_count}/{checklist.applicable_items} answered · Score {checklist.visit_score_pct}%",
                data=checklist.model_dump(mode="json"),
            )

            _emit("5", "running", label="Evidence-Backed AI Coaching Plan")
            t0 = time.perf_counter()
            coaching = dynamic_coaching
            t_coach = time.perf_counter() - t0
            _emit(
                "5",
                "completed",
                duration_s=round(t_coach, 4),
                summary=f"{len(coaching.recommendations)} coaching recommendation(s)",
                data=coaching.model_dump(mode="json"),
            )
        else:
            # Stage 2 & 4: Checklist Evaluation + Gap & Performance Analysis
            _emit("2_4", "running", label="10-Activity Checklist Evaluation & Gap Analysis")
            t0 = time.perf_counter()
            checklist = self.checklist_evaluator.evaluate(transcript, intelligence, cfg)  # type: ignore[arg-type]
            t_chk = time.perf_counter() - t0
            _emit(
                "2_4",
                "completed",
                duration_s=round(t_chk, 4),
                summary=f"Score {checklist.visit_score_pct}% · {len(checklist.high_priority_gaps)} high-priority gap(s)",
                data=checklist.model_dump(mode="json"),
            )

            # Stage 5: Evidence-Backed AI Coaching Recommendations
            _emit("5", "running", label="Evidence-Backed AI Coaching Plan")
            t0 = time.perf_counter()
            coaching = self.coach.generate(transcript, intelligence, checklist, cfg)  # type: ignore[arg-type]
            t_coach = time.perf_counter() - t0
            _emit(
                "5",
                "completed",
                duration_s=round(t_coach, 4),
                summary=f"{len(coaching.recommendations)} coaching recommendation(s)",
                data=coaching.model_dump(mode="json"),
            )

        # Stage 6: Closed-Loop Follow-Up Tracking & Supervisor Alerts
        _emit("6", "running", label="Closed-Loop Follow-Up Tracking & Cost Model")
        vid = visit_id or f"VISIT-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
        t0 = time.perf_counter()
        supervisor = self.tracker.evaluate_closed_loop(
            current_visit_id=vid,
            rep_id=rep_id,
            rep_name=rep_name,
            store_name=store_name,
            current_checklist=checklist,
            seed_if_empty=seed_simulated_history,
        )
        t_sup = time.perf_counter() - t0
        _emit(
            "6",
            "completed",
            duration_s=round(t_sup, 4),
            summary=f"{len(supervisor.supervisor_alerts)} alert(s) · Adoption {supervisor.adoption_rate_pct if supervisor.adoption_rate_pct is not None else 'N/A'}%",
        )

        total_s = time.perf_counter() - t_start
        dur = max(diagnostics.duration_seconds, 1e-3)
        timing = StageTiming(
            audio_preprocess_s=round(t_prep, 4),
            vad_s=round(t_vad, 4),
            diarization_s=round(t_diar, 4),
            asr_s=round(t_asr, 4),
            intelligence_extraction_s=round(t_intel, 4),
            checklist_and_grounding_s=round(t_chk, 4),
            coaching_s=round(t_coach, 4),
            supervisor_tracking_s=round(t_sup, 4),
            total_end_to_end_s=round(total_s, 4),
            asr_rtf=round(t_asr / dur, 4),
            end_to_end_rtf=round(total_s / dur, 4),
        )

        cost = compute_cost_breakdown(
            asr_provider=asr_engine.provider_name,
            intelligence_provider=intelligence.extraction_provider,
            duration_seconds=diagnostics.duration_seconds,
            pricing_path=self.settings.pricing_config_path,
        )

        result = VisitAnalysisResult(
            visit_id=vid,
            analyzed_at=datetime.now(),
            rep_id=rep_id,
            rep_name=rep_name,
            store_name=store_name,
            transcript=transcript,
            intelligence=intelligence,
            checklist=checklist,
            coaching=coaching,
            supervisor=supervisor,
            telemetry=timing,
            cost=cost,
        )

        if persist:
            self.store.save_visit(result, is_simulated=False)

        return result
