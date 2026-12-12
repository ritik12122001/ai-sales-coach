"""SQLite persistence for rep visit history, checklist findings, and coaching follow-ups."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from ..schemas import VisitAnalysisResult


class VisitStore:
    """Stores visit analyses and supports clearly-labeled simulated historical seeds."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS visits (
                    visit_id TEXT PRIMARY KEY,
                    rep_id TEXT NOT NULL,
                    rep_name TEXT NOT NULL,
                    store_name TEXT NOT NULL,
                    visit_date TEXT NOT NULL,
                    visit_score_pct REAL NOT NULL,
                    covered_count INTEGER NOT NULL,
                    missed_count INTEGER NOT NULL,
                    is_simulated INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS checklist_findings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    visit_id TEXT NOT NULL,
                    rep_id TEXT NOT NULL,
                    visit_date TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    item_name TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    status TEXT NOT NULL,
                    is_simulated INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (visit_id) REFERENCES visits(visit_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS coaching_actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    visit_id TEXT NOT NULL,
                    rep_id TEXT NOT NULL,
                    visit_date TEXT NOT NULL,
                    rec_id TEXT NOT NULL,
                    target_item_id TEXT NOT NULL,
                    recommended_action TEXT NOT NULL,
                    adoption_status TEXT NOT NULL DEFAULT 'open',
                    verified_in_visit_id TEXT,
                    evidence_quote TEXT,
                    is_simulated INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (visit_id) REFERENCES visits(visit_id) ON DELETE CASCADE
                );
                """
            )

    def save_visit(self, result: VisitAnalysisResult, is_simulated: bool = False) -> None:
        visit_date = result.analyzed_at.strftime("%Y-%m-%d %H:%M:%S")
        sim_flag = 1 if is_simulated else 0
        with self._connect() as conn:
            conn.execute("DELETE FROM checklist_findings WHERE visit_id = ?", (result.visit_id,))
            conn.execute("DELETE FROM coaching_actions WHERE visit_id = ?", (result.visit_id,))
            conn.execute(
                """
                INSERT OR REPLACE INTO visits (
                    visit_id, rep_id, rep_name, store_name, visit_date,
                    visit_score_pct, covered_count, missed_count, is_simulated, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.visit_id,
                    result.rep_id,
                    result.rep_name,
                    result.store_name,
                    visit_date,
                    result.checklist.visit_score_pct,
                    result.checklist.counts.get("covered_and_answered", 0),
                    result.checklist.counts.get("missed_not_covered", 0),
                    sim_flag,
                    result.model_dump_json(),
                ),
            )
            for item in result.checklist.items:
                conn.execute(
                    """
                    INSERT INTO checklist_findings (
                        visit_id, rep_id, visit_date, item_id, item_name, priority, status, is_simulated
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.visit_id,
                        result.rep_id,
                        visit_date,
                        item.item_id,
                        item.item_name,
                        item.priority,
                        item.status,
                        sim_flag,
                    ),
                )
            for rec in result.coaching.recommendations:
                conn.execute(
                    """
                    INSERT INTO coaching_actions (
                        visit_id, rep_id, visit_date, rec_id, target_item_id,
                        recommended_action, adoption_status, is_simulated
                    ) VALUES (?, ?, ?, ?, ?, ?, 'open', ?)
                    """,
                    (
                        result.visit_id,
                        result.rep_id,
                        visit_date,
                        rec.rec_id,
                        rec.target_item_id,
                        rec.recommended_action,
                        sim_flag,
                    ),
                )

    def get_rep_visits(self, rep_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM visits WHERE rep_id = ? ORDER BY visit_date ASC",
                (rep_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_all_visits(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT visit_id, rep_id, rep_name, store_name, visit_date, visit_score_pct, covered_count, missed_count, is_simulated FROM visits ORDER BY visit_date DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_visit_result(self, visit_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT result_json, is_simulated FROM visits WHERE visit_id = ?", (visit_id,)).fetchone()
        if not row:
            return None
        payload = json.loads(row["result_json"])
        payload["is_simulated_record"] = bool(row["is_simulated"])
        return payload

    def get_rep_findings(self, rep_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM checklist_findings WHERE rep_id = ? ORDER BY visit_date ASC",
                (rep_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_open_coaching_actions(self, rep_id: str, exclude_visit_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if exclude_visit_id:
                rows = conn.execute(
                    "SELECT * FROM coaching_actions WHERE rep_id = ? AND visit_id != ? ORDER BY visit_date DESC",
                    (rep_id, exclude_visit_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM coaching_actions WHERE rep_id = ? ORDER BY visit_date DESC",
                    (rep_id,),
                ).fetchall()
        return [dict(r) for r in rows]

    def update_coaching_adoption(
        self,
        action_id: int,
        adoption_status: str,
        verified_in_visit_id: str,
        evidence_quote: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE coaching_actions
                SET adoption_status = ?, verified_in_visit_id = ?, evidence_quote = ?
                WHERE id = ?
                """,
                (adoption_status, verified_in_visit_id, evidence_quote, action_id),
            )

    def ensure_simulated_baseline(self, rep_id: str = "REP-101", rep_name: str = "Rahul Verma") -> None:
        """Seeds clearly labeled [SIMULATED] historical visits if rep has no prior baseline."""
        existing = self.get_rep_visits(rep_id)
        if existing:
            return

        from datetime import datetime
        from ..schemas import (
            AudioDiagnostics,
            ChecklistEvaluation,
            ChecklistItemResult,
            CoachingPlan,
            CoachingRecommendation,
            ConversationIntelligence,
            CostBreakdown,
            StageTiming,
            SupervisorIntelligence,
            TranscriptResult,
        )

        def _make_sim_visit(
            visit_id: str,
            dt_str: str,
            store_name: str,
            score_pct: float,
            statuses: dict[str, tuple[str, str]],
            recs: list[CoachingRecommendation],
        ) -> VisitAnalysisResult:
            diag = AudioDiagnostics(
                original_filename=f"{visit_id}_simulated.wav",
                original_format="wav",
                duration_seconds=180.0,
                sample_rate_hz=16000,
                channels=1,
                file_size_bytes=5760000,
                estimated_snr_db=18.5,
                peak_dbfs=-3.0,
                rms_dbfs=-18.0,
                clipping_ratio=0.0,
                speech_ratio=0.72,
                silence_ratio=0.28,
                vad_segment_count=14,
                quality_warnings=["[SIMULATED] Baseline record for Stage 6 closed-loop demonstration."],
                preprocessed_wav_path="(simulated)",
            )
            transcript = TranscriptResult(
                provider="simulated_seed",
                model_name="simulated",
                detected_language="en",
                language_probability=1.0,
                language_mode="explicit",
                duration_seconds=180.0,
                segments=[],
                full_text="[SIMULATED HISTORICAL RECORD]",
                audio_diagnostics=diag,
            )
            intel = ConversationIntelligence(
                extraction_provider="simulated_seed",
                executive_summary=f"[SIMULATED] Historical baseline visit at {store_name}.",
                retailer_sentiment="neutral",
            )
            items = []
            covered = 0
            incomplete = 0
            missed = 0
            hp_gaps = []
            pts_map = {"covered_and_answered": 1.0, "discussed_but_incomplete": 0.5, "missed_not_covered": 0.0}
            for iid, (iname, prio, wt) in {
                "business_performance": ("Business Performance Check", "high", 1.2),
                "current_demand": ("Current Demand Assessment", "high", 1.2),
                "stock_availability": ("Stock Availability Audit", "high", 1.3),
                "competitor_activity": ("Competitor Activity Intelligence", "high", 1.3),
                "pricing_concerns": ("Pricing & Margin Concerns", "medium", 1.0),
                "product_requirements": ("New Product / SKU Requirements", "medium", 1.0),
                "promotional_schemes": ("Promotional Schemes & Trade Offers", "medium", 1.0),
                "product_movement": ("Product Movement & Expiry Check", "medium", 1.0),
                "objections": ("Objection Handling & Resolution", "high", 1.2),
                "order_replenishment": ("Order & Replenishment Close", "high", 1.3),
            }.items():
                st, summary = statuses[iid]
                if st == "covered_and_answered":
                    covered += 1
                elif st == "discussed_but_incomplete":
                    incomplete += 1
                    if prio == "high":
                        hp_gaps.append(iname)
                else:
                    missed += 1
                    if prio == "high":
                        hp_gaps.append(iname)
                items.append(
                    ChecklistItemResult(
                        item_id=iid,
                        item_name=iname,
                        priority=prio,  # type: ignore[arg-type]
                        weight=wt,
                        status=st,  # type: ignore[arg-type]
                        score_points=pts_map.get(st),
                        confidence=0.95,
                        finding_summary=f"[SIMULATED] {summary}",
                        gap_reason="" if st == "covered_and_answered" else f"[SIMULATED] Gap on {iname}",
                    )
                )
            checklist = ChecklistEvaluation(
                template_id="pharma_field_visit_v1",
                template_name="Pharmaceutical Pharmacy Field Visit",
                total_items=10,
                applicable_items=10,
                counts={
                    "covered_and_answered": covered,
                    "discussed_but_incomplete": incomplete,
                    "missed_not_covered": missed,
                    "not_applicable_or_insufficient_evidence": 0,
                },
                visit_score_pct=score_pct,
                high_priority_gaps=hp_gaps,
                items=items,
            )
            coaching = CoachingPlan(
                visit_strengths=["[SIMULATED] Good rapport opening"],
                recommendations=recs,
                immediate_next_step="[SIMULATED] Address missed high-priority checklist questions.",
            )
            sup = SupervisorIntelligence(rep_id=rep_id, rep_name=rep_name, store_name=store_name, is_simulated_history=True)
            timing = StageTiming(
                audio_preprocess_s=0.1,
                vad_s=0.05,
                diarization_s=0.05,
                asr_s=1.0,
                intelligence_extraction_s=0.05,
                checklist_and_grounding_s=0.02,
                coaching_s=0.01,
                supervisor_tracking_s=0.01,
                total_end_to_end_s=1.29,
                asr_rtf=0.006,
                end_to_end_rtf=0.007,
            )
            cost = CostBreakdown(
                provider_combo="simulated_seed",
                measured_api_cost_usd=0.0,
                estimated_compute_cost_usd=0.0,
                cost_per_audio_min_usd=0.0,
                projected_1000_hr_usd=0.0,
                projected_10000_hr_usd=0.0,
                cost_notes="[SIMULATED] Seed record",
            )
            return VisitAnalysisResult(
                visit_id=visit_id,
                analyzed_at=datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S"),
                rep_id=rep_id,
                rep_name=rep_name,
                store_name=store_name,
                transcript=transcript,
                intelligence=intel,
                checklist=checklist,
                coaching=coaching,
                supervisor=sup,
                telemetry=timing,
                cost=cost,
            )

        v1 = _make_sim_visit(
            visit_id=f"SIM-{rep_id}-001",
            dt_str="2026-12-02 10:30:00",
            store_name="MedPlus Care Pharmacy",
            score_pct=50.4,
            statuses={
                "business_performance": ("covered_and_answered", "Checked monthly sales."),
                "current_demand": ("covered_and_answered", "Confirmed respiratory demand."),
                "stock_availability": ("discussed_but_incomplete", "Checked general stock without SKU counts."),
                "competitor_activity": ("missed_not_covered", "Did not probe competitor brands."),
                "pricing_concerns": ("covered_and_answered", "Confirmed margin comfort."),
                "product_requirements": ("missed_not_covered", "Did not ask for new SKU requirements."),
                "promotional_schemes": ("missed_not_covered", "Did not pitch 10+1 scheme."),
                "product_movement": ("covered_and_answered", "Checked fast-moving syrup."),
                "objections": ("discussed_but_incomplete", "Delivery delay raised without clear resolution."),
                "order_replenishment": ("missed_not_covered", "No order ask made."),
            },
            recs=[
                CoachingRecommendation(
                    rec_id="REC-01",
                    priority="high",
                    target_item_id="competitor_activity",
                    target_item_name="Competitor Activity Intelligence",
                    gap_status="missed_not_covered",
                    observation="[SIMULATED] Competitor activity was not discussed.",
                    recommended_action="Ask which competing brands are gaining prescriptions and what trade schemes they offer.",
                    suggested_script="Which competing brands are moving fastest in respiratory right now?",
                    expected_impact="Competitive share defense",
                ),
                CoachingRecommendation(
                    rec_id="REC-02",
                    priority="high",
                    target_item_id="order_replenishment",
                    target_item_name="Order & Replenishment Close",
                    gap_status="missed_not_covered",
                    observation="[SIMULATED] Left store without closing an order.",
                    recommended_action="Propose a specific replenishment indent before exiting.",
                    suggested_script="Shall we book 20 strips with your distributor for tomorrow morning?",
                    expected_impact="Direct order conversion",
                ),
            ],
        )

        v2 = _make_sim_visit(
            visit_id=f"SIM-{rep_id}-002",
            dt_str="2026-12-06 11:15:00",
            store_name="Apollo Wellness Chemist",
            score_pct=62.5,
            statuses={
                "business_performance": ("covered_and_answered", "Checked store footfall."),
                "current_demand": ("covered_and_answered", "Discussed pediatric & fever demand."),
                "stock_availability": ("covered_and_answered", "Audited Azithro 500 & inhaler shelves."),
                "competitor_activity": ("missed_not_covered", "Again skipped competitor probing."),
                "pricing_concerns": ("missed_not_covered", "Did not check PTR/margin satisfaction."),
                "product_requirements": ("covered_and_answered", "Captured sugar-free syrup requirement."),
                "promotional_schemes": ("missed_not_covered", "Skipped trade scheme pitch."),
                "product_movement": ("discussed_but_incomplete", "Checked velocity, skipped expiry check."),
                "objections": ("covered_and_answered", "Addressed credit days concern."),
                "order_replenishment": ("covered_and_answered", "Closed 30-strip replenishment indent."),
            },
            recs=[
                CoachingRecommendation(
                    rec_id="REC-01",
                    priority="high",
                    target_item_id="competitor_activity",
                    target_item_name="Competitor Activity Intelligence",
                    gap_status="missed_not_covered",
                    observation="[SIMULATED] Second consecutive miss on competitor activity.",
                    recommended_action="Mandatory next-visit check on competing brands and margin offers.",
                    suggested_script="Which competing brands are running schemes in your pharmacy this week?",
                    expected_impact="Prevent silent share loss",
                ),
                CoachingRecommendation(
                    rec_id="REC-02",
                    priority="medium",
                    target_item_id="promotional_schemes",
                    target_item_name="Promotional Schemes & Trade Offers",
                    gap_status="missed_not_covered",
                    observation="[SIMULATED] Missed trade scheme presentation again.",
                    recommended_action="Present active 10+1 bonus strip scheme during order close.",
                    suggested_script="Our 10+1 scheme gives you an extra 9% effective margin today.",
                    expected_impact="Higher order size",
                ),
            ],
        )

        self.save_visit(v1, is_simulated=True)
        self.save_visit(v2, is_simulated=True)
