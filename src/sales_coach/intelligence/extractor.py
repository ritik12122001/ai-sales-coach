"""Stage 3: Conversation Intelligence Extractor (LLM + Local Hybrid Semantic-Rule fallback)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from ..schemas import (
    CommitmentItem,
    CompetitorMention,
    ConversationIntelligence,
    ExtractedQuestion,
    ExtractedResponse,
    FollowUpItem,
    PricingSchemeItem,
    ProductReference,
    RetailerObjection,
    StockSignal,
    TranscriptResult,
    TranscriptSegment,
)
from .grounding import EvidenceGrounder
from .llm_client import call_openai_json, parse_json_payload

logger = logging.getLogger(__name__)


CANONICAL_ENTITY_ALIASES = {
    "sipla": "Cipla",
    "cipla": "Cipla",
    "azithro": "Azithro",
    "azithro 500": "Azithro 500",
    "zythro": "Azithro",
    "zythro 500": "Azithro 500",
    "zipro 500": "Azithro 500",
    "sazithro": "Azithro",
    "azithrodrops": "Azithro Drops",
    "asthalin": "Asthalin",
    "asthaline": "Asthalin",
    "us thaline": "Asthalin",
    "budecort": "Budecort",
    "butecot": "Budecort",
    "budcode": "Budecort",
    "budcode respules": "Budecort Respules",
    "montair": "Montair LC",
    "montair lc": "Montair LC",
    "monterelcy": "Montair LC",
    "monterey lc": "Montair LC",
    "cofsils": "Cofsils",
    "copsil": "Cofsils",
    "cough cells": "Cofsils",
    "son pharma": "Sun Pharma",
    "sun pharma": "Sun Pharma",
    "mankind": "Mankind",
    "mankine": "Mankind",
    "alkem": "Alkem",
    "alchem": "Alkem",
    "lupin": "Lupin",
    "dr reddy": "Dr. Reddy",
    "glaxo": "GSK",
    "gsk": "GSK",
    "abbott": "Abbott",
    "zydus": "Zydus",
    "torrent": "Torrent",
    "foracort": "Foracort",
    "pan-d": "Pan-D",
    "dolo": "Dolo",
    "augmentin": "Augmentin",
    "omez": "Omez",
    "calpol": "Calpol",
    "allegra": "Allegra",
}

COMPETITOR_KEYS = {
    "sun pharma",
    "son pharma",
    "mankind",
    "mankine",
    "alkem",
    "alchem",
    "lupin",
    "dr. reddy",
    "dr reddy",
    "gsk",
    "glaxo",
    "abbott",
    "zydus",
    "torrent",
    "macleods",
    "aristo",
    "glenmark",
    "pfizer",
    "sanofi",
    "intas",
}

OWN_BRAND_KEYS = {
    "cipla",
    "sipla",
    "azithro",
    "azithro 500",
    "zythro",
    "zythro 500",
    "zipro 500",
    "sazithro",
    "asthalin",
    "asthaline",
    "budecort",
    "butecot",
    "budcode",
    "budecort respules",
    "montair lc",
    "monterey lc",
    "monterelcy",
    "cofsils",
    "copsil",
    "cough cells",
    "foracort",
}

SKU_REGEX = re.compile(
    r"\b([A-Z][a-zA-Z0-9\-]{2,}(?:\s+(?:Plus|Forte|DSR|LC|Kid|Junior|Max|SR|XL|500|650|250|100|Syrup|Tablet|Tablets|Inhaler|Capsules|Drops|Gel|Cream|Respules|Pharma)){0,2})\b"
)

STOPWORD_TOKENS = {
    "hello", "good", "morning", "afternoon", "evening", "namaste", "sir", "madam", "doctor", "doctors",
    "medical", "store", "pharmacy", "chemist", "thanks", "thank", "actually", "currently", "right",
    "stock", "price", "pricing", "margin", "margins", "scheme", "schemes", "business", "demand",
    "order", "yes", "okay", "sure", "please", "also", "what", "how", "which", "when", "where", "why",
    "are", "do", "we", "you", "they", "our", "their", "your", "here", "there", "today", "tomorrow",
    "india", "uncertain", "retailer", "sales", "rep", "distributor", "stockist", "rahul", "amit", "sneha",
    "that", "this", "these", "those", "checking", "though", "understood", "honestly", "nobody",
    "overall", "great", "movement", "noted", "got", "earlier", "shall", "respiratory", "fever",
    "cough", "antibiotic", "pediatric", "patient", "patients", "the", "and", "for", "with", "from",
    "earlier", "because", "if", "in", "on", "is", "it", "my", "no", "not", "all", "any", "well",
    "sir", "pharma", "respules", "syrup", "tablets", "inhaler", "whale",
}

QUESTION_RE = re.compile(
    r"(\?|\b(?:how is|how has|how are|which|what about|do you|are you|have you|any |shall we|can we|is any|kya|kitna|kaisi|kaun)\b)",
    re.I,
)

STOCK_OUT_RE = re.compile(r"\b(out of stock|stockout|no stock|zero stock|finished|ran out|stock is over|is over|khatam)\b", re.I)
STOCK_LOW_RE = re.compile(
    r"\b(low stock|running low|shortage|only \d+|just \d+|down to \d+|few left|below \d+ days|less than \d+|kam hai|thoda bacha)\b",
    re.I,
)
STOCK_OVER_RE = re.compile(r"\b(overstock|overstocked|excess stock|piled up|dead stock|near expiry)\b", re.I)
STOCK_OK_RE = re.compile(r"\b(adequate|enough stock|sufficient|full stock|good stock|well stocked|available)\b", re.I)
NEGATED_EXPIRY_RE = re.compile(r"\b(no|zero|without|not any)\s+(?:near\s+)?expiry\b", re.I)
NO_OBJECTION_RE = re.compile(r"\b(no objections?|no concern|no issue|no problem)\b", re.I)
QTY_RE = re.compile(r"\b(\d+\s*(?:strips|boxes|bottles|packs|cartons|cases|units|days|tablets))\b", re.I)

SCHEME_RE = re.compile(
    r"\b(schemes?|offers?|bonus|free strips?|10\s*\+\s*1|10 plus 1|5\s*\+\s*1|slab|cash discount|credit note|display incentive)\b",
    re.I,
)
PRICING_RE = re.compile(r"\b(price|pricing|mrp|ptr|pts|margins?|rate|expensive|costly|cheaper|\d+\s*%)\b", re.I)

OBJECTION_RULES = [
    ("expiry", re.compile(r"\b(expiry|expired|near expiry|return policy|dead stock|unsold|unsolved stock)\b", re.I), "high"),
    ("credit", re.compile(r"\b(credit|payment|days credit|outstanding|due|bill pending)\b", re.I), "high"),
    ("margin", re.compile(r"\b(margins?|percentage|low profit|less margin|competitor gives more)\b", re.I), "high"),
    ("price", re.compile(r"\b(expensive|costly|high price|mrp is high|mehenga|rate high)\b", re.I), "medium"),
    ("delivery", re.compile(r"\b(delay|delayed|late delivery|distributor|stockist doesn't|supply issue)\b", re.I), "medium"),
    ("demand", re.compile(r"\b(no demand|not moving|slow moving|doctors are not prescribing|no prescription)\b", re.I), "medium"),
    ("stock", re.compile(r"\b(no shelf space|too much stock|already stocked)\b", re.I), "low"),
]
OBJECTION_TRIGGER_RE = re.compile(
    r"\b(objection|problem|issue|concern|worried|worrying|not settled|unsettled|nobody has settled|"
    r"delayed|delay|slow|less|cannot|can't|dikkat|holding back)\b",
    re.I,
)

RESOLUTION_RE = re.compile(
    r"\b(replace|credit note|return|adjust|extra|approve|tomorrow|morning|priority|scheme|10\s*\+\s*1|"
    r"bonus|we cover|will talk to stockist|priority morning dispatch)\b",
    re.I,
)
COMMITMENT_RE = re.compile(
    r"\b(i will|i'll|we will|we'll|i send|please send|please book|book \d+|place an order|confirm|indent|bhej|likh lo|priority morning dispatch)\b",
    re.I,
)


def _canonicalize_brand(raw: str) -> str:
    low = raw.lower().strip()
    if low in CANONICAL_ENTITY_ALIASES:
        return CANONICAL_ENTITY_ALIASES[low]
    for alias, canon in CANONICAL_ENTITY_ALIASES.items():
        if len(alias) >= 5 and alias in low:
            return canon
    return raw.strip()


class ConversationIntelligenceExtractor:
    """Extracts structured sales intelligence using LLM (if configured) or Hybrid Local NLP."""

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

    def extract(self, transcript: TranscriptResult) -> ConversationIntelligence:
        chosen = self._resolve_provider()
        if chosen == "gemini" and self.gemini_api_key:
            try:
                intel = self._extract_gemini(transcript)
                return self.grounder.ground_intelligence(intel, transcript.segments)
            except Exception as exc:
                logger.warning("Gemini intelligence extraction failed, falling back to local_hybrid: %s", exc)
        elif chosen == "openai" and self.openai_api_key:
            try:
                intel = self._extract_openai(transcript)
                return self.grounder.ground_intelligence(intel, transcript.segments)
            except Exception as exc:
                logger.warning("OpenAI/Groq intelligence extraction failed, falling back to local_hybrid: %s", exc)

        intel = self._extract_local_hybrid(transcript)
        return self.grounder.ground_intelligence(intel, transcript.segments)

    def _build_llm_prompt(self, transcript: TranscriptResult) -> str:
        lines = [
            f"[{s.segment_id} | {s.timestamp_label} | {s.speaker} | conf={s.confidence_flag}] {s.text}"
            for s in transcript.segments
        ]
        transcript_block = "\n".join(lines)
        return (
            "You are a precision Conversation Intelligence engine.\n"
            "Analyze the timestamped transcript below (which can come from any sales, retail, service, or business conversation) and return STRICT JSON.\n"
            "CRITICAL ANTI-HALLUCINATION RULES:\n"
            "- Only extract facts explicitly present in the transcript.\n"
            "- Every extracted list item MUST include `segment_ids` (e.g. [\"SEG-001\"]), `timestamps` (e.g. [\"00:00.0-00:05.0\"]), and `evidence_quote` (EXACT verbatim substring from the transcript).\n"
            "- Do NOT invent missing words from `[unclear]` spans.\n\n"
            "Return JSON with EXACT schema & allowed enum values:\n"
            "{\n"
            '  "executive_summary": "concise 1-2 sentence summary",\n'
            '  "retailer_sentiment": "positive" | "neutral" | "cautious" | "frustrated" | "mixed",\n'
            '  "questions_asked": [{"question": str, "asked_by": "Sales Rep"|"Retailer"|"Uncertain", "answered": bool, "answer_summary": str, "segment_ids": [str], "timestamps": [str], "evidence_quote": str}],\n'
            '  "responses_received": [{"topic": str, "speaker": "Sales Rep"|"Retailer"|"Uncertain", "summary": str, "segment_ids": [str], "timestamps": [str], "evidence_quote": str}],\n'
            '  "product_and_brand_references": [{"name": str, "category": str, "role": "own_brand"|"competitor"|"general_sku", "context": str, "segment_ids": [str], "timestamps": [str], "evidence_quote": str}],\n'
            '  "competitor_mentions": [{"competitor_name": str, "activity_type": str, "detail": str, "sentiment": "positive"|"neutral"|"threat"|"negative", "segment_ids": [str], "timestamps": [str], "evidence_quote": str}],\n'
            '  "stock_information": [{"product": str, "status": "adequate"|"low_stock"|"out_of_stock"|"overstocked", "quantity_detail": str, "segment_ids": [str], "timestamps": [str], "evidence_quote": str}],\n'
            '  "pricing_and_scheme_discussions": [{"topic": str, "kind": "pricing"|"margin"|"scheme"|"discount", "detail": str, "segment_ids": [str], "timestamps": [str], "evidence_quote": str}],\n'
            '  "retailer_objections": [{"category": "price"|"margin"|"demand"|"credit"|"expiry"|"stock"|"delivery"|"other", "summary": str, "severity": "high"|"medium"|"low", "addressed_by_rep": bool, "resolution_summary": str, "segment_ids": [str], "timestamps": [str], "evidence_quote": str}],\n'
            '  "commitments": [{"owner": "Sales Rep"|"Retailer"|"Joint", "action": str, "timeline": str, "segment_ids": [str], "timestamps": [str], "evidence_quote": str}],\n'
            '  "follow_up_requirements": [{"owner": "Sales Rep"|"Supervisor"|"Distributor", "action": str, "priority": "high"|"medium"|"low", "segment_ids": [str], "timestamps": [str], "evidence_quote": str}]\n'
            "}\n\n"
            f"TRANSCRIPT:\n{transcript_block}"
        )

    @staticmethod
    def _coerce_llm_payload(raw: dict[str, Any], provider_label: str) -> ConversationIntelligence:
        def _speaker(v: Any, default: str = "Uncertain") -> str:
            txt = str(v or "").strip()
            if txt in {"Sales Rep", "Retailer", "Uncertain"}:
                return txt
            low = txt.lower()
            if "rep" in low or "agent" in low or "sales" in low:
                return "Sales Rep"
            if "retail" in low or "pharm" in low or "cust" in low or "client" in low or "store" in low:
                return "Retailer"
            return default

        def _pick(val: Any, allowed: set[str], default: str) -> str:
            s = str(val or "").strip().lower()
            return s if s in allowed else default

        def _base_item(it: dict[str, Any]) -> dict[str, Any]:
            return {
                "segment_ids": [str(x) for x in (it.get("segment_ids") or [])],
                "timestamps": [str(x) for x in (it.get("timestamps") or [])],
                "evidence_quote": str(it.get("evidence_quote") or ""),
            }

        questions = [
            ExtractedQuestion(
                **_base_item(q),
                question=str(q.get("question") or ""),
                asked_by=_speaker(q.get("asked_by"), "Sales Rep"),  # type: ignore[arg-type]
                answered=bool(q.get("answered", False)),
                answer_summary=str(q.get("answer_summary") or ""),
            )
            for q in (raw.get("questions_asked") or [])
            if isinstance(q, dict) and q.get("question")
        ]
        responses = [
            ExtractedResponse(
                **_base_item(r),
                topic=str(r.get("topic") or "general"),
                speaker=_speaker(r.get("speaker"), "Retailer"),  # type: ignore[arg-type]
                summary=str(r.get("summary") or ""),
            )
            for r in (raw.get("responses_received") or [])
            if isinstance(r, dict) and r.get("summary")
        ]
        products = [
            ProductReference(
                **_base_item(p),
                name=str(p.get("name") or ""),
                category=str(p.get("category") or "general"),
                role=_pick(p.get("role"), {"own_brand", "competitor", "general_sku"}, "general_sku"),  # type: ignore[arg-type]
                context=str(p.get("context") or ""),
            )
            for p in (raw.get("product_and_brand_references") or [])
            if isinstance(p, dict) and p.get("name")
        ]
        competitors = [
            CompetitorMention(
                **_base_item(c),
                competitor_name=str(c.get("competitor_name") or ""),
                activity_type=str(c.get("activity_type") or "general"),
                detail=str(c.get("detail") or ""),
                sentiment=_pick(c.get("sentiment"), {"positive", "neutral", "threat", "negative"}, "neutral"),  # type: ignore[arg-type]
            )
            for c in (raw.get("competitor_mentions") or [])
            if isinstance(c, dict) and c.get("competitor_name")
        ]
        stock = [
            StockSignal(
                **_base_item(s),
                product=str(s.get("product") or "Mentioned item"),
                status=_pick(s.get("status"), {"adequate", "low_stock", "out_of_stock", "overstocked"}, "adequate"),  # type: ignore[arg-type]
                quantity_detail=str(s.get("quantity_detail") or ""),
            )
            for s in (raw.get("stock_information") or [])
            if isinstance(s, dict)
        ]
        pricing = [
            PricingSchemeItem(
                **_base_item(p),
                topic=str(p.get("topic") or "pricing"),
                kind=_pick(p.get("kind"), {"pricing", "margin", "scheme", "discount"}, "pricing"),  # type: ignore[arg-type]
                detail=str(p.get("detail") or ""),
            )
            for p in (raw.get("pricing_and_scheme_discussions") or [])
            if isinstance(p, dict) and p.get("detail")
        ]
        objections = [
            RetailerObjection(
                **_base_item(o),
                category=_pick(o.get("category"), {"price", "margin", "demand", "credit", "expiry", "stock", "delivery", "other"}, "other"),  # type: ignore[arg-type]
                summary=str(o.get("summary") or ""),
                severity=_pick(o.get("severity"), {"high", "medium", "low"}, "medium"),  # type: ignore[arg-type]
                addressed_by_rep=bool(o.get("addressed_by_rep", False)),
                resolution_summary=str(o.get("resolution_summary") or ""),
            )
            for o in (raw.get("retailer_objections") or [])
            if isinstance(o, dict) and o.get("summary")
        ]
        commitments = [
            CommitmentItem(
                **_base_item(c),
                owner=c.get("owner") if c.get("owner") in {"Sales Rep", "Retailer", "Joint"} else _speaker(c.get("owner"), "Sales Rep"),  # type: ignore[arg-type]
                action=str(c.get("action") or ""),
                timeline=str(c.get("timeline") or "unspecified"),
            )
            for c in (raw.get("commitments") or [])
            if isinstance(c, dict) and c.get("action")
        ]
        follow_ups = [
            FollowUpItem(
                **_base_item(f),
                owner=f.get("owner") if f.get("owner") in {"Sales Rep", "Supervisor", "Distributor"} else "Sales Rep",  # type: ignore[arg-type]
                action=str(f.get("action") or ""),
                priority=_pick(f.get("priority"), {"high", "medium", "low"}, "medium"),  # type: ignore[arg-type]
            )
            for f in (raw.get("follow_up_requirements") or [])
            if isinstance(f, dict) and f.get("action")
        ]

        return ConversationIntelligence(
            extraction_provider=provider_label,
            executive_summary=str(raw.get("executive_summary") or "Conversation analyzed."),
            retailer_sentiment=_pick(
                raw.get("retailer_sentiment"),
                {"positive", "neutral", "cautious", "frustrated", "mixed"},
                "neutral",
            ),  # type: ignore[arg-type]
            questions_asked=questions,
            responses_received=responses,
            product_and_brand_references=products,
            competitor_mentions=competitors,
            stock_information=stock,
            pricing_and_scheme_discussions=pricing,
            retailer_objections=objections,
            commitments=commitments,
            follow_up_requirements=follow_ups,
        )

    def _extract_gemini(self, transcript: TranscriptResult) -> ConversationIntelligence:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.gemini_api_key)
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=self._build_llm_prompt(transcript),
            config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
        )
        data = parse_json_payload(resp.text)
        return self._coerce_llm_payload(data, "gemini-2.5-flash")

    def _extract_openai(self, transcript: TranscriptResult) -> ConversationIntelligence:
        data, provider_label = call_openai_json(
            prompt=self._build_llm_prompt(transcript),
            api_key=self.openai_api_key,
            base_url=self.openai_base_url,
            model=self.openai_model,
            timeout=45.0,
        )
        return self._coerce_llm_payload(data, provider_label)

    def _extract_local_hybrid(self, transcript: TranscriptResult) -> ConversationIntelligence:
        segs = transcript.segments
        questions: list[ExtractedQuestion] = []
        responses: list[ExtractedResponse] = []
        products: list[ProductReference] = []
        competitors: list[CompetitorMention] = []
        stock_info: list[StockSignal] = []
        pricing_schemes: list[PricingSchemeItem] = []
        objections: list[RetailerObjection] = []
        commitments: list[CommitmentItem] = []
        follow_ups: list[FollowUpItem] = []

        seen_products: set[str] = set()
        seen_competitors: set[tuple[str, str]] = set()

        for i, seg in enumerate(segs):
            txt = seg.text.strip()
            if not txt or txt == "[unclear speech / overlapping audio]":
                continue
            low = txt.lower()

            # 1. Questions & paired responses
            if QUESTION_RE.search(txt):
                answered = False
                ans_summary = ""
                if i + 1 < len(segs):
                    nxt = segs[i + 1]
                    if nxt.speaker != seg.speaker and nxt.text != "[unclear speech / overlapping audio]":
                        answered = True
                        ans_summary = nxt.text
                        responses.append(
                            ExtractedResponse(
                                topic=self._infer_topic(txt + " " + nxt.text),
                                speaker=nxt.speaker,
                                summary=nxt.text,
                                segment_ids=[nxt.segment_id],
                                timestamps=[nxt.timestamp_label],
                                evidence_quote=nxt.text,
                            )
                        )
                questions.append(
                    ExtractedQuestion(
                        question=txt,
                        asked_by=seg.speaker,
                        answered=answered,
                        answer_summary=ans_summary,
                        segment_ids=[seg.segment_id],
                        timestamps=[seg.timestamp_label],
                        evidence_quote=txt,
                    )
                )
            elif seg.speaker == "Retailer" and not any(seg.segment_id in r.segment_ids for r in responses):
                responses.append(
                    ExtractedResponse(
                        topic=self._infer_topic(txt),
                        speaker=seg.speaker,
                        summary=txt,
                        segment_ids=[seg.segment_id],
                        timestamps=[seg.timestamp_label],
                        evidence_quote=txt,
                    )
                )

            # 2. Competitor mentions (canonicalized aliases)
            for comp_key in COMPETITOR_KEYS:
                if re.search(rf"\b{re.escape(comp_key)}\b", low):
                    canon_comp = CANONICAL_ENTITY_ALIASES.get(comp_key, comp_key.title())
                    key = (canon_comp.lower(), seg.segment_id)
                    if key in seen_competitors:
                        continue
                    seen_competitors.add(key)
                    sentiment = (
                        "threat"
                        if any(k in low for k in ["more", "better", "extra", "pushing", "fast", "cheaper", "high", "scheme", "10 plus 1"])
                        else "neutral"
                    )
                    activity = "scheme_or_margin" if (PRICING_RE.search(txt) or SCHEME_RE.search(txt)) else "market_presence"
                    competitors.append(
                        CompetitorMention(
                            competitor_name=canon_comp,
                            activity_type=activity,
                            detail=txt,
                            sentiment=sentiment,  # type: ignore[arg-type]
                            segment_ids=[seg.segment_id],
                            timestamps=[seg.timestamp_label],
                            evidence_quote=txt,
                        )
                    )

            # 3. Product & Brand extraction (domain lexicon + mid-sentence/code SKUs; zero stopword FPs)
            for alias, canon in CANONICAL_ENTITY_ALIASES.items():
                if re.search(rf"\b{re.escape(alias)}\b", low):
                    norm_k = canon.lower()
                    if norm_k in seen_products:
                        continue
                    seen_products.add(norm_k)
                    role = (
                        "competitor"
                        if (norm_k in COMPETITOR_KEYS or alias in COMPETITOR_KEYS)
                        else ("own_brand" if (norm_k in OWN_BRAND_KEYS or alias in OWN_BRAND_KEYS) else "general_sku")
                    )
                    products.append(
                        ProductReference(
                            name=canon,
                            category="pharma_brand_or_sku",
                            role=role,  # type: ignore[arg-type]
                            context=txt,
                            segment_ids=[seg.segment_id],
                            timestamps=[seg.timestamp_label],
                            evidence_quote=txt,
                        )
                    )

            # Capture any unlisted capitalized SKUs only when containing digits/hyphens or preceded by product cues
            for m in SKU_REGEX.finditer(txt):
                cand = m.group(1).strip()
                parts = [p.lower() for p in cand.split()]
                if all(p in STOPWORD_TOKENS for p in parts):
                    continue
                if parts[0] in STOPWORD_TOKENS and len(parts) == 1:
                    continue
                has_digit_or_hyphen = bool(re.search(r"[\d\-]", cand))
                prefix_ctx = txt[max(0, m.start() - 18) : m.start()].lower()
                is_product_ctx = any(w in prefix_ctx for w in ["of ", "on ", "brand ", "syrup ", "tablet ", "inhaler "])
                if not (has_digit_or_hyphen or is_product_ctx):
                    continue
                canon = _canonicalize_brand(cand)
                norm_k = canon.lower()
                if norm_k in STOPWORD_TOKENS or norm_k in seen_products:
                    continue
                seen_products.add(norm_k)
                products.append(
                    ProductReference(
                        name=canon,
                        category="sku_or_brand",
                        role="competitor" if norm_k in COMPETITOR_KEYS else "general_sku",
                        context=txt,
                        segment_ids=[seg.segment_id],
                        timestamps=[seg.timestamp_label],
                        evidence_quote=txt,
                    )
                )

            # 4. Stock signals (with negation protection for "no near expiry")
            stock_status = None
            if STOCK_OUT_RE.search(txt):
                stock_status = "out_of_stock"
            elif STOCK_LOW_RE.search(txt):
                stock_status = "low_stock"
            elif STOCK_OVER_RE.search(txt) and not NEGATED_EXPIRY_RE.search(txt):
                stock_status = "overstocked"
            elif STOCK_OK_RE.search(txt) and "?" not in txt:
                stock_status = "adequate"

            if stock_status:
                qty_match = QTY_RE.search(txt)
                prod_guess = self._find_product_in_text(txt)
                if not prod_guess and i > 0:
                    prod_guess = self._find_product_in_text(segs[i - 1].text)
                stock_info.append(
                    StockSignal(
                        product=prod_guess or "Mentioned SKUs",
                        status=stock_status,  # type: ignore[arg-type]
                        quantity_detail=qty_match.group(1) if qty_match else txt,
                        segment_ids=[seg.segment_id],
                        timestamps=[seg.timestamp_label],
                        evidence_quote=txt,
                    )
                )

            # 5. Pricing & scheme discussions
            if SCHEME_RE.search(txt) or PRICING_RE.search(txt):
                kind = "scheme" if SCHEME_RE.search(txt) else ("margin" if "margin" in low else "pricing")
                pricing_schemes.append(
                    PricingSchemeItem(
                        topic=self._infer_topic(txt),
                        kind=kind,  # type: ignore[arg-type]
                        detail=txt,
                        segment_ids=[seg.segment_id],
                        timestamps=[seg.timestamp_label],
                        evidence_quote=txt,
                    )
                )

            # 6. Retailer objections (ignoring positive "no near expiry" / "no objections")
            if not NEGATED_EXPIRY_RE.search(txt) and not NO_OBJECTION_RE.search(txt):
                if seg.speaker in {"Retailer", "Uncertain"} or "objection" in low or "unsettled" in low:
                    for cat, pat, sev in OBJECTION_RULES:
                        if pat.search(txt) and OBJECTION_TRIGGER_RE.search(txt):
                            addressed = False
                            res_summary = ""
                            for j in range(i + 1, min(len(segs), i + 4)):
                                if segs[j].speaker == "Sales Rep" and RESOLUTION_RE.search(segs[j].text):
                                    addressed = True
                                    res_summary = segs[j].text
                                    break
                            objections.append(
                                RetailerObjection(
                                    category=cat,  # type: ignore[arg-type]
                                    summary=txt,
                                    severity=sev,  # type: ignore[arg-type]
                                    addressed_by_rep=addressed,
                                    resolution_summary=res_summary,
                                    segment_ids=[seg.segment_id],
                                    timestamps=[seg.timestamp_label],
                                    evidence_quote=txt,
                                )
                            )
                            if not addressed:
                                follow_ups.append(
                                    FollowUpItem(
                                        owner="Sales Rep",
                                        action=f"Resolve unresolved {cat} objection: {txt[:90]}",
                                        priority="high",
                                        segment_ids=[seg.segment_id],
                                        timestamps=[seg.timestamp_label],
                                        evidence_quote=txt,
                                    )
                                )
                            break

            # 7. Commitments (exclude open questions asking "shall we...")
            if COMMITMENT_RE.search(txt) and not txt.strip().endswith("?"):
                owner = seg.speaker if seg.speaker in {"Sales Rep", "Retailer"} else "Sales Rep"
                timeline_m = re.search(r"\b(today|tomorrow|this week|next week|monday|morning|evening|\d+\s*days)\b", txt, re.I)
                commitments.append(
                    CommitmentItem(
                        owner=owner,  # type: ignore[arg-type]
                        action=txt,
                        timeline=timeline_m.group(1) if timeline_m else "unspecified",
                        segment_ids=[seg.segment_id],
                        timestamps=[seg.timestamp_label],
                        evidence_quote=txt,
                    )
                )

        if any(s.status in {"out_of_stock", "low_stock"} for s in stock_info) and not commitments:
            sig = next(s for s in stock_info if s.status in {"out_of_stock", "low_stock"})
            follow_ups.append(
                FollowUpItem(
                    owner="Sales Rep",
                    action=f"Follow up on replenishment order for {sig.product} ({sig.status})",
                    priority="high",
                    segment_ids=sig.segment_ids,
                    timestamps=sig.timestamps,
                    evidence_quote=sig.evidence_quote,
                )
            )

        sentiment = self._infer_sentiment(objections, stock_info, commitments)
        summary = self._build_summary(segs, products, competitors, stock_info, objections, commitments)

        return ConversationIntelligence(
            extraction_provider="local_hybrid_semantic_rule",
            executive_summary=summary,
            retailer_sentiment=sentiment,  # type: ignore[arg-type]
            questions_asked=questions,
            responses_received=responses,
            product_and_brand_references=products,
            competitor_mentions=competitors,
            stock_information=stock_info,
            pricing_and_scheme_discussions=pricing_schemes,
            retailer_objections=objections,
            commitments=commitments,
            follow_up_requirements=follow_ups,
        )

    @staticmethod
    def _find_product_in_text(text: str) -> str:
        low = text.lower()
        for alias, canon in CANONICAL_ENTITY_ALIASES.items():
            if alias not in COMPETITOR_KEYS and re.search(rf"\b{re.escape(alias)}\b", low):
                return canon
        if "cough syrup" in low:
            return "Cough Syrup"
        return ""

    @staticmethod
    def _infer_topic(text: str) -> str:
        low = text.lower()
        if any(k in low for k in ["competitor", "competing", "sun pharma", "son pharma", "mankind", "alkem", "alchem", "lupin", "other brand"]):
            return "competitor_activity"
        if any(k in low for k in ["stock", "strips", "boxes", "shortage", "out of stock", "stock is over", "khatam"]):
            return "stock_availability"
        if any(k in low for k in ["scheme", "offer", "10+1", "10 plus 1", "bonus", "slab"]):
            return "promotional_schemes"
        if any(k in low for k in ["price", "pricing", "margin", "mrp", "ptr", "rate"]):
            return "pricing_concerns"
        if any(k in low for k in ["order", "book", "deliver", "replenish", "dispatch"]):
            return "order_replenishment"
        if any(k in low for k in ["expiry", "movement", "slow", "fast moving"]):
            return "product_movement"
        if any(k in low for k in ["demand", "picking up", "fast", "prescription"]):
            return "current_demand"
        if any(k in low for k in ["business", "sales", "footfall", "billing"]):
            return "business_performance"
        return "general_discussion"

    @staticmethod
    def _infer_sentiment(
        objections: list[RetailerObjection],
        stock_info: list[StockSignal],
        commitments: list[CommitmentItem],
    ) -> str:
        unresolved = sum(1 for o in objections if not o.addressed_by_rep)
        if unresolved >= 2 or (unresolved == 1 and not commitments):
            return "frustrated"
        if objections and commitments:
            return "mixed"
        if objections:
            return "cautious"
        if commitments or any(s.status == "adequate" for s in stock_info):
            return "positive"
        return "neutral"

    @staticmethod
    def _build_summary(
        segs: list[TranscriptSegment],
        products: list[ProductReference],
        competitors: list[CompetitorMention],
        stock_info: list[StockSignal],
        objections: list[RetailerObjection],
        commitments: list[CommitmentItem],
    ) -> str:
        if not segs:
            return "No intelligible speech segments detected in recording."
        parts = [f"Analyzed {len(segs)} transcript segments."]
        own_prods = [p.name for p in products if p.role != "competitor"]
        if own_prods:
            parts.append(f"Products/brands referenced: {', '.join(own_prods[:4])}.")
        if stock_info:
            parts.append(f"Stock signals: {', '.join(f'{s.product} ({s.status})' for s in stock_info[:3])}.")
        if competitors:
            parts.append(f"Competitors noted: {', '.join(c.competitor_name for c in competitors[:3])}.")
        if objections:
            parts.append(f"Retailer raised {len(objections)} objection(s) ({sum(1 for o in objections if o.addressed_by_rep)} addressed).")
        if commitments:
            parts.append(f"Captured {len(commitments)} commitment(s).")
        return " ".join(parts)
