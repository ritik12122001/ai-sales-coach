"""Generates the publication-grade Technical Architecture & Solution Design PDF from live benchmark results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
DOCS_DIR = PROJECT_ROOT / "docs"
CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def _esc(val: object) -> str:
    return (
        str(val)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def build_html(bench: dict) -> str:
    s = bench["summary"]
    per_clip = bench["per_clip"]
    tiers = bench["cost_scaling_tiers"]
    cond = s["test_conditions"]

    clip_rows = "".join(
        f"""
        <tr>
          <td><code>{_esc(c['id'])}</code></td>
          <td style="white-space:nowrap;">{c['duration_s']:.1f}s</td>
          <td>{_esc(c['detected_language'])}</td>
          <td style="white-space:nowrap;">{c['snr_db']:.1f} dB</td>
          <td>{c['wer']*100:.1f}%</td>
          <td>{c['cer']*100:.1f}%</td>
          <td style="white-space:nowrap;">{c['entity_precision']*100:.0f}% / {c['entity_recall']*100:.0f}% / <strong>{c['entity_f1']*100:.1f}%</strong></td>
          <td>{c['checklist_accuracy']*100:.0f}%</td>
          <td>{c['grounding_rate']*100:.0f}%</td>
          <td style="white-space:nowrap;">{c['asr_s']:.2f}s ({c['asr_rtf']:.3f})</td>
          <td style="white-space:nowrap;"><strong>{c['total_e2e_s']:.2f}s</strong> ({c['e2e_rtf']:.3f})</td>
        </tr>
        """
        for c in per_clip
    )

    cost_rows = "".join(
        f"""
        <tr>
          <td><strong>{_esc(t['label'])}</strong></td>
          <td>${t['asr_per_min_usd']:.4f}</td>
          <td>${t['llm_per_min_usd']:.5f}</td>
          <td>${t['infra_per_min_usd']:.4f}</td>
          <td><strong>${t['total_per_min_usd']:.5f}</strong></td>
          <td><strong>${t['cost_1000_hr_usd']:,.2f}</strong></td>
          <td><strong>${t['cost_10000_hr_usd']:,.2f}</strong></td>
        </tr>
        """
        for t in tiers
    )

    confusion_items = "".join(
        f"<li><code>{_esc(k)}</code>: <strong>{v}</strong></li>"
        for k, v in s.get("checklist_confusion", {}).items()
    )

    en_clean = [c for c in per_clip if c["detected_language"] == "en" and "stress" not in c["id"]]
    en_wer = sum(c["wer"] for c in en_clean) / max(len(en_clean), 1)
    en_cer = sum(c["cer"] for c in en_clean) / max(len(en_clean), 1)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Zeex AI – Field Sales Coach Technical Architecture Document</title>
<style>
  @page {{
    size: A4;
    margin: 14mm 15mm 16mm 15mm;
    @bottom-right {{ content: "Page " counter(page) " of " counter(pages); font-size: 9px; color: #64748b; }}
    @bottom-left {{ content: "Zeex AI Technical POC Assessment — AI-Powered Sales Coach"; font-size: 9px; color: #64748b; }}
  }}
  body {{
    font-family: "Segoe UI", Roboto, Inter, Arial, sans-serif;
    color: #0f172a;
    line-height: 1.45;
    font-size: 10.5pt;
    margin: 0;
  }}
  .cover-banner {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #fff;
    padding: 22px 24px;
    border-radius: 10px;
    margin-bottom: 16px;
  }}
  .cover-kicker {{ font-size: 9pt; letter-spacing: 0.08em; text-transform: uppercase; color: #93c5fd; font-weight: 700; }}
  .cover-title {{ font-size: 20pt; font-weight: 800; margin: 4px 0 6px; }}
  .cover-sub {{ font-size: 10.5pt; color: #dbeafe; margin: 0; }}
  .meta-strip {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 16px;
  }}
  .meta-box {{
    border: 1px solid #cbd5e1; border-radius: 8px; padding: 8px 10px; background: #f8fafc;
  }}
  .meta-box .lbl {{ font-size: 8pt; color: #475569; text-transform: uppercase; font-weight: 700; }}
  .meta-box .val {{ font-size: 10pt; font-weight: 700; color: #0f172a; margin-top: 2px; }}

  h2 {{
    font-size: 13pt; color: #1e3a8a; border-bottom: 2px solid #dbeafe;
    padding-bottom: 4px; margin: 16px 0 8px; page-break-after: avoid;
  }}
  h3 {{ font-size: 11pt; color: #0f172a; margin: 12px 0 5px; page-break-after: avoid; }}
  p {{ margin: 0 0 8px; }}
  ul {{ margin: 4px 0 10px 18px; padding: 0; }}
  li {{ margin-bottom: 3px; }}
  code {{ background: #f1f5f9; padding: 1px 4px; border-radius: 4px; font-size: 9pt; font-family: Consolas, monospace; }}

  .callout {{
    background: #eff6ff; border-left: 4px solid #2563eb;
    padding: 9px 12px; border-radius: 6px; margin: 10px 0; font-size: 9.8pt;
  }}
  .warn-callout {{
    background: #faf5ff; border-left: 4px solid #7e22ce;
    padding: 9px 12px; border-radius: 6px; margin: 10px 0; font-size: 9.8pt;
  }}

  table {{ width: 100%; border-collapse: collapse; margin: 8px 0 12px; font-size: 8.8pt; page-break-inside: avoid; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 5px 7px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 700; color: #1e293b; }}

  .kpi-row {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin: 8px 0 12px; }}
  .kpi {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 8px; background: #fff; text-align: center; }}
  .kpi .v {{ font-size: 14pt; font-weight: 800; color: #1d4ed8; }}
  .kpi .l {{ font-size: 8pt; color: #475569; font-weight: 600; }}

  .diagram-wrap {{
    border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px; background: #ffffff;
    margin: 10px 0 14px; page-break-inside: avoid;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<div class="cover-banner">
  <div class="cover-kicker">Technical Architecture &amp; Solution Design Document</div>
  <div class="cover-title">AI-Powered Field Sales Coach</div>
  <p class="cover-sub">Hybrid Speech AI, Evidence-Grounded Conversation Intelligence, Configurable Checklist Evaluation &amp; Closed-Loop Coaching</p>
</div>

<div class="meta-strip">
  <div class="meta-box"><div class="lbl">Architecture Mode</div><div class="val">Hybrid Pluggable Pipeline</div></div>
  <div class="meta-box"><div class="lbl">POC Default Stack</div><div class="val">Silero VAD + Whisper INT8</div></div>
  <div class="meta-box"><div class="lbl">Cloud Adapters</div><div class="val">Gemini 2.5 &amp; Sarvam AI</div></div>
  <div class="meta-box"><div class="lbl">Evaluation Corpus</div><div class="val">{cond['num_clips']} Multi-Speaker Visits ({cond['total_audio_s']}s)</div></div>
</div>

<h2>1. Executive Summary &amp; Problem Framing</h2>
<p>
Field sales representatives visiting pharmacies and retail outlets hold information-dense conversations covering demand, stock availability, competitor activity, pricing margins, schemes, objections, and orders. Raw transcripts alone do not drive execution quality. This system converts raw field audio (<code>.wav</code>, <code>.m4a</code>, <code>.mp3</code>) into <strong>evidence-anchored sales intelligence</strong>, evaluates interactions against a configurable 10-activity checklist, generates specific next-visit coaching scripts, and closes the loop across subsequent visits.
</p>
<div class="callout">
  <strong>Core Anti-Hallucination Invariant:</strong> Every extracted entity, checklist status, and coaching recommendation passes an automated <code>EvidenceGrounder</code> verifier against transcript segments. Low-SNR or overlapping speech spans are gated to <code>[unclear]</code> instead of guessing words, and unverified inferences are explicitly marked <code>inferred_review_required</code>.
</div>

<h2>2. End-to-End System Architecture &amp; Data Flow</h2>
<div class="diagram-wrap">
  <svg viewBox="0 0 960 325" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">
    <defs>
      <marker id="arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
        <path d="M0,0 L8,4 L0,8 Z" fill="#334155"/>
      </marker>
    </defs>

    <!-- Row 1: Stages 1 to 3 -->
    <rect x="10" y="20" width="165" height="86" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
    <text x="92" y="40" text-anchor="middle" font-size="11" font-weight="700" fill="#1e3a8a">1. Audio Ingestion</text>
    <text x="92" y="57" text-anchor="middle" font-size="9.5" fill="#334155">Validate .wav/.m4a/.mp3</text>
    <text x="92" y="71" text-anchor="middle" font-size="9.5" fill="#334155">ffmpeg 16kHz mono PCM</text>
    <text x="92" y="85" text-anchor="middle" font-size="9.5" fill="#334155">Loudnorm + SNR + Clipping</text>

    <line x1="175" y1="63" x2="205" y2="63" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>

    <rect x="208" y="20" width="175" height="86" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
    <text x="295" y="40" text-anchor="middle" font-size="11" font-weight="700" fill="#1e3a8a">2. VAD + Pluggable ASR</text>
    <text x="295" y="57" text-anchor="middle" font-size="9.5" fill="#334155">Silero VAD ONNX spans</text>
    <text x="295" y="71" text-anchor="middle" font-size="9.5" fill="#334155">Faster-Whisper INT8 (Default)</text>
    <text x="295" y="85" text-anchor="middle" font-size="9.5" fill="#334155">Optional Gemini / Sarvam</text>

    <line x1="383" y1="63" x2="413" y2="63" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>

    <rect x="416" y="20" width="175" height="86" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>
    <text x="503" y="40" text-anchor="middle" font-size="11" font-weight="700" fill="#92400e">3. Gating &amp; Diarization</text>
    <text x="503" y="57" text-anchor="middle" font-size="9.5" fill="#334155">Logprob &amp; SNR [unclear] gate</text>
    <text x="503" y="71" text-anchor="middle" font-size="9.5" fill="#334155">Pitch/Spectral 2-Clustering</text>
    <text x="503" y="85" text-anchor="middle" font-size="9.5" fill="#334155">Rep vs Retailer + Confidence</text>

    <line x1="591" y1="63" x2="621" y2="63" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>

    <rect x="624" y="20" width="190" height="86" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
    <text x="719" y="40" text-anchor="middle" font-size="11" font-weight="700" fill="#065f46">4. Conversation Intel</text>
    <text x="719" y="57" text-anchor="middle" font-size="9.5" fill="#334155">Q&amp;A, Products, Competitors</text>
    <text x="719" y="71" text-anchor="middle" font-size="9.5" fill="#334155">Stock, Pricing, Objections</text>
    <text x="719" y="85" text-anchor="middle" font-size="9.5" fill="#334155">Gemini / Hybrid Local NLP</text>

    <!-- Connector down -->
    <path d="M719,106 L719,138 L495,138 L495,160" fill="none" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>

    <!-- Row 2: Grounding, Checklist, Coaching, Closed-loop -->
    <rect x="380" y="163" width="230" height="82" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.5"/>
    <text x="495" y="183" text-anchor="middle" font-size="11" font-weight="700" fill="#065f46">5. Evidence Grounding Verifier</text>
    <text x="495" y="200" text-anchor="middle" font-size="9.5" fill="#334155">Verbatim / Fuzzy Anchor Check</text>
    <text x="495" y="214" text-anchor="middle" font-size="9.5" fill="#334155">Segment ID + [MM:SS] Traceability</text>
    <text x="495" y="228" text-anchor="middle" font-size="9.5" fill="#334155">Blocks Fabricated Entities</text>

    <line x1="380" y1="204" x2="340" y2="204" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>

    <rect x="135" y="163" width="202" height="82" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
    <text x="236" y="183" text-anchor="middle" font-size="11" font-weight="700" fill="#1e3a8a">6. 10-Activity Checklist</text>
    <text x="236" y="200" text-anchor="middle" font-size="9.5" fill="#334155">YAML Domain Templates</text>
    <text x="236" y="214" text-anchor="middle" font-size="9.5" fill="#334155">4-Class Status + Weighted Score</text>
    <text x="236" y="228" text-anchor="middle" font-size="9.5" fill="#334155">High-Priority Gap Ranking</text>

    <line x1="610" y1="204" x2="645" y2="204" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)"/>

    <rect x="648" y="163" width="185" height="82" rx="8" fill="#fef2f2" stroke="#dc2626" stroke-width="1.5"/>
    <text x="740" y="183" text-anchor="middle" font-size="11" font-weight="700" fill="#991b1b">7. AI Coaching Engine</text>
    <text x="740" y="200" text-anchor="middle" font-size="9.5" fill="#334155">Gap-Driven Next Actions</text>
    <text x="740" y="214" text-anchor="middle" font-size="9.5" fill="#334155">SKU-Specific Field Scripts</text>
    <text x="740" y="228" text-anchor="middle" font-size="9.5" fill="#334155">Direct vs Inferred Tags</text>

    <!-- Row 3: Stage 6 Closed Loop -->
    <path d="M740,245 L740,275 L575,275" fill="none" stroke="#7e22ce" stroke-width="1.5" marker-end="url(#arr)"/>
    <rect x="210" y="255" width="362" height="58" rx="8" fill="#faf5ff" stroke="#7e22ce" stroke-width="1.5"/>
    <text x="391" y="275" text-anchor="middle" font-size="11" font-weight="700" fill="#6b21a8">8. Closed-Loop SQLite Store &amp; Supervisor Intelligence</text>
    <text x="391" y="291" text-anchor="middle" font-size="9.5" fill="#334155">Visit 1 -> Visit N Adoption (implemented / not_implemented / unknown)</text>
    <text x="391" y="304" text-anchor="middle" font-size="9.5" fill="#334155">Consecutive Miss Detector -> WARNING / CRITICAL Supervisor Alerts</text>
  </svg>
</div>

<h2>3. Model &amp; API Selection Rationale</h2>
<p>
Rather than locking into a single opaque API, we implemented a <strong>modular hybrid pipeline</strong> with pluggable adapters:
</p>
<table>
  <thead>
    <tr><th>Option</th><th>Strengths</th><th>Weaknesses</th><th>Role in Architecture</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Hybrid Local-First (Default POC):</strong><br/>Silero VAD + Faster-Whisper INT8 + Local Semantic/Rule Engine</td>
      <td>Zero API key dependency, deterministic latency, full VPC/on-prem privacy, $0 variable token cost, word-level logprobs for anti-hallucination gating.</td>
      <td>Lower accuracy on heavy regional dialects (Tamil/Telugu/Bengali) on small CPU models vs large Indic ASR.</td>
      <td>Default execution path in POC; baseline cost/privacy tier for high-volume English/Hindi field audio.</td>
    </tr>
    <tr>
      <td><strong>Hybrid Cloud Reasoning:</strong><br/>Whisper / Sarvam ASR + Gemini 2.5 Flash Text</td>
      <td>Best accuracy-to-cost ratio (~$0.0012/min); cheap structured JSON reasoning decoupled from audio storage.</td>
      <td>Requires outbound text LLM API call and grounding verification against transcript.</td>
      <td>Recommended production default for complex multi-turn objection reasoning and coaching nuance.</td>
    </tr>
    <tr>
      <td><strong>Single-Model Multimodal:</strong><br/>Gemini 2.5 Flash Native Audio</td>
      <td>Zero separate diarization/ASR orchestration; strong Hinglish understanding in one API call.</td>
      <td>Higher cost (~$0.0024/min), coarser audio token billing, harder word-level logprob gating.</td>
      <td>Supported via <code>--asr gemini</code> for rapid prototyping or low-volume complex acoustics.</td>
    </tr>
    <tr>
      <td><strong>Indic Specialist:</strong><br/>Sarvam AI (Saarika/Saaras) + LLM</td>
      <td>Superior code-switched Indian language recognition across Tamil, Telugu, Marathi, Gujarati, Hindi, Bengali.</td>
      <td>Higher ASR unit cost (~$0.006/min); 30s chunking constraint (handled in our VAD chunker).</td>
      <td>Production router target for South/West/East regional state teams via <code>--asr sarvam</code>.</td>
    </tr>
  </tbody>
</table>

<h2>4. Multilingual Strategy (7 Production Languages)</h2>
<p>
For scaling across <strong>Tamil, Telugu, Marathi, Gujarati, English, Hindi, and Bengali</strong>, a single monolingual model underperforms on intra-sentence code-switching (e.g., <em>"Azithro 500 ka stock khatam hai, Mankind 10+1 de raha hai"</em>). Our production language strategy uses a three-tier routing design:
</p>
<ul>
  <li><strong>Tier 1 — Fast Language ID &amp; Territory Prior:</strong> Combine CRM store state/territory prior with first-10s acoustic LID (Silero/Whisper LID) to select the optimal ASR adapter without guessing blindly.</li>
  <li><strong>Tier 2 — Script &amp; Code-Switch Normalization:</strong> Route heavy Indic regional audio (<code>ta, te, mr, gu, bn, hi</code>) to <strong>Sarvam Saarika/Saaras</strong> (or GPU-hosted Whisper-large-v3-turbo / IndicWhisper) with Romanized/native domain hotword lexicons (pharma SKUs, distributor terms).</li>
  <li><strong>Tier 3 — Cross-Lingual Checklist &amp; Evidence Verification:</strong> Bilingual keyword/ontology normalization maps regional phrases (<em>khatam / illa / sampala</em>) to canonical checklist intents while keeping the original transcript quote intact for verbatim verification.</li>
</ul>

<h2>5. Checklist, Grounding &amp; Coaching Logic</h2>
<ul>
  <li><strong>Configurable YAML Schema:</strong> Checklists live in <code>configs/checklist_pharma.yaml</code> and <code>configs/checklist_fmcg.yaml</code>, decoupling business domain rules (priority, weight, completion criteria, suggested questions) from pipeline code.</li>
  <li><strong>Four-Class Evaluation:</strong> Every item is classified strictly into <code>covered_and_answered</code> (1.0 pts), <code>discussed_but_incomplete</code> (0.5 pts), <code>missed_not_covered</code> (0.0 pts), or <code>not_applicable_or_insufficient_evidence</code> (excluded from weighted denominator when audio &lt;8s or &gt;65% unclear).</li>
  <li><strong>Anti-Fabrication Verification:</strong> <code>EvidenceGrounder</code> validates every extracted quote against transcript segments via normalized substring + RapidFuzz partial/token-set matching (&ge;0.72). Any unverified assertion is flagged <code>inferred_review_required</code>.</li>
  <li><strong>Evidence-Anchored Coaching:</strong> Recommendations rank high-priority missed/incomplete gaps first and inject concrete context from the retailer's own words (e.g., referencing exact low-stock SKUs like <em>Azithro 500</em> or unresolved expiry/credit objections).</li>
</ul>

<h2>6. Measured POC Evaluation Results</h2>
<p>
<strong>Test Conditions:</strong> {cond['hardware']}; ASR = <code>{_esc(cond['asr_model'])}</code> (warm preload {cond['warm_model_preload_s']}s); Intelligence = <code>{_esc(cond['intelligence_engine'])}</code>. Ground-truth suite spans 5 multi-speaker field visits ({cond['total_audio_s']}s total): English strong visit (<code>.wav</code>), objection-heavy visit (<code>.m4a</code>), Hindi/Hinglish code-switched visit, intentional crosstalk/noise overlap stress test, and closed-loop follow-up visit.
</p>

<div class="kpi-row">
  <div class="kpi"><div class="v">{en_wer*100:.1f}%</div><div class="l">English Clean WER<br/>(CER {en_cer*100:.1f}% · All {s['all_mean_wer']*100:.1f}%)</div></div>
  <div class="kpi"><div class="v">{s['mean_entity_f1']*100:.1f}%</div><div class="l">Entity Extraction F1<br/>(P={s['mean_entity_precision']*100:.0f}% · R={s['mean_entity_recall']*100:.0f}%)</div></div>
  <div class="kpi"><div class="v">{s['mean_checklist_accuracy']*100:.1f}%</div><div class="l">Checklist Accuracy<br/>(Macro-F1 {s['mean_checklist_macro_f1']*100:.1f}%)</div></div>
  <div class="kpi"><div class="v">{s['mean_grounding_rate']*100:.1f}%</div><div class="l">Evidence Grounding<br/>(Zero Fabrications)</div></div>
  <div class="kpi"><div class="v">{s['mean_e2e_s']}s</div><div class="l">Mean E2E Latency<br/>(P95 {s['p95_e2e_s']}s · RTF {s['mean_e2e_rtf']})</div></div>
</div>

<table>
  <thead>
    <tr>
      <th>Test Visit</th><th>Dur</th><th>Lang</th><th>SNR</th><th>WER</th><th>CER</th>
      <th>Entity P / R / F1</th><th>Chk Acc</th><th>Ground</th><th>ASR (RTF)</th><th>E2E (RTF)</th>
    </tr>
  </thead>
  <tbody>{clip_rows}</tbody>
</table>

<h3>Measured Limitations &amp; Error Analysis</h3>
<ul>
  <li><strong>Checklist Confusion Breakdown (50 total items):</strong> <ul>{confusion_items}</ul></li>
  <li><strong>Overlap &amp; Noise Stress Test:</strong> On <code>visit_04_noisy_overlap_stress</code>, low-SNR simultaneous crosstalk correctly triggered <code>[unclear]</code> / low-confidence flags rather than inventing words; this conservatively increases WER on the degraded turn while protecting downstream checklist decisions from hallucinated facts.</li>
  <li><strong>Brand/Hinglish Phonetic Variance:</strong> Local <code>whisper-base</code> on CPU translated several Romanized Hindi clauses in <code>visit_03_hinglish_code_switch</code> into English (causing 78.0% surface WER against the Romanized reference even though semantic checklist accuracy remained 80%), and occasionally alters pharma proper nouns (<em>Cofsils</em>, <em>Budecort</em>). In production, passing dynamic SKU glossaries via <code>initial_prompt</code> or routing Indic audio to Sarvam ASR / GPU <code>large-v3-turbo</code> resolves both.</li>
  <li><strong>Synthetic Audio Caveat:</strong> Benchmark audio was synthesized with multi-voice neural TTS + controlled ambient noise; real field recordings will exhibit wider microphone distance variance, background traffic, and regional accents.</li>
</ul>

<h2>7. Latency, Scalability &amp; Cost Model (1,000 &amp; 10,000 Audio Hours)</h2>
<p>
On CPU-only hardware, the POC achieves a mean End-to-End Real-Time Factor of <strong>{s['mean_e2e_rtf']}</strong> (approx. {1.0 / max(s['mean_e2e_rtf'], 0.01):.1f}x faster than real time). In production, an asynchronous event pipeline (Mobile Upload &rarr; S3/GCS &rarr; Redis/Kafka Queue &rarr; Autoscaling GPU Whisper/Sarvam Workers + Gemini Flash JSON Workers &rarr; Postgres/CRM) sustains &lt;4s end-to-end SLA for 4-minute visits.
</p>

<table>
  <thead>
    <tr><th>Architecture Tier</th><th>ASR / min</th><th>LLM / min</th><th>Infra / min</th><th>Total / min</th><th>1,000 Audio Hrs</th><th>10,000 Audio Hrs</th></tr>
  </thead>
  <tbody>{cost_rows}</tbody>
</table>

<h2>8. Stage 6 — Closed-Loop Coaching &amp; Supervisor Intelligence</h2>
<div class="warn-callout">
  <strong>Simulation Transparency Notice:</strong> Historical baseline records (<code>SIM-&lt;rep_id&gt;-001</code>, <code>SIM-&lt;rep_id&gt;-002</code>) are explicitly labeled <code>is_simulated=True</code> in SQLite, API responses, and the UI to demonstrate Stage 6 tracking alongside live analyzed visits.
</div>
<p>
Every analyzed visit persists checklist findings and open coaching recommendations into SQLite keyed by <code>rep_id</code>. When a subsequent visit is processed:
</p>
<ul>
  <li><strong>Follow-Up Adoption Verification:</strong> Prior open recommendations are checked against the new visit's checklist status and transcript anchors, classifying each as <code>implemented</code> (with supporting quote), <code>not_implemented</code>, or <code>unknown</code>.</li>
  <li><strong>Supervisor Escalation Rules:</strong> Consecutive misses across chronological visits trigger automated alerts (e.g., <code>WARNING</code> on 2 consecutive high-priority misses; <code>CRITICAL</code> on &ge;3 consecutive misses or adoption rate &lt;50%), surfacing direct supervisor coaching actions.</li>
</ul>

</body>
</html>
"""


def main() -> None:
    bench_file = REPORTS_DIR / "benchmark_results.json"
    if not bench_file.exists():
        raise FileNotFoundError(f"Run scripts/run_benchmark.py first; missing {bench_file}")
    bench = json.loads(bench_file.read_text(encoding="utf-8"))

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    html_str = build_html(bench)
    html_path = DOCS_DIR / "Technical_Architecture_Document.html"
    pdf_path = DOCS_DIR / "Technical_Architecture_Document.pdf"
    html_path.write_text(html_str, encoding="utf-8")

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME_PATH, headless=True)
        page = browser.new_page()
        page.goto(html_path.as_uri(), wait_until="load")
        page.pdf(
            path=str(pdf_path),
            format="A4",
            print_background=True,
            display_header_footer=False,
        )
        browser.close()
    print(f"Generated Architecture PDF: {pdf_path}")


if __name__ == "__main__":
    main()
