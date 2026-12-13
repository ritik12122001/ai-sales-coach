let currentResult = null;
let selectedAudioFile = null;
let audioObjectUrl = null;
let cachedServerHealth = null;
let analyzeTimerHandle = null;
let analyzePhaseLabel = "Processing audio...";

// Real-time recording state
let mediaRecorder = null;
let mediaStream = null;
let recordedChunks = [];
let recTimerHandle = null;
let recStartTime = 0;
let audioCtx = null;
let micAnimFrame = null;

async function init() {
  document.getElementById("recordBtn").addEventListener("click", toggleRecording);
  document.getElementById("audioUpload").addEventListener("change", onUploadSelected);
  document.getElementById("analyzeBtn").addEventListener("click", runAnalysis);
  document.getElementById("resetBtn").addEventListener("click", resetAll);
  document.getElementById("downloadJsonBtn").addEventListener("click", downloadJson);
  try {
    const r = await fetch("/api/health");
    if (r.ok) cachedServerHealth = await r.json();
  } catch (_) {}
}

function setStepState(stepNum, state, statusText) {
  const row = document.getElementById(`step-${stepNum}`);
  const badge = document.getElementById(`stepStatus-${stepNum}`);
  if (!row || !badge) return;

  row.classList.remove("step-pending", "step-active", "step-running", "step-done", "step-error");
  row.classList.add(`step-${state}`);

  badge.textContent = statusText;
  if (state === "running" || state === "active") badge.className = "pill pill-info";
  else if (state === "done") badge.className = "pill pill-green";
  else if (state === "error") badge.className = "pill pill-red";
  else badge.className = "pill pill-neutral";
}

function formatClock(totalSeconds) {
  const s = Math.max(0, Math.round(totalSeconds));
  const m = String(Math.floor(s / 60)).padStart(2, "0");
  const sec = String(s % 60).padStart(2, "0");
  return `${m}:${sec}`;
}

function formatSize(bytes) {
  return bytes >= 1024 * 1024 ? `${(bytes / (1024 * 1024)).toFixed(2)} MB` : `${(bytes / 1024).toFixed(1)} KB`;
}

function setAudioPreview(file) {
  const player = document.getElementById("audioPlayer");
  const wrap = document.getElementById("audioPlayerWrap");
  if (audioObjectUrl) URL.revokeObjectURL(audioObjectUrl);
  audioObjectUrl = file ? URL.createObjectURL(file) : null;
  if (audioObjectUrl) {
    player.src = audioObjectUrl;
    wrap.classList.remove("hidden");
  } else {
    player.removeAttribute("src");
    wrap.classList.add("hidden");
  }
}

async function toggleRecording() {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    stopRecording();
    return;
  }
  await startRecording();
}

async function startRecording() {
  const recHint = document.getElementById("recHint");
  const msg = document.getElementById("statusMsg");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    recHint.textContent = "Microphone recording not supported in this browser.";
    return;
  }

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    recHint.textContent = `Mic access denied: ${err.message}`;
    return;
  }

  // Clear any prior upload selection
  document.getElementById("audioUpload").value = "";
  document.getElementById("selectedFileHint").textContent = "";
  recHint.textContent = "";
  msg.textContent = "";

  recordedChunks = [];
  const mimeCandidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];
  const chosenMime = mimeCandidates.find((m) => window.MediaRecorder && MediaRecorder.isTypeSupported(m)) || "";
  mediaRecorder = chosenMime ? new MediaRecorder(mediaStream, { mimeType: chosenMime }) : new MediaRecorder(mediaStream);

  mediaRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) recordedChunks.push(e.data);
  };

  mediaRecorder.onstop = () => {
    cleanupMicCapture();
    const mime = mediaRecorder.mimeType || chosenMime || "audio/webm";
    const ext = mime.includes("mp4") ? "m4a" : (mime.includes("ogg") ? "ogg" : "webm");
    const blob = new Blob(recordedChunks, { type: mime });
    const file = new File([blob], `recorded_${Date.now()}.${ext}`, { type: mime });
    selectedAudioFile = file;
    setAudioPreview(file);
    recHint.textContent = `Recorded (${formatSize(file.size)})`;
    setStepState("1", "active", "Recorded");
  };

  mediaRecorder.start(250);
  recStartTime = Date.now();
  const btn = document.getElementById("recordBtn");
  btn.textContent = "Stop Recording";
  btn.classList.add("recording");
  setStepState("1", "running", "Recording");

  document.getElementById("recTimer").textContent = "00:00";
  recTimerHandle = setInterval(() => {
    const elapsed = (Date.now() - recStartTime) / 1000;
    document.getElementById("recTimer").textContent = formatClock(elapsed);
  }, 250);

  startMicMeter(mediaStream);
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
  }
}

function startMicMeter(stream) {
  const meter = document.getElementById("micMeter");
  const fill = document.getElementById("micMeterFill");
  meter.classList.remove("hidden");

  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioCtx();
    const source = audioCtx.createMediaStreamSource(stream);
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 256;
    source.connect(analyser);
    const data = new Uint8Array(analyser.frequencyBinCount);

    const tick = () => {
      analyser.getByteTimeDomainData(data);
      let peak = 0;
      for (let i = 0; i < data.length; i++) {
        const v = Math.abs(data[i] - 128) / 128;
        if (v > peak) peak = v;
      }
      fill.style.width = `${Math.min(100, Math.round(peak * 220))}%`;
      micAnimFrame = requestAnimationFrame(tick);
    };
    tick();
  } catch (_) {}
}

function cleanupMicCapture() {
  const btn = document.getElementById("recordBtn");
  btn.textContent = "Start Recording";
  btn.classList.remove("recording");
  document.getElementById("micMeter").classList.add("hidden");
  document.getElementById("micMeterFill").style.width = "0%";

  if (recTimerHandle) {
    clearInterval(recTimerHandle);
    recTimerHandle = null;
  }
  if (micAnimFrame) {
    cancelAnimationFrame(micAnimFrame);
    micAnimFrame = null;
  }
  if (audioCtx) {
    audioCtx.close().catch(() => {});
    audioCtx = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
}

function onUploadSelected() {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    stopRecording();
  }
  const file = document.getElementById("audioUpload").files[0];
  const hint = document.getElementById("selectedFileHint");
  document.getElementById("recHint").textContent = "";
  document.getElementById("recTimer").textContent = "00:00";

  if (!file) {
    selectedAudioFile = null;
    hint.textContent = "";
    setAudioPreview(null);
    setStepState("1", "active", "Ready");
    return;
  }

  selectedAudioFile = file;
  hint.textContent = `${file.name} (${formatSize(file.size)})`;
  setAudioPreview(file);
  setStepState("1", "active", "Audio Ready");
  document.getElementById("statusMsg").textContent = "";
}

function resetAll() {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    stopRecording();
  }
  currentResult = null;
  selectedAudioFile = null;
  document.getElementById("audioUpload").value = "";
  document.getElementById("selectedFileHint").textContent = "";
  document.getElementById("recHint").textContent = "";
  document.getElementById("recTimer").textContent = "00:00";
  document.getElementById("statusMsg").textContent = "";
  setAudioPreview(null);

  document.getElementById("transcriptWrap").classList.add("hidden");
  document.getElementById("transcriptList").innerHTML = "";
  document.getElementById("reportPlaceholder").classList.remove("hidden");
  document.getElementById("reportPanel").classList.add("hidden");

  setStepState("1", "active", "Ready");
  setStepState("2", "pending", "Pending");
}

async function runAnalysis() {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    document.getElementById("statusMsg").textContent = "Stop recording first before analyzing.";
    return;
  }

  const file = selectedAudioFile || document.getElementById("audioUpload").files[0];
  const msg = document.getElementById("statusMsg");
  const btn = document.getElementById("analyzeBtn");

  if (!file) {
    msg.textContent = "Record or upload audio first.";
    return;
  }

  btn.disabled = true;
  currentResult = null;
  document.getElementById("transcriptWrap").classList.add("hidden");
  document.getElementById("reportPlaceholder").classList.add("hidden");
  document.getElementById("reportPanel").classList.add("hidden");
  setStepState("1", "running", "Transcribing...");
  setStepState("2", "pending", "Queued");

  const missingCloudKeys =
    cachedServerHealth &&
    cachedServerHealth.asr_default === "faster_whisper" &&
    cachedServerHealth.optional_keys_configured &&
    !cachedServerHealth.optional_keys_configured.groq &&
    !cachedServerHealth.optional_keys_configured.openai &&
    !cachedServerHealth.optional_keys_configured.gemini;

  analyzePhaseLabel = missingCloudKeys
    ? "CPU transcription (add OPENAI_API_KEY in Render Environment for fast Groq AI)"
    : "Processing audio...";
  const analyzeStart = Date.now();
  const updateAnalyzeClock = () => {
    msg.textContent = `${analyzePhaseLabel} (${formatClock((Date.now() - analyzeStart) / 1000)})`;
  };
  updateAnalyzeClock();
  if (analyzeTimerHandle) clearInterval(analyzeTimerHandle);
  analyzeTimerHandle = setInterval(updateAnalyzeClock, 1000);

  try {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("language", document.getElementById("languageSelect").value);
    fd.append("persist", "false");
    fd.append("seed_simulated_history", "false");

    const res = await fetch("/api/analyze/stream", { method: "POST", body: fd });
    if (!res.ok) {
      let detail = "Analysis failed";
      try {
        const errJson = await res.json();
        detail = errJson.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalResult = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        const ev = JSON.parse(trimmed);
        if (ev.type === "heartbeat") continue;
        if (ev.type === "error") throw new Error(ev.detail || "Pipeline error");
        if (ev.type === "result") finalResult = ev.payload;
        else if (ev.type === "stage") handleStageEvent(ev);
      }
    }

    if (buffer.trim()) {
      const ev = JSON.parse(buffer.trim());
      if (ev.type === "error") throw new Error(ev.detail || "Pipeline error");
      if (ev.type === "result") finalResult = ev.payload;
      else if (ev.type === "stage") handleStageEvent(ev);
    }

    if (!finalResult) throw new Error("Analysis timed out or returned no report.");

    currentResult = finalResult;
    renderReport(finalResult);
    msg.textContent = `Done in ${finalResult.telemetry.total_end_to_end_s}s`;
  } catch (err) {
    setStepState("1", "error", "Error");
    setStepState("2", "error", "Failed");
    document.getElementById("reportPlaceholder").classList.remove("hidden");
    msg.textContent = `Error: ${err.message}`;
  } finally {
    if (analyzeTimerHandle) {
      clearInterval(analyzeTimerHandle);
      analyzeTimerHandle = null;
    }
    btn.disabled = false;
  }
}

function handleStageEvent(ev) {
  const s = ev.stage;

  if (ev.status === "running") {
    if (s === "1c") analyzePhaseLabel = "Transcribing audio...";
    else if (s === "3" || s === "2_4") {
      analyzePhaseLabel = "Analyzing questions with AI...";
      setStepState("2", "running", "Analyzing...");
    } else if (s === "5") {
      analyzePhaseLabel = "Generating instant feedback...";
      setStepState("2", "running", "Generating Feedback...");
    }
    return;
  }

  if (ev.status === "completed" && s === "1d" && ev.data) {
    setStepState("1", "done", "Done");
    renderTranscript(ev.data);
  }
}

function renderTranscript(t) {
  document.getElementById("transcriptWrap").classList.remove("hidden");
  document.getElementById("langTag").textContent = `${t.detected_language.toUpperCase()} · ${t.segments.length} turns`;

  const listEl = document.getElementById("transcriptList");
  listEl.innerHTML = "";
  t.segments.forEach((seg) => {
    const div = document.createElement("div");
    div.className = `seg-item ${seg.confidence_flag !== "clear" ? "unclear" : ""}`;
    div.id = `transcriptList-${seg.segment_id}`;
    const spkPill = seg.speaker === "Sales Rep" ? "pill-info" : (seg.speaker === "Retailer" ? "pill-green" : "pill-amber");
    const spkLabel = seg.speaker === "Retailer" ? "Customer" : (seg.speaker === "Sales Rep" ? "Rep" : "Speaker");
    div.innerHTML = `
      <div class="seg-top">
        <span class="pill ${spkPill}">${esc(spkLabel)}</span>
        <span class="seg-id">${esc(seg.segment_id)} · ${esc(seg.timestamp_label)}</span>
      </div>
      <div class="seg-text">${esc(seg.text)}</div>
    `;
    div.addEventListener("click", () => jumpToSegment(seg.segment_id, seg.start));
    listEl.appendChild(div);
  });
}

function renderReport(data) {
  setStepState("1", "done", "Done");
  renderTranscript(data.transcript);

  const chk = data.checklist;
  const coach = data.coaching;
  const tel = data.telemetry;

  const ans = chk.counts.covered_and_answered || 0;
  const inc = chk.counts.discussed_but_incomplete || 0;
  const mis = chk.counts.missed_not_covered || 0;
  const total = chk.applicable_items || chk.total_items || 0;
  const pct = total ? Math.round((ans / total) * 100) : 0;

  setStepState("2", "done", `Feedback Ready (${formatClock(tel.total_end_to_end_s)})`);
  document.getElementById("reportPlaceholder").classList.add("hidden");
  document.getElementById("reportPanel").classList.remove("hidden");

  document.getElementById("answeredRatioText").textContent = `${ans} / ${total}`;
  document.getElementById("answeredProgressFill").style.width = `${pct}%`;
  document.getElementById("missedRatioText").textContent = `${mis} / ${total}`;

  const incRow = document.getElementById("incompleteRow");
  if (inc > 0) {
    incRow.classList.remove("hidden");
    document.getElementById("incompleteRatioText").textContent = `${inc} / ${total}`;
  } else {
    incRow.classList.add("hidden");
  }

  const score = Math.max(0, Math.min(100, Math.round(chk.visit_score_pct)));
  const arcLen = 219.91;
  const arc = document.getElementById("gaugeArc");
  arc.setAttribute("stroke-dashoffset", (arcLen * (1 - score / 100)).toFixed(2));
  arc.setAttribute("stroke", score >= 75 ? "#10b981" : (score >= 50 ? "#f59e0b" : "#ef4444"));
  document.getElementById("gaugeText").textContent = `${score}%`;

  // Instant Feedback card
  const recs = coach.recommendations || [];
  document.getElementById("feedbackReadyHead").textContent = `⚡ Feedback Ready (${formatClock(tel.total_end_to_end_s)})`;

  const missedEl = document.getElementById("fbMissedList");
  if (recs.length) {
    missedEl.innerHTML = recs.slice(0, 4).map((r) => `<li>${esc(r.target_item_name)}</li>`).join("");
  } else {
    missedEl.innerHTML = `<li style="color:var(--green); list-style:none;">All questions answered</li>`;
  }

  document.getElementById("fbNextQuestion").textContent = recs.length
    ? recs[0].suggested_script
    : `"All key questions were covered."`;
  document.getElementById("fbSuggestedAction").textContent = coach.immediate_next_step;

  // Questions breakdown
  document.getElementById("questionsHeadTitle").textContent = `Pre-Decided Questions (${chk.items.length})`;
  document.getElementById("questionsCountPill").textContent = `${ans} Answered · ${mis} Missed`;
  document.getElementById("questionsReportList").innerHTML = chk.items.map((it, idx) => {
    let iconCls = "chk-icon-na";
    let iconTxt = "—";
    if (it.status === "covered_and_answered") { iconCls = "chk-icon-covered"; iconTxt = "✓"; }
    else if (it.status === "discussed_but_incomplete") { iconCls = "chk-icon-incomplete"; iconTxt = "◐"; }
    else if (it.status === "missed_not_covered") { iconCls = "chk-icon-missed"; iconTxt = "✕"; }

    const prioCls = it.priority === "high" ? "pill-red" : (it.priority === "medium" ? "pill-amber" : "pill-neutral");
    return `
      <div class="chk-guide-row">
        <div class="chk-guide-main">
          <span class="chk-icon ${iconCls}">${iconTxt}</span>
          <div>
            <div class="chk-guide-title">${idx + 1}. ${esc(it.item_name)}</div>
            <div class="chk-guide-sub">${esc(it.finding_summary)}</div>
            <div>${renderEvidenceChips(it.evidence)}</div>
          </div>
        </div>
        <span class="pill ${prioCls}">${esc(it.priority)}</span>
      </div>
    `;
  }).join("");

  document.getElementById("rawJsonPre").textContent = JSON.stringify(data, null, 2);
}

function jumpToSegment(segId, startSec) {
  document.querySelectorAll(".seg-item").forEach((el) => el.classList.remove("highlighted"));
  const target = document.getElementById(`transcriptList-${segId}`);
  if (target) {
    target.classList.add("highlighted");
    target.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  const player = document.getElementById("audioPlayer");
  if (player && player.src && !Number.isNaN(startSec)) {
    player.currentTime = startSec;
    player.play().catch(() => {});
  }
}

function renderEvidenceChips(anchors) {
  if (!anchors || !anchors.length) return "";
  return anchors.map((a) => {
    const startSec = parseFloat((a.timestamp_range || "0:0").split("-")[0].split(":").reduce((acc, v) => acc * 60 + parseFloat(v), 0));
    return `<button type="button" class="ev-chip" onclick="jumpToSegment('${esc(a.segment_id)}', ${startSec || 0})">
      <strong>[${esc(a.segment_id)} ${esc(a.timestamp_range)}]</strong>
      <span>"${esc(a.quote.slice(0, 95))}${a.quote.length > 95 ? "..." : ""}"</span>
    </button>`;
  }).join("");
}

function downloadJson() {
  if (!currentResult) return;
  const blob = new Blob([JSON.stringify(currentResult, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `report_${currentResult.visit_id}.json`;
  a.click();
}

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

window.jumpToSegment = jumpToSegment;
window.addEventListener("DOMContentLoaded", init);
