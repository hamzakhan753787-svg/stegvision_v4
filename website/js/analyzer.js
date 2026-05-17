/* Live analyzer logic. Every scan result comes from the Flask API. */

let _file = null;
let _dataURL = null;
let _result = null;
const HIST = "sv_scan_history";

const SCAN_MSGS = [
  "Uploading file to CNN-Transformer engine...",
  "Preparing media-specific forensic features...",
  "Running transformer, CNN, and evidence engines...",
  "Sampling 24 video frames when needed...",
  "Fusing probability and reliability scores...",
  "Building multisteganalysis report...",
];

const $ = (id) => document.getElementById(id);
function show(id) { const el = $(id); if (el) el.style.display = "block"; }
function hide(id) { const el = $(id); if (el) el.style.display = "none"; }
function pct(value) { return `${((value ?? 0) * 100).toFixed(1)}%`; }
function dash(value, digits = 3) { return value == null ? "-" : Number(value).toFixed(digits); }

function initDrop() {
  const zone = $("drop-zone");
  const input = $("file-inp");
  if (!zone || !input) return;

  zone.addEventListener("click", () => input.click());
  input.addEventListener("change", (event) => {
    if (event.target.files[0]) onFile(event.target.files[0]);
  });
  zone.addEventListener("dragover", (event) => {
    event.preventDefault();
    zone.classList.add("over");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", (event) => {
    event.preventDefault();
    zone.classList.remove("over");
    if (event.dataTransfer.files[0]) onFile(event.dataTransfer.files[0]);
  });
}

function onFile(file) {
  _file = file;
  const mt = mediaTypeOf(file.name);
  const reader = new FileReader();

  reader.onload = (event) => {
    _dataURL = event.target.result;

    const prev = $("prev-img");
    if (prev) {
      if (mt === "image") {
        prev.src = _dataURL;
        prev.style.display = "block";
      } else {
        prev.style.display = "none";
      }
    }

    if ($("prev-name")) $("prev-name").textContent = file.name;
    if ($("prev-size")) $("prev-size").textContent = fmtBytes(file.size);
    if ($("prev-type")) {
      $("prev-type").textContent = mt.toUpperCase();
      $("prev-type").className = `media-badge media-${mt}`;
    }

    show("prev-wrap");
    show("scan-btn");
    hide("err-box");
    hide("warn-api");
    setState("idle");
    const btn = $("scan-btn");
    if (btn) {
      btn.disabled = false;
      btn.textContent = "RUN FORENSIC SCAN";
    }
  };

  reader.readAsDataURL(file);
}

function setState(state) {
  ["idle", "scanning", "result"].forEach((name) => {
    const el = $(`state-${name}`);
    if (el) el.style.display = name === state ? "block" : "none";
  });
}

async function runScan() {
  if (!_file) return;

  if (window.API.includes("YOUR_USERNAME")) {
    showError("API URL not configured. Set window.API in website/js/app.js first.");
    return;
  }

  const btn = $("scan-btn");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "SCANNING...";
  }
  setState("scanning");

  let msgIndex = 0;
  const msg = $("scan-msg");
  const interval = setInterval(() => {
    if (msg) msg.textContent = SCAN_MSGS[msgIndex++ % SCAN_MSGS.length];
  }, 700);

  try {
    const form = new FormData();
    form.append("file", _file);

    const response = await fetch(`${window.API}/predict`, {
      method: "POST",
      body: form,
    });
    const data = await response.json();
    clearInterval(interval);

    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);

    _result = { ...data, _filename: _file.name, _ts: new Date().toISOString() };
    renderResult(data);
    saveHistory(_result);
  } catch (error) {
    clearInterval(interval);
    setState("idle");
    showError(`Scan failed: ${error.message}`);
    if (btn) {
      btn.disabled = false;
      btn.textContent = "RUN FORENSIC SCAN";
    }
  }
}

function renderResult(data) {
  setState("result");

  const mt = (data.media_type || data.file_info?.media_type || "image").toLowerCase();
  const isStego = data.prediction === "Stego";
  const pS = data.probabilities?.stego ?? 0;
  const pC = data.probabilities?.clean ?? (1 - pS);
  const conf = data.confidence ?? Math.max(pS, pC);

  const verdict = $("verdict");
  if (verdict) verdict.className = `verdict-box ${isStego ? "stego" : "clean"}`;
  if ($("v-icon")) $("v-icon").textContent = isStego ? "!" : "OK";
  if ($("v-label")) $("v-label").textContent = isStego ? "Steganography Detected" : "No Hidden Data Found";
  if ($("v-sub")) $("v-sub").textContent = `Confidence: ${pct(conf)} | ${mt.toUpperCase()} | ${resultContext(data, mt)} | ${fmtMs(data.inference_ms || 0)}`;

  setTimeout(() => {
    if ($("bar-clean")) $("bar-clean").style.width = `${Math.round(pC * 100)}%`;
    if ($("bar-stego")) $("bar-stego").style.width = `${Math.round(pS * 100)}%`;
  }, 80);
  if ($("pct-clean")) $("pct-clean").textContent = `${Math.round(pC * 100)}%`;
  if ($("pct-stego")) $("pct-stego").textContent = `${Math.round(pS * 100)}%`;

  renderMetrics(data, mt);
  renderEnginePanel(data, mt);

  if (mt === "image") {
    show("canvas-row");
    hide("video-chart-row");
    hide("audio-info-row");
    if (_dataURL) {
      drawLSB(isStego);
      drawFreq(isStego);
    }
  } else if (mt === "video" && data.video_analysis?.frame_probs) {
    hide("canvas-row");
    show("video-chart-row");
    hide("audio-info-row");
    drawFrameChart(data.video_analysis.frame_probs);
  } else if (mt === "audio") {
    hide("canvas-row");
    hide("video-chart-row");
    show("audio-info-row");
    renderAudioInfo(data);
  } else {
    hide("canvas-row");
    hide("video-chart-row");
    hide("audio-info-row");
  }

  renderFindings(data, isStego, mt, conf);
  if ($("tech-summary")) $("tech-summary").textContent = buildSummary(data, isStego, mt, conf);
}

function renderMetrics(data, mt) {
  const ia = data.image_stats || {};
  const aa = data.audio_stats || {};
  const va = data.video_analysis || {};

  if (mt === "image") {
    setMetric(1, dash(ia.lsb_entropy), "LSB Entropy");
    setMetric(2, (ia.reliability || "-").toUpperCase(), "Reliability");
  } else if (mt === "video") {
    setMetric(1, va.frames_sampled ?? "-", "Frames");
    setMetric(2, va.p90_stego_prob != null ? pct(va.p90_stego_prob) : pct(va.max_stego_prob), "P90 P(Stego)");
  } else {
    setMetric(1, dash(aa.lsb_entropy), "LSB Entropy");
    setMetric(2, aa.forensic_score != null ? pct(aa.forensic_score) : dash(aa.lsb_transition_rate), "Forensic Score");
  }
  setMetric(3, fmtMs(data.inference_ms || 0), "Latency");
}

function resultContext(data, mt) {
  if (mt === "image") {
    const stats = data.image_stats || {};
    return `ENGINE ${(stats.decision_engine || "ensemble").toUpperCase()}`;
  }
  if (mt === "video") {
    const va = data.video_analysis || {};
    return `${va.frames_sampled ?? 0} FRAMES`;
  }
  const aa = data.audio_stats || {};
  return (aa.method || "AUDIO CNN").toUpperCase();
}

function setMetric(index, value, label) {
  if ($(`m${index}-val`)) $(`m${index}-val`).textContent = value;
  if ($(`m${index}-lbl`)) $(`m${index}-lbl`).textContent = label;
}

function engineClass(value) {
  if ((value ?? 0) >= 0.5) return "danger";
  return "ok";
}

function renderEnginePanel(data, mt) {
  const panel = $("engine-panel");
  if (!panel) return;

  const mp = data.model_probabilities || {};
  const engines = [];

  if (mt === "image") {
    engines.push(["Transformer", mp.stegformer_stego]);
    engines.push(["Spatial LSB", mp.spatial_lsb_stego]);
    engines.push(["JPEG Frequency", mp.jpeg_frequency_stego]);
    engines.push(["Texture Support", mp.texture_support]);
  } else if (mt === "video") {
    const va = data.video_analysis || {};
    engines.push(["Mean Frame", va.mean_stego_prob]);
    engines.push(["P90 Frame", va.p90_stego_prob]);
    engines.push(["Max Frame", va.max_stego_prob]);
    engines.push(["Temporal Artifact", va.temporal_artifact_score]);
  } else if (mt === "audio") {
    const aa = data.audio_stats || {};
    engines.push(["Audio CNN", mp.audio_net_stego ?? aa.neural_stego_score]);
    engines.push(["Forensic Score", mp.audio_forensic_stego ?? aa.forensic_score]);
    engines.push(["LSB Entropy", aa.lsb_entropy]);
    engines.push(["Pair Balance", aa.forensic_components?.pair_balance]);
  }

  panel.innerHTML = engines.map(([name, raw]) => {
    const value = Number(raw ?? 0);
    const cls = engineClass(value);
    return `
      <div class="engine-card ${cls}">
        <div class="engine-name">${name}</div>
        <div class="engine-val">${pct(value)}</div>
        <div class="engine-track"><div class="engine-fill ${cls}" style="width:${Math.round(value * 100)}%"></div></div>
      </div>`;
  }).join("");
}

function drawLSB(isStego) {
  const canvas = $("c-lsb");
  if (!canvas || !_dataURL) return;
  const ctx = canvas.getContext("2d");
  const img = new Image();
  img.onload = () => {
    const tmp = document.createElement("canvas");
    tmp.width = canvas.width;
    tmp.height = canvas.height;
    tmp.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
    const px = tmp.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
    const out = new Uint8ClampedArray(canvas.width * canvas.height * 4);
    for (let i = 0; i < canvas.width * canvas.height; i++) {
      const bit = (px[i * 4] & 1) * 255;
      out[i * 4] = isStego && bit ? 210 : bit ? 60 : 16;
      out[i * 4 + 1] = !isStego && bit ? 190 : bit ? 40 : 16;
      out[i * 4 + 2] = 32;
      out[i * 4 + 3] = 255;
    }
    ctx.putImageData(new ImageData(out, canvas.width, canvas.height), 0, 0);
  };
  img.src = _dataURL;
}

function drawFreq(isStego) {
  const canvas = $("c-freq");
  if (!canvas || !_dataURL) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const img = new Image();
  img.onload = () => {
    const tmp = document.createElement("canvas");
    tmp.width = W;
    tmp.height = H;
    const tctx = tmp.getContext("2d");
    tctx.drawImage(img, 0, 0, W, H);
    const px = tctx.getImageData(0, 0, W, H).data;
    const gray = new Float32Array(W * H);
    for (let i = 0; i < W * H; i++) {
      const j = i * 4;
      gray[i] = 0.299 * px[j] + 0.587 * px[j + 1] + 0.114 * px[j + 2];
    }

    const bars = 56;
    const vals = new Array(bars).fill(0);
    const counts = new Array(bars).fill(0);
    for (let y = 1; y < H; y++) {
      for (let x = 1; x < W; x++) {
        const idx = y * W + x;
        const gx = Math.abs(gray[idx] - gray[idx - 1]);
        const gy = Math.abs(gray[idx] - gray[idx - W]);
        const b = Math.min(bars - 1, Math.floor((x / W) * bars));
        vals[b] += gx + gy;
        counts[b] += 1;
      }
    }
    const maxVal = Math.max(...vals.map((v, i) => v / Math.max(counts[i], 1)), 1);
    ctx.fillStyle = "#090d18";
    ctx.fillRect(0, 0, W, H);
    vals.forEach((v, i) => {
      const energy = v / Math.max(counts[i], 1) / maxVal;
      const taper = Math.exp(-(i / bars) * 1.8);
      const h = Math.max(2, H * (0.08 + 0.80 * energy * taper));
      ctx.fillStyle = isStego ? "rgba(255,71,87,.85)" : "rgba(181,255,71,.65)";
      ctx.fillRect(i * (W / bars) + 1, H - h, W / bars - 2, h);
    });
  };
  img.src = _dataURL;
}

function drawFrameChart(probs) {
  const canvas = $("c-frames");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.fillStyle = "#090d18";
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = "rgba(255,198,0,.5)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(0, H * 0.5);
  ctx.lineTo(W, H * 0.5);
  ctx.stroke();
  ctx.setLineDash([]);

  const bw = W / probs.length;
  probs.forEach((p, i) => {
    ctx.fillStyle = p >= 0.5 ? "rgba(255,71,87,.85)" : "rgba(181,255,71,.5)";
    ctx.fillRect(i * bw + 1, H - p * H, bw - 2, p * H);
  });
}

function renderAudioInfo(data) {
  const box = $("audio-info-box");
  if (!box) return;
  const aa = data.audio_stats || {};
  box.innerHTML = `
    <div class="stat-row"><span class="stat-k">Method</span><span class="stat-v">${aa.method || "Audio CNN forensic ensemble"}</span></div>
    <div class="stat-row"><span class="stat-k">Duration</span><span class="stat-v">${aa.duration_sec ?? "-"} s</span></div>
    <div class="stat-row"><span class="stat-k">LSB Mean</span><span class="stat-v">${dash(aa.lsb_mean, 4)}</span></div>
    <div class="stat-row"><span class="stat-k">LSB Entropy</span><span class="stat-v">${dash(aa.lsb_entropy, 4)}</span></div>
    <div class="stat-row"><span class="stat-k">LSB Change Rate</span><span class="stat-v">${dash(aa.lsb_transition_rate, 4)}</span></div>
    <div class="stat-row"><span class="stat-k">Residual Energy</span><span class="stat-v">${dash(aa.residual_energy, 6)}</span></div>
    <div class="stat-row"><span class="stat-k">Pair Imbalance</span><span class="stat-v">${dash(aa.sample_pair_imbalance, 4)}</span></div>
    <div class="stat-row"><span class="stat-k">Spectral Flatness</span><span class="stat-v">${dash(aa.spectral_flatness, 4)}</span></div>
    <div class="stat-row"><span class="stat-k">Phase Instability</span><span class="stat-v">${dash(aa.phase_instability, 4)}</span></div>
    <div class="stat-row"><span class="stat-k">Forensic Score</span><span class="stat-v">${pct(aa.forensic_score)}</span></div>
    ${aa.note ? `<div class="stat-note">${aa.note}</div>` : ""}
  `;
}

function renderFindings(data, isStego, mt, conf) {
  const list = $("findings-list");
  if (!list) return;
  list.innerHTML = "";

  const ia = data.image_stats || {};
  const aa = data.audio_stats || {};
  const va = data.video_analysis || {};
  let findings = [];

  if (mt === "image") {
    const mp = data.model_probabilities || {};
    const spatial = ia.spatial_lsb || {};
    const freq = ia.jpeg_frequency || {};
    const tex = ia.texture || {};
    findings = [
      {
        sev: isStego ? "danger" : "ok",
        title: "CNN-Transformer Image Score",
        body: `Final P(Stego)=${pct(data.probabilities?.stego)}. Transformer=${pct(mp.stegformer_stego)}, spatial LSB=${pct(mp.spatial_lsb_stego)}, JPEG frequency=${pct(mp.jpeg_frequency_stego)}, texture=${pct(mp.texture_support)}.`,
      },
      {
        sev: spatial.spatial_lsb_score >= 0.5 ? "warn" : "ok",
        title: "Spatial LSB Evidence",
        body: `${spatial.reason || "No spatial LSB details returned."} LSB entropy=${dash(ia.lsb_entropy)}.`,
      },
      {
        sev: freq.frequency_score >= 0.5 ? "warn" : "ok",
        title: "Frequency And Residual Evidence",
        body: `${freq.reason || "No frequency details returned."} Residual texture score=${pct(tex.texture_score)}. Reliability=${ia.reliability || "low"}.`,
      },
    ];
  } else if (mt === "video") {
    findings = [
      {
        sev: isStego ? "danger" : "ok",
        title: "Frame-level Analysis",
        body: `Sampled ${va.frames_sampled ?? 24} frames. Mean=${pct(va.mean_stego_prob)}, P90=${pct(va.p90_stego_prob)}, Max=${pct(va.max_stego_prob)} at frame ${va.most_suspicious_frame ?? "?"} (${va.most_suspicious_time_sec ?? "?"}s).`,
      },
      {
        sev: isStego ? "warn" : "ok",
        title: "Video Decision Rule",
        body: `${va.decision_reason || "No decision reason returned."} Suspicious-frame ratio=${pct(va.suspicious_frame_ratio)}, temporal artifact=${pct(va.temporal_artifact_score)}, support P90=${pct(va.support_p90)}. Engines=${JSON.stringify(va.engine_counts || {})}.`,
      },
    ];
  } else {
    findings = [
      {
        sev: isStego ? "danger" : "ok",
        title: "Audio Forensic Features",
        body: `LSB mean=${dash(aa.lsb_mean, 4)}, entropy=${dash(aa.lsb_entropy, 4)}, change rate=${dash(aa.lsb_transition_rate, 4)}, pair imbalance=${dash(aa.sample_pair_imbalance, 4)}, spectral flatness=${dash(aa.spectral_flatness, 4)}, phase instability=${dash(aa.phase_instability, 4)}, forensic score=${pct(aa.forensic_score)}.`,
      },
      {
        sev: aa.method === "pcm_lsb_fallback" ? "warn" : "ok",
        title: aa.method === "pcm_lsb_fallback" ? "Audio Forensic Fallback" : "Audio CNN Model",
        body: aa.note || "The trained audio CNN and forensic gate produced this probability score.",
      },
    ];
  }

  findings.forEach((item) => {
    const div = document.createElement("div");
    div.className = "finding";
    div.innerHTML = `
      <div class="finding-head">
        <span class="badge badge-${item.sev === "danger" ? "danger" : item.sev === "warn" ? "warn" : "ok"}">
          ${item.sev === "danger" ? "HIGH" : item.sev === "warn" ? "CHECK" : "CLEAN"}
        </span>
        <strong>${item.title}</strong>
      </div>
      <p>${item.body}</p>`;
    list.appendChild(div);
  });
}

function buildSummary(data, isStego, mt, conf) {
  const pS = data.probabilities?.stego ?? 0;
  if (mt === "image") {
    const mp = data.model_probabilities || {};
    return isStego
      ? `CNN-Transformer image analysis classifies this file as suspicious with ${pct(conf)} confidence. Transformer=${pct(mp.stegformer_stego)}, spatial LSB=${pct(mp.spatial_lsb_stego)}, JPEG frequency=${pct(mp.jpeg_frequency_stego)}.`
      : `CNN-Transformer image analysis classifies this file as clean with ${pct(conf)} confidence. Transformer=${pct(mp.stegformer_stego)}, spatial LSB=${pct(mp.spatial_lsb_stego)}, JPEG frequency=${pct(mp.jpeg_frequency_stego)}.`;
  }
  if (mt === "video") {
    const va = data.video_analysis || {};
    return `Video analysis sampled ${va.frames_sampled ?? 24} frames. Mean P(Stego)=${pct(va.mean_stego_prob)}, P90=${pct(va.p90_stego_prob)}, Max=${pct(va.max_stego_prob)}, temporal artifact=${pct(va.temporal_artifact_score)}. Decision: ${va.decision_reason || data.prediction}.`;
  }
  const aa = data.audio_stats || {};
  return isStego
    ? `Audio CNN analysis classified this file as suspicious with ${pct(conf)} confidence. Method: ${aa.method || "Audio CNN forensic ensemble"}.`
    : `Audio CNN analysis classified this file as clean with ${pct(conf)} confidence. Method: ${aa.method || "Audio CNN forensic ensemble"}.`;
}

function saveHistory(result) {
  const history = JSON.parse(sessionStorage.getItem(HIST) || "[]");
  history.unshift({
    label: result.prediction,
    conf: result.confidence,
    filename: result._filename,
    media: result.media_type,
    pStego: result.probabilities?.stego ?? 0,
    thumb: result.media_type === "image" ? _dataURL : null,
    ts: result._ts,
  });
  sessionStorage.setItem(HIST, JSON.stringify(history.slice(0, 10)));
  renderHistory();
}

function renderHistory() {
  const wrap = $("history-wrap");
  const list = $("history-list");
  if (!wrap || !list) return;
  const history = JSON.parse(sessionStorage.getItem(HIST) || "[]");
  if (!history.length) {
    wrap.style.display = "none";
    return;
  }
  wrap.style.display = "block";
  list.innerHTML = "";
  history.forEach((item) => {
    const div = document.createElement("div");
    div.className = "hist-item";
    const thumb = item.thumb
      ? `<img class="hist-thumb" src="${item.thumb}" alt="">`
      : `<div class="hist-icon hist-icon-${item.media}">${item.media?.[0]?.toUpperCase() ?? "?"}</div>`;
    div.innerHTML = `
      ${thumb}
      <div class="hist-meta">
        <div class="hist-name">${item.filename}</div>
        <div class="hist-type">${(item.media || "").toUpperCase()}</div>
      </div>
      <span class="badge badge-${item.label === "Stego" ? "danger" : "ok"}">${item.label}</span>
      <span class="hist-conf">${Math.round((item.conf ?? 0) * 100)}%</span>`;
    list.appendChild(div);
  });
}

function clearHistory() {
  sessionStorage.removeItem(HIST);
  hide("history-wrap");
}

function resetScan() {
  _file = null;
  _dataURL = null;
  _result = null;
  const input = $("file-inp");
  if (input) input.value = "";
  hide("prev-wrap");
  hide("scan-btn");
  hide("err-box");
  setState("idle");
}

function downloadReport() {
  if (!_result) return;
  const blob = new Blob([JSON.stringify(_result, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `stegvision_report_${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
}

function showError(message) {
  const box = $("err-box");
  if (!box) return;
  box.textContent = message;
  box.style.display = "block";
}

document.addEventListener("DOMContentLoaded", () => {
  initDrop();
  renderHistory();
  if ($("warn-api") && !window.API.includes("YOUR_USERNAME")) hide("warn-api");
  if ($("scan-btn")) $("scan-btn").addEventListener("click", runScan);
  if ($("reset-btn")) $("reset-btn").addEventListener("click", resetScan);
  if ($("download-btn")) $("download-btn").addEventListener("click", downloadReport);
  if ($("clear-hist")) $("clear-hist").addEventListener("click", clearHistory);
});
