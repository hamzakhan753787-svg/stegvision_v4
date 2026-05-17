/* Shared site utilities and API status polling. */

window.API = (function () {
  const override = new URLSearchParams(location.search).get("api");
  if (override) return override;

  const localPage = location.protocol === "file:"
    || location.hostname === "localhost"
    || location.hostname === "127.0.0.1";
  if (localPage) return "http://localhost:5000";

  if (location.hostname) {
    return `${location.protocol}//${location.hostname}`;
  }

  return "https://stegovision.com";
})();

(function markActiveNav() {
  const page = location.pathname.split("/").pop() || "index.html";
  document.querySelectorAll(".nav-links a").forEach((link) => {
    const href = link.getAttribute("href") || "";
    if (href === page || (page === "index.html" && href === "./")) {
      link.classList.add("active");
    }
  });
})();

document.addEventListener("DOMContentLoaded", () => {
  const btn = document.querySelector(".hamburger") || document.querySelector(".nav-hamburger");
  const links = document.querySelector(".nav-links");
  if (!btn || !links) return;

  btn.addEventListener("click", (event) => {
    event.stopPropagation();
    links.classList.toggle("open");
  });
  document.addEventListener("click", () => links.classList.remove("open"));
});

const statusDot = document.getElementById("api-status-dot");
const statusText = document.getElementById("api-status-text");

function imageStatus(meta) {
  if (meta?.mode === "production") {
    const backend = meta.name || "CNN-Transformer Image Ensemble";
    const provider = Array.isArray(meta.providers) && meta.providers.length
      ? ` via ${meta.providers[0]}`
      : "";
    return `${backend}${provider}`;
  }
  return "image model not loaded";
}

function audioStatus(meta) {
  if (meta?.mode === "production") return meta.name || "Audio CNN Forensic Ensemble";
  if (meta?.mode === "fallback") return meta.name || "audio forensic fallback";
  return "audio not loaded";
}

async function pollAPIStatus() {
  try {
    const response = await fetch(`${window.API}/health`, {
      signal: AbortSignal.timeout(6000),
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();

    if (statusDot) statusDot.className = "api-dot online";
    if (statusText) {
      statusText.textContent =
        `API ONLINE | ${imageStatus(data.image_meta)} | ${audioStatus(data.audio_meta)} | ${data.device}`;
      statusText.style.color = "var(--a)";
    }
  } catch {
    if (statusDot) statusDot.className = "api-dot offline";
    if (statusText) {
      statusText.textContent = "API OFFLINE | Check window.API in website/js/app.js";
      statusText.style.color = "var(--red)";
    }
  }
}

pollAPIStatus();
setInterval(pollAPIStatus, 30000);

function fmtBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1048576) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1048576).toFixed(1)} MB`;
}

function fmtMs(ms) {
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
}

function mediaTypeOf(name) {
  const ext = name.split(".").pop().toLowerCase();
  if (["jpg", "jpeg", "png", "bmp", "webp", "gif", "tiff"].includes(ext)) return "image";
  if (["wav", "mp3", "flac", "ogg", "aac", "m4a"].includes(ext)) return "audio";
  if (["mp4", "avi", "mov", "mkv", "webm", "flv"].includes(ext)) return "video";
  return "unknown";
}

window.fmtBytes = fmtBytes;
window.fmtMs = fmtMs;
window.mediaTypeOf = mediaTypeOf;
