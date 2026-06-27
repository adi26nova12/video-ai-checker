const video = document.querySelector("#video");
const canvas = document.querySelector("#canvas");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const fileInput = document.querySelector("#videoFile");
const urlInput = document.querySelector("#reelUrl");
const loadUrl = document.querySelector("#loadUrl");
const statusEl = document.querySelector("#status");
const scoreEl = document.querySelector("#score");
const verdictEl = document.querySelector("#verdict");
const summaryEl = document.querySelector("#summary");
const meterFill = document.querySelector("#meterFill");
const signalEls = {
  flicker: document.querySelector("#flicker"),
  smoothness: document.querySelector("#smoothness"),
  edges: document.querySelector("#edges"),
  banding: document.querySelector("#banding")
};

let activeObjectUrl = null;

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (!file) return;
  if (activeObjectUrl) URL.revokeObjectURL(activeObjectUrl);
  activeObjectUrl = URL.createObjectURL(file);
  loadVideo(activeObjectUrl, "Loaded local video. Preparing frame analysis...");
});

loadUrl.addEventListener("click", () => {
  const url = urlInput.value.trim();
  if (!url) {
    setStatus("Paste a Reel URL or a direct video URL first.");
    return;
  }

  if (/instagram\.com\/(reel|p|tv)\//i.test(url)) {
    setStatus("Instagram pages usually block browser frame access. If this does not load, download the Reel and use Upload.");
  }

  loadVideo(url, "Loading URL. Direct MP4 links work best.");
});

video.addEventListener("loadedmetadata", () => {
  if (!Number.isFinite(video.duration) || video.duration <= 0) {
    setStatus("This video loaded, but its duration is unavailable.");
    return;
  }
  analyzeVideo().catch((error) => {
    setStatus(error.message || "Could not analyze this video.");
  });
});

video.addEventListener("error", () => {
  setStatus("The URL could not be played by the browser. Instagram Reel pages often need a downloader or manual upload.");
});

function loadVideo(src, message) {
  resetResult();
  setStatus(message);
  video.removeAttribute("src");
  video.src = src;
  video.load();
}

async function analyzeVideo() {
  setStatus("Sampling frames...");
  const samples = [];
  const sampleCount = Math.min(22, Math.max(8, Math.floor(video.duration * 2)));
  const start = Math.min(0.3, video.duration * 0.05);
  const end = Math.max(start, video.duration - start);

  for (let i = 0; i < sampleCount; i += 1) {
    const t = start + ((end - start) * i) / Math.max(1, sampleCount - 1);
    await seekTo(t);
    samples.push(readFrame());
    setStatus(`Sampling frames... ${i + 1}/${sampleCount}`);
  }

  const metrics = computeMetrics(samples);
  const score = scoreAiLikelihood(metrics);
  renderResult(score, metrics);
}

function seekTo(time) {
  return new Promise((resolve, reject) => {
    const timeout = window.setTimeout(() => reject(new Error("Timed out while seeking through the video.")), 5000);
    const onSeeked = () => {
      window.clearTimeout(timeout);
      video.removeEventListener("seeked", onSeeked);
      resolve();
    };
    video.addEventListener("seeked", onSeeked, { once: true });
    video.currentTime = Math.min(video.duration - 0.05, Math.max(0, time));
  });
}

function readFrame() {
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const gray = new Float32Array(canvas.width * canvas.height);
  const colors = [];
  let total = 0;

  for (let i = 0, p = 0; i < data.length; i += 4, p += 1) {
    const lum = data[i] * 0.299 + data[i + 1] * 0.587 + data[i + 2] * 0.114;
    gray[p] = lum;
    total += lum;
    colors.push(data[i], data[i + 1], data[i + 2]);
  }

  return { gray, colors, mean: total / gray.length };
}

function computeMetrics(samples) {
  const frameDiffs = [];
  const edgeScores = [];
  const textureScores = [];
  const bandingScores = [];

  for (let i = 0; i < samples.length; i += 1) {
    textureScores.push(textureVariance(samples[i].gray));
    edgeScores.push(edgeStrength(samples[i].gray));
    bandingScores.push(colorBanding(samples[i].colors));

    if (i > 0) {
      frameDiffs.push(meanAbsDiff(samples[i - 1].gray, samples[i].gray));
    }
  }

  return {
    flicker: normalizedStdDev(frameDiffs),
    smoothness: 1 - clamp(avg(textureScores) / 42, 0, 1),
    edges: normalizedStdDev(edgeScores),
    banding: avg(bandingScores)
  };
}

function scoreAiLikelihood(metrics) {
  const weighted =
    metrics.flicker * 0.28 +
    metrics.smoothness * 0.28 +
    metrics.edges * 0.24 +
    metrics.banding * 0.2;
  return Math.round(clamp(weighted, 0, 1) * 100);
}

function textureVariance(gray) {
  let total = 0;
  let count = 0;
  for (let y = 1; y < canvas.height - 1; y += 2) {
    for (let x = 1; x < canvas.width - 1; x += 2) {
      const p = y * canvas.width + x;
      const local = Math.abs(gray[p] - gray[p - 1]) + Math.abs(gray[p] - gray[p + 1]) +
        Math.abs(gray[p] - gray[p - canvas.width]) + Math.abs(gray[p] - gray[p + canvas.width]);
      total += local / 4;
      count += 1;
    }
  }
  return total / count;
}

function edgeStrength(gray) {
  let total = 0;
  let count = 0;
  for (let y = 1; y < canvas.height - 1; y += 2) {
    for (let x = 1; x < canvas.width - 1; x += 2) {
      const p = y * canvas.width + x;
      const gx = gray[p + 1] - gray[p - 1];
      const gy = gray[p + canvas.width] - gray[p - canvas.width];
      total += Math.hypot(gx, gy);
      count += 1;
    }
  }
  return total / count;
}

function colorBanding(colors) {
  const buckets = new Set();
  for (let i = 0; i < colors.length; i += 18) {
    buckets.add(`${colors[i] >> 4}-${colors[i + 1] >> 4}-${colors[i + 2] >> 4}`);
  }
  return 1 - clamp(buckets.size / 900, 0, 1);
}

function meanAbsDiff(a, b) {
  let total = 0;
  for (let i = 0; i < a.length; i += 3) {
    total += Math.abs(a[i] - b[i]);
  }
  return total / Math.ceil(a.length / 3);
}

function normalizedStdDev(values) {
  if (values.length < 2) return 0;
  const mean = avg(values);
  const variance = avg(values.map((value) => (value - mean) ** 2));
  return clamp(Math.sqrt(variance) / 18, 0, 1);
}

function avg(values) {
  return values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function renderResult(score, metrics) {
  const isAi = score >= 58;
  const maybe = score >= 42 && score < 58;
  const color = score >= 70 ? "#d75b55" : score >= 42 ? "#e6b64a" : "#2ea66f";

  scoreEl.textContent = `${score}%`;
  verdictEl.textContent = maybe ? "Uncertain / needs review" : isAi ? "Likely AI-generated" : "Likely real or edited footage";
  summaryEl.textContent = buildSummary(score, metrics);
  meterFill.style.width = `${score}%`;
  meterFill.style.background = color;
  document.querySelector(".score-ring").style.borderColor = color;
  signalEls.flicker.textContent = label(metrics.flicker);
  signalEls.smoothness.textContent = label(metrics.smoothness);
  signalEls.edges.textContent = label(metrics.edges);
  signalEls.banding.textContent = label(metrics.banding);
  setStatus("Analysis complete. Treat this as a screening signal, not proof.");
}

function buildSummary(score, metrics) {
  const strongest = Object.entries(metrics).sort((a, b) => b[1] - a[1])[0][0];
  const names = {
    flicker: "frame-to-frame flicker",
    smoothness: "unusually smooth texture",
    edges: "unstable edge detail",
    banding: "compressed or synthetic-looking color bands"
  };
  return `AI likelihood is ${score}%. The strongest signal was ${names[strongest]}.`;
}

function label(value) {
  if (value >= 0.66) return "High";
  if (value >= 0.36) return "Medium";
  return "Low";
}

function resetResult() {
  scoreEl.textContent = "--";
  verdictEl.textContent = "No result yet";
  summaryEl.textContent = "Add a video to start analysis.";
  meterFill.style.width = "0%";
  signalEls.flicker.textContent = "--";
  signalEls.smoothness.textContent = "--";
  signalEls.edges.textContent = "--";
  signalEls.banding.textContent = "--";
}

function setStatus(message) {
  statusEl.textContent = message;
}
