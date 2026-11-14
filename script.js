const video = document.querySelector("#video");
const imagePreview = document.querySelector("#imagePreview");
const IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"];
const fileInput = document.querySelector("#videoFile");
const dropZone = document.querySelector("#dropZone");
const browseBtn = document.querySelector("#browseBtn");
const fileInfo = document.querySelector("#fileInfo");
const examplesContainer = document.querySelector("#examplesContainer");
const urlInput = document.querySelector("#reelUrl");
const loadUrl = document.querySelector("#loadUrl");
const statusEl = document.querySelector("#status");
const scoreEl = document.querySelector("#score");
const verdictEl = document.querySelector("#verdict");
const summaryEl = document.querySelector("#summary");
const meterFill = document.querySelector("#meterFill");
const signalEls = {
  file: document.querySelector("#analyzedFile"),
  probability: document.querySelector("#flicker"),
  confidence: document.querySelector("#smoothness"),
  frames: document.querySelector("#edges"),
  source: document.querySelector("#banding")
};

let activeObjectUrl = null;

const apiBase = window.location.protocol === "file:"
  ? "http://127.0.0.1:8765"
  : "";

// --- Browse Button and Dropzone Click Handlers ---
browseBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  fileInput.click();
});

dropZone.addEventListener("click", (e) => {
  if (e.target !== browseBtn) {
    fileInput.click();
  }
});

dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

// --- Drag & Drop Event Handlers ---
["dragenter", "dragover"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZone.classList.add("drag-active");
  });
});

["dragleave", "dragend"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropZone.classList.remove("drag-active");
  });
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  e.stopPropagation();
  dropZone.classList.remove("drag-active");

  const files = e.dataTransfer?.files;
  if (files && files.length > 0) {
    handleSelectedFile(files[0]);
  }
});

// --- File Input Change ---
fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (!file) return;
  handleSelectedFile(file);
});

function handleSelectedFile(file) {
  const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
  fileInfo.textContent = `Selected: ${file.name} (${sizeMb} MB)`;
  fileInfo.style.display = "inline-block";

  if (activeObjectUrl) URL.revokeObjectURL(activeObjectUrl);
  activeObjectUrl = URL.createObjectURL(file);
  const message = `Loaded ${file.name}. Sending to the model...`;
  if (isImageFile(file.name, file.type)) {
    showImage(activeObjectUrl, message);
  } else {
    loadVideo(activeObjectUrl, message);
  }

  analyzeUploadedFile(file).catch((error) => {
    setStatus(error.message || "Could not analyze this file with the trained model.");
  });
}

function isImageFile(name, mimeType = "") {
  if (mimeType.startsWith("image/")) return true;
  const lower = name.toLowerCase();
  return IMAGE_EXTS.some((ext) => lower.endsWith(ext));
}

function showImage(src, message) {
  resetResult();
  setStatus(message);
  video.pause();
  video.removeAttribute("src");
  video.load();
  video.hidden = true;
  imagePreview.src = src;
  imagePreview.hidden = false;
}

// --- Direct URL Preview ---
loadUrl.addEventListener("click", () => {
  const url = urlInput.value.trim();
  if (!url) {
    setStatus("Paste a direct video URL first.");
    return;
  }
  fileInfo.style.display = "none";
  resetResult();
  loadVideo(url, "URL loaded for preview only. Upload the video file or test a dataset sample to run prediction.");
});

video.addEventListener("error", () => {
  if (video.hidden || !video.getAttribute("src")) return;
  setStatus("The video could not be played by the browser. Try uploading an MP4 or browser-playable file.");
});

function loadVideo(src, message) {
  resetResult();
  setStatus(message);
  imagePreview.hidden = true;
  imagePreview.removeAttribute("src");
  video.hidden = false;
  video.removeAttribute("src");
  video.src = src;
  video.load();
}

// --- Upload Analysis via /api/predict ---
async function analyzeUploadedFile(file) {
  const formData = new FormData();
  formData.append("file", file);

  setStatus(isImageFile(file.name, file.type)
    ? "Running the image model..."
    : "Extracting video frames and running the video model...");

  let response;
  try {
    response = await fetch(`${apiBase}/api/predict`, {
      method: "POST",
      body: formData
    });
  } catch {
    throw new Error("Could not reach prediction server. Run python server.py or double-click start.bat.");
  }

  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.error || "Prediction failed.");
  }

  renderModelResult(result, file.name);
}

// --- Example Videos Loading and Testing ---
async function loadExamples() {
  try {
    const res = await fetch(`${apiBase}/api/examples`);
    if (!res.ok) throw new Error("Failed to fetch examples");
    const data = await res.json();
    renderExamples(data.examples || []);
  } catch (err) {
    examplesContainer.innerHTML = '<span class="loading-examples">Could not load sample list from server.</span>';
  }
}

function renderExamples(examples) {
  if (!examples || examples.length === 0) {
    examplesContainer.innerHTML = '<span class="loading-examples">No dataset samples available.</span>';
    return;
  }

  examplesContainer.innerHTML = "";
  examples.forEach((ex) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `example-chip chip-${ex.category}`;
    btn.innerHTML = `
      <span>${ex.label}</span>
      <span class="chip-tag">${ex.category.toUpperCase()} &middot; ${ex.media_type === "image" ? "IMG" : "VID"}</span>
    `;
    if (ex.in_training) {
      btn.title = "This video was in the model's training data, so its result will look better than on new videos.";
    }
    btn.addEventListener("click", () => testExampleVideo(ex));
    examplesContainer.appendChild(btn);
  });

  const notes = [];
  if (examples.some((ex) => ex.in_training)) {
    notes.push("The video samples were part of the video model's training data, so they show near-perfect scores; expect roughly 75% accuracy on videos it has never seen.");
  }
  if (examples.some((ex) => ex.media_type === "image")) {
    notes.push("The image samples are held-out test images the image model never saw.");
  }
  if (notes.length) {
    const note = document.createElement("p");
    note.className = "examples-note";
    note.textContent = `Note: ${notes.join(" ")}`;
    examplesContainer.appendChild(note);
  }
}

async function testExampleVideo(ex) {
  fileInfo.textContent = `Testing Sample: ${ex.file}`;
  fileInfo.style.display = "inline-block";

  const src = ex.rel_path.split("/").map(encodeURIComponent).join("/");
  if (ex.media_type === "image") {
    showImage(src, `Running the image model on ${ex.file}...`);
  } else {
    loadVideo(src, `Sampling frames from ${ex.file} and running the video model...`);
  }

  try {
    const url = `${apiBase}/api/predict-example?path=${encodeURIComponent(ex.rel_path)}`;
    const res = await fetch(url);
    const result = await res.json();
    if (!res.ok) {
      throw new Error(result.error || "Failed to predict sample video.");
    }
    renderModelResult(result, ex.file);
    if (ex.in_training) {
      summaryEl.textContent += " This sample was in the training data, so the score is optimistic.";
    }
  } catch (err) {
    setStatus(`Error testing example: ${err.message}`);
  }
}

// --- Render Model Results ---
function renderModelResult(result, fileName) {
  const aiScore = Math.round(result.ai_probability * 100);
  const confidence = Math.round(result.confidence * 100);
  const isAi = result.verdict === "likely_ai";
  const isImage = result.media_type === "image";
  const color = aiScore >= 70 ? "#d75b55" : aiScore >= 42 ? "#e6b64a" : "#2ea66f";

  scoreEl.textContent = `${confidence}%`;
  verdictEl.textContent = isAi
    ? "Likely AI-generated"
    : isImage ? "Likely a real photo" : "Likely real or authentic footage";
  verdictEl.style.color = color;
  summaryEl.textContent = isImage
    ? `The image model estimates ${aiScore}% AI probability for this image.`
    : `The video model estimates ${aiScore}% AI probability across ${result.frames_sampled} sampled frames.`;
  meterFill.style.width = `${aiScore}%`;
  meterFill.style.background = color;
  document.querySelector(".score-ring").style.borderColor = color;

  if (signalEls.file) signalEls.file.textContent = fileName || result.file || "Uploaded Video";
  signalEls.probability.textContent = `${aiScore}%`;
  signalEls.confidence.textContent = `${confidence}%`;
  signalEls.frames.textContent = isImage ? "1 (still image)" : String(result.frames_sampled);
  signalEls.source.textContent = isImage ? "Image model (MobileNetV2)" : "Video model (MobileNetV2)";

  setStatus(`Analysis complete: ${isAi ? "Likely AI" : "Likely Real"} (${confidence}% confidence).`);
}

function resetResult() {
  scoreEl.textContent = "--";
  verdictEl.textContent = "No result yet";
  verdictEl.style.color = "";
  summaryEl.textContent = "Upload a video or choose an example to start analysis.";
  meterFill.style.width = "0%";
  document.querySelector(".score-ring").style.borderColor = "#2ea66f";
  if (signalEls.file) signalEls.file.textContent = "--";
  signalEls.probability.textContent = "--";
  signalEls.confidence.textContent = "--";
  signalEls.frames.textContent = "--";
  signalEls.source.textContent = "--";
}

function setStatus(message) {
  statusEl.textContent = message;
}

// Initialize examples on load
loadExamples();
