"use strict";

const MAX_BYTES = 10 * 1024 * 1024;
const EXTENSIONS = [".pes", ".dst", ".jef", ".exp"];

const $ = (id) => document.getElementById(id);
const statusEl = $("status");
const resultEl = $("result");
const preview = $("preview");
const download = $("download");
const drop = $("drop");
const fileInput = $("file");

const worker = new Worker("worker.js");
let busy = false;
let lastUrl = null;

function setStatus(text, kind = "") {
  statusEl.textContent = text;
  statusEl.className = "status" + (kind ? " " + kind : "");
}

function setBusy(value) {
  busy = value;
  document.body.classList.toggle("busy", value);
  fileInput.disabled = value;
  $("sample").disabled = value;
}

function readOptions() {
  const form = new FormData($("options"));
  return {
    width: Number(form.get("width")),
    bg: String(form.get("bg")),
    supersample: Number(form.get("supersample")),
    palette: String(form.get("palette")),
  };
}

function render(name, buffer) {
  if (busy) return;
  const lower = name.toLowerCase();
  if (!EXTENSIONS.some((ext) => lower.endsWith(ext))) {
    setStatus("Unsupported file type. Use .pes, .dst, .jef or .exp.", "error");
    return;
  }
  if (buffer.byteLength > MAX_BYTES) {
    setStatus("The file is larger than 10 MB.", "error");
    return;
  }
  setBusy(true);
  setStatus(`Rendering ${name}…`);
  const safeName = "design" + lower.slice(lower.lastIndexOf("."));
  worker.postMessage({ name: safeName, data: new Uint8Array(buffer), options: readOptions() });
  download.download = name.replace(/\.[^.]+$/, "") + ".png";
}

worker.onmessage = (event) => {
  const msg = event.data;
  if (msg.type === "status") {
    setStatus(msg.text);
  } else if (msg.type === "ready") {
    if (!busy) setStatus("Ready. Choose a file.");
    $("version").textContent = "Renderer " + msg.version;
  } else if (msg.type === "done") {
    if (lastUrl) URL.revokeObjectURL(lastUrl);
    lastUrl = URL.createObjectURL(new Blob([msg.png], { type: "image/png" }));
    preview.src = lastUrl;
    download.href = lastUrl;
    $("meta").textContent = `${msg.width} × ${msg.height} px · ${msg.seconds.toFixed(1)} s`;
    resultEl.hidden = false;
    setStatus("Done.", "ok");
    setBusy(false);
  } else if (msg.type === "error") {
    if (msg.detail) console.error(msg.detail);
    setStatus("Could not render this file: " + msg.text, "error");
    setBusy(false);
  }
};
worker.onerror = (event) => {
  setStatus("The renderer failed to load: " + (event.message || "unknown error"), "error");
  setBusy(false);
};

fileInput.addEventListener("change", async () => {
  const file = fileInput.files && fileInput.files[0];
  if (file) render(file.name, await file.arrayBuffer());
  fileInput.value = "";
});

["dragenter", "dragover"].forEach((type) =>
  drop.addEventListener(type, (event) => {
    event.preventDefault();
    drop.classList.add("over");
  })
);
["dragleave", "drop"].forEach((type) =>
  drop.addEventListener(type, () => drop.classList.remove("over"))
);
drop.addEventListener("drop", async (event) => {
  event.preventDefault();
  const file = event.dataTransfer.files[0];
  if (file) render(file.name, await file.arrayBuffer());
});

$("sample").addEventListener("click", async () => {
  const response = await fetch("demo.pes");
  render("demo.pes", await response.arrayBuffer());
});

// Start loading Python right away so the first render is faster.
worker.postMessage({ name: null, data: null, options: null });
