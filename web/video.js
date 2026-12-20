"use strict";

// Embroidery to video: prepares the stitch-out with Pyodide (worker.js) and plays it on a canvas.
// The worker returns a list of pixel changes sorted by stitch number: the frame with n stitches
// sewn is the grey background plus every change whose `reveal` is below n.

const BASE = document.querySelector('meta[name="app-base"]')?.content || "./";
const LANG = document.documentElement.lang.startsWith("es") ? "es" : "en";
const MAX_BYTES = 10 * 1024 * 1024;
const EXTENSIONS = [".pes", ".dst", ".jef", ".exp", ".hus", ".sew"];
const MIN_SPM = 60;
const MAX_SPM = 240000;
const FPS = 30;
const HOLD_S = 1.5; // seconds the finished design stays on screen at the end of a download
const MAX_EXPORT_S = 600;
const KEYFRAMES = 40;

const T = {
  en: {
    python: "Starting Python", libraries: "Loading NumPy, SciPy and Pillow",
    renderer: "Installing the renderer", ready: "Ready",
    readyHint: "Ready. Choose an embroidery file.",
    loadedHint: "Press Prepare video to render the stitch-out.",
    reading: "Reading the file…", preparing: (i, n) => `Rendering phase ${i} of ${n}…`,
    prepared: (s) => `Ready in ${s} s. Use the controls to play it or download it.`,
    badType: "Unsupported file. Use .pes, .dst, .jef, .exp, .hus or .sew.",
    tooBig: "The file is larger than 10 MB.", cantRead: "Could not read this file: ",
    cantPrepare: "Could not prepare the video: ", loadFail: "The renderer could not load: ",
    stitches: "stitches", colours: "colours",
    tooLong: (m) => `That video would last ${m} min (10 max). Raise the speed or mark a shorter range.`,
    noRecorder: "This browser cannot record video from a canvas.",
    recording: (a, b) => `Recording… ${a} / ${b} s. Keep this tab visible.`,
    saved: (name) => `Saved ${name}.`, cancelled: "Recording cancelled.",
  },
  es: {
    python: "Iniciando Python", libraries: "Cargando NumPy, SciPy y Pillow",
    renderer: "Instalando el renderizador", ready: "Listo",
    readyHint: "Listo. Elige un archivo de bordado.",
    loadedHint: "Pulsa Preparar vídeo para renderizar el bordado.",
    reading: "Leyendo el archivo…", preparing: (i, n) => `Renderizando la fase ${i} de ${n}…`,
    prepared: (s) => `Listo en ${s} s. Usa los controles para reproducirlo o descargarlo.`,
    badType: "Formato no admitido. Usa .pes, .dst, .jef, .exp, .hus o .sew.",
    tooBig: "El archivo pesa más de 10 MB.", cantRead: "No se ha podido leer el archivo: ",
    cantPrepare: "No se ha podido preparar el vídeo: ", loadFail: "No se ha podido cargar el renderizador: ",
    stitches: "puntadas", colours: "colores",
    tooLong: (m) => `Ese vídeo duraría ${m} min (máximo 10). Sube la velocidad o marca un tramo más corto.`,
    noRecorder: "Este navegador no puede grabar vídeo desde un canvas.",
    recording: (a, b) => `Grabando… ${a} / ${b} s. Mantén esta pestaña visible.`,
    saved: (name) => `Guardado ${name}.`, cancelled: "Grabación cancelada.",
  },
}[LANG];

const $ = (id) => document.getElementById(id);
const app = $("app");
const fileInput = $("file");
const drop = $("drop");
const prepareBtn = $("prepare");
// `full` tiene la resolución del vídeo (es la que se graba); `view` es lo que se ve, dibujado al
// tamaño en pantalla con suavizado de calidad. Si el navegador reduce el canvas por CSS, la trama
// fina de las puntadas se mezcla en rayas (moiré).
const full = document.createElement("canvas");
const ctx = full.getContext("2d");
const view = $("video-canvas");
const vctx = view.getContext("2d");
const needleCanvas = $("needle-canvas");
const nctx = needleCanvas.getContext("2d");
const steps = []; // canvases intermedios para reducir a la mitad antes del último paso

let worker = null;
let nextId = 1;
const pending = new Map();
let current = null; // { name, ext, bytes, info }

// Player state.
let anim = null; // { width, height, count, pixel, reveal, rgb, needle, thread, colors, background, blocks }
let image = null; // ImageData of the canvas
let blank = null; // background pixels, to restart the image when seeking backwards
let applied = 0; // changes already painted on `image`
let shown = -1; // stitch count currently on the canvas
let pos = 0; // stitches sewn (fractional while playing)
let dir = 0; // 1 play, -1 reverse, 0 paused
let limit = 0; // where the current playback stops
let spm = MAX_SPM;
let markIn = 0;
let markOut = 0;
let follow = false;
let recording = null;
let lastTick = 0;

// ---------------------------------------------------------------- worker plumbing

function setState(state) {
  app.dataset.state = state; // loading | ready | inspecting | loaded | preparing | playing | error
  const locked = state === "loading" || state === "inspecting" || state === "preparing";
  fileInput.disabled = locked;
  $("sample").disabled = locked;
  prepareBtn.disabled = locked || !current;
  drop.setAttribute("aria-disabled", String(state === "loading"));
  document.querySelectorAll("#options select").forEach((el) => (el.disabled = locked));
}

function setStatus(text, kind = "") {
  const el = $("status");
  el.textContent = text;
  el.dataset.kind = kind;
}

function call(action, payload, onProgress) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject, onProgress });
    worker.postMessage({ id, action, ...payload });
  });
}

function startWorker() {
  worker = new Worker(BASE + "worker.js");
  worker.onmessage = (event) => {
    const msg = event.data;
    if (msg.type === "progress") {
      $("bar").style.width = `${Math.round((msg.step / msg.total) * 100)}%`;
      $("loader-text").textContent = T[msg.key] || "";
      return;
    }
    if (msg.type === "ready") {
      $("version").textContent = "v" + msg.version;
      setState("ready");
      setStatus(T.readyHint);
      return;
    }
    const job = pending.get(msg.id);
    if (msg.type === "job-progress") {
      if (job && job.onProgress) job.onProgress(msg.step, msg.total);
      return;
    }
    if (msg.type === "error" && !job) {
      setState("error");
      setStatus(T.loadFail + msg.text, "error");
      return;
    }
    if (!job) return;
    pending.delete(msg.id);
    if (msg.type === "error") {
      console.error(msg.detail);
      job.reject(new Error(msg.text));
    } else {
      job.resolve(msg);
    }
  };
  worker.onerror = (event) => {
    setState("error");
    setStatus(T.loadFail + (event.message || "unknown error"), "error");
  };
  worker.postMessage({ id: 0, action: "boot" });
}

function options() {
  const value = (name) => document.querySelector(`#options [name="${name}"]`).value;
  return {
    width: Number(value("width")),
    supersample: Number(value("supersample")),
    palette: value("palette"),
    bg: "#D6D6D6",
    keyframes: KEYFRAMES,
  };
}

function formatBytes(n) {
  return n < 1024 * 1024 ? `${(n / 1024).toFixed(0)} KB` : `${(n / 1048576).toFixed(1)} MB`;
}

// ---------------------------------------------------------------- file and preparation

async function loadFile(name, buffer) {
  const lower = name.toLowerCase();
  const ext = lower.slice(lower.lastIndexOf("."));
  if (!EXTENSIONS.includes(ext)) return setStatus(T.badType, "error");
  if (buffer.byteLength > MAX_BYTES) return setStatus(T.tooBig, "error");
  stopRecording(false);
  const bytes = new Uint8Array(buffer);
  setState("inspecting");
  setStatus(T.reading);
  try {
    const res = await call("inspect", { name: "design" + ext, data: bytes, options: options() });
    current = { name, ext, bytes, info: res.info };
    $("file-name").textContent = name;
    $("file-meta").textContent = [
      ext.slice(1).toUpperCase(), formatBytes(buffer.byteLength),
      `${res.info.stitches.toLocaleString(LANG)} ${T.stitches}`,
      `${res.info.width_mm.toFixed(0)} × ${res.info.height_mm.toFixed(0)} mm`,
    ].join(" · ");
    $("swatches").replaceChildren(...[...new Set(res.info.colors)].slice(0, 24).map((c) => {
      const s = document.createElement("span");
      s.style.background = c;
      s.title = c;
      return s;
    }));
    $("file-card").hidden = false;
    setState("loaded");
    setStatus(T.loadedHint);
    prepareBtn.focus({ preventScroll: true });
  } catch (err) {
    current = null;
    $("file-card").hidden = true;
    setState("ready");
    setStatus(T.cantRead + err.message, "error");
  }
}

async function prepare() {
  if (!current) return;
  stopRecording(false);
  pause();
  setState("preparing");
  $("prep").hidden = false;
  $("prep-bar").style.width = "2%";
  setStatus(T.preparing(1, KEYFRAMES));
  const onProgress = (i, n) => {
    $("prep-bar").style.width = `${Math.max(2, Math.round((i / n) * 100))}%`;
    if (i < n) setStatus(T.preparing(i + 1, n));
  };
  try {
    const res = await call("animate", { name: "design" + current.ext, data: current.bytes, options: options() }, onProgress);
    setupPlayer(res);
    setState("playing");
    setStatus(T.prepared(res.info.seconds.toFixed(1)), "ok");
    $("player").scrollIntoView({ behavior: "smooth", block: "nearest" });
    play(1);
  } catch (err) {
    setState("loaded");
    setStatus(T.cantPrepare + err.message, "error");
  } finally {
    $("prep").hidden = true;
  }
}

// ---------------------------------------------------------------- player

function colourBlocks(thread, colors) {
  const blocks = [];
  let start = 0;
  for (let i = 1; i <= thread.length; i++) {
    if (i === thread.length || thread[i] !== thread[start]) {
      blocks.push({ start, end: i, color: colors[thread[start] % colors.length] });
      start = i;
    }
  }
  return blocks;
}

function setupPlayer(res) {
  const info = res.info;
  anim = {
    width: info.width, height: info.height, count: info.count, colors: info.colors,
    background: info.background, pixel: res.pixel, reveal: res.reveal, rgb: res.rgb,
    needle: res.needle, thread: res.thread,
  };
  anim.blocks = colourBlocks(anim.thread, anim.colors);
  full.width = needleCanvas.width = anim.width;
  full.height = needleCanvas.height = anim.height;
  image = ctx.createImageData(anim.width, anim.height);
  blank = new Uint8ClampedArray(image.data.length);
  const [r, g, b] = anim.background;
  for (let i = 0; i < blank.length; i += 4) {
    blank[i] = r; blank[i + 1] = g; blank[i + 2] = b; blank[i + 3] = 255;
  }
  image.data.set(blank);
  applied = 0;
  shown = -1;
  pos = 0;
  markIn = 0;
  markOut = anim.count;
  $("stitch").max = String(anim.count);
  $("stitch-total").textContent = `/ ${anim.count}`;
  const timeline = $("timeline");
  timeline.setAttribute("aria-valuemax", String(anim.count));
  $("colors").replaceChildren(...anim.blocks.map((block) => {
    const seg = document.createElement("span");
    seg.style.background = block.color;
    seg.style.flexGrow = String(block.end - block.start);
    return seg;
  }));
  $("player").hidden = false;
  layoutStage();
  draw(true);
}

// Tamaño en pantalla del vídeo (sin pasar de su resolución) y resolución del canvas visible:
// la de la pantalla, o hasta tres veces más al seguir la aguja con zoom.
function layoutStage() {
  if (!anim) return;
  const availW = $("stage").clientWidth || anim.width;
  const availH = Math.max(240, window.innerHeight * 0.7);
  const s = Math.min(1, availW / anim.width, availH / anim.height);
  const cssW = Math.max(1, Math.round(anim.width * s));
  const cssH = Math.max(1, Math.round(anim.height * s));
  view.style.width = `${cssW}px`;
  view.style.height = `${cssH}px`;
  const k = (window.devicePixelRatio || 1) * (follow ? 3 : 1);
  const w = Math.min(anim.width, Math.round(cssW * k));
  const h = Math.min(anim.height, Math.round(cssH * k));
  if (view.width !== w || view.height !== h) {
    view.width = w;
    view.height = h;
  }
  blit();
}

// Copia `full` en `view`: reducciones a la mitad y un último paso, con suavizado de calidad.
function blit() {
  if (!anim) return;
  let src = full;
  let w = full.width;
  let h = full.height;
  let i = 0;
  while (w >= 2 * view.width && h >= 2 * view.height) {
    w = Math.ceil(w / 2);
    h = Math.ceil(h / 2);
    const step = steps[i] || (steps[i] = document.createElement("canvas"));
    if (step.width !== w || step.height !== h) {
      step.width = w;
      step.height = h;
    }
    const sctx = step.getContext("2d");
    sctx.imageSmoothingEnabled = true;
    sctx.imageSmoothingQuality = "high";
    sctx.drawImage(src, 0, 0, w, h);
    src = step;
    i += 1;
  }
  vctx.imageSmoothingEnabled = true;
  vctx.imageSmoothingQuality = "high";
  vctx.drawImage(src, 0, 0, view.width, view.height);
}

function lowerBound(arr, x) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function paint(n) {
  const target = lowerBound(anim.reveal, n);
  if (target < applied) {
    image.data.set(blank); // going backwards: replay from an empty frame (fast)
    applied = 0;
  }
  const data = image.data;
  const pixel = anim.pixel;
  const rgb = anim.rgb;
  for (let i = applied; i < target; i++) {
    const o = pixel[i] * 4;
    const c = i * 3;
    data[o] = rgb[c];
    data[o + 1] = rgb[c + 1];
    data[o + 2] = rgb[c + 2];
  }
  applied = target;
  ctx.putImageData(image, 0, 0);
  blit();
}

function draw(force = false) {
  if (!anim) return;
  const n = Math.max(0, Math.min(anim.count, Math.floor(pos + 1e-6)));
  if (n !== shown || force) {
    paint(n);
    shown = n;
  } else if (recording) {
    ctx.putImageData(image, 0, 0); // keep frames flowing into the recorder while holding
  }
  updateControls(n);
  drawNeedle(n);
}

function updateControls(n) {
  const input = $("stitch");
  if (document.activeElement !== input) input.value = String(n);
  const pct = (v) => `${(100 * v) / Math.max(anim.count, 1)}%`;
  $("playhead").style.left = pct(n);
  $("shade-left").style.width = pct(markIn);
  $("shade-right").style.width = `${100 - (100 * markOut) / Math.max(anim.count, 1)}%`;
  $("mark-in").style.left = pct(markIn);
  $("mark-out").style.left = pct(markOut);
  $("timeline").setAttribute("aria-valuenow", String(n));
  const btn = $("btn-play");
  const playing = dir !== 0;
  if (btn.dataset.playing !== String(playing)) {
    btn.dataset.playing = String(playing);
    btn.querySelector(".msr").textContent = playing ? "pause" : "play_arrow";
    const label = playing ? btn.dataset.pause : btn.dataset.play;
    btn.title = label;
    btn.setAttribute("aria-label", label);
  }
}

function drawNeedle(n) {
  nctx.clearRect(0, 0, needleCanvas.width, needleCanvas.height);
  const zoom = $("zoom");
  if (n <= 0 || n >= anim.count || recording) {
    if (!follow) zoom.style.transform = "";
    return;
  }
  const x = anim.needle[(n - 1) * 2];
  const y = anim.needle[(n - 1) * 2 + 1];
  const cssW = view.clientWidth || anim.width;
  const unit = anim.width / cssW; // one CSS pixel in canvas pixels
  const scale = follow ? 3 : 1;
  const w = (1.4 * unit) / scale;
  const r = (16 * unit) / scale;
  nctx.lineWidth = w;
  nctx.strokeStyle = "rgba(20, 20, 20, .85)";
  nctx.beginPath();
  nctx.moveTo(x - r, y); nctx.lineTo(x - r * 0.3, y);
  nctx.moveTo(x + r * 0.3, y); nctx.lineTo(x + r, y);
  nctx.moveTo(x, y - r); nctx.lineTo(x, y - r * 0.3);
  nctx.moveTo(x, y + r * 0.3); nctx.lineTo(x, y + r);
  nctx.stroke();
  nctx.fillStyle = "#e8834f";
  nctx.beginPath();
  nctx.arc(x, y, 2.4 * unit / scale, 0, Math.PI * 2);
  nctx.fill();
  if (follow) {
    // Zoom (CSS only, so a download records the whole design) centred on the needle.
    const cssH = view.clientHeight || anim.height;
    const nx = (x / anim.width) * cssW;
    const ny = (y / anim.height) * cssH;
    const tx = Math.min(0, Math.max(cssW - cssW * scale, cssW / 2 - nx * scale));
    const ty = Math.min(0, Math.max(cssH - cssH * scale, cssH / 2 - ny * scale));
    zoom.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
  } else {
    zoom.style.transform = "";
  }
}

function seek(n) {
  if (!anim) return;
  pos = Math.max(0, Math.min(anim.count, Math.round(n)));
  draw();
}

function play(direction) {
  if (!anim || recording) return;
  if (direction === 1 && pos >= markOut) pos = markIn;
  if (direction === -1 && pos <= markIn) pos = markOut;
  // Inside the marked range playback stops at its ends; outside it, at the design's ends.
  if (direction === 1) limit = pos < markOut ? markOut : anim.count;
  else limit = pos > markIn ? markIn : 0;
  dir = direction;
  lastTick = performance.now();
  draw();
}

function pause() {
  dir = 0;
  if (anim) draw();
}

function tick(now) {
  const dt = Math.min(0.25, (now - lastTick) / 1000);
  lastTick = now;
  if (anim && recording) {
    const t = (now - recording.start) / 1000;
    pos = Math.min(recording.to, recording.from + (spm / 60) * t);
    const total = (recording.to - recording.from) / (spm / 60) + HOLD_S;
    $("rec-status").textContent = T.recording(Math.min(t, total).toFixed(0), total.toFixed(0));
    draw();
    if (t >= total && recording.recorder.state === "recording") recording.recorder.stop();
  } else if (anim && dir !== 0) {
    pos += dir * (spm / 60) * dt;
    if ((dir === 1 && pos >= limit) || (dir === -1 && pos <= limit)) {
      pos = limit;
      dir = 0;
    }
    draw();
  }
  requestAnimationFrame(tick);
}

function blockAt(n) {
  return anim.blocks.findIndex((b) => n >= b.start && n < b.end);
}

function prevColour() {
  const n = Math.round(pos);
  let i = blockAt(Math.max(0, n - 1));
  if (i < 0) i = anim.blocks.length - 1;
  const target = n > anim.blocks[i].start ? anim.blocks[i].start : anim.blocks[Math.max(0, i - 1)].start;
  pause();
  seek(target);
}

function nextColour() {
  const n = Math.round(pos);
  const i = blockAt(n);
  pause();
  seek(i < 0 ? anim.count : anim.blocks[i].end);
}

// Speed slider: logarithmic between 60 and 240000 stitches per minute.
function sliderToSpm(v) {
  const raw = MIN_SPM * Math.pow(MAX_SPM / MIN_SPM, v / 1000);
  const digits = Math.pow(10, Math.max(0, Math.floor(Math.log10(raw)) - 1));
  return Math.max(MIN_SPM, Math.min(MAX_SPM, Math.round(raw / digits) * digits));
}

function setSpeed() {
  const slider = $("speed");
  spm = sliderToSpm(Number(slider.value));
  $("speed-label").textContent = `${spm} s/m`;
  slider.style.setProperty("--fill", `${Number(slider.value) / 10}%`);
}

// ---------------------------------------------------------------- timeline and marks

function stitchFromPointer(event) {
  const rect = $("timeline").getBoundingClientRect();
  const f = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
  return Math.round(f * anim.count);
}

function dragOn(el, onMove) {
  el.addEventListener("pointerdown", (event) => {
    if (!anim || recording) return;
    event.preventDefault();
    el.setPointerCapture(event.pointerId);
    onMove(event);
    const move = (e) => onMove(e);
    const up = () => {
      el.removeEventListener("pointermove", move);
      el.removeEventListener("pointerup", up);
      el.removeEventListener("pointercancel", up);
    };
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up);
    el.addEventListener("pointercancel", up);
  });
}

dragOn($("timeline"), (event) => {
  pause();
  seek(stitchFromPointer(event));
});
dragOn($("mark-in"), (event) => {
  markIn = Math.min(stitchFromPointer(event), markOut - 1);
  draw(true);
});
dragOn($("mark-out"), (event) => {
  markOut = Math.max(stitchFromPointer(event), markIn + 1);
  draw(true);
});

// ---------------------------------------------------------------- download (MediaRecorder)

function pickMime() {
  if (typeof MediaRecorder === "undefined" || !full.captureStream) return null;
  const candidates = [
    "video/mp4;codecs=avc1.640028", "video/mp4;codecs=avc1", "video/mp4",
    "video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm",
  ];
  return candidates.find((m) => MediaRecorder.isTypeSupported(m)) || null;
}

function download(range) {
  closeMenu();
  if (!anim || recording) return;
  const from = range ? markIn : 0;
  const to = range ? markOut : anim.count;
  const seconds = (to - from) / (spm / 60) + HOLD_S;
  const status = $("rec-status");
  if (seconds > MAX_EXPORT_S) {
    status.textContent = T.tooLong((seconds / 60).toFixed(1));
    status.dataset.kind = "error";
    return;
  }
  const mime = pickMime();
  if (!mime) {
    status.textContent = T.noRecorder;
    status.dataset.kind = "error";
    return;
  }
  dir = 0;
  pos = from;
  shown = -1;
  draw(true);
  const stream = full.captureStream(FPS);
  const recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 10_000_000 });
  const chunks = [];
  recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  recorder.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    const keep = recording && !recording.cancelled;
    recording = null;
    lockPlayer(false);
    if (!keep) return;
    const ext = mime.startsWith("video/mp4") ? ".mp4" : ".webm";
    const name = current.name.replace(/\.[^.]+$/, "") + ext;
    const url = URL.createObjectURL(new Blob(chunks, { type: mime.split(";")[0] }));
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
    status.textContent = T.saved(name);
    status.dataset.kind = "ok";
    draw(true);
  };
  recording = { from, to, recorder, start: performance.now(), cancelled: false };
  status.dataset.kind = "";
  lockPlayer(true);
  recorder.start(1000);
}

function stopRecording(keep) {
  if (!recording) return;
  recording.cancelled = !keep;
  if (recording.recorder.state === "recording") recording.recorder.stop();
  if (!keep) {
    $("rec-status").textContent = T.cancelled;
    $("rec-status").dataset.kind = "";
  }
}

function lockPlayer(locked) {
  document.querySelectorAll(".controls button, .controls input, .marks button").forEach((el) => (el.disabled = locked));
  $("rec-cancel").hidden = !locked;
  app.classList.toggle("is-recording", locked);
}

function closeMenu() {
  $("menu").hidden = true;
  $("btn-more").setAttribute("aria-expanded", "false");
}

// ---------------------------------------------------------------- wiring

fileInput.addEventListener("change", async () => {
  const file = fileInput.files && fileInput.files[0];
  if (file) await loadFile(file.name, await file.arrayBuffer());
  fileInput.value = "";
});
["dragenter", "dragover"].forEach((type) =>
  drop.addEventListener(type, (event) => {
    event.preventDefault();
    if (app.dataset.state !== "loading") drop.classList.add("over");
  })
);
["dragleave", "drop"].forEach((type) => drop.addEventListener(type, () => drop.classList.remove("over")));
drop.addEventListener("drop", async (event) => {
  event.preventDefault();
  if (fileInput.disabled) return;
  const file = event.dataTransfer.files[0];
  if (file) await loadFile(file.name, await file.arrayBuffer());
});
$("sample").addEventListener("click", async () => {
  const response = await fetch(BASE + "demo.pes");
  await loadFile("demo.pes", await response.arrayBuffer());
});
$("clear").addEventListener("click", () => {
  stopRecording(false);
  current = null;
  anim = null;
  dir = 0;
  $("file-card").hidden = true;
  $("player").hidden = true;
  setState("ready");
  setStatus(T.readyHint);
});
prepareBtn.addEventListener("click", prepare);

$("btn-start").addEventListener("click", () => { pause(); seek(markIn); });
$("btn-prev").addEventListener("click", prevColour);
$("btn-next").addEventListener("click", nextColour);
$("btn-end").addEventListener("click", () => { pause(); seek(markOut); });
$("btn-play").addEventListener("click", () => (dir === 0 ? play(1) : pause()));
$("btn-follow").addEventListener("click", () => {
  follow = !follow;
  $("btn-follow").setAttribute("aria-pressed", String(follow));
  $("stage").classList.toggle("following", follow);
  layoutStage();
  draw(true);
});
$("btn-more").addEventListener("click", (event) => {
  event.stopPropagation();
  const menu = $("menu");
  menu.hidden = !menu.hidden;
  $("btn-more").setAttribute("aria-expanded", String(!menu.hidden));
  if (!menu.hidden) $("dl-all").focus();
});
document.addEventListener("click", (event) => {
  if (!$("split").contains(event.target)) closeMenu();
});
$("dl-all").addEventListener("click", () => download(false));
$("dl-range").addEventListener("click", () => download(true));
$("rec-cancel").addEventListener("click", () => stopRecording(false));
$("speed").addEventListener("input", setSpeed);
$("stitch").addEventListener("change", () => {
  const target = Number($("stitch").value) || 0; // read before pause() refreshes the field
  pause();
  seek(target);
});
$("timeline").addEventListener("keydown", (event) => keys(event));
document.addEventListener("keydown", (event) => {
  if (!anim || $("player").hidden) return;
  const tag = (event.target.tagName || "").toLowerCase();
  if (tag === "input" || tag === "select" || tag === "textarea" || event.target.isContentEditable) return;
  if (event.target === $("timeline")) return;
  keys(event);
});

function keys(event) {
  if (!anim || recording) return;
  const step = event.shiftKey ? 100 : 1;
  if (event.key === " " || event.key === "k") {
    event.preventDefault();
    if (dir === 0) play(1);
    else pause();
  } else if (event.key === "ArrowRight") {
    event.preventDefault(); pause(); seek(Math.round(pos) + step);
  } else if (event.key === "ArrowLeft") {
    event.preventDefault(); pause(); seek(Math.round(pos) - step);
  } else if (event.key === "Home") {
    event.preventDefault(); pause(); seek(markIn);
  } else if (event.key === "End") {
    event.preventDefault(); pause(); seek(markOut);
  }
}

window.addEventListener("resize", () => {
  layoutStage();
  draw(true);
});

// Año del copyright: siempre el actual, aunque la página se generara antes.
$("year").textContent = String(new Date().getFullYear());

setSpeed();
setState("loading");
startWorker();
requestAnimationFrame((now) => {
  lastTick = now;
  tick(now);
});
