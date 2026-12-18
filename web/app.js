"use strict";

// Base path of the shared files (the Spanish page lives in /es/).
const BASE = document.querySelector('meta[name="app-base"]')?.content || "./";
const LANG = document.documentElement.lang.startsWith("es") ? "es" : "en";
const MAX_BYTES = 10 * 1024 * 1024;
const EXTENSIONS = [".pes", ".dst", ".jef", ".exp"];

const T = {
  en: {
    python: "Starting Python", libraries: "Loading NumPy, SciPy and Pillow",
    renderer: "Installing the renderer", ready: "Ready",
    readyHint: "Ready. Choose an embroidery file.",
    reading: "Reading the file…", rendering: "Rendering the stitches… this can take up to a minute.",
    done: "Done", badType: "Unsupported file. Use .pes, .dst, .jef or .exp.",
    tooBig: "The file is larger than 10 MB.", cantRead: "Could not read this file: ",
    cantRender: "Could not render this file: ", loadFail: "The renderer could not load: ",
    stitches: "stitches", colors: "colours", size: "size",
    renderedIn: (w, h, s) => `${w} × ${h} px · rendered in ${s} s`,
  },
  es: {
    python: "Iniciando Python", libraries: "Cargando NumPy, SciPy y Pillow",
    renderer: "Instalando el renderizador", ready: "Listo",
    readyHint: "Listo. Elige un archivo de bordado.",
    reading: "Leyendo el archivo…", rendering: "Renderizando las puntadas… puede tardar hasta un minuto.",
    done: "Hecho", badType: "Formato no admitido. Usa .pes, .dst, .jef o .exp.",
    tooBig: "El archivo pesa más de 10 MB.", cantRead: "No se ha podido leer el archivo: ",
    cantRender: "No se ha podido renderizar el archivo: ", loadFail: "No se ha podido cargar el renderizador: ",
    stitches: "puntadas", colors: "colores", size: "tamaño",
    renderedIn: (w, h, s) => `${w} × ${h} px · renderizado en ${s} s`,
  },
}[LANG];

const $ = (id) => document.getElementById(id);
const app = $("app");
const fileInput = $("file");
const drop = $("drop");
const statusEl = $("status");
const renderBtn = $("render");

let worker = null;
let nextId = 1;
const pending = new Map();
let current = null; // { name, bytes, info }
let lastUrl = null;
let lastPreviewUrl = null;

function setState(state) {
  app.dataset.state = state; // loading | ready | inspecting | loaded | rendering | done | error
  const locked = state === "loading" || state === "inspecting" || state === "rendering";
  fileInput.disabled = locked;
  $("sample").disabled = locked;
  renderBtn.disabled = locked || !current;
  drop.setAttribute("aria-disabled", String(state === "loading"));
  document.querySelectorAll("#options select").forEach((el) => (el.disabled = locked));
}

function setStatus(text, kind = "") {
  statusEl.textContent = text;
  statusEl.dataset.kind = kind;
}

function call(action, payload) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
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
  // Se leen los selectores directamente: un control deshabilitado no entra en FormData.
  const value = (name) => document.querySelector(`#options [name="${name}"]`).value;
  return {
    width: Number(value("width")),
    bg: value("bg"),
    supersample: Number(value("supersample")),
    palette: value("palette"),
  };
}

function formatBytes(n) {
  return n < 1024 * 1024 ? `${(n / 1024).toFixed(0)} KB` : `${(n / 1048576).toFixed(1)} MB`;
}

function drawPreview(info, segments, thread, jumps) {
  const canvas = $("stitch-canvas");
  const box = canvas.parentElement.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const [x0, y0, x1, y1] = info.bounds;
  const w = Math.max(x1 - x0, 1e-3), h = Math.max(y1 - y0, 1e-3);
  const cssW = Math.max(box.width, 120);
  const cssH = Math.min(cssW * (h / w), 320);
  const scale = Math.min(cssW / w, cssH / h) * 0.92;
  canvas.style.width = `${cssW}px`;
  canvas.style.height = `${cssH}px`;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);
  const ox = (cssW - w * scale) / 2 - x0 * scale;
  const oy = (cssH - h * scale) / 2 - y0 * scale;
  ctx.lineWidth = Math.max(0.6, 0.4 * scale);
  ctx.lineCap = "round";
  let colour = -1;
  ctx.beginPath();
  for (let i = 0; i < thread.length; i++) {
    if (thread[i] !== colour) {
      ctx.stroke();
      colour = thread[i];
      ctx.strokeStyle = info.colors[colour % info.colors.length];
      ctx.beginPath();
    }
    const k = i * 4;
    ctx.moveTo(ox + segments[k] * scale, oy + segments[k + 1] * scale);
    ctx.lineTo(ox + segments[k + 2] * scale, oy + segments[k + 3] * scale);
  }
  ctx.stroke();
  // Saltos y cortes: línea discontinua fina (en el PNG renderizado no aparecen).
  if (jumps && jumps.length) {
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 0.8;
    ctx.strokeStyle = "rgba(60, 60, 60, 0.55)";
    ctx.beginPath();
    for (let k = 0; k < jumps.length; k += 4) {
      ctx.moveTo(ox + jumps[k] * scale, oy + jumps[k + 1] * scale);
      ctx.lineTo(ox + jumps[k + 2] * scale, oy + jumps[k + 3] * scale);
    }
    ctx.stroke();
    ctx.restore();
  }
}

async function loadFile(name, buffer) {
  const lower = name.toLowerCase();
  const ext = lower.slice(lower.lastIndexOf("."));
  if (!EXTENSIONS.includes(ext)) return setStatus(T.badType, "error");
  if (buffer.byteLength > MAX_BYTES) return setStatus(T.tooBig, "error");
  const bytes = new Uint8Array(buffer);
  setState("inspecting");
  setStatus(T.reading);
  $("result").hidden = true;
  try {
    const res = await call("inspect", { name: "design" + ext, data: bytes, options: options() });
    current = { name, ext, bytes, info: res.info };
    $("file-name").textContent = name;
    $("file-meta").textContent = [
      ext.slice(1).toUpperCase(), formatBytes(buffer.byteLength),
      `${res.info.stitches.toLocaleString()} ${T.stitches}`,
      `${res.info.width_mm.toFixed(0)} × ${res.info.height_mm.toFixed(0)} mm`,
    ].join(" · ");
    const swatches = $("swatches");
    swatches.replaceChildren(...[...new Set(res.info.colors)].slice(0, 24).map((c) => {
      const s = document.createElement("span");
      s.style.background = c;
      s.title = c;
      return s;
    }));
    $("file-card").hidden = false;
    drawPreview(res.info, res.segments, res.thread, res.jumps);
    current.preview = res;
    setState("loaded");
    setStatus("");
    renderBtn.focus({ preventScroll: true });
  } catch (err) {
    current = null;
    $("file-card").hidden = true;
    setState("ready");
    setStatus(T.cantRead + err.message, "error");
  }
}

// Reduce el PNG al tamaño en que se ve con reducciones a la mitad (cada una promedia 2 × 2
// píxeles). Si el navegador lo reduce de una vez, el detalle fino de las puntadas se mezcla
// en bandas anchas que no están en el PNG descargado.
async function previewUrl(blob) {
  const box = $("result").getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const bitmap = await createImageBitmap(blob);
  const maxW = Math.max(1, (box.width || bitmap.width) * dpr);
  const maxH = Math.max(1, window.innerHeight * 0.78 * dpr);
  const scale = Math.min(1, maxW / bitmap.width, maxH / bitmap.height);
  if (scale > 0.95) {
    bitmap.close();
    return null;
  }
  const tw = Math.max(1, Math.round(bitmap.width * scale));
  const th = Math.max(1, Math.round(bitmap.height * scale));
  let src = bitmap;
  let w = bitmap.width;
  let h = bitmap.height;
  while (w > tw || h > th) {
    const nw = Math.max(tw, Math.ceil(w / 2));
    const nh = Math.max(th, Math.ceil(h / 2));
    const c = document.createElement("canvas");
    c.width = nw;
    c.height = nh;
    const ctx = c.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(src, 0, 0, nw, nh);
    if (src !== bitmap) src.width = src.height = 0;
    src = c;
    w = nw;
    h = nh;
  }
  bitmap.close();
  const out = await new Promise((resolve) => src.toBlob(resolve, "image/png"));
  return out ? URL.createObjectURL(out) : null;
}

async function render() {
  if (!current) return;
  setState("rendering");
  setStatus(T.rendering);
  try {
    const res = await call("render", { name: "design" + current.ext, data: current.bytes, options: options() });
    if (lastUrl) URL.revokeObjectURL(lastUrl);
    const blob = new Blob([res.png], { type: "image/png" });
    lastUrl = URL.createObjectURL(blob);
    $("result").hidden = false;
    if (lastPreviewUrl) URL.revokeObjectURL(lastPreviewUrl);
    lastPreviewUrl = null;
    try {
      lastPreviewUrl = await previewUrl(blob);
    } catch (err) {
      lastPreviewUrl = null;
    }
    $("preview").src = lastPreviewUrl || lastUrl;
    const dl = $("download");
    dl.href = lastUrl;
    dl.download = current.name.replace(/\.[^.]+$/, "") + ".png";
    $("meta").textContent = T.renderedIn(res.width, res.height, res.seconds.toFixed(1));
    $("result").hidden = false;
    setState("done");
    setStatus(T.done, "ok");
    $("result").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    setState("loaded");
    setStatus(T.cantRender + err.message, "error");
  }
}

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
  current = null;
  $("file-card").hidden = true;
  $("result").hidden = true;
  setState("ready");
  setStatus(T.readyHint);
});
renderBtn.addEventListener("click", render);
document.querySelector('#options select[name="palette"]').addEventListener("change", async () => {
  // Los colores de la ficha dependen de la paleta: se vuelve a leer el archivo.
  if (current) await loadFile(current.name, current.bytes.slice().buffer);
});
window.addEventListener("resize", () => {
  if (current && current.preview && !$("file-card").hidden) {
    drawPreview(current.preview.info, current.preview.segments, current.preview.thread, current.preview.jumps);
  }
});

// Año del copyright: siempre el actual, aunque la página se generara antes.
$("year").textContent = String(new Date().getFullYear());

setState("loading");
startWorker();
