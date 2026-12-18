// Renders embroidery files in the browser with Pyodide (Python compiled to WebAssembly).
// Runs in a Web Worker so the page stays responsive while Python works.
const PYODIDE_VERSION = "0.27.2";
importScripts(`https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/pyodide.js`);

let ready = null;

const progress = (step, total, key) => postMessage({ type: "progress", step, total, key });

async function boot() {
  progress(1, 4, "python");
  const pyodide = await loadPyodide({
    indexURL: `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`,
  });
  progress(2, 4, "libraries");
  await pyodide.loadPackage(["numpy", "scipy", "pillow", "micropip"]);
  progress(3, 4, "renderer");
  const manifest = await (await fetch("wheels/latest.json", { cache: "no-store" })).json();
  const micropip = pyodide.pyimport("micropip");
  const local = (name) => new URL(`wheels/${name}`, self.location.href).href;
  // Ruedas servidas por la propia web, una a una: primero las dependencias y después el
  // paquete. Sus requisitos (numpy, scipy, Pillow, pyembroidery) ya están instalados en ese
  // momento, así que micropip no necesita consultar PyPI.
  const wheels = (manifest.deps || []).concat([manifest.wheel]);
  if (!manifest.deps) await micropip.install("pyembroidery");
  for (const name of wheels) await micropip.install(local(name));
  await pyodide.runPythonAsync(`
import io, time
import numpy as np
from PIL import Image
from embroidery_renderer import make_options, render_file
from embroidery_renderer.animation import build_animation
from embroidery_renderer.parser import jump_segments, load_stitches, read_pattern

def _save(data, name):
    raw = data.to_bytes() if hasattr(data, "to_bytes") else bytes(data)
    path = "/tmp/" + name
    with open(path, "wb") as fh:
        fh.write(raw)
    return path

def inspect_bytes(data, name, palette):
    """Datos para la ficha del archivo y una vista previa plana de las puntadas."""
    path = _save(data, name)
    # Modo de visualización: se muestran los hilos de traslado y, aparte, los saltos.
    st = load_stitches(path, palette=palette, show_travel=True)
    jumps = jump_segments(read_pattern(path))
    x0, y0, x1, y1 = st.bounds
    seg = np.concatenate([st.p0, st.p1], axis=1).astype(np.float32).ravel()
    colors = ["#%02x%02x%02x" % tuple(int(round(c * 255)) for c in rgb) for rgb in st.palette_srgb]
    return {
        "stitches": int(st.count),
        "width_mm": float(x1 - x0), "height_mm": float(y1 - y0),
        "bounds": [float(x0), float(y0), float(x1), float(y1)],
        "colors": colors,
        "segments": seg.tobytes(),
        "thread": st.thread_index.astype(np.uint16).tobytes(),
        "jumps": jumps.ravel().tobytes(),
    }

def render_bytes(data, name, options):
    """PNG completo y, si se pide \`preview\` = [ancho, alto] máximos en píxeles de pantalla, una
    copia reducida con Lanczos para mostrarla. Reducida por el navegador, la trama fina de las
    puntadas se mezcla en rayas (moiré) que no están en el PNG."""
    path = _save(data, name)
    opts = dict(options.to_py() if hasattr(options, "to_py") else options)
    box = opts.pop("preview", None)
    start = time.perf_counter()
    image = render_file(path, **opts)
    seconds = time.perf_counter() - start
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    small = b""
    if box:
        scale = min(1.0, float(box[0]) / image.width, float(box[1]) / image.height)
        if scale < 0.95:
            size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
            out = io.BytesIO()
            image.resize(size, Image.LANCZOS, reducing_gap=3.0).save(out, format="PNG")
            small = out.getvalue()
    return buf.getvalue(), image.width, image.height, seconds, small

def animate_bytes(data, name, options, progress):
    """Fases del cosido para el reproductor: cambios de píxel ordenados por puntada."""
    path = _save(data, name)
    opts = dict(options.to_py() if hasattr(options, "to_py") else options)
    keyframes = int(opts.pop("keyframes", 40))
    o = make_options(None, **opts)
    st = load_stitches(path, palette=o.palette, auto_trim_mm=o.auto_trim_mm)
    start = time.perf_counter()
    anim = build_animation(st, o, keyframes=keyframes, progress=lambda i, n: progress(i, n))
    colors = ["#%02x%02x%02x" % tuple(int(round(c * 255)) for c in rgb) for rgb in anim.palette_srgb]
    return {
        "width": anim.width, "height": anim.height, "count": anim.count,
        "background": list(anim.background), "colors": colors,
        "seconds": time.perf_counter() - start,
        "pixel": anim.pixel.tobytes(), "reveal": anim.reveal.tobytes(), "rgb": anim.rgb.tobytes(),
        "needle": anim.needle.astype(np.float32).tobytes(),
        "thread": anim.thread_index.astype(np.uint16).tobytes(),
    }
`);
  progress(4, 4, "ready");
  postMessage({ type: "ready", version: manifest.version });
  return pyodide;
}

function fail(id, err) {
  const text = String(err && err.message ? err.message : err);
  // Python errors end with the exception line; show only that to the user.
  const line = text.trim().split("\n").filter(Boolean).pop();
  postMessage({ type: "error", id, text: line || text, detail: text });
}

self.onmessage = async (event) => {
  const { id, action, name, data, options } = event.data;
  try {
    if (!ready) ready = boot();
    const pyodide = await ready;
    if (action === "inspect") {
      const fn = pyodide.globals.get("inspect_bytes");
      const res = fn(data, name, options.palette);
      const info = res.toJs({ dict_converter: Object.fromEntries });
      res.destroy();
      const segments = new Float32Array(info.segments.slice().buffer);
      const thread = new Uint16Array(info.thread.slice().buffer);
      const jumps = new Float32Array(info.jumps.slice().buffer);
      delete info.segments;
      delete info.thread;
      delete info.jumps;
      postMessage({ type: "inspected", id, info, segments, thread, jumps }, [segments.buffer, thread.buffer, jumps.buffer]);
    } else if (action === "animate") {
      const fn = pyodide.globals.get("animate_bytes");
      const report = (i, n) => postMessage({ type: "job-progress", id, step: i, total: n });
      const res = fn(data, name, pyodide.toPy(options), report);
      const info = res.toJs({ dict_converter: Object.fromEntries });
      res.destroy();
      const out = {};
      const typed = { pixel: Int32Array, reveal: Int32Array, rgb: Uint8Array, needle: Float32Array, thread: Uint16Array };
      for (const [key, Kind] of Object.entries(typed)) {
        out[key] = new Kind(info[key].slice().buffer); // copia fuera de la memoria de WebAssembly
        delete info[key];
      }
      postMessage({ type: "animated", id, info, ...out }, Object.values(out).map((a) => a.buffer));
    } else if (action === "render") {
      const fn = pyodide.globals.get("render_bytes");
      const res = fn(data, name, pyodide.toPy(options));
      const [png, width, height, seconds, small] = res.toJs();
      res.destroy();
      const bytes = png.slice(); // copy out of WebAssembly memory
      const preview = small.slice();
      postMessage({ type: "rendered", id, png: bytes, preview, width, height, seconds }, [bytes.buffer, preview.buffer]);
    }
  } catch (err) {
    fail(id, err);
  }
};
