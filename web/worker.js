// Renders embroidery files in the browser with Pyodide (Python compiled to WebAssembly).
// Runs in a Web Worker so the page stays responsive while Python works.
const PYODIDE_VERSION = "0.27.2";
importScripts(`https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/pyodide.js`);

let ready = null;

async function boot() {
  postMessage({ type: "status", text: "Loading Python…" });
  const pyodide = await loadPyodide({
    indexURL: `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`,
  });
  postMessage({ type: "status", text: "Loading NumPy, SciPy and Pillow…" });
  await pyodide.loadPackage(["numpy", "scipy", "pillow", "micropip"]);
  postMessage({ type: "status", text: "Installing embroidery-render…" });
  const manifest = await (await fetch("wheels/latest.json", { cache: "no-store" })).json();
  const micropip = pyodide.pyimport("micropip");
  await micropip.install("pyembroidery");
  await micropip.install(new URL(`wheels/${manifest.wheel}`, self.location.href).href);
  await pyodide.runPythonAsync(`
import io, time
from embroidery_renderer import render_file

def render_bytes(data, name, options):
    path = "/tmp/" + name
    raw = data.to_bytes() if hasattr(data, "to_bytes") else bytes(data)
    with open(path, "wb") as fh:
        fh.write(raw)
    opts = dict(options.to_py() if hasattr(options, "to_py") else options)
    start = time.perf_counter()
    image = render_file(path, **opts)
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), image.width, image.height, time.perf_counter() - start
`);
  postMessage({ type: "ready", version: manifest.version });
  return pyodide;
}

self.onmessage = async (event) => {
  const { name, data, options } = event.data;
  try {
    if (!ready) ready = boot();
    const pyodide = await ready;
    if (!data) return; // warm-up only
    postMessage({ type: "status", text: "Rendering… this can take up to a minute." });
    const render = pyodide.globals.get("render_bytes");
    const result = render(data, name, pyodide.toPy(options));
    const [png, width, height, seconds] = result.toJs();
    result.destroy();
    const bytes = png.slice(); // copy out of WebAssembly memory
    postMessage({ type: "done", png: bytes, width, height, seconds }, [bytes.buffer]);
  } catch (err) {
    const text = String(err && err.message ? err.message : err);
    // Python errors end with the exception line; show only that to the user.
    const line = text.trim().split("\n").filter(Boolean).pop();
    postMessage({ type: "error", text: line || text, detail: text });
  }
};
