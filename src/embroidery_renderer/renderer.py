"""Del archivo de bordado a la imagen: lectura, pintado de las puntadas, luz y fondo."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from . import background
from .config import EmbroideryError, RenderOptions, make_options
from .geometry import RasterCanvas, compute_transform
from .parser import (
    COLORLESS_EXTENSIONS,
    StitchData,
    extract_stitches,
    read_pattern,
    resolve_colors,
)

FloatArray = NDArray[np.float32]
Timings = dict[str, float]

# Margen (mm) alrededor de un encuadre parcial dentro del cual se conservan las puntadas.
FRAME_MARGIN_MM = 0.5


def _to_u8(arr: NDArray[np.floating]) -> NDArray[np.uint8]:
    return (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def compose(premult: FloatArray, options: RenderOptions, px_per_mm: float) -> Image.Image:
    """Pone el bordado (sRGB premultiplicado) sobre el fondo y devuelve una imagen RGBA."""
    alpha = np.minimum(premult[..., 3], 1.0)
    rng = np.random.default_rng(int(options.seed))
    h, w = alpha.shape
    bg = background.make_background((h, w), px_per_mm, options, rng)
    out = np.empty(premult.shape, np.uint8)
    if bg is None:
        inv = np.zeros_like(alpha)
        np.divide(1.0, alpha, out=inv, where=alpha > 1e-4)
        out[..., :3] = _to_u8(premult[..., :3] * inv[..., None])
        out[..., 3] = _to_u8(alpha)
        out[out[..., 3] == 0] = 0
    else:
        out[..., :3] = _to_u8(premult[..., :3] + bg * (1.0 - alpha)[..., None])
        out[..., 3] = 255
    return Image.fromarray(out, "RGBA")


def render_stitches(
    stitches: StitchData,
    options: RenderOptions,
    frame: tuple[float, float, float, float] | None = None,
) -> tuple[Image.Image, Timings]:
    """Renderiza segmentos ya extraídos. Devuelve la imagen RGBA y el tiempo por etapa.

    `frame = (x0, y0, x1, y1)` en mm limita el render a esa ventana del diseño, sin padding:
    sale lo mismo que recortar la imagen completa.
    """
    options.validate()
    if stitches.count == 0:
        raise EmbroideryError("El diseño no tiene puntadas visibles.")
    bounds = stitches.bounds
    if frame is not None:
        lo = np.minimum(stitches.p0, stitches.p1)
        hi = np.maximum(stitches.p0, stitches.p1)
        m = FRAME_MARGIN_MM + options.thread_width
        keep = (
            (hi[:, 0] >= frame[0] - m) & (lo[:, 0] <= frame[2] + m)
            & (hi[:, 1] >= frame[1] - m) & (lo[:, 1] <= frame[3] + m)
        )  # fmt: skip
        if not keep.any():
            raise EmbroideryError("El encuadre no contiene puntadas.")
        stitches = stitches.select(keep)
        options = options.replace(padding=0.0)
        bounds = frame
    timings: Timings = {}

    def lap(name: str, start: float) -> float:
        now = time.perf_counter()
        timings[name] = timings.get(name, 0.0) + (now - start)
        return now

    t = time.perf_counter()
    transform = compute_transform(bounds, options)
    canvas = RasterCanvas(stitches, transform, options)
    canvas.draw()
    t = lap("puntadas", t)
    premult = canvas.shade()
    t = lap("iluminacion", t)
    image = compose(premult, options, transform.scale / int(options.supersample))
    lap("fondo", t)
    timings["total"] = sum(timings.values())
    return image, timings


def render_pattern(pattern: Any, options: RenderOptions | None = None) -> Image.Image:
    """Renderiza un `pyembroidery.EmbPattern` ya cargado y devuelve una imagen RGBA."""
    opts = options if options is not None else RenderOptions()
    opts.validate()
    stitches = extract_stitches(
        pattern,
        colors=opts.colors,
        flip_y=opts.flip_y,
        auto_trim_mm=opts.auto_trim_mm,
        show_travel=opts.show_travel,
    )
    image, _ = render_stitches(stitches, opts)
    return image


def render_file_timed(
    input_path: str | Path,
    output_path: str | Path | None = None,
    options: RenderOptions | None = None,
) -> tuple[Image.Image, Timings]:
    """Como `render_file`, pero recibe `RenderOptions` y devuelve también los tiempos."""
    opts = options if options is not None else RenderOptions()
    opts.validate()
    start = time.perf_counter()
    pattern = read_pattern(input_path)
    has_color = Path(input_path).suffix.lower() not in COLORLESS_EXTENSIONS
    stitches = extract_stitches(
        pattern,
        colors=resolve_colors(input_path, pattern, opts.colors, opts.palette),
        has_color=has_color,
        flip_y=opts.flip_y,
        auto_trim_mm=opts.auto_trim_mm,
        show_travel=opts.show_travel,
    )
    parse_time = time.perf_counter() - start
    image, timings = render_stitches(stitches, opts)
    timings = {"lectura": parse_time, **timings}
    timings["total"] += parse_time
    if output_path is not None:
        out = Path(output_path)
        if out.parent and not out.parent.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        image.save(out, format="PNG")
        timings["guardado"] = time.perf_counter() - start
        timings["total"] += timings["guardado"]
    return image, timings


def render_file(
    input_path: str | Path, output_path: str | Path | None = None, **options: Any
) -> Image.Image:
    """Renderiza un archivo de bordado (.pes, .dst, .jef, .exp, .hus, .sew).

    `options` admite cualquier campo de `RenderOptions` y, además, `config`
    con la ruta de un preset TOML. Si se da `output_path` se guarda el PNG.
    """
    preset = options.pop("config", None)
    opts = make_options(preset, **options)
    image, _ = render_file_timed(input_path, output_path, opts)
    return image


__all__ = [
    "compose",
    "render_file",
    "render_file_timed",
    "render_pattern",
    "render_stitches",
]
