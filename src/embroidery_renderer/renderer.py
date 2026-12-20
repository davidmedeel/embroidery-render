"""Orquesta el pipeline: G-buffer -> normales -> AO/sombras -> iluminación -> post."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from . import background, lighting_fx, shading
from .colorspace import linear_to_srgb
from .config import EmbroideryError, RenderOptions, make_options
from .geometry import GBuffer, compute_transform, pack_threads, raster_backend, rasterize
from .parallel import for_each_strip
from .parser import (
    COLORLESS_EXTENSIONS,
    StitchData,
    extract_stitches,
    read_pattern,
    resolve_colors,
)

FloatArray = NDArray[np.float32]
Timings = dict[str, float]


def _to_u8(arr: NDArray[np.floating]) -> NDArray[np.uint8]:
    return (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _save_debug(
    directory: str,
    gb: GBuffer,
    normals: FloatArray,
    ao: FloatArray,
    shadow: FloatArray,
    diffuse: FloatArray,
    spec: FloatArray,
) -> None:
    """Guarda los buffers intermedios como PNG (a resolución interna)."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    h_max = max(float(np.max(gb.height)), 1e-6)
    Image.fromarray(_to_u8(gb.height / h_max), "L").save(out / "height.png")
    Image.fromarray(_to_u8(normals * 0.5 + 0.5), "RGB").save(out / "normals.png")
    tangent = np.zeros(gb.height.shape + (3,), np.float32)
    tangent[..., :2] = gb.tangent * 0.5 + 0.5
    tangent *= (gb.alpha > 0)[..., None]
    Image.fromarray(_to_u8(tangent), "RGB").save(out / "tangent.png")
    Image.fromarray(_to_u8(ao), "L").save(out / "ao.png")
    Image.fromarray(_to_u8(shadow), "L").save(out / "shadow.png")
    Image.fromarray(_to_u8(diffuse), "L").save(out / "diffuse.png")
    Image.fromarray(_to_u8(linear_to_srgb(spec)), "RGB").save(out / "specular.png")


def _downsample(premult: FloatArray, size: tuple[int, int]) -> FloatArray:
    """Reduce con Lanczos cada canal (premultiplicado, en lineal) a `size` = (W, H)."""
    h, w = premult.shape[:2]
    if (w, h) == size:
        return premult
    out = np.empty((size[1], size[0], premult.shape[2]), np.float32)
    for c in range(premult.shape[2]):
        channel = Image.fromarray(np.ascontiguousarray(premult[..., c]), "F")
        out[..., c] = np.asarray(channel.resize(size, Image.Resampling.LANCZOS))
    return out


# Margen (mm) alrededor de un encuadre parcial dentro del cual se conservan las
# puntadas, para que el AO y las sombras del borde sean correctos.
FRAME_MARGIN_MM = 3.0


def render_stitches(
    stitches: StitchData,
    options: RenderOptions,
    frame: tuple[float, float, float, float] | None = None,
) -> tuple[Image.Image, Timings]:
    """Renderiza segmentos ya extraídos. Devuelve la imagen RGBA y el tiempo por etapa."""
    image, timings, _, _ = render_with_gbuffer(stitches, options, frame)
    return image, timings


def render_with_gbuffer(
    stitches: StitchData,
    options: RenderOptions,
    frame: tuple[float, float, float, float] | None = None,
    bounds: tuple[float, float, float, float] | None = None,
) -> tuple[Image.Image, Timings, GBuffer, StitchData]:
    """Como `render_stitches`, y además devuelve el G-buffer y las puntadas usadas.

    El G-buffer está a resolución interna; lo usan las herramientas de calibración.

    `frame = (x0, y0, x1, y1)` en mm limita el render a esa ventana del diseño
    (sin padding); se usa para calibrar sobre recortes a resolución completa.

    `bounds = (x0, y0, x1, y1)` en mm fija el encuadre (con padding) en lugar del de las
    puntadas: la animación lo usa para que todas las fases del cosido compartan imagen.
    """
    options.validate()
    if stitches.count == 0:
        raise EmbroideryError("El diseño no tiene puntadas visibles.")
    if bounds is None:
        bounds = stitches.bounds
    if frame is not None:
        lo = np.minimum(stitches.p0, stitches.p1)
        hi = np.maximum(stitches.p0, stitches.p1)
        m = FRAME_MARGIN_MM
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
    gb = rasterize(stitches, transform, options)
    lap("gbuffer", t)
    size = (transform.out_width, transform.out_height)
    image = shade_gbuffer(gb, stitches, options, size, timings)
    timings["total"] = sum(timings.values())
    return image, timings, gb, stitches


def shade_gbuffer(
    gb: GBuffer,
    stitches: StitchData,
    options: RenderOptions,
    size: tuple[int, int],
    timings: Timings | None = None,
) -> Image.Image:
    """Sombrea un G-buffer ya rasterizado y lo reduce a `size = (W, H)`.

    `gb.stitch_id` indexa `stitches` (puede ser un G-buffer de una ventana de la imagen,
    como los que usa la animación). Si se da `timings`, suma en él el tiempo por etapa.
    """
    timings = timings if timings is not None else {}
    rng = np.random.default_rng(int(options.seed))

    def lap(name: str, start: float) -> float:
        now = time.perf_counter()
        timings[name] = timings.get(name, 0.0) + (now - start)
        return now

    t = time.perf_counter()
    lengths = stitches.lengths
    pack_threads(gb, lengths, options.packing, stitches.turn)
    t = lap("empaquetado", t)

    grad = shading.relief_gradient(gb, options)
    t = lap("relieve", t)

    light, half = shading.light_vectors(options)
    ao = lighting_fx.ambient_occlusion(gb, lengths, options, stitches.turn)
    t = lap("ao", t)
    shadow = lighting_fx.self_shadow(gb, light, options)
    shadow *= lighting_fx.turn_darkening(gb, lengths, stitches.turn, options)
    cast = lighting_fx.drop_shadow(gb, light, options)
    t = lap("sombras", t)

    variation = shading.thread_variation(gb, stitches.order, options, stitches.turn)
    rgb = np.empty(gb.shape + (3,), np.float32)
    keep_debug = bool(options.debug_buffers)
    normals = np.empty(gb.shape + (3,), np.float32) if keep_debug else None
    diffuse = np.empty(gb.shape, np.float32) if keep_debug else None
    spec = np.empty(gb.shape + (3,), np.float32) if keep_debug else None

    def shade(sl: slice) -> None:
        """Normales e iluminación de una franja de filas (píxel a píxel)."""
        part = gb.rows(sl)
        offset = shading.satin_phase_offset(part, stitches.order, stitches.turn, options)
        n = shading.normals_from(part, lengths, (grad[0][sl], grad[1][sl]), options, offset)
        d = shading.wrapped_diffuse(n, light, options.wrap)
        primary, secondary = shading.kajiya_kay(n, part.tangent, half, options)
        lit, s_rgb = shading.compose_lighting(
            part.color, ao[sl], d, primary, secondary, shadow[sl], options
        )
        # La variación de fibra modula toda la luz reflejada (cuerpo y brillo): así
        # también se aprecia en hilos oscuros, donde casi todo es especular.
        cavity = shading.thread_cavity(part, options, stitches.turn, lengths, offset)
        cavity *= variation[sl]
        lit *= cavity[..., None]
        shading.highlight_shoulder(lit, options.highlight_shoulder)
        rgb[sl] = lit
        if normals is not None and diffuse is not None and spec is not None:
            normals[sl], diffuse[sl], spec[sl] = n, d, s_rgb

    for_each_strip(shade, gb.shape[0])
    t = lap("iluminacion", t)

    if options.debug_buffers and normals is not None and diffuse is not None and spec is not None:
        _save_debug(options.debug_buffers, gb, normals, ao, shadow, diffuse, spec)
        t = lap("debug", t)

    # Composición: fondo -> sombra proyectada -> bordado (premultiplicado, lineal).
    alpha = gb.alpha
    close_pinholes(rgb, alpha, gb.px_per_mm)
    bg = background.make_background(gb.shape, gb.px_per_mm, options, rng)
    premult = np.empty(gb.shape + (4,), np.float32)
    np.multiply(rgb, alpha[..., None], out=premult[..., :3])
    if bg is None:
        premult[..., 3] = alpha + (1.0 - alpha) * cast
    else:
        premult[..., :3] += bg * ((1.0 - cast) * (1.0 - alpha))[..., None]
        premult[..., 3] = 1.0
    t = lap("fondo", t)

    small = _downsample(premult, size)
    a_out = np.clip(small[..., 3], 0.0, 1.0)
    inv = np.zeros_like(a_out)
    np.divide(1.0, a_out, out=inv, where=a_out > 1e-4)
    out = np.empty(small.shape, np.uint8)
    out[..., :3] = _to_u8(linear_to_srgb(small[..., :3] * inv[..., None]))
    out[..., 3] = _to_u8(a_out)
    out[out[..., 3] == 0] = 0
    image = Image.fromarray(out, "RGBA")
    lap("post", t)
    return image


# Huecos que se cierran (mm de ancho como mucho, ver `close_pinholes`) y luz que les llega.
PINHOLE_MM = 0.25
PINHOLE_SHADE = 0.3


def close_pinholes(rgb: NDArray[np.float32], alpha: NDArray[np.float32], px_per_mm: float) -> None:
    """Cierra los huecos diminutos dentro del bordado (modifica `rgb` y `alpha`).

    En un relleno, los extremos de las puntadas se afinan y entre filas quedan agujeros de
    menos de `PINHOLE_MM` alineados en diagonal (el dibujo del tatami). En la tela no se ve el
    fondo por ahí: hay hilo apretado en sombra. Aquí eran transparentes y, sobre un fondo claro,
    se veían como rayas blancas. Se rellenan con el color del hilo de alrededor, en sombra
    (`PINHOLE_SHADE`). Los huecos más anchos (entre letras, el interior de una «o») no cambian.
    """
    from scipy import ndimage

    r = 0.5 * PINHOLE_MM * px_per_mm
    if r < 0.5:
        return
    solid = alpha > 0.5
    if not solid.any():
        return
    # Cierre morfológico con un disco de radio r: dilatar y erosionar con distancias. La primera
    # da también el píxel de hilo más cercano, que presta su color al hueco.
    dist, (iy, ix) = ndimage.distance_transform_edt(~solid, return_indices=True)
    near = dist <= r
    closed = near & ~(ndimage.distance_transform_edt(near) <= r)
    ys, xs = np.nonzero(closed & (alpha < 1.0))
    if ys.size == 0:
        return
    a = alpha[ys, xs]
    add = 1.0 - a
    col = rgb[iy[ys, xs], ix[ys, xs]] * np.float32(PINHOLE_SHADE)
    rgb[ys, xs] = rgb[ys, xs] * a[:, None] + col * add[:, None]
    alpha[ys, xs] = 1.0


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
    "raster_backend",
    "render_file",
    "render_file_timed",
    "render_pattern",
    "render_stitches",
    "render_with_gbuffer",
    "shade_gbuffer",
]
