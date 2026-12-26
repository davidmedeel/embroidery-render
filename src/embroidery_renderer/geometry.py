"""Qué puntada se ve en cada píxel, y de qué color.

Las puntadas se pintan en orden de cosido y cada una tapa a las anteriores con la silueta de su
cordón. Primero se anota en cada píxel interno el número de la puntada visible; después se
sombrea solo lo que se ve y se promedia a la resolución final.

Hay dos implementaciones con el mismo resultado: NumPy puro (siempre disponible) y Numba (extra
opcional `[fast]`), mucho más rápida. Se elige Numba si está instalado;
`EMBROIDERY_RENDER_NO_NUMBA=1` fuerza NumPy.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import thread
from .config import RenderOptions
from .parallel import for_each_strip
from .parser import StitchData
from .thread import ThreadModel, ThreadTable, thread_model, thread_table

DEFAULT_WIDTH_PX = 1200


@dataclass
class Transform:
    """Paso de mm del diseño a píxeles internos."""

    scale: float  # px internos por mm
    offset_x: float  # px
    offset_y: float  # px
    width: int  # ancho interno en px
    height: int  # alto interno en px
    out_width: int  # ancho final en px
    out_height: int  # alto final en px


def compute_transform(bounds: tuple[float, float, float, float], opts: RenderOptions) -> Transform:
    """Calcula el tamaño de salida y la escala interna a partir del bbox en mm."""
    min_x, min_y, max_x, max_y = bounds
    span_x = max(max_x - min_x, 1e-3) + 2.0 * opts.padding
    span_y = max(max_y - min_y, 1e-3) + 2.0 * opts.padding
    if opts.px_per_mm is not None:
        ppm = float(opts.px_per_mm)
        out_w = max(1, round(span_x * ppm))
    else:
        out_w = int(opts.width if opts.width is not None else DEFAULT_WIDTH_PX)
        ppm = out_w / span_x
    out_h = max(1, round(span_y * ppm))
    ss = int(opts.supersample)
    scale = ppm * ss
    return Transform(
        scale=scale,
        offset_x=(opts.padding - min_x) * scale,
        offset_y=(opts.padding - min_y) * scale,
        width=out_w * ss,
        height=out_h * ss,
        out_width=out_w,
        out_height=out_h,
    )


# ------------------------------------------------------------------ qué puntada se ve
def _paint_numpy(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    tangent: NDArray[np.float64],
    length: NDArray[np.float64],
    phase: NDArray[np.float64],
    first_id: int,
    ids: NDArray[np.int32],
    scale: float,
    offset: float,
    radius: float,
    k: float,
    bleed: float,
    squeeze: float,
) -> None:
    """Anota en `ids` la puntada visible (ver `_paint_scalar`, la versión compilada)."""
    hh, ww = ids.shape
    m = (offset + radius + bleed) * scale + 1.0
    for i in range(p0.shape[0]):
        if length[i] < 1e-6:
            continue
        x0, y0, x1, y1 = p0[i, 0], p0[i, 1], p1[i, 0], p1[i, 1]
        xa, xb = max(int(min(x0, x1) - m), 0), min(int(max(x0, x1) + m) + 1, ww)
        ya, yb = max(int(min(y0, y1) - m), 0), min(int(max(y0, y1) + m) + 1, hh)
        if xa >= xb or ya >= yb:
            continue
        x = ((np.arange(xa, xb) + 0.5 - x0) / scale)[None, :]
        y = ((np.arange(ya, yb) + 0.5 - y0) / scale)[:, None]
        u = x * tangent[i, 0] + y * tangent[i, 1]
        v = np.abs(y * tangent[i, 0] - x * tangent[i, 1]) * squeeze
        inside = (u >= -bleed) & (u <= length[i] + bleed)
        inside &= v <= radius + offset * np.abs(np.cos(k * u + phase[i]))
        ids[ya:yb, xa:xb][inside] = first_id + i


def _paint_scalar(  # pragma: no cover - se ejecuta compilada por numba
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    tangent: NDArray[np.float64],
    length: NDArray[np.float64],
    phase: NDArray[np.float64],
    first_id: int,
    ids: NDArray[np.int32],
    scale: float,
    offset: float,
    radius: float,
    k: float,
    bleed: float,
    squeeze: float,
) -> None:
    hh, ww = ids.shape
    reach = offset + radius
    m = (reach + bleed) * scale + 1.0
    inv = 1.0 / scale
    for i in range(p0.shape[0]):
        size = length[i]
        if size < 1e-6:
            continue
        x0, y0 = p0[i, 0], p0[i, 1]
        tx, ty = tangent[i, 0], tangent[i, 1]
        ya = max(int(min(y0, p1[i, 1]) - m), 0)
        yb = min(int(max(y0, p1[i, 1]) + m) + 1, hh)
        xa = max(int(min(x0, p1[i, 0]) - m), 0)
        xb = min(int(max(x0, p1[i, 0]) + m) + 1, ww)
        for row in range(ya, yb):
            y = (row + 0.5 - y0) * inv
            # Tramo de la fila que corta el rectángulo de la puntada.
            lo, hi = float(xa), float(xb)
            if abs(ty) > 1e-9:
                e0 = (y * tx - reach - bleed) / ty * scale + x0
                e1 = (y * tx + reach + bleed) / ty * scale + x0
                lo, hi = max(lo, min(e0, e1) - 1.0), min(hi, max(e0, e1) + 1.0)
            if abs(tx) > 1e-9:
                e0 = (-bleed - y * ty) / tx * scale + x0
                e1 = (size + bleed - y * ty) / tx * scale + x0
                lo, hi = max(lo, min(e0, e1) - 1.0), min(hi, max(e0, e1) + 1.0)
            for col in range(int(lo), min(int(hi) + 1, xb)):
                x = (col + 0.5 - x0) * inv
                u = x * tx + y * ty
                if u < -bleed or u > size + bleed:
                    continue
                v = abs(y * tx - x * ty) * squeeze
                if v > radius and v > radius + offset * abs(math.cos(k * u + phase[i])):
                    continue
                ids[row, col] = first_id + i


# --------------------------------------------------------------------- de qué color
def _shade_numpy(
    ids: NDArray[np.int32],
    x_first: float,
    y_first: float,
    ss: int,
    scale: float,
    table: ThreadTable,
    model: ThreadModel,
    out: NDArray[np.float32],
) -> None:
    """Suma en `out` (H, W, 4) el color premultiplicado de cada píxel final."""
    ys, xs = np.nonzero(ids >= 0)
    if ys.size == 0:
        return
    i = ids[ys, xs]
    t = table.tangent[i]
    x = (xs + x_first - table.p0[i, 0]) / scale
    y = (ys + y_first - table.p0[i, 1]) / scale
    rgb = thread.shade_thread(
        x * t[:, 0] + y * t[:, 1], y * t[:, 0] - x * t[:, 1],
        table.length[i], t, table.phase[i], table.color[i], model,
    )  # fmt: skip
    h, w = out.shape[:2]
    cell = (ys // ss) * w + xs // ss
    weight = 1.0 / (ss * ss)
    for c in range(3):
        out[..., c] += (np.bincount(cell, rgb[:, c], h * w) * weight).reshape(h, w)
    out[..., 3] += (np.bincount(cell, minlength=h * w) * weight).reshape(h, w)


def _shade_scalar(  # pragma: no cover - se ejecuta compilada por numba
    ids: NDArray[np.int32],
    x_first: float,
    y_first: float,
    ss: int,
    scale: float,
    p0: NDArray[np.float64],
    tangent: NDArray[np.float64],
    length: NDArray[np.float64],
    phase: NDArray[np.float64],
    color: NDArray[np.float64],
    m: NDArray[np.float64],
    c: NDArray[np.float64],
    out: NDArray[np.float32],
) -> None:
    offset, radius, k, soft2, squeeze = m[0], m[1], m[2], m[3], m[4]
    lx, ly, lz, hx, hy, hz, shininess = m[5], m[6], m[7], m[8], m[9], m[10], m[11]
    relief, round_, weight_u, arc_mm, arc1, arc3 = c[0], c[1], c[2], c[3], c[4], c[5]
    ambient, diffuse_k, gloss_n, top_level = c[6], c[7], c[8], c[9]
    r2 = radius * radius
    share = 1.0 / (ss * ss)
    for row in range(ids.shape[0]):
        for col in range(ids.shape[1]):
            i = ids[row, col]
            if i < 0:
                continue
            tx, ty = tangent[i, 0], tangent[i, 1]
            x = (col + x_first - p0[i, 0]) / scale
            y = (row + y_first - p0[i, 1]) / scale
            size = length[i]
            u = min(max(x * tx + y * ty, 0.0), size)
            v = (y * tx - x * ty) * squeeze
            f = k * u + phase[i]
            cos_f, sin_f = math.cos(f), math.sin(f)
            top, nu, nv = -1e9, 0.0, 0.0
            for sign in (1.0, -1.0):
                cc = sign * offset * cos_f
                s = sign * offset * sin_f
                d = v - cc
                q = r2 - d * d
                height = s + math.sqrt(q) if q > 0.0 else -9.0 - d * d
                if height > top:
                    top = height
                    nv = round_ * d / math.sqrt(max(q + soft2, 1e-9))
                    nu = (k * s * nv - k * cc * relief) * weight_u
            reach = max(min(arc_mm, size * 0.5), 1e-9)
            t = min(max(1.0 - min(u, size - u) / reach, 0.0), 1.0)
            arc = arc1 * t + arc3 * t * t * t
            nu = nu - arc if u < size * 0.5 else nu + arc
            nx = nu * tx - nv * ty
            ny = nu * ty + nv * tx
            inv = 1.0 / math.sqrt(nx * nx + ny * ny + 1.0)
            body = max(ambient + diffuse_k * max((nx * lx + ny * ly + lz) * inv, 0.0), 0.0)
            gloss = shininess * max((nx * hx + ny * hy + hz) * inv, 0.0) ** gloss_n
            oy, ox = row // ss, col // ss
            for ch in range(3):
                level = (color[i, ch] * body + gloss) * c[10 + ch]
                out[oy, ox, ch] += min(level, top_level) * share
            out[oy, ox, 3] += share


_CONSTANTS = np.array(
    [thread.HELIX_RELIEF, thread.STRAND_ROUND, thread.ALONG_WEIGHT, thread.ARC_MM, thread.ARC_1,
     thread.ARC_3, thread.AMBIENT, thread.DIFFUSE, thread.GLOSS, thread.MAX_LEVEL,
     *thread.LIGHT_RGB],
    np.float64,
)  # fmt: skip

Kernel = Callable[..., None]


def _select_kernels() -> tuple[Kernel, Kernel | None, str]:
    """Pintado, sombreado compilado (None = NumPy) y nombre del motor."""
    if os.environ.get("EMBROIDERY_RENDER_NO_NUMBA", "") not in ("", "0"):
        return _paint_numpy, None, "numpy"
    try:
        import numba

        jit: Any = numba.njit(cache=True, nogil=True)
        return jit(_paint_scalar), jit(_shade_scalar), "numba"
    except Exception:  # numba ausente o incompatible con este NumPy
        return _paint_numpy, None, "numpy"


_KERNELS: tuple[Kernel, Kernel | None, str] | None = None


def _kernels(force_numpy: bool = False) -> tuple[Kernel, Kernel | None, str]:
    global _KERNELS
    if force_numpy:
        return _paint_numpy, None, "numpy"
    if _KERNELS is None:
        _KERNELS = _select_kernels()
    return _KERNELS


def raster_backend() -> str:
    """Motor en uso: `numba` o `numpy`."""
    return _kernels()[2]


class RasterCanvas:
    """Lienzo que recuerda la puntada visible en cada píxel interno.

    Se puede pintar por tandas, en orden: pintar `[0, a)` y después `[a, b)` da lo mismo que
    pintar `[0, b)`. La animación lo aprovecha para no repetir lo ya cosido en cada fase.
    """

    def __init__(
        self,
        stitches: StitchData,
        transform: Transform,
        opts: RenderOptions,
        *,
        force_numpy: bool = False,
    ) -> None:
        self.transform = transform
        self.ss = int(opts.supersample)
        self.model = thread_model(opts, transform.scale / self.ss)
        if np.any(np.diff(stitches.order) < 0):
            raise ValueError("Las puntadas deben ir en orden de cosido.")
        self.table = thread_table(
            stitches, transform.scale, transform.offset_x, transform.offset_y,
            left_px=thread.LEFT_PX * self.ss,
        )  # fmt: skip
        self.ids: NDArray[np.int32] = np.full((transform.height, transform.width), -1, np.int32)
        self._paint, self._shade, _ = _kernels(force_numpy)

    def draw(self, start: int = 0, end: int | None = None) -> None:
        """Cose las puntadas `[start, end)` encima de lo que ya hay."""
        t, m = self.table, self.model
        sl = slice(start, end)
        self._paint(
            t.p0[sl], t.p1[sl], t.tangent[sl], t.length[sl], t.phase[sl], start, self.ids,
            self.transform.scale, m.offset, m.radius, m.k, m.bleed, m.squeeze,
        )  # fmt: skip

    def shade(
        self, x0: int = 0, y0: int = 0, x1: int | None = None, y1: int | None = None
    ) -> NDArray[np.float32]:
        """Imagen `(H, W, 4)` sRGB premultiplicada de una ventana, en píxeles finales."""
        x1 = self.transform.out_width if x1 is None else x1
        y1 = self.transform.out_height if y1 is None else y1
        ss, scale = self.ss, self.transform.scale
        out = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
        t = self.table

        def strip(rows: slice) -> None:
            top = (y0 + rows.start) * ss
            ids = self.ids[top : (y0 + rows.stop) * ss, x0 * ss : x1 * ss]
            first = (x0 * ss + 0.5, top + 0.5)
            if self._shade is None:
                _shade_numpy(ids, *first, ss, scale, t, self.model, out[rows])
            else:
                self._shade(
                    ids, *first, ss, scale, t.p0, t.tangent, t.length, t.phase, t.color,
                    self.model.as_array(), _CONSTANTS, out[rows],
                )  # fmt: skip

        for_each_strip(strip, y1 - y0)
        return out

    def top_ids(self, x0: int, y0: int, x1: int, y1: int) -> NDArray[np.int32]:
        """Última puntada visible en cada píxel final de una ventana (-1 = fondo)."""
        ss = self.ss
        ids = self.ids[y0 * ss : y1 * ss, x0 * ss : x1 * ss]
        return ids.reshape(y1 - y0, ss, x1 - x0, ss).max(axis=(1, 3)).astype(np.int32)
