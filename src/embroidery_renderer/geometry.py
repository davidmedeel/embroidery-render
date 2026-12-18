"""Rasterizado de las puntadas a un G-buffer.

Cada puntada se pinta, en orden de cosido, sobre el slice de su bounding box.
Hay dos implementaciones con la misma semántica:

* NumPy puro (siempre disponible): bucle Python por puntada con el trabajo de
  cada bbox vectorizado.
* Numba (extra opcional `[fast]`): el mismo algoritmo compilado, ~30× más rápido.

Se elige Numba si está instalado; `EMBROIDERY_RENDER_NO_NUMBA=1` fuerza NumPy.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .config import RenderOptions
from .parser import StitchData

# Ancho (px internos) de la rampa smoothstep que antialiasa el borde del hilo.
EDGE_AA_PX = 1.0
# El hilo sobresale de cada punto de aguja esta fracción de su radio, para que
# las puntadas consecutivas se toquen sin dejar un hueco en el vértice.
CAP_RATIO = 0.6
# Fracción de la altura que conserva el hilo justo en el punto de aguja.
TAPER_FLOOR = 0.25
# Longitud (mm) a partir de la cual una puntada alcanza todo su arqueo (`loft`);
# las más cortas se arquean en proporción, para no crear pendientes irreales.
LOFT_FULL_LENGTH_MM = 3.0
# Puntadas más largas que esto se aplanan: el hilo tenso de un satén ancho no se arquea más,
# así que la altura del arco baja con (LOFT_FLAT_FROM_MM / L)^LOFT_LONG_EXPONENT.
LOFT_FLAT_FROM_MM = 4.0
LOFT_LONG_EXPONENT = 0.6
# Satén ancho: entre estas longitudes (mm) la puntada pasa de «satén corto» (columna lisa y
# sedosa) a «satén largo», donde los hilos se separan y se ve cada uno (ver
# `long_stitch_weight`). LONG_SATIN_RESTORE es la parte de la textura que se recupera.
LONG_SATIN_FROM_MM = 3.5
LONG_SATIN_TO_MM = 7.0
LONG_SATIN_RESTORE = 0.7
# Parte del aplanado del empaquetado que se deshace en el satén largo (ver `pack_threads`).
LONG_PACK_ROUND = 0.8
# Cobertura mínima para que una puntada se apropie del `stitch_id` de un píxel.
ID_ALPHA_THRESHOLD = 0.5


@dataclass
class GBuffer:
    """Buffers por píxel a resolución interna."""

    color: NDArray[np.float32]  # (H, W, 3) RGB lineal
    height: NDArray[np.float32]  # (H, W) altura en mm
    tangent: NDArray[np.float32]  # (H, W, 2) dirección unitaria del hilo
    u_mm: NDArray[np.float32]  # (H, W) distancia a lo largo de la puntada, mm
    v: NDArray[np.float32]  # (H, W) distancia perpendicular normalizada [-1, 1]
    alpha: NDArray[np.float32]  # (H, W) cobertura
    stitch_id: NDArray[np.int32]  # (H, W) índice de la puntada visible, -1 = fondo
    px_per_mm: float  # escala interna
    # (H, W) posición dentro de la franja visible del hilo, 0 = lomo, 1 = borde.
    # La rellena `pack_threads`; si es None se usa |v|.
    strip: NDArray[np.float32] | None = None
    # Fila de la imagen completa en la que empieza este buffer (las franjas son vistas).
    row0: int = 0
    # Píxel interno (x, y) donde cae el origen del diseño: los patrones que dependen de la
    # posición (torsión, grano) se calculan en mm del diseño y no cambian con el encuadre.
    origin: tuple[float, float] = (0.0, 0.0)

    @property
    def shape(self) -> tuple[int, int]:
        return self.height.shape[0], self.height.shape[1]

    def strip_pos(self) -> NDArray[np.float32]:
        """Posición en la franja visible (0 lomo, 1 borde) o |v| si no hay empaquetado."""
        if self.strip is not None:
            return self.strip
        return np.abs(self.v)

    def rows(self, sl: slice) -> GBuffer:
        """Vista (sin copia) de una franja de filas."""
        return GBuffer(
            color=self.color[sl],
            height=self.height[sl],
            tangent=self.tangent[sl],
            u_mm=self.u_mm[sl],
            v=self.v[sl],
            alpha=self.alpha[sl],
            stitch_id=self.stitch_id[sl],
            px_per_mm=self.px_per_mm,
            strip=None if self.strip is None else self.strip[sl],
            row0=self.row0 + (sl.start or 0),
            origin=self.origin,
        )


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


DEFAULT_WIDTH_PX = 1200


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


def loft_amplitude(length_mm: NDArray[Any], loft: float) -> NDArray[np.float32]:
    """Altura (mm) del arco de cada puntada según su longitud.

    `loft · min(1, L / LOFT_FULL_LENGTH_MM)`, y para `L > LOFT_FLAT_FROM_MM` además
    `· (LOFT_FLAT_FROM_MM / L)^LOFT_LONG_EXPONENT`: una puntada corta apenas se levanta y
    una muy larga (satén sin dividir) queda más plana. Es la única fuente de esta fórmula:
    la usan el rasterizado, las normales y la oclusión.
    """
    length = np.asarray(length_mm, dtype=np.float32)
    factor = np.minimum(np.float32(1.0), length / np.float32(LOFT_FULL_LENGTH_MM))
    long = length > np.float32(LOFT_FLAT_FROM_MM)
    flat = (np.float32(LOFT_FLAT_FROM_MM) / np.maximum(length, np.float32(1e-6))) ** np.float32(
        LOFT_LONG_EXPONENT
    )
    factor = np.where(long, factor * flat, factor)
    return (np.float32(loft) * factor).astype(np.float32)


def long_stitch_weight(length_mm: NDArray[Any]) -> NDArray[np.float32]:
    """0 para puntadas cortas y 1 para las muy largas: `smoothstep(FROM, TO, L)`."""
    length = np.asarray(length_mm, dtype=np.float32)
    t = np.clip(
        (length - np.float32(LONG_SATIN_FROM_MM))
        / np.float32(LONG_SATIN_TO_MM - LONG_SATIN_FROM_MM),
        0.0,
        1.0,
    )
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _smoothstep01(t: NDArray[Any]) -> NDArray[np.float32]:
    c = np.clip(t, 0.0, 1.0).astype(np.float32, copy=False)
    return c * c * (np.float32(3.0) - np.float32(2.0) * c)


def _raster_numpy(
    p0: NDArray[np.float32],
    p1: NDArray[np.float32],
    col: NDArray[np.float32],
    color_pm: NDArray[np.float32],
    height: NDArray[np.float32],
    tan_pm: NDArray[np.float32],
    u_pm: NDArray[np.float32],
    v_pm: NDArray[np.float32],
    alpha: NDArray[np.float32],
    sid: NDArray[np.int32],
    radius: float,
    thread_h: float,
    taper_px: float,
    compress: float,
    max_h: float,
    inv_scale: float,
    amps: NDArray[np.float32],
    loft_shape: float,
) -> None:
    """Implementación de referencia en NumPy (ver `_raster_scalar` para la versión compilada)."""
    hh, ww = height.shape
    cap = radius * CAP_RATIO
    margin = radius + cap + EDGE_AA_PX + 1.0
    f32 = np.float32
    for i in range(p0.shape[0]):
        x0, y0 = float(p0[i, 0]), float(p0[i, 1])
        x1, y1 = float(p1[i, 0]), float(p1[i, 1])
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        tx, ty = dx / length, dy / length
        xa = max(int(math.floor(min(x0, x1) - margin)), 0)
        xb = min(int(math.ceil(max(x0, x1) + margin)) + 1, ww)
        ya = max(int(math.floor(min(y0, y1) - margin)), 0)
        yb = min(int(math.ceil(max(y0, y1) + margin)) + 1, hh)
        if xa >= xb or ya >= yb:
            continue
        rx = (np.arange(xa, xb, dtype=f32) + f32(0.5 - x0))[None, :]
        ry = (np.arange(ya, yb, dtype=f32) + f32(0.5 - y0))[:, None]
        along = rx * f32(tx) + ry * f32(ty)
        perp = ry * f32(tx) - rx * f32(ty)
        d_end = np.minimum(along + f32(cap), f32(length + cap) - along)
        a = _smoothstep01((f32(radius) - np.abs(perp)) / f32(EDGE_AA_PX) + f32(0.5))
        a *= _smoothstep01(d_end / f32(EDGE_AA_PX) + f32(0.5))
        a_sum = float(a.sum())
        if a_sum <= 0.0:
            continue
        sl = (slice(ya, yb), slice(xa, xb))
        h_old = height[sl]
        # Relieve: el hilo se apoya sobre la media de lo que tiene debajo, aplastado.
        base = compress * float((h_old * a).sum()) / a_sum
        v = np.clip(perp / f32(radius), -1.0, 1.0)
        taper_len = min(taper_px, 0.5 * (length + 2.0 * cap))
        taper = f32(TAPER_FLOOR) + f32(1.0 - TAPER_FLOOR) * _smoothstep01(d_end / f32(taper_len))
        u_px = np.clip(along, 0.0, f32(length))
        amp = float(amps[i])
        arch = f32(amp) * np.maximum(np.sin(u_px * f32(math.pi / length)), 0.0) ** f32(loft_shape)
        h_new = np.minimum(
            f32(base) + f32(thread_h) * np.sqrt(1.0 - v * v) * taper + arch, f32(max_h)
        )
        covered = a > 0.0
        height[sl] = np.where(covered, np.maximum(h_old, h_new), h_old)
        inv = 1.0 - a
        cp = color_pm[sl]
        cp *= inv[..., None]
        cp += a[..., None] * col[i]
        tp = tan_pm[sl]
        tp *= inv[..., None]
        tp[..., 0] += a * f32(tx)
        tp[..., 1] += a * f32(ty)
        up = u_pm[sl]
        up *= inv
        up += a * (u_px * f32(inv_scale))
        vp = v_pm[sl]
        vp *= inv
        vp += a * v
        ap = alpha[sl]
        ap *= inv
        ap += a
        sid[sl][a >= ID_ALPHA_THRESHOLD] = i


def _raster_scalar(  # pragma: no cover - se ejecuta compilada por numba
    p0: NDArray[np.float32],
    p1: NDArray[np.float32],
    col: NDArray[np.float32],
    color_pm: NDArray[np.float32],
    height: NDArray[np.float32],
    tan_pm: NDArray[np.float32],
    u_pm: NDArray[np.float32],
    v_pm: NDArray[np.float32],
    alpha: NDArray[np.float32],
    sid: NDArray[np.int32],
    radius: float,
    thread_h: float,
    taper_px: float,
    compress: float,
    max_h: float,
    inv_scale: float,
    amps: NDArray[np.float32],
    loft_shape: float,
) -> None:
    """Mismo algoritmo que `_raster_numpy`, escrito con bucles escalares para numba."""
    hh, ww = height.shape
    cap = radius * CAP_RATIO
    margin = radius + cap + EDGE_AA_PX + 1.0
    for i in range(p0.shape[0]):
        x0 = p0[i, 0]
        y0 = p0[i, 1]
        dx = p1[i, 0] - x0
        dy = p1[i, 1] - y0
        length = math.sqrt(dx * dx + dy * dy)
        if length < 1e-6:
            continue
        tx = dx / length
        ty = dy / length
        xa = max(int(math.floor(min(x0, p1[i, 0]) - margin)), 0)
        xb = min(int(math.ceil(max(x0, p1[i, 0]) + margin)) + 1, ww)
        ya = max(int(math.floor(min(y0, p1[i, 1]) - margin)), 0)
        yb = min(int(math.ceil(max(y0, p1[i, 1]) + margin)) + 1, hh)
        if xa >= xb or ya >= yb:
            continue
        reach = radius + EDGE_AA_PX
        # Pasada 1: altura media bajo la huella.
        a_sum = 0.0
        h_sum = 0.0
        for y in range(ya, yb):
            ry = y + 0.5 - y0
            # Tramo de la fila que corta el rectángulo girado de la puntada.
            lo_x = float(xa)
            hi_x = float(xb)
            if abs(ty) > 1e-6:
                e0 = (ry * tx - reach) / ty
                e1 = (ry * tx + reach) / ty
                lo_x = max(lo_x, min(e0, e1) + x0 - 1.0)
                hi_x = min(hi_x, max(e0, e1) + x0 + 1.0)
            if abs(tx) > 1e-6:
                e0 = (-cap - 1.0 - ry * ty) / tx
                e1 = (length + cap + 1.0 - ry * ty) / tx
                lo_x = max(lo_x, min(e0, e1) + x0 - 1.0)
                hi_x = min(hi_x, max(e0, e1) + x0 + 1.0)
            if hi_x <= lo_x:
                continue
            for x in range(int(lo_x), min(int(hi_x) + 1, xb)):
                rx = x + 0.5 - x0
                perp = ry * tx - rx * ty
                e = (radius - abs(perp)) / EDGE_AA_PX + 0.5
                if e <= 0.0:
                    continue
                along = rx * tx + ry * ty
                d_end = min(along + cap, length + cap - along)
                f = d_end / EDGE_AA_PX + 0.5
                if f <= 0.0:
                    continue
                e = min(e, 1.0)
                f = min(f, 1.0)
                a = (e * e * (3.0 - 2.0 * e)) * (f * f * (3.0 - 2.0 * f))
                a_sum += a
                h_sum += a * height[y, x]
        if a_sum <= 0.0:
            continue
        base = compress * h_sum / a_sum
        taper_len = min(taper_px, 0.5 * (length + 2.0 * cap))
        amp = float(amps[i])
        c0 = col[i, 0]
        c1 = col[i, 1]
        c2 = col[i, 2]
        # Pasada 2: escritura.
        for y in range(ya, yb):
            ry = y + 0.5 - y0
            # Tramo de la fila que corta el rectángulo girado de la puntada.
            lo_x = float(xa)
            hi_x = float(xb)
            if abs(ty) > 1e-6:
                e0 = (ry * tx - reach) / ty
                e1 = (ry * tx + reach) / ty
                lo_x = max(lo_x, min(e0, e1) + x0 - 1.0)
                hi_x = min(hi_x, max(e0, e1) + x0 + 1.0)
            if abs(tx) > 1e-6:
                e0 = (-cap - 1.0 - ry * ty) / tx
                e1 = (length + cap + 1.0 - ry * ty) / tx
                lo_x = max(lo_x, min(e0, e1) + x0 - 1.0)
                hi_x = min(hi_x, max(e0, e1) + x0 + 1.0)
            if hi_x <= lo_x:
                continue
            for x in range(int(lo_x), min(int(hi_x) + 1, xb)):
                rx = x + 0.5 - x0
                perp = ry * tx - rx * ty
                e = (radius - abs(perp)) / EDGE_AA_PX + 0.5
                if e <= 0.0:
                    continue
                along = rx * tx + ry * ty
                d_end = min(along + cap, length + cap - along)
                f = d_end / EDGE_AA_PX + 0.5
                if f <= 0.0:
                    continue
                e = min(e, 1.0)
                f = min(f, 1.0)
                a = (e * e * (3.0 - 2.0 * e)) * (f * f * (3.0 - 2.0 * f))
                if a <= 0.0:
                    continue
                v = perp / radius
                if v > 1.0:
                    v = 1.0
                elif v < -1.0:
                    v = -1.0
                t = d_end / taper_len
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                taper = TAPER_FLOOR + (1.0 - TAPER_FLOOR) * (t * t * (3.0 - 2.0 * t))
                uu = along
                if uu < 0.0:
                    uu = 0.0
                elif uu > length:
                    uu = length
                h_new = (
                    base
                    + thread_h * math.sqrt(1.0 - v * v) * taper
                    + amp * max(math.sin(uu * math.pi / length), 0.0) ** loft_shape
                )
                if h_new > max_h:
                    h_new = max_h
                if h_new > height[y, x]:
                    height[y, x] = h_new
                inv = 1.0 - a
                color_pm[y, x, 0] = color_pm[y, x, 0] * inv + a * c0
                color_pm[y, x, 1] = color_pm[y, x, 1] * inv + a * c1
                color_pm[y, x, 2] = color_pm[y, x, 2] * inv + a * c2
                tan_pm[y, x, 0] = tan_pm[y, x, 0] * inv + a * tx
                tan_pm[y, x, 1] = tan_pm[y, x, 1] * inv + a * ty
                u_pm[y, x] = u_pm[y, x] * inv + a * uu * inv_scale
                v_pm[y, x] = v_pm[y, x] * inv + a * v
                alpha[y, x] = alpha[y, x] * inv + a
                if a >= ID_ALPHA_THRESHOLD:
                    sid[y, x] = i


# Empaquetado: nodos a lo largo de la puntada en los que se mide la franja visible,
# y semiancho mínimo (en unidades de v) de esa franja.
PACK_NODES = 6
PACK_MIN_HALF = 0.12
PACK_FLATTEN = 1.0
# Fila de satén que asoma casi entera (la última de un tramo, encima de otro tramo del mismo
# color): su cilindro se limita a este semiancho (unidades de v), como el de sus vecinas. Si no,
# su borde, inclinado del todo, se ve como una línea oscura que cruza la letra.
PACK_ROW_HALF = 0.4
# Una distribución uniforme en [c − h, c + h] tiene desviación típica h / sqrt(3).
_UNIFORM_STD_TO_HALF = math.sqrt(3.0)


def pack_threads(
    gb: GBuffer,
    lengths_mm: NDArray[np.float32],
    packing: float,
    turn: NDArray[np.float32] | None = None,
) -> None:
    """Recentra `v` sobre la franja visible de cada hilo (modifica `gb.v`).

    En un satén denso cada puntada queda tapada en buena parte por la siguiente
    y solo asoma una franja de su cilindro. Los hilos reales no se atraviesan:
    se empaquetan lado a lado y lo que se ve es el lomo de cada uno. Para cada
    puntada y cada tramo de su longitud se estima la franja visible
    `[c − h, c + h]` con la media y la desviación típica de `v` de sus píxeles
    (`h = sqrt(3)·σ`), y se sustituye `v` por `v' = (v − c) / h^(1 − PACK_FLATTEN)`, mezclado con
    `packing` (0 = cilindros originales, 1 = empaquetado completo).
    """
    if packing <= 0.0:
        return
    sid = gb.stitch_id
    valid = sid >= 0
    if not valid.any():
        return
    n = int(lengths_mm.shape[0])
    ids = sid[valid].astype(np.intp)
    v = gb.v[valid].astype(np.float64)
    # Coordenada de nodo en [0, PACK_NODES − 1] a lo largo de la puntada.
    pos = np.clip(gb.u_mm[valid] / np.maximum(lengths_mm[ids], 1e-3), 0.0, 1.0) * (PACK_NODES - 1)
    i0 = np.minimum(pos.astype(np.intp), PACK_NODES - 2)
    frac = (pos - i0).astype(np.float64)

    # Momentos de v por (puntada, nodo), repartidos linealmente entre los dos nodos vecinos.
    size = n * PACK_NODES
    k0 = ids * PACK_NODES + i0
    w0, w1 = 1.0 - frac, frac
    cnt = np.bincount(k0, w0, size) + np.bincount(k0 + 1, w1, size)
    s1 = np.bincount(k0, w0 * v, size) + np.bincount(k0 + 1, w1 * v, size)
    s2 = np.bincount(k0, w0 * v * v, size) + np.bincount(k0 + 1, w1 * v * v, size)
    safe = np.maximum(cnt, 1e-9)
    center = s1 / safe
    half = _UNIFORM_STD_TO_HALF * np.sqrt(np.maximum(s2 / safe - center * center, 0.0))
    half = np.maximum(half, PACK_MIN_HALF)
    empty = cnt < 0.5  # nodo sin píxeles: franja completa
    center[empty] = 0.0
    half[empty] = 1.0

    c = center[k0] * w0 + center[k0 + 1] * w1
    h = half[k0] * w0 + half[k0 + 1] * w1
    # h^(1 − PACK_FLATTEN): con 1 la franja conserva la curvatura del casquete que asoma
    # (pendientes en ±h); con 0 se reescala a un cilindro completo.
    # En el satén largo cada franja visible se sombrea como un hilo entero (exponente → 1):
    # así cada hilo tiene su propio brillo, como en los simuladores.
    # La potencia se calcula por nodo (pocos valores por puntada) y se interpola.
    long_lut = long_stitch_weight(lengths_mm).astype(np.float64)
    exponent = 1.0 - PACK_FLATTEN * (1.0 - LONG_PACK_ROUND * np.repeat(long_lut, PACK_NODES))
    if not bool(np.any(exponent)):
        packed = np.clip(v - c, -1.0, 1.0)
    else:
        scale = half**exponent
        packed = np.clip((v - c) / (scale[k0] * w0 + scale[k0 + 1] * w1), -1.0, 1.0)
    if turn is not None:
        # Filas de satén (el hilo da la vuelta en los dos extremos): cilindro limitado.
        row = np.clip(turn.min(axis=1), 0.0, 1.0).astype(np.float64)[ids]
        limit = np.minimum(1.0, PACK_ROW_HALF / np.maximum(h, 1e-6))
        packed = packed * (1.0 - row + row * limit)
    # Posición normalizada en la franja visible (para el surco entre hilos).
    strip = np.abs(v)
    strip += packing * (np.clip(np.abs(v - c) / h, 0.0, 1.0) - strip)
    full = np.abs(gb.v)
    full[valid] = strip.astype(np.float32)
    gb.strip = full
    gb.v[valid] = (v + packing * (packed - v)).astype(np.float32)


RasterKernel = Callable[..., None]


def _select_kernel() -> tuple[RasterKernel, str]:
    """Devuelve el kernel disponible más rápido y su nombre."""
    if os.environ.get("EMBROIDERY_RENDER_NO_NUMBA", "") not in ("", "0"):
        return _raster_numpy, "numpy"
    try:
        import numba
    except Exception:  # numba ausente o incompatible con este NumPy
        return _raster_numpy, "numpy"
    try:
        compiled: Any = numba.njit(cache=True, nogil=True)(_raster_scalar)
    except Exception:
        return _raster_numpy, "numpy"
    return compiled, "numba"


_KERNEL: tuple[RasterKernel, str] | None = None


def raster_backend(force_numpy: bool = False) -> tuple[RasterKernel, str]:
    """Kernel de rasterizado en uso (`numba` o `numpy`)."""
    global _KERNEL
    if force_numpy:
        return _raster_numpy, "numpy"
    if _KERNEL is None:
        _KERNEL = _select_kernel()
    return _KERNEL


class RasterCanvas:
    """Acumuladores del rasterizado: se pueden pintar puntadas por tandas, en orden.

    El rasterizado es un «painter's algorithm» sobre buffers premultiplicados, así que pintar
    las puntadas `[0, a)` y después `[a, b)` da lo mismo que pintar `[0, b)` de una vez. La
    animación lo aprovecha para no volver a pintar lo ya cosido en cada fase.
    """

    def __init__(
        self, transform: Transform, opts: RenderOptions, *, force_numpy: bool = False
    ) -> None:
        hh, ww = transform.height, transform.width
        self.transform = transform
        self.opts = opts
        self.force_numpy = force_numpy
        self.color_pm = np.zeros((hh, ww, 3), np.float32)
        self.height = np.zeros((hh, ww), np.float32)
        self.tan_pm = np.zeros((hh, ww, 2), np.float32)
        self.u_pm = np.zeros((hh, ww), np.float32)
        self.v_pm = np.zeros((hh, ww), np.float32)
        self.alpha = np.zeros((hh, ww), np.float32)
        self.sid: NDArray[np.int32] = np.full((hh, ww), -1, np.int32)

    def draw(self, stitches: StitchData, first_id: int = 0) -> None:
        """Pinta `stitches` encima de lo ya pintado; sus `stitch_id` empiezan en `first_id`."""
        if stitches.count == 0:
            return
        transform, opts = self.transform, self.opts
        s = np.float32(transform.scale)
        off = np.array([transform.offset_x, transform.offset_y], dtype=np.float32)
        order = np.argsort(stitches.order, kind="stable")
        p0 = np.ascontiguousarray(stitches.p0[order] * s + off, dtype=np.float32)
        p1 = np.ascontiguousarray(stitches.p1[order] * s + off, dtype=np.float32)
        col = np.ascontiguousarray(stitches.color[order], dtype=np.float32)
        # El kernel escribe la posición en el orden de pintado; luego se pasa a índice global.
        sid = self.sid if first_id == 0 else np.full_like(self.sid, -1)
        width_px = opts.thread_width * transform.scale
        kernel, _ = raster_backend(self.force_numpy)
        seg_mm = np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]) / np.float32(transform.scale)
        amps = loft_amplitude(seg_mm, opts.loft)
        kernel(
            p0, p1, col, self.color_pm, self.height, self.tan_pm, self.u_pm, self.v_pm,
            self.alpha, sid,
            float(width_px / 2.0),
            float(opts.thread_width * opts.thread_height),
            float(opts.taper_length * transform.scale),
            float(opts.compress),
            float(opts.max_height),
            float(1.0 / transform.scale),
            amps,
            float(opts.loft_shape),
        )  # fmt: skip
        if first_id == 0 and np.array_equal(order, np.arange(order.size)):
            return
        lut = (order + first_id).astype(np.int32)
        mask = sid >= 0
        self.sid[mask] = lut[sid[mask]]

    def gbuffer(
        self, rows: slice = slice(None), cols: slice = slice(None), *, copy: bool = True
    ) -> GBuffer:
        """G-buffer (valores directos, no premultiplicados) de una ventana de la imagen.

        Con `copy=False` se reutilizan los acumuladores (más rápido, pero el lienzo deja de
        servir para seguir pintando); es lo que hace `rasterize`.
        """
        sl = (rows, cols)

        def take(arr: NDArray[Any]) -> NDArray[Any]:
            return arr[sl].copy() if copy else arr[sl]

        alpha = take(self.alpha)
        inv_a = np.zeros_like(alpha)
        np.divide(1.0, alpha, out=inv_a, where=alpha > 1e-6)
        color = take(self.color_pm)
        color *= inv_a[..., None]
        u = take(self.u_pm)
        u *= inv_a
        v = take(self.v_pm)
        v *= inv_a
        np.clip(v, -1.0, 1.0, out=v)
        tan = take(self.tan_pm)
        norm = np.sqrt(tan[..., 0] ** 2 + tan[..., 1] ** 2)
        np.maximum(norm, 1e-6, out=norm)
        tan /= norm[..., None]
        y0 = rows.start or 0
        x0 = cols.start or 0
        return GBuffer(
            color=color,
            height=take(self.height),
            tangent=tan,
            u_mm=u,
            v=v,
            alpha=alpha,
            stitch_id=take(self.sid),
            px_per_mm=float(self.transform.scale),
            origin=(float(self.transform.offset_x) - x0, float(self.transform.offset_y) - y0),
        )


def rasterize(
    stitches: StitchData,
    transform: Transform,
    opts: RenderOptions,
    *,
    force_numpy: bool = False,
) -> GBuffer:
    """Pinta todas las puntadas en orden de cosido y devuelve el G-buffer.

    Perfil de cada hilo: `h = thread_h · sqrt(1 − v²) · taper(u) + loft · sin(π·u/L)^q`
    (el segundo término es el arqueo de la puntada entre sus dos puntos de aguja).
    Acumulación: `base = compress · mean(height bajo la huella)`,
    `h_new = min(base + h, max_height)` y `height = max(old, h_new)`.
    Color, tangente, `u` y `v` se mezclan con alpha («over» premultiplicado).
    """
    canvas = RasterCanvas(transform, opts, force_numpy=force_numpy)
    canvas.draw(stitches)
    return canvas.gbuffer(copy=False)
