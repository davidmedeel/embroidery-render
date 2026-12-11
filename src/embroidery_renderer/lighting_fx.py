"""Oclusión ambiental multiescala y sombras del heightfield."""

from __future__ import annotations

import math
from functools import partial

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .config import RenderOptions
from .geometry import LOFT_FULL_LENGTH_MM, GBuffer
from .parallel import run_all

FloatArray = NDArray[np.float32]

# Escalas del AO (× ancho de hilo) y su peso.
AO_SIGMAS: tuple[float, ...] = (0.5, 1.0, 2.0)
AO_WEIGHTS: tuple[float, ...] = (0.5, 0.3, 0.2)
# Oscurecimiento extra en los puntos de aguja y en las fronteras entre puntadas.
END_AO = 0.9
EDGE_AO = 0.55
# Oclusión de las partes bajas del arco de la puntada, por unidad de arqueo relativo.
ARCH_AO = 0.5
# Alcance del oscurecimiento por giro, como fracción de la longitud de la puntada.
TURN_REACH = 0.4
# Autosombra: número de pasos y alcance del rayo (× ancho de hilo).
SHADOW_STEPS = 12
SHADOW_REACH_WIDTHS = 3.0
# Transición (× altura de hilo) entre «iluminado» y «ocluido»; evita bordes duros.
SHADOW_SOFT_HEIGHT = 0.35
# Sombra proyectada sobre el fondo: altura a la que se supone el bordado (mm).
DROP_SHADOW_HEIGHT_MM = 0.6


def _shifted(arr: FloatArray, dy: int, dx: int) -> FloatArray:
    """Devuelve `out[y, x] = arr[y + dy, x + dx]` rellenando con 0 fuera de la imagen."""
    h, w = arr.shape
    out = np.zeros_like(arr)
    if abs(dy) >= h or abs(dx) >= w:
        return out
    ys = slice(max(dy, 0), h + min(dy, 0))
    yd = slice(max(-dy, 0), h + min(-dy, 0))
    xs = slice(max(dx, 0), w + min(dx, 0))
    xd = slice(max(-dx, 0), w + min(-dx, 0))
    out[yd, xd] = arr[ys, xs]
    return out


def ambient_occlusion(
    gb: GBuffer, lengths_mm: NDArray[np.float32], opts: RenderOptions
) -> FloatArray:
    """AO multiescala del heightfield más oscurecimiento de extremos y fronteras.

    `ao = clip(1 − ao_strength · (Σ wᵢ · max(0, gauss(h, σᵢ) − h) / thread_h
    + END_AO · extremo + ARCH_AO · arco + EDGE_AO · frontera), 0, 1)` con σᵢ ∈ {0.5, 1, 2} × ancho
    de hilo. `extremo` vale 1 en el punto de aguja (`u` = 0 o L) y cae a 0 en
    `taper_length`; `arco = (loft/thread_h) · (1 − sin(π·u/L)^q)` oscurece las
    partes bajas del arco de la puntada; `frontera` marca los píxeles donde cambia `stitch_id`.
    """
    w_px = opts.thread_width * gb.px_per_mm
    thread_h = max(opts.thread_width * opts.thread_height, 1e-6)
    h = gb.height

    def scale_term(sigma: float, weight: float) -> FloatArray:
        blurred = ndimage.gaussian_filter(h, sigma * w_px, mode="nearest", truncate=2.5)
        blurred -= h
        np.maximum(blurred, 0.0, out=blurred)
        blurred *= np.float32(weight / thread_h)
        return blurred

    tasks = [partial(scale_term, s, w) for s, w in zip(AO_SIGMAS, AO_WEIGHTS, strict=True)]
    terms = run_all(tasks)
    occl = terms[0]
    for term in terms[1:]:
        occl += term

    # Extremos de puntada: distancia al punto de aguja más cercano.
    lut = np.concatenate([lengths_mm.astype(np.float32), np.zeros(1, np.float32)])
    length = lut[gb.stitch_id]
    d_end = np.minimum(gb.u_mm, length - gb.u_mm)
    t = np.clip(d_end / np.float32(max(opts.taper_length, 1e-3)), 0.0, 1.0)
    occl += np.float32(END_AO) * (1.0 - t * t * (3.0 - 2.0 * t))
    # Arco: las zonas bajas de cada puntada quedan enterradas entre las vecinas.
    if opts.loft > 0.0:
        amp = np.float32(opts.loft / thread_h) * np.minimum(
            1.0, length / np.float32(LOFT_FULL_LENGTH_MM)
        )
        x = np.float32(math.pi) * np.clip(gb.u_mm / np.maximum(length, 1e-3), 0.0, 1.0)
        occl += (
            np.float32(ARCH_AO)
            * amp
            * (1.0 - np.maximum(np.sin(x), 0.0) ** np.float32(opts.loft_shape))
        )

    # Fronteras entre puntadas distintas.
    sid = gb.stitch_id
    edge = np.zeros(h.shape, np.float32)
    dx = sid[:, 1:] != sid[:, :-1]
    dy = sid[1:, :] != sid[:-1, :]
    edge[:, 1:] += dx
    edge[:, :-1] += dx
    edge[1:, :] += dy
    edge[:-1, :] += dy
    np.minimum(edge, 1.0, out=edge)
    edge = ndimage.gaussian_filter(edge, max(0.08 * w_px, 0.5), mode="nearest")
    occl += np.float32(EDGE_AO) * edge

    ao = 1.0 - np.float32(opts.ao_strength) * occl
    return np.clip(ao, 0.0, 1.0).astype(np.float32)


def turn_darkening(
    gb: GBuffer, lengths_mm: NDArray[np.float32], turn: NDArray[np.float32], opts: RenderOptions
) -> FloatArray:
    """Oscurecimiento de los extremos donde el hilo gira para volver (satén).

    En un punto de aguja donde el hilo invierte el sentido, el lazo tira del
    extremo hacia abajo y queda hundido entre sus vecinos; donde el hilo sigue
    recto (tatami, pespunte) apenas se hunde. Factor:
    `1 − turn_shadow · giro · (1 − smoothstep(d / (TURN_REACH · L)))`, con `d` la
    distancia al extremo más cercano y `giro ∈ [0, 1]` el de ese extremo.
    """
    if opts.turn_shadow <= 0.0:
        return np.ones(gb.height.shape, np.float32)
    sid = gb.stitch_id
    length = np.concatenate([lengths_mm.astype(np.float32), np.zeros(1, np.float32)])[sid]
    lut = np.concatenate([turn.astype(np.float32), np.zeros((1, 2), np.float32)])
    near_start = gb.u_mm <= 0.5 * length
    d_end = np.where(near_start, gb.u_mm, length - gb.u_mm)
    amount = np.where(near_start, lut[sid, 0], lut[sid, 1])
    t = np.clip(d_end / np.maximum(np.float32(TURN_REACH) * length, 1e-3), 0.0, 1.0)
    fall = 1.0 - t * t * (3.0 - 2.0 * t)
    return (1.0 - np.float32(opts.turn_shadow) * amount * fall).astype(np.float32)


def self_shadow(gb: GBuffer, light: FloatArray, opts: RenderOptions) -> FloatArray:
    """Autosombra por ray-marching del heightfield hacia la luz.

    Un punto p queda ocluido si para algún paso k
    `h(p + k·d) > h(p) + k·paso·tan(elevación)`, con d la dirección horizontal
    hacia la luz. Devuelve un factor en `[1 − shadow_strength, 1]`, suavizado
    con un blur gaussiano de `shadow_softness` anchos de hilo.
    """
    if opts.shadow_strength <= 0.0:
        return np.ones(gb.height.shape, np.float32)
    h = gb.height
    w_px = opts.thread_width * gb.px_per_mm
    thread_h = max(opts.thread_width * opts.thread_height, 1e-6)
    horiz = math.hypot(float(light[0]), float(light[1]))
    if horiz < 1e-4:  # luz cenital: sin sombras
        return np.ones(h.shape, np.float32)
    dx, dy = float(light[0]) / horiz, float(light[1]) / horiz
    tan_el = float(light[2]) / horiz
    step_px = max(SHADOW_REACH_WIDTHS * w_px / SHADOW_STEPS, 1.0)
    soft = np.float32(1.0 / (SHADOW_SOFT_HEIGHT * thread_h))
    occ = np.zeros_like(h)
    seen: set[tuple[int, int]] = set()
    for k in range(1, SHADOW_STEPS + 1):
        ox, oy = round(k * step_px * dx), round(k * step_px * dy)
        if (ox, oy) == (0, 0) or (ox, oy) in seen:
            continue
        seen.add((ox, oy))
        rise = math.hypot(ox, oy) / gb.px_per_mm * tan_el
        excess = _shifted(h, oy, ox)
        excess -= h
        excess -= np.float32(rise)
        excess *= soft
        np.clip(excess, 0.0, 1.0, out=excess)
        np.maximum(occ, excess, out=occ)
    occ = ndimage.gaussian_filter(occ, max(0.3 * opts.shadow_softness * w_px, 0.5), mode="nearest")
    return (1.0 - np.float32(opts.shadow_strength) * occ).astype(np.float32)


def drop_shadow(gb: GBuffer, light: FloatArray, opts: RenderOptions) -> FloatArray:
    """Opacidad de la sombra del bordado sobre el fondo.

    Es el alpha del bordado desplazado en dirección opuesta a la luz
    (`DROP_SHADOW_HEIGHT_MM / tan(elevación)`) y difuminado.
    """
    strength = opts.shadow_strength * opts.drop_shadow
    if strength <= 0.0:
        return np.zeros(gb.height.shape, np.float32)
    horiz = math.hypot(float(light[0]), float(light[1]))
    dist_px = DROP_SHADOW_HEIGHT_MM * gb.px_per_mm * horiz / max(float(light[2]), 0.05)
    if horiz > 1e-4:
        ox = round(float(light[0]) / horiz * dist_px)
        oy = round(float(light[1]) / horiz * dist_px)
    else:
        ox = oy = 0
    # La sombra en p viene del bordado situado hacia la luz.
    shifted = _shifted(gb.alpha, oy, ox)
    sigma = max(opts.shadow_softness * opts.thread_width * gb.px_per_mm, 0.5)
    blurred = ndimage.gaussian_filter(shifted, sigma, mode="constant")
    return np.clip(np.float32(strength) * blurred, 0.0, 1.0).astype(np.float32)
