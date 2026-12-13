"""Oclusión ambiental multiescala y sombras del heightfield."""

from __future__ import annotations

import math
from functools import partial

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .config import RenderOptions
from .geometry import LONG_SATIN_RESTORE, GBuffer, loft_amplitude, long_stitch_weight
from .parallel import run_all, worker_count

FloatArray = NDArray[np.float32]

# Escalas del AO (× ancho de hilo) y su peso.
AO_SIGMAS: tuple[float, ...] = (1.0, 2.0, 4.0)
AO_WEIGHTS: tuple[float, ...] = (0.35, 0.35, 0.3)
# Oscurecimiento extra en los puntos de aguja y en las fronteras entre puntadas.
END_AO = 0.9
EDGE_AO = 0.3
# Oclusión de las partes bajas del arco de la puntada, por unidad de arqueo relativo.
ARCH_AO = 0.5
# Anchura (× ancho de hilo) del difuminado de las fronteras entre puntadas.
EDGE_BLUR_WIDTHS = 0.15
# Fracción del oscurecimiento de frontera que se pierde en puntadas de satén (giro = 1).
SATIN_EDGE_DAMP = 0.6
# Alcance del oscurecimiento por giro, como fracción de la longitud de la puntada.
TURN_REACH = 0.4
# Autosombra: número de pasos y alcance del rayo (× ancho de hilo).
SHADOW_STEPS = 12
SHADOW_REACH_WIDTHS = 3.0
# Transición (× altura de hilo) entre «iluminado» y «ocluido»; evita bordes duros.
SHADOW_SOFT_HEIGHT = 0.35
# Sombra proyectada sobre el fondo: altura a la que se supone el bordado (mm).
DROP_SHADOW_HEIGHT_MM = 0.6
# Por encima de este sigma (px) los desenfoques del AO se calculan a resolución reducida.
BLUR_DOWNSAMPLE_SIGMA = 4.0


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


def _gaussian_fast(arr: FloatArray, sigma: float) -> FloatArray:
    """Desenfoque gaussiano; con sigma grande se hace a resolución reducida.

    Para `sigma > BLUR_DOWNSAMPLE_SIGMA` px se promedia en bloques de `f × f`
    (`f = sigma // BLUR_DOWNSAMPLE_SIGMA`), se desenfoca con `sigma / f` y se vuelve a
    la resolución original con interpolación bilineal. El error es despreciable frente
    al propio radio del desenfoque y el coste baja en `f²`.
    """
    f = int(sigma // BLUR_DOWNSAMPLE_SIGMA)
    if f < 2:
        return ndimage.gaussian_filter(arr, sigma, mode="nearest", truncate=2.5)
    h, w = arr.shape
    hp, wp = -(-h // f) * f, -(-w // f) * f
    padded = np.pad(arr, ((0, hp - h), (0, wp - w)), mode="edge")
    small = padded.reshape(hp // f, f, wp // f, f).mean(axis=(1, 3), dtype=np.float32)
    small = ndimage.gaussian_filter(small, sigma / f, mode="nearest", truncate=2.5)
    # Centros de bloque: el píxel y de la imagen cae en (y + 0.5) / f − 0.5 de `small`.
    ys = (np.arange(h, dtype=np.float32) + 0.5) / f - 0.5
    xs = (np.arange(w, dtype=np.float32) + 0.5) / f - 0.5
    y0 = np.clip(np.floor(ys).astype(np.intp), 0, small.shape[0] - 1)
    x0 = np.clip(np.floor(xs).astype(np.intp), 0, small.shape[1] - 1)
    y1 = np.minimum(y0 + 1, small.shape[0] - 1)
    x1 = np.minimum(x0 + 1, small.shape[1] - 1)
    fy = np.clip(ys - y0, 0.0, 1.0)[:, None].astype(np.float32)
    fx = np.clip(xs - x0, 0.0, 1.0)[None, :].astype(np.float32)
    top = small[y0][:, x0] * (1.0 - fx) + small[y0][:, x1] * fx
    bot = small[y1][:, x0] * (1.0 - fx) + small[y1][:, x1] * fx
    return (top * (1.0 - fy) + bot * fy).astype(np.float32)


def ambient_occlusion(
    gb: GBuffer,
    lengths_mm: NDArray[np.float32],
    opts: RenderOptions,
    turn: NDArray[np.float32] | None = None,
) -> FloatArray:
    """AO multiescala del heightfield más oscurecimiento de extremos y fronteras.

    `ao = clip(1 − ao_strength · (Σ wᵢ · max(0, gauss(h, σᵢ) − h) / thread_h
    + END_AO · extremo + ARCH_AO · arco + EDGE_AO · frontera), 0, 1)` con σᵢ ∈ {1, 2, 4} × ancho
    de hilo. `extremo` vale 1 en el punto de aguja (`u` = 0 o L) y cae a 0 en
    `taper_length`; `arco = (loft/thread_h) · (1 − sin(π·u/L)^q)` oscurece las
    partes bajas del arco de la puntada; `frontera` marca los píxeles donde cambia
    `stitch_id` (con `turn`, atenuada en el satén).
    """
    w_px = opts.thread_width * gb.px_per_mm
    thread_h = max(opts.thread_width * opts.thread_height, 1e-6)
    h = gb.height

    def scale_term(sigma: float, weight: float) -> FloatArray:
        blurred = _gaussian_fast(h, sigma * w_px)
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
        amp = loft_amplitude(lut, opts.loft)[gb.stitch_id] / np.float32(thread_h)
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
    edge = ndimage.gaussian_filter(edge, max(EDGE_BLUR_WIDTHS * w_px, 0.5), mode="nearest")
    if turn is not None:
        # En el satén las puntadas vecinas forman una sola superficie: frontera más suave.
        mean_turn = np.concatenate([turn.astype(np.float32).mean(axis=1), np.zeros(1, np.float32)])
        damp = np.float32(SATIN_EDGE_DAMP) * mean_turn
        long_lut = long_stitch_weight(lengths_mm)
        if bool(long_lut.any()):
            damp[:-1] *= 1.0 - np.float32(LONG_SATIN_RESTORE) * long_lut
        edge *= 1.0 - damp[sid]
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
    shifts: list[tuple[int, int, float]] = []
    for k in range(1, SHADOW_STEPS + 1):
        ox, oy = round(k * step_px * dx), round(k * step_px * dy)
        if (ox, oy) == (0, 0) or any((ox, oy) == (a, b) for a, b, _ in shifts):
            continue
        shifts.append((ox, oy, math.hypot(ox, oy) / gb.px_per_mm * tan_el))
    rows, cols = h.shape
    occ = np.zeros_like(h)

    def band(r0: int, r1: int) -> None:
        """Ocupa las filas [r0, r1): cada franja lee las filas desplazadas que necesita."""
        out = occ[r0:r1]
        base = h[r0:r1]
        for ox, oy, rise in shifts:
            src = np.zeros_like(base)
            y0, y1 = max(r0 + oy, 0), min(r1 + oy, rows)
            if y0 >= y1 or abs(ox) >= cols:
                continue
            xs = slice(max(ox, 0), cols + min(ox, 0))
            xd = slice(max(-ox, 0), cols + min(-ox, 0))
            src[y0 - r0 - oy : y1 - r0 - oy, xd] = h[y0:y1, xs]
            src -= base
            src -= np.float32(rise)
            src *= soft
            np.clip(src, 0.0, 1.0, out=src)
            np.maximum(out, src, out=out)

    step = max(64, -(-rows // (4 * worker_count())))
    run_all([partial(band, r, min(r + step, rows)) for r in range(0, rows, step)])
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
