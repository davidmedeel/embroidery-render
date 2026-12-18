"""Normales con torsión, difuso envuelto y especular anisotrópico (Kajiya-Kay).

Convención de ejes: x hacia la derecha, y hacia abajo (como la imagen) y z hacia
el espectador. La vista es ortográfica, `V = (0, 0, 1)`.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .config import RenderOptions
from .geometry import (
    CAP_RATIO,
    LONG_SATIN_RESTORE,
    TAPER_FLOOR,
    GBuffer,
    loft_amplitude,
    long_stitch_weight,
)
from .parallel import run_all

FloatArray = NDArray[np.float32]

# |v| máximo al evaluar la normal del cilindro: evita pendientes infinitas en el borde.
CYLINDER_V_LIMIT = 0.88
# El relieve macro se obtiene del height buffer suavizado con este sigma (× ancho
# de hilo) para no contar dos veces el perfil del cilindro, que ya es analítico.
RELIEF_BLUR_WIDTHS = 0.5
# Lóbulo secundario (TRT simplificado): desplazamiento a lo largo de T, exponente
# más ancho y pesos relativos de ambos lóbulos.
SECONDARY_SHIFT = 0.25
SECONDARY_GLOSS_RATIO = 0.25
# Reparto del ruido de hilo entre variación por puntada y grano de fibra.
STITCH_JITTER_SHARE = 0.6
GRAIN_SHARE = 0.9
GRAIN_BLUR_PX = 0.6
# Surco entre hilos: rampa desde esta fracción de la media anchura visible hasta el borde.
GROOVE_START = 0.35
# Exponente de la estría de torsión: cuanto mayor, más fina la línea.
TWIST_GROOVE_POWER = 4.0
# Fracción de la estría de torsión que se pierde en puntadas de satén (giro = 1).
SATIN_TWIST_DAMP = 0.3
# Surco del satén: `groove · SATIN_GROOVE_GAIN` (como mucho `SATIN_GROOVE_MAX`), con la rampa
# desde esta fracción de la media anchura visible.
SATIN_GROOVE_GAIN = 3.0
# Ganancia del surco del satén a baja resolución (ver `satin_detail`).
SATIN_GROOVE_LOW = 0.25
SATIN_GROOVE_MAX = 0.92
SATIN_GROOVE_START = 0.15
# Fracción del surco del satén que se pierde en un hilo blanco (luminancia lineal 1).
SATIN_BRIGHT_DAMP = 0.6
SATIN_END_FADE_MM = 0.6
# Satén estrecho (letras pequeñas): por debajo de estas longitudes de puntada (mm) el surco se
# reduce hasta `SHORT_SATIN_DAMP`; si no, cada puntada se lee como una espira de muelle.
SHORT_SATIN_MM = (1.5, 3.0)
SHORT_SATIN_DAMP = 0.5
# Píxeles de salida por mm entre los que aparece el detalle de puntada del satén.
SATIN_DETAIL_PPM = (6.0, 10.0)
# Fracción del grano de fibra que se pierde en el satén (lo emborrona en manchas).
SATIN_GRAIN_DAMP = 0.7
# Desfase aleatorio de la torsión de cada puntada de satén, en fracciones de π (ver
# `satin_phase_offset`).
SATIN_PHASE_SCATTER = 1.0
# En rellenos (el hilo sigue recto) el surco entre filas se queda en esta fracción.
FILL_GROOVE_SCALE = 0.7
# En el satén largo la inclinación de la torsión se multiplica por 1 + esto.
LONG_TWIST_BOOST = 4.0
# Alcance (mm) del hueco del punto de aguja, medido en el lomo del hilo.
NEEDLE_REACH_MM = 0.22
# Valores medios del surco (s uniforme en [0, 1]) y de la estría (fase uniforme). Se
# divide por `1 − k · media` para redistribuir la luz sin oscurecer el hilo.
TWIST_GROOVE_MEAN = math.comb(8, 4) / 4.0**4


def light_vectors(opts: RenderOptions) -> tuple[FloatArray, FloatArray]:
    """Devuelve `L` (hacia la luz) y `H = normalize(L + V)`.

    El azimut se mide en sentido matemático con y hacia arriba; 135° es una luz
    que llega desde arriba a la izquierda, es decir `L.xy = (-0.71, -0.71)` en
    coordenadas de imagen.
    """
    az = math.radians(opts.light_angle)
    el = math.radians(opts.light_elevation)
    light = np.array(
        [math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), math.sin(el)], np.float32
    )
    half = light + np.array([0.0, 0.0, 1.0], np.float32)
    half /= np.linalg.norm(half)
    return light, half.astype(np.float32)


def along_slope(gb: GBuffer, lengths_mm: FloatArray, opts: RenderOptions) -> FloatArray:
    """Pendiente analítica `∂h/∂u` del eje del hilo (mm/mm).

    Deriva el perfil del G-buffer: `thread_h · sqrt(1 − v²) · taper'(u)
    + amp · q · sin(π·u/L)^(q−1) · cos(π·u/L) · π/L`,
    con `amp = loft_amplitude(L, loft)`.
    Positiva cuando el hilo sube al avanzar en el sentido de cosido.
    """
    lut = np.concatenate([lengths_mm.astype(np.float32), np.zeros(1, np.float32)])
    length = lut[gb.stitch_id]
    safe_len = np.maximum(length, 1e-3)
    u = gb.u_mm
    cap = np.float32(0.5 * opts.thread_width * CAP_RATIO)
    taper_len = np.minimum(np.float32(opts.taper_length), 0.5 * (safe_len + 2.0 * cap))
    d_start = u + cap
    d_stop = length + cap - u
    t = np.clip(np.minimum(d_start, d_stop) / taper_len, 0.0, 1.0)
    d_taper = np.float32(1.0 - TAPER_FLOOR) * 6.0 * t * (1.0 - t) / taper_len
    d_taper *= np.where(d_start <= d_stop, 1.0, -1.0).astype(np.float32)
    thread_h = np.float32(opts.thread_width * opts.thread_height)
    slope = thread_h * np.sqrt(np.maximum(1.0 - gb.v * gb.v, 0.0)) * d_taper
    amp = loft_amplitude(lut, opts.loft)[gb.stitch_id]  # por puntada, no por píxel
    q = np.float32(opts.loft_shape)
    x = np.float32(math.pi) * np.clip(u / safe_len, 0.0, 1.0)
    # d/du [amp · sin(x)^q] = amp · q · sin(x)^(q−1) · cos(x) · π/L
    slope += (
        amp
        * q
        * np.maximum(np.sin(x), 0.0) ** (q - np.float32(1.0))
        * np.cos(x)
        * (np.float32(math.pi) / safe_len)
    )
    slope[length <= 0.0] = 0.0
    return slope.astype(np.float32)


def relief_gradient(gb: GBuffer, opts: RenderOptions) -> tuple[FloatArray, FloatArray]:
    """Gradiente Sobel `(∂h/∂x, ∂h/∂y)` del height buffer suavizado, en mm/mm.

    Se suaviza con `RELIEF_BLUR_WIDTHS` anchos de hilo para que solo aporte el
    relieve de las superposiciones. Sobel devuelve 8× la derivada por píxel;
    multiplicar por `px_per_mm / 8` la deja adimensional.
    """
    sigma = max(RELIEF_BLUR_WIDTHS * opts.thread_width * gb.px_per_mm, 0.5)
    smooth = ndimage.gaussian_filter(gb.height, sigma, mode="nearest")
    k = np.float32(opts.relief_strength * gb.px_per_mm / 8.0)
    gx, gy = run_all(
        [
            lambda: ndimage.sobel(smooth, axis=1, mode="nearest"),
            lambda: ndimage.sobel(smooth, axis=0, mode="nearest"),
        ]
    )
    gx *= k
    gy *= k
    return gx, gy


def twist_phase(gb: GBuffer, opts: RenderOptions, offset: FloatArray | None = None) -> FloatArray:
    """Fase de la torsión, en coordenadas del bordado: `2π·f·(p·t + (p·b)·tan α)`.

    `p` es la posición del píxel en mm, `t` la dirección del hilo y `b` su perpendicular.
    `t` se normaliza a `t_x ≥ 0`, así que dos hilos paralelos tienen la misma fase en
    la misma recta aunque se cosieran en sentidos opuestos. Las estrías de filas
    vecinas quedan alineadas y forman diagonales continuas sobre el relleno, como en
    los simuladores comerciales; con la fase medida desde el inicio de cada puntada
    quedaban desfasadas y la fila se leía como una raya lisa.

    `offset` (de `satin_phase_offset`) desfasa cada puntada de satén: en el satén cada hilo
    muestra su propio trazo de torsión, sin bandas diagonales que crucen la columna.
    """
    rows, cols = gb.height.shape
    inv = np.float32(1.0 / gb.px_per_mm)
    ox, oy = gb.origin
    y = ((np.arange(rows, dtype=np.float64) + (gb.row0 - oy)) * inv).astype(np.float32)[:, None]
    x = ((np.arange(cols, dtype=np.float64) - ox) * inv).astype(np.float32)[None, :]
    tx = gb.tangent[..., 0]
    ty = gb.tangent[..., 1]
    flip = np.where((tx < 0.0) | ((tx == 0.0) & (ty < 0.0)), -1.0, 1.0).astype(np.float32)
    tx = tx * flip
    ty = ty * flip
    along = x * tx + y * ty
    across = y * tx - x * ty
    tan_a = np.float32(math.tan(math.radians(opts.twist_angle)))
    phase = (along + across * tan_a) * np.float32(2.0 * math.pi * opts.twist_freq)
    if offset is not None:
        phase += offset
    return phase.astype(np.float32)


def satin_detail(gb: GBuffer, opts: RenderOptions) -> float:
    """0–1: cuánto detalle de puntada admite la resolución de salida (px/mm sin supersample).

    Sube con smoothstep entre los extremos de `SATIN_DETAIL_PPM`; por debajo, cada puntada de
    satén ocupa tan pocos píxeles que su surco y su desfase sólo añadirían ruido.
    """
    lo, hi = SATIN_DETAIL_PPM
    ppm = gb.px_per_mm / max(int(opts.supersample), 1)
    t = min(max((ppm - lo) / (hi - lo), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def short_satin_damp(lengths_mm: FloatArray) -> FloatArray:
    """Factor del surco del satén por puntada (con una entrada extra para el fondo).

    `1 − SHORT_SATIN_DAMP · (1 − smoothstep(L))` entre los extremos de `SHORT_SATIN_MM`: en
    columnas estrechas el hilo se ve liso, como en los simuladores comerciales.
    """
    lo, hi = SHORT_SATIN_MM
    t = np.clip((lengths_mm.astype(np.float32) - np.float32(lo)) / np.float32(hi - lo), 0.0, 1.0)
    damp = 1.0 - np.float32(SHORT_SATIN_DAMP) * (1.0 - t * t * (3.0 - 2.0 * t))
    return np.concatenate([damp, [1.0]]).astype(np.float32)


def satin_phase_offset(
    gb: GBuffer, order: NDArray[np.int32], turn: FloatArray, opts: RenderOptions
) -> FloatArray:
    """Desfase de torsión por puntada: `SATIN_PHASE_SCATTER · π · giro medio · ruido(orden)`.

    En el tatami (giro 0) la fase sigue siendo continua entre filas; en el satén cada puntada
    toma una fase propia, que depende de su número de orden y de la seed (igual en una
    ventana que en la imagen completa).
    """
    noise = _hash_uniform(order.astype(np.int64), 0, int(opts.seed) + 2)
    noise *= np.float32(satin_detail(gb, opts))
    weight = turn.astype(np.float32).mean(axis=1)
    lut = np.concatenate([np.float32(SATIN_PHASE_SCATTER * math.pi) * noise * weight, [0.0]])
    return lut.astype(np.float32)[gb.stitch_id]


def normals_from(
    gb: GBuffer,
    lengths_mm: FloatArray,
    grad: tuple[FloatArray, FloatArray],
    opts: RenderOptions,
    phase_offset: FloatArray | None = None,
) -> FloatArray:
    """Normal por píxel: cilindro analítico + arqueo + relieve Sobel + torsión.

    * Cilindro: con `B = (-t_y, t_x)` la perpendicular al hilo,
      `N_c = v·B + sqrt(1 − v²)·Z`, o en forma de pendiente `v / sqrt(1 − v²)` sobre B.
    * Arqueo: la pendiente `∂h/∂u` de `along_slope` inclina la normal sobre T.
    * Relieve: `N_r ∝ (−∂h/∂x, −∂h/∂y, 1)` con el gradiente de `relief_gradient`.
      Las tres pendientes se suman y se normaliza.
    * Torsión: se rota N alrededor de la tangente T un ángulo
      `θ = twist_depth · sin(φ)` con la fase `φ` de `twist_phase`,
      es decir `N' = N·cos θ + (T × N)·sin θ` (Rodrigues con T ⟂ N).
    """
    gx, gy = grad
    tx = gb.tangent[..., 0]
    ty = gb.tangent[..., 1]
    v = np.clip(gb.v, -CYLINDER_V_LIMIT, CYLINDER_V_LIMIT)
    slope = v / np.sqrt(1.0 - v * v)

    n = np.empty(gb.height.shape + (3,), np.float32)
    s_u = along_slope(gb, lengths_mm, opts)
    n[..., 0] = -ty * slope - tx * s_u - gx
    n[..., 1] = tx * slope - ty * s_u - gy
    n[..., 2] = 1.0
    n /= np.sqrt(n[..., 0] ** 2 + n[..., 1] ** 2 + 1.0)[..., None]

    if opts.twist_depth != 0.0 and opts.twist_freq != 0.0:
        phase = twist_phase(gb, opts, phase_offset)
        depth: FloatArray | np.float32 = np.float32(opts.twist_depth)
        long_lut = long_stitch_weight(lengths_mm)
        if LONG_TWIST_BOOST > 0.0 and bool(long_lut.any()):
            # Satén largo: la torsión se marca más y el brillo se rompe en trazos.
            boost = np.concatenate([1.0 + np.float32(LONG_TWIST_BOOST) * long_lut, [1.0]])
            depth = depth * boost.astype(np.float32)[gb.stitch_id]
        theta = depth * np.sin(phase)
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        nx, ny, nz = n[..., 0].copy(), n[..., 1].copy(), n[..., 2].copy()
        # T × N con T = (tx, ty, 0)
        n[..., 0] = nx * cos_t + (ty * nz) * sin_t
        n[..., 1] = ny * cos_t - (tx * nz) * sin_t
        n[..., 2] = nz * cos_t + (tx * ny - ty * nx) * sin_t
        n /= np.sqrt((n * n).sum(axis=-1))[..., None]
    return n


def compute_normals(gb: GBuffer, lengths_mm: FloatArray, opts: RenderOptions) -> FloatArray:
    """Atajo: `normals_from` con el gradiente de `relief_gradient` (imagen completa)."""
    return normals_from(gb, lengths_mm, relief_gradient(gb, opts), opts)


def wrapped_diffuse(n: FloatArray, light: FloatArray, wrap: float) -> FloatArray:
    """Lambert envuelto: `max(0, (N·L + wrap) / (1 + wrap))`."""
    ndl = n @ light
    return np.maximum((ndl + np.float32(wrap)) / np.float32(1.0 + wrap), 0.0).astype(np.float32)


def kajiya_kay(
    n: FloatArray, tangent: FloatArray, half: FloatArray, opts: RenderOptions
) -> tuple[FloatArray, FloatArray]:
    """Especular Kajiya-Kay con dos lóbulos. Devuelve (primario, secundario).

    La tangente 2D se eleva a 3D y se ortogonaliza contra N:
    `T = normalize(T₀ − N·(N·T₀))`. Con `TH = T·H`:

    * primario: `sqrt(1 − TH²)^gloss`, máximo cuando el hilo es perpendicular a H;
    * secundario: igual con `T' = normalize(T + shift·N)` y exponente
      `gloss · SECONDARY_GLOSS_RATIO` (más ancho); se tiñe con el color del hilo.

    Ambos se multiplican por `max(0, N·H)^spec_across`, que concentra el brillo
    en el lomo del cilindro (Kajiya-Kay puro es constante a lo ancho del hilo).
    """
    tx = tangent[..., 0]
    ty = tangent[..., 1]
    n_dot_t = n[..., 0] * tx + n[..., 1] * ty
    t3 = np.empty_like(n)
    t3[..., 0] = tx - n[..., 0] * n_dot_t
    t3[..., 1] = ty - n[..., 1] * n_dot_t
    t3[..., 2] = -n[..., 2] * n_dot_t
    t3 /= np.maximum(np.sqrt((t3 * t3).sum(axis=-1)), 1e-6)[..., None]

    th = t3 @ half
    nh = np.maximum(n @ half, 0.0)
    across = nh ** np.float32(opts.spec_across)
    primary = np.sqrt(np.maximum(1.0 - th * th, 0.0)) ** np.float32(opts.gloss) * across

    shift = np.float32(SECONDARY_SHIFT)
    th2 = (np.abs(th) + shift * nh) / np.float32(math.sqrt(1.0 + SECONDARY_SHIFT**2))
    secondary = np.sqrt(np.maximum(1.0 - th2 * th2, 0.0)) ** np.float32(
        max(opts.gloss * SECONDARY_GLOSS_RATIO, 1.0)
    ) * np.sqrt(across)
    return primary.astype(np.float32), secondary.astype(np.float32)


def _hash_uniform(a: NDArray[np.int64], b: NDArray[np.int64] | int, seed: int) -> FloatArray:
    """Ruido blanco uniforme en [-1, 1) que solo depende de (a, b, seed).

    Es un hash entero de 32 bits (mezcla tipo `lowbias32`, con el desbordamiento natural de
    `uint32`), así que el mismo punto del diseño o la misma puntada dan siempre el mismo
    valor, se renderice la imagen entera o una ventana. `a` y `b` se combinan con
    broadcasting (por ejemplo, una columna de filas y una fila de columnas).
    """
    u32 = np.uint32
    ka = (np.asarray(a, np.int64) & 0xFFFFFFFF).astype(u32) * u32(0x9E3779B1)
    kb = (np.asarray(b, np.int64) & 0xFFFFFFFF).astype(u32) * u32(0x85EBCA77)
    h = ka + kb
    h += u32((int(seed) * 0xC2B2AE3D) & 0xFFFFFFFF)
    h ^= h >> u32(16)
    h *= u32(0x7FEB352D)
    h ^= h >> u32(15)
    h *= u32(0x846CA68B)
    h ^= h >> u32(16)
    # 24 bits altos -> [0, 1) exacto en float32 -> [-1, 1).
    return (h >> u32(8)).astype(np.float32) * np.float32(2.0 / 16777216.0) - np.float32(1.0)


def thread_variation(
    gb: GBuffer,
    order: NDArray[np.int32],
    opts: RenderOptions,
    turn: FloatArray | None = None,
) -> FloatArray:
    """Multiplicador de albedo: variación por puntada + grano de fibra, desde la seed.

    La variación de cada puntada depende de su número de orden (`order`) y el grano de la
    posición en el diseño (`gb.origin`). Así, renderizar solo una parte del diseño (como
    hace la animación) da exactamente los mismos valores que la imagen completa.
    """
    if opts.thread_noise <= 0.0:
        return np.ones(gb.height.shape, np.float32)
    seed = int(opts.seed)
    lut = np.concatenate([_hash_uniform(order.astype(np.int64), 0, seed), np.zeros(1, np.float32)])
    per_stitch = lut[gb.stitch_id]  # stitch_id = -1 (fondo) -> 0
    sigma = GRAIN_BLUR_PX * max(gb.px_per_mm / 12.0, 1.0)
    pad = int(math.ceil(4.0 * sigma)) + 1
    h, w = gb.shape
    y0 = gb.row0 - int(round(gb.origin[1])) - pad
    x0 = -int(round(gb.origin[0])) - pad
    ys = np.arange(y0, y0 + h + 2 * pad, dtype=np.int64)[:, None]
    xs = np.arange(x0, x0 + w + 2 * pad, dtype=np.int64)[None, :]
    # Uniforme de varianza 1, suavizada; se recorta el margen para que no influya el borde.
    noise = _hash_uniform(ys, xs, seed + 1) * np.float32(math.sqrt(3.0))
    grain = ndimage.gaussian_filter(noise, sigma)[pad : pad + h, pad : pad + w]
    # Desviación de ruido blanco de varianza 1 tras el filtro: suma de pesos al cuadrado.
    k = ndimage.gaussian_filter1d(np.eye(1, 2 * pad + 1, pad, dtype=np.float64)[0], sigma)
    grain /= np.float32(max(float((k**2).sum()), 1e-6))
    if turn is not None:
        damp = np.concatenate([turn.astype(np.float32).mean(axis=1), np.zeros(1, np.float32)])
        grain *= 1.0 - np.float32(SATIN_GRAIN_DAMP) * damp[gb.stitch_id]
    out = 1.0 + np.float32(opts.thread_noise) * (
        np.float32(STITCH_JITTER_SHARE) * per_stitch + np.float32(GRAIN_SHARE) * grain * 0.5
    )
    return np.clip(out, 0.2, 1.8).astype(np.float32)


def thread_cavity(
    gb: GBuffer,
    opts: RenderOptions,
    turn: FloatArray | None = None,
    lengths_mm: FloatArray | None = None,
    phase_offset: FloatArray | None = None,
) -> FloatArray:
    """Multiplicador de las hendiduras finas del hilo.

    `giro` es el de cada extremo de la puntada (0 = el hilo sigue recto, como en el
    tatami; 1 = invierte el sentido, como en el satén); sin `turn` se toma 0.

    * Surco entre hilos vecinos: `1 − k · smoothstep(inicio, 1, s)`, con `s` la posición en
      la franja visible (0 lomo, 1 borde). Con el giro medio de la puntada se mezclan el
      relleno (`k = groove · FILL_GROOVE_SCALE`, desde `GROOVE_START`: sin efecto acanalado)
      y el satén (`k = groove · SATIN_GROOVE_GAIN`, hasta `SATIN_GROOVE_MAX`, desde
      `SATIN_GROOVE_START`: cada puntada se lee como un hilo). La ganancia del satén baja a
      `SATIN_GROOVE_LOW` a poca resolución (`satin_detail`) y el surco se apaga a
      `SATIN_END_FADE_MM` de los extremos con giro, donde la franja se estrecha.
    * Estría de torsión: `1 − k · ((1 + cos φ) / 2)^TWIST_GROOVE_POWER`, con la fase `φ`
      de `normals_from` y `k = twist_groove · (1 − SATIN_TWIST_DAMP · giro medio)`.
    * Satén largo: con `lengths_mm`, en las puntadas largas (satén sin dividir) se recupera
      `LONG_SATIN_RESTORE · long_stitch_weight(L)` de la textura que el satén atenúa: los
      hilos de una columna ancha se separan y se ve cada uno, como en los simuladores.
    * Punto de aguja (necesita `lengths_mm`): donde una puntada continúa recta en la
      siguiente (tatami, pespunte) el hilo entra en la tela y deja un hueco en forma de
      huso: `1 − needle_dip · (1 − giro_extremo) · (1 − smoothstep(d / r))`, con `d` la
      distancia al extremo y `r = NEEDLE_REACH_MM · (1 + s²)`. Como en el tatami los
      extremos de filas vecinas están desfasados, dibuja el patrón escalonado.
    * Cuenta de relleno (`fill_bead`): en esas mismas puntadas rectas, un brillo suave en
      el centro de cada segmento que compensa el oscurecimiento de los extremos.

    Surco y estría se dividen por su media, así que redistribuyen la luz sin oscurecer el
    hilo; el punto de aguja sí oscurece (es luz que no sale del agujero).
    """
    out = np.ones(gb.height.shape, np.float32)
    sid = gb.stitch_id
    if turn is not None:
        turn_lut = np.concatenate([turn.astype(np.float32), np.zeros((1, 2), np.float32)])
        mean_turn = turn_lut.mean(axis=1)[sid]
    else:
        turn_lut = None
        mean_turn = np.zeros(gb.height.shape, np.float32)
    # En el satén largo (sin dividir) los hilos se separan: se recupera parte de la textura.
    restore: FloatArray | np.float32 = np.float32(0.0)
    if lengths_mm is not None:
        long_lut = long_stitch_weight(lengths_mm)
        if bool(long_lut.any()):
            lut = np.concatenate([np.float32(LONG_SATIN_RESTORE) * long_lut, [0.0]])
            restore = lut.astype(np.float32)[sid]
    # En hilos claros la misma hendidura relativa se ve mucho más: en el satén se suaviza con
    # la luminancia lineal del color del hilo.
    lum = gb.color @ np.asarray([0.2126, 0.7152, 0.0722], np.float32)
    bright = 1.0 - np.float32(SATIN_BRIGHT_DAMP) * np.clip(lum, 0.0, 1.0)
    if opts.groove > 0.0:
        # En el satén el surco empieza antes y es más hondo: cada puntada se lee como una raya
        # (lomo claro, borde oscuro), como en los simuladores comerciales.
        start = np.float32(GROOVE_START) + np.float32(SATIN_GROOVE_START - GROOVE_START) * mean_turn
        s = np.clip((gb.strip_pos() - start) / (1.0 - start), 0.0, 1.0)
        ramp = s * s * (3.0 - 2.0 * s)
        if turn_lut is not None and lengths_mm is not None:
            # Junto al extremo donde el hilo da la vuelta (borde de la columna) la franja visible
            # se estrecha y el surco la cubriría entera: se desvanece en `SATIN_END_FADE_MM`.
            length = np.concatenate([lengths_mm.astype(np.float32), [0.0]])[sid]
            near_start = gb.u_mm <= 0.5 * length
            d_end = np.where(near_start, np.abs(gb.u_mm), np.abs(length - gb.u_mm))
            end_turn = np.where(near_start, turn_lut[sid, 0], turn_lut[sid, 1])
            t = np.clip(d_end / np.float32(SATIN_END_FADE_MM), 0.0, 1.0)
            ramp *= 1.0 - end_turn * (1.0 - t * t * (3.0 - 2.0 * t))
        # Con pocos píxeles por puntada el surco hondo se vuelve grano: se suaviza hacia el
        # valor del relleno según la resolución de salida (`satin_detail`).
        detail = satin_detail(gb, opts)
        gain = np.float32(SATIN_GROOVE_LOW + (SATIN_GROOVE_GAIN - SATIN_GROOVE_LOW) * detail)
        satin = np.float32(min(opts.groove * gain, SATIN_GROOVE_MAX)) * bright
        if lengths_mm is not None:
            satin = satin * short_satin_damp(lengths_mm)[sid]
        k = np.float32(opts.groove * FILL_GROOVE_SCALE) * (1.0 - mean_turn) + satin * mean_turn
        out *= (1.0 - k * ramp) / (1.0 - k * 0.5 * (1.0 - start))
    if opts.twist_groove > 0.0 and opts.twist_freq != 0.0:
        phase = twist_phase(gb, opts, phase_offset)
        ridge = (0.5 + 0.5 * np.cos(phase)) ** np.float32(TWIST_GROOVE_POWER)
        k = np.float32(opts.twist_groove) * (
            1.0 - np.float32(SATIN_TWIST_DAMP) * mean_turn * (1.0 - restore)
        )
        k = k * (1.0 - mean_turn * (1.0 - bright))
        out *= (1.0 - k * ridge) / (1.0 - k * np.float32(TWIST_GROOVE_MEAN))
    if opts.needle_dip > 0.0 and lengths_mm is not None:
        lut = np.concatenate([lengths_mm.astype(np.float32), np.zeros(1, np.float32)])
        length = lut[sid]
        near_start = gb.u_mm <= 0.5 * length
        d = np.where(near_start, np.abs(gb.u_mm), np.abs(length - gb.u_mm))
        straight = np.ones(gb.height.shape, np.float32)
        if turn_lut is not None:
            straight = (1.0 - np.where(near_start, turn_lut[sid, 0], turn_lut[sid, 1])).astype(
                np.float32
            )
        reach = np.float32(NEEDLE_REACH_MM) * (1.0 + gb.strip_pos() ** 2)
        t = np.clip(d / reach, 0.0, 1.0)
        out *= 1.0 - np.float32(opts.needle_dip) * straight * (1.0 - t * t * (3.0 - 2.0 * t))
    if opts.fill_bead > 0.0 and lengths_mm is not None:
        # Brillo en el centro de cada puntada de relleno: `1 + k · (2·sin²(π·u/L) − 1)`,
        # con `k = fill_bead · (1 − giro medio)`. Media 1 a lo largo de la puntada.
        lut = np.concatenate([lengths_mm.astype(np.float32), np.zeros(1, np.float32)])
        x = np.float32(math.pi) * np.clip(gb.u_mm / np.maximum(lut[sid], 1e-3), 0.0, 1.0)
        bead = 2.0 * np.sin(x) ** 2 - 1.0
        out *= 1.0 + np.float32(opts.fill_bead) * (1.0 - mean_turn) * bead
    out[sid < 0] = 1.0
    return out


def highlight_shoulder(rgb: FloatArray, start: float) -> FloatArray:
    """Hombro tonal: comprime suavemente la luz por encima de `start` (lineal, in situ).

    `y = x` hasta `start`; por encima, `y = k + (1 − k)·(1 − exp(−(x − k)/(1 − k)))`, que
    tiende a 1 sin llegar a recortar. Así un hilo blanco conserva el degradado del lomo
    en vez de quemarse a blanco plano. Con `start ≥ 1` no hace nada (recorte duro).
    """
    if start >= 1.0:
        return rgb
    k = np.float32(start)
    span = np.float32(1.0 - start)
    over = rgb > k
    x = rgb[over]
    rgb[over] = k + span * (1.0 - np.exp(-(x - k) / span))
    return rgb


def compose_lighting(
    albedo: FloatArray,
    ao: FloatArray,
    diffuse: FloatArray,
    primary: FloatArray,
    secondary: FloatArray,
    shadow: FloatArray,
    opts: RenderOptions,
) -> tuple[FloatArray, FloatArray]:
    """`color · (ambient · AO + k_d · diffuse) · shadow + spec · shadow`.

    `spec = shininess · (spec_white · primario · blanco
    + spec_tinted · secundario · tinte)`, con `tinte` a medio camino entre
    el color del hilo y el blanco. Devuelve (rgb lineal, especular rgb).
    """
    body = (np.float32(opts.ambient) * ao + np.float32(opts.diffuse) * diffuse) * shadow
    rgb = albedo * body[..., None]
    tint = 0.5 * albedo + 0.5 * np.sqrt(np.clip(albedo, 0.0, 1.0))
    spec = np.float32(opts.shininess) * (
        np.float32(opts.spec_white) * primary[..., None]
        + np.float32(opts.spec_tinted) * secondary[..., None] * tint
    )
    # El especular se atenúa en las hendiduras igual que la luz directa.
    spec *= (shadow * (0.35 + 0.65 * ao))[..., None]
    rgb += spec
    return rgb.astype(np.float32), spec.astype(np.float32)
