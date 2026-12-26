"""El hilo: su forma, su torsión y cómo le da la luz.

El modelo sale de medir puntadas sueltas en el TrueView de Wilcom (ver CALIBRATION.md):

* **Forma.** Un cordón de dos cabos redondos que giran en hélice. Visto desde arriba su borde se
  ensancha y se estrecha, y una línea inclinada separa los dos cabos.
* **Arco.** La puntada sube desde cada punto de aguja y baja en el otro, pero solo en los
  `ARC_MM` de cada extremo: una puntada larga va plana en medio.
* **Luz.** Difusa más un brillo blanco (Phong), calculada directamente en sRGB. No hay sombras ni
  oclusión: una puntada tapa a las anteriores con su silueta, y ya está.

Todas las fórmulas trabajan en milímetros, con `u` a lo largo de la puntada y `v` a lo ancho.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .config import RenderOptions
from .parser import StitchData

# Medidas del cordón para un hilo de 0,4 mm; se escalan con `thread_width`.
NOMINAL_WIDTH_MM = 0.4
STRAND_OFFSET_MM = 0.0585  # del eje del hilo al centro de cada cabo
STRAND_RADIUS_MM = 0.14
# Pendientes de la superficie: relieve de la hélice, perfil de cada cabo y su suavizado.
HELIX_RELIEF = 0.2642
STRAND_ROUND = 0.5389
ALONG_WEIGHT = 0.7956
STRAND_SOFT_MM = 0.2416
# Arco: pendiente `ARC_1·t + ARC_3·t³`, con t = 1 en el punto de aguja y 0 a `ARC_MM` de él.
ARC_MM = 2.0
ARC_1 = 0.565
ARC_3 = -0.168
# Luz: `color·(AMBIENT + DIFFUSE·N·L) + shininess·(N·H)^GLOSS`. El ambiente es negativo porque el
# ajuste compensa así que la luz venga casi de frente: lo que cuenta es la suma.
AMBIENT = -2.3469
DIFFUSE = 3.3288
GLOSS = 32.593
# El brillo mira a medio camino entre la luz y el ojo.
HALF_TILT = 0.446
# La luz de Wilcom es un poco cálida, y su blanco no llega a 255.
LIGHT_RGB = (1.0, 0.953, 0.934)
MAX_LEVEL = 253.0 / 255.0
# Wilcom pinta el hilo una pizca más ancho de lo que mide, en píxeles de la imagen final.
BLEED_PX = 0.25
# Y lo pinta medio píxel a la izquierda del sentido de cosido. Parece poco, pero hace que las filas
# de ida y vuelta de un relleno se agrupen de dos en dos, y reparte la luz entre ellas.
LEFT_PX = 0.5


@dataclass(frozen=True)
class ThreadModel:
    """Constantes del hilo ya resueltas para unas opciones y una escala."""

    offset: float  # mm
    radius: float  # mm
    k: float  # radianes de torsión por mm (negativo: el sentido del hilo real)
    soft2: float  # mm²
    bleed: float  # mm que se ensancha el hilo por cada lado
    squeeze: float  # factor que devuelve `v` ensanchado a su sitio en el perfil
    light: tuple[float, float, float]
    half: tuple[float, float, float]
    shininess: float

    @property
    def reach(self) -> float:
        """Semiancho máximo pintado, en mm."""
        return self.offset + self.radius + self.bleed

    def as_array(self) -> NDArray[np.float64]:
        """Vector plano para los kernels compilados."""
        return np.array(
            [self.offset, self.radius, self.k, self.soft2, self.squeeze,
             *self.light, *self.half, self.shininess],
            np.float64,
        )  # fmt: skip


def _tilted(azimuth_deg: float, tilt: float) -> tuple[float, float, float]:
    """Vector unitario inclinado `tilt` radianes hacia un azimut (Y de imagen hacia abajo)."""
    a = math.radians(azimuth_deg)
    return math.sin(tilt) * math.cos(a), -math.sin(tilt) * math.sin(a), math.cos(tilt)


def thread_model(opts: RenderOptions, out_px_per_mm: float) -> ThreadModel:
    """Modelo del hilo para unas opciones y la escala de la imagen final."""
    size = opts.thread_width / NOMINAL_WIDTH_MM
    offset, radius = STRAND_OFFSET_MM * size, STRAND_RADIUS_MM * size
    bleed = BLEED_PX / out_px_per_mm
    tilt = math.radians(90.0 - opts.light_elevation)
    return ThreadModel(
        offset=offset,
        radius=radius,
        k=-2.0 * math.pi / (opts.twist_pitch * size),
        soft2=(STRAND_SOFT_MM * size) ** 2,
        bleed=bleed,
        squeeze=(offset + radius) / (offset + radius + bleed),
        light=_tilted(opts.light_angle, tilt),
        half=_tilted(opts.light_angle, tilt * HALF_TILT),
        shininess=opts.shininess,
    )


@dataclass(frozen=True)
class ThreadTable:
    """Lo que hace falta de cada puntada para pintarla, en píxeles internos y mm."""

    p0: NDArray[np.float64]  # (N, 2) inicio, px internos
    p1: NDArray[np.float64]  # (N, 2) final, px internos
    tangent: NDArray[np.float64]  # (N, 2) dirección unitaria
    length: NDArray[np.float64]  # (N,) mm
    phase: NDArray[np.float64]  # (N,) giro del cordón en el inicio, radianes
    color: NDArray[np.float64]  # (N, 3) sRGB en [0, 1]


def twist_phase(p0: NDArray[np.floating], p1: NDArray[np.floating]) -> NDArray[np.float64]:
    """Giro del cordón al empezar cada puntada: arbitrario, pero fijo para cada posición.

    Depende solo de los dos puntos de aguja (en décimas de mm), así que una puntada se ve igual
    en la imagen completa, en un recorte y en cualquier fotograma del vídeo.
    """
    q = np.rint(np.concatenate([p0, p1], axis=1) * 10.0).astype(np.int64)
    h = (q[:, 0] * 73856093) ^ (q[:, 1] * 19349663) ^ (q[:, 2] * 83492791) ^ (q[:, 3] * 50331653)
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h >> 7) & 1023).astype(np.float64) * (math.pi / 1024.0)


def thread_table(
    stitches: StitchData, scale: float, offset_x: float, offset_y: float, left_px: float = 0.0
) -> ThreadTable:
    """Prepara las puntadas para una imagen interna de `scale` px/mm.

    `left_px` las corre hacia la izquierda de su sentido de cosido, en píxeles internos.
    """
    a = stitches.p0.astype(np.float64)
    b = stitches.p1.astype(np.float64)
    d = b - a
    length = np.hypot(d[:, 0], d[:, 1])
    tangent = d / np.maximum(length, 1e-9)[:, None]
    off = np.array([offset_x, offset_y], np.float64)
    off = off + left_px * np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    return ThreadTable(
        p0=a * scale + off,
        p1=b * scale + off,
        tangent=tangent,
        length=length,
        phase=twist_phase(stitches.p0, stitches.p1),
        color=stitches.palette_srgb[stitches.thread_index].astype(np.float64),
    )


def shade_thread(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    length: NDArray[np.float64],
    tangent: NDArray[np.float64],
    phase: NDArray[np.float64],
    color: NDArray[np.float64],
    model: ThreadModel,
) -> NDArray[np.float64]:
    """Color sRGB `(N, 3)` de cada punto del hilo. Referencia en NumPy de `shade_point`."""
    u = np.clip(u, 0.0, length)
    v = v * model.squeeze
    f = model.k * u + phase
    cos_f, sin_f = np.cos(f), np.sin(f)
    r2 = model.radius**2
    top = np.full(u.shape, -np.inf)
    nu = np.zeros_like(u)
    nv = np.zeros_like(u)
    for sign in (1.0, -1.0):
        c = sign * model.offset * cos_f
        s = sign * model.offset * sin_f
        d = v - c
        q = r2 - d * d
        height = np.where(q > 0.0, s + np.sqrt(np.maximum(q, 0.0)), -9.0 - d * d)
        w = np.sqrt(np.maximum(q + model.soft2, 1e-9))
        across = STRAND_ROUND * d / w
        along = (model.k * s * across - model.k * c * HELIX_RELIEF) * ALONG_WEIGHT
        above = height > top
        top = np.where(above, height, top)
        nu = np.where(above, along, nu)
        nv = np.where(above, across, nv)
    reach = np.minimum(ARC_MM, length * 0.5)
    t = np.clip(1.0 - np.minimum(u, length - u) / np.maximum(reach, 1e-9), 0.0, 1.0)
    arc = ARC_1 * t + ARC_3 * t * t * t
    nu -= np.where(u < length * 0.5, arc, -arc)
    nx = nu * tangent[:, 0] - nv * tangent[:, 1]
    ny = nu * tangent[:, 1] + nv * tangent[:, 0]
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
    lx, ly, lz = model.light
    hx, hy, hz = model.half
    diffuse = np.maximum(AMBIENT + DIFFUSE * np.maximum((nx * lx + ny * ly + lz) * inv, 0.0), 0.0)
    gloss = model.shininess * np.maximum((nx * hx + ny * hy + hz) * inv, 0.0) ** GLOSS
    rgb = (color * diffuse[:, None] + gloss[:, None]) * np.array(LIGHT_RGB)
    return np.minimum(rgb, MAX_LEVEL)
