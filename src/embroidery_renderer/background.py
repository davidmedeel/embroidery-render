"""Fondos: transparente, color liso o tela procedural."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .colorspace import srgb_to_linear
from .config import RenderOptions, parse_hex_color

FloatArray = NDArray[np.float32]

# Tela procedural: paso de la trama (mm) y contrastes (bajos a propósito).
FABRIC_PITCH_MM = 0.55
FABRIC_WEAVE_CONTRAST = 0.10
FABRIC_NOISE_CONTRAST = 0.05
FABRIC_NOISE_SCALE_MM = 0.25


def make_background(
    shape: tuple[int, int], px_per_mm: float, opts: RenderOptions, rng: np.random.Generator
) -> FloatArray | None:
    """Devuelve el fondo en RGB lineal `(H, W, 3)` o `None` si es transparente."""
    if opts.bg == "transparent":
        return None
    h, w = shape
    if opts.bg != "fabric":
        rgb = srgb_to_linear(np.array(parse_hex_color(opts.bg), np.float32))
        return np.broadcast_to(rgb, (h, w, 3)).astype(np.float32)
    return _fabric(shape, px_per_mm, opts, rng)


def _fabric(
    shape: tuple[int, int], px_per_mm: float, opts: RenderOptions, rng: np.random.Generator
) -> FloatArray:
    """Tela tipo piqué: producto de senos desfasado por filas más ruido suave.

    `trama = sin(2π·x/p + π·fila) · sin(2π·y/p)`; el brillo es
    `1 + c_t · trama + c_r · ruido`, con ambos contrastes bajos.
    """
    h, w = shape
    base = srgb_to_linear(np.array(parse_hex_color(opts.fabric_color), np.float32))
    k = np.float32(2.0 * math.pi / (FABRIC_PITCH_MM * px_per_mm))
    x = np.arange(w, dtype=np.float32)[None, :] * k
    y = np.arange(h, dtype=np.float32)[:, None] * k
    row_phase = np.floor(y / np.float32(math.pi)) * np.float32(math.pi / 2.0)
    weave = np.sin(x + row_phase) * np.sin(y)
    noise = rng.standard_normal((h, w), dtype=np.float32)
    noise = ndimage.gaussian_filter(noise, max(FABRIC_NOISE_SCALE_MM * px_per_mm, 0.5))
    noise /= max(float(noise.std()), 1e-6)
    shade = 1.0 + FABRIC_WEAVE_CONTRAST * weave + FABRIC_NOISE_CONTRAST * noise
    return (np.clip(shade, 0.0, 2.0)[..., None] * base).astype(np.float32)
