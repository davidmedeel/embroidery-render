"""Conversión entre sRGB y RGB lineal. Toda la iluminación ocurre en lineal."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]

# Constantes de la curva de transferencia sRGB (IEC 61966-2-1).
_SRGB_LINEAR_LIMIT = 0.04045
_SRGB_ENCODED_LIMIT = 0.0031308
_SRGB_SLOPE = 12.92
_SRGB_A = 0.055
_SRGB_GAMMA = 2.4


def srgb_to_linear(c: NDArray[np.floating]) -> FloatArray:
    """sRGB [0,1] -> lineal: c/12.92 si c<=0.04045, si no ((c+0.055)/1.055)^2.4."""
    c = np.asarray(c, dtype=np.float32)
    low = c / _SRGB_SLOPE
    high = ((np.maximum(c, 0.0) + _SRGB_A) / (1.0 + _SRGB_A)) ** _SRGB_GAMMA
    return np.where(c <= _SRGB_LINEAR_LIMIT, low, high).astype(np.float32)


def linear_to_srgb(c: NDArray[np.floating]) -> FloatArray:
    """Lineal [0,1] -> sRGB: 12.92·c si c<=0.0031308, si no 1.055·c^(1/2.4) - 0.055."""
    c = np.clip(np.asarray(c, dtype=np.float32), 0.0, 1.0)
    low = c * _SRGB_SLOPE
    high = (1.0 + _SRGB_A) * c ** (1.0 / _SRGB_GAMMA) - _SRGB_A
    return np.where(c <= _SRGB_ENCODED_LIMIT, low, high).astype(np.float32)
