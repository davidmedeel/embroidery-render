"""Lectura de archivos de bordado y extracción de los segmentos visibles."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyembroidery
from numpy.typing import NDArray

from .colorspace import srgb_to_linear
from .config import EmbroideryError, parse_hex_color

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pes", ".dst", ".jef", ".exp")
# Formatos que no guardan el color del hilo: se usa la paleta por defecto.
COLORLESS_EXTENSIONS: tuple[str, ...] = (".dst", ".exp")

# pyembroidery entrega las coordenadas en décimas de milímetro.
UNITS_PER_MM = 10.0
# Segmentos más cortos que esto (mm) se consideran de longitud nula y se descartan.
# Las puntadas de remate reales miden >= 0.2 mm, así que se conservan.
MIN_SEGMENT_MM = 0.05

# Giro asignado a un extremo de puntada sin puntada contigua (ver `_turn_factors`).
FREE_END_TURN = 1.0

# Paleta de alto contraste para DST/EXP (sRGB).
DEFAULT_PALETTE: tuple[str, ...] = (
    "#1f4e9c", "#d62828", "#f2b600", "#2a9d4b", "#7b2cbf", "#f77f00",
    "#111111", "#e5e5e5", "#00a6a6", "#c2185b", "#6d4c41", "#8bc34a",
)  # fmt: skip

_BREAK_COMMANDS = frozenset(
    {
        pyembroidery.JUMP,
        pyembroidery.TRIM,
        pyembroidery.COLOR_CHANGE,
        pyembroidery.STOP,
        pyembroidery.END,
    }
)


@dataclass
class StitchData:
    """Segmentos visibles de un diseño, en orden de cosido."""

    p0: NDArray[np.float32]  # (N, 2) inicio de cada segmento, mm
    p1: NDArray[np.float32]  # (N, 2) final de cada segmento, mm
    color: NDArray[np.float32]  # (N, 3) RGB lineal del hilo
    order: NDArray[np.int32]  # (N,) orden de cosido = orden de pintado
    thread_index: NDArray[np.int32]  # (N,) índice del bloque de color
    palette_srgb: NDArray[np.float32]  # (K, 3) color sRGB de cada bloque
    turn: NDArray[np.float32]  # (N, 2) giro del hilo en el inicio y el final, en [0, 1]

    @property
    def count(self) -> int:
        return int(self.p0.shape[0])

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(min_x, min_y, max_x, max_y) en mm de los segmentos visibles."""
        pts = np.concatenate([self.p0, self.p1])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])

    def select(self, mask: NDArray[np.bool_]) -> StitchData:
        """Subconjunto de segmentos (conserva el orden de cosido relativo)."""
        return StitchData(
            p0=self.p0[mask],
            p1=self.p1[mask],
            color=self.color[mask],
            order=self.order[mask],
            thread_index=self.thread_index[mask],
            palette_srgb=self.palette_srgb,
            turn=self.turn[mask],
        )

    @property
    def lengths(self) -> NDArray[np.float32]:
        """Longitud de cada segmento en mm."""
        return np.hypot(*(self.p1 - self.p0).T).astype(np.float32)


def read_pattern(path: str | Path) -> Any:
    """Lee un archivo con `pyembroidery.read()` validando formato y contenido."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise EmbroideryError(
            f"Formato no soportado: {ext or p.name!r}. "
            f"Formatos admitidos: {', '.join(SUPPORTED_EXTENSIONS)}."
        )
    if not p.is_file():
        raise EmbroideryError(f"No existe el archivo: {p}")
    if p.stat().st_size == 0:
        raise EmbroideryError(f"El archivo está vacío: {p}")
    try:
        pattern = pyembroidery.read(str(p))
    except Exception as exc:  # pyembroidery lanza excepciones variadas con datos corruptos
        raise EmbroideryError(f"No se pudo leer {p.name}: {exc}") from exc
    if pattern is None or not pattern.stitches:
        raise EmbroideryError(f"El archivo no contiene puntadas legibles: {p}")
    return pattern


def _resolve_palette(
    pattern: Any, n_blocks: int, colors: tuple[str, ...] | None, has_color: bool
) -> NDArray[np.float32]:
    """Color sRGB de cada bloque: `colors` > hilos del archivo > paleta por defecto."""
    if colors:
        source = [parse_hex_color(c) for c in colors]
    elif has_color and pattern.threadlist:
        source = [
            ((t.color >> 16 & 255) / 255.0, (t.color >> 8 & 255) / 255.0, (t.color & 255) / 255.0)
            for t in pattern.threadlist
        ]
    else:
        source = [parse_hex_color(c) for c in DEFAULT_PALETTE]
        print(
            "aviso: el archivo no trae colores de hilo; se usa la paleta por defecto "
            "(puedes cambiarla con --colors).",
            file=sys.stderr,
        )
    return np.array([source[i % len(source)] for i in range(n_blocks)], dtype=np.float32)


def _turn_factors(
    idx: NDArray[np.int64], p0: NDArray[np.float64], p1: NDArray[np.float64]
) -> NDArray[np.float32]:
    """Giro del hilo en cada extremo de cada segmento: `(1 − t_a · t_b) / 2`.

    Vale 0 si el hilo sigue recto hacia la puntada contigua (pespunte, tatami) y
    1 si invierte el sentido (satén). Un extremo sin puntada contigua (inicio,
    corte o salto) cuenta como `FREE_END_TURN`: el hilo se hunde en la tela.
    """
    d = p1 - p0
    t = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    turn = np.full((idx.size, 2), FREE_END_TURN, np.float32)
    if idx.size > 1:
        contiguous = idx[1:] == idx[:-1] + 1
        value = (0.5 * (1.0 - (t[1:] * t[:-1]).sum(axis=1))).astype(np.float32)
        turn[:-1, 1][contiguous] = value[contiguous]
        turn[1:, 0][contiguous] = value[contiguous]
    return turn


def extract_stitches(
    pattern: Any,
    *,
    colors: tuple[str, ...] | None = None,
    has_color: bool = True,
    flip_y: bool = False,
) -> StitchData:
    """Convierte un `EmbPattern` en segmentos visibles.

    Un segmento existe solo entre dos STITCH consecutivos sin JUMP, TRIM,
    COLOR_CHANGE, STOP ni END entre medias; el primer STITCH tras un salto o
    corte no se une al punto anterior.
    """
    raw = np.asarray(pattern.stitches, dtype=np.float64).reshape(-1, 3)
    if raw.shape[0] == 0:
        raise EmbroideryError("El diseño no contiene puntadas.")
    cmd = raw[:, 2].astype(np.int64) & pyembroidery.COMMAND_MASK
    xy = raw[:, :2] / UNITS_PER_MM

    is_stitch = cmd == pyembroidery.STITCH
    # Bloque de color de cada comando: número de COLOR_CHANGE anteriores.
    block = np.cumsum(cmd == pyembroidery.COLOR_CHANGE)
    # Un segmento i-1 -> i es visible si ambos comandos son STITCH. Cualquier
    # comando no-STITCH entre medias rompe la adyacencia, y eso incluye todos
    # los de _BREAK_COMMANDS (y también SEQUIN, etc., que no dibujan hilo).
    visible = is_stitch[1:] & is_stitch[:-1]
    idx = np.nonzero(visible)[0] + 1
    p0 = xy[idx - 1]
    p1 = xy[idx]
    length = np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1])
    keep = length >= MIN_SEGMENT_MM
    idx, p0, p1 = idx[keep], p0[keep], p1[keep]
    if idx.size == 0:
        raise EmbroideryError("El diseño no tiene puntadas visibles (solo saltos o cortes).")

    if flip_y:
        p0 = p0 * np.array([1.0, -1.0])
        p1 = p1 * np.array([1.0, -1.0])

    turn = _turn_factors(idx, p0, p1)
    thread_index = block[idx].astype(np.int32)
    n_blocks = int(block.max()) + 1
    palette = _resolve_palette(pattern, n_blocks, colors, has_color)
    color = srgb_to_linear(palette)[thread_index]
    return StitchData(
        p0=p0.astype(np.float32),
        p1=p1.astype(np.float32),
        color=color.astype(np.float32),
        order=np.arange(idx.size, dtype=np.int32),
        thread_index=thread_index,
        palette_srgb=palette,
        turn=turn,
    )


def load_stitches(
    path: str | Path, *, colors: tuple[str, ...] | None = None, flip_y: bool = False
) -> StitchData:
    """Lee un archivo y devuelve sus segmentos visibles."""
    pattern = read_pattern(path)
    has_color = Path(path).suffix.lower() not in COLORLESS_EXTENSIONS
    return extract_stitches(pattern, colors=colors, has_color=has_color, flip_y=flip_y)


__all__ = [
    "DEFAULT_PALETTE",
    "SUPPORTED_EXTENSIONS",
    "StitchData",
    "extract_stitches",
    "load_stitches",
    "read_pattern",
]
