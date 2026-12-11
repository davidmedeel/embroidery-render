"""Patrones sintéticos generados en memoria con pyembroidery."""

from __future__ import annotations

from pathlib import Path

import pyembroidery
import pytest

FORMATS = (".pes", ".dst", ".jef", ".exp")
MM = 10.0  # unidades de pyembroidery por mm


def _thread(pattern: pyembroidery.EmbPattern, color: int) -> None:
    thread = pyembroidery.EmbThread()
    thread.color = color
    pattern.add_thread(thread)


def satin_column(length_mm: float = 30.0, width_mm: float = 4.0) -> pyembroidery.EmbPattern:
    """Columna de satén horizontal: zigzag de paso 0.4 mm."""
    p = pyembroidery.EmbPattern()
    _thread(p, 0xCC3344)
    x = 0.0
    top = True
    while x <= length_mm:
        p.add_stitch_absolute(pyembroidery.STITCH, x * MM, (0.0 if top else width_mm) * MM)
        top = not top
        x += 0.2
    p.end()
    return p


def _tatami_rows(
    p: pyembroidery.EmbPattern, x0: float, y0: float, w: float, h: float,
    spacing: float = 0.4, stitch: float = 3.0,
) -> None:  # fmt: skip
    row = 0
    y = y0
    while y <= y0 + h:
        n = max(int(w / stitch), 1)
        xs = [x0 + (i + (0.5 if row % 2 else 0.0)) * stitch for i in range(n + 1)]
        xs = [min(max(x, x0), x0 + w) for x in xs]
        xs = sorted(set([x0, *xs, x0 + w]))
        if row % 2:
            xs = xs[::-1]
        for x in xs:
            p.add_stitch_absolute(pyembroidery.STITCH, x * MM, y * MM)
        y += spacing
        row += 1


def tatami_fill(w: float = 20.0, h: float = 12.0) -> pyembroidery.EmbPattern:
    """Relleno tatami rectangular."""
    p = pyembroidery.EmbPattern()
    _thread(p, 0x2255AA)
    _tatami_rows(p, 0.0, 0.0, w, h)
    p.end()
    return p


def two_layers() -> pyembroidery.EmbPattern:
    """Un tatami grande y, encima, otro más pequeño de otro color."""
    p = pyembroidery.EmbPattern()
    _thread(p, 0x2255AA)
    _thread(p, 0xEEAA22)
    _tatami_rows(p, 0.0, 0.0, 24.0, 12.0)
    p.add_command(pyembroidery.COLOR_CHANGE)
    p.add_stitch_absolute(pyembroidery.JUMP, 8.0 * MM, 3.0 * MM)
    _tatami_rows(p, 8.0, 3.0, 8.0, 6.0)
    p.end()
    return p


def jumps_and_trims() -> pyembroidery.EmbPattern:
    """Tres barras verticales separadas 20 mm: la 1ª y la 2ª unidas por un JUMP,
    la 2ª y la 3ª por un TRIM + JUMP."""
    p = pyembroidery.EmbPattern()
    _thread(p, 0x118833)

    def bar(x: float) -> None:
        for i in range(11):
            p.add_stitch_absolute(pyembroidery.STITCH, x * MM, i * 2.0 * MM)

    bar(0.0)
    p.add_stitch_absolute(pyembroidery.JUMP, 20.0 * MM, 0.0)
    bar(20.0)
    p.add_command(pyembroidery.TRIM)
    p.add_stitch_absolute(pyembroidery.JUMP, 40.0 * MM, 0.0)
    bar(40.0)
    p.end()
    return p


PATTERNS = {
    "satin": satin_column,
    "tatami": tatami_fill,
    "layers": two_layers,
    "jumps": jumps_and_trims,
}


@pytest.fixture(scope="session")
def pattern_files(tmp_path_factory: pytest.TempPathFactory) -> dict[tuple[str, str], Path]:
    """Escribe cada patrón sintético en los cuatro formatos."""
    root = tmp_path_factory.mktemp("patterns")
    files: dict[tuple[str, str], Path] = {}
    for name, factory in PATTERNS.items():
        for ext in FORMATS:
            path = root / f"{name}{ext}"
            pyembroidery.write(factory(), str(path))
            files[(name, ext)] = path
    return files
