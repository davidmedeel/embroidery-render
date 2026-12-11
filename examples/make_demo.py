"""Genera un diseño de demostración original (una flor) y lo renderiza.

Uso:
    python examples/make_demo.py            # escribe examples/flower.pes y docs/demo*.png
"""

from __future__ import annotations

import math
from pathlib import Path

import pyembroidery

from embroidery_renderer import render_file

MM = 10.0  # unidades de pyembroidery por mm
ROOT = Path(__file__).resolve().parent.parent


def _thread(pattern: pyembroidery.EmbPattern, color: int) -> None:
    thread = pyembroidery.EmbThread()
    thread.color = color
    pattern.add_thread(thread)


def _move(pattern: pyembroidery.EmbPattern, x: float, y: float) -> None:
    pattern.add_command(pyembroidery.TRIM)
    pattern.add_stitch_absolute(pyembroidery.JUMP, x * MM, y * MM)


def _stitch(pattern: pyembroidery.EmbPattern, x: float, y: float) -> None:
    pattern.add_stitch_absolute(pyembroidery.STITCH, x * MM, y * MM)


def petal(pattern: pyembroidery.EmbPattern, angle: float, r0: float, r1: float, w: float) -> None:
    """Pétalo de satén: zigzag cuyo ancho sigue un seno a lo largo del eje."""
    ca, sa = math.cos(angle), math.sin(angle)
    steps = int((r1 - r0) / 0.2)
    _move(pattern, r0 * ca, r0 * sa)
    for i in range(steps + 1):
        t = i / steps
        r = r0 + (r1 - r0) * t
        half = 0.4 + 0.5 * w * math.sin(math.pi * t) ** 0.8
        side = 1.0 if i % 2 else -1.0
        _stitch(pattern, r * ca - side * half * sa, r * sa + side * half * ca)


def tatami_disc(pattern: pyembroidery.EmbPattern, radius: float, angle: float) -> None:
    """Disco relleno con tatami inclinado."""
    ca, sa = math.cos(angle), math.sin(angle)
    row, y = 0, -radius + 0.2
    first = True
    while y < radius:
        half = math.sqrt(max(radius * radius - y * y, 0.0))
        n = max(int(2 * half / 3.2), 1)
        xs = [-half + (i + (0.5 if row % 2 else 0.0)) * 3.2 for i in range(n + 1)]
        xs = sorted({-half, *[x for x in xs if -half < x < half], half})
        for x in xs[::-1] if row % 2 else xs:
            px, py = x * ca - y * sa, x * sa + y * ca
            if first:
                _move(pattern, px, py)
                first = False
            _stitch(pattern, px, py)
        y += 0.38
        row += 1


def ring(pattern: pyembroidery.EmbPattern, r_in: float, r_out: float) -> None:
    """Anillo de satén."""
    n = int(2 * math.pi * r_out / 0.2)
    _move(pattern, r_in, 0.0)
    for i in range(n + 1):
        a = 2 * math.pi * i / n
        r = r_out if i % 2 else r_in
        _stitch(pattern, r * math.cos(a), r * math.sin(a))


def running_circle(pattern: pyembroidery.EmbPattern, radius: float) -> None:
    """Pespunte triple en círculo."""
    n = int(2 * math.pi * radius / 2.5)
    _move(pattern, radius, 0.0)
    for _ in range(3):
        for i in range(n + 1):
            a = 2 * math.pi * i / n
            _stitch(pattern, radius * math.cos(a), radius * math.sin(a))


def build() -> pyembroidery.EmbPattern:
    p = pyembroidery.EmbPattern()
    for color in (0xD9485F, 0xF2A65A, 0x2F6F5E, 0xF4E9D8, 0x243B53):
        _thread(p, color)
    for k in range(0, 10, 2):
        petal(p, 2 * math.pi * k / 10, 15.0, 40.0, 11.0)
    p.add_command(pyembroidery.COLOR_CHANGE)
    for k in range(1, 10, 2):
        petal(p, 2 * math.pi * k / 10, 15.0, 36.0, 9.0)
    p.add_command(pyembroidery.COLOR_CHANGE)
    tatami_disc(p, 14.5, math.radians(25))
    p.add_command(pyembroidery.COLOR_CHANGE)
    ring(p, 13.2, 16.6)
    p.add_command(pyembroidery.COLOR_CHANGE)
    running_circle(p, 44.0)
    p.end()
    return p


def main() -> None:
    design = ROOT / "examples" / "flower.pes"
    pyembroidery.write(build(), str(design))
    render_file(design, ROOT / "docs" / "demo.png", width=1100, padding=4.0, bg="fabric")
    render_file(design, ROOT / "docs" / "demo_transparent.png", width=1100, padding=4.0)
    print(f"escrito {design} y docs/demo*.png")


if __name__ == "__main__":
    main()
