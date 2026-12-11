"""Benchmark con un patrón sintético de 25.000 puntadas.

Objetivo: menos de 5 s con `--width 1200 --supersample 2` en una CPU de 4 núcleos.

Uso:
    python tools/benchmark.py [--stitches 25000] [--width 1200] [--supersample 2] [--no-numba]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

TARGET_SECONDS = 5.0
MM = 10.0  # unidades de pyembroidery por mm


def synthetic_pattern(n_stitches: int = 25_000):  # type: ignore[no-untyped-def]
    """Dos rellenos tatami superpuestos (a 0° y 60°) y un borde de satén."""
    import pyembroidery

    p = pyembroidery.EmbPattern()
    for color in (0x2A5CAA, 0xE0A030, 0xC03040):
        thread = pyembroidery.EmbThread()
        thread.color = color
        p.add_thread(thread)

    def tatami(cx: float, cy: float, w: float, h: float, angle: float, budget: int) -> int:
        ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        count, row, y = 0, 0, -h / 2
        while y <= h / 2 and count < budget:
            n = int(w / 3.5)
            xs = [-w / 2 + (i + (0.5 if row % 2 else 0.0)) * 3.5 for i in range(n + 1)]
            xs = [min(x, w / 2) for x in xs]
            for x in xs[::-1] if row % 2 else xs:
                p.add_stitch_absolute(
                    pyembroidery.STITCH, (cx + x * ca - y * sa) * MM, (cy + x * sa + y * ca) * MM
                )
                count += 1
            y += 0.4
            row += 1
        return count

    used = tatami(0.0, 0.0, 110.0, 90.0, 0.0, int(n_stitches * 0.45))
    p.add_command(pyembroidery.COLOR_CHANGE)
    p.add_stitch_absolute(pyembroidery.JUMP, -30.0 * MM, -25.0 * MM)
    used += tatami(0.0, 0.0, 70.0, 55.0, 60.0, int(n_stitches * 0.35))
    p.add_command(pyembroidery.COLOR_CHANGE)
    # Borde de satén en círculo hasta completar el número de puntadas.
    remaining = max(n_stitches - used, 0)
    p.add_stitch_absolute(pyembroidery.JUMP, 58.0 * MM, 0.0)
    for i in range(remaining + 1):
        a = 2.0 * math.pi * i / max(remaining, 1)
        r = 58.0 if i % 2 else 54.0
        p.add_stitch_absolute(pyembroidery.STITCH, r * math.cos(a) * MM, r * math.sin(a) * MM)
    p.end()
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark del renderizador.")
    ap.add_argument("--stitches", type=int, default=25_000)
    ap.add_argument("--width", type=int, default=1200)
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--no-numba", action="store_true", help="Fuerza el kernel NumPy puro.")
    ap.add_argument("--output", help="Guarda el render en este PNG.")
    args = ap.parse_args(argv)
    if args.no_numba:
        os.environ["EMBROIDERY_RENDER_NO_NUMBA"] = "1"
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")

    from embroidery_renderer.config import RenderOptions
    from embroidery_renderer.geometry import raster_backend
    from embroidery_renderer.parser import extract_stitches
    from embroidery_renderer.renderer import render_stitches

    pattern = synthetic_pattern(args.stitches)
    opts = RenderOptions(width=args.width, supersample=args.supersample)
    t0 = time.perf_counter()
    stitches = extract_stitches(pattern)
    parse = time.perf_counter() - t0
    backend = raster_backend()[1]
    print(f"puntadas visibles: {stitches.count}  |  kernel: {backend}  |  "
          f"núcleos: {os.cpu_count()}")  # fmt: skip

    # Calentamiento: compila el kernel de numba (queda en caché de disco).
    warm = RenderOptions(width=200, supersample=1)
    t0 = time.perf_counter()
    render_stitches(stitches, warm)
    print(f"calentamiento (JIT/cachés): {time.perf_counter() - t0:.2f} s")

    best: dict[str, float] | None = None
    image = None
    for _ in range(max(args.repeat, 1)):
        image, timings = render_stitches(stitches, opts)
        if best is None or timings["total"] < best["total"]:
            best = timings
    assert best is not None and image is not None
    print(f"\nsalida {image.width}×{image.height} px, supersample {args.supersample} "
          f"(mejor de {args.repeat}):")  # fmt: skip
    print(f"  {'extracción':<12} {parse:7.3f} s")
    for name, seconds in best.items():
        if name != "total":
            print(f"  {name:<12} {seconds:7.3f} s")
    total = best["total"] + parse
    verdict = "CUMPLE" if total < TARGET_SECONDS else "NO CUMPLE"
    print(f"  {'total':<12} {total:7.3f} s   -> {verdict} el objetivo de {TARGET_SECONDS:.0f} s")
    if args.output:
        image.save(args.output)
    return 0 if total < TARGET_SECONDS else 1


if __name__ == "__main__":
    raise SystemExit(main())
