"""CLI `embroidery-render`. Los flags se generan a partir de `RenderOptions`."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from .animation import (
    DEFAULT_FPS,
    DEFAULT_KEYFRAMES,
    DEFAULT_MAX_DURATION_S,
    DEFAULT_SPEED,
    MAX_SPEED,
    MIN_SPEED,
    VIDEO_CODECS,
    build_animation,
    write_video,
)
from .config import EmbroideryError, RenderOptions, make_options, option_fields
from .geometry import raster_backend
from .parser import COLORLESS_EXTENSIONS, extract_stitches, read_pattern, resolve_colors
from .renderer import render_file_timed

# Ancho por defecto del vídeo (px): menor que el de la imagen para que preparar sea rápido.
VIDEO_WIDTH_PX = 960


def build_parser() -> argparse.ArgumentParser:
    """Crea el parser con un flag por cada campo público de `RenderOptions`."""
    parser = argparse.ArgumentParser(
        prog="embroidery-render",
        description=(
            "Convierte archivos de bordado (.pes, .dst, .jef, .exp, .hus, .sew) en PNG "
            "fotorrealistas, o en un vídeo del cosido si la salida es .mp4, .webm o .mov."
        ),
    )
    parser.add_argument("input", help="Archivo de bordado de entrada.")
    parser.add_argument("output", help="PNG de salida, o vídeo (.mp4, .webm, .mov).")
    parser.add_argument("--config", metavar="PRESET.toml", help="Preset TOML con opciones.")
    parser.add_argument(
        "--timings", action="store_true", help="Muestra el tiempo por etapa en stderr."
    )
    video = parser.add_argument_group("vídeo (salida .mp4, .webm o .mov)")
    video.add_argument(
        "--speed",
        type=float,
        default=DEFAULT_SPEED,
        help=f"Puntadas por minuto, de {MIN_SPEED} a {MAX_SPEED} (defecto: {DEFAULT_SPEED}).",
    )
    video.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help=f"Fotogramas por segundo (defecto: {DEFAULT_FPS}).",
    )
    video.add_argument(
        "--keyframes",
        type=int,
        default=DEFAULT_KEYFRAMES,
        help=f"Fases renderizadas; más = más fiel y más lento (defecto: {DEFAULT_KEYFRAMES}).",
    )
    video.add_argument(
        "--max-duration",
        type=float,
        default=DEFAULT_MAX_DURATION_S,
        help=f"Duración máxima del vídeo en segundos (defecto: {DEFAULT_MAX_DURATION_S:.0f}).",
    )
    for f in option_fields():
        if not f.metadata.get("cli", True):
            continue
        flag = "--" + f.name.replace("_", "-")
        kind = f.metadata["kind"]
        default = f.default
        text = f"{f.metadata['help']} (defecto: {default})"
        # default=None para distinguir «no indicado» y respetar el preset.
        if kind is bool:
            parser.add_argument(
                flag, dest=f.name, action=argparse.BooleanOptionalAction, default=None, help=text
            )
        else:
            parser.add_argument(flag, dest=f.name, type=kind, default=None, help=text)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada. Devuelve 0 si va bien y 2 ante un error de usuario."""
    parser = build_parser()
    args = vars(parser.parse_args(argv))
    input_path = args.pop("input")
    output_path = args.pop("output")
    preset = args.pop("config")
    show_timings = args.pop("timings")
    video = {k: args.pop(k) for k in ("speed", "fps", "keyframes", "max_duration")}
    try:
        if Path(output_path).suffix.lower() in VIDEO_CODECS:
            if args["width"] is None and args["px_per_mm"] is None and preset is None:
                args["width"] = VIDEO_WIDTH_PX
            opts = make_options(preset, **args)
            timings = render_video(input_path, output_path, opts, **video)
        else:
            opts = make_options(preset, **args)
            _, timings = render_file_timed(input_path, output_path, opts)
    except EmbroideryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if show_timings:
        print(f"kernel de rasterizado: {raster_backend()[1]}", file=sys.stderr)
        for name, seconds in timings.items():
            print(f"  {name:<12} {seconds:7.3f} s", file=sys.stderr)
    return 0


def render_video(
    input_path: str,
    output_path: str,
    opts: RenderOptions,
    speed: float = DEFAULT_SPEED,
    fps: float = DEFAULT_FPS,
    keyframes: int = DEFAULT_KEYFRAMES,
    max_duration: float = DEFAULT_MAX_DURATION_S,
) -> dict[str, float]:
    """Lee el diseño, prepara la animación y escribe el vídeo. Devuelve los tiempos."""
    opts.validate()
    start = time.perf_counter()
    pattern = read_pattern(input_path)
    stitches = extract_stitches(
        pattern,
        colors=resolve_colors(input_path, pattern, opts.colors, opts.palette),
        has_color=Path(input_path).suffix.lower() not in COLORLESS_EXTENSIONS,
        flip_y=opts.flip_y,
        auto_trim_mm=opts.auto_trim_mm,
        show_travel=opts.show_travel,
    )
    t1 = time.perf_counter()
    anim = build_animation(stitches, opts, keyframes=keyframes)
    t2 = time.perf_counter()
    duration = write_video(anim, output_path, speed=speed, fps=fps, max_duration=max_duration)
    t3 = time.perf_counter()
    return {
        "lectura": t1 - start,
        "fases": t2 - t1,
        "video": t3 - t2,
        "duracion": duration,
        "total": t3 - start,
    }


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
