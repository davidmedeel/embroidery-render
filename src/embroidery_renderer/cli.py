"""CLI `embroidery-render`. Los flags se generan a partir de `RenderOptions`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .config import EmbroideryError, make_options, option_fields
from .geometry import raster_backend
from .renderer import render_file_timed


def build_parser() -> argparse.ArgumentParser:
    """Crea el parser con un flag por cada campo público de `RenderOptions`."""
    parser = argparse.ArgumentParser(
        prog="embroidery-render",
        description="Convierte archivos de bordado (.pes, .dst, .jef, .exp) en PNG fotorrealistas.",
    )
    parser.add_argument("input", help="Archivo de bordado de entrada.")
    parser.add_argument("output", help="PNG de salida.")
    parser.add_argument("--config", metavar="PRESET.toml", help="Preset TOML con opciones.")
    parser.add_argument(
        "--timings", action="store_true", help="Muestra el tiempo por etapa en stderr."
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
    try:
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


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
