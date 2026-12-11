"""Renderizador fotorrealista de bordados a PNG, en CPU."""

from .config import EmbroideryError, RenderOptions, load_preset, make_options
from .renderer import render_file, render_pattern

__version__ = "1.1.0"

__all__ = [
    "EmbroideryError",
    "RenderOptions",
    "load_preset",
    "make_options",
    "render_file",
    "render_pattern",
]
