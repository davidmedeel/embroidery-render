"""embroidery-render API on Vercel. Project setting: Root Directory = deploy/vercel."""

import os

# Límites del plan gratuito: 2 GB de memoria y 4,5 MB por petición y por respuesta.
os.environ.setdefault("EMBROIDERY_API_MAX_BYTES", "4000000")
os.environ.setdefault("EMBROIDERY_API_MAX_RESPONSE_BYTES", "4400000")
os.environ.setdefault("EMBROIDERY_API_MAX_SAMPLES", "6000000")

from embroidery_renderer.api import app  # noqa: E402

__all__ = ["app"]
