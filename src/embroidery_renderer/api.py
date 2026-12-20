"""HTTP API for embroidery-render.

    pip install -e ".[fast,api]"
    uvicorn embroidery_renderer.api:app --port 8000

POST /render with a multipart field `file` (.pes, .dst, .jef, .exp, .hus or .sew) returns a PNG.
Optional form fields: width, bg, supersample, palette. Limits are set with environment
variables (see the constants below) because a public endpoint spends the host's CPU.
"""

from __future__ import annotations

import asyncio
import io
import os
import tempfile
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from embroidery_renderer import __version__
from embroidery_renderer.config import EmbroideryError, make_options
from embroidery_renderer.geometry import compute_transform
from embroidery_renderer.parser import SUPPORTED_EXTENSIONS, load_stitches
from embroidery_renderer.renderer import render_stitches


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "")
    return int(value) if value.isdigit() else default


MAX_UPLOAD_BYTES = _env_int("EMBROIDERY_API_MAX_BYTES", 10 * 1024 * 1024)
MAX_STITCHES = _env_int("EMBROIDERY_API_MAX_STITCHES", 200_000)
MAX_WIDTH = _env_int("EMBROIDERY_API_MAX_WIDTH", 2000)
# Píxeles internos del render (ancho x alto x supersample²), que son los que fijan la memoria:
# unos 0,2 GB por millón. Con 0 no hay tope.
MAX_SAMPLES = _env_int("EMBROIDERY_API_MAX_SAMPLES", 0)
# Algunos alojamientos cortan las respuestas grandes (Vercel, 4,5 MB). Con 0 no hay tope.
MAX_RESPONSE_BYTES = _env_int("EMBROIDERY_API_MAX_RESPONSE_BYTES", 0)
MAX_CONCURRENT = _env_int("EMBROIDERY_API_MAX_CONCURRENT", 1)

app = FastAPI(
    title="embroidery-render API",
    version=__version__,
    description="Render PES, DST, JEF, EXP, HUS and SEW embroidery files to realistic PNG.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"])
_slots = asyncio.Semaphore(max(1, MAX_CONCURRENT))


@app.get("/")
def info() -> dict[str, object]:
    """Service description and limits."""
    return {
        "service": "embroidery-render",
        "version": __version__,
        "render": "POST /render (multipart: file, width, bg, supersample, palette)",
        "formats": list(SUPPORTED_EXTENSIONS),
        "limits": {
            "max_bytes": MAX_UPLOAD_BYTES,
            "max_stitches": MAX_STITCHES,
            "max_width": MAX_WIDTH,
            "max_samples": MAX_SAMPLES or None,
            "max_response_bytes": MAX_RESPONSE_BYTES or None,
        },
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _render(path: Path, width: int, bg: str, supersample: int, palette: str) -> bytes:
    options = make_options(None, width=width, bg=bg, supersample=supersample, palette=palette)
    options.validate()
    stitches = load_stitches(path, palette=palette, auto_trim_mm=options.auto_trim_mm)
    if stitches.count > MAX_STITCHES:
        raise HTTPException(413, f"The design has more than {MAX_STITCHES} stitches.")
    if MAX_SAMPLES and stitches.count:
        out = compute_transform(stitches.bounds, options)
        samples = out.out_width * out.out_height * supersample**2
        if samples > MAX_SAMPLES:
            fits = int(width * (MAX_SAMPLES / samples) ** 0.5)
            raise HTTPException(
                422, f"The image is too large for this server. Use width {fits} or less."
            )
    image, _ = render_stitches(stitches, options)
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    if MAX_RESPONSE_BYTES and buf.tell() > MAX_RESPONSE_BYTES:
        raise HTTPException(413, "The PNG is too large for this server. Use a smaller width.")
    return buf.getvalue()


@app.post(
    "/render",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}, "description": "Rendered PNG"}},
)
async def render(
    file: Annotated[
        UploadFile, File(description="Embroidery file: .pes, .dst, .jef, .exp, .hus or .sew")
    ],
    width: Annotated[int, Form(ge=16)] = 900,
    bg: Annotated[str, Form(description="transparent, #RRGGBB or fabric")] = "transparent",
    supersample: Annotated[int, Form(ge=1, le=2)] = 2,
    palette: Annotated[str, Form(pattern="^(file|pec)$")] = "file",
) -> Response:
    """Render an uploaded embroidery file and return the PNG."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            415, f"Unsupported format. Use one of {', '.join(SUPPORTED_EXTENSIONS)}."
        )
    if width > MAX_WIDTH:
        raise HTTPException(422, f"width must be at most {MAX_WIDTH}.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_BYTES} bytes.")
    async with _slots:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"design{suffix}"
            path.write_bytes(data)
            try:
                png = await run_in_threadpool(_render, path, width, bg, supersample, palette)
            except EmbroideryError as exc:
                raise HTTPException(422, str(exc)) from exc
            except HTTPException:
                raise
            except Exception as exc:  # archivo corrupto o no reconocido por pyembroidery
                raise HTTPException(422, f"Could not read the embroidery file: {exc}") from exc
    stem = Path(file.filename or "design").stem or "design"
    return Response(
        png,
        media_type="image/png",
        headers={
            "Content-Disposition": f"inline; filename*=UTF-8''{quote(stem + '.png', safe='')}"
        },
    )
