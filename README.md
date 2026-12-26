# embroidery-render

[![CI](https://github.com/davidmedeel/embroidery-render/actions/workflows/ci.yml/badge.svg)](https://github.com/davidmedeel/embroidery-render/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/davidmedeel/embroidery-render)](https://github.com/davidmedeel/embroidery-render/releases)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Photorealistic embroidery file renderer for Python.** Turn machine embroidery files
(`.pes`, `.dst`, `.jef`, `.exp`, `.hus`, `.sew`) into realistic PNG previews that match Wilcom's TrueView, on CPU only.
No GPU, no OpenGL, no drivers: it runs on any server.

![The same PES file rendered by Wilcom e4 (left) and by embroidery-render (right), with a 2x detail of each below](docs/comparison-wilcom.jpg)

*Same PES file: left, the preview saved from **Wilcom e4**; right, **embroidery-render**. Bottom row: the
same region of each at 2× zoom.*

**[Try it online](https://medelembroidery.com/tools/pes-to-png/)**: drop a PES, DST, JEF, EXP, HUS or SEW file and download the PNG. It runs in your
browser with [Pyodide](https://pyodide.org/), so the file is never uploaded.
**[Embroidery to video](https://medelembroidery.com/tools/embroidery-to-video/)** plays the
design stitch by stitch and downloads it as MP4 or WebM.
**[Embroidery converter](https://medelembroidery.com/tools/embroidery-converter/)** changes a file between PES, DST, JEF, EXP, HUS,
SEW and VP3. [See all the tools](https://medelembroidery.com/tools/).

[Leer en español](README.es.md)

## Why

Most embroidery previews are flat coloured lines. `embroidery-render` produces a preview that
looks like stitched thread, similar to the 3D views of commercial digitizing software, from a
single command or one Python call. Typical uses:

- Product thumbnails and mockups for embroidery shops and marketplaces.
- Server-side previews for uploaded PES / DST / JEF / EXP / HUS / SEW files.
- Batch conversion of an embroidery library to PNG with transparent background.

## Features

- Reads **PES, DST, JEF, EXP, HUS and SEW** through [pyembroidery](https://github.com/EmbroidePy/pyembroidery).
- Every stitch is a **two-ply twisted thread** that arches between its needle points. Its shape,
  twist and light were measured on Wilcom's TrueView, not tuned by eye.
- Stitches are painted in sewing order and each one covers what lies under it.
- Loose threads between objects (travel, connectors, uncut threads) are left out of the image.
- Backgrounds: transparent, solid colour or procedural fabric.
- Deterministic output: the same stitch always looks the same, also in a crop or a video frame.
- Stitch-out video (`.mp4`, `.webm`) at 60 to 240,000 stitches per minute.
- Pure NumPy + SciPy. Optional `numba` kernels give the same image much faster.

## Install

```bash
git clone https://github.com/davidmedeel/embroidery-render.git
cd embroidery-render
pip install -e ".[fast]"     # numpy, Pillow, scipy, pyembroidery + numba (recommended)
```

Use `pip install -e .` for the pure NumPy version, or `pip install -e ".[dev]"` for the test
tools. Requires Python 3.10 or newer.

To install a fixed release without cloning:

```bash
pip install "embroidery-render[fast,video] @ git+https://github.com/davidmedeel/embroidery-render.git@v2.0.0"
```

## Command line

```bash
embroidery-render design.pes preview.png --width 1200
embroidery-render design.dst preview.png --bg fabric --colors "#203a8f,#f2b600"
```

| Option | Meaning |
| --- | --- |
| `--width` / `--px-per-mm` | Output width in px (design bounding box + padding) or a fixed scale. Default 1200 px. |
| `--padding` | Margin in mm. |
| `--supersample` | Internal resolution = output × N (1 to 4). |
| `--thread-width` | Thread width in mm (0.4 = 40 wt). |
| `--shininess` | Strength of the white highlight (0 = matte). |
| `--light-angle`, `--light-elevation` | Light azimuth and elevation in degrees. |
| `--bg`, `--fabric-color` | `transparent`, `#RRGGBB` or `fabric`. |
| `--colors` | Thread palette override: `"#RRGGBB,#RRGGBB,..."`. |
| `--palette` | PES colours: `file` (RGB of the thread list, default) or `pec` (fixed Brother palette of the PEC block). |
| `--show-travel` | Viewing mode: keep travel threads, jump tails and connectors between objects that a rendered image leaves out. |
| `--auto-trim-mm` | Hide travel threads between objects that the file does not trim (after a tie-off, over bare fabric, path at least this long). Default 2.5; 0 disables it. |
| `--seed` | Seed for the fabric noise. |
| `--config preset.toml` | Load a preset. Precedence: defaults < preset < flags. |
| `--timings` | Print time per stage. |

### Video

If the output ends in `.mp4`, `.webm` or `.mov`, the CLI writes a video of the design being
stitched on a `#D6D6D6` background (needs `pip install "embroidery-render[video]"`, which brings
its own ffmpeg):

```bash
embroidery-render design.pes stitch-out.mp4                 # 240,000 stitches/min
embroidery-render design.pes stitch-out.webm --speed 30000 --width 1280
```

| Option | Meaning |
| --- | --- |
| `--speed` | Stitches per minute, 60 to 240000 (default 240000). |
| `--fps` | Frames per second (default 30). |
| `--keyframes` | Rendered phases of the stitch-out; more is closer to a full render per frame and slower (default 48). |
| `--max-duration` | Longest video allowed, in seconds (default 600). |

Video width defaults to 960 px. The design is rendered once per phase (each colour change, long
colours split further) and every pixel that changes is tagged with the stitch that reveals it, so
frames are built by painting those changes in order. From Python:
`build_animation(stitches, options)` and `write_video(animation, "out.mp4", speed=...)` in
`embroidery_renderer.animation`.

**Thread colours.** PES, JEF, HUS and SEW files store thread colours. DST and EXP do not: a high-contrast
default palette is used, a warning is printed to stderr, and `--colors` overrides it.

## Python API

```python
from embroidery_renderer import RenderOptions, render_file, render_pattern

image = render_file("design.pes", "preview.png", width=1600, bg="fabric")  # PIL.Image (RGBA)

import pyembroidery
pattern = pyembroidery.read("design.jef")
image = render_pattern(pattern, RenderOptions(px_per_mm=12, supersample=3))
```

Every parameter lives in one dataclass, `RenderOptions` (`config.py`). The CLI flags, the keyword
arguments of `render_file` and the TOML presets are all derived from it.

## How it works

1. **Parser.** A visible segment exists only between two consecutive stitches. Jumps, trims and
   colour changes draw no thread, and loose threads between objects are hidden: travel after a
   tie-off, connectors, and long threads the file never trims. Only the image changes. The
   embroidery file is never written, and `--show-travel` draws every stitch in it.
2. **Visibility.** Stitches are painted in sewing order. Each one covers the previous ones with
   the outline of its thread: two round plies twisted around each other, so the edge widens and
   narrows along the stitch. Only the number of the visible stitch is stored for each pixel.
3. **Light.** Each visible pixel is shaded once: the roundness of its ply, the slant of the twist and
   the arch of the stitch, which rises and falls within 2 mm of each needle point. One light, almost
   frontal, with a diffuse term and a white highlight. Satin columns change brightness with their
   angle, and a fill with the direction in which it is sewn.
4. **Output.** The internal image is averaged down to the final size and placed on the background.

## Performance

`python tools/benchmark.py` renders a synthetic 25,000-stitch design at `--width 1200
--supersample 2`. On the development machine it takes 2.6 s with `numba`; drawing is 0.5 s of that, and
the rest is finding the loose threads to hide.

## HTTP API

`embroidery_renderer/api.py` is a small FastAPI service with limits on file size, stitch count, width and
concurrent renders (environment variables `EMBROIDERY_API_MAX_BYTES`, `EMBROIDERY_API_MAX_STITCHES`,
`EMBROIDERY_API_MAX_WIDTH`, `EMBROIDERY_API_MAX_CONCURRENT`).

```bash
pip install -e ".[fast,api]"
uvicorn embroidery_renderer.api:app --port 8000
curl -F file=@design.pes -F width=900 http://localhost:8000/render -o preview.png
```

Interactive docs are served at `/docs`. The `Dockerfile` runs the same service and reads the port
from `$PORT`, so it deploys as is on Cloud Run, Fly.io or any Docker host with 2 GB
of memory. `deploy/vercel` deploys it on Vercel's free plan (personal, non-commercial use).
GitHub itself cannot host an API: GitHub Pages serves static files only, which is why the online
demo runs in the browser.

## Changelog

See [CHANGELOG.md](CHANGELOG.md). Current version: **2.0.0**.

## Tools

```bash
python tools/compare.py reference.png render.png --design design.pes -o comparison.png
python tools/benchmark.py
pytest
```

`compare.py` aligns a render with a reference image and reports luminance SSIM, ΔE2000,
high-frequency energy and the luminance histogram. See [CALIBRATION.md](CALIBRATION.md) for how
the thread model was measured.

## Limitations

- The fabric is not simulated: no fabric showing between stitches and no puckering.
- A thread is two smooth twisted plies, not a bundle of fibres.
- Orthographic view and one directional light.

## License

[MIT](LICENSE). Embroidery file reading is provided by pyembroidery (MIT).

© 2026 Developed by [David Medel](https://davidmedel.es/)
