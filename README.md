# embroidery-render

[![CI](https://github.com/davidmedeel/embroidery-render/actions/workflows/ci.yml/badge.svg)](https://github.com/davidmedeel/embroidery-render/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/davidmedeel/embroidery-render)](https://github.com/davidmedeel/embroidery-render/releases)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Photorealistic embroidery file renderer for Python.** Turn machine embroidery files
(`.pes`, `.dst`, `.jef`, `.exp`, `.hus`, `.sew`) into realistic PNG previews with 3D thread shading, on CPU only.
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
- Physically inspired pipeline: height map, per-thread normals with twist, anisotropic
  Kajiya-Kay specular, multi-scale ambient occlusion and height-field shadows.
- Stitches are painted in sewing order and stack on top of each other, so overlaps look raised.
- Lighting in linear colour space, Lanczos downsampling, 8-bit RGBA PNG output.
- Backgrounds: transparent, solid colour or procedural fabric.
- Deterministic output: all procedural noise comes from `--seed`.
- Stitch-out video (`.mp4`, `.webm`) at 60 to 240,000 stitches per minute.
- Pure NumPy + SciPy. Optional `numba` kernel for the rasterizer (about 8× faster on that stage).

## Install

```bash
git clone https://github.com/davidmedeel/embroidery-render.git
cd embroidery-render
pip install -e ".[fast]"     # numpy, Pillow, scipy, pyembroidery + numba (recommended)
```

Use `pip install -e .` for the pure NumPy version, or `pip install -e ".[dev]"` for the test
and calibration tools. Requires Python 3.10 or newer.

To install a fixed release without cloning:

```bash
pip install "embroidery-render[fast,video] @ git+https://github.com/davidmedeel/embroidery-render.git@v1.7.1"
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
| `--thread-width` | Thread width in mm. |
| `--twist-freq`, `--twist-depth` | Thread twist turns per mm and amplitude. |
| `--groove`, `--twist-groove` | Fine thread texture: dark gap between neighbouring threads and slanted ply lines of the twist (0 to 1). Both are softer on satin. |
| `--needle-dip` | Dark needle holes where a stitch continues straight into the next one (fills), giving the staggered fill pattern. |
| `--shininess`, `--gloss` | Specular intensity and exponent. |
| `--ao-strength` | Ambient occlusion strength. |
| `--shadow-strength`, `--shadow-softness` | Self-shadowing of the relief. |
| `--light-angle`, `--light-elevation` | Light azimuth and elevation in degrees. |
| `--bg`, `--fabric-color` | `transparent`, `#RRGGBB` or `fabric`. |
| `--colors` | Thread palette override: `"#RRGGBB,#RRGGBB,..."`. |
| `--palette` | PES colours: `file` (RGB of the thread list, default) or `pec` (fixed Brother palette of the PEC block). |
| `--show-travel` | Viewing mode: keep travel threads, jump tails and connectors between objects that a rendered image leaves out. |
| `--auto-trim-mm` | Hide travel threads between objects that the file does not trim (after a tie-off, over bare fabric, path at least this long). Default 2.5; 0 disables it. |
| `--seed` | Seed for all procedural noise. |
| `--config preset.toml` | Load a preset. Precedence: defaults < preset < flags. |
| `--debug-buffers DIR` | Save height, normals, tangent, AO, shadow, diffuse and specular buffers. |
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
2. **G-buffer.** Each stitch is rasterized in sewing order into colour, height, tangent, `u`
   (distance along the stitch), `v` (distance across the thread), coverage and stitch id. A new
   stitch rests on the compressed mean height of what lies under it.
3. **Normals.** Analytic cylinder normal, the arch of the stitch between its two needle points,
   the Sobel gradient of the relief, and a twist rotation around the thread axis. A cavity term
   darkens the gap between neighbouring threads, the ply lines of the twist and the needle
   holes of fills.
4. **Lighting.** Wrapped Lambert diffuse plus a two-lobe Kajiya-Kay specular, so satin columns
   change brightness with their angle to the light.
5. **Occlusion and shadows.** Multi-scale AO from the height field, darkening at needle points,
   and ray-marched self-shadowing.
6. **Post.** Highlight shoulder (bright threads roll off smoothly instead of clipping to flat
   white), background, drop shadow, Lanczos downsample, sRGB encode.

## Performance

`python tools/benchmark.py` renders a synthetic 25,000-stitch design at `--width 1200
--supersample 2`. On the development machine it takes 4.7 s with `numba` (also when limited to
4 threads) and 13 s with the pure NumPy kernel.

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

See [CHANGELOG.md](CHANGELOG.md). Current version: **1.7.0**.

## Tools

```bash
python tools/compare.py reference.png render.png --design design.pes -o comparison.png
python tools/calibrate.py reference.png design.pes -o presets/calibrated.toml
python tools/benchmark.py
pytest
```

`compare.py` aligns a render with a reference image and reports luminance SSIM, ΔE2000,
high-frequency energy and the luminance histogram. `calibrate.py` fits the shading parameters to
a reference image. See [CALIBRATION.md](CALIBRATION.md) for how the defaults were obtained.

## Limitations

- The fabric is not simulated: no fabric showing between stitches and no puckering.
- A thread is a twisted cylinder, not a bundle of fibres.
- Orthographic view and one directional light.

## License

[MIT](LICENSE). Embroidery file reading is provided by pyembroidery (MIT).

© 2026 Developed by [David Medel](https://davidmedel.es/)
