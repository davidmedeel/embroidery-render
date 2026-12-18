# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

## [1.2.1] - 2026-12-18

### Fixed

- Rendered images leave out connectors between objects of the same colour that a file stores as
  one long stitch without a trim (tie-off, long stitch, tie-in), as Wilcom does when it saves an
  image. `--show-travel` and the web stitch view keep them.

## [1.2.0] - 2026-12-13

Closer to commercial previews on wide satin, long stitches and travel moves, plus an online demo
and an HTTP API.

### Added

- Long satin stitches that a file stores as "trim + jump" (satin without auto split) are drawn
  as thread, as commercial previews do.
- Rendered images leave out the tail of a travel move: the stitch right after a jump that
  continues the jump's line. `--show-travel` (and the web stitch view) keeps them and the web view
  draws jumps and trims as dashed lines.
- Wide satin: long stitches get a flatter arch, rounder thread strips, stronger twist and their
  thread texture back, so wide columns look like thread instead of plastic.
- Online demo on GitHub Pages (https://davidmedeel.github.io/embroidery-render/): renders in the browser with Pyodide; files are never uploaded.
- The web demo serves its Python dependencies itself (no PyPI lookups on each visit), defaults to
  1200 px and shows a copyright line with the current year.
- New sample design in `examples/demo.pes`. `examples/make_demo.py` still generates the flower
  used for `docs/demo*.png` (as `examples/flower.pes`, not stored in the repository).
- HTTP API (`server/app.py`, FastAPI) with size, stitch, width and concurrency limits, a `Dockerfile`
  and the `api` extra.

### Fixed

- 32-bit platforms (WebAssembly): index arrays passed to `numpy.bincount` use the native integer size.
- In the browser the renderer runs single-threaded (no threads in WebAssembly).

## [1.1.0] - 2026-12-11

Shading tuned against ten reference renders from a commercial digitizing package, covering
fills, satin columns, text, outlines and light, dark and saturated threads.

### Added

- **Automatic trim of travel threads.** A thread that leaves a tie-off and crosses bare fabric
  to the next object is hidden, as machines and simulators do (`--auto-trim-mm`, default 2.5;
  0 disables it).
- `--palette pec` uses the fixed Brother palette stored in the PEC block of a PES file instead
  of the RGB of its thread list, for files whose RGB does not match the intended threads.
- Fine thread texture: dark gap between neighbouring threads (`--groove`), slanted ply lines of
  the twist (`--twist-groove`), needle holes on fills (`--needle-dip`) and a soft sheen in the
  middle of each fill stitch.
- Highlight shoulder: bright threads roll off smoothly instead of clipping to flat white, so
  white and pastel threads keep their volume.
- GitHub Actions CI on Linux and Windows.

### Changed

- The twist pattern is computed in design coordinates, so the ply lines of neighbouring rows
  line up into continuous diagonals across a fill, as in commercial previews.
- Ambient occlusion and relief work at scales above one thread width: fills no longer show
  continuous dark stripes between rows.
- Satin columns: weaker grooves, twist lines and stitch-edge occlusion, a slightly higher arch
  and a wider specular lobe, for a smoother, silkier column.
- Light parameters re-fitted per thread colour; black threads have a deeper body and a sharper
  highlight.
- Faster: cavity shading runs in parallel strips, self-shadowing in row bands and large blurs at
  reduced resolution (25,000 stitches at 1200 px in about 4.7 s with numba).

## Before 1.1.0

Development versions without tags (package version 0.1.0): CPU deferred-shading pipeline
(height map, twisted-thread normals, Kajiya-Kay specular, ambient occlusion, self-shadowing),
PES/DST/JEF/EXP input through pyembroidery, presets, calibration and comparison tools.

[Unreleased]: https://github.com/davidmedeel/embroidery-render/compare/v1.2.1...HEAD
[1.2.1]: https://github.com/davidmedeel/embroidery-render/releases/tag/v1.2.1
[1.2.0]: https://github.com/davidmedeel/embroidery-render/releases/tag/v1.2.0
[1.1.0]: https://github.com/davidmedeel/embroidery-render/releases/tag/v1.1.0
