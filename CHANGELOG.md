# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

## [2.0.0] - 2026-12-26

The shading engine is new. The thread is no longer tuned by eye: its shape, twist, arch and light were
measured on Wilcom's TrueView with sample stitches made for the purpose
(see [CALIBRATION.md](CALIBRATION.md)).

### Changed

- Each stitch is a two-ply twisted thread that arches within 2 mm of its needle points. On a design
  that was not used for the measurements, the mean difference in tone with Wilcom's own image goes from
  8.4 to 1.8 levels out of 255.
- Fills change brightness with the direction in which they are sewn, as in Wilcom.
- Stitches cover each other with the outline of the thread. There are no height map, shadows or
  ambient occlusion any more: TrueView has none.
- Drawing a 50,000-stitch design at 300 dpi (2603 × 2256 px) takes about 1.1 s with `numba`.
- `raster_backend()` returns only the name of the backend (`numba` or `numpy`).
- `StitchData.color` is sRGB and is derived from the palette.

### Removed

- Options of the previous model: `twist_freq`, `twist_depth`, `packing`, `groove`, `twist_groove`,
  `needle_dip`, `fill_bead`, `gloss`, `spec_*`, `ambient`, `diffuse`, `wrap`, `ao_strength`, `shadow_*`,
  `drop_shadow`, `loft*`, `relief_strength`, `debug_buffers` and others. Presets and calls that still use
  them keep working: the option is ignored with a warning.
- `render_with_gbuffer`, the `shading`, `lighting_fx` and `colorspace` modules, `tools/calibrate.py` and
  `presets/calibrated.toml`.

## [1.7.1] - 2026-12-24

### Fixed

- Three kinds of loose thread that were still drawn: the last long stitch of an object when nothing
  is sewn after it, stitches of 25 mm or more (no machine can sew them; some programs leave them as
  position marks), and a long thread that leaves over its own object or enters the next one.

## [1.7.0] - 2026-12-23

### Added

- `POST /animate` in the HTTP API: the stitch animation as a compressed bundle. If
  `EMBROIDERY_API_KEY` is set, requests need that key in the `X-API-Key` header.

### Fixed

- Long threads between objects are hidden even when the file has no tie-off or trim next to them:
  straight lines of stitches much longer than those around them, links between two zigzag objects
  (letter to letter, berry to berry), short links that leave a tie-off, and the loose run that starts or ends a colour. As before,
  they are hidden only in the image: the embroidery file is never modified and `--show-travel`
  shows them.
- Stitches that belong to the design are no longer taken for connectors: cross stitch, open and
  double zigzag borders, lattices and other fills that repeat a motif.
- Hiding a covered stitch no longer opens a pinhole in the fill above it (light dots in a dark
  grille).

### Changed

- The online tools are now one site: PES to PNG, embroidery to video and a file converter (PES, DST,
  JEF, EXP, HUS, SEW and VP3). Its source is not part of this repository.

### Removed

- `web/` and `tools/build_web.py`, the source of the previous web demo.

## [1.6.0] - 2026-12-20

### Added

- Reads HUS (Husqvarna Viking, Pfaff) and SEW (Janome) files, in the library, the CLI, the API and
  the web demo. To write them, use the
  [pyembroidery fork](https://github.com/davidmedeel/pyembroidery).
- `deploy/vercel`: deploys the HTTP API on Vercel's free plan (personal, non-commercial use).
- API limits for small hosts: `EMBROIDERY_API_MAX_SAMPLES` (internal pixels, which set the memory
  used; the error says which width fits) and `EMBROIDERY_API_MAX_RESPONSE_BYTES`. Both are off by
  default.

### Changed

- The HTTP API is now part of the package: `uvicorn embroidery_renderer.api:app` replaces
  `uvicorn server.app:app`.

### Fixed

- The API failed with file names outside Latin-1 (Japanese, emoji).

## [1.5.4] - 2026-12-18

### Fixed

- Tiny holes inside the embroidery are closed. In a fill, the stitch ends taper and leave
  holes under 0.25 mm between rows, lined up in a diagonal (the tatami pattern). They were
  transparent, so on a light background (the web page, the grey of the video) they showed as
  white stripes across the fill, while a dark image viewer hid them. They are now filled with
  the colour of the nearest thread, in shadow. Wider gaps (between letters, inside a shape)
  stay transparent.
- A connector that enters the next satin parallel to its rows is hidden. Example: the stitch
  from the bar of the T to the stem of the H in small lettering. It looked like a row of the
  next satin; a real row now needs rows on both sides or, if it is the first or last one, one
  end a single pass from the next row.
- The web preview is shown at its exact size (one image pixel per screen pixel). With Windows
  display scaling or the height limit, the browser scaled it again and fine stitch detail
  turned into stripes that were not in the downloaded PNG.

## [1.5.3] - 2026-12-18

### Fixed

- The travel run between two objects of the same colour is hidden when rendering if it goes
  under the next object. Example: lettering where the machine ends one letter and runs a few
  stitches under the next one. Drawn under the satin, the run left a ridge that read as a thin
  line, and the short piece that crosses the gap between letters showed as a connector.
  - A run is up to 10 mm of running stitches between two zigzag objects (satin, fill). Each of
    its stitches is hidden if later stitches of its colour cover it, crossing it or as satin
    rows. If what stays uncovered is 1 mm or less, it is hidden too.
  - Runs that later stitches do not cover are kept.
- The last row of a satin section that sits on another section of the same colour no longer
  shows as a dark line across the letter. That row is almost fully visible and was shaded as a
  full round thread; its curvature is now limited like that of its neighbours.

## [1.5.2] - 2026-12-18

### Fixed

- Connectors that cross the gap in several stitches are now hidden when rendering. Example:
  the tip of a satin that runs over bare fabric into a travel path, which a later satin or
  fill covers (the eyes of a round patch joining its ring). Up to three stitches, 6 mm in all.
  - A chain of stitches only counts if it ends in such a travel: the next stitch runs at least
    1 mm under a later satin or fill of its colour, crossing it, covered by two or more
    stitches. Running detail lines (outlines that go back over themselves, spider webs, lines
    that meet at a junction) are kept.
  - A single stitch also counts when it ends in such a travel, however much later the covering
    object is stitched (it used to need it within the next 400 stitches).

## [1.5.1] - 2026-12-18

### Changed

- Narrow satin (small lettering) is smoother: below 3 mm per stitch the groove between
  stitches softens, down to half at 1.5 mm, so each stitch no longer reads as a coil. Wide
  satin columns are unchanged.

### Fixed

- More connectors hidden in small satin lettering:
  - a connector followed by a tiny tie-in stitch that doubles back no longer counts as the turn
    of a satin row;
  - a connector that leaves a satin turning slightly (not straight on) is no longer taken for
    one of its rows: a row must double back on its neighbours;
  - matching a connector with parallel satin rows is stricter (ends within 0.85 mm, was 1 mm).

## [1.5.0] - 2026-12-18

### Changed

- Thread width 0.4 → 0.45 mm (`thread_width`, also in `presets/calibrated.toml`). Rows of open
  tatami fills left about 9 % of bare fabric between them, which showed as light hatching,
  strongest in small images and videos. Real thread flattens and closes those gaps, as in
  Wilcom's images; running stitches also read as a slightly fuller cord.
- More connectors are hidden when rendering (they still show in view mode):
  - the last pass of a satin that carries straight on to the next letter. It is parallel to
    the satin rows and about as long, but it does not turn back like them;
  - connectors up to 6 mm long (was 4 mm);
  - connectors that enter the next object at the corner of a satin, where its following passes
    are a row spacing away (search radius 0.35 → 0.6 mm).
- Web video player redesigned: centred transport with a single play/pause button, colour
  timeline with round playhead and range handles, modern speed slider, and a download button
  that offers the whole design or the marked range. Icons are Google's Material Symbols.

### Fixed

- Web demo: the PNG preview and the video looked hatched and streaky (the downloaded PNG was
  fine). The browser shrank them in a way that turned fine stitch detail into moiré. The PNG
  preview is now reduced with Lanczos in the worker, and the video is drawn at its on-screen
  size with high-quality smoothing (downloads still record the full resolution).
- Web video player: the play button in the middle of the toolbar played backwards, so at the
  start it seemed to do nothing. Play and pause are now one button.

## [1.4.2] - 2026-12-18

### Changed

- Satin on light threads. The deeper satin groove and twist from 1.4.0 left white and other
  light satin (lettering, wide columns) looking streaky and dirty. Both now soften with the
  thread's brightness (up to 60 % on white), so light satin reads as smooth thread, as in
  commercial simulators, while dark and saturated colours keep the 1.4.0 detail.
- Satin columns have more volume: the thread darkens towards the ends where it turns
  (`turn_shadow` 0.044 → 0.45), giving each column a rounded, cushioned edge. Fill and running
  stitches are unchanged.

### Fixed

- Web demo: the preview shrank the 1200 px PNG in a single step, which turned fine stitch
  detail into wide false bands (the downloaded PNG was fine). The preview is now reduced in
  halving steps to the size it is shown at.

## [1.4.1] - 2026-12-18

### Fixed

- The web demo failed with "Cannot cast array data from dtype('int64') to dtype('int32')" on
  every file. The new connector rule passed 64-bit repeat counts to NumPy, which the 32-bit
  WebAssembly build of Python does not accept. They now use the platform integer size.

## [1.4.0] - 2026-12-18

Cleaner rendered images and satin that reads stitch by stitch.

### Changed

- Satin texture. Each satin stitch now shows as its own thread: a deeper groove along its
  edges (starting closer to the crest), a twist pattern of its own instead of diagonal bands
  across the column, and less blotchy fibre grain. The groove fades near the ends where the
  thread turns, so column edges no longer get a light rim. The extra detail fades in between
  6 and 10 output pixels per mm, so small previews keep the previous, smoother look. Fill and
  running stitches are unchanged.

### Fixed

- Rendered images leave out more connectors between objects of the same colour:
  - short bridges (0.5 to 4 mm) that cross bare fabric from the end of one object into the
    next. Rows of fill or satin, row turns and split satin are excluded;
  - long connectors whose tie is one or two short stitches away;
  - long connectors that run along the edge of another object. A later stitch now counts as
    covering a connector only if it passes over it, not if it just touches it.

  View mode (`--show-travel`, the web stitch view) still shows them, as embroidery software does.

## [1.3.0] - 2026-12-18

Embroidery to video: watch a design being stitched, from the command line or in the browser.

### Added

- Video output. When the output file ends in `.mp4`, `.webm` or `.mov`, the CLI writes a video
  of the design being stitched on a `#D6D6D6` background. `--speed` sets stitches per minute
  (60 to 240000, default 240000); `--fps`, `--keyframes` and `--max-duration` are also
  available. Needs the new `video` extra (`imageio-ffmpeg`).
- `embroidery_renderer.animation`: `build_animation` renders the stitch-out once per phase
  (colour changes, with long colours split) and stores which stitch reveals each pixel, so
  any frame is the background plus a list of pixel changes. `write_video` encodes it with ffmpeg.
- New web page, "Embroidery to video" (`/video/`, `/es/video/`), with a player modelled on
  commercial stitch simulators: colour timeline with range markers, stitch counter, start,
  previous/next colour, reverse, pause, stop, play, speed slider in stitches per minute and a
  follow-the-needle zoom. The play menu downloads the whole design or the marked range as MP4
  (Chrome, Edge, Safari) or WebM (Firefox), recorded in the browser.
- `RasterCanvas` (paint stitches in batches) and `shade_gbuffer` (shade any G-buffer window),
  used by the animation.

### Changed

- Thread twist and fibre grain are computed in design coordinates, and per-stitch colour
  variation from the stitch number. A window of a design now renders exactly like the same
  region of the whole image. Images keep the same look; the grain pattern is shifted.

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

[Unreleased]: https://github.com/davidmedeel/embroidery-render/compare/v1.4.2...HEAD
[1.4.2]: https://github.com/davidmedeel/embroidery-render/compare/v1.4.1...v1.4.2
[1.4.1]: https://github.com/davidmedeel/embroidery-render/compare/v1.4.0...v1.4.1
[1.4.0]: https://github.com/davidmedeel/embroidery-render/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/davidmedeel/embroidery-render/compare/v1.2.1...v1.3.0
[1.2.1]: https://github.com/davidmedeel/embroidery-render/releases/tag/v1.2.1
[1.2.0]: https://github.com/davidmedeel/embroidery-render/releases/tag/v1.2.0
[1.1.0]: https://github.com/davidmedeel/embroidery-render/releases/tag/v1.1.0
