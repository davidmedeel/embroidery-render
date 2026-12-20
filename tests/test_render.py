from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import FORMATS, jumps_and_trims, tatami_fill, two_layers

from embroidery_renderer import EmbroideryError, RenderOptions, render_file, render_pattern
from embroidery_renderer import geometry as geo
from embroidery_renderer.cli import main as cli_main
from embroidery_renderer.colorspace import linear_to_srgb, srgb_to_linear
from embroidery_renderer.config import load_preset, make_options
from embroidery_renderer.parser import DEFAULT_PALETTE, extract_stitches, load_stitches

Files = dict[tuple[str, str], Path]
FAST = {"supersample": 1, "px_per_mm": 10.0, "padding": 2.0}


def _alpha(img) -> np.ndarray:  # type: ignore[no-untyped-def]
    return np.asarray(img)[..., 3]


# ------------------------------------------------------------------------- lectura
@pytest.mark.parametrize("ext", FORMATS)
@pytest.mark.parametrize("name", ["satin", "tatami", "layers", "jumps"])
def test_all_formats_are_read(pattern_files: Files, name: str, ext: str) -> None:
    st = load_stitches(pattern_files[(name, ext)])
    assert st.count > 20
    assert st.p0.shape == st.p1.shape == (st.count, 2)
    assert st.color.shape == (st.count, 3)
    assert np.all(np.diff(st.order) > 0)
    assert float(st.lengths.min()) > 0.0


@pytest.mark.parametrize("ext", [".dst", ".exp"])
def test_colorless_formats_use_default_palette_and_warn(
    pattern_files: Files, ext: str, capsys: pytest.CaptureFixture[str]
) -> None:
    st = load_stitches(pattern_files[("tatami", ext)])
    assert "paleta por defecto" in capsys.readouterr().err
    first = int(DEFAULT_PALETTE[0].lstrip("#"), 16)
    expected = np.array([first >> 16 & 255, first >> 8 & 255, first & 255]) / 255.0
    assert np.allclose(st.palette_srgb[0], expected, atol=1e-6)


@pytest.mark.parametrize("ext", [".dst", ".exp"])
def test_colors_override(
    pattern_files: Files, ext: str, capsys: pytest.CaptureFixture[str]
) -> None:
    st = load_stitches(pattern_files[("tatami", ext)], colors=("#ff0000",))
    assert "paleta por defecto" not in capsys.readouterr().err
    assert np.allclose(st.palette_srgb[0], [1.0, 0.0, 0.0])


@pytest.mark.parametrize("ext", [".pes", ".jef"])
def test_color_formats_keep_thread_colors(pattern_files: Files, ext: str) -> None:
    st = load_stitches(pattern_files[("layers", ext)])
    assert len(np.unique(st.thread_index)) == 2
    first, second = st.palette_srgb[0], st.palette_srgb[1]
    assert first[2] > first[0]  # azul
    assert second[0] > second[2]  # amarillo anaranjado


def test_segments_do_not_cross_jumps() -> None:
    st = extract_stitches(jumps_and_trims())
    # 3 barras de 11 puntos -> 10 segmentos cada una, ninguno horizontal.
    assert st.count == 30
    assert float(np.abs(st.p1[:, 0] - st.p0[:, 0]).max()) < 1e-3


# -------------------------------------------------------------------------- render
@pytest.mark.parametrize("ext", FORMATS)
def test_pixel_between_jump_ends_is_background(pattern_files: Files, ext: str) -> None:
    img = render_file(pattern_files[("jumps", ext)], colors="#118833", **FAST)
    a = _alpha(img)
    h, w = a.shape
    cols = a.max(axis=0) > 128
    # Tres barras separadas: entre ellas, columnas enteras de fondo.
    xs = np.nonzero(cols)[0]
    gaps = np.nonzero(np.diff(xs) > 20)[0]
    assert len(gaps) == 2
    for g in gaps:
        mid = (xs[g] + xs[g + 1]) // 2
        assert a[:, mid - 5 : mid + 6].max() == 0
    assert a[h // 2, w // 2] > 0 or cols[w // 2]  # la barra central existe


def test_overlap_is_higher_than_single_layer() -> None:
    opts = RenderOptions(**FAST)
    single = extract_stitches(tatami_fill(24.0, 12.0))
    double = extract_stitches(two_layers())
    gb1 = geo.rasterize(single, geo.compute_transform(single.bounds, opts), opts)
    gb2 = geo.rasterize(double, geo.compute_transform(double.bounds, opts), opts)
    s = gb2.px_per_mm
    # Centro de la capa superior: x 8..16 mm, y 3..9 mm (más el padding de 2 mm).
    box = (slice(int(6 * s), int(10 * s)), slice(int(11 * s), int(17 * s)))
    assert float(gb2.height[box].mean()) > float(gb1.height[box].mean()) * 1.15
    # Fuera de la superposición la altura no cambia.
    outside = (slice(int(6 * s), int(10 * s)), slice(int(3 * s), int(7 * s)))
    assert np.allclose(gb2.height[outside], gb1.height[outside], atol=1e-5)


def test_transparent_background_has_zero_alpha(pattern_files: Files) -> None:
    img = render_file(pattern_files[("satin", ".pes")], bg="transparent", **FAST)
    a = _alpha(img)
    assert a[0, 0] == 0 and a[-1, -1] == 0 and a[0, -1] == 0
    assert a.max() == 255
    rgba = np.asarray(img)
    assert np.all(rgba[a == 0] == 0)


@pytest.mark.parametrize("bg", ["#336699", "fabric"])
def test_opaque_backgrounds(pattern_files: Files, bg: str) -> None:
    img = render_file(pattern_files[("satin", ".pes")], bg=bg, **FAST)
    assert _alpha(img).min() == 255
    if bg.startswith("#"):
        assert tuple(np.asarray(img)[0, 0, :3]) == (0x33, 0x66, 0x99)


def test_output_size(pattern_files: Files) -> None:
    path = pattern_files[("tatami", ".pes")]
    x0, y0, x1, y1 = load_stitches(path).bounds
    w_mm, h_mm = x1 - x0, y1 - y0
    assert w_mm == pytest.approx(20.0, abs=0.2)
    img = render_file(path, width=300, padding=0.0, supersample=2)
    assert img.size == (300, round(h_mm * 300 / w_mm))
    img = render_file(path, px_per_mm=8.0, padding=5.0, supersample=1)
    assert img.size == (round((w_mm + 10) * 8), round((h_mm + 10) * 8))
    assert img.mode == "RGBA"


def test_render_is_deterministic(pattern_files: Files) -> None:
    path = pattern_files[("layers", ".pes")]
    a = render_file(path, seed=7, bg="fabric", **FAST)
    b = render_file(path, seed=7, bg="fabric", **FAST)
    c = render_file(path, seed=8, bg="fabric", **FAST)
    assert a.tobytes() == b.tobytes()
    assert a.tobytes() != c.tobytes()


def test_render_pattern_api() -> None:
    img = render_pattern(tatami_fill(), RenderOptions(width=200, supersample=1))
    assert img.size[0] == 200 and img.mode == "RGBA"


def test_numpy_and_numba_kernels_agree() -> None:
    _, name = geo.raster_backend()
    if name != "numba":
        pytest.skip("numba no está instalado")
    st = extract_stitches(two_layers())
    opts = RenderOptions(**FAST)
    tr = geo.compute_transform(st.bounds, opts)
    fast = geo.rasterize(st, tr, opts)
    slow = geo.rasterize(st, tr, opts, force_numpy=True)
    assert np.allclose(fast.height, slow.height, atol=2e-3)
    assert np.allclose(fast.alpha, slow.alpha, atol=2e-3)
    assert np.allclose(fast.color, slow.color, atol=5e-3)
    assert float((fast.stitch_id != slow.stitch_id).mean()) < 0.002


def test_debug_buffers(pattern_files: Files, tmp_path: Path) -> None:
    out = tmp_path / "dbg"
    render_file(pattern_files[("satin", ".pes")], debug_buffers=str(out), **FAST)
    names = {p.name for p in out.iterdir()}
    assert names == {
        "height.png", "normals.png", "tangent.png", "ao.png",
        "shadow.png", "diffuse.png", "specular.png",
    }  # fmt: skip


def test_kajiya_kay_depends_on_thread_angle() -> None:
    """Kajiya-Kay: el brillo es máximo cuando la tangente del hilo es perpendicular a H."""
    from embroidery_renderer import shading

    opts = RenderOptions(light_angle=0.0, light_elevation=35.0, gloss=30.0)
    _, half = shading.light_vectors(opts)
    normal = np.zeros((1, 2, 3), np.float32)
    normal[..., 2] = 1.0
    # Píxel 0: hilo a lo largo del eje de la luz. Píxel 1: hilo perpendicular a ella.
    tangent = np.array([[[1.0, 0.0], [0.0, 1.0]]], np.float32)
    primary, secondary = shading.kajiya_kay(normal, tangent, half, opts)
    assert primary[0, 1] > 5.0 * primary[0, 0]
    assert secondary[0, 1] > secondary[0, 0]
    assert float(primary.max()) <= 1.0 + 1e-6


def test_light_angle_changes_the_image(pattern_files: Files) -> None:
    path = pattern_files[("satin", ".pes")]
    a = np.asarray(render_file(path, light_angle=0.0, **FAST), np.int16)
    b = np.asarray(render_file(path, light_angle=90.0, **FAST), np.int16)
    assert float(np.abs(a - b)[..., :3].mean()) > 1.0


# ------------------------------------------------------------------ errores y CLI
def test_unsupported_format(tmp_path: Path) -> None:
    bad = tmp_path / "design.xyz"
    bad.write_bytes(b"123")
    with pytest.raises(EmbroideryError, match="Formato no soportado"):
        render_file(bad)


def test_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.pes"
    empty.write_bytes(b"")
    with pytest.raises(EmbroideryError, match="vacío"):
        render_file(empty)


def test_pattern_without_visible_stitches() -> None:
    import pyembroidery

    p = pyembroidery.EmbPattern()
    p.add_stitch_absolute(pyembroidery.JUMP, 100, 100)
    p.add_stitch_absolute(pyembroidery.STITCH, 200, 200)
    p.add_stitch_absolute(pyembroidery.JUMP, 300, 300)
    p.end()
    with pytest.raises(EmbroideryError, match="puntadas visibles"):
        render_pattern(p)


def test_invalid_options() -> None:
    with pytest.raises(EmbroideryError):
        make_options(supersample=9)
    with pytest.raises(EmbroideryError):
        make_options(bg="azul")
    with pytest.raises(EmbroideryError):
        make_options(no_existe=1)


def test_cli_and_preset(pattern_files: Files, tmp_path: Path) -> None:
    preset = tmp_path / "p.toml"
    preset.write_text("[render]\nthread_width = 0.33\nshininess = 0.2\n", encoding="utf-8")
    assert load_preset(preset)["thread_width"] == pytest.approx(0.33)
    opts = make_options(preset, shininess=0.9)
    assert opts.thread_width == pytest.approx(0.33) and opts.shininess == pytest.approx(0.9)

    out = tmp_path / "out.png"
    code = cli_main(
        [str(pattern_files[("tatami", ".jef")]), str(out), "--width", "240",
         "--supersample", "1", "--config", str(preset), "--bg", "fabric"]
    )  # fmt: skip
    assert code == 0 and out.stat().st_size > 1000
    assert cli_main([str(tmp_path / "nada.pes"), str(out)]) == 2


def test_srgb_roundtrip() -> None:
    x = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    assert np.allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-5)
    assert srgb_to_linear(np.float32(0.5)) == pytest.approx(0.2140, abs=1e-3)


# ------------------------------------------------------------------- satén denso
def test_turn_factor_distinguishes_satin_from_running_stitch() -> None:
    from conftest import satin_column

    satin = extract_stitches(satin_column())
    # En el zigzag cada extremo interior invierte casi por completo el sentido.
    assert float(satin.turn[1:-1].min()) > 0.9
    running = extract_stitches(jumps_and_trims())
    # En un pespunte recto el hilo continúa: giro 0 salvo en los extremos libres.
    assert float(running.turn[1:9].max()) < 1e-3
    assert running.turn[0, 0] == pytest.approx(1.0) and running.turn[9, 1] == pytest.approx(1.0)


def test_packing_recentres_visible_strip() -> None:
    from conftest import satin_column

    st = extract_stitches(satin_column())
    opts = RenderOptions(**FAST)
    tr = geo.compute_transform(st.bounds, opts)
    gb = geo.rasterize(st, tr, opts)
    before = gb.v.copy()
    geo.pack_threads(gb, st.lengths, 1.0)
    inside = gb.stitch_id >= 0
    # Sin empaquetar solo asoma un canto del cilindro (|v| medio alto); empaquetado, el lomo.
    assert float(np.abs(gb.v[inside]).mean()) < 0.9 * float(np.abs(before[inside]).mean())
    assert float(np.abs(gb.v).max()) <= 1.0
    untouched = gb.v.copy()
    geo.pack_threads(gb, st.lengths, 0.0)
    assert np.array_equal(gb.v, untouched)


def test_thread_cavity_darkens_grooves_and_keeps_mean() -> None:
    """El surco oscurece el borde de la franja visible y aclara el lomo; fondo intacto."""
    from conftest import satin_column

    from embroidery_renderer import shading

    st = extract_stitches(satin_column())
    opts = RenderOptions(**FAST, groove=0.6, twist_groove=0.0)
    tr = geo.compute_transform(st.bounds, opts)
    gb = geo.rasterize(st, tr, opts)
    geo.pack_threads(gb, st.lengths, opts.packing)
    assert gb.strip is not None and float(gb.strip.max()) <= 1.0
    cav = shading.thread_cavity(gb, opts)
    inside = gb.stitch_id >= 0
    crest = inside & (gb.strip < 0.3)
    edge = inside & (gb.strip > 0.9)
    assert float(cav[edge].mean()) < 0.8 * float(cav[crest].mean())
    assert float(cav[crest].mean()) > 1.0
    assert np.all(cav[~inside] == 1.0)
    flat = shading.thread_cavity(gb, opts.replace(groove=0.0, twist_groove=0.0))
    assert np.all(flat == 1.0)
    # Las estrías de torsión siguen la fase de la torsión: varían a lo largo del hilo.
    twist = shading.thread_cavity(gb, opts.replace(groove=0.0, twist_groove=0.5))
    assert float(twist[inside].std()) > 0.05
    assert abs(float(twist[inside].mean()) - 1.0) < 0.1


def test_twist_grooves_are_softer_on_satin() -> None:
    from conftest import satin_column

    from embroidery_renderer import shading

    st = extract_stitches(satin_column())
    opts = RenderOptions(**FAST, groove=0.0, twist_groove=0.6)
    tr = geo.compute_transform(st.bounds, opts)
    gb = geo.rasterize(st, tr, opts)
    inside = gb.stitch_id >= 0
    straight = shading.thread_cavity(gb, opts, np.zeros_like(st.turn))
    satin = shading.thread_cavity(gb, opts, np.ones_like(st.turn))
    assert float(satin[inside].std()) < 0.85 * float(straight[inside].std())


def test_highlight_shoulder_keeps_gradient_below_white() -> None:
    from embroidery_renderer import shading

    x = np.linspace(0.0, 3.0, 61, dtype=np.float32)
    y = shading.highlight_shoulder(x.copy(), 0.7)
    assert np.array_equal(y[x <= 0.7], x[x <= 0.7])
    assert float(y.max()) < 1.0
    assert np.all(np.diff(y) > 0.0)  # sigue habiendo degradado: no recorta
    same = shading.highlight_shoulder(x.copy(), 1.0)
    assert np.array_equal(same, x)


def test_needle_points_only_on_straight_joints() -> None:
    from conftest import satin_column

    from embroidery_renderer import shading

    st = extract_stitches(satin_column())
    opts = RenderOptions(**FAST, groove=0.0, twist_groove=0.0, needle_dip=0.5)
    tr = geo.compute_transform(st.bounds, opts)
    gb = geo.rasterize(st, tr, opts)
    inside = gb.stitch_id >= 0
    straight = shading.thread_cavity(gb, opts, np.zeros_like(st.turn), st.lengths)
    reversal = shading.thread_cavity(gb, opts, np.ones_like(st.turn), st.lengths)
    assert float(straight[inside].min()) < 0.6
    assert np.all(reversal[inside] == 1.0)


def _island(pattern, x0: float, y0: float) -> None:  # type: ignore[no-untyped-def]
    """Relleno de 4 × 4 mm en décimas de mm (filas de ida y vuelta cada 0.4 mm)."""
    import pyembroidery

    for row in range(11):
        y = (y0 + 0.4 * row) * 10
        xs = (x0, x0 + 4.0) if row % 2 == 0 else (x0 + 4.0, x0)
        for x in xs:
            pattern.add_stitch_absolute(pyembroidery.STITCH, x * 10, y)


def _two_islands_with_travel():  # type: ignore[no-untyped-def]
    import pyembroidery

    p = pyembroidery.EmbPattern()
    p.add_thread("#ff0000")
    _island(p, 0.0, 0.0)
    # Remate de cierre: ida y vuelta de 0.4 mm.
    p.add_stitch_relative(pyembroidery.STITCH, 4, 0)
    p.add_stitch_relative(pyembroidery.STITCH, -4, 0)
    p.add_stitch_relative(pyembroidery.STITCH, 4, 0)
    # Traslado sobre tela vacía hasta la segunda isla (6 mm a la derecha), sin TRIM.
    p.add_stitch_absolute(pyembroidery.STITCH, 70, 40)
    p.add_stitch_absolute(pyembroidery.STITCH, 100, 40)
    _island(p, 10.0, 0.0)
    p.add_command(pyembroidery.END)
    return p


def test_auto_trim_hides_travel_thread_over_bare_fabric() -> None:
    pattern = _two_islands_with_travel()
    # En modo de visualización se dibuja el hilo que cruza el hueco. (Con `auto_trim_mm=0`
    # también se oculta: sus dos puntadas son además un conector entre islas, ver `_bridges`.)
    kept = extract_stitches(pattern, show_travel=True)
    trimmed = extract_stitches(pattern)
    gap = (kept.p0[:, 0] > 4.6) & (kept.p1[:, 0] > 4.6) & (kept.p0[:, 0] < 9.4)
    gap |= (kept.p0[:, 0] < 9.4) & (kept.p1[:, 0] < 9.4) & (kept.p1[:, 0] > 4.6)
    assert gap.any()
    mid = 0.5 * (trimmed.p0[:, 0] + trimmed.p1[:, 0])
    assert not ((mid > 5.0) & (mid < 9.0)).any()
    # Las islas siguen completas.
    assert trimmed.count >= kept.count - 3


def test_auto_trim_keeps_fill_stitches() -> None:
    for name in ("tatami", "satin", "layers"):
        from conftest import satin_column

        src = {"tatami": tatami_fill(24.0, 12.0), "satin": satin_column(), "layers": two_layers()}
        st0 = extract_stitches(src[name], auto_trim_mm=0.0)
        st1 = extract_stitches(src[name])
        assert st0.count == st1.count, name


def test_fill_bead_brightens_middle_of_straight_stitches() -> None:
    from embroidery_renderer import shading

    st = extract_stitches(tatami_fill(24.0, 12.0))
    opts = RenderOptions(**FAST, groove=0.0, twist_groove=0.0, needle_dip=0.0, fill_bead=0.3)
    tr = geo.compute_transform(st.bounds, opts)
    gb = geo.rasterize(st, tr, opts)
    cav = shading.thread_cavity(gb, opts, np.zeros_like(st.turn), st.lengths)
    inside = gb.stitch_id >= 0
    length = st.lengths[np.maximum(gb.stitch_id, 0)]
    rel = gb.u_mm / np.maximum(length, 1e-3)
    middle = inside & (np.abs(rel - 0.5) < 0.1)
    ends = inside & ((rel < 0.1) | (rel > 0.9))
    assert float(cav[middle].mean()) > float(cav[ends].mean()) + 0.2


def test_pec_palette_and_palette_modes(tmp_path: Path) -> None:
    import types

    import pyembroidery

    from embroidery_renderer.parser import pec_palette, resolve_colors

    pattern = tatami_fill(10.0, 6.0)
    path = tmp_path / "fill.pes"
    pyembroidery.write(pattern, str(path))
    pec = pec_palette(path)
    assert pec is not None and len(pec) >= 1 and all(c.startswith("#") for c in pec)
    assert pec_palette(tmp_path / "fill.dst") is None

    named = types.SimpleNamespace(threadlist=[types.SimpleNamespace(description="Red")])
    assert resolve_colors(path, named, None, "file") is None  # RGB del archivo
    assert resolve_colors(path, named, None, "pec") == pec
    assert resolve_colors(path, named, ("#123456",), "pec") == ("#123456",)
    with pytest.raises(EmbroideryError):
        resolve_colors(path, named, None, "otra")


def test_browser_runs_single_threaded(monkeypatch: pytest.MonkeyPatch) -> None:
    """En Pyodide no hay hilos: el reparto debe ser secuencial."""
    from embroidery_renderer import parallel

    monkeypatch.setattr(parallel.sys, "platform", "emscripten")
    monkeypatch.setenv("EMBROIDERY_RENDER_THREADS", "8")
    assert parallel.worker_count() == 1
    seen: list[slice] = []
    parallel.for_each_strip(seen.append, 1000)
    assert seen == [slice(0, 1000)]


def _long_satin_pattern():  # type: ignore[no-untyped-def]
    """Satén cuyas puntadas de 14 mm vienen como «corte + salto + puntada cero» (sin dividir)."""
    import pyembroidery

    p = pyembroidery.EmbPattern()
    p.add_thread("#ff0000")
    p.add_stitch_absolute(pyembroidery.STITCH, 0, 0)
    for i in range(1, 12):
        x = i * 4  # 0.4 mm entre puntadas
        y = 140 if i % 2 else 0
        if i > 3:  # a partir de aquí, las largas se guardan como saltos
            p.add_command(pyembroidery.TRIM)
            p.add_stitch_absolute(pyembroidery.JUMP, x, y)
            p.add_stitch_absolute(pyembroidery.STITCH, x, y)
        else:
            p.add_stitch_absolute(pyembroidery.STITCH, x, y)
    p.add_command(pyembroidery.END)
    return p


def test_long_stitches_saved_as_jumps_are_drawn() -> None:
    st = extract_stitches(_long_satin_pattern())
    long = st.lengths > 13.0
    assert int(long.sum()) >= 10  # las 11 puntadas de 14 mm se dibujan
    assert float(st.turn[long].mean()) > 0.9  # y forman un satén


def _travel_tail_pattern():  # type: ignore[no-untyped-def]
    """Dos objetos unidos por un traslado: saltos de 7 mm y el último tramo como puntada."""
    import pyembroidery

    p = pyembroidery.EmbPattern()
    p.add_thread("#000000")
    for i in range(12):
        p.add_stitch_absolute(pyembroidery.STITCH, 0 if i % 2 == 0 else 30, i * 4)
    p.add_command(pyembroidery.TRIM)
    p.add_stitch_absolute(pyembroidery.JUMP, 100, 44)
    p.add_stitch_absolute(pyembroidery.STITCH, 100, 44)
    p.add_stitch_absolute(pyembroidery.STITCH, 170, 44)  # cola del traslado, alineada con el salto
    for i in range(12):
        p.add_stitch_absolute(pyembroidery.STITCH, 170 if i % 2 == 0 else 200, 44 + i * 4)
    p.add_command(pyembroidery.END)
    return p


def test_jump_tails_hidden_when_rendering_and_shown_when_viewing() -> None:
    from embroidery_renderer.parser import jump_segments

    pattern = _travel_tail_pattern()
    view = extract_stitches(pattern, show_travel=True)
    render = extract_stitches(pattern)
    tail = (np.abs(view.p0[:, 1] - 4.4) < 0.01) & (np.abs(view.p1[:, 1] - 4.4) < 0.01)
    tail &= np.abs(view.lengths - 7.0) < 0.05
    assert tail.sum() == 1
    assert render.count == view.count - 1
    assert not any(
        abs(float(r) - 7.0) < 0.05 for r in render.lengths[np.abs(render.p0[:, 1] - 4.4) < 0.01]
    )
    jumps = jump_segments(pattern)
    assert jumps.shape == (1, 4)


def _connector_pattern():  # type: ignore[no-untyped-def]
    """Relleno de otro color y encima dos detalles negros unidos por una puntada larga sin corte."""
    import pyembroidery

    p = pyembroidery.EmbPattern()
    p.add_thread("#e0c090")
    for i in range(60):  # piel: relleno de 0,4 mm de separación
        p.add_stitch_absolute(pyembroidery.STITCH, 0 if i % 2 == 0 else 160, i * 4)
    p.add_command(pyembroidery.COLOR_CHANGE)
    p.add_thread("#000000")
    for x in range(20, 80, 10):  # detalle 1: pespunte
        p.add_stitch_absolute(pyembroidery.STITCH, x, 60)
    p.add_stitch_absolute(pyembroidery.STITCH, 60, 60)  # remate: vuelve atrás
    p.add_stitch_absolute(pyembroidery.STITCH, 70, 60)
    p.add_stitch_absolute(pyembroidery.STITCH, 70, 120)  # conexión de 6 mm sobre la piel
    p.add_stitch_absolute(pyembroidery.STITCH, 80, 120)  # remate de entrada
    p.add_stitch_absolute(pyembroidery.STITCH, 70, 120)
    for x in range(80, 140, 10):  # detalle 2: pespunte
        p.add_stitch_absolute(pyembroidery.STITCH, x, 120)
    p.add_command(pyembroidery.END)
    return p


def test_connectors_hidden_when_rendering_and_shown_when_viewing() -> None:
    pattern = _connector_pattern()
    view = extract_stitches(pattern, show_travel=True)
    render = extract_stitches(pattern)
    connector = np.abs(view.lengths - 6.0) < 0.01
    assert connector.sum() == 1
    assert render.count == view.count - 1
    assert not bool((np.abs(render.lengths - 6.0) < 0.01).any())
    # Las puntadas del relleno, también largas y entre giros bruscos, se conservan.
    assert int((render.lengths > 15.0).sum()) == int((view.lengths > 15.0).sum())


def test_long_connector_with_lead_stitch_and_later_fill_is_hidden() -> None:
    """Conexión larga entre dos pespuntes con una puntada de entrada entre el remate y la
    conexión, y que después cruza un relleno de otro color."""
    import pyembroidery

    p = pyembroidery.EmbPattern()
    p.add_thread("#2090e0")
    path = [0, 10, 20, 30, 20, 30, 40]  # pespunte, remate y puntada de salida
    path += [140, 150, 160, 150, 160, 170, 180, 190]  # conexión de 10 mm, entrada y remate
    for y in path:
        p.add_stitch_absolute(pyembroidery.STITCH, 0, y)
    p.add_command(pyembroidery.COLOR_CHANGE)
    p.add_thread("#e03030")
    for i, y in enumerate(range(50, 132, 4)):  # relleno que tapa la conexión
        p.add_stitch_absolute(pyembroidery.STITCH, -50 if i % 2 == 0 else 50, y)
    p.add_command(pyembroidery.END)
    view = extract_stitches(p, show_travel=True)
    render = extract_stitches(p)
    assert int((np.abs(view.lengths - 10.0) < 0.001).sum()) == 1
    assert int((np.abs(render.lengths - 10.0) < 0.001).sum()) == 0
    # El relleno sigue entero.
    assert int((render.lengths > 9.9).sum()) == int((view.lengths > 9.9).sum()) - 1


def test_short_bridge_between_satin_columns_is_hidden() -> None:
    """Puntada corta que salta de una columna de satén a la siguiente, del mismo color."""
    import pyembroidery

    p = pyembroidery.EmbPattern()
    p.add_thread("#d03030")
    for i in range(11):  # columna A: satén de 3 mm, 0,3 mm entre puntadas
        p.add_stitch_absolute(pyembroidery.STITCH, i * 3, 0 if i % 2 == 0 else 30)
    p.add_stitch_absolute(pyembroidery.STITCH, 30, 27)  # remate
    p.add_stitch_absolute(pyembroidery.STITCH, 30, 30)
    p.add_stitch_absolute(pyembroidery.STITCH, 45, 30)  # puente de 1,5 mm sobre la tela
    p.add_stitch_absolute(pyembroidery.STITCH, 47, 28)  # remate en triángulo
    p.add_stitch_absolute(pyembroidery.STITCH, 46, 26)
    p.add_stitch_absolute(pyembroidery.STITCH, 45, 30)
    for i in range(11):  # columna B
        p.add_stitch_absolute(pyembroidery.STITCH, 45 + i * 3, 0 if i % 2 == 0 else 30)
    p.add_command(pyembroidery.END)
    view = extract_stitches(p, show_travel=True)
    render = extract_stitches(p)
    bridge = (np.abs(view.lengths - 1.5) < 0.01) & (np.abs(view.p0[:, 1] - 3.0) < 0.01)
    assert int(bridge.sum()) == 1
    # Se oculta el puente y, como mucho, el remate en triángulo que tapa la columna B.
    kept = {(round(float(a[0]), 2), round(float(a[1]), 2)) for a in render.p0}
    gone = [a for a in view.p0 if (round(float(a[0]), 2), round(float(a[1]), 2)) not in kept]
    assert 1 <= len(gone) <= 3
    assert all(float(a[0]) >= 3.0 - 1e-6 for a in gone)
    assert not bool(
        ((np.abs(render.lengths - 1.5) < 0.01) & (np.abs(render.p0[:, 1] - 3.0) < 0.01)).any()
    )


def test_bridge_leaving_a_satin_in_line_with_its_rows_is_hidden() -> None:
    """La última pasada de un satén de filas horizontales sigue recta hasta la letra siguiente.

    Es paralela a las filas y de longitud parecida, pero no vuelve atrás como ellas: es un
    conector. Entra por la esquina del satén siguiente, a una separación de fila de su segunda
    pasada.
    """
    import pyembroidery

    p = pyembroidery.EmbPattern()
    p.add_thread("#ffffff")
    for i in range(32):  # letra A: satén de 4 mm de ancho, 0,3 mm entre pasadas
        p.add_stitch_absolute(pyembroidery.STITCH, 0 if i % 2 == 0 else 40, i * 1.5)
    p.add_stitch_absolute(pyembroidery.STITCH, 70, 46.5)  # conector de 3 mm, en línea
    for i in range(1, 31):  # letra B, desde su esquina
        p.add_stitch_absolute(pyembroidery.STITCH, 110 if i % 2 == 1 else 70, 46.5 - i * 1.5)
    p.add_command(pyembroidery.END)
    view = extract_stitches(p, show_travel=True)
    render = extract_stitches(p)
    bridge = (np.abs(view.lengths - 3.0) < 0.01) & (np.abs(view.p0[:, 0] - 4.0) < 0.01)
    assert int(bridge.sum()) == 1
    assert render.count == view.count - 1
    # Las filas de los dos satenes, también horizontales, se conservan.
    assert int((np.abs(render.lengths - 4.0) < 0.05).sum()) == int(
        (np.abs(view.lengths - 4.0) < 0.05).sum()
    )


def _satin_then_travel(cover: bool) -> Any:
    """Satén, dos puntadas sobre tela vacía y un traslado recto que (si `cover`) tapa después un
    satén que lo cruza."""
    import pyembroidery

    p = pyembroidery.EmbPattern()
    p.add_thread("#ff0000")
    for i in range(22):  # satén A: 3 mm de ancho, 0,3 mm entre pasadas; acaba en (30, 63)
        p.add_stitch_absolute(pyembroidery.STITCH, 0 if i % 2 == 0 else 30, i * 3)
    p.add_stitch_absolute(pyembroidery.STITCH, 42, 71)  # conector en dos puntadas
    p.add_stitch_absolute(pyembroidery.STITCH, 55, 78)
    for x in range(80, 205, 25):  # traslado de 2,5 mm por puntada
        p.add_stitch_absolute(pyembroidery.STITCH, x, 78)
    if cover:
        for i, x in enumerate(range(50, 200, 3)):  # satén B, filas verticales sobre el traslado
            p.add_stitch_absolute(pyembroidery.STITCH, x, 63 if i % 2 == 0 else 93)
    p.add_command(pyembroidery.END)
    return p


def test_bridge_in_several_stitches_into_a_covered_travel_is_hidden() -> None:
    """El conector cruza el hueco en dos puntadas y entra en un traslado que un satén posterior
    tapa (la punta de un ojo que se une al aro de un parche). Sin ese satén se conserva."""
    view = extract_stitches(_satin_then_travel(True), show_travel=True)
    render = extract_stitches(_satin_then_travel(True))
    chain = (view.p0[:, 0] > 2.9) & (view.p0[:, 0] < 4.3) & (view.p0[:, 1] > 6.2)
    assert int(chain.sum()) == 2
    kept = {(round(float(a[0]), 2), round(float(a[1]), 2)) for a in render.p0}
    assert all((round(float(a[0]), 2), round(float(a[1]), 2)) not in kept for a in view.p0[chain])
    bare = extract_stitches(_satin_then_travel(False))
    assert bare.count == extract_stitches(_satin_then_travel(False), show_travel=True).count


def _letters_with_travel(cover: bool) -> Any:
    """Satén A, un traslado de pespunte que cruza un hueco de 0,5 mm y sigue 3 mm por debajo de
    donde (si `cover`) se borda luego el satén B, como entre dos letras."""
    import pyembroidery

    p = pyembroidery.EmbPattern()
    p.add_thread("#e08020")
    for i in range(21):  # satén A: filas horizontales de 3 mm, x 0..30, acaba en (0, 60)
        p.add_stitch_absolute(pyembroidery.STITCH, 30 if i % 2 == 0 else 0, i * 3)
    p.add_stitch_absolute(pyembroidery.STITCH, 0, 60)
    for x in (-5, -15, -25, -35):  # traslado: 0,5 mm sobre la tela y 3 mm por debajo de B
        p.add_stitch_absolute(pyembroidery.STITCH, x, 60)
    p.add_stitch_absolute(pyembroidery.STITCH, -35, 20)
    if cover:
        for i in range(25):  # satén B: filas horizontales de 3 mm, x -35..-5, sobre el traslado
            p.add_stitch_absolute(pyembroidery.STITCH, -5 if i % 2 == 0 else -35, 20 + i * 3)
    p.add_command(pyembroidery.END)
    return p


def test_travel_buried_under_the_next_letter_is_hidden() -> None:
    """El traslado entre dos letras del mismo color va por debajo de la letra siguiente: se
    oculta entero, también el trocito que cruza el hueco. Sin la letra encima se conserva."""
    view = extract_stitches(_letters_with_travel(True), show_travel=True)
    render = extract_stitches(_letters_with_travel(True))
    travel = (np.abs(view.p0[:, 1] - 6.0) < 1e-3) & (np.abs(view.p1[:, 1] - 6.0) < 1e-3)
    travel &= view.p1[:, 0] < -0.1
    assert int(travel.sum()) == 4
    kept = {
        (round(float(a[0]), 2), round(float(a[1]), 2), round(float(b[0]), 2))
        for a, b in zip(render.p0, render.p1, strict=True)
    }
    for a, b in zip(view.p0[travel], view.p1[travel], strict=True):
        key = (round(float(a[0]), 2), round(float(a[1]), 2), round(float(b[0]), 2))
        assert key not in kept
    bare = _letters_with_travel(False)
    assert extract_stitches(bare).count == extract_stitches(bare, show_travel=True).count


def test_wide_satin_row_cylinder_is_limited() -> None:
    """La fila de satén que asoma entera no se sombrea como un cilindro completo."""
    gb = geo.GBuffer(
        color=np.zeros((1, 3, 3), np.float32),
        height=np.zeros((1, 3), np.float32),
        tangent=np.tile(np.asarray([1.0, 0.0], np.float32), (1, 3, 1)),
        u_mm=np.full((1, 3), 1.0, np.float32),
        v=np.asarray([[-0.9, 0.0, 0.9]], np.float32),
        alpha=np.ones((1, 3), np.float32),
        stitch_id=np.zeros((1, 3), np.int32),
        px_per_mm=10.0,
    )
    lengths = np.asarray([2.0], np.float32)
    plain = geo.GBuffer(**{**gb.__dict__, "v": gb.v.copy()})
    geo.pack_threads(plain, lengths, 1.0, np.asarray([[0.0, 0.0]], np.float32))
    geo.pack_threads(gb, lengths, 1.0, np.asarray([[1.0, 1.0]], np.float32))
    assert float(np.abs(gb.v).max()) <= 0.5
    assert float(np.abs(plain.v).max()) > 0.8


def test_pinholes_inside_embroidery_are_closed() -> None:
    """Los agujeros diminutos entre puntadas se cierran con el hilo en sombra; los huecos
    anchos (entre letras) siguen transparentes."""
    from embroidery_renderer.renderer import PINHOLE_SHADE, close_pinholes

    ppm = 40.0  # 0,25 mm = 10 px
    alpha = np.ones((60, 120), np.float32)
    alpha[20:40, 30:33] = 0.0  # hueco de 0,075 mm
    alpha[20:40, 70:90] = 0.0  # hueco de 0,5 mm
    rgb = np.full((60, 120, 3), 0.5, np.float32)
    close_pinholes(rgb, alpha, ppm)
    assert float(alpha[20:40, 30:33].min()) == 1.0
    assert np.allclose(rgb[30, 31], 0.5 * PINHOLE_SHADE)
    assert float(alpha[25:35, 75:85].max()) == 0.0


def _bridge_into_rows() -> Any:
    """Final de la T y comienzo de la H de «THIRD» (Evangelion Warning): el palo de la T, la
    barra en filas verticales de 0,8 mm, un puente de 1,3 mm y el palo de la H en filas
    horizontales; la primera queda a 0,7-0,8 mm de los extremos del puente."""
    import pyembroidery

    pts = [(22, 34), (11, 30), (22, 30), (11, 25), (22, 25), (11, 21), (22, 21), (11, 16)]
    pts += [(22, 16), (11, 12), (22, 12), (11, 8), (22, 8), (9, 6), (4, 2), (4, 10), (8, 2)]
    pts += [(8, 10), (12, 2), (12, 10), (16, 2), (16, 10), (21, 2), (21, 10), (25, 2), (25, 10)]
    pts += [(29, 2), (29, 10), (42, 8), (37, 4), (48, 4), (37, 8), (48, 8), (37, 13), (48, 13)]
    pts += [(37, 17), (48, 17), (37, 21), (48, 21), (37, 25), (48, 25), (37, 29), (48, 29)]
    p = pyembroidery.EmbPattern()
    p.add_thread("#d03030")
    for x, y in pts:
        p.add_stitch_absolute(pyembroidery.STITCH, x, y)
    p.add_command(pyembroidery.END)
    return p


def test_bridge_into_the_rows_of_the_next_satin_is_hidden() -> None:
    """El puente se parece a las filas del satén siguiente pero no a las del anterior: no es
    una fila, se oculta (la T y la H de «THIRD»)."""
    view = extract_stitches(_bridge_into_rows(), show_travel=True)
    render = extract_stitches(_bridge_into_rows())
    bridge = (np.abs(view.p0[:, 0] - 2.9) < 1e-3) & (np.abs(view.p1[:, 0] - 4.2) < 1e-3)
    assert int(bridge.sum()) == 1
    assert not bool(
        ((np.abs(render.p0[:, 0] - 2.9) < 1e-3) & (np.abs(render.p1[:, 0] - 4.2) < 1e-3)).any()
    )


def test_cli_boolean_flag(tmp_path: Path, pattern_files: Files) -> None:
    out = tmp_path / "view.png"
    assert (
        cli_main(
            [str(pattern_files[("satin", ".pes")]), str(out), "--show-travel", "--width", "200"]
        )
        == 0
    )
    assert out.exists()


def test_window_render_matches_full_image() -> None:
    """Renderizar una ventana del diseño da los mismos píxeles que la imagen completa.

    La animación se apoya en esto: la torsión y el grano dependen de la posición en el
    diseño, no de la esquina de la imagen.
    """
    from embroidery_renderer.renderer import render_with_gbuffer

    stitches = extract_stitches(tatami_fill())
    opts = RenderOptions(width=240, bg="#d6d6d6")
    full = np.asarray(render_with_gbuffer(stitches, opts)[0].convert("RGB")).astype(int)
    tf = geo.compute_transform(stitches.bounds, opts)
    ppm = tf.scale / opts.supersample
    ox, oy = tf.offset_x / opts.supersample, tf.offset_y / opts.supersample
    x0, y0, x1, y1 = 40, 30, 160, 130
    frame = ((x0 - ox) / ppm, (y0 - oy) / ppm, (x1 - ox) / ppm, (y1 - oy) / ppm)
    crop_opts = opts.replace(width=None, px_per_mm=ppm)
    crop = np.asarray(render_with_gbuffer(stitches, crop_opts, frame=frame)[0].convert("RGB"))
    g = 8
    diff = np.abs(crop.astype(int)[g:-g, g:-g] - full[y0 + g : y1 - g, x0 + g : x1 - g])
    assert float(diff.mean()) < 0.5


def test_animation_reaches_the_still_image_and_grows_monotonically() -> None:
    from embroidery_renderer.animation import build_animation, keyframe_ends
    from embroidery_renderer.renderer import render_stitches

    stitches = extract_stitches(two_layers())
    opts = RenderOptions(width=200)
    anim = build_animation(stitches, opts, keyframes=6)
    assert bool(np.all(np.diff(anim.reveal) >= 0))
    assert anim.keyframe_ends[-1] == stitches.count
    # Sin puntadas solo hay fondo gris; con todas, la imagen fija sobre ese fondo.
    assert bool(np.all(anim.frame_at(0) == np.array(anim.background, np.uint8)))
    still, _ = render_stitches(stitches, opts.replace(bg="#D6D6D6"))
    assert np.array_equal(anim.frame_at(anim.count), np.asarray(still.convert("RGB")))
    # Cada cambio de color es el final de una fase.
    colour_ends = np.flatnonzero(np.diff(stitches.thread_index)) + 1
    ends = keyframe_ends(stitches.thread_index, 6)
    assert set(colour_ends.tolist()) <= set(ends.tolist()) | {0}
    # El bordado cubre cada vez más fondo.
    covered = [
        int((anim.frame_at(n) != anim.frame_at(0)).any(axis=2).sum())
        for n in np.linspace(0, anim.count, 5).astype(int)
    ]
    assert covered == sorted(covered) and covered[0] == 0 and covered[-1] > 0


def test_animation_frames_follow_speed() -> None:
    from embroidery_renderer.animation import build_animation

    anim = build_animation(extract_stitches(two_layers()), RenderOptions(width=120), keyframes=3)
    speed = 60.0 * anim.count  # todo el diseño en 1 s
    frames = sum(1 for _ in anim.frames(speed=speed, fps=10, hold_s=0.5))
    assert frames == anim.frame_count(speed, 10) + 5
    with pytest.raises(EmbroideryError):
        next(anim.frames(speed=59))


def test_cli_writes_video(pattern_files: Files, tmp_path: Path) -> None:
    pytest.importorskip("imageio_ffmpeg")
    out = tmp_path / "sewing.mp4"
    args = [str(pattern_files[("satin", ".pes")]), str(out), "--width", "160", "--keyframes", "4"]
    assert cli_main(args) == 0
    assert out.stat().st_size > 1000
    assert cli_main([*args[:2], "--speed", "30"]) == 2


def test_satin_stitches_read_as_separate_threads() -> None:
    from conftest import satin_column

    from embroidery_renderer import shading

    st = extract_stitches(satin_column())
    opts = RenderOptions(**FAST, groove=0.3, twist_groove=0.0)
    tr = geo.compute_transform(st.bounds, opts)
    gb = geo.rasterize(st, tr, opts)
    inside = gb.stitch_id >= 0
    straight = shading.thread_cavity(gb, opts, np.zeros_like(st.turn))
    satin = shading.thread_cavity(gb, opts, np.ones_like(st.turn))
    # El surco del satén marca cada puntada más que el del relleno.
    assert float(satin[inside].std()) > 1.5 * float(straight[inside].std())
    # El desfase de torsión depende sólo del satén: en el relleno es cero.
    order = np.arange(st.count, dtype=np.int32)
    assert not shading.satin_phase_offset(gb, order, np.zeros_like(st.turn), opts).any()
    assert shading.satin_phase_offset(gb, order, np.ones_like(st.turn), opts)[inside].std() > 0.5


def test_satin_texture_is_softer_on_light_threads() -> None:
    from conftest import satin_column

    from embroidery_renderer import shading

    st = extract_stitches(satin_column())
    opts = RenderOptions(**FAST)
    tr = geo.compute_transform(st.bounds, opts)
    gb = geo.rasterize(st, tr, opts)
    inside = gb.stitch_id >= 0
    satin = np.ones_like(st.turn)
    gb.color[...] = (0.9, 0.9, 0.9)
    white = shading.thread_cavity(gb, opts, satin, st.lengths)
    gb.color[...] = (0.5, 0.02, 0.02)
    red = shading.thread_cavity(gb, opts, satin, st.lengths)
    # Las hendiduras del satén se ven mucho más en un hilo blanco: allí se suavizan.
    assert float(white[inside].std()) < 0.7 * float(red[inside].std())


def test_short_satin_groove_is_softened() -> None:
    from embroidery_renderer.shading import SHORT_SATIN_DAMP, short_satin_damp

    damp = short_satin_damp(np.asarray([1.0, 2.25, 4.0], np.float32))
    assert damp.shape == (4,)
    assert damp[0] == pytest.approx(1.0 - SHORT_SATIN_DAMP)
    assert damp[0] < damp[1] < damp[2] == pytest.approx(1.0)
    assert damp[3] == 1.0


@pytest.mark.parametrize("ext", [".hus", ".sew"])
def test_reads_hus_and_sew(ext: str) -> None:
    """Los archivos de `tests/data` son `examples/demo.pes` convertido con el fork de pyembroidery
    (la versión oficial lee HUS y SEW, pero no los escribe)."""
    root = Path(__file__).resolve().parent
    original = load_stitches(root.parent / "examples" / "demo.pes")
    converted = load_stitches(root / "data" / f"demo{ext}")
    assert converted.count == original.count
    a = original.p1 - original.p1.min(axis=0)
    b = converted.p1 - converted.p1.min(axis=0)
    assert np.allclose(a, b, atol=0.051)
    assert len(converted.palette_srgb) == len(original.palette_srgb)
    image = render_file(root / "data" / f"demo{ext}", width=200, supersample=1)
    assert image.width == 200
