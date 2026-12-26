from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import FORMATS, jumps_and_trims, tatami_fill, two_layers

from embroidery_renderer import EmbroideryError, RenderOptions, render_file, render_pattern
from embroidery_renderer import geometry as geo
from embroidery_renderer.cli import main as cli_main
from embroidery_renderer.config import load_preset, make_options
from embroidery_renderer.parser import DEFAULT_PALETTE, extract_stitches, load_stitches
from embroidery_renderer.renderer import render_stitches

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


# ------------------------------------------------------------------- satén denso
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
    d = (st.p1 - st.p0)[long]
    assert bool((np.diff(np.sign(d[:, 1])) != 0).all())  # y forman un satén: van y vienen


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

    La animación se apoya en esto: la torsión de cada hilo depende de su posición en el
    diseño, no de la esquina de la imagen.
    """
    stitches = extract_stitches(tatami_fill())
    opts = RenderOptions(width=240, bg="#d6d6d6")
    full = np.asarray(render_stitches(stitches, opts)[0].convert("RGB")).astype(int)
    tf = geo.compute_transform(stitches.bounds, opts)
    ppm = tf.scale / opts.supersample
    ox, oy = tf.offset_x / opts.supersample, tf.offset_y / opts.supersample
    x0, y0, x1, y1 = 40, 30, 160, 130
    frame = ((x0 - ox) / ppm, (y0 - oy) / ppm, (x1 - ox) / ppm, (y1 - oy) / ppm)
    crop_opts = opts.replace(width=None, px_per_mm=ppm)
    crop = np.asarray(render_stitches(stitches, crop_opts, frame=frame)[0].convert("RGB"))
    g = 8
    diff = np.abs(crop.astype(int)[g:-g, g:-g] - full[y0 + g : y1 - g, x0 + g : x1 - g])
    assert float(diff.mean()) < 0.5


def test_animation_reaches_the_still_image_and_grows_monotonically() -> None:
    from embroidery_renderer.animation import build_animation, keyframe_ends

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


# ------------------------------------------------------------------- el hilo
def _threads(*lines: tuple[float, float, float, float], color: int = 0x808080) -> Any:
    """Puntadas sueltas `(x0, y0, x1, y1)` en mm, sin hilo entre ellas."""
    import pyembroidery as pe

    p = pe.EmbPattern()
    thread = pe.EmbThread()
    thread.color = color
    p.add_thread(thread)
    for x0, y0, x1, y1 in lines:
        p.add_command(pe.TRIM)
        p.add_stitch_absolute(pe.JUMP, x0 * 10, y0 * 10)
        p.add_stitch_absolute(pe.STITCH, x0 * 10, y0 * 10)
        p.add_stitch_absolute(pe.STITCH, x1 * 10, y1 * 10)
    p.end()
    return extract_stitches(p, show_travel=True)


def _rgba(stitches: Any, **options: Any) -> np.ndarray:
    return np.asarray(render_stitches(stitches, RenderOptions(**options))[0]).astype(int)


def test_numpy_and_numba_give_the_same_image() -> None:
    if geo.raster_backend() != "numba":
        pytest.skip("numba no está instalado")
    st = extract_stitches(two_layers())
    opts = RenderOptions(**FAST)
    tr = geo.compute_transform(st.bounds, opts)
    images = []
    for force in (False, True):
        canvas = geo.RasterCanvas(st, tr, opts, force_numpy=force)
        canvas.draw()
        images.append((canvas.ids.copy(), canvas.shade()))
    assert np.array_equal(images[0][0], images[1][0])
    assert np.allclose(images[0][1], images[1][1], atol=1e-5)


def test_later_stitches_cover_earlier_ones() -> None:
    """Se pinta en orden de cosido: donde pasa el segundo color, el primero no asoma."""
    st = extract_stitches(two_layers())
    opts = RenderOptions(**FAST)
    tr = geo.compute_transform(st.bounds, opts)
    canvas = geo.RasterCanvas(st, tr, opts)
    first = int(np.flatnonzero(st.thread_index > 0)[0])
    canvas.draw(0, first)
    before = canvas.ids.copy()
    canvas.draw(first, None)
    changed = canvas.ids != before
    assert changed.any() and bool((canvas.ids[changed] >= first).all())
    # Por tandas o de una vez, el resultado es el mismo.
    whole = geo.RasterCanvas(st, tr, opts)
    whole.draw()
    assert np.array_equal(whole.ids, canvas.ids)


def test_thread_profile_matches_wilcom() -> None:
    """Luz a lo ancho de un hilo gris horizontal, fila a fila, a 26,67 px/mm.

    Los valores son los medidos en el TrueView de Wilcom (ver CALIBRATION.md).
    """
    wilcom = [145, 149, 149, 147, 142, 136, 127, 115]  # sin las filas del borde
    lines = [(x, y * 1.0, x + 4.0, y * 1.0) for y in range(12) for x in (0.0, 4.0, 8.0)]
    ppm = 26.67
    img = _rgba(_threads(*lines), px_per_mm=ppm, padding=1.0, supersample=2)
    x0, x1 = int(1.0 * ppm), int(13.0 * ppm)
    rows = []
    for k in range(12):
        centre = (1.0 + k) * ppm - 0.5  # medio píxel a la izquierda del sentido de cosido
        y = np.arange(len(wilcom)) - 4.0 + centre
        base = np.floor(y).astype(int)
        t = (y - base)[:, None]
        rows.append(((1 - t) * img[base, x0:x1, 1] + t * img[base + 1, x0:x1, 1]).mean(axis=1))
    measured = np.mean(rows, axis=0)
    assert float(np.abs(measured - wilcom).mean()) < 6.0
    assert float(np.corrcoef(measured, wilcom)[0, 1]) > 0.95


def test_stitch_arches_at_its_needle_points() -> None:
    """Una puntada larga sube y baja en los 2 mm de cada extremo y va plana en medio."""
    st = _threads((0.0, 0.0, 10.0, 0.0))
    ppm = 20.0
    img = _rgba(st, px_per_mm=ppm, padding=1.0)
    row = img[int(1.0 * ppm) - 3 : int(1.0 * ppm) + 2, :, 1].mean(axis=0)

    def level(a: float, b: float) -> float:
        return float(row[int((1.0 + a) * ppm) : int((1.0 + b) * ppm)].mean())

    # La luz viene casi de frente: brilla lo que está plano. Entra por la derecha, así que el
    # extremo derecho queda menos oscuro que el izquierdo.
    turn = 1.657  # una vuelta de torsión, para que el cordón no cuente
    flat, left, right = level(4.0, 4.0 + turn), level(0.0, turn), level(10.0 - turn, 10.0)
    assert left + 10 < right < flat - 10
    assert abs(level(3.0, 3.0 + turn) - level(5.0, 5.0 + turn)) < 6


def test_thread_is_a_twisted_rope() -> None:
    """El borde del hilo se ensancha y se estrecha dos veces por vuelta."""
    ppm = 60.0
    img = _rgba(_threads((0.0, 0.0, 10.0, 0.0)), px_per_mm=ppm, padding=1.0)
    width = (img[:, int(1.5 * ppm) : int(10.5 * ppm), 3] > 127).sum(axis=0) / ppm
    assert 0.26 < float(width.min()) < 0.31 and 0.38 < float(width.max()) < 0.42
    wave = np.abs(np.fft.rfft(width - width.mean()))
    period = width.size / ppm / (int(np.argmax(wave[1:])) + 1)
    assert period == pytest.approx(1.657 / 2, rel=0.1)


def test_thread_is_drawn_to_the_left_of_its_direction() -> None:
    """Medio píxel, como Wilcom: la ida y la vuelta de un relleno no caen igual."""
    for ppm in (6.0, 12.0):
        go = _rgba(_threads((0.0, 0.0, 10.0, 0.0)), px_per_mm=ppm, padding=2.0)[..., 3]
        back = _rgba(_threads((10.0, 0.0, 0.0, 0.0)), px_per_mm=ppm, padding=2.0)[..., 3]
        y = np.arange(go.shape[0])[:, None]
        shift = (back * y).sum() / back.sum() - (go * y).sum() / go.sum()
        assert shift == pytest.approx(1.0, abs=0.2)


def test_scale_does_not_change_the_brightness() -> None:
    """Un relleno no cambia de tono al alejarlo: lo que se ve en grande se ve en pequeño."""
    st = extract_stitches(tatami_fill(24.0, 24.0))
    means = []
    for ppm in (6.0, 12.0, 30.0):
        img = _rgba(st, px_per_mm=ppm, padding=0.0)
        h, w = img.shape[:2]
        z = img[h // 4 : -h // 4, w // 4 : -w // 4]
        means.append(float(z[..., :3][z[..., 3] > 250].mean()))
    assert max(means) - min(means) < 12.0


def test_options_of_version_1_are_ignored_with_a_warning(tmp_path: Path) -> None:
    preset = tmp_path / "v1.toml"
    preset.write_text("[render]\nthread_width = 0.35\ngroove = 0.4\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="groove"):
        opts = make_options(preset, ao_strength=1.0)
    assert opts.thread_width == pytest.approx(0.35)
