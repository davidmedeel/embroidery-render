"""Hilos largos entre objetos: se ocultan en la imagen, nunca en el archivo."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pyembroidery
import pytest

from embroidery_renderer import render_file
from embroidery_renderer.parser import StitchData, _hole_fillers, extract_stitches, load_stitches

Point = tuple[float, float]


def _pattern(*colors: Iterable[Point]) -> pyembroidery.EmbPattern:
    """Un color por argumento, con sus puntos en mm y sin ningún corte."""
    p = pyembroidery.EmbPattern()
    for i, points in enumerate(colors):
        if i:
            p.add_command(pyembroidery.COLOR_CHANGE)
        p.add_thread(("#d02030", "#208040", "#2040c0")[i % 3])
        for x, y in points:
            p.add_stitch_absolute(pyembroidery.STITCH, round(x * 10), round(y * 10))
    p.add_command(pyembroidery.END)
    return p


def _satin(x: float, y: float, rows: int = 24, width: float = 3.0) -> list[Point]:
    """Columna de satén: filas horizontales de `width` mm, 0,4 mm entre pasadas."""
    return [(x + (width if i % 2 else 0.0), y + 0.4 * i) for i in range(rows)]


def _hidden(pattern: pyembroidery.EmbPattern) -> list[tuple[Point, Point]]:
    """Puntadas que están en el archivo y no en la imagen."""

    def keys(s: StitchData) -> list[tuple[Point, Point]]:
        return [
            ((round(float(a[0]), 1), round(float(a[1]), 1)),
             (round(float(b[0]), 1), round(float(b[1]), 1)))
            for a, b in zip(s.p0, s.p1, strict=True)
        ]  # fmt: skip

    kept = set(keys(extract_stitches(pattern)))
    return [k for k in keys(extract_stitches(pattern, show_travel=True)) if k not in kept]


def _long(hidden: list[tuple[Point, Point]]) -> float:
    return sum(float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in hidden)


# ------------------------------------------------------------------------- se ocultan
def test_long_thread_between_satins_is_hidden() -> None:
    """De una letra a otra, 20 mm en tres puntadas, sin remate ni corte."""
    a, b = _satin(0, 0), _satin(26, 5)
    x0, y0 = a[-1]
    x1, y1 = b[0]
    via = [(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t) for t in (1 / 3, 2 / 3)]
    pattern = _pattern(a + via + b)
    hidden = _hidden(pattern)
    assert len(hidden) == 3
    assert _long(hidden) == pytest.approx(np.hypot(x1 - x0, y1 - y0), abs=0.2)


def test_zero_length_stitch_does_not_break_the_thread() -> None:
    """Una puntada repetida en el mismo punto, a mitad del hilo, no lo parte en dos."""
    a, b = _satin(0, 0), _satin(26, 9.2)
    middle = (14.5, 9.2)
    pattern = _pattern([*a, middle, middle, *b])
    hidden = _hidden(pattern)
    assert len(hidden) == 2
    assert _long(hidden) == pytest.approx(23.0, abs=0.2)


def _eye_to_outline(thread: list[Point]) -> list[Point]:
    """Un ojo pequeño en satén, su remate, el hilo y un contorno en pespunte de 1,8 mm."""
    eye = [(1.6 if i % 2 else 0.0, 0.2 * i) for i in range(9)]
    x, y = eye[-1]
    tie = [(x + 0.6, y + 0.1), (x, y)] * 3
    x, y = thread[-1]
    outline = [(x - 0.7, y - 0.7), (x, y)]
    outline += [(x - 1.2 * i, y + 1.35 * i) for i in range(1, 9)]
    return eye + tie + thread + outline


def test_thread_ending_in_a_short_stitch_is_hidden() -> None:
    """Hilo de 5,2 + 2,5 + 0,5 mm del ojo al contorno: el trocito final no lo disimula."""
    thread = [(-5.2, 2.2), (-7.7, 2.4), (-8.2, 2.4)]
    hidden = _hidden(_pattern(_eye_to_outline(thread)))
    assert ((0.0, 1.6), (-5.2, 2.2)) in hidden
    assert ((-5.2, 2.2), (-7.7, 2.4)) in hidden
    assert _long(hidden) < 9.0


def test_long_thread_over_its_own_letter_is_hidden() -> None:
    """De una letra a la siguiente pasando casi todo el rato por encima de la primera."""
    letter = [p for i in (3, 2, 1, 0) for p in _satin(2.2 * i, 0, rows=24, width=2.0)]
    start, end = letter[-1], (10.4, 5.4)
    hidden = _hidden(_pattern([*letter, *_satin(*end, width=1.6)]))
    start = (round(start[0], 1), round(start[1], 1))
    assert (start, end) in hidden


def test_short_thread_after_a_tie_off_is_hidden() -> None:
    """Tres montones de nieve. Del primero al segundo va una puntada de 3,6 mm que sale de un
    remate, y casi por encima vuelve el hilo que va del segundo al tercero."""
    first = [(0.4 * i, 2.6 * (i % 2)) for i in range(20)]
    knot = [(7.6, 1.2), (7.9, 2.0), (8.0, 1.5), (7.8, 1.7), (7.9, 1.6), (7.8, 1.7)]
    start, end = knot[-1], (8.1, 5.3)
    under = [(9.5, 4.4), (11.1, 4.5), (13.0, 5.0), (14.6, 5.5), (12.0, 5.6), (9.3, 5.1)]
    second = [(14.6 - 0.35 * i, 4.6 + 1.6 * (i % 2)) for i in range(19)]
    back = [(8.0, 5.4), (8.0, 5.3), (8.0, 5.4), (7.7, -2.3), (7.4, -1.7)]
    third = [(8.0 + 0.4 * i, -3.0 + 2.4 * (i % 2)) for i in range(20)]
    hidden = _hidden(_pattern([*first, *knot, end, *under, *second, *back, *third]))
    assert (start, end) in hidden


def test_loose_start_of_a_colour_crossed_by_another_is_hidden() -> None:
    """El color empieza lejos, llega en pespunte a su primer objeto y otro color lo cruza."""
    run = [(2.5 * i, 0.0) for i in range(13)]  # 30 mm en puntadas de 2,5 mm
    red = run + _satin(30, 0)
    green = _satin(12, -4, rows=20, width=4.0)
    hidden = _hidden(_pattern(red, green))
    assert _long(hidden) == pytest.approx(30.0, abs=0.2)
    assert all(a[1] == b[1] == 0.0 for a, b in hidden)
    # Sin nada que lo cruce es una línea del dibujo (el tallo de una flor, un horizonte).
    assert _hidden(_pattern(red)) == []


def test_last_stitch_that_goes_nowhere_is_hidden() -> None:
    """Al acabar, el hilo vuelve de un salto por encima de su propio relleno."""
    fill = [(x, 0.4 * r) for r in range(30) for x in ((0, 2, 4, 6) if r % 2 else (6, 4, 2, 0))]
    start = fill[-1]
    end = (start[0] - 5.0 if start[0] > 3 else start[0] + 5.0, 3.0)
    hidden = _hidden(_pattern([*fill, end]))
    assert hidden == [((float(start[0]), round(start[1], 1)), end)]
    # Si el bordado sigue desde ahí a su mismo paso, no es un cabo.
    assert _hidden(_pattern(fill)) == []


def test_stitches_no_machine_can_sew_are_hidden() -> None:
    """Dos «puntadas» de 120 mm que llegan a la esquina y vuelven por los lados del diseño."""
    corner = [(-30.0, -110.0), (-60.0, -225.0), (70.0, -225.0), (70.0, -95.0)]
    hidden = _hidden(_pattern([*_satin(0, 0), *corner]))
    assert [b for _, b in hidden] == corner


def test_long_thread_leaving_over_wide_rows_is_hidden() -> None:
    """De la «O» a la «W»: 14 mm, menos de cuatro veces las filas, casi todo sobre la letra."""
    letter = [p for x in (7.2, 3.6, 0.0) for p in _satin(x, 0, rows=23, width=3.6)]
    end = (12.4, 2.0)
    hidden = _hidden(_pattern([*letter, *_satin(*end, width=3.6)]))
    assert ((0.0, 8.8), end) in hidden


# ------------------------------------------------------------------------- se conservan
def _outline() -> list[Point]:
    """Marco en pespunte de 3 mm, con esquinas."""
    side = [3.0 * i for i in range(11)]
    return (
        [(x, 0.0) for x in side]
        + [(30.0, y) for y in side[1:]]
        + [(30.0 - x, 30.0) for x in side[1:]]
        + [(0.0, 30.0 - y) for y in side[1:]]
    )


def _open_zigzag(rows: int = 40) -> list[Point]:
    """Borde de aplique en zigzag abierto: las pasadas dejan tela a la vista."""
    return [(1.1 * i, 2.2 if i % 2 else 0.0) for i in range(rows)]


def _double_zigzag(rows: int = 60) -> list[Point]:
    """Zigzag con cada pasada cosida dos veces: el motivo se repite cada cuatro puntadas."""
    out: list[Point] = []
    for i in range(rows // 4):
        x = 1.4 * i
        out += [(x, 0.0), (x, 2.1), (x + 0.2, 0.0), (x + 0.2, 2.1)]
    return out


def _cross_stitch(cells: int = 12) -> list[Point]:
    """Filas de cruces de 2 mm: los brazos de ida y, a la vuelta, los que los cruzan."""
    out: list[Point] = []
    for r in range(4):
        y = 2.0 * r
        for c in range(cells):
            out += [(2.0 * c, y), (2.0 * c + 2.0, y + 2.0), (2.0 * c + 2.0, y)]
        for c in reversed(range(cells)):
            out += [(2.0 * c + 2.0, y), (2.0 * c, y + 2.0)]
    return out


def _long_drawing() -> list[Point]:
    """Rejilla dibujada con puntadas de 6 mm, separadas entre sí."""
    out: list[Point] = []
    for r in range(6):
        xs = [6.0 * i for i in range(7)]
        out += [(x, 4.0 * r) for x in (xs if r % 2 == 0 else reversed(xs))]
    return out


@pytest.mark.parametrize(
    "points",
    [_outline(), _outline() + _outline(), _open_zigzag(), _double_zigzag(), _long_drawing()],
    ids=["contorno", "contorno-doble", "zigzag-abierto", "zigzag-doble", "puntadas-largas"],
)
def test_regular_drawings_are_kept(points: list[Point]) -> None:
    assert _hidden(_pattern(points)) == []


def test_one_longer_stitch_in_a_drawn_line_is_kept() -> None:
    """Un cable dibujado a pespunte de 1,5 mm con una puntada de 3,6 mm no se corta."""
    angle = np.cumsum(np.r_[0.0, np.full(23, 0.12)])
    step = np.where(np.arange(24) == 12, 3.6, 1.5)
    xy = np.cumsum(np.c_[step * np.cos(angle), step * np.sin(angle)], axis=0)
    assert _hidden(_pattern([(float(x), float(y)) for x, y in xy])) == []


def test_cross_stitch_is_kept() -> None:
    assert _hidden(_pattern(_cross_stitch())) == []


def test_applique_guide_under_its_border_is_kept() -> None:
    """La guía de un aplique empieza suelta y otro color la tapa de principio a fin."""
    guide = [(3.0 * i, 0.0) for i in range(11)]
    border = [(0.4 * i, 1.0 if i % 2 else -1.0) for i in range(76)]
    assert _hidden(_pattern(guide, border)) == []


@pytest.mark.parametrize("closed", [True, False], ids=["agujero", "hueco-entre-letras"])
def test_covered_stitch_is_kept_only_if_it_fills_a_hole(closed: bool) -> None:
    """Dos bloques de filas con un hueco de 0,7 mm y una puntada que lo cruza. Si el hueco está
    cerrado por arriba y por abajo, quitarla abriría un punto; si sigue, es de letra a letra."""
    rows = [(x0, 0.3 * i, x0 + 3.0, 0.3 * i) for x0 in (0.0, 3.7) for i in range(20)]
    if closed:
        rows += [(2.9, y, 3.8, y) for y in (2.1, 2.4, 3.3, 3.6)]
    seg = np.asarray([*rows, (2.6, 2.85, 4.1, 2.85)])
    p0, p1 = seg[:, :2], seg[:, 2:]
    last = len(seg) - 1
    hidden = np.arange(len(seg)) == last
    kept = _hole_fillers(p0, p1, np.zeros(len(seg), np.int64), hidden, np.asarray([last]))
    assert kept.tolist() == ([last] if closed else [])


# ------------------------------------------------------------------------- solo en la imagen
def test_threads_are_hidden_only_in_the_image(tmp_path: Path) -> None:
    """Al renderizar no se escribe el archivo, y `show_travel` enseña todas sus puntadas."""
    file = tmp_path / "hilo.pes"
    pyembroidery.write(_pattern(_satin(0, 0) + _satin(26, 9.2)), str(file))
    before = hashlib.sha256(file.read_bytes()).hexdigest()
    stamp = file.stat().st_mtime_ns

    full = load_stitches(file, show_travel=True)
    image = load_stitches(file)
    assert image.count < full.count
    assert float(full.lengths.max()) > 5.0 > float(image.lengths.max())
    fast = {"supersample": 1, "px_per_mm": 8.0}
    clean = np.asarray(render_file(file, tmp_path / "a.png", **fast))
    every = np.asarray(render_file(file, tmp_path / "b.png", show_travel=True, **fast))
    assert np.count_nonzero(clean[..., 3]) < np.count_nonzero(every[..., 3])

    assert hashlib.sha256(file.read_bytes()).hexdigest() == before
    assert file.stat().st_mtime_ns == stamp
    assert {p.name for p in tmp_path.iterdir()} == {"hilo.pes", "a.png", "b.png"}
