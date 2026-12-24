"""Lectura de archivos de bordado y extracción de los segmentos visibles."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyembroidery
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .colorspace import srgb_to_linear
from .config import DEFAULT_AUTO_TRIM_MM, EmbroideryError, parse_hex_color

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pes", ".dst", ".jef", ".exp", ".hus", ".sew")
# Formatos que no guardan el color del hilo: se usa la paleta por defecto.
COLORLESS_EXTENSIONS: tuple[str, ...] = (".dst", ".exp")
# Origen de los colores de un PES (ver `resolve_colors`).
PALETTE_SOURCES: tuple[str, ...] = ("file", "pec")

# pyembroidery entrega las coordenadas en décimas de milímetro.
UNITS_PER_MM = 10.0
# Segmentos más cortos que esto (mm) se consideran de longitud nula y se descartan.
# Las puntadas de remate reales miden >= 0.2 mm, así que se conservan.
MIN_SEGMENT_MM = 0.05

# --- Hilos de traslado (auto-corte) -------------------------------------------
# Celda de la rejilla de ocupación (mm) y paso de muestreo a lo largo de cada segmento.
OCC_CELL_MM = 0.3
OCC_STEP_MM = 0.1
# Remate (puntadas de bloqueo): segmentos más cortos que esto que van y vuelven.
LOCK_MAX_MM = 0.6
# Puntadas seguidas que debe haber antes de un remate para que sea de cierre.
LOCK_MIN_RUN = 5
# Las puntadas de un traslado miden al menos esto; una más corta inicia el objeto siguiente.
TRAVEL_MIN_STITCH_MM = 0.6
# Fracción mínima de una puntada de traslado que debe ir sobre tela vacía para ocultarla.
TRAVEL_BARE_FRACTION = 0.4

# --- Puntadas largas guardadas como salto (satén sin división automática) -----
# Un salto de hasta esta longitud que repite el patrón «puntada, corte, salto, puntada de
# longitud cero, corte» es en realidad una puntada larga (ver `_restore_long_stitches`).
LONG_STITCH_MAX_MM = 20.0
# --- Colas de traslado tras un salto --------------------------------------------
# Desviación máxima (grados) respecto al salto y rango de longitudes relativas al salto.
TAIL_MAX_ANGLE_DEG = 6.0
TAIL_LENGTH_RATIO = (0.5, 1.6)
# Puntadas seguidas que puede tener una cola de traslado.
TAIL_MAX_SEGMENTS = 3
# --- Conexiones entre objetos del mismo color (puntada larga sin corte) ----------
# Una conexión mide al menos esto y al menos `CONNECTOR_RATIO` veces sus vecinas.
CONNECTOR_MIN_MM = 1.5
CONNECTOR_RATIO = 1.5
# Remate: dos puntadas que van y vuelven por el mismo camino (giro mayor que esto y punto
# final a menos de `CONNECTOR_RETRACE_MM` del de partida).
CONNECTOR_TIE_TURN_DEG = 150.0
CONNECTOR_RETRACE_MM = 0.6
# Giro en cada extremo (grados) que, con un remate en un solo lado, también delata la conexión.
CONNECTOR_SHARP_DEG = (60.0, 150.0)
# Radio (mm) para buscar puntadas posteriores que la tapan o vecinas paralelas de su color.
CONNECTOR_NEAR_MM = 0.45
# Una conexión no está tapada por puntadas posteriores ni rodeada de puntadas paralelas de su
# color (como lo está una puntada de relleno) en más de esta fracción de su recorrido.
CONNECTOR_MAX_COVER = 0.5
# Entre el remate y la conexión puede haber hasta este número de puntadas cortas de entrada o
# salida (de menos de `CONNECTOR_GAP_MM`).
CONNECTOR_TIE_GAP = 2
CONNECTOR_GAP_MM = 1.3
# Conexión «claramente larga» (ver `_connectors`): al menos esto y 2·CONNECTOR_RATIO veces
# sus vecinas.
CONNECTOR_GAP_MIN_MM = 4.0
CONNECTOR_MAX_PARALLEL = 0.6
# Una puntada tapa un punto si pasa a menos de `CONNECTOR_COVER_MM` (medio grosor de hilo) y
# al menos a `CONNECTOR_COVER_INSET_MM` de sus extremos.
CONNECTOR_COVER_MM = 0.25
CONNECTOR_COVER_INSET_MM = 0.2

# --- Puentes cortos entre objetos del mismo color (ver `_bridges`) ------------
BRIDGE_LEN_MM = (0.5, 6.0)
BRIDGE_STEP_MM = 0.1
# Las demás puntadas se buscan con muestras más espaciadas (se miden luego sobre el segmento).
BRIDGE_TREE_STEP_MM = 0.2
# Radio en el que se buscan las puntadas que rodean cada extremo (ver `BRIDGE_END_STITCHES`).
# Al entrar por la esquina de un satén, las pasadas siguientes quedan a una fila (~0,5 mm).
BRIDGE_SEARCH_MM = 0.6
BRIDGE_END_SKIP_MM = 0.1
BRIDGE_MIN_BARE_MM = 0.3
BRIDGE_MIN_BARE_FRAC = 0.25
# Cada extremo cae dentro de un objeto: al menos este número de puntadas, bordadas antes (el
# objeto que acaba) o después (el que empieza), pasan a menos de `BRIDGE_SEARCH_MM`.
BRIDGE_END_STITCHES = 2
BRIDGE_WINDOW = 400
# Un conector puede cruzar el hueco en hasta este número de puntadas seguidas.
BRIDGE_CHAIN = 3
# Tramo (mm) del comienzo de la puntada siguiente que debe quedar tapado (ver `_next_covered`).
BRIDGE_NEXT_MM = 1.0
BRIDGE_COLLINEAR_DEG = 20.0
# Giro a partir del cual una puntada vuelve hacia atrás, como las filas de un satén.
BRIDGE_REVERSE_DEG = 150.0
# Motivo que se repite (ver `_motif`): cada cuántas puntadas y cuánto se parecen sus copias.
MOTIF_PERIODS = range(2, 13)
MOTIF_TURN_DEG = 25.0
MOTIF_LENGTH_RATIO = 0.7
# Un puente que se repite idéntico (diferencia en mm) este número de veces en su color es parte de
# una celosía o de un relleno decorativo. En un texto se repiten por azar hasta unas seis veces.
TWIN_TOL_MM = 0.1
TWIN_COUNT = 10
BRIDGE_MATCH_MM = 0.85
BRIDGE_ROW_MM = 0.5
BRIDGE_PARALLEL_COS = math.cos(math.radians(25.0))

# --- Traslados por debajo del objeto siguiente (ver `_buried_travel`) ----------
# Tramo de pespunte entre dos objetos en zigzag (satén, relleno) de como mucho esta longitud.
BURIED_RUN_MM = 10.0
# Una muestra está tapada si una puntada posterior de su color pasa a menos de esto.
BURIED_COVER_MM = 0.3
BURIED_STEP_MM = 0.1
# Una puntada del tramo está tapada si lo están al menos esta fracción de sus muestras.
BURIED_FRACTION = 0.9
# Lo que queda al aire del tramo (el cruce del hueco entre letras) se oculta también si mide
# como mucho `BURIED_STUB_MM` y el resto, tapado, al menos `BURIED_MIN_MM`.
BURIED_STUB_MM = 1.0
BURIED_MIN_MM = 1.0
BURIED_NEIGHBOURS = 48
# Una puntada que tapa un agujero se conserva: a más de `BURIED_HOLE_MM` del hilo más cercano de
# su color (medio hilo) y con hilo de su color en todas las direcciones a `BURIED_RING_MM`.
BURIED_HOLE_MM = 0.2
BURIED_RING_MM = 0.6
# Menos que medio hilo: junto al borde de una letra, lo que va a lo largo de él no lo toca.
BURIED_RING_TOL_MM = 0.15

# --- Hilos largos y rectos entre objetos (ver `_long_travel`) ------------------
# Una línea son puntadas seguidas que giran menos de esto entre sí y respecto a la primera.
LINE_TURN_DEG = 14.0
# Al pasar de puntadas largas a otras de menos de esta fracción (o al revés) empieza otra línea.
LINE_STEP_RATIO = 0.4
# Puntadas a cada lado de la línea con las que se compara su longitud.
LINE_WINDOW = 9
# Con este número de puntadas parecidas alrededor (0,6 veces las suyas o más) es parte de un dibujo
# de puntadas largas, como una celosía.
LINE_ALIKE_RATIO = 0.6
LINE_ALIKE_COUNT = 5
# Hilo claro: puntadas de al menos esta media (mm) y este número de veces las de alrededor. Los
# pespuntes de un dibujo (contornos, acolchados, marcos) miden de 2 a 4,5 mm.
LINE_LONG_MM = 5.0
LINE_LONG_RATIO = 2.0
LINE_LONG_BARE = 0.25
# Con un salto así de grande, y sin puntadas parecidas cerca, se oculta aunque vaya casi todo por
# encima de su propio objeto (de una letra a la siguiente cruzando la primera).
LINE_LEAP_RATIO = 3.0
LINE_LEAP_BARE = 0.05
# Cabo: el salto con el que acaba un tramo, sin nada cosido detrás. No une nada, así que se oculta
# aunque quede entero encima de su propio objeto.
LINE_TAIL_RATIO = 4.0
# Ninguna máquina da una puntada así de larga: son marcas de posición o restos del programa.
LINE_HUGE_MM = 25.0
# Lo mismo con puntadas algo más cortas si el salto de longitud es mayor y va al aire.
LINE_MEDIUM_MM = 3.4
LINE_MEDIUM_RATIO = 2.7
# Basta con este salto si ninguna de las puntadas de alrededor se le parece y la línea mide al
# menos esto. Un cable o una cadena dibujados a pespunte tienen alguna puntada suelta de 3,5 mm.
LINE_MEDIUM_ALONE_RATIO = 2.2
LINE_MEDIUM_ALONE_MM = 6.0
LINE_MEDIUM_BARE = 0.6
# Hilo entre dos objetos en zigzag (letras, bayas): puntadas más cortas, reglas más estrictas.
LINE_LINK_MM = 2.2
LINE_LINK_MAX_MM = 12.0
LINE_LINK_RATIO = 1.5
LINE_LINK_BARE = 0.5
LINE_LINK_REVERSALS = 4
# Remate: tantas puntadas seguidas así de cortas. Si el hilo sale de uno, da igual que las filas
# de los dos objetos midan casi lo mismo que él.
LINE_KNOT_COUNT = 3
LINE_KNOT_MM = 0.5
# Hilo suelto al empezar o acabar un color: mide al menos esto y su punta no toca nada.
LINE_LOOSE_MM = 12.0
LINE_LOOSE_FREE_MM = 1.2
# Otro color lo cruza por encima, pero sin taparlo entero (eso sería un refuerzo).
LINE_LOOSE_COVER = (0.05, 0.6)
# y deja al aire un tramo seguido de al menos esto (las guías de un aplique quedan bajo su borde).
LINE_LOOSE_GAP_MM = 6.0
# Radio (mm) y fracción máxima del recorrido con líneas paralelas y de longitud parecida al lado.
LINE_NEAR_MM = 0.7
LINE_BARE_MM = 0.35
LINE_MAX_PARALLEL = 0.4
LINE_LINK_MAX_PARALLEL = 0.25
# Una pasada de satén de más de esta longitud (mm) no se oculta aunque siga recta tras el hilo: las
# dos puntadas vecinas vuelven, cada una, a menos de esta distancia de donde empezó la anterior.
LINE_ROW_MM = 1.5
LINE_ROW_BACK_MM = 1.0

# --- Punto de cruz (ver `_cross_stitch_blocks`) --------------------------------
CROSS_MIN_STITCHES = 40
CROSS_AXIS_DEG = 3.0
CROSS_AXIS_FRACTION = 0.8
CROSS_SECOND_AXIS = 0.2
CROSS_LENGTH_MM = 0.08
CROSS_LENGTH_FRACTION = 0.6

# Giro asignado a un extremo de puntada sin puntada contigua (ver `_turn_factors`).
FREE_END_TURN = 1.0

# Paleta de alto contraste para DST/EXP (sRGB).
DEFAULT_PALETTE: tuple[str, ...] = (
    "#1f4e9c", "#d62828", "#f2b600", "#2a9d4b", "#7b2cbf", "#f77f00",
    "#111111", "#e5e5e5", "#00a6a6", "#c2185b", "#6d4c41", "#8bc34a",
)  # fmt: skip

_BREAK_COMMANDS = frozenset(
    {
        pyembroidery.JUMP,
        pyembroidery.TRIM,
        pyembroidery.COLOR_CHANGE,
        pyembroidery.STOP,
        pyembroidery.END,
    }
)


@dataclass
class StitchData:
    """Segmentos visibles de un diseño, en orden de cosido."""

    p0: NDArray[np.float32]  # (N, 2) inicio de cada segmento, mm
    p1: NDArray[np.float32]  # (N, 2) final de cada segmento, mm
    color: NDArray[np.float32]  # (N, 3) RGB lineal del hilo
    order: NDArray[np.int32]  # (N,) orden de cosido = orden de pintado
    thread_index: NDArray[np.int32]  # (N,) índice del bloque de color
    palette_srgb: NDArray[np.float32]  # (K, 3) color sRGB de cada bloque
    turn: NDArray[np.float32]  # (N, 2) giro del hilo en el inicio y el final, en [0, 1]

    @property
    def count(self) -> int:
        return int(self.p0.shape[0])

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(min_x, min_y, max_x, max_y) en mm de los segmentos visibles."""
        pts = np.concatenate([self.p0, self.p1])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])

    def select(self, mask: NDArray[np.bool_]) -> StitchData:
        """Subconjunto de segmentos (conserva el orden de cosido relativo)."""
        return StitchData(
            p0=self.p0[mask],
            p1=self.p1[mask],
            color=self.color[mask],
            order=self.order[mask],
            thread_index=self.thread_index[mask],
            palette_srgb=self.palette_srgb,
            turn=self.turn[mask],
        )

    @property
    def lengths(self) -> NDArray[np.float32]:
        """Longitud de cada segmento en mm."""
        return np.hypot(*(self.p1 - self.p0).T).astype(np.float32)


def read_pattern(path: str | Path) -> Any:
    """Lee un archivo con `pyembroidery.read()` validando formato y contenido."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise EmbroideryError(
            f"Formato no soportado: {ext or p.name!r}. "
            f"Formatos admitidos: {', '.join(SUPPORTED_EXTENSIONS)}."
        )
    if not p.is_file():
        raise EmbroideryError(f"No existe el archivo: {p}")
    if p.stat().st_size == 0:
        raise EmbroideryError(f"El archivo está vacío: {p}")
    try:
        pattern = pyembroidery.read(str(p))
    except Exception as exc:  # pyembroidery lanza excepciones variadas con datos corruptos
        raise EmbroideryError(f"No se pudo leer {p.name}: {exc}") from exc
    if pattern is None or not pattern.stitches:
        raise EmbroideryError(f"El archivo no contiene puntadas legibles: {p}")
    return pattern


def _resolve_palette(
    pattern: Any, n_blocks: int, colors: tuple[str, ...] | None, has_color: bool
) -> NDArray[np.float32]:
    """Color sRGB de cada bloque: `colors` > hilos del archivo > paleta por defecto."""
    if colors:
        source = [parse_hex_color(c) for c in colors]
    elif has_color and pattern.threadlist:
        source = [
            ((t.color >> 16 & 255) / 255.0, (t.color >> 8 & 255) / 255.0, (t.color & 255) / 255.0)
            for t in pattern.threadlist
        ]
    else:
        source = [parse_hex_color(c) for c in DEFAULT_PALETTE]
        print(
            "aviso: el archivo no trae colores de hilo; se usa la paleta por defecto "
            "(puedes cambiarla con --colors).",
            file=sys.stderr,
        )
    return np.array([source[i % len(source)] for i in range(n_blocks)], dtype=np.float32)


def _turn_factors(
    idx: NDArray[np.int64], p0: NDArray[np.float64], p1: NDArray[np.float64]
) -> NDArray[np.float32]:
    """Giro del hilo en cada extremo de cada segmento: `(1 − t_a · t_b) / 2`.

    Vale 0 si el hilo sigue recto hacia la puntada contigua (pespunte, tatami) y
    1 si invierte el sentido (satén). Un extremo sin puntada contigua (inicio,
    corte o salto) cuenta como `FREE_END_TURN`: el hilo se hunde en la tela.
    """
    d = p1 - p0
    t = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    turn = np.full((idx.size, 2), FREE_END_TURN, np.float32)
    if idx.size > 1:
        contiguous = idx[1:] == idx[:-1] + 1
        value = (0.5 * (1.0 - (t[1:] * t[:-1]).sum(axis=1))).astype(np.float32)
        turn[:-1, 1][contiguous] = value[contiguous]
        turn[1:, 0][contiguous] = value[contiguous]
    return turn


def _sample_cells(
    p0: NDArray[np.float64], p1: NDArray[np.float64], origin: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Muestrea los segmentos cada `OCC_STEP_MM`: (segmento, fila, columna, distancia al inicio)."""
    d = p1 - p0
    length = np.hypot(d[:, 0], d[:, 1])
    counts = np.maximum((length / OCC_STEP_MM).astype(np.intp) + 1, 2)
    seg = np.repeat(np.arange(p0.shape[0]), counts)
    start = np.repeat(np.cumsum(counts) - counts, counts)
    t = (np.arange(seg.size) - start) / np.maximum(counts[seg] - 1, 1)
    pts = p0[seg] + d[seg] * t[:, None]
    cell = np.floor((pts - origin) / OCC_CELL_MM).astype(np.intp) + 1
    return seg, cell[:, 1], cell[:, 0], t * length[seg]


def _bare_fraction(
    p0: NDArray[np.float64], p1: NDArray[np.float64], which: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Fracción del interior de los segmentos `which` que va lejos de cualquier otro hilo.

    Todos los segmentos se muestrean cada `OCC_STEP_MM` en una rejilla de `OCC_CELL_MM`
    (`C` = cuántos segmentos pisan cada celda) y se suma `C` en la vecindad 3×3. Una
    muestra de `which` está sola si esa suma, quitando las celdas del propio segmento,
    es 0: no hay otro hilo a menos de ~1 celda. Se ignoran los `OCC_CELL_MM` de cada
    extremo, que tocan a las puntadas contiguas. Un hilo de traslado que cruza tela vacía
    da ~0,5 o más; una puntada de relleno o de satén, rodeada de vecinas, da 0.
    """
    if which.size == 0:
        return np.zeros(0)
    origin = np.minimum(p0.min(axis=0), p1.min(axis=0))
    seg, row, col, _ = _sample_cells(p0, p1, origin)
    shape = (int(np.max(row)) + 2, int(np.max(col)) + 2)
    key = row * shape[1] + col
    # Celdas de cada segmento sin repetir: un segmento recto no vuelve a una celda que ya
    # dejó, así que basta con quitar las muestras consecutivas en la misma celda.
    first = np.r_[True, (seg[1:] != seg[:-1]) | (key[1:] != key[:-1])]
    count = np.bincount(key[first], minlength=shape[0] * shape[1]).reshape(shape)
    near = np.zeros_like(count)
    padded = np.pad(count, 1)
    for dy in range(3):
        for dx in range(3):
            near += padded[dy : dy + shape[0], dx : dx + shape[1]]

    s_seg, s_row, s_col, s_along = _sample_cells(p0[which], p1[which], origin)
    d = p1[which] - p0[which]
    length = np.hypot(d[:, 0], d[:, 1])
    s_key = s_row * shape[1] + s_col
    n_keys = shape[0] * shape[1]
    # Celdas propias de cada candidato dentro de la vecindad 3×3 de cada celda.
    # Códigos (candidato, celda) en 64 bits: en 32 bits (navegador) podrían desbordar.
    code_seg = s_seg.astype(np.int64) * n_keys
    own = np.unique(code_seg + s_key)
    offsets = np.array([dy * shape[1] + dx for dy in (-1, 0, 1) for dx in (-1, 0, 1)], np.int64)
    spread = (own[:, None] + offsets).ravel()
    codes, mine = np.unique(spread, return_counts=True)
    sample_code = code_seg + s_key
    mine_here = mine[np.searchsorted(codes, sample_code)]
    alone = near.ravel()[s_key] - mine_here == 0
    interior = (s_along > OCC_CELL_MM) & (s_along < length[s_seg] - OCC_CELL_MM)
    n_int = np.bincount(s_seg, interior.astype(np.float64), which.size)
    n_alone = np.bincount(s_seg, (interior & alone).astype(np.float64), which.size)
    return np.where(n_int > 0, n_alone / np.maximum(n_int, 1.0), 0.0)


def _restore_long_stitches(
    cmd: NDArray[np.int64], xy: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Recupera las puntadas largas que el archivo guarda como «corte + salto».

    Cuando un satén no tiene la división automática activada, algunos programas guardan
    las puntadas más largas que el límite de la máquina como `STITCH, TRIM, JUMP, STITCH`
    con la última puntada de longitud cero, seguida de otro corte. Los simuladores las
    dibujan como hilo. Se reconoce un salto `j` así cuando:

    * va precedido de `TRIM` y antes de `STITCH`, y lo sigue un `STITCH` en el mismo punto
      tras el que no se sigue cosiendo (corte, salto, cambio de color o fin);
    * mide como mucho `LONG_STITCH_MAX_MM`;
    * forma parte de una tanda de al menos dos, o la puntada anterior es larga (al menos
      la mitad del salto): es la continuación de un satén.

    Devuelve los comandos con esos saltos convertidos en `STITCH` y la máscara de los
    cortes que hay que descartar delante de ellos.
    """
    n = cmd.size
    S, J, T = pyembroidery.STITCH, pyembroidery.JUMP, pyembroidery.TRIM
    found: list[int] = []
    for j in np.nonzero(cmd == J)[0]:
        if j < 2 or j + 1 >= n or cmd[j - 1] != T or cmd[j - 2] != S or cmd[j + 1] != S:
            continue
        if float(np.hypot(*(xy[j + 1] - xy[j]))) > MIN_SEGMENT_MM:
            continue
        if j + 2 < n and cmd[j + 2] == S:
            continue  # tras el salto se sigue cosiendo: es el comienzo de otro objeto
        length = float(np.hypot(*(xy[j] - xy[j - 2])))
        if MIN_SEGMENT_MM <= length <= LONG_STITCH_MAX_MM:
            found.append(int(j))
    marked = set(found)
    out = cmd.copy()
    drop = np.zeros(n, bool)
    for j in found:
        length = float(np.hypot(*(xy[j] - xy[j - 2])))
        prev = float(np.hypot(*(xy[j - 2] - xy[j - 3]))) if j >= 3 and cmd[j - 3] == S else 0.0
        if (j - 3) in marked or (j + 3) in marked or prev >= 0.5 * length:
            out[j] = S
            drop[j - 1] = True
    return out, drop


def _jump_tails(
    cmd: NDArray[np.int64], xy: NDArray[np.float64], idx: NDArray[np.int64]
) -> NDArray[np.bool_]:
    """Segmentos que son el final de un traslado: siguen la línea del salto anterior.

    Los traslados largos se guardan como saltos de unos 7 mm y, a menudo, el último tramo
    queda como una puntada normal. Ese hilo cruza otros objetos y no se borda de verdad
    (la máquina lo corta). Un segmento es cola de traslado si su tramo empieza justo
    después de un `JUMP`, va en la misma dirección que el salto (menos de
    `TAIL_MAX_ANGLE_DEG`) y mide entre `TAIL_LENGTH_RATIO` veces el salto. Se encadenan
    hasta `TAIL_MAX_SEGMENTS` segmentos seguidos que cumplan lo mismo.
    """
    hide = np.zeros(idx.size, bool)
    cos_max = np.cos(np.radians(TAIL_MAX_ANGLE_DEG))
    lo, hi = TAIL_LENGTH_RATIO
    position = {int(c): k for k, c in enumerate(idx)}
    for k, c in enumerate(idx):
        c = int(c)
        if c < 3 or cmd[c - 2] != pyembroidery.JUMP:
            continue
        # Inicio del salto: el último punto con posición real (puntada o salto anterior);
        # los cortes y cambios de color no siempre guardan la posición actual.
        start = c - 3
        while start >= 0 and cmd[start] not in (pyembroidery.STITCH, pyembroidery.JUMP):
            start -= 1
        if start < 0:
            continue
        jump = xy[c - 2] - xy[start]
        jl = float(np.hypot(*jump))
        if jl < MIN_SEGMENT_MM or float(np.hypot(*(xy[c - 1] - xy[c - 2]))) > 0.2:
            continue
        kk, cc = k, c
        for _ in range(TAIL_MAX_SEGMENTS):
            seg = xy[cc] - xy[cc - 1]
            sl = float(np.hypot(*seg))
            if sl < MIN_SEGMENT_MM or not (lo * jl <= sl <= hi * jl):
                break
            if float(np.dot(seg, jump)) / (sl * jl) < cos_max:
                break
            hide[kk] = True
            nxt = position.get(cc + 1)
            if nxt is None:
                break
            kk, cc = nxt, cc + 1
    return hide


def _turn_deg(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Giro (grados, 0–180) entre las direcciones de las filas de `a` y `b`."""
    na = np.hypot(a[:, 0], a[:, 1])
    nb = np.hypot(b[:, 0], b[:, 1])
    cos = (a * b).sum(axis=1) / np.maximum(na * nb, 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _connectors(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    idx: NDArray[np.int64],
    block: NDArray[np.int64],
) -> NDArray[np.bool_]:
    """Conexiones entre objetos del mismo color guardadas como una puntada normal.

    Al exportar, los programas de picaje convierten los conectores cortos en una sola puntada
    larga sin corte. Al ver el diseño se muestran, pero la imagen guardada no los dibuja. Una
    conexión:

    * mide al menos `CONNECTOR_MIN_MM` y `CONNECTOR_RATIO` veces cada puntada vecina;
    * une dos remates (el hilo va y vuelve por el mismo camino al acabar un objeto y al
      empezar el siguiente), o un remate y un giro brusco en cada extremo;
    * no queda tapada por puntadas posteriores (si es muy larga, solo cuentan las de su
      color), y no tiene al lado puntadas de su color
      paralelas y de longitud parecida, como sí las tiene una puntada de relleno o de satén.
    """
    n = idx.size
    hide = np.zeros(n, bool)
    if n < 5:
        return hide
    d = p1 - p0
    length = np.hypot(d[:, 0], d[:, 1])
    neighbour = np.maximum(np.r_[0.0, length[:-1]], np.r_[length[1:], 0.0])
    # Conexión claramente larga: se admite un remate algo separado y se ignora que otro color
    # la tape después. Las cortas siguen las reglas estrictas (en rellenos en zigzag hay
    # idas y vueltas cortas por todas partes).
    clear_all = (length >= CONNECTOR_GAP_MIN_MM) & (length >= 2.0 * CONNECTOR_RATIO * neighbour)
    cont = np.r_[False, idx[1:] == idx[:-1] + 1]
    k = np.arange(2, n - 2)
    near = np.maximum(length[k - 1], length[k + 1])
    ok = (length[k] >= CONNECTOR_MIN_MM) & (length[k] >= CONNECTOR_RATIO * near)
    ok &= cont[k] & cont[k + 1]
    k = k[ok]
    if k.size == 0:
        return hide

    def retrace(a: NDArray[np.int64], b: NDArray[np.int64]) -> NDArray[np.bool_]:
        back = np.hypot(*(d[a] + d[b]).T) < CONNECTOR_RETRACE_MM
        return (_turn_deg(d[a], d[b]) > CONNECTOR_TIE_TURN_DEG) & back

    def tie(side: int) -> NDArray[np.bool_]:
        """Remate antes (`side = -1`) o después (`+1`) de cada candidata, quizá separado
        de ella por hasta `CONNECTOR_TIE_GAP` puntadas cortas."""
        found = np.zeros(k.size, bool)
        chain = np.ones(k.size, bool)  # puntadas contiguas y cortas hasta el remate
        clear = clear_all[k]
        for gap in range(CONNECTOR_TIE_GAP + 1):
            if side < 0:
                a, b = k - 2 - gap, k - 1 - gap
                inside = a >= 0
                link = cont[np.clip(b, 0, n - 1)] & cont[np.clip(b + 1, 0, n - 1)]
            else:
                a, b = k + 1 + gap, k + 2 + gap
                inside = b < n
                link = cont[np.clip(a, 0, n - 1)] & cont[np.clip(b, 0, n - 1)]
            chain &= inside & link
            if not chain.any():
                break
            ai, bi = np.clip(a, 0, n - 1), np.clip(b, 0, n - 1)
            found |= chain & retrace(ai, bi)
            # La siguiente vuelta salta una puntada más, que debe ser corta.
            step = b if side < 0 else a
            chain &= clear & (length[np.clip(step, 0, n - 1)] < CONNECTOR_GAP_MM)
        return found

    tie_off = tie(-1)
    tie_in = tie(+1)
    lo, hi = CONNECTOR_SHARP_DEG
    t_in, t_out = _turn_deg(d[k - 1], d[k]), _turn_deg(d[k], d[k + 1])
    sharp = (t_in > lo) & (t_in < hi) & (t_out > lo) & (t_out < hi)
    much_longer = length[k] >= 2.0 * CONNECTOR_RATIO * np.maximum(length[k - 1], length[k + 1])
    k = k[(tie_off & tie_in) | ((tie_off | tie_in) & (sharp | much_longer))]

    # Muestras del interior de cada candidata frente a todas las puntadas cercanas.
    lo_xy = np.minimum(p0, p1) - CONNECTOR_NEAR_MM
    hi_xy = np.maximum(p0, p1) + CONNECTOR_NEAR_MM
    for c in k:
        steps = max(int(length[c] / 0.1), 2)
        t = np.linspace(0.0, 1.0, steps + 1)
        t = t[(t * length[c] > OCC_CELL_MM) & (t * length[c] < length[c] - OCC_CELL_MM)]
        if t.size == 0:
            continue
        pts = p0[c] + d[c] * t[:, None]
        box = (
            (hi_xy[:, 0] >= pts[:, 0].min())
            & (lo_xy[:, 0] <= pts[:, 0].max())
            & (hi_xy[:, 1] >= pts[:, 1].min())
            & (lo_xy[:, 1] <= pts[:, 1].max())
        )
        span = 3 + (CONNECTOR_TIE_GAP if clear_all[c] else 0)
        box[max(c - span, 0) : c + span + 1] = False  # la propia puntada y sus remates
        cand = np.nonzero(box)[0]
        if cand.size == 0:
            hide[c] = True
            continue
        # Distancia de cada muestra a cada puntada cercana.
        a, ab = p0[cand], d[cand]
        ab2 = np.maximum((ab**2).sum(axis=1), 1e-12)
        u_free = ((pts[:, None, :] - a) * ab).sum(axis=2) / ab2
        u = np.clip(u_free, 0.0, 1.0)
        dist = np.hypot(*(pts[:, None, :] - (a + u[..., None] * ab)).transpose(2, 0, 1))
        close = dist < CONNECTOR_NEAR_MM
        # Tapar es pasar por encima: una puntada que acaba en la conexión, como las de un satén
        # que la tiene a lo largo de su borde, no la tapa.
        margin = CONNECTOR_COVER_INSET_MM / np.sqrt(ab2)
        over = (dist < CONNECTOR_COVER_MM) & (u_free >= margin) & (u_free <= 1.0 - margin)
        # En una conexión larga solo cuenta lo que tapa su propio color (como el refuerzo, que
        # lo cubre su objeto): si luego la cruza otro color, sigue siendo una conexión.
        covers = cand > c
        if clear_all[c]:
            covers &= block[cand] == block[c]
        later = over & covers
        turn = _turn_deg(np.broadcast_to(d[c], ab.shape), ab)
        # Vecinas como las de un relleno: paralelas y de longitud parecida.
        parallel = ((turn < 25.0) | (turn > 155.0)) & (length[cand] >= 0.5 * length[c])
        same = close & ((block[cand] == block[c]) & parallel)
        if (
            later.any(axis=1).mean() < CONNECTOR_MAX_COVER
            and same.any(axis=1).mean() < CONNECTOR_MAX_PARALLEL
        ):
            hide[c] = True
    return hide


def _cross_stitch_blocks(
    p0: NDArray[np.float64], p1: NDArray[np.float64], block: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Bloques de color bordados en punto de cruz.

    Sus puntadas siguen dos direcciones perpendiculares (las dos con peso) y casi todas miden
    lo mismo, o la mitad: son los brazos de las cruces de una rejilla. Cada brazo sale de una
    cruz y entra en otra dejando tela a la vista, justo lo que `_bridges` toma por un puente.
    """
    d = p1 - p0
    length = np.hypot(d[:, 0], d[:, 1])
    out: list[int] = []
    for b in np.unique(block):
        sel = (block == b) & (length >= BRIDGE_LEN_MM[0])
        if np.count_nonzero(sel) < CROSS_MIN_STITCHES:
            continue
        angle = np.degrees(np.arctan2(d[sel, 1], d[sel, 0]))
        # Eje común a las dos direcciones: media circular de los ángulos módulo 90°.
        mean = np.angle(np.exp(1j * np.radians(4.0 * angle)).mean())
        axis = np.degrees(mean) / 4.0
        off = (angle - axis + 45.0) % 90.0 - 45.0
        on_axis = np.abs(off) < CROSS_AXIS_DEG
        second = (np.round((angle - axis) / 90.0).astype(np.int64) % 2) == 1
        share = float(np.mean(second & on_axis))
        if on_axis.mean() < CROSS_AXIS_FRACTION:
            continue
        if min(share, float(on_axis.mean()) - share) < CROSS_SECOND_AXIS:
            continue
        ls = length[sel]
        bins = np.bincount(np.round(ls / CROSS_LENGTH_MM).astype(np.int64))
        mode = float(np.argmax(bins)) * CROSS_LENGTH_MM
        same = np.zeros(ls.size, bool)
        for m in (0.5 * mode, mode, 2.0 * mode):
            same |= np.abs(ls - m) <= CROSS_LENGTH_MM
        if same.mean() >= CROSS_LENGTH_FRACTION:
            out.append(int(b))
    return np.asarray(out, np.int64)


def _long_travel(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    idx: NDArray[np.int64],
    block: NDArray[np.int64],
    hidden: NDArray[np.bool_],
) -> NDArray[np.bool_]:
    """Hilos largos y rectos que van de un objeto a otro sin remate que los delate.

    Se miran líneas (una o más puntadas seguidas casi sin giro) que no tienen al lado otras
    líneas de su color paralelas y de longitud parecida, como sí las tienen las filas de un
    relleno o un satén y los contornos de doble pasada. Una línea es un hilo suelto si:

    * sus puntadas miden `LINE_LONG_MM` o más y `LINE_LONG_RATIO` veces las de alrededor: un
      pespunte de dibujo no usa puntadas así de largas en medio de otras cortas;
    * o miden `LINE_MEDIUM_MM` o más y `LINE_MEDIUM_RATIO` veces las de alrededor, al aire (o
      `LINE_MEDIUM_ALONE_RATIO` si mide `LINE_MEDIUM_ALONE_MM` y no hay ninguna parecida cerca);
    * o une dos objetos en zigzag con puntadas `LINE_LINK_RATIO` veces más largas que las suyas,
      sobre todo por tela vacía (de letra a letra, de baya a baya);
    * o es el comienzo o el final de un color, mide `LINE_LOOSE_MM` o más, su punta no toca nada
      de su color y otro color la cruza por encima: es el trayecto hasta el primer objeto;
    * o es lo último que se cose antes de un corte y mide `LINE_TAIL_RATIO` veces lo anterior;
    * o tiene puntadas de `LINE_HUGE_MM` o más.
    """
    n = idx.size
    out = np.zeros(n, bool)
    if n < 3:
        return out
    d = p1 - p0
    length = np.hypot(d[:, 0], d[:, 1])
    unit = d / np.maximum(length, 1e-9)[:, None]
    # Seguidas en el archivo. Una puntada de longitud cero (ya descartada) no corta el hilo.
    step = np.diff(idx)
    joined = np.abs(p0[1:] - p1[:-1]).max(axis=1) < 2.0 * MIN_SEGMENT_MM
    cont = np.r_[False, ((step == 1) | ((step == 2) & joined)) & (block[1:] == block[:-1])]
    cos_line = math.cos(math.radians(LINE_TURN_DEG))
    straight = np.r_[False, (unit[1:] * unit[:-1]).sum(axis=1) > cos_line] & cont
    first: list[int] = []
    head = 0
    for i in range(n):
        short, tall = sorted((float(length[i]), float(length[i - 1]))) if i else (0.0, 0.0)
        change = tall >= LINE_MEDIUM_MM and short < LINE_STEP_RATIO * tall
        if not straight[i] or change or float(unit[i] @ unit[head]) <= cos_line:
            head = i
            first.append(i)
    lo = np.asarray(first, np.int64)
    hi = np.r_[lo[1:] - 1, n - 1]
    total = np.add.reduceat(length, lo)
    line_of = np.repeat(np.arange(lo.size), hi - lo + 1)
    # Media ponderada por la longitud: un trocito al final del hilo no disimula lo que mide.
    mean = np.add.reduceat(length * length, lo) / total
    # Principio y fin de cada tramo sin cortes.
    opens = ~cont[lo]
    closes = np.r_[~cont[1:], True][hi]
    loose = (opens | closes) & (total >= LINE_LOOSE_MM)
    maybe = np.nonzero(((mean >= LINE_LINK_MM) | loose) & ~np.logical_and.reduceat(hidden, lo))[0]
    if maybe.size == 0:
        return out
    turn = np.r_[0.0, _turn_deg(d[:-1], d[1:])]
    reverse = cont & (turn > BRIDGE_REVERSE_DEG)
    kinds: dict[int, tuple[bool, bool, bool]] = {}
    leaps: set[int] = set()
    knots: set[int] = set()
    sure = np.zeros(n, bool)
    for c in maybe:
        a, z = int(lo[c]), int(hi[c])
        before = np.arange(max(a - LINE_WINDOW, 0), a)
        after = np.arange(z + 1, min(z + 1 + LINE_WINDOW, n))
        before = before[block[before] == block[a]]
        after = after[block[after] == block[a]]
        # La más parecida de las dos partes: un hilo es más largo que lo que hay a ambos lados.
        near = [float(np.median(length[s])) for s in (before, after) if s.size]
        ratio = float(mean[c]) / max(max(near), 0.1) if near else 0.0
        around = np.r_[length[before], length[after]]
        alike = np.count_nonzero(around >= LINE_ALIKE_RATIO * mean[c])
        knot = before.size >= LINE_KNOT_COUNT and bool(cont[a])
        knot = knot and float(length[before[-LINE_KNOT_COUNT:]].max()) <= LINE_KNOT_MM
        if knot:
            knots.add(int(c))
        link_ratio = ratio if knot or alike < LINE_ALIKE_COUNT else 0.0
        if alike >= LINE_ALIKE_COUNT:
            ratio = 0.0
        long = mean[c] >= LINE_LONG_MM and ratio >= LINE_LONG_RATIO
        alone = not alike and total[c] >= LINE_MEDIUM_ALONE_MM
        jump = LINE_MEDIUM_ALONE_RATIO if alone else LINE_MEDIUM_RATIO
        medium = mean[c] >= LINE_MEDIUM_MM and ratio >= jump
        if long and not alike and ratio >= LINE_LEAP_RATIO:
            leaps.add(int(c))
        tail = long and closes[c] and not alike and ratio >= LINE_TAIL_RATIO
        if tail or (mean[c] >= LINE_HUGE_MM and alike < LINE_ALIKE_COUNT):
            sure[a : z + 1] = True
            continue
        # Une dos zigzags sin ser una fila de ellos (no vuelve hacia atrás por los dos lados).
        row = bool(reverse[a]) and z + 1 < n and bool(reverse[z + 1])
        link = (
            mean[c] >= LINE_LINK_MM
            and total[c] <= LINE_LINK_MAX_MM
            and link_ratio >= LINE_LINK_RATIO
            and not opens[c]
            and not closes[c]
            and not row
            and int(reverse[before].sum()) >= LINE_LINK_REVERSALS
            # Tras un remate, el objeto siguiente puede empezar por su refuerzo.
            and (knot or int(reverse[after].sum()) >= LINE_LINK_REVERSALS)
        )
        if long or medium or link or loose[c]:
            kinds[int(c)] = (bool(long), bool(medium), bool(link))
    if not kinds:
        return sure
    hidden = hidden | sure

    lines = np.asarray(sorted(kinds), np.int64)
    for b in np.unique(block[lo[lines]]):
        ids = np.nonzero(block == b)[0]
        pts, sid, _ = _bridge_samples(p0, p1, ids, BRIDGE_TREE_STEP_MM)
        tree = cKDTree(pts)
        for c in lines[block[lo[lines]] == b]:
            a, z = int(lo[c]), int(hi[c])
            v = p1[z] - p0[a]
            v = v / max(float(np.hypot(*v)), 1e-9)
            steps = max(int(total[c] / BRIDGE_TREE_STEP_MM), 5)
            q = p0[a] + (p1[z] - p0[a]) * np.linspace(0.0, 1.0, steps)[1:-1, None]
            dist, nb = tree.query(q, k=48, distance_upper_bound=LINE_NEAR_MM)
            who = sid[np.minimum(nb, sid.size - 1)]
            # Otro hilo ya oculto no cuenta: ni lo tapa ni es una fila paralela.
            other = np.isfinite(dist) & ((who < a) | (who > z)) & ~hidden[who]
            parallel = other & (np.abs((unit[who] * v).sum(axis=-1)) > BRIDGE_PARALLEL_COS)
            parallel &= total[line_of[who]] >= 0.5 * total[c]
            side = float(parallel.any(axis=1).mean())
            bare = 1.0 - float((other & (dist < LINE_BARE_MM)).any(axis=1).mean())
            long, medium, link = kinds[int(c)]
            hide = long and side < LINE_MAX_PARALLEL and bare >= LINE_LONG_BARE
            hide |= int(c) in leaps and side < LINE_LINK_MAX_PARALLEL and bare >= LINE_LEAP_BARE
            mid = slice(len(q) // 4, len(q) - len(q) // 4)
            if int(c) in leaps and not hide and bare >= LINE_LONG_BARE:
                # Las puntas entran en los dos objetos: decide la mitad central.
                hide = float(parallel[mid].any(axis=1).mean()) < LINE_LINK_MAX_PARALLEL
            hide |= medium and side < LINE_MAX_PARALLEL and bare >= LINE_MEDIUM_BARE
            hide |= link and side < LINE_LINK_MAX_PARALLEL and bare >= LINE_LINK_BARE
            if link and not hide and int(c) in knots:
                side = float(parallel[mid].any(axis=1).mean())
                bare = 1.0 - float((other & (dist < LINE_BARE_MM))[mid].any(axis=1).mean())
                hide = side < LINE_MAX_PARALLEL and bare >= LINE_LINK_BARE
            if loose[c] and not hide and side < LINE_LINK_MAX_PARALLEL:
                hide = _loose_end(p0, p1, block, tree, sid, a, z, bool(opens[c]), bool(closes[c]))
            if not hide:
                continue
            out[a : z + 1] = True
            # El resto del hilo, si acaba en una puntada corta que también va al aire.
            for e in (a - 1, z + 1):
                if 0 <= e < n and straight[max(e, a)] and length[e] < mean[c]:
                    s = p0[e] + d[e] * np.linspace(0.1, 0.9, 9)[:, None]
                    dist, nb = tree.query(s, k=24, distance_upper_bound=LINE_BARE_MM)
                    who = sid[np.minimum(nb, sid.size - 1)]
                    touch = np.isfinite(dist) & ((who < min(a, e)) | (who > max(z, e) + 1))
                    out[e] |= float(touch.any(axis=1).mean()) <= 1.0 - LINE_MEDIUM_BARE
    # La primera o la última pasada de un satén puede ir en línea con el hilo: es bordado.
    back = np.zeros(n + 3, bool)
    back[2 : n + 1] = cont[1:] & (np.hypot(*(p1[1:] - p0[:-1]).T) < LINE_ROW_BACK_MM)
    row_after, row_before = back[2 : n + 2] & back[3 : n + 3], back[1 : n + 1] & back[:n]
    return sure | (out & ~((length > LINE_ROW_MM) & (row_after | row_before)))


def _loose_end(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    block: NDArray[np.int64],
    tree: cKDTree,
    sid: NDArray[np.int64],
    a: int,
    z: int,
    opens: bool,
    closes: bool,
) -> bool:
    """La línea `a`–`z` empieza (o acaba) un color con la punta suelta y otro color la cruza."""
    same = block == block[a]
    ends = []
    if opens and not same[:a].any():
        ends.append(p0[a])
    if closes and not same[z + 1 :].any():
        ends.append(p1[z])
    free = False
    for e in ends:
        who = sid[np.asarray(tree.query_ball_point(e, LINE_LOOSE_FREE_MM), np.int64)]
        free |= not bool(((who < a) | (who > z)).any())
    if not free:
        return False
    q = p0[a] + (p1[z] - p0[a]) * np.linspace(0.0, 1.0, 101)[:, None]
    # Puntadas posteriores de otro color cerca de la línea.
    lo_xy, hi_xy = q.min(axis=0) - LINE_BARE_MM, q.max(axis=0) + LINE_BARE_MM
    box = (np.maximum(p0, p1) >= lo_xy).all(axis=1) & (np.minimum(p0, p1) <= hi_xy).all(axis=1)
    ids = np.nonzero(box & ~same & (np.arange(block.size) > z))[0]
    if ids.size == 0:
        return False
    pts, _, _ = _bridge_samples(p0, p1, ids, BRIDGE_TREE_STEP_MM)
    dist, _ = cKDTree(pts).query(q, distance_upper_bound=LINE_BARE_MM)
    covered = np.isfinite(dist)
    if not LINE_LOOSE_COVER[0] <= float(covered.mean()) <= LINE_LOOSE_COVER[1]:
        return False
    edges = np.r_[-1, np.nonzero(covered)[0], covered.size]
    gap = float(np.diff(edges).max() - 1) / covered.size * float(np.hypot(*(p1[z] - p0[a])))
    return gap >= LINE_LOOSE_GAP_MM


def _bridge_samples(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    ids: NDArray[np.int64],
    step: float = BRIDGE_STEP_MM,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]:
    """Puntos cada `step` mm a lo largo de las puntadas `ids`, con su puntada y la distancia
    al inicio."""
    d = p1[ids] - p0[ids]
    length = np.hypot(d[:, 0], d[:, 1])
    count = np.maximum(np.ceil(length / step).astype(np.intp), 1) + 1
    rep = np.repeat(np.arange(ids.size), count)
    first = np.cumsum(count) - count
    t = (np.arange(rep.size) - first[rep]) / (count[rep] - 1)
    return p0[ids][rep] + d[rep] * t[:, None], ids[rep], t * length[rep]


def _near_stitches(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    ids: NDArray[np.int64],
    cand: NDArray[np.int64],
    cell: float = 2.0,
) -> NDArray[np.int64]:
    """Las puntadas de `ids` que pasan cerca (a menos de una celda) de alguna de `cand`."""
    origin = np.minimum(p0[ids].min(axis=0), p1[ids].min(axis=0)) - cell

    def cells(sel: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        # Puntos cada media celda a lo largo de cada puntada, en celdas de la rejilla.
        d = p1[sel] - p0[sel]
        count = np.ceil(np.hypot(d[:, 0], d[:, 1]) / (0.5 * cell)).astype(np.intp) + 1
        rep = np.repeat(np.arange(sel.size), count)
        first = np.cumsum(count) - count
        t = (np.arange(rep.size) - first[rep]) / np.maximum(count[rep] - 1, 1)
        xy = ((p0[sel][rep] + d[rep] * t[:, None] - origin) / cell).astype(np.int64)
        return xy, rep

    xy, _ = cells(cand)
    shape = np.maximum(
        ((np.maximum(p0[ids].max(axis=0), p1[ids].max(axis=0)) - origin) / cell).astype(np.int64)
        + 3,
        1,
    )
    mark = np.zeros((int(shape[0]), int(shape[1])), bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            mark[
                np.clip(xy[:, 0] + dx, 0, shape[0] - 1), np.clip(xy[:, 1] + dy, 0, shape[1] - 1)
            ] = True
    xy, rep = cells(ids)
    hit = mark[np.clip(xy[:, 0], 0, shape[0] - 1), np.clip(xy[:, 1], 0, shape[1] - 1)]
    return ids[np.unique(rep[hit])]


def _bridges(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    idx: NDArray[np.int64],
    block: NDArray[np.int64],
    hidden: NDArray[np.bool_],
) -> NDArray[np.bool_]:
    """Puntadas cortas que saltan de un objeto al siguiente del mismo color sin corte.

    Son la parte a la vista de un conector de pespunte: salen del borde del objeto que acaba y
    entran en el que empieza (que luego las tapa), cruzando un hueco sin hilo de su color. Una
    puntada es un puente si:

    * mide entre `BRIDGE_LEN_MM`, y al menos `BRIDGE_MIN_BARE_MM` (y `BRIDGE_MIN_BARE_FRAC`) de
      ella no queda bajo ninguna otra puntada de su color salvo sus vecinas;
    * su inicio está dentro de lo bordado justo antes y su final dentro de lo bordado justo
      después (un pespunte de detalle no cae dentro de objetos por los dos lados);
    * no es la vuelta de una fila (zigzag, relleno) ni parte de un satén partido: no hay junto a
      ella una puntada paralela con los dos extremos cerca de los suyos.
    """
    n = idx.size
    out = np.zeros(n, bool)
    if n < 5:
        return out
    d = p1 - p0
    length = np.hypot(d[:, 0], d[:, 1])
    cont = np.r_[False, idx[1:] == idx[:-1] + 1]
    lo_len, hi_len = BRIDGE_LEN_MM
    # Descarte rápido de satenes, rellenos y vueltas de fila (ver `_in_pattern`).
    k = np.arange(2, n - 2)
    nxt = cont[k] & cont[k + 1]
    # Vuelta de una fila: la anterior y la siguiente van en sentido opuesto. Si la siguiente es
    # diminuta (menos de `BRIDGE_LEN_MM[0]`), la fila sigue tras ella también hacia atrás.
    k2 = np.minimum(k + 2, n - 1)
    rows = (length[k + 1] >= lo_len) | (_turn_deg(d[k], d[k2]) > 150.0)
    regular = nxt & rows & (_turn_deg(d[k - 1], d[k + 1]) > 150.0)
    zigzag = _zigzag(k, d, cont)
    regular |= _motif(k, d, length, cont, block)
    for o in (k - 2, k + 2):
        t = _turn_deg(d[k], d[o])
        ratio = length[o] / np.maximum(length[k], 1e-9)
        regular |= (
            zigzag
            & (block[o] == block[k])
            & ((t < 25.0) | (t > 155.0))
            & (ratio > 0.67)
            & (ratio < 1.5)
        )
    maybe = np.zeros(n, bool)
    maybe[k] = ~regular & cont[k] & (length[k] >= lo_len) & (length[k] <= hi_len)
    for b in np.unique(block):
        ids = np.nonzero((block == b) & ~hidden)[0]
        single = ids[maybe[ids]]
        if single.size == 0 or ids.size < 5:
            continue
        near = _near_stitches(p0, p1, ids, single)
        pts, sid, _ = _bridge_samples(p0, p1, near, BRIDGE_TREE_STEP_MM)
        tree = cKDTree(pts)
        # Cadenas de hasta `BRIDGE_CHAIN` puntadas seguidas (inicio, final): el conector puede
        # cruzar el hueco en varias puntadas.
        starts, ends = [single], [single]
        cur = single
        for _ in range(BRIDGE_CHAIN - 1):
            nx = cur + 1
            ok_nx = (nx < n) & np.isin(nx, single)
            cur = nx[ok_nx]
            starts.append(starts[-1][ok_nx])
            ends.append(cur)
        s_all, e_all = np.concatenate(starts), np.concatenate(ends)
        span = np.cumsum(np.r_[0.0, length])
        s_all, e_all = (x[span[e_all + 1] - span[s_all] <= hi_len] for x in (s_all, e_all))
        # Primero lo barato: cada extremo dentro de un objeto (antes / después). El final también
        # vale si entra en un traslado que tapa una puntada posterior de su color.
        # Una cadena (más de una puntada) solo cuenta si entra en un traslado: si no, puede ser
        # un pespunte de detalle que va de una línea a otra (una telaraña, un contorno).
        covered = _next_covered(tree, sid, p0, p1, e_all, n)
        inside = _end_inside(tree, sid, p0[s_all], s_all, -1)
        inside &= covered | ((e_all == s_all) & _end_inside(tree, sid, p1[e_all], e_all, +1))
        s_all, e_all = s_all[inside], e_all[inside]
        if s_all.size == 0:
            continue
        cand = np.unique(
            np.concatenate([np.arange(s, e + 1) for s, e in zip(s_all, e_all, strict=True)])
        )
        q, own, along = _bridge_samples(p0, p1, cand)
        inner = (along > BRIDGE_END_SKIP_MM) & (along < length[own] - BRIDGE_END_SKIP_MM)
        q, own = q[inner], own[inner]
        if own.size == 0:
            continue
        # ¿Pasa otra puntada de su color por encima de cada muestra?
        reach = BRIDGE_ROW_MM + 0.5 * BRIDGE_TREE_STEP_MM
        dist, nb = tree.query(q, k=48, distance_upper_bound=reach)
        ok = np.isfinite(dist)
        j = np.where(ok, sid[np.minimum(nb, sid.size - 1)], 0)
        ok &= np.abs(j - own[:, None]) > 1
        a, ab = p0[j], d[j]
        ab2 = np.maximum((ab**2).sum(axis=-1), 1e-12)
        rel = q[:, None, :] - a
        u = (rel * ab).sum(axis=-1) / ab2
        perp = np.abs(rel[..., 0] * ab[..., 1] - rel[..., 1] * ab[..., 0]) / np.sqrt(ab2)
        # Una puntada paralela (fila vecina de un relleno o un satén) cubre hasta `BRIDGE_ROW_MM`.
        cross = np.abs((d[own][:, None, :] * ab).sum(axis=-1))
        cos = cross / np.maximum(length[own][:, None] * np.sqrt(ab2), 1e-12)
        limit = np.where(cos > BRIDGE_PARALLEL_COS, BRIDGE_ROW_MM, CONNECTOR_COVER_MM)
        bare = ~(ok & (u >= 0.0) & (u <= 1.0) & (perp < limit)).any(axis=1)
        n_bare = np.bincount(own, bare, n)
        n_all = np.bincount(own, minlength=n)
        for s, e in zip(s_all, e_all, strict=True):
            nb = float(n_bare[s : e + 1].sum())
            frac = nb / max(float(n_all[s : e + 1].sum()), 1.0)
            if nb * BRIDGE_STEP_MM < BRIDGE_MIN_BARE_MM or frac < BRIDGE_MIN_BARE_FRAC:
                continue
            if not any(
                _in_pattern(int(c), p0, p1, d, length, cont, block) for c in range(s, e + 1)
            ):
                out[s : e + 1] = True
        found = ids[out[ids]]
        out[found[_twins(d[found])]] = False
    return out


def _twins(d: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Puntadas que tienen al menos otras `TWIN_COUNT - 1` iguales (sin mirar el sentido)."""
    if d.shape[0] < TWIN_COUNT:
        return np.zeros(d.shape[0], bool)
    tree = cKDTree(np.concatenate([d, -d]))
    count = tree.query_ball_point(d, TWIN_TOL_MM, return_length=True)
    return np.asarray(count >= TWIN_COUNT)


def _next_covered(
    tree: cKDTree,
    sid: NDArray[np.int64],
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    cand: NDArray[np.int64],
    n: int,
) -> NDArray[np.bool_]:
    """La puntada que sigue a cada candidata empieza bajo puntadas posteriores de su color.

    Es un traslado por debajo de un objeto que se borda después (sin límite de distancia en el
    orden) y lo cruza: se comprueban `BRIDGE_NEXT_MM` de su comienzo. Hace falta que la
    puntada siguiente mida eso y que la tapen dos puntadas distintas.
    """
    out = np.zeros(cand.size, bool)
    nxt = np.minimum(cand + 1, n - 1)
    d_all = p1[nxt] - p0[nxt]
    # El traslado sigue al menos `BRIDGE_NEXT_MM` (no un remate ni el cruce de dos líneas).
    ok = (cand + 1 < n) & (np.hypot(d_all[:, 0], d_all[:, 1]) >= BRIDGE_NEXT_MM)
    if not ok.any():
        return out
    j = nxt[ok]
    d = d_all[ok]
    length = np.hypot(d[:, 0], d[:, 1])
    ts = np.asarray([0.25, 0.5, 0.75, 1.0])
    reach = np.full(length.shape, BRIDGE_NEXT_MM)
    pts = p0[j][:, None, :] + d[:, None, :] * (reach / length)[:, None, None] * ts[None, :, None]
    dist, nb = tree.query(pts.reshape(-1, 2), k=24, distance_upper_bound=CONNECTOR_COVER_MM)
    who = np.where(np.isfinite(dist), sid[np.minimum(nb, sid.size - 1)], -1)
    # Solo cuentan las puntadas que la cruzan (relleno o satén por encima). Una paralela es el
    # mismo pespunte que vuelve sobre sí mismo, como en los contornos de doble pasada.
    dj = np.repeat(d / length[:, None], ts.size, axis=0)
    dw = p1[who] - p0[who]
    cos = np.abs((dw * dj[:, None, :]).sum(axis=-1)) / np.maximum(
        np.hypot(dw[..., 0], dw[..., 1]), 1e-9
    )
    later = (who > np.repeat(j, ts.size)[:, None] + 1) & (cos < BRIDGE_PARALLEL_COS)
    covered = later.any(axis=1).reshape(-1, ts.size).all(axis=1)
    # Lo tapan al menos dos puntadas distintas (un relleno o un satén, no una sola línea).
    first = np.where(later, who, -1).max(axis=1).reshape(-1, ts.size)
    distinct = np.array([np.unique(r[r >= 0]).size >= 2 for r in first], bool)
    out[ok] = covered & distinct
    return out


def _buried_travel(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    idx: NDArray[np.int64],
    block: NDArray[np.int64],
    hidden: NDArray[np.bool_],
) -> NDArray[np.bool_]:
    """Traslados entre dos objetos del mismo color que pasan por debajo de lo que se borda
    después.

    Al acabar un satén o un relleno la máquina va al comienzo del objeto siguiente con unas
    pocas puntadas de pespunte (`BURIED_RUN_MM` como mucho) que quedan debajo de ese objeto. En
    la máquina no se ven, pero aquí se pintan bajo el satén y el relieve dibuja una línea; y el
    trocito que cruza el hueco entre letras queda al aire. Se ocultan las puntadas del tramo
    que tapan puntadas posteriores de su color que las cruzan o son filas de satén; si lo que
    queda al aire mide como mucho `BURIED_STUB_MM`, también.
    """
    n = idx.size
    out = np.zeros(n, bool)
    if n < 5:
        return out
    d = p1 - p0
    length = np.hypot(d[:, 0], d[:, 1])
    unit = d / np.maximum(length, 1e-9)[:, None]
    cont = np.r_[False, idx[1:] == idx[:-1] + 1]
    back = cont[1:] & (_turn_deg(d[:-1], d[1:]) > BRIDGE_REVERSE_DEG)
    rev_in = np.r_[False, back]
    rev_out = np.r_[back, False]
    rev = rev_in | rev_out
    # Fila de un zigzag: vuelve hacia atrás al entrar y al salir.
    row = rev_in & rev_out
    # Tramos: puntadas seguidas que no vuelven hacia atrás, entre dos zigzags.
    starts = np.nonzero(np.r_[False, ~rev[1:] & cont[1:] & rev[:-1]])[0]
    stops = np.nonzero(rev | ~cont)[0]
    if starts.size == 0 or stops.size == 0:
        return out
    pos = np.searchsorted(stops, starts + 1)
    valid = pos < stops.size
    starts, stop = starts[valid], stops[pos[valid]]
    ends = stop - 1
    cum = np.r_[0.0, np.cumsum(length)]
    valid = rev[stop] & cont[stop] & (cum[ends + 1] - cum[starts] <= BURIED_RUN_MM)
    starts, ends = starts[valid], ends[valid]
    if starts.size == 0:
        return out
    member = np.repeat(np.arange(starts.size), ends - starts + 1)
    cand = np.concatenate([np.arange(a, b + 1) for a, b in zip(starts, ends, strict=True)])
    covered = np.zeros(cand.size, bool)
    for b in np.unique(block[cand]):
        sel = np.nonzero(block[cand] == b)[0]
        ids = np.nonzero((block == b) & ~hidden)[0]
        if ids.size == 0:
            continue
        pts, sid, _ = _bridge_samples(p0, p1, ids, BRIDGE_TREE_STEP_MM)
        tree = cKDTree(pts)
        q, own, _ = _bridge_samples(p0, p1, cand[sel], BURIED_STEP_MM)
        dist, nb = tree.query(q, k=BURIED_NEIGHBOURS, distance_upper_bound=BURIED_COVER_MM)
        found = np.isfinite(dist)
        who = sid[np.minimum(nb, sid.size - 1)]
        # Posición de cada muestra en `cand` (las candidatas de un bloque van en orden).
        local = np.searchsorted(cand[sel], own)
        run_end = ends[member[sel[local]]]
        cos = np.abs((unit[who] * unit[own][:, None, :]).sum(axis=-1))
        over = found & (who > run_end[:, None] + 1) & (row[who] | (cos < BRIDGE_PARALLEL_COS))
        hit = over.any(axis=1)
        frac = np.bincount(local, hit, sel.size) / np.maximum(np.bincount(local, None, sel.size), 1)
        covered[sel] = frac >= BURIED_FRACTION
    hid_mm = np.bincount(member, length[cand] * covered, starts.size)
    bare_mm = np.bincount(member, length[cand] * ~covered, starts.size)
    whole = (hid_mm >= BURIED_MIN_MM) & (bare_mm <= BURIED_STUB_MM)
    out[cand[covered | whole[member]]] = True
    out[_hole_fillers(p0, p1, block, hidden | out, np.nonzero(out)[0])] = False
    return out


def _hole_fillers(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    block: NDArray[np.int64],
    hidden: NDArray[np.bool_],
    ids: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Puntadas `ids` que, si se quitan, abren un agujero pequeño rodeado por su propio color.

    Se vería lo que hay debajo como un punto claro en medio de un relleno. El hueco entre dos
    letras no es un agujero: a lo largo de él no hay hilo de su color.
    """
    keep: list[NDArray[np.int64]] = []
    angle = np.arange(8) * math.pi / 4.0
    radii = np.arange(BURIED_HOLE_MM, BURIED_RING_MM + 1e-6, 0.1)
    ring = radii[None, :, None] * np.c_[np.cos(angle), np.sin(angle)][:, None, :]
    for b in np.unique(block[ids]):
        mine = ids[block[ids] == b]
        rest = np.nonzero((block == b) & ~hidden)[0]
        if rest.size == 0:
            continue
        pts, _, _ = _bridge_samples(p0, p1, rest, BURIED_STEP_MM)
        tree = cKDTree(pts)
        q, own, _ = _bridge_samples(p0, p1, mine, BURIED_STEP_MM)
        dist, _ = tree.query(q, distance_upper_bound=BURIED_HOLE_MM)
        bare = ~np.isfinite(dist)
        q, own = q[bare], own[bare]
        if q.shape[0] == 0:
            continue
        around, _ = tree.query(q[:, None, None, :] + ring, distance_upper_bound=BURIED_RING_TOL_MM)
        closed = np.isfinite(around).any(axis=2).all(axis=1)
        keep.append(np.unique(own[closed]))
    return np.concatenate(keep) if keep else np.zeros(0, np.int64)


def _motif(
    k: NDArray[np.int64],
    d: NDArray[np.float64],
    length: NDArray[np.float64],
    cont: NDArray[np.bool_],
    block: NDArray[np.int64],
) -> NDArray[np.bool_]:
    """Las puntadas `k` son parte de un motivo que se repite: un borde en zigzag abierto o doble,
    una celosía, un punto decorativo.

    La puntada, la anterior y la siguiente aparecen iguales (dirección y longitud parecidas) otras
    dos veces a intervalos regulares, sin cortes entre medias: antes y después o, en los extremos
    del motivo, dos veces en el mismo lado. Un conector es único: lo que lo rodea no se repite.
    """
    n = length.size
    out = np.zeros(k.size, bool)
    # Cortes acumulados: dos puntadas están en el mismo tramo si no hay cortes entre ellas.
    run = np.cumsum(~cont)
    unit = d / np.maximum(length, 1e-9)[:, None]
    cos_min = math.cos(math.radians(MOTIF_TURN_DEG))

    def alike(a: NDArray[np.int64], b: NDArray[np.int64]) -> NDArray[np.bool_]:
        short = np.minimum(length[a], length[b])
        close = short >= MOTIF_LENGTH_RATIO * np.maximum(length[a], length[b])
        return np.asarray(close & ((unit[a] * unit[b]).sum(axis=1) > cos_min))

    for period in MOTIF_PERIODS:
        copies: dict[int, NDArray[np.bool_]] = {}
        for shift in (-2 * period, -period, period, 2 * period):
            lo, hi = np.minimum(k, k + shift) - 1, np.maximum(k, k + shift) + 1
            same = (lo >= 0) & (hi < n)
            lo, hi = np.maximum(lo, 0), np.minimum(hi, n - 1)
            same &= (run[lo] == run[hi]) & (block[lo] == block[hi])
            for step in (-1, 0, 1):
                a = np.clip(k + step, 0, n - 1)
                same &= alike(a, np.clip(a + shift, 0, n - 1))
            copies[shift] = same
        before, after = copies[-period], copies[period]
        out |= (before & after) | (before & copies[-2 * period]) | (after & copies[2 * period])
    return out


def _zigzag(
    k: NDArray[np.int64], d: NDArray[np.float64], cont: NDArray[np.bool_]
) -> NDArray[np.bool_]:
    """Las puntadas `k` siguen el vaivén de una fila: la anterior o la siguiente vuelve hacia
    atrás (giro de más de `BRIDGE_REVERSE_DEG`) y ninguna de las dos sigue en línea recta (menos
    de `BRIDGE_COLLINEAR_DEG`).

    En un satén o un relleno en zigzag cada puntada vuelve hacia atrás. La que sale del último
    pase hacia el objeto siguiente (recta o girando poco) ya no es del satén, aunque sea
    paralela y de longitud parecida a sus filas.
    """
    n = d.shape[0]
    prev = np.clip(k - 1, 0, n - 1)
    nxt = np.clip(k + 1, 0, n - 1)
    has_in = cont[k] & (k > 0)
    has_out = cont[nxt] & (k < n - 1)
    t_in = _turn_deg(d[prev], d[k])
    t_out = _turn_deg(d[k], d[nxt])
    straight = (has_in & (t_in < BRIDGE_COLLINEAR_DEG)) | (has_out & (t_out < BRIDGE_COLLINEAR_DEG))
    reverse = (has_in & (t_in > BRIDGE_REVERSE_DEG)) | (has_out & (t_out > BRIDGE_REVERSE_DEG))
    return np.asarray(reverse & ~straight)


def _end_inside(
    tree: cKDTree,
    sid: NDArray[np.int64],
    point: NDArray[np.float64],
    cand: NDArray[np.int64],
    side: int,
) -> NDArray[np.bool_]:
    """Al menos `BRIDGE_END_STITCHES` puntadas distintas, bordadas después (`side = +1`) o
    antes (`-1`) de cada candidata y a menos de `BRIDGE_WINDOW` de ella, pasan cerca del punto."""
    dist, nb = tree.query(point, k=24, distance_upper_bound=BRIDGE_SEARCH_MM)
    j = np.where(np.isfinite(dist), sid[np.minimum(nb, sid.size - 1)], -1)
    gap = (j - cand[:, None]) * side
    j = np.where((gap > 1) & (gap <= BRIDGE_WINDOW) & (j >= 0), j, -1)
    j.sort(axis=1)
    distinct = (j >= 0) & np.r_["1", np.ones((j.shape[0], 1), bool), j[:, 1:] != j[:, :-1]]
    return np.asarray(distinct.sum(axis=1) >= BRIDGE_END_STITCHES)


def _in_pattern(
    c: int,
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    d: NDArray[np.float64],
    length: NDArray[np.float64],
    cont: NDArray[np.bool_],
    block: NDArray[np.int64],
) -> bool:
    """La puntada `c` forma parte de un satén, un relleno o un zigzag."""
    n = length.size

    def turn(i: int, k: int) -> float:
        return float(_turn_deg(d[i : i + 1], d[k : k + 1])[0])

    # Vuelta de una fila: la anterior y la siguiente van en sentido opuesto. Si la siguiente es
    # diminuta (como el remate que sigue a un conector), la fila sigue tras ella hacia atrás.
    if (
        0 < c < n - 2
        and cont[c]
        and cont[c + 1]
        and (length[c + 1] >= BRIDGE_LEN_MM[0] or turn(c, c + 2) > 150.0)
        and turn(c - 1, c + 1) > 150.0
    ):
        return True
    zigzag = bool(_zigzag(np.asarray([c], np.int64), d, cont)[0]) if 0 < c < n - 1 else True
    for o in (c - 2, c + 2):
        if zigzag and 0 <= o < n and block[o] == block[c]:
            t = turn(c, o)
            if (t < 25.0 or t > 155.0) and 0.67 < length[o] / length[c] < 1.5:
                return True
    # Satén partido en tramos rectos: la línea que forma con sus vecinas alineadas tiene al lado
    # una puntada con los dos extremos cerca de los suyos.
    lo = hi = c
    while c - lo < 3 and lo > 0 and cont[lo] and turn(lo - 1, lo) < BRIDGE_COLLINEAR_DEG:
        lo -= 1
    while hi - c < 3 and hi + 1 < n and cont[hi + 1] and turn(hi, hi + 1) < BRIDGE_COLLINEAR_DEG:
        hi += 1
    first, last = p0[lo], p1[hi]

    def matches(others: tuple[int, ...]) -> tuple[float, bool]:
        """Extremo más cercano de las que se parecen y si alguna no es fila de un zigzag."""
        best, line = math.inf, False
        for o in others:
            if 0 <= o < n and block[o] == block[c]:
                a = (np.hypot(*(p0[o] - first)), np.hypot(*(p1[o] - last)))
                b = (np.hypot(*(p0[o] - last)), np.hypot(*(p1[o] - first)))
                ends = a if max(a) <= max(b) else b
                if max(ends) < BRIDGE_MATCH_MM:
                    best = min(best, float(min(ends)))
                    line |= not (
                        0 < o < n - 1 and bool(_zigzag(np.asarray([o], np.int64), d, cont)[0])
                    )
        return best, line

    before, line_b = matches((lo - 3, lo - 2, lo - 1))
    after, line_a = matches((hi + 1, hi + 2, hi + 3))
    # Una puntada suelta que solo se parece de lejos a las filas de un zigzag de un lado es la
    # que entra en él (o sale de él). Una fila de verdad tiene filas a los dos lados o, si es la
    # primera o la última, al menos un extremo a una pasada de la fila vecina (`BRIDGE_ROW_MM`).
    # Si se parece a un pespunte (la vuelta de un contorno de doble pasada), basta un lado.
    if lo == hi and not (line_b or line_a):
        both = before < math.inf and after < math.inf
        return both or min(before, after) < BRIDGE_ROW_MM
    return min(before, after) < math.inf


def _travel_mask(
    idx: NDArray[np.int64],
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    auto_trim_mm: float,
) -> NDArray[np.bool_]:
    """Segmentos que son hilos de traslado entre objetos y no deben dibujarse.

    Las máquinas y los simuladores cortan estos hilos (corte automático) aunque el
    archivo no traiga TRIM. Un traslado empieza tras un remate de cierre: dos o más
    puntadas `< LOCK_MAX_MM` que van y vuelven, después de al menos `LOCK_MIN_RUN`
    puntadas seguidas. Sigue, sin corte, con puntadas de `≥ TRAVEL_MIN_STITCH_MM` hasta
    la primera más corta (el comienzo del objeto siguiente). Si el traslado recorre al
    menos `auto_trim_mm`, se ocultan las puntadas que cruzan tela vacía
    (`_bare_fraction ≥ TRAVEL_BARE_FRACTION`); las que van por dentro de otro objeto
    quedan tapadas por su relleno y se conservan.

    No se ocultan puntadas largas sueltas sin remate: en las referencias de Wilcom esas
    puntadas sí se dibujan.
    """
    n = idx.size
    hide = np.zeros(n, bool)
    if auto_trim_mm <= 0.0 or n < 3:
        return hide
    d = p1 - p0
    length = np.hypot(d[:, 0], d[:, 1])
    contiguous = np.r_[False, idx[1:] == idx[:-1] + 1]
    run = np.zeros(n, np.int64)  # segmentos seguidos sin corte que acaban en k
    for k in range(1, n):
        run[k] = run[k - 1] + 1 if contiguous[k] else 0

    candidates: list[int] = []
    k = 0
    while k < n:
        # ¿Acaba en k un remate? Retrocede por los segmentos cortos contiguos.
        j = k
        while j >= 0 and length[j] < LOCK_MAX_MM and (j == k or contiguous[j + 1]):
            j -= 1
        n_lock = k - j
        if n_lock >= 2 and run[k] >= LOCK_MIN_RUN + n_lock:
            net = float(np.hypot(*(p1[k] - p0[j + 1])))
            if net < 0.5 * float(length[j + 1 : k + 1].sum()):
                m = k + 1
                while m < n and contiguous[m] and length[m] >= TRAVEL_MIN_STITCH_MM:
                    m += 1
                if m > k + 1 and float(length[k + 1 : m].sum()) >= auto_trim_mm:
                    candidates.extend(range(k + 1, m))
                    k = m
                    continue
        k += 1

    # Del traslado solo se ve lo que cruza tela vacía; el resto queda bajo el relleno
    # del objeto siguiente y se conserva.
    if candidates:
        cand = np.asarray(candidates, np.intp)
        hide[cand] = _bare_fraction(p0, p1, cand) >= TRAVEL_BARE_FRACTION
    return hide


def extract_stitches(
    pattern: Any,
    *,
    colors: tuple[str, ...] | None = None,
    has_color: bool = True,
    flip_y: bool = False,
    auto_trim_mm: float = DEFAULT_AUTO_TRIM_MM,
    show_travel: bool = False,
) -> StitchData:
    """Convierte un `EmbPattern` en segmentos visibles.

    Un segmento existe solo entre dos STITCH consecutivos sin JUMP, TRIM,
    COLOR_CHANGE, STOP ni END entre medias; el primer STITCH tras un salto o
    corte no se une al punto anterior.

    * Las puntadas largas guardadas como «corte + salto» se recuperan siempre
      (`_restore_long_stitches`).
    * Salvo con `show_travel` (modo de visualización), se ocultan los hilos de traslado:
      el que sale de un remate y cruza tela vacía (`_travel_mask`, umbral `auto_trim_mm`;
      0 lo desactiva), la cola de un traslado tras un salto (`_jump_tails`) y las
      conexiones entre objetos del mismo color guardadas como una puntada larga
      (`_connectors`), los hilos largos y rectos entre objetos (`_long_travel`), los puentes
      cortos de letra a letra (`_bridges`) y los traslados que otro objeto tapa después
      (`_buried_travel`).

    Ocultar es solo no dibujar: ni el archivo ni `pattern` se modifican.
    """
    raw = np.asarray(pattern.stitches, dtype=np.float64).reshape(-1, 3)
    if raw.shape[0] == 0:
        raise EmbroideryError("El diseño no contiene puntadas.")
    cmd = raw[:, 2].astype(np.int64) & pyembroidery.COMMAND_MASK
    xy = raw[:, :2] / UNITS_PER_MM
    cmd, drop = _restore_long_stitches(cmd, xy)
    if drop.any():
        cmd, xy = cmd[~drop], xy[~drop]

    is_stitch = cmd == pyembroidery.STITCH
    # Bloque de color de cada comando: número de COLOR_CHANGE anteriores.
    block = np.cumsum(cmd == pyembroidery.COLOR_CHANGE)
    # Un segmento i-1 -> i es visible si ambos comandos son STITCH. Cualquier
    # comando no-STITCH entre medias rompe la adyacencia, y eso incluye todos
    # los de _BREAK_COMMANDS (y también SEQUIN, etc., que no dibujan hilo).
    visible = is_stitch[1:] & is_stitch[:-1]
    idx = np.nonzero(visible)[0] + 1
    p0 = xy[idx - 1]
    p1 = xy[idx]
    length = np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1])
    keep = length >= MIN_SEGMENT_MM
    idx, p0, p1 = idx[keep], p0[keep], p1[keep]
    if idx.size and not show_travel:
        travel = _travel_mask(idx, p0, p1, auto_trim_mm) | _jump_tails(cmd, xy, idx)
        travel |= _connectors(p0, p1, idx, block[idx])
        travel |= _long_travel(p0, p1, idx, block[idx], travel)
        # En punto de cruz cada brazo parece un puente: ahí no se buscan.
        cross = np.isin(block[idx], _cross_stitch_blocks(p0, p1, block[idx]))
        travel |= _bridges(p0, p1, idx, block[idx], travel | cross) & ~cross
        travel |= _buried_travel(p0, p1, idx, block[idx], travel)
        idx, p0, p1 = idx[~travel], p0[~travel], p1[~travel]
    if idx.size == 0:
        raise EmbroideryError("El diseño no tiene puntadas visibles (solo saltos o cortes).")

    if flip_y:
        p0 = p0 * np.array([1.0, -1.0])
        p1 = p1 * np.array([1.0, -1.0])

    turn = _turn_factors(idx, p0, p1)
    thread_index = block[idx].astype(np.int32)
    n_blocks = int(block.max()) + 1
    palette = _resolve_palette(pattern, n_blocks, colors, has_color)
    color = srgb_to_linear(palette)[thread_index]
    return StitchData(
        p0=p0.astype(np.float32),
        p1=p1.astype(np.float32),
        color=color.astype(np.float32),
        order=np.arange(idx.size, dtype=np.int32),
        thread_index=thread_index,
        palette_srgb=palette,
        turn=turn,
    )


def jump_segments(pattern: Any, *, flip_y: bool = False) -> NDArray[np.float32]:
    """Saltos del diseño como segmentos `(x0, y0, x1, y1)` en mm, para el modo de visualización.

    Las puntadas largas que `_restore_long_stitches` recupera no cuentan como saltos.
    """
    raw = np.asarray(pattern.stitches, dtype=np.float64).reshape(-1, 3)
    if raw.shape[0] < 2:
        return np.zeros((0, 4), np.float32)
    cmd = raw[:, 2].astype(np.int64) & pyembroidery.COMMAND_MASK
    xy = raw[:, :2] / UNITS_PER_MM
    cmd, drop = _restore_long_stitches(cmd, xy)
    cmd, xy = cmd[~drop], xy[~drop]
    j = np.nonzero(cmd[1:] == pyembroidery.JUMP)[0] + 1
    seg = np.concatenate([xy[j - 1], xy[j]], axis=1)
    seg = seg[np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]) >= MIN_SEGMENT_MM]
    if flip_y:
        seg[:, [1, 3]] *= -1.0
    return seg.astype(np.float32)


def pec_palette(path: str | Path) -> tuple[str, ...] | None:
    """Colores de la paleta Brother (bloque PEC) de un archivo PES, o None.

    Un PES guarda dos colores por bloque: el RGB de su lista de hilos y el índice de la
    paleta fija de 64 colores de Brother en el bloque PEC (offset en los bytes 8–11; en
    PEC + 48 el número de colores − 1 y a continuación los índices).
    """
    if Path(path).suffix.lower() != ".pes":
        return None
    try:
        from pyembroidery.EmbThreadPec import get_thread_set

        data = Path(path).read_bytes()
        pec = int.from_bytes(data[8:12], "little")
        count = data[pec + 48] + 1
        indices = data[pec + 49 : pec + 49 + count]
        table = get_thread_set()
        if len(indices) != count or any(i >= len(table) for i in indices):
            return None
        return tuple(f"#{table[i].color & 0xFFFFFF:06x}" for i in indices)
    except (OSError, IndexError, ImportError):
        return None


def resolve_colors(
    path: str | Path,
    pattern: Any,
    colors: tuple[str, ...] | None,
    palette: str = "file",
) -> tuple[str, ...] | None:
    """Paleta a usar para un archivo: `colors` si se da; si no, según `palette`.

    * `file` (por defecto): el RGB de la lista de hilos del archivo (devuelve None).
    * `pec`: la paleta Brother del bloque PEC (solo PES).

    No hay elección automática: en las referencias de Wilcom, PES con el mismo formato
    y sin nombres de hilo se pintan unas veces con el RGB del archivo y otras con la
    paleta Brother, así que la regla no se puede deducir del archivo. El RGB del archivo
    acierta en la mayoría; `pec` queda para los PES cuyo RGB no cuadra.
    """
    del pattern  # reservado: la elección no depende del contenido
    if palette not in PALETTE_SOURCES:
        raise EmbroideryError(f"--palette debe ser uno de {', '.join(PALETTE_SOURCES)}.")
    if colors or palette == "file":
        return colors
    return pec_palette(path)


def load_stitches(
    path: str | Path,
    *,
    colors: tuple[str, ...] | None = None,
    flip_y: bool = False,
    auto_trim_mm: float = DEFAULT_AUTO_TRIM_MM,
    palette: str = "file",
    show_travel: bool = False,
) -> StitchData:
    """Lee un archivo y devuelve sus segmentos visibles (colores según `resolve_colors`)."""
    pattern = read_pattern(path)
    has_color = Path(path).suffix.lower() not in COLORLESS_EXTENSIONS
    return extract_stitches(
        pattern,
        colors=resolve_colors(path, pattern, colors, palette),
        has_color=has_color,
        flip_y=flip_y,
        auto_trim_mm=auto_trim_mm,
        show_travel=show_travel,
    )


__all__ = [
    "DEFAULT_PALETTE",
    "SUPPORTED_EXTENSIONS",
    "StitchData",
    "extract_stitches",
    "jump_segments",
    "load_stitches",
    "pec_palette",
    "resolve_colors",
    "read_pattern",
]
