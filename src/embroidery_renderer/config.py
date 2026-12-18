"""Única fuente de verdad de los parámetros de render.

El CLI, la API (`render_file(**options)`) y los presets TOML se derivan del
dataclass :class:`RenderOptions`: cada campo declara su ayuda y si se expone
como flag, de modo que añadir un parámetro aquí lo publica en los tres sitios.
"""

from __future__ import annotations

import dataclasses
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - solo Python 3.10
    import tomli as tomllib


# Hilos de traslado más largos que esto (mm) se ocultan si van sobre tela vacía.
DEFAULT_AUTO_TRIM_MM = 2.5


class EmbroideryError(Exception):
    """Error de usuario: formato no soportado, archivo vacío, opciones inválidas..."""


def _opt(default: Any, help_text: str, *, kind: type = float, cli: bool = True) -> Any:
    """Declara un campo de `RenderOptions` con su ayuda y su tipo de CLI."""
    return field(default=default, metadata={"help": help_text, "kind": kind, "cli": cli})


@dataclass
class RenderOptions:
    """Parámetros del render. Los valores por defecto son los calibrados (ver CALIBRATION.md)."""

    # --- Escala -----------------------------------------------------------------
    width: int | None = _opt(
        None, "Ancho final en px (bbox del diseño + padding). Por defecto 1200.", kind=int
    )
    px_per_mm: float | None = _opt(None, "Escala final en px/mm (alternativa a --width).")
    padding: float = _opt(2.0, "Margen alrededor del diseño, en mm.")
    supersample: int = _opt(2, "Factor de resolución interna (1 a 4).", kind=int)

    # --- Hilo -------------------------------------------------------------------
    thread_width: float = _opt(0.45, "Ancho del hilo en mm.")
    thread_height: float = _opt(
        0.5, "Altura del hilo relativa a su ancho (0.5 = sección circular).", cli=False
    )
    twist_freq: float = _opt(1.5, "Vueltas de torsión por mm.")
    twist_depth: float = _opt(0.08, "Amplitud de la torsión, en radianes.")
    twist_angle: float = _opt(30.0, "Ángulo de la torsión respecto al eje, en grados.", cli=False)
    packing: float = _opt(
        0.84, "Empaquetado de hilos solapados: 0 = cilindros, 1 = lomo visible.", cli=False
    )
    thread_noise: float = _opt(
        0.25, "Variación aleatoria de brillo por puntada y por fibra (0 a 1).", cli=False
    )
    groove: float = _opt(0.3, "Oscurecimiento del surco entre hilos vecinos (0 a 1).")
    needle_dip: float = _opt(
        0.5, "Hueco oscuro en los puntos de aguja de puntadas que siguen rectas (0 a 1)."
    )
    fill_bead: float = _opt(
        0.12, "Brillo en el centro de cada puntada de relleno (0 a 0.5).", cli=False
    )
    twist_groove: float = _opt(0.6, "Oscurecimiento de las estrías de torsión del hilo (0 a 1).")

    # --- Material ---------------------------------------------------------------
    shininess: float = _opt(0.17, "Intensidad del especular.")
    highlight_shoulder: float = _opt(
        0.62,
        "Luz lineal a partir de la cual se comprimen las altas luces (1 = recorte duro).",
        cli=False,
    )
    gloss: float = _opt(8.0, "Exponente del lóbulo especular primario.")
    spec_across: float = _opt(
        1.8, "Exponente de (N·H) que concentra el brillo en el lomo del hilo.", cli=False
    )
    spec_white: float = _opt(0.55, "Peso del lóbulo especular primario (blanco).", cli=False)
    spec_tinted: float = _opt(3.2, "Peso del lóbulo secundario (teñido).", cli=False)
    ambient: float = _opt(0.24, "Luz ambiente.", cli=False)
    diffuse: float = _opt(1.03, "Coeficiente difuso k_d.", cli=False)
    wrap: float = _opt(0.32, "Envoltura del Lambert (translucidez de la fibra).", cli=False)

    # --- Oclusión y sombras -----------------------------------------------------
    ao_strength: float = _opt(0.62, "Intensidad de la oclusión ambiental.")
    shadow_strength: float = _opt(0.955, "Intensidad de la autosombra del relieve.")
    turn_shadow: float = _opt(
        0.45, "Oscurecimiento del extremo donde el hilo invierte el sentido (satén).", cli=False
    )
    shadow_softness: float = _opt(0.907, "Suavizado de las sombras (1 = un ancho de hilo).")
    drop_shadow: float = _opt(
        0.0, "Opacidad de la sombra proyectada sobre el fondo (× shadow-strength).", cli=False
    )

    # --- Luz --------------------------------------------------------------------
    light_angle: float = _opt(61.0, "Azimut de la luz en grados (135 = arriba a la izquierda).")
    light_elevation: float = _opt(43.44, "Elevación de la luz en grados.")

    # --- Relieve ----------------------------------------------------------------
    compress: float = _opt(0.6, "Aplastamiento del hilo inferior al apilar.", cli=False)
    max_height: float = _opt(1.2, "Altura máxima acumulada, en mm.", cli=False)
    taper_length: float = _opt(0.563, "Longitud del hundimiento en cada extremo, mm.", cli=False)
    loft: float = _opt(
        0.65, "Arqueo de la puntada: elevación del centro respecto a los extremos, mm.", cli=False
    )
    loft_shape: float = _opt(
        1.639, "Exponente q del arco sin(π·u/L)^q (1 = arco, 2 = extremos planos).", cli=False
    )
    relief_strength: float = _opt(0.979, "Peso del gradiente Sobel del relieve.", cli=False)

    # --- Fondo y colores --------------------------------------------------------
    bg: str = _opt("transparent", "Fondo: transparent, #RRGGBB o fabric.", kind=str)
    fabric_color: str = _opt("#d9d4c7", "Color de la tela procedural.", kind=str)
    colors: tuple[str, ...] | None = _opt(
        None, 'Paleta que sustituye a la del archivo: "#RRGGBB,#RRGGBB,...".', kind=str
    )
    palette: str = _opt(
        "file",
        "Colores de un PES: file (RGB de sus hilos) o pec (paleta Brother del bloque PEC).",
        kind=str,
    )
    auto_trim_mm: float = _opt(
        DEFAULT_AUTO_TRIM_MM,
        "Oculta hilos de traslado entre objetos de al menos estos mm sobre tela vacía (0 = no).",
    )
    show_travel: bool = _opt(
        False,
        "Muestra los hilos de traslado y las colas de los saltos (modo de visualización).",
        kind=bool,
    )
    flip_y: bool = _opt(False, "Invierte el eje Y del diseño.", kind=bool, cli=False)

    # --- Varios -----------------------------------------------------------------
    seed: int = _opt(0, "Semilla de todo el ruido procedural.", kind=int)
    debug_buffers: str | None = _opt(
        None, "Carpeta donde guardar los buffers intermedios como PNG.", kind=str
    )

    def validate(self) -> None:
        """Comprueba rangos y lanza `EmbroideryError` con un mensaje claro."""
        if not 1 <= int(self.supersample) <= 4:
            raise EmbroideryError("--supersample debe estar entre 1 y 4.")
        if self.width is not None and self.width < 16:
            raise EmbroideryError("--width debe ser de al menos 16 px.")
        if self.px_per_mm is not None and self.px_per_mm <= 0:
            raise EmbroideryError("--px-per-mm debe ser mayor que 0.")
        if self.width is not None and self.px_per_mm is not None:
            raise EmbroideryError("Usa --width o --px-per-mm, no los dos a la vez.")
        if self.thread_width <= 0:
            raise EmbroideryError("--thread-width debe ser mayor que 0.")
        if not all(0.0 <= x <= 1.0 for x in (self.groove, self.twist_groove, self.needle_dip)):
            raise EmbroideryError(
                "--groove, --twist-groove y --needle-dip deben estar entre 0 y 1."
            )
        if not 0.3 <= self.highlight_shoulder <= 1.0:
            raise EmbroideryError("highlight_shoulder debe estar entre 0.3 y 1.")
        if self.palette not in ("file", "pec"):
            raise EmbroideryError("--palette debe ser file o pec.")
        if self.auto_trim_mm < 0:
            raise EmbroideryError("--auto-trim-mm no puede ser negativo.")
        if not 0.0 <= self.fill_bead <= 0.5:
            raise EmbroideryError("fill_bead debe estar entre 0 y 0.5.")
        if self.padding < 0:
            raise EmbroideryError("--padding no puede ser negativo.")
        if not 1.0 <= self.light_elevation <= 90.0:
            raise EmbroideryError("--light-elevation debe estar entre 1 y 90 grados.")
        if self.bg not in ("transparent", "fabric"):
            parse_hex_color(self.bg)
        parse_hex_color(self.fabric_color)
        for c in self.colors or ():
            parse_hex_color(c)

    def replace(self, **changes: Any) -> RenderOptions:
        """Copia con cambios (los valores se convierten al tipo del campo)."""
        return dataclasses.replace(self, **coerce_options(changes))

    def to_dict(self) -> dict[str, Any]:
        """Diccionario plano, serializable a TOML."""
        return dataclasses.asdict(self)


def option_fields() -> list[dataclasses.Field[Any]]:
    """Campos de `RenderOptions` en orden de declaración."""
    return list(dataclasses.fields(RenderOptions))


def parse_hex_color(text: str) -> tuple[float, float, float]:
    """Convierte `#RRGGBB` en un triplete sRGB en [0, 1]."""
    s = text.strip().lstrip("#")
    if len(s) != 6:
        raise EmbroideryError(f"Color no válido: {text!r} (se espera #RRGGBB).")
    try:
        value = int(s, 16)
    except ValueError as exc:
        raise EmbroideryError(f"Color no válido: {text!r} (se espera #RRGGBB).") from exc
    return ((value >> 16) & 255) / 255.0, ((value >> 8) & 255) / 255.0, (value & 255) / 255.0


def _coerce(name: str, kind: type, value: Any) -> Any:
    if value is None:
        return None
    if name == "colors":
        if isinstance(value, str):
            value = [c for c in value.replace(";", ",").split(",") if c.strip()]
        return tuple(str(c).strip() for c in value) or None
    if kind is bool:
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "si", "sí", "on")
        return bool(value)
    try:
        return kind(value)
    except (TypeError, ValueError) as exc:
        raise EmbroideryError(f"Valor no válido para {name!r}: {value!r}") from exc


def coerce_options(values: dict[str, Any]) -> dict[str, Any]:
    """Valida nombres y convierte tipos de un diccionario de opciones."""
    known = {f.name: f for f in option_fields()}
    out: dict[str, Any] = {}
    for key, value in values.items():
        name = key.replace("-", "_")
        if name not in known:
            raise EmbroideryError(f"Opción desconocida: {key!r}")
        out[name] = _coerce(name, known[name].metadata["kind"], value)
    return out


def load_preset(path: str | Path) -> dict[str, Any]:
    """Lee un preset TOML. Acepta claves en la raíz o bajo la tabla `[render]`."""
    p = Path(path)
    if not p.is_file():
        raise EmbroideryError(f"No existe el preset: {p}")
    try:
        with p.open("rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise EmbroideryError(f"Preset TOML no válido ({p}): {exc}") from exc
    table = data.get("render", data)
    return coerce_options({k: v for k, v in table.items() if not isinstance(v, dict)})


def make_options(preset: str | Path | None = None, **overrides: Any) -> RenderOptions:
    """Construye opciones con la precedencia: defaults < preset < overrides."""
    values: dict[str, Any] = {}
    if preset is not None:
        values.update(load_preset(preset))
    values.update({k: v for k, v in coerce_options(overrides).items() if v is not None})
    opts = RenderOptions(**values)
    opts.validate()
    return opts
