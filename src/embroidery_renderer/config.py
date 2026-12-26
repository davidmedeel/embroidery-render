"""Única fuente de verdad de los parámetros de render.

El CLI, la API (`render_file(**options)`) y los presets TOML se derivan del
dataclass :class:`RenderOptions`: cada campo declara su ayuda y si se expone
como flag, de modo que añadir un parámetro aquí lo publica en los tres sitios.
"""

from __future__ import annotations

import dataclasses
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - solo Python 3.10
    import tomli as tomllib


# Hilos de traslado más largos que esto (mm) se ocultan si van sobre tela vacía.
DEFAULT_AUTO_TRIM_MM = 2.5


# Opciones de la versión 1 que ya no existen: se ignoran con un aviso, para que un preset
# antiguo siga funcionando.
REMOVED_OPTIONS = frozenset(
    """thread_height twist_freq twist_depth twist_angle packing thread_noise groove needle_dip
    fill_bead twist_groove highlight_shoulder gloss spec_across spec_white spec_tinted ambient
    diffuse wrap ao_strength shadow_strength turn_shadow shadow_softness drop_shadow compress
    max_height taper_length loft loft_shape relief_strength debug_buffers""".split()
)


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
    thread_width: float = _opt(0.4, "Ancho del hilo en mm (0.4 = hilo del 40).")
    twist_pitch: float = _opt(
        1.657, "Mm de hilo por vuelta de torsión, con hilo de 0.4 mm.", cli=False
    )
    shininess: float = _opt(0.459, "Intensidad del brillo blanco (0 = mate).")

    # --- Luz --------------------------------------------------------------------
    light_angle: float = _opt(45.0, "Azimut de la luz en grados (45 = arriba a la derecha).")
    light_elevation: float = _opt(80.75, "Elevación de la luz en grados (90 = de frente).")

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
    seed: int = _opt(0, "Semilla del ruido de la tela.", kind=int)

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
        if self.twist_pitch <= 0:
            raise EmbroideryError("twist_pitch debe ser mayor que 0.")
        if self.shininess < 0:
            raise EmbroideryError("--shininess no puede ser negativo.")
        if self.palette not in ("file", "pec"):
            raise EmbroideryError("--palette debe ser file o pec.")
        if self.auto_trim_mm < 0:
            raise EmbroideryError("--auto-trim-mm no puede ser negativo.")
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
        if name in REMOVED_OPTIONS:
            warnings.warn(f"La opción {name!r} ya no existe y se ignora.", stacklevel=3)
            continue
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
