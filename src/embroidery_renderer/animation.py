"""Animación del cosido: el diseño apareciendo puntada a puntada, para vídeo o para la web.

Renderizar cada fotograma por separado sería inviable (miles de renders), así que se hace
un render fotorrealista por *fase* y se interpola entre fases píxel a píxel:

1. Se parte el orden de cosido en fases que acaban en cada cambio de color, y las fases
   largas se dividen hasta tener unas `keyframes` en total (así el refuerzo de un relleno
   se ve antes que la capa de arriba).
2. Cada fase se renderiza con las puntadas cosidas hasta su final y el mismo encuadre que
   el diseño completo. El ruido del hilo depende de la puntada y de la posición, no del
   resto del render, de modo que cada fase coincide con la imagen final donde ya no cambia.
3. Cada píxel que cambia respecto a la fase anterior recibe el número de la puntada que lo
   descubre: la última puntada de la fase visible en ese píxel (el `stitch_id` del G-buffer)
   o, para sombras y oclusión alrededor, la del píxel cosido más cercano.

El resultado es una lista de cambios `(píxel, puntada, color)` ordenada por puntada: el
fotograma con `n` puntadas cosidas es el fondo más los cambios con `puntada < n`. Para
avanzar basta con aplicar los cambios siguientes, sin volver a renderizar.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .config import EmbroideryError, RenderOptions, parse_hex_color
from .geometry import RasterCanvas, compute_transform
from .parser import StitchData
from .renderer import FRAME_MARGIN_MM, shade_gbuffer

# Fondo del vídeo (gris neutro, como el del simulador de Wilcom).
VIDEO_BG = "#D6D6D6"
# Velocidad en puntadas por minuto (s/m): mínimo, máximo y por defecto.
MIN_SPEED = 60
MAX_SPEED = 240_000
DEFAULT_SPEED = 240_000
DEFAULT_FPS = 30
# Número orientativo de fases renderizadas. Más fases = transiciones más fieles y más tiempo.
DEFAULT_KEYFRAMES = 48
# Diferencia mínima (0-255, en cualquier canal) para guardar un cambio de píxel.
CHANGE_THRESHOLD = 2
# Alcance (mm) de las sombras y la oclusión de una puntada: tamaño extra de cada ventana.
INFLUENCE_MM = FRAME_MARGIN_MM
# Píxeles de salida que se sombrean de más alrededor de cada ventana y se descartan.
GUARD_PX = 12
# Segundos que se mantiene el último fotograma al final del vídeo.
DEFAULT_HOLD_S = 2.0
# Duración máxima por defecto de un vídeo exportado, en segundos.
DEFAULT_MAX_DURATION_S = 600.0

ProgressFn = Callable[[int, int], None]


@dataclass
class Animation:
    """Cambios de píxel ordenados por puntada que reconstruyen cada fotograma."""

    width: int
    height: int
    background: tuple[int, int, int]  # sRGB 0-255
    count: int  # puntadas visibles
    pixel: NDArray[np.int32]  # (M,) índice plano y·W + x
    reveal: NDArray[np.int32]  # (M,) el cambio se ve cuando hay más de `reveal` puntadas
    rgb: NDArray[np.uint8]  # (M, 3) color sRGB del píxel tras el cambio
    needle: NDArray[np.float32]  # (N, 2) posición de la aguja al final de cada puntada, px
    thread_index: NDArray[np.int32]  # (N,) bloque de color de cada puntada
    palette_srgb: NDArray[np.float32]  # (K, 3) color de cada bloque, 0-1
    keyframe_ends: NDArray[np.int32]  # (F,) final (exclusivo) de cada fase renderizada

    def blank(self) -> NDArray[np.uint8]:
        """Fotograma sin puntadas: solo el fondo, `(H, W, 3)`."""
        frame = np.empty((self.height, self.width, 3), np.uint8)
        frame[:] = self.background
        return frame

    def changes_before(self, n: int) -> int:
        """Número de cambios visibles con `n` puntadas cosidas."""
        return int(np.searchsorted(self.reveal, n, side="left"))

    def apply(self, frame: NDArray[np.uint8], start: int, stop: int) -> None:
        """Aplica sobre `frame` los cambios `[start, stop)` de la lista."""
        flat = frame.reshape(-1, 3)
        flat[self.pixel[start:stop]] = self.rgb[start:stop]

    def frame_at(self, n: int) -> NDArray[np.uint8]:
        """Fotograma con las `n` primeras puntadas cosidas."""
        frame = self.blank()
        self.apply(frame, 0, self.changes_before(n))
        return frame

    def frame_count(self, speed: float, fps: float, start: int = 0, end: int | None = None) -> int:
        """Fotogramas del cosido de `start` a `end` a `speed` s/m (sin la pausa final)."""
        stop = self.count if end is None else end
        per_frame = float(speed) / 60.0 / float(fps)
        return int(math.ceil(max(stop - start, 0) / per_frame)) + 1

    def frames(
        self,
        speed: float = DEFAULT_SPEED,
        fps: float = DEFAULT_FPS,
        start: int = 0,
        end: int | None = None,
        hold_s: float = DEFAULT_HOLD_S,
    ) -> Iterator[NDArray[np.uint8]]:
        """Genera los fotogramas `(H, W, 3)` (el mismo array, actualizado en cada paso)."""
        check_speed(speed)
        stop = self.count if end is None else min(int(end), self.count)
        start = max(0, min(int(start), stop))
        per_frame = float(speed) / 60.0 / float(fps)
        frame = self.blank()
        done = self.changes_before(start)
        self.apply(frame, 0, done)
        total = self.frame_count(speed, fps, start, stop)
        for k in range(total):
            n = min(stop, start + int(math.floor(k * per_frame + 1e-9)))
            if k == total - 1:
                n = stop
            upto = self.changes_before(n)
            self.apply(frame, done, upto)
            done = upto
            yield frame
        for _ in range(int(round(hold_s * fps))):
            yield frame


def check_speed(speed: float) -> None:
    if not MIN_SPEED <= speed <= MAX_SPEED:
        raise EmbroideryError(
            f"La velocidad debe estar entre {MIN_SPEED} y {MAX_SPEED} puntadas por minuto."
        )


def keyframe_ends(thread_index: NDArray[np.int32], target: int) -> NDArray[np.int32]:
    """Finales (exclusivos) de las fases: cambios de color y cortes cada `n/target` puntadas.

    Las fases de menos de media longitud objetivo se juntan con la siguiente, de modo que un
    diseño con muchos colores cortos no multiplica los renders.
    """
    n = int(thread_index.shape[0])
    if n == 0:
        return np.zeros(0, np.int32)
    size = max(1, int(math.ceil(n / max(int(target), 1))))
    color_ends = np.flatnonzero(np.diff(thread_index) != 0) + 1
    candidates = np.union1d(color_ends, np.arange(size, n, size))
    ends: list[int] = []
    last = 0
    for e in candidates.tolist():
        if e - last >= size / 2:
            ends.append(int(e))
            last = int(e)
    if ends and n - ends[-1] < size / 2:
        ends[-1] = n
    else:
        ends.append(n)
    return np.asarray(ends, np.int32)


def _top_ids(stitch_id: NDArray[np.int32], ss: int, shape: tuple[int, int]) -> NDArray[np.int32]:
    """Última puntada visible en cada píxel de salida (máximo de sus subpíxeles)."""
    h, w = shape
    ids = stitch_id[: h * ss, : w * ss].reshape(h, ss, w, ss)
    return ids.max(axis=(1, 3)).astype(np.int32)


def build_animation(
    stitches: StitchData,
    options: RenderOptions,
    keyframes: int = DEFAULT_KEYFRAMES,
    progress: ProgressFn | None = None,
) -> Animation:
    """Renderiza las fases del cosido y calcula la lista de cambios de píxel.

    Cada fase se renderiza solo en la ventana que pueden cambiar sus puntadas (su caja más
    `INFLUENCE_MM` de sombras y oclusión), a la escala y sobre la rejilla de píxeles de la
    imagen completa; la última fase es la imagen completa, así que el fotograma final es
    exactamente el render fijo. `options.bg` transparente o tela se sustituye por el gris
    del vídeo. `progress(i, total)` se llama antes de cada fase y al terminar.
    """
    options.validate()
    if stitches.count == 0:
        raise EmbroideryError("El diseño no tiene puntadas visibles.")
    opts = options.replace(bg=VIDEO_BG) if options.bg in ("transparent", "fabric") else options
    bg = tuple(int(round(c * 255)) for c in parse_hex_color(opts.bg))
    n = stitches.count
    bounds = stitches.bounds
    tf = compute_transform(bounds, opts)
    width, height, ss = tf.out_width, tf.out_height, int(opts.supersample)
    ppm = tf.scale / ss
    ox, oy = tf.offset_x / ss, tf.offset_y / ss  # píxel de salida del origen del diseño
    lo = np.minimum(stitches.p0, stitches.p1)
    hi = np.maximum(stitches.p0, stitches.p1)
    ends = keyframe_ends(stitches.thread_index, keyframes)
    index = np.arange(n)
    shown = np.empty((height, width, 3), np.uint8)
    shown[:] = bg
    pixels: list[NDArray[np.int32]] = []
    reveals: list[NDArray[np.int32]] = []
    colors: list[NDArray[np.uint8]] = []
    start = 0
    canvas = RasterCanvas(tf, opts)
    for i, end in enumerate(ends.tolist()):
        if progress is not None:
            progress(i, len(ends))
        # Solo se pintan las puntadas nuevas: el lienzo conserva lo ya cosido.
        canvas.draw(stitches.select((index >= start) & (index < end)), first_id=start)
        if i == len(ends) - 1:
            last = True
            x0, y0, x1, y1 = 0, 0, width, height
            gx0, gy0, gx1, gy1 = x0, y0, x1, y1
        else:
            last = False
            m = INFLUENCE_MM
            seg_lo = lo[start:end].min(axis=0) - m
            seg_hi = hi[start:end].max(axis=0) + m
            x0 = int(np.clip(math.floor(seg_lo[0] * ppm + ox), 0, width - 1))
            y0 = int(np.clip(math.floor(seg_lo[1] * ppm + oy), 0, height - 1))
            x1 = int(np.clip(math.ceil(seg_hi[0] * ppm + ox), x0 + 1, width))
            y1 = int(np.clip(math.ceil(seg_hi[1] * ppm + oy), y0 + 1, height))
            # Margen que se sombrea y se descarta: filtros y desenfoques del borde.
            g = GUARD_PX
            gx0, gy0 = max(x0 - g, 0), max(y0 - g, 0)
            gx1, gy1 = min(x1 + g, width), min(y1 + g, height)
        gb = canvas.gbuffer(slice(gy0 * ss, gy1 * ss), slice(gx0 * ss, gx1 * ss))
        image = shade_gbuffer(gb, stitches, opts, (gx1 - gx0, gy1 - gy0))
        crop = np.asarray(image.convert("RGB"))
        local = _top_ids(gb.stitch_id, ss, (crop.shape[0], crop.shape[1]))
        win = (slice(y0, y1), slice(x0, x1))
        inner = (slice(y0 - gy0, y1 - gy0), slice(x0 - gx0, x1 - gx0))
        cur = crop[inner]
        top = local[inner]
        diff = np.abs(cur.astype(np.int16) - shown[win].astype(np.int16)).max(axis=2)
        changed = diff > (0 if last else CHANGE_THRESHOLD)
        own = top >= start
        reveal = np.where(own, top, end - 1).astype(np.int32)
        borrowed = changed & ~own
        if borrowed.any() and own.any():
            # Sombras, oclusión y bordes suavizados: los descubre el píxel cosido más cercano.
            near = ndimage.distance_transform_edt(~own, return_distances=False, return_indices=True)
            reveal[borrowed] = top[near[0][borrowed], near[1][borrowed]]
        ys, xs = np.nonzero(changed)
        rv = reveal[ys, xs]
        sort = np.argsort(rv, kind="stable")
        ys, xs = ys[sort], xs[sort]
        pixels.append(((ys + y0) * width + (xs + x0)).astype(np.int32))
        reveals.append(rv[sort].astype(np.int32))
        colors.append(cur[ys, xs])
        shown[win][changed] = cur[changed]
        start = end
    if progress is not None:
        progress(len(ends), len(ends))
    needle = np.empty((n, 2), np.float32)
    needle[:, 0] = stitches.p1[:, 0] * ppm + ox
    needle[:, 1] = stitches.p1[:, 1] * ppm + oy
    return Animation(
        width=width,
        height=height,
        background=(bg[0], bg[1], bg[2]),
        count=n,
        pixel=np.concatenate(pixels),
        reveal=np.concatenate(reveals),
        rgb=np.concatenate(colors),
        needle=needle,
        thread_index=stitches.thread_index.astype(np.int32),
        palette_srgb=stitches.palette_srgb,
        keyframe_ends=ends,
    )


VIDEO_CODECS = {
    ".mp4": ("libx264", ["-crf", "18", "-preset", "medium", "-movflags", "+faststart"]),
    ".mov": ("libx264", ["-crf", "18", "-preset", "medium"]),
    ".webm": (
        "libvpx-vp9",
        ["-crf", "30", "-b:v", "0", "-row-mt", "1", "-deadline", "good", "-cpu-used", "4"],
    ),
}


def video_duration(
    anim: Animation,
    speed: float,
    start: int = 0,
    end: int | None = None,
    hold_s: float = DEFAULT_HOLD_S,
) -> float:
    """Duración en segundos del vídeo, pausa final incluida."""
    stop = anim.count if end is None else min(int(end), anim.count)
    return max(stop - start, 0) / (float(speed) / 60.0) + hold_s


def write_video(
    anim: Animation,
    path: str | Path,
    speed: float = DEFAULT_SPEED,
    fps: float = DEFAULT_FPS,
    start: int = 0,
    end: int | None = None,
    hold_s: float = DEFAULT_HOLD_S,
    max_duration: float = DEFAULT_MAX_DURATION_S,
) -> float:
    """Escribe el vídeo (`.mp4`, `.mov` o `.webm`) con ffmpeg. Devuelve su duración en s.

    Necesita `imageio-ffmpeg` (`pip install "embroidery-render[video]"`), que trae su propio
    ffmpeg. H.264 y VP9 exigen lados pares: se añade una fila o columna de fondo si hace falta.
    """
    check_speed(speed)
    out = Path(path)
    suffix = out.suffix.lower()
    if suffix not in VIDEO_CODECS:
        raise EmbroideryError(f"Formato de vídeo no soportado: {suffix or '(sin extensión)'}.")
    duration = video_duration(anim, speed, start, end, hold_s)
    if duration > max_duration:
        raise EmbroideryError(
            f"El vídeo duraría {duration / 60:.1f} min (máximo {max_duration / 60:.0f}): "
            "sube la velocidad o acota el rango de puntadas."
        )
    try:
        import imageio_ffmpeg
    except ImportError as exc:  # pragma: no cover - depende del entorno
        raise EmbroideryError(
            'Para exportar vídeo instala el extra: pip install "embroidery-render[video]".'
        ) from exc
    codec, params = VIDEO_CODECS[suffix]
    w2, h2 = anim.width + anim.width % 2, anim.height + anim.height % 2
    canvas = np.empty((h2, w2, 3), np.uint8)
    canvas[:] = anim.background
    if out.parent and not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(out),
        (w2, h2),
        fps=fps,
        codec=codec,
        macro_block_size=1,
        output_params=params,
        ffmpeg_log_level="error",
    )
    writer.send(None)
    try:
        for frame in anim.frames(speed, fps, start, end, hold_s):
            canvas[: anim.height, : anim.width] = frame
            writer.send(canvas)
    finally:
        writer.close()
    return duration


__all__ = [
    "Animation",
    "DEFAULT_SPEED",
    "MAX_SPEED",
    "MIN_SPEED",
    "VIDEO_BG",
    "build_animation",
    "keyframe_ends",
    "write_video",
]
