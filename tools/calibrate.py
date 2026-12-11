"""Calibra los parámetros de render contra una imagen de referencia.

Trabaja sobre varias ventanas del diseño a la resolución de la referencia (mucho
más rápido que renderizar el diseño entero en cada prueba):

1. Búsqueda coordenada, en el orden manual recomendado: ancho de hilo, luz,
   especular, AO, sombras, torsión y relieve.
2. Refinamiento Nelder-Mead (`scipy.optimize`) sobre todos los parámetros.

Objetivo: `(1 − SSIM) + λ·ΔE2000` más tres términos que evitan que el optimizador
«gane» difuminando: perfil de brillo a lo largo y ancho del hilo, energía de alta
frecuencia e histograma de luminancia. Se detiene cuando la mejora de SSIM es
menor de 0.005 en 3 iteraciones seguidas.

Uso:
    python tools/calibrate.py reference.png design.pes -o presets/calibrated.toml
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare as cmp  # noqa: E402

from embroidery_renderer.colorspace import srgb_to_linear  # noqa: E402
from embroidery_renderer.config import RenderOptions  # noqa: E402
from embroidery_renderer.parser import StitchData, load_stitches  # noqa: E402
from embroidery_renderer.renderer import render_stitches, render_with_gbuffer  # noqa: E402

FloatArray = NDArray[np.float32]

# Pesos del objetivo.
LAMBDA_DELTA_E = 0.01
LAMBDA_PROFILE = 1.5
LAMBDA_HF = 0.10
LAMBDA_HIST = 0.003
# Criterio de parada: mejora mínima de SSIM y paciencia.
SSIM_TOLERANCE = 0.005
PATIENCE = 3
# Discretización de los perfiles de brillo.
DIR_BINS = 12
U_BINS = 8
V_BINS = 6
PROFILE_MIN_COUNT = 150


@dataclass(frozen=True)
class Param:
    """Parámetro calibrable con su rango físicamente plausible."""

    name: str
    lo: float
    hi: float
    periodic: bool = False


# Orden manual recomendado; cada etapa agrupa parámetros que se compensan entre sí.
STAGES: tuple[tuple[str, tuple[Param, ...]], ...] = (
    ("ancho de hilo", (Param("thread_width", 0.30, 0.50),)),
    ("luz", (Param("light_angle", 0.0, 360.0, True), Param("light_elevation", 30.0, 75.0))),
    (
        "especular",
        (
            Param("shininess", 0.05, 2.5),
            Param("gloss", 3.0, 120.0),
            Param("spec_tinted", 0.0, 3.0),
            Param("spec_across", 0.3, 12.0),
        ),
    ),
    ("oclusión", (Param("ao_strength", 0.0, 1.0),)),
    (
        "sombras",
        (
            Param("shadow_strength", 0.0, 1.0),
            Param("shadow_softness", 0.3, 3.0),
            Param("turn_shadow", 0.0, 1.0),
        ),
    ),
    ("torsión", (Param("twist_freq", 1.0, 5.0), Param("twist_depth", 0.0, 0.6))),
    (
        "relieve",
        (Param("loft", 0.0, 0.6), Param("loft_shape", 1.0, 2.0), Param("taper_length", 0.1, 1.0)),
    ),
    ("empaquetado", (Param("packing", 0.0, 1.0), Param("relief_strength", 0.0, 2.0))),
    (
        "cuerpo",
        (
            Param("ambient", 0.05, 1.0),
            Param("diffuse", 0.0, 1.5),
            Param("wrap", 0.0, 1.0),
            # `thread_noise` se deja fuera a propósito: el ruido no correlacionado
            # siempre empeora SSIM y ΔE por píxel, así que el optimizador lo anularía.
            # Se ajusta a mano con la energía de alta frecuencia (ver CALIBRATION.md).
        ),
    ),
)
ALL_PARAMS: tuple[Param, ...] = tuple(p for _, group in STAGES for p in group)


@dataclass
class Score:
    objective: float
    ssim: float
    delta_e: float
    delta_e_local: float
    hf_ratio: float
    hist: float
    profile: float

    def line(self) -> str:
        return (
            f"J={self.objective:.4f}  SSIM={self.ssim:.4f}  ΔE={self.delta_e:.2f}  "
            f"ΔE_local={self.delta_e_local:.2f}  HF={self.hf_ratio:.2f}  "
            f"hist={self.hist:.2f}  perfil={self.profile:.4f}"
        )


@dataclass
class Window:
    x: int  # px en el bbox de la referencia
    y: int
    size: int
    ref: FloatArray  # (size, size, 4)
    ref_mask: NDArray[np.bool_]
    frame: tuple[float, float, float, float]  # mm


def to_hex(rgb: NDArray[np.floating]) -> str:
    r, g, b = (int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


class Calibrator:
    """Evalúa conjuntos de parámetros contra ventanas de la referencia."""

    def __init__(
        self,
        reference: str | Path,
        design: str | Path,
        *,
        colors: tuple[str, ...] | None = None,
        n_windows: int = 8,
        window_px: int = 320,
        supersample: int = 2,
        base: RenderOptions | None = None,
    ) -> None:
        ref_full = cmp.load_rgba(reference)
        self.bg_kind, bg_color = cmp.background_kind(ref_full)
        mask_full = cmp.embroidery_mask(ref_full)
        x0, y0, x1, y1 = cmp.mask_bbox(mask_full)
        self.ref = ref_full[y0:y1, x0:x1]
        self.ref_mask = mask_full[y0:y1, x0:x1]
        self.design = Path(design)
        self.colors = colors
        self.supersample = supersample
        self.base = base or RenderOptions()

        probe = load_stitches(design, colors=colors)
        bx0, _, bx1, _ = probe.bounds
        self.ppm = self.ref.shape[1] / (bx1 - bx0)
        self.flip_y = self._detect_flip(probe)
        self.stitches: StitchData = (
            load_stitches(design, colors=colors, flip_y=True) if self.flip_y else probe
        )
        self.bounds = self.stitches.bounds
        if self.bg_kind == "transparent":
            self.bg = "transparent"
            self.fabric_color = self.base.fabric_color
        elif self.bg_kind == "solid":
            self.bg = to_hex(bg_color)
            self.fabric_color = self.base.fabric_color
        else:
            self.bg = "fabric"
            self.fabric_color = to_hex(bg_color)
        self.windows = self._pick_windows(n_windows, window_px)
        self.evaluations = 0

    # ------------------------------------------------------------------ preparación
    def _detect_flip(self, probe: StitchData) -> bool:
        """Compara la silueta con la referencia en ambas orientaciones del eje Y."""
        small = 160
        ref_small = np.asarray(
            cmp.Image.fromarray(self.ref_mask.astype(np.uint8) * 255).resize((small, small))
        ) > 127  # fmt: skip
        ious = []
        for flip in (False, True):
            st = load_stitches(self.design, colors=self.colors, flip_y=flip) if flip else probe
            opts = RenderOptions(width=small, padding=0.0, supersample=1, thread_width=0.6)
            img, _ = render_stitches(st, opts)
            m = np.asarray(img.resize((small, small)))[..., 3] > 127
            ious.append(float((m & ref_small).sum()) / max(float((m | ref_small).sum()), 1.0))
        self.flip_ious = (ious[0], ious[1])
        return ious[1] > ious[0]

    def _pick_windows(self, n: int, size: int) -> list[Window]:
        """Ventanas densas en bordado y repartidas por el diseño (muestreo por lejanía)."""
        h, w = self.ref_mask.shape
        size = min(size, h, w)
        step = size // 2
        cover = ndimage.uniform_filter(self.ref_mask.astype(np.float32), size, mode="constant")
        cands = [
            (float(cover[y + size // 2, x + size // 2]), x, y)
            for y in range(0, h - size + 1, step)
            for x in range(0, w - size + 1, step)
        ]
        cands = [c for c in cands if c[0] > 0.8] or sorted(cands, reverse=True)[: max(n, 1)]
        chosen = [max(cands)]
        while len(chosen) < min(n, len(cands)):

            def spread(c: tuple[float, int, int]) -> float:
                return min(math.hypot(c[1] - o[1], c[2] - o[2]) for o in chosen)

            chosen.append(max(cands, key=spread))
        bx0, by0 = self.bounds[0], self.bounds[1]
        out = []
        for _, x, y in chosen:
            frame = (
                bx0 + x / self.ppm, by0 + y / self.ppm,
                bx0 + (x + size) / self.ppm, by0 + (y + size) / self.ppm,
            )  # fmt: skip
            sl = (slice(y, y + size), slice(x, x + size))
            out.append(Window(x, y, size, self.ref[sl], self.ref_mask[sl], frame))
        return out

    def options(self, values: dict[str, float]) -> RenderOptions:
        return self.base.replace(
            width=None,
            px_per_mm=self.ppm,
            padding=0.0,
            supersample=self.supersample,
            bg=self.bg,
            fabric_color=self.fabric_color,
            colors=self.colors,
            flip_y=self.flip_y,
            debug_buffers=None,
            **values,
        )

    # ------------------------------------------------------------------- evaluación
    def render_window(
        self, win: Window, opts: RenderOptions
    ) -> tuple[FloatArray, NDArray[np.int64], FloatArray, NDArray[np.bool_]]:
        """Render de una ventana y claves de perfil (dirección, u/L, v) por píxel."""
        img, _, gb, st = render_with_gbuffer(self.stitches, opts, win.frame)
        ren = np.asarray(img, np.float32) / 255.0
        size = win.size
        if ren.shape[0] != size or ren.shape[1] != size:
            fixed = np.zeros((size, size, 4), np.float32)
            hh, ww = min(size, ren.shape[0]), min(size, ren.shape[1])
            fixed[:hh, :ww] = ren[:hh, :ww]
            ren = fixed
        ss = self.supersample
        pick = (slice(ss // 2, None, ss), slice(ss // 2, None, ss))
        sid = gb.stitch_id[pick][:size, :size]
        valid = (sid >= 0) & (gb.alpha[pick][:size, :size] > 0.95)
        safe = np.clip(sid, 0, None)
        length = st.lengths[safe]
        tang = gb.tangent[pick][:size, :size]
        ang = np.degrees(np.arctan2(tang[..., 1], tang[..., 0])) % 360.0
        d = np.minimum((ang / (360.0 / DIR_BINS)).astype(np.int64), DIR_BINS - 1)
        ub = np.clip(
            (gb.u_mm[pick][:size, :size] / np.maximum(length, 1e-3) * U_BINS).astype(np.int64),
            0, U_BINS - 1,
        )  # fmt: skip
        vb = np.clip(((gb.v[pick][:size, :size] + 1.0) * 0.5 * V_BINS).astype(np.int64),
                     0, V_BINS - 1)  # fmt: skip
        block = st.thread_index[safe].astype(np.int64)
        key = ((block * DIR_BINS + d) * U_BINS + ub) * V_BINS + vb
        pad = np.zeros((size, size), bool)
        pad[: valid.shape[0], : valid.shape[1]] = valid
        keys = np.zeros((size, size), np.int64)
        keys[: key.shape[0], : key.shape[1]] = key
        return ren, keys, length, pad

    def evaluate(self, values: dict[str, float]) -> Score:
        """Renderiza todas las ventanas y devuelve el objetivo y sus componentes."""
        self.evaluations += 1
        opts = self.options(values)
        ssim = de = de_local = hf_ref = hf_ren = 0.0
        ref_l_all: list[FloatArray] = []
        ren_l_all: list[FloatArray] = []
        n_keys = (int(np.max(self.stitches.thread_index)) + 1) * DIR_BINS * U_BINS * V_BINS
        s_ref = np.zeros(n_keys)
        s_ren = np.zeros(n_keys)
        cnt = np.zeros(n_keys)
        for win in self.windows:
            ren, keys, _, valid = self.render_window(win, opts)
            ren_mask = (
                ren[..., 3] >= cmp.ALPHA_THRESHOLD
                if self.bg_kind == "transparent"
                else win.ref_mask
            )
            al = cmp.Aligned(win.ref, ren, win.ref_mask, ren_mask, (0, 0, 0, 0), 1.0, (0, 0),
                             self.bg_kind)  # fmt: skip
            m = cmp.compute_metrics(al)
            ssim += m.ssim
            de += m.delta_e
            de_local += m.delta_e_local
            hf_ref += m.hf_ref
            hf_ren += m.hf_render
            zone = win.ref_mask & ren_mask
            lr = srgb_to_linear(win.ref[..., :3]) @ cmp.LUMA
            ls = srgb_to_linear(ren[..., :3]) @ cmp.LUMA
            ref_l_all.append(lr[zone])
            ren_l_all.append(ls[zone])
            sel = valid & zone
            k = keys[sel]
            s_ref += np.bincount(k, lr[sel], n_keys)
            s_ren += np.bincount(k, ls[sel], n_keys)
            cnt += np.bincount(k, None, n_keys)
        n = len(self.windows)
        ssim, de, de_local = ssim / n, de / n, de_local / n
        hf_ratio = hf_ren / max(hf_ref, 1e-9)

        # Perfil: brillo medio por (hilo, dirección, u/L) y por (hilo, dirección, v).
        shape = (-1, DIR_BINS, U_BINS, V_BINS)
        profile_sq = profile_w = 0.0
        for axis in (3, 2):  # marginaliza v y luego u
            c = cnt.reshape(shape).sum(axis=axis)
            ok = c >= PROFILE_MIN_COUNT
            if ok.any():
                a = np.cbrt(s_ref.reshape(shape).sum(axis=axis)[ok] / c[ok])
                b = np.cbrt(s_ren.reshape(shape).sum(axis=axis)[ok] / c[ok])
                profile_sq += float((c[ok] * (a - b) ** 2).sum())
                profile_w += float(c[ok].sum())
        profile = math.sqrt(profile_sq / profile_w) if profile_w > 0 else 0.0

        ref_l = np.cbrt(np.concatenate(ref_l_all))
        ren_l = np.cbrt(np.concatenate(ren_l_all))
        qs = np.linspace(0.01, 0.99, 50)
        hist = float(np.abs(np.quantile(ref_l, qs) - np.quantile(ren_l, qs)).mean() * 100.0)

        objective = (
            (1.0 - ssim)
            + LAMBDA_DELTA_E * de
            + LAMBDA_PROFILE * profile
            + LAMBDA_HF * abs(math.log(max(hf_ratio, 1e-6)))
            + LAMBDA_HIST * hist
        )
        return Score(objective, ssim, de, de_local, hf_ratio, hist, profile)

    def sheet(self, values: dict[str, float], path: str | Path, zoom: int = 2) -> None:
        """Guarda una lámina referencia | render de todas las ventanas."""
        opts = self.options(values)
        size = self.windows[0].size * zoom
        cols = 2
        rows = math.ceil(len(self.windows) / cols)
        sheet = cmp.Image.new("RGB", (cols * (2 * size + 12), rows * (size + 6)), (24, 24, 24))
        for i, win in enumerate(self.windows):
            ren = self.render_window(win, opts)[0]
            x = (i % cols) * (2 * size + 12)
            y = (i // cols) * (size + 6)
            for j, img in enumerate((win.ref, ren)):
                tile = cmp._to_img(cmp.composite(img)).resize(
                    (size, size), cmp.Image.Resampling.NEAREST
                )
                sheet.paste(tile, (x + j * (size + 3), y))
        sheet.save(path)


class MultiCalibrator:
    """Promedia el objetivo de varias parejas (referencia, diseño) para no sobreajustar a una."""

    def __init__(self, calibrators: list[Calibrator]) -> None:
        self.calibrators = calibrators
        self.evaluations = 0

    def evaluate(self, values: dict[str, float]) -> Score:
        self.evaluations += 1
        scores = [c.evaluate(values) for c in self.calibrators]
        n = len(scores)
        names = ("objective", "ssim", "delta_e", "delta_e_local", "hf_ratio", "hist", "profile")
        return Score(*(sum(getattr(sc, name) for sc in scores) / n for name in names))

    def sheet(self, values: dict[str, float], path: str | Path, zoom: int = 2) -> None:
        base = Path(path)
        for i, cal in enumerate(self.calibrators):
            cal.sheet(values, base.with_name(f"{base.stem}_{i + 1}{base.suffix}"), zoom)


AnyCalibrator = Calibrator | MultiCalibrator


# ------------------------------------------------------------------------ búsqueda
def _clip(p: Param, v: float) -> float:
    if p.periodic:
        return p.lo + (v - p.lo) % (p.hi - p.lo)
    return float(min(max(v, p.lo), p.hi))


def coordinate_pass(
    cal: AnyCalibrator, values: dict[str, float], best: Score, span: float, log: bool = True
) -> tuple[dict[str, float], Score]:
    """Una pasada por todos los parámetros, en el orden manual, probando ±span del rango."""
    for stage, group in STAGES:
        for p in group:
            width = (p.hi - p.lo) * span
            for delta in (-width, -width / 3.0, width / 3.0, width):
                trial = dict(values)
                trial[p.name] = _clip(p, values[p.name] + delta)
                if trial[p.name] == values[p.name]:
                    continue
                score = cal.evaluate(trial)
                if score.objective < best.objective:
                    values, best = trial, score
            if log:
                print(f"  [{stage}] {p.name} = {values[p.name]:.4g}   {best.line()}", flush=True)
    return values, best


def nelder_mead(
    cal: AnyCalibrator, values: dict[str, float], best: Score, max_evals: int
) -> tuple[dict[str, float], Score]:
    """Refinamiento Nelder-Mead en coordenadas normalizadas a [0, 1]."""
    params = ALL_PARAMS
    x0 = np.array([(values[p.name] - p.lo) / (p.hi - p.lo) for p in params])
    best_values, best_score = values, best

    def decode(x: NDArray[np.float64]) -> dict[str, float]:
        pairs = zip(params, x, strict=True)
        return {p.name: _clip(p, p.lo + float(xi) * (p.hi - p.lo)) for p, xi in pairs}

    def fun(x: NDArray[np.float64]) -> float:
        nonlocal best_values, best_score
        penalty = 0.0
        for p, xi in zip(params, x, strict=True):
            if not p.periodic:
                penalty += max(0.0, -float(xi)) + max(0.0, float(xi) - 1.0)
        trial = decode(x)
        score = cal.evaluate(trial)
        if score.objective < best_score.objective and penalty == 0.0:
            best_values, best_score = trial, score
        return score.objective + penalty

    simplex = np.tile(x0, (len(params) + 1, 1))
    for i in range(len(params)):
        simplex[i + 1, i] += 0.06 if x0[i] < 0.9 else -0.06
    optimize.minimize(
        fun,
        x0,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "maxfev": max_evals, "xatol": 1e-3, "fatol": 1e-4},
    )
    return best_values, best_score


def calibrate(
    cal: AnyCalibrator, start: dict[str, float], *, max_iterations: int = 12, nm_evals: int = 250
) -> tuple[dict[str, float], Score, list[Score]]:
    """Búsqueda coordenada + Nelder-Mead con parada por mejora de SSIM."""
    values = {p.name: _clip(p, start[p.name]) for p in ALL_PARAMS}
    best = cal.evaluate(values)
    history = [best]
    print(f"inicio: {best.line()}", flush=True)
    stalled = 0
    span = 0.15
    for it in range(1, max_iterations + 1):
        before = best.ssim
        if it % 2 == 1:
            print(f"iteración {it}: búsqueda coordenada (±{span * 100:.0f} % del rango)")
            values, best = coordinate_pass(cal, values, best, span)
            span = max(span * 0.6, 0.02)
        else:
            print(f"iteración {it}: Nelder-Mead ({nm_evals} evaluaciones)")
            values, best = nelder_mead(cal, values, best, nm_evals)
            print(f"  {best.line()}", flush=True)
        history.append(best)
        stalled = stalled + 1 if best.ssim - before < SSIM_TOLERANCE else 0
        if stalled >= PATIENCE:
            print(f"parada: mejora de SSIM < {SSIM_TOLERANCE} en {PATIENCE} iteraciones seguidas.")
            break
    return values, best, history


def write_preset(path: str | Path, values: dict[str, float], header: str = "") -> None:
    """Escribe los valores calibrados como preset TOML."""
    lines = ["# Preset calibrado con tools/calibrate.py"]
    lines += [f"# {h}" for h in header.splitlines()]
    lines += ["", "[render]"]
    for name, value in values.items():
        lines.append(f"{name} = {float(value):.4g}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    cmp.utf8_stdout()
    ap = argparse.ArgumentParser(description="Calibra el render contra una referencia.")
    ap.add_argument("reference")
    ap.add_argument("design")
    ap.add_argument("-o", "--output", default="presets/calibrated.toml")
    ap.add_argument("--start", help="Preset TOML de partida (por defecto, los defaults).")
    ap.add_argument("--colors", help="Paleta que sustituye a la del archivo.")
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--window-px", type=int, default=320)
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--max-iterations", type=int, default=12)
    ap.add_argument("--nm-evals", type=int, default=250)
    ap.add_argument("--sheet", help="PNG con las ventanas referencia | render del resultado.")
    ap.add_argument(
        "--extra",
        nargs="+",
        action="append",
        default=[],
        metavar=("REF", "DESIGN"),
        help="Otra pareja 'REF DESIGN [COLORS]'; se promedia el objetivo de todas.",
    )
    args = ap.parse_args(argv)

    from embroidery_renderer.config import make_options

    base = make_options(args.start) if args.start else RenderOptions()
    colors = tuple(c.strip() for c in args.colors.split(",")) if args.colors else None
    t0 = time.perf_counter()
    pairs: list[tuple[str, str, tuple[str, ...] | None]] = [(args.reference, args.design, colors)]
    for extra in args.extra:
        if len(extra) not in (2, 3):
            ap.error("--extra espera 'REF DESIGN [COLORS]'")
        extra_colors = tuple(c.strip() for c in extra[2].split(",")) if len(extra) == 3 else None
        pairs.append((extra[0], extra[1], extra_colors))
    calibrators = []
    for ref_path, design_path, pair_colors in pairs:
        one = Calibrator(
            ref_path, design_path, colors=pair_colors, n_windows=args.windows,
            window_px=args.window_px, supersample=args.supersample, base=base,
        )  # fmt: skip
        print(f"{Path(ref_path).name}: fondo {one.bg_kind}; escala {one.ppm:.3f} px/mm; "
              f"eje Y: IoU sin invertir {one.flip_ious[0]:.3f}, invertido {one.flip_ious[1]:.3f} "
              f"-> flip_y = {one.flip_y}")  # fmt: skip
        calibrators.append(one)
    cal: AnyCalibrator = calibrators[0] if len(calibrators) == 1 else MultiCalibrator(calibrators)
    start = {p.name: float(getattr(base, p.name)) for p in ALL_PARAMS}
    values, best, history = calibrate(
        cal, start, max_iterations=args.max_iterations, nm_evals=args.nm_evals
    )
    names = ", ".join(Path(ref_path).name for ref_path, _, _ in pairs)
    header = f"referencias: {names}" + chr(10) + best.line()
    write_preset(args.output, values, header)
    if args.sheet:
        cal.sheet(values, args.sheet)
    print(f"\n{cal.evaluations} evaluaciones en {time.perf_counter() - t0:.0f} s")
    print(f"SSIM por iteración: {', '.join(f'{s.ssim:.4f}' for s in history)}")
    print(f"resultado: {best.line()}")
    print(f"preset: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
