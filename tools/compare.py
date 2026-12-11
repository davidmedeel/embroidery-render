"""Compara un render con una imagen de referencia.

Alinea ambas imágenes (segmentación del bordado, recorte al bbox, reescalado del
render al tamaño de la referencia y corrección de traslación por correlación de
fase), escribe `comparison.png` e imprime una tabla de métricas.

Uso:
    python tools/compare.py reference.png render.png [--design test.pes] [-o comparison.png]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]

# Fondo neutro sobre el que se componen las imágenes transparentes antes de medir.
NEUTRAL_BG = 0.5
# Alpha mínimo para considerar que un píxel pertenece al bordado.
ALPHA_THRESHOLD = 0.5
# Distancia de color (sRGB, 0-1) al fondo para segmentar imágenes opacas.
BG_COLOR_TOLERANCE = 0.08
# Traslación máxima (px) que corrige la correlación de fase.
MAX_SHIFT_PX = 24
# Sigma (px) del paso bajo usado en la ΔE «local» y del paso alto de la energía HF.
LOCAL_SIGMA_PX = 4.0
HF_SIGMA_PX = 2.0
# Amplificación del mapa de diferencias de luminancia.
DIFF_GAIN = 3.0
# Lado (px de la referencia) de los recortes al 100 %.
CROP_SIZE = 360
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


# --------------------------------------------------------------------------- color
def srgb_to_linear(c: FloatArray) -> FloatArray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def rgb_to_lab(rgb: FloatArray) -> FloatArray:
    """sRGB [0,1] -> CIELAB (D65)."""
    lin = srgb_to_linear(rgb)
    m = np.array(
        [[0.4124564, 0.3575761, 0.1804375],
         [0.2126729, 0.7151522, 0.0721750],
         [0.0193339, 0.1191920, 0.9503041]], np.float32,
    )  # fmt: skip
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883], np.float32)
    eps, kappa = 216 / 24389, 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)
    lab = np.empty_like(f)
    lab[..., 0] = 116.0 * f[..., 1] - 16.0
    lab[..., 1] = 500.0 * (f[..., 0] - f[..., 1])
    lab[..., 2] = 200.0 * (f[..., 1] - f[..., 2])
    return lab.astype(np.float32)


def delta_e2000(lab1: FloatArray, lab2: FloatArray) -> FloatArray:
    """Diferencia de color CIEDE2000 (kL = kC = kH = 1)."""
    l1, a1, b1 = (lab1[..., i].astype(np.float64) for i in range(3))
    l2, a2, b2 = (lab2[..., i].astype(np.float64) for i in range(3))
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)
    g = 0.5 * (1.0 - np.sqrt(c_bar**7 / (c_bar**7 + 25.0**7)))
    a1p, a2p = (1.0 + g) * a1, (1.0 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dlp = l2 - l1
    dcp = c2p - c1p
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, dh)
    dh = np.where(dh < -180.0, dh + 360.0, dh)
    dh = np.where(c1p * c2p == 0.0, 0.0, dh)
    dhp = 2.0 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh) / 2.0)
    l_bar = 0.5 * (l1 + l2)
    c_barp = 0.5 * (c1p + c2p)
    h_sum = h1p + h2p
    h_bar = np.where(np.abs(h1p - h2p) > 180.0, (h_sum + 360.0) / 2.0, h_sum / 2.0)
    h_bar = np.where(c1p * c2p == 0.0, h_sum, h_bar)
    t = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar))
        + 0.32 * np.cos(np.radians(3.0 * h_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar - 275.0) / 25.0) ** 2))
    r_c = 2.0 * np.sqrt(c_barp**7 / (c_barp**7 + 25.0**7))
    s_l = 1.0 + 0.015 * (l_bar - 50.0) ** 2 / np.sqrt(20.0 + (l_bar - 50.0) ** 2)
    s_c = 1.0 + 0.045 * c_barp
    s_h = 1.0 + 0.015 * c_barp * t
    r_t = -np.sin(np.radians(2.0 * d_theta)) * r_c
    de = np.sqrt(
        (dlp / s_l) ** 2 + (dcp / s_c) ** 2 + (dhp / s_h) ** 2 + r_t * (dcp / s_c) * (dhp / s_h)
    )
    return de.astype(np.float32)


# ----------------------------------------------------------------------- alineación
def load_rgba(path: str | Path) -> FloatArray:
    """Carga una imagen como RGBA float32 en [0, 1]."""
    return np.asarray(Image.open(path).convert("RGBA"), np.float32) / 255.0


def background_kind(rgba: FloatArray) -> tuple[str, FloatArray]:
    """Clasifica el fondo: 'transparent', 'solid' o 'fabric', y devuelve su color medio."""
    if float((rgba[..., 3] < ALPHA_THRESHOLD).mean()) > 0.02:
        return "transparent", np.zeros(3, np.float32)
    h, w = rgba.shape[:2]
    b = max(2, min(h, w) // 50)
    border = np.concatenate(
        [rgba[:b].reshape(-1, 4), rgba[-b:].reshape(-1, 4),
         rgba[:, :b].reshape(-1, 4), rgba[:, -b:].reshape(-1, 4)]
    )[:, :3]  # fmt: skip
    color = np.median(border, axis=0).astype(np.float32)
    kind = "solid" if float(np.max(border.std(axis=0))) < 0.02 else "fabric"
    return kind, color


def embroidery_mask(rgba: FloatArray) -> BoolArray:
    """Segmenta el bordado: por alpha si hay transparencia, si no por distancia al fondo."""
    kind, color = background_kind(rgba)
    if kind == "transparent":
        return rgba[..., 3] >= ALPHA_THRESHOLD
    blurred = ndimage.gaussian_filter(rgba[..., :3], (1.5, 1.5, 0))
    tol = BG_COLOR_TOLERANCE * (1.0 if kind == "solid" else 2.0)
    mask = np.abs(blurred - color).max(axis=-1) > tol
    mask = ndimage.binary_opening(mask, iterations=2)
    return ndimage.binary_fill_holes(mask)


def mask_bbox(mask: BoolArray) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) del área True (x1, y1 exclusivos)."""
    ys = np.nonzero(mask.any(axis=1))[0]
    xs = np.nonzero(mask.any(axis=0))[0]
    if ys.size == 0:
        raise ValueError("No se encontró bordado en la imagen.")
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def _resize_rgba(rgba: FloatArray, size: tuple[int, int]) -> FloatArray:
    """Reescala con Lanczos en premultiplicado para no ensuciar los bordes."""
    pm = rgba.copy()
    pm[..., :3] *= pm[..., 3:4]
    out = np.empty((size[1], size[0], 4), np.float32)
    for c in range(4):
        ch = Image.fromarray(np.ascontiguousarray(pm[..., c]), "F")
        out[..., c] = np.asarray(ch.resize(size, Image.Resampling.LANCZOS))
    a = np.clip(out[..., 3], 0.0, 1.0)
    inv = np.zeros_like(a)
    np.divide(1.0, a, out=inv, where=a > 1e-3)
    out[..., :3] = np.clip(out[..., :3] * inv[..., None], 0.0, 1.0)
    out[..., 3] = a
    return out


def phase_shift(a: FloatArray, b: FloatArray, max_shift: int = MAX_SHIFT_PX) -> tuple[int, int]:
    """Traslación (dy, dx) que hay que aplicar a `b` para alinearla con `a`."""
    fa, fb = np.fft.rfft2(a - a.mean()), np.fft.rfft2(b - b.mean())
    cross = fa * np.conj(fb)
    cross /= np.maximum(np.abs(cross), 1e-9)
    corr = np.fft.irfft2(cross, s=a.shape)
    h, w = a.shape
    m = max_shift
    window = np.full_like(corr, -np.inf)
    for ys in (slice(0, m + 1), slice(h - m, h)):
        for xs in (slice(0, m + 1), slice(w - m, w)):
            window[ys, xs] = corr[ys, xs]
    dy, dx = np.unravel_index(int(np.argmax(window)), corr.shape)
    return (int(dy) - h if dy > h // 2 else int(dy)), (int(dx) - w if dx > w // 2 else int(dx))


def _translate(rgba: FloatArray, dy: int, dx: int) -> FloatArray:
    out = np.zeros_like(rgba)
    h, w = rgba.shape[:2]
    if abs(dy) >= h or abs(dx) >= w:
        return out
    out[max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)] = rgba[
        max(-dy, 0) : h + min(-dy, 0), max(-dx, 0) : w + min(-dx, 0)
    ]
    return out


@dataclass
class Aligned:
    """Referencia y render recortados al bbox del bordado, a la escala de la referencia."""

    ref: FloatArray  # (H, W, 4)
    render: FloatArray  # (H, W, 4)
    ref_mask: BoolArray
    render_mask: BoolArray
    ref_bbox: tuple[int, int, int, int]
    scale: float  # px referencia / px render
    shift: tuple[int, int]
    bg_kind: str


def align(ref: FloatArray, render: FloatArray) -> Aligned:
    """Recorta ambas imágenes a su bordado y lleva el render a la malla de la referencia."""
    bg_kind, _ = background_kind(ref)
    rm, sm = embroidery_mask(ref), embroidery_mask(render)
    rb, sb = mask_bbox(rm), mask_bbox(sm)
    ref_c = ref[rb[1] : rb[3], rb[0] : rb[2]]
    ren_c = render[sb[1] : sb[3], sb[0] : sb[2]]
    size = (ref_c.shape[1], ref_c.shape[0])
    scale = size[0] / ren_c.shape[1]
    if (ren_c.shape[1], ren_c.shape[0]) != size:
        ren_c = _resize_rgba(ren_c, size)
    ref_m = rm[rb[1] : rb[3], rb[0] : rb[2]]
    ren_m = ren_c[..., 3] >= ALPHA_THRESHOLD if bg_kind == "transparent" else embroidery_mask(ren_c)
    dy, dx = phase_shift(
        ndimage.gaussian_filter(ref_m.astype(np.float32), 2.0),
        ndimage.gaussian_filter(ren_m.astype(np.float32), 2.0),
    )
    if (dy, dx) != (0, 0):
        ren_c = _translate(ren_c, dy, dx)
        ren_m = _translate(ren_m[..., None].astype(np.float32), dy, dx)[..., 0] > 0.5
    return Aligned(ref_c, ren_c, ref_m, ren_m, rb, scale, (dy, dx), bg_kind)


def composite(rgba: FloatArray, bg: float = NEUTRAL_BG) -> FloatArray:
    """Compone RGBA sobre un gris neutro (en sRGB, solo para medir y mostrar)."""
    a = rgba[..., 3:4]
    return rgba[..., :3] * a + bg * (1.0 - a)


# ------------------------------------------------------------------------- métricas
@dataclass
class Metrics:
    ssim: float
    delta_e: float
    delta_e_local: float
    hf_ref: float
    hf_render: float
    hist_distance: float
    percentiles_ref: tuple[float, float, float]
    percentiles_render: tuple[float, float, float]
    mask_iou: float
    extra: dict[str, float] = field(default_factory=dict)

    @property
    def hf_ratio(self) -> float:
        return self.hf_render / max(self.hf_ref, 1e-9)

    def table(self) -> str:
        pr, ps = self.percentiles_ref, self.percentiles_render
        rows = [
            ("SSIM de luminancia", f"{self.ssim:.4f}", "1 = idéntico"),
            ("ΔE2000 medio (píxel)", f"{self.delta_e:.2f}", "zona bordada"),
            (f"ΔE2000 medio (σ={LOCAL_SIGMA_PX:g}px)", f"{self.delta_e_local:.2f}", "color local"),
            ("Energía HF referencia", f"{self.hf_ref:.5f}", ""),
            ("Energía HF render", f"{self.hf_render:.5f}", ""),
            ("Energía HF render/ref", f"{self.hf_ratio:.3f}", "1 = igual (hilo y torsión)"),
            ("Histograma L* (EMD)", f"{self.hist_distance:.2f}", "0 = igual (especular)"),
            ("L* p5/p50/p95 referencia", f"{pr[0]:.1f} / {pr[1]:.1f} / {pr[2]:.1f}", ""),
            ("L* p5/p50/p95 render", f"{ps[0]:.1f} / {ps[1]:.1f} / {ps[2]:.1f}", ""),
            ("IoU de las máscaras", f"{self.mask_iou:.4f}", "escala y ancho de hilo"),
        ]
        w0 = max(len(r[0]) for r in rows)
        w1 = max(len(r[1]) for r in rows)
        line = f"+-{'-' * w0}-+-{'-' * w1}-+-{'-' * 28}-+"
        out = [line, f"| {'Métrica':<{w0}} | {'Valor':<{w1}} | {'Nota':<28} |", line]
        out += [f"| {a:<{w0}} | {b:<{w1}} | {c:<28} |" for a, b, c in rows]
        out.append(line)
        return "\n".join(out)


def _ssim(a: FloatArray, b: FloatArray) -> float:
    try:
        from skimage.metrics import structural_similarity
    except ImportError:  # sin el extra [dev]: SSIM gaussiano equivalente
        return _ssim_fallback(a, b)
    return float(
        structural_similarity(a, b, data_range=1.0, gaussian_weights=True, sigma=1.5,
                              use_sample_covariance=False)
    )  # fmt: skip


def _ssim_fallback(a: FloatArray, b: FloatArray) -> float:
    c1, c2 = 0.01**2, 0.03**2

    def blur(x: FloatArray) -> FloatArray:
        return ndimage.gaussian_filter(x, 1.5, truncate=3.5)

    mu_a, mu_b = blur(a), blur(b)
    va, vb = blur(a * a) - mu_a**2, blur(b * b) - mu_b**2
    cov = blur(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2))
    return float(s.mean())


def compute_metrics(al: Aligned) -> Metrics:
    """Calcula las métricas sobre imágenes ya alineadas."""
    ref_rgb, ren_rgb = composite(al.ref), composite(al.render)
    ref_l, ren_l = ref_rgb @ LUMA, ren_rgb @ LUMA
    zone = al.ref_mask & al.render_mask
    union = al.ref_mask | al.render_mask
    lab_r, lab_s = rgb_to_lab(ref_rgb), rgb_to_lab(ren_rgb)
    de = float(delta_e2000(lab_r[zone], lab_s[zone]).mean())
    sig = (LOCAL_SIGMA_PX, LOCAL_SIGMA_PX, 0)
    de_local = float(
        delta_e2000(
            rgb_to_lab(ndimage.gaussian_filter(ref_rgb, sig))[zone],
            rgb_to_lab(ndimage.gaussian_filter(ren_rgb, sig))[zone],
        ).mean()
    )

    def hf(lum: FloatArray) -> float:
        high = lum - ndimage.gaussian_filter(lum, HF_SIGMA_PX)
        return float((high[zone] ** 2).mean())

    lr, ls = lab_r[..., 0][zone], lab_s[..., 0][zone]
    hr = np.cumsum(np.histogram(lr, bins=100, range=(0, 100))[0]) / max(lr.size, 1)
    hs = np.cumsum(np.histogram(ls, bins=100, range=(0, 100))[0]) / max(ls.size, 1)
    pr = np.percentile(lr, [5, 50, 95])
    ps = np.percentile(ls, [5, 50, 95])
    return Metrics(
        ssim=_ssim(ref_l, ren_l),
        delta_e=de,
        delta_e_local=de_local,
        hf_ref=hf(ref_l),
        hf_render=hf(ren_l),
        hist_distance=float(np.abs(hr - hs).sum()),
        percentiles_ref=(float(pr[0]), float(pr[1]), float(pr[2])),
        percentiles_render=(float(ps[0]), float(ps[1]), float(ps[2])),
        mask_iou=float(zone.sum()) / max(float(union.sum()), 1.0),
    )


# -------------------------------------------------------------------------- recortes
def pick_crops(
    al: Aligned, design: str | Path | None, size: int = CROP_SIZE
) -> list[tuple[str, int, int]]:
    """Elige tres recortes (satén curvo, tatami, superposición) como (nombre, x, y).

    Con `design` se usan las puntadas: el tatami es la ventana con más puntadas
    paralelas de un solo hilo, el satén curvo la de mayor dispersión angular con
    un solo hilo, y la superposición la que mezcla más bloques de color. Sin
    diseño se reparten tres ventanas sobre la zona bordada.
    """
    h, w = al.ref_mask.shape
    size = min(size, h, w)
    if design is None:
        ys, xs = np.nonzero(al.ref_mask)
        picks = []
        for name, q in (("recorte A", 0.25), ("recorte B", 0.5), ("recorte C", 0.75)):
            cx, cy = int(np.quantile(xs, q)), int(np.quantile(ys[xs >= np.quantile(xs, q)], 0.5))
            picks.append((name, int(np.clip(cx - size // 2, 0, w - size)),
                          int(np.clip(cy - size // 2, 0, h - size))))  # fmt: skip
        return picks

    from embroidery_renderer.parser import load_stitches

    st = load_stitches(design)
    bx0, by0, bx1, _ = st.bounds
    ppm = w / max(bx1 - bx0, 1e-6)
    mid = (0.5 * (st.p0 + st.p1) - np.array([bx0, by0], np.float32)) * ppm
    d = st.p1 - st.p0
    ang2 = 2.0 * np.arctan2(d[:, 1], d[:, 0])
    step = size // 3
    nx, ny = max((w - size) // step + 1, 1), max((h - size) // step + 1, 1)
    best: dict[str, tuple[float, int, int]] = {}
    for iy in range(ny):
        for ix in range(nx):
            x0, y0 = ix * step, iy * step
            inside = (
                (mid[:, 0] >= x0) & (mid[:, 0] < x0 + size)
                & (mid[:, 1] >= y0) & (mid[:, 1] < y0 + size)
            )  # fmt: skip
            n = int(inside.sum())
            cover = float(al.ref_mask[y0 : y0 + size, x0 : x0 + size].mean())
            if n < 50 or cover < 0.6:
                continue
            blocks = np.bincount(st.thread_index[inside])
            share = blocks / n
            dominant = float(np.max(share))
            conc = float(np.hypot(np.cos(ang2[inside]).mean(), np.sin(ang2[inside]).mean()))
            scores = {
                "tatami": n * conc**4 * dominant**4 * cover,
                "satén curvo": n * (1.0 - conc) * dominant**4 * cover,
                "superposición": n * float((share > 0.12).sum() - 1) * cover,
            }
            for name, score in scores.items():
                if name not in best or score > best[name][0]:
                    best[name] = (score, x0, y0)
    return [(n, best[n][1], best[n][2]) for n in ("satén curvo", "tatami", "superposición")
            if n in best]  # fmt: skip


# --------------------------------------------------------------------------- lámina
def _font(size: int = 15) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Fuente con acentos si el sistema tiene alguna TrueType habitual."""
    for name in ("DejaVuSans.ttf", "arial.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _to_img(rgb: FloatArray) -> Image.Image:
    return Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")


def build_sheet(
    al: Aligned, crops: list[tuple[str, int, int]], size: int = CROP_SIZE
) -> Image.Image:
    """Fila 1: referencia, render y diferencia de luminancia ×DIFF_GAIN.
    Fila 2: recortes al 100 % con referencia y render lado a lado."""
    ref_rgb, ren_rgb = composite(al.ref), composite(al.render)
    diff = np.clip(np.abs(ref_rgb @ LUMA - ren_rgb @ LUMA) * DIFF_GAIN, 0, 1)
    size = min(size, *al.ref_mask.shape)
    pad, label_h = 12, 26
    cell_w = 2 * size + 4
    total_w = max(3 * cell_w + 4 * pad, 1200)
    panel_w = (total_w - 4 * pad) // 3
    h, w = al.ref_mask.shape
    panel_h = round(panel_w * h / w)
    sheet = Image.new("RGB", (total_w, panel_h + size + 2 * label_h + 3 * pad), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    font = _font()
    panels = [
        ("Referencia", _to_img(ref_rgb)),
        ("Render", _to_img(ren_rgb)),
        (f"Diferencia de luminancia ×{DIFF_GAIN:g}", _to_img(np.repeat(diff[..., None], 3, -1))),
    ]
    for i, (title, img) in enumerate(panels):
        x = pad + i * (panel_w + pad)
        draw.text((x, 4), title, fill=(230, 230, 230), font=font)
        sheet.paste(img.resize((panel_w, panel_h), Image.Resampling.LANCZOS), (x, label_h))
        if i < 2:
            box = ImageDraw.Draw(sheet)
            k = panel_w / w
            for _, cx, cy in crops:
                box.rectangle(
                    [x + cx * k, label_h + cy * k, x + (cx + size) * k, label_h + (cy + size) * k],
                    outline=(255, 220, 0),
                )
    y = label_h + panel_h + pad
    for i, (name, cx, cy) in enumerate(crops[:3]):
        x = pad + i * (cell_w + pad)
        draw.text(
            (x, y + 4), f"{name} · 100 % · referencia | render", fill=(230, 230, 230), font=font
        )
        sl = (slice(cy, cy + size), slice(cx, cx + size))
        sheet.paste(_to_img(ref_rgb[sl]), (x, y + label_h))
        sheet.paste(_to_img(ren_rgb[sl]), (x + size + 4, y + label_h))
    return sheet


def compare_files(
    reference: str | Path,
    render: str | Path,
    output: str | Path | None = "comparison.png",
    design: str | Path | None = None,
) -> Metrics:
    """Alinea, mide y (opcionalmente) escribe la lámina de comparación."""
    al = align(load_rgba(reference), load_rgba(render))
    metrics = compute_metrics(al)
    metrics.extra.update(scale=al.scale, shift_y=al.shift[0], shift_x=al.shift[1])
    if output is not None:
        build_sheet(al, pick_crops(al, design)).save(output)
    return metrics


def utf8_stdout() -> None:
    """Evita errores de codificación en consolas Windows (cp1252) al imprimir Δ, σ..."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Compara un render con una referencia.")
    ap.add_argument("reference")
    ap.add_argument("render")
    ap.add_argument("-o", "--output", default="comparison.png")
    ap.add_argument("--design", help="Archivo de bordado, para elegir los recortes por contenido.")
    args = ap.parse_args(argv)
    kind, _ = background_kind(load_rgba(args.reference))
    m = compare_files(args.reference, args.render, args.output, args.design)
    print(f"Fondo de la referencia: {kind}")
    shift = f"({m.extra['shift_x']:.0f}, {m.extra['shift_y']:.0f})"
    print(f"Escala aplicada al render: ×{m.extra['scale']:.4f}; traslación corregida: {shift} px")
    print(m.table())
    print(f"Lámina: {args.output}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
