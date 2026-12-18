"""Prepara la carpeta `web/` para publicarla (GitHub Pages o un servidor estático).

Construye el wheel del paquete en `web/wheels/`, escribe `web/wheels/latest.json` (lo lee
`worker.js` para instalarlo con micropip), copia el diseño de demo y genera las páginas de cada
idioma (inglés en la raíz, español en `es/`) con sus datos estructurados, `sitemap.xml` y
`robots.txt`:

* el conversor a PNG, `index.html`, desde `web/template.html` y `web/i18n.json`;
* bordado a vídeo, `video/index.html`, desde `web/template_video.html` y `web/i18n_video.json`
  (los textos que no define los toma de `i18n.json`).

    python tools/build_web.py
    python -m http.server -d web 8000
"""

from __future__ import annotations

import datetime
import html
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
SITE = "https://davidmedeel.github.io/embroidery-render/"
AUTHOR = {"@type": "Person", "name": "David Medel", "url": "https://davidmedel.es"}
# (plantilla, textos, subcarpeta) de cada página; la subcarpeta va tras la del idioma.
PAGES = (
    ("template.html", "i18n.json", ""),
    ("template_video.html", "i18n_video.json", "video/"),
)


def build_wheel(out: Path) -> Path:
    """Construye el wheel puro de Python con pip (o con uv si no hay pip)."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    pip = [sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(out), str(ROOT)]
    if subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True).returncode:
        pip = ["uv", "build", "--wheel", "-o", str(out), str(ROOT)]
    subprocess.run(pip, check=True)
    wheels = sorted(out.glob("embroidery_render-*.whl"))
    if not wheels:
        raise SystemExit("No se generó el wheel de embroidery_render.")
    return wheels[-1]


def fetch_dependency_wheels(out: Path) -> list[str]:
    """Descarga de PyPI los wheels puros de las dependencias que no trae Pyodide.

    Servirlos desde la propia web evita que el navegador consulte PyPI en cada visita.
    """
    names = []
    for package in ("pyembroidery",):
        with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/json", timeout=30) as resp:
            info = json.load(resp)
        wheel = next(
            u
            for u in info["urls"]
            if u["packagetype"] == "bdist_wheel" and "none-any" in u["filename"]
        )
        target = out / wheel["filename"]
        if not target.exists():
            with urllib.request.urlopen(wheel["url"], timeout=60) as resp:
                target.write_bytes(resp.read())
        names.append(wheel["filename"])
    return names


def _faq_html(items: list[list[str]]) -> str:
    return "\n      ".join(
        f'<details class="faq"><summary>{html.escape(q)}</summary><p>{html.escape(a)}</p></details>'
        for q, a in items
    )


def _jsonld(t: dict[str, object], url: str, version: str) -> str:
    faq = t["faq"]
    assert isinstance(faq, list)
    graph = [
        {
            "@type": "WebApplication",
            "name": t.get("app_name", "embroidery-render"),
            "url": url,
            "inLanguage": t["lang"],
            "description": t["meta_description"],
            "applicationCategory": "DesignApplication",
            "operatingSystem": "Any (web browser)",
            "browserRequirements": "Requires JavaScript and WebAssembly",
            "softwareVersion": version,
            "isAccessibleForFree": True,
            "offers": {"@type": "Offer", "price": "0", "priceCurrency": "EUR"},
            "author": AUTHOR,
            "creator": AUTHOR,
            "image": SITE + "og.png",
            "sameAs": ["https://github.com/davidmedeel/embroidery-render"],
        },
        {
            "@type": "FAQPage",
            "inLanguage": t["lang"],
            "mainEntity": [
                {"@type": "Question", "name": q, "acceptedAnswer": {"@type": "Answer", "text": a}}
                for q, a in faq
            ],
        },
    ]
    text = json.dumps({"@context": "https://schema.org", "@graph": graph}, ensure_ascii=False)
    return text.replace("</", "<\\/")


def build_pages(version: str) -> None:
    """Genera las páginas de cada idioma, el sitemap y robots.txt."""
    base_strings = json.loads((WEB / "i18n.json").read_text(encoding="utf-8"))
    langs = {lang: t["path"] for lang, t in base_strings.items()}  # "" o "es/"
    home = {lang: SITE + prefix for lang, prefix in langs.items()}
    video = {lang: SITE + prefix + "video/" for lang, prefix in langs.items()}
    groups: list[dict[str, str]] = []
    for template_name, strings_name, sub in PAGES:
        template = (WEB / template_name).read_text(encoding="utf-8")
        strings = json.loads((WEB / strings_name).read_text(encoding="utf-8"))
        urls = {lang: SITE + prefix + sub for lang, prefix in langs.items()}
        groups.append(urls)
        for lang, prefix in langs.items():
            t = {**base_strings[lang], **strings.get(lang, {})}
            other = "es" if lang == "en" else "en"
            path = prefix + sub
            url = urls[lang]
            values = {k: html.escape(v, quote=True) for k, v in t.items() if isinstance(v, str)}
            values.update(
                url=url,
                url_en=urls["en"],
                url_es=urls["es"],
                site=SITE,
                year=str(datetime.date.today().year),
                base="../" * path.count("/") or "./",
                other_url=urls[other],
                other_lang=other,
                home_url=home[lang],
                video_url=video[lang],
                faq_html=_faq_html(t["faq"]),
                jsonld=_jsonld(t, url, version),
            )
            page = template
            for key, value in values.items():
                page = page.replace("{{" + key + "}}", value)
            missing = sorted({m.split("}}")[0] for m in page.split("{{")[1:]})
            if missing:
                raise SystemExit(f"Faltan textos en {template_name} ({lang}): {missing}")
            out = WEB / path / "index.html"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(page, encoding="utf-8")
    entries = "".join(
        f"  <url><loc>{u}</loc>"
        + "".join(
            f'<xhtml:link rel="alternate" hreflang="{lg}" href="{v}"/>' for lg, v in urls.items()
        )
        + "</url>\n"
        for urls in groups
        for u in urls.values()
    )
    (WEB / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
        'xmlns:xhtml="http://www.w3.org/1999/xhtml">\n' + entries + "</urlset>\n",
        encoding="utf-8",
    )
    robots = f"User-agent: *\nAllow: /\nSitemap: {SITE}sitemap.xml\n"
    (WEB / "robots.txt").write_text(robots, encoding="utf-8")


def main() -> None:
    wheel = build_wheel(WEB / "wheels")
    version = wheel.name.split("-")[1]
    deps = fetch_dependency_wheels(WEB / "wheels")
    (WEB / "wheels" / "latest.json").write_text(
        json.dumps({"wheel": wheel.name, "version": version, "deps": deps}), encoding="utf-8"
    )
    shutil.copyfile(ROOT / "examples" / "demo.pes", WEB / "demo.pes")
    build_pages(version)
    print(f"web/ lista: {wheel.name} (versión {version})")


if __name__ == "__main__":
    main()
