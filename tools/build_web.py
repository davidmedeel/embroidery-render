"""Prepara la carpeta `web/` para publicarla (GitHub Pages o un servidor estático).

Construye el wheel del paquete en `web/wheels/`, escribe `web/wheels/latest.json` (lo lee
`worker.js` para instalarlo con micropip) y copia el diseño de demo.

    python tools/build_web.py
    python -m http.server -d web 8000
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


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


def main() -> None:
    wheel = build_wheel(WEB / "wheels")
    version = wheel.name.split("-")[1]
    (WEB / "wheels" / "latest.json").write_text(
        json.dumps({"wheel": wheel.name, "version": version}), encoding="utf-8"
    )
    shutil.copyfile(ROOT / "examples" / "demo.pes", WEB / "demo.pes")
    print(f"web/ lista: {wheel.name} (versión {version})")


if __name__ == "__main__":
    main()
