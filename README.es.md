# embroidery-render

[![CI](https://github.com/davidmedeel/embroidery-render/actions/workflows/ci.yml/badge.svg)](https://github.com/davidmedeel/embroidery-render/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/davidmedeel/embroidery-render)](https://github.com/davidmedeel/embroidery-render/releases)

**Renderizador fotorrealista de archivos de bordado para Python.** Convierte archivos de bordado a
máquina (`.pes`, `.dst`, `.jef`, `.exp`, `.hus`, `.sew`) en vistas previas PNG realistas, con sombreado 3D del
hilo y solo con CPU. Sin GPU, sin OpenGL y sin drivers: funciona en cualquier servidor.

![El mismo archivo PES renderizado por Wilcom e4 (izquierda) y por embroidery-render (derecha), con un detalle ampliado de cada uno debajo](docs/comparison-wilcom.jpg)

*Mismo archivo PES: a la izquierda, la vista guardada desde **Wilcom e4**; a la derecha,
**embroidery-render**. Abajo, la misma zona de cada uno ampliada al doble.*

**[Pruébalo online](https://medelembroidery.com/es/tools/pes-a-png/)**: sube un PES, DST, JEF, EXP, HUS o SEW y descarga el PNG. Se ejecuta en tu navegador, el archivo no se sube a ningún servidor.
**[Bordado a vídeo](https://medelembroidery.com/es/tools/bordado-a-video/)** reproduce el
diseño puntada a puntada y lo descarga en MP4 o WebM.
**[Conversor de bordados](https://medelembroidery.com/es/tools/conversor-de-bordados/)** pasa un archivo entre PES, DST, JEF, EXP, HUS,
SEW y VP3. [Ver todas las herramientas](https://medelembroidery.com/es/tools/).

[Read in English](README.md)

## Instalación

```bash
git clone https://github.com/davidmedeel/embroidery-render.git
cd embroidery-render
pip install -e ".[fast]"     # numpy, Pillow, scipy, pyembroidery + numba (recomendado)
```

`pip install -e .` instala la versión NumPy pura y `pip install -e ".[dev]"` añade las
herramientas de test y calibración. Requiere Python 3.10 o superior.

## Uso

```bash
embroidery-render diseno.pes vista.png --width 1200
embroidery-render diseno.dst vista.png --bg fabric --colors "#203a8f,#f2b600"
```

```python
from embroidery_renderer import RenderOptions, render_file, render_pattern

imagen = render_file("diseno.pes", "vista.png", width=1600, bg="fabric")  # PIL.Image RGBA
```

Los flags (`--width`, `--px-per-mm`, `--padding`, `--supersample`, `--thread-width`,
`--twist-freq`, `--twist-depth`, `--groove`, `--twist-groove`, `--needle-dip`, `--palette`, `--auto-trim-mm`, `--show-travel`, `--shininess`, `--gloss`, `--ao-strength`, `--shadow-strength`,
`--shadow-softness`, `--light-angle`, `--light-elevation`, `--bg`, `--fabric-color`, `--colors`,
`--seed`, `--config`, `--debug-buffers`, `--timings`) están descritos en el
[README en inglés](README.md#command-line) y en `embroidery-render --help`.

**Vídeo.** Si la salida acaba en `.mp4`, `.webm` o `.mov`, se escribe un vídeo del diseño
bordándose sobre fondo `#D6D6D6` (requiere `pip install "embroidery-render[video]"`). `--speed`
fija las puntadas por minuto, de 60 a 240000 (por defecto 240000); también hay `--fps`,
`--keyframes` y `--max-duration`. El ancho por defecto del vídeo es 960 px.

```bash
embroidery-render diseno.pes bordado.mp4 --speed 30000
```

**Colores.** PES, JEF, HUS y SEW guardan el color de cada hilo. DST y EXP no: se usa una paleta de alto
contraste, se avisa por stderr y `--colors` la sustituye.

## Cómo funciona

1. **Parser:** solo hay hilo entre dos puntadas consecutivas; saltos, cortes y cambios de color no dibujan.
   Los hilos sueltos entre objetos (traslados, conectores, hilos largos sin cortar) se ocultan solo en la
   imagen: el archivo de bordado nunca se modifica y `--show-travel` los enseña.
2. **G-buffer:** cada puntada se rasteriza en orden de cosido (color, altura, tangente, `u`, `v`,
   cobertura e id) y se apoya sobre la altura media, aplastada, de lo que tiene debajo.
3. **Normales:** cilindro analítico, arqueo de la puntada, gradiente Sobel del relieve y torsión.
4. **Iluminación** en espacio lineal: Lambert envuelto y especular Kajiya-Kay de dos lóbulos.
5. **Oclusión y sombras:** AO multiescala y autosombra del relieve.
6. **Post:** fondo, sombra proyectada, reducción Lanczos y sRGB.

## Herramientas

```bash
python tools/compare.py referencia.png render.png --design diseno.pes -o comparison.png
python tools/calibrate.py referencia.png diseno.pes -o presets/calibrated.toml
python tools/benchmark.py
pytest
```

La calibración de los valores por defecto está en [CALIBRATION.md](CALIBRATION.md).

## Limitaciones

- No se simula la tela (ni tela visible entre puntadas ni fruncido).
- El hilo es un cilindro con torsión, no un haz de fibras.
- Vista ortográfica y una sola luz direccional.

## Licencia

[MIT](LICENSE).

© 2026 Desarrollado por [David Medel](https://davidmedel.es/)

## API HTTP

`embroidery_renderer/api.py` es un servicio FastAPI con límites de tamaño, puntadas, ancho y renders simultáneos.

```bash
pip install -e ".[fast,api]"
uvicorn embroidery_renderer.api:app --port 8000
curl -F file=@diseno.pes -F width=900 http://localhost:8000/render -o vista.png
```

El `Dockerfile` levanta el mismo servicio y lee el puerto de `$PORT`: se despliega tal cual en Cloud Run, Fly.io o cualquier alojamiento con Docker y 2 GB de memoria. `deploy/vercel` lo despliega en el plan gratuito de Vercel (uso personal, no comercial).

## Cambios

Ver [CHANGELOG.md](CHANGELOG.md) (en inglés). Versión actual: **1.7.0**.
