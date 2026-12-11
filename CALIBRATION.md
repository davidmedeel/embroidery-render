# Calibración

Los valores por defecto de `RenderOptions` (y `presets/calibrated.toml`) se ajustaron contra
renders de referencia de un software comercial de digitalización, a 300 dpi (11,81 px/mm) y con
fondo transparente. Las referencias y sus diseños no se distribuyen con el repositorio.

## Método

1. **Alineación** (`tools/compare.py`): segmentación del bordado, recorte al bbox, reescalado del
   render y corrección de traslación por correlación de fase. La orientación del eje Y se comprobó
   comparando siluetas: IoU 0,97 sin invertir frente a 0,44 invertido, así que no se invierte.
2. **Perfiles de brillo.** Con el G-buffer se midió el brillo medio de la referencia en función de
   la posición a lo largo de la puntada (`u/L`), a lo ancho del hilo (`v`) y de la dirección de la
   puntada. De ahí salieron tres decisiones del modelo:
   - la luz llega desde arriba a la derecha (azimut ≈ 60°), no desde arriba a la izquierda;
   - cada puntada está arqueada y el brillo sigue al arco, lo que añadió los parámetros `loft` y
     `loft_shape` y la oclusión ligada al arco;
   - el brillo es sobre todo un lóbulo ancho teñido con el color del hilo, más un lóbulo blanco débil.
3. **Optimización** (`tools/calibrate.py`): búsqueda coordenada en el orden manual (ancho de
   hilo, luz, especular, AO, sombras, torsión, relieve) y refinamiento Nelder-Mead sobre 8
   ventanas densas de 320 px. Objetivo: `(1 − SSIM) + 0,01·ΔE2000` más tres términos que impiden
   ganar difuminando (perfil de brillo, energía de alta frecuencia e histograma).

## Resultado

| Referencia | SSIM de luminancia | ΔE2000 (σ = 4 px) | Energía HF render/ref | IoU de máscaras |
| --- | --- | --- | --- | --- |
| Diseño B (validación, no usado para ajustar) | 0,807 | 3,99 | 0,92 | 0,989 |

En las ventanas densas del diseño de calibración el SSIM por ventana pasó de 0,24 a 0,39. El SSIM
a escala de hilo es bajo por naturaleza: basta que una fila de puntadas quede desplazada medio
hilo respecto a la referencia para que la estructura local deje de coincidir, aunque el aspecto
sea el mismo.

## Decisiones para no sobreajustar

- Una segunda pasada del optimizador subió el SSIM de las ventanas a 0,42 llevando el ancho de
  hilo a 0,31 mm, pero empeoró en el diseño de validación (energía HF 1,33 frente a 0,92 y ΔE 4,6
  frente a 4,0). Se descartó y se mantuvo el juego anterior, con hilo de 0,42 mm.
- `thread_noise` se fija a mano (0,06): el ruido no correlacionado siempre empeora SSIM y ΔE por
  píxel, así que el optimizador lo anularía.
- No hay máscaras ni reglas específicas de ningún diseño.

## Diferencias conocidas con las referencias

- **Colores del archivo.** En el diseño de calibración, un hilo que el PES declara `#5c2625`
  aparece negro en la referencia. Para comparar se pasó `--colors`; el modelo no lo corrige.
- **Bordes.** Las referencias tienen alpha binario y bordes sin antialiasing; el render suaviza.
- **Plumetis (satén).** En la referencia las columnas de satén se ven más lisas y continuas que
  en el render, que marca más cada puntada. Es el punto en el que se sigue trabajando.
- **Arqueo.** `loft` = 0,55 mm es mayor de lo que haría un hilo real; reproduce el volumen
  exagerado de las referencias.
