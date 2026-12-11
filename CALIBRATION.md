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
   - la luz llega desde arriba a la derecha (azimut ≈ 61°), no desde arriba a la izquierda;
   - cada puntada está arqueada y el brillo sigue al arco, lo que añadió los parámetros `loft` y
     `loft_shape` y la oclusión ligada al arco;
   - el brillo es sobre todo un lóbulo ancho teñido con el color del hilo, más un lóbulo blanco débil.
3. **Optimización** (`tools/calibrate.py`): búsqueda coordenada en el orden manual (ancho de
   hilo, luz, especular, AO, sombras, torsión, relieve) y refinamiento Nelder-Mead sobre 8
   ventanas densas de 320 px. Objetivo: `(1 − SSIM) + 0,01·ΔE2000` más tres términos que impiden
   ganar difuminando (perfil de brillo, energía de alta frecuencia e histograma).

## Resultado

Imagen completa, a la escala de cada referencia (`tools/compare.py`). El diseño A es el de la
primera calibración; el B se añadió después y la calibración final usa los dos a la vez
(`calibrate.py --extra`).

| Referencia | Versión | SSIM de luminancia | ΔE2000 (σ = 4 px) | Histograma L* (EMD) | Energía HF render/ref |
| --- | --- | --- | --- | --- | --- |
| A (tatami) | solo A | 0,726 | 3,08 | 2,71 | 0,86 |
| A (tatami) | conjunta | 0,733 | 2,32 | 2,00 | 0,62 |
| B (satén) | solo A | 0,811 | 4,14 | 1,70 | 1,04 |
| B (satén) | conjunta | 0,835 | 3,59 | 2,05 | 0,87 |

En las ventanas densas que usa el optimizador, el SSIM medio pasó de 0,418 a 0,479. El SSIM a
escala de hilo es bajo por naturaleza: basta que una fila de puntadas quede desplazada medio hilo
respecto a la referencia para que la estructura local deje de coincidir, aunque el aspecto sea el
mismo.

## Satén (plumetis)

La primera versión marcaba «dientes de peine» en las columnas de satén. Dos cambios de modelo:

- **Empaquetado (`packing`).** En un satén denso cada puntada queda tapada en más de la mitad por
  la siguiente y solo asomaba el canto de su cilindro, con normales extremas. Ahora `v` se
  recentra sobre la franja visible de cada hilo, como hilos apretados lado a lado.
- **Giro del hilo (`turn_shadow`).** Cada extremo de puntada sabe si el hilo sigue recto (tatami,
  pespunte) o invierte el sentido (satén), y puede oscurecerse en el segundo caso. La calibración
  conjunta lo dejó casi a cero (0,04): con el empaquetado y un lóbulo especular ancho ya no hacía
  falta. Se conserva como parámetro.

El error del perfil de brillo a lo largo de las puntadas de satén bajó de 0,065 a 0,042.

## Textura fina del hilo

Una tercera referencia de Wilcom (el diseño del coche, con un recorte ampliado a unos 13 px/mm)
mostró que al render le faltaba el detalle más fino: medida por bandas de frecuencia (diferencia
de gaussianas de σ 0,7 / 1,4 / 2,8 / 5,6 px), la banda más fina tenía el 70 % de la energía de
Wilcom y las otras tres coincidían. Ese detalle es la rendija oscura entre hilos vecinos y las
líneas inclinadas de la torsión. Se añadió un término de cavidad (`thread_cavity`):

- **`groove`** oscurece el borde de la franja visible de cada hilo (la posición la calcula el
  empaquetado).
- **`twist_groove`** dibuja la línea entre los cabos del hilo retorcido, con la misma fase que la
  torsión de las normales; `twist_freq` pasó de 1,27 a 2,5 vueltas/mm.

Los dos términos se dividen por su media, así que redistribuyen la luz (crestas más claras,
rendijas más oscuras) sin oscurecer el hilo. Con `groove` 0,6 y `twist_groove` 0,3 la banda fina
sube del 70 % al 85 % de Wilcom. En las ventanas de calibración el objetivo mejora en el diseño A
(0,734 → 0,731) y empeora un poco en Nike (0,627 → 0,639) y en el coche (0,518 → 0,532): a la
resolución de esas referencias el detalle fino cuenta como ruido para SSIM. Se eligieron a mano
por la comparación ampliada, no por el optimizador.

## Decisiones para no sobreajustar

- El optimizador tiende a adelgazar el hilo (0,31–0,35 mm): sube el SSIM, pero los bordes de las
  columnas quedan dentados y los pespuntes demasiado finos. Se fijó a mano en 0,40 mm.
- Los valores que el optimizador dejó muy lisos se corrigieron a mano mirando la energía de alta
  frecuencia: `spec_across` 2,5, `twist_depth` 0,08 y `thread_noise` 0,25. Este último queda fuera
  del optimizador porque el ruido no correlacionado siempre empeora SSIM y ΔE por píxel.
- No hay máscaras ni reglas específicas de ningún diseño.

## Diferencias conocidas con las referencias

- **Detalle fino en tatami.** La energía de alta frecuencia en el diseño A es 0,72 de la de la
  referencia: el render es más liso. Parte se debe a que la referencia tiene alpha binario y
  bordes sin antialiasing, y parte a que el contraste entre el centro y los extremos de cada
  puntada es menor en el render.
- **Anisotropía suave.** El lóbulo especular calibrado es ancho (`gloss` ≈ 4), así que el brillo
  de una columna cambia poco con su ángulo respecto a la luz. Es lo que muestran las referencias;
  con `--gloss` más alto el efecto Kajiya-Kay se acentúa.
- **Colores del archivo.** En el diseño A, un hilo que el PES declara `#5c2625` aparece negro en
  la referencia. Para comparar se pasó `--colors`; el modelo no lo corrige.
- **Manchas en satenes anchos.** Donde el satén cubre otras capas, el relieve de debajo produce
  zonas algo más oscuras; Wilcom las ilumina uniformes. Bajar `relief_strength` las reduce, pero
  empeora las demás referencias.
- **Arqueo.** `loft` ≈ 0,59 mm es mayor de lo que haría un hilo real; reproduce el volumen
  exagerado de las referencias.
