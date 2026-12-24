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
  torsión de las normales.

Una cuarta referencia de Wilcom (un diseño con mucho tatami, a 9,4 px/mm) mostró que en el
tatami Wilcom ve el hilo como «cuentas» de cerca de 1 mm, aunque las puntadas midan 4 mm: es la
torsión, más espaciada y marcada de lo que se pensaba. Por eso `twist_freq` es 1,1 vueltas/mm y
`twist_groove` 0,55. En el satén, en cambio, las referencias muestran el hilo liso y brillante: la
estría se atenúa un 70 % en las puntadas que invierten el sentido en los dos extremos
(`SATIN_TWIST_DAMP`).

Los dos términos se dividen por su media, así que redistribuyen la luz (crestas más claras,
rendijas más oscuras) sin oscurecer el hilo. Con `groove` 0,6 la banda fina del coche sube del 70 %
al 83 % de Wilcom. En las ventanas de calibración el objetivo empeora algo: diseño A 0,734 → 0,737,
Nike 0,627 → 0,653, coche 0,518 → 0,550. A la resolución de esas referencias el detalle fino cuenta
como ruido para SSIM. Los valores se eligieron a mano con las comparaciones ampliadas, no con el
optimizador. En la referencia del dragón la captura está desplazada unos píxeles por zonas y el
SSIM por ventanas no es fiable; se usó solo para comparar a ojo.

## Acabado más suave (revisión general del sombreado)

Cuatro cambios generales, no ligados a ningún diseño:

- **Tatami sin rayas largas.** Los buffers intermedios mostraron que las rayas oscuras entre filas
  venían de la oclusión ambiental y del relieve: cada fila se apoya en parte sobre la anterior, la
  altura sube en escalera y la AO a escala fina pintaba filas alternas en negro. Las escalas de la
  AO pasan de {0,5; 1; 2} a {1; 2; 4} anchos de hilo y el relieve se calcula con un desenfoque de
  0,5 anchos de hilo (antes 0,35): siguen marcando capas y bordes, pero no el escalón entre filas.
  El surco entre hilos baja a 0,3 con una rampa más ancha. A cambio se añade `needle_dip`: un hueco
  oscuro con forma de huso donde una puntada continúa recta en la siguiente. En el tatami esos
  extremos están desfasados entre filas y dibujan el patrón escalonado.
- **Satén sedoso.** El surco y la estría de torsión se atenúan un 60 % y un 70 % en puntadas que
  invierten el sentido en los dos extremos. La frontera entre puntadas pesa menos en la AO
  (`EDGE_AO` 0,55 → 0,3, difuminado 0,08 → 0,15 anchos de hilo). El arco sube a `loft` 0,65 y el
  lóbulo especular se ensancha (`spec_across` 2,5 → 1,8, `gloss` 3,98 → 3,3).
- **Hilos claros con volumen.** Antes se recortaba la luz a 1: en el coche el 5,4 % de los píxeles
  bordados salía blanco puro (Wilcom: 0,2 %). Ahora un hombro tonal (`highlight_shoulder` 0,7)
  comprime suavemente la luz lineal por encima de 0,7 sin llegar a recortar. Blanco puro: coche
  1,1 %, dragón 0,6 %, Nike 0,2 %.
- **Menos micro-contraste.** Además de lo anterior, la normal del cilindro se evalúa hasta
  |v| = 0,88 (antes 0,92), lo que suaviza los bordes de cada hilo, y la estría de torsión usa un
  exponente 4 (antes 6), con líneas más anchas y blandas.

Objetivo en las ventanas de calibración, antes → después: diseño A 0,737 → 0,748, Nike
0,653 → 0,620, coche 0,550 → 0,479. Mejoran Nike y el coche; el diseño A empeora un poco porque su
referencia tiene más detalle fino que el render (HF 0,68).

## Hilos de traslado, tatami tejido y tono por color

**Auto-corte (`auto_trim_mm`, 2,5 mm).** Algunos archivos no traen TRIM entre dos objetos del mismo
color: el hilo sale de un remate de cierre y viaja con puntadas normales hasta el objeto
siguiente. Wilcom no lo dibuja. El parser busca el remate (dos o más puntadas de menos de 0,6 mm
que van y vuelven, tras al menos cinco puntadas seguidas) y el traslado que lo sigue (puntadas de
0,6 mm o más). Si el recorrido llega a `auto_trim_mm`, oculta las puntadas del traslado que cruzan
tela vacía: ningún otro hilo a menos de ~0,9 mm en al menos el 40 % de su interior. Lo que va por
dentro de otro objeto se conserva, porque lo tapa su relleno. Se probaron dos reglas más amplias y
se descartaron: «remate + puntada larga» ocultaba la primera puntada real de muchos rellenos, y
«puntada larga suelta» abría rendijas en los bordes del coche; en las cuatro referencias de Wilcom
esas puntadas sí se dibujan. Con la regla final, en los cinco diseños de prueba solo se oculta
el hilo entre el rombo y la llama del dragón, que en Wilcom cae sobre tela vacía.

**Tatami.** El surco entre filas se queda en el 70 % en rellenos (`FILL_GROOVE_SCALE`), el hueco del
punto de aguja sube a `needle_dip` 0,5 y `fill_bead` (0,12) da un brillo suave en el centro de cada
puntada recta, con media 1.

**Satén.** Surco al 25 % y estría de torsión al 15 % en puntadas que invierten el sentido en los
dos extremos; la frontera entre puntadas de satén pesa un 60 % menos en la AO.

**Tono por color.** Se comparó cada hilo con Wilcom: media, desviación, p5 y p95 de L*, tras alinear
el mapa de hilos del G-buffer con la referencia (`out/tones.py`, no publicado). Nelder-Mead sobre
ocho parámetros globales (67 evaluaciones) bajó el error de 23,9 a 18,2, pero dejó la luz ambiente
en su límite inferior. Se tomó un punto intermedio: `ambient` 0,24, `wrap` 0,32, `spec_tinted` 3,2,
`shininess` 0,17, `highlight_shoulder` 0,62 y `ao_strength` 0,62. En los hilos negros solo actúa el
lóbulo blanco; su exponente pasa a `gloss` 8 para que no aclare todo el hilo. El negro del diseño A
pasa de L* 16,1 a 14,1 de media (Wilcom: 13,7) y su ΔE de 1,9 a 1,1. ΔE medio de los colores: 2,06
→ 1,88. Sus brillos siguen unos 4 puntos de L* por debajo de Wilcom: subirlos aclara el hilo entero.

## Versión 1.1.0: diez referencias

Se añadieron seis diseños más con su render de Wilcom (texto, logotipos, personajes; hilos
negros, blancos, pastel y saturados). Cuatro conclusiones:

- **Sombreado.** Hilo a hilo, la luminosidad media difiere 0,2 puntos de L* y el contraste
  (σ de L*) queda al 99 % del de la referencia. No hizo falta reajustar la luz.
- **Torsión coherente.** Wilcom parte cada puntada de relleno en trazos de ~0,6 mm con cortes
  oscuros, y esos cortes se alinean entre filas vecinas formando diagonales sobre todo el
  relleno. La fase de la torsión se calcula ahora en coordenadas del bordado (`twist_phase`,
  con la dirección del hilo normalizada) en vez de desde el inicio de cada puntada, con
  `twist_freq` 1,5 y `twist_groove` 0,6. A 9–12 px/mm esas estrías de 0,6 mm se ven como las
  «cuentas» de la referencia del dragón.
- **Color de hilo.** Los errores grandes de color eran del archivo, no del sombreado. Un PES
  guarda el RGB de su lista de hilos y, aparte, el índice de la paleta Brother del bloque PEC.
  En 8 de las 10 referencias Wilcom usa el RGB del archivo (ΔE medio 1,7–3,0 frente a 4–13
  con la paleta PEC). En el cerdo y el cocodrilo se acerca más a la PEC, pero el coche, con el
  mismo formato y también sin nombres de hilo, va con el RGB. Como no hay regla que se pueda
  deducir del archivo, el valor por defecto es el RGB y `--palette pec` queda como opción.
- **Textura según escala.** La energía de alta frecuencia frente a Wilcom va de 0,6 (diseños
  pequeños a 11,8 px/mm) a 1,3 (diseños grandes a 8,9 px/mm). Wilcom parece atenuar el detalle
  fino al reducir la imagen; el render lo mantiene en milímetros.

## Satén ancho, puntadas largas y traslados

**Satén ancho.** Con el diseño Devil & Angel (satén de 7 mm) frente a Wilcom, las columnas anchas
salían como un tubo liso con una banda brillante: aspecto de plástico. En Wilcom cada hilo es
un cilindro con su propio brillo, roto en trazos por la torsión. Cuatro cambios, solo para
puntadas largas (`long_stitch_weight`: de 0 a 1 entre 3,5 y 7 mm):

- el arco deja de crecer a partir de 4 mm y baja con `(4 / L)^0,6` (`loft_amplitude`, la única
  fuente de la fórmula para el rasterizado, las normales y la oclusión);
- el empaquetado sombrea cada franja visible como un hilo entero (`LONG_PACK_ROUND` 0,8);
- se recupera el 70 % de la textura que el satén atenúa: surco, estría de torsión y frontera de AO
  (`LONG_SATIN_RESTORE`);
- la inclinación de la torsión se multiplica por 5 (`LONG_TWIST_BOOST` 4).

El detalle fino del Devil frente a Wilcom pasa de 0,34 a 0,50 y el ΔE local de 4,44 a 4,20. En
las diez referencias anteriores el SSIM medio no cambia (0,7119 → 0,7112).

**Puntadas largas guardadas como salto.** Sin la división automática del satén, las puntadas más
largas que el límite de la máquina se guardan como `STITCH, TRIM, JUMP, STITCH` (esta última de
longitud cero). Wilcom las dibuja como hilo. `_restore_long_stitches` las recupera cuando forman
tandas o siguen a puntadas largas del mismo satén. En el diseño de Pooh son 150 puntadas del swoosh.

**Colas de traslado.** Los traslados se guardan en saltos de unos 7 mm y a veces el último tramo
queda como una puntada. Esa puntada va en la misma dirección que el salto (menos de 3° en los 12
casos de Saitama) y con casi la misma longitud. `_jump_tails` la oculta al renderizar (menos de
6° y entre 0,5 y 1,6 veces el salto); `show_travel` la mantiene para el modo de visualización.

**Conexiones guardadas como puntada (Tanjiro, 1.2.1).** Al exportar a PES, Wilcom convierte
los conectores cortos entre objetos del mismo color en una sola puntada larga, sin corte. Al
abrir el PES los muestra; al guardar la imagen, no. En el Tanjiro unían el ceño, la nariz, la
boca y los ojos con líneas negras sobre la piel. `_connectors` las oculta al renderizar si:

- miden al menos 1,5 mm y 1,5 veces cada vecina;
- unen dos remates (ir y volver hasta caer a menos de 0,6 mm del inicio), o un remate y un giro
  brusco en cada extremo, o un remate y una puntada tres veces más larga que sus vecinas;
- no quedan tapadas por puntadas posteriores y no tienen al lado puntadas de su color paralelas y
  de longitud parecida (como las de un relleno).

Una regla solo de giros bruscos, sin remate, confundía puntadas de tatami en `car1` y se
descartó. Ocultas nuevas: Tanjiro 10, Spider 3, Charm 3, car1 1 (las de Charm y car1, dentro de
un relleno del mismo color) y ninguna en el resto. Métricas de las diez referencias sin cambios.

## Vídeo del bordado (1.3.0)

La animación renderiza el bordado una vez por fase (48 por defecto: cada cambio de color y los
colores largos partidos) y guarda, para cada píxel que cambia, la puntada que lo descubre. Para
que eso sea fiel, renderizar una ventana del diseño tiene que dar los mismos píxeles que la
imagen completa en esa zona. No pasaba: la fase de la torsión se medía desde la esquina de la
imagen y el grano y la variación por puntada salían de un generador aleatorio que dependía del
tamaño del buffer. Ahora la torsión y el grano usan coordenadas del diseño (`GBuffer.origin`) y
la variación por puntada un hash del número de puntada. El aspecto no cambia (brillo medio y
detalle fino iguales en Devil, Tanjiro y Pooh); solo se desplaza el dibujo del grano. Una ventana
queda a 0,05 niveles de media de la imagen completa, y los fotogramas de fase de la animación a
menos de 0,1.

## Conectores y satén (1.4.0)

Con Stranger Things a 300 ppp frente a la imagen de Wilcom quedaban tres conectores visibles:

- **Puentes cortos** (barra → coma con remate en triángulo, coma → 8 de 0,8 mm). `_bridges`
  oculta puntadas de 0,5 a 4 mm que salen de un objeto (≥ 2 puntadas anteriores cerca del
  inicio) y entran en otro del mismo color (≥ 2 posteriores cerca del final) cruzando tela
  desnuda (≥ 0,3 mm y ≥ 25 % de la puntada sin otra puntada del color encima). Se excluyen los
  giros de fila, las filas paralelas de longitud parecida y el satén partido (cadena colineal
  cuyos extremos coinciden con otra puntada).
- **Conector de 9 mm pegado al travesaño del 4.** Contaba como tapado porque lo rozaban los
  extremos del satén. Ahora una puntada posterior lo tapa sólo si pasa por encima (a menos de
  0,25 mm y al menos 0,2 mm dentro de sus extremos).
- Los conectores claramente largos (≥ 4 mm) admiten hasta dos puntadas cortas entre el remate y
  el conector.

Ocultas nuevas en los 17 diseños de prueba: entre 0 y 16 por diseño.

Satén (barra, 8-4 y letras azules, 11,81 px/mm): Wilcom tiene «detalle fino» 13,7–15,3 y el
nuestro 7,1–12,5, con manchas oscuras. Los surcos del satén estaban amortiguados al 25 % y la
torsión compartía fase entre puntadas vecinas, lo que dibujaba bandas diagonales. Ahora el surco
del satén es `groove × 3` (máx. 0,92) desde el 15 % de la franja, se apaga 0,6 mm antes de los
extremos con giro, cada puntada lleva un desfase de torsión propio y el grano de fibra se reduce
al 30 %. Resultado: barra 11,4, 8-4 13,2, R 14,6. Por debajo de 6 px/mm de salida el surco
vuelve al 25 % (a esa escala sólo añadía grano). El tatami no cambia.

## Satén claro y volumen de columna (1.4.2)

Con Jurassic Park y Evangelion (letras de satén blanco de 4,5–5 mm) frente a Wilcom a 300 ppp,
el satén blanco de 1.4.0 tenía más detalle fino que Wilcom (17,5 frente a 14,5 y 14,8 frente a
12,7) y le faltaba la sombra ancha de la columna (percentil 10: 186 frente a 169). El rojo de
Stranger seguía por debajo de Wilcom: el surco multiplicativo se ve mucho más en un hilo claro.
Ahora el surco y la estría del satén se multiplican por `1 − 0,6 · luminancia lineal` del hilo,
y `turn_shadow` sube de 0,044 a 0,45 (sólo actúa en los extremos donde el hilo gira, es decir,
en los bordes de las columnas). Resultado: Jurassic 12,1, Evangelion 8,6, barra de Stranger
11,0 y 8-4 12,5; el relleno no cambia. El efecto de espiga de las letras anchas venía de 1.3.0
y no lo causaba la torsión: es el reflejo de puntadas de ida y vuelta casi superpuestas, que
ahora queda más suave con el surco atenuado.

## Grosor del hilo y conectores (1.5.0)

- **Grosor del hilo 0,45 mm.** En el tatami abierto (Evangelion, Jurassic) las filas dejaban un
  9 % de tela a la vista con 0,40 mm (cobertura media 0,91 a cualquier resolución). Se veía como
  un rayado claro, muy marcado en imágenes pequeñas y en el vídeo. Con 0,45 mm la cobertura sube
  a 0,95 y el tatami se parece al de Wilcom. Con 0,50 mm el satén y el pespunte quedaban
  demasiado gruesos.
- **Conector en línea con el satén.** Las letras de WARNING acaban con una pasada horizontal y
  la puntada siguiente sigue recta hasta la letra de al lado. Es paralela a las filas y de
  longitud parecida, así que pasaba por una fila del satén. Ahora una puntada que sigue en línea
  (menos de 20°) a su anterior o a su siguiente no cuenta como fila (`_zigzag`).
- **Entrada por la esquina de un satén.** El extremo de un conector cae en la esquina del satén
  siguiente; su segunda y tercera pasada quedan a ~0,5 mm. El radio para comprobar que cada
  extremo está dentro de un objeto sube de 0,35 a 0,6 mm.
- Revisadas una a una las puntadas que se ocultan de más en 19 diseños de prueba: todas
  conectan dos objetos del mismo color.

## Letras pequeñas (1.5.1)

- **Conectores en THIRD IMPACT IMMINENT.** Tres casos que seguían a la vista:
  - T→H y A→C: la puntada sale del último pase del satén girando 9–24°, no recta. Ahora una
    fila tiene que volver hacia atrás (más de 150°) respecto a su anterior o su siguiente.
  - N→E y N→T: tras el conector hay un remate de 0,2 mm que vuelve atrás, y la puntada parecía
    la vuelta de una fila. Si la siguiente mide menos de `BRIDGE_LEN_MM[0]`, también la de
    después tiene que volver atrás.
  - La coincidencia con filas paralelas baja de 1 a 0,85 mm. Con proporciones a la longitud se
    ocultaban bordes de tatami (car1 pasaba de 10 a 86 puntadas); con 0,85 mm las nuevas son
    conectores (revisadas en car1, Jurassic y Evangelion).
- **Satén estrecho.** Con puntadas de 1–1,5 mm el surco hondo hacía que cada puntada se viera
  como una espira. Comparado con Wilcom: el surco baja a la mitad por debajo de 1,5 mm y vuelve
  al valor normal a 3 mm.

## Conectores en varias puntadas (1.5.2)

- **Spider Man Mask v2.** La punta de cada ojo acaba y el hilo cruza la tela negra en dos
  puntadas (1,2 y 1,4 mm) hasta el centro del aro, por donde sigue un traslado que el satén del
  aro tapa unas 900 puntadas después. Ninguna de las dos puntadas acaba dentro de un objeto, así
  que la regla de una sola puntada no las veía. Ahora se buscan cadenas de hasta 3 puntadas
  (`BRIDGE_CHAIN`), 6 mm en total.
- **Qué hace falta para que una cadena se oculte.** La puntada siguiente tiene que ir al menos
  1 mm (`BRIDGE_NEXT_MM`) bajo puntadas posteriores de su color que la crucen, y al menos dos
  distintas la tienen que tapar. Cada condición evita un fallo visto al probar:
  - sin exigir que las puntadas la crucen, se cortaban trozos de los contornos de doble pasada
    de Tanjiro, porque la vuelta del pespunte tapaba la ida;
  - sin el mínimo de 1 mm y dos puntadas, se cortaban líneas que se juntan en un cruce;
  - sin limitar las cadenas a este caso, se ocultaban tramos de la telaraña de Spider.
- Revisión: en 20 diseños, las puntadas nuevas que se ocultan quedan bajo otros objetos (no
  cambian la imagen), salvo las dos de cada ojo de Spider Man Mask v2.

## Traslados bajo la letra siguiente (1.5.3)

- **Maruchan Instant Lunch.** Las líneas finas de las letras («Maruchan», la s-t de «Instant», la
  n-c de «Lunch») tenían dos causas, y ninguna era un remate:
  - el traslado de pespunte de una letra a la siguiente (5-8 puntadas, unos 5 mm) va por debajo
    del satén de la letra siguiente. Su relieve marcaba una línea, y el trocito de 0,4-0,5 mm
    que cruza el hueco entre letras se veía como un conector;
  - la última fila de un tramo de satén, encima de otro tramo del mismo color, asoma casi
    entera. Con el empaquetado se sombreaba como un cilindro completo y su borde oscuro dibujaba
    una línea que cruza la letra.
- **Traslados.** Se ocultan las puntadas de un tramo de pespunte entre dos zigzags (10 mm como
  mucho, `BURIED_RUN_MM`) que tapan puntadas posteriores de su color, si lo cruzan o son filas de
  satén (que vuelven hacia atrás al entrar y al salir). Lo que queda al aire se oculta también si
  mide 1 mm o menos. En 21 diseños se ocultan entre 16 y 1.350 puntadas; las que no quedaban
  tapadas (23) están dentro de un relleno o satén de su color.
- **Última fila.** En las filas de satén el cilindro se limita a 0,4 de semiancho
  (`PACK_ROW_HALF`). Con 0,6 seguía viéndose una línea en la «u»; sin límite, todas. En las
  puntas en abanico (los hilos sueltos de eva o spider2) quedan algo más planos.

## Agujeros del relleno y puentes paralelos (1.5.4)

- **Evangelion Warning.** En la web el relleno negro salía con rayas blancas en diagonal y el PNG
  descargado no, aunque eran el mismo archivo. Eran agujeros del tatami (los extremos afinados
  de las puntadas, 0,1-0,2 mm) transparentes en el PNG: se ve lo que haya detrás, el fondo claro
  de la web o el gris del vídeo, y el visor oscuro los escondía. Se cierran los huecos de hasta
  0,25 mm (`PINHOLE_MM`) con el color del hilo más cercano en sombra (`PINHOLE_SHADE` 0,3). Con
  la media del color de alrededor se colaba el rojo de las letras en el negro.
- **T-H de «THIRD».** El puente de 1,3 mm se tomaba por una fila de un satén partido: la primera
  fila de la H tiene los dos extremos a 0,72 y 0,82 mm de los suyos (límite 0,85). Una fila de
  verdad se parece a las de los dos lados; si es la primera o la última, un extremo queda a una
  pasada (0,5 mm). Probado antes:
  - el límite proporcional a la longitud ocultaba puntas de espigas (car1, jurassic);
  - exigir los dos lados sin más cortaba contornos de doble pasada y la telaraña de Spider,
    por eso solo se aplica cuando lo que se parece son filas de zigzag;
  - la última fila de la ceja de Tanjiro está a 0,81 mm, como el puente, pero con un extremo a
    0,45 mm.
- Revisión: en 22 diseños el único cambio visible es el puente T-H (y uno diminuto en Jurassic).

## Hilos largos y patrones que no son conectores (1.7.0)

Muchos diseños navideños no llevan cortes: el hilo va de un objeto a otro cruzando el dibujo, sin
remate que lo delate, y las reglas anteriores (remates, puentes cortos) no lo veían.

**Solo cambia la imagen.** Las reglas actúan sobre los segmentos leídos, en memoria
(`extract_stitches`). El archivo no se escribe nunca y `--show-travel` dibuja todas sus puntadas;
`test_threads_are_hidden_only_in_the_image` lo comprueba.

- **Muestras.** 138 diseños para ajustar (116 navideños y los 22 de calibración) y otros 137 que no
  se usaron para elegir los umbrales. Se revisaron a ojo las diferencias. Al revisar la segunda
  salieron falsos positivos y se corrigieron, así que ya no es del todo ajena.
- **Hilo largo (`_long_travel`).** Se comparan líneas, no puntadas: un hilo de 20 mm puede ir en
  varias puntadas rectas. Se oculta la que no tiene al lado otras paralelas de longitud parecida y:
  - sus puntadas miden 5 mm o más y el doble que las de alrededor;
  - o 3,4 mm o más, 2,7 veces las de alrededor, y va al aire (2,2 veces si la línea mide 6 mm o
    más y ninguna puntada cercana se le parece);
  - o une dos objetos en zigzag (letras, bayas) y mide 12 mm como mucho;
  - o empieza o acaba un color con la punta suelta, mide 12 mm o más y otro color la cruza.
  Basta con un 5 % al aire si el salto es de 4 veces y no hay ninguna puntada parecida cerca: el
  hilo de 8 mm que sale de la «C» de un «Christmas» pasa casi entero por encima de la propia letra.
- **Hilo corto que sale de un remate.** Entre dos montones de nieve quedaba una puntada de 3,6 mm,
  casi igual que las filas de los dos. Si salen tres puntadas de 0,5 mm o menos justo antes (el
  nudo), no importa que haya filas parecidas cerca ni que el objeto siguiente empiece por su
  refuerzo, y decide la mitad central del hilo: las puntas siempre pisan los objetos. Además, otro
  hilo ya oculto no cuenta como bordado que lo tapa.
- **Lo que no es un hilo suelto**, con el diseño que obligó a cada excepción:
  - una puntada de longitud cero a mitad del hilo no lo parte en dos;
  - un trocito final no disimula el hilo: la media se pondera por la longitud. En la cara de un
    muñeco de nieve un hilo de 5,2 + 2,5 + 0,5 mm se quedaba en 2,7 mm de media;
  - un cable o una cadena dibujados a pespunte tienen alguna puntada suelta de 3,5 mm: por eso el
    salto de 2,2 exige 6 mm de línea;
  - las guías de un aplique quedan bajo su borde: hacen falta 6 mm seguidos al aire;
  - si hay 5 puntadas parecidas alrededor es un dibujo de puntadas largas (celosía, parachoques);
  - la primera pasada de un satén puede ir en línea con el hilo que llega a él: se conserva.
- **Bordado que se borraba antes.** `_bridges` tomaba por puentes puntadas que son del dibujo:
  - punto de cruz: 6.782 puntadas en un solo diseño. Se reconoce por sus dos direcciones
    perpendiculares y su longitud constante (`_cross_stitch_blocks`), y ahí no se buscan puentes;
  - bordes en zigzag abierto o doble, rayas y celosías: la puntada y sus dos vecinas se repiten
    cada 2-12 puntadas (`_motif`). Un conector es único;
  - rellenos decorativos: 10 puentes idénticos o más en un color (`_twins`). Con 6 volvían dos
    conectores entre letras de Evangelion Warning.
- **Puntos claros en un relleno.** La regla de 1.5.3 (`_buried_travel`) quita puntadas ya tapadas.
  Algunas son refuerzos cortos, lo que no se nota, pero en la rejilla negra de un coche se veían
  puntos claros: esas puntadas tapaban agujeros. Se conserva la puntada si al quitarla queda un
  agujero con hilo de su color en las ocho direcciones a 0,6 mm o menos (`_hole_fillers`). En la segunda
  muestra son 860 de 40.258. El hueco entre dos letras no está cerrado y se sigue limpiando.
- **Resultado frente a 1.6.0** (sin contar esas puntadas tapadas).

| Muestra | Diseños | Cambian | Hilo ocultado | Bordado recuperado |
|---|---|---|---|---|
| Navideños | 116 | 50 | 1,7 m | 13,0 m |
| Calibración | 22 | 2 | 1 cm | 0 |
| Segunda muestra | 137 | 58 | 1,4 m | 11,0 m |

- **Límites.** Con límites más flojos saltan 79 líneas más en 38 diseños: casi todas son refuerzos
  bajo un satén o líneas del dibujo, así que no se bajan. Un marco dibujado con pocas líneas sueltas muy largas puede perder algún tramo, y en
  una celosía irregular aún se oculta alguna puntada. Con `--show-travel` se ven.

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

### Cabos, marcas y saltos entre letras (1.7.1)

Tras rehacer las imágenes de la tienda aún se veía algún hilo. Eran tres casos:

- **Cabo.** El último hilo largo antes de un corte, cuatro veces más largo que lo anterior. En un copo
  de nieve eran 10 mm sobre el hexágono del centro: como quedaba entero encima de su propio relleno
  parecía bordado. Detrás no hay nada cosido, así que no une nada y se oculta.
- **Marcas de posición.** Puntadas de 25 mm o más, sin otras iguales cerca (hasta 119 mm en un árbol).
  Ninguna máquina las cose. Si hay cinco parecidas se conservan.
- **Salto entre letras.** Basta con tres veces la longitud de alrededor, antes cuatro. Si las puntas
  entran en los dos objetos decide la mitad central del hilo.

En 599 diseños (300 navideños y 299 del resto) cambian 20. Se revisaron a ojo y ninguno pierde parte
del dibujo.

**Lo que se probó y se descartó.** Quitar también las uniones de 1 mm entre dos satenes (el punto de
una «i» y su palo). No se distinguen de los dibujos hechos con piezas pegadas: en un copo de nieve
separaba las cuentas de los brazos y en un velero dejaba cortada la línea del casco. Se siguen viendo.
