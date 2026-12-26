# Calibración

Desde la versión 2.0 el hilo no se ajusta a ojo ni con un optimizador sobre un diseño entero: se
midió en el TrueView de Wilcom e4 con muestras hechas a propósito. Las muestras y las imágenes de
Wilcom no se distribuyen con el repositorio.

## Método

1. **Muestras mínimas.** Archivos PES con lo justo para ver una sola cosa cada vez: una puntada suelta
   en varios ángulos y largos, dos que se cruzan, filas paralelas, satenes y tatamis en gris, rojo y
   negro. Se dibujaron con el TrueView de Wilcom entre 1,5 y 300 px/mm.
2. **Forma antes que color.** Primero la silueta (ancho, torsión, extremos) y qué puntada tapa a cuál;
   después la luz, con la forma ya fija.
3. **Comprobación aparte.** Un PNG de 300 ppp exportado desde Wilcom y 22 diseños reales, que no
   intervinieron en el ajuste de la forma ni de la luz.

## Lo que se midió

| Qué | Resultado |
| --- | --- |
| Orden | Cada puntada tapa a las anteriores con su silueta. Sin sombras, oclusión ni altura. |
| Hilo | Dos cabos de 0,14 mm de radio, con el centro a 0,0585 mm del eje: entre 0,28 y 0,40 mm de ancho. |
| Torsión | Una vuelta cada 1,657 mm. La fase cambia de una puntada a otra. |
| Extremos | Rectos, sin redondear. |
| Arco | Pendiente `0,565·t − 0,168·t³` en los 2 mm de cada extremo; en medio, plano. |
| Luz | Una, a 45° (arriba a la derecha) y con 80,75° de elevación: casi de frente. |
| Color | `color·(A + D·N·L) + S·(N·H)ⁿ`, en sRGB: A = −2,347, D = 3,329, S = 0,459, n = 32,6. |
| Tinte | La luz es un poco cálida (1; 0,953; 0,934) y el blanco no pasa de 253. |
| Ancho extra | Un cuarto de píxel por cada lado. |
| Desplazamiento | Medio píxel a la izquierda del sentido de cosido. |

**El medio píxel** es lo que más costó ver. Wilcom dibuja el hilo como líneas de un píxel, en número
par, así que nunca queda centrado: cae hacia la izquierda de su sentido. En un relleno la ida se
acerca a la vuelta y las filas se ven agrupadas de dos en dos. Sin él, un relleno visto de lejos sale
con dos tonos más marcados que los de Wilcom.

Los dos tonos existen: un mismo relleno brilla más o menos según se cosa hacia un lado o hacia el
otro, porque cada fila deja a la vista un canto distinto de la anterior.

## Resultado

| Comprobación | Versión 1.7 | Versión 2.0 |
| --- | --- | --- |
| Diferencia de tono con Wilcom, retrato de 87.000 puntadas (media / p90, sobre 255) | 8,4 / 14,0 | 1,8 / 3,4 |

Contra el PNG de 300 ppp (2603 × 2256 px, 50.587 puntadas), con la versión 2.0:

- las siluetas coinciden al 99,2 % (intersección entre unión);
- la diferencia de color, suavizada a escala de hilo, tiene una mediana de 2,0 y un percentil 90 de 9,0
  sobre 255. Ese percentil lo marca un hilo que el PNG lleva en negro y el PES en granate;
- la correlación píxel a píxel de la textura es 0,73. No llega a 1 porque la fase de la torsión de cada
  puntada es arbitraria: la nuestra se calcula a partir de sus dos puntos de aguja.

## Lo que no se copia a propósito

- **Conectores.** Wilcom dibuja los corridos que unen dos objetos. Aquí se ocultan, salvo con
  `--show-travel`, que da lo mismo que su pantalla.
- **Puntadas largas guardadas como salto.** Wilcom no las dibuja; aquí sí, porque llevan hilo.
- **Color.** Con algunos PES, Wilcom toma los colores de la paleta fija de Brother en vez del RGB de
  cada hilo. Aquí se usa el RGB; `--palette pec` da lo otro.
