# Criterios preinscritos (niveles 2 y 3)

Se fijan aquí, antes de medir con modelos reales, para que los resultados puedan contradecirlos.

## H1 · La planta es una cola con latencia creciente y convexa

- **Medida:** latencia media W contra p (y contra λ) con el generador de carga, al menos 5 puntos, 20 min por punto.
- **Se sostiene si:** W crece con p en todos los puntos y la segunda diferencia es positiva en al menos 4 de 5 tramos.
- **Se rechaza si:** W deja de crecer o la curva es cóncava en la mayoría de los tramos (por ejemplo, porque el procesamiento por lotes absorbe la carga).

## H2 · La ganancia K depende del punto de operación

- **Medida:** escalones de +0,1 en p desde dos puntos de operación distintos, 20 réplicas cada uno.
- **Se sostiene si:** K en el punto más cargado supera al del menos cargado en más de una desviación estándar del ensamble.

## H3 · El análisis que ignora la fila sobreestima el margen

- **Medida:** con el regulador activo, subir g en pasos hasta que la desviación de p supere el doble de la desviación con g en el 30 % del límite endógeno.
- **Se sostiene si:** el g donde empieza la oscilación queda por debajo del límite que da el análisis con "retardo = solo servicio".
- **Se rechaza si:** el lazo real tolera ganancias iguales o mayores a ese límite.

## Lo que se declara de antemano

- s0 y s1 reales no son constantes: dependen de los tokens generados. Se reportan su media y su dispersión.
- En el nivel 3 el servidor atiende por lotes; el modelo M/G/1 de un servidor deja de ser exacto y se usa solo como referencia.
- Ningún dato institucional entra en las solicitudes: el generador usa una pregunta fija y genérica.
