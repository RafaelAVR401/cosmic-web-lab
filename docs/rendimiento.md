# Rendimiento: perfilar, optimizar y volver a medir

La regla es medir antes de optimizar. Este informe sigue ese ciclo dos veces
con la simulación de referencia: 128³ partículas, malla de fuerza 256³ y
20 pasos.

**Máquina de las medidas:** 2 núcleos, Python 3.13, NumPy 2, Numba 0.68.
En tu portátil los tiempos absolutos serán otros, pero las proporciones
(qué parte pesa más) deberían parecerse. Para repetir las medidas:

```bash
uv run python scripts/profile_pm.py --n 128 --steps 20 --backend numpy
uv run python scripts/profile_pm.py --n 128 --steps 20 --backend numba
```

El script usa `cProfile` y ordena las funciones por tiempo acumulado. Para
mirar línea a línea dentro de una función, `line_profiler` (`kernprof -l -v`).

## 1. Punto de partida: NumPy puro

| Parte | Tiempo | Fracción |
| --- | --- | --- |
| Interpolación CIC de la fuerza (3 componentes) | 70,0 s | 68 % |
| Reparto CIC de la masa | 20,7 s | 20 % |
| Poisson (FFT de ida y vuelta) | 7,5 s | 7 % |
| Resto (kicks, drifts, factores de paso) | 4,5 s | 5 % |
| **Total** | **102,7 s** | |

El cuello de botella es el CIC, como era de esperar: el 88 % del tiempo se va
en repartir e interpolar. La FFT, que suele parecer la parte cara, apenas
pesa un 7 %.

¿Por qué es lento el CIC en NumPy? La versión vectorizada recorre las
partículas 8 veces (una por vecino) y crea en cada pasada arrays temporales
de 2 millones de elementos: índices, pesos y valores recogidos de la malla.
Es mucho tráfico de memoria para muy poca aritmética. Además, se calculan
los pesos de nuevo para cada componente de la fuerza.

## 2. Primera optimización: núcleos CIC con Numba

Se escriben el reparto y la interpolación como bucles explícitos compilados
con `@njit` (`cosmoweb/nbody/_numba_kernels.py`). Cada partícula se procesa
de una vez: un solo recorrido, sin arrays temporales.

- **Interpolación en paralelo** (`prange`): cada partícula escribe solo su
  fila del resultado, así que no hay condiciones de carrera.
- **Reparto en serie.** En paralelo, dos hilos pueden sumar a la vez en la
  misma celda y perder una suma. Se probó la solución estándar (una copia de
  la malla por bloque de partículas y sumarlas al final), y con 2 núcleos
  era más lenta que el bucle en serie: poner a cero y sumar 8 mallas de
  256³ cuesta más de lo que se gana.

| Reparto 128³ en malla 256³ | Tiempo por llamada |
| --- | --- |
| NumPy con `np.bincount` | 1,37 s |
| Numba, 8 copias en paralelo | 0,69 s |
| Numba en serie | 0,48 s |

Resultado: **36,7 s** (×2,8). Al volver a perfilar, el reparto y la
interpolación ya no dominan. Ahora pesa el cálculo del gradiente con
`np.roll` (5,9 s): cada componente crea dos copias completas de la malla
(134 MB cada una) solo para restarlas.

## 3. Segunda optimización: gradiente e interpolación fusionados

En lugar de calcular las tres mallas del gradiente y luego interpolarlas, un
núcleo de Numba calcula la diferencia centrada directamente en los 8 vecinos
de cada partícula (`interpolate_fd_gradient_numba`). El resultado es el mismo
(el test lo compara con la versión NumPy) y desaparecen las tres mallas del
gradiente y las seis llamadas a `np.roll` por paso.

| Parte | Tiempo | Fracción |
| --- | --- | --- |
| Fuerza en las partículas (gradiente + interpolación) | 9,4 s | 36 % |
| Poisson (FFT de ida y vuelta) | 7,9 s | 30 % |
| Reparto CIC | 5,2 s | 20 % |
| Resto | 3,7 s | 14 % |
| **Total** | **26,2 s** | |

## Resumen

| Versión | 64³ (malla 128³) | 128³ (malla 256³) | Speed-up en 128³ |
| --- | --- | --- | --- |
| NumPy | 9,9 s | 102,7 s | 1× |
| Numba, núcleos CIC | — | 36,7 s | 2,8× |
| Numba, gradiente fusionado | 2,9 s | 26,2 s | 3,9× |

La simulación completa desde la línea de comandos (condiciones iniciales,
20 pasos y 4 snapshots) tarda **39 s** y usa un pico de **1,5 GB** de
memoria. Cumple de sobra el objetivo de menos de 10 minutos.

Ahora el tiempo está repartido entre tres partes de peso parecido. Seguir
optimizando daría poco: la FFT ya es una librería optimizada y la fuerza
está limitada por los accesos aleatorios a memoria. El siguiente salto
vendría de reducir la malla (precisión) o de usar más núcleos.

## Memoria y disco

- Una malla de 256³ en float64 ocupa 134 MB, y su transformada de Fourier
  real, otros 135 MB. El pico de 1,5 GB sale de tener a la vez la densidad,
  el potencial, la transformada y los arrays de las partículas
  (2 millones × 3 × 8 bytes = 50 MB cada uno).
- Calcular la fuerza componente a componente, o fusionada, evita tener las
  tres mallas del gradiente a la vez (400 MB menos).
- Las posiciones se guardan siempre en float64: en float32, a 256 Mpc/h la
  precisión es de unos 10⁻⁵ Mpc/h, y el error se acumula paso a paso.
- Cada snapshot de 128³ ocupa unos 118 MB (posiciones y momentos en
  float64, velocidades en float32, con compresión gzip). La carpeta `data/`
  no va al repositorio.

## Conjunto de 200 simulaciones

Cada miembro de 64³ con 10 pasos tarda unos 2,3 s en un solo hilo. Con
`n_jobs = -1`, joblib lanza un proceso por núcleo, así que en una máquina de
2 núcleos las 200 simulaciones tardan unos 4 minutos y ocupan unos 200 MB.
Dentro de cada proceso la FFT y Numba usan un solo hilo: si cada proceso
intentara usar todos los núcleos, se pelearían entre ellos y todo iría más
lento.
