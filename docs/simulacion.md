# Simulación particle-mesh

El paquete `cosmoweb.nbody` evoluciona las condiciones iniciales del módulo 1
desde $z = 49$ hasta hoy con un código *particle-mesh* (PM): la gravedad se
calcula en una malla con FFT, y las partículas se mueven con un integrador
leapfrog.

```bash
uv run cosmoweb simulate configs/test_32.yaml        # segundos
uv run cosmoweb simulate configs/fiducial_128.yaml   # alrededor de un minuto
```

## Variables y unidades

Las posiciones $\mathbf{x}$ son comóviles, en Mpc/h. En lugar de la
velocidad se integra el momento

$$
\mathbf{p} = a^2\,\frac{\mathrm{d}\mathbf{x}}{\mathrm{d}t},
$$

con el tiempo en unidades de $1/H_0$. Así $\mathbf{p}$ tiene unidades de
$H_0\,\mathrm{Mpc}/h = 100\ \mathrm{km\,s^{-1}}$ y la velocidad peculiar
es $\mathbf{v} = \mathbf{p}/a$. Los snapshots guardan las dos: `momenta`
(para continuar la simulación sin perder precisión) y `velocities` en km/s.

## Ecuaciones del movimiento

En coordenadas comóviles, con $E(a) = H(a)/H_0$, y usando $a$ como variable
de tiempo:

$$
\frac{\mathrm{d}\mathbf{x}}{\mathrm{d}a} = \frac{\mathbf{p}}{a^3 E(a)},
\qquad
\frac{\mathrm{d}\mathbf{p}}{\mathrm{d}a} = -\frac{\nabla\Phi}{a^2 E(a)},
\qquad
\nabla^2\Phi = \tfrac{3}{2}\,\Omega_m\,\delta .
$$

El potencial peculiar es $\phi = \Phi/a$. Separar el $1/a$ deja a $\Phi$ sin
dependencia explícita del tiempo, y la ecuación de Poisson queda con un
coeficiente constante.

## Un paso del algoritmo

1. **Reparto CIC.** Cada partícula es un cubo de lado $\Delta$ que reparte su
   masa entre los 8 puntos de malla vecinos, con pesos $1 - |d|$ por eje.
   De ahí sale $\delta = m/\bar m - 1$ en cada punto.
2. **Poisson en Fourier.** $\Phi_\mathbf{k} = -\tfrac32\Omega_m\,\delta_\mathbf{k}/k^2$,
   con $\Phi_{\mathbf{k}=0} = 0$.
3. **Gradiente.** $\mathbf{g} = -\nabla\Phi$ con diferencias centradas de
   segundo orden en la malla (por qué no en Fourier: ver más abajo).
4. **Interpolación CIC.** Se lleva $\mathbf{g}$ a cada partícula con los
   mismos pesos del reparto.
5. **Kick–drift–kick.** Medio kick, drift completo y otro medio kick con la
   fuerza nueva.

Usar el mismo kernel en el reparto y en la interpolación no es un detalle:
garantiza que una partícula no se ejerce fuerza a sí misma y que las fuerzas
entre pares son antisimétricas, así que el momento total se conserva hasta el
error de redondeo.

## Integrador: FastPM frente al estándar

Los factores de kick ($K$) y drift ($D$) se pueden calcular de dos formas:

- **Estándar:** las integrales $\int \mathrm{d}a/(a^2E)$ y
  $\int \mathrm{d}a/(a^3E)$, suponiendo la fuerza y el momento constantes
  durante el subpaso.
- **FastPM** (Feng et al. 2016): factores elegidos para que la solución
  lineal sea exacta con cualquier número de pasos. Con
  $G_p(a) = a^2 E(a) D(a) f(a)$ y $G_f(a) = \tfrac32\Omega_m D(a)$:

$$
D = \frac{D(a_1) - D(a_0)}{G_p(a_{1/2})},
\qquad
K = \frac{G_p(a_1) - G_p(a_0)}{G_f(a_\mathrm{fuerza})} .
$$

El test de convergencia (`scripts/convergence_steps.py`, 64³ partículas,
semilla 42) compara el P(k) final con el de 40 pasos:

| Pasos | FastPM, k < 0,15 | FastPM, 0,5–0,8 | Estándar, k < 0,15 | Estándar, 0,5–0,8 |
| --- | --- | --- | --- | --- |
| 5 | −1,8 % | −11,7 % | −39,7 % | −55,0 % |
| 10 | −0,6 % | −3,2 % | −21,3 % | −30,7 % |
| 20 | −0,2 % | −0,8 % | −7,4 % | −10,9 % |

Con FastPM, 20 pasos bastan (diferencia < 1 %); es el valor por defecto de
`configs/fiducial_128.yaml`. El esquema estándar ni siquiera ha convergido
con 40.

## Dos decisiones de diseño medidas, no supuestas

**La malla de fuerza es el doble de fina que la red de partículas.** Con la
misma resolución, el reparto y la interpolación CIC suavizan la fuerza a
escalas de unas pocas celdas. Un déficit de fuerza del 1 % se acumula: entre
$z = 49$ y $z = 0$ el campo crece unas 40 veces, y el P(k) acaba un 5–10 %
bajo incluso a escalas grandes.

**El gradiente se calcula con diferencias finitas, no en Fourier.** Con una
malla más fina que la red de partículas, el patrón regular de la red produce
potencia en la frecuencia de Nyquist de la malla. El gradiente de Fourier lo
multiplica por $k_\mathrm{Ny}$ y, al interpolar en las partículas, se mezcla
con los modos de escala grande. Test con una onda plana de desplazamiento:

| Malla / red | Fourier, modo 1 | Fourier, modo 4 | Finitas, modo 1 | Finitas, modo 4 |
| --- | --- | --- | --- | --- |
| 1× | 0,994 | 0,896 | 0,987 | 0,804 |
| 2× | 1,067 | 1,282 | 1,002 | 1,029 |
| 4× | 1,121 | 1,465 | 1,001 | 1,024 |

(fuerza medida / fuerza lineal exacta; 1 es lo correcto). Las diferencias
finitas atenúan la frecuencia de Nyquist ($\sin(k\Delta)/\Delta \to 0$) y
eliminan el problema.

## Validación

| Test | Qué comprueba | Resultado |
| --- | --- | --- |
| Masa en CIC | la suma de la malla es la masa total | exacto |
| Partícula sobre un punto | deja toda su masa en ese punto | exacto |
| Reparto e interpolación adjuntos | mismo kernel en las dos direcciones | 10⁻¹⁰ |
| Poisson con $\delta = A\cos(kx)$ | $\Phi = -(A/k^2)\cos(kx)$ | 10⁻¹⁰ |
| Fuerza de una masa puntual | ley $1/r^2$ entre 3 celdas y $L/8$ | ±3 % |
| Momento total | $\sum\mathbf{p} = 0$ | 10⁻¹⁰ relativo |
| Pancake de Zel'dovich | onda plana 1D hasta $a = 0{,}5$ (cruce en $a = 1$) | 1,5 % con 10 pasos |
| Crecimiento lineal con $\sigma_8 = 0{,}1$ | $P \propto D^2$ a $k < 0{,}1$ | ±2 % |
| Crecimiento con $\sigma_8 = 0{,}834$ | $P \propto D^2$ a $k < 0{,}05$ | ±10 % (32³) |
| Snapshot reproducible | repetir desde sus metadatos da los mismos bits | exacto |

**Suavizado a escalas pequeñas.** La fuerza de una masa puntual es un 40 % de
la newtoniana a una celda de distancia y prácticamente cero por debajo de
media celda: el PM no resuelve nada menor que unas 2 celdas de la malla de
fuerza. Por encima de $L/8$ pesan las imágenes periódicas de la fuente, que
tiran en sentido contrario (a $L/4$ la fuerza es un 7 % menor que $1/r^2$).

## Resolución frente a una referencia no lineal

`scripts/compare_reference.py` compara el P(k) a $z = 0$ de
`configs/fiducial_128.yaml` (128³ partículas, malla 256³) con el no lineal
de CAMB con halofit. Para eliminar la varianza cósmica, divide cada espectro
por su propio lineal: la simulación por el campo lineal exacto de su
realización, y halofit por el lineal de CAMB. El cociente de los dos es la
tabla siguiente (cuatro semillas):

| Banda de k (h/Mpc) | PM / halofit, media de 4 semillas | Dispersión entre semillas |
| --- | --- | --- |
| 0,03–0,15 | 0,99 | ±0,05 |
| 0,15–0,30 | 0,95 | ±0,04 |
| 0,30–0,50 | 0,95 | ±0,04 |
| 0,50–0,80 | 0,92 | ±0,05 |
| 0,80–1,20 | 0,81 | ±0,02 |
| 1,20–1,60 | 0,68 | ±0,01 |

Las semillas 1, 2, 3 y 42 dan cocientes distintos a escalas grandes porque,
en una caja de 256 Mpc/h, cuánto crece la potencia no lineal depende de los
pocos modos grandes de cada realización. Por eso una sola simulación no
basta para medir la resolución.

El PM sigue a la referencia dentro del 5–8 % hasta
$k \approx 0{,}8\ h/\mathrm{Mpc}$ y se separa claramente después: un 19 % por
debajo en 0,8–1,2 y un 32 % en 1,2–1,6. A esas escalas
($2\pi/k \lesssim 8$ Mpc/h, unas 8 celdas de la malla de fuerza) la fuerza
ya está suavizada y los halos no se forman con la densidad que tendrían. La referencia
también tiene error: halofit tiene una precisión de alrededor del 5 % a estas
escalas. Con el P(k) medio de Quijote para la cosmología fiducial (un fichero
de dos columnas, k y P) se hace la misma comparación con
`--reference fichero.txt`.

## Conjunto de entrenamiento

`uv run cosmoweb ensemble configs/ensemble_lh_64.yaml` genera 200
simulaciones de 64³ partículas en un hipercubo latino de
$\Omega_m \in [0{,}1;\ 0{,}5]$ y $\sigma_8 \in [0{,}6;\ 1{,}0]$ (los rangos del
hipercubo latino de Quijote). Cada miembro guarda su campo de densidad final
(64³, float32) y su P(k); `params.csv` resume los parámetros y las semillas.
El cálculo es reanudable: si se interrumpe, al volver a lanzarlo solo se
hacen los miembros que faltan.
