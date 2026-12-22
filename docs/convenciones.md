# Convenciones

Todo el código de `cosmoweb` usa las mismas unidades y convenciones.
Cualquier dato externo se convierte a ellas al leerlo, en un único sitio:
el módulo `cosmoweb.units`.

## Unidades

| Magnitud | Unidad | Notas |
| --- | --- | --- |
| Longitud | $\mathrm{Mpc}/h$ | Coordenadas comóviles |
| Masa | $M_\odot/h$ | |
| Velocidad | $\mathrm{km\,s^{-1}}$ | Velocidades peculiares |
| Número de onda $k$ | $h\,\mathrm{Mpc}^{-1}$ | |
| Espectro de potencias $P(k)$ | $(\mathrm{Mpc}/h)^3$ | |
| Densidad | $(M_\odot/h)\,(\mathrm{Mpc}/h)^{-3}$ | |

## El parámetro $h$

La constante de Hubble se escribe

$$
H_0 = 100\,h\ \mathrm{km\,s^{-1}\,Mpc^{-1}}.
$$

Al expresar longitudes en $\mathrm{Mpc}/h$ y masas en $M_\odot/h$, $h$
desaparece de casi todas las fórmulas. En particular, $H_0$ y la densidad
crítica actual valen siempre lo mismo, sea cual sea la cosmología:

$$
H_0 = 100\ \mathrm{km\,s^{-1}}\,(\mathrm{Mpc}/h)^{-1},
\qquad
\rho_\mathrm{crit} = \frac{3H_0^2}{8\pi G}
\approx 2.775\times10^{11}\ (M_\odot/h)\,(\mathrm{Mpc}/h)^{-3}.
$$

## Cosmología fiducial

Los valores por defecto de `Cosmology` son los de la cosmología fiducial
de Quijote:

$$
\Omega_m = 0.3175,\quad \Omega_b = 0.049,\quad h = 0.6711,\quad
n_s = 0.9624,\quad \sigma_8 = 0.834.
$$

El universo es plano y se desprecia la radiación, de modo que
$\Omega_\Lambda = 1 - \Omega_m$ y

$$
E(a) \equiv \frac{H(a)}{H_0} = \sqrt{\Omega_m a^{-3} + \Omega_\Lambda},
\qquad
\Omega_m(a) = \frac{\Omega_m a^{-3}}{E^2(a)}.
$$

## Crecimiento lineal

El factor de crecimiento se normaliza a $D(1) = 1$:

$$
D(a) = \frac{E(a)\,I(a)}{E(1)\,I(1)},
\qquad
I(a) = \int_0^a \frac{\mathrm{d}a'}{\left[a' E(a')\right]^3},
$$

y la tasa de crecimiento se obtiene derivando esa expresión de forma
exacta:

$$
f(a) \equiv \frac{\mathrm{d}\ln D}{\mathrm{d}\ln a}
= -\frac{3}{2}\,\Omega_m(a) + \frac{1}{a^2 E^3(a)\, I(a)}
\approx \Omega_m(a)^{0.55}.
$$

## Espectro de potencias lineal

$$
P(k, a) = A\, k^{n_s}\, T^2(k)\, D^2(a),
$$

con $T(k)$ el ajuste sin oscilaciones bariónicas de Eisenstein & Hu
(1998) y la amplitud $A$ fijada para que $\sigma(R = 8\ \mathrm{Mpc}/h) = \sigma_8$
hoy, donde

$$
\sigma^2(R) = \frac{1}{2\pi^2}\int_0^\infty k^3 P(k)\, W^2(kR)\,\mathrm{d}\ln k,
\qquad
W(x) = \frac{3\,(\sin x - x\cos x)}{x^3}.
$$

Para $x < 10^{-3}$ se usa el desarrollo $W(x) \approx 1 - x^2/10$, que
evita la cancelación catastrófica.

## Datos externos

| Fuente | Longitudes | Masas | Conversión |
| --- | --- | --- | --- |
| IllustrisTNG | $\mathrm{ckpc}/h$ | $10^{10}\,M_\odot/h$ | `KPC_TO_MPC` y `TNG_MASS_UNIT` |

## Convención de Fourier

Una caja periódica de lado $L$ se divide en $N^3$ celdas de lado
$\Delta = L/N$ y volumen $V_c = \Delta^3$. El volumen total es $V = L^3$.

| Magnitud | Definición |
| --- | --- |
| Modo fundamental | $k_f = 2\pi/L$ |
| Frecuencia de Nyquist | $k_\mathrm{Ny} = \pi N/L$ |
| Vectores de onda permitidos | $\mathbf{k} = k_f\,(n_x, n_y, n_z)$, con $n_i \in \mathbb{Z}$ |

La transformada continua y su aproximación discreta son

$$
\delta_\mathbf{k} = \int \delta(\mathbf{x})\, e^{-i\mathbf{k}\cdot\mathbf{x}}\,\mathrm{d}^3x
\;\approx\; V_c \cdot \texttt{rfftn}(\delta_\mathbf{x}),
\qquad
\delta_\mathbf{x} = \texttt{irfftn}\big(\delta_\mathbf{k}^\mathrm{DFT}\big),
$$

donde `rfftn` no está normalizada e `irfftn` incluye el factor $1/N^3$.
El espectro de potencias se define y se estima como

$$
\langle \delta_\mathbf{k}\, \delta^*_{\mathbf{k}'} \rangle
= (2\pi)^3\, \delta_D(\mathbf{k} - \mathbf{k}')\, P(k),
\qquad
\hat P(k) = \frac{\left\langle \lvert \delta_\mathbf{k} \rvert^2 \right\rangle_\text{capa}}{V}.
$$

Se usa la FFT real (`scipy.fft.rfftn`), que guarda solo la mitad del
espacio de Fourier: forma $(N, N, N/2 + 1)$. Al promediar en capas de
$k$, los planos $k_z = 0$ y $k_z = k_\mathrm{Ny}$ cuentan una vez y el
resto dos veces, para representar la esfera completa. El error por
varianza cósmica de una capa con $N_\text{modos}$ modos es

$$
\frac{\sigma_P}{P} = \sqrt{\frac{2}{N_\text{modos}}}.
$$

### Generación de un campo gaussiano

Si $w_\mathbf{x}$ es ruido blanco real de varianza 1, su DFT cumple
$\langle \lvert W_\mathbf{k} \rvert^2 \rangle = N^3$. Multiplicando cada
modo por $\sqrt{P(k)/V_c}$:

$$
\delta_\mathbf{k}^\mathrm{DFT} = W_\mathbf{k}\,\sqrt{\frac{P(k)}{V_c}}
\quad\Longrightarrow\quad
\frac{\left\langle \lvert V_c\, \delta_\mathbf{k}^\mathrm{DFT} \rvert^2 \right\rangle}{V}
= \frac{V_c^2 \cdot N^3 \cdot P(k)/V_c}{N^3\, V_c} = P(k).
$$

Partir de ruido real garantiza la simetría hermítica
$\delta_{-\mathbf{k}} = \delta^*_\mathbf{k}$, y la misma semilla da las
mismas fases para cualquier espectro.

### Desplazamientos de Zel'dovich

Cada partícula parte de un punto $\mathbf{q}$ de la malla regular:

$$
\boldsymbol{\Psi}_\mathbf{k} = \frac{i\mathbf{k}}{k^2}\,\delta_\mathbf{k}
\quad\Longrightarrow\quad
\delta = -\nabla\cdot\boldsymbol{\Psi},
$$

$$
\mathbf{x} = \mathbf{q} + D(a)\,\boldsymbol{\Psi}(\mathbf{q}),
\qquad
\mathbf{v} = a\,H(a)\,f(a)\,D(a)\,\boldsymbol{\Psi}(\mathbf{q}).
$$

En los modos de Nyquist la derivada no está definida y la componente
correspondiente de $\boldsymbol{\Psi}_\mathbf{k}$ se anula. Las
velocidades peculiares $\mathbf{v}$ están en $\mathrm{km\,s^{-1}}$.
