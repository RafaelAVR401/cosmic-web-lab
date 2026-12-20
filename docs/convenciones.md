# Convenciones

Todo el código de `cosmoweb` usa las mismas unidades y convenciones.
Cualquier dato externo se convierte a ellas al leerlo, en un único sitio:
el módulo `cosmoweb.units`.

## Unidades

| Magnitud | Unidad | Notas |
| --- | --- | --- |
| Longitud | Mpc/h | Coordenadas comóviles |
| Masa | M☉/h | |
| Velocidad | km/s | Velocidades peculiares |
| Número de onda k | h/Mpc | |
| Espectro de potencias P(k) | (Mpc/h)³ | |
| Densidad | (M☉/h) (Mpc/h)⁻³ | |

## El parámetro h

H₀ = 100 h km s⁻¹ Mpc⁻¹. Al expresar longitudes en Mpc/h y masas en
M☉/h, h desaparece de casi todas las fórmulas: H₀ vale siempre
100 km s⁻¹ (Mpc/h)⁻¹ y la densidad crítica, unos
2,775 × 10¹¹ (M☉/h) (Mpc/h)⁻³, sea cual sea la cosmología.

## Datos externos

| Fuente | Longitudes | Masas | Conversión |
| --- | --- | --- | --- |
| IllustrisTNG | ckpc/h | 10¹⁰ M☉/h | `KPC_TO_MPC` y `TNG_MASS_UNIT` |

## Cosmología fiducial

Los valores por defecto de `Cosmology` son los de la cosmología fiducial
de Quijote: Ω_m = 0,3175, Ω_b = 0,049, h = 0,6711, n_s = 0,9624 y
σ₈ = 0,834. El universo es plano (Ω_Λ = 1 − Ω_m) y se desprecia la
radiación.

## Convención de Fourier

Una caja periódica de lado L se divide en N³ celdas de lado Δ = L/N y
volumen V_c = Δ³. El volumen total es V = L³.

| Magnitud | Definición |
| --- | --- |
| Modo fundamental | k_f = 2π/L |
| Frecuencia de Nyquist | k_Ny = πN/L |
| Vectores de onda permitidos | k = k_f (n_x, n_y, n_z), con n entero |
| Transformada continua | δ_k = ∫ δ(x) e^(−ik·x) d³x ≈ V_c · rfftn(δ_x) |
| Transformada inversa | δ_x = irfftn(δ_k^DFT), que incluye el factor 1/N³ |
| Espectro de potencias | P(k) = ⟨\|δ_k\|²⟩ / V |

Se usa la FFT real (`scipy.fft.rfftn`, sin normalizar), que guarda solo
la mitad del espacio de Fourier: forma (N, N, N/2 + 1). Al promediar en
capas de k, los planos k_z = 0 y k_z = k_Ny cuentan una vez y el resto
dos veces, para representar la esfera completa.

### Generación de un campo gaussiano

Si w_x es ruido blanco real de varianza 1, su DFT cumple
⟨|W_k|²⟩ = N³. Multiplicando cada modo por √(P(k)/V_c):

δ_k^DFT = W_k √(P(k)/V_c)  ⇒  ⟨|V_c δ_k^DFT|²⟩ / V = P(k).

Partir de ruido real garantiza la simetría hermítica, y la misma
semilla da las mismas fases para cualquier espectro.

### Desplazamientos de Zel'dovich

Ψ_k = i k δ_k / k², de modo que δ = −∇·Ψ. En los modos de Nyquist la
derivada no está definida y la componente correspondiente se anula.
Las velocidades peculiares son v = a H(a) f(a) D(a) Ψ, en km/s.
