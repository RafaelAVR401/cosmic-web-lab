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

## Convención de Fourier

*Pendiente (módulo 1):* definición de la transformada, normalización de
la DFT y relación entre δ_k y P(k).
