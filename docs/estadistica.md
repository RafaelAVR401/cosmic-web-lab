# Estadística

Errores honestos para el espectro de potencias y la función de masa, y una
decisión basada en datos sobre qué modelo describe mejor los halos.

!!! info "Cómo se genera"
    `uv run cosmoweb stats configs/estadistica.yaml` ejecuta 350 simulaciones
    pequeñas (64³ partículas en 128 Mpc/h), las guarda en caché en
    `data/stats/` y produce las figuras y `resultados.json` en
    `reports/estadistica/`. Todo lo que decide el resultado (rango de k,
    masa mínima de los halos, bins) está fijado en el YAML antes de ver los
    datos. Los números de esta página salen de `resultados.json`.

## 1. El estimador de P(k)

![Validación del estimador](figuras/estadistica/estimador.png)

- **Campo gaussiano de espectro conocido** (izquierda): las desviaciones
  medido − esperado, en unidades de su error, son ruido. χ² = 58,7 con 64
  bins (p = 0,66).
- **Partículas de las condiciones iniciales** (centro): con el reparto CIC y
  la ventana corregida, el cociente con la teoría lineal es 1 dentro de los
  errores. Aquí **no** se resta el ruido de Poisson: las partículas parten de
  una red regular y no tienen ese ruido. Restarlo daría un P(k) negativo.
- **Media de 250 simulaciones** (derecha): coincide con la teoría lineal a
  k bajo (0,97 en el primer bin, un 3 % por debajo, por los pocos pasos de
  tiempo) y se separa en cuanto empieza el régimen no lineal, a
  k ≈ 0,15 h/Mpc. Si ingieres Quijote (`cosmoweb ingest quijote`), este
  panel compara tu simulación de 128³ con la media de Quijote.

## 2. La covarianza de P(k)

![Matriz de correlación y error frente a la predicción gaussiana](figuras/estadistica/covarianza.png)

Con 250 simulaciones de semillas distintas, la covarianza de 15 bins hasta
k = 0,74 h/Mpc está bien medida (se guarda en `data/stats/covarianza.npz`).
La predicción gaussiana, σ = P √(2/N_modos), solo vale en los primeros
bins. A k > 0,4 h/Mpc el error real es hasta cuatro veces mayor y los bins
están casi totalmente correlacionados (r medio = 0,94): el acoplamiento no
lineal de modos hace que todos los modos pequeños suban o bajen a la vez.
Tratar esos bins como independientes contaría la misma información quince
veces.

## 3. Invertir una covarianza estimada: el factor de Hartlap

![χ² medio frente al número de simulaciones](figuras/estadistica/hartlap.png)

Con la covarianza de solo 20 simulaciones y 15 bins, el χ² de simulaciones
independientes sale 8 veces más alto de lo que debería: la inversa de una
covarianza ruidosa sobreestima la precisión. El factor de Hartlap,
(N − N_b − 2)/(N − 1), lo corrige: 1,26 ± 0,15 con 20 simulaciones, 1,10
con 50 y 1,09 con 200.

## 4. Jackknife dentro de una sola caja

![Error jackknife frente al error entre simulaciones](figuras/estadistica/jackknife.png)

Quitando una de 64 subcajas cada vez, el jackknife recupera el error a
k bajo (0,97 del real) pero lo **subestima a k alto (0,71)**. Las réplicas
comparten casi todos los datos, y quitar una subcaja no quita el
acoplamiento de los modos pequeños con los modos mayores que la subcaja, que
es justo lo que domina la covarianza no lineal. En un catálogo real, además,
el jackknife no puede ver los modos mayores que el volumen observado.

## 5. Función de masa: Press–Schechter frente a Sheth–Tormen

![Función de masa con tres modelos](figuras/estadistica/funcion_masa.png)

| Modelo | Parámetros libres | χ² reducido | AIC | BIC |
| --- | --- | --- | --- | --- |
| Press–Schechter | 0 | 41,0 | 476,2 | 476,2 |
| Sheth–Tormen (1999) | 0 | 5,9 | 109,8 | 109,8 |
| Sheth–Tormen ajustado | 3 | 1,34 | 70,9 | 71,5 |

**Conclusión.** Con 1 781 halos FoF de la simulación fiducial por encima de
50 partículas (3,5·10¹³ M☉/h), en 9 bins de 0,2 dex, Press–Schechter es
incompatible con los datos (χ² reducido = 41): predice demasiados halos
pequeños y muy pocos grandes. Sheth–Tormen con los parámetros de 1999 lo
mejora mucho (χ² reducido = 5,9) pero no basta. Ajustado por máxima
verosimilitud de Poisson llega a χ² reducido = 1,34, y su AIC baja 38,8
respecto a Sheth–Tormen sin ajustar (38,3 en BIC): los tres parámetros
libres están más que justificados.

Las barras de error son intervalos exactos de Poisson (Garwood), no ±√N: en
el último bin hay 4 halos y la aproximación gaussiana fallaría.

## 6. Incertidumbre de los parámetros: bootstrap

![Distribuciones bootstrap de A, a y p](figuras/estadistica/bootstrap.png)

Intervalos del 68 % con 499 remuestras de los halos:

| Parámetro | Ajuste | Percentil | BCa |
| --- | --- | --- | --- |
| A | 0,210 | [0,179, 0,239] | [0,178, 0,238] |
| a | 0,789 | [0,572, 0,955] | [0,587, 0,960] |
| p | −0,660 | [−1,000, −0,007] | [−1,000, −0,030] |

A está bien determinado y a razonablemente; p no. Su intervalo llega al
límite impuesto en el ajuste (−1) y los tres parámetros están degenerados:
cuando p baja, A y a compensan. Percentil y BCa casi coinciden porque las
distribuciones no están muy sesgadas, salvo la de p, que se amontona en el
límite.

## 7. Reducción de varianza: simulaciones *paired-fixed*

![Varianza de P(k) con simulaciones paired-fixed](figuras/estadistica/paired_fixed.png)

Cada pareja *paired-fixed* tiene amplitudes de Fourier fijadas a √P(k) y
fases opuestas. La media de una pareja tiene **233 veces menos varianza** que
la media de dos simulaciones normales a k < 0,2 h/Mpc, y 2,4 veces menos a
k alto, sin sesgo: el P(k) medio coincide con el de las simulaciones
normales (desviación máxima de 1σ). Es la misma idea que CUPED en un A/B
test: quitar la varianza que no tiene que ver con lo que se mide.
