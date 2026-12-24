# Informe exploratorio

Cómo se forma la red cósmica en la simulación fiducial (128³ partículas en
una caja de 256 Mpc/h) y qué cambia al bajar σ₈ de 0,834 a 0,7 con las mismas
fases iniciales.

!!! info "Cómo se genera"
    Todas las figuras salen de `uv run cosmoweb report configs/informe.yaml`:
    el comando ejecuta las simulaciones que falten, calcula sus halos en el
    data lake y dibuja las figuras en `reports/figures/`. En cada merge a
    `main`, la CI lo vuelve a ejecutar y publica esta página con las figuras
    nuevas. Los títulos de las figuras se calculan a partir de los datos.

## 1. La red cósmica emerge

![Proyecciones de la densidad en cuatro factores de escala](figuras/proyecciones.png)

Cada panel es una loncha de 20 Mpc/h proyectada, con la **misma escala de
color** en los cuatro. A z = 3 el campo es todavía casi gaussiano. A z = 1 ya
se ven filamentos y vacíos. A z = 0 casi toda la masa está en filamentos y
nudos, y los vacíos ocupan la mayor parte del volumen. Con una escala distinta
en cada panel, los cuatro parecerían igual de contrastados: es la trampa
más común al comparar mapas.

![Evolución de a = 0,02 a a = 1](figuras/evolucion.gif)

La animación usa una simulación más pequeña (64³ partículas) con 50
fotogramas, también con la escala de color fija.

## 2. La PDF de densidad no es gaussiana, y la lognormal falla en las colas

![PDF de un punto frente al modelo lognormal](figuras/pdf_densidad.png)

La PDF de log₁₀(1 + δ), medida en celdas de 4 Mpc/h, se ensancha y se vuelve
asimétrica con el tiempo. El modelo lognormal (líneas discontinuas, con la
varianza medida) acierta cerca del máximo. Falla en las dos colas, por motivos
físicos distintos:

- **Vacíos.** La lognormal predice demasiadas celdas casi vacías. Los vacíos
  reales se vacían más despacio: la materia sale de ellos, pero no puede
  bajar de densidad cero.
- **Cola densa.** Aquí manda el colapso no lineal en halos, que no es una
  transformación local de un campo gaussiano.

## 3. Halos

![Función de masa de halos a varios redshifts](figuras/halos_masa.png)

La función de masa crece con el tiempo sobre todo en el extremo masivo: el
número de cúmulos (M > 10¹⁴ M☉/h) se multiplica por más de siete entre z = 1
y z = 0. Es la formación jerárquica: los halos grandes se forman los últimos,
por fusión de los pequeños.

![Distribución de las velocidades peculiares de los halos](figuras/halos_velocidades.png)

Las tres componentes de la velocidad tienen la misma distribución, casi
gaussiana y centrada en cero, como corresponde a un universo isótropo. Los
*outliers* a más de 4σ son muy pocos y ninguno es absurdo (todos por debajo
de unos 1 500 km/s): no hay señales de errores de unidades.

![Masa frente a velocidad de los halos](figuras/halos_masa_velocidad.png)

La velocidad de un halo no depende de su masa (correlación de Spearman
prácticamente nula). En teoría lineal, la velocidad la marca el flujo a gran
escala en el que está el halo, no el propio halo.

![Entorno del halo más masivo](figuras/halo_entorno.png)

El halo más masivo (más de 10¹⁵ M☉/h, como el cúmulo de Coma) está dentro de
un filamento, rodeado de halos menores. Los círculos son los radios R₁₈₀ₘ de
los halos; los vecinos caen a lo largo del mismo filamento.

<iframe src="figuras/halos_3d.html" width="100%" height="520"
        style="border: 0" title="Halos en 3D"></iframe>

Vista 3D interactiva (plotly) de la mitad más masiva del catálogo: gira la
caja para ver los filamentos que los halos trazan.

## 4. Mismas fases, distinto σ₈

![Comparación de σ8 = 0,834 y σ8 = 0,7 con la misma semilla](figuras/sigma8.png)

Las dos simulaciones parten del mismo campo inicial: los filamentos están en
los mismos sitios. La diferencia (panel derecho) es pura física: con más σ₈,
los filamentos y los nudos son más densos (rojo) y los vacíos más vacíos
(azul). Es la información que, en el módulo 7, una red convolucional tendrá
que extraer de un solo mapa.

## 5. CAMELS: qué hace cada parámetro

![Mapas de CAMELS ordenados por Ω_m y por σ8](figuras/camels.png)

Mapas de materia oscura de CAMELS, ordenados por Ω_m (arriba) y por σ₈
(abajo), con la misma escala de color. El título da la correlación de cada
parámetro con la densidad media del mapa. Si la descarga de CAMELS falla, en
su lugar aparece un aviso.

## Datos de la página

- Resumen numérico de todas las figuras: `reports/figures/resumen.json`.
- Estadísticos descriptivos del catálogo de halos: `reports/figures/halos_resumen.csv`.
- Código: [`cosmoweb.viz`](api.md#visualizacion) y
  [`cosmoweb.report`](api.md#informe).
