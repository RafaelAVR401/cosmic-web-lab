# Cosmic Web Lab

![Red cósmica a z = 0 en la simulación fiducial](assets/portada.png)

Simulación de la formación de estructuras cosmológicas y análisis con
técnicas de ciencia de datos: del campo de densidad inicial a un modelo
desplegado que infiere los parámetros cosmológicos Ω_m y σ₈.

## Qué es este proyecto

La gravedad convierte un universo casi homogéneo en una red de halos,
filamentos y vacíos: la **red cósmica**. Este proyecto la reproduce con
un código *particle-mesh* propio y la estudia con el flujo de trabajo de
un data scientist profesional:

1. **Simulación:** condiciones iniciales gaussianas y evolución N-body.
2. **Datos:** catálogos de halos y datos públicos (Quijote, CAMELS,
   IllustrisTNG) en un pequeño *data lake* versionado.
3. **Análisis:** espectro de potencias, función de masa de halos e
   inferencia bayesiana.
4. **Modelos:** clasificación de la red cósmica con machine learning,
   redes convolucionales sobre mapas y emuladores.
5. **Producto:** pipeline reproducible, API del emulador y aplicación
   interactiva.

## Preguntas que responde

- ¿Cómo crece la estructura y cómo depende de Ω_m y σ₈?
- ¿Cuántos halos hay de cada masa y qué modelo teórico los describe mejor?
- ¿Se puede reconocer la red cósmica usando solo los halos?
- ¿Cuánto se puede saber de Ω_m y σ₈ a partir de un solo mapa?

## Instalación

El proyecto usa [uv](https://docs.astral.sh/uv/) para gestionar el
entorno:

```bash
git clone https://github.com/RafaelAVR401/cosmic-web-lab.git
cd cosmic-web-lab
uv sync
```

## Uso

```bash
uv run cosmoweb --help     # comandos disponibles
uv run cosmoweb info       # constantes y unidades del proyecto
uv run cosmoweb ics        # condiciones iniciales de Zel'dovich
uv run cosmoweb simulate configs/fiducial_128.yaml   # simulación PM
uv run cosmoweb ensemble configs/ensemble_lh_64.yaml # 200 simulaciones
uv run cosmoweb lake build # halos y P(k) de todas las simulaciones
uv run cosmoweb lake query sql/01_inventario.sql     # SQL sobre el lago
uv run cosmoweb report     # informe exploratorio en reports/figures/
uv run cosmoweb stats      # análisis estadístico en reports/estadistica/
uv run pytest              # tests
```

## Estado

| Módulo | Contenido | Estado |
| --- | --- | --- |
| 0 | Entorno, tests, CI y documentación | Hecho |
| 1 | Cosmología lineal y condiciones iniciales | Hecho |
| 2 | Simulación particle-mesh | Hecho |
| 3 | Ingeniería de datos y catálogos de halos | Hecho |
| 4 | Análisis exploratorio y visualización | Hecho |
| 5 | Estadística: errores, covarianzas y comparación de modelos | Hecho |
| 6 | Inferencia bayesiana | Pendiente |
| 7–9 | Machine learning, deep learning e inferencia basada en simulaciones | Pendiente |
| 10–11 | MLOps y producto | Pendiente |

## Documentación

- [Convenciones](convenciones.md): unidades y convenciones usadas en
  todo el código.
- [Simulación particle-mesh](simulacion.md): ecuaciones, algoritmo,
  decisiones de diseño y validación.
- [Rendimiento](rendimiento.md): profiling y optimización con Numba.
- [Datos](datos.md): halos con Friends-of-Friends, data lake en Parquet,
  SQL con DuckDB, ingesta de CAMELS, Quijote y TNG, y pipeline con DVC.
- [Informe exploratorio](informe.md): cómo se forma la red cósmica y
  cómo cambia con σ₈, en figuras que se regeneran en cada merge.
- [Estadística](estadistica.md): covarianza de P(k), función de masa de
  halos y qué modelo la describe mejor, con incertidumbres.
- [API](api.md): referencia generada a partir del código fuente.
