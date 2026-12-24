# Datos: halos, data lake e ingesta

Este módulo convierte las salidas de las simulaciones (partículas en HDF5) y
los datos públicos de CAMELS, Quijote e IllustrisTNG en **tablas** con un
esquema fijo, unidades declaradas y validación automática. Todas viven en un
*data lake* de ficheros Parquet que se consulta con SQL (DuckDB).

## De partículas a halos: Friends-of-Friends

Un **halo** es una región ligada gravitacionalmente, mucho más densa que la
media. El algoritmo Friends-of-Friends (FoF) los encuentra sin suponer
ninguna forma: dos partículas son *amigas* si están a menos de una distancia
de enlace $\ell$, y un halo es un grupo de amigos de amigos.

$$
\ell = b\,\bar d, \qquad \bar d = \frac{L}{N^{1/3}}, \qquad b = 0{,}2 .
$$

Con $b = 0{,}2$ los grupos encontrados tienen, en su borde, una densidad de
unas 80 veces la media, y una sobredensidad media de unas 180 veces: cerca
de la que predice el colapso esférico.

La implementación (`cosmoweb.halos.fof`) tiene tres pasos:

1. **Pares.** Un `scipy.spatial.cKDTree` con `boxsize=L` (caja periódica)
   devuelve todos los pares a menos de $\ell$ con `query_pairs`. Coste
   $\mathcal{O}(N \log N)$ en lugar de los $\mathcal{O}(N^2)$ de comparar
   todas las parejas.
2. **Grupos.** Los pares forman un grafo; sus **componentes conexas**
   (`scipy.sparse.csgraph.connected_components`) son los grupos FoF.
3. **Propiedades.** Para cada grupo con al menos 20 partículas: masa
   $M = N_h\,m_p$, centro de masas y velocidad media. El centro respeta la
   periodicidad: se mide la posición de cada partícula respecto a una de
   referencia del mismo halo con la convención de imagen mínima.

En la simulación fiducial de 128³ partículas a $z = 0$ salen 4 534 halos en
unos 4 s, el mayor de $1{,}4 \times 10^{15}\,M_\odot/h$ (un cúmulo como
Coma).

## El data lake

```mermaid
erDiagram
    simulations ||--o{ snapshots : "tiene"
    simulations ||--o{ halos : "tiene"
    simulations ||--o{ power_spectra : "tiene"
    camels_params ||--o{ camels_maps : "sim_index"

    simulations {
        string simulation_id PK
        string source
        double omega_m
        double sigma8
        double box_size "Mpc/h"
        bigint n_particles
        string git_commit
    }
    snapshots {
        string simulation_id FK
        double a
        double redshift
        string path
    }
    halos {
        string simulation_id FK
        double redshift
        bigint halo_id
        int n_particles
        float mass "Msun/h"
        float x "Mpc/h"
        float vx "km/s"
    }
    power_spectra {
        string simulation_id FK
        double redshift
        double k "h/Mpc"
        double power "(Mpc/h)^3"
        bigint n_modes
    }
    camels_params {
        string suite
        int sim_index PK
        double omega_m
        double sigma8
    }
    camels_maps {
        string suite
        string field
        int map_index PK
        int sim_index FK
    }
```

### Estructura en disco

Cada tabla es una carpeta con **particiones Hive**: una subcarpeta por valor
de las columnas de partición.

```text
data/lake/
├── simulations/simulation_id=cw-c5c71c6a02/part-0.parquet
├── halos/
│   └── simulation_id=cw-c5c71c6a02/
│       ├── redshift=0.00/part-0.parquet
│       └── redshift=0.50/part-0.parquet
├── power_spectra/...
├── camels_params/suite=IllustrisTNG/part-0.parquet
└── camels_maps/suite=IllustrisTNG/field=Mcdm/redshift=0.00/part-0.parquet
```

Por qué así:

- **Parquet** guarda por columnas, comprimido (zstd) y con tipos. Leer solo
  `mass` de un catálogo no lee las posiciones.
- **Particiones**: una consulta con `WHERE redshift = 0` ni abre las demás
  carpetas.
- **Una partición = un fichero que se reescribe entero.** Volver a ejecutar
  el ETL sustituye la partición en lugar de añadir filas: el proceso es
  **idempotente**. La escritura es atómica: se escribe en una carpeta
  temporal y se renombra.

### Identificadores

`simulation_id` siempre lleva un prefijo de texto, para que DuckDB no lo
confunda con un número al leer las carpetas:

| Fuente | Identificador |
| --- | --- |
| `cosmoweb simulate` | `cw-` + 10 caracteres del SHA-256 de la configuración |
| `cosmoweb ensemble` | igual (cada miembro es una simulación) |
| Quijote | `quijote-fid-<realización>` |
| IllustrisTNG | `tng-<simulación>`, por ejemplo `tng-TNG100-1-Dark` |

El hash se calcula sin la carpeta de salida ni el número de hilos, así que
la misma simulación tiene el mismo identificador en cualquier máquina.

### Unidades y validación

Cada columna declara su unidad en los metadatos del fichero Parquet
(`unit = "Msun/h"`), y `cosmoweb lake validate` comprueba que coincide con
`cosmoweb.data.schemas.UNITS`. Antes de escribir, cada partición se valida
con un esquema de **pandera**: tipos, rangos (masas positivas y finitas,
posiciones en $[0, L)$, parámetros cosmológicos razonables), nulos y
unicidad de las claves. Si algo falla, no se escribe nada.

La validación se hace *después* de convertir a los tipos de disco (por
ejemplo, `float32` para las posiciones), porque es lo que se guarda: una
posición de 255,99999 Mpc/h puede redondearse a 256,0 en `float32` y salir
de la caja; por la periodicidad, se guarda como 0.

## El ETL

```text
data/sims/<run>/           register ──▶ simulations, snapshots
  config.yaml              halos    ──▶ halos           (FoF)
  snapshot_z*.h5           measure  ──▶ power_spectra   (P(k) con CIC)
```

```bash
uv run cosmoweb lake build                      # las tres etapas
uv run cosmoweb lake build --stage halos --force
uv run cosmoweb lake validate
uv run cosmoweb lake query sql/02_funcion_masa_acumulada.sql
```

Las etapas se saltan las particiones que ya existen salvo con `--force`.

El P(k) se mide con `measure_power_particles`, que corrige modo a modo el
ruido de Poisson con *aliasing*, $V/N \cdot C(\mathbf{k})$ con
$C = \prod_i [1 - \tfrac23 \sin^2(k_i\Delta/2)]$ (Jing 2005), y la ventana
CIC, $W = \prod_i \mathrm{sinc}^2(k_i\Delta/2)$. Se guarda hasta la mitad de
la frecuencia de Nyquist de la red de partículas.

## Consultas SQL

En `sql/` hay diez consultas que practican lo que se usa a diario: `JOIN`,
`GROUP BY ALL`, funciones de ventana (`SUM() OVER`, `ROW_NUMBER`, `LAG`,
`QUALIFY`), percentiles y CTE.

| Fichero | Qué calcula |
| --- | --- |
| `01_inventario.sql` | Filas por simulación y tabla |
| `02_funcion_masa_acumulada.sql` | $n(>M)$ con una suma acumulada |
| `03_ranking_halos.sql` | Los 5 halos más masivos de cada catálogo |
| `04_percentiles_masa.sql` | Percentiles de masa por catálogo |
| `05_crecimiento_jerarquico.sql` | Evolución con $z$ del halo mayor (`LAG`) |
| `06_pk_relativo_al_conjunto.sql` | P(k) de cada miembro frente a la media |
| `07_halos_vs_cosmologia.sql` | Cúmulos frente a $\sigma_8$ (`corr`) |
| `08_varianza_cosmica.sql` | Dispersión de P(k) entre semillas |
| `09_velocidades_por_masa.sql` | Velocidad típica de los halos por masa |
| `10_camels_mapas_por_parametros.sql` | Mapas de CAMELS por rango de $\Omega_m$ |

`scripts/pandas_vs_polars.py` hace la misma agregación con pandas, polars y
DuckDB y comprueba que coinciden.

## Ingesta de datos externos

Las tres fuentes siguen el mismo patrón: **raw** (el fichero tal como se
descargó, con un manifiesto de procedencia) → **processed** (formato propio)
→ **tablas del lago**.

Cada descarga deja al lado un `*.manifest.json` con la URL, el tamaño, el
SHA-256, la fecha y la versión de `cosmoweb`. Si el fichero ya está y su
SHA-256 coincide, no se vuelve a descargar.

### CAMELS (HTTP)

```bash
uv run cosmoweb ingest camels --field Mcdm --n-maps 150
```

Cada campo es un `.npy` de 3,7 GB con 15 000 mapas de 256×256. Con
peticiones HTTP *Range* se lee la cabecera del `.npy` y luego solo los bytes
de los primeros `n` mapas. Los mapas van a un almacén **Zarr**
(`data/processed/camels/maps.zarr`, un *chunk* por mapa) y su relación con
los parámetros, a las tablas `camels_maps` y `camels_params`.

### Quijote (Globus)

Quijote solo se distribuye por Globus. El flujo tiene dos pasos:

```bash
uv run cosmoweb ingest quijote-plan --destination <tu-colección> --realizations 0-9
# ejecutar a mano los comandos de globus que imprime
uv run cosmoweb ingest quijote --local-root data/raw/quijote --realizations 0-9
```

El lector de `group_tab` interpreta el binario de Gadget directamente
(cabecera de 24 bytes y un array por propiedad) y convierte unidades:
kpc/h → Mpc/h, $10^{10}\,M_\odot/h$ → $M_\odot/h$ y velocidades × $(1+z)$.

### IllustrisTNG (API web)

```bash
echo "TNG_API_KEY=tu_clave" >> .env      # .env está en .gitignore
uv run cosmoweb ingest tng --simulation TNG100-1-Dark
```

La clave se lee de la variable de entorno `TNG_API_KEY` o de `.env`, y se
envía en la cabecera `api-key`. Se descarga un campo del catálogo de grupos
por petición (`GroupLen`, `GroupMass`, `GroupPos`, `GroupVel`). La sesión
reintenta los errores 429 y 5xx con espera exponencial.

## Pipeline con DVC

`dvc.yaml` encadena `simulate → register → halos / measure → validate`, y
`params.yaml` tiene los parámetros (`halos.b`, `halos.min_members`,
`measure.mesh_factor`). `dvc repro` solo vuelve a ejecutar lo que depende de
lo que ha cambiado: cambiar `halos.b` repite `halos` y `validate`, pero no
la simulación.

```bash
uv tool install dvc
dvc init
dvc repro
dvc dag
```
