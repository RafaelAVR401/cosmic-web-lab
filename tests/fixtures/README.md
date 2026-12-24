# Fixtures de los tests

Ficheros pequeños con el formato exacto de las fuentes externas, para probar
los lectores sin red.

- `camels_params_sample.txt`: formato de `params_LH_IllustrisTNG.txt` de
  CAMELS (6 columnas sin cabecera). La primera línea es la real; las otras
  dos son inventadas con el mismo formato.
- Los `group_tab` de Quijote y los HDF5 de TNG se generan en cada test con
  `write_group_tab` y `h5py`, porque son binarios.
