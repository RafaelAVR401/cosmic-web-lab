-- Los 5 halos más masivos de cada catálogo (simulación y redshift).
-- ROW_NUMBER() numera dentro de cada partición; QUALIFY filtra por el
-- resultado de una función de ventana (como HAVING para GROUP BY).
SELECT simulation_id, redshift, halo_id, n_particles,
       mass, round(x, 2) AS x, round(y, 2) AS y, round(z, 2) AS z,
       row_number() OVER (PARTITION BY simulation_id, redshift ORDER BY mass DESC)
           AS puesto
FROM halos
QUALIFY puesto <= 5
ORDER BY simulation_id, redshift, puesto;
