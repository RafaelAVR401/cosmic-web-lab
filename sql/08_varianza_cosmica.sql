-- Varianza cósmica: simulaciones con la misma cosmología y caja pero distinta
-- semilla. Para cada k, media y dispersión relativa de P(k) entre semillas.
-- Debería acercarse a sqrt(2 / N_modos) a k bajo.
WITH grupos AS (
    SELECT simulation_id,
           dense_rank() OVER (ORDER BY omega_m, sigma8, box_size, n_particles)
               AS cosmologia
    FROM simulations
    WHERE source = 'cosmoweb'
)
SELECT g.cosmologia, round(p.k, 4) AS k,
       count(*) AS n_semillas,
       avg(p.power) AS p_media,
       stddev_samp(p.power) / avg(p.power) AS dispersion_relativa,
       sqrt(2.0 / any_value(p.n_modes)) AS esperado_gaussiano
FROM power_spectra AS p
JOIN grupos AS g USING (simulation_id)
WHERE p.redshift = 0
GROUP BY ALL
HAVING count(*) > 1
ORDER BY g.cosmologia, k;
