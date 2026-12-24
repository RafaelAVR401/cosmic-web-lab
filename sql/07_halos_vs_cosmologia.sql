-- Número de halos masivos (M > 1e14 M☉/h) frente a la cosmología.
-- Con más σ8 (más fluctuaciones) se forman más cúmulos: corr() lo cuantifica.
WITH masivos AS (
    SELECT simulation_id, count(*) FILTER (WHERE mass > 1e14) AS n_cumulos
    FROM halos
    WHERE redshift = 0
    GROUP BY ALL
)
SELECT s.simulation_id, s.source, s.omega_m, s.sigma8, s.box_size,
       m.n_cumulos,
       m.n_cumulos / pow(s.box_size / 100, 3) AS cumulos_por_100_mpc3,
       corr(s.sigma8, m.n_cumulos) OVER () AS correlacion_sigma8
FROM masivos AS m
JOIN simulations AS s USING (simulation_id)
ORDER BY s.sigma8;
