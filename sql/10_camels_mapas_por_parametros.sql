-- CAMELS: cuántos mapas hay en cada rango de Ω_m y σ8 (une los mapas con
-- los parámetros de su simulación). Es lo que se mira antes de entrenar un
-- modelo: si el muestreo del espacio de parámetros es uniforme.
SELECT m.suite, m.field,
       round(floor(p.omega_m / 0.1) * 0.1, 1) AS omega_m_desde,
       count(*) AS n_mapas,
       count(DISTINCT m.sim_index) AS n_simulaciones,
       round(avg(p.sigma8), 3) AS sigma8_medio
FROM camels_maps AS m
JOIN camels_params AS p USING (suite, sim_index)
GROUP BY ALL
ORDER BY m.suite, m.field, omega_m_desde;
