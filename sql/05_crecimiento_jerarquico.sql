-- Formación jerárquica: cómo crecen el número de halos y el halo más masivo
-- al bajar el redshift. LAG() mira la fila anterior (el redshift previo).
WITH por_z AS (
    SELECT simulation_id, redshift, count(*) AS n_halos, max(mass) AS m_max
    FROM halos
    GROUP BY ALL
)
SELECT simulation_id, redshift, n_halos, m_max,
       m_max / lag(m_max) OVER w AS factor_m_max,
       n_halos - lag(n_halos) OVER w AS nuevos_halos
FROM por_z
WINDOW w AS (PARTITION BY simulation_id ORDER BY redshift DESC)
ORDER BY simulation_id, redshift DESC;
