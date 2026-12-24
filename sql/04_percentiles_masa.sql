-- Distribución de masas de cada catálogo: número de halos y percentiles.
SELECT simulation_id, redshift,
       count(*) AS n_halos,
       quantile_cont(mass, 0.10) AS m_p10,
       quantile_cont(mass, 0.50) AS m_mediana,
       quantile_cont(mass, 0.90) AS m_p90,
       max(mass) AS m_max
FROM halos
GROUP BY ALL
ORDER BY simulation_id, redshift DESC;
