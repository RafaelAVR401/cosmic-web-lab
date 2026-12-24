-- Velocidad peculiar típica de los halos por bin de masa, a z = 0.
-- En teoría lineal, la velocidad de los halos casi no depende de su masa:
-- la marca el flujo a gran escala, no el halo.
SELECT simulation_id,
       floor(log10(mass) / 0.5) * 0.5 AS log_m,
       count(*) AS n_halos,
       sqrt(avg(vx * vx + vy * vy + vz * vz)) AS v_rms_km_s
FROM halos
WHERE redshift = 0
GROUP BY ALL
HAVING count(*) >= 10
ORDER BY simulation_id, log_m;
