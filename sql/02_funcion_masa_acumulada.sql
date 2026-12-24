-- Función de masa acumulada n(>M) a z = 0, en (Mpc/h)^-3.
-- Se agrupan los halos en bins de log10(M) de 0,2 dex y se suman de mayor a
-- menor masa con una función de ventana: SUM(...) OVER (ORDER BY ... DESC).
WITH bins AS (
    SELECT h.simulation_id,
           floor(log10(h.mass) / 0.2) * 0.2 AS log_m,
           count(*) AS n
    FROM halos AS h
    WHERE h.redshift = 0
    GROUP BY ALL
)
SELECT b.simulation_id,
       b.log_m,
       b.n,
       sum(b.n) OVER (PARTITION BY b.simulation_id ORDER BY b.log_m DESC)
           / pow(s.box_size, 3) AS n_mayor_que_m
FROM bins AS b
JOIN simulations AS s USING (simulation_id)
ORDER BY b.simulation_id, b.log_m DESC;
