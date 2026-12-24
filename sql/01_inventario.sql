-- Inventario del lago: cuántas filas hay de cada simulación en cada tabla.
-- Es la primera consulta que conviene lanzar tras cada `cosmoweb lake build`.
WITH conteos AS (
    SELECT simulation_id, 'halos' AS tabla, count(*) AS filas FROM halos GROUP BY ALL
    UNION ALL
    SELECT simulation_id, 'power_spectra', count(*) FROM power_spectra GROUP BY ALL
    UNION ALL
    SELECT simulation_id, 'snapshots', count(*) FROM snapshots GROUP BY ALL
)
SELECT s.simulation_id, s.source, s.box_size, s.n_particles,
       coalesce(sum(filas) FILTER (WHERE tabla = 'snapshots'), 0)::BIGINT AS snapshots,
       coalesce(sum(filas) FILTER (WHERE tabla = 'halos'), 0)::BIGINT AS halos,
       coalesce(sum(filas) FILTER (WHERE tabla = 'power_spectra'), 0)::BIGINT AS bins_pk
FROM simulations AS s
LEFT JOIN conteos USING (simulation_id)
GROUP BY ALL
ORDER BY s.source, s.simulation_id;
