-- P(k) de cada miembro de un conjunto relativo a la media del conjunto.
-- Los bins de k coinciden entre miembros con la misma caja y malla, así que
-- se puede promediar por k con AVG() OVER (PARTITION BY k).
SELECT p.simulation_id, s.omega_m, s.sigma8, round(p.k, 4) AS k, p.power,
       p.power / avg(p.power) OVER (PARTITION BY s.box_size, round(p.k, 6))
           AS relativo_a_la_media
FROM power_spectra AS p
JOIN simulations AS s USING (simulation_id)
WHERE s.source = 'cosmoweb-ensemble' AND p.redshift = 0
ORDER BY k, s.sigma8;
