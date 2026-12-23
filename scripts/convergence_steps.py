"""Test de convergencia en el número de pasos.

Ejecuta la misma simulación (misma semilla) con varios números de pasos y
compara su P(k) final con el de la ejecución con más pasos. El número de
pasos adecuado es el mínimo para el que la diferencia es despreciable frente
a los demás errores (en este proyecto, < 1 % hasta k ≈ 0,5 h/Mpc).

Uso:
    uv run python scripts/convergence_steps.py --n 64 --steps 5 10 20 40
"""

import argparse

import numpy as np

from cosmoweb.measure import measure_power
from cosmoweb.nbody import Simulation, SimulationConfig, density_contrast


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--steps", type=int, nargs="+", default=[5, 10, 20, 40])
    parser.add_argument("--scheme", choices=["fastpm", "standard"], default="fastpm")
    args = parser.parse_args()

    spectra = {}
    for n_steps in sorted(args.steps):
        cfg = SimulationConfig(
            n_particles=args.n,
            n_steps=n_steps,
            scheme=args.scheme,
            backend="numba",
            snapshot_redshifts=(),
        )
        final = Simulation(cfg).run()
        delta = density_contrast(final.positions, cfg.mesh_size, cfg.box_size)
        spectra[n_steps] = measure_power(delta, cfg.box_size)

    reference = spectra[max(spectra)]
    bands = [(0.03, 0.15), (0.15, 0.3), (0.3, 0.5), (0.5, 0.8)]
    header = "".join(f"  {lo:.2f}-{hi:.2f}" for lo, hi in bands)
    print(f"Esquema {args.scheme}: P(N pasos) / P({max(spectra)} pasos) - 1, en %")
    print(f"  pasos{header}")
    for n_steps, spectrum in spectra.items():
        ratio = spectrum.power / reference.power - 1.0
        cells = []
        for low, high in bands:
            band = (reference.k >= low) & (reference.k < high)
            mean = np.average(ratio[band], weights=reference.n_modes[band])
            cells.append(f"{100 * mean:+10.2f}")
        print(f"  {n_steps:5d}" + "".join(cells))


if __name__ == "__main__":
    main()
