"""Perfila una simulación PM y muestra dónde se va el tiempo.

Uso:
    uv run python scripts/profile_pm.py --n 64 --backend numpy
    uv run python scripts/profile_pm.py --n 64 --backend numba

Imprime las 15 funciones con más tiempo acumulado (cProfile) y el tiempo
total. Para ver línea a línea dentro de una función, usa line_profiler:
    uv run kernprof -l -v scripts/profile_pm.py ...
(después de decorar la función que quieras con @profile).
"""

import argparse
import cProfile
import pstats
import time

from cosmoweb.nbody import Simulation, SimulationConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=64, help="partículas por lado")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--backend", choices=["numpy", "numba"], default="numpy")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()

    cfg = SimulationConfig(
        n_particles=args.n,
        n_steps=args.steps,
        backend=args.backend,
        snapshot_redshifts=(),
    )
    sim = Simulation(cfg)
    state = sim.initial_state()
    if args.backend == "numba":
        sim.accelerations(state.positions)  # compila antes de medir

    profiler = cProfile.Profile()
    start = time.perf_counter()
    profiler.enable()
    sim.run(state)
    profiler.disable()
    total = time.perf_counter() - start

    stats = pstats.Stats(profiler).sort_stats("cumulative")
    stats.print_stats(args.top)
    print(f"Total: {total:.1f} s para {args.n}³ partículas y {args.steps} pasos")


if __name__ == "__main__":
    main()
