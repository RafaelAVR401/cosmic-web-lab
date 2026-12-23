"""Compara el P(k) de una simulación con el lineal y con uno no lineal de referencia.

Uso:
    uv run --group reference python scripts/compare_reference.py \\
        data/sims/fiducial_128

Para cada snapshot de la carpeta:

1. Mide P(k) con CIC en una malla de `--mesh` puntos por lado, corrige la
   ventana CIC (divide por W²) y resta el ruido de Poisson 1/n̄.
2. Comprueba el crecimiento lineal: a k < 0,05 h/Mpc, el cociente entre el
   P(k) de cada snapshot y el inicial (mismos modos, misma semilla) debe ser
   D(a)²/D(a_i)².
3. A z = 0 compara con la referencia no lineal: CAMB con halofit por defecto,
   o un fichero de texto de dos columnas (k [h/Mpc], P [(Mpc/h)³]) con
   `--reference`, por ejemplo el P(k) medio de Quijote para la cosmología
   fiducial.

La escala a la que el cociente con la referencia cae por debajo de 0,9 es la
resolución efectiva del PM.
"""

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy import fft

from cosmoweb.cosmology import LinearPower
from cosmoweb.ics import FourierGrid, gaussian_field_fourier
from cosmoweb.measure import PowerSpectrum, bin_by_k, measure_power
from cosmoweb.nbody import Simulation, density_contrast, load_snapshot


def measure_particles(
    positions: NDArray[np.float64], box_size: float, n_mesh: int
) -> PowerSpectrum:
    """P(k) de partículas con la ventana CIC corregida y sin ruido de Poisson."""
    grid = FourierGrid(n=n_mesh, box_size=box_size)
    delta = density_contrast(positions, n_mesh, box_size)
    delta_k = grid.cell_volume * fft.rfftn(delta, workers=-1)
    half = 0.5 * grid.cell_size
    window = np.ones(grid.rfft_shape)
    for k_axis in grid.kvec:
        window = window * np.sinc(k_axis * half / np.pi) ** 2
    power_modes = np.abs(delta_k / window) ** 2 / grid.volume
    spectrum = bin_by_k(power_modes, grid)
    shot_noise = grid.volume / positions.shape[0]
    return PowerSpectrum(
        k=spectrum.k,
        power=spectrum.power - shot_noise,
        n_modes=spectrum.n_modes,
    )


def camb_reference(
    cosmo_attrs: dict[str, float], k: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """P(k) de CAMB a z = 0, lineal y no lineal (halofit), con el mismo σ₈.

    Returns
    -------
    tuple of ndarray
        (P lineal, P no lineal) interpolados en `k`.
    """
    import camb

    h = cosmo_attrs["h"]
    pars = camb.set_params(
        H0=100 * h,
        ombh2=cosmo_attrs["omega_b"] * h**2,
        omch2=(cosmo_attrs["omega_m"] - cosmo_attrs["omega_b"]) * h**2,
        ns=cosmo_attrs["n_s"],
        As=2e-9,
        mnu=0.0,
        omk=0.0,
        WantTransfer=True,
        kmax=20.0,
        redshifts=[0.0],
    )
    sigma8 = float(camb.get_results(pars).get_sigma8_0())
    amplitude = 2e-9 * (cosmo_attrs["sigma8"] / sigma8) ** 2
    pars.InitPower.set_params(As=amplitude, ns=cosmo_attrs["n_s"])
    spectra = []
    for nonlinear in (camb.model.NonLinear_none, camb.model.NonLinear_both):
        pars.NonLinear = nonlinear
        kh, _, pk = camb.get_results(pars).get_matter_power_spectrum(
            minkh=1e-3, maxkh=10.0, npoints=500
        )
        spectra.append(np.interp(np.log(k), np.log(kh), pk[0]))
    return spectra[0], spectra[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--mesh", type=int, default=256)
    parser.add_argument("--reference", type=Path, default=None)
    args = parser.parse_args()

    snapshots = sorted(
        args.run_dir.glob("snapshot_z*.h5"),
        key=lambda p: -float(p.stem.removeprefix("snapshot_z")),
    )
    loaded = [load_snapshot(p) for p in snapshots]
    config = loaded[0].config
    cosmo = config.cosmology.to_cosmology()
    box = config.box_size

    initial = Simulation(config).initial_state()
    n = config.n_particles
    p_init = measure_power(density_contrast(initial.positions, n, box), box)
    d_init = float(cosmo.growth_factor(initial.a))
    print("Crecimiento lineal a k < 0,05 h/Mpc (debe ser 1):")
    for snap in loaded:
        p = measure_power(density_contrast(snap.state.positions, n, box), box)
        expected = (float(cosmo.growth_factor(snap.state.a)) / d_init) ** 2
        low = p_init.k < 0.05
        ratio = np.average(
            p.power[low] / p_init.power[low] / expected, weights=p_init.n_modes[low]
        )
        print(f"  z = {snap.state.redshift:5.2f}: {ratio:.3f}")

    final = loaded[-1]
    if abs(final.state.redshift) > 1e-6:
        return
    measured = measure_particles(final.state.positions, box, args.mesh)
    cosmo_attrs = {
        "h": config.cosmology.h,
        "omega_b": config.cosmology.omega_b,
        "omega_m": config.cosmology.omega_m,
        "n_s": config.cosmology.n_s,
        "sigma8": config.cosmology.sigma8,
    }
    reference_linear, reference = camb_reference(cosmo_attrs, measured.k)
    name = "CAMB halofit"
    if args.reference is not None:
        k_ref, p_ref = np.loadtxt(args.reference, usecols=(0, 1), unpack=True)
        reference = np.interp(np.log(measured.k), np.log(k_ref), p_ref)
        name = args.reference.name

    # El campo lineal exacto de esta realización (misma semilla que las ICs).
    # Dividir por él cancela la varianza cósmica: las fluctuaciones de los
    # pocos modos a k pequeño son las mismas en la simulación y en él.
    grid = FourierGrid(n=n, box_size=box)
    rng = np.random.default_rng(config.seed)
    delta_k = grid.cell_volume * gaussian_field_fourier(grid, LinearPower(cosmo), rng)
    realization = bin_by_k(np.abs(delta_k) ** 2 / grid.volume, grid)
    n_bins = len(realization.k)
    boost_sim = measured.power[:n_bins] / realization.power
    # El cociente de la referencia se toma con el lineal de CAMB (las dos con
    # oscilaciones BAO); el de la simulación, con su lineal sin oscilaciones.
    boost_ref = reference[:n_bins] / reference_linear[:n_bins]
    ratio = boost_sim / boost_ref

    print(f"\nP(k) a z = 0 frente a {name}")
    print("(cocientes con el lineal de la misma realización, promediados por")
    print(" bandas de k con el número de modos como peso)")
    print("  banda de k [h/Mpc]   P_sim/P_lin   P_ref/P_lin   sim/ref")
    modes = realization.n_modes
    k_res = None
    edges = (0.03, 0.15, 0.3, 0.5, 0.8, 1.2, 1.6)
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        band = (realization.k >= low) & (realization.k < high)
        sim_band = np.average(boost_sim[band], weights=modes[band])
        ref_band = np.average(boost_ref[band], weights=modes[band])
        print(
            f"  {low:4.2f} - {high:4.2f}        {sim_band:11.3f}   "
            f"{ref_band:11.3f}   {sim_band / ref_band:7.3f}"
        )
        if k_res is None and sim_band / ref_band < 0.9:
            k_res = low
    if k_res is not None:
        print()
        print(f"El PM cae por debajo del 90 % de la referencia desde k ≈ {k_res:.2f}")


if __name__ == "__main__":
    main()
