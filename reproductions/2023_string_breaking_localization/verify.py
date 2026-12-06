"""Check both Hamiltonians and the published numerical panels."""

import argparse
from pathlib import Path

import jax
import numpy as np
import tensorcircuit as tc
from scipy.linalg import eigh, expm

from impurity import autocorrelation, mode_ipr
from spin import HX, VELOCITY, ising_spectrum
from tencirlab.reproduction_io import add_output_argument, output_directory
from tencirlab.spectral import return_probability

REFERENCE = Path(__file__).with_name("reference") / "paper_readings.npz"


def dense_ising_check():
    """Compare the sector sum to independent time propagation on a six-site ring."""
    sites, field = 6, 1.02
    states = np.arange(2**sites)
    z = 1 - 2 * ((states[:, None] >> np.arange(sites)) & 1)
    diagonal = -(z * np.roll(z, 1, axis=1)).sum(axis=1) - field * z.sum(axis=1)
    hamiltonian = np.diag(diagonal)
    for site in range(sites):
        hamiltonian[states, states ^ (1 << site)] = -HX
    times = np.array([0, 0.6, 3.1, 19.2])
    expected = [abs(expm(-1j * t * hamiltonian)[15, 15]) ** 2 for t in times]
    energy, weight = ising_spectrum(sites, field)
    np.testing.assert_allclose(weight.sum(), 1, atol=2e-13, rtol=0)
    np.testing.assert_allclose(
        return_probability(energy, weight, times), expected, atol=2e-12, rtol=0
    )


def dense_impurity_check():
    """Dephase physical S_z in the impurity and bath basis, retaining degeneracies."""
    for n in [6, 7]:
        for coupling in [0, 1.2, 2.3]:
            ham = np.zeros((n + 2, n + 2))
            ham[0, 0], ham[1, 1] = coupling, -coupling
            ham[:2, 2] = ham[2, :2] = -1 / np.sqrt(2)
            index = np.arange(2, n + 1)
            ham[index, index + 1] = ham[index + 1, index] = -1
            energy, states = eigh(ham)
            sz = np.diag([1, -1] + [0] * n)
            initial = np.array([1, 1] + [0] * n) / np.sqrt(2)
            left, right = states.T @ initial, states.T @ sz @ initial
            equal = np.isclose(energy[:, None], energy[None, :], atol=1e-11, rtol=0)
            memory = left @ (equal * (states.T @ sz @ states)) @ right
            np.testing.assert_allclose(
                autocorrelation(n, coupling), memory, atol=2e-12, rtol=0
            )
            np.testing.assert_allclose(
                mode_ipr(n, coupling), sum(states[:, 0] ** 4), atol=2e-12, rtol=0
            )


def difference(label, actual, expected, tolerance):
    err = np.abs(actual - expected)
    rms = np.sqrt(np.mean(err**2))
    print(f"{label}: {err.size} readings, RMS={rms:.6g}, max={err.max():.6g}")
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)


def paper_comparison(data, paper):
    for i, (band, dynamics) in enumerate([("b", "d"), ("c", "e")]):
        energy = paper[f"energy_{band}"]
        difference(f"2({band}) energies / v", data["bands"][i], energy, 0.0002)
        # Individual IPRs inside an exactly degenerate eigenspace depend on the basis.
        gaps = np.diff(energy, axis=1)
        distinct = np.pad(
            gaps > 0.001, ((0, 0), (1, 0)), constant_values=True
        ) & np.pad(gaps > 0.001, ((0, 0), (0, 1)), constant_values=True)
        difference(
            f"2({band}) IPR",
            data["band_ipr"][i][distinct],
            paper[f"color_{band}"][distinct],
            0.007,
        )
        for observable, label in [("full", "full"), ("effective", "graph")]:
            t, y = paper[f"{dynamics}_{label}"].T
            pred = np.interp(t, data["vt"], data[observable][i])
            tolerance = 5e-5 if observable == "full" else 0.002
            difference(f"2({dynamics}) {label}", pred, y, tolerance)
    for i, n in enumerate(data["sizes"]):
        x, y = paper[f"ipr_{n}"].T
        difference(
            f"3(b) N={n}",
            np.interp(x, data["coupling"], data["impurity_ipr"][i]),
            y,
            0.001,
        )
        x, y = paper[f"collapse_{n}"].T
        difference(
            f"3(c) N={n}",
            np.interp(x, data["collapse_x"][i], data["collapse_y"][i]),
            y,
            3.0,
        )
    x, y = paper["memory"].T
    difference(
        "3(d) autocorrelation",
        np.interp(x, data["memory_coupling"], data["memory"]),
        y,
        0.005,
    )
    for value, target, error in zip(
        data["scaling"], [1.41, 1.00, 1.02], [0.01, 0.05, 0.05]
    ):
        np.testing.assert_allclose(value, target, atol=error, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    dense_ising_check()
    dense_impurity_check()
    with np.load(out / "observables.npz") as archive:
        data = {key: np.asarray(archive[key]) for key in archive.files}
    np.testing.assert_allclose(data["full"][:, 0], 1, atol=2e-12, rtol=0)
    np.testing.assert_allclose(data["effective"][:, 0], 1, atol=2e-12, rtol=0)
    np.testing.assert_allclose(data["vt"][-1], 1e4 * VELOCITY, atol=1e-12, rtol=0)
    for key in ["full", "effective", "memory", "impurity_ipr"]:
        assert np.all((data[key] >= -1e-12) & (data[key] <= 1 + 1e-12)), key
    if data["momentum"].size == 17 or out == Path(__file__).with_name("outputs"):
        np.testing.assert_array_equal(data["sizes"], [100, 200, 400, 800])
        with np.load(REFERENCE) as paper:
            paper_comparison(data, paper)
    else:
        np.testing.assert_array_equal(data["sizes"], [20, 40, 80, 160])
    print("Independent Hamiltonian and observable checks passed.")


if __name__ == "__main__":
    main()
