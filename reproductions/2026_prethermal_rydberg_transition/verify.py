"""Independent small-chain and matched-coordinate checks for the Rydberg quenches."""

import argparse
from pathlib import Path

import jax
import numpy as np
from scipy.linalg import eigh, expm
import tensorcircuit as tc

from main import (
    OMEGA,
    canonical_curves,
    finite_curve_point,
    finite_shots,
    phase_map_cell,
    ring,
    spectral_readout,
    tebd_trajectory,
)
from tencirlab._reproduction_io import add_output_argument, output_directory


def verify_quench():
    """Compare with a full computational basis, including the spatial XX observable."""
    sites, radius, delta = 6, 1.4, 2.4
    index = np.arange(1 << sites)
    occupation = (index[:, None] >> np.arange(sites)) & 1
    distance = np.sin(np.pi * np.arange(1, sites) / sites) / np.sin(np.pi / sites)
    interaction = sum(
        (radius / distance[j - i - 1]) ** 6 * occupation[:, i] * occupation[:, j]
        for i in range(sites)
        for j in range(i + 1, sites)
    )
    h = np.diag(interaction - delta * occupation.sum(axis=1))
    xx = np.zeros_like(h)
    for i in range(sites):
        h[index, index ^ (1 << i)] = 0.5
        xx[index, index ^ (1 << i) ^ (1 << ((i + 1) % sites))] += 1 / sites
    z = 1 - 2 * occupation
    zz = (z * np.roll(z, 1, axis=1)).mean(axis=1)
    e, v = eigh(h)
    clock = 0.01 * np.arange(1001)
    psi = (v * v[0]) @ np.exp(-1j * OMEGA * np.outer(e, clock))
    prob = abs(psi) ** 2
    model = ring(sites)
    observables, xs, _, _, _ = spectral_readout(model, radius, delta, full=True)
    np.testing.assert_allclose(observables[1], zz @ prob, atol=5e-12)
    np.testing.assert_allclose(
        xs, ((xx @ psi) * psi.conj()).real.sum(axis=0), atol=5e-12
    )
    np.testing.assert_allclose(
        spectral_readout(model, radius, delta, start=5.0),
        (zz @ prob)[500:].mean(),
        atol=2e-12,
    )
    np.testing.assert_allclose(
        phase_map_cell(model, radius, delta),
        (zz @ prob)[500:].mean(),
        rtol=0,
        atol=2e-12,
    )
    # Average the nine published experimental times directly in the full bit basis.
    pairs = (occupation * np.roll(occupation, 1, axis=1)).mean(axis=1)
    exact_nn = pairs @ prob[:, 80:401:40]
    trapezoid = (exact_nn[1:-1].sum() + 0.5 * (exact_nn[0] + exact_nn[-1])) / 8.0
    _, _, noise_free = finite_shots(model, radius, delta, 170602, 60)
    np.testing.assert_allclose(noise_free, trapezoid, atol=1e-12)
    # Eight sites give enough distinct symmetry eigenvalues for the Krylov check.
    check = ring(8)
    mean, drift = finite_curve_point(check, radius, delta, dimension=24, stride=2)
    target = spectral_readout(check, radius, delta)
    np.testing.assert_allclose(mean, target, atol=5e-9)
    assert drift < 2e-9, drift


def verify_canonical():
    sites = 6
    eye = np.eye(2)
    flip = np.array([[0.0, 1.0], [1.0, 0.0]])
    number = np.diag([0.0, 1.0])

    def at_site(op, j):
        matrix = np.ones((1, 1))
        for i in range(sites):
            matrix = np.kron(matrix, op if i == j else eye)
        return matrix

    counts = np.array([np.diag(at_site(number, j)) for j in range(sites)])
    drive = 0.5 * sum(at_site(flip, j) for j in range(sites))
    angles = 2 * np.pi * np.arange(sites) / sites
    positions = np.stack([np.cos(angles), np.sin(angles)], axis=1) / (
        2 * np.sin(np.pi / sites)
    )
    energy = sum(
        (1.4 / np.linalg.norm(positions[i] - positions[j])) ** 6 * counts[i] * counts[j]
        for i in range(sites)
        for j in range(i)
    )
    walls = counts * np.roll(counts, 1, axis=0)
    spins = 1 - 2 * counts
    zz = (spins * np.roll(spins, 1, axis=0)).mean(axis=0)
    for blockade in (False, True):
        keep = walls.sum(axis=0) == 0 if blockade else np.ones(2**sites, bool)
        delta = [-3.0, 0.0, 5.0]
        betas, predicted = canonical_curves(sites, 1.4, delta, blockade)
        for d, b, value in zip(delta, betas, predicted):
            h = drive[np.ix_(keep, keep)] + np.diag(
                (energy - d * counts.sum(axis=0))[keep]
            )
            e, v = eigh(h)
            p = np.exp(-b * e - max(-b * e))
            p /= p.sum()
            np.testing.assert_allclose(p @ e, 0, atol=1e-10)
            np.testing.assert_allclose(p @ ((v**2).T @ zz[keep]), value, atol=1e-11)


def tebd_ed_check(trajectory):
    sites, delta, time = 6, 0.5, 0.16
    states = np.arange(2**sites)
    occ = (states[:, None] >> np.arange(sites)) & 1
    energy = 1.4**6 * (
        (occ[:, :-1] * occ[:, 1:]).sum(axis=1)
        + (occ[:, :-2] * occ[:, 2:]).sum(axis=1) / 64
    ) - delta * occ.sum(axis=1)
    hamiltonian = np.diag(energy)
    for site in range(sites):
        hamiltonian[states, states ^ (1 << site)] = 0.5
    z = 1 - 2 * occ
    observable = (z[:, :-1] * z[:, 1:]).sum(axis=1) / sites
    final = expm(-1j * (2 * np.pi * 2.5 * time) * hamiltonian)[:, 0]
    expected = (abs(final) ** 2) @ observable
    errors = []
    for dt in (0.02, 0.01, 0.005):
        values = trajectory(sites, 8, delta, dt, round(time / dt))
        np.testing.assert_allclose(values[0], (sites - 1) / sites, atol=2e-7)
        errors.append(abs(float(values[-1]) - expected))
    ratios = np.array(errors[:-1]) / errors[1:]
    assert np.all((3 < ratios) & (ratios < 5)), (errors, ratios)
    return np.array(errors), ratios


def source_residuals(value, published):
    """Return matched and published point counts, RMS and maximum residual per panel.

    Keep the published coordinates and point count for every panel.
    """
    result = {}

    def compare(name, key, axes, run_row=(), pub_row=()):
        trial = np.asarray(value[key])[run_row]
        target = np.asarray(published[key])[pub_row]
        run_idx, ref_idx = [], []
        for axis in axes:
            x = np.asarray(value[axis])
            xref = np.asarray(published[axis])
            index = np.abs(x[:, None] - xref).argmin(axis=1)
            keep = np.flatnonzero(np.isclose(x, xref[index], rtol=0, atol=2e-8))
            run_idx.append(keep)
            ref_idx.append(index[keep])
        error = (trial[np.ix_(*run_idx)] - target[np.ix_(*ref_idx)]).ravel()
        error = error[np.isfinite(error)]
        rms = np.sqrt(np.mean(error**2)) if error.size else np.nan
        maximum = np.max(np.abs(error)) if error.size else np.nan
        result[name] = (error.size, target.size, rms, maximum)

    if int(value.get("ring_n", 16)) == 16:
        compare("2a", "map_zz", ("map_radius", "map_delta"))
        for j, delta in enumerate(value["trace_delta"]):
            src = np.flatnonzero(np.isclose(published["trace_delta"], delta))
            if src.size:
                compare(f"2b Δ/Ω={delta:g}", "trace_zz", ("trace_t",), j, src[0])
        for key, axis in (
            ("cut_zz", "cut_delta"),
            ("thermal_blockade", "thermal_blockade_delta"),
            ("thermal_full", "thermal_full_delta"),
        ):
            compare(f"2d {key}", key, (axis,))
        for j, obs in enumerate(("nn", "ZZ", "XX")):
            compare(f"3b k={j+1}", "island", ("island_delta",), j, j)
            compare(f"ED9a {obs}", "ed9_obs", ("ed9_delta",), j, j)
        compare("ED9c finite", "short_zz", ("short_t", "time_delta"))
        compare("ED9c 100 µs", "long_zz", ("time_delta",))
        compare("ED9c diagonal", "diag_zz", ("diag_delta",))
        compare("ED9d", "loss_nn", ("loss_delta", "loss_v"))
    for j, n in enumerate(value["sizes"]):
        src = np.flatnonzero(published["sizes"] == n)
        if src.size:
            compare(f"ED9b N={int(n)}", "size_zz", ("size_delta",), j, src[0])
    if int(value.get("tebd_n", 52)) == 52:
        for j, chi in enumerate(value["tebd_chi"]):
            src = np.flatnonzero(published["tebd_chi"] == chi)
            if src.size:
                compare(
                    f"ED10a χ={int(chi)}",
                    "tebd_trace",
                    ("tebd_trace_delta", "tebd_t"),
                    j,
                    src[0],
                )
    return result


def verify_resonances_and_decay(values, published):
    """Check finite-size resonance positions and the five finite-shot decay rates."""
    detunings = values["size_delta"]
    if len(detunings) == len(published["size_delta"]):
        np.testing.assert_allclose(detunings, published["size_delta"], atol=1e-10)
        for sites, trace in zip(values["sizes"], values["size_zz"]):
            if np.isfinite(trace).all():
                row = np.flatnonzero(published["sizes"] == sites)[0]
                for lo, hi in ((-0.4, 0.6), (2.2, 2.6), (3.4, 4.0), (4.7, 5.2)):
                    window = (lo <= detunings) & (detunings <= hi)
                    assert (
                        trace[window].argmin()
                        == published["size_zz"][row, window].argmin()
                    )

    if int(values["loss_shots_per_time"]) == 60:
        np.testing.assert_allclose(values["loss_v"], published["loss_v"], atol=1e-12)
        centered = values["loss_v"] - values["loss_v"].mean()
        weights = centered / (centered @ centered)
        mean, source = values["loss_nn"], published["loss_nn"]
        rates = -(np.log(mean) @ weights)
        source_rates = -(np.log(source) @ weights)
        # First-order SEM of an unweighted log-linear slope for independent points.
        variance = (
            (values["loss_sem"] / mean) ** 2 + (published["loss_sem"] / source) ** 2
        ) @ weights**2
        assert np.all(rates > 0)
        np.testing.assert_array_less(
            np.abs(rates - source_rates), 3 * np.sqrt(variance)
        )


def verify_output(values, published_default=False):
    np.testing.assert_allclose(values["trace_zz"][:, 0], 1, atol=2e-10)
    np.testing.assert_allclose(values["short_zz"][0], 1, atol=2e-10)
    traces = values["tebd_trace"]
    expected_shape = (len(values["tebd_chi"]), 2, len(values["tebd_t"]))
    assert traces.shape == expected_shape and np.isfinite(traces).all()
    np.testing.assert_array_equal(values["tebd_trace_delta"], [0.0, 0.5])
    np.testing.assert_allclose(
        traces[:, :, 0], (values["tebd_n"] - 1) / values["tebd_n"], atol=3e-7
    )
    if published_default:
        np.testing.assert_array_equal(values["tebd_chi"], [8, 16, 32, 64])
        assert traces.shape == (4, 2, 401)
        assert values["map_zz"].shape == (65, 101)
        np.testing.assert_array_equal(
            np.isfinite(values["size_zz"]).sum(axis=1), [101] * 5 + [32]
        )
    for key in (
        "map_zz",
        "trace_zz",
        "cut_zz",
        "thermal_blockade",
        "thermal_full",
        "island",
        "ed9_obs",
        "short_zz",
        "long_zz",
        "diag_zz",
        "loss_nn",
        "loss_sem",
        "tebd_trace",
    ):
        assert np.isfinite(values[key]).all(), f"non-finite values in {key}"
    assert np.all(values["loss_sem"] >= 0)
    # Published partial runs retain their own axes and missing-data masks.
    reference = Path(__file__).resolve().parent / "reference" / "published.npz"
    if reference.is_file():
        with np.load(reference) as published:
            if published_default:
                for axis in ("map_delta", "map_radius"):
                    np.testing.assert_allclose(
                        values[axis], published[axis], rtol=0, atol=2e-8
                    )
            residuals = source_residuals(values, published)
            verify_resonances_and_decay(values, published)
            if int(values["tebd_n"]) == 52:
                caps = values["tebd_chi"]
                benchmarks = np.asarray(published["tebd_trace"])
                published_caps = np.asarray(published["tebd_chi"])
                # Check the cap assignment independently at each of the two detunings.
                error = traces[:, None] - benchmarks[None, :]
                nearest = np.argmin(np.mean(error**2, axis=-1), axis=1)
                np.testing.assert_array_equal(
                    published_caps[nearest],
                    np.broadcast_to(caps[:, None], nearest.shape),
                )
                if len(caps) == len(published_caps):
                    for history in (traces, benchmarks):
                        spacing = np.sqrt(
                            np.mean(np.diff(history, axis=0) ** 2, axis=-1)
                        )
                        assert np.all(np.diff(spacing, axis=0) < 0)
        if published_default:
            assert len(residuals) == 28, len(residuals)
        for key, (count, total, rms, worst) in residuals.items():
            print(f"{key:24s} {count:4d}/{total:<4d} RMS {rms:.6g} max {worst:.6g}")
            assert count > 0, (key, count, total)
            if published_default:
                expected = 32 if key == "ED9b N=20" else total
                assert count == expected, (key, count, expected)
            limits = {
                "2a": 0.001,
                "2d cut_zz": 0.0001,
                "2d thermal_": 1e-10,
                "2b ": 0.014,
                "3b ": 0.00003,
                "ED9a ": 0.0001,
                "ED9d": 0.009,
                "ED10a χ=512": 0.0035,
                "ED10a χ=256": 0.0045,
                "ED10a ": 0.055,
                "ED9b N=16": 0.016,
                "ED9b ": 0.002,
                "ED9c finite": 0.008,
                "ED9c 100": 0.0001,
                "ED9c diag": 1e-10,
            }
            for prefix, bound in limits.items():
                if key.startswith(prefix):
                    assert rms < bound, (key, rms, bound)
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    jax.config.update("jax_enable_x64", True)
    verify_quench()
    verify_canonical()
    errors, ratios = tebd_ed_check(tebd_trajectory)
    print("Six-site open-chain TEBD errors and refinement ratios", errors, ratios)
    with np.load(out / "observables.npz") as values:
        verify_output(values, out == Path(__file__).resolve().with_name("outputs"))


if __name__ == "__main__":
    main()
