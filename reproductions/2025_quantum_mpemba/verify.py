"""Check charge sectors, initial states, circuit averages and published curves."""

import argparse
from math import comb
from pathlib import Path

import numpy as np

from tencirlab._reproduction_io import add_output_argument, output_directory


def check_sector(d):
    """Apply the ring gates directly, including the bond through the seam."""
    n = 2 * d["gates"].shape[1]
    state = d["initial"].reshape((2,) * n)
    for layer, start in zip(d["gates"], (1, 0)):
        for j, gate in enumerate(layer):
            left = start + 2 * j
            axes = (left, (left + 1) % n)
            pair = np.moveaxis(state, axes, (0, 1))
            result = gate @ pair.reshape(4, -1)
            state = np.moveaxis(result.reshape(pair.shape), (0, 1), axes)
    state = state.ravel()
    for key in ("dense", "sector_state"):
        np.testing.assert_allclose(d[key], state, atol=1e-12, rtol=0)
    charge = np.array([i.bit_count() for i in range(state.size)])
    weights = np.bincount(charge, weights=abs(d["initial"]) ** 2)
    np.testing.assert_allclose(d["sector_weights"], weights, atol=1e-12)
    half = n // 2
    middle = (state * (charge == half)).reshape(1 << half, -1) / np.sqrt(weights[half])
    singular = np.linalg.svd(middle, compute_uv=False)
    np.testing.assert_allclose(
        d["sector_entropy"], -np.log(np.sum(singular**4)), atol=1e-12
    )
    print("U(1) amplitude max error", abs(state - d["sector_state"]).max())


def initial(angles, cut):
    # Reversing either Bernoulli factor preserves the autocorrelation at zero.
    p = np.sin(np.array(angles) / 2) ** 2
    probabilities = np.array(
        [comb(cut, k) * p**k * (1 - p) ** (cut - k) for k in range(cut + 1)]
    )
    return -np.log(np.sum(probabilities**2, axis=0))


def check_observables(d):
    tilts = [0.6, 0.8, 1.2]
    np.testing.assert_allclose(
        d["tf"][:, 0], initial([0.4, *tilts], int(d["cut"])), atol=1e-12
    )
    np.testing.assert_allclose(
        d["large_taf"][:, 0], initial([0.4, *tilts], 2), atol=1e-12
    )
    for q, angles in [
        (1, [0.2, 0.4, 0.6, 0.8]),
        (2, [0.05, 0.1, 0.15, 0.2, 0.4, 0.6, 0.8]),
    ]:
        values = d[f"op{q}"]
        assert (values > 0).all()
        np.testing.assert_allclose(
            values[:, 0], np.sin(angles) ** 2 / (4 * q), atol=1e-12
        )
    for name, n, cut in zip(("taf", "color_tf", "color_taf"), d["sites"], (3, 3, 2)):
        p, dephased = d[name + "_samples"].astype(float).transpose(2, 3, 1, 0)
        assert np.all((0 < dephased) & (dephased <= p + 2e-6) & (p <= 1 + 2e-5))
        means = np.stack(
            [np.log(p / dephased).mean(-1), np.log(p.mean(-1) / dephased.mean(-1))]
        )
        np.testing.assert_allclose(d[name][:, :, 1:], means, atol=1e-12)
        for curve in d[name]:
            np.testing.assert_allclose(
                curve[:, 0], initial(tilts, min(cut, int(n) // 2)), atol=1e-12
            )
        assert (d[name + "_error"][..., 1:] > 0).all()
    for name in d.files:
        assert np.isfinite(d[name]).all()
        if name.startswith("cross"):
            assert np.all(d[name] > 0) and np.all(np.diff(d[name]) > 0)
    assert d["tf"][0, 0] < d["tf"][1, 0] and d["tf"][0, -1] > d["tf"][1, -1]


def compare(name, actual, expected, limit):
    delta = actual - expected
    rms = np.sqrt(np.mean(delta**2))
    print(f"{name}: RMS {rms:.6g}, max {abs(delta).max():.6g}")
    assert rms < limit, name


def check_published(d, ref):
    np.testing.assert_array_equal(d["sites"], [20, 12, 8])
    compare("1a", d["tf"], ref["tf"], 0.02)
    for i, kind in enumerate(("quenched", "annealed")):
        compare("1b " + kind, d["taf"][i], ref["taf"][i], 0.009)
    assert (np.diff(d["taf"][0], axis=0) > 0).all()
    for name in ref.files:
        if name.startswith("cross"):
            compare("1c " + name, d[name], ref[name], 6)
            assert abs(d[name] - ref[name]).max() <= 13
    for pair, n in (("0406", 1024), ("0608", 512)):
        times = d[f"cross{n}_{pair}"]
        cuts = np.arange(1, len(times) + 1)
        fit = d["fit" + pair]
        linear = np.polyval(np.polyfit(cuts, times, 1), cuts)
        assert np.linalg.norm(times - np.polyval(fit, cuts)) < 0.1 * np.linalg.norm(
            times - linear
        )
        assert 0.12 < fit[0] < 0.38
        print("1c quadratic", pair, fit)
    compare("1d log", np.log(d["op1"][:, :45]), np.log(ref["op1"]), 0.03)
    assert np.all(np.diff(d["rate"]) > 0)
    visible = np.log(ref["op2"]) >= -20
    compare(
        "3 log, plotted range",
        np.log(d["op2"][visible]),
        np.log(ref["op2"][visible]),
        0.04,
    )
    compare("3 log, full archive", np.log(d["op2"]), np.log(ref["op2"]), 0.16)
    a = np.log10(d["color_tf"][0])
    mid = (a[:, 1:] + a[:, :-1]) / 2
    compare("S2a log10", mid[:, ref["color_tf_indices"]], ref["color_tf"], 0.06)
    b = np.log10(d["color_bulk"][:, ref["color_bulk_indices"]])
    compare("S2b log10", b, ref["color_bulk"], 0.03)
    c = d["color_taf"][0]
    compare("S2c", (c[:, :4] + c[:, 1:5]) / 2, ref["color_taf"], 0.015)
    for y in (d["color_tf"][0], d["color_bulk"]):
        assert y[0, 0] < y[-1, 0] and y[0, -1] > y[-1, -1]
    p, dephased = d["color_taf_samples"][:, -1].astype(float).transpose(1, 0, 2)
    paired = np.diff(np.log(p / dephased)[:, 1:], axis=1).ravel()
    error = paired.std(ddof=1) / np.sqrt(len(paired))
    print(f"S2c final paired difference {paired.mean():.6g} +/- {error:.6g}")
    assert paired.mean() > -4 * error
    compare("S3", d["large_taf"][:, :12], ref["large_taf"], 0.008)
    assert np.all(np.diff(d["large_taf"], axis=0) > 0)


def main():
    parser = argparse.ArgumentParser()
    add_output_argument(parser)
    out = output_directory(parser, __file__, parser.parse_args().out)
    with np.load(out / "observables.npz") as d:
        check_sector(d)
        check_observables(d)
        if int(d["cut"]) == 16:
            with np.load(
                Path(__file__).resolve().parent / "reference" / "published.npz"
            ) as ref:
                check_published(d, ref)


if __name__ == "__main__":
    main()
