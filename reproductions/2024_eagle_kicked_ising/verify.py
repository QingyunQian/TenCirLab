"""Independent circuit, operator, light-cone and published-data checks."""

import argparse
from pathlib import Path

import jax
import numpy as np
import tensorcircuit as tc

from main import eagle, exact_cone, strings
from tencirlab._reproduction_io import add_output_argument, output_directory


def clifford_word(site, edges):
    """Propagate a signed Pauli in the X-before-Z convention."""
    x, z, phase = set(), {site}, 1
    for _ in range(5):
        phase *= (-1j) ** len(z)
        x ^= z
        for i, j in edges:
            if (i in x) != (j in x):
                phase *= -1j
                z ^= {i, j}
    return x, z, phase / (1j ** len(x & z))


def check_geometry():
    layers = eagle()
    edges = sum(layers, [])
    for layer in layers:
        assert len(set(np.ravel(layer))) == 2 * len(layer)
    assert len({tuple(sorted(pair)) for pair in edges}) == 144
    counts = np.bincount(np.ravel(edges))
    np.testing.assert_array_equal(np.bincount(counts), [0, 2, 89, 36])
    for site, word, sign in zip((13, 58), strings(), (1, -1)):
        x, z, factor = clifford_word(site, edges)
        assert (x, z) == word and factor == sign


def check_cone():
    """Check complex phases against a direct five-qubit state vector."""
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (3, 4)]
    h = 0.73
    c = tc.Circuit(5)
    for _ in range(5):
        for i in range(5):
            c.apply_general_gate(tc.gates.rx_gate(theta=h), i)
        for i, j in edges:
            c.apply_general_gate(tc.gates.rzz_gate(theta=-np.pi / 2), i, j)
    for x, z in [(set(), {1}), ({0, 2}, {2, 4})]:
        direct = c.expectation_ps(x=sorted(x - z), y=sorted(x & z), z=sorted(z - x))
        np.testing.assert_allclose(
            exact_cone(edges, x, z, [h])[0], direct, rtol=0, atol=1e-12
        )


def rms(diff):
    return np.sqrt(np.mean(diff**2, axis=-1))


def check_echoes(v, ref):
    points = v["markers"]
    np.testing.assert_allclose(v["angles"][points], np.r_[np.arange(1, 16) / 10, 1.56])
    np.testing.assert_array_equal(v["echo_bonds"], [32, 64, 128])
    np.testing.assert_allclose(v["echo"][:, :, -1], 1.0, rtol=0, atol=1e-10)
    err = np.max(np.abs(v["mean"] - v["exact"][0]))
    assert err < 1e-11
    diff = v["echo"] - v["exact"][1:]
    print("Fig. 3 max mean error", err)
    for sample in (points, np.delete(np.arange(len(v["angles"])), points)):
        delta = rms(diff[:, :, sample])
        print("Echo RMS by bond", delta)
        assert np.all(delta < [[0.002, 0.01], [0.0002, 0.001], [0.00008, 0.0001]])
    assert np.max(np.abs(diff[-1])) < 0.0003

    # Use the common visible positions in each of the two log-error plots.
    for i, (name, visible, common) in enumerate(
        [
            ("weight10", points, points[:-1]),
            ("weight17", points[np.r_[0, 7:16]], points[7:-1]),
        ]
    ):
        paper = ref[name + "_readings"]
        bars = ref[name + "_errors"]
        ours = v["echo"][-2:, i][:, visible]
        print(name, "RMS vs digitized upper markers", rms(ours - paper))
        print(
            name, "RMS on common lower markers", rms(diff[-2:, i][:, common]), rms(bars)
        )
        assert np.all(rms(ours - paper) < [0.004, 0.00025])
        # Check that the log and linear digitizations describe the same data.
        shown = paper[:, 1:-1] if i else paper[:, :-1]
        np.testing.assert_allclose(
            abs(shown - v["exact"][i + 1, common]), bars, atol=4e-5, rtol=0
        )


def check_default(v, ref):
    check_echoes(v, ref)
    np.testing.assert_allclose(v["grid"][1:-1], ref["theta"], atol=1e-14, rtol=0)
    for key, limit in [("bp", 0.18), ("pauli", 0.02)]:
        diff = v[key][1:-1, -1] - ref["z20"]
        print(f"Fig. 4(b) {key} RMS {rms(diff):.6g}, max {max(abs(diff)):.6g}")
        assert rms(diff) < limit

    tree = v["influence"].real.copy()
    tree[v["refinement"]] = v["refined"].real
    for data in (v["influence"], v["refined"], v["long"]):
        assert np.max(abs(data.imag)) < 0.006
    diff = tree[1:-1, -1] - ref["z20"]
    print("Fig. 4(b) tree RMS and max", rms(diff), max(abs(diff)))
    assert rms(diff) < 0.009 and max(abs(diff)) < 0.03

    # Reanalyse the published finite-bond points without mixing them into our fits.
    inv = 1 / ref["large_bonds"]
    paper = np.polyfit(inv, ref["series"], 1)[1]
    np.testing.assert_allclose(paper, ref["z20"], atol=1e-12, rtol=0)
    tail = np.polyfit(inv[-3:], ref["series"][-3:, [12, 16, 20]], 1)[1]
    np.testing.assert_allclose(tail, ref["traces"][:, -1], atol=1e-12, rtol=0)
    fit_data = np.vstack(
        [
            v["bp"][[15, 21], -1],
            v["mid"][:, -1],
            v["scan"][:, [1, 4], -1],
            v["high"][:, -1],
        ]
    )
    intercept = np.polyfit(1 / v["bonds"], fit_data, 1)[1]
    cell_fit = np.polyfit(1 / v["cell_bonds"][1:4], v["cell_fit"], 1)[1]
    print("Fig. 4(c) finite, cell and archive", intercept, cell_fit, paper[[14, 20]])
    np.testing.assert_allclose(cell_fit, paper[[14, 20]], atol=0.05, rtol=0)
    np.testing.assert_allclose(intercept, ref["z20"][[14, 20]], atol=0.16, rtol=0)
    np.testing.assert_allclose(v["high"][:, 0:5], v["mid"][:, 0:5], atol=1e-10, rtol=0)
    traces = ref["traces"]
    for key, values, limits in [
        ("plain", v["plain"], [0.02, 0.15, 0.20]),
        ("BP 16", v["bp"][[13, 17, 21]], [0.02, 0.16, 0.21]),
        ("BP 24", v["scan"][0, ::2], [0.01, 0.12, 0.17]),
        ("BP 32", v["scan"][1, ::2], [0.006, 0.09, 0.14]),
        ("Tree IF", tree[[13, 17, 21]], [0.007, 0.006, 0.008]),
        ("Pauli", v["pauli"][[13, 17, 21]], [0.06, 0.04, 0.02]),
    ]:
        delta = rms(values - traces)
        print("Fig. 4(d–f)", key, delta)
        assert np.all(delta < limits)

    # The paper plots 21 magnetizations across a horizontal range of 50.
    curve = ref["published_finite"]
    np.testing.assert_allclose(curve[:5], v["finite"][:5], rtol=0, atol=5e-5)
    np.testing.assert_allclose(curve[-1], ref["series"][-2, 18], rtol=0, atol=5e-5)
    size = rms(v["finite"] - v["cell"][-1])
    ent = rms(v["larger"][:, 1] - ref["published_entropy"])
    samples = rms(v["long"].real[:21] - curve)
    high_ent = rms(v["cell_scan"][:4, 1] - ref["published_entropy"][5:])
    peak_ent = rms(v["cell_peak"][1] - ref["published_entropy"][-1])
    print("Fig. 5 matched-bond RMS", size, "IF vs indexed samples", samples)
    print("Fig. 5 entropy RMS", ent, high_ent, peak_ent)
    assert samples < 0.025
    assert np.all(high_ent < ent[5:]) and peak_ent < high_ent[-1]
    assert peak_ent < 3.1
    assert v["cell_peak"][1, -1] > v["cell_scan"][3, 1, -1] > v["larger"][-1, 1, -1]
    assert size < 0.02
    assert np.all(ent[:5] < 0.045) and max(ent) < 4
    assert v["larger"][-1, 1, -1] > v["entropy"][-1, -1]

    # Step-40 theta_h=0.8 inverse-bond check for the Fig. 5 inset.
    s40 = np.array(
        [
            v["entropy"][7, 40],
            v["larger"][7, 1, 40],
            v["cell_scan"][2, 1, 40],
            v["cell_step40_hi"][40],
        ]
    )
    s40_fit = np.polyfit(1 / v["cell_bonds"][:4], s40, 1)[1]
    print(
        "Fig. 5 step-40 theta_h=0.8 cut entropy (24,48,64,80)",
        s40,
        "1/chi intercept",
        s40_fit,
        "paper",
        ref["published_entropy"][7, 40],
    )
    assert np.all(np.diff(s40) > 0)

    # Separate BP iteration sensitivity and six-bond symmetry spread from truncation.
    bp_eagle_rms = rms(v["bp_eagle"] - traces[2])
    eagle_conv = np.max(np.abs(v["bp_eagle"][-1] - v["bp_eagle"][-2]))
    eagle_iter_rms = rms(v["bp_eagle"][1] - v["bp_eagle"][-1])
    print(
        "BP sensitivity Eagle chi=24 h=1.0: RMS by iters",
        bp_eagle_rms,
        "z20",
        v["bp_eagle"][:, -1],
        "iter2-vs-20 RMS",
        eagle_iter_rms,
        "10-vs-20 max",
        eagle_conv,
    )
    assert eagle_conv < 0.005
    assert eagle_iter_rms < 0.15 * bp_eagle_rms[-1]

    cut = v["bp_cell_bonds"][:, :, 0]
    spread = np.ptp(v["bp_cell_bonds"], axis=-1).max(axis=-1)
    cell_conv = np.max(np.abs(cut[-1] - cut[-2]))
    cell_iter_rms = rms(cut[1] - cut[-1])
    cell_iter_max = np.max(np.abs(cut[1] - cut[-1]))
    cell_trunc_gap = abs(ref["published_entropy"][-1, -1] - cut[-1, -1])
    print(
        "BP sensitivity cell chi=48 h=0.9: cut_ent50",
        cut[:, -1],
        "6-bond max spread",
        spread,
        "iter2-vs-20 RMS/max",
        cell_iter_rms,
        cell_iter_max,
        "10-vs-20 max/end",
        cell_conv,
        abs(cut[-1, -1] - cut[-2, -1]),
    )
    assert cell_conv < 0.01 and abs(cut[-1, -1] - cut[-2, -1]) < 0.001
    assert cell_iter_rms < 0.05 and cell_iter_max < 0.02 * cell_trunc_gap
    assert spread[1] < 0.05 and spread[-1] < 0.01 and spread[-1] < spread[1] / 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    check_geometry()
    jax.config.update("jax_enable_x64", True)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        check_cone()
    v = dict(np.load(out / "observables.npz"))
    assert all(np.isfinite(y).all() for y in v.values())
    np.testing.assert_allclose(
        v["exact"][:, [0, -1]], [[1, 0], [0, 1], [0, 1]], atol=1e-12
    )
    for key in ("bp", "pauli", "influence"):
        np.testing.assert_allclose(v[key][:, 1], np.cos(v["grid"]), atol=1e-10)
        np.testing.assert_allclose(v[key][0], 1, atol=1e-10)
    np.testing.assert_allclose(
        v["long"][:21],
        v["influence"][np.searchsorted(v["grid"], 0.9)],
        atol=1e-8,
        rtol=0,
    )
    np.testing.assert_allclose(v["bp_eagle"][:, 0], 1, atol=1e-10)
    np.testing.assert_allclose(v["bp_eagle"][:, 1], np.cos(1.0), atol=1e-10)
    np.testing.assert_allclose(v["bp_cell_z"][:, 0], 1, atol=1e-10)
    np.testing.assert_allclose(v["bp_cell_z"][:, 1], np.cos(0.9), atol=1e-10)
    bonds = v["cell_bonds"]
    for data, bond, angles in (
        (v["entropy"], bonds[0], v["cell_angles"]),
        (v["larger"][:, 1], bonds[1], v["cell_angles"]),
        (v["cell_scan"][:, 1], bonds[2], np.arange(6, 11) / 10),
        (v["cell_step40_hi"][None], bonds[3], np.array([0.8])),
        (v["cell_peak"][None, 1], bonds[-1], np.array([0.9])),
        (
            v["bp_cell_bonds"].transpose(0, 2, 1).reshape(-1, 51),
            int(v["bp_cell_bond"]),
            np.full(v["bp_cell_bonds"].shape[0] * 6, 0.9),
        ),
    ):
        assert data.min() > -1e-10 and data.max() <= np.log2(bond) + 1e-10
        q = (1 - np.sqrt(1 - np.sin(angles) ** 4)) / 2
        np.testing.assert_allclose(
            data[:, 1], -q * np.log2(q) - (1 - q) * np.log2(1 - q), atol=1e-10
        )
    if len(v["echo_bonds"]) > 1:
        path = Path(__file__).resolve().parent / "reference" / "tindall.npz"
        check_default(v, dict(np.load(path)))
    print("Eagle checks passed")


if __name__ == "__main__":
    main()
