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

    fit_data = np.vstack(
        [v["bp"][[15, 21], -1], v["mid"][:, -1], v["scan"][:, [1, 4], -1]]
    )
    intercept = np.polyfit(1 / v["bonds"], fit_data, 1)[1]
    print("Fig. 4(c) small-bond fit vs paper", intercept, ref["z20"][[14, 20]])
    np.testing.assert_allclose(intercept, ref["z20"][[14, 20]], atol=0.19, rtol=0)
    traces = ref["traces"]
    for key, values, limits in [
        ("plain", v["plain"], [0.02, 0.15, 0.20]),
        ("BP 16", v["bp"][[13, 17, 21]], [0.02, 0.16, 0.21]),
        ("BP 24", v["scan"][0, ::2], [0.01, 0.12, 0.17]),
        ("BP 32", v["scan"][1, ::2], [0.006, 0.09, 0.14]),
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
    print("Fig. 5 matched-bond RMS", size, "entropy RMS", ent)
    assert size < 0.02
    assert np.all(ent[:5] < 0.045) and max(ent) < 4
    assert v["larger"][-1, 1, -1] > v["entropy"][-1, -1]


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
    for key in ("bp", "pauli"):
        np.testing.assert_allclose(v[key][:, 1], np.cos(v["grid"]), atol=1e-10)
        np.testing.assert_allclose(v[key][0], 1, atol=1e-10)
    for data, bond in zip((v["entropy"], v["larger"][:, 1]), v["cell_bonds"]):
        assert data.min() > -1e-10 and data.max() <= np.log2(bond) + 1e-10
        q = (1 - np.sqrt(1 - np.sin(v["cell_angles"]) ** 4)) / 2
        np.testing.assert_allclose(
            data[:, 1], -q * np.log2(q) - (1 - q) * np.log2(1 - q), atol=1e-10
        )
    if len(v["echo_bonds"]) > 1:
        path = Path(__file__).resolve().parent / "reference" / "tindall.npz"
        check_default(v, dict(np.load(path)))
    print("Eagle checks passed")


if __name__ == "__main__":
    main()
