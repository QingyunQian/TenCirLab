"""Independent state-vector, MPS and Pauli checks and published-curve residuals."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from main import SCALES, gates, patch, sidebands, torino
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.brickwork_mps import brickwork_observations, product_mps
from tencirlab.pauli_propagation import (
    ising_z_evolution,
    low_weight_evolution,
    two_site_transfers,
)
from tencirlab.simple_update import graph_magnetization


def exact_chain(n, steps, x, z):
    """Unfused order of Eq. (2), reading Z on site 2."""
    state = jnp.eye(1, 2**n, dtype=complex)[0]
    values = [1.0]
    for _ in range(steps):
        c = tc.Circuit(n, inputs=state)
        for i in range(n):
            c.apply_general_gate(tc.gates.rx_gate(theta=x * np.pi), i)
        for i in range(n - 1):
            c.apply_general_gate(tc.gates.rzz_gate(theta=-np.pi / 2), i, i + 1)
        for i in range(n):
            c.apply_general_gate(tc.gates.rz_gate(theta=z * np.pi), i)
        state = c.state()
        values.append(2 * jnp.sum(jnp.abs(state.reshape((4, 2, -1))[:, 0]) ** 2) - 1)
    return np.asarray(values)


def check_chain():
    """Six spins admit untruncated bond and operator representations."""
    n, steps = 6, 10
    x, z = 0.83, 0.37
    exact = exact_chain(n, steps, x, z)
    start = jnp.tile(jnp.array([1.0, 0.0], dtype=complex), (n, 1))
    single, gate = gates(x, z)
    even = [(0, 1), (2, 3), (4, 5)]
    odd = [(1, 2), (3, 4)]
    graph = graph_magnetization(start, [even, odd[:1], odd[1:]], single, gate, 8, steps)
    zz = gate.reshape(4, 4)
    combined = zz @ jnp.kron(single, single)
    layers = jnp.repeat(jnp.stack([combined, zz])[:, None], n // 2, axis=1)

    def observe(tensors):
        state = tensors[0][0]
        for tensor in tensors[1:]:
            state = jnp.einsum("...a,asb->...sb", state, tensor)
        prob = jnp.abs(state.reshape(4, 2, -1)) ** 2
        return 2 * prob[:, 0].sum() / prob.sum() - 1

    mps, _ = brickwork_observations(product_mps(start, 8), layers, steps, observe)
    count, sweep = low_weight_evolution(n, n)
    coeff = jnp.zeros(count).at[3 * 2 + 2].set(1.0)
    bonds = jnp.array(odd + even)
    ptm = two_site_transfers()(jnp.stack([zz] * 2 + [combined] * 3))
    pauli = [1.0]
    for _ in range(steps):
        coeff, value = sweep(coeff, bonds, ptm[:, 1:, 1:], ptm[:, 1:7, 1:7])
        pauli.append(value)
    cluster = ising_z_evolution(n, even + odd, n)
    projected = cluster(single, jnp.zeros(n, dtype=int), jnp.eye(n)[2], steps)
    for name, values in [
        ("graph", graph[:, 2]),
        ("MPS", mps),
        ("Pauli", pauli),
        ("cluster", projected),
    ]:
        diff = np.max(np.abs(np.asarray(values) - exact))
        print(f"{name} vs. state vector, maximum error {diff:.3g}")
        np.testing.assert_allclose(values, exact, atol=2e-8, rtol=0)


def geometry():
    layers = torino()
    assert [len(layer) for layer in layers] == [54, 49, 47]
    for layer in layers:
        assert len(set(np.ravel(layer))) == 2 * len(layer)
    edges = [tuple(sorted(e)) for layer in layers for e in layer]
    assert len(set(edges)) == 150
    assert np.bincount(np.ravel(edges)).max() == 3
    ids, small = patch()
    assert sum(map(len, small)) == 30
    np.testing.assert_array_equal(ids[7:16], np.arange(63, 72))
    start = jnp.eye(2, dtype=complex)[np.arange(133) // 19 % 2]
    values = graph_magnetization(start, layers, *gates(1.0, 0.625), 2, 8)
    np.testing.assert_allclose(
        values, (-1.0) ** (np.arange(9)[:, None] + np.arange(133) // 19), atol=1e-12
    )


def rms(delta):
    return np.sqrt(np.mean(delta**2))


def residuals(v, r):
    grid = v["grid"]
    np.testing.assert_allclose(grid[:, :, 0], -1, atol=1e-12)
    np.testing.assert_allclose(
        grid[:, :, 1], np.tile(-np.cos(np.pi * v["x"][:3, None]), (1, 9)), atol=1e-11
    )
    for name in (
        "grid",
        "thermal",
        "small",
        "chain",
        "large",
        "half",
        "previous",
        "prev_thermal",
    ):
        assert np.max(np.abs(v[name])) <= 1 + 1e-12
    np.testing.assert_allclose(
        v["spectrum"], abs(np.fft.fft(grid[:, :, :100])) / 100, atol=1e-12
    )
    paper_fft = abs(np.fft.fft(r["mitigated"][:3, :, :100])) / 100
    np.testing.assert_allclose(paper_fft, r["spectrum"][:, ::4], atol=3e-5)
    np.testing.assert_allclose(r["mitigated133"], r["mitigated"][2, 1, :51], atol=5e-5)
    assert np.all(np.isfinite(r["mitigated28"]))
    assert np.all(r["mitigated28_err"][1:] > 0) and np.all(
        r["mitigated133_err"][1:] > 0
    )
    np.testing.assert_allclose(v["frequency"], sidebands(v["spectrum"]), atol=1e-12)
    if v["chi"] == SCALES["test"]["chi"]:
        return
    for label, trace, ref, limit in [
        ("28", v["small"][1:], r["statevector28"], 5e-5),
        ("133", v["large"][1:], r["tn200"], 0.025),
    ]:
        delta = trace - ref
        print(f"Fig. 1 L={label} RMS, 10 and 50 steps", rms(delta[:10]), rms(delta))
        assert rms(delta[:10]) < 0.001 and rms(delta) < limit
    assert rms(v["large"][1:] - r["tn200"]) < rms(v["half"][1:] - r["tn200"])
    times = rms(grid[:, ::4] - r["mitigated"][:3])
    thermal = rms(v["thermal"] - r["mitigated"][3, :, :51])
    print("Fig. 2(a–i) and (j–l) RMS", times, thermal)
    assert times < 0.135 and thermal < 0.04
    assert rms(v["thermal"][:, 21:]) < 0.015
    drift = np.sqrt(np.mean((grid - v["previous"]) ** 2, axis=-1))
    print("Max RMS change across cluster sizes", drift.max())
    assert drift.max() < 0.05
    assert rms(v["thermal"] - v["prev_thermal"]) < 0.005
    assert rms(grid[2, 4, :51] - v["large"]) < 0.05
    for i, limit in enumerate((0.01, 0.055)):
        delta = rms(v["chain"][i] - r["mps1000"][i])
        print(f"Fig. S15 x={v['x'][2*i]} RMS", delta)
        assert delta < limit
        assert rms(v["chain"][i, 21:]) < 0.5 * rms(grid[2 * i, 4, 21:51])
    compare_spectra(v, r)


def compare_spectra(v, r):
    spectra = v["spectrum"]
    np.testing.assert_array_equal(
        np.argmax(spectra[:, :, :51], axis=-1), np.full((3, 9), 50)
    )
    delta = rms(spectra - r["spectrum"])
    offsets = v["frequency"][:, [2, 3, 4, 5, 8]]
    bins = np.abs(offsets - r["frequency"]) * 100
    previous = sidebands(np.abs(np.fft.fft(v["previous"][:, :, :100])) / 100)
    np.testing.assert_allclose(offsets, previous[:, [2, 3, 4, 5, 8]], atol=1e-12)
    print("Fig. 3(a–c) RMS", delta)
    print("Fig. 3(d) offsets", offsets, "exact bins", np.sum(bins < 0.5))
    assert delta < 0.013
    assert np.max(bins) < 1.01 and np.sum(bins < 0.5) >= 12


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    out = output_directory(parser, __file__, parser.parse_args().out)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    jax.config.update("jax_enable_x64", True)
    check_chain()
    geometry()
    ref = Path(__file__).resolve().parent / "reference" / "readings.npz"
    with np.load(out / "observables.npz") as values, np.load(ref) as readings:
        residuals(values, readings)


if __name__ == "__main__":
    main()
