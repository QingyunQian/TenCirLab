"""
Reproduction of "Unveiling clean two-dimensional discrete time crystals on a
digital quantum computer"
Link: https://arxiv.org/abs/2403.16718

Description:
This script reproduces Figures 1(b,d), 2, 3(a–d) and S15 with TenCirLab.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from figures import plot
from tencirlab.brickwork_mps import product_mps, brickwork_observations, mps_overlap
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.pauli_propagation import ising_z_evolution
from tencirlab.simple_update import graph_magnetization

SCALES = {
    "test": {"chi": 4, "bond": 4, "cluster": 3, "patch_size": 20},
    "default": {"chi": 32, "bond": 64, "cluster": 6, "patch_size": 28},
}


def torino():
    # Seven horizontal rows of 15 sites, numbered in blocks of 19 with four bridges.
    layers = [[], [], []]
    for row in range(7):
        start, parity = 19 * row, row % 2
        for x in range(14):
            layers[(x - parity) % 3].append((start + x, start + x + 1))
        for k in range(4):
            x = 4 * k + 2 * parity
            bridge = start + 15 + k
            layers[(x + 1 - parity) % 3].append((start + x, bridge))
            if row < 6:
                layers[(x + parity) % 3].append((bridge, start + 19 + x))
    return layers


def patch():
    """Induced subgraph inside the yellow contour of Figure 4(a)."""
    ids = np.r_[46:51, 55:57, 63:72, 73:76, 82:91]
    index = {q: i for i, q in enumerate(ids)}
    layers = [
        [(index[i], index[j]) for i, j in group if i in index and j in index]
        for group in torino()
    ]
    return ids, layers


def gates(x, z):
    # Rz commutes with the entire Ising layer.
    single = (
        tc.gates.rz_gate(theta=z * np.pi).tensor
        @ tc.gates.rx_gate(theta=x * np.pi).tensor
    )
    return single, tc.gates.rzz_gate(theta=-np.pi / 2).tensor


def tn_check(chi):
    """Independent simple-update trace for Figure 1(d)."""
    start = jnp.eye(2, dtype=complex)[jnp.arange(133) // 19 % 2]
    local = graph_magnetization(start, torino(), *gates(0.8, 0.5), chi, 50)
    return np.asarray(local[:, 57:72].mean(axis=1))


def exact_patch(ids, edges, steps):
    """Evolve the 28-qubit patch without truncation in single precision."""
    # At z=pi/2 and J=-pi/2 each bit string picks up i^(ones - domain walls).
    n = len(ids)
    bits = (ids // 19) % 2
    initial = int(np.sum(bits * (1 << np.arange(n))))
    index = jnp.arange(1 << n, dtype=jnp.uint32)
    code = jax.lax.population_count(index)
    for i, j in edges:
        code -= ((index >> i) ^ (index >> j)) & 1
    phase = (code % 4).astype(jnp.uint8)
    # A diagonal basis change S=diag(1,i) makes each kick real.
    s = jnp.diag(jnp.array([1, 1j]))
    rx = s.conj().T @ tc.gates.rx_gate(theta=0.8 * np.pi).tensor @ s
    two = jnp.kron(rx.real, rx.real)
    rot = jnp.kron(two, two).astype(jnp.float32)
    weights = (
        1
        - 2
        * jax.lax.population_count(jnp.arange(512, dtype=jnp.uint32)).astype(
            jnp.float32
        )
        / 9
    )

    def step(state, _):
        for bit in range(0, n, 4):
            if bit == 0:
                state = state.reshape((-1, 16)) @ rot.T
            else:
                state = rot @ state.reshape((-1, 16, 1 << bit))
        state = state.reshape((2, -1))
        # Z readout before diagonal evolution.
        prob = (state**2).reshape((2, -1, 512, 128)).sum((0, 1, 3))
        z = (prob @ weights) / prob.sum()
        re, im = state[0], state[1]
        odd = (phase & 1) != 0
        sign = jnp.where(phase < 2, jnp.float32(1.0), jnp.float32(-1.0))
        state = jnp.stack(
            [sign * jnp.where(odd, -im, re), sign * jnp.where(odd, re, im)]
        )
        return state, z

    start = jnp.zeros((2, 1 << n), dtype=jnp.float32).at[0, initial].set(1)
    _, zs = jax.lax.scan(step, start, None, steps)
    return zs


def patch_trace(size):
    ids, layers = patch()
    edges = [e for layer in layers for e in layer if max(e) < size]
    evolve = jax.jit(lambda: exact_patch(ids[:size], edges, 50))
    return np.r_[-1.0, np.asarray(evolve())]


def chain(x, bond):
    """Snake through seven rows, each followed by its outgoing bridge (Fig. S13)."""
    single, pair = gates(x, 0.5)
    zz = pair.reshape(4, 4)
    layers = jnp.repeat(
        jnp.stack([zz @ jnp.kron(single, single), zz])[:, None], 56, axis=1
    )
    start = jnp.eye(2, dtype=complex)[jnp.arange(112) // 16 % 2]

    def observe(tensors):
        # The tangent of the ket overlap inserts one Z at a time in the central row.
        z = jnp.array([1, -1])[:, None]
        tangent = tuple(
            z * a if 48 <= i < 63 else jnp.zeros_like(a) for i, a in enumerate(tensors)
        )
        norm, total = jax.jvp(
            lambda ket: mps_overlap(tensors, ket), (tensors,), (tangent,)
        )
        return (total / norm).real / 15

    values, _ = brickwork_observations(product_mps(start, bond), layers, 50, observe)
    return np.asarray(values)


def sidebands(spectrum):
    """Frequency offset of the strongest local peak at drive ratios 0.35–0.49."""
    p = spectrum[..., 35:50]
    peak = (p > spectrum[..., 34:49]) & (p > spectrum[..., 36:51])
    offset = (15 - np.where(peak, p, 0).argmax(axis=-1)) / 100
    return np.where(peak.any(axis=-1), offset, np.nan)


def field_scan(x, z, cluster):
    """Apply a common Heisenberg projection to the full angle grid."""
    bits = jnp.arange(133) // 19 % 2
    weights = jnp.zeros(133).at[57:72].set(1 / 15)
    evolve = ising_z_evolution(133, sum(torino(), []), cluster)
    cases = [(a, b) for a in x[:3] for b in z] + [(x[-1], b) for b in z[::4]]

    def run(pair):
        return np.asarray(evolve(gates(*pair)[0], bits, weights, 100))

    with ThreadPoolExecutor(max_workers=4) as pool:
        traces = np.stack(list(pool.map(run, cases)))
    return traces[:27].reshape((3, 9, 101)), traces[27:, :51]


def simulate(chi, bond, cluster, patch_size):
    x = np.array([0.9, 0.85, 0.8, 0.7])
    z = np.arange(9) / 8
    start = perf_counter()
    grid, thermal = field_scan(x, z, cluster)
    previous, prev_thermal = field_scan(x, z, cluster - 1)
    spectrum = np.abs(np.fft.fft(grid[:, :, :100], axis=-1)) / 100
    print(f"Field scans {perf_counter()-start:.1f} s", flush=True)
    large = tn_check(chi)
    half = tn_check(chi // 2)
    print(f"Graph checks done at {perf_counter()-start:.1f} s", flush=True)
    chain_values = np.stack([chain(a, bond) for a in (0.9, 0.8)])
    print(f"Chain done at {perf_counter()-start:.1f} s", flush=True)
    return {
        "x": x,
        "z": z,
        "chi": chi,
        "cluster": cluster,
        "patch_size": patch_size,
        "bond": bond,
        "chain": chain_values,
        "grid": grid,
        "thermal": thermal,
        "small": patch_trace(patch_size),
        "large": large,
        "half": half,
        "previous": previous,
        "prev_thermal": prev_thermal,
        "spectrum": spectrum,
        "frequency": sidebands(spectrum),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    jax.config.update("jax_enable_x64", True)
    values = simulate(**SCALES[args.scale])
    np.savez_compressed(out / "observables.npz", **values)
    plot(values, out)


if __name__ == "__main__":
    main()
