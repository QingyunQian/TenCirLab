"""
Reproduction of "Classically Estimating Observables of Noiseless Quantum Circuits"
Link: https://arxiv.org/abs/2409.01706

Description:
This script reproduces Figure 2(a-c) using TenCirLab components.
"""

import argparse
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from figures import plot

from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.pauli_propagation import low_weight_evolution, two_site_transfers

SCALES = {
    "test": {"side": 3, "batch": 2048, "groups": 8},
    "default": {"side": 8, "batch": 16384, "groups": 256},
}
REPETITIONS = 6
CUTOFFS = (1, 2, 3, 4)


def staircase(side):
    """Heisenberg order from the top-left corner, right then down per site."""
    bonds = []
    for diagonal in range(2 * side - 1):
        for row in range(max(0, diagonal - side + 1), min(side, diagonal + 1)):
            col = diagonal - row
            site = row * side + col
            if col + 1 < side:
                bonds.append((site, site + 1))
            if row + 1 < side:
                bonds.append((site, site + side))
    return jnp.array(bonds, dtype=jnp.int32)


def kak_rotations(angles):
    """Elementary gates in propagation order, reversing the authors' KAK circuit."""
    identity = jnp.eye(2, dtype=jnp.complex64)

    def local(a):
        return jnp.stack(
            [
                tc.gates.rz_gate(theta=a[0]).tensor,
                tc.gates.rx_gate(theta=a[1]).tensor,
                tc.gates.rz_gate(theta=a[2]).tensor,
            ]
        )

    def pair(a):
        left = jnp.kron(local(a[3:6]), identity)
        right = jnp.kron(identity, local(a[:3]))
        return jnp.concatenate([right, left])

    coupling = jnp.stack(
        [
            gate(theta=t).tensor.reshape(4, 4)
            for gate, t in zip(
                (tc.gates.rzz_gate, tc.gates.ryy_gate, tc.gates.rxx_gate), angles[6:9]
            )
        ]
    )
    return jnp.concatenate([pair(angles[:6]), coupling, pair(angles[9:])])


def compose(matrices):
    """Apply transfer matrices in list order."""

    def step(previous, matrix):
        return matrix @ previous, None

    return jax.lax.scan(step, jnp.eye(matrices.shape[-1]), matrices)[0]


def quarter_turns():
    """Compute the signed action of each generator once with TCNG."""
    transfer = two_site_transfers()
    return jnp.rint(transfer(kak_rotations(jnp.full(15, jnp.pi / 2))))


@jax.jit
def gate_blocks(quarter, angles):
    # A commuting Pauli is fixed. An anticommuting one rotates in the
    # plane spanned by itself and the image returned by tc.pauliprop.
    identity = jnp.eye(quarter.shape[-1])
    fixed = identity * quarter
    a = angles[:, :, None, None]
    local = fixed + jnp.cos(a) * (identity - fixed) + jnp.sin(a) * (quarter - fixed)
    # Project after every rotation, including *inside* the Cartan block.
    return jax.vmap(compose)(local[:, :, 1:, 1:]), jax.vmap(compose)(
        local[:, :, 1:7, 1:7]
    )


def path_tables(quarter):
    """Fuse independent full-period rotations into exact dyadic path laws."""
    # Averaging squared PTMs is equivalent to 0 or pi/2 with equal probability.
    transitions = (jnp.eye(16) + quarter**2) / 2
    local = compose(transitions[:6])
    cartan = compose(transitions[6:9])
    light = compose(transitions[6:9, :7, :7])
    # Delay each trailing ZXZ until the same wire is next touched. Only the
    # initial Z sees one ZXZ instead of two. At readout integrate the last one.
    incoming = jnp.stack([local, local @ local])
    full = cartan @ incoming
    kept = jnp.zeros_like(full).at[:, :7, :7].set(light @ incoming[:, :7, :7])
    # Encode the outgoing pair as 4*a+b. Bit 4 records a weight-two visit,
    # including excursions that returned to weight one inside the block.
    order = np.array([0, 4, 8, 12, 1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15])
    masses = np.asarray(jnp.concatenate([kept, full - kept], axis=1))
    # At most 21 binary decisions (two local layers and three couplings).
    counts = np.rint(masses[:, :, order.argsort()] * 2**21).astype(int)
    counts //= np.gcd.reduce(counts.ravel())
    codes = np.concatenate([order, order + 16])
    table = np.stack(
        [np.repeat(codes, row) for row in counts.transpose(0, 2, 1).reshape(-1, 32)]
    )
    return jnp.asarray(table.reshape(2, 16, -1), dtype=jnp.int32), local[
        [0, 3], :4
    ].sum(axis=0)


@partial(jax.jit, static_argnames=("sites", "batch", "sample_errors"))
def paths(key, bonds, tables, z_overlap, sites, batch, sample_errors):
    """One independent batch. Tilt toward low final weights for the rare MSEs."""
    labels = jnp.zeros((sites, batch), jnp.int32).at[0].set(3)
    initial_weight = jnp.ones(batch, jnp.int32)
    cuts = jnp.arange(5)[:, None]

    def gate(carry, data):
        state, weight, peak = carry
        (i, j), rng, repeat = data
        a, b = state[i], state[j]
        choices = jax.random.bits(rng, (batch,)) & (tables.shape[2] - 1)
        code = tables[repeat, 4 * a + b, choices]
        rest = weight - (a != 0) - (b != 0)
        peak = jnp.maximum(peak, rest + ((a | b) != 0) + (code >= 16))
        x, y = (code // 4) % 4, code % 4
        state = state.at[i].set(x).at[j].set(y)
        return (state, rest + (x != 0) + (y != 0), peak), None

    def layer(carry, data):
        state, previous, peak, mass = carry
        index, rng = data
        draw, select = jax.random.split(rng)
        repeat = ((index > 0) | (jnp.arange(len(bonds)) > 0)).astype(jnp.int32)
        (state, weight, peak), _ = jax.lax.scan(
            gate,
            (state, previous, peak),
            (bonds, jax.random.split(draw, len(bonds)), repeat),
        )
        if sample_errors:
            # The input particles carry h(w)=2^-w. Undo it for the observable,
            # then resample by h(new)/h(old) to keep the next layer unbiased.
            overlap = jnp.prod(z_overlap[state], axis=0)
            estimate = mass * jnp.mean(
                (peak > cuts) * jnp.exp2(previous) * overlap, axis=1
            )
            ratio = jnp.exp2(previous - weight)
            mass = mass * ratio.mean()
            cdf = jnp.cumsum(ratio)
            uniforms = (
                jnp.arange(batch) + jax.random.uniform(select, (batch,))
            ) / batch
            indices = jnp.searchsorted(cdf, uniforms * cdf[-1])
            state, weight, peak = state[:, indices], weight[indices], peak[indices]
        else:
            estimate = jnp.bincount(weight, length=sites + 1)[1:] / batch
        return (state, weight, peak, mass), estimate

    depth = REPETITIONS if sample_errors else 4
    return jax.lax.scan(
        layer,
        (labels, initial_weight, initial_weight, 0.5),
        (jnp.arange(depth), jax.random.split(key, depth)),
    )[1]


def ensemble(key, bonds, quarter, sites, batch, groups):
    tables, z_overlap = path_tables(quarter)
    outputs = {}
    for errors, name in [(True, "errors"), (False, "histogram")]:
        sample = partial(
            paths,
            bonds=bonds,
            tables=tables,
            z_overlap=z_overlap,
            sites=sites,
            batch=batch,
            sample_errors=errors,
        )
        key, draw = jax.random.split(key)
        start = perf_counter()
        data = jax.lax.map(sample, jax.random.split(draw, groups)).block_until_ready()
        print(name, perf_counter() - start, "s including compilation", flush=True)
        outputs[name] = np.asarray(data)
    return outputs


def benchmark(key, bonds, quarter, sites):
    angles = jax.random.uniform(key, (REPETITIONS, len(bonds), 15), maxval=2 * jnp.pi)
    times, values = [], []
    for cutoff in CUTOFFS:
        size, sweep = low_weight_evolution(sites, cutoff)
        # No weight-two input can occur at k=1.
        rotations = quarter[:, :7, :7] if cutoff == 1 else quarter
        initial = jnp.zeros(size, jnp.float32).at[2].set(1.0)
        _, warm = sweep(initial.copy(), bonds, *gate_blocks(rotations, angles[0]))
        warm.block_until_ready()
        # Repeat short timings so scheduler jitter does not set the curve.
        trials = []
        for _ in range(9 if cutoff <= 2 else 1):
            state = initial.copy().block_until_ready()
            costs, trace = [], []
            for layer in angles:
                start = perf_counter()
                state, z = sweep(state, bonds, *gate_blocks(rotations, layer))
                z.block_until_ready()
                costs.append(perf_counter() - start)
                trace.append(float(z))
            trials.append(np.cumsum(costs))
        times.append(np.median(trials, axis=0))
        values.append(trace)
        print("k =", cutoff, times[-1], trace, flush=True)
    return np.array(times), np.array(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    tc.set_backend("jax")
    config = SCALES[args.scale]
    side = config["side"]
    bonds = staircase(side)
    quarter = quarter_turns()
    sample_key, timing_key = jax.random.split(jax.random.key(170602))
    samples = ensemble(
        sample_key, bonds, quarter, side**2, config["batch"], config["groups"]
    )
    seconds, z = benchmark(timing_key, bonds, quarter, side**2)
    errors = samples["errors"]
    histogram = samples["histogram"].mean(axis=0)
    result = {
        "variance": errors[:, :, 0].mean(axis=0),
        "mse": errors[:, :, 1:].mean(axis=0).T,
        "stderr": errors.std(axis=0, ddof=1).T / np.sqrt(len(errors)),
        "histogram": histogram,
        "contribution": histogram[:, :5] / 3.0 ** np.arange(1, 6),
        "seconds": seconds,
        "expectation": z,
    }
    np.savez_compressed(out / "observables.npz", **result)
    plot(out, result)


if __name__ == "__main__":
    main()
