"""Open Ising strips and Gaussian transfer of their boundary correlations."""

from functools import partial

import jax
import jax.numpy as jnp
import tensorcircuit as tc
from jax.scipy.special import entr


def stripe_edges(size: int) -> tuple[jax.Array, jax.Array]:
    """
    Return the edges of a distance-d Ising strip with d*(d-1) bulk spins.

    Two extra spins couple to every spin in their respective end columns.
    Each edge is a pair of site indices. The transverse direction is open.
    """
    nodes = size * (size - 1)
    bulk = jnp.arange(nodes).reshape(size - 1, size)
    left = jnp.full((1, size), nodes)
    right = jnp.full((1, size), nodes + 1)
    columns = jnp.concatenate((left, bulk, right))
    horizontal = jnp.stack((columns[:-1], columns[1:]), axis=-1)
    vertical = jnp.stack((bulk[:, :-1], bulk[:, 1:]), axis=-1)
    return horizontal, vertical


def _pairing(weights):
    indices = jnp.arange(weights.size)
    return weights[:, None] * weights * jnp.sign(indices - indices[:, None])


def _split_frame(frame):
    half = frame.shape[0] // 2
    return frame[:half], frame[half:]


def _vertical_frame(frame, coupling):
    u, v = _split_frame(frame)
    plus, minus = (u + v) / 2, (u - v) / 2
    diagonal = jnp.cosh(2 * coupling[:, None])
    off_diagonal = jnp.sinh(2 * coupling[:, None])
    updated_plus = diagonal * plus[2:] - off_diagonal * minus[1:-1]
    updated_minus = diagonal * minus[1:-1] - off_diagonal * plus[2:]
    plus = plus.at[2:].set(updated_plus)
    minus = minus.at[1:-1].set(updated_minus)
    return jnp.concatenate((plus + minus, plus - minus))


def _orthogonalize(frame):
    simulator = tc.FGSSimulator(frame.shape[1], alpha=frame)
    simulator.orthogonal()
    return simulator.get_alpha()


@partial(jax.jit, static_argnames=("window", "allow_zero"))
def ising_boundary_correlation(
    horizontal: jax.Array,
    vertical: jax.Array,
    *,
    window: int = 4,
    allow_zero: bool = False,
) -> jax.Array:
    """
    Contract the signed boundary correlation of an open Ising strip.

    Include the end stars in horizontal, with shape (length + 1, width).
    The vertical bond array has shape (length, width - 1).
    Use the JAX backend of TensorCircuit-NG for the Gaussian frame.
    Set allow_zero for interior transfers that project an empty mode.
    """
    left = jnp.concatenate((jnp.ones(1, horizontal.dtype), jnp.tanh(horizontal[0])))
    identity = jnp.eye(left.size, dtype=horizontal.dtype)
    frame = jnp.concatenate((identity, _pairing(left)))

    def scan_row(current, row):
        index, couplings, horizontal_row = row
        current = _vertical_frame(current, couplings)
        factor = jnp.concatenate(
            (jnp.ones(1, horizontal.dtype), jnp.tanh(horizontal_row))
        )

        def invertible(state):
            u, v = _split_frame(state)
            return jnp.concatenate((u / factor[:, None], v * factor[:, None]))

        if allow_zero:

            def projected(state):
                u, v = _split_frame(state)
                pairing = jnp.linalg.solve(u.T, v.T).T
                pairing = pairing * factor[:, None] * factor
                return jnp.concatenate((identity, (pairing - pairing.T) / 2))

            current = jax.lax.cond(jnp.any(factor == 0), projected, invertible, current)
        else:
            current = invertible(current)
        current = jax.lax.cond(
            (index + 1) % window == 0, _orthogonalize, lambda x: x, current
        )
        return current, None

    frame, _ = jax.lax.scan(
        scan_row,
        frame,
        (jnp.arange(len(vertical) - 1), vertical[:-1], horizontal[1:-1]),
    )
    u, v = _split_frame(_vertical_frame(frame, vertical[-1]))
    er = jnp.tanh(horizontal[-1])
    extended = jnp.concatenate((jnp.zeros(1, horizontal.dtype), er))
    # Obtain the parity amplitude ratio without dividing by the left vacuum overlap.
    inverse_overlap = jnp.linalg.solve(u + _pairing(extended).T @ v, identity[0])
    return -extended @ (v @ inverse_overlap)


def _components(edges, occupied, nodes):
    left, right = edges.T

    def jump(labels):
        return jax.lax.while_loop(
            lambda roots: jnp.any(roots != roots[roots]),
            lambda roots: roots[roots],
            labels,
        )

    def join(labels):
        a, b = labels[left], labels[right]
        high, low = jnp.maximum(a, b), jnp.minimum(a, b)
        return jump(labels.at[high].min(jnp.where(occupied, low, high)))

    sites = jnp.arange(nodes)

    def advance(pair):
        _, current = pair
        return current, join(current)

    _, labels = jax.lax.while_loop(
        lambda pair: jnp.any(pair[0] != pair[1]), advance, (sites - 1, sites)
    )
    return labels


@jax.jit
def swendsen_wang_step(
    key: jax.Array, spins: jax.Array, edges: jax.Array, bond_rate: jax.Array
) -> jax.Array:
    """
    Resample the signs of all Fortuin-Kasteleyn clusters of a ferromagnet.

    The edge activation probability is 1-exp(-2 beta J). A scalar rate gives
    homogeneous bonds. Edges of opposite spins are always inactive.
    """
    bond_key, spin_key = jax.random.split(key)
    left, right = edges.T
    occupied = (spins[left] == spins[right]) & jax.random.bernoulli(
        bond_key, bond_rate, (edges.shape[0],)
    )
    labels = _components(edges, occupied, spins.size)
    signs = 2 * jax.random.bernoulli(spin_key, 0.5, spins.shape).astype(spins.dtype) - 1
    return signs[labels]


@partial(jax.jit, static_argnames=("nodes", "chains", "draws", "burn", "thin"))
def sample_ising_spins(
    key: jax.Array,
    beta: jax.Array,
    edges: jax.Array,
    *,
    nodes: int,
    chains: int,
    draws: int,
    burn: int,
    thin: int,
) -> jax.Array:
    """
    Sample a homogeneous ferromagnetic Ising model by cluster updates.

    Thermalize independent chains for burn sweeps and record a draw every
    thin sweeps. The shape is (draws, chains, nodes), with spins -1 or +1.
    """
    initial, key = jax.random.split(key)
    spins = 2 * jax.random.bernoulli(initial, 0.5, (chains, nodes)).astype(jnp.int8) - 1
    rate = -jnp.expm1(-2 * beta)
    update = jax.vmap(swendsen_wang_step, in_axes=(0, 0, None, None))

    def update_once(_, carry):
        key, spins = carry
        key, seeds = jax.random.split(key)
        return key, update(jax.random.split(seeds, chains), spins, edges, rate)

    def collect(carry, _):
        carry = jax.lax.fori_loop(0, thin, update_once, carry)
        return carry, carry[1]

    ready = jax.lax.fori_loop(0, burn, update_once, (key, spins))
    _, samples = jax.lax.scan(collect, ready, None, length=draws)
    return samples


@partial(jax.jit, static_argnames=("allow_zero", "window"))
def ising_measurement_observables(
    key: jax.Array,
    spins: jax.Array,
    h_edges: jax.Array,
    v_edges: jax.Array,
    beta: jax.Array,
    gamma: jax.Array,
    *,
    allow_zero: bool = False,
    window: int = 4,
) -> jax.Array:
    """
    Measure the bonds of each spin configuration and contract the posterior.

    Each bond parity is flipped with probability (1-gamma)/2. With strip
    edges from stripe_edges, return rows of entropy, signed boundary
    correlation, squared correlation and absolute correlation.
    """
    kh, kv = jax.random.split(key)
    h = spins[:, h_edges[..., 0]] * spins[:, h_edges[..., 1]]
    v = spins[:, v_edges[..., 0]] * spins[:, v_edges[..., 1]]
    h_flip = jax.random.bernoulli(kh, (1 - gamma) / 2, h.shape)
    v_flip = jax.random.bernoulli(kv, (1 - gamma) / 2, v.shape)
    h = beta + jnp.arctanh(gamma) * jnp.where(h_flip, -h, h)
    v = beta + jnp.arctanh(gamma) * jnp.where(v_flip, -v, v)
    correlation = jax.vmap(
        partial(ising_boundary_correlation, allow_zero=allow_zero, window=window)
    )(h, v)
    p = jnp.clip((1 + correlation) / 2, 0, 1)
    return jnp.stack(
        (
            (entr(p) + entr(1 - p)) / jnp.log(2.0),
            correlation,
            correlation**2,
            jnp.abs(correlation),
        ),
        axis=-1,
    )
