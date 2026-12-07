"""Pooling layers for the toric-code phase-recognition circuit."""

from functools import partial

import jax
import jax.numpy as jnp

from .toric_code import toric_syndromes

NEIGHBORS = tuple((x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if (x, y) != (0, 0))
RING_PAIRS = tuple(
    pair
    for side in (-1, 1)
    for start in (-1, 0)
    for pair in (
        ((side, start), (side, start + 1)),
        ((start, side), (start + 1, side)),
    )
)


def _sample_grid(values, stride, dx, dy):
    length, width = values.shape[-2:]
    x = (jnp.arange(0, length, stride, dtype=jnp.int32) + dx) % length
    y = (jnp.arange(0, width, stride, dtype=jnp.int32) + dy) % width
    return values[..., x[:, None], y[None, :]]


def pool_toric_syndrome(syndrome: jax.Array) -> jax.Array:
    """
    Apply one uncorrelated pooling layer to either stabilizer sublattice.

    The two spatial axes are periodic. A retained target at each third row
    and column is flipped by the eight CNOT controls in Fig. 10(a) of
    arXiv:2407.04114v2. The Toffoli pairs between two CNOT controls
    appear twice and cancel. The remaining pairs cross the 3 by 3 cell.
    """
    target = _sample_grid(syndrome, 3, 0, 0)
    for dx, dy in NEIGHBORS:
        control = _sample_grid(syndrome, 3, dx, dy)
        other = jnp.zeros_like(control)
        for ex, ey in NEIGHBORS:
            if max(abs(dx + ex), abs(dy + ey)) == 2:
                other ^= _sample_grid(syndrome, 3, dx + ex, dy + ey)
        target ^= control & ~other
    return target


def pool_correlated_toric_syndromes(syndromes: jax.Array) -> jax.Array:
    """
    Apply the first, correlated pooling layer to plaquette and vertex bits.

    The two spatial axes are periodic. The offset between the sublattices
    arranges a single Y error into a diamond. Each target takes the parity of
    its 2 by 2 cell and the eight nearest pairs around the opposite color.
    """
    plaquettes = jnp.roll(syndromes[..., 0], 1, axis=-2)
    vertices = syndromes[..., 1]
    targets = []
    for own, other, dx, dy in (
        (plaquettes, vertices, 1, -1),
        (vertices, plaquettes, -1, 1),
    ):
        target = _sample_grid(own, 2, 0, 0)
        for x, y in ((dx, 0), (0, dy), (dx, dy)):
            target ^= _sample_grid(own, 2, x, y)
        for left, right in RING_PAIRS:
            target ^= _sample_grid(other, 2, *left) & _sample_grid(other, 2, *right)
        targets.append(target)
    return jnp.stack(targets, axis=-1)


def toric_qcnn_readouts(
    syndromes: jax.Array,
    depth: int,
    *,
    correlated: bool = False,
    open_cylinder: bool = False,
) -> jax.Array:
    """
    Return the mean sign per snapshot and layer, including layer zero.

    The final axes of the input are the cylinder length, circumference, and
    stabilizer type. For a cylinder, retain only targets whose light cones
    do not cross the open ends. A torus uses all outputs.
    """
    length = syndromes.shape[-3]
    values = jnp.moveaxis(syndromes, -1, -3)
    left, right, stride = 0, 0, 1
    readouts = []
    for layer in range(depth + 1):
        if layer == 1 and correlated:
            values = jnp.moveaxis(pool_correlated_toric_syndromes(syndromes), -1, -3)
            left, right, stride = 2, 1, 2
        elif layer:
            values = pool_toric_syndrome(values)
            left += 2 * stride
            right += 2 * stride
            stride *= 3
        if open_cylinder:
            first = (left + stride - 1) // stride
            stop = (length - 1 - right) // stride + 1
            bulk = values[..., first:stop, :]
        else:
            bulk = values
        readouts.append(1 - 2 * jnp.mean(bulk, axis=(-3, -2, -1)))
    return jnp.stack(readouts, axis=-1)


def _sample_edge_errors(key, rate, length):
    count = 2 * length**2

    def add_errors(carry):
        rng, previous, errors = carry
        rng, sample = jax.random.split(rng)
        # A uniform draw in (0, 1] keeps the integer gaps finite.
        uniform = 1 - jax.random.uniform(sample, (min(count, 65_536),), rate.dtype)
        gaps = (jnp.floor(jnp.log(uniform) / jnp.log1p(-rate)) + 1).astype(jnp.int32)
        indices = previous + jnp.cumsum(gaps, dtype=jnp.int32)
        errors = errors.at[indices].set(
            True, mode="drop", indices_are_sorted=True, unique_indices=True
        )
        return rng, indices[-1], errors

    start = jnp.where(rate > 0, jnp.int32(-1), jnp.int32(count - 1))
    blank = key, start, jnp.zeros(count, dtype=bool)
    _, _, errors = jax.lax.while_loop(
        lambda carry: carry[1] < count - 1, add_errors, blank
    )
    return errors.reshape(length, length, 2)


@partial(jax.jit, static_argnames=("length", "depth", "shots", "correlated"))
def toric_noise_snapshots(
    key: jax.Array,
    rate: jax.Array,
    length: int,
    depth: int,
    shots: int,
    *,
    correlated: bool,
) -> jax.Array:
    """
    Simulate independent edge errors on a torus and return per-shot readouts.

    Use Pauli-Z noise for uncorrelated pooling and Pauli-Y noise for a
    correlated first layer. Geometric spacings sample the same independent
    Bernoulli errors with fewer random draws for sparse, positive error rates.
    """

    def shot(seed):
        syndromes = toric_syndromes(_sample_edge_errors(seed, rate, length))
        if not correlated:
            syndromes = syndromes[..., :1]
        return toric_qcnn_readouts(syndromes, depth, correlated=correlated)

    return jax.lax.map(shot, jax.random.split(key, shots))
