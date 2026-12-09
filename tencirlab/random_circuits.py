"""Haar gates and open-chain brickwork evolution."""

from functools import partial

import jax
import jax.numpy as jnp


def haar_gates(
    key: jax.Array, shape: tuple[int, ...], dtype: jnp.dtype, dim: int = 4
) -> jax.Array:
    """Draw independent Haar-random unitary gates of dimension dim x dim."""
    return jax.random.orthogonal(key, dim, shape=shape, dtype=dtype)


def charge_haar_gates(
    key: jax.Array, shape: tuple[int, ...], dtype: jnp.dtype, *, colors: int = 1
) -> jax.Array:
    """
    Draw Haar blocks preserving two spins' total charge, with spectator colors.

    Each local index is spin * colors + color. The three blocks have sizes
    colors**2, 2 * colors**2 and colors**2. See Turkeshi et al., Eq. (9),
    arXiv:2405.14514, for the corresponding two-copy Haar average.
    """
    if colors > 1:
        size = colors**2
        edge, center = jax.random.split(key)
        ends = haar_gates(edge, (*shape, 2), dtype, dim=size)
        middle = haar_gates(center, shape, dtype, dim=2 * size)
        blocks = jnp.zeros((*shape, 4 * size, 4 * size), dtype=dtype)
        blocks = blocks.at[..., :size, :size].set(ends[..., 0, :, :])
        blocks = blocks.at[..., size:-size, size:-size].set(middle)
        blocks = blocks.at[..., -size:, -size:].set(ends[..., 1, :, :])
        # (spin, spin, color, color) -> (spin, color, spin, color)
        order = (
            jnp.arange(4 * size).reshape(2, 2, colors, colors).swapaxes(1, 2).ravel()
        )
        return blocks[..., order[:, None], order]
    block_key, phase_key = jax.random.split(key)
    block = haar_gates(block_key, shape, dtype, dim=2)
    real = jnp.empty((), dtype=dtype).real.dtype
    phases = jnp.exp(
        2j * jnp.pi * jax.random.uniform(phase_key, (*shape, 2), dtype=real)
    )
    gates = jnp.zeros((*shape, 4, 4), dtype=dtype).at[..., 1:3, 1:3].set(block)
    return gates.at[..., 0, 0].set(phases[..., 0]).at[..., 3, 3].set(phases[..., 1])


@partial(jax.jit, static_argnames=("parity", "batched"))
def brickwork_layer(
    state: jax.Array, gates: jax.Array, parity: int, *, batched: bool = False
) -> jax.Array:
    """
    Apply disjoint two-qubit gates to bonds starting at parity, parity+2, ... .

    By default the chain occupies the flattened state. With batched=True the
    last axis holds the chain and all leading dimensions are preserved.
    Site 0 is the most significant bit. Neighbouring gates are fused in pairs
    into 16-by-16 blocks, which is several times faster on GPU than one
    contraction per gate.
    """
    shape = state.shape if batched else (state.size,)
    n_sites = shape[-1].bit_length() - 1
    sites = range(parity, n_sites - 1, 2)
    for k in range(0, len(sites), 2):
        block = gates[k] if k + 1 == len(sites) else jnp.kron(gates[k], gates[k + 1])
        state = jnp.einsum(
            "ij,ajb->aib",
            block,
            state.reshape(-1, len(block), shape[-1] // (2 ** sites[k] * len(block))),
        )
    return state.reshape(shape)
