"""Interleaved thermal purifications, symmetric imaginary-time steps and Born draws."""

from collections.abc import Callable, Sequence
from functools import partial

import jax
import jax.numpy as jnp
import tensorcircuit as tc


def infinite_temperature(sites: int, dim: int, bond_dim: int) -> tuple[jax.Array, ...]:
    """Normalized product of physical–ancilla Bell pairs, centered on site zero."""
    length = 2 * sites
    bonds = [min(bond_dim, dim ** min(i, length - i)) for i in range(length + 1)]
    eye = jnp.eye(dim, dtype=tc.dtypestr)
    tensors = []
    for i in range(length):
        pair = eye[None, :, :] / jnp.sqrt(dim) if i % 2 == 0 else eye[:, :, None]
        tensors.append(
            jnp.pad(
                pair,
                (
                    (0, bonds[i] - pair.shape[0]),
                    (0, 0),
                    (0, bonds[i + 1] - pair.shape[2]),
                ),
            )
        )
    mps = tc.MPSCircuit(length, dim=dim, tensors=tensors)
    mps.position(0)
    mps.normalize()
    return tuple(mps.get_tensors())


def thermal_step(
    bonds: Sequence[tuple[int, int]], terms: jax.Array, parity: jax.Array, bond_dim: int
) -> Callable:
    """
    Build a Strang step exp(-dt H) on the physical sites of an interleaved MPS.
    Each matrix in terms uses left/right physical-site order for its bond.
    Parity lists the local fermion parity, with zero for an even basis state.
    The total purification time for inverse temperature beta is beta/2.
    The bond cap also applies to routing swaps. Truncation on a forward route
    can discard Schmidt weight that the inverse route cannot restore.
    """
    dim = len(parity)
    vals, vecs = jnp.linalg.eigh(terms)
    swap = jnp.eye(dim**2).reshape((dim,) * 4).swapaxes(0, 1)
    ordinary = tc.gates.any_gate(swap, dim=dim)
    graded = tc.gates.any_gate(swap * (1 - 2 * jnp.outer(parity, parity)), dim=dim)
    routes = [tuple(range(2 * right - 1, 2 * left, -1)) for left, right in bonds]

    @jax.jit
    def step(tensors, dt):
        gates = (vecs * jnp.exp(-dt * vals[:, None, :] / 2)) @ vecs.conj().swapaxes(
            1, 2
        )
        mps = tc.MPSCircuit(
            len(tensors),
            dim=dim,
            tensors=tensors,
            center_position=0,
            split={"max_singular_values": bond_dim},
        )
        for i in (*range(len(bonds)), *reversed(range(len(bonds)))):
            left = 2 * bonds[i][0]
            for site in routes[i]:
                mps.apply_adjacent_double_gate(
                    graded if site % 2 == 0 else ordinary, site, site + 1
                )
            mps.apply_adjacent_double_gate(
                tc.gates.any_gate(gates[i], dim=dim), left, left + 1
            )
            for site in reversed(routes[i]):
                mps.apply_adjacent_double_gate(
                    graded if site % 2 == 0 else ordinary, site, site + 1
                )
        mps.position(0)
        mps.normalize()
        return tuple(mps.get_tensors())

    return step


@partial(jax.jit, static_argnames="count")
def born_samples(
    tensors: tuple[jax.Array, ...], key: jax.Array, count: int
) -> jax.Array:
    """Independent full-chain draws from a right-canonical open MPS, center at zero."""
    u = jax.random.uniform(key, (len(tensors), count), dtype=tensors[0].real.dtype)
    row = jnp.arange(count)
    boundary = jnp.ones((count, 1), dtype=tensors[0].dtype)
    observations = []
    for site, tensor in enumerate(tensors):
        left, dim, right = tensor.shape
        children = (boundary @ tensor.reshape(left, -1)).reshape(count, dim, right)
        mass = jnp.sum(jnp.abs(children) ** 2, axis=-1)
        cut = u[site, :, None] * mass.sum(axis=1, keepdims=True)
        digit = (cut >= jnp.cumsum(mass, axis=1)[:, :-1]).sum(axis=1)
        boundary = children[row, digit] / jnp.sqrt(mass[row, digit, None])
        observations.append(digit)
    return jnp.stack(observations, axis=1)
