"""Interleaved thermal purifications and symmetric imaginary-time steps."""

from collections.abc import Callable, Sequence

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
    sequence = []
    for i in (*range(len(bonds)), *reversed(range(len(bonds)))):
        left, right = bonds[i]
        swaps = [(site, None) for site in range(2 * right - 1, 2 * left, -1)]
        sequence.extend((*swaps, (2 * left, i), *reversed(swaps)))
    # Leave the center on the edge closest to the next gate, or to site zero.
    next_sites = [site for site, _ in sequence[1:]] + [0]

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
        for (site, term), next_site in zip(sequence, next_sites):
            if term is None:
                gate = graded if site % 2 == 0 else ordinary
            else:
                gate = tc.gates.any_gate(gates[term], dim=dim)
            mps.apply_adjacent_double_gate(
                gate, site, site + 1, center_position=site + (next_site > site)
            )
        mps.position(0)
        mps.normalize()
        return tuple(mps.get_tensors())

    return step
