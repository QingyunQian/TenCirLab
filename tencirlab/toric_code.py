"""Syndrome-space models and readout for the square-lattice toric code."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from tensorcircuit import tnalg


def toric_syndromes(edge_errors: jax.Array) -> jax.Array:
    """
    Return plaquette and vertex flips from a torus snapshot of Pauli-Y errors.

    The last three axes are column, row, and edge orientation (horizontal,
    vertical). Both edges start at the indexed vertex. Read only the first
    output channel for Pauli-Z errors or the second for Pauli-X errors.
    """
    horizontal, vertical = edge_errors[..., 0], edge_errors[..., 1]
    plaquettes = (
        horizontal
        ^ jnp.roll(horizontal, -1, axis=-1)
        ^ vertical
        ^ jnp.roll(vertical, -1, axis=-2)
    )
    vertices = (
        horizontal
        ^ jnp.roll(horizontal, 1, axis=-2)
        ^ vertical
        ^ jnp.roll(vertical, 1, axis=-1)
    )
    return jnp.stack((plaquettes, vertices), axis=-1)


def toric_cylinder_syndromes(edge_variables: jax.Array) -> jax.Array:
    """
    Read the open-cylinder Y-error orbit.

    Each site stores the horizontal edge and the vertical edge one column to
    its right. The missing edges at the open ends have zero error.
    """
    horizontal, vertical = edge_variables[..., 0], edge_variables[..., 1]
    zero = jnp.zeros_like(horizontal[..., :1, :])
    edges = jnp.stack(
        (
            jnp.concatenate((horizontal, zero), axis=-2),
            jnp.concatenate((zero, vertical), axis=-2),
        ),
        axis=-1,
    )
    return toric_syndromes(edges)


def toric_syndrome_mpo(
    length: int, width: int, *, y_field: bool
) -> tuple[tnalg.MPOSpec, Callable[[jax.Array], tnalg.MPOState]]:
    """
    Compile a pure-Z or pure-Y field Hamiltonian on a finite cylinder.

    The builder takes coefficients for the stabilizers and the field terms.
    For a Z field, plaquette spins give the dual transverse Ising model.
    For a Y field, the basis records products of commuting Y errors on edges
    whose complete syndrome is inside the cylinder. The open ends make
    these syndromes independent. The field acts by single flips and the
    stabilizers are diagonal.
    """
    if y_field:
        sites = 2 * (length - 1) * width
        edges = jnp.arange(sites).reshape(length - 1, width, 2)
        missing = jnp.full((1, width), sites)
        horizontal = jnp.concatenate((edges[..., 0], missing), axis=0)
        vertical = jnp.concatenate((missing, edges[..., 1]), axis=0)
        plaquettes = jnp.stack(
            (
                horizontal,
                jnp.roll(horizontal, -1, axis=1),
                vertical,
                jnp.roll(vertical, -1, axis=0),
            ),
            axis=-1,
        ).reshape(-1, 4)
        vertices = jnp.stack(
            (
                horizontal,
                jnp.roll(horizontal, 1, axis=0),
                vertical,
                jnp.roll(vertical, 1, axis=1),
            ),
            axis=-1,
        ).reshape(-1, 4)
        checks = _pauli_codes(jnp.concatenate((plaquettes, vertices)), sites, 2)
        field = jnp.eye(sites, dtype=jnp.int32)
    else:
        sites = length * width
        plaquettes = jnp.arange(sites).reshape(length, width)
        checks = 2 * jnp.eye(sites, dtype=jnp.int32)
        horizontal = jnp.stack((plaquettes[:-1], plaquettes[1:]), axis=-1).reshape(
            -1, 2
        )
        vertical = jnp.stack(
            (plaquettes, jnp.roll(plaquettes, -1, axis=1)), axis=-1
        ).reshape(-1, 2)
        field = _pauli_codes(jnp.concatenate((horizontal, vertical)), sites, 1)
    operators = jnp.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[1, 0], [0, -1]]])
    return tnalg.compile_mpo(
        jnp.concatenate((checks, field)),
        (2,) * sites,
        operator_table=operators,
        coefficient_indices=(0,) * checks.shape[0] + (1,) * field.shape[0],
    )


def _pauli_codes(support, sites, code):
    rows = jnp.arange(support.shape[0])[:, None]
    zeros = jnp.zeros((support.shape[0], sites), dtype=jnp.int32)
    return zeros.at[rows, support].set(code, mode="drop")
