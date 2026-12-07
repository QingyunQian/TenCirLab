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


def toric_window_syndromes(edge_errors: jax.Array) -> jax.Array:
    """
    Return plaquette and vertex flips for an open, duality-preserving window.

    Both edge orientations are present in every column. A vertex on the
    left and a plaquette on the right omit the incident edge outside the
    window. The row direction is periodic.
    """
    horizontal, vertical = edge_errors[..., 0], edge_errors[..., 1]
    zero = jnp.zeros_like(horizontal[..., :1, :])
    previous = jnp.concatenate((zero, horizontal[..., :-1, :]), axis=-2)
    following = jnp.concatenate((vertical[..., 1:, :], zero), axis=-2)
    plaquettes = horizontal ^ jnp.roll(horizontal, -1, axis=-1) ^ vertical ^ following
    vertices = horizontal ^ previous ^ vertical ^ jnp.roll(vertical, 1, axis=-1)
    return jnp.stack((plaquettes, vertices), axis=-1)


def toric_syndrome_mpo(
    length: int, width: int, *, y_field: bool, self_dual: bool = False
) -> tuple[tnalg.MPOSpec, Callable[[jax.Array], tnalg.MPOState]]:
    """
    Compile a pure-Z or pure-Y field Hamiltonian on a finite cylinder.

    The builder takes coefficients for the stabilizers and the field terms.
    For a Z field, plaquette spins give the dual transverse Ising model.
    For a Y field, the basis records products of commuting Y errors, the
    field acts by single flips, and the stabilizers are diagonal. By default
    only edges with their complete syndrome inside the cylinder are kept.
    The self-dual termination keeps both edge orientations in every column
    and truncates the exterior supports of the end checks. For lengths
    divisible by the width, the resulting square syndrome map has full rank.
    """
    if y_field:
        columns = length if self_dual else length - 1
        sites = 2 * columns * width
        edges = jnp.arange(sites).reshape(columns, width, 2)
        missing = jnp.full((1, width), sites)
        horizontal, vertical = jnp.moveaxis(edges, -1, 0)
        if not self_dual:
            horizontal = jnp.concatenate((horizontal, missing), axis=0)
            vertical = jnp.concatenate((missing, vertical), axis=0)
        previous = jnp.concatenate((missing, horizontal[:-1]), axis=0)
        following = jnp.concatenate((vertical[1:], missing), axis=0)
        plaquettes = jnp.stack(
            (horizontal, jnp.roll(horizontal, -1, axis=1), vertical, following),
            axis=-1,
        )
        vertices = jnp.stack(
            (horizontal, previous, vertical, jnp.roll(vertical, 1, axis=1)),
            axis=-1,
        )
        if self_dual:
            support = jnp.stack((vertices, plaquettes), axis=-2)
        else:
            support = jnp.concatenate((plaquettes, vertices), axis=0)
        checks = _pauli_codes(support.reshape(-1, 4), sites, 2)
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


def sample_toric_edge_errors(key: jax.Array, rate: jax.Array, length: int) -> jax.Array:
    """Draw independent errors on the two edge orientations of a square torus."""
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
