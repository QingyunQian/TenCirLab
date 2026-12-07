"""Entanglement of eigenvectors represented in a computational-basis sector."""

from collections.abc import Sequence
from functools import partial

import jax
import jax.numpy as jnp
import tensorcircuit as tc


def sector_renyi_entropies(
    vectors: jax.Array,
    basis: jax.Array,
    sites: int,
    cuts: Sequence[Sequence[int]],
    order: int = 2,
    batch_size: int | None = 32,
) -> jax.Array:
    """
    Rényi entropies of the columns of ``vectors``, returned as (cuts, columns).
    Row i represents the full computational-basis index ``basis[i]`` with site
    zero most significant. Embed at most ``batch_size`` columns at a time.
    Use ``batch_size=None`` to process columns one at a time.
    ``cuts`` lists the sites kept for each reduced density matrix. Order one
    gives the von Neumann entropy. Higher orders give the Rényi entropy.
    Entropies use the natural logarithm.
    """
    kept = tuple(tuple(cut) for cut in cuts)
    return _sector_entropies(vectors, basis, sites, kept, order, batch_size)


@partial(jax.jit, static_argnames=("sites", "cuts", "order", "batch_size"))
def _sector_entropies(vectors, basis, sites, cuts, order, batch_size):
    entropy = (
        tc.quantum.entropy if order == 1 else partial(tc.quantum.renyi_entropy, k=order)
    )

    def measure(column):
        state = jnp.zeros(1 << sites, dtype=column.dtype).at[basis].set(column)
        return jnp.stack(
            [
                entropy(tc.quantum.reduced_density_matrix(state, subsystem_to_keep=cut))
                for cut in cuts
            ]
        )

    return jax.lax.map(measure, vectors.T, batch_size=batch_size).T
