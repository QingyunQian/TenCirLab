"""Stream observables during restarted Hermitian Krylov evolution."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import tensorcircuit as tc


def krylov_observations(
    action: Callable,
    initial: jax.Array,
    observe: Callable,
    times_per_block: jax.Array,
    blocks: int,
    dimension: int,
) -> jax.Array:
    """
    Sample a time-independent Hermitian evolution starting at time zero.

    Each block restarts from its final state. Positive local readout times end
    at the block duration. Only one block of wave functions is held in memory.
    The output's first axis is time, including the initial observation.
    """
    initial = tc.gates.num_to_tensor(initial)
    config = tc.matrixfunc.KrylovConfig(max_dim=dimension, reorthogonalization="none")

    def step(state, _):
        states = tc.timeevol.krylov_evol(action, state, times_per_block, config=config)
        return states[-1], jax.vmap(observe)(states)

    _, measurements = jax.lax.scan(step, initial, None, length=blocks)
    first = observe(initial)
    return jnp.concatenate(
        (first[None], measurements.reshape((-1,) + first.shape)), axis=0
    )
