"""Matrix-free Pauli actions and observable readout during Krylov evolution."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import tencirpauli as tcp
import tensorcircuit as tc

from tencirlab.iqp import parity_masks, walsh
from tencirlab.vmc import pauli_groups


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class PauliAction:
    """Callable PyTree with fixed flipped axes and dynamic matrix elements."""

    sites: int = field(metadata={"static": True})
    axes: tuple[tuple[int, ...], ...] = field(metadata={"static": True})
    weights: tuple[jax.Array, ...]

    def __call__(self, state: jax.Array) -> jax.Array:
        tensor = jnp.reshape(state, (2,) * self.sites)
        result = jnp.zeros_like(tensor)
        for axes, weight in zip(self.axes, self.weights):
            result = result + weight * jnp.flip(tensor, axis=axes)
        return result.reshape(state.shape)


@partial(jax.jit, static_argnames=("size",))
def _group_weights(frequencies, coefficients, size):
    values = jnp.zeros(size, dtype=coefficients.dtype).at[frequencies].set(coefficients)
    return walsh(values)


def pauli_action(
    operator: tcp.PauliOperator, coefficients: jax.Array | None = None
) -> PauliAction:
    """
    Prepare a matrix-free statevector action with qubit zero most significant.
    Each distinct flip is applied once. A group with Z support on k sites stores
    2**k row weights, broadcast over the other sites. The default coefficients
    use TCNG's configured precision. Optional differentiable coefficients follow
    ``operator.terms`` order and keep their precision. Pass the action to a
    jitted solver to vary weights without capturing state-sized constants.
    """
    flips, groups, z, phases = pauli_groups(operator)
    if coefficients is None:
        raw = np.asarray([term.coefficient for term in operator.terms])
        if raw.imag.any():
            coefficients = jnp.asarray(raw, dtype=tc.dtypestr)
        else:
            coefficients = jnp.asarray(raw.real, dtype=tc.rdtypestr)
    axes, weights = [], []
    for group, flip in enumerate(flips):
        terms = np.flatnonzero(groups == group)
        signs = phases[terms]
        # The exact signs ±1 and ±i need no double-precision promotion.
        factors = (
            signs.astype(np.complex64)
            if signs.imag.any()
            else signs.real.astype(np.int8)
        )
        amplitudes = coefficients[terms] * factors
        support = z[terms].any(axis=0)
        frequencies = parity_masks(z[terms][:, support])
        shape = tuple(1 + support.astype(int))
        weights.append(
            _group_weights(frequencies, amplitudes, 1 << int(support.sum())).reshape(
                shape
            )
        )
        axes.append(tuple(int(i) for i in np.flatnonzero(flip)))
    return PauliAction(operator.nqubits, tuple(axes), tuple(weights))


def krylov_observations(
    action: Callable,
    initial: jax.Array,
    observe: Callable,
    times_per_block: jax.Array,
    blocks: int,
    dimension: int,
    reorthogonalization: Literal["none", "full"] = "none",
) -> jax.Array:
    """
    Sample a time-independent Hermitian evolution starting at time zero.

    Each block restarts from its final state. Positive local readout times end
    at the block duration. Only one block of wave functions is held in memory.
    The output's first axis is time, including the initial observation.
    Select ``"full"`` to reorthogonalize the Lanczos basis within each block.
    """
    initial = tc.gates.num_to_tensor(initial)
    config = tc.matrixfunc.KrylovConfig(
        max_dim=dimension, reorthogonalization=reorthogonalization
    )

    def step(state, _):
        states = tc.timeevol.krylov_evol(action, state, times_per_block, config=config)
        return states[-1], jax.vmap(observe)(states)

    _, measurements = jax.lax.scan(step, initial, None, length=blocks)
    first = observe(initial)
    return jnp.concatenate(
        (first[None], measurements.reshape((-1,) + first.shape)), axis=0
    )
