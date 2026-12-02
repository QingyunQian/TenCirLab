"""Charge-conserving Haar gates and open-chain brickwork evolution."""

from functools import partial

import jax
import jax.numpy as jnp
import tensorcircuit as tc


def charge_haar_gates(
    key: jax.Array, shape: tuple[int, ...], dtype: jnp.dtype
) -> jax.Array:
    """Draw independent Haar blocks in the 00, (01, 10), and 11 charge sectors."""
    block_key, phase_key = jax.random.split(key)
    block = jax.random.orthogonal(block_key, 2, shape=shape, dtype=dtype)
    real = jnp.empty((), dtype=dtype).real.dtype
    phases = jnp.exp(
        2j * jnp.pi * jax.random.uniform(phase_key, (*shape, 2), dtype=real)
    )
    gates = jnp.zeros((*shape, 4, 4), dtype=dtype).at[..., 1:3, 1:3].set(block)
    return gates.at[..., 0, 0].set(phases[..., 0]).at[..., 3, 3].set(phases[..., 1])


@partial(jax.jit, static_argnames=("parity",))
def brickwork_layer(state: jax.Array, gates: jax.Array, parity: int) -> jax.Array:
    """Apply disjoint two-qubit gates to bonds starting at parity, parity+2, ... ."""
    n_sites = state.size.bit_length() - 1
    circuit = tc.Circuit(n_sites, inputs=state)
    for k, site in enumerate(range(parity, n_sites - 1, 2)):
        circuit.apply_general_gate(tc.gates.any_gate(gates[k]), site, site + 1)
    return circuit.state()
