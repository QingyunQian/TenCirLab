"""Test the local charge blocks and the bond order against dense evolution."""

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab.random_circuits import brickwork_layer, charge_haar_gates


def test_charge_conserving_brickwork():
    gates = charge_haar_gates(jax.random.key(9), (2, 2), jnp.complex64)
    charge = np.diag([0, 1, 1, 2])
    for gate in np.asarray(gates).reshape(-1, 4, 4):
        np.testing.assert_allclose(gate.conj().T @ gate, np.eye(4), atol=1e-6)
        np.testing.assert_allclose(gate @ charge, charge @ gate, atol=1e-7)
    initial = jnp.eye(16, dtype=jnp.complex64)[5]
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"):
        even = brickwork_layer(initial, gates[0], 0)
        final = brickwork_layer(even, gates[1], 1)
    dense_even = np.kron(*np.asarray(gates[0]))
    dense_odd = np.kron(np.eye(2), np.kron(gates[1, 0], np.eye(2)))
    np.testing.assert_allclose(final, dense_odd @ dense_even @ initial, atol=2e-6)
