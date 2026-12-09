"""Compressed Heisenberg sweeps against TCNG and a direct Pauli projection."""

from itertools import product

import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from scipy.stats import unitary_group

from tencirlab.pauli_propagation import low_weight_evolution, two_site_transfers


def test_transfer_columns():
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    single = [x, y, z]
    eye = np.eye(2)
    matrices = [np.eye(4)] + [np.kron(p, eye) for p in single]
    matrices += [np.kron(eye, p) for p in single]
    matrices += [np.kron(a, b) for a, b in product(single, repeat=2)]
    basis = np.stack(matrices)
    u = unitary_group.rvs(4, random_state=215)
    rotated = u.conj().T @ basis @ u
    expected = np.einsum("aij,bji->ab", basis, rotated) / 4
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"):
        transfer = two_site_transfers()
        actual = transfer(jnp.asarray(u[None], jnp.complex64))
    np.testing.assert_allclose(actual[0], expected, atol=2e-7)


def test_all_packed_coefficients_against_global_propagation():
    n, k = 6, 4
    bonds = [(0, 3), (2, 4), (1, 5), (0, 1), (1, 3)]
    gates = unitary_group.rvs(4, size=len(bonds), random_state=98)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"):
        reference = tc.pauliprop.PauliPropagationEngine(n, k)
        size, sweep = low_weight_evolution(n, k)
        # Give every spectator pattern a nonzero coefficient.
        initial = np.random.default_rng(42).normal(size=size).astype(np.float32)
        direct = jnp.asarray(np.pad(initial, 1), jnp.complex64)
        gates = jnp.asarray(gates, jnp.complex64)
        for bond, gate in zip(bonds, gates):
            direct = reference.apply_gate(direct, "any", bond, {"unitary": gate})

        def order(i):
            sites, axes = reference.basis[i]
            return len(sites), sites[::-1], axes

        indices = sorted(range(1, reference.dim), key=order)
        blocks = two_site_transfers()(gates)
        packed, z = sweep(
            jnp.asarray(initial[np.array(indices) - 1]),
            jnp.asarray(bonds),
            blocks[:, 1:, 1:],
            blocks[:, 1:7, 1:7],
        )
        np.testing.assert_allclose(packed, np.asarray(direct)[indices], atol=3e-6)
        np.testing.assert_allclose(z, reference.expectation(direct), atol=4e-6)
