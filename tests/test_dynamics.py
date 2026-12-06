"""Restarted Krylov observations on a Hermitian Hamiltonian."""

import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from scipy.linalg import eigh

from tencirlab.dynamics import krylov_observations


def test_block_boundaries_and_vector_observations():
    h = np.array([[0.4, 0.7j, -0.1], [-0.7j, -0.3, 0.25], [-0.1, 0.25, 0.8]])
    psi = np.array([1, 1j, -1]) / np.sqrt(3)
    energies, vectors = eigh(h)
    times = np.array([0, 0.1, 0.3, 0.4, 0.6, 0.7, 0.9])
    evolved = (
        np.exp(-1j * times[:, None] * energies) * (vectors.conj().T @ psi)
    ) @ vectors.T
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        actual = krylov_observations(
            lambda v: jnp.asarray(h) @ v,
            jnp.asarray(psi),
            lambda v: jnp.abs(v) ** 2,
            jnp.array([0.1, 0.3]),
            3,
            3,
        )
    np.testing.assert_allclose(actual, np.abs(evolved) ** 2, atol=2e-7)


def test_real_product_state():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        actual = krylov_observations(
            lambda v: v[::-1],
            jnp.array([1.0, 0.0]),
            lambda v: jnp.abs(v[0]) ** 2,
            jnp.array([0.2]),
            3,
            2,
        )
    np.testing.assert_allclose(actual, np.cos(0.2 * np.arange(4)) ** 2, atol=2e-7)
