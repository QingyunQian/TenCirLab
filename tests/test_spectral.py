"""Cyclic sectors and coherent spectral sums against independent small references."""

import numpy as np
import tensorcircuit as tc
from scipy.linalg import expm

from tencirlab.spectral import CyclicBasis, return_probability


def test_cyclic_projector_short_orbits():
    image = [1, 2, 3, 0, 5, 4, 6]
    translation = np.eye(7)[:, image]
    basis = CyclicBasis(image, 4)
    sectors = [basis.projector(k).toarray() for k in range(4)]
    assert [q.shape[1] for q in sectors] == [3, 1, 2, 1]
    for k, q in enumerate(sectors):
        np.testing.assert_allclose(
            translation @ q, np.exp(2j * np.pi * k / 4) * q, atol=1e-14
        )
    complete = np.column_stack(sectors)
    np.testing.assert_allclose(complete.conj().T @ complete, np.eye(7), atol=1e-14)


def test_blocked_return_probability_matches_propagator():
    hamiltonian = np.array([[0.6, 0.8j], [-0.8j, -0.6]])
    energies, vectors = np.linalg.eigh(hamiltonian)
    times = np.array([0, 0.31, 1.1, 2.9, 7.0])
    expected = [abs(expm(-1j * t * hamiltonian)[0, 0]) ** 2 for t in times]
    with tc.runtime_backend("jax"):
        actual = return_probability(
            energies + 103, abs(vectors[0]) ** 2, times, block_size=2
        )
    np.testing.assert_allclose(actual, expected, atol=1e-6)
