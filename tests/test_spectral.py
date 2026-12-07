"""Cyclic sectors and coherent spectral sums against independent small references."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

from tencirlab.spectral import CyclicBasis, return_probability


def test_cyclic_projector_short_orbits():
    image = [1, 2, 3, 0, 5, 4, 6]
    translation = np.eye(7)[:, image]
    basis = CyclicBasis(image, 4)
    sectors = []
    for k in range(4):
        rows, columns, values, shape = basis.projector(k)
        q = np.zeros(shape, dtype=values.dtype)
        q[rows, columns] = values
        sectors.append(q)
    assert [q.shape[1] for q in sectors] == [3, 1, 2, 1]
    for k, q in enumerate(sectors):
        np.testing.assert_allclose(
            translation @ q, np.exp(2j * np.pi * k / 4) * q, atol=1e-14
        )
    complete = np.column_stack(sectors)
    np.testing.assert_allclose(complete.conj().T @ complete, np.eye(7), atol=1e-14)

    rows, columns, values, shape = basis.projector(1)
    vec = jnp.arange(7, dtype=jnp.complex64)
    project = jax.jit(
        lambda v: jnp.zeros(shape[1], dtype=jnp.complex64)
        .at[columns]
        .add(jnp.asarray(values, dtype=jnp.complex64).conj() * v[rows])
    )
    np.testing.assert_allclose(
        project(vec), sectors[1].conj().T @ np.asarray(vec), atol=1e-6
    )


def test_blocked_return_probability_matches_propagator():
    hamiltonian = np.array([[0.6, 0.8j], [-0.8j, -0.6]])
    energies, vectors = np.linalg.eigh(hamiltonian)
    times = np.array([0, 0.31, 1.1, 2.9, 7.0])
    expected = [abs(expm(-1j * t * hamiltonian)[0, 0]) ** 2 for t in times]
    actual = return_probability(
        energies + 103, abs(vectors[0]) ** 2, times, block_size=2
    )
    assert isinstance(actual, jax.Array)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_return_probability_batched_gap_gradient():
    times = np.array([0.0, 0.3, 1.1, 2.9, 7.0])
    weights = jnp.array([0.25, 0.75])
    gaps = jnp.array([0.7, 1.6])

    def total(gap):
        energies = jnp.array([0.0, gap])
        return return_probability(energies, weights, times, block_size=2).sum()

    gradient = jax.vmap(jax.grad(total))(gaps)
    phase = np.asarray(gaps)[:, None] * times
    expected = -2 * 0.25 * 0.75 * np.sum(times * np.sin(phase), axis=1)
    np.testing.assert_allclose(gradient, expected, atol=2e-6, rtol=1e-6)
