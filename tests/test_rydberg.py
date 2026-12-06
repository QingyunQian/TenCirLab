"""Checks against an independent dense driven model and exact entropies."""

import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from scipy.integrate import solve_ivp

from tencirlab.rydberg import (
    evolve_rydberg,
    single_site_observables,
    site_populations,
    spin_flip_indices,
    split_rydberg,
)


def test_projected_driven_evolution():
    time = np.linspace(0, 2, 11)
    rabi, detuning, modulation = 1.4, 0.5, 0.8
    site_shift = np.array([0.1, -0.2])
    initial = np.array([1, 0, 0], dtype=np.complex64)
    excitation = np.array([0, 1, 1])
    drive = rabi / 2 * np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]])

    def dense_rhs(t, state):
        diagonal = -excitation * (detuning + modulation * np.sin(t))
        diagonal -= [0, site_shift[1], site_shift[0]]
        return -1j * ((drive @ state) + diagonal * state)

    def detuning_at(t, parameters):
        return parameters[0] + parameters[1] * jnp.sin(t)

    expected = solve_ivp(
        dense_rhs,
        (time[0], time[-1]),
        initial.astype(np.complex128),
        t_eval=time,
        rtol=1e-10,
        atol=1e-12,
    ).y.T
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"):
        occupation, flips = spin_flip_indices(jnp.arange(3, dtype=jnp.int32), 2)
        np.testing.assert_array_equal(flips, [[2, 1], [3, 0], [0, 3]])
        actual = evolve_rydberg(
            initial,
            time,
            occupation,
            flips,
            jnp.array([[0.0, 2.0], [2.0, 0.0]]),
            site_shift,
            rabi,
            detuning_at,
            jnp.array([detuning, modulation]),
            rtol=2e-6,
        )
    np.testing.assert_allclose(actual, expected, atol=7e-6, rtol=7e-6)


def test_single_site_entropy_of_bell_and_product_states():
    trajectory = jnp.array([[1, 0, 0, 1], [1, 1j, 0, 0]]) / jnp.sqrt(2)
    occupation, flips = spin_flip_indices(jnp.arange(4, dtype=jnp.int32), 2)
    density, entropy = single_site_observables(trajectory, occupation, flips)
    population, error = site_populations(trajectory, occupation)
    np.testing.assert_allclose(density, [[0.5, 0.5], [0, 0.5]], atol=1e-6)
    np.testing.assert_allclose(population, density, atol=1e-6)
    np.testing.assert_allclose(error, 0, atol=1e-6)
    np.testing.assert_allclose(entropy, [[np.log(2)] * 2, [0, 0]], atol=2e-6)


def test_split_evolution_includes_clock_and_interaction_phases():
    clock = np.linspace(0, 1.5, 16)
    initial = np.array([0, 1, 0, 0], dtype=np.complex64)
    x = np.array([[0, 1], [1, 0]])
    rabi = 1.3
    drive = rabi / 2 * (np.kron(x, np.eye(2)) + np.kron(np.eye(2), x))

    def rhs(t, state):
        energies = [0, -np.sin(t), -np.sin(t), 1.7 - 2 * np.sin(t)]
        return -1j * ((drive @ state) + energies * state)

    def integrated_detuning(t, amplitude):
        return -amplitude * jnp.cos(t)

    expected = solve_ivp(
        rhs,
        (clock[0], clock[-1]),
        initial.astype(np.complex128),
        t_eval=clock,
        rtol=1e-11,
        atol=1e-13,
    ).y.T
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"):
        occupation, _ = spin_flip_indices(jnp.arange(4, dtype=jnp.int32), 2)
        actual = split_rydberg(
            initial,
            clock,
            occupation,
            jnp.array([[0, 1.7], [1.7, 0]]),
            jnp.zeros(2),
            rabi,
            integrated_detuning,
            jnp.array(1.0),
            substeps=5,
        )
    np.testing.assert_allclose(actual, expected, atol=7e-6, rtol=7e-6)
