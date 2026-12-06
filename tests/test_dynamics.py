"""Restarted Krylov observations on a Hermitian Hamiltonian."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tencirpauli as tcp
import tensorcircuit as tc
from scipy.linalg import eigh

from tencirlab.dynamics import _group_weights, krylov_observations, pauli_action


@pytest.mark.parametrize("reorthogonalization", ["none", "full"])
def test_block_boundaries_and_vector_observations(reorthogonalization):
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
            reorthogonalization=reorthogonalization,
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


def test_group_weights_add_repeated_frequencies():
    weights = _group_weights(jnp.array([0, 1, 1]), jnp.array([2.0, 0.5, -0.25]), size=2)
    np.testing.assert_allclose(weights, [2.25, 1.75])


def test_grouped_pauli_action_and_coefficient_gradient():
    operator = tcp.PauliOperator.from_strings(
        [
            ("III", 0.31),
            ("IZI", -0.42),
            ("XIZ", 0.7j),
            ("YII", 0.23),
            ("XYY", -0.41),
            ("YYY", 0.17 - 0.12j),
        ]
    )
    state = np.arange(8) + 1j * np.arange(7, -1, -1)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        apply = jax.jit(lambda action, vector: action(vector))
        np.testing.assert_allclose(
            apply(pauli_action(operator), state),
            operator.dense() @ state,
            atol=2e-13,
            rtol=0,
        )
        words = [t.word.to_string() for t in operator.terms]
        single = np.stack(
            [tcp.PauliOperator.from_strings([(s, 1)]).dense() for s in words]
        )

        def expectation(weights):
            result = pauli_action(operator, weights)(jnp.asarray(state))
            return jnp.vdot(state, result).real

        weights = jnp.linspace(-0.5, 0.7, len(words))
        expected = np.einsum("i,tij,j->t", state.conj(), single, state).real
        value, derivative = jax.jit(jax.value_and_grad(expectation))(weights)
        np.testing.assert_allclose(value, expected @ weights, atol=2e-12, rtol=0)
        np.testing.assert_allclose(derivative, expected, atol=2e-12, rtol=0)


def test_single_precision_pauli_evolution_with_x64_available():
    operator = tcp.PauliOperator.from_strings([("Y", 0.75), ("Z", 0.5)])
    initial = jnp.asarray([1, 0], dtype=jnp.complex64)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"):
        jax.config.update("jax_enable_x64", True)
        explicit = jnp.asarray(
            [term.coefficient for term in operator.terms], dtype=jnp.complex64
        )
        for coefficients in (None, explicit):
            action = pauli_action(operator, coefficients)
            assert action(initial).dtype == jnp.complex64
            actual = krylov_observations(
                action,
                initial,
                lambda psi: jnp.abs(psi[1]) ** 2,
                jnp.array([0.2], dtype=jnp.float32),
                2,
                2,
            )
            omega = np.hypot(0.75, 0.5)
            expected = (0.75 / omega * np.sin(omega * np.array([0, 0.2, 0.4]))) ** 2
            np.testing.assert_allclose(actual, expected, atol=5e-7, rtol=0)
