"""Check Born weights, charge-sector sampling and the Haar limit."""

from itertools import combinations_with_replacement, permutations

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab import projected_ensembles as pe


def test_projected_moment_against_full_tensor_product():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2, 1025)) + 1j * rng.normal(size=(2, 1025))
    x[:, 0] = 0
    x /= np.linalg.norm(x)
    columns = x[:, 1:]
    copies = np.einsum("ib,jb->ijb", columns, columns).reshape(4, -1)
    full = (copies / np.sum(abs(columns) ** 2, axis=0)) @ copies.conj().T
    sym = np.array([[1, 0, 0], [0, 2**-0.5, 0], [0, 2**-0.5, 0], [0, 0, 1]])
    moment = pe.projected_second_moment(jnp.asarray(x, dtype=jnp.complex64))
    np.testing.assert_allclose(moment, sym.T @ full @ sym, atol=2e-6)


def test_charge_probabilities_and_sector_haar_norms():
    angle = 0.63
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    state = np.kron(np.kron([c, s], [-s, c]), [c, s])
    labels = np.array([i.bit_count() for i in range(8)])
    expected = np.bincount(labels, weights=state**2)
    weights = pe.rotated_string_charges(3, 1, jnp.array(angle))
    np.testing.assert_allclose(weights, expected, atol=1e-6)
    draw = pe.sector_haar_state(jax.random.key(2), jnp.asarray(labels), weights)
    np.testing.assert_allclose(
        np.bincount(labels, weights=abs(draw) ** 2), expected, atol=1e-6
    )


def test_scrooge_haar_limit():
    weights = jnp.array([1, 4, 6, 4, 1]) / 16
    spectrum = pe.charge_scrooge_spectrum(weights, 0.73, 2)
    np.testing.assert_allclose(spectrum, np.full(10, 0.1), atol=8e-7)


def test_rotated_bath_moment_against_circuit():
    rng = np.random.default_rng(5)
    state = rng.normal(size=128) + 1j * rng.normal(size=128)
    state = jnp.asarray(state / np.linalg.norm(state))
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        circuit = tc.Circuit(7, inputs=state)
        for site in range(2, 7):
            circuit.apply_general_gate(tc.gates.ry_gate(theta=-0.41), site)
        expected = pe.projected_second_moment(circuit.state().reshape(4, -1))
        moment = pe.rotated_bath_moment(state, jnp.array(0.41), 2)
    np.testing.assert_allclose(moment, expected, atol=1e-6)


def test_four_copy_moment_streams_zero_weight_columns():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(3, 11)) + 1j * rng.normal(size=(3, 11))
    x[:, 2] = 0
    x /= np.linalg.norm(x)
    full = np.zeros((81, 81), complex)
    for v in x.T:
        weight = np.vdot(v, v).real
        if weight:
            pair = np.kron(v, v)
            power = np.kron(pair, pair)
            full += np.outer(power, power.conj()) / weight**3
    symmetric = []
    for basis in combinations_with_replacement(range(3), 4):
        column = np.zeros((3,) * 4)
        for term in set(permutations(basis)):
            column[term] = 1
        symmetric.append(column.ravel() / np.linalg.norm(column))
    matrix = np.stack(symmetric)
    actual = pe.projected_moment(jnp.asarray(x), 4, block_size=4)
    np.testing.assert_allclose(actual, matrix @ full @ matrix.T, atol=2e-6)
