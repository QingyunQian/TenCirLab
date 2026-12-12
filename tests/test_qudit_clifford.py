"""Independent Pauli, Clifford and replica checks in small odd prime dimensions."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tensorcircuit as tc

from tencirlab import qudit_clifford as qc


@pytest.fixture(scope="module", autouse=True)
def _precision():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        yield


def test_third_moment_overlaps():
    """Compare sparse intersections with dense replica operators for a generic gate."""
    d = 3
    phase = np.exp(1j * np.array([0, 0.31, -0.83]))
    gram, dressed = qc.third_moment_overlaps(jnp.array(phase))
    triple = np.kron(np.kron(phase, phase), phase)
    table = []
    for basis in qc.stochastic_lagrangian_basis(d):
        words = np.array(list(itertools.product(range(d), repeat=3))) @ basis % d
        matrix = np.zeros((d**3, d**3))
        matrix[words[:, :3] @ [9, 3, 1], words[:, 3:] @ [9, 3, 1]] = 1
        table.append(matrix)
    operators = np.array(table).reshape(8, -1)
    rotated = (np.array(table) * triple[:, None] * triple.conj()).reshape(8, -1)
    np.testing.assert_allclose(gram, operators @ operators.T / d**3, atol=1e-14)
    np.testing.assert_allclose(dressed, operators @ rotated.T / d**3, atol=1e-14)


def _weyl(d):
    shift = np.roll(np.eye(d), 1, axis=0)
    clock = np.diag(np.exp(2j * np.pi * np.arange(d) / d))
    return [
        np.linalg.matrix_power(shift, a) @ np.linalg.matrix_power(clock, b)
        for a, b in itertools.product(range(d), repeat=2)
    ]


@pytest.mark.parametrize("d", [3, 5])
def test_two_qudit_cliffords(d):
    """Conjugate both Weyl generators and check the orbit's exact mean purity."""
    gates = np.asarray(qc.sample_two_qudit_cliffords(jax.random.key(32), d, (16, 128)))
    assert gates.shape == (16, 128, d**2, d**2)
    basis = _weyl(d)
    paulis = np.array([np.kron(x, y) for x in basis for y in basis])
    sample = gates[0, :12]
    for operator in paulis[[1, d, d**2, d**3]]:
        rotated = sample @ operator @ sample.conj().transpose(0, 2, 1)
        overlaps = rotated.reshape(len(sample), -1) @ paulis.reshape(d**4, -1).conj().T
        np.testing.assert_allclose(np.max(abs(overlaps), axis=1), d**2, atol=1e-11)
    states = gates[..., 0].reshape(-1, d, d)
    reduced = states @ states.conj().transpose(0, 2, 1)
    purity = np.sum(abs(reduced) ** 2, axis=(1, 2))
    np.testing.assert_allclose(purity.mean(), 2 * d / (d**2 + 1), atol=0.035)


def test_qutrit_purities():
    """Check phases and site order by explicit enumeration of all 81 Paulis."""
    rng = np.random.default_rng(52)
    psi = rng.normal(size=9) + 1j * rng.normal(size=9)
    psi /= np.linalg.norm(psi)
    overlaps = np.array(
        [np.vdot(psi, np.kron(p, q) @ psi) for p in _weyl(3) for q in _weyl(3)]
    )
    expected = np.array([np.sum(overlaps**3).real, np.sum(abs(overlaps) ** 4)]) / 9
    actual = qc.qutrit_stabilizer_purities(jnp.asarray(psi.reshape(3, 3)))
    np.testing.assert_allclose(actual, expected, atol=1e-13)


def test_qubit_magic_t_respects_coeff():
    t = np.diag([1.0, np.exp(0.25j * np.pi)])
    np.testing.assert_allclose(qc.qudit_magic_t(2, coeff=0), np.eye(2), atol=1e-15)
    np.testing.assert_allclose(qc.qudit_magic_t(2, coeff=1), t, atol=1e-15)
    np.testing.assert_allclose(qc.qudit_magic_t(2, coeff=-1), t.conj().T, atol=1e-15)
    np.testing.assert_allclose(
        qc.qudit_magic_t(2, coeff=2), np.diag([1.0, 1j]), atol=1e-15
    )
