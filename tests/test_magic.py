"""Robustness of stabilizer extensions and independently solved mixed states."""

from functools import reduce
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
import tensorcircuit as tc

from tencirlab.magic import RobustnessSolver


def test_two_magic_qubits():
    # Optimal two-copy H-state decomposition of Howard and Campbell (2017).
    d = 4
    one = np.array([[1.0, 0.0], [1 / np.sqrt(2), 1 / np.sqrt(2)]])
    paulis = np.array(
        [one[x >> 1, z >> 1] * one[x & 1, z & 1] for x in range(d) for z in range(d)]
    )
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        np.testing.assert_allclose(
            RobustnessSolver(2)(paulis), (1 + 3 * np.sqrt(2)) / 3, atol=2e-7
        )


def test_mixed_stabilizer_extension():
    # Tensoring |H> with a maximally mixed stabilizer register preserves ROM.
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(4, block_states=4096)
        points = np.zeros(256)
        points[0] = 1.0
        for strength in (1.0, 0.9):
            points[[16, 17]] = strength / np.sqrt(2)
            np.testing.assert_allclose(
                solver(points), strength * np.sqrt(2), atol=2.1e-6
            )


def test_four_qubit_mixed_state_against_full_primal():
    rng = np.random.default_rng(157)
    ket = rng.normal(size=16) + 1j * rng.normal(size=16)
    ket /= np.linalg.norm(ket)
    rho = 0.76 * np.outer(ket, ket.conj()) + 0.24 * np.eye(16) / 16
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        identity, x, y, z = [np.asarray(g.tensor) for g in tc.gates.pauli_gates]
        single = [[identity, z], [x, y]]
        paulis = [
            reduce(
                np.kron,
                [single[(a >> bit) & 1][(b >> bit) & 1] for bit in (3, 2, 1, 0)],
            )
            for a in range(16)
            for b in range(16)
        ]
        moments = np.einsum("ij,aji->a", rho, paulis).real
        # The full primal uses all 36,720 stabilizers and both coefficient signs.
        solver = RobustnessSolver(4, block_states=8192)
        # pylint: disable-next=protected-access
        atoms = solver._constraints(np.arange(36720)).T
        columns = sparse.hstack((atoms, -atoms), format="csc")
        reference = linprog(
            np.ones(columns.shape[1]),
            A_eq=columns,
            b_eq=moments,
            bounds=(0, None),
            method="highs-ipm",
        )
        assert reference.success
        np.testing.assert_allclose(solver(moments), reference.fun, rtol=0, atol=2e-6)


def test_conserved_y_with_unequal_sector_probabilities():
    # The Y flag labels a three-qubit magic product or a maximally mixed state.
    bloch = np.array([[1, 1 / np.sqrt(3)], [1 / np.sqrt(3), 1 / np.sqrt(3)]])
    magic = reduce(np.kron, [bloch] * 3)
    mixed = np.zeros_like(magic)
    mixed[0, 0] = 1
    prob = 0.35
    moments = np.zeros((16, 16))
    moments[:8, :8] = prob * magic + (1 - prob) * mixed
    moments[8:, 8:] = prob * magic - (1 - prob) * mixed
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        reference = prob * RobustnessSolver(3)(magic.ravel()) + (1 - prob)
        np.testing.assert_allclose(
            RobustnessSolver(4)(moments.ravel()), reference, atol=2e-6, rtol=0
        )


def test_streamed_pricing_with_bell_witness():
    # |Phi+> on the last two qubits saturates XX = ZZ = 1 and YY = -1.
    d = 32
    dual = np.zeros(d * d)
    dual[[0, 3 * d, 3, 3 * d + 3]] = [0.1, 0.2, 0.25, -0.3]
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        solver = RobustnessSolver(5, block_states=32768)
        # Check returned violations, then force a full scan from the new cursor.
        # pylint: disable=protected-access
        ids, _ = solver._price(2 * dual)
        assert ids.size
        assert np.all(np.abs(solver._constraints(ids) @ (2 * dual)) > 1)
        ids, maximum = solver._price(dual)
        assert not ids.size
        np.testing.assert_allclose(maximum, 0.85, rtol=0, atol=1e-12)
