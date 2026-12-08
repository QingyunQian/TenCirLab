"""Independent dense-circuit checks of postselected Clifford code observables."""

from functools import reduce

import numpy as np
import pytest
from stim import Tableau  # pylint: disable=no-name-in-module
import tensorcircuit as tc

from tencirlab.stabilizer_codes import (
    channel_paths,
    logical_pauli_sums,
    transversal_z_amplitudes,
)


def _apply_dense_gate(tensor, gate, sites):
    """Apply a small gate to the named axes, treating the rest as a batch."""
    leading = tuple(range(len(sites)))
    front = np.moveaxis(tensor, sites, leading)
    result = gate @ front.reshape(gate.shape[1], -1)
    return np.moveaxis(result.reshape(front.shape), leading, sites)


@pytest.mark.parametrize("n", [4, 6, 8])
def test_zero_syndrome_with_rotated_damping(n):
    rng = np.random.default_rng([7391, n])
    k = n // 2
    d = 1 << k
    ancillas = 1 << (n - k)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        clifford = tc.StabilizerCircuit(n)
        # Columns are |logical, zero ancillas> before encoding.
        code = np.zeros((1 << n, d), dtype=np.complex128)
        code[::ancillas] = np.eye(d)
        dense = code.reshape((2,) * n + (d,))
        gates = {
            "H": np.array([[1, 1], [1, -1]]) / np.sqrt(2),
            "S": np.diag([1, 1j]),
            "CX": np.eye(4)[[0, 1, 3, 2]],
        }
        for _ in range(2 * n):
            layer = [(rng.choice(("H", "S")), (site,)) for site in range(n)]
            layer += [
                ("CX", (int(a), int(b))) for a, b in rng.permutation(n).reshape(-1, 2)
            ]
            for name, sites in layer:
                clifford.tableau_gate(*sites, tableau=Tableau.from_named_gate(name))
                dense = _apply_dense_gate(dense, gates[name], sites)
        code = dense.reshape(-1, d)
        p, angle = 0.37, 0.83
        rz = np.asarray(tc.gates.rz_gate(theta=angle).tensor)
        single = [
            rz @ np.asarray(g.tensor)
            for g in tc.channels.amplitudedampingchannel(p, 1.0)[:2]
        ]
        initial = code[:, 0]
        density = np.outer(initial, initial.conj()).reshape((2,) * (2 * n))
        for site in range(n):
            density = sum(
                _apply_dense_gate(
                    _apply_dense_gate(density, op, (site,)), op.conj(), (site + n,)
                )
                for op in single
            )
        logical = code.conj().T @ density.reshape(1 << n, 1 << n) @ code
        success = np.trace(logical).real
        identity, x, y, z = [np.asarray(g.tensor) for g in tc.gates.pauli_gates]
        matrices = [[identity, z], [x, y]]
        paulis = [
            reduce(
                np.kron,
                [
                    matrices[(a >> bit) & 1][(b >> bit) & 1]
                    for bit in reversed(range(k))
                ],
            )
            for a in range(d)
            for b in range(d)
        ]
        expected = np.einsum("iab,ba->i", paulis, logical).real / success
        transfer = np.array(
            [[p, 1 - p, np.sqrt(1 - p) * np.cos(angle), np.sqrt(1 - p) * np.sin(angle)]]
        )
        actual = np.asarray(
            logical_pauli_sums(channel_paths(clifford, k), transfer, d * d)
        )[0]
        np.testing.assert_allclose(actual[0] / ancillas, success, atol=2e-12, rtol=0)
        np.testing.assert_allclose(actual / actual[0], expected, atol=2e-12, rtol=0)
        diagonal = logical_pauli_sums(
            channel_paths(clifford, k, diagonal=True), transfer, d
        )
        np.testing.assert_allclose(diagonal[0], actual[:d], atol=2e-12, rtol=0)
        pure = code.conj().T @ reduce(np.kron, [rz] * n) @ initial
        np.testing.assert_allclose(
            transversal_z_amplitudes(clifford, k, np.array([angle]))[0],
            pure,
            atol=2e-12,
            rtol=0,
        )
