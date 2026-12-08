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


@pytest.mark.parametrize("n", [4, 6, 8])
def test_zero_syndrome_with_rotated_damping(n):
    rng = np.random.default_rng([7391, n])
    k = n // 2
    d = 1 << k
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        clifford = tc.StabilizerCircuit(n)
        # Construct the dense encoder independently in complex128.
        dense = tc.Circuit(n)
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
                dense.apply_general_gate(tc.gates.any_gate(gates[name]), *sites)
        unitary = np.asarray(dense.matrix())
        code = unitary[:, :: 1 << (n - k)]
        p, angle = 0.37, 0.83
        rz = np.asarray(tc.gates.rz_gate(theta=angle).tensor)
        single = [
            rz @ np.asarray(g.tensor)
            for g in tc.channels.amplitudedampingchannel(p, 1.0)[:2]
        ]
        dm = tc.DMCircuit(n, inputs=unitary[:, 0])
        for site in range(n):
            dm.apply_general_kraus(single, site)
        logical = code.conj().T @ np.asarray(dm.densitymatrix()) @ code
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
        np.testing.assert_allclose(
            actual[0] / (1 << (n - k)), success, atol=2e-12, rtol=0
        )
        np.testing.assert_allclose(actual / actual[0], expected, atol=2e-12, rtol=0)
        diagonal = logical_pauli_sums(
            channel_paths(clifford, k, diagonal=True), transfer, d
        )
        np.testing.assert_allclose(diagonal[0], actual[:d], atol=2e-12, rtol=0)
        pure = code.conj().T @ reduce(np.kron, [rz] * n) @ unitary[:, 0]
        np.testing.assert_allclose(
            transversal_z_amplitudes(clifford, k, np.array([angle]))[0],
            pure,
            atol=2e-12,
            rtol=0,
        )
