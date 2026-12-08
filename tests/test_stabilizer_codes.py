"""Independent dense-circuit checks of postselected Clifford code observables."""

from functools import reduce

import numpy as np
from stim import Tableau  # pylint: disable=no-name-in-module
import tensorcircuit as tc

from tencirlab.stabilizer_codes import (
    channel_paths,
    logical_pauli_sums,
    transversal_z_amplitudes,
)


def test_zero_syndrome_with_rotated_damping():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        c = tc.StabilizerCircuit(3)
        gates = [
            ("H", (0,)),
            ("H", (2,)),
            ("CX", (0, 1)),
            ("S", (1,)),
            ("CX", (2, 0)),
            ("S", (0,)),
            ("H", (1,)),
        ]
        for name, sites in gates:
            c.tableau_gate(*sites, tableau=Tableau.from_named_gate(name))
        unitary = c.current_tableau().to_unitary_matrix(endian="big").astype(complex)
        code = unitary[:, ::2]
        p, angle = 0.37, 0.83
        rz = np.asarray(tc.gates.rz_gate(theta=angle).tensor)
        single = [
            rz @ np.asarray(g.tensor)
            for g in tc.channels.amplitudedampingchannel(p, 1.0)[:2]
        ]
        dm = tc.DMCircuit(3, inputs=unitary[:, 0])
        for site in range(3):
            dm.apply_general_kraus(single, site)
        logical = code.conj().T @ np.asarray(dm.densitymatrix()) @ code
        identity, x, y, z = [np.asarray(g.tensor) for g in tc.gates.pauli_gates]
        matrices = [[identity, z], [x, y]]
        paulis = [
            np.kron(matrices[(a >> 1) & 1][(b >> 1) & 1], matrices[a & 1][b & 1])
            for a in range(4)
            for b in range(4)
        ]
        expected = 2 * np.einsum("iab,ba->i", paulis, logical).real
        transfer = np.array(
            [[p, 1 - p, np.sqrt(1 - p) * np.cos(angle), np.sqrt(1 - p) * np.sin(angle)]]
        )
        actual = logical_pauli_sums(channel_paths(c, 2), transfer, 16)
        np.testing.assert_allclose(actual[0], expected, atol=2e-7)
        diagonal = logical_pauli_sums(channel_paths(c, 2, diagonal=True), transfer, 4)
        np.testing.assert_allclose(diagonal[0], expected[:4], atol=2e-7)
        pure = code.conj().T @ reduce(np.kron, [rz] * 3) @ unitary[:, 0]
        np.testing.assert_allclose(
            transversal_z_amplitudes(c, 2, np.array([angle]))[0], pure, atol=2e-7
        )
