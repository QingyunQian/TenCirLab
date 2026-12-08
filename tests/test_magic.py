"""Robustness of stabilizer extensions and a two-qubit magic product."""

import numpy as np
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
