"""Exact causal tree for a kicked Ising influence calculation."""

import numpy as np
import tensorcircuit as tc

from tencirlab.influence import tree_influence_z


def test_tree_influence_z():
    # For four kicks the root depends only on vertices up to distance three.
    edges = [(0, i) for i in (1, 2, 3)] + [(i, i + 3) for i in (1, 2, 3)]
    edges.extend((4 + i // 2, 7 + i) for i in range(6))
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        single = tc.gates.rx_gate(theta=0.82).tensor
        zz = tc.gates.rzz_gate(theta=-np.pi / 2).tensor
        expected = [1.0]
        state = None
        for _ in range(4):
            circuit = tc.Circuit(13, inputs=state)
            for i in range(13):
                circuit.apply_general_gate(tc.gates.rx_gate(theta=0.82), i)
            for i, j in edges:
                circuit.apply_general_gate(tc.gates.rzz_gate(theta=-np.pi / 2), i, j)
            state = circuit.state()
            p = np.abs(np.asarray(state).reshape(2, -1)) ** 2
            expected.append(p[0].sum() - p[1].sum())
        np.testing.assert_allclose(
            tree_influence_z(single, zz, 4, 8), expected, atol=1e-11, rtol=0
        )
