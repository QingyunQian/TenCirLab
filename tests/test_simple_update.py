"""Check simple update on a tree with an exact circuit."""

import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab.simple_update import graph_magnetization


def test_tree_magnetization():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        layers = [[(0, 1), (3, 4)], [(1, 2)], [(1, 3)]]
        start = jnp.eye(2, dtype=complex)[jnp.array([1, 0, 0, 1, 0])]
        single = tc.gates.ry_gate(theta=1.1).tensor
        gate = tc.gates.rzz_gate(theta=-0.91).tensor
        values = graph_magnetization(start, layers, single, gate, 4, 5)
        state = jnp.einsum("a,b,c,d,e->abcde", *start).reshape(-1)
        exact = []
        for step in range(6):
            if step:
                circuit = tc.Circuit(5, inputs=state)
                for i in range(5):
                    circuit.apply_general_gate(tc.gates.ry_gate(theta=1.1), i)
                for layer in layers:
                    for i, j in layer:
                        circuit.apply_general_gate(tc.gates.rzz_gate(theta=-0.91), i, j)
                state = circuit.state()
            prob = jnp.abs(state.reshape((2,) * 5)) ** 2
            exact.append([2 * jnp.take(prob, 0, axis=i).sum() - 1 for i in range(5)])
        np.testing.assert_allclose(values, exact, atol=1e-11, rtol=0)
