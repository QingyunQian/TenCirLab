"""Check simple update on trees against exact circuits."""

import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab.simple_update import _prepare, graph_magnetization


def _exact_tree(start, layers, ry_angle, rzz_angle, periods):
    n = len(start)
    state = start[0]
    for spinor in start[1:]:
        state = jnp.kron(state, spinor)
    exact = []
    for step in range(periods + 1):
        if step:
            circuit = tc.Circuit(n, inputs=state)
            for i in range(n):
                circuit.apply_general_gate(tc.gates.ry_gate(theta=ry_angle), i)
            for layer in layers:
                for i, j in layer:
                    circuit.apply_general_gate(tc.gates.rzz_gate(theta=rzz_angle), i, j)
            state = circuit.state()
        prob = jnp.abs(state.reshape((2,) * n)) ** 2
        exact.append([2 * jnp.take(prob, 0, axis=i).sum() - 1 for i in range(n)])
    return exact


def test_tree_magnetization():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        layers = [[(0, 1), (3, 4)], [(1, 2)], [(1, 3)]]
        start = jnp.eye(2, dtype=complex)[jnp.array([1, 0, 0, 1, 0])]
        single = tc.gates.ry_gate(theta=1.1).tensor
        gate = tc.gates.rzz_gate(theta=-0.91).tensor
        values = graph_magnetization(start, layers, single, gate, 4, 5)
        exact = _exact_tree(start, layers, 1.1, -0.91, 5)
        np.testing.assert_allclose(values, exact, atol=1e-11, rtol=0)


def test_degree_bucketing_and_adjacent_degree_three_tree():
    """Degree buckets avoid padded legs and handle (3, 3) and (0,) sites."""
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        # Two adjacent degree-3 hubs (1, 2), four leaves (0, 3, 4, 5), isolated site 6.
        layers = [[(0, 1), (2, 4)], [(1, 3), (2, 5)], [(1, 2)]]
        degrees, bucket_sites, _, _, _ = _prepare(7, layers)
        assert degrees == (0, 1, 3)
        assert [len(b) for b in bucket_sites] == [1, 4, 2]
        start = jnp.eye(2, dtype=complex)[jnp.array([1, 0, 1, 0, 1, 0, 1])]
        single = tc.gates.ry_gate(theta=0.85).tensor
        gate = tc.gates.rzz_gate(theta=-0.73).tensor
        values = graph_magnetization(start, layers, single, gate, 8, 4)
        exact = _exact_tree(start, layers, 0.85, -0.73, 4)
        np.testing.assert_allclose(values, exact, atol=1e-11, rtol=0)
