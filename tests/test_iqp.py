"""Check Clifford propagation and Walsh IQP probabilities against physical gates."""

import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab.iqp import (
    effective_cx,
    gf2_rank,
    iqp_collision,
    iqp_probabilities,
    parity_masks,
    routed_phase_terms,
    z_architectures,
)


def test_phases_between_noncommuting_cx_blocks():
    blocks = [[(2, 0), (0, 1)], [(1, 2), (0, 2)]]
    angles = np.random.default_rng(352).normal(size=(3, 3))
    architectures = z_architectures(3, blocks)
    masks = parity_masks(np.concatenate(architectures))
    measured = iqp_probabilities(
        3, jnp.asarray(masks), jnp.asarray(angles.ravel(), dtype=jnp.float32)
    )
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"):
        circuit = tc.Circuit(3)
        for j in range(3):
            circuit.h(j)  # pylint: disable=no-member
        for layer, angles_j in enumerate(angles):
            for j, angle in enumerate(angles_j):
                circuit.rz(j, theta=-2 * angle)  # pylint: disable=no-member
            if layer < len(blocks):
                for a, b in blocks[layer]:
                    circuit.cnot(a, b)  # pylint: disable=no-member
        for j in range(3):
            circuit.h(j)  # pylint: disable=no-member
        expected = np.abs(np.asarray(circuit.state())) ** 2
    np.testing.assert_allclose(measured, expected, atol=1e-6)


def test_repeated_masks_and_uniform_phase():
    masks = jnp.array([0, 3, 3, 1])
    angles = jnp.array([0.83, 0.41, -0.41, np.pi / 4], dtype=jnp.float32)
    np.testing.assert_allclose(
        iqp_probabilities(2, masks, angles), [0.5, 0.5, 0, 0], atol=1e-6
    )


def test_routed_controlled_phase():
    operations = [("cp", 0, 1, np.pi), ("swap", 1, 2, 0.0)]
    masks, angles = routed_phase_terms(3, operations)
    expected = np.zeros(8)
    expected[[0, 1, 4, 5]] = 0.25
    np.testing.assert_allclose(iqp_probabilities(3, masks, angles), expected, atol=1e-6)


def test_iqp_collision():
    blocks = [[(2, 0), (0, 1)], [(1, 2), (0, 2)]]
    angles = jnp.asarray(
        np.random.default_rng(352).normal(size=(3, 3)).ravel(), dtype=jnp.float32
    )
    masks = jnp.asarray(parity_masks(np.concatenate(z_architectures(3, blocks))))
    p = iqp_probabilities(3, masks, angles)
    expected = np.array([float(jnp.sum(p)), float(jnp.vdot(p, p))])
    np.testing.assert_allclose(iqp_collision(3, masks, angles), expected, atol=1e-6)
    np.testing.assert_allclose(expected[0], 1.0, atol=1e-6)


def test_gf2_rank():
    assert gf2_rank(np.zeros((4, 10), dtype=np.uint8)) == 0
    assert gf2_rank(np.eye(5, dtype=bool)) == 5
    rng = np.random.default_rng(71)
    basis = rng.integers(0, 2, size=(4, 70), dtype=np.uint8)
    basis[:, :4] = np.eye(4, dtype=np.uint8)
    dependent = np.vstack([basis, basis[0] ^ basis[2], basis[1] ^ basis[3]])
    assert gf2_rank(dependent) == 4


def test_effective_cx():
    n, a = 4, 3
    order = [2, 0, 3, 1]
    layers = (
        [(order[i], n + i) for i in range(a)],
        [(n + i, order[i + 1]) for i in range(a)],
    )
    logical, anc_masks = effective_cx(order, layers, a)
    assert anc_masks == [1 << order[i] for i in range(a)]
    rng = np.random.default_rng(19)
    state = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    state /= np.linalg.norm(state)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"):
        ideal = tc.Circuit(n, inputs=state)
        for c, t in logical:
            ideal.cnot(c, t)  # pylint: disable=no-member
        direct = tc.Circuit(n + a, inputs=np.kron(state, np.eye(1, 1 << a)[0]))
        for layer in layers:
            for c, t in layer:
                direct.cnot(c, t)  # pylint: disable=no-member
        for j in range(a):
            direct.h(n + j)  # pylint: disable=no-member
        # All-zero X outcome has zero Pauli-frame correction; normalize by 2**(a/2).
        branch0 = np.asarray(direct.state()).reshape(1 << n, 1 << a)[:, 0] * np.sqrt(
            1 << a
        )
        np.testing.assert_allclose(branch0, np.asarray(ideal.state()), atol=1e-6)

    tri_layers = ([(0, 1), (1, 2), (0, 2)],)
    tri_gates, no_anc = effective_cx([0, 1, 2], tri_layers)
    assert not no_anc
    assert z_architectures(3, [tri_gates])[0].tolist() == (
        z_architectures(3, list(tri_layers))[0].tolist()
    )
