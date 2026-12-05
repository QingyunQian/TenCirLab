"""Check physical measurement branches, feedforward, and discrete IQP synthesis."""

from math import comb

import numpy as np
import tensorcircuit as tc

import grid_paths as grid
from iqp_models import local_diagonal_gates
from tencirlab.iqp import (
    iqp_probabilities,
    parity_masks,
    routed_phase_terms,
    z_architectures,
)


def bitstrings(n):
    return (np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1


def verify_round(state, order, layers):
    """Resolve every physical X measurement before applying its output Pauli frame."""
    n, a = len(order), len(order) - 1
    logical, anc = grid.effective_cx(order, layers)
    circuit = tc.Circuit(n + a, inputs=np.kron(state, np.eye(1, 1 << a)[0]))
    for layer in layers:
        for i, j in layer:
            circuit.cnot(i, j)  # pylint: disable=no-member
    for j in range(a):
        circuit.h(n + j)  # pylint: disable=no-member
    branches = np.asarray(circuit.state()).reshape(1 << n, 1 << a)
    ideal = tc.Circuit(n, inputs=state)
    for i, j in logical:
        ideal.cnot(i, j)  # pylint: disable=no-member
    expected = np.asarray(ideal.state())
    inverse = z_architectures(n, [logical])[0]
    copies = (np.array(anc)[:, None] >> np.arange(n)) & 1
    frame = (copies @ inverse) % 2
    signs = 1 - 2 * ((bitstrings(n) @ frame.T @ bitstrings(a).T) % 2)
    np.testing.assert_allclose(
        (np.abs(branches) ** 2).sum(axis=0), 2.0 ** (-a), rtol=0, atol=2e-12
    )
    corrected = branches * signs * np.sqrt(1 << a)
    np.testing.assert_allclose(
        corrected,
        np.broadcast_to(expected[:, None], branches.shape),
        rtol=0,
        atol=2e-12,
    )
    return logical, corrected[:, -1]


def verify_protocol():
    n, side = 5, 3
    rng = np.random.default_rng(9102)
    state = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    state /= np.linalg.norm(state)
    order = list(range(n))
    layers = (
        [(i, n + i) for i in range(n - 1)],
        [(n + i, i + 1) for i in range(n - 1)],
    )
    logical, _ = verify_round(state, order, layers)
    inverse = z_architectures(n, [logical])[0]
    np.testing.assert_array_equal(inverse, np.tri(n, dtype=bool))
    np.testing.assert_array_equal(
        inverse[:-1].T, np.triu(np.ones((n, n - 1), dtype=bool))
    )

    angles = rng.uniform(0, 2 * np.pi, size=(3, n))
    state = np.ones(1 << n, dtype=complex) / np.sqrt(1 << n)
    blocks = []
    for epoch in range(3):
        phases = (1 - 2 * bitstrings(n)) @ angles[epoch]
        state = state * np.exp(1j * phases)
        if epoch == 2:
            break
        gates = []
        for _ in range(2):
            path = grid.hamiltonian_path(side, rng, 32)
            for direction in (path, path[::-1]):
                order, layers = grid.physical_round(direction, side, rng)
                physical = np.r_[sorted(direction[::2]), direction[1::2]]
                for layer in layers:
                    flat = [q for pair in layer for q in pair]
                    assert len(set(flat)) == len(flat)
                    for i, j in layer:
                        coords = np.array(np.divmod(physical[[i, j]], side))
                        assert np.abs(coords[:, 0] - coords[:, 1]).sum() == 1
                cx, state = verify_round(state, order, layers)
                gates.extend(cx)
        blocks.append(gates)
    final = tc.Circuit(n, inputs=state)
    for j in range(n):
        final.h(j)  # pylint: disable=no-member
    masks = np.concatenate([parity_masks(a) for a in z_architectures(n, blocks)])
    fast = iqp_probabilities(n, masks, angles.ravel())
    np.testing.assert_allclose(
        fast, np.abs(np.asarray(final.state())) ** 2, rtol=0, atol=2e-12
    )
    print("All 16 branches agree. Full TCNG and IQP output probabilities agree.")


def verify_routing():
    for side in (4, 6, 7):
        sites = np.arange(side * side)
        if side % 2 == 0:
            sites = np.delete(sites, side * (side - 1))
        y, x = np.divmod(sites, side)
        systems = sites[(x + y) % 2 == 0]
        auxiliaries = sites[(x + y) % 2 == 1]
        for seed in range(8):
            path = grid.hamiltonian_path(side, np.random.default_rng(seed), 128)
            np.testing.assert_array_equal(np.sort(path[::2]), systems)
            np.testing.assert_array_equal(np.sort(path[1::2]), auxiliaries)
            y, x = np.divmod(path, side)
            np.testing.assert_array_equal(np.abs(np.diff(y)) + np.abs(np.diff(x)), 1)
    n = 6
    operations = local_diagonal_gates(n, np.random.default_rng(73))
    circuit = tc.Circuit(n)
    for q in range(n):
        circuit.h(q)  # pylint: disable=no-member
    for gate, a, b, theta in operations:
        if gate == "cp":
            circuit.cphase(a, b, theta=theta)  # pylint: disable=no-member
        elif gate == "swap":
            circuit.swap(a, b)  # pylint: disable=no-member
        else:
            circuit.rz(a, theta=-2 * theta)  # pylint: disable=no-member
    for q in range(n):
        circuit.h(q)  # pylint: disable=no-member
    masks, angles = routed_phase_terms(n, operations)
    np.testing.assert_allclose(
        iqp_probabilities(n, masks, angles),
        np.abs(np.asarray(circuit.state())) ** 2,
        rtol=0,
        atol=2e-12,
    )
    print("Hamiltonian paths and the routed controlled-phase comparator agree.")


def verify_synthesis():
    """The projector expansion of a quantized long Z rotation stops at degree k."""
    n = 7
    weights = bitstrings(n).sum(axis=1)
    for k in (1, 2, 3):
        for ell in range(1, 2**k):
            theta = ell * np.pi / (2**k)
            truncated = np.array(
                [
                    sum((-2) ** j * comb(int(w), j) for j in range(k + 1))
                    for w in weights
                ]
            )
            np.testing.assert_allclose(
                np.exp(1j * theta * truncated),
                np.exp(1j * theta * (-1.0) ** weights),
                rtol=0,
                atol=2e-12,
            )
    print("All 128 computational basis states agree for the k=1,2,3 synthesis.")


if __name__ == "__main__":
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    verify_protocol()
    verify_routing()
    verify_synthesis()
