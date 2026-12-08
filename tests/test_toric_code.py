"""Checks on toric-code syndrome maps, field MPOs and independent edge noise."""

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from tensorcircuit import tnalg

from tencirlab.toric_code import (
    sample_toric_edge_errors,
    toric_qcnn_readouts,
    toric_syndrome_mpo,
    toric_syndromes,
    toric_window_syndromes,
)


def test_syndromes_agree_with_circuit_pauli_measurements():
    size = 2
    sites = 2 * size**2

    def edge(x, y, direction):
        return 2 * ((x % size) * size + y % size) + direction

    faces = []
    stars = []
    for x, y in np.ndindex(size, size):
        faces.append(
            [edge(x, y, 0), edge(x, y + 1, 0), edge(x, y, 1), edge(x + 1, y, 1)]
        )
        stars.append(
            [edge(x, y, 0), edge(x - 1, y, 0), edge(x, y, 1), edge(x, y - 1, 1)]
        )
    masks = [sum(1 << (sites - 1 - e) for e in group) for group in faces[:-1]]
    orbit = [0]
    for mask in masks:
        orbit.extend([value ^ mask for value in orbit])
    vector = np.zeros(1 << sites, dtype=complex)
    vector[orbit] = len(orbit) ** -0.5
    errors = np.array([0, 3, 5])
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        circuit = tc.Circuit(sites, inputs=vector)
        pauli_y = jnp.array([[0, -1j], [1j, 0]])
        for site in errors:
            circuit.apply_general_gate(tc.gates.any_gate(pauli_y), int(site))
        measured = [
            (circuit.expectation_ps(x=face), circuit.expectation_ps(z=star))
            for face, star in zip(faces, stars)
        ]
    mask = np.zeros(sites, dtype=bool)
    mask[errors] = True
    syndromes = toric_syndromes(mask.reshape((size, size, 2)))
    signs = 1 - 2 * np.asarray(syndromes, dtype=int)
    np.testing.assert_allclose(
        np.asarray(measured).reshape(signs.shape), signs, atol=1e-12
    )


def test_mpo_coefficients_on_product_states():
    width, length = 3, 3
    coupling = 0.6
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        for y_field, checks, terms in ((False, 9, 15), (True, 18, 12)):
            spec, build = toric_syndrome_mpo(length, width, y_field=y_field)
            state_spec = tnalg.MPSSpec.dense(spec.physical_dims, chi=1)
            nsites = state_spec.nsites
            zero, _ = tnalg.product_state(
                (0,) * nsites, spec=state_spec, dtype=jnp.float64
            )
            plus_tensor = np.full((1, 2, 1), 1 / np.sqrt(2))
            plus, _ = tnalg.as_mps((plus_tensor,) * nsites, spec=state_spec)
            hamiltonian = build(jnp.array([-1.0, -coupling]))
            energies = [tnalg.expectation(state, hamiltonian) for state in (zero, plus)]
            np.testing.assert_allclose(
                energies, [-checks, -coupling * terms], atol=1e-11
            )


def test_window_syndrome_transpose_is_column_reflection():
    length = width = 3
    sites = 2 * length * width
    errors = jnp.eye(sites, dtype=bool).reshape(sites, length, width, 2)
    incidence = np.asarray(toric_window_syndromes(errors)[..., ::-1])
    incidence = incidence.reshape(sites, sites).T
    reverse = np.arange(sites).reshape(length, width, 2)[::-1].ravel()
    np.testing.assert_array_equal(incidence.T, incidence[np.ix_(reverse, reverse)])


def dense_mpo(mpo):
    cores = tnalg.to_tn_mpo(mpo).tensors
    rows = np.asarray(cores[0][0])
    for core in cores[1:]:
        rows = np.moveaxis(np.tensordot(rows, core, axes=([0], [0])), -3, 0)
    axes = tuple(range(0, rows.ndim - 1, 2)) + tuple(range(1, rows.ndim - 1, 2))
    size = 1 << len(cores)
    return rows[0].transpose(axes).reshape(size, size)


def test_window_mpo_has_exact_y_field_duality():
    length = width = 2
    sites = 2 * length * width
    size = 1 << sites
    place = 1 << np.arange(sites - 1, -1, -1)
    keys = (np.arange(size)[:, None] & place) != 0
    checks = toric_window_syndromes(keys.reshape(size, length, width, 2))
    # The Hadamards act after mapping to (vertex, plaquette) and reflecting x.
    perm = np.asarray(checks[:, ::-1, :, ::-1]).reshape(size, sites) @ place
    np.testing.assert_array_equal(np.sort(perm), np.arange(size))
    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    transform = np.ones((1, 1))
    for _ in range(sites):
        transform = np.kron(transform, hadamard)
    transform = transform[:, perm]
    h = 0.73
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        _, build = toric_syndrome_mpo(length, width, y_field=True, self_dual=True)
        lhs = transform @ dense_mpo(build(jnp.array([-1.0, -h]))) @ transform.T
        rhs = h * dense_mpo(build(jnp.array([-1.0, -1.0 / h])))
    np.testing.assert_allclose(lhs, rhs, atol=2e-12, rtol=0)


def test_sparse_noise_sampler_preserves_the_unpooled_bernoulli_mean():
    # This seed includes a zero float32 uniform draw in the first block.
    rate = jnp.float32(0.0665)
    draw = jax.jit(
        lambda key: toric_syndromes(sample_toric_edge_errors(key, rate, 243))
    )
    bits = draw(jax.random.key(189))
    np.testing.assert_allclose(
        1 - 2 * bits[..., 0].mean(), (1 - 2 * rate) ** 4, atol=0.012
    )


def test_toric_qcnn_corrects_single_edge_errors():
    size = 6
    errors = jnp.eye(2 * size**2, dtype=bool).reshape(-1, size, size, 2)
    syndromes = toric_syndromes(errors)
    expected = np.tile([1 - 4 / size**2, 1], (errors.shape[0], 1))
    for correlated in (False, True):
        readouts = toric_qcnn_readouts(syndromes, 1, correlated=correlated)
        np.testing.assert_allclose(readouts, expected, atol=2e-7, rtol=0)


def test_toric_qcnn_selects_cylinder_bulk_targets():
    for length, width, correlated in ((27, 9, False), (18, 6, True)):
        ends = jnp.zeros((1, length, width, 2), dtype=bool)
        ends = ends.at[:, jnp.array([0, length - 1])].set(True)
        readouts = toric_qcnn_readouts(
            ends,
            2,
            correlated=correlated,
            open_cylinder=True,
            x_offset=length // 2,
            edge_margin=1,
        )
        np.testing.assert_array_equal(readouts, np.ones((1, 3)))
