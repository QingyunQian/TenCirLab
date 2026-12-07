"""Checks on the toric-code syndrome map, field MPO and pooling gates."""

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from tensorcircuit import tnalg

from tencirlab.toric_code import (
    toric_cylinder_syndromes,
    toric_syndrome_mpo,
    toric_syndromes,
)
from tencirlab.toric_qcnn import toric_noise_snapshots, toric_qcnn_readouts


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


def test_both_pooling_schemes_correct_all_single_errors():
    size = 6
    errors = jnp.eye(2 * size**2, dtype=bool).reshape(-1, size, size, 2)
    syndromes = toric_syndromes(errors)
    expected = np.tile([1 - 4 / size**2, 1], (errors.shape[0], 1))
    for correlated in (False, True):
        readouts = toric_qcnn_readouts(syndromes, 1, correlated=correlated)
        np.testing.assert_allclose(readouts, expected, atol=2e-7, rtol=0)


def test_infinite_y_field_readout_in_bulk_cylinder():
    for length, width, correlated in ((18, 9, False), (12, 6, True)):
        errors = jax.random.bernoulli(
            jax.random.key(74), 0.5, (512, length - 1, width, 2)
        )
        bits = toric_cylinder_syndromes(errors)
        values = toric_qcnn_readouts(bits, 2, correlated=correlated, open_cylinder=True)
        np.testing.assert_allclose(
            np.asarray(values).mean(axis=0), 0, atol=0.15, rtol=0
        )


def test_sparse_noise_sampler_preserves_the_unpooled_bernoulli_mean():
    # This seed includes a zero float32 uniform draw in the first block.
    rate = 0.0665
    values = toric_noise_snapshots(
        jax.random.key(189), jnp.float32(rate), 243, 0, 1, correlated=False
    )
    np.testing.assert_allclose(values[0, 0], (1 - 2 * rate) ** 4, atol=0.012)
