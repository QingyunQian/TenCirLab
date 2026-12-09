"""Born probabilities for canonical MPSs in fixed and shot-dependent local bases."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tensorcircuit as tc

from tencirlab import mps_sampling


def test_mps_samples_match_born_probabilities():
    tc.set_backend("jax")
    state = np.array([0, 0.5j, np.sqrt(0.75), 0], dtype=np.complex64)
    mps = tc.MPSCircuit(2, wavefunction=jnp.asarray(state))
    counts = np.asarray(
        mps_sampling.sample_mps(tuple(mps.get_tensors()), jax.random.key(2), 8192)
    ) @ np.array([2, 1])
    np.testing.assert_allclose(
        np.bincount(counts, minlength=4) / len(counts), abs(state) ** 2, atol=0.02
    )


def test_qutrit_mps_block_uses_the_supplied_uniforms():
    tc.set_backend("jax")
    state = jnp.zeros(9, dtype=jnp.complex64).at[2].set(0.5j).at[7].set(np.sqrt(0.75))
    mps = tc.MPSCircuit(2, dim=3, wavefunction=state)
    uniforms = jnp.array([[0.1, 0.3], [0.4, 0.9], [0.95, 0.1]])
    measured = jax.jit(mps_sampling.sample_mps_block)(
        tuple(mps.get_tensors()), uniforms
    )
    np.testing.assert_allclose(measured, [[0, 2], [2, 1], [2, 1]])


@pytest.mark.parametrize("dim", [2, 3])
def test_per_shot_local_bases_match_dense_born_rule(dim):
    rng = np.random.default_rng(91)
    state = rng.normal(size=dim**2) + 1j * rng.normal(size=dim**2)
    state /= np.linalg.norm(state)
    rotation, _ = np.linalg.qr(
        rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    )
    bank = np.stack([np.eye(dim), rotation])
    shots = 24019
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        mps = tc.MPSCircuit(2, dim=dim, wavefunction=jnp.asarray(state))
        bases, samples = mps_sampling.sample_mps_local_bases(
            tuple(mps.get_tensors()),
            jnp.asarray(bank),
            jax.random.key(31),
            shots,
            block_size=512,
        )
    assert bases.shape == samples.shape == (shots, 2)
    basis_ids = np.asarray(bases) @ np.array([2, 1])
    outcomes = np.asarray(samples) @ np.array([dim, 1])
    for a, left in enumerate(bank):
        for b, right in enumerate(bank):
            selected = outcomes[basis_ids == 2 * a + b]
            np.testing.assert_allclose(len(selected) / shots, 0.25, atol=0.015)
            exact = abs(np.kron(left, right) @ state) ** 2
            measured = np.bincount(selected, minlength=dim**2) / len(selected)
            np.testing.assert_allclose(measured, exact, atol=0.025)


def test_float32_roundoff_cannot_select_an_empty_outcome():
    # This seed draws 1 - 2**-23 at site zero, above its rounded occupied mass.
    amplitudes = np.array([0.3, 6.1], dtype=np.float32)
    amplitudes /= np.linalg.norm(amplitudes)
    first = jnp.pad(jnp.diag(amplitudes), ((0, 1), (0, 0)))[None, :, :]
    last = jnp.eye(3, dtype=first.dtype)[jnp.array([0, 2]), :, None]
    identity = jnp.eye(3, dtype=first.dtype)[None]
    _, samples = mps_sampling.sample_mps_local_bases(
        (first, last),
        identity,
        jax.random.key(123705, impl="threefry2x32"),
        1,
        block_size=1,
    )
    # The second site also checks the bond vector after the selected outcome.
    assert tuple(np.asarray(samples[0])) in {(0, 0), (1, 2)}


def test_outcome_and_basis_indices_above_255():
    dim = 257
    site = jnp.zeros((1, dim, 1), dtype=jnp.float32).at[0, -1, 0].set(1)
    _, outcomes = mps_sampling.sample_mps_local_bases(
        (site,),
        jnp.eye(dim, dtype=site.dtype)[None],
        jax.random.key(1),
        3,
        block_size=2,
    )
    np.testing.assert_array_equal(outcomes, np.full((3, 1), 256))
    with tc.runtime_backend("jax"):
        fixed = mps_sampling.sample_mps((site,), jax.random.key(2), 3, block_size=2)
    np.testing.assert_array_equal(fixed, outcomes)
    bank = jnp.ones((257, 1, 1), dtype=site.dtype)
    bases, _ = mps_sampling.sample_mps_local_bases(
        (site[:, -1:, :],), bank, jax.random.key(1), 2048, block_size=256
    )
    assert np.max(bases) == 256
