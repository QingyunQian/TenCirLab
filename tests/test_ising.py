"""Exact identities for the open-strip Gaussian transfer and cluster update."""

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab.ising import (
    ising_boundary_correlation,
    ising_measurement_correlations,
    sample_ising_spins,
    strip_edges,
    swendsen_wang_step,
)


def test_signed_strip_against_enumeration():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        size = 3
        atoms = size * (size - 1) + 2
        h, v = strip_edges(size)
        edges = jnp.concatenate((h.reshape(-1, 2), v.reshape(-1, 2)))
        bits = jnp.arange(1 << atoms)[:, None] >> jnp.arange(atoms)
        spins = 2 * (bits & 1) - 1
        factors = spins[:, edges[:, 0]] * spins[:, edges[:, 1]]
        k = jnp.sin(jnp.arange(edges.shape[0], dtype=jnp.float64)) + 0.16
        split = h.size // 2
        for project in (False, True):
            couplings = k.at[3].set(0.0) if project else k
            exact = jax.nn.softmax(factors @ couplings) @ (spins[:, -2] * spins[:, -1])
            transferred = ising_boundary_correlation(
                couplings[:split].reshape(h.shape[:-1]),
                couplings[split:].reshape(v.shape[:-1]),
                allow_zero=project,
            )
            np.testing.assert_allclose(transferred, exact, atol=1e-12, rtol=0)


def test_critical_self_dual_strip():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        d = 8
        beta = jnp.arcsinh(1.0) / 2
        observed = ising_boundary_correlation(
            jnp.full((d, d), beta), jnp.full((d - 1, d - 1), beta)
        )
        np.testing.assert_allclose(observed, np.sqrt(2) - 1, atol=1e-12, rtol=0)


def test_cluster_update_keeps_a_fully_connected_cluster_aligned():
    edges = jnp.stack((jnp.arange(7), jnp.arange(1, 8)), axis=1)
    start = jnp.ones(8, dtype=jnp.int8)
    key = jax.random.key(770)
    keys = jax.random.split(key, 24)
    samples = jax.vmap(swendsen_wang_step, in_axes=(0, None, None, None))(
        keys, start, edges, jnp.array(1.0)
    )
    np.testing.assert_array_equal(
        samples, np.broadcast_to(samples[:, :1], samples.shape)
    )
    np.testing.assert_array_equal(np.unique(samples), [-1, 1])


def test_ising_sampler_matches_exact_strip_correlation():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        beta = float(np.arcsinh(1.0) / 2)
        h, v = strip_edges(3)
        edges = jnp.concatenate((h.reshape(-1, 2), v.reshape(-1, 2)))
        nodes = 3 * 2 + 2
        spins = sample_ising_spins(
            jax.random.key(225),
            jnp.float64(beta),
            edges,
            nodes=nodes,
            chains=128,
            draws=32,
            burn=20,
            thin=3,
        )
        np.testing.assert_equal(spins.shape, (32, 128, nodes))
        chain_means = (spins[..., -2] * spins[..., -1]).mean(axis=0)
        stderr = float(chain_means.std(ddof=1) / np.sqrt(128))
        exact = float(
            ising_boundary_correlation(
                jnp.full(h.shape[:-1], beta), jnp.full(v.shape[:-1], beta)
            )
        )
        assert abs(float(chain_means.mean()) - exact) < 4.0 * stderr


def test_zero_strength_recovers_prior_boundary_correlation():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        h, v = strip_edges(2)
        teacher = jnp.array([[1, -1, 1, 1], [-1, 1, -1, -1]])
        beta = jnp.array(0.38)
        observed = ising_measurement_correlations(
            jax.random.key(17), teacher, h, v, beta, jnp.array(0.0)
        )
        correlation = ising_boundary_correlation(
            jnp.full(h.shape[:-1], beta), jnp.full(v.shape[:-1], beta)
        )
        np.testing.assert_allclose(
            observed, jnp.broadcast_to(correlation, (2,)), atol=1e-12
        )
