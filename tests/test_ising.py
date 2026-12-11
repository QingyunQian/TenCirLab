"""Exact identities for the open-stripe Gaussian transfer and cluster update."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tensorcircuit as tc

from tencirlab.ising import (
    ising_boundary_correlation,
    ising_measurement_observables,
    ising_sample_means,
    sample_ising_spins,
    stripe_edges,
    swendsen_wang_step,
)


def test_signed_strip_against_enumeration():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        size = 3
        atoms = size * (size - 1) + 2
        h, v = stripe_edges(size)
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


def test_critical_self_dual_stripe():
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


def test_ising_sampler_matches_the_two_spin_gibbs_correlation():
    beta = 0.44
    spins = sample_ising_spins(
        jax.random.key(225),
        jnp.asarray(beta),
        jnp.array([[0, 1]]),
        nodes=2,
        chains=256,
        draws=24,
        burn=8,
        thin=3,
    )
    np.testing.assert_equal(spins.shape, (24, 256, 2))
    correlation = (spins[..., 0] * spins[..., 1]).mean()
    np.testing.assert_allclose(correlation, np.tanh(beta), rtol=0, atol=0.04)


def test_zero_strength_recovers_prior_boundary_moments():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        h, v = stripe_edges(2)
        teacher = jnp.array([[1, -1, 1, 1], [-1, 1, -1, -1]])
        beta = jnp.array(0.38)
        observed = ising_measurement_observables(
            jax.random.key(17), teacher, h, v, beta, jnp.array(0.0)
        )
        correlation = ising_boundary_correlation(
            jnp.full(h.shape[:-1], beta), jnp.full(v.shape[:-1], beta)
        )
        prob = (1 + correlation) / 2
        entropy = -prob * jnp.log2(prob) - (1 - prob) * jnp.log2(1 - prob)
        expected = jnp.array([entropy, correlation, correlation**2, abs(correlation)])
        np.testing.assert_allclose(
            observed, np.broadcast_to(expected, (2, 4)), atol=1e-12
        )


@pytest.mark.parametrize(
    ("dtype", "impl", "iid", "chains", "batch"),
    [
        ("complex64", "threefry2x32", True, 3, 8),
        ("complex64", "rbg", False, 5, 3),
        ("complex128", "threefry2x32", False, 3, 8),
        ("complex128", "rbg", True, 5, 3),
    ],
)
def test_ising_sample_means_against_explicit_chains(dtype, impl, iid, chains, batch):
    with tc.runtime_backend("jax"), tc.runtime_dtype(dtype):
        nodes, draws, burn, thin = 5, 5, 2, 2
        beta = jnp.asarray(0.0 if iid else 0.37)
        edges = jnp.stack((jnp.arange(nodes - 1), jnp.arange(1, nodes)), axis=1)
        key = jax.random.key(221, impl=impl)
        rate = -jnp.expm1(-2 * beta)

        def measure(first, spins):
            # Record numbers also check draw-major placement across the last tile.
            records = first + jnp.arange(len(spins))
            return jnp.stack((spins[:, 0], spins[:, -1], records), axis=-1)

        actual = jax.jit(
            lambda k: ising_sample_means(
                k,
                beta,
                edges,
                measure,
                nodes=nodes,
                chains=chains,
                draws=draws,
                burn=burn,
                thin=thin,
                batch_size=batch,
                iid_prior=iid,
            )
        )(key)
        tile_size = min(chains, batch)
        block_draws = min(draws, batch // tile_size)
        tiles = []
        for tile, first in enumerate(range(0, chains, tile_size)):
            seed = key if tile_size == chains else jax.random.fold_in(key, tile)
            if iid:
                parts = [
                    jax.random.bernoulli(
                        jax.random.fold_in(seed, d),
                        0.5,
                        (block_draws, tile_size, nodes),
                    )
                    for d in range(0, draws, block_draws)
                ]
                samples = 2 * np.concatenate(parts)[:draws].astype(np.int8) - 1
            else:
                initial, seed = jax.random.split(seed)
                spins = (
                    2
                    * jax.random.bernoulli(initial, 0.5, (tile_size, nodes)).astype(
                        jnp.int8
                    )
                    - 1
                )
                retained = []
                for sweep in range(burn + thin * draws):
                    seed, steps = jax.random.split(seed)
                    spins = jnp.stack(
                        [
                            swendsen_wang_step(k, s, edges, rate)
                            for k, s in zip(jax.random.split(steps, tile_size), spins)
                        ]
                    )
                    if sweep >= burn and (sweep - burn + 1) % thin == 0:
                        retained.append(np.asarray(spins))
                samples = np.stack(retained)
            records = np.arange(draws)[:, None] * chains + first + np.arange(tile_size)
            tiles.append(
                np.stack((samples[..., 0], samples[..., -1], records), axis=-1).mean(0)
            )
        np.testing.assert_allclose(actual, np.concatenate(tiles)[:chains], atol=1e-6)
        assert actual.dtype == jnp.float32


@pytest.mark.parametrize(
    ("dtype", "impl", "tolerance"),
    [("complex64", "rbg", 3e-6), ("complex128", "threefry2x32", 1e-12)],
)
def test_measurement_fields_share_bond_noise(dtype, impl, tolerance):
    with tc.runtime_backend("jax"), tc.runtime_dtype(dtype):
        h, v = stripe_edges(3)
        spins = (
            2
            * jax.random.bernoulli(jax.random.key(18, impl=impl), 0.5, (5, 8)).astype(
                jnp.int8
            )
            - 1
        )
        key = jax.random.key(31, impl=impl)
        strengths, windows = jnp.array([0.30, 0.39, 0.7]), jnp.array([4, 1, 1])
        combined = ising_measurement_observables(
            key, spins, h, v, 0.37, strengths, window=windows
        )
        separate = [
            ising_measurement_observables(key, spins, h, v, 0.37, g, window=w)
            for g, w in zip(strengths, windows)
        ]
        np.testing.assert_allclose(combined, separate, atol=tolerance, rtol=0)
        assert combined.dtype == strengths.dtype
