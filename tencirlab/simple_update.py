"""Simple-update dynamics on edge-coloured spin networks of degree up to three."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def _pair(a, b, singular, gate):
    """Both sites include their incident spectra. Remove one shared copy."""
    chi = singular.size
    # Compress the two spectator legs on the larger site before the SVD.
    q, r = jnp.linalg.qr(b.reshape(chi * chi, 2 * chi))
    inv = jnp.where(singular > 1e-12, 1 / singular, 0)
    theta = jnp.einsum("lsi,rti->lsrt", a * inv, r.reshape(-1, 2, chi))
    theta = jnp.einsum("lsrt,uvst->lurv", theta, gate)
    u, s, vh = jnp.linalg.svd(theta.reshape(chi * 2, -1), full_matrices=False)
    s = s[:chi] / jnp.linalg.norm(s[:chi])
    a = (u[:, :chi] * s).reshape(chi, 2, chi)
    b = q @ vh[:chi].T.reshape(q.shape[1], 2 * chi)
    return a, b.reshape(chi, chi, 2, chi) * s, s


def _matching(state, weights, gate, layer, links):
    left, right, reverse = links
    sites = jnp.moveaxis(state, 1 + layer, -1)
    a, b = sites[left], sites[right]
    # The degree-two endpoint has a dummy leg in either spectator slot.
    swap = reverse[:, None, None, None]
    a = jnp.where(swap, a[:, 0, :], a[:, :, 0])
    a, b, new = jax.vmap(_pair, in_axes=(0, 0, 0, None))(a, b, weights, gate)
    a = jnp.zeros_like(b).at[:, :, 0].set(a)
    a = jnp.where(swap[..., None], a.swapaxes(1, 2), a)
    sites = sites.at[left].set(a).at[right].set(b)
    return jnp.moveaxis(sites, -1, 1 + layer), new


def graph_magnetization(
    start: jax.Array,
    layers: list[list[tuple[int, int]]],
    single: jax.Array,
    gate: jax.Array,
    chi: int,
    periods: int,
) -> jax.Array:
    """
    Return local Z at steps 0 through periods from normalized product spinors.

    Each step applies a common single-site gate then a swap-symmetric two-qubit
    gate on each bond in layer order. Use three disjoint-bond matchings with
    at least one endpoint of degree at most two on each bond. Each matching
    owns one virtual leg per site. Keep up to chi Schmidt values on each edge.
    The product environment used for truncation and readout is approximate on
    loops. On trees it is exact in the absence of truncation.
    """
    mask = np.zeros((len(start), 3), bool)
    for color, pairs in enumerate(layers):
        mask[np.asarray(pairs, dtype=int).ravel(), color] = True
    degree = mask.sum(1)
    links = []
    for color, pairs in enumerate(layers):
        i, j = np.asarray(pairs, dtype=int).reshape(-1, 2).T
        left = np.where(degree[i] > 2, j, i)
        right = i + j - left
        reverse = mask[left, 1 if color == 2 else 2]
        links.append(tuple(jnp.asarray(a) for a in (left, right, reverse)))
    return _run(start, links, single, gate.reshape(2, 2, 2, 2), chi, periods)


def _measure(tensors):
    prob = (jnp.abs(tensors) ** 2).sum((1, 2, 3))
    return (prob[:, 0] - prob[:, 1]) / prob.sum(-1)


@partial(jax.jit, static_argnames=("chi", "periods"))
def _run(start, links, single, gate, chi, periods):
    dtype = jnp.result_type(start, single, gate)
    initial = jnp.zeros((len(start), chi, chi, chi, 2), dtype).at[:, 0, 0, 0].set(start)
    spectra = tuple(
        jnp.zeros((len(left), chi), initial.real.dtype).at[:, 0].set(1)
        for left, _, _ in links
    )

    def step(carry, _):
        state, weights = carry
        state = jnp.einsum("ij,nabcj->nabci", single, state)
        values = []
        for layer, group in enumerate(links):
            state, s = _matching(state, weights[layer], gate, layer, group)
            values.append(s)
        return (state, tuple(values)), _measure(state)

    _, rows = jax.lax.scan(step, (initial, spectra), None, periods)
    return jnp.vstack([_measure(initial), rows])
