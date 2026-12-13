"""Simple-update dynamics on edge-coloured spin networks."""

from collections import defaultdict
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np


def _pair(a, b, singular, gate):
    """Update a bond with its shared leg on axis -1 and physical spin on axis -2."""
    chi = singular.size
    spec_a, spec_b = a.shape[:-2], b.shape[:-2]
    la, lb = math.prod(spec_a), math.prod(spec_b)
    a2 = a.reshape(la, 2, chi)
    b2 = b.reshape(lb, 2, chi)
    inv = jnp.where(singular > 1e-12, 1 / singular, 0)
    qa = qb = None
    if la > 2 * chi:
        qa, ra = jnp.linalg.qr(a2.reshape(la, 2 * chi))
        a_eff = ra.reshape(-1, 2, chi)
    else:
        a_eff = a2
    if lb > 2 * chi and la > 1:
        qb, rb = jnp.linalg.qr(b2.reshape(lb, 2 * chi))
        b_eff = rb.reshape(-1, 2, chi)
    else:
        b_eff = b2
    theta = jnp.einsum("lsi,rti->lsrt", a_eff * inv, b_eff)
    theta = jnp.einsum("lsrt,uvst->lurv", theta, gate)
    ra_dim, rb_dim = a_eff.shape[0], b_eff.shape[0]
    u, s, vh = jnp.linalg.svd(
        theta.reshape(ra_dim * 2, rb_dim * 2), full_matrices=False
    )
    rank = min(chi, s.size)
    sk = s[:rank] / jnp.linalg.norm(s[:rank])
    a_core = (u[:, :rank] * sk).reshape(ra_dim, 2, rank)
    b_core = vh[:rank].T.reshape(rb_dim, 2, rank)
    if qa is not None:
        a_core = (qa @ a_core.reshape(ra_dim, 2 * rank)).reshape(la, 2, rank)
    if qb is not None:
        b_core = (qb @ b_core.reshape(rb_dim, 2 * rank)).reshape(lb, 2, rank)
    b_core = b_core * sk
    if rank < chi:
        s_out = jnp.zeros(chi, s.dtype).at[:rank].set(sk)
        a_out = jnp.zeros((la, 2, chi), a.dtype).at[:, :, :rank].set(a_core)
        b_out = jnp.zeros((lb, 2, chi), b.dtype).at[:, :, :rank].set(b_core)
    else:
        s_out, a_out, b_out = sk, a_core, b_core
    return a_out.reshape(*spec_a, 2, chi), b_out.reshape(*spec_b, 2, chi), s_out


def _scan_same(state, elem, *, axa, axb, gate):
    idx_a, idx_b, weight = elem
    sa = jnp.moveaxis(state[idx_a], axa, -1)
    sb = jnp.moveaxis(state[idx_b], axb, -1)
    ua, ub, new = _pair(sa, sb, weight, gate)
    state = state.at[idx_a].set(jnp.moveaxis(ua, -1, axa))
    state = state.at[idx_b].set(jnp.moveaxis(ub, -1, axb))
    return state, new


def _scan_diff(pair_states, elem, *, axa, axb, gate):
    sta, stb = pair_states
    idx_a, idx_b, weight = elem
    sa = jnp.moveaxis(sta[idx_a], axa, -1)
    sb = jnp.moveaxis(stb[idx_b], axb, -1)
    ua, ub, new = _pair(sa, sb, weight, gate)
    sta = sta.at[idx_a].set(jnp.moveaxis(ua, -1, axa))
    stb = stb.at[idx_b].set(jnp.moveaxis(ub, -1, axb))
    return (sta, stb), new


def _apply_group(states, degrees, meta, indices, weight, gate):
    ba, axa, bb, axb = meta
    ia, ib = indices
    if degrees[ba] < 3 and degrees[bb] < 3:
        sa = jnp.moveaxis(states[ba][ia], 1 + axa, -1)
        sb = jnp.moveaxis(states[bb][ib], 1 + axb, -1)
        ua, ub, new = jax.vmap(_pair, in_axes=(0, 0, 0, None))(sa, sb, weight, gate)
        states[ba] = states[ba].at[ia].set(jnp.moveaxis(ua, -1, 1 + axa))
        states[bb] = states[bb].at[ib].set(jnp.moveaxis(ub, -1, 1 + axb))
        return new
    if ba == bb:
        body = partial(_scan_same, axa=axa, axb=axb, gate=gate)
        states[ba], new = jax.lax.scan(body, states[ba], (ia, ib, weight))
        return new
    body = partial(_scan_diff, axa=axa, axb=axb, gate=gate)
    (states[ba], states[bb]), new = jax.lax.scan(
        body, (states[ba], states[bb]), (ia, ib, weight)
    )
    return new


def _prepare(n_sites, layers):
    incident = [[] for _ in range(n_sites)]
    for color, pairs in enumerate(layers):
        for i, j in pairs:
            incident[i].append(color)
            incident[j].append(color)
    degrees = tuple(sorted({len(inc) for inc in incident}))
    deg_to_bucket = {d: idx for idx, d in enumerate(degrees)}
    buckets = [
        np.array([v for v, inc in enumerate(incident) if len(inc) == d], dtype=int)
        for d in degrees
    ]
    local_pos = np.empty(n_sites, dtype=int)
    for sites in buckets:
        local_pos[sites] = np.arange(len(sites))
    inv_order = jnp.asarray(np.argsort(np.concatenate(buckets)))
    slot = [{c: ax for ax, c in enumerate(inc)} for inc in incident]

    plan_meta = []
    plan_idx = []
    for color, pairs in enumerate(layers):
        groups = defaultdict(list)
        for i, j in pairs:
            di, dj = len(incident[i]), len(incident[j])
            axi, axj = slot[i][color], slot[j][color]
            if (di, axi) > (dj, axj):
                i, j, di, dj, axi, axj = j, i, dj, di, axj, axi
            groups[(di, axi, dj, axj)].append((local_pos[i], local_pos[j]))
        layer_meta = []
        layer_idx = []
        for (di, axi, dj, axj), edges in sorted(groups.items()):
            ia, ib = np.asarray(edges, dtype=int).T
            layer_meta.append((deg_to_bucket[di], axi, deg_to_bucket[dj], axj))
            layer_idx.append((jnp.asarray(ia), jnp.asarray(ib)))
        plan_meta.append(tuple(layer_meta))
        plan_idx.append(tuple(layer_idx))
    bucket_sites = tuple(jnp.asarray(sites) for sites in buckets)
    return degrees, bucket_sites, inv_order, tuple(plan_meta), tuple(plan_idx)


def _measure(states, degrees, inv_order):
    probs = [
        (jnp.abs(state) ** 2).sum(axis=tuple(range(1, d + 1)))
        for state, d in zip(states, degrees)
    ]
    prob = jnp.concatenate(probs, axis=0)[inv_order]
    return (prob[:, 0] - prob[:, 1]) / prob.sum(-1)


@partial(jax.jit, static_argnames=("degrees", "plan_meta", "chi", "periods"))
def _run(
    start,
    bucket_sites,
    inv_order,
    plan_idx,
    single,
    gate,
    degrees,
    plan_meta,
    chi,
    periods,
):
    dtype = jnp.result_type(start, single, gate)
    states = tuple(
        jnp.zeros((len(sites), *(chi,) * d, 2), dtype)
        .at[(slice(None),) + (0,) * d]
        .set(start[sites])
        for d, sites in zip(degrees, bucket_sites)
    )
    spectra = tuple(
        tuple(
            jnp.zeros((len(ia), chi), states[0].real.dtype).at[:, 0].set(1)
            for ia, _ in layer_idx
        )
        for layer_idx in plan_idx
    )

    def step(carry, _):
        st, weights = carry
        st_list = [jnp.einsum("ij,...j->...i", single, s) for s in st]
        new_weights = []
        for layer_meta, layer_idx, layer_w in zip(plan_meta, plan_idx, weights):
            lw = tuple(
                _apply_group(st_list, degrees, meta, idx, w, gate)
                for meta, idx, w in zip(layer_meta, layer_idx, layer_w)
            )
            new_weights.append(lw)
        st_out = tuple(st_list)
        return (st_out, tuple(new_weights)), _measure(st_out, degrees, inv_order)

    _, rows = jax.lax.scan(step, (states, spectra), None, periods)
    return jnp.vstack([_measure(states, degrees, inv_order), rows])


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
    gate on each bond in layer order. Pass disjoint-bond matchings; sites are
    stored and batched by actual degree without padding missing virtual legs,
    and bonds touching degree-three sites are scanned sequentially to keep
    QR/SVD workspace bounded. Keep up to chi Schmidt values on each edge.
    The product environment used for truncation and readout is approximate on
    loops. On trees it is exact in the absence of truncation.
    """
    degrees, bucket_sites, inv_order, plan_meta, plan_idx = _prepare(len(start), layers)
    return _run(
        start,
        bucket_sites,
        inv_order,
        plan_idx,
        single,
        gate.reshape(2, 2, 2, 2),
        degrees,
        plan_meta,
        chi,
        periods,
    )
