"""Predictor-corrector LP for dense signed stabilizer decompositions."""

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator, cg


@jax.jit
def _overlaps(witness, support, signs, characters):
    return jnp.abs((witness[support] * signs) @ characters)


def _signed(values):
    return np.stack((values, -values))


def _step(value, change):
    return min(1.0, 0.999 / np.max(-change / value, initial=0.1))


def _normal_factor(rows, weights, shift):
    matrix = (rows.T @ rows.multiply(weights[:, None])).toarray()
    matrix.flat[:: matrix.shape[0] + 1] += max(shift, 1e-15 * matrix.diagonal().max())
    return linalg.cho_factor(matrix, check_finite=False)


def _newton_solver(rows, weights, mu):
    shift = np.clip(2000 * mu, 1e-9, 2)
    if rows.shape[1] == 4096 and mu > 7e-6:
        # Early six-qubit steps need only an approximate direction. Each
        # nonzero is a sign, so the diagonal needs no sparse matrix product.
        transpose = rows.T
        size = (4096, 4096)
        diagonal = np.bincount(
            rows.indices, weights=np.repeat(weights, 64), minlength=4096
        )
        scale = 1 / (diagonal + shift)
        preconditioner = LinearOperator(size, matvec=lambda x: scale * x)
        operator = LinearOperator(
            size, matvec=lambda x: transpose @ (weights * (rows @ x)) + shift * x
        )
        return lambda b: cg(operator, b, rtol=1e-4, maxiter=30, M=preconditioner)[0]
    factor = _normal_factor(rows, weights, shift)
    return lambda b: linalg.cho_solve(factor, b, check_finite=False)


def _predict_correct(target, rows, x, slack, weights, mu):
    """Mehrotra predictor and centering correction share a normal operator."""
    defect = 1 - slack - _signed(rows @ x)
    ratios = weights / slack
    solve = _newton_solver(rows, ratios.sum(axis=0), mu)

    def direction(center):
        offset = center / slack - ratios * defect
        rhs = target - rows.T @ (offset[0] - offset[1])
        dx = solve(rhs)
        ds = defect - _signed(rows @ dx)
        return dx, ds, center / slack - weights - ratios * ds

    _, ds, dy = direction(0)
    affine = (weights + _step(weights, dy) * dy) * (slack + _step(slack, ds) * ds)
    sigma = min(0.5, (affine.mean() / mu) ** 3)
    return direction(sigma * mu - dy * ds)


def _cost(target, rows, coefficients, polish):
    # Spread the last residual across the active stabilizers. Whatever
    # remains costs its full one-norm in normalized Pauli operators.
    residual = target - rows.T @ coefficients
    if polish:
        weights = np.maximum(np.abs(coefficients), 1e-12)
        factor = _normal_factor(rows, weights, 1e-14)
        delta = linalg.cho_solve(factor, residual, check_finite=False)
        coefficients = coefficients + weights * (rows @ delta)
        residual = target - rows.T @ coefficients
    return np.abs(coefficients).sum() + np.abs(residual).sum()


@jax.jit
def _packed_scores(signed, indices, characters):
    return jnp.abs(signed[indices] @ characters)


def _six_scan(witness, packed, characters, block, stats, offset, stride, floor):
    # Keep only competitive cuts. A block has one row per commuting group,
    # with bit 12 selecting the negative copy of the witness.
    signed = jnp.asarray(np.concatenate([witness, -witness]))
    ids = np.empty(0, dtype=np.int32)
    values = np.empty(0)
    peak = 0.0
    size = 8192 if floor == 0 else 45000
    cut = floor
    for start in range(offset * block, len(packed), stride * block):
        stats.check_time()
        tile = packed[start : start + block]
        scores = np.asarray(_packed_scores(signed, tile, characters)).ravel()
        peak = max(peak, scores.max())
        keep = np.flatnonzero(scores > cut)
        if keep.size:
            ids = np.concatenate([ids, keep + start * 64])
            values = np.concatenate([values, scores[keep]])
            if values.size > 2 * size:
                top = np.argpartition(values, -size)[-size:]
                values, ids = values[top], ids[top]
                cut = values.min()
    return ids, values, peak


def _six_price(
    witness, table, characters, block, stats, active, pool, rows_for, iteration, mu
):
    # Interleave fresh groups with previously tight rows. A partial pass
    # may add cuts but can never certify an upper bound on the overlap.
    initial = not active.size
    full = iteration % 8 == 7 and mu < 5e-5
    stride = 1 if full else 16
    ids, values, peak = _six_scan(
        witness,
        table,
        characters,
        block,
        stats,
        iteration % stride,
        stride,
        0.89 if not initial else 0.0,
    )
    if initial:
        return ids[np.argpartition(values, -min(8192, len(ids)))[-8192:]], np.inf, pool
    if not full and pool.size:
        old = np.abs(rows_for(pool) @ witness)
        peak = max(peak, old.max())
        ids, unique = np.unique(np.concatenate([ids, pool]), return_index=True)
        values = np.concatenate([values, old])[unique]
    if not full and mu < 1e-9 and peak <= 1 + 1e-6:
        ids, values, peak = _six_scan(
            witness, table, characters, block, stats, 0, 1, 0.89
        )
        full = True
    pool = ids[values > 0.89]
    if pool.size > 45000:
        pool = ids[np.argpartition(values, -45000)[-45000:]]
    violated = (values > 1) & ~np.isin(ids, active)
    new = ids[violated]
    if new.size > 2304:
        new = new[np.argpartition(values[violated], -2304)[-2304:]]
    return new, peak if full else np.inf, pool


def _full_pricing(table, characters, block_groups, stats):
    """Keep the smaller five-qubit and real-frame score buffers across steps."""
    support, signs = table
    tiles = [
        (support[i : i + block_groups], signs[i : i + block_groups])
        for i in range(0, len(support), block_groups)
    ]
    scores = np.empty(support.shape)

    def select(witness, active):
        witness = jnp.asarray(witness)
        for i, (indices, phase) in enumerate(tiles):
            stats.check_time()
            scores[i * block_groups : (i + 1) * block_groups] = np.asarray(
                _overlaps(witness, indices, phase, characters)
            )
        overlaps = scores.ravel()
        peak = overlaps.max()
        if not active.size:
            return np.argpartition(overlaps, -4096)[-4096:], peak
        overlaps[active] = 0
        add = np.flatnonzero(overlaps > 1)
        if len(add) > 512:
            add = add[np.argpartition(overlaps[add], -512)[-512:]]
            peak = np.inf
        return add, peak

    return select


def dense_lp(paulis, lift, table, characters, block_groups, constraints, stats):
    """
    Return a feasible witness and signed decomposition bound in a Pauli frame.

    Columns of lift are disjoint signed orbits. Twirling a stabilizer
    preserves the stabilizer polytope. Distributing an orbit residual
    uniformly over its entries preserves its one-norm.
    """
    target = lift.T @ paulis
    average = target / np.bincount(lift.indices)
    error = np.abs(paulis - lift @ average).sum()
    six = isinstance(table, np.ndarray)
    pool = np.empty(0, dtype=np.int32)
    if not jax.config.x64_enabled:
        raise ValueError("Stabilizer pricing requires JAX double precision")
    characters = jnp.asarray(characters, dtype=jnp.float64)

    full_price = None if six else _full_pricing(table, characters, block_groups, stats)

    def price(point, active, iteration, mu):
        nonlocal pool
        start = perf_counter()
        stats.pricing_calls += 1
        try:
            witness = lift @ point
            if six:
                new, peak, pool = _six_price(
                    witness,
                    table,
                    characters,
                    block_groups,
                    stats,
                    active,
                    pool,
                    rows_for,
                    iteration,
                    mu,
                )
                return new, peak
            return full_price(witness, active)
        finally:
            stats.pricing += perf_counter() - start

    def rows_for(ids):
        matrix = constraints(ids) if six else (constraints(ids) @ lift).tocsr()
        matrix.eliminate_zeros()
        matrix.sort_indices()
        return matrix

    ids, peak = price(average, np.empty(0, dtype=int), 0, 1.0)
    x = average * (0.9 / peak)
    rows = rows_for(ids)
    slack = 1 - _signed(rows @ x)
    weights = np.full_like(slack, 0.001)
    peak = 0.0 if six else 0.9
    # A nearly stabilizer sector can still need more than 64 pricing passes.
    for iteration in range(128):
        stats.check_time()
        mu = np.mean(weights * slack)
        if peak <= 1 + 1e-6:
            upper = error + _cost(target, rows, weights[0] - weights[1], mu < 1e-8)
            witness = (lift @ x) / max(1.0, peak)
            if upper - paulis @ witness <= 2e-6:
                stats.check_time()
                return witness, upper
        # Hand a stalled master back to simplex, never accept a wider gap.
        if mu < 1e-15:
            break

        dx, ds, dy = _predict_correct(target, rows, x, slack, weights, mu)
        step = _step(slack, ds)
        # Bring in large-support cuts before the restricted LP converges.
        add, peak = price(x + step * dx, ids, iteration, mu)
        if (six and len(add) >= 2304) or (not six and np.isinf(peak)):
            cuts = rows_for(add)
            start, change = cuts @ x, cuts @ dx
            crossing = (np.sign(start + step * change) - start) / change
            step = min(step, 1.35 * crossing[crossing > 0].min(initial=step))
            peak = np.inf  # The shortened step has not been priced.

        x = x + step * dx
        slack += step * ds
        weights += _step(weights, dy) * dy
        keep = (np.abs(rows @ x) > 0.75) | (weights.max(axis=0) > min(0.002, 15 * mu))
        if keep.sum() >= (5400 if six else 1500):
            ids, slack, weights = ids[keep], slack[:, keep], weights[:, keep]
        if add.size:
            ids = np.concatenate((ids, add))
            new = np.maximum(
                1 - _signed(rows_for(add) @ x), np.clip(2000 * mu, 1e-9, 0.05)
            )
            slack = np.hstack((slack, new))
            weights = np.hstack((weights, np.minimum(0.002, mu / new)))
        rows = rows_for(ids)
    return None
