"""Predictor-corrector LP for dense signed stabilizer decompositions."""

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg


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


def _predict_correct(target, rows, x, slack, weights, mu):
    """Mehrotra predictor and centering correction share a normal matrix."""
    defect = 1 - slack - _signed(rows @ x)
    ratios = weights / slack
    factor = _normal_factor(rows, ratios.sum(axis=0), np.clip(2000 * mu, 1e-9, 2))

    def direction(center):
        offset = center / slack - ratios * defect
        rhs = target - rows.T @ (offset[0] - offset[1])
        dx = linalg.cho_solve(factor, rhs, check_finite=False)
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
    support, signs = table
    tiles = [
        (support[i : i + block_groups], signs[i : i + block_groups])
        for i in range(0, len(support), block_groups)
    ]
    if not jax.config.x64_enabled:
        raise ValueError("Stabilizer pricing requires JAX double precision")
    characters = jnp.asarray(characters, dtype=jnp.float64)
    scores = np.empty(support.shape)

    def price(point):
        start = perf_counter()
        stats.pricing_calls += 1
        try:
            witness = jnp.asarray(lift @ point)
            for i, (indices, phase) in enumerate(tiles):
                stats.check_time()
                scores[i * block_groups : (i + 1) * block_groups] = np.asarray(
                    _overlaps(witness, indices, phase, characters)
                )
            return scores.ravel()
        finally:
            stats.pricing += perf_counter() - start

    def rows_for(ids):
        matrix = (constraints(ids) @ lift).tocsr()
        matrix.eliminate_zeros()
        matrix.sort_indices()
        return matrix

    overlaps = price(average)
    ids = np.argpartition(overlaps, -4096)[-4096:]
    x = average * (0.9 / overlaps.max())
    rows = rows_for(ids)
    slack = 1 - _signed(rows @ x)
    weights = np.full_like(slack, 0.001)
    peak = 0.9
    # A nearly stabilizer sector can still need more than 64 pricing passes.
    for _ in range(128):
        stats.check_time()
        mu = np.mean(weights * slack)
        if peak <= 1 + 1e-6:
            upper = error + _cost(target, rows, weights[0] - weights[1], mu < 1e-8)
            witness = (lift @ x) / max(1.0, peak)
            if upper - paulis @ witness <= 2e-6:
                return witness, upper
        # Hand a stalled master back to simplex, never accept a wider gap.
        if mu < 1e-15:
            break

        dx, ds, dy = _predict_correct(target, rows, x, slack, weights, mu)
        step = _step(slack, ds)
        # Bring in large-support cuts before the restricted LP converges.
        overlaps = price(x + step * dx)
        peak = overlaps.max()
        overlaps[ids] = 0
        add = np.flatnonzero(overlaps > 1)
        if len(add) > 512:
            add = add[np.argpartition(overlaps[add], -512)[-512:]]
            cuts = rows_for(add)
            start, change = cuts @ x, cuts @ dx
            crossing = (np.sign(start + step * change) - start) / change
            step = min(step, 1.35 * crossing[crossing > 0].min(initial=step))
            peak = np.inf  # The shortened step has not been priced.

        x = x + step * dx
        slack += step * ds
        weights += _step(weights, dy) * dy
        keep = (np.abs(rows @ x) > 0.75) | (weights.max(axis=0) > min(0.002, 15 * mu))
        if keep.sum() >= 1500:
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
