"""Fixed-window finite-size collapse objectives and bootstrap means."""

from functools import partial

import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnames=("degree",))
def polynomial_collapse(
    x: jax.Array, y: jax.Array, stderr: jax.Array, degree: int
) -> jax.Array:
    """
    Profile out one shared polynomial of the requested degree on scaled data.

    Returns one inverse-standard-error weighted residual per input point.
    The caller selects the fixed fit window before varying its scale parameters.
    """
    design = jnp.vander(x, N=degree + 1, increasing=True) / stderr[:, None]
    weighted = y / stderr
    coefficients = jnp.linalg.lstsq(design, weighted, rcond=None)[0]
    return design @ coefficients - weighted


def _spline_at(x, y, queries):
    """Evaluate the not-a-knot cubic through one curve at all query points."""
    h = jnp.diff(x)
    slopes = jnp.diff(y) / h
    left, right = h[0] + h[1], h[-2] + h[-1]
    lower = jnp.concatenate((jnp.zeros_like(h[:1]), h[1:], right[None]))
    diagonal = jnp.concatenate((h[1:2], 2 * (h[:-1] + h[1:]), h[-2:-1]))
    upper = jnp.concatenate((left[None], h[:-1], jnp.zeros_like(h[:1])))
    start = ((h[0] + 2 * left) * h[1] * slopes[0] + h[0] ** 2 * slopes[1]) / left
    end = (h[-1] ** 2 * slopes[-2] + (2 * right + h[-1]) * h[-2] * slopes[-1]) / right
    interior = 3 * (h[1:] * slopes[:-1] + h[:-1] * slopes[1:])
    rhs = jnp.concatenate((start[None], interior, end[None]))
    dy = jax.lax.linalg.tridiagonal_solve(lower, diagonal, upper, rhs[:, None])[:, 0]
    i = jnp.clip(jnp.searchsorted(x, queries) - 1, 0, h.size - 1)
    offset = queries - x[i]
    quadratic = (3 * slopes[i] - 2 * dy[i] - dy[i + 1]) / h[i]
    cubic = (dy[i] + dy[i + 1] - 2 * slopes[i]) / h[i] ** 2
    return y[i] + offset * (dy[i] + offset * (quadratic + offset * cubic))


@jax.jit
def spline_collapse(x: jax.Array, y: jax.Array, min_points: int = 1) -> jax.Array:
    """
    Compute the mean squared leave-one-size-out residual for (sizes, points).

    Each row has at least four increasing abscissae. Predict each point by the
    mean of the other not-a-knot cubic splines whose support includes it.
    Return infinity when fewer than `min_points` predictions are available.
    """
    predictions = jax.vmap(_spline_at, in_axes=(0, 0, None))(x, y, x)
    in_range = (x[None] >= x[:, None, :1]) & (x[None] <= x[:, None, -1:])
    support = in_range & ~jnp.eye(x.shape[0], dtype=bool)[:, :, None]
    counts = support.sum(axis=0)
    predicted = jnp.where(support, predictions, 0).sum(axis=0) / jnp.maximum(counts, 1)
    total = (counts > 0).sum()
    squares = jnp.where(counts > 0, (y - predicted) ** 2, 0)
    return jnp.where(
        total >= min_points, squares.sum() / jnp.maximum(total, 1), jnp.inf
    )


@jax.jit
def bootstrap_resample(samples: jax.Array, indices: jax.Array) -> jax.Array:
    """
    Average selected units along the last axis, broadcasting leading axes.

    A shared index row preserves correlations among observables. Distinct
    rows resample independent datasets. Extra leading axes may hold replicates.
    """
    rank = max(samples.ndim, indices.ndim)
    values = jnp.array(samples, ndmin=rank)
    draws = jnp.array(indices, ndmin=rank)
    return jnp.take_along_axis(values, draws, axis=-1).mean(axis=-1)
