"""Independent references for fixed-window collapse and grouped resampling."""

import numpy as np
from scipy.interpolate import CubicSpline
import tensorcircuit as tc

from tencirlab.scaling import bootstrap_resample, polynomial_collapse, spline_collapse


def test_polynomial_profiles_weighted_residual():
    x = np.array([-1.1, -0.6, -0.2, 0.1, 0.5, 0.9, 1.3])
    y = np.cos(1.7 * x) + 0.3 * x
    stderr = np.linspace(0.04, 0.19, x.size)
    coefficients = np.polynomial.polynomial.polyfit(x, y, 3, w=1 / stderr)
    expected = (np.polynomial.polynomial.polyval(x, coefficients) - y) / stderr
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        actual = polynomial_collapse(x, y, stderr, degree=3)
    np.testing.assert_allclose(actual, expected, atol=2e-12)


def test_leave_one_size_out_spline_on_common_support():
    grid = np.array([-1.3, -0.9, -0.64, -0.1, 0.2, 0.8, 1.1])
    x = np.array([grid, 0.9 * grid + 0.31, grid - 0.4])
    y = np.cos(1.5 * x) + np.arange(3)[:, None] * (0.12 + 0.03 * x)
    curves = [CubicSpline(xx, yy) for xx, yy in zip(x, y)]
    errors = []
    for i, (row, values) in enumerate(zip(x, y)):
        for point, value in zip(row, values):
            peers = [
                curve(point)
                for j, curve in enumerate(curves)
                if i != j and x[j, 0] <= point <= x[j, -1]
            ]
            if peers:
                errors.append((value - np.mean(peers)) ** 2)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        actual = spline_collapse(x, y, min_points=len(errors))
        excluded = spline_collapse(x, y, min_points=len(errors) + 1)
    np.testing.assert_allclose(actual, np.mean(errors), atol=1e-13)
    assert np.isinf(excluded)


def test_bootstrap_shared_and_independent_units():
    data = np.array([[0.25, 1.5, 2.75, 4.5], [4.5, 1.5, -3.0, 3.0]])
    draws = np.array([[1, 0, 3, 1], [2, 2, 0, 3]])
    shared = np.array([data[:, row].mean(axis=1) for row in draws])
    independent = [obs[idx].mean() for obs, idx in zip(data, draws)]
    np.testing.assert_allclose(bootstrap_resample(data, draws[:, None, :]), shared)
    np.testing.assert_allclose(bootstrap_resample(data, draws), independent)
