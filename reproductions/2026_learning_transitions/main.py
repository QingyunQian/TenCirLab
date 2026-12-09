"""
Reproduction of "Learning Transitions in Classical Ising Models
and Deformed Toric Codes"
Link: https://arxiv.org/abs/2504.12385

Description:
This script reproduces Figures 2 and 3 and checks the Nishimori limit using
TenCirLab components for the open Ising strip.
"""

from argparse import ArgumentParser
from typing import NamedTuple
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from jax.scipy.special import entr
from scipy.optimize import least_squares

from figures import draw
from tencirlab.ising import (
    ising_boundary_correlation,
    ising_measurement_observables,
    sample_ising_spins,
    stripe_edges,
)
from tencirlab._reproduction_io import add_output_argument, output_directory

BETA_C = np.log1p(np.sqrt(2.0)) / 2
# Parameters reproducing the published 75-point beta_c scan clipped to (0, 1).
CRITICAL_GRID_CENTER = 0.5511928809313378
CRITICAL_GRID_POWER = 0.3030815106363292
CRITICAL_FIELDS = (
    0.0,
    0.12,
    0.24,
    0.32,
    0.40,
    0.46,
    0.50,
    0.53,
    0.55,
    0.57,
    0.585,
    0.598,
    0.61,
    0.625,
    0.64,
    0.66,
    0.68,
    0.71,
    0.74,
    0.78,
    0.82,
    0.9,
    0.96,
    0.99,
)
THERMAL_FIELDS = (
    0.0,
    0.12,
    0.24,
    0.36,
    0.48,
    0.60,
    0.72,
    0.82,
    0.90,
    0.94,
    0.96,
    0.975,
    0.988,
    1.0,
    1.012,
    1.025,
    1.04,
    1.06,
    1.09,
    1.14,
    1.2,
    1.29,
    1.4,
    1.5,
)
NISHIMORI_FIELDS = (
    0.58,
    0.65,
    0.7,
    0.73,
    0.75,
    0.763,
    0.774,
    0.782,
    0.791,
    0.803,
    0.817,
    0.835,
    0.86,
    0.90,
    0.95,
)
TEST_FIELDS = {
    "critical": (0.0, 0.48, 0.53, 0.58, 0.62, 0.67, 0.72, 0.90),
    "thermal": (0.86, 0.97, 1.03, 1.14),
    "nishimori": (0.64, 0.68, 0.72, 0.76, 0.80, 0.84, 0.88, 0.92),
}


CUTS = ("critical", "thermal", "nishimori")
COUNTS = {
    "critical": {
        8: (64, 128),
        16: (64, 128),
        32: (64, 96),
        64: (32, 64),
        128: (16, 24),
    },
    "thermal": {8: (64, 64), 16: (64, 64), 32: (64, 64), 64: (32, 48)},
    "nishimori": {8: (64, 64), 16: (64, 64), 32: (64, 64), 64: (32, 64)},
}
BATCHES = {4: 64, 8: 64, 16: 64, 32: 32, 64: 16, 128: 8}
CRITICAL_SCAN_DRAWS = {4: 8, 8: 16, 16: 16, 32: 12, 64: 8, 128: 8}
THERMAL_REFINEMENT_DRAWS = {4: 8, 8: 8, 16: 8, 32: 8, 64: 6}
THERMAL_WIDE_DRAWS = {4: 8, 8: 8, 16: 8, 32: 4, 64: 2}


DEFAULT_FIELDS = {
    "critical": CRITICAL_FIELDS,
    "thermal": THERMAL_FIELDS,
    "nishimori": NISHIMORI_FIELDS,
}
SIZE_FIELDS = {
    ("thermal", 64): tuple(
        x for x in THERMAL_FIELDS if x not in {0.12, 0.24, 0.36, 0.48, 0.72, 1.29}
    ),
}


def _critical_radius(size):
    return 2 * CRITICAL_GRID_CENTER / size**CRITICAL_GRID_POWER


def _thermal_radius(size):
    return 5 / size


# Each refinement entry is (center, radius_fn, count, clip_bounds).
SCALES = {
    "test": {
        "counts": {target: {4: (8, 8), 8: (8, 8)} for target in CUTS},
        "fields": TEST_FIELDS,
        "size_fields": {},
        "burn": 16,
        "thin": 3,
        "refinement": {
            "critical": (0.60, lambda _: 0.2, 4, (0.0, 1.0)),
            "thermal": (1.0, lambda _: 0.2, 4, (-np.inf, np.inf)),
        },
        "wide": {"critical": (0.99, 6), "thermal": (1.5, 6)},
        "bootstrap_repeats": 8,
    },
    "default": {
        "counts": COUNTS,
        "fields": DEFAULT_FIELDS,
        "size_fields": SIZE_FIELDS,
        "burn": 40,
        "thin": 4,
        "refinement": {
            "critical": (CRITICAL_GRID_CENTER, _critical_radius, 75, (0.0, 1.0)),
            "thermal": (1.0, _thermal_radius, 50, (-np.inf, np.inf)),
        },
        "wide": {"critical": (0.99, 100), "thermal": (1.5, 100)},
        "bootstrap_repeats": 80,
    },
}


def refinement_grid(target, size, cfg):
    """Build the focused scan matching the published crossing grid."""
    center, radius_fn, count, (lo, hi) = cfg["refinement"][target]
    radius = radius_fn(size)
    grid = np.linspace(center - radius, center + radius, count)
    return grid[(grid > lo) & (grid < hi)]


def wide_grid(target, size, cfg):
    """Fill the regions outside the focused scan on the broad sweep grid."""
    focused = refinement_grid(target, size, cfg)
    stop, count = cfg["wide"][target]
    broad = np.linspace(0, stop, count)
    return broad[(broad < focused[0]) | (broad > focused[-1])]


def sweep_plan(target, size, cfg, draws):
    grid = np.asarray(cfg["size_fields"].get((target, size), cfg["fields"][target]))
    burn = cfg["burn"]
    if target not in cfg["refinement"]:
        return [(grid, 0, draws, burn)]
    focused = refinement_grid(target, size, cfg)
    center = FIT_SPECS[target].center
    widest = max(window for window, _ in FIT_VARIATIONS)
    radius = min(
        center - focused[0],
        focused[-1] - center,
        fit_radius(FIT_SPECS[target], size, widest),
    )
    start = np.searchsorted(grid, center - radius)
    stop = np.searchsorted(grid, center + radius, side="right")
    wide = wide_grid(target, size, cfg)
    if target == "critical":
        return [
            (grid[start:stop], start, draws, burn),
            (
                np.concatenate((focused, wide)),
                len(grid),
                CRITICAL_SCAN_DRAWS[size],
                burn,
            ),
        ]
    return [
        (grid[start:stop], start, draws, burn),
        (focused, len(grid), THERMAL_REFINEMENT_DRAWS[size], burn),
        (wide, len(grid) + len(focused), THERMAL_WIDE_DRAWS[size], min(burn, 24)),
    ]


def sweep(target, size, chains, draws, burn, thin, chunk, grid, *, offset=0):
    horizontal, vertical = stripe_edges(size)
    edges = jnp.concatenate((horizontal.reshape(-1, 2), vertical.reshape(-1, 2)))
    nodes = size * (size - 1) + 2
    key = jax.random.key(250412385)
    key = jax.random.fold_in(
        key, 100 * size + ("critical", "thermal", "nishimori").index(target)
    )
    teacher_key, record_key = jax.random.split(key)
    previous_beta = None
    means = []
    for i, x in enumerate(grid, start=offset):
        start = perf_counter()
        beta = (
            x * BETA_C
            if target == "thermal"
            else BETA_C if target == "critical" else 0.0
        )
        gamma = 0.30 if target == "thermal" else x
        if beta != previous_beta:
            seed = jax.random.fold_in(teacher_key, i if target == "thermal" else 0)
            if beta == 0:
                bits = jax.random.bernoulli(seed, 0.5, (draws, chains, nodes))
                spins = 2 * bits.astype(jnp.int8) - 1
            else:
                spins = sample_ising_spins(
                    seed,
                    jnp.float64(beta),
                    edges,
                    nodes=nodes,
                    chains=chains,
                    draws=draws,
                    burn=burn,
                    thin=thin,
                )
            spins = spins.reshape(-1, nodes).block_until_ready()
            previous_beta = beta
        if gamma == 0:
            couplings_h = jnp.full(horizontal.shape[:-1], beta)
            couplings_v = jnp.full(vertical.shape[:-1], beta)
            corr = ising_boundary_correlation(
                couplings_h, couplings_v, allow_zero=beta == 0
            )
            p = (1 + corr) / 2
            mean = np.broadcast_to(
                np.array(
                    [(entr(p) + entr(1 - p)) / np.log(2), corr, corr**2, abs(corr)]
                ),
                (chains, 4),
            ).copy()
        else:
            allow_zero = abs(beta - np.arctanh(gamma)) < 1e-14
            # Strong couplings or near-zero beta - atanh(gamma) need per-column QR.
            near_zero = abs(np.tanh(beta - np.arctanh(gamma))) < 0.05
            window = 1 if (gamma >= 0.68 or near_zero) else 4
            seed = (
                jax.random.fold_in(record_key, i) if target == "thermal" else record_key
            )
            values = []
            for k in range(0, spins.shape[0], chunk):
                value = ising_measurement_observables(
                    jax.random.fold_in(seed, k),
                    spins[k : k + chunk],
                    horizontal,
                    vertical,
                    jnp.float64(beta),
                    jnp.float64(gamma),
                    allow_zero=allow_zero,
                    window=window,
                )
                values.append(np.asarray(value))
            samples = np.concatenate(values).reshape((draws, chains, 4))
            samples[..., 1] = np.clip(samples[..., 1], -1, 1)
            samples[..., 2] = samples[..., 1] ** 2
            samples[..., 3] = np.abs(samples[..., 1])
            mean = samples.mean(axis=0)
        stderr = mean[:, 0].std(ddof=1) / np.sqrt(chains)
        elapsed = perf_counter() - start
        print(
            f"{target} d={size} x={x:.4f} {mean.mean(axis=0).round(6)} "
            f"se={stderr:.5f} sec={elapsed:.2f}",
            flush=True,
        )
        means.append(mean)
    return np.stack(means)


class FitSpec(NamedTuple):
    center: float
    width: float
    width_power: float
    bounds: tuple


FIT_SPECS = {
    "critical": FitSpec(0.60, 0.15, 0.39, ((0.48, 0.7, -0.13), (0.73, 5.0, 0.16))),
    "thermal": FitSpec(1.0, 0.22, 0.86, ((0.92, 0.6, -0.10), (1.08, 2.0, 0.10))),
    "nishimori": FitSpec(0.78, 0.13, 0.60, ((0.68, 0.75, -0.15), (0.87, 3.5, 0.15))),
}
FIT_VARIATIONS = ((0.85, 4), (1.15, 4), (1.0, 3), (1.0, 5))


def fit_radius(settings, size, window):
    return window * settings.width * (8 / size) ** settings.width_power


def _fit_curve(x, d, y, errors, settings, degree):
    def residual(params):
        critical, nu, power = params
        rel_size = d / 8
        scaled_x = (x / critical - 1) * rel_size ** (1 / nu)
        scale = rel_size**power
        target = y * scale
        error = errors * scale
        columns = np.polynomial.polynomial.polyvander(scaled_x, degree)
        design = columns / error[:, None]
        weighted = target / error
        coeff = np.linalg.lstsq(design, weighted, rcond=None)[0]
        return design @ coeff - weighted

    nu0 = 1.1 if settings.center > 0.90 else 1.9
    result = least_squares(
        residual,
        [settings.center, nu0, 0.0],
        bounds=settings.bounds,
        max_nfev=220,
        x_scale=[0.08, 1.0, 0.05],
    )
    point, nu, power = result.x
    return np.array([point, nu, nu * power])


def collapse(rows, target, *, repeats=80, window=1.0, degree=4, seed=7345):
    """
    Fit a shared local polynomial and bootstrap independent chains.

    A fixed shrinking window around each target selects the input once, so
    changing the trial critical parameters cannot change the data in the fit.
    The same chain indices are resampled along a fixed-temperature cut.
    """
    settings = FIT_SPECS[target]
    x, d, errors, means = [], [], [], []
    for size, (grid, values) in sorted(rows.items()):
        radius = fit_radius(settings, size, window)
        mask = abs(grid - settings.center) <= radius
        selected = values[mask, :, 0]
        means.append(selected)
        x.append(grid[mask])
        d.append(np.full(len(selected), size))
        errors.append(selected.std(axis=1, ddof=1) / np.sqrt(selected.shape[1]))

    x, d, errors = map(np.concatenate, (x, d, errors))
    average = np.concatenate([m.mean(axis=1) for m in means])
    central = _fit_curve(x, d, average, errors, settings, degree)
    random = np.random.default_rng(seed)

    def replicate():
        def resample(data):
            width = data.shape[1]
            if target == "thermal":
                idx = random.integers(width, size=data.shape)
                return np.take_along_axis(data, idx, axis=1).mean(axis=1)
            return data[:, random.integers(width, size=width)].mean(axis=1)

        sample = np.concatenate([resample(data) for data in means])
        return _fit_curve(x, d, sample, errors, settings, degree)

    draws = np.array([replicate() for _ in range(repeats)])
    error = draws.std(axis=0, ddof=1) if repeats else np.zeros(3)
    return central, error


def archive_results(rows, cfg):
    data = {}
    for target, sizes in rows.items():
        data[f"{target}_sizes"] = np.asarray(sorted(sizes))
        for size, (grid, sample) in sizes.items():
            prefix = f"{target}_{size}"
            data[f"{prefix}_x"] = grid
            data[f"{prefix}_value"] = sample.mean(axis=1)
            data[f"{prefix}_sem"] = sample.std(axis=1, ddof=1) / np.sqrt(
                sample.shape[1]
            )
        point, stderr = collapse(sizes, target, repeats=cfg["bootstrap_repeats"])
        varied = np.array(
            [
                collapse(sizes, target, repeats=0, window=window, degree=order)[0]
                for window, order in FIT_VARIATIONS
            ]
        )
        data[f"{target}_fit"] = point
        data[f"{target}_fit_error"] = stderr
        data[f"{target}_fit_window"] = varied
        print(f"{target} fit {point.round(6)}, bootstrap {stderr.round(6)}")
    return data


def simulate(cfg):
    rows = {}
    for target in CUTS:
        result = {}
        for size, (chains, draws) in cfg["counts"][target].items():
            grids, values = [], []
            for grid, offset, n_draws, n_burn in sweep_plan(target, size, cfg, draws):
                grids.append(grid)
                values.append(
                    sweep(
                        target,
                        size,
                        chains,
                        n_draws,
                        n_burn,
                        cfg["thin"],
                        BATCHES[size],
                        grid,
                        offset=offset,
                    )
                )
            grid = np.concatenate(grids)
            order = np.argsort(grid)
            result[size] = (grid[order], np.concatenate(values)[order])
        rows[target] = result
    return archive_results(rows, cfg)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=tuple(SCALES), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    jax.config.update("jax_enable_x64", True)
    data = simulate(SCALES[args.scale])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "observables.npz", **data)
    draw(out, data)


if __name__ == "__main__":
    main()
