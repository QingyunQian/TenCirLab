"""
Reproduction of "Learning Transitions in Classical Ising Models
and Deformed Toric Codes"
Link: https://arxiv.org/abs/2504.12385

Description:
This script reproduces Figures 2 and 3 and checks the Nishimori limit using
TenCirLab components for the open Ising strip.
"""

from argparse import ArgumentParser
from functools import partial
from typing import NamedTuple
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from scipy.optimize import least_squares

from figures import draw
from tencirlab.ising import (
    ising_measurement_observables,
    ising_sample_means,
    stripe_edges,
)
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.scaling import bootstrap_resample

BETA_C = np.log1p(np.sqrt(2.0)) / 2
# Parameters reproducing the published 75-point beta_c scan clipped to (0, 1).
CRITICAL_GRID_CENTER = 0.5511928809313378
CRITICAL_GRID_POWER = 0.3030815106363292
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
MAX_CHAIN_BATCH = 64
BATCHES = {4: 64, 8: 64, 16: 64, 32: 32, 64: 16, 128: 8}
CRITICAL_SCAN_DRAWS = {4: 8, 8: 16, 16: 16, 32: 12, 64: 8, 128: 8}
THERMAL_REFINEMENT_DRAWS = {4: 8, 8: 8, 16: 8, 32: 8, 64: 6}
THERMAL_WIDE_DRAWS = {4: 8, 8: 8, 16: 8, 32: 4, 64: 2}


DEFAULT_FIELDS = {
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
            "critical": (0.60, lambda _: 0.36, 13, (0.0, 1.0)),
            "thermal": (1.0, lambda _: 0.2, 4, (-np.inf, np.inf)),
        },
        "thermal_wide_count": 6,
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
        "thermal_wide_count": 100,
        "bootstrap_repeats": 80,
    },
}


def refinement_grid(target, size, cfg):
    """Build the focused scan matching the published crossing grid."""
    center, radius_fn, count, (lo, hi) = cfg["refinement"][target]
    radius = radius_fn(size)
    grid = np.linspace(center - radius, center + radius, count)
    return grid[(grid > lo) & (grid < hi)]


def thermal_wide_grid(size, cfg):
    """Fill the regions outside the focused scan on the broad thermal grid."""
    focused = refinement_grid("thermal", size, cfg)
    wide = np.linspace(0, 1.5, cfg["thermal_wide_count"])
    return wide[(wide < focused[0]) | (wide > focused[-1])]


def sweep_plan(target, size, cfg, draws):
    burn = cfg["burn"]
    if target not in cfg["refinement"]:
        return [(np.asarray(cfg["fields"][target]), 0, draws, burn)]
    focused = refinement_grid(target, size, cfg)
    center = FIT_SPECS[target].center
    widest = max(window for window, _ in FIT_VARIATIONS)
    radius = min(
        center - focused[0],
        focused[-1] - center,
        fit_radius(FIT_SPECS[target], size, widest),
    )
    if target == "critical":
        in_fit = abs(focused - center) <= radius
        return [
            (focused[in_fit], 0, draws, burn),
            (focused[~in_fit], int(in_fit.sum()), CRITICAL_SCAN_DRAWS[size], burn),
        ]
    grid = np.asarray(cfg["size_fields"].get((target, size), cfg["fields"][target]))
    start = np.searchsorted(grid, center - radius)
    stop = np.searchsorted(grid, center + radius, side="right")
    wide = thermal_wide_grid(size, cfg)
    return [
        (grid[start:stop], start, draws, burn),
        (focused, len(grid), THERMAL_REFINEMENT_DRAWS[size], burn),
        (wide, len(grid) + len(focused), THERMAL_WIDE_DRAWS[size], min(burn, 24)),
    ]


@partial(
    jax.jit,
    static_argnames=(
        "size",
        "chains",
        "draws",
        "burn",
        "thin",
        "batch_size",
        "iid_prior",
        "allow_zero",
    ),
)
def field_means(
    prior_key,
    record_key,
    beta,
    gammas,
    windows,
    *,
    size,
    chains,
    draws,
    burn,
    thin,
    batch_size,
    iid_prior,
    allow_zero,
):
    """Average the four boundary moments with paired measurement strengths."""
    h, v = stripe_edges(size)
    edges = jnp.concatenate((h.reshape(-1, 2), v.reshape(-1, 2)))

    def measure(first, spins):
        width = min(batch_size, len(spins))
        pad = -len(spins) % width
        tiles = jnp.pad(spins, ((0, pad), (0, 0))).reshape(-1, width, spins.shape[1])

        def transfer(args):
            i, block = args
            key = jax.random.fold_in(record_key, first + i * width)
            return ising_measurement_observables(
                key,
                block,
                h,
                v,
                beta,
                gammas,
                allow_zero=allow_zero,
                window=windows,
            ).swapaxes(0, 1)

        values = jax.lax.map(transfer, (jnp.arange(len(tiles)), tiles))
        return values.reshape(-1, len(gammas), 4)[: len(spins)]

    means = ising_sample_means(
        prior_key,
        beta,
        edges,
        measure,
        nodes=size * (size - 1) + 2,
        chains=chains,
        draws=draws,
        burn=burn,
        thin=thin,
        batch_size=max(batch_size, min(chains, MAX_CHAIN_BATCH)),
        iid_prior=iid_prior,
    )
    return means.swapaxes(0, 1)


def sweep(target, size, chains, draws, burn, thin, chunk, grid, *, offset=0):
    key = jax.random.fold_in(jax.random.key(250412385), 100 * size + CUTS.index(target))
    teacher_key, record_key = jax.random.split(key)
    means = np.empty((len(grid), chains, 4))
    for fields in np.array_split(
        np.arange(len(grid)), len(grid) if target == "thermal" else 1
    ):
        start = perf_counter()
        first = fields[0]
        beta = (
            grid[first] * BETA_C
            if target == "thermal"
            else BETA_C if target == "critical" else 0.0
        )
        gammas = np.full(len(fields), 0.30) if target == "thermal" else grid[fields]
        # Strong couplings or near-zero beta - atanh(gamma) need per-column QR.
        near_zero = abs(np.tanh(beta - np.arctanh(gammas))) < 0.05
        windows = np.where((gammas >= 0.68) | near_zero, 1, 4)
        allow_zero = bool(np.any(abs(beta - np.arctanh(gammas)) < 1e-14))
        prior_key = jax.random.fold_in(
            teacher_key, first + offset if target == "thermal" else 0
        )
        noise_key = (
            jax.random.fold_in(record_key, first + offset)
            if target == "thermal"
            else record_key
        )
        means[fields] = np.asarray(
            field_means(
                prior_key,
                noise_key,
                jnp.float64(beta),
                jnp.asarray(gammas, dtype=jnp.float64),
                jnp.asarray(windows),
                size=size,
                chains=chains,
                draws=draws,
                burn=burn,
                thin=thin,
                batch_size=chunk,
                iid_prior=beta == 0,
                allow_zero=allow_zero,
            )
        )
        for x, average in zip(grid[fields], means[fields]):
            stderr = average[:, 0].std(ddof=1) / np.sqrt(chains)
            print(
                f"{target} d={size} x={x:.4f} {average.mean(axis=0).round(6)} "
                f"se={stderr:.5f}",
                flush=True,
            )
        print(f"{len(fields)} fields in {perf_counter() - start:.2f} s", flush=True)
    return means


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
    relative_size = d / 8
    weighted = y / errors

    def residual(params):
        critical, nu, power = params
        scaled_x = (x / critical - 1) * relative_size ** (1 / nu)
        error = errors * relative_size**power
        design = np.vander(scaled_x, N=degree + 1, increasing=True) / error[:, None]
        coefficients = np.linalg.lstsq(design, weighted, rcond=None)[0]
        return design @ coefficients - weighted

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


def bootstrap_curves(means, repeats, *, independent, rng, block_size=32):
    """
    Draw chains in replicate/size order. Fixed field blocks reuse one compiled
    reduction across fit windows; shorter chain samples use an out-of-range index.
    """
    offsets = np.cumsum([0] + [len(group) for group in means])
    sections = [slice(first, last) for first, last in zip(offsets[:-1], offsets[1:])]
    fields = offsets[-1]
    padded = fields + (-fields % block_size)
    width = max(group.shape[1] for group in means)
    values = np.zeros((padded, width))
    draws = np.zeros((repeats, padded, width), dtype=np.int32)
    for rows, group in zip(sections, means):
        chains = group.shape[1]
        values[rows, :chains] = group
        draws[:, rows, chains:] = width
    for sample in draws:
        for rows, group in zip(sections, means):
            chains = group.shape[1]
            shape = group.shape if independent else chains
            sample[rows, :chains] = rng.integers(chains, size=shape)
    blocks = [
        bootstrap_resample(values[i : i + block_size], draws[:, i : i + block_size])
        for i in range(0, padded, block_size)
    ]
    return np.concatenate(blocks, axis=1)[:, :fields]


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
    if not repeats:
        return central, np.zeros(3)
    samples = bootstrap_curves(
        means, repeats, independent=target == "thermal", rng=np.random.default_rng(seed)
    )
    draws = [_fit_curve(x, d, values, errors, settings, degree) for values in samples]
    return central, np.std(draws, axis=0, ddof=1)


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
