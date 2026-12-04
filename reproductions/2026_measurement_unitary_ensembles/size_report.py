"""Summarize Figure 2(b) with independent circuits as the sampling unit."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

import haar_scan as haar


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in (
            "n",
            "circuit",
            "tau_over_n",
            "batch",
            "histories",
            "exact",
            "measurement_bits",
        ):
            row[field] = int(row[field])
        for field in ("r", "upper", "dual", "radial"):
            row[field] = float(row[field])
    return rows


def select(rows, cap):
    """Use complete accelerator grids and one predeclared CPU study per (N,r)."""
    low = defaultdict(set)
    high = defaultdict(lambda: defaultdict(set))
    for z in rows:
        if z["study"] == "formal" and z["r"] != 0.30 and z["histories"] == 32:
            low[z["n"], z["r"]].add(z["circuit"])
        if z["study"] == "formal" and z["r"] == 0.30:
            high[z["n"]][z["histories"]].add(z["circuit"])
    keys = [(n, r) for n in range(12, 21) for r in (0.02, 0.10, 0.20)]
    complete = set.intersection(*(low[k] for k in keys))
    high_ids = set(range(1000, 1012))
    tiers = {
        n: max(
            (h for h, ids in tiers.items() if h <= cap and ids == high_ids), default=0
        )
        for n, tiers in high.items()
    }
    selected = []
    for z in rows:
        study, n, r, h = (z[k] for k in ("study", "n", "r", "histories"))
        if study == "formal":
            keep = (r != 0.30 and h == 32 and z["circuit"] in complete) or (
                r == 0.30 and h >= 1024 and h == tiers.get(n)
            )
        elif r == 0.30:
            keep = (
                (study == "strong" and h == min(cap, 4096))
                or (study == "high2k" and h == min(cap, 2048))
                or (study == "deep" and h == 1024)
            )
        elif n in (12, 14):
            keep = study == ("weak" if r == 0.02 else "base32")
        else:
            keep = study == "wide"
        if keep:
            selected.append(z)
    by_circuit = {(z["n"], z["r"], z["circuit"]) for z in selected}
    if len(by_circuit) != len(selected):
        raise ValueError("duplicate physical circuit in the primary ensemble")
    return selected


def sample(rows, rng, repeats):
    """Stratify by estimator; resample entire circuits including both history halves."""
    strata = defaultdict(list)
    for z in rows:
        strata[z["study"]].append([z[f] for f in ("upper", "dual", "radial")])
    boot = np.zeros((repeats, 3))
    for values in strata.values():
        x = np.array(values)
        pick = rng.integers(0, len(x), (repeats, len(x)))
        boot += x[pick].sum(axis=1)
    full = np.concatenate([np.array(v) for v in strata.values()])
    return full.mean(axis=0), boot / len(rows)


def linear_bounds(positive, lower, upper):
    """Extremes of a linear statistic of log distances within pointwise bounds."""
    small, big = np.log(lower), np.log(upper)
    return (
        np.where(positive >= 0, small, big) @ positive,
        np.where(positive >= 0, big, small) @ positive,
    )


def witness_test(values, target):
    """Finite-sample test of E[D] <= target using independent nonnegative witnesses."""
    values = np.asarray(values)
    if values.min() < -1e-13:
        raise ValueError("The terminal Born witness must be nonnegative")
    values = np.maximum(values, 0.0)
    fractions = np.arange(1, 16) / 16

    def log_e(null):
        # For E[W] <= null, every nonnegative factor has expectation at most one.
        factors = 1 - fractions[:, None] + fractions[:, None] * values / null
        return logsumexp(np.log(factors).sum(axis=1)) - np.log(len(fractions))

    if values.max() == 0:
        return 0.0, 1.0
    lower = brentq(lambda m: log_e(m) - np.log(20), values.max() * 1e-14, values.max())
    return lower, float(np.exp(-max(0.0, log_e(target))))


def sensitivity(rows, reference, out, repeats):
    rng = np.random.default_rng([haar.SEED, 77])
    paired = {
        (z["n"], z["circuit"]): z
        for z in rows
        if z["r"] == 0.02 and z["study"] in ("weak", "wide", "outer")
    }
    warm = [z for z in rows if z["study"] in ("warm2", "warm2extra")]
    pairs = []
    for n in range(12, 21):
        group = [z for z in warm if z["n"] == n]
        values = np.array(
            [
                (paired[n, z["circuit"]]["radial"], z["radial"])
                for z in group
                if (n, z["circuit"]) in paired
            ]
        )
        if len(values) < 2:
            continue
        mean, boot = sample(group, rng, repeats)
        changes = values[:, 1] - values[:, 0]
        ci = np.quantile(
            changes[rng.integers(0, len(changes), (repeats, len(changes)))].mean(
                axis=1
            ),
            [0.025, 0.975],
        )
        pairs.append(
            {
                "n": n,
                "r": 0.02,
                "circuits": len(group),
                "paired_circuits": len(values),
                "all_tau_2n_upper": mean[0],
                "all_tau_2n_lower95": np.quantile(boot[:, 2], 0.025),
                "all_tau_2n_upper95": np.quantile(boot[:, 0], 0.975),
                "tau_n_radial": values[:, 0].mean(),
                "tau_2n_radial": values[:, 1].mean(),
                "paired_change": changes.mean(),
                "change_low95": ci[0],
                "change_high95": ci[1],
                "paper2b": reference[n, 0.02][1],
            }
        )
    if pairs:
        write_csv(out / "figure2b_warmup.csv", pairs[0].keys(), pairs)
    if len(pairs) == 9:
        slopes = summarize(warm, reference, repeats)[1]
        write_csv(out / "figure2b_warmup_slope.csv", slopes[0].keys(), slopes)
    new = [z for z in rows if z["study"] == "confirm"]
    if len(new) == 512 and {z["circuit"] for z in new} == set(range(2000, 2512)):
        w = np.array([z["radial"] for z in new])
        target = reference[12, 0.02][1]
        bound, p = witness_test(w, target)
        result = {
            "n": 12,
            "r": 0.02,
            "tau_over_n": 1,
            "circuits": len(new),
            "mean_radial": w.mean(),
            "se_radial": w.std(ddof=1) / len(w) ** 0.5,
            "lower95": bound,
            "paper2b": target,
            "p_upper": p,
        }
        write_csv(out / "figure2b_confirmation.csv", result.keys(), [result])


def summarize(rows, reference, repeats, cap=None):
    groups = defaultdict(list)
    for z in (rows if cap is None else select(rows, cap)):
        groups[z["n"], z["r"]].append(z)
    rng = np.random.default_rng([haar.SEED, 76])
    cells, slopes, samples, design = [], [], {}, []
    for (n, r), values in sorted(groups.items()):
        mean, boot = sample(values, rng, repeats)
        samples[n, r] = boot
        paper = reference[n, r]
        # Three one-sided limits cover both lower witnesses and the upper estimate.
        tail = 0.05 / 3
        lower95 = max(np.quantile(boot[:, 1], tail), np.quantile(boot[:, 2], tail))
        upper95 = np.quantile(boot[:, 0], 1 - tail)
        gpu = [z["histories"] for z in values if z["study"] == "formal"]
        if gpu:
            seeds = sorted(z["circuit"] for z in values if z["study"] == "formal")
            if seeds != list(range(seeds[0], seeds[-1] + 1)) or len(set(gpu)) != 1:
                raise ValueError(
                    "The design requires a contiguous, balanced seed range"
                )
            batch = next(z["batch"] for z in values if z["study"] == "formal")
            design.append(
                {
                    "n": n,
                    "r": r,
                    "start": seeds[0],
                    "stop": seeds[-1] + 1,
                    "batch": batch,
                    "histories": gpu[0],
                }
            )
        cells.append(
            {
                "n": n,
                "r": r,
                "circuits": len(values),
                "gpu_circuits": len(gpu),
                "gpu_histories_per_circuit": gpu[0] if gpu else 0,
                "exact_circuits": sum(z["exact"] for z in values),
                "histories": sum(z["histories"] for z in values),
                "upper": mean[0],
                "upper_se": boot[:, 0].std(ddof=1),
                "dual": mean[1],
                "radial": mean[2],
                "lower95": lower95,
                "upper95": upper95,
                "paper2a": paper[0],
                "paper2b": paper[1],
            }
        )
    for r in haar.SIZE_RATES:
        points = [z for z in cells if z["r"] == r]
        if len(points) != 9:
            continue
        sizes = np.array([z["n"] for z in points])
        center = sizes - sizes.mean()
        weights = -center / np.sum(center**2)
        plugin = np.array([z["upper"] for z in points])
        paper = np.array([z["paper2b"] for z in points])
        bs = np.stack([samples[n, r] for n in sizes], axis=1)
        if bs[:, :, 2].min() <= 0:
            raise ValueError("Unresolved positive radial witness")
        lo, hi = linear_bounds(weights, bs[:, :, 2], bs[:, :, 0])
        # Curvature is the N^2 coefficient in an unweighted quadratic log-distance fit.
        quad = np.linalg.pinv(
            np.column_stack((np.ones(len(sizes)), center, center**2))
        )[2]
        clo, chi = linear_bounds(quad, bs[:, :, 2], bs[:, :, 0])
        lam = weights @ np.log(plugin)
        intercept = np.log(plugin).mean() + lam * sizes.mean()
        residual = np.log(plugin) - (intercept - lam * sizes)
        slopes.append(
            {
                "r": r,
                "lambda_tcng": lam,
                "lambda_low95": np.quantile(lo, 0.025),
                "lambda_high95": np.quantile(hi, 0.975),
                "lambda_paper2b": weights @ np.log(paper),
                "lambda_paper2a": weights @ np.log([z["paper2a"] for z in points]),
                "log_intercept": intercept,
                "log_rms": np.mean(residual**2) ** 0.5,
                "curvature_low95": np.quantile(clo, 0.025),
                "curvature_high95": np.quantile(chi, 0.975),
            }
        )
    return cells, slopes, design


def write_summary(out, result, suffix):
    cells, slopes, design = result
    if cells:
        write_csv(out / f"figure2b_points{suffix}.csv", cells[0].keys(), cells)
    if slopes:
        write_csv(out / f"figure2b_slopes{suffix}.csv", slopes[0].keys(), slopes)
    if not suffix and design:
        write_csv(out / "figure2b_design.csv", design[0].keys(), design)


def include_fixed_intervals(best, fixed):
    """Keep the precision-guided refinements from narrowing fixed-design inference."""
    cells, slopes, _ = best
    fixed_cells = {(z["r"], z["n"]): z for z in fixed[0]}
    fixed_slopes = {z["r"]: z for z in fixed[1]}
    for z in cells:
        if z["r"] == 0.30 and (0.30, z["n"]) in fixed_cells:
            other = fixed_cells[0.30, z["n"]]
            z["lower95"] = min(z["lower95"], other["lower95"])
            z["upper95"] = max(z["upper95"], other["upper95"])
    for z in slopes:
        if z["r"] == 0.30 and 0.30 in fixed_slopes:
            other = fixed_slopes[0.30]
            for field in ("lambda_low95", "curvature_low95"):
                z[field] = min(z[field], other[field])
            for field in ("lambda_high95", "curvature_high95"):
                z[field] = max(z[field], other[field])


def report(circuits, out, repeats=10000):
    """Rebuild every size-study comparison from one set of per-circuit observations."""
    rows = read_rows(circuits)
    source = Path(__file__).resolve().parent / "reference" / "figure2b_reference.csv"
    with source.open() as stream:
        ref = {
            (int(z["n"]), float(z["r"])): (float(z["figure2a"]), float(z["figure2b"]))
            for z in csv.DictReader(stream)
        }
    fixed = summarize(rows, ref, repeats, 1024)
    best = summarize(rows, ref, repeats, 8192)
    include_fixed_intervals(best, fixed)
    write_summary(out, fixed, "_1024")
    write_summary(out, best, "")
    sensitivity(rows, ref, out, repeats)
    disorder = [z for z in rows if z["study"] == "disorder"]
    estimates = summarize(disorder, ref, repeats)[1]
    write_csv(out / "figure2b_disorder.csv", estimates[0].keys(), estimates)
