"""Combine independent circuit estimates, confidence intervals and paper markers."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, xlogy  # pylint: disable=no-name-in-module
from scipy.stats import chi2

import clifford_scan as clifford
import haar_scan as haar


def read(path):
    with path.open() as src:
        return list(csv.DictReader(src))


def mean_sem(values):
    x = np.asarray(values)
    return float(x.mean()), (
        float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else 0.0
    )


def wilson(success, n):
    z = NormalDist().inv_cdf(0.975)
    q = success / n
    den = 1 + z * z / n
    center = (q + z * z / (2 * n)) / den
    width = z * np.sqrt(q * (1 - q) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - width), min(1.0, center + width)


def clifford_fit(counts, min_size, window):
    """Local binomial finite-size scaling fit with a free crossing probability."""
    ns, rs, mixed, totals = np.array(
        [
            (n, r, h[0], h.sum())
            for (n, r), h in counts.items()
            if n >= min_size and window[0] <= r <= window[1]
        ]
    ).T
    logn = np.log(ns / 64)

    def model(par):
        shift, log_slope, rc, log_nu = par
        nu = np.exp(log_nu)
        slope = np.exp(log_slope + logn / nu)
        offset = (rs - rc) * slope
        z = shift - offset
        jac = np.array([np.ones_like(rs), -offset, slope, offset * logn / nu]).T
        return z, jac

    def objective(par):
        z, jac = model(par)
        return np.sum(totals * np.logaddexp(0, z) - mixed * z), jac.T @ (
            totals * expit(z) - mixed
        )

    fit = minimize(
        objective,
        [0, np.log(80), np.median(rs), 0.0],
        jac=True,
        method="L-BFGS-B",
        bounds=[(-8, 8), (0, 8), (0.10, 0.22), (np.log(0.4), np.log(4.0))],
        options={"ftol": 1e-13, "gtol": 1e-7},
    )
    assert fit.success, fit.message
    z, jac = model(fit.x)
    p = expit(z)
    cov = np.linalg.inv(jac.T @ ((totals * p * (1 - p))[:, None] * jac))
    errors = np.sqrt(np.diag(cov))
    saturated = -np.sum(
        xlogy(mixed, mixed / totals) + xlogy(totals - mixed, 1 - mixed / totals)
    )
    deviance = 2 * (fit.fun - saturated)
    dof = len(rs) - len(fit.x)
    rc, lognu = fit.x[2:]
    return {
        "minimum_n": min_size,
        "r_window": window,
        "rc": rc,
        "nu": np.exp(lognu),
        "q_at_rc": expit(fit.x[0]),
        "rc_95": (rc - 1.96 * errors[2], rc + 1.96 * errors[2]),
        "nu_95": np.exp([lognu - 1.96 * errors[3], lognu + 1.96 * errors[3]]).tolist(),
        "deviance": deviance,
        "dof": dof,
        "goodness_of_fit_p": chi2.sf(deviance, dof),
    }


def summarize(records, scale, out, shared):
    paper = {
        (int(x["n"]), float(x["r"]), x["observable"]): float(x["paper_marker"])
        for x in read(
            (Path(__file__).resolve().parent / "reference" / "paper_points.csv")
        )
    }
    rows = []
    details = {"scale": scale, "seed": haar.SEED}
    elapsed = defaultdict(float)

    def add(n, r, s, c, shots, value, se, lo, hi, **extra):
        ref = paper.get((n, r, s))
        rows.append(
            {
                "n": n,
                "r": r,
                "observable": s,
                "circuits": c,
                "histories_per_circuit": shots,
                "value": float(value),
                "sem": se,
                "lower95": float(lo),
                "upper95": float(hi),
                "paper_marker": ref,
                "difference": float(value) - ref if ref is not None else None,
                **extra,
            }
        )

    for n, (count, shots, rates) in haar.plan(scale, "te").items():
        missing = [
            r
            for r in rates
            if any((n, r, target) not in shared for target in ("te_h", "te_i"))
        ]
        independent = {}
        if missing:
            path = records / f"te_bounds_{n}.csv"
            elapsed["te"] += sum(
                float(z["seconds"]) for z in read(path) if float(z["r"]) in missing
            )
            independent = {
                (z["r"], z["observable"]): z
                for z in haar.rate_estimates(
                    path, n, count, shots, missing, 128 if scale == "test" else 10000
                )
            }
        for rate in rates:
            for target in ("te_h", "te_i"):
                value = shared.get((n, rate, target))
                source = "size study"
                if value is None:
                    value = independent[rate, target]
                    source = "rate scan"
                add(
                    n,
                    rate,
                    target,
                    value["circuits"],
                    value.get("histories_per_circuit"),
                    value["upper"],
                    value["upper_se"],
                    value["lower95"],
                    value["upper95"],
                    source=source,
                    sampled_histories=value["histories"],
                    exact_circuits=value["exact_circuits"],
                    dual=value["dual"],
                    radial=value["radial"],
                )
    for n, (count, _, rates) in haar.plan(scale, "pe").items():
        by_rate = defaultdict(list)
        for row in read(records / f"pe_{n}.csv"):
            by_rate[float(row["r"])].append(row)
            elapsed["pe"] += float(row["seconds"])
        assert set(by_rate) == set(rates)
        for rate, group in by_rate.items():
            assert sorted(int(x["circuit"]) for x in group) == list(range(count))
            assert all(int(x["histories"]) == 1 for x in group)
            avg, se = mean_sem([float(x["pe_h"]) for x in group])
            add(n, rate, "pe_h", count, 1, avg, se, avg - 1.96 * se, avg + 1.96 * se)
    counts = defaultdict(lambda: np.zeros(4, dtype=int))
    blocks = defaultdict(set)
    for x in read(records / "clifford.csv"):
        elapsed["clifford_worker"] += float(x["seconds"])
        key = int(x["n"]), float(x["r"])
        indices = set(range(int(x["start"]), int(x["stop"])))
        assert not indices & blocks[key]
        blocks[key].update(indices)
        new = np.array([int(x[k]) for k in ("mixed", "x", "y", "z")])
        assert new.sum() == len(indices)
        counts[key] += new
    sizes, rates = clifford.plan(scale)
    assert set(counts) == {(n, r) for n in sizes for r in rates}
    for (n, rate), hist in counts.items():
        total = int(hist.sum())
        assert blocks[n, rate] == set(range(clifford.samples(n, rate, sizes[n])))
        q = hist[0] / total
        lo, hi = wilson(hist[0], total) if rate else (1.0, 1.0)
        add(n, rate, "q", total, 1, q, None, lo, hi)
        limits = zip(clifford.distances(lo), clifford.distances(hi))
        for s, val, lim in zip(("h3", "i3", "h4", "i4"), clifford.distances(q), limits):
            add(n, rate, s, total, 1, val, None, min(lim), max(lim))
    if scale == "default":
        assert sum(x["paper_marker"] is not None for x in rows) == len(paper)
        pole_counts = sum(hist for (n, r), hist in counts.items() if r >= 0.3)
        details["clifford_high_rate_counts_mixed_xyz"] = pole_counts.tolist()
        paulis = (
            np.array([[0, 1], [1, 0]]),
            np.array([[0, -1j], [1j, 0]]),
            np.diag([1, -1]),
        )
        for k in (3, 4):
            h, ident = haar.references(k)
            moment = pole_counts[0] * ident
            for weight, pauli in zip(pole_counts[1:], paulis):
                for sign in (-1, 1):
                    rho = (np.eye(2) + sign * pauli) / 2
                    a = np.ones((1, 1))
                    for _ in range(k):
                        a = np.kron(a, rho)
                    moment = moment + weight * a / 2
            details[f"clifford_empirical_h{k}"] = haar.distance(
                moment / pole_counts.sum(), h
            )
        same = [x for x in read(records / "convergence_12.csv") if float(x["r"]) == 0.3]
        assert sorted(int(x["circuit"]) for x in same) == list(range(8))
        elapsed["convergence"] = sum(float(x["seconds"]) for x in same)
        details["direct_te_h_bias_diagnostic_n12_r030_mean_sem"] = {
            1024 // div: mean_sem([float(x[key]) for x in same])
            for div, key in ((4, "te_h_quarter"), (2, "te_h_half"), (1, "te_h"))
        }
        details["paper_errors"] = {}
        for s in ("te_h", "te_i", "pe_h", "h3", "i3", "h4", "i4"):
            matched = [
                x
                for x in rows
                if x["observable"] == s and x["paper_marker"] is not None
            ]
            diff = np.array([x["difference"] for x in matched])
            details["paper_errors"][s] = {
                "points": len(diff),
                "mae": float(abs(diff).mean()),
                "max_abs": float(max(abs(diff))),
            }
        midpoints = {}
        for n in sorted(sizes):
            qrows = sorted(
                [x for x in rows if x["n"] == n and x["observable"] == "q"],
                key=lambda x: x["r"],
            )
            for left, right in zip(qrows, qrows[1:]):
                if left["value"] >= 0.5 > right["value"]:
                    midpoints[n] = left["r"] + (right["r"] - left["r"]) * (
                        0.5 - left["value"]
                    ) / (right["value"] - left["value"])
                    break
        details["clifford_finite_size_half_survival_rates"] = midpoints
        details["clifford_independent_scaling_fits"] = [
            clifford_fit(counts, 32, (0.15, 0.17)),
            clifford_fit(counts, 64, (0.15, 0.17)),
            clifford_fit(counts, 32, (0.14, 0.18)),
        ]
        details["elapsed_work_seconds"] = dict(elapsed)
        details["circuit_counts"] = {
            s: sum(x["circuits"] for x in rows if x["observable"] == s)
            for s in ("te_h", "pe_h", "q")
        }
        trajectory = [x for x in rows if x["observable"] == "te_h"]
        details["figure2a_sampled_histories"] = sum(
            x["sampled_histories"] for x in trajectory
        )
        details["figure2a_exact_circuits"] = sum(
            x["exact_circuits"] for x in trajectory
        )
        details["size_cells_shared_by_both_panels"] = sum(
            x["source"] == "size study" for x in trajectory
        )
    with (out / "estimates.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(details, indent=2) + "\n")
    return rows
