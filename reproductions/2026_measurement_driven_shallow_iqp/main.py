"""
Reproduction of "Measurement-Driven Quantum Advantages in Shallow Circuits"
Link: https://arxiv.org/abs/2505.04705

Description:
This script reproduces Figures 2(a,b) and 3(b) using TenCirLab components.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

import figures
import grid_paths as grid
from iqp_models import SEED, collision_terms, local_cx
from tencirlab.iqp import iqp_probabilities, z_architectures

HERE = Path(__file__).resolve().parent
SCALES = {
    "test": (5, 2, 6, ({5: 4, 8: 4}, {6: 4, 9: 4})),
    "default": (
        41,
        8,
        2000,
        (
            {5: 192, 8: 192, 13: 192, 18: 128, 25: 96},
            {6: 192, 9: 192, 12: 192, 16: 128, 20: 128, 25: 96},
        ),
    ),
}
MODELS = ("MD IQP", "Z + CNOT", "Z + CZ + SWAP")


def mp_distance(eigenvalues):
    """Kolmogorov distance to the aspect-one Marchenko-Pastur distribution."""
    w = np.sort(eigenvalues)
    angle = np.arcsin(np.sqrt(np.clip(w, 0, 4)) / 2)
    cdf = (2 * angle + np.sin(2 * angle)) / np.pi
    grid_cdf = np.arange(1, len(w) + 1) / len(w)
    return float(max(np.max(grid_cdf - cdf), np.max(cdf - grid_cdf + 1 / len(w))))


def gf2_rank(matrix):
    pivots = {}
    for row in np.packbits(matrix, axis=1, bitorder="little"):
        value = int.from_bytes(row.tobytes(), "little")
        while value:
            leading = value.bit_length() - 1
            if leading not in pivots:
                pivots[leading] = value
                break
            value ^= pivots[leading]
    return len(pivots)


def diagnostics(architecture, rng):
    n = len(architecture)
    signs = 2.0 * architecture - 1
    spectrum = np.linalg.eigvalsh(signs @ signs.T / n)
    k = min(32, n // 2)
    ranks = []
    for _ in range(64):
        sample = architecture[np.ix_(rng.choice(n, k, False), rng.choice(n, k, False))]
        ranks.append(gf2_rank(sample))
    i = rng.integers(n, size=256)
    j = (i + rng.integers(1, n, size=256)) % n
    return spectrum, {
        "mp_ks": mp_distance(spectrum),
        "largest_eigenvalue": float(spectrum[-1]),
        "fraction_above_four": float(np.mean(spectrum > 4)),
        "row_weight": float(architecture.sum(axis=1).mean() / n),
        "row_weight_sd": float(architecture.sum(axis=1).std() / np.sqrt(n / 4)),
        "column_weight_sd": float(architecture.sum(axis=0).std() / np.sqrt(n / 4)),
        "row_distance": float(np.mean(architecture[i] != architecture[j])),
        "column_distance": float(np.mean(architecture[:, i] != architecture[:, j])),
        "submatrix_order": k,
        "near_full_rank_fraction": float(np.mean(np.array(ranks) >= k - 2)),
    }


def spectra(side, trials, reroutes):
    n = (side * side + 1) // 2
    values, rows = [], []
    for model in range(2):
        repeated = []
        for rep in range(trials):
            rng = np.random.default_rng([SEED, 2, side, model, rep])
            gates = (
                grid.staircase(side, 4, rng, reroutes)
                if model == 0
                else local_cx(n, 32, rng)
            )
            matrix = z_architectures(n, [gates])[0]
            eig, row = diagnostics(matrix, rng)
            repeated.append(eig)
            rows.append(
                {"model": MODELS[model], "sample": rep, "system_qubits": n, **row}
            )
        values.append(np.asarray(repeated))
    return values, rows


def spectrum_comparison(spectra_values):
    with (HERE / "reference" / "paper_spectrum_bins.csv").open() as stream:
        published = list(csv.DictReader(stream))
    edges = np.array(
        [float(p["left"]) for p in published] + [float(published[-1]["right"])]
    )
    columns = {}
    for model, values in zip(("md", "local"), spectra_values):
        histogram = np.histogram(values, bins=edges)[0]
        columns[model] = histogram / (histogram.sum() * np.diff(edges))
    comparisons = [
        {
            "left": edges[i],
            "right": edges[i + 1],
            "md_density": columns["md"][i],
            "local_density": columns["local"][i],
            "paper_md_density": float(z["md_density"]),
            "paper_local_density": float(z["local_density"]),
        }
        for i, z in enumerate(published)
    ]
    return edges, comparisons


@jax.jit
def collision_observables(probability):
    return jnp.stack((jnp.sum(probability), jnp.vdot(probability, probability)))


def collision_cell(n, model, first, stop, reroutes, control_depth=32):
    for rep in range(first, stop):
        masks, angles = collision_terms(n, model, rep, reroutes, control_depth)
        p = iqp_probabilities(n, masks, angles)
        norm, chi = np.asarray(collision_observables(p))
        ratio = chi * (2**n + 1) / 2
        yield {
            "n": n,
            "model": MODELS[model],
            "sample": rep,
            "norm": norm,
            "chi": chi,
            "ratio": ratio,
            "absolute_deviation": abs(ratio - 1),
        }


def setup():
    tc.set_backend("jax")
    tc.set_dtype("complex128")


def collision_batch(task):
    return list(collision_cell(*task))


def collisions(sizes, reroutes, workers, control_depth):
    tasks = [
        (n, model, first, min(first + 16, trials), reroutes, control_depth)
        for model in range(len(MODELS))
        for n, trials in sizes[int(model != 0)].items()
        for first in range(0, trials, 16)
    ]
    if workers == 1:
        return [row for task in tasks for row in collision_batch(task)]
    with ProcessPoolExecutor(
        workers, mp_context=get_context("spawn"), initializer=setup
    ) as pool:
        return [row for batch in pool.map(collision_batch, tasks) for row in batch]


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, reference):
    groups = []
    for n in sorted({z["n"] for z in rows}):
        for name in MODELS:
            data = [z for z in rows if z["n"] == n and z["model"] == name]
            if not data:
                continue
            values = np.array([z["ratio"] for z in data])
            rng = np.random.default_rng([SEED, 4, n, MODELS.index(name)])
            boot = values[rng.integers(len(values), size=(4000, len(values)))].mean(
                axis=1
            )
            low, high = np.quantile(boot, [0.025, 0.975])
            deviation = np.abs(values - 1)
            visible = deviation[(deviation >= 3e-4) & (deviation <= 30)]
            median_interval = (None, None)
            if visible.size:
                draws = rng.choice(visible, size=(4000, visible.size))
                median_interval = np.quantile(np.median(draws, axis=1), [0.025, 0.975])
            ref = reference.get((n, name), {})
            groups.append(
                {
                    "n": n,
                    "model": name,
                    "circuits": len(values),
                    "mean_ratio": values.mean(),
                    "mean_low95": low,
                    "mean_high95": high,
                    "median_absolute_deviation": np.median(deviation),
                    "visible_circuits": len(visible),
                    "visible_median": np.median(visible) if len(visible) else None,
                    "visible_median_low95": median_interval[0],
                    "visible_median_high95": median_interval[1],
                    "paper_visible_median": ref.get("median"),
                    "paper_visible_q25": ref.get("q25"),
                    "paper_visible_q75": ref.get("q75"),
                    "max_norm_error": max(abs(z["norm"] - 1) for z in data),
                }
            )
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--control-depth",
        type=int,
        choices=(16, 32),
        default=32,
        help="Total native two-qubit layers for the two local controls.",
    )
    parser.add_argument(
        "--circuits-per-size",
        type=int,
        help="Use the same independent circuit count at every size.",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Independent exact IQP batches."
    )
    args = parser.parse_args()
    setup()
    side, trials, reroutes, sizes = SCALES[args.scale]
    if (
        args.control_depth != 32 or args.circuits_per_size is not None
    ) and args.out is None:
        parser.error("select --out for a custom depth or circuit count")
    if args.circuits_per_size is not None:
        sizes = tuple(dict.fromkeys(group, args.circuits_per_size) for group in sizes)
    out = args.out or HERE / ("outputs" if args.scale == "default" else "test-output")
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    path = grid.hamiltonian_path(5, np.random.default_rng([SEED, 1]), reroutes)
    values, diag = spectra(side, trials, reroutes)
    np.savez_compressed(out / "spectra.npz", path=path, md=values[0], local=values[1])
    write_csv(out / "architecture.csv", diag)
    print(f"Architecture diagnostics complete for {side} x {side}.", flush=True)
    records = collisions(sizes, reroutes, args.workers, args.control_depth)
    write_csv(out / "collisions.csv", records)
    with (HERE / "reference" / "paper_collision_markers.csv").open() as stream:
        reference = {(int(v["n"]), v["model"]): v for v in csv.DictReader(stream)}
    write_csv(out / "collision_summary.csv", summarize(records, reference))
    edges, binned = spectrum_comparison(values)
    write_csv(out / "spectrum_comparison.csv", binned)
    figures.architecture(out / "result.png", path, values, edges)
    figures.collision(out / "figure3b.png", records)
    print(f"Completed {args.scale} in {perf_counter()-start:.1f} s")


if __name__ == "__main__":
    main()
