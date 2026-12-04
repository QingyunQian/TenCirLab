"""Born trajectories and the two fourth moments of the Haar circuit."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorcircuit as tc

from size_statistics import references, distance, point_summary, resolved
from tencirlab.measurement_instruments import (
    conditional_fourth_moments,
    measurement_routes,
)
from tencirlab.monitored_circuits import evolve
from tencirlab.projected_ensembles import projected_moment

SEED = 261117322
RATES = (0.02, 0.04, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.24, 0.30, 0.40, 0.50)
SIZE_RATES = (0.02, 0.10, 0.20, 0.30)


def setup():
    tc.set_backend("jax")
    tc.set_dtype("complex128")


def haar_gates(rng, shape):
    """Unrestricted Haar U(4) gates from complex Ginibre QR with fixed phases."""
    z = rng.normal(size=(*shape, 4, 4)) + 1j * rng.normal(size=(*shape, 4, 4))
    q, upper = np.linalg.qr(z)
    d = np.diagonal(upper, axis1=-2, axis2=-1)
    return q * (d / np.abs(d))[..., None, :]


def inputs(n, rate, i, stream):
    gate_key, mask_key, history_key = np.random.SeedSequence(
        [SEED, stream, n, round(1000 * rate), i]
    ).spawn(3)
    gates = haar_gates(np.random.default_rng(gate_key), (3 * n, n // 2))
    sites = np.random.default_rng(mask_key).random((2 * n, n)) < rate
    masks = (sites @ (1 << np.arange(n - 1, -1, -1))).astype(np.int32)
    return gates, masks, np.random.default_rng(history_key)


def trajectory_moment(psi):
    """Use the full four-copy space for a mixed reference."""
    b = tc.backend
    rho = psi @ b.adjoint(psi)
    pair = b.kron(rho, rho)
    return b.kron(pair, pair)


@lru_cache(maxsize=None)
def kernels(n):
    b = tc.backend
    circ = tc.Circuit(n + 1)
    circ.h(0)  # pylint: disable=no-member
    circ.cnot(0, 1)  # pylint: disable=no-member
    initial = b.reshape(circ.state(), (2, 2**n))

    def prepare(gates):
        return evolve(initial, gates)

    def history(state, gates, masks, u):
        return evolve(state, gates, masks, u, n % 2)

    def te(state, gates, masks, uniforms):
        def observe(u):
            return trajectory_moment(history(state, gates, masks, u))

        return b.sum(b.vmap(observe)(uniforms), axis=0)

    def pe(state, gates, masks, u):
        delta = projected_moment(history(state, gates, masks, u), 4) - b.eye(5) / 5
        return b.sum(b.abs(b.eigvalsh(delta))) / 2

    return b.jit(prepare), b.jit(te), b.jit(pe), b.jit(history)


def grouped_blocks(initial, gates, masks, parity, n, rate, index, batch, histories):
    """Generate independent batches for the shared conditional fourth moment."""
    routes = measurement_routes(n, masks)
    for block, first in enumerate(range(0, histories, batch)):
        count = min(batch, histories - first)
        rng = np.random.default_rng(
            [SEED, 74, n, round(1000 * rate), index, batch, block]
        )
        uniforms = rng.random((len(masks), (n + 4) // 5, count))
        terminal, conditional = conditional_fourth_moments(
            initial, gates, routes, uniforms, parity
        )
        yield np.asarray(terminal), np.asarray(conditional), count


def rate_record(n, rate, index, histories, batch_size):
    """Bound both target distances on one fixed circuit before averaging circuits."""
    gates, masks, _ = inputs(n, rate, index, 2)
    if not np.any(masks):
        # The unmeasured reference stays maximally mixed for every system unitary.
        zero = np.zeros((1, 31))
        estimates = resolved(zero, zero, exact=True)
        used, exact = 0, 1
    else:
        state = kernels(n)[0](gates[:n])
        batch = min(batch_size, max(1, histories // 2))
        direct, drift, counts = zip(
            *grouped_blocks(
                state, gates[n:], masks, n % 2, n, rate, index, batch, histories
            )
        )
        estimates = resolved(direct, drift, weights=counts)
        used, exact = histories, 0
    return (
        min(batch_size, max(1, histories // 2)),
        used,
        exact,
        *estimates["te_h"],
        *estimates["te_i"],
    )


def terminal_record(n, rate, i, part, shots, batch_size=16):
    """Direct terminal estimator for the PE and the nested TE bias diagnostic."""
    if part not in ("pe", "convergence"):
        raise ValueError("Use a PE record or an explicit direct convergence check.")
    prepare, te, pe, _ = kernels(n)
    gates, masks, rng = inputs(n, rate, i, 2 if part == "convergence" else 4)
    state = prepare(gates[:n])
    if part == "pe":
        val = float(pe(state, gates[n:], masks, rng.random(2 * n)))
        return (None, None, None, None, val)
    haar, ident = references(4)
    total = np.zeros_like(haar, dtype=complex)
    marks = {}
    batch = min(batch_size, max(1, shots // 4))
    for first in range(0, shots, batch):
        count = min(batch, shots - first)
        uniforms = rng.random((count, 2 * n))
        total += np.asarray(te(state, gates[n:], masks, uniforms))
        used = first + count
        if used in (shots // 4, shots // 2, shots):
            marks[used] = distance(total / used, haar)
    return (
        marks[shots],
        distance(total / shots, ident),
        marks.get(shots // 4),
        marks.get(shots // 2),
        None,
    )


def plan(scale, part):
    if scale == "test":
        if part == "convergence":
            return {4: (4, 16, (0.3,))}
        return {n: (4, 8, (0.0, 0.02, 0.1, 0.16, 0.2, 0.3, 1.0)) for n in (4, 6)}
    if part == "convergence":
        return {12: (8, 1024, (0.30,))}
    if part == "te":
        return {
            8: (16, 128, (0.0, *RATES)),
            10: (16, 128, (0.0, *RATES)),
            12: (16, 128, (0.0, *RATES)),
            14: (8, 64, SIZE_RATES),
        }
    return {
        12: (128, 1, RATES),
        14: (128, 1, RATES),
        16: (32, 1, RATES),
        18: (24, 1, SIZE_RATES),
    }


def run(part, out, grid, batch_size=16):
    setup()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for n, (circuits, shots, rates) in grid.items():
        if not rates:
            continue
        prefix = "te_bounds" if part == "te" else part
        path = out / f"{prefix}_{n}.csv"
        done = {}
        if path.exists():
            with path.open() as f:
                done = {
                    (float(row["r"]), int(row["circuit"])): (
                        int(row["histories"]),
                        int(row.get("batch", 0)),
                    )
                    for row in csv.DictReader(f)
                }
        with path.open("a", newline="") as f:
            writer = csv.writer(f)
            if not f.tell():
                if part == "te":
                    writer.writerow(
                        (
                            "n",
                            "r",
                            "circuit",
                            "histories",
                            "batch",
                            "sampled",
                            "exact",
                            "te_h",
                            "te_h_dual",
                            "te_h_radial",
                            "te_i",
                            "te_i_dual",
                            "te_i_radial",
                            "seconds",
                        )
                    )
                else:
                    writer.writerow(
                        (
                            "n",
                            "r",
                            "circuit",
                            "histories",
                            "te_h",
                            "te_i",
                            "te_h_quarter",
                            "te_h_half",
                            "pe_h",
                            "seconds",
                        )
                    )
            for rate in rates:
                count = 1 if rate == 0 and part != "pe" else circuits
                per_circuit = 1 if rate == 0 or part == "pe" else shots
                for i in range(count):
                    if (rate, i) in done:
                        batch = (
                            min(batch_size, max(1, per_circuit // 2))
                            if part == "te"
                            else 0
                        )
                        if done[rate, i] != (per_circuit, batch):
                            raise ValueError(
                                "History count or batch changed. Use a new records directory."
                            )
                        continue
                    start = perf_counter()
                    obs = (
                        rate_record(n, rate, i, per_circuit, batch_size)
                        if part == "te"
                        else terminal_record(n, rate, i, part, per_circuit, batch_size)
                    )
                    writer.writerow(
                        (n, rate, i, per_circuit, *obs, perf_counter() - start)
                    )
                    f.flush()
                print(part, n, rate, flush=True)


def rate_estimates(path, n, count, shots, rates, repeats):
    """Average bounded circuit observations at each requested measurement rate."""
    with path.open() as stream:
        records = list(csv.DictReader(stream))
    for rate in rates:
        group = [row for row in records if float(row["r"]) == rate]
        expected = 1 if rate == 0 else count
        histories = 1 if rate == 0 else shots
        if sorted(int(x["circuit"]) for x in group) != list(range(expected)) or any(
            int(x["histories"]) != histories for x in group
        ):
            raise ValueError(f"Incomplete rate scan at N={n}, r={rate}")
        for target in ("te_h", "te_i"):
            values = [
                {
                    "study": "rate",
                    "upper": float(z[target]),
                    "dual": float(z[target + "_dual"]),
                    "radial": float(z[target + "_radial"]),
                }
                for z in group
            ]
            rng = np.random.default_rng([SEED, 76, n, round(1000 * rate)])
            stats, _ = point_summary(values, rng, repeats)
            yield {
                "n": n,
                "r": rate,
                "observable": target,
                "circuits": expected,
                "histories_per_circuit": histories,
                "histories": sum(int(z["sampled"]) for z in group),
                "exact_circuits": sum(int(z["exact"]) for z in group),
                **stats,
            }


def paper_scan():
    """Optional Figure 2(a) or Figure 4 scan on the authors' vector-marker grid."""
    parser = argparse.ArgumentParser(description=paper_scan.__doc__)
    parser.add_argument("--ensemble", choices=("te", "pe"), required=True)
    parser.add_argument(
        "--sizes", nargs="+", type=int, help="Default: all paper sizes."
    )
    parser.add_argument(
        "--rates", nargs="+", type=float, help="Default: all paper rates."
    )
    parser.add_argument("--circuits", type=int, required=True)
    parser.add_argument(
        "--histories",
        type=int,
        help="Born histories per fixed trajectory-ensemble circuit.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Maximum number of simultaneous histories.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    te = args.ensemble == "te"
    shots = args.histories if args.histories is not None else (128 if te else 1)
    if min(args.circuits, shots, args.batch) < 1 or (not te and shots != 1):
        parser.error(
            "Use positive counts and one history per projected-ensemble circuit."
        )
    rates = [2, 4, 6, 8, *range(10, 21), 22, 24, 26, 28, 30]
    rates = [0, *rates, 40, 50] if te else [*rates, 32, 34, 36, 38, 40, 50]
    sizes = args.sizes or (range(12, 21) if te else range(12, 25, 2))
    selected = args.rates or tuple(r / 100 for r in rates)
    grid = {n: (args.circuits, shots, selected) for n in sizes}
    run(args.ensemble, args.out, grid, args.batch)
    if te:
        points = [
            row
            for n, (count, h, rates) in grid.items()
            for row in rate_estimates(
                args.out / f"te_bounds_{n}.csv", n, count, h, rates, 10000
            )
        ]
        with (args.out / "te_estimates.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, points[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(points)


if __name__ == "__main__":
    paper_scan()
