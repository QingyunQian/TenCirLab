"""Born trajectories and the two fourth moments of the Haar circuit."""

import argparse
import csv
from functools import lru_cache
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorcircuit as tc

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


def dicke_basis(k):
    basis = np.zeros((2**k, k + 1))
    for i in range(2**k):
        weight = i.bit_count()
        basis[i, weight] = 1 / np.sqrt(comb(k, weight))
    return basis


def references(k):
    basis = dicke_basis(k)
    return basis @ basis.T / (k + 1), np.eye(2**k) / 2**k


def distance(a, b):
    return np.abs(np.linalg.eigvalsh(a - b)).sum() / 2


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


def point(n, rate, i, part, shots, batch_size=16):
    prepare, te, pe, _ = kernels(n)
    gates, masks, rng = inputs(n, rate, i, 2 if part in ("te", "convergence") else 4)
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
        path = out / f"{part}_{n}.csv"
        done = {}
        if path.exists():
            with path.open() as f:
                done = {
                    (float(row["r"]), int(row["circuit"])): int(row["histories"])
                    for row in csv.DictReader(f)
                }
        with path.open("a", newline="") as f:
            writer = csv.writer(f)
            if not f.tell():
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
                        if done[rate, i] != per_circuit:
                            raise ValueError(
                                "Change the history count in a new records directory."
                            )
                        continue
                    start = perf_counter()
                    obs = point(n, rate, i, part, per_circuit, batch_size)
                    writer.writerow(
                        (n, rate, i, per_circuit, *obs, perf_counter() - start)
                    )
                    f.flush()
                print(part, n, rate, flush=True)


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
    run(
        args.ensemble,
        args.out,
        {n: (args.circuits, shots, selected) for n in sizes},
        args.batch,
    )


if __name__ == "__main__":
    paper_scan()
