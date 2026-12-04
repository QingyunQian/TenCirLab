"""Purification in the random Clifford brickwork circuit (Fig. 3 and Appendix A)."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorcircuit as tc

from tencirlab.monitored_circuits import clifford_probe_axis, two_qubit_cliffords

SEED = 261117322
RATES = (
    0,
    0.08,
    0.12,
    0.14,
    0.15,
    0.155,
    0.16,
    0.162,
    0.166,
    0.17,
    0.18,
    0.20,
    0.24,
    0.30,
    0.40,
)


def one_circuit(n, rate, index, early=True):
    rng = np.random.default_rng([SEED, 3, n, round(1000 * rate), index])
    gates = two_qubit_cliffords()
    draws = rng.integers(len(gates), size=(3 * n, n // 2))
    measured = rng.random((2 * n, n)) < rate
    circuit = tc.StabilizerCircuit(n + 1)
    circuit.h(0)  # pylint: disable=no-member
    circuit.cnot(0, 1)  # pylint: disable=no-member
    return clifford_probe_axis(circuit, draws, measured, gates, early)


def distances(q):
    """Distances from the gate-averaged moment, using Appendix A."""
    q = np.asarray(q)
    return (
        q / 2,
        (1 - q) / 2,
        np.maximum(0.1 + 5 * q / 16, 11 * q / 16),
        11 * (1 - q) / 16,
    )


def block(job):
    n, rate, start, stop = job
    t0 = perf_counter()
    counts = np.bincount(
        [one_circuit(n, rate, i) for i in range(start, stop)], minlength=4
    )
    return (n, rate, start, stop, *counts, perf_counter() - t0)


def plan(scale):
    if scale == "test":
        return {6: 4, 8: 4}, (0, 0.14, 0.15, 0.16, 0.17, 0.18, 0.4)
    return {32: 192, 64: 144, 128: 96, 256: 48, 512: 24}, RATES


def samples(n, rate, count):
    if rate == 0:
        return 1
    if 0.14 <= rate <= 0.18 and n in (256, 512):
        return 128 if n == 256 else 96
    return count


def run(scale, out, workers):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sizes, rates = plan(scale)
    path = out / "clifford.csv"
    done = set()
    if path.exists():
        with path.open() as src:
            done = {
                (int(row["n"]), float(row["r"]), int(row["start"]), int(row["stop"]))
                for row in csv.DictReader(src)
            }
    jobs = []
    for n, count in sizes.items():
        for rate in rates:
            total = samples(n, rate, count)
            jobs.extend((n, rate, i, min(i + 8, total)) for i in range(0, total, 8))
    with (
        path.open("a", newline="") as dest,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        writer = csv.writer(dest)
        if not dest.tell():
            writer.writerow(
                ("n", "r", "start", "stop", "mixed", "x", "y", "z", "seconds")
            )
        for values in pool.map(block, (j for j in jobs if j not in done), chunksize=1):
            writer.writerow(values)
            dest.flush()
