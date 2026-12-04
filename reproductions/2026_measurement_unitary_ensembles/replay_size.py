"""Generate the Figure 2(b) circuit records from the archived sampling design."""

import argparse
import csv
from itertools import chain
from pathlib import Path

import numpy as np

import cpu_reference
import haar_scan as haar
import size_statistics

from tencirlab.measurement_instruments import (
    conditional_fourth_moments,
    measurement_routes,
)
from tencirlab.monitored_circuits import evolve

FIELDS = (
    "study",
    "n",
    "r",
    "circuit",
    "tau_over_n",
    "batch",
    "histories",
    "exact",
    "measurement_bits",
    "upper",
    "dual",
    "radial",
)
LEVELS = (256, 512, 1024, 2048, 4096, 8192)
DESIGN = Path(__file__).resolve().parent / "reference" / "sampling_design.csv"


def circuit_records(design, index):
    study, n, rate = design["study"], int(design["n"]), float(design["r"])
    warm, batch, histories, exact = (
        int(design[k]) for k in ("tau_over_n", "batch", "histories", "exact")
    )
    gates, masks, _ = haar.inputs(n, rate, index, 2)
    initial = haar.kernels(n)[0](gates[:n])
    if warm > 1:
        rng = np.random.default_rng([haar.SEED, 72, n, round(1000 * rate), index])
        extra = haar.haar_gates(rng, ((warm - 1) * n, n // 2))
        initial = evolve(initial, extra, start_parity=n % 2)
    parity = warm * n % 2
    bits = sum(int(mask).bit_count() for mask in masks)
    direct, drift = [], []
    if study == "formal":
        routes = measurement_routes(n, masks)
    else:
        initial = np.asarray(initial)
        ops = cpu_reference.schedule(n, gates[n:], masks, parity)
        if exact:
            value = cpu_reference.exact_moments(initial, ops, n)
            direct.append(value)
            drift.append(value)
    for block in range(histories // batch):
        stream = 74 if study == "formal" else 73
        rng = np.random.default_rng(
            [haar.SEED, stream, n, round(1000 * rate), index, batch, block]
        )
        if study == "formal":
            uniforms = rng.random((2 * n, (n + 4) // 5, batch))
            observed = conditional_fourth_moments(
                initial, gates[n:], routes, uniforms, parity
            )
        else:
            observed = cpu_reference.batch_moments(initial, ops, n, batch, rng)
        terminal, conditional = map(np.asarray, observed)
        direct.append(terminal)
        drift.append(conditional)
    if rate == 0.30 and study in ("formal", "strong", "high2k", "deep") and not exact:
        levels = [h for h in LEVELS if h <= histories]
    else:
        levels = [histories]
    for h in levels:
        stop = 1 if exact else h // batch
        estimates = size_statistics.resolved(
            np.array(direct[:stop]), np.array(drift[:stop]), rate, bool(exact)
        )
        yield (study, n, rate, index, warm, batch, h, exact, bits, *estimates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=DESIGN)
    parser.add_argument(
        "--study", nargs="+", help="Run only named studies, e.g. formal or confirm."
    )
    parser.add_argument("--n", type=int, nargs="+")
    parser.add_argument("--rate", type=float, nargs="+")
    parser.add_argument("--first", type=int, help="First circuit index, inclusive.")
    parser.add_argument("--stop", type=int, help="Last circuit index, exclusive.")
    parser.add_argument(
        "--out", type=Path, required=True, help="New CSV for selected jobs."
    )
    args = parser.parse_args()
    haar.setup()
    with args.design.open() as inp, args.out.open("x", newline="") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(FIELDS)
        for row in csv.DictReader(inp):
            n, rate = int(row["n"]), float(row["r"])
            if args.study and row["study"] not in args.study:
                continue
            if (args.n and n not in args.n) or (args.rate and rate not in args.rate):
                continue
            start, stop = int(row["start"]), int(row["stop"])
            start = max(start, args.first) if args.first is not None else start
            stop = min(stop, args.stop) if args.stop is not None else stop
            writer.writerows(
                chain.from_iterable(circuit_records(row, i) for i in range(start, stop))
            )
            dest.flush()


if __name__ == "__main__":
    main()
