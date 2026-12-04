"""Generate the Figure 2(b) circuit records from the archived sampling design."""

import argparse
import csv
from pathlib import Path

import numpy as np

import cpu_reference
import haar_scan as haar
import size_statistics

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
    "other_upper",
    "other_dual",
    "other_radial",
)
LEVELS = (256, 512, 1024, 2048, 4096, 8192)
DESIGN = Path(__file__).resolve().parent / "reference" / "sampling_design.csv"


def circuit_records(design, index):
    study, n, rate = design["study"], int(design["n"]), float(design["r"])
    warm, batch, histories, exact = (
        int(design[k]) for k in ("tau_over_n", "batch", "histories", "exact")
    )
    if batch < 1 or histories < 0 or histories % batch:
        raise ValueError("Use complete positive batches for sampled histories.")
    if bool(exact) != (histories == 0) or (exact and study == "formal"):
        raise ValueError("Zero sampled histories require an exact CPU tree.")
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
        for terminal, conditional, _ in haar.grouped_blocks(
            initial, gates[n:], masks, parity, n, rate, index, batch, histories
        ):
            direct.append(terminal)
            drift.append(conditional)
    else:
        initial = np.asarray(initial)
        ops = cpu_reference.schedule(n, gates[n:], masks, parity)
        if exact:
            value = cpu_reference.exact_moments(initial, ops, n)
            direct.append(value)
            drift.append(value)
        for block in range(histories // batch):
            rng = np.random.default_rng(
                [haar.SEED, 73, n, round(1000 * rate), index, batch, block]
            )
            terminal, conditional = cpu_reference.batch_moments(
                initial, ops, n, batch, rng
            )
            direct.append(terminal)
            drift.append(conditional)
    if rate == 0.30 and study in ("formal", "strong", "high2k", "deep") and not exact:
        levels = [h for h in LEVELS if h < histories and h % batch == 0] + [histories]
    else:
        levels = [histories]
    for h in levels:
        stop = 1 if exact else h // batch
        estimates = size_statistics.resolved(
            direct[:stop], drift[:stop], exact=bool(exact)
        )
        primary = size_statistics.phase_target(rate)
        other = "te_h" if primary == "te_i" else "te_i"
        yield (
            study,
            n,
            rate,
            index,
            warm,
            batch,
            h,
            exact,
            bits,
            *estimates[primary],
            *estimates[other],
        )


def write_records(design, path, mode="x"):
    """Write the nested circuit observations for each seed range."""
    haar.setup()
    with path.open(mode, newline="") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(FIELDS)
        for row in design:
            for index in range(int(row["start"]), int(row["stop"])):
                writer.writerows(circuit_records(row, index))
            dest.flush()


def test_design():
    """Exercise exact, sampled and nested histories on small CPU circuits."""
    for n in (4, 6):
        for rate in haar.SIZE_RATES:
            for study, start in (("formal", 1000), ("base32", 0)):
                exact = int(study == "base32" and rate == 0.02)
                histories = (
                    0 if exact else (512 if study == "formal" and rate == 0.3 else 32)
                )
                yield {
                    "study": study,
                    "n": n,
                    "r": rate,
                    "tau_over_n": 1,
                    "batch": 8,
                    "histories": histories,
                    "exact": exact,
                    "start": start,
                    "stop": start + 4,
                }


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
    selected = []
    with args.design.open() as inp:
        for row in csv.DictReader(inp):
            n, rate = int(row["n"]), float(row["r"])
            if args.study and row["study"] not in args.study:
                continue
            if (args.n and n not in args.n) or (args.rate and rate not in args.rate):
                continue
            if args.first is not None:
                row["start"] = max(int(row["start"]), args.first)
            if args.stop is not None:
                row["stop"] = min(int(row["stop"]), args.stop)
            selected.append(row)
    write_records(selected, args.out)


if __name__ == "__main__":
    main()
