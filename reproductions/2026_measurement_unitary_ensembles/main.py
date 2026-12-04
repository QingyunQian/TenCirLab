"""
Reproduction of
"Ensemble phase transitions in measurement-unitary hybrid quantum circuits"
Link: https://arxiv.org/abs/2611.17322

Description:
This script reproduces Figures 2–4 using TenCirLab components.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import clifford_scan
import ensemble_figures
import haar_scan
import size_report

HERE = Path(__file__).resolve().parent
SIZE_CIRCUITS = HERE / "reference" / "figure2b_circuits.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=("test", "default"), default="default")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--workers", type=int, help="Number of independent Clifford workers."
    )
    parser.add_argument(
        "--records", type=Path, help="Save or resume the base circuit records here."
    )
    parser.add_argument(
        "--size-circuits",
        type=Path,
        default=SIZE_CIRCUITS,
        help="Per-circuit observations from the separate paper-size run.",
    )
    args = parser.parse_args()
    test = args.scale == "test"
    out = args.out or HERE / ("test-output" if test else "outputs")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        records = args.records or Path(tmp)
        clifford_scan.run(args.scale, records, args.workers or (1 if test else 8))
        for part in ("te", "pe", "convergence"):
            haar_scan.run(part, records, haar_scan.plan(args.scale, part))
        size_report.report(args.size_circuits, out, repeats=128 if test else 10000)
        ensemble_figures.plot(out, args.scale, records)


if __name__ == "__main__":
    main()
