"""
Reproduction of "Rainbow Scars: From Area to Volume Law"
Link: https://arxiv.org/abs/2107.03416

Description:
This script reproduces Figures 1, 2, 3 and 4(c,d) using TenCirLab components.
"""

import argparse
from math import comb
from pathlib import Path
import time

import jax
import numpy as np
import tensorcircuit as tc

from figures import draw
from quenches import decay_parameters, rydberg_curves, spin_curves
from spectra import cut_average, random_spectrum, tower_spectra, translation_spectrum

ROOT = Path(__file__).resolve().parent
SCALES = {
    "test": (10, 4, (6, 8), 8, 6, 2),
    "default": (100, 6, (12, 14, 16, 18), 16, 30, 15),
}
DELTAS = (
    0,
    0.025,
    0.05,
    0.075,
    0.1,
    0.125,
    0.15,
    0.175,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
)
DISPLAY = (0, 0.125, 0.25, 0.5)


def simulate(scale):
    cut_pairs, pairs, sizes, atoms, duration, ryd_time = SCALES[scale]
    deltas = np.asarray(DELTAS if scale == "default" else DISPLAY)
    values = {
        "cut_mean": cut_average(cut_pairs),
        "deltas": deltas,
        "sites": np.array(sizes),
    }
    print("Calculating coupled-copy and translation-invariant spectra", flush=True)
    values["gue_e"], values["gue_s"], values["gue_overlap"] = random_spectrum(
        pairs, 210703416
    )
    values["trans_e"], values["trans_s"] = translation_spectrum(pairs)
    keys = ("u1_e", "u1_overlap", "broken_e", "broken_overlap", "zero_e", "zero_s")
    values.update(zip(keys, tower_spectra(pairs)))
    values["tower_entropy"] = np.log([comb(pairs, k) for k in range(pairs + 1)])
    values["spin_t"] = np.arange(10 * duration + 1) / 10
    all_spins = []
    norms = []
    amplitudes, rates = [], []
    for sites in sizes:
        print(f"Propagating {sites} spins at {len(deltas)} anisotropies", flush=True)
        curves, err = spin_curves(sites, deltas, duration)
        parameters = decay_parameters(values["spin_t"], curves)
        all_spins.append(curves)
        amplitudes.append(parameters[:, 0])
        rates.append(parameters[:, 1])
        norms.append(err)
    values.update(
        spin=np.stack(all_spins), amplitude=np.stack(amplitudes), rate=np.stack(rates)
    )
    powers = deltas**2
    values["alpha"] = values["rate"] @ powers / (powers @ powers)
    values["ryd_t"] = np.arange(100 * ryd_time + 1) / 100
    xs, zs = [], []
    for long_range in (False, True):
        print(f"Propagating {atoms} Rydberg atoms, long_range={long_range}", flush=True)
        x, z, err = rydberg_curves(atoms, long_range, ryd_time)
        xs.append(x)
        zs.append(z)
        norms.append(err)
    values.update(ryd_x=np.stack(xs), ryd_z=np.stack(zs), norm_error=np.asarray(norms))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.scale != "default" and (
        args.out is None or args.out.resolve() == ROOT / "outputs"
    ):
        parser.error("use --out DIR for a non-default scale")
    out = args.out or ROOT / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    start = time.monotonic()
    values = simulate(args.scale)
    np.savez_compressed(out / "results.npz", **values)
    draw(out, values)
    print(f"Completed {args.scale} in {time.monotonic()-start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
