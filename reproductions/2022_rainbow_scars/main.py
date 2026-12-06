"""
Reproduction of "Rainbow Scars: From Area to Volume Law"
Link: https://arxiv.org/abs/2107.03416

Description:
This script reproduces Figures 1, 2, 3 and 4(c,d) using TenCirLab components.
"""

import argparse
from math import comb
import time

import jax
import numpy as np
import tensorcircuit as tc

from figures import draw
from models import cut_average, random_spectrum, tower_spectra, translation_spectrum
from quenches import decay_parameters, rydberg_curves, spin_curves
from tencirlab.reproduction_io import add_output_argument, output_directory

# Figure 3(d) uses steps of 0.025 through 0.2, then 0.05 through 0.5.
DELTAS = np.concatenate((np.arange(9) / 40, np.arange(5, 11) / 20))
DISPLAY = (0, 0.125, 0.25, 0.5)
SCALES = {
    "test": {
        "cut_pairs": 10,
        "spectral_pairs": 4,
        "spin_sizes": (6, 8),
        "atoms": 8,
        "spin_duration": 6,
        "rydberg_duration": 2,
        "anisotropies": DISPLAY,
    },
    "default": {
        "cut_pairs": 100,
        "spectral_pairs": 6,
        "spin_sizes": (12, 14, 16, 18),
        "atoms": 16,
        "spin_duration": 30,
        "rydberg_duration": 15,
        "anisotropies": DELTAS,
    },
}


def simulate(
    cut_pairs,
    spectral_pairs,
    spin_sizes,
    atoms,
    spin_duration,
    rydberg_duration,
    anisotropies,
):
    deltas = np.asarray(anisotropies)
    values = {
        "cut_mean": cut_average(cut_pairs),
        "deltas": deltas,
        "sites": np.array(spin_sizes),
    }
    print("Calculating coupled-copy and translation-invariant spectra", flush=True)
    values["gue_e"], values["gue_s"], values["gue_overlap"] = random_spectrum(
        spectral_pairs, 210703416
    )
    values["trans_e"], values["trans_s"] = translation_spectrum(spectral_pairs)
    keys = ("u1_e", "u1_overlap", "broken_e", "broken_overlap", "zero_e", "zero_s")
    values.update(zip(keys, tower_spectra(spectral_pairs)))
    values["tower_entropy"] = np.log(
        [comb(spectral_pairs, k) for k in range(spectral_pairs + 1)]
    )
    values["spin_t"] = np.arange(10 * spin_duration + 1) / 10
    all_spins = []
    norms = []
    fits = []
    for sites in spin_sizes:
        print(f"Propagating {sites} spins at {len(deltas)} anisotropies", flush=True)
        curves, err = spin_curves(sites, deltas, spin_duration)
        all_spins.append(curves)
        fits.append(decay_parameters(values["spin_t"], curves))
        norms.append(err)
    parameters = np.stack(fits)
    values.update(
        spin=np.stack(all_spins), amplitude=parameters[..., 0], rate=parameters[..., 1]
    )
    powers = deltas**2
    values["alpha"] = values["rate"] @ powers / (powers @ powers)
    values["ryd_t"] = np.arange(100 * rydberg_duration + 1) / 100
    xs, zs = [], []
    for long_range in (False, True):
        print(f"Propagating {atoms} Rydberg atoms, long_range={long_range}", flush=True)
        x, z, err = rydberg_curves(atoms, long_range, rydberg_duration)
        xs.append(x)
        zs.append(z)
        norms.append(err)
    values.update(ryd_x=np.stack(xs), ryd_z=np.stack(zs), norm_error=np.asarray(norms))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    start = time.monotonic()
    values = simulate(**SCALES[args.scale])
    np.savez_compressed(out / "results.npz", **values)
    draw(out, values)
    print(f"Completed {args.scale} in {time.monotonic()-start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
