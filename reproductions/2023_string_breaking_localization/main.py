"""
Reproduction of "Dynamical Localization Transition of String Breaking
in Quantum Spin Chains"
Link: https://arxiv.org/abs/2304.12957

Description:
This script reproduces Figures 2(b–e) and 3(b–d) using TenCirLab components.
"""

import argparse
from time import perf_counter

import jax
import numpy as np
import tensorcircuit as tc

from figures import plot_graph, plot_impurity
from impurity import impurity_curves
from spin import VELOCITY, graph_spectrum, hopping, ising_spectrum
from tencirlab.reproduction_io import add_output_argument, output_directory
from tencirlab.spectral import return_probability

SCALES = {
    "test": {
        "sites": 10,
        "sizes": [20, 40, 80, 160],
        "steps": 2000,
        "coupling_step": 0.025,
        "memory_step": 0.1,
    },
    "default": {
        "sites": 16,
        "sizes": [100, 200, 400, 800],
        "steps": 20000,
        "coupling_step": 0.01,
        "memory_step": 0.02,
    },
}


def spin_curves(sites, steps):
    times = np.linspace(0, 1e4, steps + 1)
    fields = np.array([1.0, 1.02])
    bands, colors, full, effective = [], [], [], []
    for field in fields:
        started = perf_counter()
        energy, weight = ising_spectrum(sites, field)
        full.append(np.asarray(return_probability(energy, weight, times)))
        graph, string, ipr = graph_spectrum(sites, field)
        bands.append((graph - (4 + 8 * field)) / hopping(field))
        colors.append(ipr)
        graph_probability = return_probability(
            graph[:-1].ravel(), string[:-1].ravel() / sites, times
        )
        effective.append(np.asarray(graph_probability))
        print(f"L={sites} h_z/J={field:g}: {perf_counter()-started:.2f} s", flush=True)
    return {
        "fields": fields,
        "momentum": 2 * np.arange(-sites // 2, sites // 2 + 1) / sites,
        "vt": VELOCITY * times,
        "bands": np.array(bands),
        "band_ipr": np.array(colors),
        "full": np.array(full),
        "effective": np.array(effective),
    }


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
    config = SCALES[args.scale]
    spin = spin_curves(config["sites"], config["steps"])
    started = perf_counter()
    impurity = impurity_curves(
        np.array(config["sizes"]), config["coupling_step"], config["memory_step"]
    )
    print(f"Impurity scans: {perf_counter()-started:.2f} s", flush=True)
    np.savez_compressed(out / "observables.npz", **spin, **impurity)
    plot_graph(spin, out / "figure2.png")
    plot_impurity(impurity, out / "figure3.png")


if __name__ == "__main__":
    main()
