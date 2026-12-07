"""
Reproduction of "Quantum convolutional neural network for phase recognition
in two dimensions"
Link: https://arxiv.org/abs/2407.04114

Description:
Reproduce the magnetic-field and Pauli-noise phase-recognition curves in
Figures 3–5 and supplemental Figure 9 using TensorCircuit-NG and TenCirLab.
"""

import argparse
from functools import partial
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from tensorcircuit import tnalg

from figures import draw
from tencirlab.mps_sampling import sample_mps
from tencirlab.reproduction_io import add_output_argument, output_directory
from tencirlab.toric_code import (
    toric_cylinder_syndromes,
    toric_syndrome_mpo,
    toric_syndromes,
)
from tencirlab.toric_qcnn import toric_noise_snapshots, toric_qcnn_readouts

Z_THRESHOLD = 0.0228
Y_THRESHOLD = 0.0348


class Lattice(NamedTuple):
    """Lattice length, width and maximum MPS bond dimension."""

    length: int
    width: int
    chi: int


SCALES = {
    "test": {
        "z_cylinder": Lattice(6, 3, 2),
        "y_unpaired": Lattice(6, 3, 2),
        "y_paired": Lattice(4, 2, 2),
        "z_fields": (0.20, 0.45),
        "y_fields": (0.6, 1.4),
        "field_depth": 1,
        "sweeps": 2,
        "krylov_dim": 4,
        "samples": 64,
        "noise_depth": 2,
        "noise_samples": 16,
    },
    "default": {
        "z_cylinder": Lattice(18, 9, 48),
        "y_unpaired": Lattice(18, 9, 32),
        "y_paired": Lattice(12, 6, 32),
        "z_fields": (
            0.10,
            0.15,
            0.20,
            0.25,
            0.28,
            0.30,
            0.315,
            0.325,
            0.335,
            0.34,
            0.345,
            0.355,
            0.37,
            0.40,
            0.45,
            0.50,
            0.60,
            0.70,
            0.80,
            0.90,
            1.00,
        ),
        "y_fields": (
            0.10,
            0.20,
            0.40,
            0.60,
            0.80,
            0.90,
            0.95,
            1.00,
            1.05,
            1.10,
            1.15,
            1.20,
            1.30,
            1.50,
        ),
        "field_depth": 2,
        "sweeps": 5,
        "krylov_dim": 10,
        "samples": 2000,
        "noise_depth": 6,
        "noise_samples": 96,
    },
}


def summarize(samples):
    mean = jnp.mean(samples, axis=0)
    error = jnp.std(samples, axis=0, ddof=1) / jnp.sqrt(samples.shape[0])
    return jnp.stack((mean, error))


@partial(
    jax.jit,
    static_argnames=("length", "depth", "shots", "correlated"),
)
def noise_readouts(key, rate, length, depth, shots, correlated):
    return summarize(
        toric_noise_snapshots(key, rate, length, depth, shots, correlated=correlated)
    )


def noise_grid(published_threshold, depth):
    if depth < 6:
        return np.array([0, published_threshold, 0.06])
    refinement = published_threshold + np.arange(-4, 5) * 0.00075
    return np.unique(np.concatenate((np.linspace(0, 0.07, 21), refinement)))


def noise_sweep(depth, shots, *, correlated):
    threshold = Y_THRESHOLD if correlated else Z_THRESHOLD
    rates = noise_grid(threshold, depth)
    size = (2 if correlated else 3) * 3**depth
    key = jax.random.key(240704114 + correlated)
    rows = []
    for i, rate in enumerate(rates):
        if rate == 0:
            rows.append(np.array([[1.0] * (depth + 1), [0.0] * (depth + 1)]))
            continue
        result = np.asarray(
            noise_readouts(
                jax.random.fold_in(key, i),
                jnp.float32(rate),
                size,
                depth,
                shots,
                correlated,
            )
        )
        rows.append(result)
        print(
            f"noise {'Y' if correlated else 'Z'} p={rate:.5f}: {result[0, -1]:.5f}",
            flush=True,
        )
    values, errors = np.stack(rows, axis=1)
    return rates, values, errors


@partial(jax.jit, static_argnames=("lattice", "depth", "y_field", "correlated"))
def phase_readouts(bits, key, lattice, depth, y_field, correlated):
    length, width, _ = lattice
    shots = bits.shape[0]
    if y_field:
        edges = bits.reshape(shots, length - 1, width, 2)
        noise = jax.random.bernoulli(key, 0.03, (shots, length, width, 2))
        syndromes = toric_cylinder_syndromes(edges) ^ toric_syndromes(noise)
    else:
        syndromes = bits.reshape(shots, length, width, 1)
    return summarize(
        toric_qcnn_readouts(syndromes, depth, correlated=correlated, open_cylinder=True)
    )


def phase_schedules(fields, y_field):
    if y_field:
        return (
            (np.flatnonzero(fields <= 1.15), False),
            (np.flatnonzero(fields >= 0.90)[::-1], True),
        )
    return ((np.arange(fields.size), False),)


def phase_sweep(
    lattice,
    fields,
    depth,
    sweeps,
    krylov_dim,
    shots,
    *,
    y_field=False,
    correlated=False,
):
    length, width, chi = lattice
    mpo_spec, builder = toric_syndrome_mpo(length, width, y_field=y_field)
    spec = tnalg.MPSSpec.dense(mpo_spec.physical_dims, chi=chi)
    mps_size = sum(
        left * physical * right
        for left, physical, right in zip(
            spec.bond_dims, spec.physical_dims, spec.bond_dims[1:]
        )
    )
    build = jax.jit(builder)
    sweep = jax.jit(
        tnalg.make_dmrg_sweep(spec, mpo_spec, tnalg.DMRGOptions(krylov_dim=krylov_dim))
    )
    fields = np.array(fields)
    n_checks = (2 if y_field else 1) * length * width
    energies = np.full(fields.size, np.inf)
    histories = np.full((2, fields.size, sweeps), np.nan)
    values = np.empty((2, fields.size, depth + 1))
    key = jax.random.key(240704115)
    for branch, (indices, polarized) in enumerate(phase_schedules(fields, y_field)):
        if y_field:
            vector = jnp.ones(2) / jnp.sqrt(2) if polarized else jnp.array([1.0, 0.0])
            tensor = vector.reshape(1, 2, 1)
            state, _ = tnalg.as_mps((tensor,) * spec.nsites, spec=spec)
        else:
            state, _ = tnalg.random_mps(key, spec=spec, dtype=jnp.float64)
        for i in indices:
            start = perf_counter()
            h = fields[i]
            mpo = build(jnp.array([-1.0, -h]))
            for step in range(sweeps):
                state, energy = sweep(state, mpo)
                density = float(energy) / n_checks
                histories[branch, i, step] = density
                if step and abs(density - histories[branch, i, step - 1]) < 2e-7:
                    break
            if density < energies[i]:
                energies[i] = density
                shot_key, noise_key = jax.random.split(jax.random.fold_in(key, int(i)))
                circuit = tnalg.to_mpscircuit(state, max_elements=mps_size)
                tensors = tuple(circuit.get_tensors())
                bits = sample_mps(tensors, shot_key, shots, block_size=64).astype(bool)
                values[:, i] = np.asarray(
                    phase_readouts(bits, noise_key, lattice, depth, y_field, correlated)
                )
            label = (
                "y-correlated" if correlated else ("y-uncorrelated" if y_field else "z")
            )
            print(
                f"{label} h={h:.3f} seed={branch} e={density:.9f} "
                f"sweeps={step+1} time={perf_counter()-start:.2f} s",
                flush=True,
            )
    return fields, values[0], values[1], energies, histories


def phase_data(config, prefix):
    phase_args = tuple(
        config[key] for key in ("field_depth", "sweeps", "krylov_dim", "samples")
    )
    geometry = "z_cylinder" if prefix == "z" else prefix
    fields = "z_fields" if prefix == "z" else "y_fields"
    result = phase_sweep(
        config[geometry],
        config[fields],
        *phase_args,
        y_field=prefix != "z",
        correlated=prefix == "y_paired",
    )
    names = ("field", "mean", "error", "energy", "sweeps")
    return {f"{prefix}_{name}": value for name, value in zip(names, result)}


def noise_data(config, prefix):
    result = noise_sweep(
        config["noise_depth"], config["noise_samples"], correlated=prefix == "pauli_y"
    )
    return {
        f"{prefix}_{name}": value
        for name, value in zip(("rate", "mean", "error"), result)
    }


def simulate(config):
    data = {}
    for prefix in ("z", "y_unpaired", "y_paired"):
        data.update(phase_data(config, prefix))
    for prefix in ("pauli_z", "pauli_y"):
        data.update(noise_data(config, prefix))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    data = simulate(SCALES[args.scale])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "observables.npz", **data)
    draw(out, data)


if __name__ == "__main__":
    main()
