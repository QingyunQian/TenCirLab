"""
Reproduction of "Observation of Quantum Thermalization Restricted to Hilbert
Space Fragments and Z2k Scars"
Link: https://arxiv.org/abs/2403.09517

Description:
This script reproduces constrained scars and fragment-resolved thermalization
in published Figures 2(e), 4, 5 and 8 using TensorCircuit-NG and TenCirLab.
"""

import argparse
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from scipy.constants import atomic_mass, Boltzmann
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from figures import draw
from tencirlab.reproduction_io import add_output_argument, output_directory
from tencirlab.rydberg import (
    evolve_rydberg,
    single_site_observables,
    site_populations,
    spin_flip_indices,
    split_rydberg,
)

SCALES = {
    "test": {
        "chain": 9,
        "z6_chain": 13,
        "z6_duration": 0.4,
        "duration": 0.5,
        "entropy_duration": 0.7,
        "disorder_samples": 2,
        "appendix": {
            "large_chain": 17,
            "mixed_left": 9,
            "mixed_right": 9,
            "spectral_chain": 13,
            "periods": 1,
        },
    },
    "default": {
        "chain": 13,
        "z6_chain": 19,
        "z6_duration": 2.5,
        "duration": 3.0,
        "entropy_duration": 7.0,
        "disorder_samples": 32,
        "appendix": {
            "large_chain": 45,
            "mixed_left": 13,
            "mixed_right": 9,
            "spectral_chain": 29,
            "periods": 6,
        },
    },
}
RABI = 1.48
OMEGA_F = 0.43 * RABI
MODULATION_DEPTH = 2.4
GROUND_READOUT = 0.99
RYDBERG_READOUT = 0.97
BOND_RMS_UM = 0.087
TEMPERATURE_K = 19e-6


class Connectivity(NamedTuple):
    """Coupling graphs and basis orderings for the two effective models."""

    occupation: np.ndarray
    qp: csr_matrix
    krt: csr_matrix
    sector_order: np.ndarray
    nearest_pairs: np.ndarray
    rotating_energy: np.ndarray
    sector: np.ndarray
    scar_labels: np.ndarray
    thermal_labels: np.ndarray


def basis(sites, blockade=0):
    """Sorted bitstrings with no excited pairs within the projected blockade."""
    states = np.arange(1 << sites, dtype=np.int32)
    for separation in range(1, blockade + 1):
        states = states[(states & (states >> separation)) == 0]
    return states


def seed_index(sites, excited):
    return sum(1 << (sites - 1 - site) for site in excited)


def times(duration):
    return np.linspace(0, duration, round(duration * 100) + 1)


def detuning_at(time, parameters):
    offset, depth, frequency = parameters
    return offset + depth * jnp.sin(frequency * time)


def detuning_integral(time, parameters):
    offset, depth, frequency = parameters
    return offset * time - depth * jnp.cos(frequency * time)


def rydberg_quench(
    sites, seed, clock, rabi, nearest, detuning, modulation=0, substeps=40
):
    """Eq. (1) and Eq. (A1) in angular units with time measured in μs."""
    states = basis(sites)
    occupation, flips = spin_flip_indices(jnp.asarray(states), sites)
    distance = np.abs(np.arange(sites)[:, None] - np.arange(sites))
    couplings = nearest / np.maximum(distance, 1) ** 6
    np.fill_diagonal(couplings, 0)
    parameters = np.array(
        [2 * np.pi * detuning, MODULATION_DEPTH, 2 * np.pi * modulation]
    )
    state = jax.nn.one_hot(seed_index(sites, seed), states.size, dtype=jnp.complex128)
    trajectory = split_rydberg(
        state,
        clock,
        occupation,
        2 * np.pi * couplings,
        np.zeros(sites),
        2 * np.pi * rabi,
        detuning_integral,
        parameters,
        substeps=substeps,
    )
    return trajectory, occupation, flips


def density_trace(trajectory, occupation, _):
    density, error = site_populations(trajectory, occupation)
    return np.asarray(density), float(error)


def fragment_trace(trajectory, occupation, flips, labels, seed):
    sites = occupation.shape[1]
    order = hamming_order(fragment_states(labels, seed, sites), sites, seed)
    _, entropy = single_site_observables(trajectory, occupation, flips)
    microstates = jnp.abs(trajectory[:, order]) ** 2
    norm_error = jnp.max(jnp.abs((jnp.abs(trajectory) ** 2).sum(axis=1) - 1))
    return (
        np.asarray(entropy),
        np.asarray(microstates),
        float(norm_error),
    )


def constrained_matrix(occupation, flips, one_neighbor=0.0):
    """Eqs. (B11) and (B12), measured in the two-neighbor drive frequency."""
    sites = occupation.shape[1]
    padded = np.pad(occupation, ((0, 0), (2, 2))).astype(int)
    blocked = padded[:, 1 : 1 + sites] + padded[:, 3 : 3 + sites]
    facilitators = padded[:, :sites] + padded[:, 4 : 4 + sites]
    phase = np.where(occupation, -1j, 1j)
    two_neighbor = -0.5 if one_neighbor else 0.5
    amplitude = np.where(facilitators == 2, two_neighbor, 0)
    amplitude = amplitude + 0.5 * one_neighbor * phase * (facilitators == 1)
    rows, sites = np.nonzero((blocked == 0) & (amplitude != 0))
    return csr_matrix(
        (amplitude[rows, sites], (flips[rows, sites], rows)),
        shape=(len(occupation), len(occupation)),
    )


def connectivity(sites):
    states = basis(sites)
    occupation, flips = (
        np.asarray(a) for a in spin_flip_indices(jnp.asarray(states), sites)
    )
    qp = constrained_matrix(occupation, flips)
    krt = constrained_matrix(occupation, flips, one_neighbor=1.2)
    e0 = np.sum(occupation[:, 1:] & occupation[:, :-1], axis=1)
    e1 = np.sum(occupation[:, 2:] & occupation[:, :-2], axis=1) - 2 * occupation.sum(
        axis=1
    )
    even, odd = occupation[:, 1::2].any(axis=1), occupation[:, ::2].any(axis=1)
    sector = np.select([odd & ~even, even & ~odd], [0, 2], default=1)
    sector_order = np.lexsort((states, e1, sector, e0))
    _, block = connected_components(abs(qp))
    _, fragment = connected_components(abs(krt))
    return Connectivity(
        occupation,
        qp,
        krt,
        sector_order,
        e0,
        e1,
        sector,
        block,
        fragment,
    )


def ordered_edges(matrix, order):
    row, col = matrix[order][:, order].nonzero()
    return np.stack((row, col))


def fragment_states(labels, seed, sites):
    return np.flatnonzero(labels == labels[seed_index(sites, seed)])


def hamming_order(component, sites, seed):
    initial = seed_index(sites, seed)
    distance = np.fromiter(
        ((int(config) ^ initial).bit_count() for config in component), dtype=int
    )
    return component[np.lexsort((component, distance))]


def microcanonical(matrix, labels, occupation, seed, active, weight):
    subspace = fragment_states(labels, seed, occupation.shape[1])
    energy, eigenstates = eigh(matrix[subspace][:, subspace].toarray())
    inside = eigenstates[:, abs(energy) <= 0.24]
    density = (abs(inside) ** 2).mean(axis=1) @ occupation[subspace][:, active]
    return float(density @ weight), inside.shape[1]


@jax.jit
def mean_disordered_trajectory(
    initial, clock, occupation, flips, pair_coupling, doppler, drive, rabi
):
    """Average Rydberg probabilities over the fixed disorder ensemble."""

    def propagate(total, realization):
        interactions, shifts = realization
        psi = evolve_rydberg(
            initial,
            clock,
            occupation,
            flips,
            interactions,
            shifts,
            rabi,
            detuning_at,
            drive,
        )
        return total + (jnp.abs(psi) ** 2 @ occupation), None

    empty = jnp.zeros((clock.size, occupation.shape[1]), dtype=clock.dtype)
    total, _ = jax.lax.scan(propagate, empty, (pair_coupling, doppler))
    return total / pair_coupling.shape[0]


def disordered_quench(sites, period, sample_count, seed, clock, modulated=False):
    """Use the reported bond-length RMS error and the thermal Doppler width."""
    separation = period // 2
    spacing, resonance = (3.73, 5.0) if period == 4 else (3.89, 4.3)
    rng = np.random.default_rng(seed)
    offsets = rng.normal(0, BOND_RMS_UM / np.sqrt(2), (sample_count, sites))
    coordinate = spacing * np.arange(sites)[None, :] + offsets
    distance = np.abs(coordinate[:, :, None] - coordinate[:, None, :])
    off_diag = ~np.eye(sites, dtype=bool)
    pair_coupling = (
        2
        * np.pi
        * resonance
        * np.where(
            off_diag,
            (separation * spacing / np.where(off_diag, distance, 1)) ** 6,
            0,
        )
    )
    velocity = np.sqrt(Boltzmann * TEMPERATURE_K / (86.909 * atomic_mass))
    doppler = rng.normal(
        0, 2 * np.pi * (1 / 0.420 - 1 / 1.013) * velocity, (sample_count, sites)
    )
    states = basis(sites, blockade=separation - 1)
    occupation, flips = spin_flip_indices(jnp.asarray(states), sites)
    index = np.searchsorted(states, seed_index(sites, np.arange(0, sites, period)))
    initial = jax.nn.one_hot(index, states.size, dtype=jnp.complex128)
    angular_resonance = 2 * np.pi * resonance
    drive = (
        np.array([0, MODULATION_DEPTH * angular_resonance, angular_resonance])
        if modulated
        else np.array([2 * angular_resonance, 0, 0])
    )
    rabi = 2 * np.pi * (RABI if modulated else 1.45)
    return np.asarray(
        mean_disordered_trajectory(
            initial, clock, occupation, flips, pair_coupling, doppler, drive, rabi
        )
    )


def thermal_and_scar(chain, duration, entropy_duration, qp_block, krt_block):
    scar = np.arange(0, chain, 4)
    even_seed = np.array([1, chain - 6, chain - 2])
    odd_seed = even_seed + 1
    clock, entropy_clock = times(duration), times(entropy_duration)
    qp = fragment_trace(
        *rydberg_quench(chain, scar, clock, 1.45, 320, 10), qp_block, scar
    )
    krt = fragment_trace(
        *rydberg_quench(chain, scar, entropy_clock, RABI, 320, 0, modulation=5),
        krt_block,
        scar,
    )
    opposite = [
        density_trace(*rydberg_quench(chain, seed, clock, RABI, 320, 0, modulation=5))
        for seed in (even_seed, odd_seed)
    ]
    return {
        "t": clock,
        "t_entropy": entropy_clock,
        "scar_entropy": qp[0],
        "krt_entropy": krt[0],
        "opposite_density": np.stack([value[0] for value in opposite]),
        "scar_micro": qp[1],
        "krt_micro": krt[1],
        "norm_error": [qp[2], krt[2], max(value[1] for value in opposite)],
        "seeds": np.stack((even_seed, odd_seed)),
    }


def staggered(density, step, include_ends=False):
    active = density[..., ::step]
    sign = (-1) ** np.arange(1, active.shape[-1] + 1)
    if not include_ends:
        active, sign = active[..., 1:-1], sign[1:-1]
    return (2 * active - 1) @ sign / len(sign)


def scar_spectrum(clock, magnetization, rabi):
    """One-sided power on the theory grid used in the published Figure 2(e)."""
    dt = clock[1] - clock[0]
    transform = np.fft.rfft(magnetization - magnetization.mean())
    frequency = np.fft.rfftfreq(len(clock), dt) / rabi
    power = abs(transform) ** 2
    return frequency, power / power.sum()


def detection(density):
    return 1 - GROUND_READOUT + (GROUND_READOUT + RYDBERG_READOUT - 1) * density


def compute_observables(chain, result, geometry):
    """Reduce the computed trajectories and Hamiltonians to the plotted arrays."""
    occupation = geometry.occupation
    krt, fragment = geometry.krt, geometry.thermal_labels
    order = geometry.sector_order
    e0, e1, sector = geometry.nearest_pairs, geometry.rotating_energy, geometry.sector
    odd, even = np.arange(0, chain, 2), np.arange(1, chain, 2)
    weights = (-1) ** np.arange(1, len(odd) + 1)
    scar = np.arange(0, chain, 4)
    seeds = result["seeds"]
    m, mc_odd = microcanonical(
        krt, fragment, occupation, scar, odd, 2 * weights / len(odd)
    )
    pg_even, mc_even = microcanonical(
        krt, fragment, occupation, seeds[0], even, np.full(len(even), 1 / len(even))
    )
    pg_odd, _ = microcanonical(
        krt, fragment, occupation, seeds[1], odd, np.full(len(odd), 1 / len(odd))
    )
    primary = order[e0[order] == 0]
    ordered0, ordered1 = e0[order], e1[order]
    z4_f, z4_power = scar_spectrum(
        result["t"], staggered(detection(result["scar_disorder"]), 2), RABI
    )
    z6_f, z6_power = scar_spectrum(
        result["t_z6"], staggered(detection(result["z6"]), 3), RABI
    )
    return {
        "graph_sites": chain,
        "v0": np.cumsum(np.bincount(e0[order])),
        "krt_sorted": ordered_edges(krt, order),
        "sectors": np.cumsum(np.bincount(sector[primary])),
        "v1": np.flatnonzero(
            (np.diff(ordered1) != 0)
            | (np.diff(ordered0) != 0)
            | (np.diff(sector[order]) != 0)
        )
        + 1,
        "thermal": np.array([m - weights.mean(), 1 - pg_even, 1 - pg_odd]),
        "ensemble_counts": np.array([mc_odd, mc_even]),
        "z4_frequency": z4_f,
        "z4_power": z4_power,
        "z6_frequency": z6_f,
        "z6_power": z6_power,
        "scar_m": staggered(detection(result["scar_disorder"]), 2),
        "krt_m": staggered(detection(result["krt_disorder"]), 2, include_ends=True),
        "scar_p": 1 - detection(result["scar_disorder"][:, 1::2].mean(axis=1)),
        "krt_p": 1 - detection(result["krt_disorder"][:, 1::2].mean(axis=1)),
        "opposite_ground": 1 - detection(result["opposite_density"]),
        **result,
    }


def scar_basis(sites, first_hole):
    """PXP on holes in the active interior of a QPXPQ segment."""
    interior = (sites - 3) // 2
    states = basis(interior, blockade=1)
    occupation, flips = spin_flip_indices(jnp.asarray(states), interior)
    initial = seed_index(interior, range(first_hole, interior, 2))
    return states, occupation, flips, np.searchsorted(states, initial)


def scar_chain(sites, clock):
    states, occupation, flips, seed = scar_basis(sites, first_hole=0)
    interior = occupation.shape[1]
    trajectory = evolve_rydberg(
        jax.nn.one_hot(seed, states.size, dtype=jnp.complex128),
        clock,
        occupation,
        flips,
        jnp.zeros((interior, interior)),
        jnp.zeros(interior),
        2 * np.pi,
        detuning_at,
        jnp.zeros(3),
    )
    holes, error = site_populations(trajectory, occupation)
    density = np.zeros((clock.size, sites))
    density[:, (0, -1)] = 1
    density[:, 2:-2:2] = 1 - np.asarray(holes)
    return density, float(error)


def scar_tower(hamiltonian, states, seed, energy, weight, interior):
    """Select the largest overlap in each forward-scattering energy window."""
    distance = [(int(state) ^ int(states[seed])).bit_count() for state in states]
    order = jnp.asarray(distance)
    forward = hamiltonian * (order[:, None] == order[None, :] + 1)

    def step(vector, _):
        advanced = forward @ vector
        norm = jnp.linalg.norm(advanced)
        return advanced / norm, norm

    initial = jax.nn.one_hot(seed, states.size, dtype=hamiltonian.dtype)
    _, hopping = jax.lax.scan(step, initial, None, length=interior)
    levels = jnp.linalg.eigvalsh(jnp.diag(hopping, 1) + jnp.diag(hopping, -1))
    group = jnp.searchsorted((levels[1:] + levels[:-1]) / 2, energy)
    choices = group[:, None] == jnp.arange(levels.size)
    return jnp.argmax(jnp.where(choices, weight[:, None], -1), axis=0)


def scar_eigensystem(sites):
    states, occupation, flips, seed = scar_basis(sites, first_hole=1)
    row = jnp.arange(states.size)[:, None]
    hamiltonian = jnp.zeros((states.size, states.size)).at[row, flips].set(1)
    energy, vectors = jnp.linalg.eigh(hamiltonian)
    weight = jnp.abs(vectors[seed]) ** 2
    tower = scar_tower(hamiltonian, states, seed, energy, weight, occupation.shape[1])
    bits = np.asarray(occupation)
    left, right = bits[:, ::2], bits[:, 1::2]
    unique_left, rows = np.unique(left, axis=0, return_inverse=True)
    unique_right, cols = np.unique(right, axis=0, return_inverse=True)

    def entropy(vector):
        shape = (len(unique_left), len(unique_right))
        embedding = jnp.zeros(shape).at[rows, cols].set(vector)
        return tc.quantum.entropy(embedding @ embedding.T)

    return {
        "scar_energy": np.asarray(energy),
        "scar_weight": np.asarray(weight),
        "scar_alternating_entropy": np.asarray(jax.lax.map(entropy, vectors.T)),
        "scar_tower": np.asarray(tower),
    }


def appendix_scars(large_chain, mixed_left, mixed_right, spectral_chain, periods):
    clock = np.linspace(0, periods, 40 * periods + 1)
    large, large_error = scar_chain(large_chain, clock)
    left, left_error = scar_chain(mixed_left, clock)
    right, right_error = scar_chain(mixed_right, clock)
    return {
        "appendix_t": clock,
        "appendix_large": large,
        "appendix_mixed": np.hstack((left, np.zeros((clock.size, 2)), right)),
        "appendix_norm_error": np.array([large_error, left_error, right_error]),
        **scar_eigensystem(spectral_chain),
    }


def simulate(
    chain, z6_chain, z6_duration, duration, entropy_duration, disorder_samples, appendix
):
    start = perf_counter()
    geometry = connectivity(chain)
    print(f"Integrating the {chain}-site scar and modulated quenches", flush=True)
    result = thermal_and_scar(
        chain, duration, entropy_duration, geometry.scar_labels, geometry.thermal_labels
    )
    print("Averaging the Z4 and Z6 spectra over disorder", flush=True)
    result["t_z6"] = times(z6_duration)
    result["scar_disorder"] = disordered_quench(
        chain, 4, disorder_samples, 240309517, result["t"]
    )
    result["z6"] = disordered_quench(
        z6_chain, 6, disorder_samples, 240309518, result["t_z6"]
    )
    print(
        "Averaging the modulated quench over position and Doppler disorder", flush=True
    )
    result["krt_disorder"] = disordered_quench(
        chain, 4, disorder_samples, 240309519, result["t_entropy"], modulated=True
    )
    values = compute_observables(chain, result, geometry)
    print("Computing the large-chain, mixed-sector and spectral scars", flush=True)
    values.update(appendix_scars(**appendix))
    print(f"Simulation completed in {perf_counter() - start:.2f} s", flush=True)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    jax.config.update("jax_enable_x64", True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    out.mkdir(parents=True, exist_ok=True)
    values = simulate(**SCALES[args.scale])
    np.savez_compressed(out / "observables.npz", **values)
    draw(out, values)


if __name__ == "__main__":
    main()
