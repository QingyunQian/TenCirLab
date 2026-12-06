"""Exact driven Rydberg dynamics on a computational basis and its projections."""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import tensorcircuit as tc
from jax.scipy.special import xlogy


@partial(jax.jit, static_argnames=("sites",))
def spin_flip_indices(states: jax.Array, sites: int) -> tuple[jax.Array, jax.Array]:
    """
    Return occupations and flip destinations for sorted computational basis states.
    Site zero is the most significant bit. A destination outside the basis is
    represented by the basis dimension.
    """
    masks = 1 << jnp.arange(sites - 1, -1, -1, dtype=states.dtype)
    occupation = (states[:, None] & masks) != 0
    flipped = states[:, None] ^ masks
    destination = jnp.searchsorted(states, flipped)
    return occupation, jnp.where(
        states[destination] == flipped, destination, states.size
    )


def _diagonal(occupation, interactions, site_detuning):
    occupied = occupation.astype(interactions.dtype)
    energy = 0.5 * jnp.sum((occupied @ interactions) * occupied, axis=1)
    return energy - occupied @ site_detuning, occupied.sum(axis=1)


@partial(jax.jit, static_argnames=("detuning", "rtol"))
def evolve_rydberg(
    initial: jax.Array,
    times: jax.Array,
    occupation: jax.Array,
    flips: jax.Array,
    interactions: jax.Array,
    site_detuning: jax.Array,
    rabi: float,
    detuning: Callable[[jax.Array, jax.Array], jax.Array],
    parameters: jax.Array,
    *,
    rtol: float = 1e-9,
) -> jax.Array:
    """
    Solve a Rydberg quench with constant Rabi frequency and detuning(t, parameters).
    Frequencies are angular and times start at the initial state. Interactions
    is a symmetric pair-coupling matrix with zero diagonal. The static local
    detunings add to the global detuning with the same sign. The state at each
    requested time remains in the specified computational basis. The mean
    initial diagonal energy is removed as a time-dependent global phase.
    """
    energy, population = _diagonal(occupation, interactions, site_detuning)
    initial_probability = jnp.abs(initial) ** 2
    energy = energy - initial_probability @ energy
    population = population - initial_probability @ population
    sites = occupation.shape[1]

    def derivative(psi, time, static, count, neighbors, half_rabi, drive_parameters):
        diagonal = static - detuning(time, drive_parameters) * count
        if occupation.shape[0] == 1 << sites:
            tensor = psi.reshape((2,) * sites)
            hopping = sum(jnp.flip(tensor, axis) for axis in range(sites)).reshape(-1)
        else:
            hopping = jnp.take(psi, neighbors, mode="fill", fill_value=0).sum(axis=1)
        return -1j * (diagonal * psi + half_rabi * hopping)

    return tc.timeevol.ode_evol_global(
        derivative,
        initial,
        times,
        None,
        energy,
        population,
        flips,
        rabi / 2,
        parameters,
        mode="raw",
        rtol=rtol,
        atol=rtol / 20,
        max_steps=100_000,
    )


@partial(jax.jit, static_argnames=("detuning_primitive", "substeps"))
def split_rydberg(
    initial: jax.Array,
    times: jax.Array,
    occupation: jax.Array,
    interactions: jax.Array,
    site_detuning: jax.Array,
    rabi: float,
    detuning_primitive: Callable[[jax.Array, jax.Array], jax.Array],
    parameters: jax.Array,
    *,
    substeps: int,
) -> jax.Array:
    """
    Evolve the full product basis on a uniform output grid using fourth-order splitting.
    The scalar detuning primitive has derivative Δ(t). The diagonal flow advances
    the clock and integrates its phase exactly. The transverse flow applies a
    layer of TCNG RX gates at fixed clock, using Yoshida's symmetric composition.
    """
    energy, population = _diagonal(occupation, interactions, site_detuning)
    dt = (times[1] - times[0]) / substeps
    outer = 1 / (2 - 2 ** (1 / 3))
    inner = 1 - 2 * outer
    intervals = (outer / 2, (outer + inner) / 2, (outer + inner) / 2, outer / 2)
    diagonal = tuple(jnp.exp(-1j * dt * width * energy) for width in intervals)
    # TensorCircuit registers the gate factories dynamically.
    rotations = tuple(
        tc.gates.rx(theta=dt * weight * rabi).tensor  # pylint: disable=no-member
        for weight in (outer, inner, outer)
    )
    indices = jnp.arange(initial.size)

    def rotate(state, gate):
        def apply(site, amplitudes):
            flipped = amplitudes[indices ^ (1 << site)]
            return gate[0, 0] * amplitudes + gate[0, 1] * flipped

        return jax.lax.fori_loop(0, occupation.shape[1], apply, state)

    def step(state, time):
        for width, phase, gate in zip(intervals, diagonal, (*rotations, None)):
            end = time + dt * width
            integrated = detuning_primitive(end, parameters)
            integrated -= detuning_primitive(time, parameters)
            state = state * phase * jnp.exp(1j * integrated * population)
            if gate is not None:
                state = rotate(state, gate)
            time = end
        return state

    def advance(state, time):
        state = jax.lax.fori_loop(
            0, substeps, lambda i, psi: step(psi, time + i * dt), state
        )
        return state, state

    _, recorded = jax.lax.scan(advance, initial, times[:-1])
    return jnp.concatenate((initial[None, :], recorded), axis=0)


@jax.jit
def site_populations(
    trajectory: jax.Array, occupation: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return probabilities of site occupation and the maximum norm-squared error."""
    probability = jnp.abs(trajectory) ** 2
    return probability @ occupation, jnp.max(jnp.abs(probability.sum(axis=1) - 1))


@jax.jit
def single_site_observables(
    trajectory: jax.Array, occupation: jax.Array, flips: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """
    Return Rydberg probabilities and single-site von Neumann entropies in nats.
    The rows of trajectory are statevectors, and the results have axes time, site.
    """

    def measure(psi):
        probability = jnp.abs(psi) ** 2
        density = probability @ occupation
        partner = jnp.take(psi, flips, mode="fill", fill_value=0)
        coherence = psi.conj() @ (partner * ~occupation)
        length = jnp.sqrt((1 - 2 * density) ** 2 + 4 * jnp.abs(coherence) ** 2)
        large = (1 + jnp.minimum(length, 1)) / 2
        small = 1 - large
        entropy = -xlogy(large, large) - xlogy(small, small)
        return density, entropy

    return jax.lax.map(measure, trajectory)
