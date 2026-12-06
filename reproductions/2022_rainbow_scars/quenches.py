"""Quenches from Bell-pair or Néel states in Figures 3(c) and 4(c,d)."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import curve_fit

from models import rainbow, rydberg_hamiltonian, spin_sum, xyz_hamiltonian
from tencirlab.dynamics import krylov_observations, pauli_action


def measurements(action, state, observable, dt, stride, blocks, dimension):
    def read(psi):
        return jnp.stack((observable(psi), jnp.vdot(psi, psi).real))

    return krylov_observations(
        action, state, read, dt * jnp.arange(1, stride + 1), blocks, dimension
    )


@partial(jax.jit, static_argnames=("duration", "dimension"))
def spin_trace(state, hamiltonian, sx, duration, dimension):
    def observe(psi):
        transverse = sx(psi)
        return jnp.vdot(transverse, transverse).real / (sx.sites // 2)

    return measurements(hamiltonian, state, observe, 0.1, 10, duration, dimension)


def spin_curves(sites, anisotropies, duration=30, dimension=26):
    state = rainbow(sites // 2)
    sx = pauli_action(spin_sum(sites, "X", ((i,) for i in range(sites)), 0.5))
    traces = []
    for delta in anisotropies:
        hamiltonian = pauli_action(xyz_hamiltonian(sites, 1, 1 + delta))
        traces.append(
            np.asarray(spin_trace(state, hamiltonian, sx, duration, dimension))
        )
    values = np.stack(traces)
    return values[:, :, 0], np.max(np.abs(values[:, :, 1] - 1))


@partial(jax.jit, static_argnames=("duration", "dimension"))
def rydberg_trace(state, hamiltonian, xx, zz, measure_x, duration, dimension):
    def observe(psi):
        measured = jax.lax.cond(measure_x, xx, zz, psi)
        return jnp.vdot(psi, measured).real

    return measurements(hamiltonian, state, observe, 0.01, 25, 4 * duration, dimension)


def rydberg_curves(sites, long_range, duration=15, dimension=45, spacing=12 ** (1 / 6)):
    hamiltonian = pauli_action(rydberg_hamiltonian(sites, long_range, spacing))
    pairs = sites // 2
    bonds = [(i, sites - i - 1) for i in range(pairs)]
    xx, zz = (
        pauli_action(spin_sum(sites, axis * 2, bonds, 1 / pairs)) for axis in "XZ"
    )
    bell = rainbow(pairs, phase=True)
    neel_index = sum(1 << i for i in range(0, sites, 2))
    neel = jax.nn.one_hot(neel_index, 1 << sites, dtype=jnp.complex128)
    x = np.asarray(rydberg_trace(bell, hamiltonian, xx, zz, True, duration, dimension))
    z = np.asarray(rydberg_trace(neel, hamiltonian, xx, zz, False, duration, dimension))
    return x[:, 0], z[:, 0], max(np.max(abs(x[:, 1] - 1)), np.max(abs(z[:, 1] - 1)))


def decay_parameters(time, curves):
    """Fit the oscillations with angular frequency 2 mu and offset 1/2 (Fig. S2)."""

    def damped(t, amplitude, rate):
        return 0.5 + amplitude * np.exp(-rate * t) * np.cos(t)

    return np.asarray(
        [curve_fit(damped, time, curve, p0=(0.5, 0.03))[0] for curve in curves]
    )
