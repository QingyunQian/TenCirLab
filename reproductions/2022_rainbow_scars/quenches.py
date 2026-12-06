"""Quenches from Bell-pair or Néel states in Figures 3(c) and 4(c,d)."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import curve_fit

from models import diagonal_action, rainbow, rydberg_diagonal, spin_action, x_action
from tencirlab.dynamics import krylov_observations


def measurements(action, state, observable, dt, stride, blocks, dimension):
    def read(psi):
        return jnp.stack((observable(psi), jnp.vdot(psi, psi).real))

    return krylov_observations(
        action, state, read, dt * jnp.arange(1, stride + 1), blocks, dimension
    )


def spin_curves(sites, anisotropies, duration=30, dimension=26):
    state = rainbow(sites // 2)
    sx = x_action(sites, [1 << i for i in range(sites)], 0.5)

    def observe(psi):
        transverse = sx(psi)
        return jnp.vdot(transverse, transverse).real / (sites // 2)

    @jax.jit
    def evolve(psi, delta):
        return measurements(
            spin_action(sites, 1.0, 1.0 + delta),
            psi,
            observe,
            0.1,
            10,
            duration,
            dimension,
        )

    values = np.stack([np.asarray(evolve(state, d)) for d in anisotropies])
    return values[:, :, 0], np.max(np.abs(values[:, :, 1] - 1))


def rydberg_curves(sites, long_range, duration=15, dimension=45, spacing=12 ** (1 / 6)):
    diagonal = rydberg_diagonal(sites, long_range, spacing)
    action = diagonal_action(diagonal, [(1 << i, 0.5) for i in range(sites)])
    pairs = sites // 2
    mirror_masks = [(1 << i) | (1 << (sites - i - 1)) for i in range(pairs)]
    xx = x_action(sites, mirror_masks, 1 / pairs)
    labels = np.arange(1 << sites, dtype=np.int32)
    zz = jnp.asarray(
        sum(
            1 - 2 * (((labels >> i) ^ (labels >> (sites - i - 1))) & 1)
            for i in range(pairs)
        )
        / pairs
    )
    neel_index = sum(1 << i for i in range(0, sites, 2))
    neel = jax.nn.one_hot(neel_index, 1 << sites, dtype=jnp.complex128)

    def trace(psi, observable):
        return np.asarray(
            jax.jit(
                lambda p: measurements(
                    action, p, observable, 0.01, 25, 4 * duration, dimension
                )
            )(psi)
        )

    x = trace(rainbow(pairs, phase=True), lambda p: jnp.vdot(p, xx(p)).real)
    z = trace(neel, lambda p: jnp.vdot(p, zz * p).real)
    return x[:, 0], z[:, 0], max(np.max(abs(x[:, 1] - 1)), np.max(abs(z[:, 1] - 1)))


def decay_parameters(time, curves):
    """Fit the oscillations with angular frequency 2 mu and offset 1/2 (Fig. S2)."""

    def damped(t, amplitude, rate):
        return 0.5 + amplitude * np.exp(-rate * t) * np.cos(t)

    return np.asarray(
        [curve_fit(damped, time, curve, p0=(0.5, 0.03))[0] for curve in curves]
    )
