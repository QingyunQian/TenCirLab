"""Check a monitored Bell pair and its conditional fourth moment."""

import jax.numpy as jnp
import numpy as np

from tencirlab.measurement_instruments import (
    bloch_operators,
    conditional_fourth_moments,
    measurement_routes,
)
from tencirlab.monitored_circuits import evolve


def test_bell_probe_conditioning_and_conditional_moments():
    state = (
        jnp.zeros((2, 4), dtype=jnp.complex64)
        .at[0, 0]
        .set(2**-0.5)
        .at[1, 2]
        .set(2**-0.5)
    )
    gates = jnp.eye(4, dtype=state.dtype)[None, None]
    masks = np.array([2])
    state_zero = evolve(state, gates, masks, jnp.array([0.25]))
    np.testing.assert_allclose(state_zero, np.eye(2, 4, k=0) * [[1], [0]], atol=2e-6)
    direct, conditional = conditional_fourth_moments(
        state, gates, measurement_routes(2, masks), jnp.array([[[0.1, 0.2]]]), 0
    )
    powers, _ = bloch_operators(4)
    np.testing.assert_allclose(
        direct, [int(x == y == 0) for x, y, z in powers], atol=2e-6
    )
    np.testing.assert_allclose(
        conditional, [int(x == y == 0 and z % 2 == 0) for x, y, z in powers], atol=2e-6
    )


def test_unmeasured_pure_probe_retains_bloch_moments():
    state = jnp.eye(1, 8, dtype=jnp.complex64).reshape(2, 4)
    gates = jnp.eye(4, dtype=state.dtype)[None, None]
    direct, conditional = conditional_fourth_moments(
        state, gates, measurement_routes(2, np.array([0])), jnp.ones((1, 1, 2)), 0
    )
    expected = [int(x == y == 0) for x, y, _ in bloch_operators(4)[0]]
    np.testing.assert_allclose(direct, expected, atol=2e-6)
    np.testing.assert_allclose(conditional, expected, atol=2e-6)
