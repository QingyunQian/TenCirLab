"""Check the purification layout and fermionic exchange signs."""

import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm
import tensorcircuit as tc

from tencirlab import thermal_mps


def test_infinite_temperature_pairs():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"):
        tensors = thermal_mps.infinite_temperature(2, 3, 9)
        mps = tc.MPSCircuit(4, dim=3, tensors=tensors, center_position=0)
        amplitudes = np.asarray(mps.wavefunction()).reshape((3,) * 4)
    expected = np.einsum("ij,kl->ijkl", np.eye(3), np.eye(3)) / 3
    np.testing.assert_allclose(amplitudes, expected, atol=3e-7)


def test_graded_complex_hop():
    term = np.zeros((4, 4), dtype=np.complex64)
    term[1, 2], term[2, 1] = 1j, -1j
    full = np.zeros((8, 8), dtype=complex)
    for spectator in (0, 1):
        left, right = 1 + 2 * spectator, 4 + 2 * spectator
        full[left, right] = 1j * (-1) ** spectator
        full[right, left] = full[left, right].conj()
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"):
        state = thermal_mps.infinite_temperature(3, 2, 8)
        step = thermal_mps.thermal_step(
            [(0, 2)], jnp.asarray(term[None]), jnp.array([0, 1]), 8
        )
        state = step(state, 0.3)
        mps = tc.MPSCircuit(6, dim=2, tensors=state, center_position=0)
        amp = (
            np.asarray(mps.wavefunction())
            .reshape((2,) * 6)
            .transpose(0, 2, 4, 1, 3, 5)
            .reshape(8, 8)
        )
    expected = expm(-0.3 * full)
    np.testing.assert_allclose(amp, expected / np.linalg.norm(expected), atol=3e-6)
