"""Exact-diagonalization tools for symmetry sectors and return probabilities."""

from __future__ import annotations

import numpy as np
import tensorcircuit as tc
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix


class CyclicBasis:
    """Resolve a basis permutation into momentum sectors, including short orbits."""

    def __init__(self, permutation: ArrayLike, order: int) -> None:
        """Use permutation[i] for the image of basis state i under one step."""
        permutation = np.asarray(permutation)
        dimension = permutation.size
        if (
            order < 1
            or permutation.ndim != 1
            or not np.issubdtype(permutation.dtype, np.integer)
            or not np.array_equal(np.sort(permutation), np.arange(dimension))
        ):
            raise ValueError("expected a basis permutation and a positive order")
        self.order = order
        self.orbit = np.full(dimension, -1, dtype=int)
        self.offset = np.empty(dimension, dtype=int)
        periods = []
        for representative in range(dimension):
            if self.orbit[representative] >= 0:
                continue
            state = representative
            length = 0
            while self.orbit[state] < 0:
                self.orbit[state] = len(periods)
                self.offset[state] = length
                state = permutation[state]
                length += 1
            if order % length:
                raise ValueError("orbit length must divide the group order")
            periods.append(length)
        self.periods = np.array(periods, dtype=int)

    def projector(self, momentum: int) -> csr_matrix:
        """Return orthonormal columns for eigenvalue exp(2π i momentum / order)."""
        periods = self.periods
        allowed = (momentum * periods) % self.order == 0
        rows = np.flatnonzero(allowed[self.orbit])
        columns = (np.cumsum(allowed) - 1)[self.orbit[rows]]
        phase = np.exp(
            -2j * np.pi * (momentum % self.order) / self.order * self.offset[rows]
        )
        values = phase / np.sqrt(periods[self.orbit[rows]])
        if 2 * momentum % self.order == 0:
            values = values.real
        return csr_matrix(
            (values, (rows, columns)), shape=(self.orbit.size, allowed.sum())
        )


def _return_block(energy, weight, time):
    phases = tc.backend.exp(-1j * time[:, None] * energy[None, :])
    return tc.backend.abs(tc.backend.sum(phases * weight[None, :], axis=1)) ** 2


def return_probability(
    energies: ArrayLike, weights: ArrayLike, times: ArrayLike, *, block_size: int = 32
) -> np.ndarray:
    """
    Return |sum w exp(-i E t)|² at each time for normalized spectral weights.
    Energies, weights and times are real one-dimensional arrays. Only block_size
    times reside on the backend at once. The returned array is on the host.
    """
    if block_size < 1:
        raise ValueError("block_size must be positive")
    times = np.asarray(times)
    result = np.empty(times.shape, dtype=float)
    energy = tc.backend.convert_to_tensor(energies - np.dot(energies, weights))
    weight = tc.backend.convert_to_tensor(weights)
    evaluate = tc.backend.jit(_return_block)
    for start in range(0, len(times), block_size):
        index = slice(start, start + block_size)
        result[index] = np.asarray(evaluate(energy, weight, times[index]))
    return result
