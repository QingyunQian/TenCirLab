"""Exact robustness of magic from stabilizer-polytope dual constraints."""

from itertools import combinations
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning

from tencirlab.iqp import walsh


def _binary_subspaces(k, rank):
    """Reduced row-echelon bases for the X projections of Lagrangian spaces."""
    for pivots in combinations(range(k), rank):
        free = [j for j in range(k) if j not in pivots]
        entries = [(i, j) for i, p in enumerate(pivots) for j in free if p < j]
        for code in range(1 << len(entries)):
            rows = [1 << p for p in pivots]
            for bit, (i, j) in enumerate(entries):
                rows[i] |= ((code >> bit) & 1) << j
            orthogonal = [
                (1 << j) | sum(((x >> j) & 1) << p for x, p in zip(rows, pivots))
                for j in free
            ]
            yield pivots, rows, orthogonal


def _commuting_bases(k):
    """Enumerate unsigned maximal commuting groups and one joint eigensign per row."""
    support, signs = [], []
    for rank in range(k + 1):
        entries = [(a, b) for a in range(rank) for b in range(a, rank)]
        graphs = np.arange(1 << len(entries), dtype=np.uint32)
        for pivots, xs, orthogonal in _binary_subspaces(k, rank):
            zs = np.zeros((rank, len(graphs)), dtype=np.uint32)
            for bit, (a, b) in enumerate(entries):
                value = (graphs >> bit) & 1
                zs[a] |= value << pivots[b]
                zs[b] |= value << pivots[a]
            shape = (len(graphs), 1 << k)
            x = np.zeros(shape, dtype=np.uint32)
            z = np.zeros_like(x)
            phase = np.zeros(shape, dtype=np.int16)
            for i in range(k):
                dx = xs[i] if i < rank else 0
                dz = zs[i, :, None] if i < rank else orthogonal[i - rank]
                stop = 1 << i
                old, new = slice(stop), slice(stop, 2 * stop)
                x[:, new] = x[:, old] ^ dx
                z[:, new] = z[:, old] ^ dz
                phase[:, new] = (
                    phase[:, old]
                    + np.bitwise_count(np.uint32(dx) & dz)
                    + 2 * np.bitwise_count(x[:, old] & dz)
                )
            support.append(((x << k) | z).astype(np.int32))
            minus = (phase - np.bitwise_count(x & z)) & 2
            signs.append((1 - minus).astype(np.int8))
    return np.concatenate(support), np.concatenate(signs)


@jax.jit
def _overlaps(dual, support, signs):
    return jnp.abs(jax.vmap(walsh)(dual[support] * signs)).ravel()


class RobustnessSolver:
    """
    Exact stabilizer robustness for many states on the same number of qubits.

    Pauli coordinates use index x * 2**k + z, with Hermitian Y on overlapping
    bits and identity expectation one. Each maximal commuting group represents
    all its eigenstates by binary characters. A restricted dual LP adds the
    stabilizers violating its current witness and certifies the final gap against
    every stabilizer. A fast Walsh–Hadamard transform prices bounded blocks of
    at most block_states columns (a complete group is the minimum). The warm
    set can be reused along a noise-strength sweep.
    For stabilizer column generation see Hamaguchi et al., Quantum 8, 1461 (2024).
    """

    def __init__(self, qubits: int, block_states: int = 1 << 18):
        self.dimension = 1 << qubits
        self.support, self.signs = _commuting_bases(qubits)
        ids = np.arange(self.dimension, dtype=np.uint32)
        self.characters = 1 - 2 * (np.bitwise_count(ids[:, None] & ids) & 1).astype(
            np.int8
        )
        self.block_groups = max(1, block_states // self.dimension)
        self.active = np.array([], dtype=np.int64)
        self.witness = np.zeros(self.dimension**2)
        self.small_polytope = None
        if 2 < self.dimension <= 8:
            matrix = self._constraints(np.arange(self.support.size))
            self.small_polytope = sparse.vstack((matrix, -matrix), format="csr")

    def _constraints(self, ids):
        group, character = np.divmod(ids, self.dimension)
        signs = self.signs[group] * self.characters[character]
        return sparse.csr_matrix(
            (
                signs.ravel().astype(float),
                self.support[group].ravel(),
                np.arange(len(ids) + 1) * self.dimension,
            ),
            shape=(len(ids), self.dimension**2),
        )

    def _price(self, dual):
        """Keep the strongest dual constraints while scanning the stabilizer groups."""
        count = 2 * dual.size
        ids = np.empty(0, dtype=np.int64)
        best = np.empty(0)
        cutoff = -np.inf
        for start in range(0, len(self.support), self.block_groups):
            tile = slice(start, start + self.block_groups)
            scores = np.asarray(_overlaps(dual, self.support[tile], self.signs[tile]))
            candidates = np.flatnonzero(scores > cutoff)
            if candidates.size > count:
                candidates = candidates[
                    np.argpartition(scores[candidates], -count)[-count:]
                ]
            ids = np.concatenate((ids, start * self.dimension + candidates))
            best = np.concatenate((best, scores[candidates]))
            if best.size >= count:
                keep = np.argpartition(best, -count)[-count:]
                ids, best = ids[keep], best[keep]
                cutoff = best.min()
        return ids, best

    def __call__(self, paulis: np.ndarray) -> float:
        """Minimize the signed stabilizer decomposition norm for one density matrix."""
        if self.dimension == 2:
            return max(1.0, np.linalg.norm(paulis[1:], ord=1))
        if np.linalg.norm(paulis[1:], ord=1) <= 1 + 1e-10:
            return 1.0
        if self.small_polytope is not None:
            result = linprog(
                -paulis,
                A_ub=self.small_polytope,
                b_ub=np.ones(self.small_polytope.shape[0]),
                bounds=(-1, 1),
                method="highs",
            )
            if not result.success:
                raise RuntimeError(result.message)
            return max(1.0, -result.fun)
        seeds, _ = self._price(paulis)
        active = np.union1d(self.active, seeds)
        while True:
            constraints = self._constraints(active)
            # Keep the interior dual witness on degenerate optimal faces. SciPy
            # forwards this native HiGHS option and reports the handoff as a warning.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Unrecognized options.*run_crossover",
                    category=OptimizeWarning,
                )
                result = linprog(
                    -paulis,
                    A_ub=sparse.vstack((constraints, -constraints)),
                    b_ub=np.ones(2 * len(active)),
                    bounds=(-1, 1),
                    method="highs-ipm",
                    options={
                        "run_crossover": "off",
                        "dual_feasibility_tolerance": 1e-9,
                        "primal_feasibility_tolerance": 1e-9,
                        "ipm_optimality_tolerance": 1e-10,
                    },
                )
            if not result.success:
                raise RuntimeError(result.message)
            ids, scores = self._price(result.x)
            largest = scores.max()
            upper = -result.fun
            witness = result.x / max(1.0, largest)
            if paulis @ witness >= paulis @ self.witness:
                self.witness = witness
            if upper - max(1.0, paulis @ self.witness) <= 2e-6:
                used = np.abs(result.ineqlin.marginals).reshape(2, -1).sum(axis=0)
                self.active = active[used > 1e-10]
                return max(1.0, upper)
            active = np.union1d(active, ids[scores > 1 + 1e-8])
