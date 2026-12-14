"""
Prime-dimensional Clifford gates and three-replica commutant data.

Finite-field subspaces are static NumPy arrays. Numerical kernels use JAX.
The T gate and stabilizer MUBs also support qubits.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc


def qudit_magic_t(d: int, coeff: int = 1) -> jax.Array:
    """Return the diagonal third-hierarchy magic gate ``T = sum_b w^{c b^3} |b><b|``."""
    if d == 2:
        exp = coeff % 8
        return jnp.diag(
            jnp.array([1.0, np.exp(0.25j * np.pi * exp)], dtype=jnp.complex128)
        )
    mod = 9 if d == 3 else d
    exp = (coeff * (np.arange(d, dtype=np.int64) ** 3)) % mod
    return jnp.diag(jnp.exp(2j * jnp.pi * jnp.asarray(exp, dtype=jnp.float64) / mod))


def qudit_mub_unitaries(d: int) -> jax.Array:
    """Return ``(d + 1, d, d)`` Clifford unitaries mapping onto a complete MUB set."""
    eye = jnp.eye(d, dtype=jnp.complex128)
    fourier = tc.quditgates.h_matrix_func(d)
    if d == 2:
        sd = jnp.diag(jnp.array([1.0, -1j], dtype=jnp.complex128))
        return jnp.stack([eye, fourier, fourier @ sd], axis=0)
    inv2 = pow(2, -1, d)
    x = np.arange(d, dtype=np.int64)
    rots = [eye]
    for j in range(d):
        exp = (-inv2 * j * x * x) % d
        diag = jnp.exp(2j * jnp.pi * jnp.asarray(exp, dtype=jnp.float64) / d)
        rots.append(fourier * diag[None, :])
    return jnp.stack(rots, axis=0)


def rref_mod(mat: np.ndarray, d: int) -> np.ndarray:
    """Reduced row echelon form over prime field ``F_d``, dropping zero rows."""
    m = np.array(mat, dtype=np.int64) % d
    rows, cols = m.shape
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if m[i, c] != 0), None)
        if piv is None:
            continue
        if piv != r:
            m[[r, piv]] = m[[piv, r]]
        m[r] = (m[r] * pow(int(m[r, c]), -1, d)) % d
        for i in range(rows):
            if i != r and m[i, c] != 0:
                m[i] = (m[i] - m[i, c] * m[r]) % d
        r += 1
    return m[:r]


def stochastic_lagrangian_basis(d: int) -> np.ndarray:
    """Enumerate ``2(d + 1)`` subspaces ``Sigma_{3,3}(d)`` for odd prime ``d >= 3``."""
    out: list[np.ndarray] = []
    eye3 = np.eye(3, dtype=np.int64)
    if d == 3:
        for perm in itertools.permutations(range(3)):
            out.append(np.hstack([eye3[list(perm)], eye3]))
        out.append(
            np.array([[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1], [0, 1, 2, 0, 1, 2]])
        )
        out.append(
            np.array([[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1], [0, 1, 2, 0, 2, 1]])
        )
        return np.stack([rref_mod(b, d) for b in out], axis=0)

    u_mat = np.array([[1, 1, 1], [1, -1, 1], [1, 0, -2]], dtype=np.int64) % d
    u_inv = (np.diag([pow(3, -1, d), pow(2, -1, d), pow(6, -1, d)]) @ u_mat.T) % d
    for a in range(d):
        for b in range(d):
            if (a * a + 3 * b * b) % d == 1:
                for s in (1, -1):
                    blk = np.array([[1, 0, 0], [0, a, -3 * s * b], [0, b, s * a]]) % d
                    out.append(np.hstack([(u_mat @ blk @ u_inv) % d, eye3]))
    if d % 3 == 1:
        rt = next(x for x in range(2, d) if (x * x + x + 1) % d == 0)
        defs = [np.array([1, rt, (rt * rt) % d]), np.array([1, (rt * rt) % d, rt])]
        z3 = np.zeros(3, dtype=np.int64)
        for di in defs:
            for dj in defs:
                out.append(
                    np.vstack([np.ones(6, dtype=int), np.r_[di, z3], np.r_[z3, dj]])
                )
    return np.stack([rref_mod(b, d) for b in out], axis=0)


@jax.jit
def third_moment_overlaps(diagonal: jax.Array) -> tuple[jax.Array, jax.Array]:
    """
    Normalized one-site Gram and diagonal-gate overlaps in the Clifford basis.

    For odd prime d and V = diag(diagonal), the second matrix has entries
    tr(r_i^dagger V^{tensor 3} r_j (V^dagger)^{tensor 3}) / d^3. Enumerate
    common support over F_d instead of materializing d^3 by d^3 operators.
    Use the basis order of stochastic_lagrangian_basis (arXiv:2410.13572).
    """
    d = diagonal.size
    basis = stochastic_lagrangian_basis(d)
    triples = np.indices((d, d, d)).reshape(3, -1).T
    coordinates = (triples @ basis) % d
    codes = coordinates @ (d ** np.arange(6))
    rows, cols, points = [], [], []
    for i, left in enumerate(codes):
        for j, right in enumerate(codes):
            _, common, _ = np.intersect1d(
                left, right, assume_unique=True, return_indices=True
            )
            rows.extend([i] * len(common))
            cols.extend([j] * len(common))
            points.append(coordinates[i, common])
    pairs = np.concatenate(points)
    phase = jnp.prod(diagonal[pairs[:, :3]], axis=1)
    phase *= jnp.prod(diagonal[pairs[:, 3:]].conj(), axis=1)
    indices = (np.asarray(rows), np.asarray(cols))
    shape = (len(basis), len(basis))
    gram = jnp.zeros(shape, phase.real.dtype).at[indices].add(1)
    dressed = jnp.zeros(shape, phase.dtype).at[indices].add(phase)
    return gram / d**3, dressed / d**3


def _local_cliffords(key, d, shape):
    # The d+1 MUBs label cosets of the computational-basis stabilizer.
    # Its monomial part consists of affine permutations and quadratic phases.
    choices = jax.random.randint(
        key, (*shape, 5), 0, jnp.array([d + 1, d - 1, d, d, d])
    )
    basis, scale, shift, linear, quadratic = jnp.moveaxis(choices, -1, 0)
    x = jnp.arange(d)
    rows = ((scale[..., None] + 1) * x + shift[..., None]) % d
    power = (linear[..., None] * x + quadratic[..., None] * x**2) % d
    phases = jnp.exp(2j * jnp.pi * power / d)
    return phases[..., None] * qudit_mub_unitaries(d)[basis[..., None], rows]


def sample_two_qudit_cliffords(
    key: jax.Array, d: int, shape: tuple[int, ...]
) -> jax.Array:
    """
    Uniform independent two-qudit Cliffords up to phase, for an odd prime d.

    Return shape (*shape, d**2, d**2). Independent local Cliffords on each
    side randomize within a double coset. Coset weights count possible images
    of the first symplectic plane: two coordinate planes, rank-one graphs in
    either direction, then invertible graphs of each determinant except -1.
    """
    local_key, graph_key = jax.random.split(key)
    left1, left2, right1, right2 = _local_cliffords(local_key, d, (4, *shape))
    swap = tc.quditgates.swap_matrix_func(d)
    add = tc.quditgates.csum_matrix_func(d)
    eye = jnp.eye(d**2, dtype=swap.dtype)
    bridges = [eye, swap, add, swap @ add]
    x, y = np.indices((d, d)).reshape(2, -1)
    for factor in range(2, d):
        dest = d * ((x + y) % d) + (x + factor * y) % d
        bridges.append(eye[:, dest])
    rank_one = (d - 1) * (d + 1) ** 2
    weights = [1, 1, rank_one, rank_one] + [d * (d**2 - 1)] * (d - 2)
    draw = jax.random.randint(graph_key, shape, 0, sum(weights))
    selected = jnp.searchsorted(jnp.cumsum(jnp.array(weights)), draw, side="right")

    def product(left, right):
        return jnp.einsum("...ij,...kl->...ikjl", left, right).reshape(
            *shape, d**2, d**2
        )

    bridge = jnp.stack(bridges)[selected]
    return product(left1, left2) @ bridge @ product(right1, right2)


def qutrit_stabilizer_purities(state: jax.Array) -> jax.Array:
    """
    Third and fourth Pauli moments of a pure qutrit state of shape (3,)*N.

    Compute all D^2 Weyl overlaps by Fourier transforming shifted products.
    Changing the Fourier sign permutes the labels. Pauli phases cube to
    unity, so the third moment uses the complex cube. Both moments use the
    normalization 1/D of Eq. (22) in arXiv:2506.02127.
    """
    digits = np.indices(state.shape, dtype=np.int32).reshape(state.ndim, -1)
    shifts = jnp.zeros((state.size, state.size), dtype=jnp.int32)
    for row in jnp.asarray(digits):
        shifts = shifts * 3 + (row[:, None] + row[None, :]) % 3
    psi = state.ravel()
    overlaps = (psi * psi[shifts].conj()).reshape(state.size, *state.shape)
    # Each XLA FFT accepts at most three transformed axes.
    for start in range(1, state.ndim + 1, 3):
        axes = tuple(range(start, min(start + 3, state.ndim + 1)))
        overlaps = jnp.fft.fftn(overlaps, axes=axes)
    return (
        jnp.stack([jnp.sum(overlaps**3).real, jnp.sum(jnp.abs(overlaps) ** 4)])
        / state.size
    )
