"""Temporal influence functionals for kicked Ising models on bipartite trees."""

from functools import partial

import jax
import jax.numpy as jnp


def _mix(matrix, x):
    return (matrix @ x.reshape(4, -1)).reshape(x.shape)


def _branches(x, b, two):
    # The leading index is the shared spin history (ket, bra).
    out = b[:, None] @ x
    if two:
        out = out @ b[:, None].mT
    return out


def _extend(bath, length, kick, phase, two):
    """Append one slice, compress from the trace end and refit from the start."""
    size = bath.shape[2]
    rank = size if two else 1
    boundary = jnp.zeros((4, size, size, rank), bath.dtype)
    trace = boundary.at[:, 0, 0, 0].set(jnp.array([1, 0, 0, 1]))
    identity = jnp.zeros_like(bath[0]).at[:, 0, 0].set(1)
    # The newest slice ends in a trace and receives no earlier environment.
    bath = bath.at[length - 1].set(identity)
    right = jnp.zeros((len(bath), *trace.shape), bath.dtype)

    def reverse(j, carry):
        env, blocks = carry
        i = length - 1 - j
        z = _branches(env, bath[i], two)
        w = z.reshape(4, size, -1)
        # Unitarity of the doubled kick leaves four independent Gram blocks.
        values, vectors = jnp.linalg.eigh(w @ w.conj().mT)
        _, keep = jax.lax.top_k(values.ravel(), size)
        spin, idx = keep // size, keep % size
        selected = vectors[spin, :, idx]
        project = (
            jnp.zeros_like(vectors).at[spin, jnp.arange(size)].set(selected.conj())
        )
        env = _mix(kick, (project @ w).reshape(z.shape))
        return env, blocks.at[i].set(z)

    _, right = jax.lax.fori_loop(0, length, reverse, (trace, right))

    # Refit the left isometries against the projected right environments.
    def forward(i, carry):
        env, fit = carry
        x = env.reshape(4, size, -1) @ right[i].reshape(4, size, -1).mT
        q = jnp.linalg.qr(x.reshape(-1, size))[0].reshape(x.shape)
        new = (q.conj().mT @ env.reshape(4, size, -1)).reshape(env.shape)
        new = _mix(kick.T, _branches(new, bath[i].mT, two))
        out = jnp.where(i == length - 1, x / jnp.linalg.norm(x), q)
        return new, fit.at[i].set(_mix(phase, out))

    initial = boundary.at[:, 0, 0, 0].set(kick[0])
    return jax.lax.fori_loop(0, length, forward, (initial, jnp.zeros_like(bath)))[1]


def _magnetization(bath, length, kick):
    size = bath.shape[-1]

    def absorb(i, env):
        b = bath[i].mT
        part = _branches(env, b, True)
        closed = b @ part.reshape(4, size, -1)
        return _mix(kick.T, closed.reshape(env.shape))

    initial = jnp.zeros((4, size, size, size), bath.dtype).at[:, 0, 0, 0].set(kick[0])
    p = jax.lax.fori_loop(0, length, absorb, initial)[:, 0, 0, 0]
    return (p[0] - p[3]) / (p[0] + p[3])


@partial(jax.jit, static_argnames=("steps", "bond"))
def tree_influence_z(
    single: jax.Array, zz: jax.Array, steps: int, bond: int
) -> jax.Array:
    """
    Bulk Z at degree-three sites of the subdivided trivalent tree.

    Start with all spins up. Each period applies a uniform (2, 2) unitary
    single followed by the diagonal gate zz = RZZ(±pi/2) on each edge.
    This angle makes the normalized interaction in history space unitary.
    Two influence MPS (arXiv:2504.07344) encode the degree-two and degree-three
    environments, each with temporal rank at most bond. Return the normalized
    complex Z trace from time zero to steps. Use the real part as the estimate
    and the residual imaginary part as a truncation diagnostic.
    """
    kick = jnp.kron(single, single.conj()).T
    g = jnp.diag(zz.reshape(4, 4)).reshape(2, 2)
    phase = jnp.kron(g, g.conj()) / 2
    # Each MPS site stores (ket-bra pair, earlier bond, later bond).
    empty = jnp.zeros((steps, 4, bond, bond), dtype=phase.dtype)

    def step(carry, length):
        edge, vertex = carry
        new_edge = _extend(vertex, length, kick, phase, False)
        new_vertex = _extend(edge, length, kick, phase, True)
        # The last diagonal layer commutes with the observable.
        return (new_edge, new_vertex), _magnetization(new_edge, length, kick)

    _, values = jax.lax.scan(step, (empty, empty), jnp.arange(1, steps))
    return jnp.concatenate((jnp.array([1, kick[0, 0] - kick[0, 3]]), values))
