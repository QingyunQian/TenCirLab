"""Conditional fourth moments of a qubit probe in monitored brickwork circuits."""

from functools import lru_cache, partial
from itertools import product
from math import comb

import jax
import jax.numpy as jnp
import numpy as np

from tencirlab.random_circuits import brickwork_layer


@lru_cache(maxsize=None)
def bloch_operators(order: int) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """Tensor-power coefficient matrices for Bloch monomials of degree two and above."""
    paulis = (
        np.eye(2),
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.diag([1, -1]),
    )
    mats = {}
    for labels in product(range(4), repeat=order):
        key = tuple(labels.count(i) for i in (1, 2, 3))
        a = np.ones((1, 1))
        for i in labels:
            a = np.kron(a, paulis[i])
        mats[key] = mats.get(key, 0) + a / 2**order
    keys = sorted(k for k in mats if sum(k) >= 2)
    return keys, np.stack([mats[k] for k in keys])


def _expand_bits(sites, n):
    source = np.arange(1 << len(sites), dtype=np.int32)
    result = np.zeros_like(source)
    for i, site in enumerate(sites):
        result |= ((source >> (len(sites) - 1 - i)) & 1) << (n - 1 - site)
    return result


def measurement_routes(n: int, masks: np.ndarray) -> tuple[np.ndarray, ...]:
    """Pack commuting Z measurements into static-width groups of up to five sites."""
    k = min(5, n)
    count = 1 << k
    max_groups = (n + k - 1) // k
    template = (
        np.zeros(count, np.int32),
        np.zeros(1 << (n - k), np.int32),
        np.zeros((count, count)),
        np.zeros(count, np.int32),
        np.int32(0),
    )
    steps = []
    for mask in masks:
        selected = [s for s in range(n) if int(mask) & (1 << (n - 1 - s))]
        groups = []
        for j in range(0, len(selected), k):
            actual = selected[j : j + k]
            dummy = [s for s in range(n) if s not in actual][: k - len(actual)]
            slots = dummy + actual
            rest = [s for s in range(n) if s not in slots]
            codes = np.arange(count)
            mapped = codes % (1 << len(actual))
            groupbits = _expand_bits(actual, n)
            groups.append(
                (
                    _expand_bits(slots, n),
                    _expand_bits(rest, n),
                    (codes[:, None] == mapped).astype(float),
                    groupbits[mapped],
                    np.int32(groupbits[-1]),
                )
            )
        groups.extend([template] * (max_groups - len(groups)))
        steps.append(groups)
    return tuple(np.array([[v[i] for v in layer] for layer in steps]) for i in range(5))


def _monomials(v, degrees):

    def powers(t):
        t2 = t * t
        return (jnp.ones_like(t), t, t2, t2 * t, t2 * t2)

    x, y, z = (powers(v[..., i]) for i in range(3))
    return jnp.stack([x[i] * y[j] * z[k] for i, j, k in degrees], axis=-1)


@partial(jax.jit, static_argnames=("start_parity",))
def conditional_fourth_moments(
    initial: jax.Array,
    gates: jax.Array,
    routing: tuple[jax.Array, ...],
    uniforms: jax.Array,
    start_parity: int,
) -> tuple[jax.Array, jax.Array]:
    """
    Return terminal and conditional-increment estimates of the probe's Bloch moments.

    The terms of degree two through four use the ordering of bloch_operators(4).
    Each column of uniforms is an independent Born history. Integrating over each
    current measurement gives a second unbiased estimate of the same moment.
    """
    batch = uniforms.shape[-1]
    dim = initial.shape[-1]
    codes = routing[0].shape[-1]
    basis = jnp.arange(dim, dtype=jnp.int32)
    ids = jnp.arange(batch)
    degrees = bloch_operators(4)[0]

    def group_step(carry, args):
        psi, correction, previous = carry
        slots, rest, route, physical, mask, u = args

        def project():
            perm = jnp.reshape(slots[:, None] | rest[None, :], (-1,))
            a = jnp.reshape(psi[:, 0, perm], (batch, codes, -1))
            z = jnp.reshape(psi[:, 1, perm], (batch, codes, -1))
            # Sum dummy slots before normalizing the actual measured branches.
            aa = jnp.sum(jnp.abs(a) ** 2, axis=-1)
            zz = jnp.sum(jnp.abs(z) ** 2, axis=-1)
            az = jnp.sum(a * jnp.conj(z), axis=-1)
            stats = jnp.einsum(
                "oc,bck->bok",
                route,
                jnp.stack(
                    (aa + zz, 2 * jnp.real(az), -2 * jnp.imag(az), aa - zz), axis=-1
                ),
            )
            mass = stats[:, :, 0]
            probs = mass / jnp.sum(mass, axis=1, keepdims=True)
            vec = stats[:, :, 1:] / jnp.where(mass > 0, mass, 1.0)[:, :, None]
            moments = _monomials(vec, degrees)
            cdf = jnp.cumsum(mass, axis=1)
            cdf = cdf / cdf[:, -1:]
            choice = jnp.sum((u[:, None] >= cdf[:, :-1]).astype(jnp.int32), axis=1)
            picked = moments[ids, choice]
            innovation = jnp.sum(probs[:, :, None] * moments, axis=1) - picked
            keep = (basis & mask)[None, :] == physical[choice, None]
            state = (
                jnp.where(keep[:, None, :], psi, 0.0)
                / jnp.sqrt(mass[ids, choice])[:, None, None]
            )
            return state, correction + jnp.sum(innovation, axis=0), picked

        return (
            jax.lax.cond(mask != 0, project, lambda: (psi, correction, previous)),
            None,
        )

    def step(carry, args, parity):
        state, correction, previous = carry
        state = brickwork_layer(state, args[0], parity, batched=True)
        return jax.lax.scan(group_step, (state, correction, previous), args[1:])[0]

    def pair(carry, args):
        for j in (0, 1):
            carry = step(carry, tuple(x[j] for x in args), (start_parity + j) % 2)
        return carry, None

    layers = (gates, *routing, uniforms)
    pairs = len(gates) // 2
    probe = initial @ initial.conj().T
    coherence = probe[0, 1]
    bloch = (
        jnp.stack(
            (2 * coherence.real, -2 * coherence.imag, (probe[0, 0] - probe[1, 1]).real)
        )
        / jnp.trace(probe).real
    )
    terminal = _monomials(bloch, degrees)
    carry = (
        jnp.broadcast_to(initial, (batch, *initial.shape)),
        jnp.zeros(len(degrees), initial.real.dtype),
        jnp.broadcast_to(terminal, (batch, len(degrees))),
    )
    if pairs:
        data = tuple(x[: 2 * pairs].reshape(pairs, 2, *x.shape[1:]) for x in layers)
        carry = jax.lax.scan(pair, carry, data)[0]
    if len(gates) % 2:
        carry = step(carry, tuple(x[-1] for x in layers), start_parity)
    _, correction, last = carry
    direct = jnp.mean(last, axis=0)
    return direct, direct + correction / batch


@lru_cache(maxsize=None)
def dicke_basis(order: int) -> np.ndarray:
    """Orthonormal symmetric-subspace basis for order copies of one qubit."""
    basis = np.zeros((1 << order, order + 1))
    for i in range(1 << order):
        weight = i.bit_count()
        basis[i, weight] = 1.0 / np.sqrt(comb(order, weight))
    return basis


@lru_cache(maxsize=None)
def qubit_moment_references(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the (Haar, maximally mixed) single-qubit k-copy reference moments."""
    basis = dicke_basis(order)
    return basis @ basis.T / (order + 1), np.eye(1 << order) / (1 << order)


def trace_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Half the trace norm ||a - b||_1 for Hermitian operators."""
    return float(np.abs(np.linalg.eigvalsh(a - b)).sum() / 2)


def _isotropic_bloch(values: np.ndarray) -> np.ndarray:
    keys = bloch_operators(4)[0]
    axis2 = [keys.index(tuple(2 if i == j else 0 for i in range(3))) for j in range(3)]
    axis4 = [keys.index(tuple(4 if i == j else 0 for i in range(3))) for j in range(3)]
    pairs4 = [keys.index(tuple(0 if i == j else 2 for i in range(3))) for j in range(3)]
    s2 = values[..., axis2].sum(axis=-1)
    s4 = values[..., axis4].sum(axis=-1) + 2 * values[..., pairs4].sum(axis=-1)
    result = np.zeros_like(values)
    result[..., axis2] = s2[..., None] / 3
    result[..., axis4] = s4[..., None] / 5
    result[..., pairs4] = s4[..., None] / 15
    return result


def _positive_projector(delta: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(delta)
    positive = v[:, w > 0]
    return positive @ positive.conj().T


def fourth_moment_bounds(
    direct: np.ndarray,
    conditional: np.ndarray,
    *,
    exact: bool = False,
    weights: np.ndarray | None = None,
) -> dict[str, tuple[float, float, float]]:
    """
    Estimate four-copy trace distances to Haar and I/2 from moment batches.

    Combines terminal radial moments from ``direct`` with conditional angular
    increments from ``conditional``. Returns ``{"haar": (upper, dual, radial),
    "identity": (upper, dual, radial)}`` combining the plug-in upper bound,
    cross-fitted dual witness, and symmetric-sector radial witness.
    """
    haar_ref, ident_ref = qubit_moment_references(4)
    sym_ref = 5.0 * haar_ref
    basis = dicke_basis(4)
    moments = np.asarray(conditional) + _isotropic_bloch(
        np.asarray(direct) - np.asarray(conditional)
    )

    def matrix(values, counts):
        mean = np.average(values, axis=0, weights=counts)
        return ident_ref + np.tensordot(mean, bloch_operators(4)[1], axes=1)

    matrices = [matrix(moments, weights)]
    if not exact and len(moments) > 1:
        for start in (0, 1):
            half_weights = None if weights is None else weights[start::2]
            matrices.append(matrix(moments[start::2], half_weights))

    def bounds(target):
        if target == "identity":
            deltas = [m - ident_ref for m in matrices]
            offset = 0.0
            radial = float(np.vdot(sym_ref, deltas[0]).real)
        else:
            symmetric = [basis.T @ m @ basis for m in matrices]
            offset = radial = 1.0 - float(np.trace(symmetric[0]).real)
            deltas = [m - np.eye(5) / 5 for m in symmetric]
        upper = offset + float(np.maximum(np.linalg.eigvalsh(deltas[0]), 0).sum())
        if exact:
            dual = upper
        elif len(deltas) == 1:
            dual = radial
        else:
            first, second = deltas[1:]
            dual = (
                offset
                + (
                    float(np.vdot(_positive_projector(first), second).real)
                    + float(np.vdot(_positive_projector(second), first).real)
                )
                / 2
            )
        return (upper, dual, radial)

    return {target: bounds(target) for target in ("haar", "identity")}
