"""
Postselection of Clifford codes under identical phase-covariant qubit channels.

NumPy builds the integer bitmasks and multiplicities once per encoder on the
host. JAX evaluates the resulting channel or rotation polynomials across a grid.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc


def _products(xs, zs, signs):
    """Products of generators in i^phase X^x Z^z form, new generators on the left."""
    size = 1 << len(xs)
    x = np.zeros(size, dtype=np.uint32)
    z = np.zeros_like(x)
    phase = np.zeros(size, dtype=np.int16)
    for bit, (dx, dz, minus) in enumerate(zip(xs, zs, signs)):
        stop = 1 << bit
        old, new = slice(stop), slice(stop, 2 * stop)
        x[new] = x[old] ^ dx
        z[new] = z[old] ^ dz
        phase[new] = (
            phase[old]
            + int(dx & dz).bit_count()
            + 2 * int(minus)
            + 2 * np.bitwise_count(dz & x[old])
        )
    return x, z, phase


def channel_paths(
    encoder: tc.StabilizerCircuit, logical_qubits: int, diagonal: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Group Pauli-transfer paths for |0>^n input and zero ancilla syndrome.

    Rows label logical Paulis by (X mask, Z mask), most significant site first.
    With diagonal=True only Z strings are requested. A phase-covariant channel
    preserves the physical X mask. Pairing matching masks avoids a physical
    density matrix. Powers refer to I->Z, Z->Z, X->X and X->Y, respectively.
    """
    tableau = encoder.current_tableau()
    n = len(tableau)
    k = logical_qubits
    xx, xz, zx, zz, xminus, zminus = tableau.to_numpy()
    bits = np.uint32(1) << np.arange(n - 1, -1, -1, dtype=np.uint32)
    keep = 0 if diagonal else k
    xs = np.concatenate((zx[::-1] @ bits, xx[:keep][::-1] @ bits))
    zs = np.concatenate((zz[::-1] @ bits, xz[:keep][::-1] @ bits))
    minus = np.concatenate((zminus[::-1], xminus[:keep][::-1]))
    x, z, phase = _products(xs, zs, minus)
    indices = np.arange(x.size, dtype=np.uint32)
    logical = indices >> (n - k)
    canonical = np.bitwise_count((indices >> n) & logical).astype(np.int16)
    negative = ((phase + canonical - np.bitwise_count(x & z)) & 2) != 0

    # The input projector contains all encoded Z strings. Each physical X mask
    # has the same multiplicity on its support (the kernel of a binary map).
    order = np.argsort(x[: 1 << n], kind="stable")
    ordered_x = x[order]
    start = np.searchsorted(ordered_x, x)
    stop = np.searchsorted(ordered_x, x, side="right")
    keys, signs = [], []
    radix = n + 1
    for offset in range(int(np.max(stop - start))):
        target = np.flatnonzero(start + offset < stop)
        source = order[start[target] + offset]
        valid = (z[source] & ~z[target] & ~x[target]) == 0
        target, source = target[valid], source[valid]
        mask, before, after = x[target], z[source], z[target]
        added = np.bitwise_count(after & ~before & ~mask).astype(np.int64)
        same_z = np.bitwise_count(before & ~mask)
        rotated = mask & (before ^ after)
        same_xy = np.bitwise_count(mask ^ rotated)
        cross_xy = np.bitwise_count(rotated)
        key = (
            ((logical[target].astype(np.int64) * radix + added) * radix + same_z)
            * radix
            + same_xy
        ) * radix + cross_xy
        parity = (
            negative[target]
            ^ negative[source]
            ^ ((np.bitwise_count(rotated & before) & 1) != 0)
        )
        keys.append(key)
        signs.append(1 - 2 * parity.astype(np.int32))
    labels, inverse = np.unique(np.concatenate(keys), return_inverse=True)
    weights = np.bincount(inverse, weights=np.concatenate(signs))
    labels, weights = labels[weights != 0], weights[weights != 0]
    exponents = []
    for _ in range(4):
        labels, exponent = np.divmod(labels, radix)
        exponents.append(exponent)
    # Share compiled shapes among encoders with different nonzero path counts.
    pad = (1 << (len(labels) - 1).bit_length()) - len(labels)
    return (
        np.pad(labels, (0, pad)).astype(np.int32),
        np.pad(np.stack(exponents[::-1], axis=1), ((0, pad), (0, 0))).astype(np.int32),
        np.pad(weights, (0, pad)),
    )


@partial(jax.jit, static_argnames=("rows",))
def logical_pauli_sums(
    paths: tuple[jax.Array, jax.Array, jax.Array], transfer: jax.Array, rows: int
) -> jax.Array:
    """
    Evaluate unnormalized, postselected logical Pauli coordinates on a channel grid.

    The input columns are the transfer coefficients (I->Z, Z->Z, X->X, X->Y)
    of a trace-preserving phase-covariant channel, with Y->X = -(X->Y).
    Divide row zero by 2**(n-k) for syndrome success, or divide all rows by
    row zero for conditional Pauli expectations.
    """
    labels, powers, weights = paths

    def evaluate(t):
        term = weights * jnp.prod(t[None, :] ** powers, axis=1)
        return jax.ops.segment_sum(term, labels, num_segments=rows)

    return jax.vmap(evaluate)(transfer)


def transversal_z_amplitudes(
    encoder: tc.StabilizerCircuit, logical_qubits: int, angles: jax.Array
) -> jax.Array:
    """
    Logical amplitudes for identical coherent Rz errors on |0>^n, conditioned
    on measuring every decoded ancilla in zero.

    Group the products of U-dagger Z_i U by their logical flip mask and their
    weight. The resulting polynomial gives all requested rotation angles.
    Amplitudes include the postselection norm.
    """
    inverse = encoder.current_inverse_tableau()
    n = len(inverse)
    k = logical_qubits
    _, _, zx, zz, _, minus = inverse.to_numpy()
    bits = np.uint32(1) << np.arange(n - 1, -1, -1, dtype=np.uint32)
    x, _, phase = _products(zx @ bits, zz @ bits, minus)
    terms = np.flatnonzero((x & ((1 << (n - k)) - 1)) == 0)
    weight = np.bitwise_count(terms.astype(np.uint32)).astype(np.int32)
    coeff = np.zeros((1 << k, n + 1), dtype=complex)
    np.add.at(coeff, (x[terms] >> (n - k), weight), 1j ** ((phase[terms] - weight) % 4))
    return _rotation_polynomial(jnp.asarray(coeff), angles)


@jax.jit
def _rotation_polynomial(coeff, angles):
    n = coeff.shape[1] - 1
    weight = jnp.arange(n + 1)
    angle = angles[:, None] / 2
    return (jnp.cos(angle) ** (n - weight) * jnp.sin(angle) ** weight) @ coeff.T
