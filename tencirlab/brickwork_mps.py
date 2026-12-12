"""
Brickwork circuits applied to a matrix product state at fixed bond dimension.

Public MPS tensors are a tuple of (left bond, physical, right bond) site arrays
with open boundaries. Internally each layer acts on a zero-padded stack so
all of its gates share one batched SVD. Gates form an array of shape
``(tau, N // 2, d*d, d*d)``. Layer ``l`` acts on bonds
``(2i + l % 2, 2i + l % 2 + 1)``, so odd layers
use the first ``N // 2 - 1`` entries. ``N`` is even. Gate matrices use the order
(left, right) for both output and input, as in TensorCircuit.

Each gate is followed by a truncated SVD that keeps ``bond_dim`` singular values
and extracts a local normalization factor. The logarithms of these factors are
accumulated separately. Simultaneous truncation can leave the stored MPS norm
slightly different from one.
All gates of a layer are truncated together, so one evolution is a chain of
``tau`` batched SVDs rather than ``tau (N - 1)`` sequential ones.
The dense brickwork evolution supports differentiation through the truncations
as used by R. Cioli and D. A. Korbany, arXiv:2612.04521. The separate
``apply_copy_sweep`` uses a moving center for replica gates whose two outputs
always carry the same label.
"""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import tensorcircuit as tc

from tencirlab import _mps


def product_mps(states: jax.Array, bond_dim: int) -> tuple[jax.Array, ...]:
    """Product of normalized (N, d) site vectors with bond capacity bond_dim."""
    n_sites, dim = states.shape
    tensors = jnp.zeros((n_sites, bond_dim, dim, bond_dim), dtype=states.dtype)
    return _mps.site_tensors(tensors.at[:, 0, :, 0].set(states))


def compress_mps(
    tensors: tuple[jax.Array, ...], bond_dim: int
) -> tuple[jax.Array, ...]:
    """
    Normalized SVD compression of an MPS to ``bond_dim``, centered on site 0.

    The MPS is brought to left-canonical form and then truncated bond by bond from
    the right, keeping the ``bond_dim`` largest Schmidt values of each cut. The
    result has open boundaries and its canonical center at site zero.
    """
    n_sites = len(tensors)
    mps = tc.MPSCircuit(
        n_sites, dim=tensors[0].shape[1], tensors=tensors, center_position=0
    )
    mps.position(n_sites - 1)
    for site in range(n_sites - 2, -1, -1):
        mps.reduce_dimension(site, split={"max_singular_values": bond_dim})
    mps.normalize()
    return tuple(mps.get_tensors())


def _pair(
    weights: jax.Array, left: jax.Array, right: jax.Array, gate: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Gate and truncate one pair of right-canonical sites with left Schmidt values."""
    bond, dim = left.shape[:2]
    theta = jnp.einsum("asb,btc->astc", left, right)
    theta = jnp.einsum("uvst,astc->auvc", gate.reshape((dim,) * 4), theta)
    _, s, vh, _ = tc.backend.svd(
        (weights[:, None, None, None] * theta).reshape(bond * dim, dim * bond),
        max_singular_values=bond,
    )
    vh = vh.reshape(bond, dim, bond)
    s = jnp.real(s)
    norm = jnp.linalg.norm(s)
    left = jnp.einsum("astc,ktc->ask", theta, vh.conj()) / norm
    return left, vh, s / norm, jnp.log(norm)


def _layer(
    tensors: jax.Array, schmidt: jax.Array, gates: jax.Array, offset: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """All gates of one layer on pairs ``(offset + 2i, offset + 2i + 1)`` at once."""
    pairs = (tensors.shape[0] - offset) // 2
    stop = offset + 2 * pairs
    sites = tensors[offset:stop].reshape(pairs, 2, *tensors.shape[1:])
    left, right, s, lost = jax.vmap(_pair)(
        schmidt[offset:stop:2], sites[:, 0], sites[:, 1], gates[:pairs]
    )
    pair_sites = jnp.stack([left, right], 1).reshape(2 * pairs, *tensors.shape[1:])
    tensors = tensors.at[offset:stop].set(pair_sites)
    return tensors, schmidt.at[offset + 1 : stop : 2].set(s), jnp.sum(lost)


def apply_brickwork(
    tensors: tuple[jax.Array, ...], gates: jax.Array
) -> tuple[tuple[jax.Array, ...], jax.Array]:
    """
    Apply a brickwork to a normalized product MPS, truncating each layer at once.

    The state is kept in right-canonical form together with the Schmidt values of
    every bond (M. B. Hastings, J. Math. Phys. 50, 095207 (2009)). All gates of a
    layer act on disjoint pairs, so they are applied and truncated as one batched
    SVD of the Schmidt-weighted pair tensor, and the sequential chain has length
    ``tau``. After truncations the stored weights are only approximately the Schmidt
    values, so the kept subspace of each gate is close to, but not exactly, the
    optimal one of a moving-center sweep. The returned tensors represent the
    truncated state divided by the exponential of the returned logarithm of the
    kept norms, exactly, whatever the gauge error. The bond dimension is that of
    the input.
    """
    state, log_norm = _apply_layers(_mps.pad_mps(tensors), gates)
    return _mps.site_tensors(state), log_norm


def _product_weights(tensors):
    n_sites, bond = tensors.shape[:2]
    return jnp.zeros((n_sites + 1, bond), tensors.real.dtype).at[:, 0].set(1)


def _period(tensors, schmidt, gates):
    def two_layers(carry, pair):
        state, weights, log_norm, spectrum = carry
        state, weights, even = _layer(state, weights, pair[0], 0)
        spectrum = jnp.maximum(spectrum, weights.max(axis=0))
        state, weights, odd = _layer(state, weights, pair[1], 1)
        spectrum = jnp.maximum(spectrum, weights.max(axis=0))
        return (state, weights, log_norm + even + odd, spectrum), None

    depth = gates.shape[0]
    pairs = gates[: depth - depth % 2].reshape(-1, 2, *gates.shape[1:])
    init = (tensors, schmidt, jnp.zeros((), tensors.real.dtype), schmidt.max(axis=0))
    (state, weights, log_norm, spectrum), _ = jax.lax.scan(two_layers, init, pairs)
    if depth % 2:
        state, weights, last = _layer(state, weights, gates[-1], 0)
        log_norm = log_norm + last
        spectrum = jnp.maximum(spectrum, weights.max(axis=0))
    return state, weights, log_norm, spectrum


def _apply_layers(tensors, gates):
    tensors = tensors.astype(jnp.result_type(tensors, gates))
    state, _, log_norm, _ = _period(tensors, _product_weights(tensors), gates)
    return state, log_norm


def brickwork_observations(
    start: tuple[jax.Array, ...],
    gates: jax.Array,
    periods: int,
    observe: Callable[[tuple[jax.Array, ...]], jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """
    Repeat a brickwork period from a normalized product MPS, returning readouts.

    Each period starts on even bonds and carries forward all Schmidt weights.
    The two arrays include the initial state. The first stacks `observe` applied
    to the stored site tensors. An expectation callback divides by the contracted
    MPS norm when reporting a normalized observable. The second array gives the
    elementwise maximum of the
    retained, normalized weighted-SVD spectra over all bonds and layers of the
    period. After simultaneous truncations these are approximate Schmidt values.
    The last column diagnoses saturation of the working bond capacity.
    """
    state = _mps.pad_mps(start)
    state = state.astype(jnp.result_type(state, gates))
    weights = _product_weights(state)

    def step(carry, _):
        tensors, schmidt, _, spectrum = _period(*carry, gates)
        return (tensors, schmidt), (observe(_mps.site_tensors(tensors)), spectrum)

    _, (values, spectra) = jax.lax.scan(step, (state, weights), None, length=periods)
    values = jnp.concatenate((observe(_mps.site_tensors(state))[None], values))
    spectra = jnp.concatenate((weights.max(axis=0)[None], spectra))
    return values, spectra


def _copy_bond(left, right, gate):
    """Apply |x,y> -> sum_z A[z,x,y]|z,z> and truncate its block diagonal SVD."""
    bond, dim, _ = left.shape
    blocks = jnp.einsum("zxy,axb,byc->zac", gate, left, right)
    u, s, vh = jnp.linalg.svd(blocks, full_matrices=False)
    values, ids = jax.lax.top_k(s.ravel(), bond)
    labels, modes = ids // bond, ids % bond
    basis = jax.nn.one_hot(labels, dim, dtype=left.dtype)
    left = jnp.einsum("ka,kz->azk", u[labels, :, modes], basis)
    right = jnp.einsum("kc,kz,k->kzc", vh[labels, modes], basis, values)
    return left, right


def _shift_center(left, right):
    """Move the canonical center past a bond with no gate."""
    bond, dim, _ = left.shape
    q, r = jnp.linalg.qr(left.reshape(-1, bond))
    return q.reshape(left.shape), (r @ right.reshape(bond, -1)).reshape(bond, dim, bond)


@partial(jax.jit, static_argnames=("reverse",))
def apply_copy_sweep(
    tensors: tuple[jax.Array, ...],
    gates: jax.Array,
    schedule: jax.Array,
    *,
    reverse: bool = False,
) -> tuple[jax.Array, ...]:
    """
    Sweep shared-output gates along an open MPS, as in arXiv:2506.02127.

    A gate of shape (d, d, d) maps |x,y> to sum_z A[z,x,y]|z,z>.
    schedule[i] selects a gate in the stack for bond (i, i+1), or -1 for
    just moving the canonical center. Start with the center at site zero
    and finish at the last site. With reverse=True start at the last site
    and sweep left, still indexing bonds and gate inputs from left to right.

    Keep the original bond capacity without normalizing. Split the pair into
    d independent SVD blocks and keep the largest singular values across them.
    """
    state = _mps.pad_mps(tensors)
    state = state.astype(jnp.result_type(state, gates))
    if reverse:
        state = state[::-1].transpose(0, 3, 2, 1)
        schedule = schedule[::-1]
        gates = gates.swapaxes(-1, -2)

    def visit(left, item):
        right, kind = item
        site, center = jax.lax.cond(
            kind < 0,
            lambda: _shift_center(left, right),
            lambda: _copy_bond(left, right, gates[kind]),
        )
        return center, site

    last, rest = jax.lax.scan(visit, state[0], (state[1:], schedule))
    state = jnp.concatenate((rest, last[None]))
    if reverse:
        state = state[::-1].transpose(0, 3, 2, 1)
    return _mps.site_tensors(state)


def mps_overlap(bra: tuple[jax.Array, ...], ket: tuple[jax.Array, ...]) -> jax.Array:
    """``<bra|ket>`` for two MPS of any bond dimensions."""
    return _overlap(_mps.pad_mps(bra), _mps.pad_mps(ket))


def _overlap(bra, ket):
    def step(env, sites):
        a, b = sites
        return jnp.einsum("ab,asc,bsd->cd", env, a.conj(), b), None

    env = (
        jnp.zeros((bra.shape[1], ket.shape[1]), jnp.result_type(bra, ket))
        .at[0, 0]
        .set(1)
    )
    env, _ = jax.lax.scan(step, env, (bra, ket))
    return env[0, 0]


def brickwork_log_fidelity(
    gates: jax.Array, start: tuple[jax.Array, ...], target: tuple[jax.Array, ...]
) -> jax.Array:
    """
    ``-log |<target| T U_tau ... T U_1 |start>|``, truncating by ``T`` after each gate.

    The bond dimension of ``start`` sets the truncation. This is the cost of the
    truncated state. It is not a bound on the untruncated fidelity: a discarded
    component can cancel part of the overlap. Compare with a larger bond dimension
    to estimate the error of the circuit itself.
    """
    state, log_norm = _apply_layers(_mps.pad_mps(start), gates)
    return -jnp.log(jnp.abs(_overlap(_mps.pad_mps(target), state))) - log_norm


def product_layer(states: jax.Array) -> jax.Array:
    """
    One even brickwork layer of products of single-site unitaries mapping ``|0>`` to
    the normalized ``states`` of shape (N, d), shape ``(1, N // 2, d*d, d*d)``.

    Used with ``compress_mps(target, 1)`` as the warm start of B. Jaderberg et al.,
    Phys. Rev. Res. 8, 013081 (2026).
    """
    dim = states.shape[1]
    basis = jnp.eye(dim, dtype=states.dtype)
    rows = jnp.concatenate(
        [
            states[:, None, :],
            jnp.broadcast_to(basis[1:], (states.shape[0], dim - 1, dim)),
        ],
        axis=1,
    )
    q, r = jnp.linalg.qr(rows.swapaxes(1, 2))
    # The first column of q maps |0> to the state; a site equal to a basis state
    # makes later columns of r vanish, and their phase is then arbitrary.
    phases = jnp.diagonal(r, axis1=1, axis2=2)
    phases = jnp.where(jnp.abs(phases) > 0, phases / jnp.abs(phases), 1)
    unitaries = q * phases[:, None, :]
    pairs = jnp.einsum("iab,icd->iacbd", unitaries[0::2], unitaries[1::2])
    return pairs.reshape(1, states.shape[0] // 2, dim * dim, dim * dim)


def _string_overlaps(state, background, probes, start, width):
    """Contract all consecutive lengths with common left and right environments."""
    env = jnp.zeros(state.shape[1], jnp.result_type(state, background)).at[0].set(1)
    outside = jnp.einsum("lasb,s->lab", state, background.conj())

    def propagate(x, matrix):
        y = matrix @ x
        y = y / jnp.linalg.norm(y)
        return y, y

    left, _ = jax.lax.scan(propagate, env, outside[:start].swapaxes(1, 2))
    _, right = jax.lax.scan(propagate, env, outside[start + 1 :], reverse=True)
    right = jnp.concatenate([right, env[None]])[:width]
    bras = jnp.concatenate([background[None], probes]).conj()

    def insert(x, pair):
        site, rest = pair
        x = jnp.einsum("ka,asb,ks->kb", x, site, bras)
        values = x @ rest
        return x, values[1:] / values[0]

    initial = jnp.broadcast_to(
        left.astype(jnp.result_type(bras, left)), (len(bras), len(left))
    )
    return jax.lax.scan(insert, initial, (state[start : start + width], right))[1]


@partial(
    jax.jit, static_argnames=("start", "width", "steps", "bond_dim", "first_parity")
)
def brickwork_string_overlaps(
    states: jax.Array,
    gate: jax.Array,
    background: jax.Array,
    probes: jax.Array,
    *,
    start: int,
    width: int,
    steps: int,
    bond_dim: int,
    first_parity: int = 0,
) -> jax.Array:
    """
    Measure product strings in an open, spatially homogeneous brickwork circuit.

    Evolve the product of the rows of states using the two-site map gate on
    both parities. Replace the background bra by each probe on 1 through
    width consecutive sites beginning at start. Divide by the all-background
    overlap to cancel the common scale of a nonunitary evolution. The result
    has shape (steps + 1, width, probes), including the input. As in
    apply_brickwork, the parallel Schmidt truncation is approximate.
    """
    states = jnp.asarray(states, dtype=jnp.result_type(states, gate))
    n, d = states.shape
    tensors = (
        jnp.zeros((n, bond_dim, d, bond_dim), states.dtype).at[:, 0, :, 0].set(states)
    )
    schmidt = jnp.zeros((n + 1, bond_dim), states.real.dtype).at[:, 0].set(1)
    gates = jnp.broadcast_to(gate, (n // 2, *gate.shape))

    def measure(state):
        return _string_overlaps(state, background, probes, start, width)

    def period(carry, _):
        x, w = carry
        x, w, _ = _layer(x, w, gates, first_parity)
        x, w, _ = _layer(x, w, gates, 1 - first_parity)
        return (x, w), measure(x)

    _, rows = jax.lax.scan(period, (tensors, schmidt), None, length=steps)
    return jnp.concatenate([measure(tensors)[None], rows])
