"""Reference-qubit trajectories in monitored one-dimensional brickwork circuits."""

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from stim import Tableau  # pylint: disable=no-name-in-module
import tensorcircuit as tc

from tencirlab.random_circuits import brickwork_layer


def _project_z(state, mask, uniform):
    def project(v):
        cdf = jnp.cumsum(jnp.sum(jnp.abs(v) ** 2, axis=0))
        outcome = jnp.searchsorted(cdf, uniform * cdf[-1], side="right")
        keep = (jnp.arange(v.shape[-1]) & mask) == (outcome & mask)
        conditional = jnp.where(keep, v, 0)
        return conditional / jnp.linalg.norm(conditional)

    return jax.lax.cond(mask != 0, project, lambda v: v, state)


@partial(jax.jit, static_argnames=("start_parity",))
def evolve(
    state: jax.Array,
    gates: jax.Array,
    masks: jax.Array | None = None,
    uniforms: jax.Array | None = None,
    start_parity: int = 0,
) -> jax.Array:
    """
    Evolve a reference-by-system state through open alternating brickwork layers.

    Each mask selects system sites by computational-basis bit position. A uniform
    per monitored layer samples their joint Born distribution. Omit masks for an
    unmonitored circuit. Pass the same gates and masks to compare Born histories.
    """
    layers = (gates,) if masks is None else (gates, masks, uniforms)

    def step(v, items, parity):
        v = brickwork_layer(v, items[0], parity, batched=True)
        return v if masks is None else _project_z(v, items[1], items[2])

    def pair(v, items):
        v = step(v, tuple(a[0] for a in items), start_parity)
        return step(v, tuple(a[1] for a in items), 1 - start_parity), None

    pairs = len(gates) // 2
    if pairs:
        even = tuple(a[: 2 * pairs].reshape(pairs, 2, *a.shape[1:]) for a in layers)
        state = jax.lax.scan(pair, state, even)[0]
    if len(gates) % 2:
        state = step(state, tuple(a[-1] for a in layers), start_parity)
    return state


@lru_cache(maxsize=1)
def two_qubit_cliffords() -> tuple[Tableau, ...]:
    """The uniform sampling table for the two-qubit Clifford group modulo phase."""
    return tuple(Tableau.iter_all(2))


def clifford_probe_axis(
    circuit: tc.StabilizerCircuit,
    gates: np.ndarray,
    measured: np.ndarray,
    tableaus: tuple[Tableau, ...],
    early: bool = True,
) -> int:
    """
    Evolve a leading probe and a stabilizer chain; return 0 (mixed) or 1,2,3 (X,Y,Z).

    Integers in gates index the supplied two-qubit tableaus. Boolean masks are
    applied after the trailing monitored layers. Once the probe is pure, system
    operations cannot change its unsigned Pauli axis.
    """
    warmup = len(gates) - len(measured)
    n = measured.shape[1]

    def axis():
        for i, pauli in enumerate(("x", "y", "z"), 1):
            if circuit.expectation_ps(**{pauli: [0]}):
                return i
        return 0

    for t, layer in enumerate(gates):
        for j, site in enumerate(range(1 + t % 2, n, 2)):
            circuit.tableau_gate(site, site + 1, tableau=tableaus[layer[j]])
        if t >= warmup:
            sites = np.flatnonzero(measured[t - warmup]) + 1
            if sites.size:
                circuit.cond_measure_many(*sites.tolist())
            if early and (t - warmup) % 8 == 7 and (pole := axis()):
                return pole
    return axis()
