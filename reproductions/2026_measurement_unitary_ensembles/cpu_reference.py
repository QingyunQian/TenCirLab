"""CPU reference for replaying exact Born trees and sampled histories."""

import numpy as np

from tencirlab.measurement_instruments import bloch_operators


def bit_table(sites, outer, inner):
    """Original local computational index, with outer bits preceding inner bits."""
    order = outer + inner
    a = np.arange(1 << len(sites)).reshape((2,) * len(sites))
    return a.transpose([sites.index(s) for s in order]).reshape(1 << len(outer), -1)


def operation(live, sites, outcomes, gate):
    free = [s for s in sites if s in live]
    fixed = [s for s in sites if s not in free]
    kept = [s for s in sites if s not in outcomes]
    other = [s for s in live if s not in sites]
    order = tuple([0, 1] + [2 + live.index(s) for s in other + free])
    rows = bit_table(sites, outcomes, kept).ravel()
    cols = bit_table(sites, fixed, free)
    tables = np.ascontiguousarray(gate[rows][:, cols].transpose(1, 2, 0))
    return (
        len(live),
        order,
        1 << len(other),
        tuple(fixed),
        tuple(outcomes),
        tables,
    ), other + kept


def schedule(n, gates, masks, start_parity):
    live = list(range(n))
    ops = []
    final_measurement = -1
    for t, (row, mask) in enumerate(zip(gates, masks)):
        parity = (t + start_parity) % 2
        pairs = [([j, j + 1], row[a]) for a, j in enumerate(range(parity, n - 1, 2))]
        idle = set(range(n)).difference(s for sites, _ in pairs for s in sites)

        measured = {s for s in range(n) if int(mask) & (1 << (n - 1 - s))}

        for site in sorted(idle):
            if site in measured and site in live:
                pairs.append(([site], np.eye(2)))
        # Disjoint gates commute. Releasing measured dimensions first bounds workspace.
        pairs.sort(
            key=lambda pair, measured=measured: sum(s not in measured for s in pair[0])
            - sum(s in live for s in pair[0])
        )
        for sites, gate in pairs:
            outcomes = [s for s in sites if s in measured]
            op, live = operation(live, sites, outcomes, gate)
            ops.append(op)
            if outcomes:
                final_measurement = len(ops) - 1
    # Operations after the last readout only act on S.
    return ops[: final_measurement + 1]


def features(vec, weights):
    x, y, z = vec.T

    def powers(v):
        sq = v * v
        return (np.ones_like(v), v, sq, sq * v, sq * sq)

    xp, yp, zp = (powers(v) for v in (x, y, z))
    return np.array(
        [np.sum(weights * xp[a] * yp[b] * zp[c]) for a, b, c in bloch_operators(4)[0]]
    )


def branches(state, rest, nout):
    """Return reference Bloch vectors and joint probabilities for local outcomes."""
    batch = state.shape[0]
    blocks = np.transpose(
        np.reshape(state, (batch, 2, rest, nout, -1)), (0, 3, 1, 2, 4)
    )
    blocks = np.reshape(blocks, (batch, nout, 2, -1))
    rho = blocks @ np.transpose(np.conj(blocks), (0, 1, 3, 2))
    p = np.real(rho[:, :, 0, 0] + rho[:, :, 1, 1])
    vectors = np.stack(
        (
            2 * np.real(rho[:, :, 0, 1]),
            -2 * np.imag(rho[:, :, 0, 1]),
            np.real(rho[:, :, 0, 0] - rho[:, :, 1, 1]),
        ),
        axis=-1,
    )
    return blocks, p, vectors / np.where(p > 0, p, 1.0)[:, :, None]


def advance(state, classical, op):
    rank, order, rest, fixed, measured, tables = op
    batch = len(state)
    state = np.reshape(
        np.transpose(np.reshape(state, (batch, 2) + (2,) * rank), order),
        (batch, 2 * rest, tables.shape[1]),
    )
    if fixed:
        index = classical[:, fixed[0]]
        if len(fixed) == 2:
            index = 2 * index + classical[:, fixed[1]]
        state = state @ tables[index]
    else:
        state = state @ tables[0]
    if not measured:
        return np.reshape(state, (batch, 2, -1)), None, None
    return branches(state, rest, 1 << len(measured))


def store_bits(classical, measured, choice):
    for j, site in enumerate(measured):
        classical[:, site] = (choice >> (len(measured) - 1 - j)) & 1


def exact_moments(initial, ops, n):
    """Enumerate all nonzero Born branches when the number of measurements is small."""
    state = initial[None]
    classical = np.zeros((1, n), dtype=np.int32)
    weights = np.ones(1)
    terminal = np.zeros((1, 3))
    for op in ops:
        state, mass, vec = advance(state, classical, op)
        if mass is None:
            continue
        parents, choices = np.nonzero(mass > 0)
        prob = mass / mass.sum(axis=1, keepdims=True)
        weights = weights[parents] * prob[parents, choices]
        state = state[parents, choices] / np.sqrt(mass[parents, choices])[:, None, None]
        classical = classical[parents]
        store_bits(classical, op[4], choices)
        terminal = vec[parents, choices]
    return features(terminal, weights)


def batch_moments(initial, ops, n, batch, rng, stratified=True):
    """Return terminal and predictable-drift estimates from the same Born histories."""
    state = np.broadcast_to(initial, (batch, *initial.shape))
    classical = np.zeros((batch, n), dtype=np.int32)
    ids = np.arange(batch)
    vectors = []
    weights = []
    terminal = np.zeros((batch, 3))
    u = (np.arange(batch) + rng.random(batch)) / batch
    strata_bits = (batch.bit_length() - 1) + 3 if stratified else 0
    for op in ops:
        blocks, mass, vec = advance(state, classical, op)
        measured = op[4]
        if mass is None:
            state = blocks
            continue
        prob = mass / mass.sum(axis=1, keepdims=True)
        if strata_bits <= 0:
            u = rng.random(batch)
        cumulative = np.cumsum(prob, axis=1)
        choice = np.sum(u[:, None] >= cumulative[:, :-1], axis=1)
        if strata_bits > 0:
            lower = np.where(
                choice == 0, 0.0, cumulative[ids, np.maximum(choice - 1, 0)]
            )
            u = np.minimum((u - lower) / prob[ids, choice], np.nextafter(1.0, 0.0))
            strata_bits -= len(measured)
        state = blocks[ids, choice] / np.sqrt(mass[ids, choice])[:, None, None]
        store_bits(classical, measured, choice)
        terminal = vec[ids, choice]
        # f(r_T) + sum_t (E[f(r_t)|past] - f(r_t)) has the same expectation.
        signed = prob.copy()
        signed[ids, choice] -= 1
        vectors.append(vec.reshape(-1, 3))
        weights.append(signed.ravel())
    direct = features(terminal, np.full(batch, 1 / batch))
    drift = direct.copy()
    if weights:
        drift += features(np.concatenate(vectors), np.concatenate(weights) / batch)
    return direct, drift
