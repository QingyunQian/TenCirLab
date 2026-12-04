"""Independent-batch bounds for the circuit-averaged trace distance."""

from collections import defaultdict
from math import comb

import numpy as np

from tencirlab.measurement_instruments import bloch_operators


def dicke_basis(k):
    basis = np.zeros((2**k, k + 1))
    for i in range(2**k):
        weight = i.bit_count()
        basis[i, weight] = 1 / np.sqrt(comb(k, weight))
    return basis


def references(k):
    basis = dicke_basis(k)
    return basis @ basis.T / (k + 1), np.eye(2**k) / 2**k


def distance(a, b):
    return np.abs(np.linalg.eigvalsh(a - b)).sum() / 2


HAAR, IDENT = references(4)
SYM = 5 * HAAR
DICKE = dicke_basis(4)


def isotropic(v):
    keys = bloch_operators(4)[0]
    axis2 = [keys.index(tuple(2 if i == j else 0 for i in range(3))) for j in range(3)]
    axis4 = [keys.index(tuple(4 if i == j else 0 for i in range(3))) for j in range(3)]
    pairs4 = [keys.index(tuple(0 if i == j else 2 for i in range(3))) for j in range(3)]
    s2 = v[..., axis2].sum(axis=-1)
    s4 = v[..., axis4].sum(axis=-1) + 2 * v[..., pairs4].sum(axis=-1)
    result = np.zeros_like(v)
    result[..., axis2] = s2[..., None] / 3
    result[..., axis4] = s4[..., None] / 5
    result[..., pairs4] = s4[..., None] / 15
    return result


def combined(direct, drift):
    """Use terminal radial moments and conditional increments for anisotropy."""
    return drift + isotropic(direct - drift)


def linear_distance(projector, delta):
    return float(np.vdot(projector, delta).real)


def positive_projector(delta):
    w, v = np.linalg.eigh(delta)
    positive = v[:, w > 0]
    return positive @ positive.conj().T


def phase_target(rate):
    """Reference approached at the specified measurement rate in Figure 2(b)."""
    return "te_i" if rate < 0.168 else "te_h"


def resolved(direct, drift, exact=False, weights=None):
    """Estimate both trace distances from the same fixed-circuit moment batches.

    The first column is the plug-in upper estimate. The other two are lower
    witnesses. With only one sampled batch the fixed witness is available.
    """
    moments = combined(np.asarray(direct), np.asarray(drift))

    def matrix(values, counts):
        mean = np.average(values, axis=0, weights=counts)
        return IDENT + np.tensordot(mean, bloch_operators(4)[1], axes=1)

    matrices = [matrix(moments, weights)]
    if not exact and len(moments) > 1:
        for start in (0, 1):
            half_weights = None if weights is None else weights[start::2]
            matrices.append(matrix(moments[start::2], half_weights))

    def bounds(target):
        if target == "te_i":
            deltas = [m - IDENT for m in matrices]
            offset = 0.0
            radial = linear_distance(SYM, deltas[0])
        else:
            symmetric = [DICKE.T @ m @ DICKE for m in matrices]
            offset = radial = 1 - float(np.trace(symmetric[0]).real)
            deltas = [m - np.eye(5) / 5 for m in symmetric]
        upper = offset + np.maximum(np.linalg.eigvalsh(deltas[0]), 0).sum()
        if exact:
            dual = upper
        elif len(deltas) == 1:
            dual = radial
        else:
            first, second = deltas[1:]
            dual = (
                offset
                + (
                    linear_distance(positive_projector(first), second)
                    + linear_distance(positive_projector(second), first)
                )
                / 2
            )
        return (upper, dual, radial)

    return {target: bounds(target) for target in ("te_h", "te_i")}


def sample(rows, rng, repeats, fields=("upper", "dual", "radial")):
    """Stratify by estimator; resample entire circuits including both history halves."""
    strata = defaultdict(list)
    for z in rows:
        strata[z["study"]].append([z[f] for f in fields])
    boot = np.zeros((repeats, 3))
    for values in strata.values():
        x = np.array(values)
        pick = rng.integers(0, len(x), (repeats, len(x)))
        boot += x[pick].sum(axis=1)
    full = np.concatenate([np.array(v) for v in strata.values()])
    return full.mean(axis=0), boot / len(rows)


def point_summary(rows, rng, repeats, fields=("upper", "dual", "radial")):
    """Circuit bootstrap, with three one-sided limits for the bounded observable."""
    mean, boot = sample(rows, rng, repeats, fields)
    tail = 0.05 / 3
    return {
        "upper": mean[0],
        "upper_se": boot[:, 0].std(ddof=1),
        "dual": mean[1],
        "radial": mean[2],
        "lower95": max(
            0.0, np.quantile(boot[:, 1], tail), np.quantile(boot[:, 2], tail)
        ),
        "upper95": max(0.0, np.quantile(boot[:, 0], 1 - tail)),
    }, boot
