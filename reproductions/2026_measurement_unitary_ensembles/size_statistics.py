"""Independent-batch bounds for the circuit-averaged trace distance."""

import numpy as np

import haar_scan as haar

from tencirlab.measurement_instruments import bloch_operators

HAAR, IDENT = haar.references(4)
SYM = 5 * HAAR
DICKE = haar.dicke_basis(4)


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


def resolved(direct, drift, rate, exact):
    """Upper by convexity, lower by a cross-fitted projector and a fixed witness."""
    moments = combined(direct, drift)

    def parts(x):
        matrix = IDENT + np.tensordot(x, bloch_operators(4)[1], axes=1)
        if rate < 0.168:
            delta = matrix - IDENT
            return 0.0, linear_distance(SYM, delta), delta
        sym = DICKE.T @ matrix @ DICKE
        radial = 1 - float(np.trace(sym).real)
        # The complement of the symmetric sector is positive in the true moment.
        return radial, radial, sym - np.eye(5) / 5

    offset, witness, delta = parts(moments.mean(axis=0))
    upper = offset + np.maximum(np.linalg.eigvalsh(delta), 0).sum()
    if exact:
        return np.array([upper, upper, witness])
    halves = [parts(x.mean(axis=0))[2] for x in (moments[::2], moments[1::2])]
    lower = (
        offset
        + sum(
            linear_distance(positive_projector(a), b) for a, b in (halves, halves[::-1])
        )
        / 2
    )
    return np.array([upper, lower, witness])
