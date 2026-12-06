"""String spectral weights in the periodic Ising chain and its reduced graph."""

import numpy as np
import tensorcircuit as tc
from scipy.linalg import eigh

from tencirlab.spectral import CyclicBasis

HX = 0.1
VELOCITY = HX**2 / 3


def ising_matrix(sites, field):
    """Equation (1) in units J=1, including the periodic bond."""
    words, weights = [], []
    for site in range(sites):
        for pauli, strength, bond in [
            (1, -HX, False),
            (3, -field, False),
            (3, -1, True),
        ]:
            word = [0] * sites
            word[site] = pauli
            if bond:
                word[(site + 1) % sites] = pauli
            words.append(word)
            weights.append(strength)
    return tc.quantum.PauliStringSum2COO(words, weights, numpy=True).real.tocsr()


def ising_spectrum(sites, field):
    """Return energies and local four-spin-string weights, with k and -k paired."""
    hamiltonian = ising_matrix(sites, field)
    labels = np.arange(1 << sites)
    translation = (2 * labels) % labels.size + (labels >> (sites - 1))
    basis = CyclicBasis(translation, sites)
    energies, weights = [], []
    string = 0b1111
    for momentum in range(sites // 2 + 1):
        projector = basis.projector(momentum)
        column = projector.getrow(string)
        block = (projector.conj().T @ (hamiltonian @ projector)).toarray(order="F")
        values, vectors = eigh(
            block, overwrite_a=True, check_finite=False, driver="evd"
        )
        copies = 1 if 2 * momentum % sites == 0 else 2
        energies.append(values)
        weights.append(copies * abs(column.data[0] * vectors[column.indices[0]]) ** 2)
        del block, vectors
    return np.concatenate(energies), np.concatenate(weights)


def hopping(field):
    """Meson hopping Delta_0 - Delta_+ at the chosen longitudinal field."""
    return HX**2 * (1 / (2 * field) - 1 / (2 * field + 4))


def graph_block(sites, momentum, field):
    """Fourier-space string and relative-coordinate mesons, Eq. (S9)."""
    momentum_angle = 2 * np.pi * momentum / sites
    dimension = sites // 2
    diagonal = np.full(dimension, 8 + 4 * field - 2 * VELOCITY)
    diagonal[0] = 4 + 8 * field
    velocity = hopping(field)
    diagonal[1] += 4.5 * velocity
    bonds = np.full(dimension - 1, -2 * velocity * np.cos(momentum_angle / 2))
    bonds[0] = 0
    matrix = np.diag(diagonal) + np.diag(bonds, 1) + np.diag(bonds, -1)
    matrix[0, 2] = matrix[2, 0] = HX**2 * (1 / (2 * field - 4) - 1 / (2 * field))
    return eigh(matrix)


def graph_spectrum(sites, field):
    """Keep each momentum once in the return amplitude and close the BZ in the plot."""
    momenta = np.arange(-sites // 2, sites // 2 + 1)
    values, string, ipr = [], [], []
    for momentum in momenta:
        energy, states = graph_block(sites, momentum, field)
        values.append(energy)
        string.append(states[0] ** 2)
        ipr.append(np.sum(states**4, axis=0))
    return np.array(values), np.array(string), np.array(ipr)
