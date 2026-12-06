"""Spin-chain Hamiltonians, rainbow states and eigenstate spectra in Eqs. (1)–(5)."""

from math import comb

import numpy as np
from scipy.linalg import eigh
import tensorcircuit as tc
from tencirpauli import PauliOperator

from tencirlab.entanglement import sector_renyi_entropies


def word(sites, letters, positions):
    codes = ["I"] * sites
    for letter, position in zip(letters, positions):
        codes[position] = letter
    return "".join(codes)


def rainbow(pairs, phase=False, opposite=False):
    # TensorCircuit installs its named gate methods dynamically.
    # pylint: disable=no-member
    circuit = tc.Circuit(2 * pairs)
    for left in range(pairs):
        right = 2 * pairs - 1 - left
        circuit.h(left)
        circuit.cnot(left, right)
        if phase:
            circuit.z(left)
        if opposite:
            circuit.x(right)
    return circuit.state()


def translation_hamiltonian(sites):
    terms = []
    for i in range(sites - 1):
        for a, strength in (("X", 0.20), ("Y", 0.15)):
            terms.append((word(sites, a * 2, (i, i + 1)), strength / 4))
    for i in range(sites - 2):
        terms.append((word(sites, "ZZZ", (i, i + 1, i + 2)), 0.25 / 8))
    return PauliOperator.from_strings(terms)


def heisenberg(sites, strength):
    middle = sites // 2
    return [(word(sites, a * 2, (middle - 1, middle)), strength / 4) for a in "XYZ"]


def xyz_hamiltonian(sites, jx, jy):
    pairs = sites // 2
    terms = heisenberg(sites, 1.5)
    for i in range(pairs):
        for sites_on_left, letters, coefficient in (
            ((i, i + 1), "XX", jx / 4),
            ((i, i + 1), "YY", jy / 4),
            ((i, i + 1), "ZZ", 2.0 / 4),
            ((i, i + 2), "ZZ", 0.5 / 4),
        ):
            if sites_on_left[-1] < pairs:
                reflected = tuple(sites - 1 - j for j in sites_on_left)
                terms.append((word(sites, letters, sites_on_left), coefficient))
                terms.append((word(sites, letters, reflected), -coefficient))
    terms.extend((word(sites, "Z", (i,)), 0.5 / 2) for i in range(sites))
    return PauliOperator.from_strings(terms)


def rydberg_hamiltonian(sites, long_range, spacing):
    """Expand the drive, detunings and n_i n_j interaction of Eq. (5) in Paulis."""
    middle = sites // 2
    positions = np.arange(sites, dtype=float)
    positions[middle:] += spacing - 1
    identity = "I" * sites
    terms = [(word(sites, "X", (i,)), 0.5) for i in range(sites)]
    for i in (middle - 1, middle):
        detuning = -3 / spacing**6
        terms.extend([(identity, detuning), (word(sites, "Z", (i,)), detuning)])
    for i in range(sites - 1):
        for j in range(i + 1, sites if long_range else i + 2):
            weight = 3 / (positions[j] - positions[i]) ** 6
            terms.extend(
                [
                    (identity, weight),
                    (word(sites, "Z", (i,)), weight),
                    (word(sites, "Z", (j,)), weight),
                    (word(sites, "ZZ", (i, j)), weight),
                ]
            )
    return PauliOperator.from_strings(terms)


def spin_sum(sites, letters, bonds, coefficient):
    return PauliOperator.from_strings(
        [(word(sites, letters, bond), coefficient) for bond in bonds]
    )


def real_sparse(operator):
    return operator.csr().to_scipy().real.tocsr()


def cut_average(pairs):
    """Count cuts by the number of split Bell pairs (Supplement, Sec. S1.1)."""
    mean = []
    for length in range(2 * pairs + 1):
        numerator = 0
        for split in range(length % 2, min(length, 2 * pairs - length) + 1, 2):
            both = (length - split) // 2
            numerator += (
                split * comb(pairs, split) * 2**split * comb(pairs - split, both)
            )
        mean.append(numerator * np.log(2) / comb(2 * pairs, length))
    return np.asarray(mean)


def resolve_projection(energy, vectors, state):
    """Choose a specified eigenstate within an exactly degenerate eigenspace."""
    weight = np.abs(vectors.conj().T @ state) ** 2
    same = np.abs(energy - energy[np.argmax(weight)]) < 1e-10
    np.testing.assert_allclose(weight[same].sum(), 1.0, atol=2e-9)
    block = vectors[:, same]
    coeff = block.conj().T @ state
    rotation = np.linalg.qr(np.column_stack((coeff, np.eye(len(coeff)))))[0]
    vectors[:, same] = block @ rotation


def random_spectrum(pairs, seed):
    size = 1 << pairs
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    half = (a + a.conj().T) / 2
    rev = np.array([int(f"{i:0{pairs}b}"[::-1], 2) for i in range(size)])
    h = np.kron(half, np.eye(size)) - np.kron(
        np.eye(size), half.conj()[np.ix_(rev, rev)]
    )
    coupling = real_sparse(PauliOperator.from_strings(heisenberg(2 * pairs, 5))).tocoo()
    h[coupling.row, coupling.col] += coupling.data
    energy, vectors = eigh(h, driver="evd", overwrite_a=True, check_finite=False)
    cuts = [tuple(range(pairs)), tuple(range(pairs // 2, pairs // 2 + pairs))]
    values = sector_renyi_entropies(vectors, np.arange(size**2), 2 * pairs, cuts)
    overlap = np.abs(np.asarray(rainbow(pairs)).conj() @ vectors)
    return energy, np.asarray(values), overlap


def translation_spectrum(pairs):
    sites = 2 * pairs
    h = real_sparse(translation_hamiltonian(sites))
    counts = np.array([i.bit_count() for i in range(1 << sites)])
    cuts = [tuple(range(pairs)), tuple(range(pairs // 2, pairs // 2 + pairs))]
    energies, tables = [], []
    for parity in (0, 1):
        basis = np.flatnonzero(counts % 2 == parity)
        energy, vectors = eigh(h[basis][:, basis].toarray(), driver="evd")
        energies.append(energy)
        tables.append(sector_renyi_entropies(vectors, basis, sites, cuts))
    return np.concatenate(energies), np.concatenate(tables, axis=1)


def tower_spectra(pairs):
    sites = 2 * pairs
    counts = np.array([i.bit_count() for i in range(1 << sites)])
    bell = np.asarray(rainbow(pairs)).real
    symmetric = real_sparse(xyz_hamiltonian(sites, 1.0, 1.0))
    broken = real_sparse(xyz_hamiltonian(sites, 1.0, 1.25))
    spectra = []
    for matrix, labels in ((symmetric, counts), (broken, counts % 2)):
        energies, overlaps = [], []
        for sector in np.unique(labels):
            basis = np.flatnonzero(labels == sector)
            sub = matrix[basis][:, basis].toarray()
            projected = bell[basis]
            norm = np.linalg.norm(projected)
            if norm:
                energy, vecs = eigh(sub, driver="evd")
                if matrix is symmetric:
                    resolve_projection(energy, vecs, projected / norm)
                weight = np.abs(projected @ vecs)
            else:
                energy = eigh(sub, eigvals_only=True)
                weight = np.zeros(len(energy))
            energies.append(energy)
            overlaps.append(weight)
        spectra.extend((np.concatenate(energies), np.concatenate(overlaps)))
    basis = np.flatnonzero(counts == pairs)
    matrix = real_sparse(xyz_hamiltonian(sites, 1.5, 1.5))[basis][:, basis].toarray()
    energy, vectors = eigh(matrix, driver="evd")
    projected = bell[basis]
    resolve_projection(energy, vectors, projected / np.linalg.norm(projected))
    entropy = sector_renyi_entropies(vectors, basis, sites, [tuple(range(pairs))])[0]
    return *spectra, energy, np.asarray(entropy)
