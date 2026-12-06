"""Entanglement and energy-resolved diagnostics for Figures 1–3."""

from math import comb

import jax
import numpy as np
from scipy.linalg import eigh
import tensorcircuit as tc

from models import heisenberg, rainbow, real_sparse, translation_terms, xyz_terms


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


def entropies(vectors, basis, sites, cuts):
    """Process columns in batches and embed symmetry sectors before tracing."""

    def entropy(state, cut):
        rho = tc.quantum.reduced_density_matrix(state, subsystem_to_keep=cut)
        return tc.quantum.renyi_entropy(rho, 2)

    kernels = [jax.jit(jax.vmap(lambda s, c=c: entropy(s, c))) for c in cuts]
    values = np.empty((len(cuts), vectors.shape[1]))
    batch = 32
    for offset in range(0, vectors.shape[1], batch):
        cols = vectors[:, offset : offset + batch].T
        block = np.zeros((batch, 1 << sites), dtype=vectors.dtype)
        block[: len(cols), basis] = cols
        for k, kernel in enumerate(kernels):
            values[k, offset : offset + len(cols)] = np.asarray(kernel(block))[
                : len(cols)
            ]
    return values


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
    coupling = real_sparse(heisenberg(2 * pairs, 5)).tocoo()
    h[coupling.row, coupling.col] += coupling.data
    energy, vectors = eigh(h, driver="evd", overwrite_a=True, check_finite=False)
    cuts = [tuple(range(pairs)), tuple(range(pairs // 2, pairs // 2 + pairs))]
    values = entropies(vectors, np.arange(size**2), 2 * pairs, cuts)
    overlap = np.abs(np.asarray(rainbow(pairs)).conj() @ vectors)
    return energy, values, overlap


def translation_spectrum(pairs):
    sites = 2 * pairs
    h = real_sparse(translation_terms(sites))
    counts = np.array([i.bit_count() for i in range(1 << sites)])
    cuts = [tuple(range(pairs)), tuple(range(pairs // 2, pairs // 2 + pairs))]
    energies, tables = [], []
    for parity in (0, 1):
        basis = np.flatnonzero(counts % 2 == parity)
        energy, vectors = eigh(h[basis][:, basis].toarray(), driver="evd")
        energies.append(energy)
        tables.append(entropies(vectors, basis, sites, cuts))
    return np.concatenate(energies), np.concatenate(tables, axis=1)


def tower_spectra(pairs):
    sites = 2 * pairs
    counts = np.array([i.bit_count() for i in range(1 << sites)])
    bell = np.asarray(rainbow(pairs)).real
    symmetric = real_sparse(xyz_terms(sites, 1.0, 1.0))
    broken = real_sparse(xyz_terms(sites, 1.0, 1.25))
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
    matrix = real_sparse(xyz_terms(sites, 1.5, 1.5))[basis][:, basis].toarray()
    energy, vectors = eigh(matrix, driver="evd")
    projected = bell[basis]
    resolve_projection(energy, vectors, projected / np.linalg.norm(projected))
    entropy = entropies(vectors, basis, sites, [tuple(range(pairs))])[0]
    return *spectra, energy, entropy
