"""Check circuit invariants, direct measurements and all published series."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from tencirlab._reproduction_io import add_output_argument, output_directory


def dense_six_site(steps):
    """Exact contraction over three pair labels, without an MPS or truncation."""
    # Two families of size four. Cross-family intersections have dimension
    # two, and distinct members of one family intersect in dimension one.
    families = np.repeat([0, 1], 4)
    gram = np.where(families[:, None] == families, 1 / 9, 1 / 3)
    np.fill_diagonal(gram, 1)
    dressed = gram.copy()
    defects = [3, 7]
    dressed[np.ix_(defects, defects)] = np.eye(2) * (2 / 3)
    inverse = np.linalg.inv(gram**2)

    def tensor(overlap):
        return np.einsum("ij,ja,jb->iab", inverse, overlap, overlap)

    plain, doped = tensor(gram), tensor(dressed)
    initial = inverse.sum(axis=1)
    center = np.einsum("abb,b->a", doped, initial)
    state = np.einsum("i,j,k->ijk", initial, center, initial)
    readout = gram[3] ** 2
    result = []
    for _ in range(steps):
        purity = np.einsum("abc,a,b,c", state, readout, readout, readout)
        result.append(-np.log(purity))
        edges = np.einsum("abc,uab,vbc->auvc", state, plain, plain, optimize=True)
        state = np.einsum(
            "auvc,iau,juv,kvc->ijk", edges, plain, doped, plain, optimize=True
        )
    return result


def four_replica_moments(n, counts):
    """Contract Eqs. (17–18) on the permutation classes of I and Eq. (22)."""
    operators = np.zeros((3, 81, 81), dtype=complex)
    operators[0] = np.eye(81)
    for a, b in itertools.product(range(3), repeat=2):
        clock = np.diag(np.exp(2j * np.pi * b * np.arange(3) / 3))
        p = np.roll(clock, a, axis=0)
        operators[1] += np.kron(np.kron(p, p), np.kron(p, np.eye(3))) / 3
        pair = np.kron(p, p.conj().T)
        operators[2] += np.kron(pair, pair) / 3

    # Each Pauli sum has only zero and unit entries. Permute input and
    # output copies independently, using the same permutations at every site.
    operators = np.rint(operators.real)
    digits = np.indices((3,) * 4).reshape(4, -1)
    perm = np.array(
        [
            np.ravel_multi_index(digits[list(p)], (3,) * 4)
            for p in itertools.permutations(range(4))
        ]
    )
    phase = np.exp(2j * np.pi * digits.sum(axis=0) / 9)
    gram, dressed = np.empty((2, 3, 3))
    for j, operator in enumerate(operators):
        rows, cols = np.nonzero(operator)
        common = operators[:, perm[:, None, rows], perm[None, :, cols]]
        bare = common.sum(axis=-1)
        rotated = common @ (phase[rows] * phase[cols].conj())
        gram[:, j] = (bare**n).mean(axis=(1, 2))
        dressed[:, j] = (bare ** (n - 1) * rotated.real).mean(axis=(1, 2))
    transfer = np.linalg.solve(gram.T, dressed.T).T
    moments = [np.linalg.matrix_power(transfer, t) @ np.ones(3) for t in counts]
    return np.array(moments).T[1:]


def check_trajectories(data):
    for n in data["physical"]:
        theory = data[f"global{n}"]
        expected = four_replica_moments(n, data["counts"])
        np.testing.assert_allclose(theory[:2], expected, rtol=0, atol=1e-12)
        ratio = (1 + expected[0] - 2 * expected[1]) * (3**n + 2) / (3**n - 1)
        for curve, haar in zip(theory[2:], data[f"haar{n}"]):
            np.testing.assert_allclose(curve / haar, ratio, rtol=0, atol=1e-12)

        avg, err = data[f"mean{n}"], data[f"error{n}"]
        assert np.all(np.isfinite(err)) and np.all(err >= 0)
        np.testing.assert_allclose(
            avg[2] / data[f"haar{n}"][0], avg[3] / data[f"haar{n}"][1]
        )
        target = (
            np.full(1, 0.55) if n == 2 else np.exp(-data[f"brick{n}"][: avg.shape[1]])
        )
        zscore = abs(avg[0, : target.size] - target) / err[0, : target.size]
        print(f"N={n} third moment max residual {zscore.max():.3f} bootstrap SE")
        assert zscore.max() < 5
        if n == 2:
            # The last gate twirls the whole pair. The two direct estimators
            # can be compared to Eqs. (39,46) circuit by circuit before averaging.
            for row, label in [(6, "IPR"), (7, "entanglement")]:
                zscore = abs(avg[row]) / err[row]
                print(f"Direct {label} max residual {zscore.max():.3f} bootstrap SE")
                assert zscore.max() < 5


def check_global(data, reference):
    for d in (3, 5, 11):
        np.testing.assert_allclose(data[f"mu{d}"], 2 / d, atol=1e-13)
        critical = np.log(d) / np.log(d / 2)
        np.testing.assert_allclose(data[f"qc{d}"], critical, atol=1e-12)
        fit = data[f"fit{d}"]
        print(f"d={d} predicted q_c {critical:.6f}, collapse {fit:.6f}")
        np.testing.assert_allclose(fit, critical, atol=0.005)
        for n, curve in zip(data["sizes"], data[f"density{d}"]):
            q, published = reference[f"density{d}_{n}"]
            index = np.rint(q * 1000).astype(int)
            np.testing.assert_allclose(data["grid"][index], q, atol=2e-7)
            np.testing.assert_allclose(curve[index], published, rtol=0, atol=2e-7)
        if d == 11:
            continue
        for n in (8, 12, 16, 20, 24):
            key = f"otoc{d}_{n}"
            x, ratio = data[key]
            q, published = reference[key]
            index = np.rint((q - 2 / n) * 100).astype(int)
            np.testing.assert_allclose(x[index], q, atol=2e-7)
            np.testing.assert_allclose(
                np.log10(ratio[index]), published, rtol=0, atol=1e-6
            )


def check_replica(data, reference):
    exact = dense_six_site(len(data["brick6"]))
    np.testing.assert_allclose(data["brick6"], exact, rtol=0, atol=2e-10)
    for n in data["chains"]:
        np.testing.assert_allclose(data[f"brick{n}"][0], -np.log(0.55), atol=1e-10)
        key = f"brick{n}"
        compare_local(data[f"layers{n}"], data[key], reference[key], key, n)
    if data["chains"][-1] == 18:
        compare_local(
            data["stairs"], data["stair"], reference["stair18"], "stair18", 18
        )


def compare_local(layers, entropy, published, key, n):
    np.testing.assert_array_equal(layers, published[0])
    delta = entropy - published[1]
    rms = np.sqrt(np.mean(delta**2))
    maximum = np.max(abs(delta))
    print(f"{key} ({len(delta)} points) RMS {rms:.3g}, max {maximum:.3g}")
    assert rms < {6: 5e-6, 10: 1e-4, 18: 0.006}[n]
    assert maximum < {6: 6e-6, 10: 2e-4, 18: 0.032}[n]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out)
    folder = Path(__file__).resolve().parent
    with (
        np.load(out / "observables.npz") as data,
        np.load(folder / "reference/published.npz") as ref,
    ):
        if out == folder / "outputs":
            np.testing.assert_array_equal(data["chains"], [6, 10, 18])
            np.testing.assert_array_equal(data["physical"], [2, 6])
        check_global(data, ref)
        check_replica(data, ref)
        check_trajectories(data)


if __name__ == "__main__":
    main()
