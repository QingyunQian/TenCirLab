"""Compare sector-batched Rényi entropies with dense Schmidt singular values."""

import numpy as np
import tensorcircuit as tc

from tencirlab.entanglement import sector_renyi_entropies


def test_sector_columns_and_cuts():
    rng = np.random.default_rng(27)
    basis = np.array([9, 3, 10, 12, 5, 6])
    vectors = rng.normal(size=(6, 5)) + 1j * rng.normal(size=(6, 5))
    vectors /= np.linalg.norm(vectors, axis=0)
    cuts = [(0, 2), (3,)]
    full = np.zeros((16, 5), dtype=complex)
    full[basis] = vectors
    expected = []
    for cut in cuts:
        axes = (*cut, *(i for i in range(4) if i not in cut))
        row = []
        for state in full.T:
            matrix = state.reshape((2,) * 4).transpose(axes).reshape(2 ** len(cut), -1)
            p = np.linalg.svd(matrix, compute_uv=False) ** 2
            row.append(-0.5 * np.log(np.sum(p**3)))
        expected.append(row)
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        values = sector_renyi_entropies(vectors, basis, 4, cuts, order=3, batch_size=2)
    np.testing.assert_allclose(values, expected, atol=2e-12, rtol=0)
