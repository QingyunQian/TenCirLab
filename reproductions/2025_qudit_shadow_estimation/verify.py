"""Independent verification of PRL 134, 160801 (2025) outputs."""

import argparse
import json
from pathlib import Path
import sys

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tencirlab import qudit_shadows as qs  # pylint: disable=C0413
from tencirlab.reproduction_io import (  # pylint: disable=C0413
    add_output_argument,
    output_directory,
)

jax.config.update("jax_enable_x64", True)


def theorem4_gamma(d: int, k: int) -> float:
    """Upper bound factor gamma_tilde_{d, k} from Theorem 4, Eq. (13)."""
    if d % 3 != 1:
        return 3.0 + (2.0 ** (k + 1)) * (d - 2.0) / (float(d) ** k)
    return 3.0 + (9.0 / 8.0) * (4.0**k) / (float(d) ** (k - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_output_argument(parser)
    args = parser.parse_args()
    data_dir = output_directory(parser, __file__, args.out)
    with np.load(data_dir / "observables.npz", allow_pickle=False) as archive:
        data = dict(archive)
    summary = json.loads((data_dir / "summary.json").read_text())
    is_default = str(data["scale"]) == "default"

    # 1. Figure 1: Theorem 3 Eq. (11) for k=0 and Theorem 4 upper bound for k=1
    primes1 = [int(d) for d in data["fig1_primes"]]
    ns1 = [int(n) for n in data["fig1_ns"]]
    for i, d in enumerate(primes1):
        for j, n in enumerate(ns1):
            d_inv = 0.0 if n * np.log(d) > 700.0 else float(d) ** (-n)
            norm2_sq = 1.0 - d_inv
            if d == 2:
                expected = ((1.0 + d_inv) / (1.0 + 2.0 * d_inv)) * (
                    norm2_sq + 2.0 * norm2_sq * norm2_sq
                )
            else:
                expected = (
                    norm2_sq
                    * ((1.0 + d_inv) / (1.0 + d * d_inv))
                    * (2.0 * d - 1.0 - d * d_inv)
                )
            np.testing.assert_allclose(data["fig1_sn_k0"][i, j], expected, rtol=1e-12)
            if d >= 3:
                assert (
                    data["fig1_sn_k1"][i, j] <= theorem4_gamma(d, 1) * norm2_sq + 1e-12
                )
                assert data["fig1_sn_k1"][i, j] < data["fig1_sn_k0"][i, j]
            if n < 2:
                assert np.isnan(data["fig1_sn_k2"][i, j])
            elif d >= 3:
                assert (
                    data["fig1_sn_k2"][i, j] <= theorem4_gamma(d, 2) * norm2_sq + 1e-12
                )
    # Paper Fig. 1(lower) ordering: d = 7 is the largest odd prime curve at n = 50
    if 7 in primes1 and 19 in primes1:
        assert (
            data["fig1_sn_k1"][primes1.index(7), -1]
            > data["fig1_sn_k1"][primes1.index(19), -1]
        )

    # 2. Figure 3: Exact AKLT energy == 0, exact correlations, and shadow z-scores
    assert abs(float(data["fig3_exact_energy_small"])) < 1e-13
    np.testing.assert_allclose(
        data["fig3_corr_mps"], data["fig3_corr_true"], atol=1e-13
    )
    z_scores = (
        np.abs(data["fig3_corr_est"] - data["fig3_corr_true"]) / data["fig3_corr_se"]
    )
    assert float(np.max(z_scores)) < 4.5
    assert float(data["fig3_mse_large"][-1]) < float(data["fig3_mse_large"][0])
    assert float(data["fig3_mse_small"][-1]) < float(data["fig3_mse_small"][0])
    assert float(data["fig3_mse_small"][-1]) < float(data["fig3_mse_large"][-1])
    if is_default:
        # Exact Eq. (14) single-shot AKLT energy variance (incl. adjacent bond cov):
        # Var(H) = 31.69 (n=10), 175.29 (n=50)
        ns3 = np.asarray(data["fig3_energy_ns"], dtype=np.float64)
        np.testing.assert_allclose(data["fig3_mse_small"], 31.69 / ns3, rtol=0.45)
        np.testing.assert_allclose(data["fig3_mse_large"], 175.29 / ns3, rtol=0.45)

    # 3. Figure 4: Unbiased fidelity and inverse-MSE slopes vs exact 1 / Var (t1=0, 1)
    primes4 = [int(d) for d in data["fig4_primes"]]
    n4 = int(data["fig4_n"])
    n_grid4 = np.asarray(data["fig4_sample_grid"], dtype=np.float64)
    inv_mse = np.asarray(data["fig4_inv_mse"], dtype=np.float64)
    mean_f4 = np.asarray(data["fig4_mean_f"], dtype=np.float64)
    tol_f = 0.03 if is_default else 0.15
    assert float(np.max(np.abs(mean_f4 - 1.0))) < tol_f
    for t1 in (0, 1):
        for k in (0, 1, 2):
            for pidx, d in enumerate(primes4):
                true_var = qs.global_fidelity_variance(
                    d, n4, n_magic=k, n_state_magic=t1
                )
                emp_slope = float(
                    np.dot(n_grid4, inv_mse[t1, k, pidx]) / np.dot(n_grid4, n_grid4)
                )
                rtol_s = 0.45 if is_default else 1.5
                np.testing.assert_allclose(emp_slope, 1.0 / true_var, rtol=rtol_s)

    # 4. Figure 5: Exact Theorem 2 (Eqs. 8, 9) and Theorem 4 (Eq. 12) bounds
    primes5 = [int(d) for d in data["fig5_primes"]]
    for pidx, d in enumerate(primes5):
        dim = d * d
        dense_op2 = data["fig5_dense_op2"][pidx]
        diag_op2 = data["fig5_diag_op2"][pidx]
        # Lower bound ||O||_sh^2 >= (D + 1) / D * ||O||_2^2 for 2-design traceless O
        lb = (dim + 1.0) / dim - 1e-11
        assert np.all(data["fig5_dense"][pidx] >= lb)
        assert np.all(data["fig5_diag"][pidx] >= lb)
        assert np.all(
            data["fig5_dense"][pidx, 0] <= (2 * d - 3) + 2 * dense_op2 + 1e-11
        )
        assert np.all(data["fig5_diag"][pidx, 0] <= (d - 1) + d * diag_op2 + 1e-11)
        for k in (1, 2):
            g_bound = theorem4_gamma(d, k) + 1e-11
            assert np.all(data["fig5_dense"][pidx, k] <= g_bound)
            assert np.all(data["fig5_diag"][pidx, k] <= g_bound)

    # 5. Figure 6: Depolarized GHZ fidelity unbiasedness and magic variance reduction
    primes6 = [int(d) for d in data["fig6_primes"]]
    ps6 = np.asarray(data["fig6_ps"], dtype=np.float64)
    n6 = int(data["fig6_n"])
    shots6 = int(data["fig6_shots"])
    for pidx, d in enumerate(primes6):
        d_inv = 0.0 if n6 * np.log(d) > 700.0 else float(d) ** (-n6)
        true_f = 1.0 - ps6 + ps6 * d_inv
        max_f_err = float(np.max(np.abs(data["fig6_mean_f"][pidx] - true_f[None, :])))
        assert max_f_err < (0.04 if is_default else 0.12)
        # Adding 2 T gates reduces mean low-noise SD and matches exact Var(rho_p)/N
        if is_default:
            low_mask = ps6 <= 0.5 + 1e-9
            assert float(np.mean(data["fig6_sd_f"][pidx, 2, low_mask])) < float(
                np.mean(data["fig6_sd_f"][pidx, 0, low_mask])
            )
            for k in (0, 1, 2):
                true_var = np.array(
                    [
                        qs.global_fidelity_variance(d, n6, n_magic=k, depol_p=float(p))
                        for p in ps6
                    ]
                )
                np.testing.assert_allclose(
                    data["fig6_sd_f"][pidx, k], np.sqrt(true_var / shots6), rtol=0.35
                )

    # 6. Independent tc.QuditCircuit vs reverse-gadgetized tableau check
    assert summary["checks"]["qudit_circuit_max_prob_err"] < 1e-12
    for fname in (
        "figure1.png",
        "figure3.png",
        "figure4.png",
        "figure5.png",
        "figure6.png",
    ):
        fpath = data_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 10_000
    print(f"Verified all checks for scale={str(data['scale'])!r} in {data_dir}")


if __name__ == "__main__":
    main()
