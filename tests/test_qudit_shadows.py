"""Tests for ``tencirlab.qudit_shadows``."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tensorcircuit as tc

from tencirlab import mps_sampling, qudit_clifford as qc, qudit_shadows as qs


@pytest.fixture(scope="module", autouse=True)
def _enable_x64_jax():
    with (
        jax.enable_x64(True),
        tc.runtime_backend("jax"),
        tc.runtime_dtype("complex128"),
    ):
        yield


def _single_site_r_tensor(bmat: np.ndarray, d: int) -> np.ndarray:
    grid = np.arange(d, dtype=np.int64)
    coeffs = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(
        -1, 3
    )
    vecs = (coeffs @ bmat) % d
    r = np.zeros((d,) * 6, dtype=np.float64)
    r[vecs[:, 0], vecs[:, 1], vecs[:, 2], vecs[:, 3], vecs[:, 4], vecs[:, 5]] = 1.0
    return r


def _dense_ref_shadow_norm_n2(d: int, n_magic: int, op: np.ndarray) -> float:
    dim = d * d
    basis, khat = qs.clifford_orbit_kappa_hat(d, 2, n_magic=n_magic)
    op4 = op.reshape(d, d, d, d)
    od4 = op.conj().T.reshape(d, d, d, d)
    q_mat = np.zeros((dim, dim), dtype=np.complex128)
    for bmat, kh in zip(basis, khat):
        r = _single_site_r_tensor(bmat, d)
        q_mat += kh * np.einsum(
            "abcxyz,defuvw,yvbe,zwcf->adxu", r, r, op4, od4, optimize=True
        ).reshape(dim, dim)
    q_mat *= (dim + 1.0) / (dim + 2.0)
    return float(np.linalg.eigvalsh(0.5 * (q_mat + q_mat.conj().T))[-1])


@pytest.mark.parametrize("d", [2, 3, 5])
def test_mub_unitaries_and_local_shadow_unbiasedness(d: int) -> None:
    mubs = np.asarray(qc.qudit_mub_unitaries(d))
    assert mubs.shape == (d + 1, d, d)
    for u in mubs:
        np.testing.assert_allclose(u @ u.conj().T, np.eye(d), atol=1e-13)
    # Check mutual unbiasedness across distinct bases
    for b1 in range(d + 1):
        for b2 in range(b1 + 1, d + 1):
            ov = np.abs(mubs[b1] @ mubs[b2].conj().T) ** 2
            np.testing.assert_allclose(ov, np.full((d, d), 1.0 / d), atol=1e-13)

    # Check exact single-site & two-site unbiased reconstruction via TC-NG circuit
    if d == 2:
        circ = tc.Circuit(2)
        circ.h(0)  # pylint: disable=no-member
        circ.t(0)  # pylint: disable=no-member
        circ.cnot(0, 1)  # pylint: disable=no-member
    else:
        circ = tc.QuditCircuit(2, dim=d)
        circ.h(0)
        circ.any(0, unitary=qc.qudit_magic_t(d))
        circ.csum(0, 1)
    psi = np.asarray(circ.state())
    rho = np.outer(psi, psi.conj())

    rng = np.random.default_rng(10 + d)
    a1 = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
    op1 = a1 + a1.conj().T
    tbl1 = np.asarray(qs.local_shadow_lookup_1site(jnp.asarray(op1), jnp.asarray(mubs)))
    # Exact expectation over all (d + 1) MUBs on site 0
    rho0 = np.trace(rho.reshape((d, d, d, d)), axis1=1, axis2=3)
    mean1 = 0.0
    for b in range(d + 1):
        probs = np.real(np.diag(mubs[b] @ rho0 @ mubs[b].conj().T))
        mean1 += float(np.real(np.dot(probs, tbl1[b]))) / (d + 1)
    np.testing.assert_allclose(mean1, np.trace(rho0 @ op1).real, atol=1e-12)

    a2 = rng.standard_normal((d * d, d * d)) + 1j * rng.standard_normal((d * d, d * d))
    op2 = a2 + a2.conj().T
    tbl2 = np.asarray(qs.local_shadow_lookup_2site(jnp.asarray(op2), jnp.asarray(mubs)))
    mean2 = 0.0
    for b0 in range(d + 1):
        for b1 in range(d + 1):
            u12 = np.kron(mubs[b0], mubs[b1])
            probs = np.abs(u12 @ psi) ** 2
            mean2 += float(np.real(np.dot(probs, tbl2[b0, :, b1, :].reshape(-1)))) / (
                (d + 1) ** 2
            )
    exact2 = float(np.real(circ.expectation([jnp.asarray(op2), [0, 1]])))
    np.testing.assert_allclose(mean2, exact2, atol=1e-12)

    # Proposition 1: 1-local nontrivial Weyl operator has local shadow norm d + 1
    w_op = np.roll(np.eye(d, dtype=np.complex128), 1, axis=0)
    tbl_w = np.asarray(
        qs.local_shadow_lookup_1site(jnp.asarray(w_op), jnp.asarray(mubs))
    )
    q_w = np.zeros((d, d), dtype=np.complex128)
    for b in range(d + 1):
        for x in range(d):
            ket = mubs[b, x].conj()
            q_w += (abs(tbl_w[b, x]) ** 2) * np.outer(ket, ket.conj()) / (d + 1)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(0.5 * (q_w + q_w.conj().T))[-1], d + 1.0, atol=1e-12
    )


def test_local_mub_mps_sampler_matches_exact_and_sample_mps() -> None:
    d = 3
    # Pure open-boundary 3-site spin-1 AKLT ground state with |+x>, |+y> boundaries
    s_plus = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    s_minus = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    s_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    bulk = np.stack(
        [
            np.sqrt(2.0 / 3.0) * s_plus,
            -np.sqrt(1.0 / 3.0) * s_z,
            -np.sqrt(2.0 / 3.0) * s_minus,
        ],
        axis=1,
    )
    left = np.array([[1.0, 1.0]], dtype=np.complex128) / np.sqrt(2.0)
    right = np.array([[1.0], [1.0j]], dtype=np.complex128) / np.sqrt(2.0)
    raw = [
        jnp.asarray(np.einsum("al,ldr->adr", left, bulk)),
        jnp.asarray(bulk),
        jnp.asarray(np.einsum("ldr,rb->ldb", bulk, right)),
    ]
    rc = tuple(tc.MPSCircuit(3, dim=3, tensors=raw, center_position=None).get_tensors())

    # Check fixed Z-basis probabilities match tencirlab.mps_sampling.sample_mps
    eye_mub = jnp.eye(d, dtype=jnp.complex128)[None, :, :]
    _, x_ours = mps_sampling.sample_mps_local_bases(
        rc, eye_mub, jax.random.PRNGKey(0), shots=40000, block_size=4000
    )
    x_ref = mps_sampling.sample_mps(
        rc, jax.random.PRNGKey(1), shots=40000, block_size=4000
    )
    idx_ours = np.asarray(x_ours) @ np.array([9, 3, 1])
    idx_ref = np.asarray(x_ref) @ np.array([9, 3, 1])
    h_ours = np.bincount(idx_ours, minlength=27) / 40000.0
    h_ref = np.bincount(idx_ref, minlength=27) / 40000.0
    np.testing.assert_allclose(h_ours, h_ref, atol=0.01)

    # Check exact AKLT two-point correlation <S^z_0 S^z_i> = (4/3) (-3)^{-i}
    sz_gate = tc.gates.Gate(jnp.diag(jnp.array([1.0, 0.0, -1.0], dtype=jnp.complex128)))
    mps_c = tc.MPSCircuit(3, dim=3, tensors=rc, center_position=0)
    for i in (1, 2):
        val = float(np.real(mps_c.expectation((sz_gate, [0]), (sz_gate, [i]))))
        np.testing.assert_allclose(val, (4.0 / 3.0) * ((-3.0) ** (-i)), atol=1e-13)


@pytest.mark.parametrize("d", [3, 5, 7, 11, 13, 17, 19])
def test_stochastic_lagrangian_and_stabilizer_shadow_norm(d: int) -> None:
    basis = qc.stochastic_lagrangian_basis(d)
    assert basis.shape == (2 * (d + 1), 3, 6)
    # All subspaces are distinct
    assert len({b.tobytes() for b in basis}) == 2 * (d + 1)
    # Match Eq. (11) at n=1, 2, 50 for k=0 via JAX kappa_hat (n=1 has rank 2d + 1)
    for n in (1, 2, 50):
        _, khat = qs.clifford_orbit_kappa_hat(d, n, n_magic=0)
        assert isinstance(khat, jax.Array)
        assert float(jnp.ptp(khat)) < 1e-12
        d_inv = 0.0 if n == 50 else float(d) ** (-n)
        from_kh = (
            ((1.0 + d_inv) / (1.0 + 2.0 * d_inv)) * float(jnp.sum(khat))
            - 4.0 * (1.0 + d_inv)
            + (1.0 + d_inv) ** 2
        )
        exact = qs.stabilizer_projector_shadow_norm(d, n, n_magic=0)
        np.testing.assert_allclose(from_kh, exact, rtol=1e-12, atol=1e-12)
    # Asymptotic k=0 limit is 2d - 1
    np.testing.assert_allclose(
        qs.stabilizer_projector_shadow_norm(d, 50, n_magic=0), 2.0 * d - 1.0, atol=1e-11
    )


def _enumerate_single_qudit_cliffords(d: int) -> list[np.ndarray]:
    """Enumerate Cl(1, d) modulo global phase via BFS from H_d and S_d."""
    h_mat = np.asarray(tc.quditgates.h_matrix_func(d), dtype=np.complex128)
    s_mat = np.asarray(tc.quditgates.s_matrix_func(d), dtype=np.complex128)
    x_mat = np.asarray(tc.quditgates.x_matrix_func(d), dtype=np.complex128)
    gens = (h_mat, s_mat, x_mat)

    def _canon(u: np.ndarray) -> tuple[bytes, np.ndarray]:
        flat = u.reshape(-1)
        idx = int(np.argmax(np.abs(flat) > 1e-7))
        v = u * np.exp(-1j * np.angle(flat[idx]))
        key = (
            np.rint(np.concatenate([v.real.ravel(), v.imag.ravel()]) * 1e6)
            .astype(np.int64)
            .tobytes()
        )
        return key, v

    seen: dict[bytes, np.ndarray] = {}
    k0, u0 = _canon(np.eye(d, dtype=np.complex128))
    seen[k0] = u0
    queue = [u0]
    while queue:
        cur = queue.pop()
        for g in gens:
            k, nxt = _canon(g @ cur)
            if k not in seen:
                seen[k] = nxt
                queue.append(nxt)
    return list(seen.values())


def test_stabilizer_shadow_norm_matches_bruteforce_cl1() -> None:
    for d, expected_order in ((2, 24), (3, 216)):
        cl1 = _enumerate_single_qudit_cliffords(d)
        assert len(cl1) == expected_order
        o0 = np.diag([1.0] + [0.0] * (d - 1)).astype(np.complex128) - np.eye(d) / d
        h_mat = np.asarray(tc.quditgates.h_matrix_func(d), dtype=np.complex128)
        t_gate = np.asarray(qc.qudit_magic_t(d), dtype=np.complex128)
        for k in (0, 1):
            layer = h_mat @ t_gate if k == 1 else np.eye(d, dtype=np.complex128)
            q_mat = np.zeros((d, d), dtype=np.complex128)
            for c_mat in cl1:
                u = layer @ c_mat
                for b in range(d):
                    ket = u[b].conj()
                    proj = np.outer(ket, ket.conj())
                    est = (d + 1.0) * float(np.real(ket.conj() @ o0 @ ket))
                    q_mat += (est * est) * proj
            q_mat /= len(cl1)
            ref = float(np.linalg.eigvalsh(0.5 * (q_mat + q_mat.conj().T))[-1])
            np.testing.assert_allclose(
                qs.stabilizer_projector_shadow_norm(d, 1, n_magic=k), ref, atol=1e-12
            )
    np.testing.assert_allclose(
        qs.stabilizer_projector_shadow_norm(2, 50, n_magic=1), 3.0, atol=1e-12
    )


@pytest.mark.parametrize("d", [3, 5, 7])
def test_fast_shadow_norm_matches_dense_contraction(d: int) -> None:
    dim = d * d
    rng = np.random.default_rng(100 + d)
    mats = []
    diags = []
    for _ in range(3):
        a = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
        h = a + a.conj().T
        h -= np.trace(h) * np.eye(dim) / dim
        h /= np.linalg.norm(h, "fro")
        mats.append(h)
        v = rng.standard_normal(dim)
        v -= v.mean()
        v /= np.linalg.norm(v)
        diags.append(v)
    mats_arr = np.stack(mats, axis=0)
    diags_arr = np.stack(diags, axis=0)
    khats = np.stack(
        [qs.clifford_orbit_kappa_hat(d, 2, n_magic=k)[1] for k in (0, 1, 2)], axis=0
    )
    plan = qs.prepare_shadow_norm_plan(d, 2)
    assert plan["gemm_pairs"].shape == ((d - 1) // 2, 2)
    assert plan["fft_pairs"].shape == ((d + 1) // 2, 2)
    fast_dense = np.asarray(
        qs.shadow_norm_dense_batch(jnp.asarray(mats_arr), jnp.asarray(khats), plan)
    )
    fast_diag = np.asarray(
        qs.shadow_norm_diagonal_batch(jnp.asarray(diags_arr), jnp.asarray(khats), plan)
    )
    # Cross-check diagonal batch against dense batch on np.diag(v)
    diag_as_dense = np.asarray(
        qs.shadow_norm_dense_batch(
            jnp.asarray(np.stack([np.diag(v).astype(np.complex128) for v in diags])),
            jnp.asarray(khats),
            plan,
        )
    )
    np.testing.assert_allclose(fast_diag, diag_as_dense, rtol=1e-12, atol=1e-12)
    # For d=3, also cross-check against direct 12-index Tr_{BC} tensor contraction
    if d == 3:
        for ki in (0, 1, 2):
            for bi in range(3):
                ref = _dense_ref_shadow_norm_n2(3, ki, mats[bi])
                np.testing.assert_allclose(
                    fast_dense[ki, bi], ref, rtol=1e-12, atol=1e-12
                )


@pytest.mark.parametrize(
    ("d", "n", "k", "t1", "depol_p"),
    [
        (2, 4, 0, 0, 0.0),
        (2, 4, 2, 1, 0.0),
        (3, 5, 1, 0, 0.0),
        (3, 5, 2, 0, 0.0),
        (3, 5, 1, 1, 0.0),
        (3, 5, 2, 1, 0.0),
        (5, 10, 1, 0, 0.4),
        (5, 10, 2, 0, 1.0),
    ],
)
def test_global_fidelity_shots_unbiased_and_variance(
    d: int, n: int, k: int, t1: int, depol_p: float
) -> None:
    shots = 80000
    est = np.asarray(
        qs.sample_global_fidelity_shots(
            d=d,
            n=n,
            n_magic=k,
            n_state_magic=t1,
            depol_p=depol_p,
            key=jax.random.PRNGKey(1000 * d + 100 * k + 10 * t1 + int(depol_p * 10)),
            total_shots=shots,
            block_size=8000,
        )
    )
    dim = float(d**n)
    true_f = 1.0 - depol_p + depol_p / dim
    se = float(np.std(est, ddof=1) / np.sqrt(shots))
    assert abs(float(np.mean(est)) - true_f) < 4.5 * se

    true_var = qs.global_fidelity_variance(
        d, n, n_magic=k, n_state_magic=t1, depol_p=depol_p
    )
    v_emp = float(np.var(est, ddof=1))
    v_se = float(np.std((est - np.mean(est)) ** 2, ddof=1) / np.sqrt(shots))
    assert abs(v_emp - true_var) < max(4.5 * v_se, 0.06 * true_var)


def test_shadow_norm_dense_batch_real_input() -> None:
    """Real symmetric Hermitian inputs must promote to complex before the DFT."""
    rng = np.random.default_rng(7)
    for d, n in ((3, 1), (3, 2)):
        dim = d**n
        plan = qs.prepare_shadow_norm_plan(d, n)
        khats = jnp.stack([qs.clifford_orbit_kappa_hat(d, n, k)[1] for k in (1, 2)])
        raw = rng.normal(size=(4, dim, dim))
        ops = 0.5 * (raw + np.swapaxes(raw, -1, -2))
        ops -= np.trace(ops, axis1=-2, axis2=-1)[:, None, None] / dim * np.eye(dim)
        from_real = np.asarray(
            qs.shadow_norm_dense_batch(jnp.asarray(ops, jnp.float64), khats, plan)
        )
        from_complex = np.asarray(
            qs.shadow_norm_dense_batch(jnp.asarray(ops, jnp.complex128), khats, plan)
        )
        np.testing.assert_allclose(from_real, from_complex, rtol=1e-12, atol=1e-12)
        from_f32 = np.asarray(
            qs.shadow_norm_dense_batch(jnp.asarray(ops, jnp.float32), khats, plan)
        )
        from_c64 = np.asarray(
            qs.shadow_norm_dense_batch(jnp.asarray(ops, jnp.complex64), khats, plan)
        )
        np.testing.assert_allclose(from_f32, from_c64, rtol=1e-6, atol=1e-6)
