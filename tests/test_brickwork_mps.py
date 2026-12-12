"""Check truncated brickwork evolution and unitary L-BFGS against dense references."""

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab import brickwork_mps as bm
from tencirlab.unitary_lbfgs import unitary_lbfgs


def _haar(rng, shape):
    z = rng.normal(size=shape + (4, 4)) + 1j * rng.normal(size=shape + (4, 4))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r, axis1=-2, axis2=-1)
    return q * (d / abs(d))[..., None, :]


def _dense(tensors):
    v = tensors[0][0]
    for t in tensors[1:]:
        v = jnp.einsum("...a,asb->...sb", v, t)
    return v[..., 0].ravel()


def _setup(n_sites=6, depth=3):
    rng = np.random.default_rng(1)
    gates = jnp.asarray(_haar(rng, (depth, n_sites // 2)))
    zero = jnp.tile(jnp.array([1, 0], complex), (n_sites, 1))
    psi = rng.normal(size=2**n_sites) + 1j * rng.normal(size=2**n_sites)
    psi /= np.linalg.norm(psi)
    target = tc.MPSCircuit.wavefunction_to_tensors(jnp.asarray(psi), norm=True)
    return gates, zero, psi, tuple(target)


def test_brickwork_matches_circuit():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        gates, zero, psi, target = _setup()
        c = tc.Circuit(6)
        for layer, row in enumerate(gates):
            for i, site in enumerate(range(layer % 2, 5, 2)):
                gate = tc.gates.Gate(row[i].reshape(2, 2, 2, 2))
                c.apply_general_gate(gate, site, site + 1)
        state, log_norm = bm.apply_brickwork(bm.product_mps(zero, 8), gates)
        assert isinstance(state, tuple)
        assert state[0].shape[0] == state[-1].shape[2] == 1
        np.testing.assert_allclose(
            _dense(state) * jnp.exp(log_norm), c.state(), atol=1e-7
        )
        cost = bm.brickwork_log_fidelity(gates, bm.product_mps(zero, 8), target)
        np.testing.assert_allclose(
            cost, -np.log(abs(np.vdot(psi, c.state()))), rtol=1e-7
        )
        product = bm.compress_mps(target, 1)
        warm = bm.product_layer(jnp.stack([t[0, :, 0] for t in product]))
        state, _ = bm.apply_brickwork(bm.product_mps(zero, 2), warm)
        np.testing.assert_allclose(abs(bm.mps_overlap(product, state)), 1, atol=1e-12)


def test_periodic_observations_keep_truncated_schmidt_weights():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        gates, zero, _, target = _setup(depth=2)
        start = bm.product_mps(zero, 2)

        def observe(tensors):
            return jnp.abs(bm.mps_overlap(target, tensors)) ** 2

        values, spectrum = bm.brickwork_observations(start, gates, 3, observe)
        expected = [observe(start)]
        for periods in range(1, 4):
            tensors, _ = bm.apply_brickwork(start, jnp.tile(gates, (periods, 1, 1, 1)))
            expected.append(observe(tensors))
        np.testing.assert_allclose(values, expected, atol=1e-12)
        np.testing.assert_array_equal(spectrum[0], [1, 0])
        assert spectrum.shape == (4, 2) and jnp.all(spectrum[1:, -1] > 0)


def test_real_product_mps_promotes_under_complex_gates():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        zero = jnp.tile(jnp.array([1.0, 0.0], dtype=jnp.float64), (2, 1))
        rx = tc.gates.rx_gate(theta=-np.pi / 2).tensor
        gates = jnp.kron(rx, jnp.eye(2, dtype=jnp.complex128))[None, None]
        start = bm.product_mps(zero, 2)
        state, log_norm = bm.apply_brickwork(start, gates)
        psi = _dense(state) * jnp.exp(log_norm)
        y0 = jnp.kron(jnp.array([[0, -1j], [1j, 0]]), jnp.eye(2))
        np.testing.assert_allclose(jnp.vdot(psi, psi).real, 1.0, atol=1e-12)
        np.testing.assert_allclose(jnp.vdot(psi, y0 @ psi).real, 1.0, atol=1e-12)
        norms, _ = bm.brickwork_observations(
            start, gates, 1, lambda t: bm.mps_overlap(t, t).real
        )
        np.testing.assert_allclose(norms, [1.0, 1.0], atol=1e-12)


def test_truncated_gradient_and_lbfgs():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        gates, zero, _, target = _setup()
        start = bm.product_mps(zero, 2)
        cost = jax.jit(lambda u: bm.brickwork_log_fidelity(u, start, target))
        init, step = unitary_lbfgs(cost)
        state = init(gates)
        rng = np.random.default_rng(2)
        x = rng.normal(size=gates.shape) + 1j * rng.normal(size=gates.shape)
        x = jnp.asarray(x - x.conj().swapaxes(-1, -2)) / 2
        h = 1e-6
        plus = cost(gates @ jax.scipy.linalg.expm(h * x))
        minus = cost(gates @ jax.scipy.linalg.expm(-h * x))
        np.testing.assert_allclose(
            (plus - minus) / (2 * h), jnp.real(jnp.vdot(state.grad, x)), rtol=1e-5
        )
        for _ in range(50):
            state = step(state)
        assert state.value < 0.5 * init(gates).value
        eye = np.eye(4)
        u = state.unitaries
        np.testing.assert_allclose(
            u @ u.conj().swapaxes(-1, -2), np.broadcast_to(eye, u.shape), atol=1e-12
        )


def test_lbfgs_backtracks_from_nan():
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        gates, zero, _, target = _setup()
        start = bm.product_mps(zero, 2)

        def cost(u):
            value = bm.brickwork_log_fidelity(u, start, target)
            # Undefined away from the start, as a failed SVD would make it.
            far = jnp.linalg.norm(u - gates) > 0.5
            return jnp.where(far, jnp.nan, value)

        init, step = unitary_lbfgs(cost)
        state = init(gates)
        for _ in range(5):
            state = step(state)
        assert jnp.isfinite(state.value) and state.value < init(gates).value

        # A search with no valid trial keeps the last accepted point.
        def pinned(u):
            return jnp.where(jnp.linalg.norm(u - gates) > 0, jnp.nan, cost(u))

        init, step = unitary_lbfgs(pinned, max_backtracks=3)
        state = step(init(gates))
        np.testing.assert_allclose(state.unitaries, gates)
        np.testing.assert_allclose(step(state).value, init(gates).value)


def test_copy_sweep_both_directions():
    """Compare asymmetric, overlapping copy gates and skipped bonds to dense action."""
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        rng = np.random.default_rng(271)
        gates = rng.normal(size=(2, 2, 2, 2)) + 1j * rng.normal(size=(2, 2, 2, 2))
        columns = rng.normal(size=(4, 2))
        columns /= np.linalg.norm(columns, axis=1, keepdims=True)
        state = bm.product_mps(jnp.array(columns), bond_dim=4)
        expected = np.kron(np.kron(*columns[:2]), np.kron(*columns[2:]))
        for reverse, schedule in [(False, [0, -1, 1]), (True, [-1, 1, 0])]:
            state = bm.apply_copy_sweep(
                state, jnp.array(gates), jnp.array(schedule), reverse=reverse
            )
            for i in (reversed(range(3)) if reverse else range(3)):
                if schedule[i] == -1:
                    continue
                full = np.zeros((4, 4), complex)
                full[[0, 3]] = gates[schedule[i]].reshape(2, 4)
                expected = (
                    np.kron(np.kron(np.eye(2**i), full), np.eye(2 ** (2 - i)))
                    @ expected
                )
            assert state[0].shape[0] == state[-1].shape[2] == 1
            np.testing.assert_allclose(_dense(state), expected, atol=1e-12)


def test_brickwork_string_overlaps():
    """Check both boundaries, complex bra conjugation and a nonunitary map."""
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        rng = np.random.default_rng(17)
        states = rng.normal(size=(4, 2))
        gate = np.eye(4) + 0.2j * rng.normal(size=(4, 4))
        outside = np.array([1.0, 0.4])
        probes = np.array([[0.2, 1j], [0.8, -0.6]])
        ratios = bm.brickwork_string_overlaps(
            states,
            gate,
            outside,
            probes,
            start=1,
            width=3,
            steps=2,
            bond_dim=4,
            first_parity=1,
        )
        odd = np.kron(np.eye(2), np.kron(gate, np.eye(2)))
        period = np.kron(gate, gate) @ odd
        state = np.kron(np.kron(*states[:2]), np.kron(*states[2:]))

        def overlap(row):
            return np.vdot(np.kron(np.kron(*row[:2]), np.kron(*row[2:])), state)

        for result in ratios:
            expected = []
            for length in range(1, 4):
                row = [
                    [outside] + [bra] * length + [outside] * (3 - length)
                    for bra in probes
                ]
                expected.append([overlap(bra) / overlap([outside] * 4) for bra in row])
            np.testing.assert_allclose(result, expected, atol=1e-11)
            state = period @ state
