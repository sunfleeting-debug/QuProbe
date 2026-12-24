# === Segment 0 ===
import numpy as np
import pytest
import warnings
from qutip import Qobj, basis, destroy, qeye, sigmax, sigmay, sigmaz, liouvillian, mesolve, unstack_columns, stack_columns
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode.rouchon import RouchonSODE

def _sme_solver(H, c_ops, sc_ops, dt=0.05, ntraj=1):
    """Return a StochasticSolver configured for SME (heterodyne=False)."""
    return StochasticSolver(H, c_ops=c_ops, sc_ops=sc_ops, heterodyne=False, options={'dt': dt, 'store_states': True}, ntraj=ntraj)

def _ground_dm():
    return basis(2, 0) * basis(2, 0).dag()

def _mixed_dm():
    return Qobj([[0.75, 0.1 + 0.05j], [0.1 - 0.05j, 0.25]])

def _rng(seed=42):
    return np.random.default_rng(seed)

def _make_integrator(H, c_ops, sc_ops, dt=0.05):
    sol = _sme_solver(H, c_ops=c_ops, sc_ops=sc_ops, dt=dt)
    result = sol.run(_ground_dm(), tlist=[0.0, dt])
    return sol._integrator

def test_rouchon_registered_as_integrator_s0_1():
    """'rouchon' integrator name must be registered with StochasticSolver."""
    assert 'rouchon' in StochasticSolver.avail_integrators()

def test_rouchon_sode_default_options_s0_2():
    assert RouchonSODE.integrator_options['dt'] == pytest.approx(0.0001)
    assert RouchonSODE.integrator_options['tol'] == pytest.approx(1e-07)

# === Segment 1 ===
import numpy as np
import pytest
import warnings
from qutip import Qobj, basis, destroy, qeye, sigmax, sigmay, sigmaz, liouvillian, mesolve, unstack_columns, stack_columns
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode.rouchon import RouchonSODE

def _sme_solver_s1(H, c_ops, sc_ops, dt=0.05):
    """Return a StochasticSolver configured for SME (heterodyne=False)."""
    return StochasticSolver(H, c_ops=c_ops, sc_ops=sc_ops, heterodyne=False, options={'dt': dt, 'store_states': True})

def _ground_dm_s1():
    return basis(2, 0) * basis(2, 0).dag()

def _mixed_dm_s1():
    return Qobj([[0.75, 0.1 + 0.05j], [0.1 - 0.05j, 0.25]])

def _rng_s1(seed=42):
    return np.random.default_rng(seed)

def _make_integrator_s1(H, c_ops, sc_ops, dt=0.05):
    sol = _sme_solver_s1(H, c_ops=c_ops, sc_ops=sc_ops, dt=dt)
    result = sol.run(_ground_dm_s1(), tlist=[0.0, dt])
    return sol._integrator

def _build_rouchon(H, sc_ops, dt=0.05):
    """Directly construct a RouchonSODE and set its state with a fixed seed."""
    sol = _sme_solver_s1(H, c_ops=[], sc_ops=sc_ops, dt=dt)
    rhs = sol.rhs
    integ = RouchonSODE(rhs, {'dt': dt})
    rho0 = _ground_dm_s1()
    state0 = stack_columns(rho0.data)
    integ.set_state(0.0, state0, _rng_s1(42))
    return integ
from qutip.solver.sode._noise import Wiener

def test_set_state_basic_attributes_and_zero_initial_time_s1_1():
    H = sigmaz()
    sc_ops = [sigmax() * 0.3]
    integ = _build_rouchon(H, sc_ops, dt=0.05)
    assert integ.t == 0.0
    assert integ._is_set is True
    rho0 = _ground_dm_s1()
    expected = stack_columns(rho0.data)
    assert integ.state.shape == expected.shape
    diff = (integ.state - expected).to_array()
    assert np.allclose(diff, 0.0, atol=1e-12)

def test_set_state_creates_wiener_with_generator_when_not_wiener_instance_s1_2():
    H = sigmaz()
    sc_ops = [sigmax() * 0.3]
    integ = _build_rouchon(H, sc_ops, dt=0.05)
    assert isinstance(integ.wiener, (Wiener := type(integ.wiener)))
    assert integ.num_collapses == 1
    dW = integ.wiener.dW(0.0, 1)
    assert dW.shape == (1, 1, 1)

def test_set_state_reuses_wiener_instance_directly_s1_3():
    from qutip.solver.sode._noise import Wiener
    H = sigmaz()
    sc_ops = [sigmax() * 0.3]
    sol = _sme_solver_s1(H, c_ops=[], sc_ops=sc_ops, dt=0.05)
    rhs = sol.rhs
    integ = RouchonSODE(rhs, {'dt': 0.05})
    rho0 = _ground_dm_s1()
    state0 = stack_columns(rho0.data)
    generator = _rng_s1(7)
    wiener = Wiener(0.0, 0.05, generator, (1, 1))
    integ.set_state(0.0, state0, wiener)
    assert integ.wiener is wiener

def test_integrate_raises_on_negative_delta_t_s1_4():
    H = sigmaz()
    sc_ops = [sigmax() * 0.3]
    integ = _build_rouchon(H, sc_ops, dt=0.05)
    integ.t = 1.0
    with pytest.raises(ValueError, match='increasing times'):
        integ.integrate(0.5)

def test_integrate_warns_and_returns_unchanged_state_for_tiny_step_s1_5():
    H = sigmaz()
    sc_ops = [sigmax() * 0.3]
    integ = _build_rouchon(H, sc_ops, dt=0.05)
    t0 = integ.t
    state0 = integ.state
    with pytest.warns(RuntimeWarning, match='Step under minimum step'):
        t_out, state_out, dW_sum = integ.integrate(t0 + 0.2 * 0.05)
    assert t_out == t0
    assert state_out is state0
    assert isinstance(dW_sum, np.ndarray)
    assert dW_sum.shape == (1,)
    assert np.allclose(dW_sum, 0.0)

def test_reset_hard_raises_not_implemented_s1_6():
    H = sigmaz()
    sc_ops = [sigmax() * 0.3]
    dt = 0.05
    integ = _build_rouchon(H, sc_ops, dt=dt)
    with pytest.raises(NotImplementedError, match='not supported'):
        integ.reset(hard=True)

def test_reset_when_not_set_does_nothing_and_does_not_raise_s1_7():
    H = sigmaz()
    sc_ops = [sigmax() * 0.3]
    sol = _sme_solver_s1(H, c_ops=[], sc_ops=sc_ops, dt=0.05)
    rhs = sol.rhs
    integ = RouchonSODE(rhs, {'dt': 0.05})
    assert integ._is_set is False
    integ.reset(hard=False)
    assert integ._is_set is False

# === Segment 2 ===
import numpy as np
import pytest
from types import SimpleNamespace
from qutip import Qobj, QobjEvo, liouvillian, stack_columns
from qutip.solver.sode.rouchon import RouchonSODE

def _make_rhs(h, sc_ops=(), c_ops=(), *, issuper=False):
    feedback = []
    rhs = SimpleNamespace(H=QobjEvo(Qobj(h)), sc_ops=[QobjEvo(Qobj(op)) for op in sc_ops], c_ops=[QobjEvo(Qobj(op)) for op in c_ops], issuper=issuper, _register_feedback=feedback.append)
    return (rhs, feedback)

def _data_array(data):
    return data.to_array()

def _rouchon_k_matrix(h, sc_ops, c_ops, rho_or_psi, dt, dw, *, density):
    m = -1j * h
    for op in c_ops:
        m -= 0.5 * op.conj().T @ op
    for op in sc_ops:
        m -= 0.5 * op.conj().T @ op
    k = np.eye(h.shape[0], dtype=complex) + dt * m
    dy = []
    for op, increment in zip(sc_ops, dw):
        measured = op + op.conj().T
        if density:
            expectation = np.trace(measured @ rho_or_psi)
        else:
            expectation = np.vdot(rho_or_psi, measured @ rho_or_psi)
        dy.append(expectation * dt + increment)
    for i, op_i in enumerate(sc_ops):
        k += op_i * dy[i]
        k += op_i @ op_i * (dy[i] ** 2 - dt) / 2
        for j in range(i):
            k += sc_ops[j] @ op_i * dy[i] * dy[j]
    return (k, np.asarray(dy))

def test_qsc_r1_make_operators_uses_true_adjoint_for_stochastic_and_collapse_ops_s2_1():
    h = np.array([[0.31, 0.17 + 0.23j], [0.17 - 0.23j, -0.11]], dtype=complex)
    sc = np.array([[0.13 + 0.21j, -0.27 + 0.34j], [0.41 - 0.19j, -0.08 + 0.16j]], dtype=complex)
    c = np.array([[-0.22 + 0.09j, 0.37 - 0.31j], [0.14 + 0.28j, 0.19 - 0.17j]], dtype=complex)
    rhs, _ = _make_rhs(h, [sc], [c], issuper=True)
    integrator = RouchonSODE(rhs, {'dt': 0.01, 'tol': 1e-10})
    expected_cpcd = sc + sc.conj().T
    actual_cpcd = integrator.cpcds[0](0).full()
    np.testing.assert_allclose(actual_cpcd, expected_cpcd, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(actual_cpcd[0, 1], 0.14 + 0.53j, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(actual_cpcd, actual_cpcd.conj().T, rtol=1e-13, atol=1e-13)
    expected_m = -1j * h - 0.5 * c.conj().T @ c - 0.5 * sc.conj().T @ sc
    actual_m = integrator.M(0).full()
    np.testing.assert_allclose(actual_m, expected_m, rtol=1e-13, atol=1e-13)
    collapsed_cpcd = sc + sc
    collapsed_m = -1j * h - 0.5 * (c @ c) - 0.5 * (sc @ sc)
    assert np.linalg.norm(expected_cpcd - collapsed_cpcd) > 0.5
    assert np.linalg.norm(expected_m - collapsed_m) > 0.1
    assert np.linalg.norm(sc.conj().T - sc) > 0.5
    assert np.linalg.norm(c.conj().T - c) > 0.5

def test_qsc_r1_ket_step_matches_complex_two_channel_numpy_oracle_s2_2():
    h = np.array([[0.29, -0.12 + 0.26j], [-0.12 - 0.26j, -0.18]], dtype=complex)
    sc_ops = [np.array([[0.11 + 0.07j, -0.23 + 0.31j], [0.17 - 0.13j, -0.05 + 0.19j]], dtype=complex), np.array([[-0.09 + 0.14j, 0.21 - 0.16j], [-0.28 + 0.12j, 0.08 - 0.11j]], dtype=complex)]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    dt = 0.007
    dw = np.array([0.031, -0.024], dtype=float)
    rhs, feedback = _make_rhs(h, sc_ops, issuper=False)
    integrator = RouchonSODE(rhs, {'dt': dt, 'tol': 1e-11})
    state = Qobj(psi).data
    integrator.set_state(0.0, state, np.random.default_rng(42))
    actual = _data_array(integrator._step(0.0, state, dt, dw))[:, 0]
    k, dy = _rouchon_k_matrix(h, sc_ops, [], psi, dt, dw, density=False)
    expected = k @ psi
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(np.linalg.norm(actual), 1.0, rtol=1e-13, atol=1e-13)
    assert len(feedback) == 1
    assert feedback[0] is integrator.wiener
    assert abs(dy[0] - dw[0]) > 1e-05
    assert abs(dy[1] - dw[1]) > 1e-05
    cross_term = sc_ops[0] @ sc_ops[1] * dy[1] * dy[0]
    reversed_cross_term = sc_ops[1] @ sc_ops[0] * dy[1] * dy[0]
    assert np.linalg.norm(cross_term - reversed_cross_term) > 1e-05

def test_qsc_r1_density_step_matches_kraus_update_with_complex_adjoint_actions_s2_3():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    h = np.array([[0.23, 0.18 + 0.27j], [0.18 - 0.27j, -0.16]], dtype=complex)
    sc_ops = [np.array([[0.12 + 0.15j, -0.19 + 0.33j], [0.26 - 0.08j, -0.07 + 0.11j]], dtype=complex), np.array([[-0.14 + 0.06j, 0.24 - 0.17j], [-0.21 + 0.29j, 0.09 - 0.13j]], dtype=complex)]
    c_ops = [np.array([[0.08 - 0.18j, 0.31 + 0.12j], [-0.16 + 0.27j, -0.04 + 0.22j]], dtype=complex)]
    dt = 0.006
    dw = np.array([0.022, -0.035], dtype=float)
    rhs, feedback = _make_rhs(h, sc_ops, c_ops, issuper=True)
    integrator = RouchonSODE(rhs, {'dt': dt, 'tol': 1e-11})
    rho_qobj = Qobj(rho)
    integrator.set_state(0.0, stack_columns(rho_qobj.data), np.random.default_rng(42))
    actual = _data_array(integrator._step(0.0, rho_qobj.data, dt, dw))
    k, _ = _rouchon_k_matrix(h, sc_ops, c_ops, rho, dt, dw, density=True)
    expected = k @ rho @ k.conj().T
    for c in c_ops:
        expected += dt * c @ rho @ c.conj().T
    expected /= np.trace(expected)
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=3e-12)
    np.testing.assert_allclose(actual, actual.conj().T, rtol=3e-12, atol=3e-12)
    np.testing.assert_allclose(np.trace(actual), 1.0, rtol=1e-13, atol=1e-13)
    assert np.min(np.linalg.eigvalsh(actual)) >= -1e-12
    assert abs(actual[0, 1].imag) > 0.001
    assert len(feedback) == 1
    assert feedback[0] is integrator.wiener

def test_qsc_r1_integrate_rounding_skip_copy_and_increasing_time_contracts_s2_4():
    h = np.array([[0.37, -0.16 + 0.24j], [-0.16 - 0.24j, -0.21]], dtype=complex)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    dt = 0.01
    rhs, _ = _make_rhs(h, issuper=False)
    integrator = RouchonSODE(rhs, {'dt': dt, 'tol': 1e-12})
    integrator.set_state(0.0, Qobj(psi).data, np.random.default_rng(42))
    with pytest.warns(RuntimeWarning, match='Step under minimum step'):
        skipped_t, skipped_state, skipped_noise = integrator.integrate(0.004)
    assert skipped_t == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_allclose(_data_array(skipped_state)[:, 0], psi, rtol=0, atol=0)
    assert skipped_noise.shape == (0,)
    actual_t, actual_state, actual_noise = integrator.integrate(0.026, copy=False)
    expected = psi.copy()
    k = np.eye(2, dtype=complex) - 1j * h * dt
    for _ in range(3):
        expected = k @ expected
        expected /= np.linalg.norm(expected)
    assert actual_t == pytest.approx(0.03, abs=1e-15)
    assert actual_state is integrator.state
    np.testing.assert_allclose(_data_array(actual_state)[:, 0], expected, rtol=2e-12, atol=2e-12)
    assert actual_noise.shape == (0,)
    with pytest.raises(ValueError, match='Stochastic integration need increasing times'):
        integrator.integrate(0.02)
    rhs_copy, _ = _make_rhs(h, issuper=False)
    copy_integrator = RouchonSODE(rhs_copy, {'dt': dt, 'tol': 1e-12})
    copy_integrator.set_state(0.0, Qobj(psi).data, np.random.default_rng(42))
    copy_t, copied_state, copied_noise = copy_integrator.integrate(0.014)
    expected_one_step = k @ psi
    expected_one_step /= np.linalg.norm(expected_one_step)
    assert copy_t == pytest.approx(0.01, abs=1e-15)
    assert copied_state is not copy_integrator.state
    np.testing.assert_allclose(_data_array(copied_state)[:, 0], expected_one_step, rtol=2e-12, atol=2e-12)
    assert copied_noise.shape == (0,)

def test_qsc_r1_reset_preserves_state_and_hard_reset_is_rejected_s2_5():
    h = np.array([[0.19, 0.07 + 0.22j], [0.07 - 0.22j, -0.13]], dtype=complex)
    sc = np.array([[0.04 + 0.12j, -0.21 + 0.18j], [0.27 - 0.09j, -0.06 + 0.14j]], dtype=complex)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rhs, feedback = _make_rhs(h, [sc], issuper=False)
    integrator = RouchonSODE(rhs, {'dt': 0.01, 'tol': 2e-09})
    integrator.set_state(0.125, Qobj(psi).data, np.random.default_rng(42))
    state_before = _data_array(integrator.state).copy()
    wiener_before = integrator.wiener
    integrator.reset()
    assert integrator.t == pytest.approx(0.125, abs=1e-15)
    np.testing.assert_allclose(_data_array(integrator.state), state_before, rtol=0, atol=0)
    assert integrator.wiener is wiener_before
    assert len(feedback) == 2
    assert feedback == [wiener_before, wiener_before]
    assert integrator.options['dt'] == pytest.approx(0.01)
    assert integrator.options['tol'] == pytest.approx(2e-09)
    expected_cpcd = sc + sc.conj().T
    np.testing.assert_allclose(integrator.cpcds[0](integrator.t).full(), expected_cpcd, rtol=1e-13, atol=1e-13)
    with pytest.raises(NotImplementedError, match='Changing stochastic integrator options is not supported'):
        integrator.reset(hard=True)
    np.testing.assert_allclose(_data_array(integrator.state), state_before, rtol=0, atol=0)

def test_qsc_r1_rejects_premade_liouvillian_s2_6():
    h = Qobj(np.array([[0.25, 0.14 + 0.19j], [0.14 - 0.19j, -0.17]], dtype=complex))
    c = Qobj(np.array([[0.09 + 0.11j, -0.22 + 0.31j], [0.18 - 0.13j, -0.04 + 0.16j]], dtype=complex))
    rhs = SimpleNamespace(H=QobjEvo(liouvillian(h, [c])), sc_ops=[], c_ops=[], issuper=True)
    with pytest.raises(TypeError, match="can't use a premade Liouvillian"):
        RouchonSODE(rhs, {'dt': 0.01, 'tol': 1e-09})

# === Segment 3 ===
import warnings
from types import SimpleNamespace
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, stack_columns, unstack_columns
from qutip.solver.sode.rouchon import RouchonSODE

def test_qsc_r2_integrate_superoperator_state_matches_explicit_rouchon_step_s3_1():
    dt = 0.01
    rng = np.random.default_rng(314)
    amplitude = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = amplitude @ amplitude.conj().T
    rho /= np.trace(rho)
    hamiltonian = np.array([[0.31, 0.23 - 0.19j], [0.23 + 0.19j, -0.17]], dtype=complex)
    monitored = [np.array([[0.12 + 0.04j, 0.17 - 0.08j], [-0.05 + 0.11j, -0.09 + 0.02j]], dtype=complex), np.array([[-0.07 + 0.06j, 0.03 + 0.14j], [0.16 - 0.09j, 0.1 - 0.03j]], dtype=complex)]
    unmonitored = [np.array([[0.05 - 0.02j, -0.08 + 0.04j], [0.11 + 0.03j, -0.06 + 0.07j]], dtype=complex)]
    assert np.linalg.norm(monitored[0] @ monitored[1] - monitored[1] @ monitored[0]) > 0.01
    np.testing.assert_allclose(rho, rho.conj().T, rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.trace(rho), 1.0, rtol=0, atol=1e-14)
    assert np.min(np.linalg.eigvalsh(rho)) > 0
    assert abs(rho[0, 1].imag) > 0.001
    rhs = SimpleNamespace(H=QobjEvo(Qobj(hamiltonian)), c_ops=[QobjEvo(Qobj(op)) for op in unmonitored], sc_ops=[QobjEvo(Qobj(op)) for op in monitored], issuper=True, _register_feedback=lambda wiener: None)
    integrator = RouchonSODE(rhs, {'dt': dt, 'tol': 1e-12})
    integrator.set_state(0.0, stack_columns(Qobj(rho).data), np.random.default_rng(42))
    out_time, out_state, total_dW = integrator.integrate(dt, copy=True)
    expected_dW = np.random.default_rng(42).normal(loc=0.0, scale=np.sqrt(dt), size=(1, 1, len(monitored)))[0, 0]
    np.testing.assert_allclose(total_dW, expected_dW, rtol=0, atol=1e-15)
    assert out_time == pytest.approx(dt, rel=0, abs=1e-15)
    assert out_state is not integrator.state
    effective_drift = -1j * hamiltonian
    for collapse in unmonitored:
        effective_drift -= 0.5 * collapse.conj().T @ collapse
    for collapse in monitored:
        effective_drift -= 0.5 * collapse.conj().T @ collapse
    expectations = np.array([np.trace((collapse + collapse.conj().T) @ rho) for collapse in monitored], dtype=complex)
    np.testing.assert_allclose(expectations.imag, 0.0, rtol=0, atol=1e-14)
    dy = expectations * dt + expected_dW
    stochastic_map = np.eye(2, dtype=complex) + effective_drift * dt
    products = [[monitored[i] @ monitored[j] for i in range(j + 1)] for j in range(len(monitored))]
    for i, collapse in enumerate(monitored):
        stochastic_map += collapse * dy[i]
        stochastic_map += products[i][i] * (dy[i] ** 2 - dt) / 2
        for j in range(i):
            stochastic_map += products[i][j] * dy[i] * dy[j]
    expected_unnormalized = stochastic_map @ rho @ stochastic_map.conj().T
    for collapse in unmonitored:
        expected_unnormalized += dt * collapse @ rho @ collapse.conj().T
    expected_rho = expected_unnormalized / np.trace(expected_unnormalized)
    expected_stacked = expected_rho.reshape((-1, 1), order='F')
    np.testing.assert_allclose(out_state.to_array(), expected_stacked, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(integrator.state.to_array(), expected_stacked, rtol=1e-10, atol=1e-12)
    actual_rho = unstack_columns(out_state).to_array()
    np.testing.assert_allclose(actual_rho, expected_rho, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(actual_rho, actual_rho.conj().T, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.trace(actual_rho), 1.0, rtol=0, atol=1e-12)
    assert np.min(np.linalg.eigvalsh((actual_rho + actual_rho.conj().T) / 2)) >= -1e-12
    assert np.linalg.norm(actual_rho - rho) > 1e-05

def test_qsc_r2_integrate_superoperator_exact_half_step_and_time_boundaries_s3_2():
    dt = 0.01
    rng = np.random.default_rng(2718)
    amplitude = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = amplitude @ amplitude.conj().T
    rho /= np.trace(rho)
    hamiltonian = np.array([[0.27, -0.13 + 0.21j], [-0.13 - 0.21j, -0.08]], dtype=complex)
    collapse = np.array([[0.09 + 0.03j, 0.15 - 0.07j], [-0.04 + 0.12j, -0.11 + 0.05j]], dtype=complex)
    rhs = SimpleNamespace(H=QobjEvo(Qobj(hamiltonian)), c_ops=[], sc_ops=[QobjEvo(Qobj(collapse))], issuper=True, _register_feedback=lambda wiener: None)
    integrator = RouchonSODE(rhs, {'dt': dt, 'tol': 1e-12})
    initial_stacked = stack_columns(Qobj(rho).data)
    integrator.set_state(0.0, initial_stacked, np.random.default_rng(42))
    expected_stacked = rho.reshape((-1, 1), order='F')
    with pytest.warns(RuntimeWarning, match='Step under minimum step \\(0\\.01\\), skipped\\.'):
        skipped_time, skipped_state, skipped_noise = integrator.integrate(0.49 * dt)
    assert skipped_time == 0.0
    assert skipped_state is integrator.state
    np.testing.assert_array_equal(skipped_noise, np.zeros(1))
    np.testing.assert_allclose(skipped_state.to_array(), expected_stacked, rtol=0, atol=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        half_time, half_state, half_noise = integrator.integrate(dt / 2)
    assert len(caught) == 0
    assert half_time == 0.0
    np.testing.assert_array_equal(half_noise, np.zeros(1))
    np.testing.assert_allclose(half_state.to_array(), expected_stacked, rtol=0, atol=0)
    np.testing.assert_allclose(unstack_columns(half_state).to_array(), rho, rtol=0, atol=0)
    with pytest.raises(ValueError, match='Stochastic integration need increasing times'):
        integrator.integrate(-1e-12)
    assert integrator.t == 0.0
    np.testing.assert_allclose(integrator.state.to_array(), expected_stacked, rtol=0, atol=0)
    out_time, out_state, total_dW = integrator.integrate(dt, copy=False)
    expected_dW = np.random.default_rng(42).normal(loc=0.0, scale=np.sqrt(dt), size=(1, 1, 1))[0, 0]
    assert out_time == pytest.approx(dt, rel=0, abs=1e-15)
    assert out_state is integrator.state
    np.testing.assert_allclose(total_dW, expected_dW, rtol=0, atol=1e-15)
    evolved_rho = unstack_columns(out_state).to_array()
    np.testing.assert_allclose(evolved_rho, evolved_rho.conj().T, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.trace(evolved_rho), 1.0, rtol=0, atol=1e-12)
    assert np.min(np.linalg.eigvalsh((evolved_rho + evolved_rho.conj().T) / 2)) >= -1e-12
