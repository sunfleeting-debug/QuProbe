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
from qutip import Qobj, QobjEvo, liouvillian, stack_columns, unstack_columns
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _qobj_operators():
    h = np.array([[0.23, 0.4 + 0.31j], [0.4 - 0.31j, -0.17]], dtype=complex)
    c = np.array([[0.2 + 0.1j, -0.3 + 0.4j], [0.15 - 0.2j, 0.05 + 0.25j]], dtype=complex)
    s0 = np.array([[0.12 + 0.19j, 0.31 - 0.27j], [-0.22 + 0.14j, -0.08 + 0.16j]], dtype=complex)
    s1 = np.array([[-0.17 + 0.11j, 0.09 + 0.24j], [0.28 + 0.07j, 0.13 - 0.21j]], dtype=complex)
    return (h, c, s0, s1)

def _make_rhs(h, c_ops=(), sc_ops=(), issuper=True):
    rhs = SimpleNamespace(H=QobjEvo(Qobj(h)), c_ops=[QobjEvo(Qobj(op)) for op in c_ops], sc_ops=[QobjEvo(Qobj(op)) for op in sc_ops], issuper=issuper, feedback=None)
    rhs._register_feedback = lambda feedback: setattr(rhs, 'feedback', feedback)
    return rhs

def _data_array(data):
    return np.asarray(data.to_array(), dtype=complex)

def _complex_density_matrix(seed=42):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _rouchon_k(h, c_ops, sc_ops, state, dt, dw, density_matrix):
    m = -1j * h
    for c_op in c_ops:
        m = m - 0.5 * (c_op.conj().T @ c_op)
    for s_op in sc_ops:
        m = m - 0.5 * (s_op.conj().T @ s_op)
    dy = []
    for s_op, increment in zip(sc_ops, dw):
        measured = s_op + s_op.conj().T
        if density_matrix:
            expectation = np.trace(measured @ state)
        else:
            vector = state[:, 0]
            expectation = np.vdot(vector, measured @ vector)
        dy.append(expectation * dt + increment)
    k = np.eye(h.shape[0], dtype=complex) + dt * m
    for i, s_op in enumerate(sc_ops):
        k = k + dy[i] * s_op
        k = k + 0.5 * (dy[i] ** 2 - dt) * (s_op @ s_op)
        for j in range(i):
            k = k + dy[i] * dy[j] * (sc_ops[j] @ s_op)
    return (k, np.asarray(dy, dtype=complex))

def _pure_rouchon_reference(h, sc_ops, psi, dt, dw):
    k, _ = _rouchon_k(h, (), sc_ops, psi, dt, dw, density_matrix=False)
    result = k @ psi
    return result / np.linalg.norm(result)

def _mixed_rouchon_reference(h, c_ops, sc_ops, rho, dt, dw):
    k, _ = _rouchon_k(h, c_ops, sc_ops, rho, dt, dw, density_matrix=True)
    result = k @ rho @ k.conj().T
    for c_op in c_ops:
        result = result + dt * (c_op @ rho @ c_op.conj().T)
    return result / np.trace(result)

def test_qsc_r1_make_operators_uses_nontrivial_adjoints_for_all_collapses_s2_1():
    h, c, s0, s1 = _qobj_operators()
    assert np.linalg.norm(c - c.conj().T) > 0.1
    assert np.linalg.norm(s0 - s0.conj().T) > 0.1
    assert np.linalg.norm(s1 - s1.conj().T) > 0.1
    assert np.linalg.norm(s0 @ s1 - s1 @ s0) > 0.01
    rhs = _make_rhs(h, c_ops=[c], sc_ops=[s0, s1], issuper=True)
    solver = RouchonSODE(rhs, {'dt': 0.01, 'tol': 1e-10})
    expected_cpcds = [s0 + s0.conj().T, s1 + s1.conj().T]
    for actual, expected, original in zip(solver.cpcds, expected_cpcds, [s0, s1]):
        np.testing.assert_allclose(actual(0).full(), expected, rtol=1e-12, atol=1e-12)
        assert np.linalg.norm(expected - 2 * original) > 0.1
    expected_m = -1j * h - 0.5 * (c.conj().T @ c) - 0.5 * (s0.conj().T @ s0) - 0.5 * (s1.conj().T @ s1)
    np.testing.assert_allclose(solver.M(0).full(), expected_m, rtol=1e-12, atol=1e-12)
    assert np.linalg.norm(c.conj().T @ c - c @ c) > 0.1
    assert np.linalg.norm(s0.conj().T @ s0 - s0 @ s0) > 0.1
    assert np.linalg.norm(s1.conj().T @ s1 - s1 @ s1) > 0.1
    np.testing.assert_allclose(solver.scc[0][0](0).full(), s0 @ s0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(solver.scc[1][0](0).full(), s0 @ s1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(solver.scc[1][1](0).full(), s1 @ s1, rtol=1e-12, atol=1e-12)
    assert solver.num_collapses == 2

def test_qsc_r1_pure_step_matches_complex_first_principles_reference_s2_2():
    h, _, s0, s1 = _qobj_operators()
    psi = np.array([[0.6], [0.8 * np.exp(1j * np.pi / 3)]], dtype=complex)
    dt = 0.013
    dw = np.array([0.07, -0.04], dtype=float)
    rhs = _make_rhs(h, sc_ops=[s0, s1], issuper=False)
    solver = RouchonSODE(rhs, {'dt': dt, 'tol': 1e-12})
    solver.set_state(0.0, Qobj(psi).data, np.random.default_rng(42))
    actual = _data_array(solver._step(0.0, Qobj(psi).data, dt, dw))
    expected = _pure_rouchon_reference(h, [s0, s1], psi, dt, dw)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(actual), 1.0, atol=1e-12)
    actual_projector = actual @ actual.conj().T
    expected_projector = expected @ expected.conj().T
    np.testing.assert_allclose(actual_projector, expected_projector, rtol=1e-11, atol=1e-12)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    actual_y = np.vdot(actual[:, 0], pauli_y @ actual[:, 0])
    expected_y = np.vdot(expected[:, 0], pauli_y @ expected[:, 0])
    np.testing.assert_allclose(actual_y, expected_y, atol=1e-12)
    assert abs(actual_y) > 0.001

def test_qsc_r1_mixed_step_matches_kraus_reference_and_preserves_density_matrix_s2_3():
    h, c, s0, s1 = _qobj_operators()
    rho = _complex_density_matrix(seed=42)
    dt = 0.009
    dw = np.array([0.035, -0.052], dtype=float)
    rhs = _make_rhs(h, c_ops=[c], sc_ops=[s0, s1], issuper=True)
    solver = RouchonSODE(rhs, {'dt': dt, 'tol': 1e-12})
    stacked = stack_columns(Qobj(rho).data)
    solver.set_state(0.0, stacked, np.random.default_rng(42))
    actual = _data_array(solver._step(0.0, Qobj(rho).data, dt, dw))
    expected = _mixed_rouchon_reference(h, [c], [s0, s1], rho, dt, dw)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(actual, actual.conj().T, atol=1e-12)
    np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(actual)) >= -1e-12
    k, _ = _rouchon_k(h, [c], [s0, s1], rho, dt, dw, density_matrix=True)
    incorrect_without_right_adjoints = k @ rho @ k
    incorrect_without_right_adjoints += dt * (c @ rho @ c)
    incorrect_without_right_adjoints /= np.trace(incorrect_without_right_adjoints)
    assert np.linalg.norm(actual - incorrect_without_right_adjoints) > 0.001

def test_qsc_r1_integrate_one_step_matches_returned_wiener_increment_and_copy_contract_s2_4():
    h, c, s0, s1 = _qobj_operators()
    rho = _complex_density_matrix(seed=7)
    dt = 0.01
    rhs_copy = _make_rhs(h, c_ops=[c], sc_ops=[s0, s1], issuper=True)
    rhs_alias = _make_rhs(h, c_ops=[c], sc_ops=[s0, s1], issuper=True)
    solver_copy = RouchonSODE(rhs_copy, {'dt': dt})
    solver_alias = RouchonSODE(rhs_alias, {'dt': dt})
    stacked = stack_columns(Qobj(rho).data)
    solver_copy.set_state(0.0, stacked.copy(), np.random.default_rng(42))
    solver_alias.set_state(0.0, stacked.copy(), np.random.default_rng(42))
    t_copy, out_copy, noise_copy = solver_copy.integrate(dt, copy=True)
    t_alias, out_alias, noise_alias = solver_alias.integrate(dt, copy=False)
    np.testing.assert_allclose(t_copy, dt, atol=1e-15)
    np.testing.assert_allclose(t_alias, dt, atol=1e-15)
    np.testing.assert_allclose(noise_copy, noise_alias, atol=0.0, rtol=0.0)
    assert out_copy is not solver_copy.state
    assert out_alias is solver_alias.state
    actual_copy = _data_array(unstack_columns(out_copy))
    actual_alias = _data_array(unstack_columns(out_alias))
    expected = _mixed_rouchon_reference(h, [c], [s0, s1], rho, dt, noise_copy)
    np.testing.assert_allclose(actual_copy, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(actual_alias, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.trace(actual_copy), 1.0, atol=1e-12)
    assert rhs_copy.feedback is solver_copy.wiener
    assert rhs_alias.feedback is solver_alias.wiener

def test_qsc_r1_integrate_rounds_up_and_applies_each_noise_increment_in_order_s2_5():
    h, _, s0, s1 = _qobj_operators()
    psi = np.array([[0.6], [0.8 * np.exp(1j * np.pi / 3)]], dtype=complex)
    dt = 0.01
    increments = np.array([[0.03, -0.02], [-0.01, 0.04]], dtype=float)
    calls = []
    rhs = _make_rhs(h, sc_ops=[s0, s1], issuper=False)
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(0.0, Qobj(psi).data, np.random.default_rng(42))

    def fixed_dw(t, count):
        calls.append((t, count))
        return increments[:count, None, :].copy()
    solver.wiener = SimpleNamespace(dW=fixed_dw)
    actual_t, actual_state, total_noise = solver.integrate(0.016, copy=False)
    expected = psi
    for dw in increments:
        expected = _pure_rouchon_reference(h, [s0, s1], expected, dt, dw)
    assert calls == [(0.0, 2)]
    np.testing.assert_allclose(actual_t, 0.02, atol=1e-15)
    np.testing.assert_allclose(total_noise, np.sum(increments, axis=0), atol=0.0, rtol=0.0)
    np.testing.assert_allclose(_data_array(actual_state), expected, rtol=1e-11, atol=1e-12)
    assert actual_state is solver.state

def test_qsc_r1_integrate_rejects_decreasing_time_and_warns_when_step_is_too_small_s2_6():
    h, _, s0, _ = _qobj_operators()
    rho = _complex_density_matrix(seed=11)
    rhs = _make_rhs(h, sc_ops=[s0], issuper=True)
    solver = RouchonSODE(rhs, {'dt': 0.01})
    initial = stack_columns(Qobj(rho).data)
    solver.set_state(0.0, initial.copy(), np.random.default_rng(42))
    with pytest.raises(ValueError, match='Stochastic integration need increasing times'):
        solver.integrate(-0.001)
    with pytest.warns(RuntimeWarning, match='Step under minimum step \\(0.01\\)'):
        actual_t, actual_state, noise = solver.integrate(0.004)
    np.testing.assert_allclose(actual_t, 0.0, atol=0.0)
    np.testing.assert_allclose(_data_array(actual_state), _data_array(initial), atol=0.0, rtol=0.0)
    np.testing.assert_allclose(noise, np.zeros(1), atol=0.0, rtol=0.0)
    np.testing.assert_allclose(solver.t, 0.0, atol=0.0)

def test_qsc_r1_set_state_accepts_existing_wiener_and_reset_preserves_state_s2_7():
    h, _, s0, _ = _qobj_operators()
    psi = np.array([[0.6], [0.8 * np.exp(1j * np.pi / 3)]], dtype=complex)
    rhs = _make_rhs(h, sc_ops=[s0], issuper=False)
    solver = RouchonSODE(rhs, {'dt': 0.02, 'tol': 2e-09})
    solver.set_state(0.25, Qobj(psi).data, np.random.default_rng(42))
    wiener = solver.wiener
    assert isinstance(wiener, Wiener)
    assert rhs.feedback is wiener
    before = _data_array(solver.state).copy()
    solver.set_state(0.25, solver.state, wiener)
    assert solver.wiener is wiener
    assert rhs.feedback is wiener
    solver.reset()
    np.testing.assert_allclose(solver.t, 0.25, atol=0.0)
    np.testing.assert_allclose(_data_array(solver.state), before, atol=0.0, rtol=0.0)
    assert solver.wiener is wiener
    assert rhs.feedback is wiener
    with pytest.raises(NotImplementedError, match='Changing stochastic integrator options is not supported'):
        solver.reset(hard=True)

def test_qsc_r1_options_are_applied_without_mutating_class_defaults_s2_8():
    h, _, s0, _ = _qobj_operators()
    solver = RouchonSODE(_make_rhs(h, sc_ops=[s0], issuper=False), {'dt': 0.02, 'tol': 2e-08})
    default_solver = RouchonSODE(_make_rhs(h, sc_ops=[s0], issuper=False), {})
    np.testing.assert_allclose(solver.options['dt'], 0.02, atol=0.0)
    np.testing.assert_allclose(solver.options['tol'], 2e-08, atol=0.0)
    np.testing.assert_allclose(default_solver.options['dt'], 0.0001, atol=0.0)
    np.testing.assert_allclose(default_solver.options['tol'], 1e-07, atol=0.0)
    solver.options = {'dt': 0.015, 'tol': 3e-10}
    np.testing.assert_allclose(solver.options['dt'], 0.015, atol=0.0)
    np.testing.assert_allclose(solver.options['tol'], 3e-10, atol=0.0)
    np.testing.assert_allclose(default_solver.options['dt'], 0.0001, atol=0.0)

def test_qsc_r1_rejects_premade_liouvillian_hamiltonian_s2_9():
    h, c, _, _ = _qobj_operators()
    super_h = liouvillian(Qobj(h), [Qobj(c)])
    rhs = _make_rhs(h, issuper=True)
    rhs.H = QobjEvo(super_h)
    with pytest.raises(TypeError, match="can't use a premade Liouvillian"):
        RouchonSODE(rhs, {'dt': 0.01})

# === Segment 3 ===
import numpy as np
import pytest
from types import SimpleNamespace
from qutip import Qobj, QobjEvo
from qutip.solver.sode.rouchon import RouchonSODE

def test_qsc_r1_step_rejects_state_with_incompatible_shape_s3_1():
    h = np.array([[0.23, 0.4 + 0.31j], [0.4 - 0.31j, -0.17]], dtype=complex)
    s0 = np.array([[0.12 + 0.19j, 0.31 - 0.27j], [-0.22 + 0.14j, -0.08 + 0.16j]], dtype=complex)
    psi = np.array([[0.6], [0.8 * np.exp(1j * np.pi / 3)]], dtype=complex)
    rng = np.random.default_rng(19)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    rhs = SimpleNamespace(H=QobjEvo(Qobj(h)), c_ops=[], sc_ops=[QobjEvo(Qobj(s0))], issuper=False, feedback=None)
    rhs._register_feedback = lambda feedback: setattr(rhs, 'feedback', feedback)
    solver = RouchonSODE(rhs, {'dt': 0.01})
    solver.set_state(0.0, Qobj(psi).data, np.random.default_rng(42))
    with pytest.raises(ValueError, match='(?:incorrect input shapes|incompatible matrix shapes)'):
        solver._step(0.0, Qobj(rho).data, 0.01, np.array([0.02], dtype=float))

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, liouvillian, stack_columns, unstack_columns
from qutip.solver.sode._noise import Wiener
from qutip.solver.sode.rouchon import RouchonSODE

class _TestRHS:

    def __init__(self, H, c_ops=(), sc_ops=(), issuper=False):
        self.H = H if isinstance(H, QobjEvo) else QobjEvo(H)
        self.c_ops = [op if isinstance(op, QobjEvo) else QobjEvo(op) for op in c_ops]
        self.sc_ops = [op if isinstance(op, QobjEvo) else QobjEvo(op) for op in sc_ops]
        self.issuper = issuper
        self.feedback = None
        self.feedback_registrations = 0

    def _register_feedback(self, wiener):
        self.feedback = wiener
        self.feedback_registrations += 1

class _FixedNoise:

    def __init__(self, values):
        values = np.asarray(values, dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        self.values = values
        self.calls = []

    def dW(self, t, n_steps):
        self.calls.append((t, n_steps))
        if n_steps > len(self.values):
            raise AssertionError('Integrator requested more noise than supplied')
        return self.values[:n_steps, None, :].copy()

def _operator_arrays(H, c_ops, sc_ops):
    H = np.asarray(H, dtype=complex)
    c_ops = [np.asarray(op, dtype=complex) for op in c_ops]
    sc_ops = [np.asarray(op, dtype=complex) for op in sc_ops]
    M = -1j * H
    for op in c_ops:
        M = M - 0.5 * op.conj().T @ op
    for op in sc_ops:
        M = M - 0.5 * op.conj().T @ op
    return (M, c_ops, sc_ops)

def _rouchon_ket_reference(psi, H, c_ops, sc_ops, dt, dW):
    psi = np.asarray(psi, dtype=complex)
    M, _, sc_ops = _operator_arrays(H, c_ops, sc_ops)
    dW = np.asarray(dW, dtype=float)
    dy = [np.vdot(psi, (op + op.conj().T) @ psi) * dt + dw for op, dw in zip(sc_ops, dW)]
    K = np.eye(len(psi), dtype=complex) + M * dt
    for i, op_i in enumerate(sc_ops):
        K = K + op_i * dy[i]
        K = K + op_i @ op_i * (dy[i] ** 2 - dt) / 2
        for j in range(i):
            K = K + op_i @ sc_ops[j] * dy[i] * dy[j]
    result = K @ psi
    return result / np.linalg.norm(result)

def _rouchon_density_reference(rho, H, c_ops, sc_ops, dt, dW):
    rho = np.asarray(rho, dtype=complex)
    M, c_ops, sc_ops = _operator_arrays(H, c_ops, sc_ops)
    dW = np.asarray(dW, dtype=float)
    dy = [np.trace((op + op.conj().T) @ rho) * dt + dw for op, dw in zip(sc_ops, dW)]
    K = np.eye(rho.shape[0], dtype=complex) + M * dt
    for i, op_i in enumerate(sc_ops):
        K = K + op_i * dy[i]
        K = K + op_i @ op_i * (dy[i] ** 2 - dt) / 2
        for j in range(i):
            K = K + op_i @ sc_ops[j] * dy[i] * dy[j]
    result = K @ rho @ K.conj().T
    for op in c_ops:
        result = result + dt * op @ rho @ op.conj().T
    return result / np.trace(result)

def test_qsc_r2_rejects_premade_liouvillian_with_exact_contract_s4_1():
    H = Qobj(np.array([[0.23, 0.17 + 0.09j], [0.17 - 0.09j, -0.14]], dtype=complex))
    collapse = Qobj(np.array([[0.0, 0.31 + 0.12j], [0.07 - 0.03j, 0.0]], dtype=complex))
    rhs = _TestRHS(QobjEvo(liouvillian(H, [collapse])), issuper=True)
    with pytest.raises(TypeError, match="can't use a premade Liouvillian"):
        RouchonSODE(rhs, {'dt': 0.01})

def test_qsc_r2_integrate_rounding_noise_sum_and_copy_contract_s4_2():
    H = np.array([[0.24, -0.13 + 0.18j], [-0.13 - 0.18j, -0.19]], dtype=complex)
    sc = np.array([[0.04 + 0.03j, 0.12 - 0.07j], [-0.09 + 0.02j, 0.01 - 0.05j]], dtype=complex)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    dt = 0.125
    increments = np.array([[0.021], [-0.034], [0.017]])
    cases = [(0.3125, 2, True), (0.3126, 3, False)]
    for target, expected_steps, copy in cases:
        rhs = _TestRHS(Qobj(H), sc_ops=[Qobj(sc)])
        solver = RouchonSODE(rhs, {'dt': dt, 'tol': 1e-12})
        solver.set_state(0.0, Qobj(psi).data, np.random.default_rng(42))
        fixed_noise = _FixedNoise(increments)
        solver.wiener = fixed_noise
        returned_t, returned_state, returned_dW = solver.integrate(target, copy=copy)
        expected_state = psi.copy()
        for step in range(expected_steps):
            expected_state = _rouchon_ket_reference(expected_state, H, [], [sc], dt, increments[step])
        assert returned_t == pytest.approx(expected_steps * dt)
        assert fixed_noise.calls == [(0.0, expected_steps)]
        np.testing.assert_allclose(returned_dW, increments[:expected_steps].sum(axis=0), rtol=0, atol=0)
        np.testing.assert_allclose(returned_state.to_array().ravel(), expected_state, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(returned_state.to_array()), 1.0, atol=1e-12)
        if copy:
            assert returned_state is not solver.state
        else:
            assert returned_state is solver.state

def test_qsc_r2_integrate_backward_minimum_and_exact_half_step_boundaries_s4_3():
    H = Qobj(np.array([[0.2, 0.11 + 0.07j], [0.11 - 0.07j, -0.2]], dtype=complex))
    sc = Qobj(np.array([[0.03 + 0.01j, 0.08 - 0.04j], [-0.06 + 0.02j, -0.01 + 0.05j]], dtype=complex))
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rhs = _TestRHS(H, sc_ops=[sc])
    solver = RouchonSODE(rhs, {'dt': 0.125, 'tol': 1e-12})
    solver.set_state(0.0, Qobj(psi).data, np.random.default_rng(42))
    with pytest.raises(ValueError, match='Stochastic integration need increasing times'):
        solver.integrate(-0.001)
    state_before = solver.state.to_array().copy()
    with pytest.warns(RuntimeWarning, match='Step under minimum step'):
        returned_t, skipped_state, skipped_dW = solver.integrate(0.06, copy=True)
    assert returned_t == 0.0
    assert skipped_state is solver.state
    np.testing.assert_allclose(skipped_state.to_array(), state_before, atol=0)
    np.testing.assert_array_equal(skipped_dW, np.zeros(1))
    fixed_noise = _FixedNoise(np.empty((0, 1)))
    solver.wiener = fixed_noise
    returned_t, half_state, half_dW = solver.integrate(0.0625, copy=True)
    assert returned_t == 0.0
    assert fixed_noise.calls == [(0.0, 0)]
    assert half_state is not solver.state
    np.testing.assert_allclose(half_state.to_array(), state_before, atol=0)
    np.testing.assert_array_equal(half_dW, np.zeros(1))

def test_qsc_r2_set_state_wiener_branches_reset_and_invalid_state_shape_s4_4():
    H = Qobj(np.array([[0.29, -0.15 + 0.08j], [-0.15 - 0.08j, -0.17]], dtype=complex))
    sc = Qobj(np.array([[0.02 + 0.06j, 0.13 - 0.09j], [-0.07 + 0.04j, -0.03 + 0.01j]], dtype=complex))
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rhs = _TestRHS(H, sc_ops=[sc])
    solver = RouchonSODE(rhs, {'dt': 0.05, 'tol': 2e-09})
    solver.reset()
    assert rhs.feedback_registrations == 0
    supplied_wiener = Wiener(0.2, 0.05, np.random.default_rng(42), (1, 1))
    solver.set_state(0.2, Qobj(psi).data, supplied_wiener)
    assert solver.wiener is supplied_wiener
    assert rhs.feedback is supplied_wiener
    assert rhs.feedback_registrations == 1
    state_before_reset = solver.state.to_array().copy()
    solver.reset()
    assert solver.t == pytest.approx(0.2)
    np.testing.assert_allclose(solver.state.to_array(), state_before_reset, atol=0)
    assert rhs.feedback is solver.wiener
    assert rhs.feedback_registrations == 2
    with pytest.raises(NotImplementedError, match='Changing stochastic integrator options is not supported'):
        solver.reset(hard=True)
    raw_generator = np.random.default_rng(42)
    solver.set_state(0.4, Qobj(psi).data, raw_generator)
    assert isinstance(solver.wiener, Wiener)
    assert solver.wiener is not raw_generator
    assert rhs.feedback is solver.wiener
    assert rhs.feedback_registrations == 3
    rho = np.outer(psi, psi.conj())
    wrongly_vectorized_density = stack_columns(Qobj(rho).data)
    with pytest.raises(ValueError, match='incorrect input shapes'):
        solver._step(0.4, wrongly_vectorized_density, 0.05, np.array([0.01]))

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, stack_columns, unstack_columns
from qutip.solver.sode.rouchon import RouchonSODE

class _TestRHS_s5:

    def __init__(self, H, c_ops=(), sc_ops=(), issuper=False):
        self.H = H if isinstance(H, QobjEvo) else QobjEvo(H)
        self.c_ops = [op if isinstance(op, QobjEvo) else QobjEvo(op) for op in c_ops]
        self.sc_ops = [op if isinstance(op, QobjEvo) else QobjEvo(op) for op in sc_ops]
        self.issuper = issuper
        self.feedback = None
        self.feedback_registrations = 0

    def _register_feedback(self, wiener):
        self.feedback = wiener
        self.feedback_registrations += 1

class _FixedNoise_s5:

    def __init__(self, values):
        values = np.asarray(values, dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        self.values = values
        self.calls = []

    def dW(self, t, n_steps):
        self.calls.append((t, n_steps))
        if n_steps > len(self.values):
            raise AssertionError('Integrator requested more noise than supplied')
        return self.values[:n_steps, None, :].copy()

def _operator_arrays_s5(H, c_ops, sc_ops):
    H = np.asarray(H, dtype=complex)
    c_ops = [np.asarray(op, dtype=complex) for op in c_ops]
    sc_ops = [np.asarray(op, dtype=complex) for op in sc_ops]
    M = -1j * H
    for op in c_ops:
        M = M - 0.5 * op.conj().T @ op
    for op in sc_ops:
        M = M - 0.5 * op.conj().T @ op
    return (M, c_ops, sc_ops)

def _rouchon_ket_reference_s5(psi, H, c_ops, sc_ops, dt, dW):
    psi = np.asarray(psi, dtype=complex)
    M, _, sc_ops = _operator_arrays_s5(H, c_ops, sc_ops)
    dW = np.asarray(dW, dtype=float)
    dy = [np.vdot(psi, (op + op.conj().T) @ psi) * dt + dw for op, dw in zip(sc_ops, dW)]
    K = np.eye(len(psi), dtype=complex) + M * dt
    for i, op_i in enumerate(sc_ops):
        K = K + op_i * dy[i]
        K = K + op_i @ op_i * (dy[i] ** 2 - dt) / 2
        for j in range(i):
            K = K + sc_ops[j] @ op_i * dy[i] * dy[j]
    result = K @ psi
    return result / np.linalg.norm(result)

def _rouchon_density_reference_s5(rho, H, c_ops, sc_ops, dt, dW):
    rho = np.asarray(rho, dtype=complex)
    M, c_ops, sc_ops = _operator_arrays_s5(H, c_ops, sc_ops)
    dW = np.asarray(dW, dtype=float)
    dy = [np.trace((op + op.conj().T) @ rho) * dt + dw for op, dw in zip(sc_ops, dW)]
    K = np.eye(rho.shape[0], dtype=complex) + M * dt
    for i, op_i in enumerate(sc_ops):
        K = K + op_i * dy[i]
        K = K + op_i @ op_i * (dy[i] ** 2 - dt) / 2
        for j in range(i):
            K = K + sc_ops[j] @ op_i * dy[i] * dy[j]
    result = K @ rho @ K.conj().T
    for op in c_ops:
        result = result + dt * op @ rho @ op.conj().T
    return result / np.trace(result)

def test_qsc_r2_make_operators_builds_exact_noncommuting_products_and_options_s5_1():
    H = np.array([[0.31, 0.27 + 0.19j], [0.27 - 0.19j, -0.22]], dtype=complex)
    c0 = np.array([[0.13 + 0.07j, -0.21 + 0.16j], [0.09 - 0.18j, -0.04 + 0.11j]], dtype=complex)
    s0 = np.array([[0.05 + 0.12j, 0.17 - 0.08j], [-0.14 + 0.03j, 0.02 - 0.09j]], dtype=complex)
    s1 = np.array([[-0.08 + 0.04j, 0.06 + 0.15j], [0.19 + 0.02j, 0.11 - 0.05j]], dtype=complex)
    assert np.linalg.norm(s0 @ s1 - s1 @ s0) > 0.001
    rhs = _TestRHS_s5(Qobj(H), [Qobj(c0)], [Qobj(s0), Qobj(s1)])
    solver = RouchonSODE(rhs, {'dt': 0.025, 'tol': 3e-10})
    expected_M, _, _ = _operator_arrays_s5(H, [c0], [s0, s1])
    np.testing.assert_allclose(solver.M(0.37).full(), expected_M, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(solver.cpcds[0](0.37).full(), s0 + s0.conj().T, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(solver.cpcds[1](0.37).full(), s1 + s1.conj().T, rtol=1e-12, atol=1e-13)
    assert solver.num_collapses == 2
    assert [len(row) for row in solver.scc] == [1, 2]
    np.testing.assert_allclose(solver.scc[0][0](0).full(), s0 @ s0, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(solver.scc[1][0](0).full(), s0 @ s1, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(solver.scc[1][1](0).full(), s1 @ s1, rtol=1e-12, atol=1e-13)
    assert solver.options['dt'] == pytest.approx(0.025)
    assert solver.options['tol'] == pytest.approx(3e-10)

def test_qsc_r2_ket_step_matches_independent_complex_two_channel_formula_s5_2():
    H = np.array([[0.37, -0.16 + 0.23j], [-0.16 - 0.23j, -0.29]], dtype=complex)
    s0 = np.array([[0.03 + 0.07j, 0.19 - 0.11j], [-0.08 + 0.05j, -0.02 + 0.04j]], dtype=complex)
    s1 = np.array([[-0.06 + 0.02j, 0.04 + 0.13j], [0.15 - 0.09j, 0.08 - 0.01j]], dtype=complex)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    dt = 0.017
    dW = np.array([0.041, -0.028])
    rhs = _TestRHS_s5(Qobj(H), sc_ops=[Qobj(s0), Qobj(s1)])
    solver = RouchonSODE(rhs, {'dt': dt, 'tol': 1e-12})
    solver.set_state(0.23, Qobj(psi).data, np.random.default_rng(42))
    actual_data = solver._step(0.23, solver.state, dt, dW)
    actual = actual_data.to_array().ravel()
    expected = _rouchon_ket_reference_s5(psi, H, [], [s0, s1], dt, dW)
    np.testing.assert_allclose(np.outer(actual, np.conj(actual)), np.outer(expected, np.conj(expected)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.vdot(actual, actual), 1.0, atol=1e-12)
    actual_y = 2 * np.imag(np.conj(actual[0]) * actual[1])
    expected_y = 2 * np.imag(np.conj(expected[0]) * expected[1])
    assert abs(actual_y) > 0.001
    np.testing.assert_allclose(actual_y, expected_y, rtol=1e-06, atol=1e-07)

def test_qsc_r2_density_step_and_integrate_match_positive_kraus_update_s5_3():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    H = np.array([[0.28, 0.21 - 0.14j], [0.21 + 0.14j, -0.33]], dtype=complex)
    c0 = np.array([[0.04 + 0.08j, -0.17 + 0.06j], [0.12 + 0.03j, -0.05 - 0.02j]], dtype=complex)
    s0 = np.array([[0.07 - 0.03j, 0.14 + 0.09j], [-0.11 + 0.05j, 0.02 + 0.06j]], dtype=complex)
    s1 = np.array([[-0.03 + 0.05j, 0.08 - 0.12j], [0.16 + 0.04j, 0.09 - 0.07j]], dtype=complex)
    dt = 0.125
    dW = np.array([0.037, -0.024])
    rhs = _TestRHS_s5(Qobj(H), c_ops=[Qobj(c0)], sc_ops=[Qobj(s0), Qobj(s1)], issuper=True)
    solver = RouchonSODE(rhs, {'dt': dt, 'tol': 1e-12})
    stacked_rho = stack_columns(Qobj(rho).data)
    solver.set_state(0.25, stacked_rho, np.random.default_rng(42))
    actual_direct_data = solver._step(0.25, unstack_columns(solver.state), dt, dW)
    actual_direct = actual_direct_data.to_array()
    expected = _rouchon_density_reference_s5(rho, H, [c0], [s0, s1], dt, dW)
    np.testing.assert_allclose(actual_direct, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(actual_direct, actual_direct.conj().T, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.trace(actual_direct), 1.0, atol=1e-12)
    assert np.linalg.eigvalsh(actual_direct).min() >= -1e-12
    assert abs(actual_direct[0, 1].imag) > 0.0001
    solver.set_state(0.25, stacked_rho, np.random.default_rng(42))
    fixed_noise = _FixedNoise_s5([dW])
    solver.wiener = fixed_noise
    returned_t, returned_state, returned_dW = solver.integrate(0.375, copy=False)
    assert returned_t == pytest.approx(0.375)
    assert returned_state is solver.state
    assert fixed_noise.calls == [(0.25, 1)]
    np.testing.assert_allclose(returned_dW, dW, atol=0)
    np.testing.assert_allclose(unstack_columns(returned_state).to_array(), expected, rtol=1e-11, atol=1e-12)
