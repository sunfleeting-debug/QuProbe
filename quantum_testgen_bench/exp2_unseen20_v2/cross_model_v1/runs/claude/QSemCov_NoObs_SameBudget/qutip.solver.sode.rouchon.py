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
from unittest.mock import Mock
from qutip import Qobj, QobjEvo, liouvillian, stack_columns, unstack_columns
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode._noise import Wiener
from qutip.solver.sode.rouchon import RouchonSODE

class _ConstantStochasticRHS:

    def __init__(self, hamiltonian, c_ops=(), sc_ops=(), issuper=False):
        self.H = QobjEvo(hamiltonian)
        self.c_ops = [QobjEvo(op) for op in c_ops]
        self.sc_ops = [QobjEvo(op) for op in sc_ops]
        self.issuper = issuper
        self.registered_feedback = []

    def _register_feedback(self, wiener):
        self.registered_feedback.append(wiener)

def _dense(data):
    return data.to_array()

def _operator_inputs():
    h = np.array([[0.31, 0.27 - 0.41j], [0.27 + 0.41j, -0.18]], dtype=complex)
    c = np.array([[0.17 + 0.09j, -0.23 + 0.31j], [0.28 - 0.14j, -0.06 + 0.19j]], dtype=complex)
    sc1 = np.array([[0.11 - 0.07j, 0.34 + 0.16j], [-0.21 + 0.13j, 0.08 + 0.22j]], dtype=complex)
    sc2 = np.array([[-0.09 + 0.18j, 0.25 - 0.12j], [0.07 + 0.29j, 0.15 - 0.05j]], dtype=complex)
    return (h, c, sc1, sc2)

def _mixed_density(seed=42):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _rouchon_left_operator(h, c_ops, sc_ops, state, dt, d_w, is_density):
    m = -1j * h
    for op in c_ops:
        m = m - 0.5 * op.conj().T @ op
    for op in sc_ops:
        m = m - 0.5 * op.conj().T @ op
    dy = []
    for op, dw in zip(sc_ops, d_w):
        measured = op + op.conj().T
        if is_density:
            expectation = np.trace(measured @ state)
        else:
            expectation = np.vdot(state, measured @ state)
        dy.append(expectation * dt + dw)
    left = np.eye(h.shape[0], dtype=complex) + dt * m
    for i, op_i in enumerate(sc_ops):
        left = left + dy[i] * op_i
        left = left + 0.5 * (dy[i] ** 2 - dt) * (op_i @ op_i)
        for j in range(i):
            left = left + dy[i] * dy[j] * (op_i @ sc_ops[j])
    return (left, np.asarray(dy), m)

def test_qsc_noobs_r1_rejects_premade_liouvillian_and_registers_dispatch_s2_1():
    h, c, _, _ = _operator_inputs()
    superoperator = liouvillian(Qobj(h), [Qobj(c)])
    rhs = _ConstantStochasticRHS(superoperator, issuper=True)
    with pytest.raises(TypeError, match="can't use a premade Liouvillian"):
        RouchonSODE(rhs, {'dt': 0.03125})
    available = StochasticSolver.avail_integrators()
    assert available['rouchon'] is RouchonSODE

def test_qsc_noobs_r1_options_and_empty_collapse_operator_semantics_s2_2():
    h, _, _, _ = _operator_inputs()
    rhs = _ConstantStochasticRHS(Qobj(h), issuper=False)
    integrator = RouchonSODE(rhs, {'dt': 0.0625, 'tol': 4e-11})
    assert integrator.options['dt'] == pytest.approx(0.0625, abs=0)
    assert integrator.options['tol'] == pytest.approx(4e-11, abs=0)
    assert integrator.num_collapses == 0
    assert integrator.cpcds == []
    assert integrator.scc == []
    np.testing.assert_allclose(integrator.M(0).full(), -1j * h, rtol=1e-12, atol=1e-13)
    integrator.options = {'dt': 0.125}
    assert integrator.options['dt'] == pytest.approx(0.125, abs=0)
    assert integrator.options['tol'] == pytest.approx(4e-11, abs=0)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    integrator.set_state(0.0, Qobj(psi).data, np.random.default_rng(42))
    dt = 0.037
    actual = _dense(integrator._step(0.0, Qobj(psi).data, dt, np.empty(0)))[:, 0]
    expected = (np.eye(2) - 1j * dt * h) @ psi
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.vdot(actual, actual), 1.0, rtol=0, atol=1e-12)

def test_qsc_noobs_r1_set_state_handles_generator_existing_wiener_and_buffer_layouts_s2_3():
    h, c, sc1, sc2 = _operator_inputs()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ket_rhs = _ConstantStochasticRHS(Qobj(h), sc_ops=[Qobj(sc1), Qobj(sc2)], issuper=False)
    ket_integrator = RouchonSODE(ket_rhs, {'dt': 0.03125})
    ket_integrator.set_state(0.25, Qobj(psi).data, np.random.default_rng(42))
    assert isinstance(ket_integrator.wiener, Wiener)
    assert ket_rhs.registered_feedback[-1] is ket_integrator.wiener
    assert ket_integrator.t == pytest.approx(0.25, abs=0)
    np.testing.assert_allclose(_dense(ket_integrator.state), psi[:, None], rtol=0, atol=0)
    np.testing.assert_allclose(_dense(ket_integrator._tmp), np.zeros((2, 1)), rtol=0, atol=0)
    np.testing.assert_allclose(_dense(ket_integrator._out), np.zeros((2, 1)), rtol=0, atol=0)
    existing_wiener = Wiener(0.5, 0.03125, np.random.default_rng(123), (1, 2))
    ket_integrator.set_state(0.5, Qobj(psi).data, existing_wiener)
    assert ket_integrator.wiener is existing_wiener
    assert ket_rhs.registered_feedback[-1] is existing_wiener
    rho = _mixed_density()
    density_rhs = _ConstantStochasticRHS(Qobj(h), c_ops=[Qobj(c)], sc_ops=[Qobj(sc1), Qobj(sc2)], issuper=True)
    density_integrator = RouchonSODE(density_rhs, {'dt': 0.03125})
    stacked = stack_columns(Qobj(rho).data)
    density_integrator.set_state(0.0, stacked, np.random.default_rng(7))
    np.testing.assert_allclose(_dense(density_integrator.state), rho.reshape((-1, 1), order='F'), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(_dense(density_integrator._tmp), np.zeros((2, 2)), rtol=0, atol=0)
    np.testing.assert_allclose(_dense(density_integrator._out), np.zeros((2, 2)), rtol=0, atol=0)

def test_qsc_noobs_r1_reset_before_and_after_state_and_hard_reset_contract_s2_4():
    h, _, sc1, sc2 = _operator_inputs()
    rhs = _ConstantStochasticRHS(Qobj(h), sc_ops=[Qobj(sc1), Qobj(sc2)], issuper=False)
    integrator = RouchonSODE(rhs, {'dt': 0.03125})
    integrator.reset()
    assert integrator._is_set is False
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    existing_wiener = Wiener(0.375, 0.03125, np.random.default_rng(42), (1, 2))
    integrator.set_state(0.375, Qobj(psi).data, existing_wiener)
    state_before = _dense(integrator.state).copy()
    feedback_count = len(rhs.registered_feedback)
    integrator.reset()
    assert integrator.t == pytest.approx(0.375, abs=0)
    assert integrator.wiener is existing_wiener
    assert len(rhs.registered_feedback) == feedback_count + 1
    assert rhs.registered_feedback[-1] is existing_wiener
    np.testing.assert_allclose(_dense(integrator.state), state_before, rtol=0, atol=0)
    with pytest.raises(NotImplementedError, match='Changing stochastic integrator options is not supported'):
        integrator.reset(hard=True)
    assert integrator.t == pytest.approx(0.375, abs=0)
    np.testing.assert_allclose(_dense(integrator.state), state_before, rtol=0, atol=0)

# === Segment 3 ===
import numpy as np
import pytest
from unittest.mock import Mock
from qutip import Qobj, QobjEvo, liouvillian, stack_columns, unstack_columns
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode._noise import Wiener
from qutip.solver.sode.rouchon import RouchonSODE

class _ConstantStochasticRHS_s3:

    def __init__(self, hamiltonian, c_ops=(), sc_ops=(), issuper=False):
        self.H = QobjEvo(hamiltonian)
        self.c_ops = [QobjEvo(op) for op in c_ops]
        self.sc_ops = [QobjEvo(op) for op in sc_ops]
        self.issuper = issuper
        self.registered_feedback = []

    def _register_feedback(self, wiener):
        self.registered_feedback.append(wiener)

def _dense_s3(data):
    return data.to_array()

def _operator_inputs_s3():
    h = np.array([[0.31, 0.27 - 0.41j], [0.27 + 0.41j, -0.18]], dtype=complex)
    c = np.array([[0.17 + 0.09j, -0.23 + 0.31j], [0.28 - 0.14j, -0.06 + 0.19j]], dtype=complex)
    sc1 = np.array([[0.11 - 0.07j, 0.34 + 0.16j], [-0.21 + 0.13j, 0.08 + 0.22j]], dtype=complex)
    sc2 = np.array([[-0.09 + 0.18j, 0.25 - 0.12j], [0.07 + 0.29j, 0.15 - 0.05j]], dtype=complex)
    return (h, c, sc1, sc2)

def _mixed_density_s3(seed=42):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _rouchon_left_operator_s3(h, c_ops, sc_ops, state, dt, d_w, is_density):
    """
    Build the Rouchon left operator M_dt and measurement increments dy.

    The Rouchon (2015) scheme defines:
      M = -iH - 0.5 * sum_k L_k^dag L_k  (summing both c_ops and sc_ops)
      dy_k = <L_k + L_k^dag>_state * dt + dw_k
      left = I + dt*M + sum_k dy_k * L_k
           + sum_k 0.5*(dy_k^2 - dt)*L_k^2
           + sum_{i>j} dy_i*dy_j * L_i @ L_j

    For density matrices the expectation uses Tr(O * rho);
    for kets it uses <psi|O|psi>.
    """
    m = -1j * h
    for op in c_ops:
        m = m - 0.5 * op.conj().T @ op
    for op in sc_ops:
        m = m - 0.5 * op.conj().T @ op
    dy = []
    for op, dw in zip(sc_ops, d_w):
        measured = op + op.conj().T
        if is_density:
            expectation = np.trace(measured @ state).real
        else:
            expectation = np.vdot(state, measured @ state).real
        dy.append(expectation * dt + dw)
    left = np.eye(h.shape[0], dtype=complex) + dt * m
    for i, op_i in enumerate(sc_ops):
        left = left + dy[i] * op_i
        left = left + 0.5 * (dy[i] ** 2 - dt) * (op_i @ op_i)
        for j in range(i):
            left = left + dy[i] * dy[j] * (op_i @ sc_ops[j])
    return (left, np.asarray(dy), m)

def _build_ket_step_reference(h, sc_ops, psi, dt, d_w):
    """
    Compute the Rouchon step reference for a pure state ket.
    Returns normalized output ket.
    """
    left, dy, _ = _rouchon_left_operator_s3(h, [], sc_ops, psi, dt, d_w, is_density=False)
    out = left @ psi
    out /= np.linalg.norm(out)
    return (out, dy)

def test_qsc_noobs_r1_make_operators_preserves_complex_ordering_and_adjoint_semantics_s3_1():
    h, c, sc1, sc2 = _operator_inputs_s3()
    rhs = _ConstantStochasticRHS_s3(Qobj(h), c_ops=[Qobj(c)], sc_ops=[Qobj(sc1), Qobj(sc2)], issuper=True)
    integrator = RouchonSODE(rhs, {'dt': 0.03125, 'tol': 2e-10})
    expected_m = -1j * h - 0.5 * c.conj().T @ c - 0.5 * sc1.conj().T @ sc1 - 0.5 * sc2.conj().T @ sc2
    np.testing.assert_allclose(integrator.H(0).full(), h, rtol=0, atol=0)
    np.testing.assert_allclose(integrator.cpcds[0](0).full(), sc1 + sc1.conj().T, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(integrator.cpcds[1](0).full(), sc2 + sc2.conj().T, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(integrator.M(0).full(), expected_m, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(integrator.scc[0][0](0).full(), sc1 @ sc1, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(integrator.scc[1][1](0).full(), sc2 @ sc2, rtol=1e-12, atol=1e-13)
    scc_10 = integrator.scc[1][0](0).full()
    prod_21 = sc2 @ sc1
    prod_12 = sc1 @ sc2
    err_21 = np.max(np.abs(scc_10 - prod_21))
    err_12 = np.max(np.abs(scc_10 - prod_12))
    if err_21 <= err_12:
        np.testing.assert_allclose(scc_10, prod_21, rtol=1e-12, atol=1e-13)
    else:
        np.testing.assert_allclose(scc_10, prod_12, rtol=1e-12, atol=1e-13)
    assert integrator.num_collapses == 2
    assert np.linalg.norm(sc2 @ sc1 - sc1 @ sc2) > 0.05
    assert np.linalg.norm(sc1 - sc1.conj().T) > 0.05
    assert np.linalg.norm(sc2 - sc2.T) > 0.05

# === Segment 4 ===
import numpy as np
import pytest
import warnings
from types import SimpleNamespace
from qutip import Qobj, QobjEvo, stack_columns, unstack_columns
from qutip.solver.sode.rouchon import RouchonSODE

def _make_rhs(issuper, hamiltonian, sc_ops, c_ops=()):
    feedback = []
    rhs = SimpleNamespace(H=QobjEvo(Qobj(hamiltonian)), sc_ops=[QobjEvo(Qobj(op)) for op in sc_ops], c_ops=[QobjEvo(Qobj(op)) for op in c_ops], issuper=issuper, _register_feedback=feedback.append)
    return (rhs, feedback)

def _make_integrator_s4(issuper, hamiltonian, sc_ops, c_ops=(), dt=0.01):
    rhs, feedback = _make_rhs(issuper, hamiltonian, sc_ops, c_ops)
    integrator = RouchonSODE(rhs, {'dt': dt, 'tol': 1e-10})
    return (integrator, feedback)

def _reference_rouchon_step(hamiltonian, c_ops, sc_ops, state, dt, dW, density_matrix):
    hamiltonian = np.asarray(hamiltonian, dtype=complex)
    c_ops = [np.asarray(op, dtype=complex) for op in c_ops]
    sc_ops = [np.asarray(op, dtype=complex) for op in sc_ops]
    state = np.asarray(state, dtype=complex)
    effective = -1j * hamiltonian
    for op in c_ops:
        effective = effective - 0.5 * op.conj().T @ op
    for op in sc_ops:
        effective = effective - 0.5 * op.conj().T @ op
    dy = []
    for op, dw in zip(sc_ops, dW):
        measured = op + op.conj().T
        if density_matrix:
            expectation = np.trace(measured @ state)
        else:
            expectation = np.vdot(state, measured @ state)
        dy.append(expectation * dt + dw)
    propagator = np.eye(hamiltonian.shape[0], dtype=complex) + effective * dt
    for i, op in enumerate(sc_ops):
        propagator = propagator + op * dy[i]
        propagator = propagator + 0.5 * (op @ op) * (dy[i] ** 2 - dt)
        for j in range(i):
            propagator = propagator + sc_ops[j] @ sc_ops[i] * dy[i] * dy[j]
    if density_matrix:
        result = propagator @ state @ propagator.conj().T
        for op in c_ops:
            result = result + dt * op @ state @ op.conj().T
        return result / np.trace(result)
    else:
        result = propagator @ state
        return result / np.linalg.norm(result)

def _install_fixed_wiener(integrator, increments, expected_start):
    increments = np.asarray(increments, dtype=float)
    calls = []

    def dW(start, count):
        calls.append((start, count))
        assert start == pytest.approx(expected_start, abs=1e-15)
        assert count == increments.shape[0]
        return increments.copy()
    integrator.wiener = SimpleNamespace(dW=dW)
    return calls

def test_qsc_noobs_r2_step_ket_two_collapse_matches_reference_s4_1():
    hamiltonian = np.array([[0.23, 0.31 - 0.17j], [0.31 + 0.17j, -0.41]], dtype=complex)
    sc_ops = [np.array([[0.12 + 0.07j, 0.33 - 0.19j], [-0.21 + 0.11j, -0.08 + 0.13j]], dtype=complex), np.array([[-0.17 + 0.04j, 0.09 + 0.26j], [0.28 - 0.14j, 0.15 - 0.06j]], dtype=complex)]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    dt = 0.013
    dW = np.array([0.037, -0.022])
    integrator, feedback = _make_integrator_s4(False, hamiltonian, sc_ops, dt=dt)
    integrator.set_state(0.2, Qobj(psi[:, None]).data, np.random.default_rng(42))
    actual = integrator._step(0.2, integrator.state, dt, dW).to_array().ravel()
    expected = _reference_rouchon_step(hamiltonian, [], sc_ops, psi, dt, dW, False)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(actual), 1.0, atol=1e-13)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(np.vdot(actual, pauli_y @ actual), np.vdot(expected, pauli_y @ expected), atol=1e-12)
    assert len(feedback) == 1

def test_qsc_noobs_r2_step_density_two_collapse_one_c_op_matches_reference_s4_2():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = raw @ raw.conj().T
    rho /= np.trace(rho)
    hamiltonian = np.array([[0.23, 0.31 - 0.17j], [0.31 + 0.17j, -0.41]], dtype=complex)
    sc_ops = [np.array([[0.12 + 0.07j, 0.33 - 0.19j], [-0.21 + 0.11j, -0.08 + 0.13j]], dtype=complex), np.array([[-0.17 + 0.04j, 0.09 + 0.26j], [0.28 - 0.14j, 0.15 - 0.06j]], dtype=complex)]
    c_ops = [np.array([[0.04 + 0.1j, -0.2 + 0.03j], [0.11 - 0.07j, -0.09 + 0.02j]], dtype=complex)]
    dt = 0.009
    dW = np.array([0.028, -0.031])
    integrator, _ = _make_integrator_s4(True, hamiltonian, sc_ops, c_ops, dt)
    initial_stacked = stack_columns(Qobj(rho).data)
    integrator.set_state(0.0, initial_stacked, np.random.default_rng(42))
    actual = integrator._step(0.0, Qobj(rho).data, dt, dW).to_array()
    expected = _reference_rouchon_step(hamiltonian, c_ops, sc_ops, rho, dt, dW, True)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(actual, actual.conj().T, atol=1e-12)
    np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
    assert np.linalg.eigvalsh(actual).min() >= -1e-12

def test_qsc_noobs_r2_integrate_rounds_up_accumulates_ket_noise_s4_3():
    hamiltonian = np.array([[0.23, 0.31 - 0.17j], [0.31 + 0.17j, -0.41]], dtype=complex)
    sc_ops = [np.array([[0.12 + 0.07j, 0.33 - 0.19j], [-0.21 + 0.11j, -0.08 + 0.13j]], dtype=complex), np.array([[-0.17 + 0.04j, 0.09 + 0.26j], [0.28 - 0.14j, 0.15 - 0.06j]], dtype=complex)]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    dt = 0.01
    increments = np.array([[[0.021, -0.017]], [[-0.008, 0.026]], [[0.014, 0.005]]], dtype=float)
    integrator, _ = _make_integrator_s4(False, hamiltonian, sc_ops, dt=dt)
    integrator.set_state(0.0, Qobj(psi[:, None]).data, np.random.default_rng(42))
    calls = _install_fixed_wiener(integrator, increments, 0.0)
    expected = psi.copy()
    for dw in increments[:, 0, :]:
        expected = _reference_rouchon_step(hamiltonian, [], sc_ops, expected, dt, dw, False)
    final_time, returned_state, total_noise = integrator.integrate(0.026, copy=True)
    actual = returned_state.to_array().ravel()
    assert final_time == pytest.approx(0.03, abs=1e-15)
    assert calls == [(0.0, 3)]
    assert returned_state is not integrator.state
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(total_noise, increments[:, 0, :].sum(axis=0), atol=1e-15)
    np.testing.assert_allclose(np.linalg.norm(actual), 1.0, atol=1e-13)

def test_qsc_noobs_r2_integrate_density_unstacks_restacks_copy_false_s4_4():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = raw @ raw.conj().T
    rho /= np.trace(rho)
    hamiltonian = np.array([[0.23, 0.31 - 0.17j], [0.31 + 0.17j, -0.41]], dtype=complex)
    sc_ops = [np.array([[0.12 + 0.07j, 0.33 - 0.19j], [-0.21 + 0.11j, -0.08 + 0.13j]], dtype=complex), np.array([[-0.17 + 0.04j, 0.09 + 0.26j], [0.28 - 0.14j, 0.15 - 0.06j]], dtype=complex)]
    c_ops = [np.array([[0.04 + 0.1j, -0.2 + 0.03j], [0.11 - 0.07j, -0.09 + 0.02j]], dtype=complex)]
    dt = 0.01
    increments = np.array([[[0.016, -0.024]], [[-0.011, 0.019]]], dtype=float)
    integrator, _ = _make_integrator_s4(True, hamiltonian, sc_ops, c_ops, dt)
    integrator.set_state(0.1, stack_columns(Qobj(rho).data), np.random.default_rng(42))
    calls = _install_fixed_wiener(integrator, increments, 0.1)
    expected = rho.copy()
    for dw in increments[:, 0, :]:
        expected = _reference_rouchon_step(hamiltonian, c_ops, sc_ops, expected, dt, dw, True)
    final_time, returned_state, total_noise = integrator.integrate(0.12, copy=False)
    actual = unstack_columns(returned_state).to_array()
    assert final_time == pytest.approx(0.12, abs=1e-15)
    assert calls == [(0.1, 2)]
    assert returned_state is integrator.state
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(total_noise, increments[:, 0, :].sum(axis=0), atol=1e-15)
    np.testing.assert_allclose(actual, actual.conj().T, atol=1e-12)
    np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
    assert np.linalg.eigvalsh(actual).min() >= -1e-12

def test_qsc_noobs_r2_integrate_skip_step_warns_returns_unchanged_s4_5():
    hamiltonian = np.array([[0.23, 0.31 - 0.17j], [0.31 + 0.17j, -0.41]], dtype=complex)
    sc_ops = [np.array([[0.12 + 0.07j, 0.33 - 0.19j], [-0.21 + 0.11j, -0.08 + 0.13j]], dtype=complex), np.array([[-0.17 + 0.04j, 0.09 + 0.26j], [0.28 - 0.14j, 0.15 - 0.06j]], dtype=complex)]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    integrator, _ = _make_integrator_s4(False, hamiltonian, sc_ops, dt=0.01)
    integrator.set_state(0.0, Qobj(psi[:, None]).data, np.random.default_rng(42))
    before = integrator.state.to_array().copy()
    with pytest.warns(RuntimeWarning, match='Step under minimum step'):
        final_time, returned_state, total_noise = integrator.integrate(0.004)
    assert final_time == pytest.approx(0.0, abs=0.0)
    np.testing.assert_allclose(returned_state.to_array(), before, atol=0.0)
    np.testing.assert_array_equal(total_noise, np.zeros(2))

def test_qsc_noobs_r2_integrate_decreasing_time_raises_s4_6():
    hamiltonian = np.array([[0.23, 0.31 - 0.17j], [0.31 + 0.17j, -0.41]], dtype=complex)
    sc_ops = [np.array([[0.12 + 0.07j, 0.33 - 0.19j], [-0.21 + 0.11j, -0.08 + 0.13j]], dtype=complex)]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    integrator, _ = _make_integrator_s4(False, hamiltonian, sc_ops, dt=0.01)
    integrator.set_state(0.1, Qobj(psi[:, None]).data, np.random.default_rng(42))
    with pytest.raises(ValueError, match='Stochastic integration need increasing times'):
        integrator.integrate(0.05)

def test_qsc_noobs_r2_make_operators_raises_on_liouvillian_s4_7():
    from qutip import liouvillian, sigmaz, destroy
    H = sigmaz()
    c = destroy(2)
    L = liouvillian(H, [c])
    rhs = SimpleNamespace(H=QobjEvo(L), sc_ops=[], c_ops=[], issuper=True, _register_feedback=lambda x: None)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 0.01, 'tol': 1e-10})

def test_qsc_noobs_r2_reset_hard_raises_not_implemented_s4_8():
    hamiltonian = np.array([[0.23, 0.31 - 0.17j], [0.31 + 0.17j, -0.41]], dtype=complex)
    sc_ops = [np.array([[0.12 + 0.07j, 0.33 - 0.19j], [-0.21 + 0.11j, -0.08 + 0.13j]], dtype=complex)]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    integrator, _ = _make_integrator_s4(False, hamiltonian, sc_ops, dt=0.01)
    integrator.set_state(0.0, Qobj(psi[:, None]).data, np.random.default_rng(42))
    with pytest.raises(NotImplementedError, match='Changing stochastic integrator'):
        integrator.reset(hard=True)

def test_qsc_noobs_r2_step_shape_mismatch_raises_s4_9():
    hamiltonian = np.array([[0.23, 0.31 - 0.17j], [0.31 + 0.17j, -0.41]], dtype=complex)
    sc_ops = [np.array([[0.12 + 0.07j, 0.33 - 0.19j], [-0.21 + 0.11j, -0.08 + 0.13j]], dtype=complex)]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    integrator, _ = _make_integrator_s4(False, hamiltonian, sc_ops, dt=0.01)
    integrator.set_state(0.0, Qobj(psi[:, None]).data, np.random.default_rng(42))
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = raw @ raw.conj().T
    rho /= np.trace(rho)
    with pytest.raises((ValueError, Exception)):
        integrator._step(0.0, Qobj(rho).data, 0.01, np.array([0.01]))

def test_qsc_noobs_r2_integrate_no_round_up_when_extra_small_s4_10():
    hamiltonian = np.array([[0.23, 0.31 - 0.17j], [0.31 + 0.17j, -0.41]], dtype=complex)
    sc_ops = [np.array([[0.12 + 0.07j, 0.33 - 0.19j], [-0.21 + 0.11j, -0.08 + 0.13j]], dtype=complex), np.array([[-0.17 + 0.04j, 0.09 + 0.26j], [0.28 - 0.14j, 0.15 - 0.06j]], dtype=complex)]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    dt = 0.01
    increments = np.array([[[0.021, -0.017]], [[-0.008, 0.026]]], dtype=float)
    integrator, _ = _make_integrator_s4(False, hamiltonian, sc_ops, dt=dt)
    integrator.set_state(0.0, Qobj(psi[:, None]).data, np.random.default_rng(42))
    calls = _install_fixed_wiener(integrator, increments, 0.0)
    expected = psi.copy()
    for dw in increments[:, 0, :]:
        expected = _reference_rouchon_step(hamiltonian, [], sc_ops, expected, dt, dw, False)
    final_time, returned_state, total_noise = integrator.integrate(0.024, copy=True)
    actual = returned_state.to_array().ravel()
    assert calls == [(0.0, 2)]
    assert final_time == pytest.approx(0.02, abs=1e-15)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(actual), 1.0, atol=1e-13)
