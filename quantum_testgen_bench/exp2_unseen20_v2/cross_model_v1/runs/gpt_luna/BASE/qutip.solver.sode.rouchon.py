# === Segment 0 ===
import warnings
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, basis, destroy, ket2dm, liouvillian, qeye, sigmax, sigmay, sigmaz, stack_columns, tensor, unstack_columns
from qutip.solver.sode.rouchon import RouchonSODE, Wiener

def _rhs(H, c_ops=(), sc_ops=(), *, issuper=False):
    return SimpleNamespace(H=QobjEvo(H), c_ops=[QobjEvo(op) for op in c_ops], sc_ops=[QobjEvo(op) for op in sc_ops], issuper=issuper, _register_feedback=Mock())

def _reference_step(H, c_ops, sc_ops, state, dt, dW, *, density):
    """Independent NumPy construction of the Rouchon update."""
    H = np.asarray(H.full())
    c_ops = [np.asarray(op.full()) for op in c_ops]
    sc_ops = [np.asarray(op.full()) for op in sc_ops]
    state = np.asarray(state)
    dW = np.asarray(dW)
    identity = np.eye(H.shape[0], dtype=complex)
    M = -1j * H
    for op in c_ops + sc_ops:
        M -= 0.5 * op.conj().T @ op
    dy = np.array([np.vdot(state, (op + op.conj().T) @ state).real * dt + dw if not density else np.trace((op + op.conj().T) @ state).real * dt + dw for op, dw in zip(sc_ops, dW)])
    K = identity + dt * M
    for i, op in enumerate(sc_ops):
        K += dy[i] * op
        K += 0.5 * (dy[i] ** 2 - dt) * (op @ op)
        for j in range(i):
            K += dy[i] * dy[j] * (op @ sc_ops[j])
    if not density:
        updated = K @ state
        return updated / np.linalg.norm(updated)
    updated = K @ state @ K.conj().T
    for op in c_ops:
        updated += dt * op @ state @ op.conj().T
    return updated / np.trace(updated)

def test_set_state_accepts_generator_and_existing_wiener_and_resets_buffers_s0_1():
    rhs = _rhs(0.2 * sigmay(), sc_ops=[0.3 * sigmaz()])
    solver = RouchonSODE(rhs, {'dt': 0.01})
    psi = (basis(2, 0) + 0.4j * basis(2, 1)).unit()
    initial = psi.to('dense').data
    solver.set_state(0.125, initial, np.random.default_rng(42))
    t, state, wiener = solver.get_state()
    assert t == pytest.approx(0.125)
    np.testing.assert_allclose(state.to_array(), psi.full(), atol=1e-15)
    assert isinstance(wiener, Wiener)
    rhs._register_feedback.assert_called_once_with(wiener)
    np.testing.assert_array_equal(solver._tmp.to_array(), np.zeros((2, 1)))
    np.testing.assert_array_equal(solver._out.to_array(), np.zeros((2, 1)))
    solver.set_state(0.25, initial, wiener)
    assert solver.get_state()[0] == pytest.approx(0.25)
    assert solver.get_state()[2] is wiener
    assert rhs._register_feedback.call_count == 2
    np.testing.assert_allclose(solver.M(0).full(), -0.2j * sigmay().full() - 0.045 * np.eye(2), atol=1e-14)

def test_time_validation_skipped_steps_rounding_and_copy_semantics_s0_2():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    solver = RouchonSODE(_rhs(0.2 * sigmax(), sc_ops=[0.1 * sigmaz()]), {'dt': 0.01})
    solver.set_state(0, psi.to('dense').data, np.random.default_rng(42))
    original = solver.state
    calls = []

    def fixed_noise(t, count):
        calls.append((t, count))
        return np.full((count, 1, 1), 0.02)
    solver.wiener = SimpleNamespace(dW=fixed_noise)
    with pytest.raises(ValueError, match='increasing times'):
        solver.integrate(-0.001)
    with pytest.warns(RuntimeWarning, match='skipped'):
        t, state, noise = solver.integrate(0.004)
    assert t == 0
    assert state is original
    np.testing.assert_array_equal(state.to_array(), psi.full())
    np.testing.assert_array_equal(noise, [0])
    assert calls == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        t, state, noise = solver.integrate(0.014, copy=False)
    assert not caught
    assert calls == [(0, 1)]
    assert t == pytest.approx(0.01)
    assert state is solver.state
    np.testing.assert_allclose(noise, [0.02], atol=0)
    np.testing.assert_allclose(np.linalg.norm(state.to_array()), 1, atol=2e-14)
    t, copied, noise = solver.integrate(0.026)
    assert calls == [(0, 1), (0.01, 2)]
    assert t == pytest.approx(0.03)
    assert copied is not solver.state
    np.testing.assert_allclose(copied.to_array(), solver.state.to_array())
    np.testing.assert_allclose(noise, [0.04], atol=0)
    np.testing.assert_allclose(np.linalg.norm(copied.to_array()), 1, atol=2e-14)

def test_reset_preserves_time_state_and_wiener_but_hard_reset_is_rejected_s0_3():
    rhs = _rhs(0.14 * sigmax(), sc_ops=[0.2 * sigmaz()])
    solver = RouchonSODE(rhs, {'dt': 0.01})
    psi = (basis(2, 0) + 0.3j * basis(2, 1)).unit()
    solver.set_state(0, psi.to('dense').data, np.random.default_rng(42))
    solver.integrate(0.01)
    old_t, old_state, old_wiener = solver.get_state()
    old_array = old_state.to_array().copy()
    registrations = rhs._register_feedback.call_count
    solver.reset()
    new_t, new_state, new_wiener = solver.get_state()
    assert new_t == pytest.approx(old_t)
    np.testing.assert_allclose(new_state.to_array(), old_array, atol=0)
    assert new_wiener is old_wiener
    assert rhs._register_feedback.call_count == registrations + 1
    with pytest.raises(NotImplementedError, match='Changing stochastic'):
        solver.reset(hard=True)
    assert solver.get_state()[0] == pytest.approx(old_t)
    np.testing.assert_allclose(solver.get_state()[1].to_array(), old_array)

# === Segment 1 ===
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, basis, destroy, ket2dm, liouvillian, qeye, sigmax, sigmay, sigmaz, stack_columns, tensor, unstack_columns
from qutip.solver.sode.rouchon import RouchonSODE

def _rhs_s1(H, c_ops=(), sc_ops=(), *, issuper=False):
    return SimpleNamespace(H=QobjEvo(H), c_ops=[QobjEvo(op) for op in c_ops], sc_ops=[QobjEvo(op) for op in sc_ops], issuper=issuper, _register_feedback=Mock())

def _reference_step_s1(H, c_ops, sc_ops, state, dt, dW, *, density):
    """Construct the Rouchon update independently with NumPy."""
    H = np.asarray(H.full())
    c_ops = [np.asarray(op.full()) for op in c_ops]
    sc_ops = [np.asarray(op.full()) for op in sc_ops]
    state = np.asarray(state)
    dW = np.asarray(dW)
    M = -1j * H
    for op in c_ops + sc_ops:
        M -= 0.5 * op.conj().T @ op
    dy = np.array([(np.trace((op + op.conj().T) @ state).real if density else np.vdot(state, (op + op.conj().T) @ state).real) * dt + dw for op, dw in zip(sc_ops, dW)])
    K = np.eye(H.shape[0], dtype=complex) + dt * M
    for i, op in enumerate(sc_ops):
        K += dy[i] * op
        K += 0.5 * (dy[i] ** 2 - dt) * (op @ op)
        for j in range(i):
            K += dy[i] * dy[j] * (sc_ops[j] @ op)
    if not density:
        updated = K @ state
        return updated / np.linalg.norm(updated)
    updated = K @ state @ K.conj().T
    for op in c_ops:
        updated += dt * op @ state @ op.conj().T
    return updated / np.trace(updated)

def test_operator_construction_options_and_superoperator_rejection_s1_1():
    a = destroy(3)
    H = 0.37 * (a + a.dag()) + 0.19 * a.dag() * a
    c_ops = [0.21 * a]
    sc_ops = [0.3 * a + 0.04j * a.dag(), 0.17 * (a + a.dag())]
    solver = RouchonSODE(_rhs_s1(H, c_ops, sc_ops), {'dt': 0.01, 'unused': 123})
    assert solver.options['dt'] == pytest.approx(0.01)
    assert solver.options['tol'] == pytest.approx(RouchonSODE.integrator_options['tol'])
    assert 'unused' not in solver.options
    assert solver.num_collapses == 2
    np.testing.assert_allclose(solver.M(0).full(), -1j * H.full() - 0.5 * sum(((op.dag() * op).full() for op in c_ops + sc_ops)), atol=1e-14)
    for i, op in enumerate(sc_ops):
        np.testing.assert_allclose(solver.cpcds[i](0).full(), (op + op.dag()).full(), atol=1e-14)
        for j in range(i + 1):
            np.testing.assert_allclose(solver.scc[i][j](0).full(), (sc_ops[j] * op).full(), atol=1e-14)
    solver.options = {'dt': 0.02, 'tol': 2e-08}
    assert solver.options == {'dt': 0.02, 'tol': 2e-08}
    solver.options = {'dt': None, 'ignored': -1}
    assert solver.options == {'dt': 0.02, 'tol': 2e-08}
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(_rhs_s1(liouvillian(sigmax()), issuper=True), {})

def test_complex_composite_ket_step_matches_independent_two_channel_formula_s1_2():
    H = 0.27 * tensor(sigmay(), sigmax()) + 0.13 * tensor(sigmaz(), qeye(2))
    L0 = 0.31 * tensor(sigmax(), qeye(2))
    L1 = 0.19 * tensor(sigmaz(), sigmay())
    psi = Qobj(np.array([0.3 + 0.2j, -0.4j, 0.5 - 0.1j, -0.2 + 0.6j]), dims=[[2, 2], [1]]).unit()
    solver = RouchonSODE(_rhs_s1(H, sc_ops=[L0, L1]), {'dt': 0.01})
    solver.set_state(0, psi.to('dense').data, np.random.default_rng(42))
    dW = np.array([0.067, -0.043])
    actual = solver._step(0, solver.state, 0.01, dW).to_array()
    expected = _reference_step_s1(H, [], [L0, L1], psi.full(), 0.01, dW, density=False)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)
    np.testing.assert_allclose(np.vdot(actual, actual), 1, atol=2e-14)
    opposite = solver._step(0, solver.state, 0.01, np.array([dW[0], -dW[1]])).to_array()
    assert np.linalg.norm(actual - opposite) > 0.001

def test_mixed_density_step_includes_unobserved_collapse_and_stays_positive_s1_3():
    a = destroy(3)
    H = 0.23 * (a + a.dag()) + 0.11 * a.dag() * a
    C = 0.29 * a
    L0 = 0.24 * a + 0.06j * a.dag()
    L1 = 0.16 * (a + a.dag())
    phi = (basis(3, 0) + 0.4j * basis(3, 2)).unit()
    rho = 0.73 * ket2dm(phi) + 0.27 * ket2dm(basis(3, 1))
    solver = RouchonSODE(_rhs_s1(H, [C], [L0, L1], issuper=True), {'dt': 0.01})
    solver.set_state(0, stack_columns(rho.to('dense').data), np.random.default_rng(42))
    dW = np.array([0.031, -0.052])
    actual = solver._step(0, unstack_columns(solver.state), 0.01, dW).to_array()
    expected = _reference_step_s1(H, [C], [L0, L1], rho.full(), 0.01, dW, density=True)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)
    np.testing.assert_allclose(actual, actual.conj().T, atol=2e-14)
    np.testing.assert_allclose(np.trace(actual), 1, atol=2e-14)
    assert np.linalg.eigvalsh(actual).min() >= -2e-14
    without_unobserved_channel = _reference_step_s1(H, [], [L0, L1], rho.full(), 0.01, dW, density=True)
    assert np.linalg.norm(actual - without_unobserved_channel) > 1e-05

def test_zero_measured_channels_preserve_normalization_and_dissipative_term_s1_4():
    H = 0.4 * sigmax() + 0.13 * sigmaz()
    C = 0.35 * destroy(2)
    rho = 0.6 * ket2dm(basis(2, 1)) + 0.4 * ket2dm((basis(2, 0) + 1j * basis(2, 1)).unit())
    solver = RouchonSODE(_rhs_s1(H, [C], issuper=True), {'dt': 0.01})
    solver.set_state(0, stack_columns(rho.to('dense').data), np.random.default_rng(42))
    assert solver.num_collapses == 0
    actual = solver._step(0, unstack_columns(solver.state), 0.01, np.empty(0)).to_array()
    expected = _reference_step_s1(H, [C], [], rho.full(), 0.01, np.empty(0), density=True)
    np.testing.assert_allclose(actual, expected, atol=2e-14)
    assert np.linalg.eigvalsh(actual).min() >= -2e-14
    np.testing.assert_allclose(np.trace(actual), 1, atol=2e-14)

def test_integrate_multiple_density_steps_returns_stacked_state_and_noise_sum_s1_5():
    H = 0.18 * sigmay()
    C = 0.21 * destroy(2)
    L0, L1 = (0.24 * sigmaz(), 0.13 * sigmax())
    rho = 0.65 * ket2dm((basis(2, 0) + 0.7j * basis(2, 1)).unit()) + 0.35 * ket2dm(basis(2, 1))
    solver = RouchonSODE(_rhs_s1(H, [C], [L0, L1], issuper=True), {'dt': 0.01})
    solver.set_state(0, stack_columns(rho.to('dense').data), np.random.default_rng(42))
    increments = np.array([[0.03, -0.02], [-0.05, 0.04], [0.01, 0.06]])
    calls = []

    def fixed_noise(t, count):
        calls.append((t, count))
        return increments[:count, None, :]
    solver.wiener = SimpleNamespace(dW=fixed_noise)
    t, output, noise = solver.integrate(0.026)
    expected = rho.full()
    for dw in increments:
        expected = _reference_step_s1(H, [C], [L0, L1], expected, 0.01, dw, density=True)
    assert calls == [(0, 3)]
    assert t == pytest.approx(0.03)
    np.testing.assert_allclose(noise, increments.sum(axis=0), atol=0)
    np.testing.assert_allclose(unstack_columns(output).to_array(), expected, atol=3e-14)
    np.testing.assert_allclose(output.to_array(), stack_columns(Qobj(expected).data).to_array(), atol=3e-14)
    assert np.linalg.eigvalsh(expected).min() >= -2e-14
    np.testing.assert_allclose(np.trace(expected), 1, atol=2e-14)
    assert output is not solver.state
    t_again, same_state, _ = solver.get_state()
    assert t_again == pytest.approx(t)
    np.testing.assert_allclose(same_state.to_array(), output.to_array())
