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

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, stack_columns, unstack_columns
from qutip.solver.sode.rouchon import RouchonSODE, Wiener

def _problem():
    """Small, phase-rich system with noncommuting stochastic operators."""
    h = np.array([[0.31, 0.17 - 0.23j], [0.17 + 0.23j, -0.19]], dtype=complex)
    l0 = np.array([[0.12 + 0.07j, 0.26 - 0.11j], [-0.08 + 0.19j, -0.04 + 0.03j]], dtype=complex)
    l1 = np.array([[-0.09 + 0.13j, 0.07 + 0.21j], [0.18 - 0.06j, 0.05 - 0.1j]], dtype=complex)
    c = np.array([[0.03 + 0.08j, -0.14 + 0.09j], [0.22 + 0.04j, 0.11 - 0.02j]], dtype=complex)
    return (h, (l0, l1), c)

def _solver(h, ls, c_ops=(), *, density=False, dt=0.01):

    class RHS:
        pass
    rhs = RHS()
    rhs.H = QobjEvo(Qobj(h))
    rhs.sc_ops = [QobjEvo(Qobj(op)) for op in ls]
    rhs.c_ops = [QobjEvo(Qobj(op)) for op in c_ops]
    rhs.issuper = density
    rhs.feedback_registrations = []
    rhs._register_feedback = rhs.feedback_registrations.append
    return RouchonSODE(rhs, {'dt': dt})

def _kraus_increment(h, ls, rho, dt, dw, c_ops=()):
    identity = np.eye(h.shape[0], dtype=complex)
    m = -1j * h - 0.5 * sum((op.conj().T @ op for op in (*c_ops, *ls)), np.zeros_like(h))
    dy = np.array([np.trace((op + op.conj().T) @ rho).real * dt + noise for op, noise in zip(ls, dw)])
    k = identity + dt * m
    for i, op in enumerate(ls):
        k = k + dy[i] * op + 0.5 * (dy[i] ** 2 - dt) * (op @ op)
        for j in range(i):
            k = k + dy[i] * dy[j] * (op @ ls[j])
    return k

def test_qsc_r1_integrate_rounds_steps_and_returns_actual_wiener_sum_s2_1():
    h, ls, c = _problem()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rho = np.outer(psi, psi.conj())
    dt = 0.01
    solver = _solver(h, ls, (c,), density=True, dt=dt)
    solver.set_state(0.0, stack_columns(Qobj(rho).data), np.random.default_rng(42))
    increments = Wiener(0.0, dt, np.random.default_rng(42), (1, len(ls))).dW(0.0, 3)[:, 0, :]
    reference = rho.copy()
    for dw in increments:
        k = _kraus_increment(h, ls, reference, dt, dw, (c,))
        reference = k @ reference @ k.conj().T
        reference += dt * c @ (rho if reference is None else np.zeros_like(rho)) @ c.conj().T

# === Segment 3 ===
import numpy as np
from qutip import Qobj, QobjEvo, stack_columns, unstack_columns
from qutip.solver.sode.rouchon import RouchonSODE

def _problem_s3():
    """A phase-rich system with noncommuting stochastic operators."""
    h = np.array([[0.31, 0.17 - 0.23j], [0.17 + 0.23j, -0.19]], dtype=complex)
    l0 = np.array([[0.12 + 0.07j, 0.26 - 0.11j], [-0.08 + 0.19j, -0.04 + 0.03j]], dtype=complex)
    l1 = np.array([[-0.09 + 0.13j, 0.07 + 0.21j], [0.18 - 0.06j, 0.05 - 0.1j]], dtype=complex)
    c = np.array([[0.03 + 0.08j, -0.14 + 0.09j], [0.22 + 0.04j, 0.11 - 0.02j]], dtype=complex)
    return (h, (l0, l1), c)

def _solver_s3(h, ls, c_ops=(), *, density=False, dt=0.01):

    class RHS:
        pass
    rhs = RHS()
    rhs.H = QobjEvo(Qobj(h))
    rhs.sc_ops = [QobjEvo(Qobj(op)) for op in ls]
    rhs.c_ops = [QobjEvo(Qobj(op)) for op in c_ops]
    rhs.issuper = density
    rhs.feedback_registrations = []
    rhs._register_feedback = rhs.feedback_registrations.append
    return RouchonSODE(rhs, {'dt': dt})

def _kraus_increment_s3(h, ls, rho, dt, dw, c_ops=()):
    identity = np.eye(h.shape[0], dtype=complex)
    m = -1j * h - 0.5 * sum((op.conj().T @ op for op in (*c_ops, *ls)), np.zeros_like(h))
    dy = np.array([np.trace((op + op.conj().T) @ rho).real * dt + noise for op, noise in zip(ls, dw)])
    k = identity + dt * m
    for i, op in enumerate(ls):
        k += dy[i] * op + 0.5 * (dy[i] ** 2 - dt) * (op @ op)
        for j in range(i):
            k += dy[i] * dy[j] * (ls[j] @ op)
    return k

def test_qsc_r1_make_operators_preserves_complex_adjoint_and_order_s3_1():
    h, ls, c = _problem_s3()
    assert np.linalg.norm(ls[1] @ ls[0] - ls[0] @ ls[1]) > 0.01
    solver = _solver_s3(h, ls, (c,), density=True)
    expected_m = -1j * h - 0.5 * (c.conj().T @ c + ls[0].conj().T @ ls[0] + ls[1].conj().T @ ls[1])
    np.testing.assert_allclose(solver.M(0).full(), expected_m)
    for i, op in enumerate(ls):
        np.testing.assert_allclose(solver.cpcds[i](0).full(), op + op.conj().T)
        for j in range(i + 1):
            np.testing.assert_allclose(solver.scc[i][j](0).full(), ls[j] @ op)
    assert solver.num_collapses == 2

def test_qsc_r1_ket_step_matches_complex_stochastic_increment_s3_2():
    h, ls, _ = _problem_s3()
    solver = _solver_s3(h, ls)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    state = Qobj(psi[:, None]).data
    solver.set_state(0.0, state, np.random.default_rng(42))
    dt = 0.01
    dw = np.array([0.037, -0.021])
    rho = np.outer(psi, psi.conj())
    k = _kraus_increment_s3(h, ls, rho, dt, dw)
    reference = k @ psi
    reference /= np.linalg.norm(reference)
    actual = Qobj(solver._step(0.0, state, dt, dw)).full().ravel()
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(reference, reference.conj()), rtol=1e-06, atol=1e-07)
    y = np.array([[0, -1j], [1j, 0]])
    np.testing.assert_allclose(np.vdot(actual, y @ actual), np.vdot(reference, y @ reference), atol=1e-07)

def test_qsc_r1_density_step_includes_ordered_cross_terms_and_unobserved_jump_s3_3():
    h, ls, c = _problem_s3()
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    solver = _solver_s3(h, ls, (c,), density=True)
    solver.set_state(0.0, stack_columns(Qobj(rho).data), np.random.default_rng(42))
    dt = 0.01
    dw = np.array([0.043, -0.028])
    k = _kraus_increment_s3(h, ls, rho, dt, dw, (c,))
    reference = k @ rho @ k.conj().T + dt * c @ rho @ c.conj().T
    reference /= np.trace(reference)
    actual = Qobj(solver._step(0.0, unstack_columns(solver.state), dt, dw)).full()
    np.testing.assert_allclose(actual, reference, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual, actual.conj().T, atol=1e-07)
    np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-07)
    assert np.linalg.eigvalsh(actual).min() >= -1e-12
    assert abs(actual[0, 1].imag) > 1e-05

# === Segment 4 ===
import warnings
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, liouvillian, stack_columns, unstack_columns
from qutip.solver.sode.rouchon import RouchonSODE, Wiener

def _qsc_r2_problem(d=3, seed=42):
    rng = np.random.default_rng(seed)

    def matrix():
        return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    raw_h = matrix()
    h = 0.17 * (raw_h + raw_h.conj().T)
    c_ops = [0.13 * matrix(), 0.09 * matrix()]
    sc_ops = [0.23 * matrix(), 0.18 * matrix(), 0.11 * matrix()]
    phases = np.array([0.19, 0.82, -1.07, 1.63])[:d]
    psi = np.arange(1, d + 1) * np.exp(1j * phases)
    psi /= np.linalg.norm(psi)
    a = matrix()
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    return (h, c_ops, sc_ops, psi, rho)

def _qsc_r2_evo(op):
    if isinstance(op, QobjEvo):
        return op
    return QobjEvo(op if isinstance(op, Qobj) else Qobj(op))

def _qsc_r2_rhs(h, c_ops=(), sc_ops=(), *, density):
    return SimpleNamespace(H=_qsc_r2_evo(h), c_ops=[_qsc_r2_evo(op) for op in c_ops], sc_ops=[_qsc_r2_evo(op) for op in sc_ops], issuper=density, _register_feedback=Mock())

def _qsc_r2_reference_step(h, c_ops, sc_ops, state, dt, dw):
    """Independent dense construction of the Rouchon update operator."""
    is_ket = state.ndim == 1
    rho = np.outer(state, state.conj()) if is_ket else state
    dy = np.asarray(dw) + dt * np.array([np.trace((op + op.conj().T) @ rho).real for op in sc_ops])
    drift = -1j * h.copy()
    for op in list(c_ops) + list(sc_ops):
        drift -= 0.5 * (op.conj().T @ op)
    update = np.eye(h.shape[0], dtype=complex) + dt * drift
    for i, op in enumerate(sc_ops):
        update += dy[i] * op
        update += 0.5 * (dy[i] ** 2 - dt) * (op @ op)
        for j in range(i):
            update += dy[j] * dy[i] * (sc_ops[j] @ op)
    if is_ket:
        result = update @ state
        return result / np.linalg.norm(result)
    result = update @ state @ update.conj().T
    for op in c_ops:
        result += dt * (op @ state @ op.conj().T)
    return result / np.trace(result)

def _qsc_r2_assert_state(actual, expected, *, density):
    if density:
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(actual, actual.conj().T, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
        assert np.linalg.eigvalsh(actual).min() >= -1e-12
    else:
        actual = np.asarray(actual).ravel()
        expected = np.asarray(expected).ravel()
        np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(actual), 1.0, atol=1e-12)
        if actual.size == 2:
            y = np.array([[0, -1j], [1j, 0]])
            np.testing.assert_allclose(np.vdot(actual, y @ actual), np.vdot(expected, y @ expected), rtol=1e-10, atol=1e-12)

def test_qsc_r2_options_are_independent_and_preserve_defaults_s4_1():
    h, _, _, _, _ = _qsc_r2_problem(2)
    rhs = _qsc_r2_rhs(h, density=False)
    customized = RouchonSODE(rhs, {'dt': 0.03125, 'tol': 3e-08})
    default = RouchonSODE(rhs, {})
    assert customized.options == {'dt': 0.03125, 'tol': 3e-08}
    assert default.options == {'dt': 0.0001, 'tol': 1e-07}
    assert customized.options is not default.options
    customized.options = {'dt': 0.0625}
    assert customized.options == {'dt': 0.0625, 'tol': 3e-08}
    assert default.options == {'dt': 0.0001, 'tol': 1e-07}
    assert RouchonSODE.integrator_options == {'dt': 0.0001, 'tol': 1e-07}

def test_qsc_r2_rejects_premade_liouvillian_s4_2():
    h, c_ops, _, _, _ = _qsc_r2_problem(2)
    premade = liouvillian(Qobj(h), [Qobj(c_ops[0])])
    rhs = _qsc_r2_rhs(premade, density=True)
    with pytest.raises(TypeError, match="can't use a premade Liouvillian"):
        RouchonSODE(rhs, {'dt': 0.01})

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r2_step_matches_full_complex_reference_s4_3(density):
    h, c_ops, sc_ops, psi, rho = _qsc_r2_problem(3 if density else 2)
    c_ops = c_ops if density else []
    rhs = _qsc_r2_rhs(h, c_ops, sc_ops, density=density)
    integrator = RouchonSODE(rhs, {'dt': 0.017})
    initial = rho if density else psi
    data = Qobj(rho if density else psi[:, None]).data
    integrator.set_state(0.37, stack_columns(data) if density else data, np.random.default_rng(42))
    rhs._register_feedback.assert_called_once_with(integrator.wiener)
    assert integrator.num_collapses == 3
    assert np.linalg.norm(sc_ops[0] @ sc_ops[1] - sc_ops[1] @ sc_ops[0]) > 0.001
    state = unstack_columns(integrator.state) if density else integrator.state
    before = state.to_array().copy()
    dw = np.array([-0.08, 0.12, 0.045])
    expected = _qsc_r2_reference_step(h, c_ops, sc_ops, initial, 0.017, dw)
    actual = integrator._step(0.37, state, 0.017, dw).to_array()
    _qsc_r2_assert_state(actual, expected, density=density)
    np.testing.assert_array_equal(state.to_array(), before)

def test_qsc_r2_time_dependent_operators_and_step_at_nonzero_times_s4_4():
    h0, c_ops, sc_ops, _, rho = _qsc_r2_problem(3)
    h1, _, _, _, _ = _qsc_r2_problem(3, seed=71)
    h_coefficient = lambda t: 0.23 + 0.41 * t + 0.07 * t ** 2
    c_coefficients = [lambda t: (0.8 + 0.3 * t) * np.exp(0.41j * t), lambda t: 1.1 - 0.2j * t]
    s_coefficients = [lambda t: 0.9 + 0.2 * t, lambda t: np.exp(-0.37j * t), lambda t: (0.7 - 0.1 * t) * np.exp(0.29j * t)]
    h_evo = QobjEvo([Qobj(h0), [Qobj(h1), h_coefficient]])
    c_evos = [QobjEvo([[Qobj(op), coefficient]]) for op, coefficient in zip(c_ops, c_coefficients)]
    s_evos = [QobjEvo([[Qobj(op), coefficient]]) for op, coefficient in zip(sc_ops, s_coefficients)]
    rhs = _qsc_r2_rhs(h_evo, c_evos, s_evos, density=True)
    integrator = RouchonSODE(rhs, {'dt': 0.013})
    dw = np.array([0.09, -0.065, 0.035])
    for t in (0.0, 0.37, 0.91):
        integrator.set_state(t, stack_columns(Qobj(rho).data), np.random.default_rng(42))
        h = h0 + h_coefficient(t) * h1
        cs = [coefficient(t) * op for op, coefficient in zip(c_ops, c_coefficients)]
        ss = [coefficient(t) * op for op, coefficient in zip(sc_ops, s_coefficients)]
        drift = -1j * h
        for op in cs + ss:
            drift -= 0.5 * (op.conj().T @ op)
        np.testing.assert_allclose(integrator.H(t).full(), h, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(integrator.M(t).full(), drift, rtol=1e-11, atol=1e-12)
        for j, op in enumerate(ss):
            np.testing.assert_allclose(integrator.cpcds[j](t).full(), op + op.conj().T, rtol=1e-11, atol=1e-12)
            for i in range(j + 1):
                np.testing.assert_allclose(integrator.scc[j][i](t).full(), ss[i] @ ss[j], rtol=1e-11, atol=1e-12)
        actual = integrator._step(t, unstack_columns(integrator.state), 0.013, dw).to_array()
        expected = _qsc_r2_reference_step(h, cs, ss, rho, 0.013, dw)
        _qsc_r2_assert_state(actual, expected, density=True)
    assert rhs._register_feedback.call_count == 3

def test_qsc_r2_density_step_is_complex_basis_covariant_s4_5():
    h, c_ops, sc_ops, _, rho = _qsc_r2_problem(3)
    rng = np.random.default_rng(123)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    unitary = q * phases

    def rotate(op):
        return unitary @ op @ unitary.conj().T
    dt = 0.019
    dw = np.array([0.11, -0.07, 0.04])
    expected = _qsc_r2_reference_step(h, c_ops, sc_ops, rho, dt, dw)
    for transformed in (False, True):
        h_input = rotate(h) if transformed else h
        c_input = [rotate(op) for op in c_ops] if transformed else c_ops
        s_input = [rotate(op) for op in sc_ops] if transformed else sc_ops
        rho_input = rotate(rho) if transformed else rho
        rhs = _qsc_r2_rhs(h_input, c_input, s_input, density=True)
        integrator = RouchonSODE(rhs, {'dt': dt})
        integrator.set_state(0.25, stack_columns(Qobj(rho_input).data), np.random.default_rng(42))
        actual = integrator._step(0.25, unstack_columns(integrator.state), dt, dw).to_array()
        _qsc_r2_assert_state(actual, rotate(expected) if transformed else expected, density=True)

@pytest.mark.parametrize('copy', [False, True])
@pytest.mark.parametrize('fraction, steps, skipped', [(0.0, 0, True), (0.25, 0, True), (0.5, 0, False), (0.75, 1, False), (1.0, 1, False), (1.5, 1, False), (1.75, 2, False), (2.5, 2, False)])
def test_qsc_r2_integrate_rounding_noise_and_copy_contract_s4_6(fraction, steps, skipped, copy):
    h, c_ops, sc_ops, _, rho = _qsc_r2_problem(2)
    t0, dt = (0.125, 0.03125)
    rhs = _qsc_r2_rhs(h, c_ops, sc_ops, density=True)
    integrator = RouchonSODE(rhs, {'dt': dt})
    noise = Wiener(t0, dt, np.random.default_rng(42), (1, len(sc_ops)))
    integrator.set_state(t0, stack_columns(Qobj(rho).data), noise)
    assert integrator.wiener is noise
    rhs._register_feedback.assert_called_once_with(noise)
    reference_noise = Wiener(t0, dt, np.random.default_rng(42), (1, len(sc_ops)))
    increments = reference_noise.dW(t0, steps)[:, 0, :]
    expected = rho.copy()
    for dw in increments:
        expected = _qsc_r2_reference_step(h, c_ops, sc_ops, expected, dt, dw)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        actual_t, actual_state, actual_dw = integrator.integrate(t0 + fraction * dt, copy=copy)
    expected_warnings = [(RuntimeWarning, f'Step under minimum step ({dt}), skipped.')] if skipped else []
    assert [(item.category, str(item.message)) for item in caught] == expected_warnings
    assert actual_t == t0 + steps * dt
    assert integrator.t == actual_t
    np.testing.assert_array_equal(actual_dw, increments.sum(axis=0))
    _qsc_r2_assert_state(unstack_columns(actual_state).to_array(), expected, density=True)
    if skipped or not copy:
        assert actual_state is integrator.state
    else:
        assert actual_state is not integrator.state
        np.testing.assert_array_equal(actual_state.to_array(), integrator.state.to_array())

def test_qsc_r2_pure_and_density_trajectories_agree_s4_7():
    h, _, sc_ops, psi, _ = _qsc_r2_problem(2)
    rho = np.outer(psi, psi.conj())
    t0, dt = (0.25, 0.015625)
    ket_integrator = RouchonSODE(_qsc_r2_rhs(h, sc_ops=sc_ops, density=False), {'dt': dt})
    density_integrator = RouchonSODE(_qsc_r2_rhs(h, sc_ops=sc_ops, density=True), {'dt': dt})
    ket_integrator.set_state(t0, Qobj(psi[:, None]).data, np.random.default_rng(42))
    density_integrator.set_state(t0, stack_columns(Qobj(rho).data), np.random.default_rng(42))
    reference_noise = Wiener(t0, dt, np.random.default_rng(42), (1, len(sc_ops)))
    increments = reference_noise.dW(t0, 4)[:, 0, :]
    expected = psi.copy()
    for index, dw in enumerate(increments):
        expected = _qsc_r2_reference_step(h, [], sc_ops, expected, dt, dw)
        target = t0 + (index + 1) * dt
        ket_t, ket_data, ket_dw = ket_integrator.integrate(target)
        rho_t, rho_data, rho_dw = density_integrator.integrate(target)
        assert ket_t == rho_t == target
        np.testing.assert_array_equal(ket_dw, dw)
        np.testing.assert_array_equal(rho_dw, dw)
        _qsc_r2_assert_state(ket_data.to_array(), expected, density=False)
        actual_rho = unstack_columns(rho_data).to_array()
        expected_rho = np.outer(expected, expected.conj())
        _qsc_r2_assert_state(actual_rho, expected_rho, density=True)
        actual_ket = ket_data.to_array().ravel()
        np.testing.assert_allclose(actual_rho, np.outer(actual_ket, actual_ket.conj()), rtol=1e-10, atol=1e-12)

def test_qsc_r2_hamiltonian_only_matches_normalized_euler_power_s4_8():
    h, _, _, psi, _ = _qsc_r2_problem(2)
    t0, dt, steps = (0.25, 0.015625, 4)
    integrator = RouchonSODE(_qsc_r2_rhs(h, density=False), {'dt': dt})
    integrator.set_state(t0, Qobj(psi[:, None]).data, np.random.default_rng(42))
    actual_t, actual_state, actual_dw = integrator.integrate(t0 + steps * dt)
    expected = np.linalg.matrix_power(np.eye(2, dtype=complex) - 1j * dt * h, steps) @ psi
    expected /= np.linalg.norm(expected)
    assert actual_t == t0 + steps * dt
    np.testing.assert_array_equal(actual_dw, np.empty(0))
    _qsc_r2_assert_state(actual_state.to_array(), expected, density=False)

def test_qsc_r2_reset_preserves_progress_and_noise_and_rejects_hard_reset_s4_9():
    h, c_ops, sc_ops, _, rho = _qsc_r2_problem(3)
    t0, dt = (0.125, 0.03125)
    rhs = _qsc_r2_rhs(h, c_ops, sc_ops, density=True)
    integrator = RouchonSODE(rhs, {'dt': dt})
    integrator.set_state(t0, stack_columns(Qobj(rho).data), np.random.default_rng(39))
    original_wiener = integrator.wiener
    reference_noise = Wiener(t0, dt, np.random.default_rng(39), (1, len(sc_ops)))
    increments = reference_noise.dW(t0, 4)[:, 0, :]
    expected = rho.copy()
    for dw in increments[:2]:
        expected = _qsc_r2_reference_step(h, c_ops, sc_ops, expected, dt, dw)
    current_t, current_state, current_dw = integrator.integrate(t0 + 2 * dt)
    _qsc_r2_assert_state(unstack_columns(current_state).to_array(), expected, density=True)
    np.testing.assert_array_equal(current_dw, increments[:2].sum(axis=0))
    snapshot = integrator.state.to_array().copy()
    integrator.reset()
    assert integrator.t == current_t == t0 + 2 * dt
    assert integrator.wiener is original_wiener
    assert rhs._register_feedback.call_count == 2
    rhs._register_feedback.assert_called_with(original_wiener)
    np.testing.assert_array_equal(integrator.state.to_array(), snapshot)
    for dw in increments[2:]:
        expected = _qsc_r2_reference_step(h, c_ops, sc_ops, expected, dt, dw)
    final_t, final_state, final_dw = integrator.integrate(t0 + 4 * dt)
    assert final_t == t0 + 4 * dt
    np.testing.assert_array_equal(final_dw, increments[2:].sum(axis=0))
    _qsc_r2_assert_state(unstack_columns(final_state).to_array(), expected, density=True)
    snapshot = integrator.state.to_array().copy()
    with pytest.raises(NotImplementedError, match='Changing stochastic integrator options is not supported'):
        integrator.reset(hard=True)
    assert integrator.t == final_t
    assert integrator.wiener is original_wiener
    assert rhs._register_feedback.call_count == 2
    np.testing.assert_array_equal(integrator.state.to_array(), snapshot)

def test_qsc_r2_decreasing_time_is_rejected_without_changing_state_s4_10():
    h, _, sc_ops, psi, _ = _qsc_r2_problem(2)
    t0, dt = (0.25, 0.015625)
    integrator = RouchonSODE(_qsc_r2_rhs(h, sc_ops=sc_ops, density=False), {'dt': dt})
    integrator.set_state(t0, Qobj(psi[:, None]).data, np.random.default_rng(42))
    original_state = integrator.state
    snapshot = original_state.to_array().copy()
    with pytest.raises(ValueError, match='Stochastic integration need increasing times'):
        integrator.integrate(t0 - dt)
    assert integrator.t == t0
    assert integrator.state is original_state
    np.testing.assert_array_equal(integrator.state.to_array(), snapshot)
    reference_noise = Wiener(t0, dt, np.random.default_rng(42), (1, len(sc_ops)))
    dw = reference_noise.dW(t0, 1)[0, 0, :]
    expected = _qsc_r2_reference_step(h, [], sc_ops, psi, dt, dw)
    actual_t, actual_state, actual_dw = integrator.integrate(t0 + dt)
    assert actual_t == t0 + dt
    np.testing.assert_array_equal(actual_dw, dw)
    _qsc_r2_assert_state(actual_state.to_array(), expected, density=False)
