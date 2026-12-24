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
from qutip.solver.sode.rouchon import RouchonSODE

def _make_solver(h, c_ops=(), sc_ops=(), *, density=False, dt=0.01):

    class RHS:

        def __init__(self):
            self.H = QobjEvo(Qobj(h))
            self.c_ops = [QobjEvo(Qobj(c)) for c in c_ops]
            self.sc_ops = [QobjEvo(Qobj(c)) for c in sc_ops]
            self.issuper = density
            self.feedback_calls = []

        def _register_feedback(self, wiener):
            self.feedback_calls.append(wiener)
    rhs = RHS()
    return (RouchonSODE(rhs, {'dt': dt}), rhs)

def _matrices():
    h = np.array([[0.37, 0.23 - 0.31j], [0.23 + 0.31j, -0.19]], dtype=complex)
    c0 = np.array([[0.13 + 0.09j, 0.42 - 0.17j], [-0.21 + 0.26j, -0.08 + 0.14j]], dtype=complex)
    c1 = np.array([[-0.11 + 0.16j, 0.19 + 0.28j], [0.33 - 0.12j, 0.07 - 0.23j]], dtype=complex)
    loss = np.array([[0.17 - 0.08j, -0.12 + 0.19j], [0.26 + 0.07j, -0.09 + 0.13j]], dtype=complex)
    return (h, c0, c1, loss)

def _reference_step_s2(state, h, sc_ops, c_ops, dt, dw, *, density):
    m = -1j * h - 0.5 * sum((c.conj().T @ c for c in (*sc_ops, *c_ops)), np.zeros_like(h))
    dy = np.array([np.trace((c + c.conj().T) @ state).real * dt + noise if density else np.vdot(state, (c + c.conj().T) @ state).real * dt + noise for c, noise in zip(sc_ops, dw)])
    k = np.eye(h.shape[0], dtype=complex) + dt * m
    for i, c in enumerate(sc_ops):
        k += dy[i] * c + 0.5 * (dy[i] ** 2 - dt) * (c @ c)
        for j in range(i):
            k += dy[i] * dy[j] * (c @ sc_ops[j])
    if density:
        out = k @ state @ k.conj().T
        out += dt * sum((c @ state @ c.conj().T for c in c_ops), np.zeros_like(state))
        return out / np.trace(out)
    out = k @ state
    return out / np.linalg.norm(out)

def test_qsc_noobs_r1_pure_density_and_ket_steps_agree_as_projectors_s2_1():
    h, c0, c1, _ = _matrices()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    dw = np.array([0.039, -0.061])
    ket_solver, _ = _make_solver(h, sc_ops=[c0, c1])
    dm_solver, _ = _make_solver(h, sc_ops=[c0, c1], density=True)
    ket_solver.set_state(0.0, Qobj(psi[:, None]).data, np.random.default_rng(42))
    dm_solver.set_state(0.0, stack_columns(Qobj(rho).data), np.random.default_rng(42))
    ket = ket_solver._step(0.0, Qobj(psi[:, None]).data, 0.01, dw).to_array()[:, 0]
    density = dm_solver._step(0.0, Qobj(rho).data, 0.01, dw).to_array()
    np.testing.assert_allclose(density, np.outer(ket, ket.conj()), rtol=1e-11, atol=1e-12)

def test_qsc_noobs_r1_integration_time_contracts_preserve_state_on_skip_s2_2():
    h, c0, _, _ = _matrices()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    solver, _ = _make_solver(h, sc_ops=[c0], dt=0.01)
    solver.set_state(0.125, Qobj(psi[:, None]).data, np.random.default_rng(42))
    with pytest.raises(ValueError, match='increasing times'):
        solver.integrate(0.124)
    with pytest.warns(RuntimeWarning, match='skipped'):
        time, state, dw = solver.integrate(0.128)
    np.testing.assert_allclose(time, 0.125, atol=1e-15)
    np.testing.assert_allclose(state.to_array()[:, 0], psi, atol=1e-12)
    np.testing.assert_array_equal(dw, np.zeros(1))
    with pytest.raises(NotImplementedError, match='not supported'):
        solver.reset(hard=True)

def test_qsc_noobs_r1_rejects_premade_liouvillian_s2_3():
    from qutip import liouvillian
    h, _, _, _ = _matrices()

    class RHS:
        H = QobjEvo(liouvillian(Qobj(h)))
        c_ops = []
        sc_ops = []
        issuper = True
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(RHS(), {'dt': 0.01})

# === Segment 3 ===
import numpy as np
from qutip import Qobj, QobjEvo, stack_columns, unstack_columns
from qutip.solver.sode.rouchon import RouchonSODE

def _make_solver_s3(h, c_ops=(), sc_ops=(), *, density=False, dt=0.01):

    class RHS:

        def __init__(self):
            self.H = QobjEvo(Qobj(h))
            self.c_ops = [QobjEvo(Qobj(c)) for c in c_ops]
            self.sc_ops = [QobjEvo(Qobj(c)) for c in sc_ops]
            self.issuper = density
            self.feedback_calls = []

        def _register_feedback(self, wiener):
            self.feedback_calls.append(wiener)
    rhs = RHS()
    return (RouchonSODE(rhs, {'dt': dt}), rhs)

def _matrices_s3():
    h = np.array([[0.37, 0.23 - 0.31j], [0.23 + 0.31j, -0.19]], dtype=complex)
    c0 = np.array([[0.13 + 0.09j, 0.42 - 0.17j], [-0.21 + 0.26j, -0.08 + 0.14j]], dtype=complex)
    c1 = np.array([[-0.11 + 0.16j, 0.19 + 0.28j], [0.33 - 0.12j, 0.07 - 0.23j]], dtype=complex)
    loss = np.array([[0.17 - 0.08j, -0.12 + 0.19j], [0.26 + 0.07j, -0.09 + 0.13j]], dtype=complex)
    return (h, c0, c1, loss)

def _reference_step_s3(state, h, sc_ops, c_ops, dt, dw, *, density):
    m = -1j * h - 0.5 * sum((c.conj().T @ c for c in (*sc_ops, *c_ops)), np.zeros_like(h))
    dy = np.array([np.trace((c + c.conj().T) @ state).real * dt + noise if density else np.vdot(state, (c + c.conj().T) @ state).real * dt + noise for c, noise in zip(sc_ops, dw)])
    k = np.eye(h.shape[0], dtype=complex) + dt * m
    for i, c in enumerate(sc_ops):
        k += dy[i] * c
        k += 0.5 * (dy[i] ** 2 - dt) * (c @ c)
        for j in range(i):
            k += dy[i] * dy[j] * (sc_ops[j] @ c)
    if density:
        out = k @ state @ k.conj().T
        out += dt * sum((c @ state @ c.conj().T for c in c_ops), np.zeros_like(state))
        return out / np.trace(out)
    out = k @ state
    return out / np.linalg.norm(out)

def test_qsc_noobs_r1_operator_construction_keeps_complex_ordered_products_s3_1():
    h, c0, c1, loss = _matrices_s3()
    solver, _ = _make_solver_s3(h, [loss], [c0, c1])
    expected_m = -1j * h - 0.5 * (loss.conj().T @ loss + c0.conj().T @ c0 + c1.conj().T @ c1)
    np.testing.assert_allclose(solver.M(0).full(), expected_m, atol=1e-12)
    np.testing.assert_allclose(solver.cpcds[0](0).full(), c0 + c0.conj().T, atol=1e-12)
    np.testing.assert_allclose(solver.cpcds[1](0).full(), c1 + c1.conj().T, atol=1e-12)
    np.testing.assert_allclose(solver.scc[0][0](0).full(), c0 @ c0, atol=1e-12)
    np.testing.assert_allclose(solver.scc[1][0](0).full(), c0 @ c1, atol=1e-12)
    np.testing.assert_allclose(solver.scc[1][1](0).full(), c1 @ c1, atol=1e-12)
    assert np.linalg.norm(c0 @ c1 - c1 @ c0) > 0.1

def test_qsc_noobs_r1_ket_step_matches_complex_two_channel_reference_s3_2():
    h, c0, c1, _ = _matrices_s3()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    dt = 0.01
    dw = np.array([0.071, -0.043])
    solver, rhs = _make_solver_s3(h, sc_ops=[c0, c1], dt=dt)
    solver.set_state(0.0, Qobj(psi[:, None]).data, np.random.default_rng(42))
    actual = solver._step(0.0, Qobj(psi[:, None]).data, dt, dw).to_array()[:, 0]
    expected = _reference_step_s3(psi, h, [c0, c1], [], dt, dw, density=False)
    np.testing.assert_allclose(np.outer(actual, np.conj(actual)), np.outer(expected, np.conj(expected)), rtol=1e-06, atol=1e-07)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    actual_y = np.vdot(actual, pauli_y @ actual).real
    expected_y = np.vdot(expected, pauli_y @ expected).real
    np.testing.assert_allclose(actual_y, expected_y, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.vdot(actual, actual).real, 1.0, atol=1e-12)
    assert rhs.feedback_calls == [solver.wiener]

def test_qsc_noobs_r1_density_step_includes_unobserved_jump_and_cross_terms_s3_3():
    h, c0, c1, loss = _matrices_s3()
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    dt = 0.01
    dw = np.array([-0.032, 0.057])
    solver, _ = _make_solver_s3(h, c_ops=[loss], sc_ops=[c0, c1], density=True, dt=dt)
    solver.set_state(0.0, stack_columns(Qobj(rho).data), np.random.default_rng(17))
    actual = solver._step(0.0, Qobj(rho).data, dt, dw).to_array()
    expected = _reference_step_s3(rho, h, [c0, c1], [loss], dt, dw, density=True)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(actual, actual.conj().T, atol=1e-12)
    np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
    assert np.linalg.eigvalsh(actual).min() >= -1e-12

def test_qsc_noobs_r1_integrate_single_step_matches_reported_wiener_increment_s3_4():
    h, c0, c1, loss = _matrices_s3()
    rng = np.random.default_rng(43)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    dt = 0.01
    solver, _ = _make_solver_s3(h, c_ops=[loss], sc_ops=[c0, c1], density=True, dt=dt)
    solver.set_state(0.0, stack_columns(Qobj(rho).data), np.random.default_rng(42))
    time, vectorized, dw = solver.integrate(dt)
    actual = unstack_columns(vectorized).to_array()
    expected = _reference_step_s3(rho, h, [c0, c1], [loss], dt, dw, density=True)
    np.testing.assert_allclose(time, dt, atol=1e-15)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(actual, actual.conj().T, atol=1e-12)
    np.testing.assert_allclose(np.trace(actual), 1.0, atol=1e-12)
    assert np.linalg.eigvalsh(actual).min() >= -1e-12

# === Segment 4 ===
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, stack_columns, unstack_columns
from qutip.solver.sode.rouchon import RouchonSODE, Wiener
RTOL = 1e-06
ATOL = 1e-07
DT = 0.01

def _operators():
    rng = np.random.default_rng(42)
    raw_h = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    h = 0.35 * (raw_h + raw_h.conj().T)
    sc_ops = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    c_ops = [0.2 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))]
    return (h, sc_ops, c_ops)

def _integrator(h, sc_ops, c_ops, *, density):
    rhs = SimpleNamespace(H=QobjEvo(Qobj(h)), sc_ops=[QobjEvo(Qobj(op)) for op in sc_ops], c_ops=[QobjEvo(Qobj(op)) for op in c_ops], issuper=density, _register_feedback=Mock())
    return (RouchonSODE(rhs, {'dt': DT, 'tol': 1e-07}), rhs)

def _initial_states():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rng = np.random.default_rng(117)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    return (psi, rho)

def _reference_step_s4(state, h, sc_ops, c_ops, dt, dw, *, density):
    identity = np.eye(h.shape[0], dtype=complex)
    loss = sum((op.conj().T @ op for op in sc_ops + c_ops), np.zeros_like(h))
    update = identity + dt * (-1j * h - 0.5 * loss)
    if density:
        dy = [np.trace((op + op.conj().T) @ state).real * dt + increment for op, increment in zip(sc_ops, dw)]
    else:
        dy = [np.vdot(state, (op + op.conj().T) @ state).real * dt + increment for op, increment in zip(sc_ops, dw)]
    for i, op in enumerate(sc_ops):
        update += dy[i] * op
        update += 0.5 * (dy[i] ** 2 - dt) * (op @ op)
        for j in range(i):
            update += dy[i] * dy[j] * (op @ sc_ops[j])
    if density:
        result = update @ state @ update.conj().T
        result += dt * sum((op @ state @ op.conj().T for op in c_ops), np.zeros_like(state))
        return result / np.trace(result)
    result = update @ state
    return result / np.linalg.norm(result)

def test_qsc_noobs_r2_rejects_premade_liouvillian_s4_1():
    from qutip import liouvillian
    h, _, _ = _operators()
    rhs = SimpleNamespace(H=QobjEvo(liouvillian(Qobj(h))), issuper=True, c_ops=[], sc_ops=[])
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {'dt': DT, 'tol': 1e-07})

# === Segment 5 ===
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, stack_columns, unstack_columns
from qutip.solver.sode.rouchon import RouchonSODE, Wiener
RTOL = 1e-06
ATOL = 1e-07
DT = 0.01

def _operators_s5():
    rng = np.random.default_rng(42)
    raw_h = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    h = 0.35 * (raw_h + raw_h.conj().T)
    sc_ops = [0.3 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    c_ops = [0.2 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))]
    return (h, sc_ops, c_ops)

def _integrator_s5(h, sc_ops, c_ops, *, density):
    rhs = SimpleNamespace(H=QobjEvo(Qobj(h)), sc_ops=[QobjEvo(Qobj(op)) for op in sc_ops], c_ops=[QobjEvo(Qobj(op)) for op in c_ops], issuper=density, _register_feedback=Mock())
    return (RouchonSODE(rhs, {'dt': DT, 'tol': 1e-07}), rhs)

def _initial_states_s5():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rng = np.random.default_rng(117)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    return (psi, rho)

def _reference_step_s5(state, h, sc_ops, c_ops, dt, dw, *, density):
    identity = np.eye(h.shape[0], dtype=complex)
    loss = sum((op.conj().T @ op for op in sc_ops + c_ops), np.zeros_like(h))
    update = identity + dt * (-1j * h - 0.5 * loss)
    if density:
        dy = [np.trace((op + op.conj().T) @ state).real * dt + increment for op, increment in zip(sc_ops, dw)]
    else:
        dy = [np.vdot(state, (op + op.conj().T) @ state).real * dt + increment for op, increment in zip(sc_ops, dw)]
    for i, op in enumerate(sc_ops):
        update += dy[i] * op
        update += 0.5 * (dy[i] ** 2 - dt) * (op @ op)
        for j in range(i):
            update += dy[i] * dy[j] * (sc_ops[j] @ op)
    if density:
        result = update @ state @ update.conj().T
        result += dt * sum((op @ state @ op.conj().T for op in c_ops), np.zeros_like(state))
        return result / np.trace(result)
    result = update @ state
    return result / np.linalg.norm(result)

def test_qsc_noobs_r2_operator_products_and_complex_measurement_quadrature_s5_1():
    h, sc_ops, c_ops = _operators_s5()
    solver, _ = _integrator_s5(h, sc_ops, c_ops, density=True)
    expected_m = -1j * h - 0.5 * sum((op.conj().T @ op for op in sc_ops + c_ops), np.zeros_like(h))
    np.testing.assert_allclose(solver.M(0).full(), expected_m, rtol=RTOL, atol=ATOL)
    assert solver.num_collapses == 2
    for i, op in enumerate(sc_ops):
        np.testing.assert_allclose(solver.cpcds[i](0).full(), op + op.conj().T, rtol=RTOL, atol=ATOL)
        for j in range(i + 1):
            np.testing.assert_allclose(solver.scc[i][j](0).full(), sc_ops[j] @ op, rtol=RTOL, atol=ATOL)
    assert np.linalg.norm(sc_ops[1] @ sc_ops[0] - sc_ops[0] @ sc_ops[1]) > 0.001
    assert abs(expected_m[0, 1].imag) > 0.001

def test_qsc_noobs_r2_pure_step_matches_independent_complex_matrix_formula_s5_2():
    h, sc_ops, _ = _operators_s5()
    psi, _ = _initial_states_s5()
    solver, rhs = _integrator_s5(h, sc_ops, [], density=False)
    solver.set_state(0.0, Qobj(psi).data, np.random.default_rng(42))
    assert isinstance(solver.wiener, Wiener)
    rhs._register_feedback.assert_called_once_with(solver.wiener)
    dw = np.array([0.037, -0.021])
    actual = solver._step(0.0, solver.state, DT, dw).to_array().ravel()
    expected = _reference_step_s5(psi, h, sc_ops, [], DT, dw, density=False)
    np.testing.assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(np.linalg.norm(actual), 1.0, rtol=RTOL, atol=ATOL)
    pauli_y = np.array([[0, -1j], [1j, 0]])
    np.testing.assert_allclose(np.vdot(actual, pauli_y @ actual), np.vdot(expected, pauli_y @ expected), rtol=RTOL, atol=ATOL)

def test_qsc_noobs_r2_density_step_includes_unobserved_jump_and_normalizes_s5_3():
    h, sc_ops, c_ops = _operators_s5()
    _, rho = _initial_states_s5()
    solver, _ = _integrator_s5(h, sc_ops, c_ops, density=True)
    solver.set_state(0.0, stack_columns(Qobj(rho).data), np.random.default_rng(42))
    dw = np.array([-0.029, 0.041])
    actual = solver._step(0.0, unstack_columns(solver.state), DT, dw).to_array()
    expected = _reference_step_s5(rho, h, sc_ops, c_ops, DT, dw, density=True)
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(actual, actual.conj().T, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(np.trace(actual), 1.0, rtol=RTOL, atol=ATOL)
    assert np.linalg.eigvalsh(actual).min() >= -ATOL
    assert abs(actual[0, 1].imag) > 0.0001
    without_jump = _reference_step_s5(rho, h, sc_ops, [], DT, dw, density=True)
    assert np.linalg.norm(actual - without_jump) > 1e-06

def test_qsc_noobs_r2_multistep_integration_noise_sum_and_time_boundaries_s5_4():
    h, sc_ops, c_ops = _operators_s5()
    _, rho = _initial_states_s5()
    solver, _ = _integrator_s5(h, sc_ops, c_ops, density=True)
    solver.set_state(0.0, stack_columns(Qobj(rho).data), np.random.default_rng(42))
    increments = np.array([[0.031, -0.014], [-0.022, 0.027]])
    fake_wiener = SimpleNamespace(dW=Mock(return_value=increments[:, None, :]))
    solver.wiener = fake_wiener
    with pytest.raises(ValueError, match='increasing times'):
        solver.integrate(-0.001)
    np.testing.assert_allclose(unstack_columns(solver.state).to_array(), rho, rtol=RTOL, atol=ATOL)
    with pytest.warns(RuntimeWarning, match='skipped'):
        skipped_t, skipped_state, skipped_noise = solver.integrate(0.0049)
    assert skipped_t == 0.0
    np.testing.assert_allclose(unstack_columns(skipped_state).to_array(), rho, rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(skipped_noise, np.zeros(2))
    fake_wiener.dW.assert_not_called()
    t, state, total_noise = solver.integrate(0.0151)
    fake_wiener.dW.assert_called_once_with(0.0, 2)
    np.testing.assert_allclose(t, 2 * DT, rtol=0, atol=1e-14)
    np.testing.assert_allclose(total_noise, increments.sum(axis=0), rtol=0, atol=1e-14)
    expected = rho
    for dw in increments:
        expected = _reference_step_s5(expected, h, sc_ops, c_ops, DT, dw, density=True)
    np.testing.assert_allclose(unstack_columns(state).to_array(), expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(unstack_columns(solver.state).to_array(), expected, rtol=RTOL, atol=ATOL)
    with pytest.raises(NotImplementedError, match='not supported'):
        solver.reset(hard=True)
