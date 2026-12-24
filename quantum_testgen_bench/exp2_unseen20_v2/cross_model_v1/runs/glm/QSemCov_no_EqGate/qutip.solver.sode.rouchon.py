# === Segment 0 ===
import numpy as np
import pytest
from scipy.linalg import expm
import qutip.solver.sode.rouchon as rouchon_module
from qutip.solver.sode.rouchon import RouchonSODE
from qutip import Qobj, ket2dm, liouvillian, qeye, sigmax, sigmam, tensor

class _CompactRHS:
    """Small deterministic right-hand side implementing the solver interface."""

    def __init__(self, H, c_ops=None, sc_ops=None, issuper=False):
        self.H = H
        self.c_ops = list(c_ops) if c_ops is not None else []
        self.sc_ops = list(sc_ops) if sc_ops is not None else []
        self.issuper = issuper
        self.feedback = []

    def _register_feedback(self, wiener):
        self.feedback.append(wiener)

class _DeterministicWiener:
    """Wiener-process substitute with explicitly supplied increments."""

    def __init__(self, t, dt, generator, shape):
        self.t = t
        self.dt = dt
        self.generator = generator
        self.shape = tuple(shape)
        self.num_collapses = self.shape[1]
        self.dw_calls = []

    def dW(self, t, num_steps):
        self.dw_calls.append((t, num_steps))
        increments = np.asarray(self.generator(t, num_steps), dtype=float)
        if increments.ndim == 1:
            increments = np.tile(increments, (num_steps, 1))
        expected_shape = (num_steps, self.num_collapses)
        assert increments.shape == expected_shape
        return increments.reshape(num_steps, 1, self.num_collapses)

def _vector(qobj):
    return np.asarray(qobj.full(), dtype=complex).reshape(-1)

def _matrix(qobj):
    return np.asarray(qobj.full(), dtype=complex)

def _normalized_initial_state():
    psi = np.array([1.0, 1j, 2.0 - 1j, 0.5], dtype=complex)
    psi /= np.linalg.norm(psi)
    return psi

def test_premade_liouvillian_is_rejected_s0_1():
    rhs = _CompactRHS(liouvillian(sigmax()), c_ops=[], sc_ops=[], issuper=True)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 0.01})

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, ket2dm, liouvillian, qeye, sigmax, sigmam, tensor
from qutip.solver.sode.rouchon import RouchonSODE

class _CompactRHS_s1:
    """Minimal deterministic RHS exposing the attributes used by RouchonSODE."""

    def __init__(self, H, c_ops=None, sc_ops=None, issuper=False):
        self.H = H
        self.c_ops = list(c_ops) if c_ops is not None else []
        self.sc_ops = list(sc_ops) if sc_ops is not None else []
        self.issuper = issuper
        self.feedback = []

    def _register_feedback(self, wiener):
        self.feedback.append(wiener)

def _as_array(value):
    if hasattr(value, 'to_array'):
        return np.asarray(value.to_array())
    return np.asarray(value)

def _state_data(matrix):
    return Qobj(np.asarray(matrix, dtype=complex)).data

def _qobj_evo(operator):
    return QobjEvo([operator])

def test_rouchon_options_getter_and_setter_s1_1():
    rhs = _CompactRHS_s1(_qobj_evo(sigmax()))
    solver = RouchonSODE(rhs, options={})
    options = solver.options
    assert options is solver._options
    assert options['dt'] == pytest.approx(0.0001)
    assert options['tol'] == pytest.approx(1e-07)
    solver.options = {'dt': 0.025, 'tol': 1e-09}
    assert solver.options['dt'] == pytest.approx(0.025)
    assert solver.options['tol'] == pytest.approx(1e-09)

def test_make_operators_rejects_premade_liouvillian_s1_2():
    premade = liouvillian(None, [sigmam()])
    rhs = _CompactRHS_s1(_qobj_evo(premade), issuper=False)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, options={})

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, liouvillian
import qutip.solver.sode.rouchon as rouchon_module
from qutip.solver.sode.rouchon import RouchonSODE

class _DeterministicRHS:
    """Minimal stochastic RHS exposing the interface used by RouchonSODE."""

    def __init__(self, H, c_ops, sc_ops, issuper=False):
        self.H = H
        self.c_ops = list(c_ops)
        self.sc_ops = list(sc_ops)
        self.issuper = issuper
        self.registered_feedback = []

    def _register_feedback(self, wiener):
        self.registered_feedback.append(wiener)

class _DeterministicWiener_s2:
    """Wiener generator with deterministic, easily predicted increments."""

    def __init__(self, t, dt, generator, shape):
        self.t = t
        self.dt = dt
        self.generator = generator
        self.shape = tuple(shape)
        self.num_collapses = self.shape[-1]

    def dW(self, t, N):
        base = 0.001 * (1.0 + np.arange(np.prod(self.shape))).reshape(self.shape)
        return np.stack([base + 0.01 * i for i in range(N)], axis=0)

def _qevo_array(qobjevo, t=0.0):
    """Extract a NumPy array from a static QobjEvo across QuTiP versions."""
    value = qobjevo(t)
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=complex)
    if hasattr(value, 'to_array'):
        return np.asarray(value.to_array(), dtype=complex)
    full = value.full()
    if hasattr(full, 'to_array'):
        full = full.to_array()
    return np.asarray(full, dtype=complex)

def _data_array(data):
    """Extract a NumPy array from a QuTiP Data object."""
    if hasattr(data, 'to_array'):
        return np.asarray(data.to_array(), dtype=complex)
    if hasattr(data, 'full'):
        full = data.full()
        if hasattr(full, 'to_array'):
            full = full.to_array()
        return np.asarray(full, dtype=complex)
    return np.asarray(data, dtype=complex)

def _complex_operators():
    H_array = np.array([[0.3 + 0.2j, 0.4 - 0.1j], [0.4 + 0.1j, -0.2 + 0.1j]], dtype=complex)
    c_array = np.array([[0.2 + 0.3j, 0.5 - 0.2j], [-0.1 + 0.4j, 0.3 + 0.1j]], dtype=complex)
    s_array = np.array([[0.1 - 0.2j, 0.6 + 0.3j], [-0.4 - 0.1j, 0.2 + 0.5j]], dtype=complex)
    return (QobjEvo(Qobj(H_array)), QobjEvo(Qobj(c_array)), QobjEvo(Qobj(s_array)), H_array, c_array, s_array)

def _make_solver(issuper=False):
    H, c_op, s_op, _, _, _ = _complex_operators()
    rhs = _DeterministicRHS(H, [c_op], [s_op], issuper=issuper)
    solver = RouchonSODE(rhs, {'dt': 0.01, 'tol': 1e-08})
    return (solver, rhs)

def _state_data_s2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3.0)], dtype=complex)
    return Qobj(psi).data

def _reference_rouchon_steps(solver, dW_values):
    """Independent NumPy implementation of the Rouchon recursion."""
    state = _data_array(_state_data_s2())
    M = _qevo_array(solver.M)
    cpcds = [_qevo_array(op) for op in solver.cpcds]
    sc_ops = [_qevo_array(op) for op in solver.sc_ops]
    for dW in dW_values:
        dy = []
        for cp, dw in zip(cpcds, dW):
            dy.append(np.asarray(cp @ state).reshape(-1)[0] * 0.01 + dw)
        tmp = state + 0.01 * (M @ state)
        for i, sc_i in enumerate(sc_ops):
            tmp = tmp + dy[i] * (sc_i @ state)
            tmp = tmp + 0.5 * (dy[i] ** 2 - 0.01) * (sc_i @ sc_i @ state)
            for j in range(i):
                tmp = tmp + dy[i] * dy[j] * (sc_i @ sc_ops[j] @ state)
        state = tmp / np.linalg.norm(tmp)
    return state

def test_qsc_r2_make_operators_complex_adjoint_and_effective_generator_s2_1():
    solver, _ = _make_solver()
    _, _, _, H_array, c_array, s_array = _complex_operators()
    cpcds = [_qevo_array(op) for op in solver.cpcds]
    sc_ops = [_qevo_array(op) for op in solver.sc_ops]
    c_ops = [_qevo_array(op) for op in solver.c_ops]
    np.testing.assert_allclose(cpcds[0], s_array + s_array.conj().T, rtol=1e-06, atol=1e-07)
    expected_M = -1j * H_array - 0.5 * (c_ops[0].conj().T @ c_ops[0]) - 0.5 * (sc_ops[0].conj().T @ sc_ops[0])
    np.testing.assert_allclose(_qevo_array(solver.M), expected_M, rtol=1e-06, atol=1e-07)
    expected_scc = sc_ops[0] @ sc_ops[0]
    np.testing.assert_allclose(_qevo_array(solver.scc[0][0]), expected_scc, rtol=1e-06, atol=1e-07)
    assert solver.num_collapses == 1

def test_qsc_r2_premade_liouvillian_is_rejected_s2_2():
    H, _, _, _, _, _ = _complex_operators()
    rhs = _DeterministicRHS(QobjEvo(liouvillian(H)), [], [], issuper=False)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 0.01, 'tol': 1e-08})

def test_qsc_r2_set_state_registers_feedback_and_reinitializes_wiener_s2_3(monkeypatch):
    monkeypatch.setattr(rouchon_module, 'Wiener', _DeterministicWiener_s2)
    solver, rhs = _make_solver()
    state0 = _state_data_s2()
    generator = lambda t, dt: np.zeros(1)
    solver.set_state(0.0, state0, generator)
    assert solver.t == 0.0
    assert solver._is_set is True
    assert isinstance(solver.wiener, _DeterministicWiener_s2)
    assert solver.wiener.generator is generator
    assert solver.wiener.shape == (1, solver.num_collapses)
    assert rhs.registered_feedback == [solver.wiener]
    existing_wiener = solver.wiener
    solver.set_state(0.0, state0, existing_wiener)
    assert solver.wiener is existing_wiener

def test_qsc_r2_integrate_boundary_and_exception_contracts_s2_4(monkeypatch):
    monkeypatch.setattr(rouchon_module, 'Wiener', _DeterministicWiener_s2)
    solver, _ = _make_solver()
    state0 = _state_data_s2()
    solver.set_state(0.0, state0, lambda t, dt: np.zeros(1))
    with pytest.raises(ValueError, match='increasing times'):
        solver.integrate(-0.01)
    before = _data_array(solver.state)
    with pytest.warns(RuntimeWarning, match='Step under minimum step'):
        t_returned, state_returned, dW_returned = solver.integrate(0.004)
    assert t_returned == 0.0
    np.testing.assert_array_equal(_data_array(state_returned), before)
    np.testing.assert_array_equal(dW_returned, np.zeros(1))
    assert solver.t == 0.0
