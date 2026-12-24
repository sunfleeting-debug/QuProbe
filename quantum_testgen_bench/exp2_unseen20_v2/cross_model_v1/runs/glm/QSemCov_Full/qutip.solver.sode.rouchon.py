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
from qutip import Qobj, QobjEvo, ket2dm
import qutip.solver.sode.rouchon as rouchon_module
from qutip.solver.sode.rouchon import RouchonSODE

def _matrix_at(operator, t=0.0):
    """Return a dense complex NumPy representation of a Qobj or QobjEvo."""
    value = operator(t) if callable(operator) else operator
    if hasattr(value, 'full'):
        return np.asarray(value.full(), dtype=complex)
    data = value.data
    if hasattr(data, 'to_array'):
        return np.asarray(data.to_array(), dtype=complex)
    return np.asarray(data, dtype=complex)

def _complex_rhs():
    rng = np.random.default_rng(42)
    h_matrix = np.array([[0.2 + 0.3j, -0.4 + 0.7j], [0.5 - 0.6j, 0.1 + 0.2j]], dtype=complex)
    c_matrix = np.array([[0.3 + 0.1j, 0.2 - 0.4j], [0.5 + 0.2j, -0.1 + 0.3j]], dtype=complex)
    s1_matrix = np.array([[0.1 - 0.2j, 0.6 + 0.3j], [0.2 + 0.5j, -0.4 + 0.1j]], dtype=complex)
    s2_matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    h = QobjEvo(Qobj(h_matrix))
    c_ops = [QobjEvo(Qobj(c_matrix))]
    sc_ops = [QobjEvo(Qobj(s1_matrix)), QobjEvo(Qobj(s2_matrix))]
    rhs = QobjEvo(h, c_ops=c_ops, sc_ops=sc_ops)
    return (rhs, h_matrix, c_matrix, s1_matrix, s2_matrix)

class _FeedbackRHS:

    def __init__(self):
        self._h, self._c, self._s1, self._s2 = _complex_rhs()
        self.H = self._h
        self.issuper = False
        self.c_ops = [self._c]
        self.sc_ops = [self._s1, self._s2]
        self.feedback = None

    def _register_feedback(self, feedback):
        self.feedback = feedback

class _SuperCallable:
    issuper = True

    def __call__(self, t):
        raise AssertionError('The superoperator check must happen before evaluation')

class _SuperRHS:

    def __init__(self):
        self.H = _SuperCallable()
        self.issuper = True
        self.c_ops = []
        self.sc_ops = []

    def _register_feedback(self, feedback):
        self.feedback = feedback

def test_qsc_r1_premade_liouvillian_is_rejected_s2_1():
    with pytest.raises(TypeError, match="can't use a premade Liouvillian"):
        RouchonSODE(_SuperRHS(), options={'dt': 0.001, 'tol': 1e-09})

def test_qsc_r1_module_exports_only_public_rouchon_solver_s2_2():
    assert rouchon_module.__all__ == ['RouchonSODE']
    assert rouchon_module.RouchonSODE is RouchonSODE

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, ket2dm
from qutip.solver.sode.rouchon import RouchonSODE

def _matrix_at_s3(operator, t=0.0):
    """Return a dense complex NumPy representation of a Qobj or QobjEvo."""
    value = operator(t) if callable(operator) else operator
    if hasattr(value, 'full'):
        return np.asarray(value.full(), dtype=complex)
    data = value.data
    if hasattr(data, 'to_array'):
        return np.asarray(data.to_array(), dtype=complex)
    return np.asarray(data, dtype=complex)

def _operator_rhs(h_matrix, c_matrix, s1_matrix, s2_matrix):
    """Build the right-hand-side interface expected by RouchonSODE."""
    rhs = type('_OperatorRHS', (), {})()
    rhs.H = QobjEvo(Qobj(h_matrix))
    rhs.issuper = False
    rhs.c_ops = [QobjEvo(Qobj(c_matrix))]
    rhs.sc_ops = [QobjEvo(Qobj(s1_matrix)), QobjEvo(Qobj(s2_matrix))]
    rhs.feedback = None

    def _register_feedback(feedback):
        rhs.feedback = feedback
    rhs._register_feedback = _register_feedback
    return rhs

def _complex_rhs_s3():
    rng = np.random.default_rng(42)
    h_matrix = np.array([[0.2 + 0.3j, -0.4 + 0.7j], [0.5 - 0.6j, 0.1 + 0.2j]], dtype=complex)
    c_matrix = np.array([[0.3 + 0.1j, 0.2 - 0.4j], [0.5 + 0.2j, -0.1 + 0.3j]], dtype=complex)
    s1_matrix = np.array([[0.1 - 0.2j, 0.6 + 0.3j], [0.2 + 0.5j, -0.4 + 0.1j]], dtype=complex)
    s2_matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rhs = _operator_rhs(h_matrix, c_matrix, s1_matrix, s2_matrix)
    return (rhs, h_matrix, c_matrix, s1_matrix, s2_matrix)

class _FeedbackRHS_s3:

    def __init__(self):
        self._h, self._c, self._s1, self._s2 = _complex_rhs_s3()
        self.H = self._h
        self.issuper = False
        self.c_ops = [self._c]
        self.sc_ops = [self._s1, self._s2]
        self.feedback = None

    def _register_feedback(self, feedback):
        self.feedback = feedback

class _SuperCallable_s3:
    issuper = True

    def __call__(self, t):
        raise AssertionError('The superoperator check must happen before evaluation')

class _SuperRHS_s3:

    def __init__(self):
        self.H = _SuperCallable_s3()
        self.issuper = True
        self.c_ops = []
        self.sc_ops = []

    def _register_feedback(self, feedback):
        self.feedback = feedback

def test_qsc_r1_make_operators_uses_complex_adjoint_for_sc_cpcds_s3_1():
    rhs, _, _, s1_matrix, s2_matrix = _complex_rhs_s3()
    solver = RouchonSODE(rhs, options={'dt': 0.001, 'tol': 1e-09})
    expected = [s1_matrix + s1_matrix.conj().T, s2_matrix + s2_matrix.conj().T]
    assert len(solver.cpcds) == 2
    for actual, reference in zip(solver.cpcds, expected):
        np.testing.assert_allclose(_matrix_at_s3(actual), reference, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_matrix_at_s3(solver.cpcds[0]), expected[0], rtol=1e-06, atol=1e-07)
    assert not np.allclose(expected[0], s1_matrix)

def test_qsc_r1_options_defaults_and_overrides_are_exact_s3_2():
    rhs, *_ = _complex_rhs_s3()
    solver = RouchonSODE(rhs, options={'dt': 0.001, 'tol': 1e-09})
    assert solver.options['dt'] == 0.001
    assert solver.options['tol'] == 1e-09
    solver.options = {'dt': 0.0025, 'tol': 1e-10}
    assert solver.options['dt'] == 0.0025
    assert solver.options['tol'] == 1e-10

# === Segment 4 ===
import numpy as np
import pytest
from scipy.linalg import expm
import qutip.solver.sode.rouchon as rouchon_module
from qutip.solver.sode.rouchon import RouchonSODE
from qutip import Qobj, QobjEvo

class _RecordingRHS:
    """Minimal RHS implementing the interface consumed by RouchonSODE."""

    def __init__(self, H, c_ops=None, sc_ops=None, issuper=False):
        self.H = QobjEvo([[H, 1.0]])
        self.c_ops = list(c_ops or [])
        self.sc_ops = list(sc_ops or [])
        self.issuper = issuper
        self.feedback = []

    def _register_feedback(self, wiener):
        self.feedback.append(wiener)

class _ScriptedWiener(rouchon_module.Wiener):
    """Wiener process with deterministic increments, without calling Wiener.__init__."""

    def __init__(self, increments=(0.0,)):
        self.increments = np.asarray(increments, dtype=float)
        self.shape = (1, len(self.increments))

    def dW(self, t, N):
        return np.broadcast_to(self.increments.reshape(1, 1, -1), (N, 1, len(self.increments))).copy()

class _GeneratorWiener:
    """Replacement for the module Wiener constructor used to exercise the generator path."""

    def __init__(self, t, dt, generator, shape):
        self.t = t
        self.dt = dt
        self.generator = generator
        self.shape = shape

    def dW(self, t, N):
        return np.zeros((N,) + tuple(self.shape), dtype=float)

def _complex_state():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return Qobj(psi[:, None])

def _noncommuting_hamiltonian():
    sigma_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sigma_y = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    return Qobj(0.23 * sigma_x + 0.17 * sigma_y + 0.31 * sigma_z)

def _collapse_operator():
    return Qobj([[0.0, 1.0], [0.0, 0.0]])

def _state_data_s4(state):
    """Return the data-layer representation expected by the internal solver."""
    return state.data

def _state_array(state):
    """Convert either a Qobj or a QuTiP data-layer state to a NumPy array."""
    if isinstance(state, Qobj):
        return state.full()
    if hasattr(state, 'to_array'):
        return np.asarray(state.to_array())
    if hasattr(state, 'full'):
        return np.asarray(state.full())
    return np.asarray(state)

def test_qsc_r2_set_state_with_existing_wiener_and_operator_buffers_s4_1():
    psi = _complex_state()
    state_data = _state_data_s4(psi)
    rhs = _RecordingRHS(_noncommuting_hamiltonian())
    solver = RouchonSODE(rhs, {'dt': 0.0001})
    wiener = _ScriptedWiener((0.0,))
    solver.set_state(0.0, state_data, wiener)
    assert solver.t == 0.0
    np.testing.assert_allclose(_state_array(solver.state), _state_array(state_data), rtol=0, atol=0)
    assert solver.wiener is wiener
    assert rhs.feedback == [wiener]
    assert solver._is_set is True
    assert solver._tmp.shape == state_data.shape
    assert solver._out.shape == state_data.shape
    np.testing.assert_allclose(_state_array(solver._tmp), 0.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(_state_array(solver._out), 0.0, rtol=0, atol=1e-14)
    assert solver.options['dt'] == pytest.approx(0.0001)
    assert solver.options['tol'] > 0.0

def test_qsc_r2_set_state_constructs_wiener_from_generator_s4_2(monkeypatch):
    monkeypatch.setattr(rouchon_module, 'Wiener', _GeneratorWiener)
    psi = _complex_state()
    state_data = _state_data_s4(psi)
    rhs = _RecordingRHS(_noncommuting_hamiltonian())
    solver = RouchonSODE(rhs, {'dt': 0.0002})
    generator = np.random.default_rng(42)
    solver.set_state(0.25, state_data, generator)
    assert isinstance(solver.wiener, _GeneratorWiener)
    assert solver.wiener.t == 0.25
    assert solver.wiener.dt == pytest.approx(0.0002)
    assert solver.wiener.generator is generator
    assert solver.wiener.shape == (1, 0)
    assert rhs.feedback[-1] is solver.wiener
    assert solver.t == 0.25
    np.testing.assert_allclose(_state_array(solver.state), _state_array(state_data), rtol=0, atol=0)

def test_qsc_r2_integrate_matches_dense_unitary_oracle_s4_3():
    psi = _complex_state()
    state_data = _state_data_s4(psi)
    H = _noncommuting_hamiltonian()
    rhs = _RecordingRHS(H)
    solver = RouchonSODE(rhs, {'dt': 0.0001})
    wiener = _ScriptedWiener((0.0,))
    solver.set_state(0.0, state_data, wiener)
    final_time, state, dW = solver.integrate(0.001)
    reference = expm(-1j * H.full() * final_time) @ psi.full()[:, 0]
    result = _state_array(state)
    np.testing.assert_allclose(result[:, 0], reference, rtol=5e-05, atol=5e-06)
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(dW).reshape(-1), np.zeros(1), rtol=0, atol=1e-15)
    assert final_time == pytest.approx(0.001, abs=2e-13)

def test_qsc_r2_integrate_rounds_up_partial_step_to_full_dt_s4_4():
    psi = _complex_state()
    state_data = _state_data_s4(psi)
    H = _noncommuting_hamiltonian()
    rhs = _RecordingRHS(H)
    solver = RouchonSODE(rhs, {'dt': 0.01})
    solver.set_state(0.0, state_data, _ScriptedWiener((0.0,)))
    final_time, state, dW = solver.integrate(0.017, copy=False)
    assert final_time == pytest.approx(0.02, abs=1e-14)
    np.testing.assert_allclose(_state_array(state), _state_array(solver.state), rtol=0, atol=0)
    reference = expm(-1j * H.full() * final_time) @ psi.full()[:, 0]
    np.testing.assert_allclose(_state_array(state)[:, 0], reference, rtol=0.0005, atol=5e-05)
    np.testing.assert_allclose(np.asarray(dW).reshape(-1), np.zeros(1), rtol=0, atol=1e-15)
