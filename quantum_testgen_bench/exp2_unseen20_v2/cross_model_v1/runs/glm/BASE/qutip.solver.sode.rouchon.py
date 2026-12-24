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
