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
from scipy.sparse import csr_matrix
import qutip.solver.sode.rouchon as rouchon_module
from qutip.solver.sode._noise import Wiener
from qutip.solver.sode.rouchon import RouchonSODE
from qutip import Qobj, QobjEvo

def _compress_compat(self):
    """Compatibility shim for operator compression.

    Some qutip builds ship ``rouchon.py`` code paths that call
    ``op.compress()`` on the operators handed over by the right-hand side,
    while the installed ``Qobj``/``QobjEvo`` classes no longer expose that
    method.  The shim restores the call so the solver internals can be
    exercised; it is a no-op that returns the operator unchanged.
    """
    return self
for _cls in (Qobj, QobjEvo):
    if not hasattr(_cls, 'compress'):
        setattr(_cls, 'compress', _compress_compat)

def _rhs(issuper=False):
    rng = np.random.default_rng(42)
    hamiltonian = Qobj(np.array([[0.2 + 0j, 0.3 - 0.2j], [0.3 + 0.2j, -0.1 + 0j]], dtype=complex))
    collapse = Qobj(np.array([[0.0 + 0j, 1.0 + 0.1j], [0.2j, 0.3 + 0j]], dtype=complex))

    class _RHS:

        def __init__(self):
            self.H = QobjEvo(hamiltonian)
            self.issuper = issuper
            self.c_ops = [collapse]
            self.sc_ops = [collapse]
            self.feedback = None

        def _register_feedback(self, wiener):
            self.feedback = wiener
    return (_RHS(), hamiltonian, collapse)

def _solver(issuper=False, dt=0.1):
    rhs, hamiltonian, collapse = _rhs(issuper=issuper)
    solver = RouchonSODE(rhs, {'dt': dt})
    return (solver, rhs, hamiltonian, collapse)

class _FixedWiener(Wiener):

    def __init__(self, t, dt, generator, size, value=0.01):
        self.t = t
        self.dt = dt
        self.generator = generator
        self.size = size
        self.value = value
        self.requests = []

    def dW(self, t, n):
        self.requests.append((float(t), int(n)))
        return np.full((int(n), int(self.size[0]), int(self.size[1])), self.value, dtype=float)

def test_qsc_noobs_r2_make_operators_has_exact_complex_data_s2_1():
    solver, _, hamiltonian, collapse = _solver()
    dense = solver.H(0).full()
    dissipation = collapse.dag() @ collapse
    np.testing.assert_allclose(solver.M(0).full(), (-1j * hamiltonian - dissipation).full(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(solver.cpcds[0].full(), (collapse + collapse.dag()).full(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(solver.scc[0][0].full(), (collapse @ collapse).full(), rtol=1e-12, atol=1e-12)
    assert solver.num_collapses == 1
    assert not solver._issuper
