# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _make_rhs(H, c_ops, sc_ops):
    """Build a minimal rhs-like object compatible with RouchonSODE."""
    from qutip.solver.stochastic import StochasticSolver
    solver = StochasticSolver(H, [], c_ops, sc_ops=sc_ops, options={'store_states': True, 'store_measurement': True})
    return solver.rhs

def _make_integrator(H, c_ops, sc_ops, dt=0.01, tol=1e-07):
    rhs = _make_rhs(H, c_ops, sc_ops)
    return RouchonSODE(rhs, {'dt': dt, 'tol': tol})

def test_integrator_options_defaults_s0_1():
    assert RouchonSODE.integrator_options['dt'] == 0.0001
    assert RouchonSODE.integrator_options['tol'] == 1e-07

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

class _StubRHS:
    """Minimal rhs-like object exposing the attributes RouchonSODE needs."""

    def __init__(self, H, c_ops, sc_ops, issuper=False):
        self.H = H
        self.c_ops = list(c_ops)
        self.sc_ops = list(sc_ops)
        self._issuper = issuper
        self.dims = H.dims

def _make_rhs_s1(H, c_ops, sc_ops, issuper=False):
    return _StubRHS(H, c_ops, sc_ops, issuper=issuper)

def _make_integrator_s1(H, c_ops, sc_ops, dt=0.01, tol=1e-07):
    rhs = _make_rhs_s1(H, c_ops, sc_ops)
    return RouchonSODE(rhs, {'dt': dt, 'tol': tol})

def test_premade_liouvillian_raises_s1_1():
    H = qutip.liouvillian(sigmaz(), [sigmax()])
    rhs = _make_rhs_s1(H, [], [], issuper=True)
    with pytest.raises(TypeError):
        RouchonSODE(rhs, {'dt': 0.01})

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _make_rhs_s2(H=None, c_ops=None, sc_ops=None):
    """Build a minimal RHS-like object accepted by RouchonSODE."""
    from qutip.solver.sode.sode import SIntegrator
    from qutip.core import QobjEvo
    if H is None:
        H = qeye(2)
    if c_ops is None:
        c_ops = []
    if sc_ops is None:
        sc_ops = []

    class _RHS:

        def __init__(self, H, c_ops, sc_ops):
            self.H = QobjEvo(H)
            self.c_ops = [QobjEvo(op) for op in c_ops]
            self.sc_ops = [QobjEvo(op) for op in sc_ops]
            self.issuper = False
            self._feedback = None

        def _register_feedback(self, wiener):
            self._feedback = wiener
    return _RHS(H, c_ops, sc_ops)

def _make_solver(H=None, c_ops=None, sc_ops=None, dt=0.01):
    rhs = _make_rhs_s2(H, c_ops, sc_ops)
    return RouchonSODE(rhs, {'dt': dt, 'tol': 1e-07})

def test_fceg_r2_premade_liouvillian_raises_s2_1():
    """A super-operator H must raise TypeError in _make_operators."""
    from qutip import spre, spost
    L = spre(sigmaz()) - 0.5 * spost(sigmaz() * sigmaz())
    rhs = _make_rhs_s2(H=L, c_ops=[], sc_ops=[])
    with pytest.raises(TypeError):
        RouchonSODE(rhs, {'dt': 0.01, 'tol': 1e-07})

def test_fceg_r2_options_setter_and_defaults_s2_2():
    """Options setter merges with defaults; dt/tol accessible."""
    solver = _make_solver(H=0.5 * sigmaz(), c_ops=[], sc_ops=[sigmaz()])
    assert solver.options['dt'] == 0.01
    assert solver.options['tol'] == 1e-07
    solver.options = {'dt': 0.02}
    assert solver.options['dt'] == 0.02
    assert solver.options['tol'] == 1e-07

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _make_rhs_s3(H=None, c_ops=None, sc_ops=None):
    """Build a minimal RHS-like object accepted by RouchonSODE."""
    from qutip.core import QobjEvo
    if H is None:
        H = qeye(2)
    if c_ops is None:
        c_ops = []
    if sc_ops is None:
        sc_ops = []

    class _RHS:

        def __init__(self, H, c_ops, sc_ops):
            self.H = QobjEvo(H)
            self.c_ops = [QobjEvo(op) for op in c_ops]
            self.sc_ops = [QobjEvo(op) for op in sc_ops]
            self.issuper = False
            self._feedback = None

        def _register_feedback(self, wiener):
            self._feedback = wiener
    return _RHS(H, c_ops, sc_ops)

def _make_solver_s3(H=None, c_ops=None, sc_ops=None, dt=0.01):
    rhs = _make_rhs_s3(H, c_ops, sc_ops)
    return RouchonSODE(rhs, {'dt': dt, 'tol': 1e-07})

def _state_data(state):
    """Return the underlying data object for a Qobj state."""
    return state.data

def test_fceg_r2_integrate_negative_time_raises_s3_1():
    """integrate with decreasing time must raise ValueError."""
    solver = _make_solver_s3(H=0.5 * sigmaz(), c_ops=[], sc_ops=[sigmaz()])
    state = qutip.ket2dm((qutip.basis(2, 0) + qutip.basis(2, 1)).unit())
    solver.set_state(0.0, _state_data(state), np.random.default_rng(42))
    with pytest.raises(ValueError):
        solver.integrate(-0.1)

def test_fceg_r2_step_ket_normalization_s3_2():
    """_step on a ket state returns a normalized ket."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi_q = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    solver = _make_solver_s3(H=0.4 * sigmaz() + 0.1 * sigmax(), c_ops=[], sc_ops=[np.sqrt(0.3) * sigmay()], dt=0.01)
    solver.set_state(0.0, _state_data(psi_q), np.random.default_rng(11))
    dW = np.array([0.005])
    out = solver._step(0.0, psi_q.data, 0.01, dW)
    out_full = out.to_array() if hasattr(out, 'to_array') else np.asarray(out)
    out_vec = out_full.reshape(-1)
    nrm = np.linalg.norm(out_vec)
    np.testing.assert_allclose(nrm, 1.0, rtol=1e-08, atol=1e-10)
