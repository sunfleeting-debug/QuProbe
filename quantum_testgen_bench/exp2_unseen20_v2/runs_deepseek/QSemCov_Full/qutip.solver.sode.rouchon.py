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

def _make_rhs_s2(H, c_ops=(), sc_ops=()):
    """Build a minimal RHS-like object accepted by RouchonSODE."""
    from qutip.solver.sode.sode import SIntegrator
    from qutip.core import data as _data
    from qutip.solver.sode._sode import _StochasticRHS
    raise RuntimeError('placeholder')

def _build_rhs(H, c_ops=(), sc_ops=()):
    """Construct a stochastic RHS object compatible with RouchonSODE.

    We use qutip's StochasticSolver machinery indirectly by building a
    minimal object exposing the attributes RouchonSODE._make_operators
    requires: H, c_ops, sc_ops, issuper, _register_feedback.
    """
    from qutip.core import data as _data
    from qutip import QobjEvo

    class _RHS:

        def __init__(self, H, c_ops, sc_ops):
            self.H = QobjEvo(H)
            self.c_ops = [QobjEvo(op) for op in c_ops]
            self.sc_ops = [QobjEvo(op) for op in sc_ops]
            self.issuper = False

        def _register_feedback(self, wiener):
            self._wiener = wiener
    return _RHS(H, c_ops, sc_ops)

def _make_solver(H, c_ops=(), sc_ops=(), options=None):
    rhs = _build_rhs(H, c_ops, sc_ops)
    opts = options or {}
    return RouchonSODE(rhs, opts)

def test_qsc_r1_make_operators_issuper_raises_s2_1():
    """L45-47: premade Liouvillian (issuper=True) must raise TypeError."""
    d = 2
    H = Qobj(np.zeros((d, d), dtype=complex), dims=[[d], [d]])
    L = qutip.spre(H)
    assert L.issuper

    class _RHS:

        def __init__(self, H):
            self.H = qutip.QobjEvo(H)
            self.c_ops = []
            self.sc_ops = []
            self.issuper = True

        def _register_feedback(self, w):
            pass
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(_RHS(L), {})

def test_qsc_r1_options_defaults_s2_2():
    """L31-34, L176-191: default options and setter behavior."""
    d = 2
    H = Qobj(np.zeros((d, d), dtype=complex), dims=[[d], [d]])
    sc = Qobj(np.eye(d, dtype=complex), dims=[[d], [d]])
    solver = _make_solver(H, c_ops=[], sc_ops=[sc])
    assert solver.options['dt'] == 0.0001
    assert solver.options['tol'] == 1e-07
    solver.options = {'dt': 0.02}
    assert solver.options['dt'] == 0.02

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _build_rhs_s3(H, c_ops=(), sc_ops=()):
    """Construct a stochastic RHS object compatible with RouchonSODE."""
    from qutip import QobjEvo

    class _RHS:

        def __init__(self, H, c_ops, sc_ops):
            self.H = QobjEvo(H)
            self.c_ops = [QobjEvo(op) for op in c_ops]
            self.sc_ops = [QobjEvo(op) for op in sc_ops]
            self.issuper = False

        def _register_feedback(self, wiener):
            self._wiener = wiener
    return _RHS(H, c_ops, sc_ops)

def _make_solver_s3(H, c_ops=(), sc_ops=(), options=None):
    rhs = _build_rhs_s3(H, c_ops, sc_ops)
    opts = options or {}
    return RouchonSODE(rhs, opts)

def _ev_to_matrix(ev):
    """Extract the constant matrix from a QobjEvo (or Qobj)."""
    if isinstance(ev, Qobj):
        return ev.full()
    try:
        return Qobj(ev).full()
    except Exception:
        return ev.to('csr').full()

def _state_data(psi):
    """Convert a statevector ndarray to a data-layer object accepted by set_state."""
    from qutip.core import data as _data
    arr = np.asarray(psi, dtype=complex).reshape(-1, 1)
    return _data.Dense(arr)

def test_qsc_r1_set_state_and_integrate_complex_s3_1():
    """set_state + integrate on a complex non-degenerate state.

    Verify: state remains normalized, output shape, and that the returned
    dW has the expected shape (num_collapses,).
    """
    rng = np.random.default_rng(3)
    d = 2
    Hm = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Hm = 0.5 * (Hm + Hm.conj().T)
    H = Qobj(Hm, dims=[[d], [d]])
    sc = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)), dims=[[d], [d]])
    solver = _make_solver_s3(H, c_ops=[], sc_ops=[sc], options={'dt': 0.01, 'tol': 1e-07})
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = _state_data(psi)
    solver.set_state(0.0, state, np.random.default_rng(5))
    assert solver._is_set
    t_out, state_out, dW = solver.integrate(0.05)
    assert t_out > 0.0
    assert dW.shape == (1,)
    out_arr = np.asarray(state_out.to_array() if hasattr(state_out, 'to_array') else state_out)
    norm = np.linalg.norm(out_arr)
    np.testing.assert_allclose(norm, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_integrate_negative_time_raises_s3_2():
    """L106-107: decreasing time must raise ValueError."""
    d = 2
    H = Qobj(np.zeros((d, d), dtype=complex), dims=[[d], [d]])
    sc = Qobj(np.eye(d, dtype=complex), dims=[[d], [d]])
    solver = _make_solver_s3(H, c_ops=[], sc_ops=[sc], options={'dt': 0.01})
    psi = np.array([1.0, 0.0], dtype=complex)
    state = _state_data(psi)
    solver.set_state(0.0, state, np.random.default_rng(1))
    with pytest.raises(ValueError, match='increasing times'):
        solver.integrate(-0.1)

def test_qsc_r1_integrate_small_step_warns_s3_3():
    """L108-113: step under minimum dt warns and returns unchanged state."""
    d = 2
    H = Qobj(np.zeros((d, d), dtype=complex), dims=[[d], [d]])
    sc = Qobj(np.eye(d, dtype=complex), dims=[[d], [d]])
    solver = _make_solver_s3(H, c_ops=[], sc_ops=[sc], options={'dt': 0.1})
    psi = np.array([1.0, 0.0], dtype=complex)
    state = _state_data(psi)
    solver.set_state(0.0, state, np.random.default_rng(1))
    with pytest.warns(RuntimeWarning, match='Step under minimum step'):
        t_out, state_out, dW = solver.integrate(0.01)
    assert t_out == 0.0
    out_arr = np.asarray(state_out.to_array() if hasattr(state_out, 'to_array') else state_out)
    np.testing.assert_allclose(out_arr, psi.reshape(-1, 1), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dW, np.zeros(1), rtol=1e-12, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _make_rhs_s4(H=None, c_ops=None, sc_ops=None, issuper=False):
    """Build a minimal RHS-like object accepted by RouchonSODE."""
    if H is None:
        H = sigmaz() * 0.5
    if c_ops is None:
        c_ops = []
    if sc_ops is None:
        sc_ops = [sigmax() * 0.1]

    class _RHS:

        def __init__(self):
            self.H = H
            self.c_ops = c_ops
            self.sc_ops = sc_ops
            self.issuper = issuper
            self._feedback = None

        def _register_feedback(self, wiener):
            self._feedback = wiener
    return _RHS()

def _make_solver_s4(H=None, c_ops=None, sc_ops=None, issuper=False, dt=0.01):
    rhs = _make_rhs_s4(H=H, c_ops=c_ops, sc_ops=sc_ops, issuper=issuper)
    return RouchonSODE(rhs, {'dt': dt, 'tol': 1e-07})

def test_qsc_r2_make_operators_rejects_super_H_s4_1():
    """H.issuper True raises TypeError."""
    L = qutip.liouvillian(sigmaz(), [sigmax() * 0.1])
    rhs = _make_rhs_s4(H=L, c_ops=[], sc_ops=[sigmax() * 0.1])
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 0.01, 'tol': 1e-07})
