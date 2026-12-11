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
from qutip import Qobj
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

class _StubRHS_s2:
    """Minimal RHS-like object exposing H, c_ops, sc_ops for RouchonSODE."""

    def __init__(self, H, c_ops=(), sc_ops=()):
        self.H = H
        self.c_ops = list(c_ops)
        self.sc_ops = list(sc_ops)

def _make_rhs_s2(H, c_ops=(), sc_ops=()):
    return _StubRHS_s2(H, c_ops, sc_ops)

def _random_qobj(rng, d):
    return Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))

def _random_state(rng, d):
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def test_g2_r1_make_operators_rejects_liouvillian_s2_1():
    """[O4] _make_operators raises TypeError for premade Liouvillian."""
    d = 2
    H = Qobj(np.eye(d))
    c_ops = [Qobj(np.eye(d))]
    sc_ops = [Qobj(np.eye(d))]
    rhs = _make_rhs_s2(H, c_ops, sc_ops)
    L = qutip.liouvillian(H, c_ops)
    rhs.H = L
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {})

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _make_rhs_s3(H=None, c_ops=None, sc_ops=None):
    """Build a minimal RHS-like object compatible with RouchonSODE._make_operators."""
    if H is None:
        H = sigmaz()
    if c_ops is None:
        c_ops = []
    if sc_ops is None:
        sc_ops = []

    class _RHS:

        def __init__(self, H, c_ops, sc_ops):
            self.H = H
            self.c_ops = c_ops
            self.sc_ops = sc_ops
            self.issuper = False

        def _register_feedback(self, wiener):
            self._wiener = wiener
    return _RHS(H, c_ops, sc_ops)

def _make_super_rhs(H, c_ops):

    class _RHS:

        def __init__(self, H, c_ops):
            self.H = H
            self.c_ops = c_ops
            self.sc_ops = []
            self.issuper = True

        def _register_feedback(self, wiener):
            self._wiener = wiener
    return _RHS(H, c_ops)

def test_g2_r2_premade_liouvillian_raises_s3_1():
    """A super-operator H must raise TypeError."""
    L = qutip.liouvillian(sigmaz(), [destroy(2)])
    rhs = _make_rhs_s3(H=L)
    with pytest.raises(TypeError):
        RouchonSODE(rhs, {})
