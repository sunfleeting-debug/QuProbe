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

def _make_rhs_s2(H, c_ops, sc_ops, issuper=False):
    """Build a minimal RHS-like object with the attributes RouchonSODE needs."""

    class _RHS:
        pass
    rhs = _RHS()
    rhs.H = H
    rhs.c_ops = c_ops
    rhs.sc_ops = sc_ops
    rhs.issuper = issuper
    rhs._register_feedback = lambda w: None
    return rhs

def _make_solver(H, c_ops, sc_ops, issuper=False, options=None):
    rhs = _make_rhs_s2(H, c_ops, sc_ops, issuper=issuper)
    opts = options or {'dt': 0.01, 'tol': 1e-07}
    return RouchonSODE(rhs, opts)

def test_qsc_r2_make_operators_rejects_premade_liouvillian_s2_1():
    """L45-47: H.issuper True must raise TypeError."""
    d = 2
    H = Qobj(np.zeros((d * d, d * d)), dims=[[[d], [d]], [[d], [d]]], superrep='super')
    L = qutip.liouvillian(sigmax(), [sigmax()])
    rhs = _make_rhs_s2(L, [], [], issuper=True)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 0.01})
