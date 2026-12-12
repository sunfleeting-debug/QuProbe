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

def _make_rhs_s2(H, c_ops=(), sc_ops=(), issuper=False):
    """Build a minimal RHS-like object accepted by RouchonSODE._make_operators."""

    class _RHS:

        def __init__(self, H, c_ops, sc_ops, issuper):
            self.H = H
            self.c_ops = list(c_ops)
            self.sc_ops = list(sc_ops)
            self.issuper = issuper

        def _register_feedback(self, wiener):
            self._wiener = wiener
    return _RHS(H, c_ops, sc_ops, issuper)

def _make_integrator_s2(H, c_ops=(), sc_ops=(), issuper=False, options=None):
    rhs = _make_rhs_s2(H, c_ops, sc_ops, issuper)
    return RouchonSODE(rhs, options or {})

def test_qsc_noobs_r1_make_operators_rejects_super_hamiltonian_s2_1():
    """Premade Liouvillian (issuper H) must raise TypeError."""
    d = 2
    L = qutip.liouvillian(sigmaz(), [sigmax()])
    assert L.issuper
    rhs = _make_rhs_s2(L, c_ops=[], sc_ops=[], issuper=True)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {})

def test_qsc_noobs_r1_integrator_options_class_attr_s2_2():
    assert RouchonSODE.integrator_options['dt'] == 0.0001
    assert RouchonSODE.integrator_options['tol'] == 1e-07

# === Segment 3 ===
import numpy as np
import pytest
import warnings
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

class _FakeRHS:
    """Minimal RHS-like object satisfying RouchonSODE's contract."""

    def __init__(self, H, c_ops, sc_ops, issuper=False):
        self.H = H
        self.c_ops = list(c_ops)
        self.sc_ops = list(sc_ops)
        self.issuper = issuper
        self._feedback = None

    def _register_feedback(self, wiener):
        self._feedback = wiener

def _make_rouchon(H=None, c_ops=None, sc_ops=None, issuper=False, dt=0.01):
    if H is None:
        H = 0.5 * sigmaz()
    if c_ops is None:
        c_ops = [0.1 * sigmax()]
    if sc_ops is None:
        sc_ops = [0.2 * sigmay()]
    rhs = _FakeRHS(H, c_ops, sc_ops, issuper=issuper)
    return RouchonSODE(rhs, {'dt': dt, 'tol': 1e-07})

def test_qsc_noobs_r2_make_operators_rejects_super_H_s3_1():
    """Premade Liouvillian (super H) must raise TypeError."""
    H_super = qutip.liouvillian(sigmaz(), [0.1 * sigmax()])
    rhs = _FakeRHS(H_super, [], [], issuper=True)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 0.01})
