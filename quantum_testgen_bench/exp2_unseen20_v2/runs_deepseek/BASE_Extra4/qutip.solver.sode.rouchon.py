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

class _StubRHS_s2:
    """Minimal RHS stub matching what RouchonSODE expects."""

    def __init__(self, H, c_ops=(), sc_ops=(), issuper=False):
        self.H = H
        self.c_ops = list(c_ops)
        self.sc_ops = list(sc_ops)
        self.issuper = issuper
        self._feedback = None

    def _register_feedback(self, wiener):
        self._feedback = wiener

def _make_rouchon(H=None, c_ops=(), sc_ops=(), issuper=False, options=None):
    if H is None:
        H = sigmaz() * 0.5
    rhs = _StubRHS_s2(H, c_ops, sc_ops, issuper)
    opts = options if options is not None else {'dt': 0.01, 'tol': 1e-07}
    return RouchonSODE(rhs, opts)

def test_bext_r1_make_operators_rejects_super_H_s2_1():
    """If H is a superoperator, _make_operators raises TypeError."""
    H_super = qutip.spre(sigmaz())
    assert H_super.issuper
    with pytest.raises(TypeError, match='premade Liouvillian'):
        _make_rouchon(H=H_super)

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.core import QobjEvo
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

class _StubRHS_s3:
    """Minimal RHS stub matching what RouchonSODE expects.

    ``H`` is wrapped in a QobjEvo so that ``self.H(t)`` works as the
    solver expects.
    """

    def __init__(self, H, c_ops=(), sc_ops=(), issuper=False):
        self.H = QobjEvo(H)
        self.c_ops = [QobjEvo(op) for op in c_ops]
        self.sc_ops = [QobjEvo(op) for op in sc_ops]
        self.issuper = issuper
        self._feedback = None

    def _register_feedback(self, wiener):
        self._feedback = wiener

def _make_rouchon_s3(H=None, c_ops=(), sc_ops=(), issuper=False, options=None):
    if H is None:
        H = sigmaz() * 0.5
    rhs = _StubRHS_s3(H, c_ops, sc_ops, issuper)
    opts = options if options is not None else {'dt': 0.01, 'tol': 1e-07}
    return RouchonSODE(rhs, opts)

def test_bext_r1_options_defaults_and_override_s3_1():
    """Default options include dt and tol; user overrides are applied."""
    r = _make_rouchon_s3(options={'dt': 0.005})
    assert r.options['dt'] == 0.005
    assert r.options['tol'] == 1e-07

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _make_rhs_s4(H=None, sc_ops=None, c_ops=None, issuper=False):
    """Build a minimal RHS-like object compatible with RouchonSODE."""
    if H is None:
        H = sigmaz()
    if sc_ops is None:
        sc_ops = [sigmax()]
    if c_ops is None:
        c_ops = []

    class _RHS:

        def __init__(self):
            self.H = H
            self.sc_ops = sc_ops
            self.c_ops = c_ops
            self.issuper = issuper
            self._feedback = None

        def _register_feedback(self, wiener):
            self._feedback = wiener
    return _RHS()

def _make_integrator_s4(H=None, sc_ops=None, c_ops=None, issuper=False, options=None):
    rhs = _make_rhs_s4(H=H, sc_ops=sc_ops, c_ops=c_ops, issuper=issuper)
    opts = options if options is not None else {}
    return RouchonSODE(rhs, opts)

def test_bext_r2_make_operators_premade_liouvillian_raises_s4_1():
    L = qutip.liouvillian(sigmaz(), [sigmax()])
    rhs = _make_rhs_s4(H=L)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {})

def test_bext_r2_options_unknown_key_raises_s4_2():
    with pytest.raises(Exception):
        _make_integrator_s4(options={'not_a_real_option': 1})
