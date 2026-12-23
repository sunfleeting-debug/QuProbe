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

def _complex_ket(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _complex_unitary(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_op(d=2, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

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
    """A premade Liouvillian (issuper=True) must raise TypeError."""
    H = Qobj(_complex_unitary(2, seed=5))
    c = Qobj(_complex_op(2, seed=9))
    L = qutip.liouvillian(H, [c])
    assert L.issuper
    rhs = _make_rhs_s2(L, c_ops=[], sc_ops=[], issuper=True)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {})

def test_qsc_noobs_r1_options_unknown_key_raises_s2_2():
    H = Qobj(_complex_unitary(2, seed=3))
    with pytest.raises(Exception):
        _make_integrator_s2(H, options={'not_an_option': 1})

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _make_rhs_s3(c_ops=None, sc_ops=None, H=None):
    """Build a minimal RHS-like object compatible with RouchonSODE._make_operators."""
    if H is None:
        H = Qobj(np.zeros((2, 2), dtype=complex))
    if c_ops is None:
        c_ops = []
    if sc_ops is None:
        sc_ops = []

    class _RHS:

        def __init__(self):
            self.H = H
            self.c_ops = c_ops
            self.sc_ops = sc_ops
            self.issuper = False
            self._feedback = None

        def _register_feedback(self, wiener):
            self._feedback = wiener
    return _RHS()

def _make_integrator_s3(c_ops=None, sc_ops=None, H=None, options=None):
    rhs = _make_rhs_s3(c_ops=c_ops, sc_ops=sc_ops, H=H)
    opts = {'dt': 0.01, 'tol': 1e-07}
    if options:
        opts.update(options)
    return RouchonSODE(rhs, opts)

def _complex_state(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _complex_rho_s3(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _complex_unitary_s3(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r2_make_operators_rejects_super_H_s3_1():
    H = Qobj(np.zeros((4, 4), dtype=complex), dims=[[[2], [2]], [[2], [2]]])
    H_super = qutip.liouvillian(sigmax())
    rhs = _make_rhs_s3(H=H_super)
    with pytest.raises(TypeError):
        RouchonSODE(rhs, {'dt': 0.01, 'tol': 1e-07})
