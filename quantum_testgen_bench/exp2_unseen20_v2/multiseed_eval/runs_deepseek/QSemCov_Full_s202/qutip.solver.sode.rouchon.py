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

def _complex_ops(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return (Qobj(A), Qobj(B))

def _make_rhs_s2(H, c_ops, sc_ops, issuper=False):
    """Build a minimal RHS-like object accepted by RouchonSODE._make_operators."""

    class _RHS:
        pass
    rhs = _RHS()
    rhs.H = H
    rhs.c_ops = c_ops
    rhs.sc_ops = sc_ops
    rhs.issuper = issuper
    rhs._register_feedback = lambda wiener: None
    return rhs

def _make_integrator_s2(H, c_ops, sc_ops, issuper=False, options=None):
    rhs = _make_rhs_s2(H, c_ops, sc_ops, issuper=issuper)
    opts = options or {'dt': 0.01, 'tol': 1e-07}
    return RouchonSODE(rhs, opts)

def _complex_phase_state(d=2):
    if d == 2:
        psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    else:
        rng = np.random.default_rng(7)
        psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi.reshape(-1, 1))

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def test_qsc_r1_make_operators_rejects_super_H_s2_1():
    """A premade Liouvillian (issuper=True) must raise TypeError."""
    H = qutip.liouvillian(sigmaz(), [destroy(2)])
    assert H.issuper
    rhs = _make_rhs_s2(H, [], [], issuper=True)
    with pytest.raises(TypeError):
        RouchonSODE(rhs, {'dt': 0.01, 'tol': 1e-07})

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener
from qutip.core import data as _data

def _complex_psi(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return v

def _complex_rho_s3(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def _complex_unitary(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

class _FakeRHS:
    """Minimal RHS object satisfying the RouchonSODE._make_operators contract."""

    def __init__(self, H, c_ops, sc_ops, issuper=False):
        self.H = H
        self.c_ops = c_ops
        self.sc_ops = sc_ops
        self.issuper = issuper
        self._feedback = None

    def _register_feedback(self, wiener):
        self._feedback = wiener

def _make_rouchon(H, c_ops, sc_ops, issuper=False, options=None):
    rhs = _FakeRHS(H, c_ops, sc_ops, issuper=issuper)
    opts = options if options is not None else {'dt': 0.01, 'tol': 1e-07}
    return RouchonSODE(rhs, opts)

def test_qsc_r2_make_operators_rejects_super_liouvillian_s3_1():
    """Premade Liouvillian (issuper=True) must raise TypeError."""
    d = 2
    H = Qobj(np.eye(d))
    c_ops = [Qobj(sigmax())]
    sc_ops = [Qobj(sigmaz())]
    rhs = _FakeRHS(H, c_ops, sc_ops, issuper=True)
    L = qutip.liouvillian(Qobj(np.eye(d)), [Qobj(sigmax())])
    rhs2 = _FakeRHS(L, c_ops, sc_ops, issuper=True)
    with pytest.raises(TypeError):
        RouchonSODE(rhs2, {'dt': 0.01, 'tol': 1e-07})
