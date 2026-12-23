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
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _complex_op(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(A, dims=[[d], [d]])

class _FakeRHS:
    """Minimal stand-in for a stochastic RHS object used by RouchonSODE."""

    def __init__(self, H, c_ops=(), sc_ops=(), issuper=False):
        self.H = H
        self.c_ops = list(c_ops)
        self.sc_ops = list(sc_ops)
        self.issuper = issuper
        self._feedback = None

    def _register_feedback(self, wiener):
        self._feedback = wiener

def _make_rouchon(H, c_ops=(), sc_ops=(), issuper=False, options=None):
    rhs = _FakeRHS(H, c_ops, sc_ops, issuper)
    opts = {} if options is None else options
    return RouchonSODE(rhs, opts)

def test_qsc_noobs_r1_make_operators_rejects_super_hamiltonian_s2_1():
    L = qutip.liouvillian(sigmax(), [destroy(2)])
    rhs = _FakeRHS(L, c_ops=[], sc_ops=[], issuper=True)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {})

def test_qsc_noobs_r1_options_rejects_unknown_key_s2_2():
    H = _complex_op(2, seed=7)
    with pytest.raises(Exception):
        _make_rouchon(H, options={'not_an_option': 1})

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

class _StubRHS_s3:
    """Minimal RHS stub matching the attributes RouchonSODE._make_operators reads."""

    def __init__(self, H, c_ops=(), sc_ops=(), issuper=False):
        self.H = H
        self.c_ops = list(c_ops)
        self.sc_ops = list(sc_ops)
        self.issuper = issuper
        self.feedback = None

    def _register_feedback(self, wiener):
        self.feedback = wiener

def _make_rhs_s3(d=2, n_sc=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = Qobj((A + A.conj().T) / 2)
    c_ops = [Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))]
    sc_ops = [Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(n_sc)]
    return _StubRHS_s3(H, c_ops, sc_ops, issuper=False)

def _make_integrator_s3(d=2, n_sc=2, seed=42, dt=0.01):
    rhs = _make_rhs_s3(d=d, n_sc=n_sc, seed=seed)
    integ = RouchonSODE(rhs, {'dt': dt, 'tol': 1e-07})
    return (integ, rhs)

def _complex_state(d=2, seed=7):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1))

def _complex_rho_s3(d=2, seed=11):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def test_qsc_noobs_r2_make_operators_rejects_super_hamiltonian_s3_1():
    rhs = _make_rhs_s3(d=2, n_sc=1, seed=3)
    L = qutip.liouvillian(sigmax())
    rhs.H = L
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 0.01})
