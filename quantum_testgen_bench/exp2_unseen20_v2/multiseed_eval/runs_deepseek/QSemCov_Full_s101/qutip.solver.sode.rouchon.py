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
from qutip.core import data as _data

def _complex_ops(d=2, seed=42):
    """Generic complex non-Hermitian, non-symmetric operators (I4)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return (Qobj(A), Qobj(B))

def _complex_herm(d=2, seed=7):
    """Complex Hermitian operator with non-trivial phases."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H)

def _complex_ket(d=2, seed=3):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1))

def _complex_rho(d=2, seed=11):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

class _FakeRHS:
    """Minimal RHS object exposing the attributes RouchonSODE._make_operators reads."""

    def __init__(self, H, c_ops, sc_ops, issuper=False):
        self.H = H
        self.c_ops = c_ops
        self.sc_ops = sc_ops
        self.issuper = issuper

    def _register_feedback(self, wiener):
        self._wiener = wiener

def _make_integrator_s2(H, c_ops, sc_ops, issuper=False, options=None):
    rhs = _FakeRHS(H, c_ops, sc_ops, issuper=issuper)
    opts = options if options is not None else {'dt': 0.01, 'tol': 1e-07}
    return RouchonSODE(rhs, opts)

def test_qsc_r1_make_operators_rejects_super_hamiltonian_s2_1():
    """Premade Liouvillian (issuper H) must raise TypeError."""
    d = 2
    L = qutip.liouvillian(sigmaz(), [sigmax()])
    rhs = _FakeRHS(L, [], [], issuper=True)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 0.01, 'tol': 1e-07})

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _complex_ops_s3():
    """Non-degenerate complex operators (I3/I4 style) for d=2."""
    rng = np.random.default_rng(42)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    H = Qobj(U, dims=[[2], [2]])
    C = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)), dims=[[2], [2]])
    S = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)), dims=[[2], [2]])
    return (H, C, S)

def _complex_rho_s3():
    """Complex mixed non-diagonal density matrix (I2)."""
    rng = np.random.default_rng(7)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[2], [2]])

def _complex_psi():
    """Complex-phase statevector (I1)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return Qobj(psi, dims=[[2], [1]])

def _make_rhs_s3(H, c_ops, sc_ops):
    """Build a minimal RHS object compatible with RouchonSODE._make_operators."""

    class _RHS:

        def __init__(self, H, c_ops, sc_ops):
            self.H = H
            self.c_ops = c_ops
            self.sc_ops = sc_ops
            self.issuper = False

        def _register_feedback(self, wiener):
            self._wiener = wiener
    return _RHS(H, c_ops, sc_ops)

def _make_integrator_s3(H, c_ops, sc_ops, options=None):
    rhs = _make_rhs_s3(H, c_ops, sc_ops)
    opts = {'dt': 0.01, 'tol': 1e-07}
    if options:
        opts.update(options)
    return RouchonSODE(rhs, opts)

def test_qsc_r2_make_operators_rejects_premade_liouvillian_s3_1():
    """H.issuper True must raise TypeError."""
    L = qutip.liouvillian(sigmax(), [destroy(2)])
    rhs = _make_rhs_s3(L, [], [])
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 0.01, 'tol': 1e-07})
