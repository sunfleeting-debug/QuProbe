# === Segment 0 ===
import warnings
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, tensor, destroy
from qutip.core import data as _data
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _rand_complex_operator(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(A)

def _rand_density_matrix(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _rand_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U)

def _make_rhs(H, c_ops=(), sc_ops=()):
    """Build a minimal rhs-like object accepted by RouchonSODE._make_operators."""
    from qutip.solver.sode.sode import SODE
    try:
        from qutip.solver.sode.sode import _SODE_RHS
        return _SODE_RHS(H, c_ops, sc_ops)
    except Exception:
        pass

    class _StubRHS:

        def __init__(self, H, c_ops, sc_ops):
            self.H = H
            self.c_ops = list(c_ops)
            self.sc_ops = list(sc_ops)
            self.issuper = False

        def _register_feedback(self, wiener):
            self._wiener = wiener
    return _StubRHS(H, c_ops, sc_ops)

def _make_integrator(H, c_ops=(), sc_ops=(), dt=0.001, tol=1e-07):
    rhs = _make_rhs(H, c_ops, sc_ops)
    return RouchonSODE(rhs, {'dt': dt, 'tol': tol})

def test_qsc_r1_make_operators_rejects_super_liouvillian_s0_1():
    """A premade Liouvillian (issuper=True) must raise TypeError."""
    d = 2
    L = qutip.liouvillian(sigmaz(), [sigmax()])
    assert L.issuper

    class _SuperRHS:
        H = L
        c_ops = []
        sc_ops = []
        issuper = True

        def _register_feedback(self, wiener):
            pass
    with pytest.raises(TypeError):
        RouchonSODE(_SuperRHS(), {'dt': 0.001})
