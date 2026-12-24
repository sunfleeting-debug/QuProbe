# === Segment 0 ===
import warnings
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, destroy, qeye, tensor
from qutip.core import data as _data
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _make_rhs(H, c_ops=(), sc_ops=()):
    """Build a minimal RHS-like object compatible with RouchonSODE."""
    from qutip.solver.sode.sode import SODE
    return SODE(H, c_ops, sc_ops)

def _make_rouchon(H, c_ops=(), sc_ops=(), dt=0.01, tol=1e-07):
    rhs = _make_rhs(H, c_ops, sc_ops)
    return RouchonSODE(rhs, {'dt': dt, 'tol': tol})

def _density_matrix(dim=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def test_integrator_options_defaults_s0_1():
    assert RouchonSODE.integrator_options['dt'] == 0.0001
    assert RouchonSODE.integrator_options['tol'] == 1e-07
