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

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, destroy, qeye, tensor
from qutip.core import data as _data
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _make_rhs_s1(H, c_ops=(), sc_ops=()):
    """Build a minimal rhs-like object accepted by RouchonSODE._make_operators.

    The concrete SODE class name/location is an implementation detail; we only
    need an object exposing ``H``, ``c_ops`` and ``sc_ops`` attributes.
    """

    class _RHS:
        pass
    rhs = _RHS()
    rhs.H = H
    rhs.c_ops = list(c_ops)
    rhs.sc_ops = list(sc_ops)
    return rhs

def _complex_hermitian(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H)

def _complex_general(d, seed=7):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(A)

def _complex_rho(d, seed=11):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def test_qsc_r1_make_operators_rejects_super_liouvillian_s1_1():
    """L45-47: premade Liouvillian (issuper) must raise TypeError."""
    d = 2
    L = qutip.liouvillian(sigmaz(), [destroy(2)])
    rhs = _make_rhs_s1(L, (), ())
    with pytest.raises(TypeError):
        RouchonSODE(rhs, {})
