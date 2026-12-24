# === Segment 0 ===
import numpy as np
import pytest
import warnings
from qutip import qzero, qeye, sigmax, sigmay, sigmaz, destroy, tensor, liouvillian, mesolve, sesolve
from qutip.core.data import dense as _dense
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode.sode import SIntegrator

def _make_simple_rhs():
    """Single-qubit Hamiltonian + one collapse operator."""
    H = sigmaz()
    c_ops = [destroy(2)]
    return (H, c_ops)

def _make_two_collapse_rhs():
    """Single-qubit Hamiltonian + two collapse operators."""
    H = sigmaz()
    c_ops = [destroy(2), sigmax()]
    return (H, c_ops)

def _make_noisy_hamiltonian_rhs():
    """Hamiltonian with stochastic (sc_ops) part."""
    H = sigmaz()
    sc_ops = [sigmax()]
    c_ops = [destroy(2)]
    return (H, c_ops, sc_ops)

def _get_rouchon(rhs, dt=0.01):
    """Build a RouchonSODE with default options except dt."""
    options = {'dt': dt, 'tol': 1e-07}
    return RouchonSODE(rhs, options)

def test_rouchon_is_subclass_of_sintegrator_s0_1():
    assert issubclass(RouchonSODE, SIntegrator)

def test_rouchon_registered_in_solver_registry_s0_2():
    from qutip.solver.integrator.integrator import Integrator
    assert hasattr(RouchonSODE, 'integrator_options')
    assert 'dt' in RouchonSODE.integrator_options
    assert 'tol' in RouchonSODE.integrator_options

def test_constructor_rejects_liouvillian_s0_3():
    """Passing a super-operator (Liouvillian) as H should raise TypeError."""
    H = liouvillian(sigmaz(), [destroy(2)])

    class FakeRHS:
        issuper = True

        def __init__(self):
            self.H = H
            self.c_ops = [destroy(2)]
            self.sc_ops = []
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(FakeRHS(), {'dt': 0.01, 'tol': 1e-07})

def test_all_exports_rouchon_s0_4():
    """The module should export RouchonSODE in __all__."""
    import qutip.solver.sode.rouchon as mod
    assert 'RouchonSODE' in mod.__all__
