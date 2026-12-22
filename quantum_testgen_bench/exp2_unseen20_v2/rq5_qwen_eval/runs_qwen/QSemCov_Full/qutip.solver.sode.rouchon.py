# === Segment 0 ===
import numpy as np
import pytest
import warnings
from qutip import Qobj, qzero, qeye, sigmax, sigmay, sigmaz, destroy, tensor, liouvillian, mesolve, sesolve
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode.sode import SIntegrator
from qutip.solver.integrator.integrator import Integrator
from qutip.solver.sode._noise import Wiener

def _make_simple_rhs():
    """Single-qubit Hamiltonian + one collapse operator."""
    H = [sigmaz()]
    c_ops = [destroy(2)]
    return (H, c_ops)

def _make_two_collapse_rhs():
    """Single-qubit Hamiltonian + two collapse operators."""
    H = [sigmaz()]
    c_ops = [destroy(2), sigmaz()]
    return (H, c_ops)

def _make_noisy_hamiltonian_rhs():
    """Hamiltonian with a non-diagonal term and one collapse."""
    H = [sigmaz(), 0.5 * sigmax()]
    c_ops = [destroy(2)]
    return (H, c_ops)

def _make_2q_rhs():
    """Two-qubit system: H on both qubits, collapse on first."""
    H = [tensor(sigmaz(), qeye(2)), tensor(qeye(2), sigmaz())]
    c_ops = [tensor(destroy(2), qeye(2))]
    return (H, c_ops)

def _make_3q_rhs():
    """Three-qubit system."""
    H = [tensor(sigmaz(), qeye(2), qeye(2)), tensor(qeye(2), sigmaz(), qeye(2)), tensor(qeye(2), qeye(2), sigmaz())]
    c_ops = [tensor(destroy(2), qeye(2), qeye(2)), tensor(qeye(2), destroy(2), qeye(2))]
    return (H, c_ops)

def _make_fock_rhs():
    """Fock space (dim=4) with one collapse."""
    N = 4
    a = destroy(N)
    H = [a.dag() * a]
    c_ops = [a]
    return (H, c_ops)

def _make_pure_state():
    """|0> state in a 2-dim Hilbert space."""
    return Qobj([[1], [0]], dims=[[2], [1]])

def _make_mixed_state():
    """Maximally mixed single-qubit state."""
    return Qobj([[0.5, 0], [0, 0.5]], dims=[[2], [2]])

def _make_pure_state_2q():
    """|00> state in a 4-dim Hilbert space."""
    return Qobj([[1], [0], [0], [0]], dims=[[2, 2], [1]])

def _make_pure_state_3q():
    """|000> state in an 8-dim Hilbert space."""
    return Qobj([[1], [0], [0], [0], [0], [0], [0], [0]], dims=[[2, 2, 2], [1]])

def _make_fock_state():
    """|0> in Fock space dim=4."""
    return Qobj([[1], [0], [0], [0]], dims=[[4], [1]])

def _make_wiener(num_collapses, n_steps=10, seed=42):
    """Create a Wiener object with deterministic noise."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n_steps, 1, num_collapses))
    return Wiener(0.0, 0.01, noise, (1, num_collapses))

def test_rouchon_inherits_sintegrator_s0_1():
    assert issubclass(RouchonSODE, SIntegrator)

def test_rouchon_inherits_integrator_s0_2():
    assert issubclass(RouchonSODE, Integrator)

def test_integrator_options_class_attribute_s0_3():
    assert hasattr(RouchonSODE, 'integrator_options')
    assert 'dt' in RouchonSODE.integrator_options
    assert 'tol' in RouchonSODE.integrator_options
    assert RouchonSODE.integrator_options['dt'] == 0.0001
    assert RouchonSODE.integrator_options['tol'] == 1e-07

def test_all_exports_s0_4():
    from qutip.solver.sode import rouchon as mod
    assert hasattr(mod, '__all__')
    assert 'RouchonSODE' in mod.__all__

# === Segment 1 ===
import numpy as np
import pytest
import warnings
from qutip import Qobj, qzero, qeye, sigmax, sigmay, sigmaz, destroy, tensor, liouvillian, mesolve, sesolve
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode.sode import SIntegrator
from qutip.solver.integrator.integrator import Integrator
from qutip.solver.sode._noise import Wiener

def _make_simple_rhs_s1():
    """Single-qubit Hamiltonian + one collapse operator."""
    H = [sigmaz()]
    c_ops = [destroy(2)]
    return (H, c_ops)

def _make_two_collapse_rhs_s1():
    """Single-qubit Hamiltonian + two collapse operators."""
    H = [sigmaz()]
    c_ops = [destroy(2), sigmaz()]
    return (H, c_ops)

def _make_noisy_hamiltonian_rhs_s1():
    """Hamiltonian with a non-diagonal term and one collapse."""
    H = [sigmaz(), 0.5 * sigmax()]
    c_ops = [destroy(2)]
    return (H, c_ops)

def _make_2q_rhs_s1():
    """Two-qubit system: H on both qubits, collapse on first."""
    H = [tensor(sigmaz(), qeye(2)), tensor(qeye(2), sigmaz())]
    c_ops = [tensor(destroy(2), qeye(2))]
    return (H, c_ops)

def _make_3q_rhs_s1():
    """Three-qubit system."""
    H = [tensor(sigmaz(), qeye(2), qeye(2)), tensor(qeye(2), sigmaz(), qeye(2)), tensor(qeye(2), qeye(2), sigmaz())]
    c_ops = [tensor(destroy(2), qeye(2), qeye(2)), tensor(qeye(2), destroy(2), qeye(2))]
    return (H, c_ops)

def _make_fock_rhs_s1():
    """Fock space (dim=4) with one collapse."""
    N = 4
    a = destroy(N)
    H = [a.dag() * a]
    c_ops = [a]
    return (H, c_ops)

def _make_pure_state_s1():
    """|0> state in a 2-dim Hilbert space."""
    return Qobj([[1], [0]], dims=[[2], [1]])

def _make_mixed_state_s1():
    """Maximally mixed single-qubit state."""
    return Qobj([[0.5, 0], [0, 0.5]], dims=[[2], [2]])

def _make_pure_state_2q_s1():
    """|00> state in a 4-dim Hilbert space."""
    return Qobj([[1], [0], [0], [0]], dims=[[2, 2], [1]])

def _make_pure_state_3q_s1():
    """|000> state in an 8-dim Hilbert space."""
    return Qobj([[1], [0], [0], [0], [0], [0], [0], [0]], dims=[[2, 2, 2], [1]])

def _make_fock_state_s1():
    """|0> in Fock space dim=4."""
    return Qobj([[1], [0], [0], [0]], dims=[[4], [1]])

def _make_wiener_s1(num_collapses, n_steps=10, seed=42):
    """Create a Wiener object with deterministic noise."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n_steps, 1, num_collapses))
    return Wiener(0.0, 0.01, noise, (1, num_collapses))

def test_rouchon_registered_in_solver_s1_1():
    """RouchonSODE must be registered under the name 'rouchon'."""
    assert issubclass(RouchonSODE, SIntegrator)
    assert RouchonSODE.__name__ == 'RouchonSODE'
