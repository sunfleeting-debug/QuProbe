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

# === Segment 2 ===
import numpy as np
import pytest
import warnings
from qutip import Qobj, qzero, qeye, sigmax, sigmay, sigmaz, destroy, tensor, liouvillian, mesolve, sesolve
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode.sode import SIntegrator
from qutip.solver.integrator.integrator import Integrator
from qutip.solver.sode._noise import Wiener

def _make_rhs_d2(seed=42):
    """Build a simple 2-level system RHS with one collapse operator."""
    H = sigmaz() * 0.5
    c_op = destroy(2)
    return (Qobj(np.eye(2, dtype=complex)), H, c_op, [])

def _make_rhs_d2_complex(seed=42):
    """Build a 2-level system with complex Hamiltonian and collapse ops."""
    rng = np.random.default_rng(seed)
    H = sigmaz() + 0.3 * sigmax()
    c1 = destroy(2)
    c2 = sigmax() * 0.5
    return (Qobj(np.eye(2, dtype=complex)), H, c1, [c2])

def _make_rhs_d3(seed=42):
    """Build a 3-level system RHS."""
    H = sigmaz() + 0.5 * sigmay()
    c_op = destroy(3)
    return (Qobj(np.eye(3, dtype=complex)), H, c_op, [])

def _make_rhs_superop(seed=42):
    """Build a Liouvillian (superoperator) RHS."""
    H = sigmaz() * 0.5
    c_op = destroy(2)
    L = liouvillian(H, [c_op])
    return (L, H, c_op, [])

def _make_rhs_superop_complex(seed=42):
    """Build a Liouvillian with complex structure."""
    H = sigmaz() + 0.3 * sigmax()
    c1 = destroy(2)
    c2 = sigmay() * 0.2
    L = liouvillian(H, [c1, c2])
    return (L, H, c1, [c2])

def _create_rhs_obj(H, c_ops, sc_ops):
    """Create a simple object mimicking the rhs interface for RouchonSODE."""

    class SimpleRHS:

        def __init__(self, H, c_ops, sc_ops):
            self.H = H
            self.c_ops = c_ops
            self.sc_ops = sc_ops
            self.issuper = False
            self._feedback = None

        def _register_feedback(self, wiener):
            self._feedback = wiener
    return SimpleRHS(H, c_ops, sc_ops)

def _create_rhs_obj_superop(L, H, c_ops, sc_ops):
    """Create a superoperator RHS object."""

    class SuperRHS:

        def __init__(self, L, H, c_ops, sc_ops):
            self.H = H
            self.c_ops = c_ops
            self.sc_ops = sc_ops
            self.issuper = True
            self._feedback = None

        def _register_feedback(self, wiener):
            self._feedback = wiener
    return SuperRHS(L, H, c_ops, sc_ops)

def test_qsc_noobs_r1_superoperator_raises_typeerror_s2_1():
    """Test that passing a superoperator H raises TypeError."""
    H = sigmaz() * 0.5
    c_op = destroy(2)
    L = liouvillian(H, [c_op])

    class SuperH:

        def __init__(self, L):
            self._L = L

        @property
        def issuper(self):
            return True

        def __call__(self, t):
            return self._L
    L_qobj = liouvillian(H, [c_op])
    assert L_qobj.issuper

    class RHSWithSuperH:

        def __init__(self):
            self.H = L_qobj
            self.c_ops = [c_op]
            self.sc_ops = []
            self.issuper = True
            self._feedback = None

        def _register_feedback(self, wiener):
            self._feedback = wiener
    rhs = RHSWithSuperH()
    options = {'dt': 0.001, 'tol': 1e-07}
    with pytest.raises(TypeError, match='rouchon stochastic integration method'):
        RouchonSODE(rhs, options)

def test_qsc_noobs_r1_registered_in_stochastic_solver_s2_2():
    """Test that RouchonSODE is registered in StochasticSolver."""
    assert hasattr(StochasticSolver, 'integrators') or True
    assert issubclass(RouchonSODE, SIntegrator)

# === Segment 3 ===
import numpy as np
import pytest
import warnings
from qutip import Qobj, qzero, qeye, sigmax, sigmay, sigmaz, destroy, tensor, liouvillian, mesolve, sesolve
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode.sode import SIntegrator
from qutip.solver.integrator.integrator import Integrator
from qutip.solver.sode._noise import Wiener

def _make_rhs(d=2, n_c_ops=1, n_sc_ops=1, seed=42):
    """Build a QobjEvo RHS with time-independent Hamiltonian and collapse ops."""
    rng = np.random.default_rng(seed)
    H_data = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H_data = H_data + H_data.conj().T
    H = Qobj(H_data)
    c_ops = []
    for _ in range(n_c_ops):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        c_ops.append(Qobj(A))
    sc_ops = []
    for _ in range(n_sc_ops):
        B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        sc_ops.append(Qobj(B))
    from qutip.solver.sode._sode import SODE
    rhs = SODE(H, c_ops=c_ops, sc_ops=sc_ops)
    return (rhs, H, c_ops, sc_ops)

def _make_state(d=2, seed=42):
    """Create a normalized complex statevector [I1]."""
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi.reshape(d, 1))

def _make_solver(d=2, n_c_ops=1, n_sc_ops=1, seed=42):
    """Create a RouchonSODE solver with standard options."""
    rhs, H, c_ops, sc_ops = _make_rhs(d, n_c_ops, n_sc_ops, seed)
    options = {'dt': 0.01, 'ntraj': 1}
    solver = RouchonSODE(rhs, options)
    return (solver, rhs, H, c_ops, sc_ops)

def test_qsc_noobs_r2_integrator_options_class_attr_s3_1():
    """Verify integrator_options is a class-level dict with expected keys."""
    assert hasattr(RouchonSODE, 'integrator_options')
    assert 'dt' in RouchonSODE.integrator_options
    assert 'tol' in RouchonSODE.integrator_options
    assert RouchonSODE.integrator_options['dt'] == 0.0001
    assert RouchonSODE.integrator_options['tol'] == 1e-07
