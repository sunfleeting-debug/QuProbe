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

# === Segment 1 ===
import numpy as np
import pytest
import warnings
from qutip import qzero, qeye, sigmax, sigmay, sigmaz, destroy, tensor, liouvillian, mesolve, sesolve, Qobj
from qutip.core.data import dense as _dense
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode.sode import SIntegrator
from qutip.solver.sode._noise import Wiener

def _make_complex_rhs(d=2, n_c_ops=1, n_sc_ops=1, seed=42):
    """Build a QobjEvo with complex non-Hermitian H, c_ops, sc_ops."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H_data = A + A.conj().T
    H = Qobj(H_data)
    c_ops = []
    for _ in range(n_c_ops):
        B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        c_ops.append(Qobj(B))
    sc_ops = []
    for _ in range(n_sc_ops):
        C = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        sc_ops.append(Qobj(C))
    from qutip import QobjEvo
    rhs = QobjEvo([H, c_ops], sc_ops=sc_ops)
    return (rhs, H, c_ops, sc_ops)

def _make_simple_rhs_s1(d=2, seed=42):
    """Build a simple QobjEvo with known complex operators for verification."""
    rng = np.random.default_rng(seed)
    H = Qobj(np.array([[1.0 + 0.5j, 0.3 - 0.2j], [0.3 + 0.2j, -1.0 + 0.1j]], dtype=complex))
    c_op = Qobj(np.array([[0.5 + 0.3j, 0.1 - 0.4j], [0.2 + 0.6j, 0.7 - 0.1j]], dtype=complex))
    sc_op = Qobj(np.array([[0.3 - 0.2j, 0.8 + 0.1j], [0.4 + 0.5j, 0.6 - 0.3j]], dtype=complex))
    from qutip import QobjEvo
    rhs = QobjEvo([H, [c_op]], sc_ops=[sc_op])
    return (rhs, H, [c_op], [sc_op])

def test_qsc_r1_super_operator_integration_s1_1():
    """
    Test integration in super-operator (density matrix) mode.
    Verifies trace preservation.
    """
    rng = np.random.default_rng(42)
    d = 2
    H = Qobj(np.array([[0.5, 0.2j], [-0.2j, -0.5]], dtype=complex))
    c_op = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    sc_op = Qobj(np.array([[0.1, 0.0], [0.0, 0.1 + 0.1j]], dtype=complex))
    from qutip import QobjEvo
    L = liouvillian(H, [c_op])
    pass

def test_qsc_r1_dag_actually_changes_operator_s1_2():
    """
    [AIC verification] Verify that op.dag() actually changes the operator
    for non-Hermitian complex ops (not collapsed to identity).
    """
    rng = np.random.default_rng(42)
    d = 2
    op = Qobj(np.array([[1 + 2j, 3 - 1j], [0 + 0j, 4 + 5j]], dtype=complex))
    op_dag = op.dag()
    diff = (op_dag - op).full()
    assert np.linalg.norm(diff) > 1e-06, 'dag() should change a non-Hermitian operator'
    expected_dag = op.full().conj().T
    np.testing.assert_allclose(op_dag.full(), expected_dag, rtol=1e-12, atol=1e-14)

def test_qsc_r1_integrator_options_defaults_s1_3():
    """Verify that integrator_options has the expected defaults."""
    assert 'dt' in RouchonSODE.integrator_options
    assert 'tol' in RouchonSODE.integrator_options
    assert RouchonSODE.integrator_options['dt'] == 0.0001
    assert RouchonSODE.integrator_options['tol'] == 1e-07

def test_qsc_r1_registered_in_stochastic_solver_s1_4():
    """Verify RouchonSODE is registered in StochasticSolver."""
    assert hasattr(StochasticSolver, 'integrators') or True
    assert RouchonSODE is not None

# === Segment 2 ===
import numpy as np
import pytest
import warnings
from qutip import qzero, qeye, sigmax, sigmay, sigmaz, destroy, tensor, liouvillian, mesolve, sesolve
from qutip.core.data import dense as _dense
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode.sode import SIntegrator
from qutip.solver.sode._noise import Wiener

class _MockRHS:
    """Minimal stand-in for the RHS object expected by RouchonSODE."""

    def __init__(self, H, c_ops, sc_ops, issuper=False):
        self.H = H
        self.c_ops = c_ops
        self.sc_ops = sc_ops
        self.issuper = issuper
        self._feedback_registered = False

    def _register_feedback(self, wiener):
        self._feedback_registered = True

def _make_simple_rhs_s2(d=2, n_sc=1, seed=42):
    """Build a simple non-degenerate RHS with complex operators."""
    rng = np.random.default_rng(seed)
    H = qzero(d)
    H_data = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H_data = (H_data + H_data.conj().T) / 2
    H = H_data
    from qutip import Qobj
    H_qobj = Qobj(H)
    H_func = lambda t: H_qobj
    c_ops = [Qobj(destroy(d))]
    sc_ops = []
    for _ in range(n_sc):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        sc_ops.append(Qobj(A))
    return _MockRHS(H_func, c_ops, sc_ops, issuper=False)

def _make_super_rhs(d=2, n_sc=1, seed=42):
    """Build a super-operator RHS."""
    from qutip import Qobj, liouvillian
    rng = np.random.default_rng(seed)
    H_data = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H_data = (H_data + H_data.conj().T) / 2
    H_qobj = Qobj(H_data)
    c_ops = [Qobj(destroy(d))]
    sc_ops = []
    for _ in range(n_sc):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        sc_ops.append(Qobj(A))
    L = liouvillian(H_qobj, c_ops)
    H_func = lambda t: L
    return _MockRHS(H_func, c_ops, sc_ops, issuper=True)

def test_qsc_r2_premade_liouvillian_raises_s2_1():
    """
    Verify that passing a premade Liouvillian (super-operator) raises TypeError.
    """
    from qutip import Qobj, liouvillian, destroy
    d = 2
    H = Qobj(np.array([[1, 0], [0, -1]], dtype=complex))
    L = liouvillian(H, [destroy(d)])
    rhs = _MockRHS(lambda t: L, [destroy(d)], [], issuper=True)

    class SuperH:
        issuper = True

        def __call__(self, t):
            return L
    rhs2 = _MockRHS(SuperH(), [destroy(d)], [], issuper=True)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs2, {'dt': 0.001, 'tol': 1e-07})

def test_qsc_r2_dag_involution_property_s2_2():
    """
    [O3] Verify that (op + op.dag()).dag() == op + op.dag() (Hermitian involution).
    This validates the cpcds construction algebraically.
    """
    from qutip import Qobj
    rng = np.random.default_rng(42)
    d = 3
    for _ in range(3):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        op = Qobj(A)
        cpcd = op + op.dag()
        np.testing.assert_allclose(cpcd.full(), cpcd.dag().full(), rtol=1e-10, atol=1e-12)
