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
from qutip import qzero, qeye, sigmax, sigmay, sigmaz, destroy, tensor, liouvillian, mesolve, sesolve
from qutip.core.data import dense as _dense
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode.sode import SIntegrator
from qutip.solver.sode._noise import Wiener

def _make_mock_rhs(H, c_ops, sc_ops, issuper=False):
    """Create a mock RHS object with the attributes RouchonSODE expects."""

    class MockRHS:

        def __init__(self):
            self.H = H
            self.c_ops = c_ops
            self.sc_ops = sc_ops
            self.issuper = issuper

        def _register_feedback(self, wiener):
            pass
    return MockRHS()

def test_qsc_noobs_r1_premade_liouvillian_raises_s1_1():
    """
    [O4] RouchonSODE raises TypeError when H is a superoperator (premade Liouvillian).
    """
    from qutip import liouvillian, sigmaz, destroy, QobjEvo
    H = QobjEvo(0.5 * sigmaz())
    c0 = np.sqrt(0.1) * destroy(2)
    L = liouvillian(H, [c0])
    rhs = _make_mock_rhs(L, [c0], [], issuper=True)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 0.001})

def test_qsc_noobs_r1_options_defaults_s1_2():
    """
    [O4] Verify options property returns the integrator_options with dt and tol.
    """
    from qutip import QobjEvo, sigmax, destroy
    H = QobjEvo(0.5 * sigmax())
    c0 = np.sqrt(0.1) * destroy(2)
    rhs = _make_mock_rhs(H, [c0], [])
    solver = RouchonSODE(rhs, {'dt': 0.001})
    opts = solver.options
    assert 'dt' in opts
    assert 'tol' in opts
    assert opts['dt'] == 0.001
    assert opts['tol'] == 1e-07

def test_qsc_noobs_r1_options_setter_s1_3():
    """
    [O4] Verify that setting options updates the internal options dict.
    """
    from qutip import QobjEvo, sigmax, destroy
    H = QobjEvo(0.5 * sigmax())
    c0 = np.sqrt(0.1) * destroy(2)
    rhs = _make_mock_rhs(H, [c0], [])
    solver = RouchonSODE(rhs, {'dt': 0.001})
    solver.options = {'dt': 0.002, 'tol': 1e-06}
    assert solver.options['dt'] == 0.002
    assert solver.options['tol'] == 1e-06

def test_qsc_noobs_r1_registered_in_stochastic_solver_s1_4():
    """
    [O4] RouchonSODE is registered as "rouchon" integrator.
    """
    assert RouchonSODE.__name__ == 'RouchonSODE'
    assert issubclass(RouchonSODE, SIntegrator)

def test_qsc_noobs_r1_integrator_options_class_attr_s1_5():
    """
    [O4] Verify the class-level integrator_options dictionary.
    """
    assert hasattr(RouchonSODE, 'integrator_options')
    opts = RouchonSODE.integrator_options
    assert 'dt' in opts
    assert 'tol' in opts
    assert opts['dt'] == 0.0001
    assert opts['tol'] == 1e-07

def test_qsc_noobs_r1_all_exports_s1_6():
    """
    [O4] Verify __all__ contains RouchonSODE.
    """
    import qutip.solver.sode.rouchon as rouchon_mod
    assert hasattr(rouchon_mod, '__all__')
    assert 'RouchonSODE' in rouchon_mod.__all__

# === Segment 2 ===
import numpy as np
import pytest
import warnings
from qutip import qzero, qeye, sigmax, sigmay, sigmaz, destroy, tensor, liouvillian, mesolve, sesolve, Qobj
from qutip.core.data import dense as _dense
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode.sode import SIntegrator
from qutip.solver.sode._noise import Wiener

class _RHS:
    """Minimal right-hand-side stub for RouchonSODE."""

    def __init__(self, H, c_ops=None, sc_ops=None, issuper=False):
        self.H = H
        self.c_ops = c_ops if c_ops is not None else []
        self.sc_ops = sc_ops if sc_ops is not None else []
        self.issuper = issuper
        self._feedback = None

    def _register_feedback(self, wiener):
        self._feedback = wiener

def _make_simple_rhs_s2(d=2, n_sc=1, seed=42):
    """Build a simple non-super RHS with a diagonal Hamiltonian and collapse ops."""
    rng = np.random.default_rng(seed)
    H = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    H = H + H.dag()
    c_ops = []
    sc_ops = []
    for _ in range(n_sc):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        sc_ops.append(Qobj(A))
    return _RHS(H, c_ops=c_ops, sc_ops=sc_ops, issuper=False)

def _make_super_rhs(d=2, n_sc=1, seed=42):
    """Build a super-operator RHS."""
    rng = np.random.default_rng(seed)
    H = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    H = H + H.dag()
    c_ops = []
    sc_ops = []
    for _ in range(n_sc):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        sc_ops.append(Qobj(A))
    L = liouvillian(H, c_ops)
    return _RHS(L, c_ops=c_ops, sc_ops=sc_ops, issuper=True)

def _make_psi(d=2, seed=42):
    """[I1] Normalized complex statevector with nontrivial phases."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1))

def _make_rho(d=2, seed=42):
    """[I2] Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def test_qsc_noobs_r2_make_operators_super_raises_s2_1():
    """Passing a super-operator (Liouvillian) raises TypeError."""
    L = liouvillian(sigmaz(), [sigmax()])
    rhs = _RHS(L, c_ops=[sigmax()], sc_ops=[sigmax()], issuper=True)
    with pytest.raises(TypeError, match='rouchon stochastic integration method'):
        RouchonSODE(rhs, {'dt': 0.001, 'tol': 1e-07})

def test_qsc_noobs_r2_premade_liouvillian_error_s2_2():
    """Explicitly test the TypeError for premade Liouvillian input."""
    L = liouvillian(sigmaz(), [sigmax()])
    rhs = _RHS(L, c_ops=[sigmax()], sc_ops=[sigmax()], issuper=True)
    with pytest.raises(TypeError) as exc_info:
        RouchonSODE(rhs, {'dt': 0.001, 'tol': 1e-07})
    assert 'rouchon' in str(exc_info.value).lower()
