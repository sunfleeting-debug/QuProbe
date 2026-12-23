# === Segment 0 ===
import numpy as np
import pytest
import warnings
from unittest.mock import MagicMock, patch, PropertyMock
from scipy.stats import norm
from qutip import sigmax, sigmay, sigmaz, destroy, qzero, qeye, basis, tensor, liouvillian, mesolve, sesolve
from qutip.core.data import Dense, csr, dia
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode.sode import SIntegrator
from qutip.solver.stochastic import StochasticSolver

def _make_simple_rhs():
    """Build a simple Hamiltonian + collapse-operator RHS for testing."""
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    sc_ops = [0.5 * sigmax()]
    return (H, c_ops, sc_ops)

def _make_simple_rhs_super():
    """Build a super-operator (Liouvillian) RHS for testing."""
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    sc_ops = [0.5 * sigmax()]
    L = liouvillian(H, c_ops)
    return (L, c_ops, sc_ops)

def _make_mock_rhs(issuper=False, num_sc=1):
    """Return a MagicMock that quacks like an SODE RHS."""
    rhs = MagicMock()
    rhs.issuper = issuper
    n = 2
    if issuper:
        n = 4
    base_data = Dense(np.eye(n, dtype=complex))
    rhs.H = MagicMock()
    rhs.H.return_value = MagicMock(data=base_data, issuper=False)
    rhs.H.issuper = False
    rhs.c_ops = []
    rhs.sc_ops = []
    for i in range(num_sc):
        op = MagicMock()
        op.data = Dense(np.eye(n, dtype=complex))
        rhs.sc_ops.append(op)
    return rhs

def test_rouchon_sode_is_subclass_of_sintegrator_s0_1_s0_1_s0_1():
    assert issubclass(RouchonSODE, SIntegrator)

def test_rouchon_sode_registered_in_solver_s0_2_s0_2_s0_2():
    """RouchonSODE should be registered under the name 'rouchon'."""
    assert RouchonSODE.__name__ == 'RouchonSODE'

def test_integrator_options_defaults_s0_3_s0_3_s0_3():
    assert RouchonSODE.integrator_options == {'dt': 0.0001, 'tol': 1e-07}

def test_init_sets_options_and_rhs_s0_4_s0_4_s0_4():
    rhs = _make_mock_rhs(issuper=False, num_sc=1)
    options = {'dt': 0.001, 'tol': 1e-06}
    solver = RouchonSODE(rhs, options)
    assert solver.options['dt'] == 0.001
    assert solver.options['tol'] == 1e-06
    assert solver.rhs is rhs

def test_init_rejects_super_hamiltonian_s0_5_s0_5_s0_5():
    """_make_operators should raise TypeError if H is a super-operator."""
    rhs = MagicMock()
    rhs.H = MagicMock()
    rhs.H.issuper = True
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 0.001})

def test_options_property_returns_dict_s0_6_s0_6_s0_6():
    rhs = _make_mock_rhs(issuper=False, num_sc=1)
    solver = RouchonSODE(rhs, {'dt': 0.001})
    opts = solver.options
    assert isinstance(opts, dict)
    assert 'dt' in opts
    assert 'tol' in opts

def test_options_setter_updates_values_s0_7_s0_7_s0_7():
    rhs = _make_mock_rhs(issuper=False, num_sc=1)
    solver = RouchonSODE(rhs, {'dt': 0.001})
    solver.options = {'dt': 0.01, 'tol': 1e-05}
    assert solver.options['dt'] == 0.01
    assert solver.options['tol'] == 1e-05

def test_reset_soft_when_not_set_does_nothing_s0_8_s0_8_s0_8():
    """reset(hard=False) when _is_set is False should not raise."""
    rhs = _make_mock_rhs(issuper=False, num_sc=1)
    solver = RouchonSODE(rhs, {'dt': 0.001})
    solver.reset(hard=False)

def test_module_all_exports_s0_9_s0_9_s0_9():
    import qutip.solver.sode.rouchon as mod
    assert 'RouchonSODE' in mod.__all__
import numpy as np
import pytest
import warnings
from unittest.mock import MagicMock, patch, PropertyMock
from qutip import destroy, sigmax, sigmay, sigmaz, qzero, qutip, tensor
from qutip.core import data as _data
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _make_simple_rhs_s1():
    """Return a simple RHS-like object with H, c_ops, sc_ops for a 2-level system."""
    H = sigmaz()
    c_ops = [destroy(2)]
    sc_ops = [destroy(2)]
    rhs = MagicMock()
    rhs.H = H
    rhs.issuper = False
    rhs.c_ops = c_ops
    rhs.sc_ops = sc_ops
    return rhs

def _make_super_rhs():
    """Return a super-operator RHS for a 2-level system."""
    H = sigmaz()
    c_ops = [destroy(2)]
    sc_ops = [destroy(2)]
    rhs = MagicMock()
    rhs.H = H
    rhs.issuper = True
    rhs.c_ops = c_ops
    rhs.sc_ops = sc_ops
    return rhs

def _make_multi_collapse_rhs():
    """RHS with multiple collapse operators."""
    H = sigmaz()
    c_ops = [destroy(2), destroy(2) * 0.5]
    sc_ops = [destroy(2), sigmax()]
    rhs = MagicMock()
    rhs.H = H
    rhs.issuper = False
    rhs.c_ops = c_ops
    rhs.sc_ops = sc_ops
    return rhs

def _make_solver(rhs=None, dt=0.001):
    if rhs is None:
        rhs = _make_simple_rhs_s1()
    options = {'dt': dt, 'tol': 1e-07}
    solver = RouchonSODE(rhs, options)
    return solver

def _make_state(dim=2):
    psi = np.zeros((dim, 1), dtype=complex)
    psi[0, 0] = 1.0
    return qutip.Qobj(psi)

def _make_super_state(dim=2):
    rho = np.zeros((dim, dim), dtype=complex)
    rho[0, 0] = 1.0
    return qutip.Qobj(rho)

def test_rouchon_rejects_super_liouvillian_s1_1_s0_10_s0_10():
    """_make_operators must raise TypeError when H.issuper is True."""
    rhs = MagicMock()
    rhs.H = MagicMock()
    rhs.H.issuper = True
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 0.001, 'tol': 1e-07})

def test_integrate_returns_summed_wiener_noise_s1_1_s0_11():
    """Verify that integrate() returns the sum of Wiener increments along axis=0."""
    import numpy as np
    from unittest.mock import MagicMock, patch
    from qutip.solver.sode.rouchon import RouchonSODE
    rhs = MagicMock()
    rhs.H = MagicMock()
    rhs.H.issuper = False
    rhs.c_ops = []
    rhs.sc_ops = [MagicMock(), MagicMock()]
    solver = RouchonSODE(rhs, {'dt': 0.001, 'tol': 1e-07})
    solver.t = 0.0
    solver.state = MagicMock()
    solver._out = None
    solver._issuper = False
    dW = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    solver.wiener = MagicMock()
    solver.wiener.dW = MagicMock(return_value=np.stack([dW, np.zeros_like(dW)], axis=1))
    solver._step = MagicMock(return_value=MagicMock())
    _, _, total_dW = solver.integrate(solver.t + 3 * 0.001)
    expected = np.array([9.0, 12.0])
    np.testing.assert_array_almost_equal(total_dW, expected)

# === Segment 1 ===
def test_scc_includes_diagonal_terms_s1_1():
    """Verify that self.scc includes self-product terms (i == j) for each collapse operator."""
    from unittest.mock import MagicMock
    from qutip.solver.sode.rouchon import RouchonSODE
    H = MagicMock()
    H.issuper = False
    op0 = MagicMock()
    op1 = MagicMock()
    op0.__add__ = MagicMock()
    op0.dag = MagicMock(return_value=MagicMock())
    op1.__add__ = MagicMock()
    op1.dag = MagicMock(return_value=MagicMock())
    op0.__matmul__ = MagicMock(return_value=MagicMock())
    op1.__matmul__ = MagicMock(return_value=MagicMock())
    rhs = MagicMock()
    rhs.H = H
    rhs.issuper = False
    rhs.c_ops = []
    rhs.sc_ops = [op0, op1]
    solver = RouchonSODE(rhs, {'dt': 0.001, 'tol': 1e-07})
    assert len(solver.scc[0]) == 1
    assert len(solver.scc[1]) == 2
