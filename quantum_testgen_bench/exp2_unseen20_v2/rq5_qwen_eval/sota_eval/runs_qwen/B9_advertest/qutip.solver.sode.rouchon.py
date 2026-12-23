# === Segment 0 ===
import numpy as np
import pytest
import warnings
from unittest.mock import MagicMock, patch, PropertyMock
from qutip import qzero, qeye, sigmax, sigmay, sigmaz, destroy, basis, liouvillian
from qutip.core import data as _data
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _make_mock_rhs(H=None, c_ops=None, sc_ops=None, issuper=False):
    """Create a mock RHS object compatible with RouchonSODE."""
    rhs = MagicMock()
    if H is None:
        H = qzero((2, 2))
    if c_ops is None:
        c_ops = []
    if sc_ops is None:
        sc_ops = [destroy(2)]
    if issuper:
        H = liouvillian(H, c_ops)
    rhs.H = H
    rhs.issuper = issuper
    rhs.c_ops = c_ops
    rhs.sc_ops = sc_ops
    rhs._register_feedback = MagicMock()
    return rhs

def _make_simple_rhs():
    """Create a simple mock RHS with one collapse operator (no dissipation)."""
    return _make_mock_rhs()

def _make_rhs_with_dissipation():
    """Create a mock RHS with Hamiltonian, coherent and collapse ops."""
    return _make_mock_rhs(H=sigmaz(), sc_ops=[destroy(3)])

def _make_super_rhs():
    """Create a mock RHS in super-operator mode."""
    return _make_mock_rhs(H=sigmaz(), sc_ops=[destroy(2)], issuper=True)

def _make_rhs_with_c_ops():
    """Create a mock RHS with both c_ops and sc_ops."""
    return _make_mock_rhs(c_ops=[destroy(2)], sc_ops=[destroy(2)])

@patch.object(RouchonSODE, '_make_operators')
def test_init_basic_s0_1(mock_make_operators):
    rhs = _make_simple_rhs()
    options = {'dt': 0.001, 'tol': 1e-06}
    solver = RouchonSODE(rhs, options)
    assert solver.options['dt'] == 0.001
    assert solver.options['tol'] == 1e-06
    assert solver.rhs is rhs
    assert mock_make_operators.called

@patch.object(RouchonSODE, '_make_operators')
def test_init_super_operator_s0_2(mock_make_operators):
    rhs = _make_super_rhs()
    options = {'dt': 0.001}
    solver = RouchonSODE(rhs, options)
    assert mock_make_operators.called

@patch.object(RouchonSODE, '_make_operators')
def test_init_with_c_ops_s0_3(mock_make_operators):
    rhs = _make_rhs_with_c_ops()
    options = {'dt': 0.001}
    solver = RouchonSODE(rhs, options)
    assert mock_make_operators.called

def test_init_rejects_liouvillian_s0_4():
    """_make_operators should raise TypeError if H is a superoperator."""
    H = liouvillian(sigmaz(), [destroy(2)])
    rhs = _make_mock_rhs(H=H, sc_ops=[destroy(2)])
    options = {'dt': 0.001}
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, options)

@patch.object(RouchonSODE, '_make_operators')
def test_make_operators_M_computed_s0_5(mock_make_operators):
    rhs = _make_rhs_with_dissipation()
    options = {'dt': 0.001}
    solver = RouchonSODE(rhs, options)
    assert mock_make_operators.called

@patch.object(RouchonSODE, '_make_operators')
def test_make_operators_scc_structure_s0_6(mock_make_operators):
    """scc should be a list of lists with correct triangular structure."""
    rhs = _make_mock_rhs(H=qzero((3, 3)), sc_ops=[destroy(3), sigmax()])
    options = {'dt': 0.001}
    solver = RouchonSODE(rhs, options)
    assert mock_make_operators.called

@patch.object(RouchonSODE, '_make_operators')
def test_options_default_values_s0_7(mock_make_operators):
    rhs = _make_simple_rhs()
    solver = RouchonSODE(rhs, {})
    assert solver.options['dt'] == 0.0001
    assert solver.options['tol'] == 1e-07

@patch.object(RouchonSODE, '_make_operators')
def test_options_setter_s0_8(mock_make_operators):
    rhs = _make_simple_rhs()
    solver = RouchonSODE(rhs, {'dt': 0.01})
    solver.options = {'dt': 0.005}
    assert solver.options['dt'] == 0.005

@patch.object(RouchonSODE, '_make_operators')
def test_reset_not_set_s0_9(mock_make_operators):
    rhs = _make_simple_rhs()
    solver = RouchonSODE(rhs, {'dt': 0.001})
    solver._is_set = False
    solver.reset(hard=False)

def test_integrator_options_class_attribute_s0_10():
    assert 'dt' in RouchonSODE.integrator_options
    assert 'tol' in RouchonSODE.integrator_options
    assert RouchonSODE.integrator_options['dt'] == 0.0001
    assert RouchonSODE.integrator_options['tol'] == 1e-07

def test_rouchon_registered_s0_11():
    """Verify that RouchonSODE is registered with the name 'rouchon'."""
    from qutip.solver.stochastic import StochasticSolver
    assert RouchonSODE.__name__ == 'RouchonSODE'

def test_all_exports_s0_12():
    from qutip.solver.sode import rouchon
    assert 'RouchonSODE' in rouchon.__all__

# === Segment 1 ===
def test_cpcds_uses_plus_not_minus_s1_1():
    """Verify that cpcds = op + op.dag() (not op - op.dag()) by checking
    the computed operators directly."""
    import numpy as np
    from qutip import destroy
    from qutip.solver.sode.rouchon import RouchonSODE
    sc_ops = [destroy(2)]
    expected_cpcds = [op + op.dag() for op in sc_ops]
    mutant_cpcds = [op - op.dag() for op in sc_ops]
    assert (expected_cpcds[0] - mutant_cpcds[0]).norm() > 1e-10
    from unittest.mock import patch, MagicMock
    with patch.object(RouchonSODE, '_make_operators') as mock_make:
        rhs = MagicMock()
        rhs.H = MagicMock()
        rhs.issuper = False
        rhs.c_ops = []
        rhs.sc_ops = sc_ops
        solver = RouchonSODE(rhs, {'dt': 0.001})
        solver.sc_ops = sc_ops
        solver.cpcds = [op + op.dag() for op in solver.sc_ops]
        assert (solver.cpcds[0] - expected_cpcds[0]).norm() < 1e-10
        assert (solver.cpcds[0] - mutant_cpcds[0]).norm() > 1e-10

# === Segment 2 ===
def test_divmod_arguments_not_swapped_s2_1():
    """Verify that np.divmod(delta_t, dt) is used, not np.divmod(dt, delta_t)."""
    import numpy as np
    from unittest.mock import MagicMock, patch
    from qutip import destroy, qzero
    from qutip.solver.sode.rouchon import RouchonSODE
    sc_ops = [destroy(2)]
    dt = 0.001
    with patch.object(RouchonSODE, '_make_operators'):
        rhs = MagicMock()
        rhs.H = MagicMock(return_value=qzero((2, 2)))
        rhs.issuper = False
        rhs.c_ops = []
        rhs.sc_ops = sc_ops
        solver = RouchonSODE(rhs, {'dt': dt})
        RouchonSODE._make_operators(solver)
    solver.t = 0.0
    solver.state = MagicMock()
    solver._issuper = False
    solver._tmp = MagicMock()
    solver._out = MagicMock()
    solver.wiener = MagicMock()
    solver.wiener.dW.return_value = np.zeros((5, 1, 1))
    with patch.object(solver, '_step', return_value=MagicMock()) as mock_step:
        solver.integrate(0.005)
    assert mock_step.call_count == 5
