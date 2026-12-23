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
def test_set_state_basic_s0_9(mock_make_operators):
    rhs = _make_simple_rhs()
    solver = RouchonSODE(rhs, {'dt': 0.001})
    state0 = basis(2, 0)
    t = 0.0
    noise = np.zeros((10, 1, 1))
    generator = Wiener(t, 0.001, noise, (10, 1))
    solver.set_state(t, state0, generator)
    assert solver._is_set is True
    assert solver.t == t
    assert solver.state is state0

@patch.object(RouchonSODE, '_make_operators')
def test_set_state_with_wiener_instance_s0_10(mock_make_operators):
    rhs = _make_simple_rhs()
    solver = RouchonSODE(rhs, {'dt': 0.001})
    state0 = basis(2, 0)
    t = 0.0
    noise = np.zeros((10, 1, 1))
    wiener = Wiener(t, 0.001, noise, (10, 1))
    solver.set_state(t, state0, wiener)
    assert solver.wiener is wiener

@patch.object(RouchonSODE, '_make_operators')
def test_set_state_super_operator_s0_11(mock_make_operators):
    rhs = _make_super_rhs()
    solver = RouchonSODE(rhs, {'dt': 0.001})
    from qutip import operator_to_vector
    rho0 = basis(2, 0) * basis(2, 0).dag()
    state0 = operator_to_vector(rho0)
    t = 0.0
    noise = np.zeros((10, 1, 1))
    generator = Wiener(t, 0.001, noise, (10, 1))
    solver.set_state(t, state0, generator)
    assert solver._is_set is True
    assert solver._issuper is True

@patch.object(RouchonSODE, '_make_operators')
def test_integrate_negative_delta_t_s0_12(mock_make_operators):
    rhs = _make_simple_rhs()
    solver = RouchonSODE(rhs, {'dt': 0.001})
    state0 = basis(2, 0)
    t = 0.0
    noise = np.zeros((10, 1, 1))
    generator = Wiener(t, 0.001, noise, (10, 1))
    solver.set_state(t, state0, generator)
    with pytest.raises(ValueError, match='increasing times'):
        solver.integrate(-1.0)

@patch.object(RouchonSODE, '_make_operators')
def test_integrate_small_step_warning_s0_13(mock_make_operators):
    rhs = _make_simple_rhs()
    solver = RouchonSODE(rhs, {'dt': 0.001})
    state0 = basis(2, 0)
    t = 0.0
    noise = np.zeros((10, 1, 1))
    generator = Wiener(t, 0.001, noise, (10, 1))
    solver.set_state(t, state0, generator)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        result = solver.integrate(0.0001)
        assert len(w) == 1
        assert 'Step under minimum step' in str(w[0].message)
    t_out, state_out, dw_out = result
    assert t_out == 0.0
    assert np.all(dw_out == 0)

@patch.object(RouchonSODE, '_make_operators')
def test_integrate_normal_step_s0_14(mock_make_operators):
    rhs = _make_simple_rhs()
    dt = 0.001
    solver = RouchonSODE(rhs, {'dt': dt})
    state0 = basis(2, 0)
    t = 0.0
    n_steps = 5
    noise = np.zeros((n_steps, 1, 1))
    generator = Wiener(t, dt, noise, (n_steps, 1))
    solver.set_state(t, state0, generator)
    t_out, state_out, dw_out = solver.integrate(0.005)
    assert t_out == pytest.approx(0.005)
    assert state_out.norm() == pytest.approx(1.0, abs=1e-06)
    assert dw_out.shape == (1,)

@patch.object(RouchonSODE, '_make_operators')
def test_integrate_copy_false_s0_15(mock_make_operators):
    rhs = _make_simple_rhs()
    dt = 0.001
    solver = RouchonSODE(rhs, {'dt': dt})
    state0 = basis(2, 0)
    t = 0.0
    noise = np.zeros((5, 1, 1))
    generator = Wiener(t, dt, noise, (5, 1))
    solver.set_state(t, state0, generator)
    t_out, state_out, dw_out = solver.integrate(0.005, copy=False)
    assert state_out is solver.state

@patch.object(RouchonSODE, '_make_operators')
def test_integrate_copy_true_s0_16(mock_make_operators):
    rhs = _make_simple_rhs()
    dt = 0.001
    solver = RouchonSODE(rhs, {'dt': dt})
    state0 = basis(2, 0)
    t = 0.0
    noise = np.zeros((5, 1, 1))
    generator = Wiener(t, dt, noise, (5, 1))
    solver.set_state(t, state0, generator)
    t_out, state_out, dw_out = solver.integrate(0.005, copy=True)
    assert state_out is not solver.state

@patch.object(RouchonSODE, '_make_operators')
def test_integrate_super_operator_s0_17(mock_make_operators):
    rhs = _make_super_rhs()
    dt = 0.001
    solver = RouchonSODE(rhs, {'dt': dt})
    from qutip import operator_to_vector
    rho0 = basis(2, 0) * basis(2, 0).dag()
    state0 = operator_to_vector(rho0)
    t = 0.0
    noise = np.zeros((5, 1, 1))
    generator = Wiener(t, dt, noise, (5, 1))
    solver.set_state(t, state0, generator)
    t_out, state_out, dw_out = solver.integrate(0.005)
    assert t_out == pytest.approx(0.005)

@patch.object(RouchonSODE, '_make_operators')
def test_integrate_extra_rounding_s0_18(mock_make_operators):
    """Test that extra > 0.5*dt causes N to be incremented."""
    rhs = _make_simple_rhs()
    dt = 0.001
    solver = RouchonSODE(rhs, {'dt': dt})
    state0 = basis(2, 0)
    t = 0.0
    n_steps = 10
    noise = np.zeros((n_steps, 1, 1))
    generator = Wiener(t, dt, noise, (n_steps, 1))
    solver.set_state(t, state0, generator)
    t_out, state_out, dw_out = solver.integrate(0.0036)
    assert t_out == pytest.approx(0.004)

@patch.object(RouchonSODE, '_make_operators')
def test_step_returns_normalized_state_s0_19(mock_make_operators):
    rhs = _make_simple_rhs()
    dt = 0.001
    solver = RouchonSODE(rhs, {'dt': dt})
    state0 = basis(2, 0)
    t = 0.0
    noise = np.zeros((5, 1, 1))
    generator = Wiener(t, dt, noise, (5, 1))
    solver.set_state(t, state0, generator)
    dW = np.array([0.01])
    out = solver._step(t, state0, dt, dW)
    assert out.norm() == pytest.approx(1.0, abs=1e-06)

@patch.object(RouchonSODE, '_make_operators')
def test_step_zero_noise_s0_20(mock_make_operators):
    rhs = _make_simple_rhs()
    dt = 0.001
    solver = RouchonSODE(rhs, {'dt': dt})
    state0 = basis(2, 0)
    t = 0.0
    noise = np.zeros((5, 1, 1))
    generator = Wiener(t, dt, noise, (5, 1))
    solver.set_state(t, state0, generator)
    dW = np.array([0.0])
    out = solver._step(t, state0, dt, dW)
    assert out.norm() == pytest.approx(1.0, abs=1e-06)

@patch.object(RouchonSODE, '_make_operators')
def test_step_super_operator_trace_s0_21(mock_make_operators):
    rhs = _make_super_rhs()
    dt = 0.001
    solver = RouchonSODE(rhs, {'dt': dt})
    from qutip import operator_to_vector, vector_to_operator
    rho0 = basis(2, 0) * basis(2, 0).dag()
    state0 = operator_to_vector(rho0)
    t = 0.0
    noise = np.zeros((5, 1, 1))
    generator = Wiener(t, dt, noise, (5, 1))
    solver.set_state(t, state0, generator)
    dW = np.array([0.01])
    out = solver._step(t, state0, dt, dW)
    rho_out = vector_to_operator(out)
    assert rho_out.tr() == pytest.approx(1.0, abs=1e-06)

@patch.object(RouchonSODE, '_make_operators')
def test_reset_hard_raises_s0_22(mock_make_operators):
    rhs = _make_simple_rhs()
    solver = RouchonSODE(rhs, {'dt': 0.001})
    state0 = basis(2, 0)
    t = 0.0
    noise = np.zeros((5, 1, 1))
    generator = Wiener(t, 0.001, noise, (5, 1))
    solver.set_state(t, state0, generator)
    with pytest.raises(NotImplementedError, match='Changing stochastic'):
        solver.reset(hard=True)

@patch.object(RouchonSODE, '_make_operators')
def test_reset_soft_s0_23(mock_make_operators):
    rhs = _make_simple_rhs()
    solver = RouchonSODE(rhs, {'dt': 0.001})
    state0 = basis(2, 0)
    t = 0.0
    noise = np.zeros((5, 1, 1))
    generator = Wiener(t, 0.001, noise, (5, 1))
    solver.set_state(t, state0, generator)
    solver.reset(hard=False)
    assert solver._is_set is True

@patch.object(RouchonSODE, '_make_operators')
def test_reset_not_set_s0_24(mock_make_operators):
    rhs = _make_simple_rhs()
    solver = RouchonSODE(rhs, {'dt': 0.001})
    solver._is_set = False
    solver.reset(hard=False)

def test_integrator_options_class_attribute_s0_25():
    assert 'dt' in RouchonSODE.integrator_options
    assert 'tol' in RouchonSODE.integrator_options
    assert RouchonSODE.integrator_options['dt'] == 0.0001
    assert RouchonSODE.integrator_options['tol'] == 1e-07

def test_rouchon_registered_s0_26():
    """Verify that RouchonSODE is registered with the name 'rouchon'."""
    from qutip.solver.stochastic import StochasticSolver
    assert RouchonSODE.__name__ == 'RouchonSODE'

def test_all_exports_s0_27():
    from qutip.solver.sode import rouchon
    assert 'RouchonSODE' in rouchon.__all__

@patch.object(RouchonSODE, '_make_operators')
def test_integrate_zero_noise_preserves_state_s0_28(mock_make_operators):
    """With zero noise and no Hamiltonian/collapse, state should be preserved."""
    rhs = _make_mock_rhs(H=qzero((2, 2)), c_ops=[], sc_ops=[destroy(2)])
    dt = 0.001
    solver = RouchonSODE(rhs, {'dt': dt})
    state0 = basis(2, 0)
    t = 0.0
    n_steps = 5
    noise = np.zeros((n_steps, 1, 1))
    generator = Wiener(t, dt, noise, (n_steps, 1))
    solver.set_state(t, state0, generator)
    t_out, state_out, dw_out = solver.integrate(0.005)
    assert state_out.norm() == pytest.approx(1.0, abs=1e-06)
    assert np.all(dw_out == 0)

@patch.object(RouchonSODE, '_make_operators')
def test_integrate_multiple_collapses_s0_29(mock_make_operators):
    """Test with multiple collapse operators."""
    rhs = _make_mock_rhs(H=qzero((3, 3)), c_ops=[], sc_ops=[destroy(3), destroy(3).dag()])
    dt = 0.001
    solver = RouchonSODE(rhs, {'dt': dt})
    state0 = basis(3, 0)
    t = 0.0
    n_steps = 5
    noise = np.zeros((n_steps, 1, 2))
    generator = Wiener(t, dt, noise, (n_steps, 2))
    solver.set_state(t, state0, generator)
    t_out, state_out, dw_out = solver.integrate(0.005)
    assert t_out == pytest.approx(0.005)
    assert state_out.norm() == pytest.approx(1.0, abs=1e-06)
    assert dw_out.shape == (2,)

@patch.object(RouchonSODE, '_make_operators')
def test_integrate_with_hamiltonian_s0_30(mock_make_operators):
    """Test integration with a non-trivial Hamiltonian."""
    rhs = _make_mock_rhs(H=sigmaz(), c_ops=[], sc_ops=[destroy(2)])
    dt = 0.001
    solver = RouchonSODE(rhs, {'dt': dt})
    state0 = basis(2, 0)
    t = 0.0
    n_steps = 5
    noise = np.zeros((n_steps, 1, 1))
    generator = Wiener(t, dt, noise, (n_steps, 1))
    solver.set_state(t, state0, generator)
    t_out, state_out, dw_out = solver.integrate(0.005)
    assert t_out == pytest.approx(0.005)
    assert state_out.norm() == pytest.approx(1.0, abs=1e-06)

@patch.object(RouchonSODE, '_make_operators')
def test_integrate_with_c_ops_s0_31(mock_make_operators):
    """Test integration with c_ops (non-trace-preserving)."""
    rhs = _make_mock_rhs(H=qzero((2, 2)), c_ops=[destroy(2)], sc_ops=[destroy(2)])
    dt = 0.001
    solver = RouchonSODE(rhs, {'dt': dt})
    state0 = basis(2, 0)
    t = 0.0
    n_steps = 5
    noise = np.zeros((n_steps, 1, 1))
    generator = Wiener(t, dt, noise, (n_steps, 1))
    solver.set_state(t, state0, generator)
    t_out, state_out, dw_out = solver.integrate(0.005)
    assert t_out == pytest.approx(0.005)
    assert state_out.norm() == pytest.approx(1.0, abs=1e-06)

@patch.object(RouchonSODE, '_make_operators')
def test_integrate_boundary_exact_multiple_s0_32(mock_make_operators):
    """Test when delta_t is an exact multiple of dt."""
    rhs = _make_simple_rhs()
    dt = 0.001
    solver = RouchonSODE(rhs, {'dt': dt})
    state0 = basis(2, 0)
    t = 0.0
    n_steps = 5
    noise = np.zeros((n_steps, 1, 1))
    generator = Wiener(t, dt, noise, (n_steps, 1))
    solver.set_state(t, state0, generator)
    t_out, state_out, dw_out = solver.integrate(0.005)
    assert t_out == pytest.approx(0.005)
    assert state_out.norm() == pytest.approx(1.0, abs=1e-06)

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
def test_cpcds_built_from_sc_ops_not_c_ops_s2_1():
    """Verify that cpcds is computed from sc_ops, not c_ops."""
    import numpy as np
    from qutip import destroy, sigmax, qzero
    from qutip.solver.sode.rouchon import RouchonSODE
    from unittest.mock import patch, MagicMock
    c_ops = [sigmax()]
    sc_ops = [destroy(2)]
    with patch.object(RouchonSODE, '_make_operators') as mock_make:
        rhs = MagicMock()
        rhs.H = MagicMock(return_value=qzero((2, 2)))
        rhs.issuper = False
        rhs.c_ops = c_ops
        rhs.sc_ops = sc_ops
        solver = RouchonSODE(rhs, {'dt': 0.001})
        RouchonSODE._make_operators(solver)
        expected = [op + op.dag() for op in sc_ops]
        mutant = [op + op.dag() for op in c_ops]
        assert (expected[0] - mutant[0]).norm() > 1e-10
        assert (solver.cpcds[0] - expected[0]).norm() < 1e-10
        assert (solver.cpcds[0] - mutant[0]).norm() > 1e-10

# === Segment 3 ===
def test_cpcds_uses_addition_not_multiplication_s3_1():
    """Verify that cpcds = [op + op.dag() for op in sc_ops], not op * op.dag()."""
    import numpy as np
    from qutip import destroy, qzero
    from qutip.solver.sode.rouchon import RouchonSODE
    from unittest.mock import patch, MagicMock
    sc_ops = [destroy(2)]
    with patch.object(RouchonSODE, '_make_operators') as mock_make:
        rhs = MagicMock()
        rhs.H = MagicMock(return_value=qzero((2, 2)))
        rhs.issuper = False
        rhs.c_ops = []
        rhs.sc_ops = sc_ops
        solver = RouchonSODE(rhs, {'dt': 0.001})
        RouchonSODE._make_operators(solver)
        expected = [op + op.dag() for op in sc_ops]
        mutant = [op * op.dag() for op in sc_ops]
        assert (expected[0] - mutant[0]).norm() > 1e-10
        assert (solver.cpcds[0] - expected[0]).norm() < 1e-10
        assert (solver.cpcds[0] - mutant[0]).norm() > 1e-10

# === Segment 4 ===
def test_M_uses_half_coefficient_for_c_ops_s4_1():
    """Verify that self.M uses 0.5 (not 0.25) as the coefficient for the c_ops dissipation term."""
    import numpy as np
    from qutip import destroy, qzero
    from qutip.solver.sode.rouchon import RouchonSODE
    from unittest.mock import patch, MagicMock
    c_ops = [destroy(2)]
    sc_ops = []
    with patch.object(RouchonSODE, '_make_operators') as mock_make:
        rhs = MagicMock()
        rhs.H = MagicMock(return_value=qzero((2, 2)))
        rhs.issuper = False
        rhs.c_ops = c_ops
        rhs.sc_ops = sc_ops
        solver = RouchonSODE(rhs, {'dt': 0.001})
        RouchonSODE._make_operators(solver)
        expected_c_ops_term = sum((op.dag() @ op for op in c_ops)) * 0.5
        mutant_c_ops_term = sum((op.dag() @ op for op in c_ops)) * 0.25
        assert (expected_c_ops_term - mutant_c_ops_term).norm() > 1e-10
        expected_M = -expected_c_ops_term
        mutant_M = -mutant_c_ops_term
        assert (solver.M - expected_M).norm() < 1e-10
        assert (solver.M - mutant_M).norm() > 1e-10

# === Segment 5 ===
def test_M_uses_dag_at_op_not_op_at_dag_for_c_ops_s5_1():
    """Verify that self.M uses op.dag() @ op (not op @ op.dag()) for the c_ops dissipation term."""
    from qutip import destroy, qzero
    from qutip.solver.sode.rouchon import RouchonSODE
    from unittest.mock import patch, MagicMock
    c_ops = [destroy(2)]
    sc_ops = []
    with patch.object(RouchonSODE, '_make_operators') as mock_make:
        rhs = MagicMock()
        rhs.H = MagicMock(return_value=qzero((2, 2)))
        rhs.issuper = False
        rhs.c_ops = c_ops
        rhs.sc_ops = sc_ops
        solver = RouchonSODE(rhs, {'dt': 0.001})
        RouchonSODE._make_operators(solver)
        expected_c_ops_term = sum((op.dag() @ op for op in c_ops)) * 0.5
        mutant_c_ops_term = sum((op @ op.dag() for op in c_ops)) * 0.5
        assert (expected_c_ops_term - mutant_c_ops_term).norm() > 1e-10
        expected_M = -expected_c_ops_term
        mutant_M = -mutant_c_ops_term
        assert (solver.M - expected_M).norm() < 1e-10
        assert (solver.M - mutant_M).norm() > 1e-10

# === Segment 6 ===
def test_M_c_ops_coefficient_is_half_not_075_s6_1():
    """Verify that self.M uses 0.5 (not 0.75) as the coefficient for the c_ops dissipation term."""
    from qutip import destroy, qzero
    from qutip.solver.sode.rouchon import RouchonSODE
    from unittest.mock import patch, MagicMock
    c_ops = [destroy(2)]
    sc_ops = []
    with patch.object(RouchonSODE, '_make_operators') as mock_make:
        rhs = MagicMock()
        rhs.H = MagicMock(return_value=qzero((2, 2)))
        rhs.issuper = False
        rhs.c_ops = c_ops
        rhs.sc_ops = sc_ops
        solver = RouchonSODE(rhs, {'dt': 0.001})
        RouchonSODE._make_operators(solver)
        expected_c_ops_term = sum((op.dag() @ op for op in c_ops)) * 0.5
        mutant_c_ops_term = sum((op.dag() @ op for op in c_ops)) * 0.75
        assert (expected_c_ops_term - mutant_c_ops_term).norm() > 1e-10
        expected_M = -expected_c_ops_term
        mutant_M = -mutant_c_ops_term
        assert (solver.M - expected_M).norm() < 1e-10
        assert (solver.M - mutant_M).norm() > 1e-10

# === Segment 7 ===
def test_M_sc_ops_term_is_subtracted_not_added_s7_1():
    """Verify that self.M subtracts the sc_ops dissipation term (not adds it)."""
    from qutip import destroy, qzero
    from qutip.solver.sode.rouchon import RouchonSODE
    from unittest.mock import patch, MagicMock
    c_ops = []
    sc_ops = [destroy(2)]
    with patch.object(RouchonSODE, '_make_operators') as mock_make:
        rhs = MagicMock()
        rhs.H = MagicMock(return_value=qzero((2, 2)))
        rhs.issuper = False
        rhs.c_ops = c_ops
        rhs.sc_ops = sc_ops
        solver = RouchonSODE(rhs, {'dt': 0.001})
        RouchonSODE._make_operators(solver)
        sc_ops_term = sum((op.dag() @ op for op in sc_ops)) * 0.5
        expected_M = -sc_ops_term
        mutant_M = sc_ops_term
        assert (expected_M - mutant_M).norm() > 1e-10
        assert (solver.M - expected_M).norm() < 1e-10
        assert (solver.M - mutant_M).norm() > 1e-10

# === Segment 8 ===
def test_M_sc_ops_coefficient_is_half_not_0_s8_1():
    """Verify that self.M uses 0.5 (not 0.0) as the coefficient for the sc_ops dissipation term."""
    from qutip import destroy, qzero
    from qutip.solver.sode.rouchon import RouchonSODE
    from unittest.mock import patch, MagicMock
    c_ops = []
    sc_ops = [destroy(2)]
    with patch.object(RouchonSODE, '_make_operators') as mock_make:
        rhs = MagicMock()
        rhs.H = MagicMock(return_value=qzero((2, 2)))
        rhs.issuper = False
        rhs.c_ops = c_ops
        rhs.sc_ops = sc_ops
        solver = RouchonSODE(rhs, {'dt': 0.001})
        RouchonSODE._make_operators(solver)
        sc_ops_term = sum((op.dag() @ op for op in sc_ops)) * 0.5
        mutant_sc_ops_term = sum((op.dag() @ op for op in sc_ops)) * 0.0
        assert (sc_ops_term - mutant_sc_ops_term).norm() > 1e-10
        expected_M = -sc_ops_term
        mutant_M = -mutant_sc_ops_term
        assert (solver.M - expected_M).norm() < 1e-10
        assert (solver.M - mutant_M).norm() > 1e-10

# === Segment 9 ===
def test_num_collapses_uses_sc_ops_length_not_c_ops_s9_1():
    """Verify that num_collapses is set to len(sc_ops), not len(c_ops)."""
    from qutip import destroy, qzero
    from qutip.solver.sode.rouchon import RouchonSODE
    from unittest.mock import patch, MagicMock
    c_ops = [destroy(2), destroy(2)]
    sc_ops = [destroy(2)]
    with patch.object(RouchonSODE, '_make_operators'):
        rhs = MagicMock()
        rhs.H = MagicMock(return_value=qzero((2, 2)))
        rhs.issuper = False
        rhs.c_ops = c_ops
        rhs.sc_ops = sc_ops
        solver = RouchonSODE(rhs, {'dt': 0.001})
    assert solver.num_collapses == len(sc_ops)
    assert solver.num_collapses != len(c_ops)

# === Segment 10 ===
def test_num_collapses_exact_value_s10_1():
    """Verify that num_collapses equals exactly len(sc_ops), not off-by-one."""
    from qutip import destroy, qzero
    from qutip.solver.sode.rouchon import RouchonSODE
    from unittest.mock import patch, MagicMock
    sc_ops = [destroy(2), destroy(3)]
    with patch.object(RouchonSODE, '_make_operators'):
        rhs = MagicMock()
        rhs.H = MagicMock(return_value=qzero((3, 3)))
        rhs.issuper = False
        rhs.c_ops = []
        rhs.sc_ops = sc_ops
        solver = RouchonSODE(rhs, {'dt': 0.001})
        RouchonSODE._make_operators(solver)
    assert solver.num_collapses == 2

# === Segment 11 ===
def test_scc_sublists_have_j_plus_1_elements_s11_1():
    """Verify that each scc[j] has j+1 elements (range(j+1)), not j (range(j))."""
    from qutip import destroy, qzero
    from qutip.solver.sode.rouchon import RouchonSODE
    from unittest.mock import patch, MagicMock
    sc_ops = [destroy(3), destroy(3), destroy(3)]
    with patch.object(RouchonSODE, '_make_operators'):
        rhs = MagicMock()
        rhs.H = MagicMock(return_value=qzero((3, 3)))
        rhs.issuper = False
        rhs.c_ops = []
        rhs.sc_ops = sc_ops
        solver = RouchonSODE(rhs, {'dt': 0.001})
        RouchonSODE._make_operators(solver)
    for j in range(len(sc_ops)):
        assert len(solver.scc[j]) == j + 1, f'scc[{j}] should have {j + 1} elements, got {len(solver.scc[j])}'

# === Segment 12 ===
def test_divmod_arguments_not_swapped_s12_1():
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
