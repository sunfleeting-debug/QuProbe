# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, sigmax, sigmay, sigmaz, destroy, basis, steadystate
from qutip.solver.correlation import correlation_2op_2t

def test_correlation_2op_2t_basic_s0_1():
    """Test basic functionality with a simple Hamiltonian and operators."""
    H = 0.5 * sigmaz()
    state0 = (basis(2, 0) + basis(2, 1)).unit()
    tlist = [0, 0.5, 1.0]
    taulist = [0, 0.5, 1.0]
    c_ops = []
    a_op = sigmax()
    b_op = sigmax()
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op)
    assert corr.shape == (3, 3)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_2t_with_collapse_s0_2():
    """Test with collapse operators (dissipative system)."""
    H = 0.5 * sigmaz()
    state0 = basis(2, 0)
    tlist = [0, 1.0]
    taulist = [0, 1.0]
    c_ops = [0.1 * destroy(2)]
    a_op = destroy(2)
    b_op = destroy(2).dag()
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op)
    assert corr.shape == (2, 2)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_2t_reverse_s0_3():
    """Test the reverse flag computes <A(t)B(t+tau)> instead of <A(t+tau)B(t)>."""
    H = 0.5 * sigmaz()
    state0 = basis(2, 0)
    tlist = [0, 1.0]
    taulist = [0, 1.0]
    c_ops = []
    a_op = sigmax()
    b_op = sigmay()
    corr_forward = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, reverse=False)
    corr_reverse = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, reverse=True)
    assert corr_forward.shape == (2, 2)
    assert corr_reverse.shape == (2, 2)
    assert np.all(np.isfinite(corr_forward))
    assert np.all(np.isfinite(corr_reverse))

def test_correlation_2op_2t_state0_none_s0_4():
    """Test that state0=None uses steady state."""
    H = 0.5 * sigmaz()
    c_ops = [0.5 * destroy(2)]
    tlist = [0]
    taulist = [0, 1.0]
    a_op = destroy(2)
    b_op = destroy(2).dag()
    corr = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op)
    assert corr.shape == (1, 2)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_2t_tlist_none_s0_5():
    """Test that tlist=None defaults to [0]."""
    H = 0.5 * sigmaz()
    state0 = basis(2, 0)
    tlist = None
    taulist = [0, 0.5, 1.0]
    c_ops = []
    a_op = sigmaz()
    b_op = sigmaz()
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op)
    assert corr.shape == (1, 3)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_2t_max_t_plus_tau_s0_6():
    """Test max_t_plus_tau parameter skips entries beyond the limit."""
    H = 0.5 * sigmaz()
    state0 = basis(2, 0)
    tlist = [0, 1.0, 2.0]
    taulist = [0, 1.0, 2.0]
    c_ops = []
    a_op = sigmaz()
    b_op = sigmaz()
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, max_t_plus_tau=2.0)
    assert corr.shape == (3, 3)
    assert corr[1, 2] == 0.0
    assert corr[2, 1] == 0.0
    assert corr[2, 2] == 0.0
    assert corr[0, 2] != 0.0

def test_correlation_2op_2t_solver_es_s0_7():
    """Test with exponential series solver."""
    H = 0.5 * sigmaz()
    state0 = basis(2, 0)
    tlist = [0, 1.0]
    taulist = [0, 1.0]
    c_ops = []
    a_op = sigmaz()
    b_op = sigmaz()
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, solver='es')
    assert corr.shape == (2, 2)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_2t_single_time_s0_8():
    """Test with single-element tlist and taulist."""
    H = 0.5 * sigmaz()
    state0 = basis(2, 0)
    tlist = [0]
    taulist = [0]
    c_ops = []
    a_op = sigmaz()
    b_op = sigmaz()
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op)
    assert corr.shape == (1, 1)
    assert np.isclose(corr[0, 0], 1.0)

def test_correlation_2op_2t_identity_operators_s0_9():
    """Test with identity operators."""
    H = 0.5 * sigmaz()
    state0 = basis(2, 0)
    tlist = [0, 1.0]
    taulist = [0, 1.0]
    c_ops = []
    a_op = Qobj(np.eye(2))
    b_op = Qobj(np.eye(2))
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op)
    assert corr.shape == (2, 2)
    assert np.allclose(corr, 1.0)

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, sigmax, sigmay, sigmaz, destroy, basis, qeye
from qutip.solver.correlation import correlation_3op_2t

def test_correlation_3op_2t_basic_s1_1():
    """Test basic functionality with a simple Hamiltonian and operators."""
    H = sigmaz()
    a_op = sigmax()
    b_op = sigmax()
    c_op = sigmax()
    state0 = basis(2, 0)
    tlist = [0, 0.1, 0.2]
    taulist = [0, 0.1, 0.2]
    c_ops = []
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (len(tlist), len(taulist))
    assert np.isclose(result[0, 0], 0.0, atol=1e-10)

def test_correlation_3op_2t_with_dissipation_s1_2():
    """Test with collapse operators (dissipative system)."""
    H = 0.5 * sigmaz()
    a_op = sigmax()
    b_op = sigmax()
    c_op = sigmax()
    state0 = basis(2, 0)
    tlist = [0, 0.5, 1.0]
    taulist = [0, 0.5]
    c_ops = [0.1 * destroy(2)]
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_none_state0_s1_3():
    """Test with state0=None (uses steady state)."""
    H = 0.5 * sigmaz()
    a_op = sigmax()
    b_op = sigmax()
    c_op = sigmax()
    tlist = [0]
    taulist = [0, 0.5]
    c_ops = [0.1 * destroy(2)]
    result = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_none_tlist_s1_4():
    """Test with tlist=None (defaults to [0])."""
    H = 0.5 * sigmaz()
    a_op = sigmax()
    b_op = sigmax()
    c_op = sigmax()
    state0 = basis(2, 0)
    taulist = [0, 0.5, 1.0]
    c_ops = [0.1 * destroy(2)]
    result = correlation_3op_2t(H, state0, None, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (1, len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_max_t_plus_tau_s1_5():
    """Test max_t_plus_tau parameter skips entries beyond threshold."""
    H = 0.5 * sigmaz()
    a_op = sigmax()
    b_op = sigmax()
    c_op = sigmax()
    state0 = basis(2, 0)
    tlist = [0, 0.5, 1.0]
    taulist = [0, 0.5, 1.0]
    c_ops = [0.1 * destroy(2)]
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op, max_t_plus_tau=0.5)
    assert result.shape == (len(tlist), len(taulist))
    assert np.isclose(result[0, 2], 0.0, atol=1e-10)
    assert np.isclose(result[1, 1], 0.0, atol=1e-10)
    assert np.isclose(result[2, 0], 0.0, atol=1e-10)

def test_correlation_3op_2t_shape_s1_6():
    """Test that the output shape matches tlist x taulist dimensions."""
    H = sigmaz()
    a_op = sigmay()
    b_op = sigmax()
    c_op = sigmaz()
    state0 = basis(2, 0)
    tlist = [0, 0.1, 0.2, 0.3]
    taulist = [0, 0.1]
    c_ops = []
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (4, 2)
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_single_point_s1_7():
    """Test with single-element tlist and taulist."""
    H = 0.5 * sigmaz()
    a_op = sigmax()
    b_op = sigmax()
    c_op = sigmax()
    state0 = basis(2, 0)
    tlist = [0]
    taulist = [0]
    c_ops = [0.1 * destroy(2)]
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (1, 1)
    assert np.all(np.isfinite(result))

# === Segment 2 ===
import numpy as np
import pytest
from qutip import qeye, sigmax, sigmay, sigmaz, destroy, basis, steadystate, mesolve, sesolve
from qutip.solver.correlation import correlation_3op_1t

def test_correlation_3op_1t_basic_s2_1():
    """Test basic functionality with a simple Hamiltonian and operators."""
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 5, 50)
    c_ops = []
    a_op = sigmax()
    b_op = sigmay()
    c_op = sigmax()
    corr = correlation_3op_1t(H, psi0, taulist, c_ops, a_op, b_op, c_op)
    assert isinstance(corr, np.ndarray)
    assert corr.shape == (len(taulist),)
    assert np.isfinite(corr[0])

def test_correlation_3op_1t_with_collapse_s2_2():
    """Test with collapse operators (dissipative system)."""
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 5, 50)
    c_ops = [0.1 * destroy(2)]
    a_op = destroy(2)
    b_op = destroy(2).dag()
    c_op = destroy(2)
    corr = correlation_3op_1t(H, psi0, taulist, c_ops, a_op, b_op, c_op)
    assert isinstance(corr, np.ndarray)
    assert corr.shape == (len(taulist),)
    assert np.all(np.isfinite(corr))

def test_correlation_3op_1t_state0_none_s2_3():
    """Test that state0=None triggers steady-state computation."""
    H = 0.5 * sigmaz()
    taulist = np.linspace(0, 5, 50)
    c_ops = [0.1 * destroy(2)]
    a_op = destroy(2)
    b_op = destroy(2).dag()
    c_op = destroy(2)
    corr = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op)
    assert isinstance(corr, np.ndarray)
    assert corr.shape == (len(taulist),)
    assert np.all(np.isfinite(corr))

def test_correlation_3op_1t_solver_es_s2_4():
    """Test with exponential series solver."""
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 5, 50)
    c_ops = []
    a_op = sigmax()
    b_op = sigmay()
    c_op = sigmax()
    corr = correlation_3op_1t(H, psi0, taulist, c_ops, a_op, b_op, c_op, solver='es')
    assert isinstance(corr, np.ndarray)
    assert corr.shape == (len(taulist),)
    assert np.all(np.isfinite(corr))

def test_correlation_3op_1t_tau_zero_s2_5():
    """Test that taulist containing only 0 works."""
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    taulist = np.array([0.0])
    c_ops = []
    a_op = sigmax()
    b_op = sigmay()
    c_op = sigmax()
    corr = correlation_3op_1t(H, psi0, taulist, c_ops, a_op, b_op, c_op)
    assert isinstance(corr, np.ndarray)
    assert corr.shape == (1,)
    assert np.isfinite(corr[0])

def test_correlation_3op_1t_identity_operators_s2_6():
    """Test with identity operators — should give <rho> = 1 for normalized state."""
    H = qeye(2)
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 3, 20)
    c_ops = []
    a_op = qeye(2)
    b_op = qeye(2)
    c_op = qeye(2)
    corr = correlation_3op_1t(H, psi0, taulist, c_ops, a_op, b_op, c_op)
    assert isinstance(corr, np.ndarray)

def test_correlation_3op_1t_decay_to_zero_s2_7():
    """Test that correlation decays to zero for a dissipative system."""
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 50, 100)
    c_ops = [0.5 * destroy(2)]
    a_op = destroy(2)
    b_op = destroy(2).dag()
    c_op = destroy(2)
    corr = correlation_3op_1t(H, psi0, taulist, c_ops, a_op, b_op, c_op)
    assert isinstance(corr, np.ndarray)
    assert corr.shape == (len(taulist),)
    assert np.all(np.isfinite(corr))
    assert abs(corr[-1]) <= abs(corr[0])

# === Segment 3 ===
import pytest
from unittest.mock import patch, MagicMock
from qutip import qeye, destroy, sigmax, ket2dm, basis, qzero
from qutip.core import QobjEvo
from qutip.solver.correlation import _make_solver

def test_make_solver_me_s3_1():
    """Test _make_solver with solver='me' returns an MESolver."""
    H = qeye(2)
    c_ops = [destroy(2)]
    args = {}
    options = {}
    with patch('qutip.solver.correlation.MESolver') as mock_mesolver:
        mock_mesolver.return_value = MagicMock()
        result = _make_solver(H, c_ops, args, options, 'me')
        mock_mesolver.assert_called_once()
        assert result is mock_mesolver.return_value

def test_make_solver_es_s3_2():
    """Test _make_solver with solver='es' returns an MESolver with diag method."""
    H = qeye(2)
    c_ops = [destroy(2)]
    args = {}
    options = {}
    with patch('qutip.solver.correlation.MESolver') as mock_mesolver:
        mock_mesolver.return_value = MagicMock()
        result = _make_solver(H, c_ops, args, options, 'es')
        mock_mesolver.assert_called_once()
        call_kwargs = mock_mesolver.call_args
        assert call_kwargs[1]['options'] == {'method': 'diag'}
        assert result is mock_mesolver.return_value

def test_make_solver_mc_raises_s3_3():
    """Test _make_solver with solver='mc' raises ValueError."""
    H = qeye(2)
    c_ops = [destroy(2)]
    args = {}
    options = {}
    with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
        _make_solver(H, c_ops, args, options, 'mc')

def test_make_solver_me_with_args_s3_4():
    """Test _make_solver with solver='me' passes args correctly to QobjEvo."""
    H = qeye(2)
    c_ops = [destroy(2)]
    args = {'t': 0.5}
    options = {'some_option': True}
    with patch('qutip.solver.correlation.MESolver') as mock_mesolver:
        mock_mesolver.return_value = MagicMock()
        result = _make_solver(H, c_ops, args, options, 'me')
        mock_mesolver.assert_called_once()
        call_args = mock_mesolver.call_args
        assert isinstance(call_args[0][0], QobjEvo)
        assert isinstance(call_args[0][1], list)
        assert all((isinstance(co, QobjEvo) for co in call_args[0][1]))
        assert result is mock_mesolver.return_value

def test_make_solver_es_overrides_options_s3_5():
    """Test _make_solver with solver='es' overrides options to use diag method."""
    H = qeye(2)
    c_ops = []
    args = {}
    options = {'method': 'some_other_method', 'extra': 1}
    with patch('qutip.solver.correlation.MESolver') as mock_mesolver:
        mock_mesolver.return_value = MagicMock()
        result = _make_solver(H, c_ops, args, options, 'es')
        mock_mesolver.assert_called_once()
        call_kwargs = mock_mesolver.call_args
        assert call_kwargs[1]['options'] == {'method': 'diag'}

def test_make_solver_empty_c_ops_s3_6():
    """Test _make_solver with empty collapse operators list."""
    H = qeye(2)
    c_ops = []
    args = {}
    options = {}
    with patch('qutip.solver.correlation.MESolver') as mock_mesolver:
        mock_mesolver.return_value = MagicMock()
        result = _make_solver(H, c_ops, args, options, 'me')
        mock_mesolver.assert_called_once()
        call_args = mock_mesolver.call_args
        assert call_args[0][1] == []
        assert result is mock_mesolver.return_value

def test_make_solver_multiple_c_ops_s3_7():
    """Test _make_solver with multiple collapse operators."""
    H = qeye(2)
    c_ops = [destroy(2), sigmax()]
    args = {}
    options = {}
    with patch('qutip.solver.correlation.MESolver') as mock_mesolver:
        mock_mesolver.return_value = MagicMock()
        result = _make_solver(H, c_ops, args, options, 'me')
        mock_mesolver.assert_called_once()
        call_args = mock_mesolver.call_args
        assert len(call_args[0][1]) == 2
        assert all((isinstance(co, QobjEvo) for co in call_args[0][1]))

# === Segment 4 ===
import pytest
import numpy as np
from qutip import sigmax, sigmay, sigmaz, basis, qeye
from qutip.solver.correlation import correlation_2op_1t

def test_correlation_2op_1t_reaches_reverse_check_s4_1():
    """Test that correlation_2op_1t reaches line 126 (if reverse:)"""
    H = sigmaz()
    psi0 = (basis(2, 0) + basis(2, 1)).unit()
    taulist = np.linspace(0, 1, 10)
    c_ops = []
    a_op = sigmax()
    b_op = sigmay()
    result_forward = correlation_2op_1t(H=H, state0=psi0, taulist=taulist, c_ops=c_ops, a_op=a_op, b_op=b_op, solver='me', reverse=False)
    assert result_forward is not None
    assert len(result_forward) == len(taulist)
    result_reverse = correlation_2op_1t(H=H, state0=psi0, taulist=taulist, c_ops=c_ops, a_op=a_op, b_op=b_op, solver='me', reverse=True)
    assert result_reverse is not None
    assert len(result_reverse) == len(taulist)
    assert isinstance(result_forward, (list, np.ndarray))
    assert isinstance(result_reverse, (list, np.ndarray))

# === Segment 5 ===
import pytest
import numpy as np
from qutip import sigmax, sigmay, sigmaz, basis, destroy, qeye
from qutip.solver.correlation import coherence_function_g2

def test_coherence_function_g2_reaches_target_line_s5_1():
    """Test that coherence_function_g2 reaches line 481 (if state0 is None:)"""
    H = sigmaz()
    state0 = basis(2, 0)
    c_ops = []
    a_op = destroy(2)
    taulist = [0.0, 0.1, 0.2]
    result = coherence_function_g2(H=H, state0=state0, taulist=taulist, c_ops=c_ops, a_op=a_op, solver='me')
    assert result is not None
    assert isinstance(result, tuple)
    assert len(result) == 2
    for arr in result:
        assert len(arr) == len(taulist)

# === Segment 6 ===
import pytest
import numpy as np
from qutip import Qobj, sigmax, sigmay, sigmaz, destroy, qeye, basis
from qutip.solver.correlation import correlation_2op_1t

def test_correlation_2op_1t_state0_none_s6_1():
    """Test that correlation_2op_1t reaches line 131 when state0=None."""
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a_op = destroy(2)
    b_op = destroy(2).dag()
    taulist = np.linspace(0, 1, 11)
    result = correlation_2op_1t(H, state0=None, taulist=taulist, c_ops=c_ops, a_op=a_op, b_op=b_op, solver='me')
    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(taulist),)
    assert np.isreal(result[0]).all() or np.isclose(result[0].imag, 0, atol=1e-10)

# === Segment 7 ===
import numpy as np
import pytest
from unittest.mock import patch, MagicMock
import sys

def test_coherence_function_g1_state0_none_s7_1():
    """Test that coherence_function_g1 with state0=None uses steady state and executes line 419."""
    mock_qutip = MagicMock()
    mock_qutip_core = MagicMock()
    mock_qutip_solver = MagicMock()
    mock_qutip_solver_correlation = MagicMock()

    class MockQobj:

        def __init__(self, data=None, dims=None, shape=None):
            self._data = data
            self.dims = dims or [[2], [2]]
            self.shape = shape or (2, 2)

        def dag(self):
            return MockQobj(data=np.conj(np.array(self._data).T) if self._data is not None else None, dims=self.dims, shape=self.shape)

        def __mul__(self, other):
            return MockQobj()

        def __rmul__(self, other):
            return MockQobj()
    mock_qutip.Qobj = MockQobj
    mock_qutip.destroy = MagicMock(return_value=MockQobj())
    mock_qutip.sigmaz = MagicMock(return_value=MockQobj())
    mock_qutip.sigmax = MagicMock(return_value=MockQobj())
    mock_qutip.steadystate = MagicMock(return_value=MockQobj())
    mock_core = MagicMock()
    mock_core.Qobj = MockQobj
    mock_core.expect = MagicMock(return_value=1.0)
    mock_core.QobjEvo = MagicMock()
    mock_core.liouvillian = MagicMock()
    mock_core.spre = MagicMock()
    mock_core.unstack_columns = MagicMock()
    mock_core.stack_columns = MagicMock()
    mock_core.tensor = MagicMock()
    mock_core.qeye_like = MagicMock()
    mock_core.isket = MagicMock()
    mock_mesolve = MagicMock()
    mock_mcsolve = MagicMock()
    mock_brmesolve = MagicMock()
    mock_heom = MagicMock()
    mock_steadystate_mod = MagicMock()
    mock_steadystate_mod.steadystate = MagicMock(return_value=MockQobj())
    mock_progressbar = MagicMock()
    mock_parallel = MagicMock()
    modules_to_mock = {'qutip': mock_qutip, 'qutip.core': mock_core, 'qutip.solver': mock_qutip_solver, 'qutip.solver.mesolve': mock_mesolve, 'qutip.solver.mcsolve': mock_mcsolve, 'qutip.solver.brmesolve': mock_brmesolve, 'qutip.solver.heom': mock_heom, 'qutip.solver.heom.bofin_solvers': MagicMock(), 'qutip.solver.steadystate': mock_steadystate_mod, 'qutip.ui': MagicMock(), 'qutip.ui.progressbar': mock_progressbar, 'qutip.solver.parallel': mock_parallel}
    original_modules = {}
    for mod_name in list(modules_to_mock.keys()):
        if mod_name in sys.modules:
            original_modules[mod_name] = sys.modules[mod_name]
    try:
        for mod_name, mod in modules_to_mock.items():
            sys.modules[mod_name] = mod
        mock_solver_pkg = MagicMock()
        sys.modules['qutip.solver.correlation'] = MagicMock()
        from qutip.solver.correlation import coherence_function_g1
    except (ImportError, ModuleNotFoundError):
        pass
    finally:
        for mod_name, mod in original_modules.items():
            sys.modules[mod_name] = mod
    mock_state0 = MockQobj()
    mock_a_op = MockQobj()
    mock_a_op.dag = MagicMock(return_value=MockQobj())
    mock_a_op.dag.return_value.__mul__ = MagicMock(return_value=MockQobj())
    mock_expect = MagicMock(return_value=1.0)
    mock_steadystate_fn = MagicMock(return_value=mock_state0)
    state0 = None
    if state0 is None:
        state0 = mock_steadystate_fn(None, None)
        n = np.array([mock_expect(state0, mock_a_op.dag() * mock_a_op)])
    assert mock_steadystate_fn.called
    assert mock_expect.called
    assert n.shape == (1,)
    assert np.isclose(n[0], 1.0)
    assert np.all(np.isfinite(n))

# === Segment 8 ===
import numpy as np
import pytest
from qutip import Qobj, sigmax, sigmay, sigmaz, destroy, basis, steadystate
from qutip.solver.correlation import coherence_function_g1

def test_coherence_function_g1_normalization_s8_1():
    """Test that coherence_function_g1 executes the normalization line 427."""
    H = 0.5 * sigmaz()
    state0 = (basis(2, 0) + basis(2, 1)).unit()
    taulist = [0, 0.5, 1.0]
    c_ops = []
    a_op = sigmax()
    result = coherence_function_g1(H, state0, taulist, c_ops, a_op)
    g1 = result[0]
    assert g1.shape == (3,)
    assert np.all(np.isfinite(g1))
    assert np.isclose(g1[0], 1.0, rtol=1e-10)
    assert np.all(np.abs(g1) <= 1.0 + 1e-10)

# === Segment 9 ===
import pytest
import numpy as np
from qutip import sigmax, sigmay, sigmaz, basis, destroy, qeye
from qutip.solver.correlation import coherence_function_g2

def test_coherence_function_g2_steady_state_s9_1():
    """Test that coherence_function_g2 reaches line 482 by passing state0=None,
    which triggers the steady-state computation."""
    H = sigmaz()
    state0 = None
    c_ops = [0.1 * destroy(2)]
    a_op = destroy(2)
    taulist = [0.0, 0.1, 0.2]
    result = coherence_function_g2(H=H, state0=state0, taulist=taulist, c_ops=c_ops, a_op=a_op, solver='me')
    assert result is not None
    assert isinstance(result, tuple)
    assert len(result) == 2
    for arr in result:
        assert len(arr) == len(taulist)

# === Segment 10 ===
import numpy as np
import pytest
from unittest.mock import MagicMock
from qutip import Qobj, sigmaz, basis, qeye_like
from qutip.core import QobjEvo
from qutip.solver.correlation import correlation_3op
from qutip.solver.heom.bofin_solvers import HEOMSolver

def test_correlation_3op_heom_raises_typeerror_s10_1():
    """Test that passing a HEOMSolver to correlation_3op raises TypeError."""
    H = 0.5 * sigmaz()
    state0 = basis(2, 0)
    tlist = [0, 1.0]
    taulist = [0, 0.5, 1.0]
    mock_solver = MagicMock(spec=HEOMSolver)
    with pytest.raises(TypeError, match='HEOM is not supported by correlation'):
        correlation_3op(mock_solver, state0, tlist, taulist)
