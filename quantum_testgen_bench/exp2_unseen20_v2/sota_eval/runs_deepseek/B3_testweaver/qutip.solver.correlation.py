# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmam, sigmap, sigmax, sigmay, sigmaz, basis, destroy, num
from qutip.solver.correlation import correlation_2op_2t

def _two_level_system():
    """Simple two-level system with decay."""
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    return (H, c_ops)

def test_correlation_2op_2t_basic_s0_1():
    H, c_ops = _two_level_system()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 1, 5)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmam())
    assert isinstance(corr, np.ndarray)
    assert corr.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(corr))

def test_correlation_2op_2t_reverse_s0_2():
    H, c_ops = _two_level_system()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 1, 4)
    taulist = np.linspace(0, 1, 3)
    corr_fwd = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmam(), reverse=False)
    corr_rev = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmam(), reverse=True)
    assert corr_fwd.shape == corr_rev.shape == (len(tlist), len(taulist))
    assert not np.allclose(corr_fwd, corr_rev)

def test_correlation_2op_2t_tlist_none_s0_3():
    H, c_ops = _two_level_system()
    state0 = basis(2, 0)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_2op_2t(H, state0, None, taulist, c_ops, sigmap(), sigmam())
    assert corr.shape == (1, len(taulist))

def test_correlation_2op_2t_state0_none_steady_state_s0_4():
    H, c_ops = _two_level_system()
    tlist = np.linspace(0, 1, 4)
    taulist = np.linspace(0, 1, 3)
    corr = correlation_2op_2t(H, None, tlist, taulist, c_ops, sigmap(), sigmam())
    assert corr.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(corr))

def test_correlation_2op_2t_max_t_plus_tau_s0_5():
    H, c_ops = _two_level_system()
    state0 = basis(2, 0)
    tlist = np.array([0.0, 1.0, 2.0])
    taulist = np.array([0.0, 1.0, 2.0])
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmam(), max_t_plus_tau=1.5)
    assert corr.shape == (len(tlist), len(taulist))
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > 1.5:
                assert corr[i, j] == 0
            else:
                assert np.isfinite(corr[i, j])

def test_correlation_2op_2t_es_solver_s0_6():
    H, c_ops = _two_level_system()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 1, 4)
    taulist = np.linspace(0, 1, 3)
    corr_me = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmam(), solver='me')
    corr_es = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmam(), solver='es')
    assert corr_me.shape == corr_es.shape == (len(tlist), len(taulist))
    assert np.allclose(corr_me, corr_es, atol=1e-06)

def test_correlation_2op_2t_identity_operators_s0_7():
    H, c_ops = _two_level_system()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 1, 4)
    taulist = np.linspace(0, 1, 3)
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, qutip.qeye(2), qutip.qeye(2))
    assert corr.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(corr))

def test_correlation_2op_2t_density_matrix_state_s0_8():
    H, c_ops = _two_level_system()
    state0 = qutip.ket2dm(basis(2, 0))
    tlist = np.linspace(0, 1, 4)
    taulist = np.linspace(0, 1, 3)
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmam())
    assert corr.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(corr))

def test_correlation_2op_2t_map_serial_s0_9():
    H, c_ops = _two_level_system()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 1, 4)
    taulist = np.linspace(0, 1, 3)
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmam(), map='serial')
    assert corr.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(corr))

def test_correlation_2op_2t_args_s0_10():
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    state0 = basis(2, 0)
    tlist = np.linspace(0, 1, 4)
    taulist = np.linspace(0, 1, 3)
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmam(), args={}, options={})
    assert corr.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(corr))

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip.solver.correlation import coherence_function_g2

def _two_level_system_s1():
    """Return a simple two-level system with collapse operator."""
    H = 0.5 * qutip.sigmaz()
    c_ops = [np.sqrt(0.1) * qutip.sigmam()]
    a_op = qutip.sigmam()
    return (H, c_ops, a_op)

def test_coherence_function_g2_basic_s1_1():
    H, c_ops, a_op = _two_level_system_s1()
    state0 = qutip.basis(2, 0)
    taulist = np.linspace(0, 1.0, 5)
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op)
    assert isinstance(g2, np.ndarray)
    assert isinstance(G2, np.ndarray)
    assert g2.shape == taulist.shape
    assert G2.shape == taulist.shape
    assert np.all(np.isfinite(g2))
    assert np.all(np.isfinite(G2))

def test_coherence_function_g2_steady_state_s1_2():
    H, c_ops, a_op = _two_level_system_s1()
    taulist = np.linspace(0, 1.0, 5)
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a_op)
    assert g2.shape == taulist.shape
    assert G2.shape == taulist.shape
    assert isinstance(g2, np.ndarray)
    assert isinstance(G2, np.ndarray)

def test_coherence_function_g2_es_solver_s1_3():
    H, c_ops, a_op = _two_level_system_s1()
    state0 = qutip.basis(2, 0)
    taulist = np.linspace(0, 1.0, 5)
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op, solver='es')
    assert g2.shape == taulist.shape
    assert G2.shape == taulist.shape
    assert np.all(np.isfinite(g2))
    assert np.all(np.isfinite(G2))

def test_coherence_function_g2_taulist_contains_zero_s1_4():
    H, c_ops, a_op = _two_level_system_s1()
    state0 = qutip.basis(2, 0)
    taulist = np.array([0.0, 0.5, 1.0])
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op)
    assert g2.shape == (3,)
    assert G2.shape == (3,)
    assert np.isclose(g2[0], 0.0, atol=1e-08)

def test_coherence_function_g2_returns_tuple_s1_5():
    H, c_ops, a_op = _two_level_system_s1()
    state0 = qutip.basis(2, 0)
    taulist = np.linspace(0, 1.0, 3)
    result = coherence_function_g2(H, state0, taulist, c_ops, a_op)
    assert isinstance(result, tuple)
    assert len(result) == 2

def test_coherence_function_g2_with_args_s1_6():
    H, c_ops, a_op = _two_level_system_s1()
    state0 = qutip.basis(2, 0)
    taulist = np.linspace(0, 1.0, 3)
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op, args={})
    assert g2.shape == taulist.shape
    assert G2.shape == taulist.shape
    assert np.all(np.isfinite(g2))
    assert np.all(np.isfinite(G2))

def test_coherence_function_g2_with_options_s1_7():
    H, c_ops, a_op = _two_level_system_s1()
    state0 = qutip.basis(2, 0)
    taulist = np.linspace(0, 1.0, 3)
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op, options={'store_states': True})
    assert g2.shape == taulist.shape
    assert G2.shape == taulist.shape
    assert np.all(np.isfinite(g2))
    assert np.all(np.isfinite(G2))

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmam, sigmap, sigmax, sigmay, sigmaz, basis, destroy, num
from qutip.solver.correlation import correlation_3op_2t

def _two_level_system_s2():
    """Return a simple two-level system with collapse operator."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    return (H, c_ops)

def test_correlation_3op_2t_basic_s2_1():
    """Basic smoke test: returns correct shape and finite values."""
    H, c_ops = _two_level_system_s2()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 1, 5)
    taulist = np.linspace(0, 1, 4)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_identity_ops_s2_2():
    """With identity operators, correlation reduces to <1> = 1 for a normalized state."""
    H, c_ops = _two_level_system_s2()
    state0 = basis(2, 0)
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.5])
    ident = qutip.qeye(2)
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, ident, ident, ident)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, np.ones((2, 2)), atol=1e-06)

def test_correlation_3op_2t_tlist_none_s2_3():
    """tlist=None should default to [0]."""
    H, c_ops = _two_level_system_s2()
    state0 = basis(2, 0)
    taulist = np.linspace(0, 1, 3)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    result = correlation_3op_2t(H, state0, None, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (1, len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_steady_state_s2_4():
    """state0=None should use the steady state."""
    H, c_ops = _two_level_system_s2()
    taulist = np.linspace(0, 1, 3)
    tlist = np.array([0.0])
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    result = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (1, len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_max_t_plus_tau_s2_5():
    """Entries with t + tau > max_t_plus_tau should be zero."""
    H, c_ops = _two_level_system_s2()
    state0 = basis(2, 0)
    tlist = np.array([0.0, 1.0, 2.0])
    taulist = np.array([0.0, 1.0, 2.0])
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    max_t_plus_tau = 1.5
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op, max_t_plus_tau=max_t_plus_tau)
    assert result.shape == (len(tlist), len(taulist))
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > max_t_plus_tau:
                assert result[i, j] == 0
            else:
                assert np.isfinite(result[i, j])

def test_correlation_3op_2t_es_solver_s2_6():
    """Test with the exponential series solver."""
    H, c_ops = _two_level_system_s2()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 3)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op, solver='es')
    assert result.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_me_es_agree_s2_7():
    """me and es solvers should give the same result for a simple system."""
    H, c_ops = _two_level_system_s2()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 3)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    res_me = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    res_es = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op, solver='es')
    np.testing.assert_allclose(res_me, res_es, atol=1e-06)

def test_correlation_3op_2t_tau_zero_s2_8():
    """At tau=0, <A(t)B(t)C(t)> should be a valid expectation value."""
    H, c_ops = _two_level_system_s2()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 1, 4)
    taulist = np.array([0.0])
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (len(tlist), 1)
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_map_serial_s2_9():
    """Explicitly test the serial map option."""
    H, c_ops = _two_level_system_s2()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 3)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op, map='serial')
    assert result.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_returns_ndarray_s2_10():
    """Return type should be a numpy ndarray."""
    H, c_ops = _two_level_system_s2()
    state0 = basis(2, 0)
    tlist = np.array([0.0])
    taulist = np.array([0.0])
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert isinstance(result, np.ndarray)
    assert result.shape == (1, 1)

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmam, sigmap, sigmax, sigmay, sigmaz, destroy, num, basis, ket2dm
from qutip.solver.correlation import correlation_3op_1t

def _two_level_system_s3():
    """Return a simple two-level system: H, c_ops, and operators."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    return (H, c_ops, a_op, b_op, c_op)

def test_correlation_3op_1t_basic_s3_1():
    """Test basic correlation_3op_1t with a two-level system."""
    H, c_ops, a_op, b_op, c_op = _two_level_system_s3()
    state0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op)
    assert isinstance(result, np.ndarray)
    assert result.shape == (5,)
    assert np.all(np.isfinite(result))

def test_correlation_3op_1t_taulist_contains_zero_s3_2():
    """Test that taulist must contain 0."""
    H, c_ops, a_op, b_op, c_op = _two_level_system_s3()
    state0 = ket2dm(basis(2, 0))
    taulist = np.array([0.0, 0.5, 1.0])
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (3,)

def test_correlation_3op_1t_steady_state_s3_3():
    """Test with state0=None, which should use the steady state."""
    H, c_ops, a_op, b_op, c_op = _two_level_system_s3()
    taulist = np.linspace(0, 1, 4)
    result = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op)
    assert isinstance(result, np.ndarray)
    assert result.shape == (4,)
    assert np.all(np.isfinite(result))

def test_correlation_3op_1t_es_solver_s3_4():
    """Test with the 'es' (exponential series) solver."""
    H, c_ops, a_op, b_op, c_op = _two_level_system_s3()
    state0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 1, 4)
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op, solver='es')
    assert isinstance(result, np.ndarray)
    assert result.shape == (4,)
    assert np.all(np.isfinite(result))

def test_correlation_3op_1t_me_vs_es_consistency_s3_5():
    """Test that 'me' and 'es' solvers give similar results."""
    H, c_ops, a_op, b_op, c_op = _two_level_system_s3()
    state0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 1, 5)
    result_me = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op, solver='me')
    result_es = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op, solver='es')
    np.testing.assert_allclose(result_me, result_es, atol=1e-06)

def test_correlation_3op_1t_identity_operators_s3_6():
    """Test with identity operators for a, b, c."""
    H, c_ops, _, _, _ = _two_level_system_s3()
    state0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 1, 4)
    a_op = qutip.qeye(2)
    b_op = qutip.qeye(2)
    c_op = qutip.qeye(2)
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (4,)
    np.testing.assert_allclose(result, np.ones(4), atol=1e-06)

def test_correlation_3op_1t_single_time_s3_7():
    """Test with a single time point (tau=0)."""
    H, c_ops, a_op, b_op, c_op = _two_level_system_s3()
    state0 = ket2dm(basis(2, 0))
    taulist = np.array([0.0])
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (1,)
    assert np.isfinite(result[0])

def test_correlation_3op_1t_with_args_s3_8():
    """Test with time-dependent Hamiltonian and args."""
    w = 0.1
    H = [[0.5 * sigmaz(), '1'], [w * sigmax(), 'w']]
    c_ops = [np.sqrt(0.1) * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    state0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 1, 4)
    args = {'w': 0.2}
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op, args=args)
    assert result.shape == (4,)
    assert np.all(np.isfinite(result))

def test_correlation_3op_1t_with_options_s3_9():
    """Test with solver options."""
    H, c_ops, a_op, b_op, c_op = _two_level_system_s3()
    state0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 1, 4)
    options = {'method': 'diag'}
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op, options=options)
    assert result.shape == (4,)
    assert np.all(np.isfinite(result))

def test_correlation_3op_1t_returns_array_s3_10():
    """Test that the return type is a numpy array."""
    H, c_ops, a_op, b_op, c_op = _two_level_system_s3()
    state0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 1, 3)
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op)
    assert isinstance(result, np.ndarray)
    assert result.dtype in (np.float64, np.complex128)

# === Segment 4 ===
import numpy as np
import pytest
from qutip import sigmaz, sigmam, sigmap, basis
from qutip.solver.correlation import correlation_2op_1t

def test_correlation_2op_1t_reaches_reverse_branch_s4_1():
    """
    Test that correlation_2op_1t reaches the `if reverse:` line (line 126)
    by providing a valid two-level system and exercising both the
    reverse=True and reverse=False code paths.
    """
    H = sigmaz()
    state0 = basis(2, 0)
    taulist = np.linspace(0, 1, 5)
    c_ops = [sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    result_rev = correlation_2op_1t(H, state0, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    assert result_rev is not None
    assert len(result_rev) == len(taulist)
    assert np.all(np.isfinite(np.asarray(result_rev, dtype=complex)))
    result_fwd = correlation_2op_1t(H, state0, taulist, c_ops, a_op, b_op, solver='me', reverse=False)
    assert result_fwd is not None
    assert len(result_fwd) == len(taulist)
    assert np.all(np.isfinite(np.asarray(result_fwd, dtype=complex)))
    assert np.asarray(result_rev, dtype=complex).shape == (len(taulist),)
    assert np.asarray(result_fwd, dtype=complex).shape == (len(taulist),)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip.solver.correlation import coherence_function_g1

def test_coherence_function_g1_reaches_state0_check_s5_1():
    H = qutip.sigmax() * 0.5
    state0 = qutip.basis(2, 0)
    taulist = np.linspace(0, 1, 10)
    c_ops = [qutip.sigmam()]
    a_op = qutip.sigmam()
    result = coherence_function_g1(H, state0, taulist, c_ops, a_op)
    assert result is not None
    assert len(result) == 2
    assert len(result[0]) == len(taulist)
    assert len(result[1]) == len(taulist)

def test_coherence_function_g1_with_none_state0_s5_2():
    H = qutip.sigmax() * 0.5
    taulist = np.linspace(0, 1, 10)
    c_ops = [qutip.sigmam()]
    a_op = qutip.sigmam()
    result = coherence_function_g1(H, None, taulist, c_ops, a_op)
    assert result is not None
    assert len(result) == 2
    assert len(result[0]) == len(taulist)
    assert len(result[1]) == len(taulist)

# === Segment 6 ===
import pytest
import qutip
from qutip.solver.correlation import _make_solver

def test_make_solver_mc_branch_s6_1():
    """Test that _make_solver with solver='mc' raises ValueError."""
    H = qutip.sigmax()
    c_ops = [qutip.destroy(2)]
    with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
        _make_solver(H, c_ops, args=None, options=None, solver='mc')

# === Segment 7 ===
import numpy as np
import pytest
from qutip import sigmaz, sigmax, sigmam, sigmap, basis
from qutip.solver.correlation import correlation_3op
from qutip.solver.heom import HEOMSolver, DrudeLorentzBath

def test_correlation_3op_heomsolver_s7_1():
    """
    Test that correlation_3op reaches the HEOMSolver branch (line 575).

    The function dispatches on the type of `solver`:
        if isinstance(solver, (MESolver, BRSolver)): ...
        elif isinstance(solver, MCSolver): ...
        elif isinstance(solver, HEOMSolver): ...   # <-- target line

    The HEOMSolver branch raises a TypeError, so we assert that this
    specific error is raised when passing a HEOMSolver instance.
    """
    H = 0.5 * sigmaz()
    Q = sigmax()
    bath = DrudeLorentzBath(Q, lam=0.1, gamma=0.5, T=0.1, Nk=2)
    solver = HEOMSolver(H, bath, max_depth=2)
    assert isinstance(solver, HEOMSolver)
    state0 = basis(2, 0)
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 0.5, 3)
    A = sigmam()
    B = sigmap()
    C = sigmaz()
    with pytest.raises(TypeError, match='HEOM is not supported by correlation'):
        correlation_3op(solver, state0, tlist, taulist, A, B, C)

# === Segment 8 ===
import pytest
import numpy as np
from qutip import sigmaz, sigmam, sigmap, qeye
from qutip.solver.correlation import correlation_2op_1t
from unittest.mock import patch

def test_correlation_2op_1t_state0_none_s8_1():
    """
    Test that correlation_2op_1t reaches the steadystate call when state0 is None.
    """
    H = sigmaz()
    c_ops = [sigmam()]
    a_op = sigmap()
    b_op = sigmam()
    taulist = np.linspace(0, 1, 5)
    with patch('qutip.solver.correlation.steadystate') as mock_ss:
        mock_ss.return_value = qeye(2) / 2
        result = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op)
        mock_ss.assert_called_once_with(H, c_ops)
        assert result is not None
        assert len(result) == len(taulist)
        assert np.iscomplexobj(np.array(result))

# === Segment 9 ===
import numpy as np
import pytest
from qutip import sigmaz, sigmax, sigmam, basis
from qutip.solver.correlation import correlation_3op
from qutip.solver.mcsolve import MCSolver

def test_correlation_3op_mcsolver_raises_s9_1():
    """
    Test that correlation_3op reaches the MCSolver branch (line 573) and
    raises the specific TypeError about Monte Carlo support being removed.

    The dispatch chain in correlation_3op is:
        if isinstance(solver, (MESolver, BRSolver)): ...
        elif isinstance(solver, MCSolver): ...   # <-- target line 573
        elif isinstance(solver, HEOMSolver): ...

    By passing an MCSolver instance, we force execution of line 573.
    """
    H = 0.5 * sigmaz()
    c_ops = [sigmam()]
    solver = MCSolver(H, c_ops)
    assert isinstance(solver, MCSolver)
    state0 = basis(2, 0)
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 0.5, 3)
    A = sigmam()
    B = sigmax()
    C = sigmaz()
    with pytest.raises(TypeError, match='Monte Carlo support for correlation was removed'):
        correlation_3op(solver, state0, tlist, taulist, A, B, C)

# === Segment 10 ===
import numpy as np
import pytest
from qutip import sigmaz, sigmax, sigmam, sigmap, basis
from qutip.solver.correlation import correlation_3op

def test_correlation_3op_unsupported_solver_s10_1():
    """
    Test that correlation_3op raises the generic TypeError at line 579
    when the solver is not one of the recognized solver types
    (MESolver, BRSolver, MCSolver, HEOMSolver).

    The dispatch logic is:
        if isinstance(solver, (MESolver, BRSolver)): ...
        elif isinstance(solver, MCSolver): ...
        elif isinstance(solver, HEOMSolver): ...
        else:
            raise TypeError("Only solvers able to evolve density matrices"
                            " are supported.")   # <-- target line 579

    Passing a plain object (not any of the above classes) forces the
    else branch to execute.
    """
    solver = object()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 0.5, 3)
    A = sigmam()
    B = sigmap()
    C = sigmaz()
    with pytest.raises(TypeError, match='Only solvers able to evolve density matrices are supported'):
        correlation_3op(solver, state0, tlist, taulist, A, B, C)
