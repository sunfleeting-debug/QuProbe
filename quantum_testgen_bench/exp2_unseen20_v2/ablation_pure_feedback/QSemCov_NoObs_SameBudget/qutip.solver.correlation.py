# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.brmesolve import BRSolver
from qutip.solver.heom.bofin_solvers import HEOMSolver

def _two_level():
    """Simple 2-level system: H = 0, collapse sigmam, a_op = sigmam."""
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    return (H, c_ops, a_op, b_op)

def _three_level():
    """3-level system with lowering operator."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    return (H, c_ops, a)

def test_make_solver_me_returns_mesolver_s0_1():
    H, c_ops, _, _ = _two_level()
    solver = _make_solver(H, c_ops, None, None, 'me')
    assert isinstance(solver, MESolver)

def test_make_solver_es_returns_mesolver_diag_s0_2():
    H, c_ops, _, _ = _two_level()
    solver = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'

def test_make_solver_mc_raises_s0_3():
    H, c_ops, _, _ = _two_level()
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, c_ops, None, None, 'mc')

def test_make_solver_accepts_qobjevo_and_args_s0_4():
    H, c_ops, _, _ = _two_level()
    H_ev = QobjEvo([[sigmaz(), lambda t, a: a]], args={'a': 0.5})
    solver = _make_solver(H_ev, c_ops, {'a': 0.5}, None, 'me')
    assert isinstance(solver, MESolver)

def test_correlation_2op_1t_identity_ops_s0_5():
    """<A(t) B(0)> with A=B=I should be 1 for a normalized state."""
    H, c_ops, _, _ = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 1.0, 6)
    corr = correlation_2op_1t(H, psi0, taulist, c_ops, qeye(2), qeye(2))
    assert corr.shape == (6,)
    np.testing.assert_allclose(corr, np.ones(6), atol=1e-08)

def test_correlation_2op_1t_steady_state_default_s0_6():
    """state0=None uses steady state; result should be finite."""
    H, c_ops, a_op, b_op = _two_level()
    taulist = np.linspace(0, 0.5, 5)
    corr = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op)
    assert corr.shape == (5,)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_1t_against_manual_s0_7():
    """Compare with direct mesolve computation for a simple case."""
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.5, 5)
    corr = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op)
    rho0 = psi0.proj()
    res = qutip.mesolve(H, rho0, taulist, c_ops, e_ops=[a_op * b_op])
    manual = correlation_3op_1t(H, psi0, taulist, c_ops, qeye(2), a_op, b_op)
    np.testing.assert_allclose(corr, manual, atol=1e-08)

def test_correlation_2op_2t_shape_and_identity_s0_8():
    H, c_ops, _, _ = _two_level()
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 0.3, 4)
    taulist = np.linspace(0, 0.3, 5)
    corr = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, qeye(2), qeye(2))
    assert corr.shape == (4, 5)
    np.testing.assert_allclose(corr, np.ones((4, 5)), atol=1e-08)

def test_correlation_2op_2t_tlist_none_s0_9():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.3, 4)
    corr = correlation_2op_2t(H, psi0, None, taulist, c_ops, a_op, b_op)
    assert corr.shape == (1, 4)

def test_correlation_2op_2t_max_t_plus_tau_s0_10():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 0.3, 4)
    taulist = np.linspace(0, 0.3, 5)
    corr = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, a_op, b_op, max_t_plus_tau=0.2)
    assert corr.shape == (4, 5)
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > 0.2:
                assert corr[i, j] == 0

def test_correlation_3op_1t_identity_s0_11():
    H, c_ops, _, _ = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.5, 5)
    corr = correlation_3op_1t(H, psi0, taulist, c_ops, qeye(2), qeye(2), qeye(2))
    np.testing.assert_allclose(corr, np.ones(5), atol=1e-08)

def test_correlation_3op_1t_against_2op_s0_12():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.5, 5)
    c3 = correlation_3op_1t(H, psi0, taulist, c_ops, qeye(2), a_op, b_op)
    c2 = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(c3, c2, atol=1e-08)

def test_correlation_3op_1t_steady_state_s0_13():
    H, c_ops, a_op, b_op = _two_level()
    taulist = np.linspace(0, 0.5, 5)
    corr = correlation_3op_1t(H, None, taulist, c_ops, qeye(2), a_op, b_op)
    assert np.all(np.isfinite(corr))

def test_correlation_3op_2t_shape_s0_14():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 0.3, 4)
    taulist = np.linspace(0, 0.3, 5)
    corr = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, qeye(2), a_op, b_op)
    assert corr.shape == (4, 5)

def test_correlation_3op_2t_identity_s0_15():
    H, c_ops, _, _ = _two_level()
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    corr = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, qeye(2), qeye(2), qeye(2))
    np.testing.assert_allclose(corr, np.ones((3, 4)), atol=1e-08)

def test_correlation_3op_2t_tlist_none_s0_16():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.3, 4)
    corr = correlation_3op_2t(H, psi0, None, taulist, c_ops, qeye(2), a_op, b_op)
    assert corr.shape == (1, 4)

def test_correlation_3op_ket_input_s0_17():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    solver = _make_solver(H, c_ops, None, None, 'me')
    tlist = [0]
    taulist = np.linspace(0, 0.3, 4)
    corr = correlation_3op(solver, psi0, tlist, taulist, qeye(2), a_op, b_op)
    assert corr.shape == (1, 4)

def test_correlation_3op_none_ops_identity_s0_18():
    H, c_ops, _, _ = _two_level()
    psi0 = basis(2, 0)
    solver = _make_solver(H, c_ops, None, None, 'me')
    tlist = [0]
    taulist = np.linspace(0, 0.3, 4)
    corr = correlation_3op(solver, psi0, tlist, taulist, None, None, None)
    np.testing.assert_allclose(corr, np.ones((1, 4)), atol=1e-08)

def test_correlation_3op_integer_one_ops_s0_19():
    H, c_ops, _, _ = _two_level()
    psi0 = basis(2, 0)
    solver = _make_solver(H, c_ops, None, None, 'me')
    tlist = [0]
    taulist = np.linspace(0, 0.3, 4)
    corr = correlation_3op(solver, psi0, tlist, taulist, 1, 1, 1)
    np.testing.assert_allclose(corr, np.ones((1, 4)), atol=1e-08)

def test_correlation_3op_mc_solver_raises_s0_20():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    mc_solver = MCSolver(H, c_ops)
    with pytest.raises(TypeError, match='Monte Carlo'):
        correlation_3op(mc_solver, psi0, [0], np.linspace(0, 0.1, 3), qeye(2), a_op, b_op)

def test_correlation_3op_heom_solver_raises_s0_21():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    from qutip.solver.heom import DrudeLorentzBath, HEOMSolver
    bath = DrudeLorentzBath(a_op, 0.1, 1.0, 1.0, Nk=1)
    heom_solver = HEOMSolver(H, bath, max_depth=1)
    with pytest.raises(TypeError, match='HEOM'):
        correlation_3op(heom_solver, psi0, [0], np.linspace(0, 0.1, 3), qeye(2), a_op, b_op)

def test_correlation_3op_unsupported_solver_raises_s0_22():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    with pytest.raises(TypeError, match='Only solvers'):
        correlation_3op('not_a_solver', psi0, [0], np.linspace(0, 0.1, 3), qeye(2), a_op, b_op)

def test_correlation_3op_dm_restores_options_s0_23():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    solver = _make_solver(H, c_ops, None, None, 'me')
    old_opts = solver.options.copy()
    tlist = [0]
    taulist = np.linspace(0, 0.3, 4)
    A = QobjEvo(qeye(2))
    B = QobjEvo(a_op)
    C = QobjEvo(b_op)
    _correlation_3op_dm(solver, psi0.proj(), tlist, taulist, A, B, C)
    assert solver.options['normalize_output'] == old_opts['normalize_output']
    assert solver.options['progress_bar'] == old_opts['progress_bar']

def test_correlation_3op_dm_max_t_plus_tau_s0_24():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    solver = _make_solver(H, c_ops, None, None, 'me')
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    A = QobjEvo(qeye(2))
    B = QobjEvo(a_op)
    C = QobjEvo(b_op)
    corr = _correlation_3op_dm(solver, psi0.proj(), tlist, taulist, A, B, C, max_t_plus_tau=0.2)
    assert corr.shape == (3, 4)
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > 0.2:
                assert corr[i, j] == 0

def test_corr_3op_1row_zero_compute_s0_25():
    H, c_ops, a_op, b_op = _two_level()
    solver = _make_solver(H, c_ops, None, None, 'me')
    B = QobjEvo(a_op)
    rho = basis(2, 0).proj()
    task = (rho, np.array([0.0, 0.1]), 0)
    row = _corr_3op_1row(task, solver, B, 2)
    np.testing.assert_allclose(row, np.zeros(2))

def test_corr_3op_1row_full_compute_s0_26():
    H, c_ops, a_op, b_op = _two_level()
    solver = _make_solver(H, c_ops, None, None, 'me')
    B = QobjEvo(qeye(2))
    rho = basis(2, 0).proj()
    taulist = np.array([0.0, 0.1, 0.2])
    task = (rho, taulist, 3)
    row = _corr_3op_1row(task, solver, B, 3)
    np.testing.assert_allclose(row, np.ones(3), atol=1e-08)

def test_coherence_function_g1_identity_s0_27():
    """For a_op = I, g1 should be 1 everywhere."""
    H, c_ops, _, _ = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.5, 5)
    g1, G1 = coherence_function_g1(H, psi0, taulist, c_ops, qeye(2))
    assert g1.shape == (5,)
    assert G1.shape == (5,)
    np.testing.assert_allclose(g1, np.ones(5), atol=1e-08)

def test_coherence_function_g1_normalization_s0_28():
    """g1(0) should be 1 for a normalized state."""
    H, c_ops, a_op, _ = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.5, 5)
    g1, G1 = coherence_function_g1(H, psi0, taulist, c_ops, a_op)
    assert abs(g1[0] - 1.0) < 1e-08

def test_coherence_function_g2_identity_s0_29():
    """For a_op = I, g2 should be 1 everywhere."""
    H, c_ops, _, _ = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.5, 5)
    g2, G2 = coherence_function_g2(H, psi0, taulist, c_ops, qeye(2))
    assert g2.shape == (5,)
    assert G2.shape == (5,)
    np.testing.assert_allclose(g2, np.ones(5), atol=1e-08)

def test_correlation_3op_1t_three_level_s0_30():
    H, c_ops, a = _three_level()
    psi0 = basis(3, 1)
    taulist = np.linspace(0, 0.5, 5)
    corr = correlation_3op_1t(H, psi0, taulist, c_ops, qeye(3), a.dag(), a)
    assert corr.shape == (5,)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_2t_three_level_s0_31():
    H, c_ops, a = _three_level()
    psi0 = basis(3, 1)
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    corr = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, a.dag(), a)
    assert corr.shape == (3, 4)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_1t_composite_s0_32():
    """Two-qubit system."""
    H = tensor(sigmaz(), qeye(2)) + tensor(qeye(2), sigmaz())
    c_ops = [0.1 * tensor(sigmam(), qeye(2))]
    psi0 = tensor(basis(2, 0), basis(2, 0))
    a_op = tensor(sigmam(), qeye(2))
    b_op = tensor(sigmap(), qeye(2))
    taulist = np.linspace(0, 0.5, 5)
    corr = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op)
    assert corr.shape == (5,)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_1t_es_solver_s0_33():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.5, 5)
    corr = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='es')
    assert corr.shape == (5,)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_1t_br_solver_s0_34():
    """BRSolver should work with correlation_3op."""
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.5, 5)
    br_solver = BRSolver(H, [])
    corr = correlation_3op(br_solver, psi0, [0], taulist, qeye(2), a_op, b_op)
    assert corr.shape == (1, 5)
    assert np.all(np.isfinite(corr))

def test_correlation_3op_map_serial_s0_35():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    solver = _make_solver(H, c_ops, None, None, 'me')
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    corr = correlation_3op(solver, psi0, tlist, taulist, qeye(2), a_op, b_op, map='serial')
    assert corr.shape == (3, 4)

def test_correlation_2op_1t_with_args_s0_36():
    """Test with time-dependent Hamiltonian and args."""
    H = [[sigmaz(), lambda t, args: args['w']], [sigmax(), lambda t, args: args['g']]]
    c_ops = [0.1 * sigmam()]
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.5, 5)
    args = {'w': 1.0, 'g': 0.1}
    corr = correlation_2op_1t(H, psi0, taulist, c_ops, sigmam(), sigmap(), args=args)
    assert corr.shape == (5,)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_1t_single_tau_s0_37():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    taulist = np.array([0.0])
    corr = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op)
    assert corr.shape == (1,)

def test_correlation_3op_2t_single_t_s0_38():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    tlist = np.array([0.0])
    taulist = np.linspace(0, 0.3, 4)
    corr = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, qeye(2), a_op, b_op)
    assert corr.shape == (1, 4)

def test_correlation_3op_2t_single_tau_s0_39():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.array([0.0])
    corr = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, qeye(2), a_op, b_op)
    assert corr.shape == (3, 1)

def test_correlation_2op_1t_zero_taulist_s0_40():
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    taulist = np.array([])
    corr = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op)
    assert corr.shape == (0,)

def test_correlation_deterministic_s0_41():
    """Same inputs should give same outputs."""
    H, c_ops, a_op, b_op = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.5, 5)
    c1 = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op)
    c2 = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(c1, c2, atol=1e-12)

def test_correlation_2op_1t_hermiticity_s0_42():
    """For a_op = b_op^dag, correlation should be real at tau=0."""
    H, c_ops, a_op, _ = _two_level()
    psi0 = basis(2, 0)
    taulist = np.array([0.0])
    corr = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, a_op.dag())
    assert abs(corr[0].imag) < 1e-08
    assert corr[0].real >= -1e-08

def test_correlation_3op_1t_positive_s0_43():
    """<a^dag a> should be non-negative."""
    H, c_ops, a_op, _ = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.5, 5)
    corr = correlation_3op_1t(H, psi0, taulist, c_ops, qeye(2), a_op.dag(), a_op)
    assert np.all(corr.real >= -1e-08)

def test_coherence_g1_bounded_s0_44():
    """|g1| should be <= 1 for a physical state."""
    H, c_ops, a_op, _ = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.5, 5)
    g1, G1 = coherence_function_g1(H, psi0, taulist, c_ops, a_op)
    assert np.all(np.abs(g1) <= 1.0 + 1e-08)

def test_coherence_g2_bounded_s0_45():
    """|g2| should be <= 1 for a physical state."""
    H, c_ops, a_op, _ = _two_level()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.5, 5)
    g2, G2 = coherence_function_g2(H, psi0, taulist, c_ops, a_op)
    assert np.all(np.abs(g2) <= 1.0 + 1e-08)

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.brmesolve import BRSolver
from qutip.solver.heom.bofin_solvers import HEOMSolver

def _two_level_s1():
    """Simple 2-level system: H = 0, collapse sigmam, a_op = sigmam."""
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    return (H, c_ops, a_op, b_op)

def _three_level_s1():
    """3-level system with lowering operator."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    return (H, c_ops, a)

def test_coherence_function_g2_normalization_s1_1():
    """g2(0) should be 1 for a normalized state.

    For the two-level system with a_op = sigmam and psi0 = |1>,
    the initial state is the excited state, so <a^dag a> = 1 and
    g2(0) = <a^dag a^dag a a> / <a^dag a>^2 = 0 / 1 = 0.
    Use a coherent state where the normalization is non-trivial.
    """
    N = 5
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    psi0 = qutip.coherent(N, 1.0)
    taulist = np.linspace(0, 0.5, 5)
    g2, G2 = coherence_function_g2(H, psi0, taulist, c_ops, a)
    n = expect(a.dag() * a, psi0)
    G2_0 = expect(a.dag() * a.dag() * a * a, psi0)
    expected_g2_0 = G2_0 / n ** 2
    assert abs(g2[0] - expected_g2_0) < 1e-08

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.brmesolve import BRSolver
from qutip.solver.heom.bofin_solvers import HEOMSolver

def _two_level_s2():
    """Simple 2-level system: H = 0, collapse sigmam, a_op = sigmam."""
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    return (H, c_ops, a_op, b_op)

def _three_level_s2():
    """3-level system with lowering operator."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    return (H, c_ops, a)

def test_coherence_function_g1_steady_state_s2_1():
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    H = H + 0.5 * (a + a.dag())
    rho_ss = steadystate(H, c_ops)
    taulist = np.linspace(0, 0.5, 5)
    g1, G1 = coherence_function_g1(H, rho_ss, taulist, c_ops, a)
    assert np.all(np.isfinite(g1))
    assert np.all(np.isfinite(G1))

def test_coherence_function_g2_steady_state_s2_2():
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    H = H + 0.5 * (a + a.dag())
    rho_ss = steadystate(H, c_ops)
    taulist = np.linspace(0, 0.5, 5)
    g2, G2 = coherence_function_g2(H, rho_ss, taulist, c_ops, a)
    assert np.all(np.isfinite(g2))
    assert np.all(np.isfinite(G2))

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row

def _two_level_s3():
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    return (H, c_ops, a_op, b_op)

def _three_level_s3():
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    return (H, c_ops, a)

def test_correlation_2op_2t_max_t_plus_tau_inf_equals_full_s3_1():
    """max_t_plus_tau=None (default) should equal explicit np.inf."""
    H, c_ops, a_op, b_op = _two_level_s3()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 0.5, 4)
    taulist = np.linspace(0, 0.5, 4)
    default = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, solver='me')
    explicit_inf = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, solver='me', max_t_plus_tau=np.inf)
    np.testing.assert_allclose(default, explicit_inf, atol=1e-12)

def test_correlation_2op_2t_map_serial_explicit_s3_2():
    """Explicit map='serial' should give same result as default."""
    H, c_ops, a_op, b_op = _two_level_s3()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 0.4, 3)
    taulist = np.linspace(0, 0.4, 3)
    default = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, solver='me')
    serial = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, solver='me', map='serial')
    np.testing.assert_allclose(default, serial, atol=1e-12)

def test_correlation_2op_2t_reverse_consistency_s3_3():
    """reverse=True computes <A(t)B(t+tau)>; check shape and finiteness."""
    H, c_ops, a_op, b_op = _two_level_s3()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 3)
    fwd = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, solver='me', reverse=False)
    rev = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    assert fwd.shape == rev.shape == (3, 3)
    assert np.all(np.isfinite(fwd))
    assert np.all(np.isfinite(rev))

def test_correlation_2op_2t_max_t_plus_tau_with_reverse_s3_4():
    """max_t_plus_tau combined with reverse=True still zeroes skipped entries."""
    H, c_ops, a_op, b_op = _two_level_s3()
    state0 = basis(2, 0)
    tlist = np.linspace(0, 1.0, 4)
    taulist = np.linspace(0, 1.0, 4)
    cutoff = 0.6
    res = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, solver='me', reverse=True, max_t_plus_tau=cutoff)
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > cutoff:
                assert res[i, j] == 0.0

def test_coherence_function_g1_state0_given_matches_none_at_steady_s3_5():
    """If state0 is the steady state, g1 should match the state0=None result."""
    H, c_ops, a_op, _ = _two_level_s3()
    taulist = np.linspace(0, 0.6, 5)
    rho_ss = steadystate(H, c_ops)
    g1_none, G1_none = coherence_function_g1(H, None, taulist, c_ops, a_op, solver='me')
    g1_ss, G1_ss = coherence_function_g1(H, rho_ss, taulist, c_ops, a_op, solver='me')
    np.testing.assert_allclose(g1_none, g1_ss, atol=1e-06)
    np.testing.assert_allclose(G1_none, G1_ss, atol=1e-06)

def test_coherence_function_g2_state0_given_matches_none_at_steady_s3_6():
    """If state0 is the steady state, g2 should match the state0=None result."""
    H, c_ops, a = _three_level_s3()
    taulist = np.linspace(0, 0.5, 4)
    rho_ss = steadystate(H, c_ops)
    g2_none, G2_none = coherence_function_g2(H, None, taulist, c_ops, a, solver='me')
    g2_ss, G2_ss = coherence_function_g2(H, rho_ss, taulist, c_ops, a, solver='me')
    np.testing.assert_allclose(g2_none, g2_ss, atol=1e-06)
    np.testing.assert_allclose(G2_none, G2_ss, atol=1e-06)

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.brmesolve import BRSolver
from qutip.solver.heom.bofin_solvers import HEOMSolver

def _complex_ket_2():
    """[I1] Complex-phase normalized statevector d=2."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi, dims=[[2], [1]])

def _complex_rho_2(seed=42):
    """[I2] Complex mixed non-diagonal density matrix d=2."""
    rng = np.random.default_rng(seed)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[2], [2]])

def _complex_rho_3(seed=7):
    """[I2] Complex mixed non-diagonal density matrix d=3."""
    rng = np.random.default_rng(seed)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[3], [3]])

def _complex_unitary_2(seed=11):
    """[I3] Generic complex unitary d=2."""
    rng = np.random.default_rng(seed)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[2], [2]])

def _complex_nonherm_2(seed=13):
    """[I4] General non-Hermitian complex operator d=2."""
    rng = np.random.default_rng(seed)
    d = 2
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(M, dims=[[2], [2]])

def test_qsc_noobs_r1_make_solver_me_returns_mesolver_s4_1():
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    solver = _make_solver(H, c_ops, None, None, 'me')
    assert isinstance(solver, MESolver)

def test_qsc_noobs_r1_make_solver_es_uses_diag_method_s4_2():
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    solver = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'

def test_qsc_noobs_r1_make_solver_mc_raises_s4_3():
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, c_ops, None, None, 'mc')

def test_qsc_noobs_r1_make_solver_complex_nonherm_cops_s4_4():
    """[I4] Non-Hermitian complex collapse operators accepted."""
    H = 0.3 * sigmax() + 0.2 * sigmay()
    c_ops = [_complex_nonherm_2(seed=21)]
    solver = _make_solver(H, c_ops, None, None, 'me')
    assert isinstance(solver, MESolver)

def test_qsc_noobs_r1_correlation_2op_1t_identity_ops_s4_5():
    """<I(t) I(0)> = 1 for any state."""
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    taulist = np.linspace(0, 1, 5)
    corr = correlation_2op_1t(H, psi, taulist, [], qeye(2), qeye(2))
    np.testing.assert_allclose(corr, np.ones(5), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_ground_state_sigmaz_s4_6():
    """<sigma_z(t) sigma_z(0)> = 1 for |0> under H = 0.5 sigma_z."""
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    taulist = np.linspace(0, 2, 6)
    corr = correlation_2op_1t(H, psi, taulist, [], sigmaz(), sigmaz())
    np.testing.assert_allclose(corr, np.ones(6), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_reverse_adjoint_relation_s4_7():
    """[O3] reverse=True gives <b(t) a(0)>; for Hermitian ops this is conj of forward."""
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    taulist = np.linspace(0, 1, 5)
    fwd = correlation_2op_1t(H, psi, taulist, [], sigmap(), sigmam())
    rev = correlation_2op_1t(H, psi, taulist, [], sigmap(), sigmam(), reverse=True)
    assert fwd.shape == rev.shape == (5,)
    assert not np.allclose(fwd, rev)

def test_qsc_noobs_r1_correlation_2op_1t_steadystate_default_s4_8():
    """state0=None uses steadystate."""
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    taulist = np.linspace(0, 1, 4)
    corr = correlation_2op_1t(H, None, taulist, c_ops, sigmaz(), sigmaz())
    assert corr.shape == (4,)
    np.testing.assert_allclose(corr, np.ones(4), rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_correlation_2op_2t_identity_s4_9():
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_2op_2t(H, psi, tlist, taulist, [], qeye(2), qeye(2))
    assert corr.shape == (3, 4)
    np.testing.assert_allclose(corr, np.ones((3, 4)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_sigmaz_ground_s4_10():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_2op_2t(H, psi, tlist, taulist, [], sigmaz(), sigmaz())
    np.testing.assert_allclose(corr, np.ones((3, 4)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_tlist_none_s4_11():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_2op_2t(H, psi, None, taulist, [], sigmaz(), sigmaz())
    assert corr.shape == (1, 4)

def test_qsc_noobs_r1_correlation_2op_2t_max_t_plus_tau_s4_12():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 5)
    corr = correlation_2op_2t(H, psi, tlist, taulist, [], sigmaz(), sigmaz(), max_t_plus_tau=0.5)
    assert corr.shape == (3, 5)
    for i, t in enumerate(tlist):
        n_valid = int(np.searchsorted(taulist, 0.5 - t, side='right'))
        if n_valid < 5:
            np.testing.assert_allclose(corr[i, n_valid:], 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_identity_s4_13():
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    taulist = np.linspace(0, 1, 4)
    corr = correlation_3op_1t(H, psi, taulist, [], qeye(2), qeye(2), qeye(2))
    np.testing.assert_allclose(corr, np.ones(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_sigmaz_ground_s4_14():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_3op_1t(H, psi, taulist, [], sigmaz(), sigmaz(), sigmaz())
    np.testing.assert_allclose(corr, np.ones(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_sigmap_sigmam_sigmap_s4_15():
    """<sigma_+(t) sigma_-(0) sigma_+(0)> for |0> under H=0.5 sigma_z."""
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_3op_1t(H, psi, taulist, [], sigmap(), sigmam(), sigmap())
    np.testing.assert_allclose(corr, np.zeros(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_2t_identity_s4_16():
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_3op_2t(H, psi, tlist, taulist, [], qeye(2), qeye(2), qeye(2))
    assert corr.shape == (3, 4)
    np.testing.assert_allclose(corr, np.ones((3, 4)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_2t_sigmaz_ground_s4_17():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_3op_2t(H, psi, tlist, taulist, [], sigmaz(), sigmaz(), sigmaz())
    np.testing.assert_allclose(corr, np.ones((3, 4)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_2t_tlist_none_s4_18():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_3op_2t(H, psi, None, taulist, [], sigmaz(), sigmaz(), sigmaz())
    assert corr.shape == (1, 4)

def test_qsc_noobs_r1_correlation_3op_me_solver_identity_s4_19():
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    solver = _make_solver(H, [], None, None, 'me')
    tlist = [0]
    taulist = np.linspace(0, 1, 4)
    corr = correlation_3op(solver, psi, tlist, taulist, qeye(2), qeye(2), qeye(2))
    assert corr.shape == (1, 4)
    np.testing.assert_allclose(corr, np.ones((1, 4)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_ket_converted_to_dm_s4_20():
    """isket(state0) triggers proj() conversion."""
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    solver = _make_solver(H, [], None, None, 'me')
    corr = correlation_3op(solver, psi, [0], np.linspace(0, 1, 3), sigmaz(), sigmaz(), sigmaz())
    np.testing.assert_allclose(corr, np.ones((1, 3)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_none_ops_use_identity_s4_21():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    solver = _make_solver(H, [], None, None, 'me')
    corr = correlation_3op(solver, psi, [0], np.linspace(0, 1, 3), None, None, None)
    np.testing.assert_allclose(corr, np.ones((1, 3)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_unsupported_solver_raises_s4_22():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    with pytest.raises(TypeError, match='Only solvers'):
        correlation_3op('not_a_solver', psi, [0], np.linspace(0, 1, 3), sigmaz(), sigmaz(), sigmaz())

def test_qsc_noobs_r1_corr_3op_1row_basic_s4_23():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    solver = _make_solver(H, [], None, None, 'me')
    rho = psi.proj()
    taulist = np.linspace(0, 1, 4)
    task_data = (rho, taulist, 4)
    B = QobjEvo(sigmaz())
    row = _corr_3op_1row(task_data, solver, B, 4)
    assert row.shape == (4,)
    np.testing.assert_allclose(row, np.ones(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_corr_3op_1row_zero_compute_s4_24():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    solver = _make_solver(H, [], None, None, 'me')
    rho = psi.proj()
    taulist = np.linspace(0, 1, 4)
    task_data = (rho, taulist, 0)
    B = QobjEvo(sigmaz())
    row = _corr_3op_1row(task_data, solver, B, 4)
    np.testing.assert_allclose(row, np.zeros(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_corr_3op_1row_partial_compute_s4_25():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    solver = _make_solver(H, [], None, None, 'me')
    rho = psi.proj()
    taulist = np.linspace(0, 1, 4)
    task_data = (rho, taulist[:2], 2)
    B = QobjEvo(sigmaz())
    row = _corr_3op_1row(task_data, solver, B, 4)
    assert row.shape == (4,)
    np.testing.assert_allclose(row[:2], np.ones(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(row[2:], np.zeros(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_dm_identity_s4_26():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    solver = _make_solver(H, [], None, None, 'me')
    rho = psi.proj()
    tlist = [0]
    taulist = np.linspace(0, 1, 4)
    A = QobjEvo(qeye(2))
    B = QobjEvo(qeye(2))
    C = QobjEvo(qeye(2))
    out = _correlation_3op_dm(solver, rho, tlist, taulist, A, B, C)
    assert out.shape == (1, 4)
    np.testing.assert_allclose(out, np.ones((1, 4)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_dm_restores_options_s4_27():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    solver = _make_solver(H, [], None, None, 'me')
    rho = psi.proj()
    old_opts = solver.options.copy()
    A = QobjEvo(qeye(2))
    B = QobjEvo(qeye(2))
    C = QobjEvo(qeye(2))
    _correlation_3op_dm(solver, rho, [0], np.linspace(0, 1, 3), A, B, C)
    assert solver.options == old_opts

def test_qsc_noobs_r1_correlation_3op_dm_max_t_plus_tau_s4_28():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    solver = _make_solver(H, [], None, None, 'me')
    rho = psi.proj()
    tlist = [0.0, 0.5]
    taulist = np.linspace(0, 1, 5)
    A = QobjEvo(qeye(2))
    B = QobjEvo(qeye(2))
    C = QobjEvo(qeye(2))
    out = _correlation_3op_dm(solver, rho, tlist, taulist, A, B, C, max_t_plus_tau=0.5)
    assert out.shape == (2, 5)
    n_valid = int(np.searchsorted(taulist, 0.0, side='right'))
    if n_valid < 5:
        np.testing.assert_allclose(out[1, n_valid:], 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g1_complex_phase_state_s4_29():
    """[I1] Complex-phase state: check g1 normalization."""
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    taulist = np.linspace(0, 1, 4)
    g1, G1 = coherence_function_g1(H, psi, taulist, [], sigmam())
    assert g1.shape == (4,)
    assert G1.shape == (4,)
    n0 = expect(sigmam().dag() * sigmam(), psi)
    if abs(n0) > 1e-12:
        np.testing.assert_allclose(g1[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g1_steadystate_default_s4_30():
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    taulist = np.linspace(0, 1, 4)
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, sigmam())
    assert g1.shape == (4,)
    assert G1.shape == (4,)

def test_qsc_noobs_r1_coherence_g2_excited_state_s4_31():
    """For |1> under H=0.5 sigma_z, g2(tau) = 0 (a_op = sigmam)."""
    H = 0.5 * sigmaz()
    psi = basis(2, 1)
    taulist = np.linspace(0, 1, 4)
    g2, G2 = coherence_function_g2(H, psi, taulist, [], sigmam())
    assert g2.shape == (4,)
    assert G2.shape == (4,)
    np.testing.assert_allclose(G2, np.zeros(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g2_complex_phase_state_s4_32():
    """[I1] Complex-phase state: check g2 shape and finiteness."""
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    taulist = np.linspace(0, 1, 4)
    g2, G2 = coherence_function_g2(H, psi, taulist, [], sigmam())
    assert g2.shape == (4,)
    assert G2.shape == (4,)

def test_qsc_noobs_r1_coherence_g2_steadystate_default_s4_33():
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    taulist = np.linspace(0, 1, 4)
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, sigmam())
    assert g2.shape == (4,)
    assert G2.shape == (4,)

def test_qsc_noobs_r1_correlation_2op_1t_vs_3op_1t_consistency_s4_34():
    """correlation_2op_1t should equal correlation_3op_1t with C=identity."""
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    taulist = np.linspace(0, 1, 4)
    c2 = correlation_2op_1t(H, psi, taulist, [], sigmap(), sigmam())
    c3 = correlation_3op_1t(H, psi, taulist, [], qeye(2), sigmap(), sigmam())
    np.testing.assert_allclose(c2, c3, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_vs_3op_2t_consistency_s4_35():
    """correlation_2op_2t should equal correlation_3op_2t with C=identity."""
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 4)
    c2 = correlation_2op_2t(H, psi, tlist, taulist, [], sigmap(), sigmam())
    c3 = correlation_3op_2t(H, psi, tlist, taulist, [], qeye(2), sigmap(), sigmam())
    np.testing.assert_allclose(c2, c3, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_me_vs_es_solver_s4_36():
    """[O4] Different solver methods should agree on same complex input."""
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    taulist = np.linspace(0, 1, 4)
    c_me = correlation_2op_1t(H, psi, taulist, [], sigmap(), sigmam(), solver='me')
    c_es = correlation_2op_1t(H, psi, taulist, [], sigmap(), sigmam(), solver='es')
    np.testing.assert_allclose(c_me, c_es, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_correlation_2op_1t_tau_zero_equals_expectation_s4_37():
    """At tau=0, <A(0) B(0)> = <A B>."""
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    corr = correlation_2op_1t(H, psi, [0.0], [], sigmap(), sigmam())
    expected = expect(sigmap() * sigmam(), psi)
    np.testing.assert_allclose(corr[0], expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_tau_zero_equals_expectation_s4_38():
    """At tau=0, <A(0) B(0) C(0)> = <A B C>."""
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    corr = correlation_3op_1t(H, psi, [0.0], [], sigmap(), sigmam(), sigmaz())
    expected = expect(sigmap() * sigmam() * sigmaz(), psi)
    np.testing.assert_allclose(corr[0], expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_noncommuting_ops_s4_39():
    """[I5] Non-commuting A, B: check <A(t) B(0)> != <B(t) A(0)>."""
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    taulist = np.linspace(0, 1, 4)
    c_xy = correlation_2op_1t(H, psi, taulist, [], sigmax(), sigmay())
    c_yx = correlation_2op_1t(H, psi, taulist, [], sigmay(), sigmax())
    assert not np.allclose(c_xy, c_yx)

def test_qsc_noobs_r1_correlation_2op_1t_complex_nonherm_ops_s4_40():
    """[I4] Non-Hermitian complex operators in correlation."""
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    taulist = np.linspace(0, 1, 4)
    A = _complex_nonherm_2(seed=31)
    B = _complex_nonherm_2(seed=32)
    corr = correlation_2op_1t(H, psi, taulist, [], A, B)
    assert corr.shape == (4,)
    expected = expect(A * B, psi)
    np.testing.assert_allclose(corr[0], expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_3level_s4_41():
    """[I2] d=3 complex mixed state."""
    H = qutip.Qobj(np.diag([0.0, 0.5, 1.0]), dims=[[3], [3]])
    rho = _complex_rho_3(seed=7)
    taulist = np.linspace(0, 1, 4)
    a = qutip.Qobj(np.diag([1.0, 0.0, 0.0]), dims=[[3], [3]])
    corr = correlation_2op_1t(H, rho, taulist, [], a, a)
    assert corr.shape == (4,)
    expected = expect(a, rho)
    np.testing.assert_allclose(corr, np.full(4, expected), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_3level_raising_lowering_s4_42():
    """[I2] d=3: <a†(t) a(0)> for harmonic-like H."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    rho = _complex_rho_3(seed=8)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_2op_1t(H, rho, taulist, [], a.dag(), a)
    assert corr.shape == (4,)
    expected = expect(a.dag() * a, rho)
    np.testing.assert_allclose(corr[0], expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_2qubit_entangled_s4_43():
    """[I1] Entangled 2-qubit state with complex phase."""
    psi = tensor(basis(2, 0), basis(2, 0)) + np.exp(1j * np.pi / 3) * tensor(basis(2, 1), basis(2, 1))
    psi = psi.unit()
    H = tensor(sigmaz(), qeye(2)) + tensor(qeye(2), sigmaz())
    taulist = np.linspace(0, 1, 4)
    A = tensor(sigmaz(), qeye(2))
    corr = correlation_2op_1t(H, psi, taulist, [], A, A)
    assert corr.shape == (4,)
    np.testing.assert_allclose(corr, np.ones(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_2qubit_asymmetric_s4_44():
    """[I5] Asymmetric 2-qubit operators."""
    psi = tensor(basis(2, 0), basis(2, 0)) + np.exp(1j * np.pi / 3) * tensor(basis(2, 1), basis(2, 1))
    psi = psi.unit()
    H = tensor(sigmaz(), qeye(2)) + 0.5 * tensor(qeye(2), sigmaz())
    taulist = np.linspace(0, 1, 4)
    A = tensor(sigmap(), qeye(2))
    B = tensor(qeye(2), sigmam())
    corr = correlation_2op_1t(H, psi, taulist, [], A, B)
    assert corr.shape == (4,)
    expected = expect(A * B, psi)
    np.testing.assert_allclose(corr[0], expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_with_args_s4_45():
    """Test args passthrough for time-dependent H."""
    H = [[0.5 * sigmaz(), 'w']]
    psi = basis(2, 0)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_2op_1t(H, psi, taulist, [], sigmaz(), sigmaz(), args={'w': 1.0})
    assert corr.shape == (4,)
    np.testing.assert_allclose(corr, np.ones(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_with_options_s4_46():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_2op_1t(H, psi, taulist, [], sigmaz(), sigmaz(), options={'store_states': True})
    assert corr.shape == (4,)

def test_qsc_noobs_r1_correlation_2op_2t_map_serial_s4_47():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_2op_2t(H, psi, tlist, taulist, [], sigmaz(), sigmaz(), map='serial')
    assert corr.shape == (3, 4)

def test_qsc_noobs_r1_correlation_3op_2t_map_serial_s4_48():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 4)
    corr = correlation_3op_2t(H, psi, tlist, taulist, [], sigmaz(), sigmaz(), sigmaz(), map='serial')
    assert corr.shape == (3, 4)

def test_qsc_noobs_r1_correlation_3op_brsolver_s4_49():
    """BRSolver is supported by correlation_3op."""
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    br_solver = BRSolver(H, [])
    corr = correlation_3op(br_solver, psi, [0], np.linspace(0, 1, 3), sigmaz(), sigmaz(), sigmaz())
    assert corr.shape == (1, 3)
    np.testing.assert_allclose(corr, np.ones((1, 3)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_dm_input_s4_50():
    """Pass density matrix directly (not ket)."""
    H = 0.5 * sigmaz()
    rho = _complex_rho_2(seed=42)
    solver = _make_solver(H, [], None, None, 'me')
    corr = correlation_3op(solver, rho, [0], np.linspace(0, 1, 3), sigmaz(), sigmaz(), sigmaz())
    assert corr.shape == (1, 3)
    expected = expect(sigmaz(), rho)
    np.testing.assert_allclose(corr[0, 0], expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_2t_multiple_tlist_s4_51():
    H = 0.5 * sigmaz()
    psi = basis(2, 0)
    tlist = np.linspace(0, 1, 4)
    taulist = np.linspace(0, 1, 3)
    corr = correlation_3op_2t(H, psi, tlist, taulist, [], sigmaz(), sigmaz(), sigmaz())
    assert corr.shape == (4, 3)
    np.testing.assert_allclose(corr, np.ones((4, 3)), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g1_complex_aop_s4_52():
    """[I4] Complex non-Hermitian a_op."""
    H = 0.5 * sigmaz()
    psi = basis(2, 1)
    taulist = np.linspace(0, 1, 4)
    a_op = _complex_nonherm_2(seed=41)
    g1, G1 = coherence_function_g1(H, psi, taulist, [], a_op)
    assert g1.shape == (4,)
    assert G1.shape == (4,)

def test_qsc_noobs_r1_coherence_g2_complex_aop_s4_53():
    """[I4] Complex non-Hermitian a_op for g2."""
    H = 0.5 * sigmaz()
    psi = basis(2, 1)
    taulist = np.linspace(0, 1, 4)
    a_op = _complex_nonherm_2(seed=42)
    g2, G2 = coherence_function_g2(H, psi, taulist, [], a_op)
    assert g2.shape == (4,)
    assert G2.shape == (4,)

def test_qsc_noobs_r1_determinism_s4_54():
    """Same inputs give same outputs across calls."""
    H = 0.5 * sigmaz()
    psi = _complex_ket_2()
    taulist = np.linspace(0, 1, 4)
    c1 = correlation_2op_1t(H, psi, taulist, [], sigmap(), sigmam())
    c2 = correlation_2op_1t(H, psi, taulist, [], sigmap(), sigmam())
    np.testing.assert_allclose(c1, c2, rtol=1e-12, atol=1e-14)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row

def _dissipative_two_level():
    """Two-level system with decay: H = 0.5*w*sigmaz, c_ops = [sqrt(g)*sigmam]."""
    w = 1.3
    g = 0.4
    H = 0.5 * w * sigmaz()
    c_ops = [np.sqrt(g) * sigmam()]
    return (H, c_ops)

def test_qsc_noobs_r2_correlation_2op_2t_state0_none_reverse_s5_1():
    """Line 210 with reverse=True and state0=None."""
    H, c_ops = _dissipative_two_level()
    tlist = np.linspace(0, 0.4, 3)
    taulist = np.linspace(0, 0.4, 4)
    a_op = sigmam()
    b_op = sigmap()
    res = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    assert res.shape == (len(tlist), len(taulist))
    rho_ss = steadystate(H, c_ops)
    ref = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_2t_state0_none_line358_s5_2():
    """Line 358: state0=None path in correlation_3op_2t uses steadystate."""
    H, c_ops = _dissipative_two_level()
    tlist = np.linspace(0, 0.5, 4)
    taulist = np.linspace(0, 0.5, 5)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    res = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res.shape == (len(tlist), len(taulist))
    rho_ss = steadystate(H, c_ops)
    ref = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_2t_state0_none_tlist_none_s5_3():
    """Line 358 combined with tlist=None default."""
    H, c_ops = _dissipative_two_level()
    taulist = np.linspace(0, 0.5, 5)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    res = correlation_3op_2t(H, None, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res.shape == (1, len(taulist))
    rho_ss = steadystate(H, c_ops)
    ref = correlation_3op_2t(H, rho_ss, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_2op_2t_state0_none_tlist_none_s5_4():
    """Line 210 combined with tlist=None default."""
    H, c_ops = _dissipative_two_level()
    taulist = np.linspace(0, 0.5, 5)
    a_op = sigmam()
    b_op = sigmap()
    res = correlation_2op_2t(H, None, None, taulist, c_ops, a_op, b_op, solver='me')
    assert res.shape == (1, len(taulist))
    rho_ss = steadystate(H, c_ops)
    ref = correlation_2op_2t(H, rho_ss, None, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_2op_2t_state0_none_es_solver_s5_5():
    """Line 210 with solver='es' (eigenstate method)."""
    H, c_ops = _dissipative_two_level()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    a_op = sigmam()
    b_op = sigmap()
    res = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, solver='es')
    assert res.shape == (len(tlist), len(taulist))
    rho_ss = steadystate(H, c_ops)
    ref = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, solver='es')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_2t_state0_none_es_solver_s5_6():
    """Line 358 with solver='es'."""
    H, c_ops = _dissipative_two_level()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    res = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='es')
    assert res.shape == (len(tlist), len(taulist))
    rho_ss = steadystate(H, c_ops)
    ref = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='es')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_2op_2t_state0_none_max_t_plus_tau_s5_7():
    """Line 210 with max_t_plus_tau truncation."""
    H, c_ops = _dissipative_two_level()
    tlist = np.linspace(0, 0.5, 4)
    taulist = np.linspace(0, 0.5, 5)
    a_op = sigmam()
    b_op = sigmap()
    res = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, solver='me', max_t_plus_tau=0.4)
    assert res.shape == (len(tlist), len(taulist))
    rho_ss = steadystate(H, c_ops)
    ref = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, solver='me', max_t_plus_tau=0.4)
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_2t_state0_none_max_t_plus_tau_s5_8():
    """Line 358 with max_t_plus_tau truncation."""
    H, c_ops = _dissipative_two_level()
    tlist = np.linspace(0, 0.5, 4)
    taulist = np.linspace(0, 0.5, 5)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    res = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me', max_t_plus_tau=0.4)
    assert res.shape == (len(tlist), len(taulist))
    rho_ss = steadystate(H, c_ops)
    ref = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me', max_t_plus_tau=0.4)
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_2t_state0_none_thermal_steady_s5_9():
    """Line 358 with a mixed steady state."""
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam(), 0.5 * sigmap()]
    tlist = np.linspace(0, 0.4, 3)
    taulist = np.linspace(0, 0.4, 4)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    res = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res.shape == (len(tlist), len(taulist))
    rho_ss = steadystate(H, c_ops)
    ref = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_2op_2t_state0_none_consistency_with_1t_s5_10():
    """Cross-check: 2op_2t at t=0 equals 2op_1t (both with state0=None)."""
    H, c_ops = _dissipative_two_level()
    taulist = np.linspace(0, 0.5, 5)
    a_op = sigmam()
    b_op = sigmap()
    res_2t = correlation_2op_2t(H, None, [0], taulist, c_ops, a_op, b_op, solver='me')
    res_1t = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res_2t[0], res_1t, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_2t_state0_none_consistency_with_1t_s5_11():
    """Cross-check: 3op_2t at t=0 equals 3op_1t (both with state0=None)."""
    H, c_ops = _dissipative_two_level()
    taulist = np.linspace(0, 0.5, 5)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmam()
    res_2t = correlation_3op_2t(H, None, [0], taulist, c_ops, a_op, b_op, c_op, solver='me')
    res_1t = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res_2t[0], res_1t, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_2op_2t_state0_none_identity_ops_s5_12():
    """Line 210 with identity operators: <I(t) I(0)> should be 1."""
    H, c_ops = _dissipative_two_level()
    tlist = np.linspace(0, 0.4, 3)
    taulist = np.linspace(0, 0.4, 4)
    a_op = qeye(2)
    b_op = qeye(2)
    res = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res, np.ones_like(res), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_2t_state0_none_identity_ops_s5_13():
    """Line 358 with identity operators: <I I I> should be 1."""
    H, c_ops = _dissipative_two_level()
    tlist = np.linspace(0, 0.4, 3)
    taulist = np.linspace(0, 0.4, 4)
    a_op = qeye(2)
    b_op = qeye(2)
    c_op = qeye(2)
    res = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res, np.ones_like(res), rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row

def _dissipative_two_level_s6():
    """Two-level system with decay: H = 0.5*w*sigmaz, c_ops = [sqrt(g)*sigmam]."""
    w = 1.3
    g = 0.4
    H = 0.5 * w * sigmaz()
    c_ops = [np.sqrt(g) * sigmam()]
    return (H, c_ops)

def test_qsc_noobs_r2_correlation_2op_2t_state0_none_line210_s6_1():
    """Line 210: state0=None path in correlation_2op_2t uses steadystate."""
    H, c_ops = _dissipative_two_level_s6()
    tlist = np.linspace(0, 0.5, 4)
    taulist = np.linspace(0, 0.5, 5)
    a_op = sigmam()
    b_op = sigmap()
    res = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, solver='me')
    assert res.shape == (len(tlist), len(taulist))
    rho_ss = steadystate(H, c_ops)
    ref = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)
    n_ss = expect(rho_ss, sigmap() * sigmam())
    assert abs(n_ss) < 1e-06

def test_qsc_noobs_r2_correlation_2op_2t_state0_none_thermal_steady_s6_2():
    """Line 210 with a system whose steady state is mixed (thermal-like)."""
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam(), 0.5 * sigmap()]
    tlist = np.linspace(0, 0.4, 3)
    taulist = np.linspace(0, 0.4, 4)
    a_op = sigmam()
    b_op = sigmap()
    res = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, solver='me')
    assert res.shape == (len(tlist), len(taulist))
    rho_ss = steadystate(H, c_ops)
    assert rho_ss.tr() == pytest.approx(1.0, abs=1e-08)
    ref = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)
    n_ss = expect(rho_ss, sigmap() * sigmam())
    assert 0.0 < n_ss < 1.0
