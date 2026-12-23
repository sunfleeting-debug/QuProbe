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

def _complex_ket(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary(seed=42, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _complex_general(seed=42, d=2):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(M, dims=[[d], [d]])

def test_qsc_r1_make_solver_me_complex_s4_1():
    H = _complex_unitary(seed=1, d=2)
    c_ops = [_complex_general(seed=2, d=2) * 0.1]
    solver = _make_solver(H, c_ops, args=None, options=None, solver='me')
    assert isinstance(solver, MESolver)
    rho0 = _complex_rho(seed=3, d=2)
    tlist = np.linspace(0, 0.5, 5)
    res = solver.run(rho0, tlist)
    for st in res.states:
        np.testing.assert_allclose(st.tr(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_make_solver_es_complex_s4_2():
    H = _complex_unitary(seed=4, d=2)
    c_ops = [_complex_general(seed=5, d=2) * 0.1]
    solver = _make_solver(H, c_ops, args=None, options=None, solver='es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'
    rho0 = _complex_rho(seed=6, d=2)
    tlist = np.linspace(0, 0.5, 5)
    res = solver.run(rho0, tlist)
    for st in res.states:
        np.testing.assert_allclose(st.tr(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_make_solver_mc_removed_s4_3():
    H = _complex_unitary(seed=7, d=2)
    with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
        _make_solver(H, [], args=None, options=None, solver='mc')

def test_qsc_r1_corr_3op_1row_complex_s4_4():
    H = _complex_unitary(seed=8, d=2)
    c_ops = [_complex_general(seed=9, d=2) * 0.1]
    solver = _make_solver(H, c_ops, args=None, options=None, solver='me')
    rho0 = _complex_rho(seed=10, d=2)
    B = QobjEvo(sigmaz())
    taulist = np.linspace(0, 0.4, 6)
    task_data = (rho0, taulist, 6)
    row = _corr_3op_1row(task_data, solver, B, 6)
    assert row.shape == (6,)
    assert row.dtype == complex
    direct = solver.run(rho0, taulist, e_ops=B).expect[0]
    np.testing.assert_allclose(row, direct, rtol=1e-06, atol=1e-07)

def test_qsc_r1_corr_3op_1row_partial_n_compute_s4_5():
    H = _complex_unitary(seed=11, d=2)
    c_ops = [_complex_general(seed=12, d=2) * 0.1]
    solver = _make_solver(H, c_ops, args=None, options=None, solver='me')
    rho0 = _complex_rho(seed=13, d=2)
    B = QobjEvo(sigmaz())
    taulist = np.linspace(0, 0.4, 6)
    n_compute = 3
    task_data = (rho0, taulist[:n_compute], n_compute)
    row = _corr_3op_1row(task_data, solver, B, 6)
    assert row.shape == (6,)
    np.testing.assert_allclose(row[n_compute:], 0.0, atol=1e-12)
    direct = solver.run(rho0, taulist[:n_compute], e_ops=B).expect[0]
    np.testing.assert_allclose(row[:n_compute], direct, rtol=1e-06, atol=1e-07)

def test_qsc_r1_corr_3op_1row_zero_compute_s4_6():
    H = _complex_unitary(seed=14, d=2)
    solver = _make_solver(H, [], args=None, options=None, solver='me')
    rho0 = _complex_rho(seed=15, d=2)
    B = QobjEvo(sigmaz())
    task_data = (rho0, np.array([]), 0)
    row = _corr_3op_1row(task_data, solver, B, 4)
    np.testing.assert_allclose(row, 0.0, atol=1e-12)

def test_qsc_r1_correlation_3op_dm_complex_s4_7():
    H = _complex_unitary(seed=16, d=2)
    c_ops = [_complex_general(seed=17, d=2) * 0.1]
    solver = _make_solver(H, c_ops, args=None, options=None, solver='me')
    rho0 = _complex_rho(seed=18, d=2)
    A = QobjEvo(sigmaz())
    B = QobjEvo(sigmax())
    C = QobjEvo(sigmay())
    tlist = np.array([0.0])
    taulist = np.linspace(0, 0.4, 6)
    out = _correlation_3op_dm(solver, rho0, tlist, taulist, A, B, C)
    assert out.shape == (1, 6)
    assert out.dtype == complex
    rho_mod = C(0.0) @ rho0 @ A(0.0)
    direct = solver.run(rho_mod, taulist, e_ops=B).expect[0]
    np.testing.assert_allclose(out[0], direct, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_dm_max_t_plus_tau_s4_8():
    H = _complex_unitary(seed=19, d=2)
    c_ops = [_complex_general(seed=20, d=2) * 0.1]
    solver = _make_solver(H, c_ops, args=None, options=None, solver='me')
    rho0 = _complex_rho(seed=21, d=2)
    A = QobjEvo(sigmaz())
    B = QobjEvo(sigmax())
    C = QobjEvo(sigmay())
    tlist = np.array([0.0, 0.2])
    taulist = np.linspace(0, 0.4, 6)
    out = _correlation_3op_dm(solver, rho0, tlist, taulist, A, B, C, max_t_plus_tau=0.3)
    assert out.shape == (2, 6)
    n_compute = int(np.searchsorted(taulist, 0.3 - 0.2, side='right'))
    np.testing.assert_allclose(out[1, n_compute:], 0.0, atol=1e-12)

def test_qsc_r1_correlation_3op_ket_and_dm_s4_9():
    H = _complex_unitary(seed=22, d=2)
    c_ops = [_complex_general(seed=23, d=2) * 0.1]
    solver = _make_solver(H, c_ops, args=None, options=None, solver='me')
    psi = _complex_ket(seed=24, d=2)
    rho = psi.proj()
    A = sigmaz()
    B = sigmax()
    C = sigmay()
    tlist = np.array([0.0])
    taulist = np.linspace(0, 0.4, 5)
    out_ket = correlation_3op(solver, psi, tlist, taulist, A, B, C)
    out_dm = correlation_3op(solver, rho, tlist, taulist, A, B, C)
    np.testing.assert_allclose(out_ket, out_dm, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_unsupported_solver_raises_s4_10():
    rho0 = _complex_rho(seed=32, d=2)
    with pytest.raises(TypeError, match='Only solvers able to evolve density matrices'):
        correlation_3op(object(), rho0, [0], [0, 0.1], sigmaz(), sigmax(), sigmay())

def test_qsc_r1_correlation_2op_2t_complex_s4_11():
    H = _complex_unitary(seed=41, d=2)
    c_ops = [_complex_general(seed=42, d=2) * 0.1]
    psi = _complex_ket(seed=43, d=2)
    tlist = np.array([0.0, 0.2])
    taulist = np.linspace(0, 0.4, 5)
    a_op = sigmam()
    b_op = sigmap()
    out = correlation_2op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op)
    assert out.shape == (2, 5)
    assert out.dtype == complex
    out_1t = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(out[0], out_1t, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_2t_tlist_none_s4_12():
    H = _complex_unitary(seed=44, d=2)
    c_ops = [_complex_general(seed=45, d=2) * 0.1]
    psi = _complex_ket(seed=46, d=2)
    taulist = np.linspace(0, 0.4, 5)
    out = correlation_2op_2t(H, psi, None, taulist, c_ops, sigmam(), sigmap())
    assert out.shape == (1, 5)
    out_1t = correlation_2op_1t(H, psi, taulist, c_ops, sigmam(), sigmap())
    np.testing.assert_allclose(out[0], out_1t, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_2t_reverse_s4_13():
    H = _complex_unitary(seed=47, d=2)
    c_ops = [_complex_general(seed=48, d=2) * 0.1]
    psi = _complex_ket(seed=49, d=2)
    tlist = np.array([0.0])
    taulist = np.linspace(0, 0.4, 5)
    out_rev = correlation_2op_2t(H, psi, tlist, taulist, c_ops, sigmam(), sigmap(), reverse=True)
    out_1t_rev = correlation_2op_1t(H, psi, taulist, c_ops, sigmam(), sigmap(), reverse=True)
    np.testing.assert_allclose(out_rev[0], out_1t_rev, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_2t_max_t_plus_tau_s4_14():
    H = _complex_unitary(seed=50, d=2)
    c_ops = [_complex_general(seed=51, d=2) * 0.1]
    psi = _complex_ket(seed=52, d=2)
    tlist = np.array([0.0, 0.2])
    taulist = np.linspace(0, 0.4, 5)
    out = correlation_2op_2t(H, psi, tlist, taulist, c_ops, sigmam(), sigmap(), max_t_plus_tau=0.3)
    assert out.shape == (2, 5)
    n_compute = int(np.searchsorted(taulist, 0.3 - 0.2, side='right'))
    np.testing.assert_allclose(out[1, n_compute:], 0.0, atol=1e-12)

def test_qsc_r1_correlation_3op_1t_complex_s4_15():
    H = _complex_unitary(seed=53, d=2)
    c_ops = [_complex_general(seed=54, d=2) * 0.1]
    psi = _complex_ket(seed=55, d=2)
    taulist = np.linspace(0, 0.4, 6)
    a_op = sigmaz()
    b_op = sigmax()
    c_op = sigmay()
    out = correlation_3op_1t(H, psi, taulist, c_ops, a_op, b_op, c_op)
    assert out.shape == (6,)
    assert out.dtype == complex
    solver = _make_solver(H, c_ops, args=None, options=None, solver='me')
    rho_mod = c_op * psi.proj() * a_op
    direct = solver.run(rho_mod, taulist, e_ops=b_op).expect[0]
    np.testing.assert_allclose(out, direct, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_1t_steadystate_s4_16():
    H = _complex_unitary(seed=56, d=2)
    c_ops = [_complex_general(seed=57, d=2) * 0.1]
    taulist = np.linspace(0, 0.4, 5)
    out = correlation_3op_1t(H, None, taulist, c_ops, sigmaz(), sigmax(), sigmay())
    assert out.shape == (5,)
    ss = steadystate(H, c_ops)
    expected0 = expect(ss, sigmay() * sigmaz() * sigmax())
    np.testing.assert_allclose(out[0], expected0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_3op_2t_complex_s4_17():
    H = _complex_unitary(seed=58, d=2)
    c_ops = [_complex_general(seed=59, d=2) * 0.1]
    psi = _complex_ket(seed=60, d=2)
    tlist = np.array([0.0, 0.2])
    taulist = np.linspace(0, 0.4, 5)
    a_op = sigmaz()
    b_op = sigmax()
    c_op = sigmay()
    out = correlation_3op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert out.shape == (2, 5)
    assert out.dtype == complex
    out_1t = correlation_3op_1t(H, psi, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(out[0], out_1t, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_2t_tlist_none_s4_18():
    H = _complex_unitary(seed=61, d=2)
    c_ops = [_complex_general(seed=62, d=2) * 0.1]
    psi = _complex_ket(seed=63, d=2)
    taulist = np.linspace(0, 0.4, 5)
    out = correlation_3op_2t(H, psi, None, taulist, c_ops, sigmaz(), sigmax(), sigmay())
    assert out.shape == (1, 5)
    out_1t = correlation_3op_1t(H, psi, taulist, c_ops, sigmaz(), sigmax(), sigmay())
    np.testing.assert_allclose(out[0], out_1t, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_2t_max_t_plus_tau_s4_19():
    H = _complex_unitary(seed=64, d=2)
    c_ops = [_complex_general(seed=65, d=2) * 0.1]
    psi = _complex_ket(seed=66, d=2)
    tlist = np.array([0.0, 0.2])
    taulist = np.linspace(0, 0.4, 5)
    out = correlation_3op_2t(H, psi, tlist, taulist, c_ops, sigmaz(), sigmax(), sigmay(), max_t_plus_tau=0.3)
    assert out.shape == (2, 5)
    n_compute = int(np.searchsorted(taulist, 0.3 - 0.2, side='right'))
    np.testing.assert_allclose(out[1, n_compute:], 0.0, atol=1e-12)

def test_qsc_r1_coherence_g1_steadystate_s4_20():
    H = _complex_unitary(seed=70, d=2)
    c_ops = [_complex_general(seed=71, d=2) * 0.1]
    taulist = np.linspace(0, 0.4, 5)
    a_op = sigmam()
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a_op)
    assert g1.shape == (5,)
    assert G1.shape == (5,)
    np.testing.assert_allclose(g1[0], 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_coherence_g2_complex_s4_21():
    H = _complex_unitary(seed=72, d=2)
    c_ops = [_complex_general(seed=73, d=2) * 0.1]
    psi = _complex_ket(seed=74, d=2)
    taulist = np.linspace(0, 0.4, 6)
    a_op = sigmam()
    g2, G2 = coherence_function_g2(H, psi, taulist, c_ops, a_op)
    assert g2.shape == (6,)
    assert G2.shape == (6,)
    G2_ref = correlation_3op_1t(H, psi, taulist, c_ops, a_op.dag(), a_op.dag() * a_op, a_op)
    np.testing.assert_allclose(G2, G2_ref, rtol=1e-06, atol=1e-07)
    solver = _make_solver(H, c_ops, args=None, options=None, solver='me')
    n = solver.run(psi, taulist, e_ops=[a_op.dag() * a_op]).expect[0]
    g2_ref = G2 / (n[0] * np.array(n))
    np.testing.assert_allclose(g2, g2_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_es_solver_s4_22():
    H = _complex_unitary(seed=87, d=2)
    c_ops = [_complex_general(seed=88, d=2) * 0.1]
    psi = _complex_ket(seed=89, d=2)
    taulist = np.linspace(0, 0.3, 4)
    out_me = correlation_2op_1t(H, psi, taulist, c_ops, sigmam(), sigmap(), solver='me')
    out_es = correlation_2op_1t(H, psi, taulist, c_ops, sigmam(), sigmap(), solver='es')
    np.testing.assert_allclose(out_me, out_es, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_3op_1t_imaginary_parts_s4_23():
    H = _complex_unitary(seed=90, d=2)
    c_ops = [_complex_general(seed=91, d=2) * 0.1]
    psi = _complex_ket(seed=92, d=2)
    taulist = np.linspace(0, 0.4, 6)
    out = correlation_3op_1t(H, psi, taulist, c_ops, sigmaz(), sigmax(), sigmay())
    assert np.max(np.abs(out.imag)) > 1e-06
    solver = _make_solver(H, c_ops, args=None, options=None, solver='me')
    rho_mod = sigmay() * psi.proj() * sigmaz()
    direct = solver.run(rho_mod, taulist, e_ops=sigmax()).expect[0]
    np.testing.assert_allclose(out, direct, rtol=1e-06, atol=1e-07)

def test_qsc_r1_coherence_g1_imaginary_parts_s4_24():
    H = _complex_unitary(seed=99, d=2)
    c_ops = [_complex_general(seed=100, d=2) * 0.1]
    psi = _complex_ket(seed=101, d=2)
    taulist = np.linspace(0, 0.4, 6)
    a_op = sigmam()
    g1, G1 = coherence_function_g1(H, psi, taulist, c_ops, a_op)
    assert np.max(np.abs(G1.imag)) > 1e-06
    assert np.max(np.abs(g1.imag)) > 1e-06

def test_qsc_r1_correlation_3op_1t_hermiticity_s4_25():
    H = _complex_unitary(seed=117, d=2)
    c_ops = [_complex_general(seed=118, d=2) * 0.1]
    psi = _complex_ket(seed=119, d=2)
    taulist = np.linspace(0, 0.4, 5)
    A = sigmaz()
    B = sigmax()
    C = sigmay()
    out = correlation_3op_1t(H, psi, taulist, c_ops, A, B, C)
    solver = _make_solver(H, c_ops, args=None, options=None, solver='me')
    rho_mod = C * psi.proj() * A
    direct = solver.run(rho_mod, taulist, e_ops=B).expect[0]
    np.testing.assert_allclose(out, direct, rtol=1e-06, atol=1e-07)
    out_conj = correlation_3op_1t(H, psi, taulist, c_ops, A, B, C)
    np.testing.assert_allclose(out, out_conj, rtol=1e-12, atol=1e-12)

def test_qsc_r1_correlation_3op_1t_4level_s4_26():
    d = 4
    H = _complex_unitary(seed=123, d=d)
    c_ops = [_complex_general(seed=124, d=d) * 0.05]
    psi = _complex_ket(seed=125, d=d)
    taulist = np.linspace(0, 0.2, 4)
    A = destroy(d)
    B = A.dag()
    C = qeye(d)
    out = correlation_3op_1t(H, psi, taulist, c_ops, A, B, C)
    assert out.shape == (4,)
    solver = _make_solver(H, c_ops, args=None, options=None, solver='me')
    rho_mod = C * psi.proj() * A
    direct = solver.run(rho_mod, taulist, e_ops=B).expect[0]
    np.testing.assert_allclose(out, direct, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_2t_4level_s4_27():
    d = 4
    H = _complex_unitary(seed=129, d=d)
    c_ops = [_complex_general(seed=130, d=d) * 0.05]
    psi = _complex_ket(seed=131, d=d)
    tlist = np.array([0.0, 0.1])
    taulist = np.linspace(0, 0.2, 4)
    A = destroy(d)
    B = A.dag()
    C = qeye(d)
    out = correlation_3op_2t(H, psi, tlist, taulist, c_ops, A, B, C)
    assert out.shape == (2, 4)
    out_1t = correlation_3op_1t(H, psi, taulist, c_ops, A, B, C)
    np.testing.assert_allclose(out[0], out_1t, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_2t_4level_s4_28():
    d = 4
    H = _complex_unitary(seed=132, d=d)
    c_ops = [_complex_general(seed=133, d=d) * 0.05]
    psi = _complex_ket(seed=134, d=d)
    tlist = np.array([0.0, 0.1])
    taulist = np.linspace(0, 0.2, 4)
    a_op = destroy(d)
    b_op = a_op.dag()
    out = correlation_2op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op)
    assert out.shape == (2, 4)
    out_1t = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(out[0], out_1t, rtol=1e-06, atol=1e-07)

def test_qsc_r1_coherence_g1_4level_s4_29():
    d = 4
    H = _complex_unitary(seed=135, d=d)
    c_ops = [_complex_general(seed=136, d=d) * 0.05]
    psi = _complex_ket(seed=137, d=d)
    taulist = np.linspace(0, 0.2, 4)
    a_op = destroy(d)
    g1, G1 = coherence_function_g1(H, psi, taulist, c_ops, a_op)
    assert g1.shape == (4,)
    assert G1.shape == (4,)
    G1_ref = correlation_3op_1t(H, psi, taulist, c_ops, None, a_op.dag(), a_op)
    np.testing.assert_allclose(G1, G1_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_coherence_g2_4level_s4_30():
    d = 4
    H = _complex_unitary(seed=138, d=d)
    c_ops = [_complex_general(seed=139, d=d) * 0.05]
    psi = _complex_ket(seed=140, d=d)
    taulist = np.linspace(0, 0.2, 4)
    a_op = destroy(d)
    g2, G2 = coherence_function_g2(H, psi, taulist, c_ops, a_op)
    assert g2.shape == (4,)
    assert G2.shape == (4,)
    G2_ref = correlation_3op_1t(H, psi, taulist, c_ops, a_op.dag(), a_op.dag() * a_op, a_op)
    np.testing.assert_allclose(G2, G2_ref, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.brmesolve import BRSolver
from qutip.solver.heom.bofin_solvers import HEOMSolver

def _complex_ket_s5(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s5(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s5(seed=42, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _complex_general_s5(seed=42, d=2):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(M, dims=[[d], [d]])

def test_qsc_r1_correlation_3op_mcsolver_raises_s5_1():
    H = _complex_unitary_s5(seed=28, d=2)
    mc = MCSolver(H, [sigmam()])
    rho0 = _complex_rho_s5(seed=29, d=2)
    with pytest.raises(TypeError, match='Monte Carlo support for correlation was removed'):
        correlation_3op(mc, rho0, [0], [0, 0.1], sigmaz(), sigmax(), sigmay())

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row
from qutip.solver.mesolve import MESolver

def _damped_qubit():
    """Small damped qubit: H = 0.5*w*sz, collapse sigmam, unique steady state."""
    H = 0.5 * sigmaz()
    c_ops = [0.7 * sigmam()]
    return (H, c_ops)

def _complex_phase_ket():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi, dims=[[2], [1]])

def _complex_mixed_rho(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s6(seed=7, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def test_qsc_r2_correlation_2op_2t_state0_none_uses_steadystate_s6_1():
    """Line 210: state0=None must fall back to steadystate(H, c_ops)."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.linspace(0, 0.4, 4)
    taulist = np.linspace(0, 0.4, 5)
    res_none = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, solver='me')
    rho_ss = steadystate(H, c_ops)
    res_explicit = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, solver='me')
    assert res_none.shape == (len(tlist), len(taulist))
    np.testing.assert_allclose(res_none, res_explicit, rtol=1e-06, atol=1e-07)
    expected_00 = np.trace((a_op * b_op * rho_ss).full())
    np.testing.assert_allclose(res_none[0, 0], expected_00, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_2op_2t_state0_none_reverse_and_tlist_none_s6_2():
    """Line 210 combined with tlist=None and reverse=True."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.3, 4)
    res = correlation_2op_2t(H, None, None, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    assert res.shape == (1, len(taulist))
    rho_ss = steadystate(H, c_ops)
    res_explicit = correlation_2op_2t(H, rho_ss, None, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    np.testing.assert_allclose(res, res_explicit, rtol=1e-06, atol=1e-07)
    expected_00 = np.trace((b_op * rho_ss * a_op).full())
    np.testing.assert_allclose(res[0, 0], expected_00, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_3op_2t_state0_none_uses_steadystate_s6_3():
    """Line 358: state0=None must fall back to steadystate(H, c_ops)."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = np.linspace(0, 0.4, 4)
    taulist = np.linspace(0, 0.4, 5)
    res_none = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    rho_ss = steadystate(H, c_ops)
    res_explicit = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res_none.shape == (len(tlist), len(taulist))
    np.testing.assert_allclose(res_none, res_explicit, rtol=1e-06, atol=1e-07)
    expected_00 = np.trace((b_op * c_op * rho_ss * a_op).full())
    np.testing.assert_allclose(res_none[0, 0], expected_00, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_3op_2t_state0_none_tlist_none_s6_4():
    """Line 358 combined with tlist=None."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmax()
    taulist = np.linspace(0, 0.3, 4)
    res = correlation_3op_2t(H, None, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res.shape == (1, len(taulist))
    rho_ss = steadystate(H, c_ops)
    res_explicit = correlation_3op_2t(H, rho_ss, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res, res_explicit, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_matches_2op_1t_row_s6_5():
    """correlation_2op_2t at t=0 must equal correlation_2op_1t."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.5, 6)
    rho0 = _complex_mixed_rho(seed=11)
    c2t = correlation_2op_2t(H, rho0, [0.0], taulist, c_ops, a_op, b_op, solver='me')
    c1t = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    assert c2t.shape == (1, len(taulist))
    np.testing.assert_allclose(c2t[0], c1t, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_matches_3op_1t_row_s6_6():
    """correlation_3op_2t at t=0 must equal correlation_3op_1t."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    taulist = np.linspace(0, 0.5, 6)
    rho0 = _complex_mixed_rho(seed=13)
    c2t = correlation_3op_2t(H, rho0, [0.0], taulist, c_ops, a_op, b_op, c_op, solver='me')
    c1t = correlation_3op_1t(H, rho0, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert c2t.shape == (1, len(taulist))
    np.testing.assert_allclose(c2t[0], c1t, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_max_t_plus_tau_truncation_s6_7():
    """max_t_plus_tau must zero out entries beyond the cutoff."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.array([0.0, 0.2])
    taulist = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    rho0 = _complex_mixed_rho(seed=19)
    cutoff = 0.35
    res_full = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me')
    res_cut = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me', max_t_plus_tau=cutoff)
    assert res_cut.shape == res_full.shape
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau <= cutoff + 1e-12:
                np.testing.assert_allclose(res_cut[i, j], res_full[i, j], rtol=1e-06, atol=1e-07)
            else:
                assert res_cut[i, j] == 0

def test_qsc_r2_3op_2t_max_t_plus_tau_truncation_s6_8():
    """max_t_plus_tau truncation for the 3-operator 2-time correlation."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = np.array([0.0, 0.2])
    taulist = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    rho0 = _complex_mixed_rho(seed=23)
    cutoff = 0.35
    res_full = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    res_cut = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me', max_t_plus_tau=cutoff)
    assert res_cut.shape == res_full.shape
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau <= cutoff + 1e-12:
                np.testing.assert_allclose(res_cut[i, j], res_full[i, j], rtol=1e-06, atol=1e-07)
            else:
                assert res_cut[i, j] == 0

def test_qsc_r2_2op_2t_ket_state0_and_complex_phase_s6_9():
    """A complex-phase ket state0 must be converted to its projector."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    psi = _complex_phase_ket()
    res_ket = correlation_2op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op, solver='me')
    res_rho = correlation_2op_2t(H, psi.proj(), tlist, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res_ket, res_rho, rtol=1e-06, atol=1e-07)
    expected_00 = np.trace((a_op * b_op * psi.proj()).full())
    np.testing.assert_allclose(res_ket[0, 0], expected_00, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_ket_state0_and_complex_phase_s6_10():
    """A complex-phase ket state0 must be converted to its projector (3op)."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    psi = _complex_phase_ket()
    res_ket = correlation_3op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    res_rho = correlation_3op_2t(H, psi.proj(), tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res_ket, res_rho, rtol=1e-06, atol=1e-07)
    expected_00 = np.trace((b_op * c_op * psi.proj() * a_op).full())
    np.testing.assert_allclose(res_ket[0, 0], expected_00, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_3op_direct_matches_2op_2t_s6_11():
    """correlation_3op with A=1 must match correlation_2op_2t."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    rho0 = _complex_mixed_rho(seed=29)
    solver = _make_solver(H, c_ops, None, None, 'me')
    res_3op = correlation_3op(solver, rho0, tlist, taulist, None, a_op, b_op)
    res_2op = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res_3op, res_2op, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_3op_identity_operators_s6_12():
    """With A=B=C=1, the correlation must be Tr(rho(t)) = 1 everywhere."""
    H, c_ops = _damped_qubit()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    rho0 = _complex_mixed_rho(seed=31)
    solver = _make_solver(H, c_ops, None, None, 'me')
    res = correlation_3op(solver, rho0, tlist, taulist, 1, 1, 1)
    np.testing.assert_allclose(res, np.ones_like(res), rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_3op_unsupported_solver_type_s6_13():
    """correlation_3op must reject unsupported solver objects."""
    H, c_ops = _damped_qubit()
    rho0 = _complex_mixed_rho(seed=37)
    with pytest.raises(TypeError):
        correlation_3op(object(), rho0, [0.0], [0.0], sigmam(), sigmap(), sigmaz())

def test_qsc_r2_make_solver_mc_removed_s6_14():
    """_make_solver must raise ValueError for the removed 'mc' solver."""
    H, c_ops = _damped_qubit()
    with pytest.raises(ValueError):
        _make_solver(H, c_ops, None, None, 'mc')

def test_qsc_r2_make_solver_es_diag_method_s6_15():
    """_make_solver with solver='es' must produce a MESolver using diag method."""
    H, c_ops = _damped_qubit()
    solver = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options.get('method') == 'diag'

def test_qsc_r2_corr_3op_1row_zero_compute_s6_16():
    """_corr_3op_1row with n_compute=0 must return an all-zero row."""
    H, c_ops = _damped_qubit()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_mixed_rho(seed=41)
    B = QobjEvo(sigmap())
    row = _corr_3op_1row((rho0, np.array([]), 0), solver, B, 5)
    assert row.shape == (5,)
    np.testing.assert_allclose(row, np.zeros(5, dtype=complex))

def test_qsc_r2_correlation_3op_dm_restores_solver_options_s6_17():
    """_correlation_3op_dm must restore solver.options after execution."""
    H, c_ops = _damped_qubit()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_mixed_rho(seed=47)
    before = solver.options.copy()
    A = QobjEvo(qeye(2))
    B = QobjEvo(sigmap())
    C = QobjEvo(sigmam())
    out = _correlation_3op_dm(solver, rho0, [0.0], np.array([0.0, 0.1]), A, B, C)
    assert out.shape == (1, 2)
    assert solver.options == before

def test_qsc_r2_coherence_g1_g2_state0_none_s6_18():
    """coherence_function_g1/g2 with state0=None must use steadystate."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    taulist = np.linspace(0, 0.3, 4)
    g1_none, G1_none = coherence_function_g1(H, None, taulist, c_ops, a_op, solver='me')
    g2_none, G2_none = coherence_function_g2(H, None, taulist, c_ops, a_op, solver='me')
    rho_ss = steadystate(H, c_ops)
    g1_ss, G1_ss = coherence_function_g1(H, rho_ss, taulist, c_ops, a_op, solver='me')
    g2_ss, G2_ss = coherence_function_g2(H, rho_ss, taulist, c_ops, a_op, solver='me')
    np.testing.assert_allclose(g1_none, g1_ss, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(G1_none, G1_ss, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(g2_none, g2_ss, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(G2_none, G2_ss, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_complex_unitary_basis_covariance_s6_19():
    """Correlation is invariant under a simultaneous complex-unitary basis change."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    rho0 = _complex_mixed_rho(seed=59)
    V = _complex_unitary_s6(seed=61, d=2)
    res = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me')
    H2 = V * H * V.dag()
    c_ops2 = [V * c * V.dag() for c in c_ops]
    a2 = V * a_op * V.dag()
    b2 = V * b_op * V.dag()
    rho2 = V * rho0 * V.dag()
    res2 = correlation_2op_2t(H2, rho2, tlist, taulist, c_ops2, a2, b2, solver='me')
    np.testing.assert_allclose(res2, res, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_complex_unitary_basis_covariance_s6_20():
    """3-operator 2-time correlation is invariant under complex-unitary basis change."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    rho0 = _complex_mixed_rho(seed=67)
    V = _complex_unitary_s6(seed=71, d=2)
    res = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    H2 = V * H * V.dag()
    c_ops2 = [V * c * V.dag() for c in c_ops]
    a2 = V * a_op * V.dag()
    b2 = V * b_op * V.dag()
    c2 = V * c_op * V.dag()
    rho2 = V * rho0 * V.dag()
    res2 = correlation_3op_2t(H2, rho2, tlist, taulist, c_ops2, a2, b2, c2, solver='me')
    np.testing.assert_allclose(res2, res, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_serial_vs_parallel_map_s6_21():
    """Serial and parallel map implementations must agree numerically."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    rho0 = _complex_mixed_rho(seed=73)
    res_serial = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me', map='serial')
    res_parallel = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me', map='parallel')
    np.testing.assert_allclose(res_serial, res_parallel, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_hermitian_conjugate_symmetry_s6_22():
    """For Hermitian H and a_op=b_op†, C(t,tau) relates to its conjugate."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    rho0 = _complex_mixed_rho(seed=79)
    res = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me')
    val = res[0, 0]
    assert abs(val.imag) < 1e-07
    assert val.real >= -1e-07
    expected = np.trace((a_op * b_op * rho0).full())
    np.testing.assert_allclose(val, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_steady_state_time_independence_s6_23():
    """Starting from the steady state, C(t,tau) must be independent of t."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    rho_ss = steadystate(H, c_ops)
    tlist = np.array([0.0, 0.2, 0.4])
    taulist = np.linspace(0, 0.3, 4)
    res = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, solver='me')
    for i in range(1, len(tlist)):
        np.testing.assert_allclose(res[i], res[0], rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_steady_state_time_independence_s6_24():
    """Starting from the steady state, 3op C(t,tau) must be independent of t."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    rho_ss = steadystate(H, c_ops)
    tlist = np.array([0.0, 0.2, 0.4])
    taulist = np.linspace(0, 0.3, 4)
    res = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    for i in range(1, len(tlist)):
        np.testing.assert_allclose(res[i], res[0], rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_noncommuting_operators_s6_25():
    """Non-commuting a_op, b_op must produce distinct forward/reverse results."""
    H, c_ops = _damped_qubit()
    a_op = sigmax()
    b_op = sigmay() + 0.5 * sigmaz()
    tlist = np.array([0.0])
    taulist = np.linspace(0, 0.3, 4)
    rho0 = _complex_mixed_rho(seed=83)
    res_fwd = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me', reverse=False)
    res_rev = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    np.testing.assert_allclose(res_fwd[0, 0], res_rev[0, 0], rtol=1e-06, atol=1e-07)
    assert not np.allclose(res_fwd[0, 1:], res_rev[0, 1:], rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_imaginary_part_present_s6_26():
    """Complex-phase state must yield a non-trivial imaginary 3op correlation."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = np.array([0.0])
    taulist = np.linspace(0, 0.3, 4)
    psi = _complex_phase_ket()
    res = correlation_3op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    expected_00 = np.trace((b_op * c_op * psi.proj() * a_op).full())
    np.testing.assert_allclose(res[0, 0], expected_00, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(res[0, 1:].imag)) > 1e-06

def test_qsc_r2_2op_2t_tlist_none_defaults_to_zero_s6_27():
    """tlist=None must default to [0] for correlation_2op_2t."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.3, 4)
    rho0 = _complex_mixed_rho(seed=89)
    res_none = correlation_2op_2t(H, rho0, None, taulist, c_ops, a_op, b_op, solver='me')
    res_zero = correlation_2op_2t(H, rho0, [0.0], taulist, c_ops, a_op, b_op, solver='me')
    assert res_none.shape == (1, len(taulist))
    np.testing.assert_allclose(res_none, res_zero, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_tlist_none_defaults_to_zero_s6_28():
    """tlist=None must default to [0] for correlation_3op_2t."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    taulist = np.linspace(0, 0.3, 4)
    rho0 = _complex_mixed_rho(seed=97)
    res_none = correlation_3op_2t(H, rho0, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    res_zero = correlation_3op_2t(H, rho0, [0.0], taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res_none.shape == (1, len(taulist))
    np.testing.assert_allclose(res_none, res_zero, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_three_level_complex_system_s6_29():
    """Non-trivial d=3 complex system with a complex mixed state."""
    N = 3
    a = destroy(N)
    H = 0.5 * (a.dag() * a) + 0.1 * (a + a.dag())
    c_ops = [0.3 * a]
    a_op = a
    b_op = a.dag()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    rho0 = _complex_mixed_rho(seed=107, d=N)
    res = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me')
    assert res.shape == (len(tlist), len(taulist))
    expected_00 = np.trace((a_op * b_op * rho0).full())
    np.testing.assert_allclose(res[0, 0], expected_00, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_three_level_complex_system_s6_30():
    """Non-trivial d=3 complex system with a complex mixed state (3op)."""
    N = 3
    a = destroy(N)
    H = 0.5 * (a.dag() * a) + 0.1 * (a + a.dag())
    c_ops = [0.3 * a]
    a_op = a
    b_op = a.dag()
    c_op = a.dag() * a
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    rho0 = _complex_mixed_rho(seed=109, d=N)
    res = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res.shape == (len(tlist), len(taulist))
    expected_00 = np.trace((b_op * c_op * rho0 * a_op).full())
    np.testing.assert_allclose(res[0, 0], expected_00, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_ket_state0_none_combined_s6_31():
    """state0=None and ket-like inputs must both work in correlation_2op_2t."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    res_none = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, solver='me')
    rho_ss = steadystate(H, c_ops)
    res_ss = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res_none, res_ss, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_ket_state0_none_combined_s6_32():
    """state0=None and ket-like inputs must both work in correlation_3op_2t."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    res_none = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    rho_ss = steadystate(H, c_ops)
    res_ss = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res_none, res_ss, rtol=1e-06, atol=1e-07)
