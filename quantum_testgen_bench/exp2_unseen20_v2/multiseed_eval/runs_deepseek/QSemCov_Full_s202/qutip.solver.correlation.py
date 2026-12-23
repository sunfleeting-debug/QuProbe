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

def _simple_qubit_system():
    """Small damped qubit with complex-phase drive, non-trivial dynamics."""
    H = 0.5 * sigmaz() + 0.37 * sigmax() + 0.73 * sigmay()
    c_ops = [0.1 * sigmam()]
    return (H, c_ops)

def test_qsc_r1_make_solver_me_and_es_s4_1():
    H, c_ops = _simple_qubit_system()
    s_me = _make_solver(H, c_ops, None, None, 'me')
    assert isinstance(s_me, MESolver)
    s_es = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(s_es, MESolver)
    assert s_es.options.get('method', None) == 'diag'

def test_qsc_r1_make_solver_mc_removed_s4_2():
    H, c_ops = _simple_qubit_system()
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, c_ops, None, None, 'mc')

def test_qsc_r1_make_solver_args_forwarded_s4_3():
    H = QobjEvo([sigmaz(), [sigmax(), lambda t, args: args['w'] * np.cos(t)]], args={'w': 0.5})
    c_ops = [0.1 * sigmam()]
    s = _make_solver(H, c_ops, {'w': 0.5}, None, 'me')
    assert isinstance(s, MESolver)

def test_qsc_r1_corr_3op_1row_exact_values_s4_4():
    H, c_ops = _simple_qubit_system()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=7, d=2)
    taulist = np.linspace(0, 1.0, 6)
    B = QobjEvo(sigmaz())
    n_tau = len(taulist)
    task = (rho0, taulist, n_tau)
    row = _corr_3op_1row(task, solver, B, n_tau)
    assert row.shape == (n_tau,)
    ref = solver.run(rho0, taulist, e_ops=[sigmaz()]).expect[0]
    np.testing.assert_allclose(row, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_corr_3op_1row_partial_n_compute_s4_5():
    H, c_ops = _simple_qubit_system()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=11, d=2)
    taulist = np.linspace(0, 1.0, 6)
    B = QobjEvo(sigmaz())
    n_tau = len(taulist)
    n_compute = 3
    task = (rho0, taulist[:n_compute], n_compute)
    row = _corr_3op_1row(task, solver, B, n_tau)
    assert row.shape == (n_tau,)
    ref = solver.run(rho0, taulist[:n_compute], e_ops=[sigmaz()]).expect[0]
    np.testing.assert_allclose(row[:n_compute], ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(row[n_compute:], 0.0, atol=1e-12)

def test_qsc_r1_corr_3op_1row_zero_compute_s4_6():
    H, c_ops = _simple_qubit_system()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=13, d=2)
    taulist = np.linspace(0, 1.0, 5)
    B = QobjEvo(sigmaz())
    n_tau = len(taulist)
    task = (rho0, taulist[:0], 0)
    row = _corr_3op_1row(task, solver, B, n_tau)
    assert row.shape == (n_tau,)
    np.testing.assert_allclose(row, 0.0, atol=1e-12)

def test_qsc_r1_correlation_3op_dm_matches_manual_s4_7():
    H, c_ops = _simple_qubit_system()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=17, d=2)
    tlist = np.array([0.0, 0.5])
    taulist = np.linspace(0, 1.0, 5)
    A = QobjEvo(sigmap())
    B = QobjEvo(sigmaz())
    C = QobjEvo(sigmam())
    out = _correlation_3op_dm(solver, rho0, tlist, taulist, A, B, C)
    assert out.shape == (len(tlist), len(taulist))
    rho_t = solver.run(rho0, tlist).states
    for i, t in enumerate(tlist):
        rho_mod = C(t) @ rho_t[i] @ A(t)
        ref = solver.run(rho_mod, taulist + t, e_ops=[B]).expect[0]
        np.testing.assert_allclose(out[i], ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_dm_max_t_plus_tau_s4_8():
    H, c_ops = _simple_qubit_system()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=19, d=2)
    tlist = np.array([0.0, 0.5])
    taulist = np.linspace(0, 1.0, 5)
    A = QobjEvo(sigmap())
    B = QobjEvo(sigmaz())
    C = QobjEvo(sigmam())
    out = _correlation_3op_dm(solver, rho0, tlist, taulist, A, B, C, max_t_plus_tau=0.75)
    assert out.shape == (len(tlist), len(taulist))
    np.testing.assert_allclose(out[1, 2:], 0.0, atol=1e-12)
    np.testing.assert_allclose(out[0, 4:], 0.0, atol=1e-12)

def test_qsc_r1_correlation_3op_dm_restores_options_s4_9():
    H, c_ops = _simple_qubit_system()
    solver = _make_solver(H, c_ops, None, None, 'me')
    solver.options['normalize_output'] = True
    solver.options['progress_bar'] = True
    old = solver.options.copy()
    rho0 = _complex_rho(seed=23, d=2)
    tlist = np.array([0.0])
    taulist = np.linspace(0, 0.5, 3)
    A = QobjEvo(sigmap())
    B = QobjEvo(sigmaz())
    C = QobjEvo(sigmam())
    _correlation_3op_dm(solver, rho0, tlist, taulist, A, B, C)
    assert solver.options['normalize_output'] == old['normalize_output']
    assert solver.options['progress_bar'] == old['progress_bar']

def test_qsc_r1_correlation_3op_ket_state0_s4_10():
    H, c_ops = _simple_qubit_system()
    solver = _make_solver(H, c_ops, None, None, 'me')
    psi = _complex_ket(seed=29, d=2)
    tlist = np.array([0.0, 0.5])
    taulist = np.linspace(0, 1.0, 4)
    A = sigmap()
    B = sigmaz()
    C = sigmam()
    out = correlation_3op(solver, psi, tlist, taulist, A, B, C)
    assert out.shape == (len(tlist), len(taulist))
    out_dm = correlation_3op(solver, psi.proj(), tlist, taulist, A, B, C)
    np.testing.assert_allclose(out, out_dm, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_none_operators_identity_s4_11():
    H, c_ops = _simple_qubit_system()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=31, d=2)
    tlist = np.array([0.0])
    taulist = np.linspace(0, 0.5, 3)
    out = correlation_3op(solver, rho0, tlist, taulist, None, None, None)
    np.testing.assert_allclose(out, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_integer_one_operators_s4_12():
    H, c_ops = _simple_qubit_system()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=37, d=2)
    tlist = np.array([0.0])
    taulist = np.linspace(0, 0.5, 3)
    out = correlation_3op(solver, rho0, tlist, taulist, 1, 1, 1)
    np.testing.assert_allclose(out, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_mc_solver_raises_s4_13():
    H, c_ops = _simple_qubit_system()
    mc = MCSolver(H, c_ops)
    rho0 = _complex_rho(seed=41, d=2)
    with pytest.raises(TypeError, match='Monte Carlo'):
        correlation_3op(mc, rho0, [0], [0, 0.1], sigmap(), sigmaz(), sigmam())

def test_qsc_r1_correlation_3op_unsupported_solver_raises_s4_14():
    rho0 = _complex_rho(seed=47, d=2)
    with pytest.raises(TypeError, match='Only solvers'):
        correlation_3op(object(), rho0, [0], [0, 0.1], sigmap(), sigmaz(), sigmam())

def test_qsc_r1_correlation_2op_1t_forward_s4_15():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=59, d=2)
    taulist = np.linspace(0, 1.0, 5)
    a_op = sigmap()
    b_op = sigmaz()
    out = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    assert out.shape == (len(taulist),)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, [0], taulist, 1, a_op, b_op)[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_reverse_s4_16():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=61, d=2)
    taulist = np.linspace(0, 1.0, 5)
    a_op = sigmap()
    b_op = sigmaz()
    out = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, reverse=True)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, [0], taulist, a_op, b_op, 1)[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_steadystate_default_s4_17():
    H, c_ops = _simple_qubit_system()
    taulist = np.linspace(0, 1.0, 4)
    a_op = sigmap()
    b_op = sigmam()
    out = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op)
    assert out.shape == (len(taulist),)
    ss = steadystate(H, c_ops)
    expected0 = expect(ss, a_op * b_op)
    np.testing.assert_allclose(out[0], expected0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_2op_1t_complex_phase_s4_18():
    H = 0.5 * sigmaz() + 0.37 * sigmax() + 0.73 * sigmay()
    c_ops = [0.1 * sigmam()]
    psi = _complex_ket(seed=67, d=2)
    taulist = np.linspace(0, 1.0, 5)
    out = correlation_2op_1t(H, psi, taulist, c_ops, sigmap(), sigmam())
    assert out.shape == (len(taulist),)
    assert np.max(np.abs(out.imag)) > 1e-06

def test_qsc_r1_correlation_2op_2t_forward_s4_19():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=71, d=2)
    tlist = np.array([0.0, 0.5])
    taulist = np.linspace(0, 1.0, 4)
    a_op = sigmap()
    b_op = sigmaz()
    out = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op)
    assert out.shape == (len(tlist), len(taulist))
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, tlist, taulist, 1, a_op, b_op)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_2t_reverse_s4_20():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=73, d=2)
    tlist = np.array([0.0, 0.5])
    taulist = np.linspace(0, 1.0, 4)
    a_op = sigmap()
    b_op = sigmaz()
    out = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, reverse=True)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, tlist, taulist, a_op, b_op, 1)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_2t_tlist_none_s4_21():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=79, d=2)
    taulist = np.linspace(0, 1.0, 4)
    out = correlation_2op_2t(H, rho0, None, taulist, c_ops, sigmap(), sigmaz())
    assert out.shape == (1, len(taulist))

def test_qsc_r1_correlation_2op_2t_max_t_plus_tau_s4_22():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=83, d=2)
    tlist = np.array([0.0, 0.5])
    taulist = np.linspace(0, 1.0, 5)
    out = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, sigmap(), sigmaz(), max_t_plus_tau=0.75)
    assert out.shape == (len(tlist), len(taulist))
    np.testing.assert_allclose(out[1, 2:], 0.0, atol=1e-12)

def test_qsc_r1_correlation_3op_1t_exact_s4_23():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=89, d=2)
    taulist = np.linspace(0, 1.0, 5)
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    out = correlation_3op_1t(H, rho0, taulist, c_ops, a_op, b_op, c_op)
    assert out.shape == (len(taulist),)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, [0], taulist, a_op, b_op, c_op)[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_2t_exact_s4_24():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=97, d=2)
    tlist = np.array([0.0, 0.5])
    taulist = np.linspace(0, 1.0, 4)
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    out = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert out.shape == (len(tlist), len(taulist))
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, tlist, taulist, a_op, b_op, c_op)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_2t_tlist_none_s4_25():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=101, d=2)
    taulist = np.linspace(0, 1.0, 4)
    out = correlation_3op_2t(H, rho0, None, taulist, c_ops, sigmap(), sigmaz(), sigmam())
    assert out.shape == (1, len(taulist))

def test_qsc_r1_correlation_3op_2t_max_t_plus_tau_s4_26():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=103, d=2)
    tlist = np.array([0.0, 0.5])
    taulist = np.linspace(0, 1.0, 5)
    out = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, sigmap(), sigmaz(), sigmam(), max_t_plus_tau=0.75)
    assert out.shape == (len(tlist), len(taulist))
    np.testing.assert_allclose(out[1, 2:], 0.0, atol=1e-12)

def test_qsc_r1_coherence_g1_exact_s4_27():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=107, d=2)
    taulist = np.linspace(0, 1.0, 5)
    a_op = sigmam()
    g1, G1 = coherence_function_g1(H, rho0, taulist, c_ops, a_op)
    assert g1.shape == (len(taulist),)
    assert G1.shape == (len(taulist),)
    solver = _make_solver(H, c_ops, None, None, 'me')
    n = solver.run(rho0, taulist, e_ops=[a_op.dag() * a_op]).expect[0]
    G1_ref = correlation_3op(solver, rho0, [0], taulist, None, a_op.dag(), a_op)[0]
    np.testing.assert_allclose(G1, G1_ref, rtol=1e-06, atol=1e-07)
    g1_ref = G1_ref / np.sqrt(n[0] * np.array(n))[0]
    np.testing.assert_allclose(g1, g1_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_coherence_g1_steadystate_default_s4_28():
    H, c_ops = _simple_qubit_system()
    taulist = np.linspace(0, 1.0, 4)
    a_op = sigmam()
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a_op)
    assert g1.shape == (len(taulist),)
    assert G1.shape == (len(taulist),)
    np.testing.assert_allclose(g1[0], 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_coherence_g1_complex_phase_s4_29():
    H = 0.5 * sigmaz() + 0.37 * sigmax() + 0.73 * sigmay()
    c_ops = [0.1 * sigmam()]
    psi = _complex_ket(seed=109, d=2)
    taulist = np.linspace(0, 1.0, 5)
    g1, G1 = coherence_function_g1(H, psi, taulist, c_ops, sigmam())
    assert np.max(np.abs(G1.imag)) > 1e-06

def test_qsc_r1_coherence_g2_exact_s4_30():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=113, d=2)
    taulist = np.linspace(0, 1.0, 5)
    a_op = sigmam()
    g2, G2 = coherence_function_g2(H, rho0, taulist, c_ops, a_op)
    assert g2.shape == (len(taulist),)
    assert G2.shape == (len(taulist),)
    solver = _make_solver(H, c_ops, None, None, 'me')
    n = solver.run(rho0, taulist, e_ops=[a_op.dag() * a_op]).expect[0]
    G2_ref = correlation_3op(solver, rho0, [0], taulist, a_op.dag(), a_op.dag() * a_op, a_op)[0]
    np.testing.assert_allclose(G2, G2_ref, rtol=1e-06, atol=1e-07)
    g2_ref = G2_ref / (n[0] * np.array(n))
    np.testing.assert_allclose(g2, g2_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_qutrit_s4_31():
    d = 3
    a = destroy(d)
    H = 0.5 * a.dag() * a + 0.37 * (a + a.dag()) + 0.73j * (a - a.dag())
    c_ops = [0.1 * a]
    rho0 = _complex_rho(seed=131, d=d)
    taulist = np.linspace(0, 1.0, 4)
    out = correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), a)
    assert out.shape == (len(taulist),)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, [0], taulist, 1, a.dag(), a)[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_adjoint_identity_s4_32():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=149, d=2)
    taulist = np.linspace(0, 1.0, 4)
    a_op = sigmax()
    b_op = sigmay()
    fwd = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, reverse=False)
    rev = correlation_2op_1t(H, rho0, taulist, c_ops, b_op, a_op, reverse=True)
    np.testing.assert_allclose(fwd, np.conj(rev), rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_2op_1t_tau_zero_s4_33():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=151, d=2)
    a_op = sigmap()
    b_op = sigmaz()
    out = correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op)
    expected = expect(rho0, a_op * b_op)
    np.testing.assert_allclose(out[0], expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_2t_tlist_zero_matches_1t_s4_34():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=163, d=2)
    taulist = np.linspace(0, 1.0, 4)
    a_op = sigmap()
    b_op = sigmaz()
    out_2t = correlation_2op_2t(H, rho0, [0.0], taulist, c_ops, a_op, b_op)
    out_1t = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(out_2t[0], out_1t, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_2t_tlist_zero_matches_1t_s4_35():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=167, d=2)
    taulist = np.linspace(0, 1.0, 4)
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    out_2t = correlation_3op_2t(H, rho0, [0.0], taulist, c_ops, a_op, b_op, c_op)
    out_1t = correlation_3op_1t(H, rho0, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(out_2t[0], out_1t, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_es_solver_s4_36():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=173, d=2)
    taulist = np.linspace(0, 1.0, 4)
    out_me = correlation_2op_1t(H, rho0, taulist, c_ops, sigmap(), sigmaz(), solver='me')
    out_es = correlation_2op_1t(H, rho0, taulist, c_ops, sigmap(), sigmaz(), solver='es')
    np.testing.assert_allclose(out_me, out_es, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_2op_1t_args_forwarded_s4_37():
    H = QobjEvo([sigmaz(), [sigmax(), lambda t, args: args['w'] * np.cos(t)]], args={'w': 0.5})
    c_ops = [0.1 * sigmam()]
    rho0 = _complex_rho(seed=179, d=2)
    taulist = np.linspace(0, 1.0, 4)
    out = correlation_2op_1t(H, rho0, taulist, c_ops, sigmap(), sigmaz(), args={'w': 0.5})
    assert out.shape == (len(taulist),)
    H2 = QobjEvo([sigmaz(), [sigmax(), lambda t: 0.5 * np.cos(t)]])
    out2 = correlation_2op_1t(H2, rho0, taulist, c_ops, sigmap(), sigmaz())
    np.testing.assert_allclose(out, out2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_options_forwarded_s4_38():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=181, d=2)
    taulist = np.linspace(0, 1.0, 4)
    out = correlation_2op_1t(H, rho0, taulist, c_ops, sigmap(), sigmaz(), options={'atol': 1e-10, 'rtol': 1e-08})
    assert out.shape == (len(taulist),)

def test_qsc_r1_correlation_3op_2t_map_serial_s4_39():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=191, d=2)
    tlist = np.array([0.0, 0.5])
    taulist = np.linspace(0, 1.0, 4)
    out = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, sigmap(), sigmaz(), sigmam(), map='serial')
    assert out.shape == (len(tlist), len(taulist))

def test_qsc_r1_correlation_2op_2t_map_serial_s4_40():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=193, d=2)
    tlist = np.array([0.0, 0.5])
    taulist = np.linspace(0, 1.0, 4)
    out = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, sigmap(), sigmaz(), map='serial')
    assert out.shape == (len(tlist), len(taulist))

def test_qsc_r1_correlation_2op_1t_non_hermitian_ops_s4_41():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=197, d=2)
    taulist = np.linspace(0, 1.0, 4)
    a_op = _complex_general(seed=199, d=2)
    b_op = _complex_general(seed=211, d=2)
    out = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    assert out.shape == (len(taulist),)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, [0], taulist, 1, a_op, b_op)[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(out.imag)) > 1e-06

def test_qsc_r1_correlation_3op_1t_non_hermitian_ops_s4_42():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=223, d=2)
    taulist = np.linspace(0, 1.0, 4)
    a_op = _complex_general(seed=227, d=2)
    b_op = _complex_general(seed=229, d=2)
    c_op = _complex_general(seed=233, d=2)
    out = correlation_3op_1t(H, rho0, taulist, c_ops, a_op, b_op, c_op)
    assert out.shape == (len(taulist),)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, [0], taulist, a_op, b_op, c_op)[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_complex_ket_state0_s4_43():
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    H, c_ops = _simple_qubit_system()
    taulist = np.linspace(0, 1.0, 4)
    out = correlation_2op_1t(H, psi, taulist, c_ops, sigmap(), sigmam())
    assert out.shape == (len(taulist),)
    out_dm = correlation_2op_1t(H, psi.proj(), taulist, c_ops, sigmap(), sigmam())
    np.testing.assert_allclose(out, out_dm, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_entangled_state_s4_44():
    psi = Qobj(np.array([1, 0, 0, np.exp(1j * np.pi / 3)]).reshape(4, 1) / np.sqrt(2), dims=[[2, 2], [1, 1]])
    H = tensor(sigmaz(), qeye(2)) + 0.37 * tensor(sigmax(), sigmay())
    c_ops = [0.1 * tensor(sigmam(), qeye(2))]
    taulist = np.linspace(0, 1.0, 4)
    out = correlation_2op_1t(H, psi, taulist, c_ops, tensor(sigmap(), qeye(2)), tensor(qeye(2), sigmaz()))
    assert out.shape == (len(taulist),)
    out_dm = correlation_2op_1t(H, psi.proj(), taulist, c_ops, tensor(sigmap(), qeye(2)), tensor(qeye(2), sigmaz()))
    np.testing.assert_allclose(out, out_dm, rtol=1e-06, atol=1e-07)

def test_qsc_r1_coherence_g1_tau_zero_is_one_s4_45():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=239, d=2)
    a_op = sigmam()
    g1, G1 = coherence_function_g1(H, rho0, [0.0], c_ops, a_op)
    np.testing.assert_allclose(g1[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_coherence_g1_es_solver_s4_46():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=251, d=2)
    taulist = np.linspace(0, 1.0, 4)
    g1_me, G1_me = coherence_function_g1(H, rho0, taulist, c_ops, sigmam(), solver='me')
    g1_es, G1_es = coherence_function_g1(H, rho0, taulist, c_ops, sigmam(), solver='es')
    np.testing.assert_allclose(G1_me, G1_es, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(g1_me, g1_es, rtol=1e-05, atol=1e-06)

def test_qsc_r1_coherence_g2_es_solver_s4_47():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=257, d=2)
    taulist = np.linspace(0, 1.0, 4)
    g2_me, G2_me = coherence_function_g2(H, rho0, taulist, c_ops, sigmam(), solver='me')
    g2_es, G2_es = coherence_function_g2(H, rho0, taulist, c_ops, sigmam(), solver='es')
    np.testing.assert_allclose(G2_me, G2_es, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(g2_me, g2_es, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_3op_dm_dtype_complex_s4_48():
    H, c_ops = _simple_qubit_system()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=263, d=2)
    tlist = np.array([0.0, 0.5])
    taulist = np.linspace(0, 1.0, 4)
    out = _correlation_3op_dm(solver, rho0, tlist, taulist, QobjEvo(sigmap()), QobjEvo(sigmaz()), QobjEvo(sigmam()))
    assert out.dtype == complex
    assert out.shape == (2, 4)

def test_qsc_r1_correlation_3op_dm_single_tau_s4_49():
    H, c_ops = _simple_qubit_system()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=269, d=2)
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0])
    out = _correlation_3op_dm(solver, rho0, tlist, taulist, QobjEvo(sigmap()), QobjEvo(sigmaz()), QobjEvo(sigmam()))
    assert out.shape == (2, 1)

def test_qsc_r1_correlation_3op_dm_single_t_s4_50():
    H, c_ops = _simple_qubit_system()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=271, d=2)
    tlist = np.array([0.0])
    taulist = np.linspace(0, 1.0, 4)
    out = _correlation_3op_dm(solver, rho0, tlist, taulist, QobjEvo(sigmap()), QobjEvo(sigmaz()), QobjEvo(sigmam()))
    assert out.shape == (1, 4)

def test_qsc_r1_correlation_3op_dm_time_dependent_ops_s4_51():
    H, c_ops = _simple_qubit_system()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=277, d=2)
    tlist = np.array([0.0, 0.5])
    taulist = np.linspace(0, 1.0, 4)
    A = QobjEvo([sigmap(), [sigmax(), lambda t: 0.1 * np.cos(t)]])
    B = QobjEvo(sigmaz())
    C = QobjEvo(sigmam())
    out = _correlation_3op_dm(solver, rho0, tlist, taulist, A, B, C)
    assert out.shape == (2, 4)
    rho_t = solver.run(rho0, tlist).states
    for i, t in enumerate(tlist):
        rho_mod = C(t) @ rho_t[i] @ A(t)
        ref = solver.run(rho_mod, taulist + t, e_ops=[B]).expect[0]
        np.testing.assert_allclose(out[i], ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_non_commuting_s4_52():
    H, c_ops = _simple_qubit_system()
    rho0 = _complex_rho(seed=281, d=2)
    taulist = np.linspace(0, 1.0, 4)
    a_op = sigmax()
    b_op = sigmay() + 0.5 * sigmaz()
    comm = a_op * b_op - b_op * a_op
    assert comm.norm() > 1e-06
    out = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    assert out.shape == (len(taulist),)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, [0], taulist, 1, a_op, b_op)[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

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

def _simple_qubit_system_s5():
    """Small damped qubit with complex-phase drive, non-trivial dynamics."""
    H = 0.5 * sigmaz() + 0.37 * sigmax() + 0.73 * sigmay()
    c_ops = [0.1 * sigmam()]
    return (H, c_ops)

def test_qsc_r1_correlation_3op_1t_steadystate_default_s5_1():
    H, c_ops = _simple_qubit_system_s5()
    taulist = np.linspace(0, 1.0, 4)
    out = correlation_3op_1t(H, None, taulist, c_ops, sigmap(), sigmaz(), sigmam())
    assert out.shape == (len(taulist),)
    ss = steadystate(H, c_ops)
    expected0 = expect(ss, sigmap() * sigmaz() * sigmam())
    np.testing.assert_allclose(out[0], expected0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_coherence_g2_steadystate_default_s5_2():
    H, c_ops = _simple_qubit_system_s5()
    taulist = np.linspace(0, 1.0, 4)
    a_op = sigmam()
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a_op)
    assert g2.shape == (len(taulist),)
    assert G2.shape == (len(taulist),)
    ss = steadystate(H, c_ops)
    n_ss = expect(ss, a_op.dag() * a_op)
    expected_g2_0 = expect(ss, a_op.dag() * a_op.dag() * a_op * a_op) / n_ss ** 2
    np.testing.assert_allclose(g2[0], expected_g2_0, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_2op_2t_two_qubit_s5_3():
    H = tensor(sigmaz(), qeye(2)) + 0.37 * tensor(sigmax(), sigmay()) + 0.73 * tensor(sigmay(), sigmax())
    c_ops = [0.1 * tensor(sigmam(), qeye(2))]
    rng = np.random.default_rng(137)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho0 = Qobj(rho, dims=[[2, 2], [2, 2]])
    tlist = np.array([0.0, 0.5])
    taulist = np.linspace(0, 1.0, 4)
    a_op = tensor(sigmap(), qeye(2))
    b_op = tensor(qeye(2), sigmaz())
    out = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op)
    assert out.shape == (len(tlist), len(taulist))
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, tlist, taulist, 1, a_op, b_op)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row
from qutip.solver.mesolve import MESolver

def _damped_qubit():
    """Small damped qubit: H = 0.5*w*sz, collapse sigmam, gamma=0.3."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.3) * sigmam()]
    return (H, c_ops)

def _complex_rho_s6(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_qsc_r2_correlation_2op_2t_state0_none_uses_steadystate_s6_1():
    """Line 210: state0=None must fall back to steadystate(H, c_ops)."""
    H, c_ops = _damped_qubit()
    tlist = np.linspace(0, 0.4, 4)
    taulist = np.linspace(0, 0.4, 5)
    res_none = correlation_2op_2t(H, None, tlist, taulist, c_ops, sigmap(), sigmam())
    rho_ss = steadystate(H, c_ops)
    res_explicit = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, sigmap(), sigmam())
    assert res_none.shape == (len(tlist), len(taulist))
    np.testing.assert_allclose(res_none, res_explicit, rtol=1e-06, atol=1e-07)
    res_1t = correlation_2op_1t(H, rho_ss, taulist, c_ops, sigmap(), sigmam())
    np.testing.assert_allclose(res_none[0], res_1t, rtol=1e-06, atol=1e-07)
    n_ss = expect(rho_ss, sigmap() * sigmam())
    np.testing.assert_allclose(res_none[0, 0], n_ss, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_3op_2t_state0_none_uses_steadystate_s6_2():
    """Line 358: state0=None must fall back to steadystate(H, c_ops)."""
    H, c_ops = _damped_qubit()
    tlist = np.linspace(0, 0.4, 4)
    taulist = np.linspace(0, 0.4, 5)
    res_none = correlation_3op_2t(H, None, tlist, taulist, c_ops, sigmap(), sigmam(), sigmap())
    rho_ss = steadystate(H, c_ops)
    res_explicit = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, sigmap(), sigmam(), sigmap())
    assert res_none.shape == (len(tlist), len(taulist))
    np.testing.assert_allclose(res_none, res_explicit, rtol=1e-06, atol=1e-07)
    res_1t = correlation_3op_1t(H, rho_ss, taulist, c_ops, sigmap(), sigmam(), sigmap())
    np.testing.assert_allclose(res_none[0], res_1t, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_max_t_plus_tau_truncation_s6_3():
    """max_t_plus_tau zeroes out entries beyond the cutoff."""
    H, c_ops = _damped_qubit()
    tlist = np.array([0.0, 0.2])
    taulist = np.linspace(0, 0.6, 7)
    rho0 = _complex_rho_s6(seed=11)
    full = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, sigmap(), sigmam())
    cutoff = 0.4
    trunc = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, sigmap(), sigmam(), max_t_plus_tau=cutoff)
    assert trunc.shape == full.shape
    for i, t in enumerate(tlist):
        mask = taulist + t <= cutoff + 1e-12
        np.testing.assert_allclose(trunc[i, mask], full[i, mask], rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(trunc[i, ~mask], 0.0, atol=1e-12)

def test_qsc_r2_3op_2t_tlist_none_and_ket_state0_s6_4():
    """tlist=None -> [0]; ket state0 is converted via proj()."""
    H, c_ops = _damped_qubit()
    taulist = np.linspace(0, 0.4, 5)
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    res_ket = correlation_3op_2t(H, psi, None, taulist, c_ops, sigmap(), sigmam(), sigmap())
    res_dm = correlation_3op_2t(H, psi.proj(), [0], taulist, c_ops, sigmap(), sigmam(), sigmap())
    assert res_ket.shape == (1, len(taulist))
    np.testing.assert_allclose(res_ket, res_dm, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_1t_matches_2op_2t_first_row_s6_5():
    """correlation_2op_1t equals row 0 of correlation_2op_2t."""
    H, c_ops = _damped_qubit()
    taulist = np.linspace(0, 0.5, 6)
    rho0 = _complex_rho_s6(seed=19)
    res_1t = correlation_2op_1t(H, rho0, taulist, c_ops, sigmap(), sigmam())
    res_2t = correlation_2op_2t(H, rho0, [0], taulist, c_ops, sigmap(), sigmam())
    np.testing.assert_allclose(res_1t, res_2t[0], rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_1t_matches_3op_2t_first_row_s6_6():
    """correlation_3op_1t equals row 0 of correlation_3op_2t."""
    H, c_ops = _damped_qubit()
    taulist = np.linspace(0, 0.5, 6)
    rho0 = _complex_rho_s6(seed=23)
    res_1t = correlation_3op_1t(H, rho0, taulist, c_ops, sigmap(), sigmam(), sigmap())
    res_2t = correlation_3op_2t(H, rho0, [0], taulist, c_ops, sigmap(), sigmam(), sigmap())
    np.testing.assert_allclose(res_1t, res_2t[0], rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_1t_state0_none_uses_steadystate_s6_7():
    """correlation_2op_1t with state0=None matches explicit steadystate."""
    H, c_ops = _damped_qubit()
    taulist = np.linspace(0, 0.4, 5)
    res_none = correlation_2op_1t(H, None, taulist, c_ops, sigmap(), sigmam())
    rho_ss = steadystate(H, c_ops)
    res_explicit = correlation_2op_1t(H, rho_ss, taulist, c_ops, sigmap(), sigmam())
    np.testing.assert_allclose(res_none, res_explicit, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_1t_state0_none_uses_steadystate_s6_8():
    """correlation_3op_1t with state0=None matches explicit steadystate."""
    H, c_ops = _damped_qubit()
    taulist = np.linspace(0, 0.4, 5)
    res_none = correlation_3op_1t(H, None, taulist, c_ops, sigmap(), sigmam(), sigmap())
    rho_ss = steadystate(H, c_ops)
    res_explicit = correlation_3op_1t(H, rho_ss, taulist, c_ops, sigmap(), sigmam(), sigmap())
    np.testing.assert_allclose(res_none, res_explicit, rtol=1e-06, atol=1e-07)

def test_qsc_r2_coherence_g1_g2_state0_none_s6_9():
    """g1/g2 with state0=None use steadystate and its number expectation."""
    H, c_ops = _damped_qubit()
    taulist = np.linspace(0, 0.3, 4)
    g1_none, G1_none = coherence_function_g1(H, None, taulist, c_ops, sigmam())
    g2_none, G2_none = coherence_function_g2(H, None, taulist, c_ops, sigmam())
    rho_ss = steadystate(H, c_ops)
    g1_exp, G1_exp = coherence_function_g1(H, rho_ss, taulist, c_ops, sigmam())
    g2_exp, G2_exp = coherence_function_g2(H, rho_ss, taulist, c_ops, sigmam())
    np.testing.assert_allclose(G1_none, G1_exp, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(G2_none, G2_exp, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(g1_none, g1_exp, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(g2_none, g2_exp, rtol=1e-06, atol=1e-07)

def test_qsc_r2_make_solver_es_and_mc_contract_s6_10():
    """_make_solver: 'es' uses diag method; 'mc' raises ValueError."""
    H, c_ops = _damped_qubit()
    solver = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, c_ops, None, None, 'mc')

def test_qsc_r2_correlation_3op_solver_type_contracts_s6_11():
    """correlation_3op rejects unsupported solver types with TypeError."""
    H, c_ops = _damped_qubit()
    rho0 = _complex_rho_s6(seed=31)
    taulist = np.linspace(0, 0.2, 3)
    with pytest.raises(TypeError, match='Only solvers able to evolve'):
        correlation_3op(object(), rho0, [0], taulist, sigmap(), sigmam(), qeye(2))

def test_qsc_r2_correlation_3op_map_parallel_matches_serial_s6_12():
    """Differential: 'serial' vs 'parallel' map must agree numerically."""
    H, c_ops = _damped_qubit()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    rho0 = _complex_rho_s6(seed=37)
    res_serial = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, sigmap(), sigmam(), map='serial')
    res_parallel = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, sigmap(), sigmam(), map='parallel')
    np.testing.assert_allclose(res_serial, res_parallel, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row
from qutip.solver.mesolve import MESolver

def _damped_qubit_s7():
    """Small damped qubit: H = 0.5*w*sz, collapse sigmam, gamma=0.3."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.3) * sigmam()]
    return (H, c_ops)

def _complex_rho_s7(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_qsc_r2_2op_2t_tlist_none_and_reverse_identity_s7_1():
    """tlist=None -> [0]; reverse=True swaps a_op/b_op roles."""
    H, c_ops = _damped_qubit_s7()
    taulist = np.linspace(0, 0.5, 6)
    rho0 = _complex_rho_s7(seed=7)
    res_none_t = correlation_2op_2t(H, rho0, None, taulist, c_ops, sigmap(), sigmam())
    res_t0 = correlation_2op_2t(H, rho0, [0], taulist, c_ops, sigmap(), sigmam())
    assert res_none_t.shape == (1, len(taulist))
    np.testing.assert_allclose(res_none_t, res_t0, rtol=1e-06, atol=1e-07)
    res_fwd = correlation_2op_2t(H, rho0, [0], taulist, c_ops, sigmap(), sigmam(), reverse=False)
    res_rev = correlation_2op_2t(H, rho0, [0], taulist, c_ops, sigmap(), sigmam(), reverse=True)
    np.testing.assert_allclose(res_fwd[0, 0], res_rev[0, 0], rtol=1e-06, atol=1e-07)
    expected = expect(rho0, sigmap() * sigmam())
    np.testing.assert_allclose(res_fwd[0, 0], expected, rtol=1e-06, atol=1e-07)
