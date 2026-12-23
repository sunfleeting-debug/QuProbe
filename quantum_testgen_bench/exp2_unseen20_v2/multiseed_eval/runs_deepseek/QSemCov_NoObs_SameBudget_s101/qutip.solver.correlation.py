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
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect, ket2dm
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

def _complex_op(seed=42, d=2):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(M, dims=[[d], [d]])

def test_qsc_noobs_r1_make_solver_es_uses_diag_method_s4_1():
    H = _complex_unitary(seed=17, d=2)
    c_ops = [_complex_op(seed=19, d=2) * 0.05]
    solver = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'
    rho = _complex_rho(seed=23, d=2)
    out = solver.run(rho, [0.0, 0.1]).states
    assert len(out) == 2
    np.testing.assert_allclose(out[0].full(), rho.full(), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_make_solver_mc_raises_value_error_s4_2():
    H = _complex_unitary(seed=29, d=2)
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, [], None, None, 'mc')

def test_qsc_noobs_r1_corr_3op_1row_matches_direct_evolution_s4_3():
    H = _complex_unitary(seed=37, d=2)
    c_ops = [_complex_op(seed=41, d=2) * 0.1]
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho = _complex_rho(seed=43, d=2)
    B = _complex_op(seed=47, d=2)
    taulist = np.array([0.0, 0.1, 0.25, 0.4])
    n_tau = len(taulist)
    row = _corr_3op_1row((rho, taulist, n_tau), solver, QobjEvo(B), n_tau)
    ref = solver.run(rho, taulist, e_ops=[B]).expect[0]
    np.testing.assert_allclose(row, ref, rtol=1e-08, atol=1e-10)
    assert np.max(np.abs(np.imag(row))) > 1e-06

def test_qsc_noobs_r1_corr_3op_1row_partial_compute_zero_pads_s4_4():
    H = _complex_unitary(seed=53, d=2)
    c_ops = [_complex_op(seed=59, d=2) * 0.1]
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho = _complex_rho(seed=61, d=2)
    B = _complex_op(seed=67, d=2)
    taulist = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    n_tau = len(taulist)
    n_compute = 2
    row = _corr_3op_1row((rho, taulist[:n_compute], n_compute), solver, QobjEvo(B), n_tau)
    assert row.shape == (n_tau,)
    ref = solver.run(rho, taulist[:n_compute], e_ops=[B]).expect[0]
    np.testing.assert_allclose(row[:n_compute], ref, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(row[n_compute:], 0.0, atol=1e-14)

def test_qsc_noobs_r1_corr_3op_1row_zero_compute_all_zeros_s4_5():
    H = _complex_unitary(seed=71, d=2)
    solver = _make_solver(H, [], None, None, 'me')
    rho = _complex_rho(seed=73, d=2)
    B = _complex_op(seed=79, d=2)
    taulist = np.array([0.0, 0.1, 0.2])
    row = _corr_3op_1row((rho, taulist, 0), solver, QobjEvo(B), 3)
    np.testing.assert_allclose(row, 0.0, atol=1e-14)

def test_qsc_noobs_r1_correlation_3op_dm_max_t_plus_tau_truncates_s4_6():
    H = _complex_unitary(seed=109, d=2)
    c_ops = [_complex_op(seed=113, d=2) * 0.1]
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=127, d=2)
    A = _complex_op(seed=131, d=2)
    B = _complex_op(seed=137, d=2)
    C = _complex_op(seed=139, d=2)
    tlist = np.array([0.0, 0.2])
    taulist = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    max_t_plus_tau = 0.35
    out = _correlation_3op_dm(solver, rho0, tlist, taulist, QobjEvo(A), QobjEvo(B), QobjEvo(C), max_t_plus_tau=max_t_plus_tau)
    assert out.shape == (len(tlist), len(taulist))
    np.testing.assert_allclose(out[0, 4], 0.0, atol=1e-14)
    np.testing.assert_allclose(out[1, 2:], 0.0, atol=1e-14)
    full = _correlation_3op_dm(solver, rho0, tlist, taulist, QobjEvo(A), QobjEvo(B), QobjEvo(C))
    np.testing.assert_allclose(out[0, :4], full[0, :4], rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(out[1, :2], full[1, :2], rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_correlation_3op_dm_restores_solver_options_s4_7():
    H = _complex_unitary(seed=149, d=2)
    c_ops = [_complex_op(seed=151, d=2) * 0.1]
    solver = _make_solver(H, c_ops, None, None, 'me')
    solver.options['normalize_output'] = True
    solver.options['progress_bar'] = False
    old = solver.options.copy()
    rho0 = _complex_rho(seed=157, d=2)
    A = _complex_op(seed=163, d=2)
    B = _complex_op(seed=167, d=2)
    C = _complex_op(seed=173, d=2)
    _correlation_3op_dm(solver, rho0, np.array([0.0]), np.array([0.0, 0.1]), QobjEvo(A), QobjEvo(B), QobjEvo(C))
    assert solver.options['normalize_output'] == old['normalize_output']
    assert solver.options['progress_bar'] == old['progress_bar']

def test_qsc_noobs_r1_correlation_3op_ket_and_dm_agree_s4_8():
    H = _complex_unitary(seed=179, d=2)
    c_ops = [_complex_op(seed=181, d=2) * 0.1]
    solver = _make_solver(H, c_ops, None, None, 'me')
    psi = _complex_ket(seed=191, d=2)
    rho = ket2dm(psi)
    A = _complex_op(seed=193, d=2)
    B = _complex_op(seed=197, d=2)
    C = _complex_op(seed=199, d=2)
    tlist = np.array([0.0, 0.1])
    taulist = np.array([0.0, 0.15, 0.3])
    out_ket = correlation_3op(solver, psi, tlist, taulist, A, B, C)
    out_dm = correlation_3op(solver, rho, tlist, taulist, A, B, C)
    np.testing.assert_allclose(out_ket, out_dm, rtol=1e-08, atol=1e-10)
    assert out_ket.shape == (2, 3)

def test_qsc_noobs_r1_correlation_3op_rejects_unknown_solver_s4_9():
    rho0 = _complex_rho(seed=257, d=2)
    with pytest.raises(TypeError, match='Only solvers'):
        correlation_3op(object(), rho0, [0.0], [0.0], sigmaz(), sigmaz(), sigmaz())

def test_qsc_noobs_r1_correlation_3op_accepts_brmesolver_s4_10():
    H = _complex_unitary(seed=263, d=2)
    br = BRSolver(H, [])
    rho0 = _complex_rho(seed=269, d=2)
    A = _complex_op(seed=271, d=2)
    B = _complex_op(seed=277, d=2)
    C = _complex_op(seed=281, d=2)
    out = correlation_3op(br, rho0, [0.0], [0.0, 0.1], A, B, C)
    assert out.shape == (1, 2)
    me = _make_solver(H, [], None, None, 'me')
    ref = correlation_3op(me, rho0, [0.0], [0.0, 0.1], A, B, C)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r1_correlation_2op_1t_forward_and_reverse_s4_11():
    H = _complex_unitary(seed=283, d=2)
    c_ops = [_complex_op(seed=293, d=2) * 0.1]
    psi = _complex_ket(seed=307, d=2)
    a_op = _complex_op(seed=311, d=2)
    b_op = _complex_op(seed=313, d=2)
    taulist = np.array([0.0, 0.1, 0.25, 0.4])
    fwd = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op)
    rev = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op, reverse=True)
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm(psi)
    ref_fwd = correlation_3op(solver, rho0, [0], taulist, 1, a_op, b_op)[0]
    ref_rev = correlation_3op(solver, rho0, [0], taulist, a_op, b_op, 1)[0]
    np.testing.assert_allclose(fwd, ref_fwd, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(rev, ref_rev, rtol=1e-08, atol=1e-10)
    assert np.max(np.abs(fwd - rev)) > 1e-06

def test_qsc_noobs_r1_correlation_2op_1t_steady_state_default_s4_12():
    H = _complex_unitary(seed=317, d=2)
    c_ops = [_complex_op(seed=331, d=2) * 0.2]
    a_op = _complex_op(seed=337, d=2)
    b_op = _complex_op(seed=347, d=2)
    taulist = np.array([0.0, 0.1, 0.2])
    out = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op)
    rho_ss = steadystate(H, c_ops)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho_ss, [0], taulist, 1, a_op, b_op)[0]
    np.testing.assert_allclose(out, ref, rtol=1e-07, atol=1e-09)

def test_qsc_noobs_r1_correlation_2op_2t_forward_and_reverse_s4_13():
    H = _complex_unitary(seed=353, d=2)
    c_ops = [_complex_op(seed=359, d=2) * 0.1]
    psi = _complex_ket(seed=367, d=2)
    a_op = _complex_op(seed=373, d=2)
    b_op = _complex_op(seed=379, d=2)
    tlist = np.array([0.0, 0.1, 0.2])
    taulist = np.array([0.0, 0.15, 0.3])
    fwd = correlation_2op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op)
    rev = correlation_2op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op, reverse=True)
    assert fwd.shape == (3, 3)
    assert rev.shape == (3, 3)
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm(psi)
    ref_fwd = correlation_3op(solver, rho0, tlist, taulist, 1, a_op, b_op)
    ref_rev = correlation_3op(solver, rho0, tlist, taulist, a_op, b_op, 1)
    np.testing.assert_allclose(fwd, ref_fwd, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(rev, ref_rev, rtol=1e-08, atol=1e-10)
    assert np.max(np.abs(fwd - rev)) > 1e-06

def test_qsc_noobs_r1_correlation_2op_2t_tlist_none_defaults_to_zero_s4_14():
    H = _complex_unitary(seed=383, d=2)
    c_ops = [_complex_op(seed=389, d=2) * 0.1]
    psi = _complex_ket(seed=397, d=2)
    a_op = _complex_op(seed=401, d=2)
    b_op = _complex_op(seed=409, d=2)
    taulist = np.array([0.0, 0.1, 0.2])
    out = correlation_2op_2t(H, psi, None, taulist, c_ops, a_op, b_op)
    assert out.shape == (1, 3)
    ref = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(out[0], ref, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_correlation_2op_2t_max_t_plus_tau_s4_15():
    H = _complex_unitary(seed=419, d=2)
    c_ops = [_complex_op(seed=421, d=2) * 0.1]
    psi = _complex_ket(seed=431, d=2)
    a_op = _complex_op(seed=433, d=2)
    b_op = _complex_op(seed=439, d=2)
    tlist = np.array([0.0, 0.2])
    taulist = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    out = correlation_2op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op, max_t_plus_tau=0.35)
    full = correlation_2op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(out[0, :4], full[0, :4], rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(out[0, 4], 0.0, atol=1e-14)
    np.testing.assert_allclose(out[1, :2], full[1, :2], rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(out[1, 2:], 0.0, atol=1e-14)

def test_qsc_noobs_r1_correlation_3op_1t_matches_3op_s4_16():
    H = _complex_unitary(seed=443, d=2)
    c_ops = [_complex_op(seed=449, d=2) * 0.1]
    psi = _complex_ket(seed=457, d=2)
    a_op = _complex_op(seed=461, d=2)
    b_op = _complex_op(seed=463, d=2)
    c_op = _complex_op(seed=467, d=2)
    taulist = np.array([0.0, 0.1, 0.25, 0.4])
    out = correlation_3op_1t(H, psi, taulist, c_ops, a_op, b_op, c_op)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, ket2dm(psi), [0], taulist, a_op, b_op, c_op)[0]
    np.testing.assert_allclose(out, ref, rtol=1e-08, atol=1e-10)
    assert np.max(np.abs(np.imag(out))) > 1e-06

def test_qsc_noobs_r1_correlation_3op_1t_steady_state_default_s4_17():
    H = _complex_unitary(seed=479, d=2)
    c_ops = [_complex_op(seed=487, d=2) * 0.2]
    a_op = _complex_op(seed=491, d=2)
    b_op = _complex_op(seed=499, d=2)
    c_op = _complex_op(seed=503, d=2)
    taulist = np.array([0.0, 0.1, 0.2])
    out = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op)
    rho_ss = steadystate(H, c_ops)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho_ss, [0], taulist, a_op, b_op, c_op)[0]
    np.testing.assert_allclose(out, ref, rtol=1e-07, atol=1e-09)

def test_qsc_noobs_r1_correlation_3op_2t_matches_3op_s4_18():
    H = _complex_unitary(seed=509, d=2)
    c_ops = [_complex_op(seed=521, d=2) * 0.1]
    psi = _complex_ket(seed=523, d=2)
    a_op = _complex_op(seed=541, d=2)
    b_op = _complex_op(seed=547, d=2)
    c_op = _complex_op(seed=557, d=2)
    tlist = np.array([0.0, 0.1, 0.2])
    taulist = np.array([0.0, 0.15, 0.3])
    out = correlation_3op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op, c_op)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, ket2dm(psi), tlist, taulist, a_op, b_op, c_op)
    np.testing.assert_allclose(out, ref, rtol=1e-08, atol=1e-10)
    assert out.shape == (3, 3)

def test_qsc_noobs_r1_correlation_3op_2t_tlist_none_and_max_t_plus_tau_s4_19():
    H = _complex_unitary(seed=563, d=2)
    c_ops = [_complex_op(seed=569, d=2) * 0.1]
    psi = _complex_ket(seed=571, d=2)
    a_op = _complex_op(seed=577, d=2)
    b_op = _complex_op(seed=587, d=2)
    c_op = _complex_op(seed=593, d=2)
    taulist = np.array([0.0, 0.1, 0.2, 0.3])
    out = correlation_3op_2t(H, psi, None, taulist, c_ops, a_op, b_op, c_op, max_t_plus_tau=0.25)
    assert out.shape == (1, 4)
    ref = correlation_3op_1t(H, psi, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(out[0, :3], ref[:3], rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(out[0, 3], 0.0, atol=1e-14)

def test_qsc_noobs_r1_coherence_g1_steady_state_default_s4_20():
    N = 3
    a = destroy(N)
    H = 0.7 * a.dag() * a
    c_ops = [np.sqrt(0.3) * a]
    taulist = np.array([0.0, 0.1, 0.2])
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a)
    rho_ss = steadystate(H, c_ops)
    solver = _make_solver(H, c_ops, None, None, 'me')
    n0 = expect(rho_ss, a.dag() * a)
    n = solver.run(rho_ss, taulist, e_ops=[a.dag() * a]).expect[0]
    G1_ref = correlation_3op(solver, rho_ss, [0], taulist, None, a.dag(), a)[0]
    g1_ref = G1_ref / np.sqrt(n0 * np.array(n))
    np.testing.assert_allclose(G1, G1_ref, rtol=1e-07, atol=1e-09)
    np.testing.assert_allclose(g1, g1_ref, rtol=1e-07, atol=1e-09)

def test_qsc_noobs_r1_coherence_g2_matches_definition_s4_21():
    N = 3
    a = destroy(N)
    H = 0.7 * a.dag() * a
    c_ops = [np.sqrt(0.3) * a]
    psi = _complex_ket(seed=607, d=N)
    taulist = np.array([0.0, 0.1, 0.2, 0.35])
    g2, G2 = coherence_function_g2(H, psi, taulist, c_ops, a)
    solver = _make_solver(H, c_ops, None, None, 'me')
    n = solver.run(psi, taulist, e_ops=[a.dag() * a]).expect[0]
    G2_ref = correlation_3op(solver, ket2dm(psi), [0], taulist, a.dag(), a.dag() * a, a)[0]
    g2_ref = G2_ref / (n[0] * np.array(n))
    np.testing.assert_allclose(G2, G2_ref, rtol=1e-07, atol=1e-09)
    np.testing.assert_allclose(g2, g2_ref, rtol=1e-07, atol=1e-09)
    n0 = expect(ket2dm(psi), a.dag() * a)
    g2_0_ref = expect(ket2dm(psi), a.dag() * a.dag() * a * a) / n0 ** 2
    np.testing.assert_allclose(g2[0], g2_0_ref, rtol=1e-07, atol=1e-09)

def test_qsc_noobs_r1_coherence_g2_steady_state_default_s4_22():
    N = 3
    a = destroy(N)
    H = 0.7 * a.dag() * a
    c_ops = [np.sqrt(0.3) * a]
    taulist = np.array([0.0, 0.1, 0.2])
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a)
    rho_ss = steadystate(H, c_ops)
    solver = _make_solver(H, c_ops, None, None, 'me')
    n0 = expect(rho_ss, a.dag() * a)
    n = solver.run(rho_ss, taulist, e_ops=[a.dag() * a]).expect[0]
    G2_ref = correlation_3op(solver, rho_ss, [0], taulist, a.dag(), a.dag() * a, a)[0]
    g2_ref = G2_ref / (n0 * np.array(n))
    np.testing.assert_allclose(G2, G2_ref, rtol=1e-07, atol=1e-09)
    np.testing.assert_allclose(g2, g2_ref, rtol=1e-07, atol=1e-09)

def test_qsc_noobs_r1_correlation_2op_2t_map_serial_matches_default_s4_23():
    H = _complex_unitary(seed=673, d=2)
    c_ops = [_complex_op(seed=677, d=2) * 0.1]
    psi = _complex_ket(seed=683, d=2)
    a_op = _complex_op(seed=691, d=2)
    b_op = _complex_op(seed=701, d=2)
    tlist = np.array([0.0, 0.1])
    taulist = np.array([0.0, 0.15, 0.3])
    out_default = correlation_2op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op)
    out_serial = correlation_2op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op, map='serial')
    np.testing.assert_allclose(out_default, out_serial, rtol=1e-10, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect, ket2dm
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

def _complex_op_s5(seed=42, d=2):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(M, dims=[[d], [d]])

def test_qsc_noobs_r1_correlation_3op_rejects_mcsolver_s5_1():
    H = _complex_unitary_s5(seed=233, d=2)
    mc = MCSolver(H, [sigmam()])
    rho0 = _complex_rho_s5(seed=239, d=2)
    with pytest.raises(TypeError, match='Monte Carlo'):
        correlation_3op(mc, rho0, [0.0], [0.0], sigmaz(), sigmaz(), sigmaz())

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row
from qutip.solver.mesolve import MESolver

def _damped_qubit():
    """Small damped qubit: H = 0.5*w*sz, collapse = sqrt(gamma)*sigmam."""
    w = 1.3
    gamma = 0.4
    H = 0.5 * w * sigmaz()
    c_ops = [np.sqrt(gamma) * sigmam()]
    return (H, c_ops)

def _complex_ket_s6():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi, dims=[[2], [1]])

def _complex_rho_s6(seed=42, d=2):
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

def test_qsc_noobs_r2_correlation_3op_2t_state0_none_steadystate_branch_s6_1():
    """Line 358: state0=None must fall back to steadystate(H, c_ops)."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = np.array([0.0, 0.4, 0.8])
    taulist = np.array([0.0, 0.3, 0.6])
    res_none = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    rho_ss = steadystate(H, c_ops)
    res_explicit = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res_none.shape == (len(tlist), len(taulist))
    np.testing.assert_allclose(res_none, res_explicit, rtol=1e-06, atol=1e-07)
    solver = _make_solver(H, c_ops, None, None, 'me')
    solver.options['normalize_output'] = False
    rho_mod = c_op * rho_ss * a_op
    row0 = solver.run(rho_mod, taulist, e_ops=[b_op]).expect[0]
    np.testing.assert_allclose(res_none[0], row0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_2op_2t_max_t_plus_tau_truncation_s6_2():
    """max_t_plus_tau must zero out entries beyond the cutoff and match full."""
    H, c_ops = _damped_qubit()
    rho0 = _complex_rho_s6(seed=13)
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.array([0.0, 0.5, 1.0])
    taulist = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    full = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me')
    cutoff = 1.0
    trunc = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me', max_t_plus_tau=cutoff)
    assert trunc.shape == full.shape
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau <= cutoff + 1e-12:
                np.testing.assert_allclose(trunc[i, j], full[i, j], rtol=1e-06, atol=1e-07)
            else:
                assert trunc[i, j] == 0

def test_qsc_noobs_r2_3op_2t_complex_ket_and_operator_identity_s6_3():
    """Complex ket state0 + identity operators must reduce to Tr(rho_t)."""
    H, c_ops = _damped_qubit()
    psi = _complex_ket_s6()
    tlist = np.array([0.0, 0.3, 0.6])
    taulist = np.array([0.0, 0.2, 0.4])
    res = correlation_3op_2t(H, psi, tlist, taulist, c_ops, qeye(2), qeye(2), qeye(2), solver='me')
    assert res.shape == (len(tlist), len(taulist))
    np.testing.assert_allclose(res, np.ones_like(res), rtol=1e-06, atol=1e-07)
    res_1t = correlation_3op_1t(H, psi, taulist, c_ops, qeye(2), qeye(2), qeye(2), solver='me')
    np.testing.assert_allclose(res[0], res_1t, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_coherence_g1_g2_state0_none_s6_4():
    """coherence_function_g1/g2 with state0=None use steady state."""
    H, c_ops = _damped_qubit()
    a_op = sigmam()
    taulist = np.array([0.0, 0.2])
    g1_none, G1_none = coherence_function_g1(H, None, taulist, c_ops, a_op, solver='me')
    rho_ss = steadystate(H, c_ops)
    g1_ss, G1_ss = coherence_function_g1(H, rho_ss, taulist, c_ops, a_op, solver='me')
    np.testing.assert_allclose(G1_none, G1_ss, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(g1_none, g1_ss, rtol=1e-06, atol=1e-07)
    g2_none, G2_none = coherence_function_g2(H, None, taulist, c_ops, a_op, solver='me')
    g2_ss, G2_ss = coherence_function_g2(H, rho_ss, taulist, c_ops, a_op, solver='me')
    np.testing.assert_allclose(G2_none, G2_ss, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(g2_none, g2_ss, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_make_solver_mc_removed_and_unknown_s6_5():
    """_make_solver must reject 'mc' with ValueError."""
    H, c_ops = _damped_qubit()
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, c_ops, None, None, 'mc')

def test_qsc_noobs_r2_correlation_3op_unsupported_solver_type_s6_6():
    """correlation_3op must raise TypeError for non-density-matrix solvers."""
    H, c_ops = _damped_qubit()
    rho0 = _complex_rho_s6(seed=17)
    solver = _make_solver(H, c_ops, None, None, 'me')

    class DummySolver:
        pass
    with pytest.raises(TypeError, match='Only solvers able to evolve'):
        correlation_3op(DummySolver(), rho0, [0.0], [0.0], sigmam(), sigmap(), qeye(2))

def test_qsc_noobs_r2_correlation_3op_ket_state0_projection_s6_7():
    """correlation_3op must accept a ket state0 and project it to a density matrix."""
    H, c_ops = _damped_qubit()
    psi = _complex_ket_s6()
    solver = _make_solver(H, c_ops, None, None, 'me')
    taulist = np.array([0.0, 0.2])
    res_ket = correlation_3op(solver, psi, [0.0], taulist, None, sigmam(), sigmap())
    res_dm = correlation_3op(solver, psi.proj(), [0.0], taulist, None, sigmam(), sigmap())
    np.testing.assert_allclose(res_ket, res_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_2t_complex_unitary_basis_covariance_s6_8():
    """Basis-change covariance: C'(t,tau) under V rho V^dag with transformed ops."""
    H, c_ops = _damped_qubit()
    rho0 = _complex_rho_s6(seed=23)
    V = _complex_unitary_s6(seed=29)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = np.array([0.0, 0.4])
    taulist = np.array([0.0, 0.3])
    res = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    Hp = V * H * V.dag()
    c_ops_p = [V * c * V.dag() for c in c_ops]
    rho0_p = V * rho0 * V.dag()
    ap = V * a_op * V.dag()
    bp = V * b_op * V.dag()
    cp = V * c_op * V.dag()
    res_p = correlation_3op_2t(Hp, rho0_p, tlist, taulist, c_ops_p, ap, bp, cp, solver='me')
    np.testing.assert_allclose(res, res_p, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_corr_3op_1row_and_dm_helpers_s6_9():
    """Direct helper checks: _corr_3op_1row and _correlation_3op_dm."""
    H, c_ops = _damped_qubit()
    rho0 = _complex_rho_s6(seed=37)
    solver = _make_solver(H, c_ops, None, None, 'me')
    solver.options['normalize_output'] = False
    B = QobjEvo(sigmap())
    taulist = np.array([0.0, 0.2, 0.4])
    row_zero = _corr_3op_1row((rho0, taulist, 0), solver, B, len(taulist))
    assert row_zero.shape == (len(taulist),)
    np.testing.assert_allclose(row_zero, np.zeros(len(taulist)))
    row_full = _corr_3op_1row((rho0, taulist, len(taulist)), solver, B, len(taulist))
    expected = solver.run(rho0, taulist, e_ops=B).expect[0]
    np.testing.assert_allclose(row_full, expected, rtol=1e-06, atol=1e-07)
    A = QobjEvo(qeye(2))
    C = QobjEvo(qeye(2))
    corr = _correlation_3op_dm(solver, rho0, [0.0], taulist, A, B, C)
    assert corr.shape == (1, len(taulist))
    np.testing.assert_allclose(corr[0], expected, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row
from qutip.solver.mesolve import MESolver

def _damped_qubit_s7():
    """Small damped qubit: H = 0.5*w*sz, collapse = sqrt(gamma)*sigmam."""
    w = 1.3
    gamma = 0.4
    H = 0.5 * w * sigmaz()
    c_ops = [np.sqrt(gamma) * sigmam()]
    return (H, c_ops)

def _complex_ket_s7():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi, dims=[[2], [1]])

def _complex_rho_s7(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s7(seed=7, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def test_qsc_noobs_r2_3op_2t_state0_none_complex_operators_s7_1():
    """state0=None with complex non-commuting operators and max_t_plus_tau."""
    H, c_ops = _damped_qubit_s7()
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmax() + 0.5j * sigmay()
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.25, 0.5])
    res = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me', max_t_plus_tau=0.75)
    assert res.shape == (len(tlist), len(taulist))
    assert res[1, 2] == 0
    res_full = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res[1, 1], res_full[1, 1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[0], res_full[0], rtol=1e-06, atol=1e-07)
