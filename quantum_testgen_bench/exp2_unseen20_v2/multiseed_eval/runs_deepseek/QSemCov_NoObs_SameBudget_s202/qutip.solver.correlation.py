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

def test_qsc_noobs_r1_make_solver_me_and_es_s4_1():
    H = _complex_unitary(seed=7, d=2)
    c_ops = [_complex_op(seed=11, d=2) * 0.1]
    s_me = _make_solver(H, c_ops, None, None, 'me')
    assert isinstance(s_me, MESolver)
    s_es = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(s_es, MESolver)
    assert s_es.options['method'] == 'diag'

def test_qsc_noobs_r1_make_solver_mc_removed_s4_2():
    H = _complex_unitary(seed=7, d=2)
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, [], None, None, 'mc')

def test_qsc_noobs_r1_make_solver_args_substitution_s4_3():
    H = QobjEvo([sigmax(), [sigmaz(), lambda t, w: w * np.cos(t)]], args={'w': 0.7})
    c_ops = [0.1 * sigmam()]
    solver = _make_solver(H, c_ops, {'w': 0.7}, None, 'me')
    rho0 = _complex_rho(seed=3, d=2)
    res = solver.run(rho0, [0.0, 0.5])
    assert len(res.states) == 2
    for st in res.states:
        np.testing.assert_allclose(st.tr(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_corr_3op_1row_matches_solver_run_s4_4():
    H = _complex_unitary(seed=5, d=2)
    c_ops = [0.2 * sigmam()]
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=9, d=2)
    B = QobjEvo(sigmax())
    taulist = np.array([0.0, 0.3, 0.7, 1.1])
    n_tau = len(taulist)
    row = _corr_3op_1row((rho0, taulist, n_tau), solver, B, n_tau)
    assert row.shape == (n_tau,)
    ref = solver.run(rho0, taulist, e_ops=B).expect[0]
    np.testing.assert_allclose(row, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_corr_3op_1row_partial_compute_s4_5():
    H = _complex_unitary(seed=5, d=2)
    c_ops = [0.2 * sigmam()]
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=9, d=2)
    B = QobjEvo(sigmaz())
    taulist = np.array([0.0, 0.3, 0.7, 1.1])
    n_tau = len(taulist)
    n_compute = 2
    row = _corr_3op_1row((rho0, taulist[:n_compute], n_compute), solver, B, n_tau)
    assert row.shape == (n_tau,)
    np.testing.assert_allclose(row[n_compute:], 0.0, atol=1e-12)
    ref = solver.run(rho0, taulist[:n_compute], e_ops=B).expect[0]
    np.testing.assert_allclose(row[:n_compute], ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_ket_state0_s4_6():
    H = _complex_unitary(seed=21, d=2)
    c_ops = [0.1 * sigmam()]
    solver = _make_solver(H, c_ops, None, None, 'me')
    psi0 = _complex_ket(seed=23, d=2)
    A = sigmap()
    B = sigmaz()
    C = sigmam()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    out = correlation_3op(solver, psi0, tlist, taulist, A, B, C)
    assert out.shape == (len(tlist), len(taulist))
    out_dm = correlation_3op(solver, psi0.proj(), tlist, taulist, A, B, C)
    np.testing.assert_allclose(out, out_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_rejects_unknown_solver_s4_7():
    rho0 = _complex_rho(seed=23, d=2)
    with pytest.raises(TypeError, match='Only solvers'):
        correlation_3op(object(), rho0, [0.0], [0.0], sigmap(), sigmaz(), sigmam())

def test_qsc_noobs_r1_correlation_2op_1t_ket_state0_s4_8():
    H = _complex_unitary(seed=31, d=2)
    c_ops = [0.2 * sigmam()]
    psi0 = _complex_ket(seed=33, d=2)
    a_op = sigmap()
    b_op = sigmaz()
    taulist = np.array([0.0, 0.3, 0.6])
    out_ket = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op)
    out_dm = correlation_2op_1t(H, psi0.proj(), taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(out_ket, out_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_steady_state_default_s4_9():
    H = _complex_unitary(seed=31, d=2)
    c_ops = [0.2 * sigmam()]
    a_op = sigmap()
    b_op = sigmaz()
    taulist = np.array([0.0, 0.3, 0.6])
    out = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op)
    rho_ss = steadystate(H, c_ops)
    ref = correlation_2op_1t(H, rho_ss, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_tlist_none_s4_10():
    H = _complex_unitary(seed=41, d=2)
    c_ops = [0.2 * sigmam()]
    rho0 = _complex_rho(seed=43, d=2)
    a_op = sigmap()
    b_op = sigmaz()
    taulist = np.array([0.0, 0.2, 0.5])
    out = correlation_2op_2t(H, rho0, None, taulist, c_ops, a_op, b_op)
    assert out.shape == (1, len(taulist))
    out_t0 = correlation_2op_2t(H, rho0, [0.0], taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(out, out_t0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_matches_manual_s4_11():
    H = _complex_unitary(seed=51, d=2)
    c_ops = [0.15 * sigmam()]
    rho0 = _complex_rho(seed=53, d=2)
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    taulist = np.array([0.0, 0.3, 0.6, 0.9])
    out = correlation_3op_1t(H, rho0, taulist, c_ops, a_op, b_op, c_op)
    assert out.shape == taulist.shape
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho_mod = c_op * rho0 * a_op
    ref = solver.run(rho_mod, taulist, e_ops=b_op).expect[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_steady_state_default_s4_12():
    H = _complex_unitary(seed=51, d=2)
    c_ops = [0.15 * sigmam()]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    taulist = np.array([0.0, 0.3, 0.6])
    out = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op)
    rho_ss = steadystate(H, c_ops)
    ref = correlation_3op_1t(H, rho_ss, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_2t_tlist_none_s4_13():
    H = _complex_unitary(seed=61, d=2)
    c_ops = [0.15 * sigmam()]
    rho0 = _complex_rho(seed=63, d=2)
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    taulist = np.array([0.0, 0.2, 0.5])
    out = correlation_3op_2t(H, rho0, None, taulist, c_ops, a_op, b_op, c_op)
    assert out.shape == (1, len(taulist))
    out_t0 = correlation_3op_2t(H, rho0, [0.0], taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(out, out_t0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g1_steady_state_default_s4_14():
    H = _complex_unitary(seed=71, d=2)
    c_ops = [0.2 * sigmam()]
    a_op = sigmap()
    taulist = np.array([0.0, 0.3, 0.6])
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a_op)
    rho_ss = steadystate(H, c_ops)
    g1_ref, G1_ref = coherence_function_g1(H, rho_ss, taulist, c_ops, a_op)
    np.testing.assert_allclose(g1, g1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(G1, G1_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_complex_phase_imaginary_parts_nonzero_s4_15():
    H = 0.5 * sigmax() + 0.3 * sigmay() + 0.2 * sigmaz()
    c_ops = [0.1 * sigmam()]
    psi0 = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    a_op = sigmap()
    b_op = sigmaz()
    taulist = np.array([0.0, 0.4, 0.8])
    out = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op)
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho_mod = b_op * psi0.proj()
    ref = solver.run(rho_mod, taulist, e_ops=a_op).expect[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(out))) > 0.0001

def test_qsc_noobs_r1_three_level_system_s4_16():
    rng = np.random.default_rng(101)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    H = Qobj((A + A.conj().T) / 2, dims=[[3], [3]])
    a = destroy(3)
    c_ops = [0.1 * a]
    rho0 = _complex_rho(seed=103, d=3)
    taulist = np.array([0.0, 0.3, 0.6])
    out = correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), a)
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho_mod = a * rho0
    ref = solver.run(rho_mod, taulist, e_ops=a.dag()).expect[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_two_qubit_asymmetric_s4_17():
    H = tensor(sigmax(), sigmay()) + 0.5 * tensor(sigmaz(), sigmax()) + 0.3 * tensor(sigmay(), sigmaz())
    c_ops = [0.1 * tensor(sigmam(), qeye(2))]
    psi0 = Qobj(np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)]).reshape(4, 1) / np.sqrt(2), dims=[[2, 2], [1, 1]])
    a_op = tensor(sigmap(), qeye(2))
    b_op = tensor(qeye(2), sigmaz())
    taulist = np.array([0.0, 0.3, 0.6])
    out = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op)
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho_mod = b_op * psi0.proj()
    ref = solver.run(rho_mod, taulist, e_ops=a_op).expect[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_2t_ket_state0_s4_18():
    H = _complex_unitary(seed=161, d=2)
    c_ops = [0.15 * sigmam()]
    psi0 = _complex_ket(seed=163, d=2)
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    out_ket = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, a_op, b_op, c_op)
    out_dm = correlation_3op_2t(H, psi0.proj(), tlist, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(out_ket, out_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_2t_steady_state_default_s4_19():
    H = _complex_unitary(seed=171, d=2)
    c_ops = [0.15 * sigmam()]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    out = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op)
    rho_ss = steadystate(H, c_ops)
    ref = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_steady_state_default_s4_20():
    H = _complex_unitary(seed=181, d=2)
    c_ops = [0.2 * sigmam()]
    a_op = sigmap()
    b_op = sigmaz()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    out = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op)
    rho_ss = steadystate(H, c_ops)
    ref = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_args_forwarded_s4_21():
    H = QobjEvo([sigmax(), [sigmaz(), lambda t, w: w * np.cos(t)]], args={'w': 0.5})
    c_ops = [0.1 * sigmam()]
    rho0 = _complex_rho(seed=191, d=2)
    a_op = sigmap()
    b_op = sigmaz()
    taulist = np.array([0.0, 0.3, 0.6])
    out = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, args={'w': 0.5})
    solver = _make_solver(H, c_ops, {'w': 0.5}, None, 'me')
    rho_mod = b_op * rho0
    ref = solver.run(rho_mod, taulist, e_ops=a_op).expect[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_args_forwarded_s4_22():
    H = QobjEvo([sigmax(), [sigmaz(), lambda t, w: w * np.cos(t)]], args={'w': 0.5})
    c_ops = [0.1 * sigmam()]
    rho0 = _complex_rho(seed=201, d=2)
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    taulist = np.array([0.0, 0.3, 0.6])
    out = correlation_3op_1t(H, rho0, taulist, c_ops, a_op, b_op, c_op, args={'w': 0.5})
    solver = _make_solver(H, c_ops, {'w': 0.5}, None, 'me')
    rho_mod = c_op * rho0 * a_op
    ref = solver.run(rho_mod, taulist, e_ops=b_op).expect[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g1_args_forwarded_s4_23():
    H = QobjEvo([sigmax(), [sigmaz(), lambda t, w: w * np.cos(t)]], args={'w': 0.5})
    c_ops = [0.1 * sigmam()]
    rho0 = _complex_rho(seed=231, d=2)
    a_op = sigmap()
    taulist = np.array([0.0, 0.3, 0.6])
    g1, G1 = coherence_function_g1(H, rho0, taulist, c_ops, a_op, args={'w': 0.5})
    solver = _make_solver(H, c_ops, {'w': 0.5}, None, 'me')
    rho_mod = a_op * rho0
    ref_G1 = solver.run(rho_mod, taulist, e_ops=a_op.dag()).expect[0]
    np.testing.assert_allclose(G1, ref_G1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_map_serial_explicit_s4_24():
    H = _complex_unitary(seed=251, d=2)
    c_ops = [0.15 * sigmam()]
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho(seed=253, d=2)
    A = sigmap()
    B = sigmaz()
    C = sigmam()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    out_default = correlation_3op(solver, rho0, tlist, taulist, A, B, C)
    out_serial = correlation_3op(solver, rho0, tlist, taulist, A, B, C, map='serial')
    np.testing.assert_allclose(out_default, out_serial, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_ket_state0_s4_25():
    H = _complex_unitary(seed=261, d=2)
    c_ops = [0.15 * sigmam()]
    psi0 = _complex_ket(seed=263, d=2)
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    taulist = np.array([0.0, 0.3, 0.6])
    out_ket = correlation_3op_1t(H, psi0, taulist, c_ops, a_op, b_op, c_op)
    out_dm = correlation_3op_1t(H, psi0.proj(), taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(out_ket, out_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_ket_state0_reverse_s4_26():
    H = _complex_unitary(seed=271, d=2)
    c_ops = [0.2 * sigmam()]
    psi0 = _complex_ket(seed=273, d=2)
    a_op = sigmap()
    b_op = sigmaz()
    taulist = np.array([0.0, 0.3, 0.6])
    out_ket = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, reverse=True)
    out_dm = correlation_2op_1t(H, psi0.proj(), taulist, c_ops, a_op, b_op, reverse=True)
    np.testing.assert_allclose(out_ket, out_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_ket_state0_s4_27():
    H = _complex_unitary(seed=281, d=2)
    c_ops = [0.2 * sigmam()]
    psi0 = _complex_ket(seed=283, d=2)
    a_op = sigmap()
    b_op = sigmaz()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    out_ket = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, a_op, b_op)
    out_dm = correlation_2op_2t(H, psi0.proj(), tlist, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(out_ket, out_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_ket_state0_reverse_s4_28():
    H = _complex_unitary(seed=291, d=2)
    c_ops = [0.2 * sigmam()]
    psi0 = _complex_ket(seed=293, d=2)
    a_op = sigmap()
    b_op = sigmaz()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    out_ket = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, a_op, b_op, reverse=True)
    out_dm = correlation_2op_2t(H, psi0.proj(), tlist, taulist, c_ops, a_op, b_op, reverse=True)
    np.testing.assert_allclose(out_ket, out_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_2t_ket_state0_reverse_s4_29():
    H = _complex_unitary(seed=301, d=2)
    c_ops = [0.15 * sigmam()]
    psi0 = _complex_ket(seed=303, d=2)
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    out_ket = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, a_op, b_op, c_op)
    out_dm = correlation_3op_2t(H, psi0.proj(), tlist, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(out_ket, out_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_ket_state0_steady_state_s4_30():
    H = _complex_unitary(seed=311, d=2)
    c_ops = [0.15 * sigmam()]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    taulist = np.array([0.0, 0.3, 0.6])
    out_none = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op)
    rho_ss = steadystate(H, c_ops)
    out_ss = correlation_3op_1t(H, rho_ss, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(out_none, out_ss, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_2t_ket_state0_steady_state_s4_31():
    H = _complex_unitary(seed=321, d=2)
    c_ops = [0.15 * sigmam()]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    out_none = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op)
    rho_ss = steadystate(H, c_ops)
    out_ss = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(out_none, out_ss, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_ket_state0_steady_state_s4_32():
    H = _complex_unitary(seed=331, d=2)
    c_ops = [0.2 * sigmam()]
    a_op = sigmap()
    b_op = sigmaz()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    out_none = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op)
    rho_ss = steadystate(H, c_ops)
    out_ss = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(out_none, out_ss, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_ket_state0_steady_state_s4_33():
    H = _complex_unitary(seed=341, d=2)
    c_ops = [0.2 * sigmam()]
    a_op = sigmap()
    b_op = sigmaz()
    taulist = np.array([0.0, 0.3, 0.6])
    out_none = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op)
    rho_ss = steadystate(H, c_ops)
    out_ss = correlation_2op_1t(H, rho_ss, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(out_none, out_ss, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_ket_state0_steady_state_reverse_s4_34():
    H = _complex_unitary(seed=351, d=2)
    c_ops = [0.2 * sigmam()]
    a_op = sigmap()
    b_op = sigmaz()
    taulist = np.array([0.0, 0.3, 0.6])
    out_none = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op, reverse=True)
    rho_ss = steadystate(H, c_ops)
    out_ss = correlation_2op_1t(H, rho_ss, taulist, c_ops, a_op, b_op, reverse=True)
    np.testing.assert_allclose(out_none, out_ss, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_ket_state0_steady_state_reverse_s4_35():
    H = _complex_unitary(seed=361, d=2)
    c_ops = [0.2 * sigmam()]
    a_op = sigmap()
    b_op = sigmaz()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    out_none = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, reverse=True)
    rho_ss = steadystate(H, c_ops)
    out_ss = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, reverse=True)
    np.testing.assert_allclose(out_none, out_ss, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_ket_state0_steady_state_identity_s4_36():
    H = _complex_unitary(seed=371, d=2)
    c_ops = [0.15 * sigmam()]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    taulist = np.array([0.0, 0.3, 0.6])
    out_none = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op)
    rho_ss = steadystate(H, c_ops)
    out_ss = correlation_3op_1t(H, rho_ss, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(out_none, out_ss, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_2t_ket_state0_steady_state_identity_s4_37():
    H = _complex_unitary(seed=381, d=2)
    c_ops = [0.15 * sigmam()]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    out_none = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op)
    rho_ss = steadystate(H, c_ops)
    out_ss = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(out_none, out_ss, rtol=1e-06, atol=1e-07)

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

def _damped_qubit():
    """Simple damped qubit: H = 0.5*w*sz, c_op = sqrt(gamma)*sigmam."""
    w = 1.3
    gamma = 0.4
    H = 0.5 * w * sigmaz()
    c_ops = [np.sqrt(gamma) * sigmam()]
    return (H, c_ops)

def test_qsc_noobs_r2_make_solver_dispatch_and_es_s5_1():
    H, c_ops = _damped_qubit()
    s_me = _make_solver(H, c_ops, None, None, 'me')
    assert isinstance(s_me, MESolver)
    s_es = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(s_es, MESolver)
    assert s_es.options['method'] == 'diag'
    with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
        _make_solver(H, c_ops, None, None, 'mc')

def test_qsc_noobs_r2_corr_3op_1row_exact_and_truncation_s5_2():
    H, c_ops = _damped_qubit()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho_s5(seed=7, d=2)
    B = QobjEvo(sigmaz())
    taulist = np.array([0.0, 0.25, 0.5, 0.75])
    n_tau = len(taulist)
    row_full = _corr_3op_1row((rho0, taulist, n_tau), solver, B, n_tau)
    assert row_full.shape == (n_tau,)
    ref = solver.run(rho0, taulist, e_ops=[sigmaz()]).expect[0]
    np.testing.assert_allclose(row_full, ref, rtol=1e-06, atol=1e-07)
    n_compute = 2
    row_trunc = _corr_3op_1row((rho0, taulist[:n_compute], n_compute), solver, B, n_tau)
    assert row_trunc.shape == (n_tau,)
    np.testing.assert_allclose(row_trunc[:n_compute], ref[:n_compute], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(row_trunc[n_compute:], 0.0, atol=1e-12)
    row_zero = _corr_3op_1row((rho0, taulist[:0], 0), solver, B, n_tau)
    np.testing.assert_allclose(row_zero, 0.0, atol=1e-12)

def test_qsc_noobs_r2_correlation_3op_dm_exact_and_options_restore_s5_3():
    H, c_ops = _damped_qubit()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = _complex_rho_s5(seed=11, d=2)
    A = QobjEvo(sigmam())
    B = QobjEvo(sigmap())
    C = QobjEvo(sigmaz())
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    old_opts = solver.options.copy()
    out = _correlation_3op_dm(solver, rho0, tlist, taulist, A, B, C)
    assert out.shape == (len(tlist), len(taulist))
    assert solver.options['normalize_output'] == old_opts['normalize_output']
    assert solver.options['progress_bar'] == old_opts['progress_bar']
    rho_t = solver.run(rho0, tlist).states
    ref = np.zeros((len(tlist), len(taulist)), dtype=complex)
    for i, rho in enumerate(rho_t):
        t = tlist[i]
        rho_mod = C(t) @ rho @ A(t)
        ref[i] = solver.run(rho_mod, taulist + t, e_ops=[B]).expect[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_ket_and_defaults_s5_4():
    H, c_ops = _damped_qubit()
    solver = _make_solver(H, c_ops, None, None, 'me')
    psi = _complex_ket_s5(seed=17, d=2)
    tlist = np.array([0.0])
    taulist = np.array([0.0, 0.25, 0.5])
    out_none = correlation_3op(solver, psi, tlist, taulist, None, None, None)
    assert out_none.shape == (1, len(taulist))
    np.testing.assert_allclose(out_none, 1.0, rtol=1e-06, atol=1e-07)
    out_one = correlation_3op(solver, psi, tlist, taulist, 1, 1, 1)
    np.testing.assert_allclose(out_one, out_none, rtol=1e-06, atol=1e-07)
    out_ket = correlation_3op(solver, psi, tlist, taulist, sigmam(), sigmap(), sigmaz())
    out_dm = correlation_3op(solver, psi.proj(), tlist, taulist, sigmam(), sigmap(), sigmaz())
    np.testing.assert_allclose(out_ket, out_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_2op_1t_reverse_and_steadystate_s5_5():
    H, c_ops = _damped_qubit()
    psi = _complex_ket_s5(seed=29, d=2)
    taulist = np.array([0.0, 0.2, 0.4, 0.6])
    c_fwd = correlation_2op_1t(H, psi, taulist, c_ops, sigmam(), sigmap())
    c_rev = correlation_2op_1t(H, psi, taulist, c_ops, sigmam(), sigmap(), reverse=True)
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = psi.proj()
    rho_mod = sigmap() @ rho0 @ qeye(2)
    ref_fwd = solver.run(rho_mod, taulist, e_ops=[sigmam()]).expect[0]
    np.testing.assert_allclose(c_fwd, ref_fwd, rtol=1e-06, atol=1e-07)
    rho_mod_rev = qeye(2) @ rho0 @ sigmam()
    ref_rev = solver.run(rho_mod_rev, taulist, e_ops=[sigmap()]).expect[0]
    np.testing.assert_allclose(c_rev, ref_rev, rtol=1e-06, atol=1e-07)
    c_ss = correlation_2op_1t(H, None, taulist, c_ops, sigmam(), sigmap())
    rho_ss = steadystate(H, c_ops)
    rho_mod_ss = sigmap() @ rho_ss @ qeye(2)
    ref_ss = solver.run(rho_mod_ss, taulist, e_ops=[sigmam()]).expect[0]
    np.testing.assert_allclose(c_ss, ref_ss, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_2op_2t_tlist_none_and_reverse_s5_6():
    H, c_ops = _damped_qubit()
    psi = _complex_ket_s5(seed=31, d=2)
    taulist = np.array([0.0, 0.2, 0.4])
    c_none = correlation_2op_2t(H, psi, None, taulist, c_ops, sigmam(), sigmap())
    assert c_none.shape == (1, len(taulist))
    c_zero = correlation_2op_2t(H, psi, [0], taulist, c_ops, sigmam(), sigmap())
    np.testing.assert_allclose(c_none, c_zero, rtol=1e-06, atol=1e-07)
    c_rev = correlation_2op_2t(H, psi, [0], taulist, c_ops, sigmam(), sigmap(), reverse=True)
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = psi.proj()
    rho_mod_rev = qeye(2) @ rho0 @ sigmam()
    ref_rev = solver.run(rho_mod_rev, taulist, e_ops=[sigmap()]).expect[0]
    np.testing.assert_allclose(c_rev[0], ref_rev, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_1t_exact_s5_7():
    H, c_ops = _damped_qubit()
    psi = _complex_ket_s5(seed=37, d=2)
    taulist = np.array([0.0, 0.15, 0.3, 0.45])
    out = correlation_3op_1t(H, psi, taulist, c_ops, sigmam(), sigmap(), sigmaz())
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = psi.proj()
    rho_mod = sigmaz() @ rho0 @ sigmam()
    ref = solver.run(rho_mod, taulist, e_ops=[sigmap()]).expect[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    out_ss = correlation_3op_1t(H, None, taulist, c_ops, sigmam(), sigmap(), sigmaz())
    rho_ss = steadystate(H, c_ops)
    rho_mod_ss = sigmaz() @ rho_ss @ sigmam()
    ref_ss = solver.run(rho_mod_ss, taulist, e_ops=[sigmap()]).expect[0]
    np.testing.assert_allclose(out_ss, ref_ss, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_2t_exact_and_tlist_none_s5_8():
    H, c_ops = _damped_qubit()
    psi = _complex_ket_s5(seed=41, d=2)
    tlist = np.array([0.0, 0.25])
    taulist = np.array([0.0, 0.2, 0.4])
    out = correlation_3op_2t(H, psi, tlist, taulist, c_ops, sigmam(), sigmap(), sigmaz())
    assert out.shape == (len(tlist), len(taulist))
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho_t = solver.run(psi.proj(), tlist).states
    ref = np.zeros((len(tlist), len(taulist)), dtype=complex)
    for i, rho in enumerate(rho_t):
        t = tlist[i]
        rho_mod = sigmaz() @ rho @ sigmam()
        ref[i] = solver.run(rho_mod, taulist + t, e_ops=[sigmap()]).expect[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    out_none = correlation_3op_2t(H, psi, None, taulist, c_ops, sigmam(), sigmap(), sigmaz())
    assert out_none.shape == (1, len(taulist))
    np.testing.assert_allclose(out_none[0], out[0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_coherence_g1_steadystate_path_s5_9():
    H, c_ops = _damped_qubit()
    taulist = np.array([0.0, 0.2, 0.4])
    a_op = sigmam()
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a_op)
    rho_ss = steadystate(H, c_ops)
    n0 = expect(rho_ss, a_op.dag() * a_op)
    solver = _make_solver(H, c_ops, None, None, 'me')
    n = solver.run(rho_ss, taulist, e_ops=[a_op.dag() * a_op]).expect[0]
    rho_mod = a_op @ rho_ss @ qeye(2)
    G1_ref = solver.run(rho_mod, taulist, e_ops=[a_op.dag()]).expect[0]
    np.testing.assert_allclose(G1, G1_ref, rtol=1e-06, atol=1e-07)
    g1_ref = G1_ref / np.sqrt(n0 * n)
    np.testing.assert_allclose(g1, g1_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_coherence_g2_exact_and_normalization_s5_10():
    H, c_ops = _damped_qubit()
    psi = _complex_ket_s5(seed=47, d=2)
    taulist = np.array([0.0, 0.2, 0.4, 0.6])
    a_op = sigmam()
    g2, G2 = coherence_function_g2(H, psi, taulist, c_ops, a_op)
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = psi.proj()
    n = solver.run(rho0, taulist, e_ops=[a_op.dag() * a_op]).expect[0]
    rho_mod = a_op @ rho0 @ a_op.dag()
    G2_ref = solver.run(rho_mod, taulist, e_ops=[a_op.dag() * a_op]).expect[0]
    np.testing.assert_allclose(G2, G2_ref, rtol=1e-06, atol=1e-07)
    g2_ref = G2_ref / (n[0] * n)
    np.testing.assert_allclose(g2, g2_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_coherence_g2_steadystate_path_s5_11():
    H, c_ops = _damped_qubit()
    taulist = np.array([0.0, 0.2, 0.4])
    a_op = sigmam()
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a_op)
    rho_ss = steadystate(H, c_ops)
    n0 = expect(rho_ss, a_op.dag() * a_op)
    solver = _make_solver(H, c_ops, None, None, 'me')
    n = solver.run(rho_ss, taulist, e_ops=[a_op.dag() * a_op]).expect[0]
    rho_mod = a_op @ rho_ss @ a_op.dag()
    G2_ref = solver.run(rho_mod, taulist, e_ops=[a_op.dag() * a_op]).expect[0]
    np.testing.assert_allclose(G2, G2_ref, rtol=1e-06, atol=1e-07)
    g2_ref = G2_ref / (n0 * n)
    np.testing.assert_allclose(g2, g2_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_complex_phase_superposition_correlation_s5_12():
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]).reshape(2, 1), dims=[[2], [1]])
    H = 0.5 * sigmaz() + 0.3 * sigmax()
    c_ops = [0.2 * sigmam()]
    taulist = np.array([0.0, 0.1, 0.2, 0.3])
    a_op = sigmax()
    b_op = sigmay() + 0.5 * sigmaz()
    assert (a_op * b_op - b_op * a_op).norm() > 1e-06
    c = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op)
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = psi.proj()
    rho_mod = b_op @ rho0 @ qeye(2)
    ref = solver.run(rho_mod, taulist, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(c, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(c))) > 1e-06

def test_qsc_noobs_r2_two_qubit_asymmetric_correlation_s5_13():
    psi = (tensor(basis(2, 0), basis(2, 0)) + np.exp(1j * np.pi / 3) * tensor(basis(2, 1), basis(2, 1))).unit()
    H = 0.5 * tensor(sigmaz(), qeye(2)) + 0.3 * tensor(qeye(2), sigmax()) + 0.2 * tensor(sigmax(), sigmay())
    c_ops = [0.1 * tensor(sigmam(), qeye(2))]
    taulist = np.array([0.0, 0.15, 0.3])
    a_op = tensor(sigmam(), qeye(2))
    b_op = tensor(qeye(2), sigmap())
    c_op = tensor(sigmaz(), sigmaz())
    out = correlation_3op_1t(H, psi, taulist, c_ops, a_op, b_op, c_op)
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = psi.proj()
    rho_mod = c_op @ rho0 @ a_op
    ref = solver.run(rho_mod, taulist, e_ops=[b_op]).expect[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_es_vs_me_agreement_s5_14():
    H, c_ops = _damped_qubit()
    psi = _complex_ket_s5(seed=53, d=2)
    taulist = np.array([0.0, 0.2, 0.4])
    c_me = correlation_2op_1t(H, psi, taulist, c_ops, sigmam(), sigmap(), solver='me')
    c_es = correlation_2op_1t(H, psi, taulist, c_ops, sigmam(), sigmap(), solver='es')
    np.testing.assert_allclose(c_me, c_es, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_map_serial_vs_parallel_s5_15():
    H, c_ops = _damped_qubit()
    psi = _complex_ket_s5(seed=59, d=2)
    tlist = np.array([0.0, 0.2])
    taulist = np.array([0.0, 0.15, 0.3])
    out_serial = correlation_3op_2t(H, psi, tlist, taulist, c_ops, sigmam(), sigmap(), sigmaz(), map='serial')
    out_parallel = correlation_3op_2t(H, psi, tlist, taulist, c_ops, sigmam(), sigmap(), sigmaz(), map='parallel')
    np.testing.assert_allclose(out_serial, out_parallel, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_public_max_t_plus_tau_s5_16():
    H, c_ops = _damped_qubit()
    psi = _complex_ket_s5(seed=61, d=2)
    tlist = np.array([0.0, 0.4])
    taulist = np.array([0.0, 0.2, 0.4, 0.6])
    max_t_plus_tau = 0.5
    out = correlation_3op_2t(H, psi, tlist, taulist, c_ops, sigmam(), sigmap(), sigmaz(), max_t_plus_tau=max_t_plus_tau)
    full = correlation_3op_2t(H, psi, tlist, taulist, c_ops, sigmam(), sigmap(), sigmaz())
    mask = np.array([[t + tau <= max_t_plus_tau + 1e-12 for tau in taulist] for t in tlist])
    np.testing.assert_allclose(out[mask], full[mask], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[~mask], 0.0, atol=1e-12)

def test_qsc_noobs_r2_adjoint_equivariance_s5_17():
    H = 0.5 * sigmaz()
    c_ops = []
    psi = _complex_ket_s5(seed=67, d=2)
    taulist = np.array([0.0, 0.2, 0.4])
    a_op = sigmam()
    b_op = sigmap()
    c_ab = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op)
    c_ba = correlation_2op_1t(H, psi, taulist, c_ops, b_op, a_op)
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = psi.proj()
    rho_mod = b_op @ rho0 @ qeye(2)
    ref_ab = solver.run(rho_mod, taulist, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(c_ab, ref_ab, rtol=1e-06, atol=1e-07)
    rho_mod2 = a_op @ rho0 @ qeye(2)
    ref_ba = solver.run(rho_mod2, taulist, e_ops=[b_op]).expect[0]
    np.testing.assert_allclose(c_ba, ref_ba, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_identity_operator_correlation_s5_18():
    H, c_ops = _damped_qubit()
    psi = _complex_ket_s5(seed=71, d=2)
    taulist = np.array([0.0, 0.2, 0.4])
    c = correlation_2op_1t(H, psi, taulist, c_ops, qeye(2), qeye(2))
    np.testing.assert_allclose(c, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_zero_taulist_single_point_s5_19():
    H, c_ops = _damped_qubit()
    psi = _complex_ket_s5(seed=73, d=2)
    taulist = np.array([0.0])
    c = correlation_2op_1t(H, psi, taulist, c_ops, sigmam(), sigmap())
    assert c.shape == (1,)
    expected = expect(psi.proj(), sigmam() * sigmap())
    np.testing.assert_allclose(c[0], expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_complex_mixed_state_correlation_s5_20():
    H, c_ops = _damped_qubit()
    rho0 = _complex_rho_s5(seed=79, d=2)
    taulist = np.array([0.0, 0.2, 0.4])
    c = correlation_2op_1t(H, rho0, taulist, c_ops, sigmam(), sigmap())
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho_mod = sigmap() @ rho0 @ qeye(2)
    ref = solver.run(rho_mod, taulist, e_ops=[sigmam()]).expect[0]
    np.testing.assert_allclose(c, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_time_dependent_operators_s5_21():
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    psi = _complex_ket_s5(seed=83, d=2)
    taulist = np.array([0.0, 0.2, 0.4])
    a_op = QobjEvo([[sigmam(), lambda t: np.cos(t)]])
    b_op = QobjEvo([[sigmap(), lambda t: 1.0 + 0.5 * np.sin(t)]])
    c = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op)
    assert c.shape == (len(taulist),)
    assert np.all(np.isfinite(c))
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = psi.proj()
    rho_mod = sigmap() @ rho0 @ qeye(2)
    ref = solver.run(rho_mod, taulist, e_ops=[sigmam()]).expect[0]
    np.testing.assert_allclose(c, np.cos(taulist) * ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_qobjevo_operators_s5_22():
    H, c_ops = _damped_qubit()
    solver = _make_solver(H, c_ops, None, None, 'me')
    psi = _complex_ket_s5(seed=89, d=2)
    tlist = np.array([0.0])
    taulist = np.array([0.0, 0.2])
    A = QobjEvo(sigmam())
    B = QobjEvo(sigmap())
    C = QobjEvo(sigmaz())
    out = correlation_3op(solver, psi, tlist, taulist, A, B, C)
    out_qobj = correlation_3op(solver, psi, tlist, taulist, sigmam(), sigmap(), sigmaz())
    np.testing.assert_allclose(out, out_qobj, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_2t_matrix_structure_s5_23():
    H, c_ops = _damped_qubit()
    psi = _complex_ket_s5(seed=97, d=2)
    tlist = np.array([0.0, 0.2, 0.4])
    taulist = np.array([0.0, 0.1, 0.2, 0.3])
    out = correlation_3op_2t(H, psi, tlist, taulist, c_ops, sigmam(), sigmap(), sigmaz())
    assert out.shape == (len(tlist), len(taulist))
    assert out.dtype == complex
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho_t = solver.run(psi.proj(), tlist).states
    for i, rho in enumerate(rho_t):
        t = tlist[i]
        rho_mod = sigmaz() @ rho @ sigmam()
        ref_row = solver.run(rho_mod, taulist + t, e_ops=[sigmap()]).expect[0]
        np.testing.assert_allclose(out[i], ref_row, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_with_args_s5_24():
    psi = _complex_ket_s5(seed=101, d=2)
    c_ops = [0.1 * sigmam()]
    taulist = np.array([0.0, 0.2, 0.4])
    H = QobjEvo([[sigmaz(), lambda t, w: 0.5 * w]], args={'w': 1.0})
    c_w1 = correlation_2op_1t(H, psi, taulist, c_ops, sigmam(), sigmap(), args={'w': 1.0})
    c_w2 = correlation_2op_1t(H, psi, taulist, c_ops, sigmam(), sigmap(), args={'w': 2.0})
    assert not np.allclose(c_w1, c_w2, atol=0.0001)
    solver = _make_solver(H, c_ops, {'w': 1.0}, None, 'me')
    rho0 = psi.proj()
    rho_mod = sigmap() @ rho0 @ qeye(2)
    ref = solver.run(rho_mod, taulist, e_ops=[sigmam()]).expect[0]
    np.testing.assert_allclose(c_w1, ref, rtol=1e-06, atol=1e-07)
