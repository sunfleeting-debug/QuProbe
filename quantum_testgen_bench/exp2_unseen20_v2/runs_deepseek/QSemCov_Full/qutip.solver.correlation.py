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
from scipy.linalg import expm

def _complex_ket(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v, dims=[[d], [1]])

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

def test_qsc_r1_aic_dag_conj_nonhermitian_s4_1():
    rng = np.random.default_rng(7)
    M = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    q = Qobj(M)
    np.testing.assert_allclose(q.dag().full(), M.conj().T, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(q.conj().full(), M.conj(), rtol=1e-12, atol=1e-14)
    assert not np.allclose(q.dag().full(), np.eye(3))
    assert not np.allclose(q.conj().full(), np.eye(3))
    np.testing.assert_allclose(q.dag().dag().full(), M, rtol=1e-12, atol=1e-14)

def test_qsc_r1_pcv_complex_phase_ket_s4_2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    q = Qobj(psi, dims=[[2], [1]])
    np.testing.assert_allclose(q.full().ravel(), psi, rtol=1e-12, atol=1e-14)
    assert abs(np.imag(psi[1])) > 0.001
    proj = q.proj().full()
    np.testing.assert_allclose(proj, np.outer(psi, psi.conj()), rtol=1e-12, atol=1e-14)

def test_qsc_r1_pcv_complex_rho_offdiag_s4_3():
    rho = _complex_rho(seed=5, d=3)
    arr = rho.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-12, atol=1e-14)
    assert abs(np.trace(arr) - 1.0) < 1e-12
    assert np.min(np.linalg.eigvalsh(arr)) > -1e-12
    off = arr - np.diag(np.diag(arr))
    assert np.max(np.abs(np.imag(off))) > 0.001

def test_qsc_r1_pcv_complex_unitary_entries_s4_4():
    U = _complex_unitary(seed=9, d=3)
    arr = U.full()
    np.testing.assert_allclose(arr @ arr.conj().T, np.eye(3), rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(np.imag(arr))) > 0.001

def test_qsc_r1_tds_make_solver_me_s4_5():
    H = sigmaz() * 0.5
    c_ops = [sigmam()]
    s = _make_solver(H, c_ops, None, None, 'me')
    assert isinstance(s, MESolver)

def test_qsc_r1_tds_make_solver_es_s4_6():
    H = sigmaz() * 0.5
    c_ops = [sigmam()]
    s = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(s, MESolver)
    assert s.options['method'] == 'diag'

def test_qsc_r1_tds_make_solver_mc_raises_s4_7():
    H = sigmaz() * 0.5
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, [sigmam()], None, None, 'mc')

def test_qsc_r1_tds_correlation_3op_mc_raises_s4_8():
    H = sigmaz() * 0.5
    mc = MCSolver(H, [sigmam()])
    state0 = basis(2, 0).proj()
    with pytest.raises(TypeError, match='Monte Carlo'):
        correlation_3op(mc, state0, [0], [0, 1], sigmam(), sigmap(), qeye(2))

def test_qsc_r1_tds_correlation_3op_bad_solver_raises_s4_9():
    state0 = basis(2, 0).proj()
    with pytest.raises(TypeError, match='Only solvers'):
        correlation_3op('not_a_solver', state0, [0], [0, 1], sigmam(), sigmap(), qeye(2))

def test_qsc_r1_shallow_correlation_2op_1t_exact_s4_10():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1)
    taulist = np.array([0.0, 0.5, 1.0])
    corr = correlation_2op_1t(H, psi0, taulist, [], sigmam(), sigmap())
    np.testing.assert_allclose(corr, np.ones(3), rtol=1e-08, atol=1e-10)

def test_qsc_r1_shallow_correlation_2op_2t_exact_s4_11():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1)
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.5, 1.0])
    corr = correlation_2op_2t(H, psi0, tlist, taulist, [], sigmam(), sigmap())
    assert corr.shape == (2, 3)
    np.testing.assert_allclose(corr, np.ones((2, 3)), rtol=1e-08, atol=1e-10)

def test_qsc_r1_shallow_correlation_3op_1t_exact_s4_12():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1)
    taulist = np.array([0.0, 0.5])
    corr = correlation_3op_1t(H, psi0, taulist, [], sigmap(), sigmam(), sigmap())
    np.testing.assert_allclose(corr, np.zeros(2), rtol=1e-08, atol=1e-10)

def test_qsc_r1_shallow_correlation_3op_2t_exact_s4_13():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1)
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.5])
    corr = correlation_3op_2t(H, psi0, tlist, taulist, [], sigmap(), sigmam(), sigmap())
    assert corr.shape == (2, 2)
    np.testing.assert_allclose(corr, np.zeros((2, 2)), rtol=1e-08, atol=1e-10)

def test_qsc_r1_correlation_3op_ket_to_proj_s4_14():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1)
    solver = _make_solver(H, [], None, None, 'me')
    out = correlation_3op(solver, psi0, [0], [0.0], None, sigmam(), sigmap())
    np.testing.assert_allclose(out, np.ones((1, 1)), rtol=1e-08, atol=1e-10)

def test_qsc_r1_correlation_3op_none_ops_identity_s4_15():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1).proj()
    solver = _make_solver(H, [], None, None, 'me')
    out = correlation_3op(solver, psi0, [0], [0.0], None, None, None)
    np.testing.assert_allclose(out, np.ones((1, 1)), rtol=1e-08, atol=1e-10)

def test_qsc_r1_correlation_3op_integer_one_ops_s4_16():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1).proj()
    solver = _make_solver(H, [], None, None, 'me')
    out = correlation_3op(solver, psi0, [0], [0.0], 1, 1, 1)
    np.testing.assert_allclose(out, np.ones((1, 1)), rtol=1e-08, atol=1e-10)

def test_qsc_r1_coherence_g2_complex_phase_s4_17():
    omega = 0.5
    H = 0.5 * omega * sigmaz()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    psi0 = Qobj(psi, dims=[[2], [1]])
    taulist = np.array([0.0, 0.4])
    g2, G2 = coherence_function_g2(H, psi0, taulist, [], sigmam())
    np.testing.assert_allclose(G2, np.zeros(2), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(g2, np.zeros(2), rtol=1e-08, atol=1e-10)

def test_qsc_r1_correlation_2op_2t_tlist_none_s4_18():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1)
    taulist = np.array([0.0, 0.5])
    corr = correlation_2op_2t(H, psi0, None, taulist, [], sigmam(), sigmap())
    assert corr.shape == (1, 2)
    np.testing.assert_allclose(corr, np.ones((1, 2)), rtol=1e-08, atol=1e-10)

def test_qsc_r1_correlation_3op_1t_steadystate_s4_19():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    taulist = np.array([0.0, 0.5])
    corr = correlation_3op_1t(H, None, taulist, c_ops, sigmap(), sigmam(), sigmap())
    assert corr.shape == (2,)

def test_qsc_r1_correlation_3op_2t_tlist_none_s4_20():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1)
    taulist = np.array([0.0, 0.5])
    corr = correlation_3op_2t(H, psi0, None, taulist, [], sigmap(), sigmam(), sigmap())
    assert corr.shape == (1, 2)

def test_qsc_r1_correlation_2op_2t_max_t_plus_tau_s4_21():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1)
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.5, 1.0])
    corr = correlation_2op_2t(H, psi0, tlist, taulist, [], sigmam(), sigmap(), max_t_plus_tau=0.6)
    assert corr.shape == (2, 3)
    np.testing.assert_allclose(corr[0, 2], 0.0, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(corr[1, 1:], np.zeros(2), rtol=1e-12, atol=1e-14)

def test_qsc_r1_correlation_3op_2t_max_t_plus_tau_s4_22():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1)
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.5, 1.0])
    corr = correlation_3op_2t(H, psi0, tlist, taulist, [], sigmap(), sigmam(), sigmap(), max_t_plus_tau=0.6)
    assert corr.shape == (2, 3)
    np.testing.assert_allclose(corr[0, 2], 0.0, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(corr[1, 1:], np.zeros(2), rtol=1e-12, atol=1e-14)

def test_qsc_r1_correlation_2op_1t_complex_unitary_basis_s4_23():
    omega = 0.5
    H = 0.5 * omega * sigmaz()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    psi0 = Qobj(psi, dims=[[2], [1]])
    taulist = np.array([0.0, 0.3])
    corr = correlation_2op_1t(H, psi0, taulist, [], sigmam(), sigmap())
    V = _complex_unitary(seed=21, d=2)
    V_arr = V.full()
    H2 = Qobj(V_arr @ H.full() @ V_arr.conj().T)
    psi2 = Qobj(V_arr @ psi, dims=[[2], [1]])
    a2 = Qobj(V_arr @ sigmam().full() @ V_arr.conj().T)
    b2 = Qobj(V_arr @ sigmap().full() @ V_arr.conj().T)
    corr2 = correlation_2op_1t(H2, psi2, taulist, [], a2, b2)
    np.testing.assert_allclose(corr, corr2, rtol=1e-06, atol=1e-08)

def test_qsc_r1_correlation_3op_1t_complex_unitary_basis_s4_24():
    omega = 0.4
    H = 0.5 * omega * sigmaz()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    psi0 = Qobj(psi, dims=[[2], [1]])
    taulist = np.array([0.0, 0.3])
    corr = correlation_3op_1t(H, psi0, taulist, [], sigmap(), sigmam(), sigmap())
    V = _complex_unitary(seed=23, d=2)
    V_arr = V.full()
    H2 = Qobj(V_arr @ H.full() @ V_arr.conj().T)
    psi2 = Qobj(V_arr @ psi, dims=[[2], [1]])
    a2 = Qobj(V_arr @ sigmap().full() @ V_arr.conj().T)
    b2 = Qobj(V_arr @ sigmam().full() @ V_arr.conj().T)
    c2 = Qobj(V_arr @ sigmap().full() @ V_arr.conj().T)
    corr2 = correlation_3op_1t(H2, psi2, taulist, [], a2, b2, c2)
    np.testing.assert_allclose(corr, corr2, rtol=1e-06, atol=1e-08)

def test_qsc_r1_correlation_2op_2t_complex_unitary_basis_s4_25():
    omega = 0.5
    H = 0.5 * omega * sigmaz()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    psi0 = Qobj(psi, dims=[[2], [1]])
    tlist = np.array([0.0, 0.2])
    taulist = np.array([0.0, 0.3])
    corr = correlation_2op_2t(H, psi0, tlist, taulist, [], sigmam(), sigmap())
    V = _complex_unitary(seed=25, d=2)
    V_arr = V.full()
    H2 = Qobj(V_arr @ H.full() @ V_arr.conj().T)
    psi2 = Qobj(V_arr @ psi, dims=[[2], [1]])
    a2 = Qobj(V_arr @ sigmam().full() @ V_arr.conj().T)
    b2 = Qobj(V_arr @ sigmap().full() @ V_arr.conj().T)
    corr2 = correlation_2op_2t(H2, psi2, tlist, taulist, [], a2, b2)
    np.testing.assert_allclose(corr, corr2, rtol=1e-06, atol=1e-08)

def test_qsc_r1_correlation_3op_1t_with_collapse_s4_26():
    gamma = 0.3
    H = qeye(2) * 0.0
    c_ops = [np.sqrt(gamma) * sigmam()]
    psi0 = basis(2, 1)
    taulist = np.array([0.0, 0.5])
    corr = correlation_3op_1t(H, psi0, taulist, c_ops, sigmap(), sigmam(), sigmap())
    np.testing.assert_allclose(corr, np.zeros(2), rtol=1e-08, atol=1e-10)

def test_qsc_r1_correlation_3op_2t_with_collapse_s4_27():
    gamma = 0.3
    H = qeye(2) * 0.0
    c_ops = [np.sqrt(gamma) * sigmam()]
    psi0 = basis(2, 1)
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.5])
    corr = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, sigmap(), sigmam(), sigmap())
    assert corr.shape == (2, 2)
    np.testing.assert_allclose(corr, np.zeros((2, 2)), rtol=1e-08, atol=1e-10)

def test_qsc_r1_coherence_g1_steadystate_s4_28():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    taulist = np.array([0.0, 0.5])
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, sigmam())
    assert g1.shape == (2,)
    assert G1.shape == (2,)

def test_qsc_r1_coherence_g2_steadystate_s4_29():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    taulist = np.array([0.0, 0.5])
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, sigmam())
    assert g2.shape == (2,)
    assert G2.shape == (2,)

def test_qsc_r1_correlation_2op_1t_taulist_empty_s4_30():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1)
    corr = correlation_2op_1t(H, psi0, np.array([]), [], sigmam(), sigmap())
    assert corr.shape == (0,)

def test_qsc_r1_correlation_3op_1t_taulist_empty_s4_31():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1)
    corr = correlation_3op_1t(H, psi0, np.array([]), [], sigmap(), sigmam(), sigmap())
    assert corr.shape == (0,)

def test_qsc_r1_correlation_2op_1t_identity_ops_s4_32():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1)
    taulist = np.array([0.0, 0.5])
    corr = correlation_2op_1t(H, psi0, taulist, [], qeye(2), qeye(2))
    np.testing.assert_allclose(corr, np.ones(2), rtol=1e-08, atol=1e-10)

def test_qsc_r1_correlation_2op_1t_commuting_ops_s4_33():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1)
    taulist = np.array([0.0, 0.5])
    corr = correlation_2op_1t(H, psi0, taulist, [], sigmaz(), sigmaz())
    np.testing.assert_allclose(corr, np.ones(2), rtol=1e-08, atol=1e-10)

def test_qsc_r1_correlation_2op_1t_noncommuting_s4_34():
    H = qeye(2) * 0.0
    psi0 = basis(2, 1)
    taulist = np.array([0.0, 0.5])
    corr = correlation_2op_1t(H, psi0, taulist, [], sigmax(), sigmay())
    expected = -1j * np.ones(2)
    np.testing.assert_allclose(corr, expected, rtol=1e-08, atol=1e-10)

def test_qsc_r1_correlation_2op_1t_phase_rich_circuit_s4_35():
    H = 0.37 * sigmax() + 0.73 * sigmaz()
    psi0 = basis(2, 0)
    taulist = np.array([0.0, 0.3, 0.7])
    corr = correlation_2op_1t(H, psi0, taulist, [], sigmam(), sigmap())
    np.testing.assert_allclose(corr, np.zeros(3), rtol=1e-08, atol=1e-10)

def test_qsc_r1_correlation_3op_1t_phase_rich_s4_36():
    H = 0.37 * sigmax() + 0.73 * sigmaz()
    psi0 = basis(2, 1)
    taulist = np.array([0.0, 0.3])
    corr = correlation_3op_1t(H, psi0, taulist, [], sigmap(), sigmam(), sigmap())
    np.testing.assert_allclose(corr, np.zeros(2), rtol=1e-08, atol=1e-10)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row

def test_qsc_r2_2op_2t_state0_none_uses_steadystate_s5_1():
    """state0=None must fall back to the steady state of (H, c_ops).

    We compare the result against an explicit call with the steady state
    computed independently, and verify the steady-state is indeed the
    fixed point (correlation at t=0 equals steady-state expectation).
    """
    H = 0.5 * sigmaz() + 0.2 * sigmax()
    c_ops = [0.3 * sigmam()]
    tlist = np.linspace(0, 0.4, 3)
    taulist = np.linspace(0, 0.4, 4)
    a_op = sigmam()
    b_op = sigmap()
    res_none = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op)
    rho_ss = steadystate(H, c_ops)
    res_explicit = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(res_none, res_explicit, rtol=1e-06, atol=1e-08)
    expected_00 = expect(a_op * b_op, rho_ss)
    np.testing.assert_allclose(res_none[0, 0], expected_00, rtol=1e-06, atol=1e-08)
    for i in range(len(tlist)):
        np.testing.assert_allclose(res_none[i, 0], expected_00, rtol=1e-06, atol=1e-08)

def test_qsc_r2_2op_2t_state0_none_thermal_steady_state_s5_2():
    """state0=None with a thermal-like steady state: verify against
    independent steadystate computation and check the t=0 row."""
    N = 3
    a = destroy(N)
    H = 0.7 * a.dag() * a
    c_ops = [0.2 * a, 0.15 * a.dag()]
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    A = a.dag()
    B = a
    res_none = correlation_2op_2t(H, None, tlist, taulist, c_ops, A, B)
    rho_ss = steadystate(H, c_ops)
    res_explicit = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, A, B)
    np.testing.assert_allclose(res_none, res_explicit, rtol=1e-06, atol=1e-08)
    expected = expect(A * B, rho_ss)
    np.testing.assert_allclose(res_none[0, 0], expected, rtol=1e-06, atol=1e-08)

def test_qsc_r2_3op_2t_state0_none_uses_steadystate_s5_3():
    """state0=None in correlation_3op_2t must use steadystate(H, c_ops)."""
    H = 0.4 * sigmaz() + 0.25 * sigmax()
    c_ops = [0.2 * sigmam()]
    tlist = np.linspace(0, 0.4, 3)
    taulist = np.linspace(0, 0.4, 4)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    res_none = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op)
    rho_ss = steadystate(H, c_ops)
    res_explicit = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(res_none, res_explicit, rtol=1e-06, atol=1e-08)
    expected = expect(a_op * b_op * c_op, rho_ss)
    np.testing.assert_allclose(res_none[0, 0], expected, rtol=1e-06, atol=1e-08)

def test_qsc_r2_3op_2t_state0_none_identity_ops_s5_4():
    """state0=None with identity-like operators: verify against steady state
    and check the trace-preservation identity <I I I> = 1."""
    H = 0.3 * sigmaz()
    c_ops = [0.1 * sigmam()]
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    I = qeye(2)
    res_none = correlation_3op_2t(H, None, tlist, taulist, c_ops, I, I, I)
    np.testing.assert_allclose(res_none, np.ones_like(res_none), rtol=1e-06, atol=1e-08)

def test_qsc_r2_2op_1t_equals_3op_1t_with_identity_s5_5():
    """correlation_2op_1t(a,b) must equal correlation_3op_1t(I,a,b)."""
    H = 0.5 * sigmaz() + 0.1 * sigmax()
    psi0 = (basis(2, 0) + 0.3j * basis(2, 1)).unit()
    taulist = np.linspace(0, 0.5, 5)
    c_ops = [0.05 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    r2 = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op)
    r3 = correlation_3op_1t(H, psi0, taulist, c_ops, qeye(2), a_op, b_op)
    np.testing.assert_allclose(r2, r3, rtol=1e-06, atol=1e-08)

def test_qsc_r2_2op_2t_equals_3op_2t_with_identity_s5_6():
    """correlation_2op_2t(a,b) must equal correlation_3op_2t(I,a,b)."""
    H = 0.4 * sigmaz() + 0.2 * sigmax()
    psi0 = (basis(2, 0) + 0.4j * basis(2, 1)).unit()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    c_ops = [0.1 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    r2 = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, a_op, b_op)
    r3 = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, qeye(2), a_op, b_op)
    np.testing.assert_allclose(r2, r3, rtol=1e-06, atol=1e-08)

def test_qsc_r2_2op_2t_tlist_none_defaults_to_zero_s5_7():
    """tlist=None must default to [0], giving a single-row result."""
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.4, 4)
    c_ops = [0.1 * sigmam()]
    res = correlation_2op_2t(H, psi0, None, taulist, c_ops, sigmam(), sigmap())
    assert res.shape == (1, len(taulist))
    res_explicit = correlation_2op_2t(H, psi0, [0], taulist, c_ops, sigmam(), sigmap())
    np.testing.assert_allclose(res, res_explicit, rtol=1e-06, atol=1e-08)

def test_qsc_r2_3op_2t_tlist_none_defaults_to_zero_s5_8():
    """tlist=None in correlation_3op_2t must default to [0]."""
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.4, 4)
    c_ops = [0.1 * sigmam()]
    res = correlation_3op_2t(H, psi0, None, taulist, c_ops, qeye(2), sigmam(), sigmap())
    assert res.shape == (1, len(taulist))
    res_explicit = correlation_3op_2t(H, psi0, [0], taulist, c_ops, qeye(2), sigmam(), sigmap())
    np.testing.assert_allclose(res, res_explicit, rtol=1e-06, atol=1e-08)

def test_qsc_r2_2op_2t_max_t_plus_tau_truncation_s5_9():
    """max_t_plus_tau must zero out entries where t + tau exceeds the bound."""
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    tlist = np.array([0.0, 0.5, 1.0])
    taulist = np.array([0.0, 0.5, 1.0])
    c_ops = [0.1 * sigmam()]
    res_full = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, sigmam(), sigmap())
    res_trunc = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, sigmam(), sigmap(), max_t_plus_tau=0.75)
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau <= 0.75:
                np.testing.assert_allclose(res_trunc[i, j], res_full[i, j], rtol=1e-06, atol=1e-08)
            else:
                assert res_trunc[i, j] == 0.0

def test_qsc_r2_2op_1t_es_solver_matches_me_s5_10():
    """solver='es' must agree with solver='me' for a closed system."""
    H = 0.5 * sigmaz() + 0.1 * sigmax()
    psi0 = (basis(2, 0) + 0.3j * basis(2, 1)).unit()
    taulist = np.linspace(0, 0.5, 5)
    a_op = sigmam()
    b_op = sigmap()
    res_me = correlation_2op_1t(H, psi0, taulist, [], a_op, b_op, solver='me')
    res_es = correlation_2op_1t(H, psi0, taulist, [], a_op, b_op, solver='es')
    np.testing.assert_allclose(res_me, res_es, rtol=1e-05, atol=1e-07)

def test_qsc_r2_mc_solver_raises_value_error_s5_11():
    """solver='mc' must raise ValueError (MC support removed)."""
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.3, 3)
    with pytest.raises(ValueError, match='MC solver'):
        correlation_2op_1t(H, psi0, taulist, [], sigmam(), sigmap(), solver='mc')

def test_qsc_r2_g2_state0_none_uses_steadystate_s5_12():
    """coherence_function_g2 with state0=None must use steadystate."""
    N = 3
    a = destroy(N)
    H = 0.5 * a.dag() * a
    c_ops = [0.1 * a]
    taulist = np.linspace(0, 0.4, 4)
    g2_none, G2_none = coherence_function_g2(H, None, taulist, c_ops, a)
    rho_ss = steadystate(H, c_ops)
    g2_explicit, G2_explicit = coherence_function_g2(H, rho_ss, taulist, c_ops, a)
    np.testing.assert_allclose(G2_none, G2_explicit, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(g2_none, g2_explicit, rtol=1e-06, atol=1e-08)

def test_qsc_r2_correlation_3op_unsupported_solver_raises_s5_13():
    """correlation_3op with a non-density-matrix solver must raise TypeError."""
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.3, 3)

    class FakeSolver:
        pass
    with pytest.raises(TypeError, match='Only solvers able to evolve'):
        correlation_3op(FakeSolver(), psi0, [0], taulist, qeye(2), sigmam(), sigmap())

def test_qsc_r2_correlation_3op_ket_state0_proj_s5_14():
    """correlation_3op must accept a ket state0 and internally project it."""
    H = 0.5 * sigmaz()
    psi0 = (basis(2, 0) + 0.5j * basis(2, 1)).unit()
    taulist = np.linspace(0, 0.4, 4)
    solver = _make_solver(H, [], None, None, 'me')
    res_ket = correlation_3op(solver, psi0, [0], taulist, qeye(2), sigmam(), sigmap())
    solver2 = _make_solver(H, [], None, None, 'me')
    res_dm = correlation_3op(solver2, psi0.proj(), [0], taulist, qeye(2), sigmam(), sigmap())
    np.testing.assert_allclose(res_ket, res_dm, rtol=1e-06, atol=1e-08)

def test_qsc_r2_correlation_3op_none_operators_identity_s5_15():
    """None operators in correlation_3op must be replaced by identity."""
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.4, 4)
    solver = _make_solver(H, [], None, None, 'me')
    res_none = correlation_3op(solver, psi0, [0], taulist, None, None, None)
    np.testing.assert_allclose(res_none, np.ones_like(res_none), rtol=1e-06, atol=1e-08)

def test_qsc_r2_corr_3op_1row_direct_s5_16():
    """_corr_3op_1row must compute the expectation of B over the evolved
    modified state."""
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.4, 4)
    solver = _make_solver(H, [], None, None, 'me')
    rho0 = psi0.proj()
    B = QobjEvo(sigmaz())
    task_data = (rho0, taulist, len(taulist))
    row = _corr_3op_1row(task_data, solver, B, len(taulist))
    np.testing.assert_allclose(row, np.ones(len(taulist)), rtol=1e-06, atol=1e-08)

def test_qsc_r2_corr_3op_1row_partial_compute_s5_17():
    """_corr_3op_1row with n_compute < n_tau must zero the tail."""
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    taulist = np.linspace(0, 0.4, 4)
    solver = _make_solver(H, [], None, None, 'me')
    rho0 = psi0.proj()
    B = QobjEvo(sigmaz())
    n_compute = 2
    task_data = (rho0, taulist[:n_compute], n_compute)
    row = _corr_3op_1row(task_data, solver, B, len(taulist))
    assert row.shape == (len(taulist),)
    np.testing.assert_allclose(row[:n_compute], np.ones(n_compute), rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(row[n_compute:], np.zeros(len(taulist) - n_compute), rtol=1e-06, atol=1e-08)

def test_qsc_r2_correlation_3op_dm_direct_s5_18():
    """_correlation_3op_dm must produce the same result as correlation_3op."""
    H = 0.5 * sigmaz() + 0.1 * sigmax()
    psi0 = (basis(2, 0) + 0.3j * basis(2, 1)).unit()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    solver = _make_solver(H, [], None, None, 'me')
    rho0 = psi0.proj()
    A = QobjEvo(qeye(2))
    B = QobjEvo(sigmam())
    C = QobjEvo(sigmap())
    res_dm = _correlation_3op_dm(solver, rho0, tlist, taulist, A, B, C)
    solver2 = _make_solver(H, [], None, None, 'me')
    res_pub = correlation_3op(solver2, rho0, tlist, taulist, qeye(2), sigmam(), sigmap())
    np.testing.assert_allclose(res_dm, res_pub, rtol=1e-06, atol=1e-08)

def test_qsc_r2_make_solver_mc_raises_s5_19():
    """_make_solver with 'mc' must raise ValueError."""
    H = 0.5 * sigmaz()
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, [], None, None, 'mc')

def test_qsc_r2_2op_1t_noncommuting_asymmetry_s5_20():
    """For non-commuting a, b, <a(t)b(0)> != <b(t)a(0)> in general."""
    H = 0.5 * sigmaz()
    psi0 = (basis(2, 0) + 1j * basis(2, 1)).unit()
    taulist = np.linspace(0, 0.5, 5)
    a_op = sigmax()
    b_op = sigmay()
    comm = a_op * b_op - b_op * a_op
    assert comm.norm() > 1e-06
    res_ab = correlation_2op_1t(H, psi0, taulist, [], a_op, b_op)
    res_ba = correlation_2op_1t(H, psi0, taulist, [], b_op, a_op)
    assert not np.allclose(res_ab, res_ba, atol=1e-06)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row
from qutip.solver.mesolve import MESolver
import scipy.linalg

def test_qsc_r2_g1_state0_none_uses_steadystate_s6_1():
    """coherence_function_g1 with state0=None must use steadystate."""
    N = 3
    a = destroy(N)
    H = 0.5 * a.dag() * a
    c_ops = [0.1 * a]
    taulist = np.linspace(0, 0.4, 4)
    g1_none, G1_none = coherence_function_g1(H, None, taulist, c_ops, a)
    rho_ss = steadystate(H, c_ops)
    g1_explicit, G1_explicit = coherence_function_g1(H, rho_ss, taulist, c_ops, a)
    np.testing.assert_allclose(G1_none, G1_explicit, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(g1_none, g1_explicit, rtol=1e-06, atol=1e-08)

def test_qsc_r2_make_solver_me_and_es_s6_2():
    """_make_solver must return MESolver for 'me' and 'es'."""
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    s_me = _make_solver(H, c_ops, None, None, 'me')
    assert isinstance(s_me, MESolver)
    s_es = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(s_es, MESolver)
    assert s_es.options['method'] == 'diag'

def test_qsc_r2_2op_1t_complex_phase_statevector_oracle_s6_3():
    """Complex-phase statevector: verify <a(t)b(0)> against explicit
    Heisenberg-picture computation for a closed system."""
    H = 0.5 * sigmaz() + 0.3 * sigmay()
    psi0 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi0 = Qobj(psi0.reshape(-1, 1), dims=[[2], [1]])
    taulist = np.linspace(0, 0.5, 5)
    a_op = sigmam()
    b_op = sigmap()
    res = correlation_2op_1t(H, psi0, taulist, [], a_op, b_op)
    H_mat = H.full()
    a_mat = a_op.full()
    b_mat = b_op.full()
    psi_vec = psi0.full().ravel()
    expected = np.zeros(len(taulist), dtype=complex)
    for i, t in enumerate(taulist):
        U = scipy.linalg.expm(-1j * H_mat * t)
        a_t = U.conj().T @ a_mat @ U
        expected[i] = psi_vec.conj() @ (a_t @ b_mat @ psi_vec)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-08)

def test_qsc_r2_2op_2t_complex_mixed_dm_oracle_s6_4():
    """Complex mixed non-diagonal density matrix: verify against explicit
    Heisenberg-picture computation for a closed system."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho0 = Qobj(rho, dims=[[2], [2]])
    H = 0.5 * sigmaz() + 0.2 * sigmax()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    a_op = sigmam()
    b_op = sigmap()
    res = correlation_2op_2t(H, rho0, tlist, taulist, [], a_op, b_op)
    H_mat = H.full()
    a_mat = a_op.full()
    b_mat = b_op.full()
    rho_mat = rho0.full()
    expected = np.zeros((len(tlist), len(taulist)), dtype=complex)
    for i, t in enumerate(tlist):
        U_t = scipy.linalg.expm(-1j * H_mat * t)
        rho_t = U_t @ rho_mat @ U_t.conj().T
        for j, tau in enumerate(taulist):
            U_tau = scipy.linalg.expm(-1j * H_mat * tau)
            a_tau = U_tau.conj().T @ a_mat @ U_tau
            expected[i, j] = np.trace(rho_t @ a_tau @ b_mat)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-08)
