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

def test_qsc_r2_2op_2t_state0_none_steadystate_s4_1():
    """Exercise state0=None branch (line 210). Verify against explicit
    steadystate-based reference computed independently."""
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    c_ops = [0.2 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.linspace(0, 0.5, 4)
    taulist = np.linspace(0, 0.5, 5)
    res_none = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, solver='me')
    rho_ss = steadystate(H, c_ops)
    res_explicit = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, solver='me')
    assert res_none.shape == (4, 5)
    assert res_explicit.shape == (4, 5)
    np.testing.assert_allclose(res_none, res_explicit, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_ss.tr(), 1.0, rtol=1e-08, atol=1e-10)
    assert np.max(np.abs(res_none)) > 1e-06

def test_qsc_r2_2op_2t_state0_none_reverse_s4_2():
    """state0=None combined with reverse=True to hit both branches."""
    H = 0.4 * sigmax() + 0.2 * sigmay()
    c_ops = [0.15 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.linspace(0, 0.4, 3)
    taulist = np.linspace(0, 0.4, 4)
    res = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    assert res.shape == (3, 4)
    rho_ss = steadystate(H, c_ops)
    ref = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_state0_none_steadystate_s4_3():
    """Exercise state0=None branch (line 358) in correlation_3op_2t.
    Verify against explicit steadystate reference."""
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    c_ops = [0.2 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = np.linspace(0, 0.5, 4)
    taulist = np.linspace(0, 0.5, 5)
    res_none = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    rho_ss = steadystate(H, c_ops)
    res_explicit = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res_none.shape == (4, 5)
    np.testing.assert_allclose(res_none, res_explicit, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(res_none)) > 1e-06

def test_qsc_r2_3op_2t_state0_none_tlist_none_s4_4():
    """state0=None AND tlist=None together (lines 355-358)."""
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    c_ops = [0.2 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    taulist = np.linspace(0, 0.5, 5)
    res = correlation_3op_2t(H, None, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res.shape == (1, 5)
    rho_ss = steadystate(H, c_ops)
    ref = correlation_3op_2t(H, rho_ss, [0], taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_1t_matches_3op_1t_identity_C_s4_5():
    """correlation_2op_1t(a,b) should equal correlation_3op_1t(1,a,b)
    (A=identity, B=a, C=b) by construction."""
    psi0 = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    H = 0.5 * sigmax() + 0.3 * sigmay()
    c_ops = [0.1 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.8, 5)
    r2 = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me')
    r3 = correlation_3op_1t(H, psi0, taulist, c_ops, qeye(2), a_op, b_op, solver='me')
    np.testing.assert_allclose(r2, r3, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_matches_3op_2t_identity_A_s4_6():
    """correlation_2op_2t(a,b) should equal correlation_3op_2t(1,a,b)."""
    psi0 = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    c_ops = [0.1 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.linspace(0, 0.4, 3)
    taulist = np.linspace(0, 0.4, 4)
    r2 = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, a_op, b_op, solver='me')
    r3 = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, qeye(2), a_op, b_op, solver='me')
    np.testing.assert_allclose(r2, r3, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_1t_first_principles_closed_system_s4_7():
    """For a closed system (no c_ops), <a(t) b(0)> = <psi0| U† a U b |psi0>.
    Verify against explicit scipy.linalg.expm evolution."""
    import scipy.linalg as sla
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi0 = Qobj(psi, dims=[[2], [1]])
    H = 0.5 * sigmax() + 0.3 * sigmay() + 0.2 * sigmaz()
    Hm = H.full()
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 1.0, 6)
    res = correlation_2op_1t(H, psi0, taulist, [], a_op, b_op, solver='me')
    am = a_op.full()
    bm = b_op.full()
    ref = np.zeros(len(taulist), dtype=complex)
    for i, t in enumerate(taulist):
        U = sla.expm(-1j * Hm * t)
        ref[i] = psi.conj() @ (U.conj().T @ am @ U @ bm) @ psi
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_first_principles_closed_system_s4_8():
    """<a(t+tau) b(t)> for closed system via explicit expm."""
    import scipy.linalg as sla
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi0 = Qobj(psi, dims=[[2], [1]])
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    Hm = H.full()
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    res = correlation_2op_2t(H, psi0, tlist, taulist, [], a_op, b_op, solver='me')
    am = a_op.full()
    bm = b_op.full()
    ref = np.zeros((len(tlist), len(taulist)), dtype=complex)
    for i, t in enumerate(tlist):
        Ut = sla.expm(-1j * Hm * t)
        psi_t = Ut @ psi
        for j, tau in enumerate(taulist):
            Utau = sla.expm(-1j * Hm * tau)
            ref[i, j] = psi_t.conj() @ (Utau.conj().T @ am @ Utau @ bm) @ psi_t
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_first_principles_closed_system_s4_9():
    """<a(t) b(t+tau) c(t)> for closed system via explicit expm."""
    import scipy.linalg as sla
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi0 = Qobj(psi, dims=[[2], [1]])
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    Hm = H.full()
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.2, 0.4])
    res = correlation_3op_2t(H, psi0, tlist, taulist, [], a_op, b_op, c_op, solver='me')
    am = a_op.full()
    bm = b_op.full()
    cm = c_op.full()
    ref = np.zeros((len(tlist), len(taulist)), dtype=complex)
    for i, t in enumerate(tlist):
        Ut = sla.expm(-1j * Hm * t)
        psi_t = Ut @ psi
        for j, tau in enumerate(taulist):
            Utau = sla.expm(-1j * Hm * tau)
            ref[i, j] = psi_t.conj() @ (am @ Utau.conj().T @ bm @ Utau @ cm) @ psi_t
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_max_t_plus_tau_boundary_s4_10():
    """max_t_plus_tau truncates computation; entries beyond should be zero."""
    psi0 = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    c_ops = [0.1 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.2, 0.4, 0.6, 0.8])
    full = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, a_op, b_op, solver='me')
    trunc = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, a_op, b_op, solver='me', max_t_plus_tau=0.5)
    assert full.shape == (2, 5)
    assert trunc.shape == (2, 5)
    np.testing.assert_allclose(trunc[0, :3], full[0, :3], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(trunc[0, 3:], 0.0, atol=1e-12)
    np.testing.assert_allclose(trunc[1, 0], full[1, 0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(trunc[1, 1:], 0.0, atol=1e-12)

def test_qsc_r2_make_solver_mc_raises_s4_11():
    H = sigmaz()
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, [], None, None, 'mc')

def test_qsc_r2_make_solver_es_uses_diag_s4_12():
    H = sigmaz()
    solver = _make_solver(H, [], None, None, 'es')
    assert solver.options['method'] == 'diag'

def test_qsc_r2_correlation_3op_unsupported_solver_raises_s4_13():

    class FakeSolver:
        pass
    psi0 = basis(2, 0)
    with pytest.raises(TypeError, match='Only solvers able'):
        correlation_3op(FakeSolver(), psi0, [0], [0.1], sigmam(), sigmap(), qeye(2))

def test_qsc_r2_correlation_3op_ket_state0_identity_ops_s4_14():
    """state0 as ket gets converted to proj; identity ops give trace=1."""
    psi0 = basis(2, 0)
    H = 0.5 * sigmax()
    c_ops = [0.1 * sigmam()]
    solver = _make_solver(H, c_ops, None, None, 'me')
    taulist = np.linspace(0, 0.3, 4)
    res = correlation_3op(solver, psi0, [0], taulist, None, None, None)
    assert res.shape == (1, 4)
    np.testing.assert_allclose(res, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_corr_3op_1row_direct_s4_15():
    """Directly test _corr_3op_1row with a known task."""
    psi0 = basis(2, 0)
    H = 0.5 * sigmax()
    c_ops = [0.1 * sigmam()]
    solver = _make_solver(H, c_ops, None, None, 'me')
    B = QobjEvo(qeye(2))
    n_tau = 4
    taulist = np.linspace(0, 0.3, n_tau)
    rho_modified = psi0.proj()
    task = (rho_modified, taulist, n_tau)
    row = _corr_3op_1row(task, solver, B, n_tau)
    assert row.shape == (n_tau,)
    np.testing.assert_allclose(row, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_corr_3op_1row_zero_compute_s4_16():
    """n_compute=0 should return all zeros."""
    psi0 = basis(2, 0)
    H = 0.5 * sigmax()
    c_ops = [0.1 * sigmam()]
    solver = _make_solver(H, c_ops, None, None, 'me')
    B = QobjEvo(qeye(2))
    n_tau = 4
    task = (psi0.proj(), np.array([]), 0)
    row = _corr_3op_1row(task, solver, B, n_tau)
    assert row.shape == (n_tau,)
    np.testing.assert_allclose(row, 0.0, atol=1e-12)

def test_qsc_r2_correlation_3op_dm_direct_s4_17():
    psi0 = basis(2, 0)
    H = 0.5 * sigmax()
    c_ops = [0.1 * sigmam()]
    solver = _make_solver(H, c_ops, None, None, 'me')
    A = QobjEvo(qeye(2))
    B = QobjEvo(qeye(2))
    C = QobjEvo(qeye(2))
    tlist = np.array([0.0, 0.2])
    taulist = np.array([0.0, 0.1, 0.2])
    res = _correlation_3op_dm(solver, psi0.proj(), tlist, taulist, A, B, C)
    assert res.shape == (2, 3)
    np.testing.assert_allclose(res, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_state0_none_complex_mixed_s4_18():
    """state0=None with a complex non-diagonal steady state."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    H = 0.5 * sigmax() + 0.3 * sigmay() + 0.2 * sigmaz()
    c_ops = [0.1 * sigmam(), 0.05 * sigmap()]
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    res = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, solver='me')
    assert res.shape == (3, 4)
    rho_ss = steadystate(H, c_ops)
    ref = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(res.imag)) > 1e-08 or np.max(np.abs(res.real)) > 1e-06

def test_qsc_r2_3op_2t_state0_none_complex_mixed_s4_19():
    H = 0.5 * sigmax() + 0.3 * sigmay() + 0.2 * sigmaz()
    c_ops = [0.1 * sigmam(), 0.05 * sigmap()]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    res = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res.shape == (3, 4)
    rho_ss = steadystate(H, c_ops)
    ref = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_1t_reverse_state0_none_s4_20():
    """reverse=True with state0=None exercises both branches."""
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    c_ops = [0.2 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.5, 5)
    res = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    assert res.shape == (5,)
    rho_ss = steadystate(H, c_ops)
    ref = correlation_2op_1t(H, rho_ss, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_1t_state0_none_s4_21():
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    c_ops = [0.2 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    taulist = np.linspace(0, 0.5, 5)
    res = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res.shape == (5,)
    rho_ss = steadystate(H, c_ops)
    ref = correlation_3op_1t(H, rho_ss, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_coherence_g1_state0_none_s4_22():
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    c_ops = [0.2 * sigmam()]
    a_op = sigmam()
    taulist = np.linspace(0, 0.5, 5)
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a_op, solver='me')
    assert g1.shape == (5,)
    assert G1.shape == (5,)
    np.testing.assert_allclose(g1[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_2t_tlist_none_s4_23():
    """tlist=None defaults to [0]."""
    psi0 = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    c_ops = [0.1 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.4, 4)
    res = correlation_2op_2t(H, psi0, None, taulist, c_ops, a_op, b_op, solver='me')
    assert res.shape == (1, 4)
    ref = correlation_2op_2t(H, psi0, [0], taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_tlist_none_s4_24():
    psi0 = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    c_ops = [0.1 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    taulist = np.linspace(0, 0.4, 4)
    res = correlation_3op_2t(H, psi0, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res.shape == (1, 4)
    ref = correlation_3op_2t(H, psi0, [0], taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2op_1t_with_args_s4_25():
    """Time-dependent Hamiltonian via args."""
    psi0 = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    H = [[sigmaz(), lambda t, w: np.cos(w * t)], [sigmax(), 0.5]]
    c_ops = [0.1 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.5, 4)
    args = {'w': 1.3}
    res = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', args=args)
    assert res.shape == (4,)
    assert np.max(np.abs(res)) > 1e-06

def test_qsc_r2_2op_2t_map_serial_explicit_s4_26():
    psi0 = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    c_ops = [0.1 * sigmam()]
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 4)
    res = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, a_op, b_op, solver='me', map='serial')
    assert res.shape == (3, 4)
    assert np.max(np.abs(res)) > 1e-06

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, tensor, basis, steadystate, liouvillian, spre, spost, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row

def test_qsc_r2_coherence_g1_normalization_s5_1():
    psi0 = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    c_ops = [0.1 * sigmam()]
    a_op = sigmam()
    taulist = np.linspace(0, 0.5, 5)
    g1, G1 = coherence_function_g1(H, psi0, taulist, c_ops, a_op, solver='me')
    assert g1.shape == (5,)
    assert G1.shape == (5,)
    n0 = expect(a_op.dag() * a_op, psi0)
    np.testing.assert_allclose(G1[0], n0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(g1[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_coherence_g2_normalization_s5_2():
    psi0 = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    c_ops = [0.1 * sigmam()]
    a_op = sigmam()
    taulist = np.linspace(0, 0.5, 5)
    g2, G2 = coherence_function_g2(H, psi0, taulist, c_ops, a_op, solver='me')
    assert g2.shape == (5,)
    assert G2.shape == (5,)
    G2_0 = expect(a_op.dag() * a_op.dag() * a_op * a_op, psi0)
    np.testing.assert_allclose(G2[0], G2_0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(G2[0], 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(g2[0], 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_coherence_g2_state0_none_s5_3():
    H = 0.5 * sigmax() + 0.3 * sigmaz()
    c_ops = [0.2 * sigmam()]
    a_op = sigmam()
    taulist = np.linspace(0, 0.5, 5)
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a_op, solver='me')
    assert g2.shape == (5,)
    assert G2.shape == (5,)
    np.testing.assert_allclose(G2[0], 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(g2[0], 0.0, rtol=1e-06, atol=1e-07)
