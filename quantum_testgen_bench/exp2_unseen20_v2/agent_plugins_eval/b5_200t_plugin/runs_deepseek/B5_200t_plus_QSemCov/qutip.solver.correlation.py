# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, basis, destroy, sigmax, sigmay, sigmaz, qeye, tensor, expect, liouvillian, spre, steadystate, isket
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _correlation_3op_dm, _corr_3op_1row
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.brmesolve import BRSolver
from qutip.solver.heom.bofin_solvers import HEOMSolver

def _complex_ket(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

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

def _simple_qubit_setup():
    """A 2-level system with complex Hamiltonian and a collapse operator."""
    H = 0.5 * sigmaz() + 0.3 * sigmax() + 0.2 * sigmay()
    c_ops = [0.1 * destroy(2)]
    return (H, c_ops)

def test_qsc_r1_make_solver_me_and_es_s0_1():
    H, c_ops = _simple_qubit_setup()
    s_me = _make_solver(H, c_ops, None, None, 'me')
    assert isinstance(s_me, MESolver)
    s_es = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(s_es, MESolver)
    assert s_es.options.get('method', None) == 'diag'

def test_qsc_r1_make_solver_mc_raises_s0_2():
    H, c_ops = _simple_qubit_setup()
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, c_ops, None, None, 'mc')

def test_qsc_r1_make_solver_args_forwarded_s0_3():
    H = QobjEvo([[sigmaz(), lambda t, w: w]], args={'w': 0.5})
    c_ops = [0.1 * destroy(2)]
    s = _make_solver(H, c_ops, {'w': 0.5}, None, 'me')
    assert isinstance(s, MESolver)

def test_qsc_r1_correlation_2op_1t_identity_ops_s0_4():
    """With a_op = b_op = I, correlation should be constant 1."""
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=1, d=2)
    taulist = np.linspace(0, 1.0, 5)
    I = qeye(2)
    corr = correlation_2op_1t(H, rho0, taulist, c_ops, I, I, solver='me')
    np.testing.assert_allclose(corr, np.ones_like(corr), rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_against_explicit_evolution_s0_5():
    """Compare correlation_2op_1t against explicit mesolve evolution."""
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=2, d=2)
    taulist = np.linspace(0, 0.8, 4)
    a_op = sigmaz()
    b_op = sigmax()
    corr = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    rho_mod = b_op * rho0
    res = qutip.mesolve(H, rho_mod, taulist, c_ops, e_ops=[a_op])
    np.testing.assert_allclose(corr, res.expect[0], rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_2op_1t_state0_none_uses_steadystate_s0_6():
    """state0=None should use steadystate."""
    H, c_ops = _simple_qubit_setup()
    taulist = np.linspace(0, 0.5, 3)
    a_op = sigmaz()
    b_op = sigmax()
    corr = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op, solver='me')
    ss = steadystate(H, c_ops)
    corr_ref = correlation_2op_1t(H, ss, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(corr, corr_ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_2op_1t_ket_state0_s0_7():
    """state0 as ket should be converted to density matrix."""
    H, c_ops = _simple_qubit_setup()
    psi = _complex_ket(seed=4, d=2)
    taulist = np.linspace(0, 0.5, 3)
    a_op = sigmaz()
    b_op = sigmax()
    corr_ket = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op, solver='me')
    corr_dm = correlation_2op_1t(H, psi.proj(), taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(corr_ket, corr_dm, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_2op_2t_shape_and_values_s0_8():
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=5, d=2)
    tlist = np.linspace(0, 0.4, 3)
    taulist = np.linspace(0, 0.4, 3)
    a_op = sigmaz()
    b_op = sigmax()
    corr = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me')
    assert corr.shape == (len(tlist), len(taulist))
    res_t = qutip.mesolve(H, rho0, tlist, c_ops)
    for i, t in enumerate(tlist):
        rho_t = res_t.states[i]
        rho_mod = b_op * rho_t
        res_tau = qutip.mesolve(H, rho_mod, taulist + t, c_ops, e_ops=[a_op])
        np.testing.assert_allclose(corr[i], res_tau.expect[0], rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_2op_2t_tlist_none_s0_9():
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=6, d=2)
    taulist = np.linspace(0, 0.4, 3)
    a_op = sigmaz()
    b_op = sigmax()
    corr = correlation_2op_2t(H, rho0, None, taulist, c_ops, a_op, b_op, solver='me')
    assert corr.shape == (1, len(taulist))
    corr_ref = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(corr[0], corr_ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_2op_2t_max_t_plus_tau_s0_10():
    """max_t_plus_tau should zero out entries beyond the cutoff."""
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=8, d=2)
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.2, 0.4, 0.6])
    a_op = sigmaz()
    b_op = sigmax()
    corr = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me', max_t_plus_tau=0.7)
    assert corr[1, 2] == 0
    assert corr[1, 3] == 0
    assert corr[0, 3] != 0

def test_qsc_r1_correlation_3op_1t_identity_s0_11():
    """With all ops = I, correlation should be 1."""
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=9, d=2)
    taulist = np.linspace(0, 0.5, 4)
    I = qeye(2)
    corr = correlation_3op_1t(H, rho0, taulist, c_ops, I, I, I, solver='me')
    np.testing.assert_allclose(corr, np.ones_like(corr), rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_1t_state0_none_s0_12():
    H, c_ops = _simple_qubit_setup()
    taulist = np.linspace(0, 0.4, 3)
    a_op = sigmaz()
    b_op = sigmax()
    c_op = sigmay()
    corr = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    ss = steadystate(H, c_ops)
    corr_ref = correlation_3op_1t(H, ss, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(corr, corr_ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_3op_2t_tlist_none_s0_13():
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=12, d=2)
    taulist = np.linspace(0, 0.3, 3)
    a_op = sigmaz()
    b_op = sigmax()
    c_op = sigmay()
    corr = correlation_3op_2t(H, rho0, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert corr.shape == (1, len(taulist))
    corr_ref = correlation_3op_1t(H, rho0, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(corr[0], corr_ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_3op_2t_max_t_plus_tau_s0_14():
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=13, d=2)
    tlist = np.array([0.0, 0.4])
    taulist = np.array([0.0, 0.2, 0.4, 0.6])
    a_op = sigmaz()
    b_op = sigmax()
    c_op = sigmay()
    corr = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me', max_t_plus_tau=0.5)
    assert corr[1, 1] == 0
    assert corr[1, 2] == 0
    assert corr[1, 3] == 0

def test_qsc_r1_correlation_3op_with_mesolver_s0_15():
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=14, d=2)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    tlist = np.linspace(0, 0.3, 2)
    taulist = np.linspace(0, 0.3, 2)
    A = sigmaz()
    B = sigmax()
    C = sigmay()
    corr = correlation_3op(solver, rho0, tlist, taulist, A, B, C)
    assert corr.shape == (len(tlist), len(taulist))
    corr_hl = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, A, B, C, solver='me')
    np.testing.assert_allclose(corr, corr_hl, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_3op_none_ops_identity_s0_16():
    """A=None, B=None, C=None should be treated as identity."""
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=15, d=2)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    tlist = np.array([0.0])
    taulist = np.linspace(0, 0.3, 3)
    corr = correlation_3op(solver, rho0, tlist, taulist, None, None, None)
    np.testing.assert_allclose(corr, np.ones_like(corr), rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_ket_state0_s0_17():
    H, c_ops = _simple_qubit_setup()
    psi = _complex_ket(seed=16, d=2)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    tlist = np.array([0.0])
    taulist = np.linspace(0, 0.3, 3)
    A = sigmaz()
    B = sigmax()
    C = sigmay()
    corr_ket = correlation_3op(solver, psi, tlist, taulist, A, B, C)
    corr_dm = correlation_3op(solver, psi.proj(), tlist, taulist, A, B, C)
    np.testing.assert_allclose(corr_ket, corr_dm, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_3op_mcsolver_raises_s0_18():
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=17, d=2)
    solver = MCSolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    with pytest.raises(TypeError, match='Monte Carlo'):
        correlation_3op(solver, rho0, [0], [0], sigmaz(), sigmax(), sigmay())

def test_qsc_r1_correlation_3op_unsupported_solver_raises_s0_19():
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=19, d=2)
    with pytest.raises(TypeError, match='Only solvers'):
        correlation_3op(object(), rho0, [0], [0], sigmaz(), sigmax(), sigmay())

def test_qsc_r1_coherence_g1_identity_operator_s0_20():
    """With a_op = I, g1 should be 1 everywhere."""
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=21, d=2)
    taulist = np.linspace(0, 0.5, 4)
    I = qeye(2)
    g1, G1 = coherence_function_g1(H, rho0, taulist, c_ops, I, solver='me')
    np.testing.assert_allclose(g1, np.ones_like(g1), rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(G1, np.ones_like(G1), rtol=1e-05, atol=1e-06)

def test_qsc_r1_coherence_g1_state0_none_s0_21():
    H, c_ops = _simple_qubit_setup()
    taulist = np.linspace(0, 0.4, 3)
    a_op = destroy(2)
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a_op, solver='me')
    ss = steadystate(H, c_ops)
    g1_ref, G1_ref = coherence_function_g1(H, ss, taulist, c_ops, a_op, solver='me')
    np.testing.assert_allclose(g1, g1_ref, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(G1, G1_ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_coherence_g2_identity_operator_s0_22():
    """With a_op = I, g2 should be 1 everywhere."""
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=23, d=2)
    taulist = np.linspace(0, 0.5, 4)
    I = qeye(2)
    g2, G2 = coherence_function_g2(H, rho0, taulist, c_ops, I, solver='me')
    np.testing.assert_allclose(g2, np.ones_like(g2), rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(G2, np.ones_like(G2), rtol=1e-05, atol=1e-06)

def test_qsc_r1_coherence_g2_state0_none_s0_23():
    H, c_ops = _simple_qubit_setup()
    taulist = np.linspace(0, 0.4, 3)
    a_op = destroy(2)
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a_op, solver='me')
    ss = steadystate(H, c_ops)
    g2_ref, G2_ref = coherence_function_g2(H, ss, taulist, c_ops, a_op, solver='me')
    np.testing.assert_allclose(g2, g2_ref, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(G2, G2_ref, rtol=1e-05, atol=1e-06)

def test_qsc_r1_corr_3op_1row_direct_s0_24():
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=25, d=2)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    B = QobjEvo(sigmax())
    n_tau = 3
    taulist = np.linspace(0, 0.3, n_tau)
    task_data = (rho0, taulist, n_tau)
    row = _corr_3op_1row(task_data, solver, B, n_tau)
    assert row.shape == (n_tau,)
    res = qutip.mesolve(H, rho0, taulist, c_ops, e_ops=[sigmax()])
    np.testing.assert_allclose(row, res.expect[0], rtol=1e-05, atol=1e-06)

def test_qsc_r1_corr_3op_1row_n_compute_zero_s0_25():
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=26, d=2)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    B = QobjEvo(sigmax())
    n_tau = 3
    task_data = (rho0, np.array([]), 0)
    row = _corr_3op_1row(task_data, solver, B, n_tau)
    assert row.shape == (n_tau,)
    np.testing.assert_allclose(row, np.zeros(n_tau), atol=1e-12)

def test_qsc_r1_correlation_3op_dm_direct_s0_26():
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=27, d=2)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    tlist = np.linspace(0, 0.3, 2)
    taulist = np.linspace(0, 0.3, 2)
    A = QobjEvo(sigmaz())
    B = QobjEvo(sigmax())
    C = QobjEvo(sigmay())
    corr = _correlation_3op_dm(solver, rho0, tlist, taulist, A, B, C)
    assert corr.shape == (len(tlist), len(taulist))
    corr_hl = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, sigmaz(), sigmax(), sigmay(), solver='me')
    np.testing.assert_allclose(corr, corr_hl, rtol=1e-05, atol=1e-06)

def test_qsc_r1_complex_hamiltonian_non_commuting_ops_s0_27():
    """Use a complex Hamiltonian and non-commuting complex operators."""
    rng = np.random.default_rng(42)
    d = 2
    H_mat = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H_mat = 0.5 * (H_mat + H_mat.conj().T)
    H = Qobj(H_mat, dims=[[d], [d]])
    c_ops = [0.1 * destroy(2)]
    rho0 = _complex_rho(seed=28, d=d)
    a_op = _complex_op(seed=29, d=d)
    b_op = _complex_op(seed=30, d=d)
    assert np.linalg.norm((a_op * b_op - b_op * a_op).full()) > 1e-06
    taulist = np.linspace(0, 0.4, 3)
    corr = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    rho_mod = b_op * rho0
    res = qutip.mesolve(H, rho_mod, taulist, c_ops, e_ops=[a_op])
    np.testing.assert_allclose(corr, res.expect[0], rtol=1e-05, atol=1e-06)

def test_qsc_r1_complex_phase_ket_state0_s0_28():
    """Use a complex-phase statevector as state0."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi_q = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    H, c_ops = _simple_qubit_setup()
    taulist = np.linspace(0, 0.4, 3)
    a_op = sigmaz()
    b_op = sigmax()
    corr = correlation_2op_1t(H, psi_q, taulist, c_ops, a_op, b_op, solver='me')
    rho_mod = b_op * psi_q.proj()
    res = qutip.mesolve(H, rho_mod, taulist, c_ops, e_ops=[a_op])
    np.testing.assert_allclose(corr, res.expect[0], rtol=1e-05, atol=1e-06)

def test_qsc_r1_three_level_system_s0_29():
    """Test correlation on a 3-level system with complex operators."""
    d = 3
    rng = np.random.default_rng(43)
    H_mat = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H_mat = 0.5 * (H_mat + H_mat.conj().T)
    H = Qobj(H_mat, dims=[[d], [d]])
    c_ops = [0.1 * destroy(d)]
    rho0 = _complex_rho(seed=31, d=d)
    a_op = _complex_op(seed=32, d=d)
    b_op = _complex_op(seed=33, d=d)
    taulist = np.linspace(0, 0.3, 3)
    corr = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    rho_mod = b_op * rho0
    res = qutip.mesolve(H, rho_mod, taulist, c_ops, e_ops=[a_op])
    np.testing.assert_allclose(corr, res.expect[0], rtol=1e-05, atol=1e-06)

def test_qsc_r1_two_qubit_entangled_state_s0_30():
    """Test correlation on a 2-qubit entangled state."""
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    psi_q = Qobj(psi.reshape(-1, 1), dims=[[2, 2], [1, 1]])
    H = 0.5 * tensor(sigmaz(), qeye(2)) + 0.3 * tensor(sigmax(), sigmax())
    c_ops = [0.1 * tensor(destroy(2), qeye(2))]
    a_op = tensor(sigmaz(), sigmax())
    b_op = tensor(sigmax(), sigmay())
    taulist = np.linspace(0, 0.3, 3)
    corr = correlation_2op_1t(H, psi_q, taulist, c_ops, a_op, b_op, solver='me')
    rho_mod = b_op * psi_q.proj()
    res = qutip.mesolve(H, rho_mod, taulist, c_ops, e_ops=[a_op])
    np.testing.assert_allclose(corr, res.expect[0], rtol=1e-05, atol=1e-06)

def test_qsc_r1_es_solver_matches_me_s0_31():
    """The 'es' solver (diag method) should match 'me' for a small system."""
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=34, d=2)
    taulist = np.linspace(0, 0.4, 3)
    a_op = sigmaz()
    b_op = sigmax()
    corr_me = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    corr_es = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='es')
    np.testing.assert_allclose(corr_me, corr_es, rtol=1e-05, atol=1e-06)

def test_qsc_r1_options_restored_after_correlation_s0_32():
    """Solver options should be restored after correlation_3op."""
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=35, d=2)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    old_opts = solver.options.copy()
    tlist = np.array([0.0])
    taulist = np.linspace(0, 0.3, 3)
    correlation_3op(solver, rho0, tlist, taulist, sigmaz(), sigmax(), sigmay())
    assert solver.options == old_opts

def test_qsc_r1_time_dependent_hamiltonian_args_s0_33():
    """Test correlation with a time-dependent Hamiltonian and args."""
    H = QobjEvo([[sigmaz(), lambda t, w: w]], args={'w': 0.5})
    c_ops = [0.1 * destroy(2)]
    rho0 = _complex_rho(seed=36, d=2)
    taulist = np.linspace(0, 0.4, 3)
    a_op = sigmaz()
    b_op = sigmax()
    corr = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me', args={'w': 0.5})
    rho_mod = b_op * rho0
    res = qutip.mesolve(H, rho_mod, taulist, c_ops, e_ops=[a_op], args={'w': 0.5})
    np.testing.assert_allclose(corr, res.expect[0], rtol=1e-05, atol=1e-06)

def test_qsc_r1_single_tau_point_s0_34():
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=37, d=2)
    taulist = np.array([0.0])
    a_op = sigmaz()
    b_op = sigmax()
    corr = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    assert corr.shape == (1,)
    expected = expect(rho0, a_op * b_op)
    np.testing.assert_allclose(corr[0], expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_tau_zero_3op_s0_35():
    """At tau=0, 3op correlation should equal Tr(a b rho0 c)."""
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=38, d=2)
    taulist = np.array([0.0])
    a_op = sigmaz()
    b_op = sigmax()
    c_op = sigmay()
    corr = correlation_3op_1t(H, rho0, taulist, c_ops, a_op, b_op, c_op, solver='me')
    expected = expect(rho0, a_op * b_op * c_op)
    np.testing.assert_allclose(corr[0], expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_taulist_as_list_s0_36():
    """taulist passed as a Python list should work."""
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=39, d=2)
    taulist = [0.0, 0.2, 0.4]
    a_op = sigmaz()
    b_op = sigmax()
    corr = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    assert corr.shape == (3,)
    corr_arr = correlation_2op_1t(H, rho0, np.array(taulist), c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(corr, corr_arr, rtol=1e-05, atol=1e-06)

def test_qsc_r1_2op_2t_map_serial_s0_37():
    """Explicitly pass map='serial'."""
    H, c_ops = _simple_qubit_setup()
    rho0 = _complex_rho(seed=40, d=2)
    tlist = np.linspace(0, 0.3, 2)
    taulist = np.linspace(0, 0.3, 2)
    a_op = sigmaz()
    b_op = sigmax()
    corr = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me', map='serial')
    corr_default = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(corr, corr_default, rtol=1e-05, atol=1e-06)

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, basis, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver
from qutip.solver.mesolve import MESolver

def _complex_herm_operator(seed=42, d=2):
    """Generic complex Hermitian operator (non-diagonal, non-real)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def _complex_dm(seed=7, d=2):
    """Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_ket_s1(seed=3, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _damped_qubit_setup():
    """Small damped qubit: H = 0.5*sigma_z, c_ops = [sqrt(0.3)*sigma_minus]."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.3) * destroy(2)]
    return (H, c_ops)

def test_qsc_r2_correlation_2op_1t_reverse_branch_s1_1():
    """Exercise the reverse=True branch of correlation_2op_1t (line 127)."""
    H, c_ops = _damped_qubit_setup()
    rho0 = _complex_dm(seed=11, d=2)
    a_op = sigmaz()
    b_op = sigmax()
    taulist = np.linspace(0, 1.0, 5)
    corr_rev = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    assert corr_rev.shape == (5,)
    assert np.all(np.isfinite(corr_rev))
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, [0], taulist, a_op, b_op, 1)[0]
    np.testing.assert_allclose(corr_rev, ref, rtol=1e-06, atol=1e-07)
    expected_tau0 = (b_op * rho0 * a_op).tr()
    np.testing.assert_allclose(corr_rev[0], expected_tau0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_2op_1t_forward_vs_reverse_adjoint_s1_2():
    """Forward and reverse correlations are related by complex conjugation
    when a_op, b_op are Hermitian and the dynamics is Hermiticity-preserving."""
    H, c_ops = _damped_qubit_setup()
    rho0 = _complex_dm(seed=13, d=2)
    a_op = sigmax()
    b_op = sigmay()
    taulist = np.linspace(0, 0.8, 4)
    fwd = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, reverse=False)
    rev = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, reverse=True)
    assert fwd.shape == rev.shape == (4,)
    assert np.all(np.isfinite(fwd)) and np.all(np.isfinite(rev))
    expected0 = (b_op * rho0 * a_op).tr()
    np.testing.assert_allclose(fwd[0], expected0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rev[0], expected0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_2op_2t_state0_none_steadystate_s1_3():
    """Exercise state0=None branch of correlation_2op_2t (line 210)."""
    H, c_ops = _damped_qubit_setup()
    a_op = sigmaz()
    b_op = sigmax()
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 0.5, 3)
    corr = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, solver='me')
    assert corr.shape == (3, 3)
    assert np.all(np.isfinite(corr))
    from qutip.solver.steadystate import steadystate
    rho_ss = steadystate(H, c_ops)
    corr_ref = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(corr, corr_ref, rtol=1e-06, atol=1e-07)
    expected00 = (b_op * rho_ss * a_op).tr()
    np.testing.assert_allclose(corr[0, 0], expected00, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_2op_2t_reverse_branch_s1_4():
    """Exercise reverse=True branch of correlation_2op_2t (line 213)."""
    H, c_ops = _damped_qubit_setup()
    rho0 = _complex_dm(seed=17, d=2)
    a_op = sigmaz()
    b_op = sigmax()
    tlist = np.linspace(0, 0.4, 3)
    taulist = np.linspace(0, 0.4, 3)
    corr_rev = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    assert corr_rev.shape == (3, 3)
    assert np.all(np.isfinite(corr_rev))
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, tlist, taulist, a_op, b_op, 1)
    np.testing.assert_allclose(corr_rev, ref, rtol=1e-06, atol=1e-07)
    expected00 = (b_op * rho0 * a_op).tr()
    np.testing.assert_allclose(corr_rev[0, 0], expected00, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_2op_2t_tlist_none_s1_5():
    """tlist=None defaults to [0] (line 207-208)."""
    H, c_ops = _damped_qubit_setup()
    rho0 = _complex_dm(seed=19, d=2)
    a_op = sigmaz()
    b_op = sigmax()
    taulist = np.linspace(0, 0.5, 4)
    corr = correlation_2op_2t(H, rho0, None, taulist, c_ops, a_op, b_op, solver='me')
    assert corr.shape == (1, 4)
    assert np.all(np.isfinite(corr))
    corr_explicit = correlation_2op_2t(H, rho0, [0], taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(corr, corr_explicit, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_3op_2t_state0_none_steadystate_s1_6():
    """Exercise state0=None branch of correlation_3op_2t (line 358)."""
    H, c_ops = _damped_qubit_setup()
    a_op = sigmaz()
    b_op = sigmax()
    c_op = sigmay()
    tlist = np.linspace(0, 0.4, 3)
    taulist = np.linspace(0, 0.4, 3)
    corr = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert corr.shape == (3, 3)
    assert np.all(np.isfinite(corr))
    from qutip.solver.steadystate import steadystate
    rho_ss = steadystate(H, c_ops)
    corr_ref = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(corr, corr_ref, rtol=1e-06, atol=1e-07)
    expected00 = (b_op * c_op * rho_ss * a_op).tr()
    np.testing.assert_allclose(corr[0, 0], expected00, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_3op_2t_tlist_none_s1_7():
    """tlist=None defaults to [0] for correlation_3op_2t."""
    H, c_ops = _damped_qubit_setup()
    rho0 = _complex_dm(seed=23, d=2)
    a_op = sigmaz()
    b_op = sigmax()
    c_op = sigmay()
    taulist = np.linspace(0, 0.5, 4)
    corr = correlation_3op_2t(H, rho0, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert corr.shape == (1, 4)
    assert np.all(np.isfinite(corr))
    corr_explicit = correlation_3op_2t(H, rho0, [0], taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(corr, corr_explicit, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_3op_1t_state0_none_s1_8():
    """Exercise state0=None branch of correlation_3op_1t."""
    H, c_ops = _damped_qubit_setup()
    a_op = sigmaz()
    b_op = sigmax()
    c_op = sigmay()
    taulist = np.linspace(0, 0.5, 4)
    corr = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert corr.shape == (4,)
    assert np.all(np.isfinite(corr))
    from qutip.solver.steadystate import steadystate
    rho_ss = steadystate(H, c_ops)
    corr_ref = correlation_3op_1t(H, rho_ss, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(corr, corr_ref, rtol=1e-06, atol=1e-07)
    expected0 = (b_op * c_op * rho_ss * a_op).tr()
    np.testing.assert_allclose(corr[0], expected0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_2op_1t_matches_3op_1t_identity_s1_9():
    """correlation_2op_1t(a,b) == correlation_3op_1t(1,a,b) for forward."""
    H, c_ops = _damped_qubit_setup()
    rho0 = _complex_dm(seed=29, d=2)
    a_op = sigmaz()
    b_op = sigmax()
    taulist = np.linspace(0, 0.6, 5)
    c2 = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, reverse=False)
    c3 = correlation_3op_1t(H, rho0, taulist, c_ops, 1, a_op, b_op)
    np.testing.assert_allclose(c2, c3, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_2op_2t_matches_3op_2t_identity_s1_10():
    """correlation_2op_2t(a,b) == correlation_3op_2t(1,a,b) for forward."""
    H, c_ops = _damped_qubit_setup()
    rho0 = _complex_dm(seed=31, d=2)
    a_op = sigmaz()
    b_op = sigmax()
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.3, 3)
    c2 = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op)
    c3 = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, 1, a_op, b_op)
    np.testing.assert_allclose(c2, c3, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_2op_2t_max_t_plus_tau_s1_11():
    """max_t_plus_tau truncates computation; entries beyond are zero."""
    H, c_ops = _damped_qubit_setup()
    rho0 = _complex_dm(seed=37, d=2)
    a_op = sigmaz()
    b_op = sigmax()
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.2, 0.4, 0.6, 0.8])
    corr_full = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op)
    corr_trunc = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, max_t_plus_tau=0.5)
    assert corr_trunc.shape == corr_full.shape
    np.testing.assert_allclose(corr_trunc[0, :3], corr_full[0, :3], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(corr_trunc[0, 3:], 0.0, atol=1e-12)
    np.testing.assert_allclose(corr_trunc[1, 0], corr_full[1, 0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(corr_trunc[1, 1:], 0.0, atol=1e-12)

def test_qsc_r2_correlation_2op_1t_ket_state0_complex_phase_s1_12():
    """Ket state0 is converted via proj(); verify against explicit density matrix."""
    H, c_ops = _damped_qubit_setup()
    psi = _complex_ket_s1(seed=41, d=2)
    rho0 = psi.proj()
    a_op = sigmaz()
    b_op = sigmax()
    taulist = np.linspace(0, 0.5, 4)
    corr_ket = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op)
    corr_dm = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(corr_ket, corr_dm, rtol=1e-06, atol=1e-07)
    expected0 = (b_op * rho0 * a_op).tr()
    np.testing.assert_allclose(corr_ket[0], expected0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_2op_1t_es_solver_s1_13():
    """solver='es' uses diagonalization method; compare with 'me'."""
    H, c_ops = _damped_qubit_setup()
    rho0 = _complex_dm(seed=43, d=2)
    a_op = sigmaz()
    b_op = sigmax()
    taulist = np.linspace(0, 0.5, 4)
    corr_me = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    corr_es = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='es')
    np.testing.assert_allclose(corr_me, corr_es, rtol=1e-05, atol=1e-06)

def test_qsc_r2_make_solver_mc_raises_s1_14():
    """solver='mc' raises ValueError (MC support removed)."""
    H, c_ops = _damped_qubit_setup()
    with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
        _make_solver(H, c_ops, None, None, 'mc')

def test_qsc_r2_correlation_3op_unsupported_solver_raises_s1_15():
    """correlation_3op raises TypeError for unsupported solver objects."""
    rho0 = _complex_dm(seed=47, d=2)
    taulist = np.linspace(0, 0.3, 3)

    class _DummySolver:
        pass
    with pytest.raises(TypeError, match='Only solvers able to evolve density matrices'):
        correlation_3op(_DummySolver(), rho0, [0], taulist, sigmaz(), sigmax(), sigmay())

def test_qsc_r2_correlation_2op_1t_noncommuting_complex_phase_s1_16():
    """Non-commuting pair (X vs Y+0.5Z) with complex-phase statevector."""
    H = 0.3 * sigmax() + 0.2 * sigmay() + 0.1 * sigmaz()
    c_ops = [np.sqrt(0.1) * destroy(2)]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state0 = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    a_op = sigmax()
    b_op = sigmay() + 0.5 * sigmaz()
    comm = a_op * b_op - b_op * a_op
    assert np.linalg.norm(comm.full()) > 1e-06
    taulist = np.linspace(0, 0.5, 4)
    corr = correlation_2op_1t(H, state0, taulist, c_ops, a_op, b_op)
    assert corr.shape == (4,)
    assert np.all(np.isfinite(corr))
    rho0 = state0.proj()
    expected0 = (b_op * rho0 * a_op).tr()
    np.testing.assert_allclose(corr[0], expected0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_2op_2t_three_level_s1_17():
    """d=3 complex mixed state with non-diagonal operators."""
    d = 3
    H = _complex_herm_operator(seed=53, d=d)
    rho0 = _complex_dm(seed=59, d=d)
    a_op = _complex_herm_operator(seed=61, d=d)
    b_op = _complex_herm_operator(seed=67, d=d)
    c_ops = [np.sqrt(0.05) * Qobj(np.random.default_rng(71).normal(size=(d, d)) + 1j * np.random.default_rng(73).normal(size=(d, d)), dims=[[d], [d]])]
    tlist = np.linspace(0, 0.2, 2)
    taulist = np.linspace(0, 0.2, 2)
    corr = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op)
    assert corr.shape == (2, 2)
    assert np.all(np.isfinite(corr))
    expected00 = (b_op * rho0 * a_op).tr()
    np.testing.assert_allclose(corr[0, 0], expected00, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_3op_ket_and_none_operators_s1_18():
    """correlation_3op accepts ket state0 and None operators (identity)."""
    H, c_ops = _damped_qubit_setup()
    psi = _complex_ket_s1(seed=79, d=2)
    taulist = np.linspace(0, 0.4, 3)
    solver = _make_solver(H, c_ops, None, None, 'me')
    corr = correlation_3op(solver, psi, [0], taulist, None, None, None)
    assert corr.shape == (1, 3)
    np.testing.assert_allclose(corr, 1.0, rtol=1e-06, atol=1e-07)
    corr_z = correlation_3op(solver, psi, [0], taulist, 1, sigmaz(), 1)
    assert corr_z.shape == (1, 3)
    expected0 = expect(psi.proj(), sigmaz())
    np.testing.assert_allclose(corr_z[0, 0], expected0, rtol=1e-06, atol=1e-07)
