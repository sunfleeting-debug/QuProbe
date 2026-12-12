# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmam, sigmap, sigmax, sigmaz, qeye, destroy, num, tensor, basis, coherent, thermal_dm, fock_dm
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2

@pytest.fixture
def two_level():
    """Simple two-level system: H = 0, collapse operator sigmam."""
    H = 0 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    return (H, c_ops)

@pytest.fixture
def harmonic():
    """Damped harmonic oscillator."""
    N = 5
    a = destroy(N)
    H = 2 * np.pi * a.dag() * a
    c_ops = [0.1 * a]
    return (H, c_ops, a)

def test_correlation_2op_1t_basic_s0_1_s0_1_s0_1(two_level):
    H, c_ops = two_level
    taulist = np.linspace(0, 1, 11)
    state0 = fock_dm(2, 1)
    corr = correlation_2op_1t(H, state0, taulist, c_ops, sigmap(), sigmam())
    assert isinstance(corr, np.ndarray)
    assert corr.shape == (11,)
    assert np.iscomplexobj(corr)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_1t_reverse_s0_2_s0_2_s0_2(two_level):
    H, c_ops = two_level
    taulist = np.linspace(0, 1, 6)
    state0 = fock_dm(2, 1)
    corr_fwd = correlation_2op_1t(H, state0, taulist, c_ops, sigmap(), sigmam(), reverse=False)
    corr_rev = correlation_2op_1t(H, state0, taulist, c_ops, sigmap(), sigmam(), reverse=True)
    assert corr_fwd.shape == corr_rev.shape == (6,)
    assert np.all(np.isfinite(corr_fwd))
    assert np.all(np.isfinite(corr_rev))

def test_correlation_2op_1t_steadystate_default_s0_3_s0_3_s0_3(two_level):
    H, c_ops = two_level
    taulist = np.linspace(0, 1, 5)
    corr = correlation_2op_1t(H, None, taulist, c_ops, sigmap(), sigmam())
    assert corr.shape == (5,)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_1t_identity_ops_s0_4_s0_4_s0_4(two_level):
    """With a=b=identity, correlation should be constant 1."""
    H, c_ops = two_level
    taulist = np.linspace(0, 1, 5)
    state0 = fock_dm(2, 1)
    corr = correlation_2op_1t(H, state0, taulist, c_ops, qeye(2), qeye(2))
    assert np.allclose(corr, 1.0)

def test_correlation_2op_2t_basic_s0_5_s0_5_s0_5(two_level):
    H, c_ops = two_level
    tlist = np.linspace(0, 1, 4)
    taulist = np.linspace(0, 1, 5)
    state0 = fock_dm(2, 1)
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmam())
    assert corr.shape == (4, 5)
    assert np.iscomplexobj(corr)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_2t_tlist_none_s0_6_s0_6_s0_6(two_level):
    H, c_ops = two_level
    taulist = np.linspace(0, 1, 5)
    state0 = fock_dm(2, 1)
    corr = correlation_2op_2t(H, state0, None, taulist, c_ops, sigmap(), sigmam())
    assert corr.shape == (1, 5)

def test_correlation_2op_2t_max_t_plus_tau_s0_7_s0_7_s0_7(two_level):
    H, c_ops = two_level
    tlist = np.linspace(0, 1, 4)
    taulist = np.linspace(0, 1, 5)
    state0 = fock_dm(2, 1)
    corr = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmam(), max_t_plus_tau=0.5)
    assert corr.shape == (4, 5)
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > 0.5:
                assert corr[i, j] == 0

def test_correlation_3op_1t_basic_s0_8_s0_8_s0_8(two_level):
    H, c_ops = two_level
    taulist = np.linspace(0, 1, 6)
    state0 = fock_dm(2, 1)
    corr = correlation_3op_1t(H, state0, taulist, c_ops, sigmap(), sigmam(), sigmam())
    assert corr.shape == (6,)
    assert np.iscomplexobj(corr)
    assert np.all(np.isfinite(corr))

def test_correlation_3op_1t_identity_s0_9_s0_9_s0_9(two_level):
    H, c_ops = two_level
    taulist = np.linspace(0, 1, 5)
    state0 = fock_dm(2, 1)
    corr = correlation_3op_1t(H, state0, taulist, c_ops, qeye(2), qeye(2), qeye(2))
    assert np.allclose(corr, 1.0)

def test_correlation_3op_2t_basic_s0_10_s0_10_s0_10(two_level):
    H, c_ops = two_level
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 4)
    state0 = fock_dm(2, 1)
    corr = correlation_3op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmam(), sigmam())
    assert corr.shape == (3, 4)
    assert np.iscomplexobj(corr)
    assert np.all(np.isfinite(corr))

def test_correlation_3op_2t_tlist_none_s0_11_s0_11_s0_11(two_level):
    H, c_ops = two_level
    taulist = np.linspace(0, 1, 4)
    state0 = fock_dm(2, 1)
    corr = correlation_3op_2t(H, state0, None, taulist, c_ops, sigmap(), sigmam(), sigmam())
    assert corr.shape == (1, 4)

def test_coherence_function_g1_basic_s0_12_s0_12_s0_12(harmonic):
    H, c_ops, a = harmonic
    taulist = np.linspace(0, 1, 6)
    state0 = coherent(5, 1.0)
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a)
    assert g1.shape == (6,)
    assert G1.shape == (6,)
    assert np.all(np.isfinite(g1))
    assert np.all(np.isfinite(G1))
    assert np.isclose(g1[0], 1.0, atol=1e-06)

def test_coherence_function_g1_steadystate_s0_13_s0_13_s0_13(harmonic):
    H, c_ops, a = harmonic
    taulist = np.linspace(0, 1, 5)
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a)
    assert g1.shape == (5,)
    assert G1.shape == (5,)
    assert np.all(np.isfinite(G1))

def test_coherence_function_g2_basic_s0_14_s0_14_s0_14(harmonic):
    H, c_ops, a = harmonic
    taulist = np.linspace(0, 1, 6)
    state0 = coherent(5, 1.0)
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a)
    assert g2.shape == (6,)
    assert G2.shape == (6,)
    assert np.all(np.isfinite(g2))
    assert np.all(np.isfinite(G2))
    assert np.isclose(g2[0], 1.0, atol=0.05)

def test_correlation_2op_1t_es_solver_s0_15_s0_15_s0_15(two_level):
    H, c_ops = two_level
    taulist = np.linspace(0, 1, 5)
    state0 = fock_dm(2, 1)
    corr = correlation_2op_1t(H, state0, taulist, c_ops, sigmap(), sigmam(), solver='es')
    assert corr.shape == (5,)
    assert np.all(np.isfinite(corr))

def test_correlation_2op_1t_mc_solver_raises_s0_16_s0_16_s0_16(two_level):
    H, c_ops = two_level
    taulist = np.linspace(0, 1, 5)
    state0 = fock_dm(2, 1)
    with pytest.raises(ValueError):
        correlation_2op_1t(H, state0, taulist, c_ops, sigmap(), sigmam(), solver='mc')

def test_correlation_2op_1t_matches_2op_2t_s0_17_s0_17_s0_17(two_level):
    """correlation_2op_1t should equal correlation_2op_2t at t=0."""
    H, c_ops = two_level
    taulist = np.linspace(0, 1, 5)
    state0 = fock_dm(2, 1)
    corr_1t = correlation_2op_1t(H, state0, taulist, c_ops, sigmap(), sigmam())
    corr_2t = correlation_2op_2t(H, state0, [0], taulist, c_ops, sigmap(), sigmam())
    assert np.allclose(corr_1t, corr_2t[0])

def test_correlation_3op_1t_matches_3op_2t_s0_18_s0_18_s0_18(two_level):
    H, c_ops = two_level
    taulist = np.linspace(0, 1, 5)
    state0 = fock_dm(2, 1)
    corr_1t = correlation_3op_1t(H, state0, taulist, c_ops, sigmap(), sigmam(), sigmam())
    corr_2t = correlation_3op_2t(H, state0, [0], taulist, c_ops, sigmap(), sigmam(), sigmam())
    assert np.allclose(corr_1t, corr_2t[0])

def test_correlation_2op_1t_ket_state_s0_19_s0_19_s0_19(two_level):
    """Passing a ket state should work (converted to density matrix)."""
    H, c_ops = two_level
    taulist = np.linspace(0, 1, 5)
    state0 = basis(2, 1)
    corr = correlation_2op_1t(H, state0, taulist, c_ops, sigmap(), sigmam())
    assert corr.shape == (5,)
    assert np.all(np.isfinite(corr))
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, basis, destroy, qeye, sigmam, sigmax, sigmaz, tensor, steadystate, expect, liouvillian
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.brmesolve import BRSolver
from qutip.solver.heom.bofin_solvers import HEOMSolver
from qutip.solver.heom.bofin_baths import DrudeLorentzBath

@pytest.fixture
def two_level_s1():
    """Simple two-level system: H = 0, collapse operator sigma-."""
    H = 0 * qeye(2)
    psi0 = basis(2, 1)
    sm = sigmam()
    return (H, psi0, sm)

@pytest.fixture
def harmonic_s1():
    """Damped harmonic oscillator."""
    N = 4
    a = destroy(N)
    H = 2 * np.pi * a.dag() * a
    psi0 = basis(N, 2)
    c_ops = [0.1 * a]
    return (H, psi0, a, c_ops)

def test_make_solver_me_returns_mesolver_s1_1_s0_20_s0_20(two_level_s1):
    H, _, sm = two_level_s1
    solver = _make_solver(H, [sm], None, None, 'me')
    assert isinstance(solver, MESolver)

def test_make_solver_es_uses_diag_method_s1_2_s0_21_s0_21(two_level_s1):
    H, _, sm = two_level_s1
    solver = _make_solver(H, [sm], None, None, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'

def test_make_solver_mc_raises_s1_3_s0_22_s0_22(two_level_s1):
    H, _, sm = two_level_s1
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, [sm], None, None, 'mc')

def test_make_solver_unknown_raises_s1_4_s0_23_s0_23(two_level_s1):
    H, _, sm = two_level_s1
    with pytest.raises(UnboundLocalError):
        _make_solver(H, [sm], None, None, 'not_a_solver')

def test_correlation_3op_mc_solver_raises_s1_5_s0_24_s0_24(two_level_s1):
    H, psi0, sm = two_level_s1
    mc = MCSolver(QobjEvo(H), [QobjEvo(sm)])
    with pytest.raises(TypeError, match='Monte Carlo'):
        correlation_3op(mc, psi0.proj(), [0], [0, 1], sm, sm, sm)

def test_correlation_3op_heom_solver_raises_s1_6_s0_25_s0_25(two_level_s1):
    H, psi0, sm = two_level_s1
    bath = DrudeLorentzBath(sm, lam=0.1, gamma=1.0, T=1.0, Nk=1)
    heom = HEOMSolver(QobjEvo(H), bath, max_depth=1)
    with pytest.raises(TypeError, match='HEOM'):
        correlation_3op(heom, psi0.proj(), [0], [0, 1], sm, sm, sm)

def test_correlation_3op_unsupported_solver_raises_s1_7_s0_26_s0_26(two_level_s1):
    H, psi0, sm = two_level_s1
    with pytest.raises(TypeError, match='Only solvers'):
        correlation_3op(object(), psi0.proj(), [0], [0, 1], sm, sm, sm)

def test_correlation_3op_ket_state0_is_projected_s1_8_s0_27_s0_27(two_level_s1):
    H, psi0, sm = two_level_s1
    me = MESolver(QobjEvo(H), [QobjEvo(sm)])
    out = correlation_3op(me, psi0, [0], [0, 0.5], sm.dag(), sm, sm)
    assert out.shape == (1, 2)

def test_correlation_3op_none_operators_use_identity_s1_9_s0_28_s0_28(two_level_s1):
    H, psi0, sm = two_level_s1
    me = MESolver(QobjEvo(H), [QobjEvo(sm)])
    out = correlation_3op(me, psi0.proj(), [0], [0, 0.5], None, None, None)
    assert out.shape == (1, 2)
    np.testing.assert_allclose(out[0], 1.0, atol=1e-08)

def test_correlation_3op_integer_one_operators_s1_10_s0_29_s0_29(two_level_s1):
    H, psi0, sm = two_level_s1
    me = MESolver(QobjEvo(H), [QobjEvo(sm)])
    out = correlation_3op(me, psi0.proj(), [0], [0, 0.5], 1, 1, 1)
    np.testing.assert_allclose(out[0], 1.0, atol=1e-08)

def test_correlation_3op_max_t_plus_tau_truncates_s1_11_s0_30_s0_30(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    me = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    taulist = np.linspace(0, 2, 11)
    out = correlation_3op(me, psi0.proj(), [0, 0.5], taulist, a.dag(), a.dag() * a, a, max_t_plus_tau=1.0)
    assert out.shape == (2, 11)
    n_filled = int(np.searchsorted(taulist, 1.0 - 0.5, side='right'))
    assert n_filled < 11
    np.testing.assert_allclose(out[1, n_filled:], 0.0)

def test_correlation_3op_max_t_plus_tau_zero_s1_12_s0_31_s0_31(harmonic_s1):
    """With max_t_plus_tau=0 and t=0, only tau=0 is computed (searchsorted
    with side='right' includes the boundary)."""
    H, psi0, a, c_ops = harmonic_s1
    me = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    taulist = np.linspace(0, 1, 5)
    out = correlation_3op(me, psi0.proj(), [0], taulist, a.dag(), a.dag() * a, a, max_t_plus_tau=0.0)
    assert out.shape == (1, 5)
    np.testing.assert_allclose(out[0, 1:], 0.0)

def test_correlation_2op_1t_reverse_flag_s1_13_s0_32_s0_32(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    taulist = np.linspace(0, 1, 5)
    forward = correlation_2op_1t(H, psi0, taulist, c_ops, a.dag(), a, solver='me')
    reverse = correlation_2op_1t(H, psi0, taulist, c_ops, a.dag(), a, solver='me', reverse=True)
    assert forward.shape == reverse.shape == (5,)
    assert not np.allclose(forward, reverse)

def test_correlation_2op_1t_none_state0_uses_steadystate_s1_14_s0_33_s0_33(harmonic_s1):
    H, _, a, c_ops = harmonic_s1
    taulist = np.linspace(0, 1, 5)
    out = correlation_2op_1t(H, None, taulist, c_ops, a.dag(), a)
    assert out.shape == (5,)
    assert np.all(np.isfinite(out))

def test_correlation_2op_2t_none_tlist_defaults_to_zero_s1_15_s0_34_s0_34(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    taulist = np.linspace(0, 1, 5)
    out = correlation_2op_2t(H, psi0, None, taulist, c_ops, a.dag(), a)
    assert out.shape == (1, 5)

def test_correlation_2op_2t_none_state0_uses_steadystate_s1_16_s0_35_s0_35(harmonic_s1):
    H, _, a, c_ops = harmonic_s1
    tlist = [0, 0.5]
    taulist = np.linspace(0, 1, 5)
    out = correlation_2op_2t(H, None, tlist, taulist, c_ops, a.dag(), a)
    assert out.shape == (2, 5)

def test_correlation_2op_2t_reverse_flag_s1_17_s0_36_s0_36(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    tlist = [0, 0.5]
    taulist = np.linspace(0, 1, 5)
    fwd = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, a.dag(), a, reverse=False)
    rev = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, a.dag(), a, reverse=True)
    assert fwd.shape == rev.shape == (2, 5)
    assert not np.allclose(fwd, rev)

def test_correlation_3op_1t_none_state0_s1_18_s0_37_s0_37(harmonic_s1):
    H, _, a, c_ops = harmonic_s1
    taulist = np.linspace(0, 1, 5)
    out = correlation_3op_1t(H, None, taulist, c_ops, a.dag(), a.dag() * a, a)
    assert out.shape == (5,)

def test_correlation_3op_2t_none_tlist_and_state0_s1_19_s0_38_s0_38(harmonic_s1):
    H, _, a, c_ops = harmonic_s1
    taulist = np.linspace(0, 1, 5)
    out = correlation_3op_2t(H, None, None, taulist, c_ops, a.dag(), a.dag() * a, a)
    assert out.shape == (1, 5)

def test_correlation_3op_2t_max_t_plus_tau_s1_20_s0_39_s0_39(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    tlist = [0, 0.5]
    taulist = np.linspace(0, 2, 11)
    out = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, a.dag(), a.dag() * a, a, max_t_plus_tau=1.0)
    assert out.shape == (2, 11)
    n_filled = int(np.searchsorted(taulist, 1.0 - 0.5, side='right'))
    np.testing.assert_allclose(out[1, n_filled:], 0.0)

def test_coherence_g1_returns_tuple_s1_21_s0_40_s0_40(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    taulist = np.linspace(0, 1, 5)
    g1, G1 = coherence_function_g1(H, psi0, taulist, c_ops, a)
    assert g1.shape == (5,)
    assert G1.shape == (5,)

def test_coherence_g1_none_state0_s1_22_s0_41_s0_41(harmonic_s1):
    H, _, a, c_ops = harmonic_s1
    taulist = np.linspace(0, 1, 5)
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a)
    assert g1.shape == (5,)
    assert G1.shape == (5,)

def test_coherence_g2_returns_tuple_s1_23_s0_42_s0_42(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    taulist = np.linspace(0, 1, 5)
    g2, G2 = coherence_function_g2(H, psi0, taulist, c_ops, a)
    assert g2.shape == (5,)
    assert G2.shape == (5,)

def test_coherence_g2_none_state0_s1_24_s0_43_s0_43(harmonic_s1):
    H, _, a, c_ops = harmonic_s1
    taulist = np.linspace(0, 1, 5)
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a)
    assert g2.shape == (5,)
    assert G2.shape == (5,)

def test_coherence_g1_normalization_at_tau_zero_s1_25_s0_44_s0_44(harmonic_s1):
    """g1(0) should be 1 for a normalized state."""
    H, psi0, a, c_ops = harmonic_s1
    taulist = np.linspace(0, 1, 5)
    g1, _ = coherence_function_g1(H, psi0, taulist, c_ops, a)
    np.testing.assert_allclose(g1[0], 1.0, atol=1e-06)

def test_correlation_2op_1t_with_args_s1_26_s0_45_s0_45():
    """Time-dependent Hamiltonian with args."""
    N = 3
    a = destroy(N)
    H = [[a.dag() * a, 'w']]
    psi0 = basis(N, 1)
    c_ops = [0.1 * a]
    taulist = np.linspace(0, 1, 5)
    out = correlation_2op_1t(H, psi0, taulist, c_ops, a.dag(), a, args={'w': 1.0})
    assert out.shape == (5,)
    assert np.all(np.isfinite(out))

def test_correlation_3op_2t_with_options_s1_27_s0_46_s0_46(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    tlist = [0, 0.5]
    taulist = np.linspace(0, 1, 5)
    out = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, a.dag(), a.dag() * a, a, options={'store_states': True})
    assert out.shape == (2, 5)

def test_correlation_3op_restores_solver_options_s1_28_s0_47_s0_47(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    me = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    me.options['normalize_output'] = True
    me.options['progress_bar'] = True
    original = me.options.copy()
    correlation_3op(me, psi0.proj(), [0], [0, 0.5], a.dag(), a.dag() * a, a)
    assert me.options['normalize_output'] == original['normalize_output']
    assert me.options['progress_bar'] == original['progress_bar']

def test_correlation_3op_map_serial_s1_29_s0_48_s0_48(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    me = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    out = correlation_3op(me, psi0.proj(), [0, 0.5], [0, 0.5], a.dag(), a.dag() * a, a, map='serial')
    assert out.shape == (2, 2)

def test_correlation_3op_map_kw_passed_s1_30_s0_49_s0_49(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    me = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    out = correlation_3op(me, psi0.proj(), [0], [0, 0.5], a.dag(), a.dag() * a, a, map='serial', map_kw={})
    assert out.shape == (1, 2)

def test_correlation_2op_1t_matches_3op_1t_s1_31_s0_50_s0_50(harmonic_s1):
    """correlation_2op_1t should equal correlation_3op_1t with identity."""
    H, psi0, a, c_ops = harmonic_s1
    taulist = np.linspace(0, 1, 5)
    c2 = correlation_2op_1t(H, psi0, taulist, c_ops, a.dag(), a)
    c3 = correlation_3op_1t(H, psi0, taulist, c_ops, 1, a.dag(), a)
    np.testing.assert_allclose(c2, c3, atol=1e-08)

def test_correlation_2op_2t_matches_3op_2t_s1_32_s0_51_s0_51(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    tlist = [0, 0.5]
    taulist = np.linspace(0, 1, 5)
    c2 = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, a.dag(), a)
    c3 = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, 1, a.dag(), a)
    np.testing.assert_allclose(c2, c3, atol=1e-08)

def test_correlation_3op_1t_identity_operators_s1_33_s0_52_s0_52(harmonic_s1):
    """With all identities, correlation is trace of rho = 1."""
    H, psi0, a, c_ops = harmonic_s1
    taulist = np.linspace(0, 1, 5)
    out = correlation_3op_1t(H, psi0, taulist, c_ops, 1, 1, 1)
    np.testing.assert_allclose(out, 1.0, atol=1e-08)

def test_correlation_3op_2t_identity_operators_s1_34_s0_53_s0_53(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    tlist = [0, 0.5]
    taulist = np.linspace(0, 1, 5)
    out = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, 1, 1, 1)
    np.testing.assert_allclose(out, 1.0, atol=1e-08)

def test_correlation_2op_1t_single_tau_s1_35_s0_54_s0_54(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    out = correlation_2op_1t(H, psi0, [0.0], c_ops, a.dag(), a)
    assert out.shape == (1,)

def test_correlation_3op_2t_single_tau_s1_36_s0_55_s0_55(harmonic_s1):
    H, psi0, a, c_ops = harmonic_s1
    out = correlation_3op_2t(H, psi0, [0, 0.5], [0.0], c_ops, a.dag(), a.dag() * a, a)
    assert out.shape == (2, 1)
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, destroy, steadystate
from qutip.solver.correlation import coherence_function_g1

def test_coherence_function_g1_normalization_shape_and_values_s1_1_s0_56():
    """
    The original code computes:
        g1 = G1 / np.sqrt(n[0] * np.array(n))[0]
    which (due to precedence) is:
        g1 = G1 / (np.sqrt(n[0] * np.array(n)))[0]

    The mutant computes:
        g1 = G1 / np.sqrt(n[0] * np.array(n))
    which broadcasts over the whole array, producing a different result
    (and a different shape when G1 is scalar-like).

    We use a simple damped cavity so that n varies with tau, making the
    difference between the two normalizations observable.
    """
    N = 4
    a = destroy(N)
    H = 2 * np.pi * a.dag() * a
    c_ops = [0.5 * a]
    psi0 = qutip.basis(N, 1)
    taulist = np.linspace(0, 1, 5)
    g1, G1 = coherence_function_g1(H, psi0, taulist, c_ops, a)
    n = qutip.mesolve(H, psi0, taulist, c_ops, e_ops=[a.dag() * a]).expect[0]
    n = np.asarray(n)
    expected_g1 = G1 / np.sqrt(n[0] * n)[0]
    mutant_g1 = G1 / np.sqrt(n[0] * n)
    assert not np.allclose(expected_g1, mutant_g1), 'Test setup does not distinguish original from mutant; n must vary with tau.'
    np.testing.assert_allclose(g1, expected_g1, rtol=1e-10, atol=1e-12)
    assert g1.shape == expected_g1.shape

# === Segment 1 ===
import numpy as np
import qutip
from qutip import destroy
from qutip.solver.correlation import coherence_function_g2

def test_coherence_function_g2_normalization_shape_and_values_s1_1():
    """
    The original code computes:
        g2 = G2 / (n[0] * np.array(n))
    which broadcasts over the whole array n, producing an array of the
    same length as taulist.

    The mutant computes:
        g2 = G2 / (n[0] * np.array(n)[0])
    which uses only the first element of n, producing a different result
    (and a different shape when G2 is array-like).

    We use a coherent state in a damped cavity so that n varies with tau
    and G2 is nonzero, making the difference observable.
    """
    N = 6
    a = destroy(N)
    H = 2 * np.pi * a.dag() * a
    c_ops = [0.5 * a]
    psi0 = qutip.coherent(N, 1.0)
    taulist = np.linspace(0, 1, 5)
    g2, G2 = coherence_function_g2(H, psi0, taulist, c_ops, a)
    n = qutip.mesolve(H, psi0, taulist, c_ops, e_ops=[a.dag() * a]).expect[0]
    n = np.asarray(n)
    expected_g2 = G2 / (n[0] * n)
    mutant_g2 = G2 / (n[0] * n[0])
    assert not np.allclose(expected_g2, mutant_g2), 'Test setup does not distinguish original from mutant; n must vary with tau and G2 must be nonzero.'
    np.testing.assert_allclose(g2, expected_g2, rtol=1e-10, atol=1e-12)
    assert g2.shape == expected_g2.shape
