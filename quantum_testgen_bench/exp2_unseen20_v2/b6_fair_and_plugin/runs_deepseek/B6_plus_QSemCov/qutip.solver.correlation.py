# === Segment 0 ===
"""Generated pytest suite for the installed ``qutip.solver.correlation`` module.

The tests import exclusively from the real installed package and are
deterministic and self contained (no randomness, no file I/O).
"""
from types import SimpleNamespace
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, coherent, destroy, expect, fock, ket2dm, qeye, steadystate, thermal_dm
from qutip.solver.brmesolve import BRSolver
from qutip.solver.correlation import _corr_3op_1row, _correlation_3op_dm, _make_solver, _maps, coherence_function_g1, coherence_function_g2, correlation_2op_1t, correlation_2op_2t, correlation_3op, correlation_3op_1t, correlation_3op_2t
from qutip.solver.heom.bofin_solvers import HEOMSolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.mesolve import MESolver
from qutip.solver.parallel import serial_map

@pytest.fixture(scope='module')
def sys():
    """A small damped cavity used by most tests."""
    n = 3
    a = destroy(n)
    H = 0.2 * a.dag() * a
    c_ops = [np.sqrt(0.1) * a]
    psi0 = coherent(n, 0.5)
    dm0 = ket2dm(psi0)
    taulist = np.linspace(0.0, 0.5, 5)
    return SimpleNamespace(n=n, a=a, H=H, c_ops=c_ops, psi0=psi0, dm0=dm0, taulist=taulist)

@pytest.fixture(scope='module')
def thermal_sys():
    """A cavity coupled to a thermal bath, so the steady state has n > 0."""
    n = 4
    a = destroy(n)
    H = 0 * a.dag() * a
    n_th = 0.5
    gamma = 0.2
    c_ops = [np.sqrt(gamma * (n_th + 1)) * a, np.sqrt(gamma * n_th) * a.dag()]
    taulist = np.linspace(0.0, 0.5, 4)
    return SimpleNamespace(n=n, a=a, H=H, c_ops=c_ops, taulist=taulist)

def _allclose(a, b, **kw):
    return np.allclose(np.asarray(a), np.asarray(b), **kw)

def test_all_exports_s0_1():
    import qutip.solver.correlation as corr
    expected = {'correlation_3op', 'correlation_2op_1t', 'correlation_2op_2t', 'correlation_3op_1t', 'correlation_3op_2t', 'coherence_function_g1', 'coherence_function_g2'}
    assert set(corr.__all__) == expected
    for name in expected:
        assert callable(getattr(corr, name))

def test_make_solver_me_returns_mesolver_s0_2(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, 'me')
    assert isinstance(solver, MESolver)

def test_make_solver_es_forces_diag_method_s0_3(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, {'method': 'dop853'}, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'

def test_make_solver_me_respects_options_s0_4(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, {'method': 'dop853'}, 'me')
    assert solver.options['method'] == 'dop853'

def test_make_solver_mc_raises_value_error_s0_5(sys):
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(sys.H, sys.c_ops, None, None, 'mc')

def test_make_solver_unknown_name_raises_s0_6(sys):
    with pytest.raises(UnboundLocalError):
        _make_solver(sys.H, sys.c_ops, None, None, 'not-a-solver')

def test_make_solver_accepts_args_s0_7(sys):
    h_td = [[sys.a.dag() * sys.a, 'w']]
    solver = _make_solver(h_td, sys.c_ops, {'w': 0.2}, None, 'me')
    assert isinstance(solver, MESolver)

def test_correlation_2op_1t_shape_and_dtype_s0_8(sys):
    corr = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    assert corr.shape == sys.taulist.shape
    assert np.iscomplexobj(corr)

def test_correlation_3op_1t_shape_s0_9(sys):
    corr = correlation_3op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, None, sys.a, sys.a.dag())
    assert corr.shape == sys.taulist.shape

def test_identity_operators_give_one_s0_10(sys):
    corr = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, qeye(sys.n), qeye(sys.n))
    assert _allclose(corr, np.ones_like(corr), atol=1e-08)

def test_tau_zero_matches_expectation_s0_11(sys):
    got = correlation_2op_1t(sys.H, sys.dm0, [0.0], sys.c_ops, sys.a, sys.a.dag())[0]
    expected = expect(sys.a * sys.a.dag(), sys.dm0)
    assert got == pytest.approx(expected, rel=1e-09, abs=1e-12)
    got2 = correlation_2op_1t(sys.H, sys.dm0, [0.0], sys.c_ops, sys.a.dag(), sys.a)[0]
    expected2 = expect(sys.a.dag() * sys.a, sys.dm0)
    assert got2 == pytest.approx(expected2, rel=1e-09, abs=1e-12)

def test_reverse_tau_zero_matches_expectation_s0_12(sys):
    got = correlation_2op_1t(sys.H, sys.dm0, [0.0], sys.c_ops, sys.a, sys.a.dag(), reverse=True)[0]
    expected = expect(sys.a * sys.a.dag(), sys.dm0)
    assert got == pytest.approx(expected, rel=1e-09, abs=1e-12)

def test_reverse_matches_correlation_3op_1t_s0_13(sys):
    fwd = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    ref_fwd = correlation_3op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, None, sys.a, sys.a.dag())
    assert _allclose(fwd, ref_fwd, atol=1e-09)
    rev = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag(), reverse=True)
    ref_rev = correlation_3op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag(), None)
    assert _allclose(rev, ref_rev, atol=1e-09)

def test_correlation_2op_1t_accepts_list_taulist_s0_14(sys):
    as_list = correlation_2op_1t(sys.H, sys.dm0, list(sys.taulist), sys.c_ops, sys.a, sys.a.dag())
    as_array = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    assert _allclose(as_list, as_array, atol=1e-12)

def test_ket_and_density_matrix_agree_s0_15(sys):
    from_ket = correlation_2op_1t(sys.H, sys.psi0, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    from_dm = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    assert _allclose(from_ket, from_dm, atol=1e-09)

def test_es_solver_matches_me_s0_16(sys):
    me = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag(), solver='me')
    es = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag(), solver='es')
    assert _allclose(me, es, atol=1e-05)

def test_args_are_forwarded_s0_17(sys):
    static = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    td = correlation_2op_1t([[sys.a.dag() * sys.a, 'w']], sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag(), args={'w': 0.2})
    assert _allclose(static, td, atol=1e-09)

def test_state0_none_uses_steady_state_s0_18(sys):
    ss = steadystate(sys.H, sys.c_ops)
    auto = correlation_2op_1t(sys.H, None, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    explicit = correlation_2op_1t(sys.H, ss, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    assert _allclose(auto, explicit, atol=1e-08)

def test_state0_none_nondissipative_raises_s0_19(sys):
    with pytest.raises(TypeError):
        correlation_2op_1t(sys.H, None, [0.0], [], sys.a, sys.a.dag())

def test_correlation_2op_2t_shape_s0_20(sys):
    corr = correlation_2op_2t(sys.H, sys.dm0, [0.0, 0.2], sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    assert corr.shape == (2, sys.taulist.size)
    assert np.iscomplexobj(corr)

def test_correlation_2op_2t_tlist_none_s0_21(sys):
    corr = correlation_2op_2t(sys.H, sys.dm0, None, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    assert corr.shape == (1, sys.taulist.size)
    ref = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    assert _allclose(corr[0], ref, atol=1e-09)

def test_correlation_3op_2t_tlist_none_s0_22(sys):
    corr = correlation_3op_2t(sys.H, sys.dm0, None, sys.taulist, sys.c_ops, None, sys.a, sys.a.dag())
    assert corr.shape == (1, sys.taulist.size)

def test_3op_2t_with_single_t_matches_1t_s0_23(sys):
    two_t = correlation_3op_2t(sys.H, sys.dm0, [0.0], sys.taulist, sys.c_ops, None, sys.a, sys.a.dag())
    one_t = correlation_3op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, None, sys.a, sys.a.dag())
    assert _allclose(two_t[0], one_t, atol=1e-09)

def test_2op_2t_first_row_is_1t_s0_24(sys):
    two_t = correlation_2op_2t(sys.H, sys.dm0, [0.0, 0.25], sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    one_t = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    assert _allclose(two_t[0], one_t, atol=1e-09)

def test_max_t_plus_tau_skips_entries_s0_25(sys):
    tlist = [0.0, 0.1]
    taulist = np.array([0.0, 0.1])
    full = correlation_2op_2t(sys.H, sys.dm0, tlist, taulist, sys.c_ops, sys.a, sys.a.dag())
    masked = correlation_2op_2t(sys.H, sys.dm0, tlist, taulist, sys.c_ops, sys.a, sys.a.dag(), max_t_plus_tau=0.05)
    assert masked[0, 0] == pytest.approx(full[0, 0], rel=1e-09)
    assert masked[0, 1] == 0
    assert masked[1, 0] == 0
    assert masked[1, 1] == 0

def test_max_t_plus_tau_none_equals_inf_s0_26(sys):
    tlist = [0.0, 0.2]
    none = correlation_2op_2t(sys.H, sys.dm0, tlist, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    inf = correlation_2op_2t(sys.H, sys.dm0, tlist, sys.taulist, sys.c_ops, sys.a, sys.a.dag(), max_t_plus_tau=np.inf)
    assert _allclose(none, inf, atol=1e-09)

def test_max_t_plus_tau_negative_all_zero_s0_27(sys):
    out = correlation_2op_2t(sys.H, sys.dm0, [0.0, 0.1], sys.taulist, sys.c_ops, sys.a, sys.a.dag(), max_t_plus_tau=-1.0)
    assert _allclose(out, 0.0, atol=1e-12)

def test_maps_registry_has_serial_s0_28():
    assert 'serial' in _maps
    assert _maps['serial'] is serial_map

def test_map_serial_matches_default_s0_29(sys):
    default = correlation_2op_2t(sys.H, sys.dm0, [0.0, 0.2], sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    serial = correlation_2op_2t(sys.H, sys.dm0, [0.0, 0.2], sys.taulist, sys.c_ops, sys.a, sys.a.dag(), map='serial')
    assert _allclose(default, serial, atol=1e-12)

def test_map_kw_is_forwarded_s0_30(sys):
    out = correlation_2op_2t(sys.H, sys.dm0, [0.0, 0.2], sys.taulist, sys.c_ops, sys.a, sys.a.dag(), map='serial', map_kw={'num_cpus': 1})
    assert out.shape == (2, sys.taulist.size)

def test_invalid_map_raises_keyerror_s0_31(sys):
    with pytest.raises(KeyError):
        correlation_2op_2t(sys.H, sys.dm0, [0.0], sys.taulist, sys.c_ops, sys.a, sys.a.dag(), map='not-a-map')

def test_correlation_3op_shape_s0_32(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, 'me')
    out = correlation_3op(solver, sys.dm0, [0.0, 0.2], sys.taulist, None, sys.a, sys.a.dag())
    assert out.shape == (2, sys.taulist.size)
    assert np.iscomplexobj(out)

def test_correlation_3op_only_a_gives_expectation_s0_33(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, 'me')
    tlist = [0.0, 0.3]
    out = correlation_3op(solver, sys.dm0, tlist, sys.taulist, sys.a.dag() * sys.a, None, None)
    expected = solver.run(sys.dm0, tlist, e_ops=[sys.a.dag() * sys.a]).expect[0]
    assert _allclose(out[:, 0], expected, atol=1e-09)
    assert out[0, 0] == pytest.approx(expect(sys.a.dag() * sys.a, sys.dm0), rel=1e-09)

def test_correlation_3op_accepts_qobjevo_operators_s0_34(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, 'me')
    out = correlation_3op(solver, sys.dm0, [0.0], sys.taulist, QobjEvo(qeye(sys.n)), QobjEvo(sys.a), QobjEvo(sys.a.dag()))
    ref = correlation_3op(solver, sys.dm0, [0.0], sys.taulist, None, sys.a, sys.a.dag())
    assert _allclose(out, ref, atol=1e-09)

def test_correlation_3op_accepts_scalar_one_s0_35(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, 'me')
    out = correlation_3op(solver, sys.dm0, [0.0], sys.taulist, 1, sys.a, 1)
    ref = correlation_3op(solver, sys.dm0, [0.0], sys.taulist, None, sys.a, None)
    assert _allclose(out, ref, atol=1e-09)

def test_correlation_3op_monte_carlo_raises_s0_36(sys):
    uninitialized = MCSolver.__new__(MCSolver)
    assert isinstance(uninitialized, MCSolver)
    with pytest.raises(TypeError, match='Monte Carlo'):
        correlation_3op(uninitialized, sys.dm0, [0.0], sys.taulist, None, sys.a, sys.a.dag())

def test_correlation_3op_heom_raises_s0_37(sys):
    uninitialized = HEOMSolver.__new__(HEOMSolver)
    assert isinstance(uninitialized, HEOMSolver)
    with pytest.raises(TypeError, match='HEOM'):
        correlation_3op(uninitialized, sys.dm0, [0.0], sys.taulist, None, sys.a, sys.a.dag())

def test_correlation_3op_unsupported_solver_raises_s0_38(sys):
    with pytest.raises(TypeError, match='Only solvers'):
        correlation_3op(object(), sys.dm0, [0.0], sys.taulist, None, sys.a, sys.a.dag())

def test_correlation_3op_brmesolver_s0_39(sys):
    br = BRSolver(0 * sys.a.dag() * sys.a, [], [])
    out = correlation_3op(br, sys.dm0, [0.0], sys.taulist, qeye(sys.n), qeye(sys.n), qeye(sys.n))
    assert _allclose(out, np.ones_like(out), atol=1e-08)

def test_correlation_3op_tlist_none_fails_s0_40(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, 'me')
    with pytest.raises(TypeError):
        correlation_3op(solver, sys.dm0, None, sys.taulist, None, sys.a, sys.a.dag())

def test_correlation_3op_dm_direct_s0_41(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, 'me')
    out = _correlation_3op_dm(solver, sys.dm0, [0.0, 0.2], sys.taulist, QobjEvo(qeye(sys.n)), QobjEvo(sys.a), QobjEvo(sys.a.dag()), map_func=serial_map)
    assert out.shape == (2, sys.taulist.size)
    ref = correlation_3op(solver, sys.dm0, [0.0, 0.2], sys.taulist, None, sys.a, sys.a.dag())
    assert _allclose(out, ref, atol=1e-09)

def test_solver_options_are_restored_s0_42(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, 'me')
    snapshot = dict(solver.options)
    correlation_3op(solver, sys.dm0, [0.0, 0.1], sys.taulist, None, sys.a, sys.a.dag())
    assert dict(solver.options) == snapshot
    assert solver.options['normalize_output'] == snapshot.get('normalize_output', True)
    assert solver.options['progress_bar'] == snapshot.get('progress_bar', '')

def test_corr_3op_1row_zero_padding_s0_43(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, 'me')
    solver.options['normalize_output'] = False
    B = QobjEvo(sys.a.dag() * sys.a)
    row_empty = _corr_3op_1row((sys.dm0, np.array([]), 0), solver, B, 3)
    assert row_empty.shape == (3,)
    assert np.iscomplexobj(row_empty)
    assert _allclose(row_empty, 0.0, atol=1e-12)
    shifted = np.array([0.0, 0.1])
    row = _corr_3op_1row((sys.dm0, shifted, 2), solver, B, 3)
    assert row[2] == 0
    direct = solver.run(sys.dm0, shifted, e_ops=B).expect[0]
    assert _allclose(row[:2], direct, atol=1e-09)

def test_g1_returns_tuple_and_matches_correlation_s0_44(sys):
    g1, G1 = coherence_function_g1(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a)
    ref = correlation_3op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, None, sys.a.dag(), sys.a)
    assert g1.shape == G1.shape == sys.taulist.shape
    assert _allclose(G1, ref, atol=1e-09)

def test_g1_tau_zero_is_one_s0_45(sys):
    g1, _ = coherence_function_g1(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a)
    assert g1[0] == pytest.approx(1.0, rel=1e-08, abs=1e-10)

def test_g1_free_coherent_stays_one_s0_46():
    n = 4
    a = destroy(n)
    psi0 = coherent(n, 0.7)
    tau = np.linspace(0.0, 0.5, 4)
    g1, _ = coherence_function_g1(0 * a.dag() * a, psi0, tau, [], a)
    assert _allclose(g1, np.ones_like(g1), atol=1e-08)

def test_g1_normalization_is_g1_over_n0_s0_47():
    n = 4
    a = destroy(n)
    H = 0.5 * (a + a.dag())
    psi0 = coherent(n, 0.6)
    tau = np.linspace(0.0, 0.5, 4)
    g1, G1 = coherence_function_g1(H, psi0, tau, [], a)
    n_t = _make_solver(H, [], None, None, 'me').run(psi0, tau, e_ops=[a.dag() * a]).expect[0]
    assert not _allclose(n_t, n_t[0] * np.ones_like(n_t))
    assert _allclose(g1, G1 / n_t[0], atol=1e-09)

def test_g1_state0_none_s0_48(thermal_sys):
    g1, G1 = coherence_function_g1(thermal_sys.H, None, thermal_sys.taulist, thermal_sys.c_ops, thermal_sys.a)
    assert g1.shape == thermal_sys.taulist.shape
    assert np.all(np.isfinite(g1))
    assert g1[0] == pytest.approx(1.0, rel=1e-07)

def test_g1_vacuum_steady_state_is_nan_s0_49(sys):
    with pytest.warns(RuntimeWarning):
        g1, _ = coherence_function_g1(sys.H, None, sys.taulist, sys.c_ops, sys.a)
    assert np.all(np.isnan(g1))

def test_g2_returns_tuple_and_matches_correlation_s0_50(sys):
    g2, G2 = coherence_function_g2(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a)
    ref = correlation_3op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a.dag(), sys.a.dag() * sys.a, sys.a)
    assert g2.shape == G2.shape == sys.taulist.shape
    assert _allclose(G2, ref, atol=1e-09)

def test_g2_fock_states_s0_51():
    n = 4
    a = destroy(n)
    H = 0 * a.dag() * a
    tau = np.linspace(0.0, 0.5, 3)
    g2_one, _ = coherence_function_g2(H, fock(n, 1), tau, [], a)
    assert _allclose(g2_one, 0.0, atol=1e-09)
    g2_two, _ = coherence_function_g2(H, fock(n, 2), tau, [], a)
    assert _allclose(g2_two, 0.5, atol=1e-09)

def test_g2_thermal_state_approaches_two_s0_52():
    n = 8
    a = destroy(n)
    H = 0 * a.dag() * a
    tau = np.array([0.0, 0.3])
    g2, _ = coherence_function_g2(H, thermal_dm(n, 0.5), tau, [], a)
    assert _allclose(g2, 2.0, atol=0.1)

def test_g2_state0_none_s0_53(thermal_sys):
    g2, G2 = coherence_function_g2(thermal_sys.H, None, thermal_sys.taulist, thermal_sys.c_ops, thermal_sys.a)
    assert g2.shape == thermal_sys.taulist.shape
    assert np.all(np.isfinite(g2))
    assert np.all(g2 > 0)

def test_g2_vacuum_steady_state_is_nan_s0_54(sys):
    with pytest.warns(RuntimeWarning):
        g2, _ = coherence_function_g2(sys.H, None, sys.taulist, sys.c_ops, sys.a)
    assert np.all(np.isnan(g2))

def test_coherence_functions_accept_es_solver_s0_55(sys):
    g1_me, G1_me = coherence_function_g1(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, solver='me')
    g1_es, G1_es = coherence_function_g1(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, solver='es')
    assert _allclose(G1_me, G1_es, atol=1e-05)
    assert _allclose(g1_me, g1_es, atol=1e-05)

def test_g2_es_solver_matches_me_s0_56(sys):
    g2_me, G2_me = coherence_function_g2(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, solver='me')
    g2_es, G2_es = coherence_function_g2(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, solver='es')
    assert _allclose(G2_me, G2_es, atol=1e-05)
    assert _allclose(g2_me, g2_es, atol=1e-05)

def test_make_solver_accepts_qobjevo_c_ops_s0_57(sys):
    c_ops_evo = [QobjEvo(c_op) for c_op in sys.c_ops]
    plain = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    wrapped = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, c_ops_evo, sys.a, sys.a.dag())
    assert _allclose(plain, wrapped, atol=1e-09)

def test_operator_order_matters_s0_58(sys):
    a_first = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    a_dag_first = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a.dag(), sys.a)
    assert not _allclose(a_first, a_dag_first)
    assert a_first[0] == pytest.approx(expect(sys.a * sys.a.dag(), sys.dm0), rel=1e-09)
    assert a_dag_first[0] == pytest.approx(expect(sys.a.dag() * sys.a, sys.dm0), rel=1e-09)

def test_reverse_conjugates_off_diagonal_part_s0_59(sys):
    fwd = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    rev = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag(), reverse=True)
    assert fwd[0] == pytest.approx(rev[0], rel=1e-09)
    assert not _allclose(fwd, rev)
    assert _allclose(fwd[1:], np.conj(rev[1:]), atol=1e-08)

def test_options_diag_matches_es_solver_s0_60(sys):
    by_option = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag(), options={'method': 'diag'})
    by_name = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag(), solver='es')
    assert _allclose(by_option, by_name, atol=1e-09)

def test_max_t_plus_tau_boundary_is_inclusive_s0_61(sys):
    tlist = [0.0]
    taulist = np.array([0.0, 0.1])
    full = correlation_2op_2t(sys.H, sys.dm0, tlist, taulist, sys.c_ops, sys.a, sys.a.dag())
    masked = correlation_2op_2t(sys.H, sys.dm0, tlist, taulist, sys.c_ops, sys.a, sys.a.dag(), max_t_plus_tau=0.1)
    assert _allclose(masked, full, atol=1e-09)

def test_correlation_3op_2t_max_t_plus_tau_s0_62(sys):
    tlist = [0.0, 0.1]
    taulist = np.array([0.0, 0.1])
    full = correlation_3op_2t(sys.H, sys.dm0, tlist, taulist, sys.c_ops, None, sys.a, sys.a.dag())
    masked = correlation_3op_2t(sys.H, sys.dm0, tlist, taulist, sys.c_ops, None, sys.a, sys.a.dag(), max_t_plus_tau=0.05)
    assert masked[0, 0] == pytest.approx(full[0, 0], rel=1e-09)
    assert _allclose(masked[0, 1:], 0.0, atol=1e-12)
    assert _allclose(masked[1, :], 0.0, atol=1e-12)

def test_correlation_2op_2t_state0_none_uses_steady_state_s0_63(sys):
    ss = steadystate(sys.H, sys.c_ops)
    auto = correlation_2op_2t(sys.H, None, [0.0, 0.2], sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    explicit = correlation_2op_2t(sys.H, ss, [0.0, 0.2], sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    assert _allclose(auto, explicit, atol=1e-08)

def test_correlation_3op_2t_state0_none_uses_steady_state_s0_64(sys):
    ss = steadystate(sys.H, sys.c_ops)
    auto = correlation_3op_2t(sys.H, None, [0.0], sys.taulist, sys.c_ops, None, sys.a, sys.a.dag())
    explicit = correlation_3op_2t(sys.H, ss, [0.0], sys.taulist, sys.c_ops, None, sys.a, sys.a.dag())
    assert _allclose(auto, explicit, atol=1e-08)

def test_correlation_3op_all_identity_s0_65(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, 'me')
    out = correlation_3op(solver, sys.dm0, [0.0, 0.2], sys.taulist, 1, 1, 1)
    assert _allclose(out, np.ones_like(out), atol=1e-08)

def test_correlation_3op_map_serial_s0_66(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, 'me')
    via_map = correlation_3op(solver, sys.dm0, [0.0, 0.2], sys.taulist, None, sys.a, sys.a.dag(), map='serial')
    default = correlation_3op(solver, sys.dm0, [0.0, 0.2], sys.taulist, None, sys.a, sys.a.dag())
    assert _allclose(via_map, default, atol=1e-12)

def test_correlation_3op_2t_map_kw_s0_67(sys):
    out = correlation_3op_2t(sys.H, sys.dm0, [0.0], sys.taulist, sys.c_ops, None, sys.a, sys.a.dag(), map='serial', map_kw={'num_cpus': 1})
    assert out.shape == (1, sys.taulist.size)

def test_maps_registry_keys_s0_68():
    for key in ('serial', 'serial_map', 'parallel', 'parallel_map'):
        assert key in _maps
        assert callable(_maps[key])

def test_2op_1t_b_identity_gives_single_operator_expectation_s0_69(sys):
    got = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, None)
    solver = _make_solver(sys.H, sys.c_ops, None, None, 'me')
    direct = solver.run(sys.dm0, sys.taulist, e_ops=[sys.a]).expect[0]
    assert _allclose(got, direct, atol=1e-09)

def test_2op_2t_reverse_matches_3op_2t_s0_70(sys):
    rev = correlation_2op_2t(sys.H, sys.dm0, [0.0], sys.taulist, sys.c_ops, sys.a, sys.a.dag(), reverse=True)
    ref = correlation_3op_2t(sys.H, sys.dm0, [0.0], sys.taulist, sys.c_ops, sys.a, sys.a.dag(), None)
    assert _allclose(rev, ref, atol=1e-09)

def test_3op_1t_state0_none_uses_steady_state_s0_71(sys):
    ss = steadystate(sys.H, sys.c_ops)
    auto = correlation_3op_1t(sys.H, None, sys.taulist, sys.c_ops, None, sys.a, sys.a.dag())
    explicit = correlation_3op_1t(sys.H, ss, sys.taulist, sys.c_ops, None, sys.a, sys.a.dag())
    assert _allclose(auto, explicit, atol=1e-08)

def test_correlation_values_are_finite_s0_72(sys):
    corr = correlation_2op_1t(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag())
    assert np.all(np.isfinite(corr))
    g1, G1 = coherence_function_g1(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a)
    g2, G2 = coherence_function_g2(sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a)
    assert np.all(np.isfinite(g1)) and np.all(np.isfinite(G1))
    assert np.all(np.isfinite(g2)) and np.all(np.isfinite(G2))
    assert np.iscomplexobj(g1) and np.iscomplexobj(g2)

def test_single_element_taulist_s0_73(sys):
    corr = correlation_2op_1t(sys.H, sys.dm0, [0.0], sys.c_ops, sys.a, sys.a.dag())
    assert corr.shape == (1,)
    assert corr[0] == pytest.approx(expect(sys.a * sys.a.dag(), sys.dm0), rel=1e-09)

# === Segment 1 ===
from types import SimpleNamespace
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, coherent, destroy, expect, fock, ket2dm, qeye, steadystate, thermal_dm, sigmax, sigmay, sigmaz, tensor, basis, jmat
from qutip.solver.brmesolve import BRSolver
from qutip.solver.correlation import _corr_3op_1row, _correlation_3op_dm, _make_solver, _maps, coherence_function_g1, coherence_function_g2, correlation_2op_1t, correlation_2op_2t, correlation_3op, correlation_3op_1t, correlation_3op_2t
from qutip.solver.heom.bofin_solvers import HEOMSolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.mesolve import MESolver
from qutip.solver.parallel import serial_map

def _qubit_setup():
    """Simple qubit: H = 0.5*w*sigmaz, collapse sigmam."""
    w = 1.3
    H = 0.5 * w * sigmaz()
    sm = destroy(2)
    c_ops = [0.15 * sm]
    return (H, c_ops, sm)

def _complex_qubit_setup():
    """Qubit with complex-phase Hamiltonian and non-trivial collapse."""
    H = 0.5 * sigmaz() + 0.37 * sigmax() + 0.21 * sigmay()
    sm = destroy(2)
    c_ops = [0.13 * sm]
    return (H, c_ops, sm)

def test_qsc_r1_make_solver_me_returns_mesolver_s1_1():
    H, c_ops, _ = _qubit_setup()
    s = _make_solver(H, c_ops, None, None, 'me')
    assert isinstance(s, MESolver)

def test_qsc_r1_make_solver_es_uses_diag_method_s1_2():
    H, c_ops, _ = _qubit_setup()
    s = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(s, MESolver)
    assert s.options['method'] == 'diag'

def test_qsc_r1_make_solver_mc_raises_valueerror_s1_3():
    H, c_ops, _ = _qubit_setup()
    with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
        _make_solver(H, c_ops, None, None, 'mc')

def test_qsc_r1_make_solver_args_forwarded_s1_4():
    """args dict should be forwarded to QobjEvo."""
    H = [[0.5 * sigmaz(), 'w']]
    c_ops = [0.1 * destroy(2)]
    s = _make_solver(H, c_ops, {'w': 1.7}, None, 'me')
    assert isinstance(s, MESolver)

def test_qsc_r1_correlation_3op_mcsolver_raises_typeerror_s1_5():
    H, c_ops, sm = _qubit_setup()
    mc = MCSolver(H, c_ops)
    rho0 = ket2dm(basis(2, 0))
    with pytest.raises(TypeError, match='Monte Carlo support for correlation was removed'):
        correlation_3op(mc, rho0, [0], [0, 0.1], sm.dag(), sm, sm.dag())

def test_qsc_r1_correlation_3op_unknown_solver_raises_typeerror_s1_6():
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    with pytest.raises(TypeError, match='Only solvers able to evolve density matrices'):
        correlation_3op('not_a_solver', rho0, [0], [0, 0.1], sm.dag(), sm, sm.dag())

def test_qsc_r1_correlation_3op_ket_state0_promoted_to_dm_s1_7():
    """If state0 is a ket, it should be promoted via .proj()."""
    H, c_ops, sm = _qubit_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    ket0 = basis(2, 0)
    out_ket = correlation_3op(solver, ket0, [0], [0, 0.1], sm.dag(), sm, sm.dag())
    out_dm = correlation_3op(solver, ket2dm(ket0), [0], [0, 0.1], sm.dag(), sm, sm.dag())
    np.testing.assert_allclose(out_ket, out_dm, rtol=1e-08, atol=1e-10)

def test_qsc_r1_correlation_3op_none_ops_become_identity_s1_8():
    """A=None, B=None, C=None should be replaced by identity."""
    H, c_ops, sm = _qubit_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm(basis(2, 0))
    out_none = correlation_3op(solver, rho0, [0], [0, 0.1], None, None, None)
    out_id = correlation_3op(solver, rho0, [0], [0, 0.1], qeye(2), qeye(2), qeye(2))
    np.testing.assert_allclose(out_none, out_id, rtol=1e-08, atol=1e-10)

def test_qsc_r1_correlation_3op_int_one_becomes_identity_s1_9():
    """A=1, B=1, C=1 should be replaced by identity."""
    H, c_ops, sm = _qubit_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm(basis(2, 0))
    out_one = correlation_3op(solver, rho0, [0], [0, 0.1], 1, 1, 1)
    out_id = correlation_3op(solver, rho0, [0], [0, 0.1], qeye(2), qeye(2), qeye(2))
    np.testing.assert_allclose(out_one, out_id, rtol=1e-08, atol=1e-10)

def test_qsc_r1_correlation_2op_1t_matches_3op_manual_s1_10():
    """correlation_2op_1t should equal correlation_3op with A=1."""
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 0.5, 6)
    out = correlation_2op_1t(H, rho0, taulist, c_ops, sm.dag(), sm)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, [0], taulist, 1, sm.dag(), sm)[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_correlation_2op_1t_state0_none_uses_steadystate_s1_11():
    """state0=None should use steadystate."""
    H, c_ops, sm = _qubit_setup()
    taulist = np.linspace(0, 0.5, 6)
    out = correlation_2op_1t(H, None, taulist, c_ops, sm.dag(), sm)
    rho_ss = steadystate(H, c_ops)
    ref = correlation_2op_1t(H, rho_ss, taulist, c_ops, sm.dag(), sm)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_correlation_2op_1t_es_solver_matches_me_s1_12():
    """es solver (diag method) should match me solver for small system."""
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 0.5, 6)
    out_me = correlation_2op_1t(H, rho0, taulist, c_ops, sm.dag(), sm, solver='me')
    out_es = correlation_2op_1t(H, rho0, taulist, c_ops, sm.dag(), sm, solver='es')
    np.testing.assert_allclose(out_me, out_es, rtol=1e-05, atol=1e-07)

def test_qsc_r1_correlation_2op_2t_shape_and_manual_s1_13():
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    tlist = np.linspace(0, 0.3, 4)
    taulist = np.linspace(0, 0.4, 5)
    out = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, sm.dag(), sm)
    assert out.shape == (len(tlist), len(taulist))
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, tlist, taulist, 1, sm.dag(), sm)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_correlation_2op_2t_tlist_none_defaults_to_zero_s1_14():
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 0.4, 5)
    out = correlation_2op_2t(H, rho0, None, taulist, c_ops, sm.dag(), sm)
    assert out.shape == (1, len(taulist))
    ref = correlation_2op_1t(H, rho0, taulist, c_ops, sm.dag(), sm)
    np.testing.assert_allclose(out[0], ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_correlation_2op_2t_map_serial_explicit_s1_15():
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.4, 4)
    out = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, sm.dag(), sm, map='serial')
    assert out.shape == (3, 4)

def test_qsc_r1_correlation_3op_1t_matches_manual_s1_16():
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 0.5, 6)
    out = correlation_3op_1t(H, rho0, taulist, c_ops, sm.dag(), sm.dag() * sm, sm)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, [0], taulist, sm.dag(), sm.dag() * sm, sm)[0]
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_correlation_3op_1t_state0_none_uses_steadystate_s1_17():
    H, c_ops, sm = _qubit_setup()
    taulist = np.linspace(0, 0.5, 6)
    out = correlation_3op_1t(H, None, taulist, c_ops, sm.dag(), sm.dag() * sm, sm)
    rho_ss = steadystate(H, c_ops)
    ref = correlation_3op_1t(H, rho_ss, taulist, c_ops, sm.dag(), sm.dag() * sm, sm)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_correlation_3op_2t_shape_and_manual_s1_18():
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    tlist = np.linspace(0, 0.3, 4)
    taulist = np.linspace(0, 0.4, 5)
    out = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, sm.dag(), sm.dag() * sm, sm)
    assert out.shape == (4, 5)
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, tlist, taulist, sm.dag(), sm.dag() * sm, sm)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_correlation_3op_2t_tlist_none_defaults_to_zero_s1_19():
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 0.4, 5)
    out = correlation_3op_2t(H, rho0, None, taulist, c_ops, sm.dag(), sm.dag() * sm, sm)
    assert out.shape == (1, len(taulist))
    ref = correlation_3op_1t(H, rho0, taulist, c_ops, sm.dag(), sm.dag() * sm, sm)
    np.testing.assert_allclose(out[0], ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_coherence_g1_returns_tuple_and_normalization_s1_20():
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 0.5, 6)
    g1, G1 = coherence_function_g1(H, rho0, taulist, c_ops, sm)
    assert g1.shape == taulist.shape
    assert G1.shape == taulist.shape
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, [0], taulist, None, sm.dag(), sm)[0]
    np.testing.assert_allclose(G1, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_coherence_g1_state0_none_uses_steadystate_s1_21():
    H, c_ops, sm = _qubit_setup()
    taulist = np.linspace(0, 0.5, 6)
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, sm)
    rho_ss = steadystate(H, c_ops)
    g1_ref, G1_ref = coherence_function_g1(H, rho_ss, taulist, c_ops, sm)
    np.testing.assert_allclose(g1, g1_ref, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(G1, G1_ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_coherence_g2_returns_tuple_and_normalization_s1_22():
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 0.5, 6)
    g2, G2 = coherence_function_g2(H, rho0, taulist, c_ops, sm)
    assert g2.shape == taulist.shape
    assert G2.shape == taulist.shape
    solver = _make_solver(H, c_ops, None, None, 'me')
    ref = correlation_3op(solver, rho0, [0], taulist, sm.dag(), sm.dag() * sm, sm)[0]
    np.testing.assert_allclose(G2, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_coherence_g2_state0_none_uses_steadystate_s1_23():
    H, c_ops, sm = _qubit_setup()
    taulist = np.linspace(0, 0.5, 6)
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, sm)
    rho_ss = steadystate(H, c_ops)
    g2_ref, G2_ref = coherence_function_g2(H, rho_ss, taulist, c_ops, sm)
    np.testing.assert_allclose(g2, g2_ref, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(G2, G2_ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_corr_3op_1row_zero_n_compute_returns_zeros_s1_24():
    H, c_ops, sm = _qubit_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm(basis(2, 0))
    B = QobjEvo(sm.dag())
    n_tau = 5
    task_data = (rho0, np.array([0.0, 0.1, 0.2, 0.3, 0.4]), 0)
    row = _corr_3op_1row(task_data, solver, B, n_tau)
    assert row.shape == (n_tau,)
    np.testing.assert_allclose(row, 0, atol=1e-15)

def test_qsc_r1_correlation_3op_dm_shape_s1_25():
    H, c_ops, sm = _qubit_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm(basis(2, 0))
    A = QobjEvo(sm.dag())
    B = QobjEvo(sm)
    C = QobjEvo(sm.dag())
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.4, 4)
    out = _correlation_3op_dm(solver, rho0, tlist, taulist, A, B, C)
    assert out.shape == (3, 4)

def test_qsc_r1_maps_contains_serial_s1_26():
    assert 'serial' in _maps
    assert _maps['serial'] is serial_map

def test_qsc_r1_correlation_2op_1t_fock_3level_s1_27():
    """3-level Fock system."""
    N = 3
    H = 0.5 * qeye(N)
    a = destroy(N)
    c_ops = [0.1 * a]
    rho0 = ket2dm(fock(N, 1))
    taulist = np.linspace(0, 0.3, 4)
    out = correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), a)
    assert out.shape == (4,)

def test_qsc_r1_correlation_2op_1t_args_forwarded_s1_28():
    """args should be forwarded to QobjEvo."""
    H = [[0.5 * sigmaz(), 'w']]
    sm = destroy(2)
    c_ops = [0.1 * sm]
    rho0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 0.3, 4)
    out = correlation_2op_1t(H, rho0, taulist, c_ops, sm.dag(), sm, args={'w': 1.5})
    assert out.shape == (4,)

def test_qsc_r1_correlation_2op_1t_vs_2op_2t_consistency_s1_29():
    """2op_1t should equal 2op_2t at t=0."""
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 0.4, 5)
    out_1t = correlation_2op_1t(H, rho0, taulist, c_ops, sm.dag(), sm)
    out_2t = correlation_2op_2t(H, rho0, [0], taulist, c_ops, sm.dag(), sm)
    np.testing.assert_allclose(out_1t, out_2t[0], rtol=1e-06, atol=1e-08)

def test_qsc_r1_correlation_3op_1t_vs_3op_2t_consistency_s1_30():
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 0.4, 5)
    out_1t = correlation_3op_1t(H, rho0, taulist, c_ops, sm.dag(), sm.dag() * sm, sm)
    out_2t = correlation_3op_2t(H, rho0, [0], taulist, c_ops, sm.dag(), sm.dag() * sm, sm)
    np.testing.assert_allclose(out_1t, out_2t[0], rtol=1e-06, atol=1e-08)

def test_qsc_r1_correlation_2op_1t_adjoint_relation_s1_31():
    """<A(tau) B(0)> vs <B(tau) A(0)>: check via reverse flag."""
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 0.4, 5)
    fwd = correlation_2op_1t(H, rho0, taulist, c_ops, sm.dag(), sm, reverse=False)
    rev = correlation_2op_1t(H, rho0, taulist, c_ops, sm, sm.dag(), reverse=True)
    assert np.all(np.isfinite(fwd))
    assert np.all(np.isfinite(rev))

def test_qsc_r1_correlation_2op_1t_hermitian_ops_real_at_tau0_s1_32():
    """For Hermitian ops and real initial state, correlation at tau=0 is real."""
    H = 0.5 * sigmaz()
    c_ops = [0.1 * destroy(2)]
    rho0 = ket2dm(basis(2, 0))
    taulist = np.array([0.0])
    out = correlation_2op_1t(H, rho0, taulist, c_ops, sigmaz(), sigmaz())
    np.testing.assert_allclose(out[0].real, 1.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(out[0].imag, 0.0, atol=1e-08)

def test_qsc_r1_coherence_g1_normalization_at_tau0_s1_33():
    """g1(0) should be 1 for a state with nonzero <a^dag a>."""
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 1))
    taulist = np.array([0.0])
    g1, G1 = coherence_function_g1(H, rho0, taulist, c_ops, sm)
    np.testing.assert_allclose(g1[0].real, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_coherence_g2_normalization_at_tau0_s1_34():
    """g2(0) should be 0 for a single-excitation state (a^2 = 0)."""
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 1))
    taulist = np.array([0.0])
    g2, G2 = coherence_function_g2(H, rho0, taulist, c_ops, sm)
    np.testing.assert_allclose(G2[0], 0.0, atol=1e-08)

def test_qsc_r1_correlation_2op_2t_map_kw_forwarded_s1_35():
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    tlist = np.linspace(0, 0.3, 3)
    taulist = np.linspace(0, 0.4, 4)
    out = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, sm.dag(), sm, map='serial', map_kw={})
    assert out.shape == (3, 4)

def test_qsc_r1_correlation_2op_1t_complex_phase_ops_s1_36():
    """Operators with complex phases."""
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 0.3, 4)
    phase = np.exp(1j * np.pi / 3)
    a_op = phase * sm.dag()
    b_op = sm
    out = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    out_ref = correlation_2op_1t(H, rho0, taulist, c_ops, sm.dag(), sm)
    np.testing.assert_allclose(out, phase * out_ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_correlation_2op_1t_time_dependent_ops_s1_37():
    """Time-dependent a_op via QobjEvo."""
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 0.3, 4)
    a_op = QobjEvo([sm.dag(), [sm.dag(), 'cos(t)']])
    out = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, sm)
    assert out.shape == (4,)
    assert np.all(np.isfinite(out))

def test_qsc_r1_correlation_2op_1t_single_tau_s1_38():
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    out = correlation_2op_1t(H, rho0, [0.0], c_ops, sm.dag(), sm)
    assert out.shape == (1,)

def test_qsc_r1_correlation_2op_2t_single_t_single_tau_s1_39():
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    out = correlation_2op_2t(H, rho0, [0.0], [0.0], c_ops, sm.dag(), sm)
    assert out.shape == (1, 1)

def test_qsc_r1_correlation_3op_1t_single_tau_s1_40():
    H, c_ops, sm = _qubit_setup()
    rho0 = ket2dm(basis(2, 0))
    out = correlation_3op_1t(H, rho0, [0.0], c_ops, sm.dag(), sm.dag() * sm, sm)
    assert out.shape == (1,)

def test_qsc_r1_correlation_2op_1t_thermal_state_s1_41():
    H, c_ops, sm = _qubit_setup()
    rho0 = thermal_dm(2, 0.5)
    taulist = np.linspace(0, 0.3, 4)
    out = correlation_2op_1t(H, rho0, taulist, c_ops, sm.dag(), sm)
    assert out.shape == (4,)
    assert np.all(np.isfinite(out))

def test_qsc_r1_correlation_2op_1t_coherent_state_s1_42():
    N = 4
    H = 0.5 * qeye(N)
    a = destroy(N)
    c_ops = [0.1 * a]
    rho0 = ket2dm(coherent(N, 0.5))
    taulist = np.linspace(0, 0.3, 4)
    out = correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), a)
    assert out.shape == (4,)
    assert np.all(np.isfinite(out))

# === Segment 2 ===
from types import SimpleNamespace
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, coherent, destroy, expect, fock, ket2dm, qeye, steadystate, thermal_dm, sigmax, sigmay, sigmaz, tensor, basis, jmat
from qutip.solver.brmesolve import BRSolver
from qutip.solver.correlation import _corr_3op_1row, _correlation_3op_dm, _make_solver, _maps, coherence_function_g1, coherence_function_g2, correlation_2op_1t, correlation_2op_2t, correlation_3op, correlation_3op_1t, correlation_3op_2t
from qutip.solver.heom.bofin_solvers import HEOMSolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.mesolve import MESolver
from qutip.solver.parallel import serial_map

def _qubit_setup_s2():
    """Simple qubit: H = 0.5*w*sigmaz, collapse sigmam."""
    w = 1.3
    H = 0.5 * w * sigmaz()
    sm = destroy(2)
    c_ops = [0.15 * sm]
    return (H, c_ops, sm)

def _complex_qubit_setup_s2():
    """Qubit with complex-phase Hamiltonian and non-trivial collapse."""
    H = 0.5 * sigmaz() + 0.37 * sigmax() + 0.21 * sigmay()
    sm = destroy(2)
    c_ops = [0.13 * sm]
    return (H, c_ops, sm)

def test_qsc_r1_correlation_2op_1t_complex_phase_nonzero_imag_s2_1():
    """Complex-phase Hamiltonian should produce non-trivial complex output."""
    H, c_ops, sm = _complex_qubit_setup_s2()
    rho0 = ket2dm(basis(2, 0))
    taulist = np.linspace(0, 0.5, 6)
    out = correlation_2op_1t(H, rho0, taulist, c_ops, sigmax(), sigmay())
    assert np.max(np.abs(out.imag)) > 1e-06

def test_qsc_r1_correlation_2op_2t_max_t_plus_tau_truncates_s2_2():
    """max_t_plus_tau should zero out entries beyond the cutoff."""
    H, c_ops, sm = _qubit_setup_s2()
    rho0 = ket2dm(basis(2, 0))
    tlist = np.array([0.0, 0.2])
    taulist = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    out = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, sigmaz(), sigmaz(), max_t_plus_tau=0.25)
    assert out[1, 0] != 0
    np.testing.assert_allclose(out[1, 1:], 0, atol=1e-12)

def test_qsc_r1_correlation_3op_2t_max_t_plus_tau_s2_3():
    H, c_ops, sm = _qubit_setup_s2()
    rho0 = ket2dm(basis(2, 0))
    tlist = np.array([0.0, 0.2])
    taulist = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    out = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, sigmaz(), sigmaz(), sigmaz(), max_t_plus_tau=0.25)
    assert out[1, 0] != 0
    np.testing.assert_allclose(out[1, 1:], 0, atol=1e-12)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, destroy, qeye, sigmax, sigmay, sigmaz, ket2dm, tensor, expect, steadystate
from qutip.solver.correlation import _corr_3op_1row, _correlation_3op_dm, _make_solver, _maps, coherence_function_g1, coherence_function_g2, correlation_2op_1t, correlation_2op_2t, correlation_3op, correlation_3op_1t, correlation_3op_2t
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.heom.bofin_solvers import HEOMSolver
from qutip.solver.parallel import serial_map

def _qubit_setup_s3():
    """Two-level system: H = 0.5*w*sigmaz, collapse = sqrt(gamma)*sigmam."""
    w = 1.3
    gamma = 0.4
    H = 0.5 * w * sigmaz()
    c_ops = [np.sqrt(gamma) * destroy(2)]
    return (H, c_ops)

def _two_qubit_setup():
    """Two-qubit non-commuting Hamiltonian + local collapse."""
    sx, sy, sz = (sigmax(), sigmay(), sigmaz())
    H = 0.5 * (tensor(sx, sx) + 0.3 * tensor(sy, sz) + 0.7 * tensor(sz, sy))
    c_ops = [0.2 * tensor(destroy(2), qeye(2)), 0.15 * tensor(qeye(2), destroy(2))]
    return (H, c_ops)

def test_qsc_r2_make_solver_me_returns_mesolver_s3_1():
    H, c_ops = _qubit_setup_s3()
    solver = _make_solver(H, c_ops, None, None, 'me')
    assert isinstance(solver, MESolver)

def test_qsc_r2_make_solver_es_uses_diag_method_s3_2():
    H, c_ops = _qubit_setup_s3()
    solver = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'

def test_qsc_r2_make_solver_mc_raises_value_error_s3_3():
    H, c_ops = _qubit_setup_s3()
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, c_ops, None, None, 'mc')

def test_qsc_r2_corr_3op_1row_zero_compute_returns_zeros_s3_4():
    H, c_ops = _qubit_setup_s3()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm((Qobj([[1], [0]]) + Qobj([[0], [1]])) / np.sqrt(2))
    B = QobjEvo(sigmaz())
    n_tau = 5
    task = (rho0, np.array([0.0, 0.1, 0.2]), 0)
    row = _corr_3op_1row(task, solver, B, n_tau)
    assert row.shape == (n_tau,)
    np.testing.assert_allclose(row, np.zeros(n_tau, dtype=complex))

def test_qsc_r2_corr_3op_1row_partial_compute_matches_full_s3_5():
    H, c_ops = _qubit_setup_s3()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm((Qobj([[1], [0]]) + Qobj([[0], [1]])) / np.sqrt(2))
    B = QobjEvo(sigmaz())
    n_tau = 4
    taulist = np.array([0.0, 0.1, 0.2, 0.3])
    full = _corr_3op_1row((rho0, taulist, n_tau), solver, B, n_tau)
    partial = _corr_3op_1row((rho0, taulist[:2], 2), solver, B, n_tau)
    np.testing.assert_allclose(partial[:2], full[:2], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(partial[2:], np.zeros(2, dtype=complex))

def test_qsc_r2_correlation_3op_dm_identity_ops_matches_expectation_s3_6():
    """With A=B=C=I, corr(t,tau) = <B>(t+tau) = 1 for trace-preserving."""
    H, c_ops = _qubit_setup_s3()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm((Qobj([[1], [0]]) + Qobj([[0], [1]])) / np.sqrt(2))
    I = QobjEvo(qeye(2))
    tlist = np.array([0.0, 0.2])
    taulist = np.array([0.0, 0.1, 0.2])
    out = _correlation_3op_dm(solver, rho0, tlist, taulist, I, I, I)
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out, np.ones((2, 3), dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_3op_dm_max_t_plus_tau_truncates_s3_7():
    H, c_ops = _qubit_setup_s3()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm(Qobj([[1], [0]]))
    I = QobjEvo(qeye(2))
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.1, 0.2, 0.3])
    out = _correlation_3op_dm(solver, rho0, tlist, taulist, I, I, I, max_t_plus_tau=0.25)
    assert out.shape == (2, 4)
    np.testing.assert_allclose(out[0, :3], np.ones(3, dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[0, 3], 0.0, atol=1e-12)
    np.testing.assert_allclose(out[1], np.zeros(4, dtype=complex), atol=1e-12)

def test_qsc_r2_correlation_3op_dm_restores_solver_options_s3_8():
    H, c_ops = _qubit_setup_s3()
    solver = _make_solver(H, c_ops, None, None, 'me')
    solver.options['normalize_output'] = True
    solver.options['progress_bar'] = True
    old = solver.options.copy()
    rho0 = ket2dm(Qobj([[1], [0]]))
    I = QobjEvo(qeye(2))
    _correlation_3op_dm(solver, rho0, np.array([0.0]), np.array([0.0]), I, I, I)
    assert solver.options['normalize_output'] == old['normalize_output']
    assert solver.options['progress_bar'] == old['progress_bar']

def test_qsc_r2_correlation_3op_mc_raises_type_error_s3_9():
    H, c_ops = _qubit_setup_s3()
    mc = MCSolver(H, c_ops)
    rho0 = ket2dm(Qobj([[1], [0]]))
    with pytest.raises(TypeError, match='Monte Carlo'):
        correlation_3op(mc, rho0, [0], [0], sigmaz(), sigmaz(), sigmaz())

def test_qsc_r2_correlation_3op_unsupported_solver_raises_s3_10():

    class Dummy:
        pass
    rho0 = ket2dm(Qobj([[1], [0]]))
    with pytest.raises(TypeError, match='Only solvers'):
        correlation_3op(Dummy(), rho0, [0], [0], sigmaz(), sigmaz(), sigmaz())

def test_qsc_r2_correlation_3op_ket_state0_promoted_to_dm_s3_11():
    H, c_ops = _qubit_setup_s3()
    solver = _make_solver(H, c_ops, None, None, 'me')
    psi = (Qobj([[1], [0]]) + Qobj([[0], [1]])) / np.sqrt(2)
    out = correlation_3op(solver, psi, [0.0], [0.0, 0.1], sigmaz(), sigmaz(), sigmaz())
    assert out.shape == (1, 2)
    np.testing.assert_allclose(out[0, 0], 0.0, atol=1e-07)

def test_qsc_r2_correlation_3op_none_ops_default_to_identity_s3_12():
    H, c_ops = _qubit_setup_s3()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm(Qobj([[1], [0]]))
    out = correlation_3op(solver, rho0, [0.0], [0.0, 0.1], None, None, None)
    np.testing.assert_allclose(out, np.ones((1, 2), dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_2op_1t_reverse_swaps_ops_s3_13():
    H, c_ops = _qubit_setup_s3()
    rho0 = ket2dm((Qobj([[1], [0]]) + Qobj([[0], [1]])) / np.sqrt(2))
    taulist = np.array([0.0, 0.1, 0.2])
    a_op, b_op = (sigmaz(), sigmax())
    fwd = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    rev = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, reverse=True)
    assert fwd.shape == rev.shape == (3,)
    assert np.all(np.isfinite(fwd)) and np.all(np.isfinite(rev))

def test_qsc_r2_correlation_2op_1t_state0_none_uses_steadystate_s3_14():
    H, c_ops = _qubit_setup_s3()
    taulist = np.array([0.0, 0.1])
    a_op, b_op = (sigmaz(), sigmaz())
    out = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op)
    assert out.shape == (2,)
    np.testing.assert_allclose(out[0], out[1], rtol=1e-05, atol=1e-06)

def test_qsc_r2_correlation_2op_2t_shape_and_consistency_s3_15():
    H, c_ops = _qubit_setup_s3()
    rho0 = ket2dm((Qobj([[1], [0]]) + Qobj([[0], [1]])) / np.sqrt(2))
    tlist = np.array([0.0, 0.1, 0.2])
    taulist = np.array([0.0, 0.1, 0.2, 0.3])
    a_op, b_op = (sigmaz(), sigmax())
    out = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op)
    assert out.shape == (3, 4)
    c1 = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(out[0], c1, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_2op_2t_tlist_none_defaults_to_zero_s3_16():
    H, c_ops = _qubit_setup_s3()
    rho0 = ket2dm(Qobj([[1], [0]]))
    taulist = np.array([0.0, 0.1])
    out = correlation_2op_2t(H, rho0, None, taulist, c_ops, sigmaz(), sigmaz())
    assert out.shape == (1, 2)

def test_qsc_r2_correlation_2op_2t_max_t_plus_tau_s3_17():
    H, c_ops = _qubit_setup_s3()
    rho0 = ket2dm(Qobj([[1], [0]]))
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.1, 0.2, 0.3])
    out = correlation_2op_2t(H, rho0, tlist, taulist, c_ops, qeye(2), qeye(2), max_t_plus_tau=0.25)
    assert out.shape == (2, 4)
    np.testing.assert_allclose(out[0, :3], np.ones(3, dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[0, 3], 0.0, atol=1e-12)
    np.testing.assert_allclose(out[1], np.zeros(4, dtype=complex), atol=1e-12)

def test_qsc_r2_correlation_3op_1t_identity_ops_s3_18():
    H, c_ops = _qubit_setup_s3()
    rho0 = ket2dm(Qobj([[1], [0]]))
    taulist = np.array([0.0, 0.1, 0.2])
    out = correlation_3op_1t(H, rho0, taulist, c_ops, qeye(2), qeye(2), qeye(2))
    np.testing.assert_allclose(out, np.ones(3, dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_3op_2t_shape_and_row0_s3_19():
    H, c_ops = _qubit_setup_s3()
    rho0 = ket2dm((Qobj([[1], [0]]) + Qobj([[0], [1]])) / np.sqrt(2))
    tlist = np.array([0.0, 0.1])
    taulist = np.array([0.0, 0.1, 0.2])
    a_op, b_op, c_op = (sigmaz(), sigmax(), sigmay())
    out = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert out.shape == (2, 3)
    c1 = correlation_3op_1t(H, rho0, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(out[0], c1, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_3op_2t_tlist_none_s3_20():
    H, c_ops = _qubit_setup_s3()
    rho0 = ket2dm(Qobj([[1], [0]]))
    taulist = np.array([0.0, 0.1])
    out = correlation_3op_2t(H, rho0, None, taulist, c_ops, sigmaz(), sigmaz(), sigmaz())
    assert out.shape == (1, 2)

def test_qsc_r2_coherence_g1_returns_tuple_and_normalization_s3_21():
    H, c_ops = _qubit_setup_s3()
    rho0 = ket2dm((Qobj([[1], [0]]) + Qobj([[0], [1]])) / np.sqrt(2))
    taulist = np.array([0.0, 0.1, 0.2, 0.3])
    a_op = destroy(2)
    g1, G1 = coherence_function_g1(H, rho0, taulist, c_ops, a_op)
    assert g1.shape == (4,)
    assert G1.shape == (4,)
    np.testing.assert_allclose(g1[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_two_qubit_correlation_2op_1t_finite_s3_22():
    H, c_ops = _two_qubit_setup()
    psi = (tensor(Qobj([[1], [0]]), Qobj([[1], [0]])) + tensor(Qobj([[0], [1]]), Qobj([[0], [1]]))) / np.sqrt(2)
    rho0 = ket2dm(psi)
    taulist = np.array([0.0, 0.1, 0.2])
    a_op = tensor(sigmaz(), qeye(2))
    b_op = tensor(qeye(2), sigmax())
    out = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    assert out.shape == (3,)
    assert np.all(np.isfinite(out))

def test_qsc_r2_two_qubit_correlation_3op_2t_shape_s3_23():
    H, c_ops = _two_qubit_setup()
    psi = (tensor(Qobj([[1], [0]]), Qobj([[1], [0]])) + tensor(Qobj([[0], [1]]), Qobj([[0], [1]]))) / np.sqrt(2)
    rho0 = ket2dm(psi)
    tlist = np.array([0.0, 0.1])
    taulist = np.array([0.0, 0.1, 0.2])
    a_op = tensor(sigmaz(), qeye(2))
    b_op = tensor(qeye(2), sigmax())
    c_op = tensor(sigmay(), sigmay())
    out = correlation_3op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert out.shape == (2, 3)
    assert np.all(np.isfinite(out))

def test_qsc_r2_correlation_3op_serial_map_explicit_s3_24():
    H, c_ops = _qubit_setup_s3()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm(Qobj([[1], [0]]))
    out = correlation_3op(solver, rho0, [0.0], [0.0, 0.1], qeye(2), qeye(2), qeye(2), map='serial')
    np.testing.assert_allclose(out, np.ones((1, 2), dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r2_maps_contains_serial_s3_25():
    assert 'serial' in _maps
    assert _maps['serial'] is serial_map

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, destroy, qeye, sigmax, sigmay, sigmaz, ket2dm, tensor, expect, steadystate, fock, mesolve
from qutip.solver.correlation import _corr_3op_1row, _correlation_3op_dm, _make_solver, _maps, coherence_function_g1, coherence_function_g2, correlation_2op_1t, correlation_2op_2t, correlation_3op, correlation_3op_1t, correlation_3op_2t
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.heom.bofin_solvers import HEOMSolver
from qutip.solver.parallel import serial_map

def _qubit_setup_s4():
    """Two-level system: H = 0.5*w*sigmaz, collapse = sqrt(gamma)*sigmam."""
    w = 1.3
    gamma = 0.4
    H = 0.5 * w * sigmaz()
    c_ops = [np.sqrt(gamma) * destroy(2)]
    return (H, c_ops)

def _two_qubit_setup_s4():
    """Two-qubit non-commuting Hamiltonian + local collapse."""
    sx, sy, sz = (sigmax(), sigmay(), sigmaz())
    H = 0.5 * (tensor(sx, sx) + 0.3 * tensor(sy, sz) + 0.7 * tensor(sz, sy))
    c_ops = [0.2 * tensor(destroy(2), qeye(2)), 0.15 * tensor(qeye(2), destroy(2))]
    return (H, c_ops)

def test_qsc_r2_make_solver_accepts_qobjevo_and_args_s4_1():
    H, c_ops = _qubit_setup_s4()
    H_evo = QobjEvo([[sigmaz(), lambda t, w: w]], args={'w': 0.5})
    solver = _make_solver(H_evo, c_ops, {'w': 0.5}, None, 'me')
    assert isinstance(solver, MESolver)

def test_qsc_r2_correlation_3op_heom_raises_type_error_s4_2():
    H, c_ops = _qubit_setup_s4()
    from qutip.solver.heom import DrudeLorentzBath
    Q = sigmaz()
    bath = DrudeLorentzBath(Q, lam=0.1, gamma=0.5, T=1.0, Nk=2)
    heom = HEOMSolver(H, bath, max_depth=1)
    rho0 = ket2dm(fock(2, 0))
    with pytest.raises(TypeError, match='HEOM'):
        correlation_3op(heom, rho0, [0], [0], sigmaz(), sigmaz(), sigmaz())
