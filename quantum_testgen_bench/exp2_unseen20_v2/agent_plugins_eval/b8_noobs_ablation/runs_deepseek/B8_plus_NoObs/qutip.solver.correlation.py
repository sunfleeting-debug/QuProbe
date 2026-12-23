# === Segment 0 ===
"""Deterministic, self-contained pytest suite for :mod:`qutip.solver.correlation`.

All symbols under test are imported from the *installed* package
``qutip.solver.correlation`` (never from ``target_source_readonly``).
"""
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, basis, expect, mesolve, qeye, sigmam, sigmap, sigmaz, steadystate
from qutip.solver import correlation as corr
from qutip.solver.brmesolve import BRSolver
from qutip.solver.heom import DrudeLorentzBath, HEOMSolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.mesolve import MESolver
from qutip.solver.parallel import serial_map
W0 = 1.0
GAMMA = 0.3

@pytest.fixture
def tls():
    """A damped two-level system with a nonzero reference expectation."""
    H = 0.5 * W0 * sigmaz()
    psi0 = basis(2, 0)
    rho0 = psi0.proj()
    c_ops = [np.sqrt(GAMMA) * sigmam()]
    taulist = np.linspace(0.0, 5.0, 16)
    return {'H': H, 'psi0': psi0, 'rho0': rho0, 'c_ops': c_ops, 'taulist': taulist}

@pytest.fixture
def thermal_tls():
    """Two-level system coupled to a thermal bath (nonzero steady-state n)."""
    H = 0.5 * W0 * sigmaz()
    c_ops = [np.sqrt(0.3) * sigmam(), np.sqrt(0.12) * sigmap()]
    taulist = np.linspace(0.0, 5.0, 16)
    return {'H': H, 'c_ops': c_ops, 'taulist': taulist, 'ss': steadystate(H, c_ops)}

def qrm_1t(H, rho0, taulist, c_ops, a_op, b_op):
    """Reference ``<A(t+tau) B(t)>`` via the quantum regression theorem."""
    rho_mod = b_op @ rho0
    res = mesolve(H, rho_mod, taulist, c_ops, e_ops=[a_op], options={'normalize_output': False})
    return np.asarray(res.expect[0])

def test_all_exports_are_present_and_callable_s0_1():
    expected = {'correlation_3op', 'correlation_2op_1t', 'correlation_2op_2t', 'correlation_3op_1t', 'correlation_3op_2t', 'coherence_function_g1', 'coherence_function_g2'}
    assert expected.issubset(set(corr.__all__))
    for name in expected:
        assert callable(getattr(corr, name))

def test_reexported_dependencies_s0_2():
    assert corr.expect is expect
    assert corr.Qobj is Qobj
    assert corr.isket is not None
    assert corr.serial_map is serial_map

def test_make_solver_me_returns_mesolver_s0_3(tls):
    solver = corr._make_solver(tls['H'], tls['c_ops'], None, None, 'me')
    assert isinstance(solver, MESolver)

def test_make_solver_es_forces_diag_method_s0_4(tls):
    solver = corr._make_solver(tls['H'], tls['c_ops'], None, None, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'

def test_make_solver_mc_raises_value_error_s0_5(tls):
    with pytest.raises(ValueError, match='MC solver for correlation'):
        corr._make_solver(tls['H'], tls['c_ops'], None, None, 'mc')

def test_make_solver_unknown_name_raises_s0_6(tls):
    with pytest.raises(UnboundLocalError):
        corr._make_solver(tls['H'], tls['c_ops'], None, None, 'not-a-solver')

def test_make_solver_accepts_pythonic_args_callable_s0_7():

    def Hf(t, w):
        return 0.5 * w * sigmaz()
    solver = corr._make_solver(Hf, [sigmam()], {'w': 2.0}, None, 'me')
    assert isinstance(solver, MESolver)

def test_2op_1t_shape_and_dtype_s0_8(tls):
    g = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    assert isinstance(g, np.ndarray)
    assert g.shape == tls['taulist'].shape
    assert np.iscomplexobj(g)

def test_2op_1t_zero_tau_value_s0_9(tls):
    g = corr.correlation_2op_1t(tls['H'], tls['rho0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    assert g[0] == pytest.approx(expect(sigmap() * sigmam(), tls['rho0']))

def test_2op_1t_matches_quantum_regression_s0_10(tls):
    g = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    ref = qrm_1t(tls['H'], tls['rho0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    assert np.allclose(g, ref, atol=1e-06)

def test_2op_1t_reverse_matches_quantum_regression_s0_11(tls):
    g = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam(), reverse=True)
    rho_mod = tls['rho0'] @ sigmap()
    ref = np.asarray(mesolve(tls['H'], rho_mod, tls['taulist'], tls['c_ops'], e_ops=[sigmam()], options={'normalize_output': False}).expect[0])
    assert np.allclose(g, ref, atol=1e-06)

def test_2op_1t_reverse_differs_from_forward_s0_12(tls):
    fwd = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    rev = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam(), reverse=True)
    assert not np.allclose(fwd, rev)

def test_2op_1t_identity_operators_s0_13(tls):
    g = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], qeye(2), qeye(2))
    assert np.allclose(g, 1.0, atol=1e-06)

def test_2op_1t_state0_none_uses_steady_state_s0_14(tls):
    got = corr.correlation_2op_1t(tls['H'], None, tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    ss = steadystate(tls['H'], tls['c_ops'])
    ref = corr.correlation_2op_1t(tls['H'], ss, tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    assert np.allclose(got, ref, atol=1e-06)

def test_2op_1t_es_agrees_with_me_s0_15(tls):
    me = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam(), solver='me')
    es = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam(), solver='es')
    assert np.allclose(me, es, atol=0.0001)

def test_2op_1t_accepts_list_taulist_s0_16(tls):
    tlist = list(tls['taulist'])
    g = corr.correlation_2op_1t(tls['H'], tls['psi0'], tlist, tls['c_ops'], sigmap(), sigmam())
    assert g.shape == (len(tlist),)

def test_2op_1t_with_args_time_dependent_s0_17(tls):

    def Hf(t, w):
        return 0.5 * w * sigmaz()
    g = corr.correlation_2op_1t(Hf, tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam(), args={'w': W0})
    ref = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    assert np.allclose(g, ref, atol=1e-06)

def test_2op_1t_mc_solver_raises_s0_18(tls):
    with pytest.raises(ValueError, match='MC solver for correlation'):
        corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam(), solver='mc')

def test_2op_2t_shape_s0_19(tls):
    tlist = [0.0, 1.0, 2.0]
    m = corr.correlation_2op_2t(tls['H'], tls['psi0'], tlist, tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    assert m.shape == (len(tlist), tls['taulist'].size)

def test_2op_2t_tlist_none_defaults_to_single_row_s0_20(tls):
    m = corr.correlation_2op_2t(tls['H'], tls['psi0'], None, tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    assert m.shape == (1, tls['taulist'].size)

def test_2op_2t_single_tlist_row_equals_2op_1t_s0_21(tls):
    g = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    m = corr.correlation_2op_2t(tls['H'], tls['psi0'], [0.0], tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    assert np.allclose(m[0], g, atol=1e-07)

def test_2op_2t_steady_state_rows_are_equal_s0_22(tls):
    ss = steadystate(tls['H'], tls['c_ops'])
    tlist = [0.0, 0.5, 1.5, 3.0]
    m = corr.correlation_2op_2t(tls['H'], ss, tlist, tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    for row in m[1:]:
        assert np.allclose(row, m[0], atol=1e-05)

def test_2op_2t_state0_none_s0_23(tls):
    got = corr.correlation_2op_2t(tls['H'], None, [0.0, 1.0], tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    ss = steadystate(tls['H'], tls['c_ops'])
    ref = corr.correlation_2op_2t(tls['H'], ss, [0.0, 1.0], tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    assert np.allclose(got, ref, atol=1e-06)

def test_2op_2t_max_t_plus_tau_zero_pads_s0_24(tls):
    tlist = [0.0, 1.0, 2.0]
    max_t = 3.0
    full = corr.correlation_2op_2t(tls['H'], tls['psi0'], tlist, tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    limited = corr.correlation_2op_2t(tls['H'], tls['psi0'], tlist, tls['taulist'], tls['c_ops'], sigmap(), sigmam(), max_t_plus_tau=max_t)
    for i, t in enumerate(tlist):
        n = int(np.searchsorted(tls['taulist'], max_t - t, side='right'))
        assert np.allclose(limited[i, :n], full[i, :n], atol=1e-07)
        assert np.all(limited[i, n:] == 0)

def test_3op_1t_shape_and_zero_tau_s0_25(tls):
    g = corr.correlation_3op_1t(tls['H'], tls['rho0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam(), sigmap())
    assert g.shape == tls['taulist'].shape
    assert g[0] == pytest.approx(expect(sigmap() * sigmam() * sigmap(), tls['rho0']))

def test_3op_1t_state0_none_s0_26(tls):
    got = corr.correlation_3op_1t(tls['H'], None, tls['taulist'], tls['c_ops'], sigmap(), sigmam(), sigmap())
    ss = steadystate(tls['H'], tls['c_ops'])
    ref = corr.correlation_3op_1t(tls['H'], ss, tls['taulist'], tls['c_ops'], sigmap(), sigmam(), sigmap())
    assert np.allclose(got, ref, atol=1e-06)

def test_3op_2t_shape_and_tlist_none_s0_27(tls):
    tlist = [0.0, 1.0]
    m = corr.correlation_3op_2t(tls['H'], tls['psi0'], tlist, tls['taulist'], tls['c_ops'], sigmap(), sigmam(), sigmap())
    assert m.shape == (len(tlist), tls['taulist'].size)
    m0 = corr.correlation_3op_2t(tls['H'], tls['psi0'], None, tls['taulist'], tls['c_ops'], sigmap(), sigmam(), sigmap())
    assert m0.shape == (1, tls['taulist'].size)

def test_3op_2t_single_tlist_row_equals_3op_1t_s0_28(tls):
    g = corr.correlation_3op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam(), sigmap())
    m = corr.correlation_3op_2t(tls['H'], tls['psi0'], [0.0], tls['taulist'], tls['c_ops'], sigmap(), sigmam(), sigmap())
    assert np.allclose(m[0], g, atol=1e-07)

def test_g1_returns_tuple_and_normalization_s0_29(thermal_tls):
    H, c_ops, tau, ss = (thermal_tls['H'], thermal_tls['c_ops'], thermal_tls['taulist'], thermal_tls['ss'])
    g1, G1 = corr.coherence_function_g1(H, ss, tau, c_ops, sigmam())
    assert g1.shape == tau.shape
    assert G1.shape == tau.shape
    assert g1[0] == pytest.approx(1.0)
    n0 = expect(sigmam().dag() * sigmam(), ss)
    assert np.allclose(g1, G1 / n0, atol=1e-06)

def test_g1_state0_none_matches_explicit_steady_state_s0_30(thermal_tls):
    H, c_ops, tau, ss = (thermal_tls['H'], thermal_tls['c_ops'], thermal_tls['taulist'], thermal_tls['ss'])
    got = corr.coherence_function_g1(H, None, tau, c_ops, sigmam())
    ref = corr.coherence_function_g1(H, ss, tau, c_ops, sigmam())
    assert np.allclose(got[0], ref[0], atol=1e-06)
    assert np.allclose(got[1], ref[1], atol=1e-06)

def test_g2_returns_tuple_and_normalization_s0_31(thermal_tls):
    H, c_ops, tau, ss = (thermal_tls['H'], thermal_tls['c_ops'], thermal_tls['taulist'], thermal_tls['ss'])
    g2, G2 = corr.coherence_function_g2(H, ss, tau, c_ops, sigmam())
    assert g2.shape == tau.shape
    assert G2.shape == tau.shape
    n0 = expect(sigmam().dag() * sigmam(), ss)
    n = np.asarray(mesolve(H, ss, tau, c_ops).states)
    n_t = np.array([expect(state, sigmam().dag() * sigmam()) for state in n])
    assert np.allclose(g2, G2 / (n0 * n_t), atol=1e-06)
    assert G2[0] == pytest.approx(0.0, abs=1e-08)
    assert g2[0] == pytest.approx(0.0, abs=1e-08)

def test_g2_state0_none_matches_explicit_steady_state_s0_32(thermal_tls):
    H, c_ops, tau, ss = (thermal_tls['H'], thermal_tls['c_ops'], thermal_tls['taulist'], thermal_tls['ss'])
    got = corr.coherence_function_g2(H, None, tau, c_ops, sigmam())
    ref = corr.coherence_function_g2(H, ss, tau, c_ops, sigmam())
    assert np.allclose(got[0], ref[0], atol=1e-06)
    assert np.allclose(got[1], ref[1], atol=1e-06)

def test_3op_with_mesolver_shape_and_ket_input_s0_33(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    tlist = [0.0, 1.0, 2.0]
    out = corr.correlation_3op(solver, tls['psi0'], tlist, tls['taulist'], sigmap(), sigmam())
    assert out.shape == (len(tlist), tls['taulist'].size)
    assert np.iscomplexobj(out)

def test_3op_ket_and_dm_inputs_agree_s0_34(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    tlist = [0.0, 1.0]
    from_ket = corr.correlation_3op(solver, tls['psi0'], tlist, tls['taulist'], sigmap(), sigmam())
    from_dm = corr.correlation_3op(solver, tls['rho0'], tlist, tls['taulist'], sigmap(), sigmam())
    assert np.allclose(from_ket, from_dm, atol=1e-07)

def test_3op_default_identity_operators_give_trace_s0_35(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    out = corr.correlation_3op(solver, tls['rho0'], [0.0], tls['taulist'])
    assert np.allclose(out[0], 1.0, atol=1e-06)

def test_3op_integer_identity_operators_s0_36(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    out = corr.correlation_3op(solver, tls['rho0'], [0.0], tls['taulist'], 1, 1, 1)
    assert np.allclose(out[0], 1.0, atol=1e-06)

def test_3op_preserves_solver_options_s0_37(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    before = dict(solver.options)
    corr.correlation_3op(solver, tls['rho0'], [0.0], tls['taulist'], sigmap(), sigmam())
    after = dict(solver.options)
    assert after == before

def test_3op_restores_options_on_exception_s0_38(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    before = dict(solver.options)

    def boom_map(func, tasks, task_args=None, progress_bar=None, progress_bar_kwargs=None, map_kw=None):
        raise RuntimeError('boom')
    with pytest.raises(RuntimeError, match='boom'):
        corr._correlation_3op_dm(solver, tls['rho0'], [0.0], tls['taulist'], QobjEvo(qeye(2)), QobjEvo(sigmap()), QobjEvo(qeye(2)), map_func=boom_map)
    assert dict(solver.options) == before

def test_3op_map_serial_explicit_s0_39(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    out = corr.correlation_3op(solver, tls['rho0'], [0.0, 1.0], tls['taulist'], sigmap(), sigmam(), map='serial')
    assert out.shape == (2, tls['taulist'].size)

def test_3op_unknown_map_raises_keyerror_s0_40(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    with pytest.raises(KeyError):
        corr.correlation_3op(solver, tls['rho0'], [0.0], tls['taulist'], sigmap(), sigmam(), map='definitely_not_a_map')

def test_3op_mc_solver_typeerror_s0_41(tls):
    solver = MCSolver(tls['H'], tls['c_ops'])
    with pytest.raises(TypeError, match='Monte Carlo support for correlation'):
        corr.correlation_3op(solver, tls['rho0'], [0.0], tls['taulist'], sigmap(), sigmam())

def test_3op_heom_solver_typeerror_s0_42(tls):
    bath = DrudeLorentzBath(sigmam(), lam=0.1, gamma=1.0, T=1.0, Nk=2)
    solver = HEOMSolver(tls['H'], bath, max_depth=2)
    with pytest.raises(TypeError, match='HEOM is not supported'):
        corr.correlation_3op(solver, tls['rho0'], [0.0], tls['taulist'], sigmap(), sigmam())

def test_3op_unsupported_solver_typeerror_s0_43(tls):

    class NotASolver:
        pass
    with pytest.raises(TypeError, match='Only solvers able to evolve'):
        corr.correlation_3op(NotASolver(), tls['rho0'], [0.0], tls['taulist'], sigmap(), sigmam())

def test_3op_brsolver_branch_s0_44(tls):

    def spectrum(w):
        return 0.1 * w * np.exp(-abs(w))
    solver = BRSolver(tls['H'], [(sigmam(), qutip.coefficient(spectrum))])
    out = corr.correlation_3op(solver, tls['rho0'], [0.0, 1.0], tls['taulist'], sigmap(), sigmam())
    assert out.shape == (2, tls['taulist'].size)
    assert np.iscomplexobj(out)

def test_3op_matches_2op_1t_s0_45(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    ref = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    out = corr.correlation_3op(solver, tls['psi0'], [0.0], tls['taulist'], 1, sigmap(), sigmam())
    assert np.allclose(out[0], ref, atol=1e-06)

def test_corr_3op_1row_zero_compute_returns_zeros_s0_46(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    solver.options['normalize_output'] = False
    row = corr._corr_3op_1row((tls['rho0'], np.array([]), 0), solver, QobjEvo(sigmap()), 5)
    assert row.shape == (5,)
    assert row.dtype == complex
    assert np.all(row == 0)

def test_corr_3op_1row_fills_prefix_s0_47(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    solver.options['normalize_output'] = False
    n_tau = 6
    n_compute = 3
    shifted = tls['taulist'][:n_compute]
    row = corr._corr_3op_1row((tls['rho0'], shifted, n_compute), solver, QobjEvo(sigmap()), n_tau)
    expected = solver.run(tls['rho0'], shifted, e_ops=QobjEvo(sigmap())).expect[0]
    assert np.allclose(row[:n_compute], expected, atol=1e-07)
    assert np.all(row[n_compute:] == 0)

def test_correlation_3op_dm_default_map_s0_48(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    out = corr._correlation_3op_dm(solver, tls['rho0'], [0.0, 1.0], tls['taulist'], QobjEvo(qeye(2)), QobjEvo(sigmap()), QobjEvo(sigmam()))
    assert out.shape == (2, tls['taulist'].size)
    assert np.iscomplexobj(out)

def test_2op_1t_no_collapse_matches_qrm_s0_49():
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    tau = np.linspace(0.0, 4.0, 12)
    g = corr.correlation_2op_1t(H, psi0, tau, [], sigmap(), sigmam())
    ref = qrm_1t(H, psi0.proj(), tau, [], sigmap(), sigmam())
    assert np.allclose(g, ref, atol=1e-06)
    assert np.allclose(np.abs(g), np.abs(g[0]), atol=1e-06)

def test_2op_1t_unknown_solver_raises_s0_50(tls):
    with pytest.raises(UnboundLocalError):
        corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam(), solver='bogus')

def test_2op_1t_options_method_diag_s0_51(tls):
    got = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam(), options={'method': 'diag'})
    ref = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    assert np.allclose(got, ref, atol=0.0001)

def test_2op_2t_reverse_matches_direct_s0_52(tls):
    ss = steadystate(tls['H'], tls['c_ops'])
    tlist = [0.0, 1.0]
    got = corr.correlation_2op_2t(tls['H'], ss, tlist, tls['taulist'], tls['c_ops'], sigmap(), sigmam(), reverse=True)
    rho_mod = ss @ sigmap()
    ref = np.array([mesolve(tls['H'], rho_mod, tls['taulist'] + t, tls['c_ops'], e_ops=[sigmam()], options={'normalize_output': False}).expect[0] for t in tlist])
    assert np.allclose(got, ref, atol=1e-06)

def test_3op_max_t_plus_tau_fully_skipped_row_s0_53(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    out = corr.correlation_3op(solver, tls['rho0'], [0.0, 10.0], tls['taulist'], sigmap(), sigmam(), max_t_plus_tau=3.0)
    assert np.all(out[1] == 0)
    assert np.any(out[0] != 0)

def test_3op_2t_max_t_plus_tau_zero_pads_s0_54(tls):
    tlist = [0.0, 1.0, 2.0]
    max_t = 3.0
    full = corr.correlation_3op_2t(tls['H'], tls['psi0'], tlist, tls['taulist'], tls['c_ops'], sigmap(), sigmam(), sigmap())
    limited = corr.correlation_3op_2t(tls['H'], tls['psi0'], tlist, tls['taulist'], tls['c_ops'], sigmap(), sigmam(), sigmap(), max_t_plus_tau=max_t)
    for i, t in enumerate(tlist):
        n = int(np.searchsorted(tls['taulist'], max_t - t, side='right'))
        assert np.allclose(limited[i, :n], full[i, :n], atol=1e-07)
        assert np.all(limited[i, n:] == 0)

def test_3op_accepts_explicit_qobjevo_operators_s0_55(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    out = corr.correlation_3op(solver, tls['rho0'], [0.0], tls['taulist'], QobjEvo(qeye(2)), QobjEvo(sigmap()), QobjEvo(sigmam()))
    assert out.shape == (1, tls['taulist'].size)

def test_3op_accepts_list_taulist_s0_56(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    as_list = list(tls['taulist'])
    out = corr.correlation_3op(solver, tls['rho0'], [0.0], as_list, QobjEvo(qeye(2)), QobjEvo(sigmap()), QobjEvo(sigmam()))
    assert out.shape == (1, len(as_list))
    ref = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    got = corr.correlation_3op(solver, tls['psi0'], [0.0], as_list, 1, sigmap(), sigmam())
    assert np.allclose(got[0], ref, atol=1e-06)

def test_make_solver_returns_independent_instances_s0_57(tls):
    a = corr._make_solver(tls['H'], tls['c_ops'], None, None, 'me')
    b = corr._make_solver(tls['H'], tls['c_ops'], None, None, 'me')
    assert a is not b

def test_g1_unnormalized_matches_2op_1t_s0_58(thermal_tls):
    H, c_ops, tau, ss = (thermal_tls['H'], thermal_tls['c_ops'], thermal_tls['taulist'], thermal_tls['ss'])
    _, G1 = corr.coherence_function_g1(H, ss, tau, c_ops, sigmam())
    ref = corr.correlation_2op_1t(H, ss, tau, c_ops, sigmam().dag(), sigmam())
    assert np.allclose(G1, ref, atol=1e-07)

def test_g1_es_agrees_with_me_s0_59(thermal_tls):
    H, c_ops, tau, ss = (thermal_tls['H'], thermal_tls['c_ops'], thermal_tls['taulist'], thermal_tls['ss'])
    me = corr.coherence_function_g1(H, ss, tau, c_ops, sigmam(), solver='me')
    es = corr.coherence_function_g1(H, ss, tau, c_ops, sigmam(), solver='es')
    assert np.allclose(me[0], es[0], atol=0.0001)
    assert np.allclose(me[1], es[1], atol=0.0001)

def test_2op_2t_matches_3op_wrapper_s0_60(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    tlist = [0.0, 1.0]
    direct = corr.correlation_3op(solver, tls['psi0'], tlist, tls['taulist'], 1, sigmap(), sigmam())
    wrapped = corr.correlation_2op_2t(tls['H'], tls['psi0'], tlist, tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    assert np.allclose(direct, wrapped, atol=1e-06)

def test_2op_2t_max_t_plus_tau_inf_equals_full_s0_61(tls):
    tlist = [0.0, 1.0, 2.0]
    full = corr.correlation_2op_2t(tls['H'], tls['psi0'], tlist, tls['taulist'], tls['c_ops'], sigmap(), sigmam())
    inf = corr.correlation_2op_2t(tls['H'], tls['psi0'], tlist, tls['taulist'], tls['c_ops'], sigmap(), sigmam(), max_t_plus_tau=np.inf)
    assert np.allclose(full, inf, atol=1e-07)

def test_3op_2t_steady_state_rows_are_equal_s0_62(tls):
    ss = steadystate(tls['H'], tls['c_ops'])
    tlist = [0.0, 0.5, 1.5, 3.0]
    m = corr.correlation_3op_2t(tls['H'], ss, tlist, tls['taulist'], tls['c_ops'], 1, sigmap(), 1)
    for row in m[1:]:
        assert np.allclose(row, m[0], atol=1e-05)

def test_3op_1t_wrapper_matches_lowlevel_s0_63(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    low = corr.correlation_3op(solver, tls['psi0'], [0.0], tls['taulist'], sigmap(), sigmam(), sigmap())[0]
    wrapped = corr.correlation_3op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], sigmap(), sigmam(), sigmap())
    assert np.allclose(low, wrapped, atol=1e-06)

def test_3op_2t_wrapper_matches_lowlevel_s0_64(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    tlist = [0.0, 1.0]
    low = corr.correlation_3op(solver, tls['psi0'], tlist, tls['taulist'], sigmap(), sigmam(), sigmap())
    wrapped = corr.correlation_3op_2t(tls['H'], tls['psi0'], tlist, tls['taulist'], tls['c_ops'], sigmap(), sigmam(), sigmap())
    assert np.allclose(low, wrapped, atol=1e-06)

def test_2op_1t_reverse_state0_none_uses_steady_state_s0_65(tls):
    got = corr.correlation_2op_1t(tls['H'], None, tls['taulist'], tls['c_ops'], sigmap(), sigmam(), reverse=True)
    ss = steadystate(tls['H'], tls['c_ops'])
    ref = corr.correlation_2op_1t(tls['H'], ss, tls['taulist'], tls['c_ops'], sigmap(), sigmam(), reverse=True)
    assert np.allclose(got, ref, atol=1e-06)

def test_g2_es_agrees_with_me_s0_66(thermal_tls):
    H, c_ops, tau, ss = (thermal_tls['H'], thermal_tls['c_ops'], thermal_tls['taulist'], thermal_tls['ss'])
    me = corr.coherence_function_g2(H, ss, tau, c_ops, sigmam(), solver='me')
    es = corr.coherence_function_g2(H, ss, tau, c_ops, sigmam(), solver='es')
    assert np.allclose(me[0], es[0], atol=0.0001)
    assert np.allclose(me[1], es[1], atol=0.0001)

def test_correlation_3op_taulist_as_tuple_s0_67(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    out = corr.correlation_3op(solver, tls['rho0'], [0.0], tuple(tls['taulist']), sigmap(), sigmam())
    assert out.shape == (1, tls['taulist'].size)

def test_corr_3op_1row_dtype_and_shape_full_s0_68(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    solver.options['normalize_output'] = False
    n_tau = int(tls['taulist'].size)
    row = corr._corr_3op_1row((tls['rho0'], tls['taulist'], n_tau), solver, QobjEvo(sigmap()), n_tau)
    assert row.shape == (n_tau,)
    assert np.iscomplexobj(row)
    expected = solver.run(tls['rho0'], tls['taulist'], e_ops=QobjEvo(sigmap())).expect[0]
    assert np.allclose(row, expected, atol=1e-07)

def test_make_solver_es_overrides_user_options_s0_69(tls):
    solver = corr._make_solver(tls['H'], tls['c_ops'], None, {'method': 'dopri5'}, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'

def test_3op_default_identity_operators_ket_input_s0_70(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    out = corr.correlation_3op(solver, tls['psi0'], [0.0], tls['taulist'])
    assert np.allclose(out[0], 1.0, atol=1e-06)

def test_2op_1t_reverse_identity_operators_s0_71(tls):
    g = corr.correlation_2op_1t(tls['H'], tls['psi0'], tls['taulist'], tls['c_ops'], qeye(2), qeye(2), reverse=True)
    assert np.allclose(g, 1.0, atol=1e-06)

def test_correlation_3op_dm_forwards_map_kw_s0_72(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    seen = {}

    def recording_map(func, tasks, task_args=None, progress_bar=None, progress_bar_kwargs=None, map_kw=None):
        seen['map_kw'] = map_kw
        return [func(task, *task_args) for task in tasks]
    out = corr._correlation_3op_dm(solver, tls['rho0'], [0.0], tls['taulist'], QobjEvo(qeye(2)), QobjEvo(sigmap()), QobjEvo(qeye(2)), map_func=recording_map, map_kw={'num_cpus': 2})
    assert seen['map_kw'] == {'num_cpus': 2}
    assert out.shape == (1, tls['taulist'].size)

def test_correlation_3op_dm_max_t_plus_tau_slicing_s0_73(tls):
    solver = MESolver(tls['H'], tls['c_ops'])
    tlist = [0.0, 1.0, 2.0]
    max_t = 3.0
    ops = (QobjEvo(qeye(2)), QobjEvo(sigmap()), QobjEvo(qeye(2)))
    full = corr._correlation_3op_dm(solver, tls['rho0'], tlist, tls['taulist'], *ops)
    limited = corr._correlation_3op_dm(solver, tls['rho0'], tlist, tls['taulist'], *ops, max_t_plus_tau=max_t)
    for i, t in enumerate(tlist):
        n = int(np.searchsorted(tls['taulist'], max_t - t, side='right'))
        assert np.allclose(limited[i, :n], full[i, :n], atol=1e-07)
        assert np.all(limited[i, n:] == 0)

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, basis, expect, mesolve, qeye, sigmam, sigmap, sigmaz, steadystate, tensor, destroy, num
from qutip.solver import correlation as corr
from qutip.solver.mesolve import MESolver
from qutip.solver.brmesolve import BRSolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.heom import DrudeLorentzBath, HEOMSolver

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _complex_unitary(d=2, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U)

def _complex_ket(d=2, seed=3):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1))

def test_qsc_noobs_r1_correlation_2op_1t_matches_manual_evolution_s1_1():
    """correlation_2op_1t must equal <a(tau) b(0)> computed by explicit evolution."""
    N = 3
    a = destroy(N)
    H = 0.7 * num(N) + 0.13 * (a + a.dag())
    c_ops = [0.3 * a]
    rho0 = _complex_rho(N, seed=11)
    taulist = np.linspace(0, 1.0, 6)
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), a, solver='me')
    rho_mod = a * rho0
    states = mesolve(H, rho_mod, taulist, c_ops).states
    expected = np.array([expect(s, a.dag()) for s in states], dtype=complex)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(res)) > 0.0001

def test_qsc_noobs_r1_correlation_2op_1t_reverse_swaps_operators_s1_2():
    """reverse=True must swap a_op and b_op roles."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=13)
    taulist = np.linspace(0, 0.8, 5)
    fwd = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), a, solver='me', reverse=False)
    rev = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), a, solver='me', reverse=True)
    rho_mod = rho0 * a.dag()
    states = mesolve(H, rho_mod, taulist, c_ops).states
    expected_rev = np.array([expect(s, a) for s in states], dtype=complex)
    np.testing.assert_allclose(rev, expected_rev, rtol=1e-06, atol=1e-07)
    assert not np.allclose(fwd, rev, atol=1e-08)

def test_qsc_noobs_r1_correlation_2op_1t_steady_state_default_s1_3():
    """state0=None must use steadystate(H, c_ops)."""
    N = 3
    a = destroy(N)
    H = 0.4 * num(N) + 0.1 * (a + a.dag())
    c_ops = [0.5 * a]
    taulist = np.linspace(0, 0.6, 4)
    res = corr.correlation_2op_1t(H, None, taulist, c_ops, a.dag(), a, solver='me')
    rho_ss = steadystate(H, c_ops)
    rho_mod = a * rho_ss
    states = mesolve(H, rho_mod, taulist, c_ops).states
    expected = np.array([expect(s, a.dag()) for s in states], dtype=complex)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_es_solver_matches_me_s1_4():
    """'es' solver (diag method) must agree with 'me' on the same input."""
    N = 3
    a = destroy(N)
    H = 0.6 * num(N)
    c_ops = [0.25 * a]
    rho0 = _complex_rho(N, seed=17)
    taulist = np.linspace(0, 0.7, 5)
    me = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), a, solver='me')
    es = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), a, solver='es')
    np.testing.assert_allclose(me, es, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_correlation_2op_1t_mc_solver_raises_s1_5():
    """MC solver for correlation must raise ValueError."""
    N = 2
    a = destroy(N)
    H = num(N)
    with pytest.raises(ValueError, match='MC solver'):
        corr.correlation_2op_1t(H, None, [0.0, 0.1], [a], a.dag(), a, solver='mc')

def test_qsc_noobs_r1_correlation_2op_2t_matches_manual_s1_6():
    """correlation_2op_2t must equal <a(t+tau) b(t)> for each t."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=19)
    tlist = np.array([0.0, 0.3, 0.6])
    taulist = np.linspace(0, 0.5, 4)
    res = corr.correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a.dag(), a, solver='me')
    assert res.shape == (len(tlist), len(taulist))
    states_t = mesolve(H, rho0, tlist, c_ops).states
    for i, (t, rho_t) in enumerate(zip(tlist, states_t)):
        rho_mod = a * rho_t
        states_tau = mesolve(H, rho_mod, taulist + t, c_ops).states
        expected_row = np.array([expect(s, a.dag()) for s in states_tau], dtype=complex)
        np.testing.assert_allclose(res[i], expected_row, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_tlist_none_defaults_to_zero_s1_7():
    """tlist=None must default to [0]."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=29)
    taulist = np.linspace(0, 0.5, 4)
    res = corr.correlation_2op_2t(H, rho0, None, taulist, c_ops, a.dag(), a, solver='me')
    assert res.shape == (1, len(taulist))
    res0 = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), a, solver='me')
    np.testing.assert_allclose(res[0], res0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_reverse_s1_8():
    """reverse=True must swap operator roles in 2t correlation."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=31)
    tlist = np.array([0.0, 0.3])
    taulist = np.linspace(0, 0.4, 3)
    res = corr.correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a.dag(), a, solver='me', reverse=True)
    states_t = mesolve(H, rho0, tlist, c_ops).states
    for i, (t, rho_t) in enumerate(zip(tlist, states_t)):
        rho_mod = rho_t * a.dag()
        states_tau = mesolve(H, rho_mod, taulist + t, c_ops).states
        expected_row = np.array([expect(s, a) for s in states_tau], dtype=complex)
        np.testing.assert_allclose(res[i], expected_row, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_matches_manual_s1_9():
    """correlation_3op_1t must equal <a(tau) b(0) c(0)>."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=37)
    taulist = np.linspace(0, 0.6, 5)
    res = corr.correlation_3op_1t(H, rho0, taulist, c_ops, a.dag(), a, a.dag(), solver='me')
    rho_mod = a.dag() * rho0 * a.dag()
    states = mesolve(H, rho_mod, taulist, c_ops).states
    expected = np.array([expect(s, a) for s in states], dtype=complex)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_identity_operators_s1_10():
    """Passing None/1 for operators must be treated as identity."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=41)
    taulist = np.linspace(0, 0.5, 4)
    res_none = corr.correlation_3op_1t(H, rho0, taulist, c_ops, None, a.dag(), None, solver='me')
    res_one = corr.correlation_3op_1t(H, rho0, taulist, c_ops, 1, a.dag(), 1, solver='me')
    np.testing.assert_allclose(res_none, res_one, rtol=1e-06, atol=1e-07)
    res_2op = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), qeye(N), solver='me')
    np.testing.assert_allclose(res_none, res_2op, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_2t_matches_manual_s1_11():
    """correlation_3op_2t must equal <a(t+tau) b(t) c(t)>."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=43)
    tlist = np.array([0.0, 0.3])
    taulist = np.linspace(0, 0.4, 3)
    res = corr.correlation_3op_2t(H, rho0, tlist, taulist, c_ops, a.dag(), a, a.dag(), solver='me')
    assert res.shape == (len(tlist), len(taulist))
    states_t = mesolve(H, rho0, tlist, c_ops).states
    for i, (t, rho_t) in enumerate(zip(tlist, states_t)):
        rho_mod = a.dag() * rho_t * a.dag()
        states_tau = mesolve(H, rho_mod, taulist + t, c_ops).states
        expected_row = np.array([expect(s, a) for s in states_tau], dtype=complex)
        np.testing.assert_allclose(res[i], expected_row, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g1_steady_state_default_s1_12():
    """state0=None must use steadystate for g1."""
    N = 3
    a = destroy(N)
    H = 0.4 * num(N) + 0.1 * (a + a.dag())
    c_ops = [0.5 * a]
    taulist = np.linspace(0, 0.5, 4)
    g1, G1 = corr.coherence_function_g1(H, None, taulist, c_ops, a, solver='me')
    rho_ss = steadystate(H, c_ops)
    rho_mod = a * rho_ss
    states = mesolve(H, rho_mod, taulist, c_ops).states
    expected_G1 = np.array([expect(s, a.dag()) for s in states], dtype=complex)
    np.testing.assert_allclose(G1, expected_G1, rtol=1e-06, atol=1e-07)
    n0 = expect(rho_ss, a.dag() * a)
    n_states = mesolve(H, rho_ss, taulist, c_ops).states
    n_tau = np.array([expect(s, a.dag() * a) for s in n_states], dtype=float)
    expected_g1 = expected_G1 / np.sqrt(n0 * n_tau)
    np.testing.assert_allclose(g1, expected_g1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g2_matches_definition_s1_13():
    """g2(tau) = G2(tau) / (n(0) n(tau)) with G2 = <a.dag(tau) a.dag(0) a(0) a(tau)>."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=59)
    taulist = np.linspace(0, 0.6, 5)
    g2, G2 = corr.coherence_function_g2(H, rho0, taulist, c_ops, a, solver='me')
    rho_mod = a * rho0 * a.dag()
    states = mesolve(H, rho_mod, taulist, c_ops).states
    expected_G2 = np.array([expect(s, a.dag() * a) for s in states], dtype=complex)
    np.testing.assert_allclose(G2, expected_G2, rtol=1e-06, atol=1e-07)
    n_states = mesolve(H, rho0, taulist, c_ops).states
    n_tau = np.array([expect(s, a.dag() * a) for s in n_states], dtype=float)
    n0 = expect(rho0, a.dag() * a)
    expected_g2 = expected_G2 / (n0 * n_tau)
    np.testing.assert_allclose(g2, expected_g2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g2_steady_state_default_s1_14():
    """state0=None must use steadystate for g2."""
    N = 3
    a = destroy(N)
    H = 0.4 * num(N) + 0.1 * (a + a.dag())
    c_ops = [0.5 * a]
    taulist = np.linspace(0, 0.5, 4)
    g2, G2 = corr.coherence_function_g2(H, None, taulist, c_ops, a, solver='me')
    rho_ss = steadystate(H, c_ops)
    rho_mod = a * rho_ss * a.dag()
    states = mesolve(H, rho_mod, taulist, c_ops).states
    expected_G2 = np.array([expect(s, a.dag() * a) for s in states], dtype=complex)
    np.testing.assert_allclose(G2, expected_G2, rtol=1e-06, atol=1e-07)
    n0 = expect(rho_ss, a.dag() * a)
    n_states = mesolve(H, rho_ss, taulist, c_ops).states
    n_tau = np.array([expect(s, a.dag() * a) for s in n_states], dtype=float)
    expected_g2 = expected_G2 / (n0 * n_tau)
    np.testing.assert_allclose(g2, expected_g2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_ket_state0_projected_s1_15():
    """correlation_3op must accept a ket state0 and project it to density matrix."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    psi = _complex_ket(N, seed=61)
    rho0 = psi.proj()
    taulist = np.linspace(0, 0.5, 4)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    res_ket = corr.correlation_3op(solver, psi, [0], taulist, None, a.dag(), a)
    res_rho = corr.correlation_3op(solver, rho0, [0], taulist, None, a.dag(), a)
    np.testing.assert_allclose(res_ket, res_rho, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_rejects_mc_solver_s1_16():
    """correlation_3op must raise TypeError for MCSolver."""
    N = 2
    a = destroy(N)
    H = num(N)
    mc = MCSolver(QobjEvo(H), [QobjEvo(a)])
    with pytest.raises(TypeError, match='Monte Carlo'):
        corr.correlation_3op(mc, _complex_rho(N), [0], [0.1], None, a.dag(), a)

def test_qsc_noobs_r1_correlation_3op_rejects_heom_solver_s1_17():
    """correlation_3op must raise TypeError for HEOMSolver."""
    N = 2
    a = destroy(N)
    H = num(N)
    bath = DrudeLorentzBath(a, 0.1, 1.0, 0.5, Nk=1)
    heom = HEOMSolver(H, bath, max_depth=1)
    with pytest.raises(TypeError, match='HEOM'):
        corr.correlation_3op(heom, _complex_rho(N), [0], [0.1], None, a.dag(), a)

def test_qsc_noobs_r1_correlation_3op_rejects_unknown_solver_s1_18():
    """correlation_3op must raise TypeError for unsupported solver objects."""
    N = 2
    a = destroy(N)
    with pytest.raises(TypeError, match='Only solvers'):
        corr.correlation_3op(object(), _complex_rho(N), [0], [0.1], None, a.dag(), a)

def test_qsc_noobs_r1_correlation_3op_restores_solver_options_s1_19():
    """correlation_3op must restore solver.options after execution."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=71)
    taulist = np.linspace(0, 0.4, 3)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    solver.options['normalize_output'] = True
    before = solver.options.copy()
    corr.correlation_3op(solver, rho0, [0], taulist, None, a.dag(), a)
    assert solver.options['normalize_output'] == before['normalize_output']
    assert solver.options['progress_bar'] == before['progress_bar']

def test_qsc_noobs_r1_make_solver_me_and_es_s1_20():
    """_make_solver must return MESolver for 'me' and 'es'."""
    N = 2
    a = destroy(N)
    H = num(N)
    s_me = corr._make_solver(H, [a], None, None, 'me')
    s_es = corr._make_solver(H, [a], None, None, 'es')
    assert isinstance(s_me, MESolver)
    assert isinstance(s_es, MESolver)
    assert s_es.options['method'] == 'diag'

def test_qsc_noobs_r1_make_solver_mc_raises_s1_21():
    """_make_solver must raise ValueError for 'mc'."""
    N = 2
    a = destroy(N)
    with pytest.raises(ValueError, match='MC solver'):
        corr._make_solver(num(N), [a], None, None, 'mc')

def test_qsc_noobs_r1_corr_3op_1row_zero_compute_s1_22():
    """_corr_3op_1row with n_compute=0 must return all zeros."""
    N = 2
    a = destroy(N)
    H = num(N)
    solver = MESolver(QobjEvo(H), [QobjEvo(a)])
    rho = _complex_rho(N, seed=73)
    row = corr._corr_3op_1row((rho, np.array([0.0, 0.1]), 0), solver, QobjEvo(a.dag()), 2)
    assert row.shape == (2,)
    assert np.all(row == 0)

def test_qsc_noobs_r1_correlation_2op_1t_complex_phase_sensitive_s1_23():
    """Correlation must capture nonzero imaginary parts for complex-phase inputs."""
    N = 2
    a = destroy(N)
    H = 0.5 * num(N) + 0.2j * (a - a.dag())
    c_ops = [0.1 * a]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho0 = Qobj(np.outer(psi, psi.conj()))
    taulist = np.linspace(0, 0.5, 5)
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), a, solver='me')
    assert np.max(np.abs(np.imag(res))) > 1e-06
    rho_mod = a * rho0
    states = mesolve(H, rho_mod, taulist, c_ops).states
    expected = np.array([expect(s, a.dag()) for s in states], dtype=complex)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_args_time_dependent_s1_24():
    """Time-dependent Hamiltonian with args must be handled correctly."""
    N = 2
    a = destroy(N)
    H = [num(N), [a + a.dag(), lambda t, w: np.cos(w * t)]]
    c_ops = [0.1 * a]
    rho0 = _complex_rho(N, seed=83)
    taulist = np.linspace(0, 0.5, 4)
    args = {'w': 1.3}
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), a, solver='me', args=args)
    rho_mod = a * rho0
    states = mesolve(H, rho_mod, taulist, c_ops, args=args).states
    expected = np.array([expect(s, a.dag()) for s in states], dtype=complex)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_map_serial_s1_25():
    """map='serial' must produce identical results to default."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=89)
    tlist = np.array([0.0, 0.3])
    taulist = np.linspace(0, 0.4, 3)
    res_default = corr.correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a.dag(), a, solver='me')
    res_serial = corr.correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a.dag(), a, solver='me', map='serial')
    np.testing.assert_allclose(res_default, res_serial, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_hermitian_conjugate_relation_s1_26():
    """For Hermitian a_op, <a(tau) a(0)>^* = <a(0) a(tau)> (reverse)."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=97)
    taulist = np.linspace(0, 0.5, 4)
    X = a + a.dag()
    fwd = corr.correlation_2op_1t(H, rho0, taulist, c_ops, X, X, solver='me', reverse=False)
    rev = corr.correlation_2op_1t(H, rho0, taulist, c_ops, X, X, solver='me', reverse=True)
    np.testing.assert_allclose(np.conj(fwd), rev, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_identity_chain_s1_27():
    """<I(tau) I(0) I(0)> must equal 1 for all tau (trace preservation)."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=101)
    taulist = np.linspace(0, 0.5, 4)
    res = corr.correlation_3op_1t(H, rho0, taulist, c_ops, None, None, None, solver='me')
    np.testing.assert_allclose(res, np.ones_like(res), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_taulist_zero_matches_1t_s1_28():
    """At tau=0, 2t correlation must equal <a(t) b(t)>."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=103)
    tlist = np.array([0.0, 0.3, 0.6])
    res = corr.correlation_2op_2t(H, rho0, tlist, [0.0], c_ops, a.dag(), a, solver='me')
    states_t = mesolve(H, rho0, tlist, c_ops).states
    expected = np.array([expect(s, a.dag() * a) for s in states_t], dtype=complex)
    np.testing.assert_allclose(res[:, 0], expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g1_g2_consistency_at_zero_s1_29():
    """At tau=0, g1(0)=1 and g2(0) = <a.dag()^2 a^2> / n^2."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=107)
    taulist = np.array([0.0, 0.2, 0.4])
    g1, G1 = corr.coherence_function_g1(H, rho0, taulist, c_ops, a, solver='me')
    g2, G2 = corr.coherence_function_g2(H, rho0, taulist, c_ops, a, solver='me')
    np.testing.assert_allclose(g1[0], 1.0, rtol=1e-06, atol=1e-07)
    n0 = expect(rho0, a.dag() * a)
    n2 = expect(rho0, a.dag() * a.dag() * a * a)
    np.testing.assert_allclose(g2[0], n2 / n0 ** 2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_ket_state0_s1_30():
    """correlation_2op_1t must accept a ket state0."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    psi = _complex_ket(N, seed=109)
    taulist = np.linspace(0, 0.5, 4)
    res_ket = corr.correlation_2op_1t(H, psi, taulist, c_ops, a.dag(), a, solver='me')
    res_rho = corr.correlation_2op_1t(H, psi.proj(), taulist, c_ops, a.dag(), a, solver='me')
    np.testing.assert_allclose(res_ket, res_rho, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_taulist_single_point_s1_31():
    """Single-point taulist must work and return length-1 array."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=113)
    res = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a.dag(), a, solver='me')
    assert res.shape == (1,)
    np.testing.assert_allclose(res[0], expect(rho0, a.dag() * a), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_2t_tlist_none_s1_32():
    """correlation_3op_2t with tlist=None must default to [0]."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=127)
    taulist = np.linspace(0, 0.4, 3)
    res = corr.correlation_3op_2t(H, rho0, None, taulist, c_ops, a.dag(), a, a.dag(), solver='me')
    assert res.shape == (1, len(taulist))
    res1 = corr.correlation_3op_1t(H, rho0, taulist, c_ops, a.dag(), a, a.dag(), solver='me')
    np.testing.assert_allclose(res[0], res1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_steady_state_default_s1_33():
    """correlation_2op_2t with state0=None must use steadystate."""
    N = 3
    a = destroy(N)
    H = 0.4 * num(N) + 0.1 * (a + a.dag())
    c_ops = [0.5 * a]
    tlist = np.array([0.0, 0.3])
    taulist = np.linspace(0, 0.4, 3)
    res = corr.correlation_2op_2t(H, None, tlist, taulist, c_ops, a.dag(), a, solver='me')
    rho_ss = steadystate(H, c_ops)
    states_t = mesolve(H, rho_ss, tlist, c_ops).states
    for i, (t, rho_t) in enumerate(zip(tlist, states_t)):
        rho_mod = a * rho_t
        states_tau = mesolve(H, rho_mod, taulist + t, c_ops).states
        expected_row = np.array([expect(s, a.dag()) for s in states_tau], dtype=complex)
        np.testing.assert_allclose(res[i], expected_row, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_steady_state_default_s1_34():
    """correlation_3op_1t with state0=None must use steadystate."""
    N = 3
    a = destroy(N)
    H = 0.4 * num(N) + 0.1 * (a + a.dag())
    c_ops = [0.5 * a]
    taulist = np.linspace(0, 0.4, 3)
    res = corr.correlation_3op_1t(H, None, taulist, c_ops, a.dag(), a, a.dag(), solver='me')
    rho_ss = steadystate(H, c_ops)
    rho_mod = a.dag() * rho_ss * a.dag()
    states = mesolve(H, rho_mod, taulist, c_ops).states
    expected = np.array([expect(s, a) for s in states], dtype=complex)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_2t_steady_state_default_s1_35():
    """correlation_3op_2t with state0=None must use steadystate."""
    N = 3
    a = destroy(N)
    H = 0.4 * num(N) + 0.1 * (a + a.dag())
    c_ops = [0.5 * a]
    tlist = np.array([0.0, 0.3])
    taulist = np.linspace(0, 0.4, 3)
    res = corr.correlation_3op_2t(H, None, tlist, taulist, c_ops, a.dag(), a, a.dag(), solver='me')
    rho_ss = steadystate(H, c_ops)
    states_t = mesolve(H, rho_ss, tlist, c_ops).states
    for i, (t, rho_t) in enumerate(zip(tlist, states_t)):
        rho_mod = a.dag() * rho_t * a.dag()
        states_tau = mesolve(H, rho_mod, taulist + t, c_ops).states
        expected_row = np.array([expect(s, a) for s in states_tau], dtype=complex)
        np.testing.assert_allclose(res[i], expected_row, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_options_passed_s1_36():
    """options dict must be forwarded to the solver."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=131)
    taulist = np.linspace(0, 0.4, 3)
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), a, solver='me', options={'atol': 1e-10, 'rtol': 1e-08})
    rho_mod = a * rho0
    states = mesolve(H, rho_mod, taulist, c_ops).states
    expected = np.array([expect(s, a.dag()) for s in states], dtype=complex)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_hermitian_operator_imaginary_part_s1_37():
    """For non-Hermitian a_op, correlation must have nonzero imaginary part."""
    N = 3
    a = destroy(N)
    H = 0.5 * num(N)
    c_ops = [0.2 * a]
    rho0 = _complex_rho(N, seed=137)
    taulist = np.linspace(0, 0.5, 5)
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a.dag(), a, solver='me')
    rho_mod = a * rho0
    states = mesolve(H, rho_mod, taulist, c_ops).states
    expected = np.array([expect(s, a.dag()) for s in states], dtype=complex)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(res))) > 1e-08

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, basis, expect, mesolve, qeye, sigmam, sigmap, sigmaz, steadystate, tensor, destroy, num
from qutip.solver import correlation as corr
from qutip.solver.brmesolve import BRSolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.mesolve import MESolver
from qutip.solver.parallel import serial_map

def _rand_dm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _rand_unitary(d, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _rand_herm(d, seed=11):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def _rand_general(d, seed=13):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(A, dims=[[d], [d]])

def test_qsc_noobs_r2_2op_1t_steady_state_default_s2_1():
    d = 2
    H = _rand_herm(d, seed=301)
    a_op = _rand_general(d, seed=302)
    b_op = _rand_general(d, seed=303)
    c_ops = [0.4 * sigmam()]
    taulist = np.linspace(0, 0.4, 4)
    res = corr.correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op)
    rho_ss = steadystate(H, c_ops)
    ref = corr.correlation_2op_1t(H, rho_ss, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(res, ref, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_2op_2t_tlist_none_defaults_to_zero_s2_2():
    d = 2
    H = _rand_herm(d, seed=601)
    rho0 = _rand_dm(d, seed=602)
    a_op = _rand_general(d, seed=603)
    b_op = _rand_general(d, seed=604)
    c_ops = [0.2 * _rand_general(d, seed=605)]
    taulist = np.array([0.0, 0.2, 0.4])
    res = corr.correlation_2op_2t(H, rho0, None, taulist, c_ops, a_op, b_op)
    assert res.shape == (1, 3)
    ref = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(res[0], ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_3op_ket_state0_projected_s2_3():
    d = 2
    H = _rand_herm(d, seed=1001)
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]), dims=[[2], [1]])
    a_op = _rand_general(d, seed=1002)
    b_op = _rand_general(d, seed=1003)
    c_ops = [0.2 * _rand_general(d, seed=1004)]
    taulist = np.array([0.0, 0.2, 0.4])
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    res_ket = corr.correlation_3op(solver, psi, [0], taulist, a_op, b_op, None)
    res_dm = corr.correlation_3op(solver, psi.proj(), [0], taulist, a_op, b_op, None)
    np.testing.assert_allclose(res_ket, res_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_3op_none_operators_identity_s2_4():
    d = 2
    H = _rand_herm(d, seed=1101)
    rho0 = _rand_dm(d, seed=1102)
    a_op = _rand_general(d, seed=1103)
    c_ops = [0.2 * _rand_general(d, seed=1104)]
    taulist = np.array([0.0, 0.2, 0.4])
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    res_none = corr.correlation_3op(solver, rho0, [0], taulist, None, a_op, None)
    res_eye = corr.correlation_3op(solver, rho0, [0], taulist, qeye(d), a_op, qeye(d))
    np.testing.assert_allclose(res_none, res_eye, rtol=1e-06, atol=1e-07)
    res_one = corr.correlation_3op(solver, rho0, [0], taulist, 1, a_op, 1)
    np.testing.assert_allclose(res_one, res_eye, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_3op_rejects_mc_and_heom_and_unknown_solver_s2_5():
    d = 2
    H = _rand_herm(d, seed=1201)
    rho0 = _rand_dm(d, seed=1202)
    a_op = _rand_general(d, seed=1203)
    c_ops = [0.2 * _rand_general(d, seed=1204)]
    taulist = np.array([0.0, 0.2])
    mc_solver = MCSolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    with pytest.raises(TypeError, match='Monte Carlo'):
        corr.correlation_3op(mc_solver, rho0, [0], taulist, a_op, a_op, None)
    with pytest.raises(TypeError, match='Only solvers'):
        corr.correlation_3op(object(), rho0, [0], taulist, a_op, a_op, None)

def test_qsc_noobs_r2_make_solver_mc_removed_s2_6():
    d = 2
    H = _rand_herm(d, seed=1301)
    c_ops = [0.2 * _rand_general(d, seed=1302)]
    with pytest.raises(ValueError, match='MC solver'):
        corr._make_solver(H, c_ops, None, None, 'mc')

def test_qsc_noobs_r2_make_solver_es_uses_diag_s2_7():
    d = 2
    H = _rand_herm(d, seed=1401)
    c_ops = [0.2 * _rand_general(d, seed=1402)]
    solver = corr._make_solver(H, c_ops, None, None, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'

def test_qsc_noobs_r2_g1_steady_state_default_s2_8():
    d = 2
    H = _rand_herm(d, seed=1601)
    a_op = _rand_general(d, seed=1602)
    c_ops = [0.3 * sigmam()]
    taulist = np.array([0.0, 0.2, 0.4])
    g1, G1 = corr.coherence_function_g1(H, None, taulist, c_ops, a_op)
    rho_ss = steadystate(H, c_ops)
    g1_ref, G1_ref = corr.coherence_function_g1(H, rho_ss, taulist, c_ops, a_op)
    np.testing.assert_allclose(G1, G1_ref, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(g1, g1_ref, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_g2_steady_state_default_s2_9():
    d = 2
    H = _rand_herm(d, seed=1801)
    a_op = _rand_general(d, seed=1802)
    c_ops = [0.3 * sigmam()]
    taulist = np.array([0.0, 0.2, 0.4])
    g2, G2 = corr.coherence_function_g2(H, None, taulist, c_ops, a_op)
    rho_ss = steadystate(H, c_ops)
    g2_ref, G2_ref = corr.coherence_function_g2(H, rho_ss, taulist, c_ops, a_op)
    np.testing.assert_allclose(G2, G2_ref, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(g2, g2_ref, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_correlation_3op_dm_restores_options_s2_10():
    d = 2
    H = _rand_herm(d, seed=2001)
    rho0 = _rand_dm(d, seed=2002)
    a_op = _rand_general(d, seed=2003)
    b_op = _rand_general(d, seed=2004)
    c_op = _rand_general(d, seed=2005)
    c_ops = [0.2 * _rand_general(d, seed=2006)]
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    solver.options['normalize_output'] = True
    solver.options['progress_bar'] = False
    old_opt = solver.options.copy()
    tlist = np.array([0.0, 0.2])
    taulist = np.array([0.0, 0.2, 0.4])
    out = corr._correlation_3op_dm(solver, rho0, tlist, taulist, QobjEvo(a_op), QobjEvo(b_op), QobjEvo(c_op), map_func=serial_map)
    assert out.shape == (2, 3)
    assert solver.options['normalize_output'] == old_opt['normalize_output']
    assert solver.options['progress_bar'] == old_opt['progress_bar']

def test_qsc_noobs_r2_correlation_3op_dm_custom_map_func_s2_11():
    d = 2
    H = _rand_herm(d, seed=2101)
    rho0 = _rand_dm(d, seed=2102)
    a_op = _rand_general(d, seed=2103)
    b_op = _rand_general(d, seed=2104)
    c_op = _rand_general(d, seed=2105)
    c_ops = [0.2 * _rand_general(d, seed=2106)]
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    tlist = np.array([0.0, 0.2])
    taulist = np.array([0.0, 0.2, 0.4])
    calls = []

    def my_map(func, tasks, task_args=(), **kwargs):
        calls.append(len(tasks))
        return [func(t, *task_args) for t in tasks]
    out = corr._correlation_3op_dm(solver, rho0, tlist, taulist, QobjEvo(a_op), QobjEvo(b_op), QobjEvo(c_op), map_func=my_map)
    assert calls == [2]
    assert out.shape == (2, 3)
    ref = corr._correlation_3op_dm(solver, rho0, tlist, taulist, QobjEvo(a_op), QobjEvo(b_op), QobjEvo(c_op), map_func=serial_map)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_2op_2t_row0_equals_2op_1t_s2_12():
    d = 2
    H = _rand_herm(d, seed=2301)
    rho0 = _rand_dm(d, seed=2302)
    a_op = _rand_general(d, seed=2303)
    b_op = _rand_general(d, seed=2304)
    c_ops = [0.2 * _rand_general(d, seed=2305)]
    taulist = np.array([0.0, 0.2, 0.4])
    r2t = corr.correlation_2op_2t(H, rho0, [0.0], taulist, c_ops, a_op, b_op)
    r1t = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(r2t[0], r1t, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_2op_1t_unitary_covariance_s2_13():
    d = 2
    H = _rand_herm(d, seed=2401)
    rho0 = _rand_dm(d, seed=2402)
    a_op = _rand_general(d, seed=2403)
    b_op = _rand_general(d, seed=2404)
    c_ops = [0.2 * _rand_general(d, seed=2405)]
    V = _rand_unitary(d, seed=2406)
    taulist = np.array([0.0, 0.2, 0.4])
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op)
    H2 = V * H * V.dag()
    rho2 = V * rho0 * V.dag()
    a2 = V * a_op * V.dag()
    b2 = V * b_op * V.dag()
    c2 = [V * c * V.dag() for c in c_ops]
    res2 = corr.correlation_2op_1t(H2, rho2, taulist, c2, a2, b2)
    np.testing.assert_allclose(res2, res, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_tau_zero_static_expectation_s2_14():
    d = 2
    H = _rand_herm(d, seed=2701)
    rho0 = _rand_dm(d, seed=2702)
    a_op = _rand_general(d, seed=2703)
    b_op = _rand_general(d, seed=2704)
    c_ops = [0.2 * _rand_general(d, seed=2705)]
    res = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op)
    ref = (a_op * b_op * rho0).tr()
    np.testing.assert_allclose(res[0], ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_g1_g2_tau_zero_identities_s2_15():
    d = 2
    H = _rand_herm(d, seed=2801)
    rho0 = _rand_dm(d, seed=2802)
    a_op = _rand_general(d, seed=2803)
    c_ops = [0.2 * _rand_general(d, seed=2804)]
    taulist = np.array([0.0, 0.2])
    g1, G1 = corr.coherence_function_g1(H, rho0, taulist, c_ops, a_op)
    g2, G2 = corr.coherence_function_g2(H, rho0, taulist, c_ops, a_op)
    np.testing.assert_allclose(g1[0], 1.0, rtol=1e-05, atol=1e-06)
    n0 = expect(rho0, a_op.dag() * a_op)
    ref_g2_0 = expect(rho0, a_op.dag() * a_op.dag() * a_op * a_op) / n0 ** 2
    np.testing.assert_allclose(g2[0], ref_g2_0, rtol=1e-05, atol=1e-06)
