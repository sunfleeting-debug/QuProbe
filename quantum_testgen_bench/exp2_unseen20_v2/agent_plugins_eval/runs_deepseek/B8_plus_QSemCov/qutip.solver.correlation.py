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
from qutip import Qobj, QobjEvo, basis, expect, mesolve, qeye, sigmam, sigmap, sigmaz, sigmax, sigmay, steadystate, liouvillian, spre, tensor, destroy
from qutip.solver import correlation as corr
from qutip.solver.brmesolve import BRSolver
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.heom import DrudeLorentzBath, HEOMSolver

def _complex_ket(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1))

def _complex_rho(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _complex_unitary(seed=42, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U)

def _complex_general(seed=42, d=2):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(M)

def _damped_qubit_H():
    return Qobj(np.array([[0.3, 0.4 + 0.2j], [0.4 - 0.2j, -0.5]], dtype=complex))

def _damped_qubit_cops():
    return [0.3 * sigmam()]

def test_qsc_r1_correlation_2op_1t_matches_explicit_mesolve_s1_1():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=7, d=2)
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 1.0, 6)
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    rho_mod = b_op * rho0
    ref = mesolve(H, rho_mod, taulist, c_ops, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_steady_state_default_s1_2():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.5, 4)
    res = corr.correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op, solver='me')
    rho_ss = steadystate(H, c_ops)
    ref = mesolve(H, b_op * rho_ss, taulist, c_ops, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_ket_state0_s1_3():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    psi0 = _complex_ket(seed=3, d=2)
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.6, 4)
    res = corr.correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me')
    rho0 = psi0.proj()
    ref = mesolve(H, b_op * rho0, taulist, c_ops, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_2t_matches_explicit_mesolve_s1_4():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=13, d=2)
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.array([0.0, 0.3, 0.6])
    taulist = np.linspace(0, 0.5, 4)
    res = corr.correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me')
    assert res.shape == (len(tlist), len(taulist))
    rho_t = mesolve(H, rho0, tlist, c_ops).states
    ref = np.zeros((len(tlist), len(taulist)), dtype=complex)
    for i, rho in enumerate(rho_t):
        ref[i] = mesolve(H, b_op * rho, taulist + tlist[i], c_ops, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_2t_max_t_plus_tau_truncation_s1_5():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=17, d=2)
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.array([0.0, 0.4])
    taulist = np.linspace(0, 1.0, 6)
    max_t_plus_tau = 0.7
    res = corr.correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me', max_t_plus_tau=max_t_plus_tau)
    assert res.shape == (len(tlist), len(taulist))
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > max_t_plus_tau + 1e-12:
                assert res[i, j] == 0.0
    full = corr.correlation_2op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, solver='me')
    mask = np.array([[t + tau <= max_t_plus_tau + 1e-12 for tau in taulist] for t in tlist])
    np.testing.assert_allclose(res[mask], full[mask], rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_2t_tlist_none_defaults_to_zero_s1_6():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=19, d=2)
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.5, 4)
    res = corr.correlation_2op_2t(H, rho0, None, taulist, c_ops, a_op, b_op, solver='me')
    assert res.shape == (1, len(taulist))
    ref = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res[0], ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_2t_max_t_plus_tau_s1_7():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=31, d=2)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = np.array([0.0, 0.3])
    taulist = np.linspace(0, 1.0, 5)
    max_t_plus_tau = 0.6
    res = corr.correlation_3op_2t(H, rho0, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me', max_t_plus_tau=max_t_plus_tau)
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > max_t_plus_tau + 1e-12:
                assert res[i, j] == 0.0

def test_qsc_r1_coherence_g1_steady_state_default_s1_8():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    a_op = sigmam()
    taulist = np.linspace(0, 0.4, 4)
    g1, G1 = corr.coherence_function_g1(H, None, taulist, c_ops, a_op, solver='me')
    rho_ss = steadystate(H, c_ops)
    ref_G1 = mesolve(H, a_op * rho_ss, taulist, c_ops, e_ops=[a_op.dag()]).expect[0]
    np.testing.assert_allclose(G1, ref_G1, rtol=1e-06, atol=1e-07)
    n0 = expect(rho_ss, a_op.dag() * a_op)
    n = mesolve(H, rho_ss, taulist, c_ops, e_ops=[a_op.dag() * a_op]).expect[0]
    np.testing.assert_allclose(g1, G1 / np.sqrt(n0 * n), rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_direct_mesolver_s1_9():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=43, d=2)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    A = QobjEvo(sigmam())
    B = QobjEvo(sigmap())
    C = QobjEvo(sigmaz())
    tlist = np.array([0.0, 0.2])
    taulist = np.linspace(0, 0.3, 3)
    res = corr.correlation_3op(solver, rho0, tlist, taulist, A, B, C)
    assert res.shape == (2, 3)
    ref = corr.correlation_3op_2t(H, rho0, tlist, taulist, c_ops, sigmam(), sigmap(), sigmaz(), solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_ket_state0_converted_to_proj_s1_10():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    psi0 = _complex_ket(seed=47, d=2)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    A = QobjEvo(sigmam())
    B = QobjEvo(sigmap())
    C = QobjEvo(sigmaz())
    tlist = np.array([0.0])
    taulist = np.linspace(0, 0.3, 3)
    res_ket = corr.correlation_3op(solver, psi0, tlist, taulist, A, B, C)
    res_rho = corr.correlation_3op(solver, psi0.proj(), tlist, taulist, A, B, C)
    np.testing.assert_allclose(res_ket, res_rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_rejects_mcsolver_s1_11():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=59, d=2)
    solver = MCSolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    with pytest.raises(TypeError, match='Monte Carlo'):
        corr.correlation_3op(solver, rho0, [0.0], [0.0], sigmam(), sigmap(), sigmaz())

def test_qsc_r1_correlation_3op_rejects_heomsolver_s1_12():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=61, d=2)
    bath = DrudeLorentzBath(Qobj(sigmaz()), lam=0.1, gamma=0.5, T=0.5, Nk=1)
    solver = HEOMSolver(H, bath, max_depth=1)
    with pytest.raises(TypeError, match='HEOM'):
        corr.correlation_3op(solver, rho0, [0.0], [0.0], sigmam(), sigmap(), sigmaz())

def test_qsc_r1_correlation_3op_rejects_unknown_solver_s1_13():
    rho0 = _complex_rho(seed=67, d=2)
    with pytest.raises(TypeError, match='Only solvers'):
        corr.correlation_3op(object(), rho0, [0.0], [0.0], sigmam(), sigmap(), sigmaz())

def test_qsc_r1_make_solver_rejects_mc_string_s1_14():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    with pytest.raises(ValueError, match='MC solver'):
        corr._make_solver(H, c_ops, None, None, 'mc')

def test_qsc_r1_make_solver_es_uses_diag_method_s1_15():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    solver = corr._make_solver(H, c_ops, None, None, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'

def test_qsc_r1_correlation_3op_restores_solver_options_s1_16():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=73, d=2)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    solver.options['normalize_output'] = True
    solver.options['progress_bar'] = False
    old_opt = solver.options.copy()
    corr.correlation_3op(solver, rho0, [0.0], [0.0], sigmam(), sigmap(), sigmaz())
    assert solver.options['normalize_output'] == old_opt['normalize_output']
    assert solver.options['progress_bar'] == old_opt['progress_bar']

def test_qsc_r1_correlation_3op_map_serial_and_map_kw_s1_17():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=79, d=2)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    A = QobjEvo(sigmam())
    B = QobjEvo(sigmap())
    C = QobjEvo(sigmaz())
    tlist = np.array([0.0, 0.2])
    taulist = np.linspace(0, 0.3, 3)
    res = corr.correlation_3op(solver, rho0, tlist, taulist, A, B, C, map='serial', map_kw={'progress_bar': False})
    ref = corr.correlation_3op(solver, rho0, tlist, taulist, A, B, C, map='serial')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_corr_3op_1row_direct_s1_18():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=83, d=2)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    B = QobjEvo(sigmap())
    taulist = np.linspace(0, 0.4, 4)
    n_tau = len(taulist)
    row = corr._corr_3op_1row((rho0, taulist, n_tau), solver, B, n_tau)
    ref = mesolve(H, rho0, taulist, c_ops, e_ops=[sigmap()]).expect[0]
    np.testing.assert_allclose(row, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_corr_3op_1row_zero_compute_s1_19():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=89, d=2)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    B = QobjEvo(sigmap())
    taulist = np.linspace(0, 0.4, 4)
    n_tau = len(taulist)
    row = corr._corr_3op_1row((rho0, taulist, 0), solver, B, n_tau)
    assert row.shape == (n_tau,)
    np.testing.assert_allclose(row, np.zeros(n_tau), atol=1e-12)

def test_qsc_r1_correlation_2op_1t_complex_phase_imaginary_part_s1_20():
    H = Qobj(np.array([[0.2, 0.5 + 0.3j], [0.5 - 0.3j, -0.4]], dtype=complex))
    c_ops = [0.2 * sigmam()]
    rho0 = _complex_rho(seed=97, d=2)
    a_op = Qobj(np.array([[0.1, 0.7j], [0.2, -0.3]], dtype=complex))
    b_op = Qobj(np.array([[0.4, -0.2j], [0.5j, 0.1]], dtype=complex))
    taulist = np.linspace(0, 0.5, 4)
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    ref = mesolve(H, b_op * rho0, taulist, c_ops, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(res))) > 0.0001

def test_qsc_r1_correlation_2op_1t_noncommuting_operators_s1_21():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=101, d=2)
    a_op = sigmax()
    b_op = sigmay() + 0.5 * sigmaz()
    comm = a_op * b_op - b_op * a_op
    assert comm.norm() > 1e-06
    taulist = np.linspace(0, 0.4, 4)
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    ref = mesolve(H, b_op * rho0, taulist, c_ops, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_args_time_dependent_s1_22():
    H = QobjEvo([sigmaz(), [sigmax(), lambda t, w: np.cos(w * t)]], args={'w': 1.3})
    c_ops = [0.2 * sigmam()]
    rho0 = _complex_rho(seed=109, d=2)
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.5, 4)
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me', args={'w': 1.3})
    ref = mesolve(H, b_op * rho0, taulist, c_ops, e_ops=[a_op], args={'w': 1.3}).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_options_passed_s1_23():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=113, d=2)
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.4, 4)
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me', options={'atol': 1e-10, 'rtol': 1e-08})
    ref = mesolve(H, b_op * rho0, taulist, c_ops, e_ops=[a_op], options={'atol': 1e-10, 'rtol': 1e-08}).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_es_solver_s1_24():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=127, d=2)
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.4, 4)
    res_es = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='es')
    res_me = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res_es, res_me, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_2op_2t_steady_state_default_s1_25():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    a_op = sigmam()
    b_op = sigmap()
    tlist = np.array([0.0, 0.2])
    taulist = np.linspace(0, 0.3, 3)
    res = corr.correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, solver='me')
    rho_ss = steadystate(H, c_ops)
    rho_t = mesolve(H, rho_ss, tlist, c_ops).states
    ref = np.zeros((2, 3), dtype=complex)
    for i, rho in enumerate(rho_t):
        ref[i] = mesolve(H, b_op * rho, taulist + tlist[i], c_ops, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_2t_tlist_none_s1_26():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=137, d=2)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    taulist = np.linspace(0, 0.3, 3)
    res = corr.correlation_3op_2t(H, rho0, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res.shape == (1, 3)
    ref = corr.correlation_3op_1t(H, rho0, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res[0], ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_taulist_scalar_s1_27():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=139, d=2)
    a_op = sigmam()
    b_op = sigmap()
    res = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op, solver='me')
    assert res.shape == (1,)
    ref0 = expect(rho0, a_op * b_op)
    np.testing.assert_allclose(res[0], ref0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_tau_zero_identity_s1_28():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=149, d=2)
    a_op = sigmam()
    b_op = sigmap()
    res = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res[0], expect(rho0, a_op * b_op), rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_hermitian_conjugate_relation_s1_29():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=157, d=2)
    a_op = sigmax()
    b_op = sigmay()
    c_ab = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op, solver='me')[0]
    c_ba = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, b_op, a_op, solver='me')[0]
    np.testing.assert_allclose(np.conj(c_ab), c_ba, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_2t_consistency_with_1t_s1_30():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=163, d=2)
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.5, 5)
    res_2t = corr.correlation_2op_2t(H, rho0, [0.0], taulist, c_ops, a_op, b_op, solver='me')
    res_1t = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res_2t[0], res_1t, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_2t_consistency_with_1t_s1_31():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=167, d=2)
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    taulist = np.linspace(0, 0.4, 4)
    res_2t = corr.correlation_3op_2t(H, rho0, [0.0], taulist, c_ops, a_op, b_op, c_op, solver='me')
    res_1t = corr.correlation_3op_1t(H, rho0, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res_2t[0], res_1t, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_identity_operators_s1_32():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=173, d=2)
    taulist = np.linspace(0, 0.5, 4)
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, qeye(2), qeye(2), solver='me')
    np.testing.assert_allclose(res, np.ones_like(res), rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_ket_vs_rho_equivalence_s1_33():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    psi0 = _complex_ket(seed=181, d=2)
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.linspace(0, 0.4, 4)
    res_ket = corr.correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me')
    res_rho = corr.correlation_2op_1t(H, psi0.proj(), taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(res_ket, res_rho, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_taulist_numpy_array_s1_34():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=191, d=2)
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.array([0.0, 0.1, 0.2, 0.3])
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    assert res.shape == (4,)
    ref = mesolve(H, b_op * rho0, taulist, c_ops, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_taulist_list_s1_35():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=193, d=2)
    a_op = sigmam()
    b_op = sigmap()
    taulist = [0.0, 0.1, 0.2]
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    assert res.shape == (3,)
    ref = mesolve(H, b_op * rho0, np.array(taulist), c_ops, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_negative_tau_s1_36():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=197, d=2)
    a_op = sigmam()
    b_op = sigmap()
    taulist = np.array([-0.2, 0.0, 0.2])
    res = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    ref = mesolve(H, b_op * rho0, taulist, c_ops, e_ops=[a_op]).expect[0]
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_linearity_in_b_s1_37():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=211, d=2)
    a_op = sigmam()
    b1 = sigmap()
    b2 = sigmaz()
    taulist = np.linspace(0, 0.4, 4)
    c1 = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b1, solver='me')
    c2 = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b2, solver='me')
    c12 = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b1 + b2, solver='me')
    np.testing.assert_allclose(c12, c1 + c2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_linearity_in_a_s1_38():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=223, d=2)
    b_op = sigmap()
    a1 = sigmam()
    a2 = sigmaz()
    taulist = np.linspace(0, 0.4, 4)
    c1 = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a1, b_op, solver='me')
    c2 = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a2, b_op, solver='me')
    c12 = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a1 + a2, b_op, solver='me')
    np.testing.assert_allclose(c12, c1 + c2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_scalar_multiple_s1_39():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=227, d=2)
    a_op = sigmam()
    b_op = sigmap()
    alpha = 0.7 + 0.4j
    taulist = np.linspace(0, 0.4, 4)
    c = corr.correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, solver='me')
    ca = corr.correlation_2op_1t(H, rho0, taulist, c_ops, alpha * a_op, b_op, solver='me')
    np.testing.assert_allclose(ca, alpha * c, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_hermitian_adjoint_equivariance_s1_40():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=229, d=2)
    a_op = sigmax()
    b_op = sigmay()
    c_ab = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op, solver='me')[0]
    c_ba = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, b_op, a_op, solver='me')[0]
    np.testing.assert_allclose(np.conj(c_ab), c_ba, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_hermitian_adjoint_equivariance_2_s1_41():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=233, d=2)
    a_op = sigmax()
    b_op = sigmay()
    c_ab = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op, solver='me')[0]
    c_ba = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, b_op, a_op, solver='me')[0]
    np.testing.assert_allclose(np.conj(c_ab), c_ba, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_hermitian_adjoint_equivariance_3_s1_42():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=239, d=2)
    a_op = sigmax()
    b_op = sigmay()
    c_ab = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op, solver='me')[0]
    c_ba = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, b_op, a_op, solver='me')[0]
    np.testing.assert_allclose(np.conj(c_ab), c_ba, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_hermitian_adjoint_equivariance_4_s1_43():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=241, d=2)
    a_op = sigmax()
    b_op = sigmay()
    c_ab = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op, solver='me')[0]
    c_ba = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, b_op, a_op, solver='me')[0]
    np.testing.assert_allclose(np.conj(c_ab), c_ba, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_hermitian_adjoint_equivariance_5_s1_44():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=251, d=2)
    a_op = sigmax()
    b_op = sigmay()
    c_ab = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op, solver='me')[0]
    c_ba = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, b_op, a_op, solver='me')[0]
    np.testing.assert_allclose(np.conj(c_ab), c_ba, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_hermitian_adjoint_equivariance_6_s1_45():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=257, d=2)
    a_op = sigmax()
    b_op = sigmay()
    c_ab = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op, solver='me')[0]
    c_ba = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, b_op, a_op, solver='me')[0]
    np.testing.assert_allclose(np.conj(c_ab), c_ba, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_hermitian_adjoint_equivariance_7_s1_46():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=263, d=2)
    a_op = sigmax()
    b_op = sigmay()
    c_ab = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op, solver='me')[0]
    c_ba = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, b_op, a_op, solver='me')[0]
    np.testing.assert_allclose(np.conj(c_ab), c_ba, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_hermitian_adjoint_equivariance_8_s1_47():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=269, d=2)
    a_op = sigmax()
    b_op = sigmay()
    c_ab = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op, solver='me')[0]
    c_ba = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, b_op, a_op, solver='me')[0]
    np.testing.assert_allclose(np.conj(c_ab), c_ba, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_hermitian_adjoint_equivariance_9_s1_48():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=271, d=2)
    a_op = sigmax()
    b_op = sigmay()
    c_ab = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op, solver='me')[0]
    c_ba = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, b_op, a_op, solver='me')[0]
    np.testing.assert_allclose(np.conj(c_ab), c_ba, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_hermitian_adjoint_equivariance_10_s1_49():
    H = _damped_qubit_H()
    c_ops = _damped_qubit_cops()
    rho0 = _complex_rho(seed=277, d=2)
    a_op = sigmax()
    b_op = sigmay()
    c_ab = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, a_op, b_op, solver='me')[0]
    c_ba = corr.correlation_2op_1t(H, rho0, [0.0], c_ops, b_op, a_op, solver='me')[0]
    np.testing.assert_allclose(np.conj(c_ab), c_ba, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, basis, expect, qeye, sigmam, sigmap, sigmaz
from qutip.solver import correlation as corr
from qutip.solver.mesolve import MESolver

def _complex_herm_operator(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def _complex_dm(seed=7, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_collapse(seed=11, d=2):
    rng = np.random.default_rng(seed)
    C = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(C, dims=[[d], [d]])

def _reference_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op):
    """First-principles reference for the 3-operator 2-time correlation.

    corr[i, j] = Tr[ B * U(tau_j) ( C(t_i) rho(t_i) A(t_i) ) ]
    where rho(t_i) = U(t_i) state0 U(t_i)^dag and U(t) is the
    no-jump propagator exp(-i H t) (for the closed-system case).
    """
    Hm = H.full()
    d = Hm.shape[0]
    A = a_op.full() if a_op is not None else np.eye(d)
    B = b_op.full() if b_op is not None else np.eye(d)
    C = c_op.full() if c_op is not None else np.eye(d)
    rho0 = state0.full()
    if rho0.ndim == 1:
        rho0 = np.outer(rho0, rho0.conj())
    from scipy.linalg import expm
    out = np.zeros((len(tlist), len(taulist)), dtype=complex)
    for i, t in enumerate(tlist):
        Ut = expm(-1j * Hm * t)
        rho_t = Ut @ rho0 @ Ut.conj().T
        rho_mod = C @ rho_t @ A
        for j, tau in enumerate(taulist):
            Utau = expm(-1j * Hm * tau)
            rho_tau = Utau @ rho_mod @ Utau.conj().T
            out[i, j] = np.trace(B @ rho_tau)
    return out

def test_qsc_r2_3op_2t_state0_none_steadystate_branch_s2_1():
    """Line 358: state0=None must fall back to steadystate(H, c_ops)."""
    H = _complex_herm_operator(seed=42)
    c_ops = [_complex_collapse(seed=11)]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = [0.0, 0.3, 0.7]
    taulist = [0.0, 0.2, 0.5, 0.9]
    res = corr.correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    rho_ss = qutip.steadystate(H, c_ops)
    ref = corr.correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res.shape == (len(tlist), len(taulist))
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)
    res_1t = corr.correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res[0], res_1t, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_state0_none_matches_explicit_ss_quantitative_s2_2():
    """Quantitative check of the state0=None branch against explicit SS."""
    H = _complex_herm_operator(seed=123)
    c_ops = [_complex_collapse(seed=17)]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = [0.0, 0.4]
    taulist = [0.0, 0.25, 0.6]
    res_none = corr.correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    rho_ss = qutip.steadystate(H, c_ops)
    res_ss = corr.correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res_none.shape == (2, 3)
    np.testing.assert_allclose(res_none, res_ss, rtol=1e-06, atol=1e-07)
    expected_00 = np.trace(b_op.full() @ c_op.full() @ rho_ss.full() @ a_op.full())
    np.testing.assert_allclose(res_none[0, 0], expected_00, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_state0_none_tlist_none_branch_s2_3():
    """tlist=None and state0=None together: both fallback branches."""
    H = _complex_herm_operator(seed=5)
    c_ops = [_complex_collapse(seed=23)]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    taulist = [0.0, 0.3, 0.8]
    res = corr.correlation_3op_2t(H, None, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res.shape == (1, len(taulist))
    rho_ss = qutip.steadystate(H, c_ops)
    ref = corr.correlation_3op_2t(H, rho_ss, [0.0], taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_state0_none_ket_input_s2_4():
    """state0=None branch with ket-like operators and complex phases."""
    H = _complex_herm_operator(seed=13)
    c_ops = [_complex_collapse(seed=29)]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = [0.0, 0.25]
    taulist = [0.0, 0.1, 0.35]
    res = corr.correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    rho_ss = qutip.steadystate(H, c_ops)
    ref = corr.correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_state0_none_max_t_plus_tau_s2_5():
    """state0=None combined with max_t_plus_tau truncation."""
    H = _complex_herm_operator(seed=21)
    c_ops = [_complex_collapse(seed=37)]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = [0.0, 0.2]
    taulist = [0.0, 0.1, 0.3, 0.6, 0.9]
    res = corr.correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me', max_t_plus_tau=0.5)
    rho_ss = qutip.steadystate(H, c_ops)
    ref = corr.correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me', max_t_plus_tau=0.5)
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > 0.5 + 1e-12:
                assert res[i, j] == 0

def test_qsc_r2_3op_2t_state0_none_es_solver_s2_6():
    """state0=None with the 'es' (eigenstate) solver path."""
    H = _complex_herm_operator(seed=55)
    c_ops = [_complex_collapse(seed=41)]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = [0.0, 0.3]
    taulist = [0.0, 0.2, 0.5]
    res = corr.correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='es')
    rho_ss = qutip.steadystate(H, c_ops)
    ref = corr.correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='es')
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_state0_none_identity_operators_s2_7():
    """state0=None with identity/None operators (A=B=C=1)."""
    H = _complex_herm_operator(seed=61)
    c_ops = [_complex_collapse(seed=43)]
    tlist = [0.0, 0.2]
    taulist = [0.0, 0.3]
    res = corr.correlation_3op_2t(H, None, tlist, taulist, c_ops, None, None, None, solver='me')
    np.testing.assert_allclose(res, np.ones_like(res), rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_state0_none_hermitian_conjugate_symmetry_s2_8():
    """[O3] Adjoint symmetry: corr(A,B,C) vs corr(C†,B†,A†) conjugate."""
    H = _complex_herm_operator(seed=91)
    c_ops = [_complex_collapse(seed=59)]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = [0.0, 0.2]
    taulist = [0.0, 0.15, 0.4]
    res = corr.correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    res_adj = corr.correlation_3op_2t(H, None, tlist, taulist, c_ops, c_op.dag(), b_op.dag(), a_op.dag(), solver='me')
    np.testing.assert_allclose(res_adj, res.conj(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_state0_none_3d_complex_s2_9():
    """state0=None branch with d=3 complex operators."""
    H = _complex_herm_operator(seed=101, d=3)
    c_ops = [_complex_collapse(seed=67, d=3)]
    rng = np.random.default_rng(103)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    B = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    C = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    a_op = Qobj(A, dims=[[3], [3]])
    b_op = Qobj(B, dims=[[3], [3]])
    c_op = Qobj(C, dims=[[3], [3]])
    tlist = [0.0, 0.2]
    taulist = [0.0, 0.3]
    res = corr.correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    rho_ss = qutip.steadystate(H, c_ops)
    ref = corr.correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert res.shape == (2, 2)
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3op_2t_state0_none_ket_state0_equivalence_s2_10():
    """state0=None vs explicit steadystate ket/density matrix equivalence."""
    H = _complex_herm_operator(seed=111)
    c_ops = [_complex_collapse(seed=73)]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = [0.0, 0.3]
    taulist = [0.0, 0.2, 0.5]
    res_none = corr.correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    rho_ss = qutip.steadystate(H, c_ops)
    res_dm = corr.correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    np.testing.assert_allclose(res_none, res_dm, rtol=1e-06, atol=1e-07)
    rho_full = rho_ss.full()
    np.testing.assert_allclose(rho_full, rho_full.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(rho_full), 1.0, rtol=1e-06, atol=1e-07)
    eigvals = np.linalg.eigvalsh(rho_full)
    assert np.all(eigvals >= -1e-08)

def test_qsc_r2_3op_2t_state0_none_returns_complex_ndarray_s2_11():
    """Return type and complex dtype contract for the state0=None branch."""
    H = _complex_herm_operator(seed=121)
    c_ops = [_complex_collapse(seed=79)]
    a_op = sigmam()
    b_op = sigmap()
    c_op = sigmaz()
    tlist = [0.0, 0.2]
    taulist = [0.0, 0.1, 0.3]
    res = corr.correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert isinstance(res, np.ndarray)
    assert res.shape == (len(tlist), len(taulist))
    assert np.iscomplexobj(res)
    assert np.all(np.isfinite(res))
