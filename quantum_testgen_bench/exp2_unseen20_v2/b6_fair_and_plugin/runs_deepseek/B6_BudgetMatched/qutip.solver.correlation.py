"""Deterministic pytest suite for ``qutip.solver.correlation``.

Self-contained: only uses the installed qutip package plus numpy/pytest.
Reference values for the two-level examples are analytic; other checks use
independent matrix-algebra definitions of the correlation functions.
"""

import numpy as np
import pytest
import qutip as qt
from qutip import (basis, destroy, expect, qeye, sigmam, sigmap, sigmaz,
                   steadystate)

import qutip.solver.correlation as corr
from qutip.solver.correlation import (
    _corr_3op_1row,
    _make_solver,
    coherence_function_g1,
    coherence_function_g2,
    correlation_2op_1t,
    correlation_2op_2t,
    correlation_3op,
    correlation_3op_1t,
    correlation_3op_2t,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

TAU = np.linspace(0.0, 1.0, 11)
OMEGA = 1.0            # H = 0.5 * sigmaz -> transition frequency 1.0
GAMMA = 0.7            # decay rate
H0 = 0.5 * sigmaz()
COPS = [np.sqrt(GAMMA) * sigmam()]
PSI1 = basis(2, 1)     # excited state for this convention
RHO1 = PSI1.proj()

OPTS = {"progress_bar": False}


def _trace(mat):
    """Trace of a possibly non-Hermitian Qobj, returned as a complex scalar."""
    return complex(np.trace(np.asarray(mat.full())))


def _ref0(A, B, C, rho):
    """<A(0)B(0)C(0)> as implemented: Tr(B C rho A)."""
    I = qeye(rho.dims[0])
    A = I if A is None else A
    B = I if B is None else B
    C = I if C is None else C
    return _trace(B * C * rho * A)


# ---------------------------------------------------------------------------
# _make_solver
# ---------------------------------------------------------------------------

def test_make_solver_me_returns_mesolver():
    solver = _make_solver(H0, COPS, None, None, "me")
    assert isinstance(solver, qt.MESolver)
    assert "progress_bar" in solver.options


def test_make_solver_es_forces_diag_method():
    solver = _make_solver(H0, COPS, None, {"method": "dop853"}, "es")
    assert isinstance(solver, qt.MESolver)
    assert solver.options["method"] == "diag"


def test_make_solver_mc_removed():
    with pytest.raises(ValueError, match="MC solver for correlation has been removed"):
        _make_solver(H0, COPS, None, None, "mc")


def test_make_solver_unknown_name_is_unbound():
    # Current implementation leaves solver_instance unbound for unknown names.
    with pytest.raises(UnboundLocalError):
        _make_solver(H0, COPS, None, None, "not-a-solver")


def test_make_solver_accepts_qobjevo_and_args():
    Htd = qt.QobjEvo([0.5 * sigmaz(), [sigmam(), "w"]], args={"w": 0.0})
    solver = _make_solver(Htd, COPS, {"w": 0.0}, OPTS, "me")
    assert isinstance(solver, qt.MESolver)


# ---------------------------------------------------------------------------
# correlation_2op_1t
# ---------------------------------------------------------------------------

def test_2op_1t_closed_system_analytic():
    out = correlation_2op_1t(H0, PSI1, TAU, [], sigmam(), sigmap(),
                             options=OPTS)
    assert isinstance(out, np.ndarray)
    assert out.shape == TAU.shape
    assert np.allclose(out, np.exp(-1j * OMEGA * TAU), atol=1e-6)


def test_2op_1t_damped_analytic():
    out = correlation_2op_1t(H0, PSI1, TAU, COPS, sigmam(), sigmap(),
                             options=OPTS)
    expected = np.exp(-(1j * OMEGA + GAMMA / 2) * TAU)
    assert np.allclose(out, expected, atol=1e-5)


def test_2op_1t_decay_is_monotonic_in_magnitude():
    out = correlation_2op_1t(H0, PSI1, TAU, COPS, sigmam(), sigmap(),
                             options=OPTS)
    assert np.all(np.diff(np.abs(out)) < 1e-10)


def test_2op_1t_zero_tau_matches_operator_product():
    out = correlation_2op_1t(H0, PSI1, TAU, COPS, sigmam(), sigmap(),
                             options=OPTS)
    assert np.isclose(out[0], _ref0(None, sigmam(), sigmap(), RHO1), atol=1e-9)
    assert np.isclose(out[0], complex(expect(sigmam() * sigmap(), PSI1)), atol=1e-9)


def test_2op_1t_ket_and_density_matrix_agree():
    from_ket = correlation_2op_1t(H0, PSI1, TAU, COPS, sigmam(), sigmap(),
                                  options=OPTS)
    from_dm = correlation_2op_1t(H0, RHO1, TAU, COPS, sigmam(), sigmap(),
                                 options=OPTS)
    assert np.allclose(from_ket, from_dm, atol=1e-12)


def test_2op_1t_reverse_is_conjugate_here():
    fwd = correlation_2op_1t(H0, PSI1, TAU, COPS, sigmam(), sigmap(),
                             options=OPTS)
    rev = correlation_2op_1t(H0, PSI1, TAU, COPS, sigmam(), sigmap(),
                             reverse=True, options=OPTS)
    assert np.allclose(rev, np.conj(fwd), atol=1e-6)
    assert np.isclose(rev[0], _ref0(sigmam(), sigmap(), None, RHO1), atol=1e-9)


def test_2op_1t_reverse_zero_tau_matches_definition():
    rev = correlation_2op_1t(H0, PSI1, TAU, [], sigmam(), sigmap(),
                             reverse=True, options=OPTS)
    assert np.isclose(rev[0], _ref0(sigmam(), sigmap(), None, RHO1), atol=1e-9)


def test_2op_1t_state0_none_uses_steady_state():
    auto = correlation_2op_1t(H0, None, TAU, COPS, sigmam(), sigmap(),
                              options=OPTS)
    rho_ss = steadystate(H0, COPS)
    explicit = correlation_2op_1t(H0, rho_ss, TAU, COPS, sigmam(), sigmap(),
                                  options=OPTS)
    assert np.allclose(auto, explicit, atol=1e-6)


def test_2op_1t_es_solver_matches_me():
    me = correlation_2op_1t(H0, PSI1, TAU, COPS, sigmam(), sigmap(),
                            solver="me", options=OPTS)
    es = correlation_2op_1t(H0, PSI1, TAU, COPS, sigmam(), sigmap(),
                            solver="es", options=OPTS)
    assert np.allclose(me, es, atol=1e-5)


def test_2op_1t_taulist_list_accepted():
    out = correlation_2op_1t(H0, PSI1, list(TAU), COPS, sigmam(), sigmap(),
                             options=OPTS)
    assert isinstance(out, np.ndarray)
    assert len(out) == len(TAU)


def test_2op_1t_time_dependent_hamiltonian_with_args():
    Htd = qt.QobjEvo([0.5 * sigmaz(), [sigmam(), "w"]], args={"w": 0.0})
    out = correlation_2op_1t(Htd, PSI1, TAU, COPS, sigmam(), sigmap(),
                             args={"w": 0.0}, options=OPTS)
    expected = np.exp(-(1j * OMEGA + GAMMA / 2) * TAU)
    assert np.allclose(out, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# correlation_2op_2t
# ---------------------------------------------------------------------------

def test_2op_2t_shape_and_first_row_matches_1t():
    mat = correlation_2op_2t(H0, PSI1, [0.0], TAU, COPS, sigmam(), sigmap(),
                             options=OPTS)
    one = correlation_2op_1t(H0, PSI1, TAU, COPS, sigmam(), sigmap(),
                             options=OPTS)
    assert mat.shape == (1, len(TAU))
    assert np.allclose(mat[0], one, atol=1e-9)


def test_2op_2t_multiple_times_shape():
    tlist = [0.0, 0.3, 0.6]
    mat = correlation_2op_2t(H0, PSI1, tlist, TAU, COPS, sigmam(), sigmap(),
                             options=OPTS)
    assert mat.shape == (len(tlist), len(TAU))
    # At tau=0 the value is Tr(B C rho(t) A) with A=I.
    for i, t in enumerate(tlist):
        rho_t = qt.mesolve(H0, RHO1, [t], COPS, options=OPTS).states[-1]
        assert np.isclose(mat[i, 0], _trace(sigmam() * sigmap() * rho_t),
                          atol=1e-6)


def test_2op_2t_tlist_none_defaults_to_zero():
    mat = correlation_2op_2t(H0, PSI1, None, TAU, COPS, sigmam(), sigmap(),
                             options=OPTS)
    assert mat.shape == (1, len(TAU))
    one = correlation_2op_1t(H0, PSI1, TAU, COPS, sigmam(), sigmap(),
                             options=OPTS)
    assert np.allclose(mat[0], one, atol=1e-9)


def test_2op_2t_reverse_first_row_matches_reverse_1t():
    mat = correlation_2op_2t(H0, PSI1, [0.0], TAU, COPS, sigmam(), sigmap(),
                             reverse=True, options=OPTS)
    one = correlation_2op_1t(H0, PSI1, TAU, COPS, sigmam(), sigmap(),
                             reverse=True, options=OPTS)
    assert np.allclose(mat[0], one, atol=1e-9)


def test_2op_2t_max_t_plus_tau_zero_padding():
    tlist = [0.0, 0.5]
    max_t = 0.75
    mat = correlation_2op_2t(H0, PSI1, tlist, TAU, COPS, sigmam(), sigmap(),
                             max_t_plus_tau=max_t, options=OPTS)
    assert mat.shape == (2, len(TAU))
    # t = 0.0 -> tau <= 0.75 computed (tau = 0.0 ... 0.7), rest zero.
    assert np.allclose(mat[0, :8],
                       correlation_2op_1t(H0, PSI1, TAU, COPS, sigmam(),
                                          sigmap(), options=OPTS)[:8],
                       atol=1e-9)
    assert np.all(mat[0, 8:] == 0)
    # t = 0.5 -> tau <= 0.25 computed (tau = 0.0, 0.1, 0.2), rest zero.
    assert np.all(mat[1, :3] != 0)
    assert np.all(mat[1, 3:] == 0)


def test_2op_2t_max_t_plus_tau_none_computes_all():
    mat = correlation_2op_2t(H0, PSI1, [0.0, 0.5], TAU, COPS, sigmam(),
                             sigmap(), max_t_plus_tau=None, options=OPTS)
    assert not np.any(mat == 0)


def test_2op_2t_explicit_serial_map():
    mat = correlation_2op_2t(H0, PSI1, [0.0], TAU, COPS, sigmam(), sigmap(),
                             map="serial", options=OPTS)
    one = correlation_2op_1t(H0, PSI1, TAU, COPS, sigmam(), sigmap(),
                             options=OPTS)
    assert np.allclose(mat[0], one, atol=1e-9)


def test_2op_2t_invalid_map_raises_keyerror():
    with pytest.raises(KeyError):
        correlation_2op_2t(H0, PSI1, [0.0], TAU, COPS, sigmam(), sigmap(),
                           map="definitely-not-a-map", options=OPTS)


# ---------------------------------------------------------------------------
# correlation_3op_1t / correlation_3op_2t
# ---------------------------------------------------------------------------

def test_3op_1t_with_identity_A_matches_forward_2op_1t():
    ref = correlation_2op_1t(H0, PSI1, TAU, COPS, sigmam(), sigmap(),
                             options=OPTS)
    out = correlation_3op_1t(H0, PSI1, TAU, COPS, None, sigmam(), sigmap(),
                             options=OPTS)
    assert np.allclose(out, ref, atol=1e-9)
    out_one = correlation_3op_1t(H0, PSI1, TAU, COPS, 1, sigmam(), sigmap(),
                                 options=OPTS)
    assert np.allclose(out_one, ref, atol=1e-9)


def test_3op_1t_zero_tau_matches_trace_definition():
    a, b, c = sigmam(), sigmap(), None
    out = correlation_3op_1t(H0, RHO1, TAU, COPS, a, b, c, options=OPTS)
    assert not np.isclose(out[0], 0.0)
    assert np.isclose(out[0], _ref0(a, b, c, RHO1), atol=1e-9)


def test_3op_1t_ket_and_dm_agree():
    a, b, c = sigmam(), sigmap(), None
    ket = correlation_3op_1t(H0, PSI1, TAU, COPS, a, b, c, options=OPTS)
    dm = correlation_3op_1t(H0, RHO1, TAU, COPS, a, b, c, options=OPTS)
    assert np.allclose(ket, dm, atol=1e-12)


def test_3op_1t_state0_none_uses_steady_state():
    auto = correlation_3op_1t(H0, None, TAU, COPS, sigmam(), sigmam(),
                              sigmap(), options=OPTS)
    explicit = correlation_3op_1t(H0, steadystate(H0, COPS), TAU, COPS,
                                  sigmam(), sigmam(), sigmap(), options=OPTS)
    assert np.allclose(auto, explicit, atol=1e-6)


def test_3op_2t_first_row_matches_3op_1t():
    a, b, c = None, sigmam(), sigmap()
    mat = correlation_3op_2t(H0, PSI1, [0.0], TAU, COPS, a, b, c,
                             options=OPTS)
    one = correlation_3op_1t(H0, PSI1, TAU, COPS, a, b, c, options=OPTS)
    assert mat.shape == (1, len(TAU))
    assert np.allclose(mat[0], one, atol=1e-9)


def test_3op_2t_tlist_none_defaults_to_zero():
    a, b, c = None, sigmam(), sigmap()
    mat = correlation_3op_2t(H0, PSI1, None, TAU, COPS, a, b, c,
                             options=OPTS)
    one = correlation_3op_1t(H0, PSI1, TAU, COPS, a, b, c, options=OPTS)
    assert mat.shape == (1, len(TAU))
    assert np.allclose(mat[0], one, atol=1e-9)


def test_3op_2t_max_t_plus_tau_zero_padding():
    a, b, c = None, sigmam(), sigmap()
    mat = correlation_3op_2t(H0, PSI1, [0.0, 0.5], TAU, COPS, a, b, c,
                             max_t_plus_tau=0.75, options=OPTS)
    assert np.all(mat[0, 8:] == 0)
    assert np.all(mat[1, 3:] == 0)
    assert np.all(mat[1, :3] != 0)


# ---------------------------------------------------------------------------
# correlation_3op dispatch / generic behaviour
# ---------------------------------------------------------------------------

def test_3op_all_none_operators_give_trace():
    mat = correlation_3op(_make_solver(H0, COPS, None, OPTS, "me"), RHO1,
                          [0.0, 0.5], TAU, None, None, None)
    assert mat.shape == (2, len(TAU))
    assert np.allclose(mat, 1.0, atol=1e-9)


def test_3op_all_identity_int_operators_give_trace():
    mat = correlation_3op(_make_solver(H0, COPS, None, OPTS, "me"), RHO1,
                          [0.0], TAU, 1, 1, 1)
    assert np.allclose(mat, 1.0, atol=1e-9)


def test_3op_ket_state_is_projected_internally():
    solver = _make_solver(H0, [], None, OPTS, "me")
    from_ket = correlation_3op(solver, PSI1, [0.0], TAU, None, sigmam(),
                               sigmap())
    solver2 = _make_solver(H0, [], None, OPTS, "me")
    from_dm = correlation_3op(solver2, RHO1, [0.0], TAU, None, sigmam(),
                              sigmap())
    assert np.allclose(from_ket, from_dm, atol=1e-12)


def test_3op_tlist_none_still_returns_matrix_for_dm_solver():
    solver = _make_solver(H0, COPS, None, OPTS, "me")
    mat = correlation_3op(solver, RHO1, None, TAU, None, sigmam(), sigmap())
    # ``tlist`` is iterated directly here; None gives an empty result.
    assert mat.shape == (0, len(TAU))


def test_3op_mc_solver_raises_typeerror():
    mc_solver = qt.MCSolver(H0, COPS, options={"progress_bar": False})
    with pytest.raises(TypeError, match="Monte Carlo"):
        correlation_3op(mc_solver, RHO1, [0.0], TAU, None, sigmam(), sigmap())


def test_3op_heom_solver_raises_typeerror():
    heom_solver = object.__new__(qt.HEOMSolver)
    with pytest.raises(TypeError, match="HEOM"):
        correlation_3op(heom_solver, RHO1, [0.0], TAU, None, sigmam(),
                        sigmap())


def test_3op_unsupported_solver_raises_typeerror():
    with pytest.raises(TypeError, match="Only solvers able"):
        correlation_3op("not-a-solver", RHO1, [0.0], TAU, None, sigmam(),
                        sigmap())


def test_3op_invalid_map_raises_keyerror():
    solver = _make_solver(H0, COPS, None, OPTS, "me")
    with pytest.raises(KeyError):
        correlation_3op(solver, RHO1, [0.0], TAU, None, sigmam(), sigmap(),
                        map="nope")


def test_3op_solver_options_are_restored():
    solver = _make_solver(H0, COPS, None, OPTS, "me")
    solver.options["normalize_output"] = True
    solver.options["progress_bar"] = True
    before = solver.options.copy()
    correlation_3op(solver, RHO1, [0.0, 0.5], TAU, None, sigmam(), sigmap())
    assert solver.options["normalize_output"] == before["normalize_output"]
    assert solver.options["progress_bar"] == before["progress_bar"]


def test_3op_brsolver_supported():
    br_solver = qt.BRSolver(H0, [], options={"progress_bar": False})
    result = correlation_3op(br_solver, RHO1, [0.0], TAU, None, sigmam(),
                             sigmap())
    ref = correlation_2op_1t(H0, RHO1, TAU, [], sigmam(), sigmap(),
                             options=OPTS)
    assert np.allclose(result[0], ref, atol=1e-6)


# ---------------------------------------------------------------------------
# _corr_3op_1row (internal helper)
# ---------------------------------------------------------------------------

def test_corr_3op_1row_zero_padding_and_values():
    solver = _make_solver(H0, [], None, OPTS, "me")
    B = qt.QobjEvo(sigmap())
    rho_mod = sigmam() * RHO1
    n_tau = 7
    taulist_shifted = TAU[:3]
    row = _corr_3op_1row((rho_mod, taulist_shifted, 3), solver, B, n_tau)
    assert row.shape == (n_tau,)
    assert row.dtype == complex
    expected = solver.run(rho_mod, taulist_shifted, e_ops=B).expect[0]
    assert np.allclose(row[:3], expected, atol=1e-9)
    assert np.all(row[3:] == 0)


def test_corr_3op_1row_n_compute_zero_is_all_zeros():
    solver = _make_solver(H0, [], None, OPTS, "me")
    B = qt.QobjEvo(qeye(2))
    row = _corr_3op_1row((RHO1, np.array([]), 0), solver, B, 5)
    assert row.shape == (5,)
    assert np.all(row == 0)


# ---------------------------------------------------------------------------
# coherence_function_g1 / g2
# ---------------------------------------------------------------------------

def test_g1_matches_correlation_and_normalization():
    a = destroy(2)
    g1, G1 = coherence_function_g1(H0, PSI1, TAU, COPS, a, options=OPTS)
    ref = correlation_2op_1t(H0, PSI1, TAU, COPS, a.dag(), a, options=OPTS)
    assert np.allclose(G1, ref, atol=1e-6)
    n = qt.mesolve(H0, PSI1, TAU, COPS, e_ops=[a.dag() * a],
                   options=OPTS).expect[0]
    assert np.isclose(G1[0], n[0], atol=1e-9)
    assert np.isclose(g1[0], 1.0, atol=1e-9)
    # Implementation divides by the *initial* occupation n[0].
    assert np.allclose(g1, G1 / n[0], atol=1e-6)
    assert len(g1) == len(TAU) and len(G1) == len(TAU)


def test_g1_state0_none_uses_steady_state():
    a = destroy(2)
    auto_g1, auto_G1 = coherence_function_g1(H0, None, TAU, COPS, a,
                                             options=OPTS)
    rho_ss = steadystate(H0, COPS)
    ref_g1, ref_G1 = coherence_function_g1(H0, rho_ss, TAU, COPS, a,
                                           options=OPTS)
    assert np.allclose(auto_G1, ref_G1, atol=1e-6)
    assert np.allclose(auto_g1, ref_g1, atol=1e-6)


def test_g2_matches_correlation_and_normalization():
    a = destroy(2)
    g2, G2 = coherence_function_g2(H0, PSI1, TAU, COPS, a, options=OPTS)
    ref = correlation_3op_1t(H0, PSI1, TAU, COPS, a.dag(),
                             a.dag() * a, a, options=OPTS)
    assert np.allclose(G2, ref, atol=1e-6)
    n = qt.mesolve(H0, PSI1, TAU, COPS, e_ops=[a.dag() * a],
                   options=OPTS).expect[0]
    assert np.isclose(G2[0], 0.0, atol=1e-9)
    assert np.isclose(g2[0], 0.0, atol=1e-9)
    assert np.allclose(g2, G2 / (n[0] * n), atol=1e-6)


def test_g2_state0_none_uses_steady_state():
    a = destroy(2)
    auto_g2, auto_G2 = coherence_function_g2(H0, None, TAU, COPS, a,
                                             options=OPTS)
    rho_ss = steadystate(H0, COPS)
    ref_g2, ref_G2 = coherence_function_g2(H0, rho_ss, TAU, COPS, a,
                                           options=OPTS)
    assert np.allclose(auto_G2, ref_G2, atol=1e-6)
    assert np.allclose(auto_g2, ref_g2, atol=1e-6)


def test_g1_g2_return_tuple_types():
    a = destroy(2)
    out1 = coherence_function_g1(H0, PSI1, TAU, COPS, a, options=OPTS)
    out2 = coherence_function_g2(H0, PSI1, TAU, COPS, a, options=OPTS)
    assert isinstance(out1, tuple) and len(out1) == 2
    assert isinstance(out2, tuple) and len(out2) == 2
    assert all(isinstance(x, np.ndarray) for x in out1 + out2)
