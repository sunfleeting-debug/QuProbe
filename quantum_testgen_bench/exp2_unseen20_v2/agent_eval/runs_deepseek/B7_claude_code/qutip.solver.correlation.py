"""Deterministic pytest unit tests for qutip.solver.correlation.

These tests import from the *installed* package ``qutip.solver.correlation``
and never from the read-only source copy in the workspace.
"""

import numpy as np
import pytest

import qutip
from qutip import (
    Qobj, QobjEvo, basis, coherent, destroy, expect, qeye, sigmam, sigmaz,
    tensor, steadystate,
)
from qutip.solver.correlation import (
    correlation_2op_1t, correlation_2op_2t,
    correlation_3op_1t, correlation_3op_2t,
    correlation_3op, coherence_function_g1, coherence_function_g2,
    _corr_3op_1row, _correlation_3op_dm, _make_solver,
)
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.brmesolve import BRSolver
from qutip.solver.parallel import serial_map


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def cavity():
    """A damped harmonic oscillator with an initially-excited Fock state."""
    N = 5
    a = destroy(N)
    H = 1.0 * a.dag() * a
    kappa = 0.3
    c_ops = [np.sqrt(kappa) * a]
    psi0 = basis(N, 2)
    taus = np.linspace(0.0, 3.0, 7)
    return dict(N=N, a=a, H=H, c_ops=c_ops, psi0=psi0, taus=taus)


@pytest.fixture
def qubit():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = basis(2, 1)
    taus = np.linspace(0.0, 2.0, 6)
    return dict(H=H, c_ops=c_ops, psi0=psi0, taus=taus)


# ---------------------------------------------------------------------------
# __all__ / public API surface
# ---------------------------------------------------------------------------

def test_module_exports():
    import qutip.solver.correlation as mod
    expected = {
        'correlation_3op',
        'correlation_2op_1t', 'correlation_2op_2t', 'correlation_3op_1t',
        'correlation_3op_2t', 'coherence_function_g1', 'coherence_function_g2',
    }
    assert set(mod.__all__) == expected
    for name in expected:
        assert hasattr(mod, name)


# ---------------------------------------------------------------------------
# correlation_2op_1t
# ---------------------------------------------------------------------------

def test_2op_1t_zero_time_is_expectation(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    corr = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a)
    # <A(0)B(0)> = <a^dag a> = 2 for Fock |2>
    assert corr[0] == pytest.approx(2.0, abs=1e-8)


def test_2op_1t_shape_and_dtype(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    corr = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a)
    assert isinstance(corr, np.ndarray)
    assert corr.shape == taus.shape


def test_2op_1t_accepts_list_taulist(cavity):
    a, H, c_ops, psi0 = (cavity[k] for k in ("a", "H", "c_ops", "psi0"))
    corr = correlation_2op_1t(H, psi0, [0, 1, 2], c_ops, a.dag(), a)
    assert corr.shape == (3,)


def test_2op_1t_ket_equals_dm(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    ket = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a)
    dm = correlation_2op_1t(H, psi0.proj(), taus, c_ops, a.dag(), a)
    assert np.allclose(ket, dm)


def test_2op_1t_solver_es_matches_me(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    me = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a, solver="me")
    es = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a, solver="es")
    assert np.allclose(me, es)


def test_2op_1t_reverse_swaps_operators(cavity):
    # With a symmetric observable the reversed correlation matches at the
    # round-trip but the operator placement differs; verify it equals the
    # explicit reversed 3op computation.
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    rev = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a, reverse=True)
    solver = _make_solver(H, c_ops, None, None, "me")
    ref = correlation_3op(solver, psi0, [0], taus, a.dag(), a, 1)[0]
    assert np.allclose(rev, ref)


def test_2op_1t_none_state_uses_steadystate(cavity):
    a, H, c_ops, taus = (cavity[k] for k in ("a", "H", "c_ops", "taus"))
    ss = steadystate(H, c_ops)
    corr = correlation_2op_1t(H, None, taus, c_ops, a.dag(), a)
    ss_corr = correlation_2op_1t(H, ss, taus, c_ops, a.dag(), a)
    assert np.allclose(corr, ss_corr)
    # steady state here is vacuum; expectation of a^dag a is 0
    assert corr[0] == pytest.approx(0.0, abs=1e-8)


def test_2op_1t_manual_cross_check(cavity):
    """Reproduce correlation_2op_1t by hand with the solver."""
    import qutip.solver.correlation as mod
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    corr = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a)

    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    solver.options["normalize_output"] = False
    rho_mod = a * psi0.proj()
    res = solver.run(rho_mod, taus)
    manual = np.array([expect(rho, a.dag()) for rho in res.states])
    assert np.allclose(corr, manual)


# ---------------------------------------------------------------------------
# correlation_2op_2t
# ---------------------------------------------------------------------------

def test_2op_2t_shape(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    tlist = np.linspace(0.0, 1.0, 4)
    corr = correlation_2op_2t(H, psi0, tlist, taus, c_ops, a.dag(), a)
    assert corr.shape == (tlist.size, taus.size)


def test_2op_2t_tlist_none(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    corr = correlation_2op_2t(H, psi0, None, taus, c_ops, a.dag(), a)
    assert corr.shape == (1, taus.size)


def test_2op_2t_first_row_zero_time(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    tlist = np.array([0.0])
    corr = correlation_2op_2t(H, psi0, tlist, taus, c_ops, a.dag(), a)
    one = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a)
    assert np.allclose(corr[0], one)


def test_2op_2t_max_t_plus_tau_zeros_skipped(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    tlist = np.array([0.0, 0.5, 1.0])
    cut = 0.6
    corr = correlation_2op_2t(H, psi0, tlist, taus, c_ops, a.dag(), a,
                              max_t_plus_tau=cut)
    full = correlation_2op_2t(H, psi0, tlist, taus, c_ops, a.dag(), a)
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taus):
            if t + tau > cut:
                assert corr[i, j] == 0
            else:
                assert corr[i, j] == pytest.approx(full[i, j])


def test_2op_2t_none_state(cavity):
    a, H, c_ops, taus = (cavity[k] for k in ("a", "H", "c_ops", "taus"))
    tlist = np.array([0.0, 1.0])
    corr = correlation_2op_2t(H, None, tlist, taus, c_ops, a.dag(), a)
    assert corr.shape == (2, taus.size)


def test_2op_2t_map_kw_serial(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    tlist = np.array([0.0, 0.5])
    corr = correlation_2op_2t(H, psi0, tlist, taus, c_ops, a.dag(), a,
                              map="serial", map_kw={"num_cpus": 1})
    ref = correlation_2op_2t(H, psi0, tlist, taus, c_ops, a.dag(), a)
    assert np.allclose(corr, ref)


# ---------------------------------------------------------------------------
# correlation_3op_1t / correlation_3op_2t
# ---------------------------------------------------------------------------

def test_3op_1t_shape(qubit):
    H, c_ops, psi0, taus = (qubit[k] for k in
                            ("H", "c_ops", "psi0", "taus"))
    corr = correlation_3op_1t(H, psi0, taus, c_ops,
                              sigmam().dag(), sigmam().dag() * sigmam(),
                              sigmam())
    assert corr.shape == taus.shape


def test_3op_1t_emission_operator_first_value(qubit):
    # <A(0)B(0)C(0)> with A=sigma+, B=sigma+sigma-, C=sigma-
    # = <sigma+ sigma+ sigma- sigma->  (projector ordering) on the excited
    # state is zero for a two-level system (sigma+ sigma+ = 0).
    H, c_ops, psi0, taus = (qubit[k] for k in
                            ("H", "c_ops", "psi0", "taus"))
    sp = sigmam().dag()
    corr = correlation_3op_1t(H, psi0, taus, c_ops, sp, sp * sigmam(), sigmam())
    assert corr[0] == pytest.approx(0.0, abs=1e-10)


def test_3op_1t_none_state(qubit):
    H, c_ops, taus = (qubit[k] for k in ("H", "c_ops", "taus"))
    sp = sigmam().dag()
    corr = correlation_3op_1t(H, None, taus, c_ops, sp, sp * sigmam(), sigmam())
    assert corr.shape == taus.shape
    assert np.allclose(corr, 0.0, atol=1e-10)


def test_3op_2t_shape(qubit):
    H, c_ops, psi0, taus = (qubit[k] for k in
                            ("H", "c_ops", "psi0", "taus"))
    tlist = np.array([0.0, 0.5])
    sp = sigmam().dag()
    corr = correlation_3op_2t(H, psi0, tlist, taus, c_ops,
                              sp, sp * sigmam(), sigmam())
    assert corr.shape == (tlist.size, taus.size)


def test_3op_2t_tlist_none(qubit):
    H, c_ops, psi0, taus = (qubit[k] for k in
                            ("H", "c_ops", "psi0", "taus"))
    sp = sigmam().dag()
    corr = correlation_3op_2t(H, None, None, taus, c_ops,
                              sp, sp * sigmam(), sigmam())
    assert corr.shape == (1, taus.size)


def test_3op_2t_max_t_plus_tau(qubit):
    H, c_ops, psi0, taus = (qubit[k] for k in
                            ("H", "c_ops", "psi0", "taus"))
    tlist = np.array([0.0, 0.5])
    sp = sigmam().dag()
    corr = correlation_3op_2t(H, psi0, tlist, taus, c_ops,
                              sp, sp * sigmam(), sigmam(),
                              max_t_plus_tau=0.4)
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taus):
            if t + tau > 0.4:
                assert corr[i, j] == 0


# ---------------------------------------------------------------------------
# coherence functions
# ---------------------------------------------------------------------------

def test_g1_single_photon_at_zero_is_one(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    g1, G1 = coherence_function_g1(H, psi0, taus, c_ops, a)
    assert g1.shape == taus.shape
    assert G1.shape == taus.shape
    assert g1[0] == pytest.approx(1.0, abs=1e-8)


def test_g1_unnormalized_matches_2op(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    g1, G1 = coherence_function_g1(H, psi0, taus, c_ops, a)
    ref = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a)
    assert np.allclose(G1, ref)


def test_g2_fock_state_value(cavity):
    a, H, c_ops, taus = (cavity[k] for k in ("a", "H", "c_ops", "taus"))
    # For a Fock state |2> at tau=0, g2(0) = 1 - 1/2 = 0.5
    g2, G2 = coherence_function_g2(H, basis(5, 2), taus, c_ops, a)
    assert g2[0] == pytest.approx(0.5, abs=1e-8)


def test_g2_fock_one_is_zero(cavity):
    a, H, c_ops, taus = (cavity[k] for k in ("a", "H", "c_ops", "taus"))
    g2, G2 = coherence_function_g2(H, basis(5, 1), taus, c_ops, a)
    assert g2[0] == pytest.approx(0.0, abs=1e-8)


def test_g2_unnormalized_consistency(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    g2, G2 = coherence_function_g2(H, psi0, taus, c_ops, a)
    G2_ref = correlation_3op_1t(H, psi0, taus, c_ops,
                                a.dag(), a.dag() * a, a)
    assert np.allclose(G2, G2_ref)


def test_g1_g2_shapes_and_consistency(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    g1, G1 = coherence_function_g1(H, psi0, taus, c_ops, a)
    g2, G2 = coherence_function_g2(H, psi0, taus, c_ops, a)
    assert g1.shape == g2.shape == taus.shape
    n0 = expect(a.dag() * a, psi0)
    # G1(0) = n0, G2(0) = n0*(n0-1) for Fock state
    assert G1[0] == pytest.approx(n0, abs=1e-8)
    assert G2[0] == pytest.approx(n0 * (n0 - 1), abs=1e-8)


# ---------------------------------------------------------------------------
# correlation_3op / dispatch
# ---------------------------------------------------------------------------

def test_correlation_3op_identity_defaults(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    solver = _make_solver(H, c_ops, None, None, "me")
    # A and C default to identity -> <A(t) B(t+tau) C(t)>
    # = <a^dag(t+tau) a(t)> = correlation_2op_1t.
    out = correlation_3op(solver, psi0, [0], taus, None, a.dag(), a)
    ref = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a)
    assert np.allclose(out[0], ref)


def test_correlation_3op_explicit_identity_int(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    solver = _make_solver(H, c_ops, None, None, "me")
    # Passing the integer 1 for A and C is treated the same as None.
    out = correlation_3op(solver, psi0, [0], taus, 1, a.dag(), a)
    ref = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a)
    assert np.allclose(out[0], ref)


def test_correlation_3op_ket_and_dm_equivalent(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    solver = _make_solver(H, c_ops, None, None, "me")
    ket = correlation_3op(solver, psi0, [0], taus, None, a.dag(), a)
    dm = correlation_3op(solver, psi0.proj(), [0], taus, None, a.dag(), a)
    assert np.allclose(ket, dm)


def test_correlation_3op_restores_solver_options(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    solver = _make_solver(H, c_ops, None, {"store_states": True}, "me")
    before = dict(solver.options)
    correlation_3op(solver, psi0, [0], taus, None, a.dag(), a)
    after = dict(solver.options)
    assert before == after


def test_correlation_3op_brsolver(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    # BRSolver with no dissipators behaves like a closed system.
    br = BRSolver(QobjEvo(H), [])
    out = correlation_3op(br, psi0, [0], taus, None, a.dag(), a)
    ref = correlation_2op_1t(H, psi0, taus, [], a.dag(), a)
    assert np.allclose(out[0], ref)


def test_correlation_3op_mc_solver_type_error(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    mc = MCSolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    with pytest.raises(TypeError, match="Monte Carlo"):
        correlation_3op(mc, psi0, [0], taus, None, a.dag(), a)


def test_correlation_3op_unsupported_solver_type_error(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))

    class Dummy:
        pass

    with pytest.raises(TypeError, match="density matrices"):
        correlation_3op(Dummy(), psi0, [0], taus, None, a.dag(), a)


# ---------------------------------------------------------------------------
# _make_solver
# ---------------------------------------------------------------------------

def test_make_solver_me(qubit):
    H, c_ops = qubit["H"], qubit["c_ops"]
    solver = _make_solver(H, c_ops, None, None, "me")
    assert isinstance(solver, MESolver)


def test_make_solver_es_uses_diag(qubit):
    H, c_ops = qubit["H"], qubit["c_ops"]
    solver = _make_solver(H, c_ops, None, None, "es")
    assert isinstance(solver, MESolver)
    assert solver.options["method"] == "diag"


def test_make_solver_mc_raises(qubit):
    H, c_ops = qubit["H"], qubit["c_ops"]
    with pytest.raises(ValueError, match="MC solver"):
        _make_solver(H, c_ops, None, None, "mc")


def test_make_solver_args_passed(qubit):
    H, c_ops = qubit["H"], qubit["c_ops"]
    solver = _make_solver(H, c_ops, {"w": 1.0}, None, "me")
    assert isinstance(solver, MESolver)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def test_corr_3op_1row_zero_compute(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    solver.options["normalize_output"] = False
    solver.options["progress_bar"] = False
    row = _corr_3op_1row((psi0.proj(), taus, 0), solver, QobjEvo(a.dag()),
                         n_tau=len(taus))
    assert row.shape == (len(taus),)
    assert np.all(row == 0)


def test_corr_3op_1row_partial_compute(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    solver.options["normalize_output"] = False
    solver.options["progress_bar"] = False
    n = 3
    row = _corr_3op_1row((psi0.proj(), taus[:n], n), solver,
                         QobjEvo(a.dag()), n_tau=len(taus))
    assert row.shape == (len(taus),)
    assert np.all(row[n:] == 0)


def test_correlation_3op_dm_serial_map(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    solver = _make_solver(H, c_ops, None, None, "me")
    out = _correlation_3op_dm(
        solver, psi0.proj(), [0.0], np.asarray(taus),
        QobjEvo(qeye(cavity["N"])), QobjEvo(a.dag()), QobjEvo(a),
        map_func=serial_map,
    )
    assert isinstance(out, np.ndarray)
    assert out.shape == (1, len(taus))
    ref = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a)
    assert np.allclose(out[0], ref)


# ---------------------------------------------------------------------------
# Time-dependent Hamiltonians, args, options
# ---------------------------------------------------------------------------

@pytest.fixture
def td_cavity():
    N = 3
    a = destroy(N)
    H = [a.dag() * a, [a.dag() + a, 'w']]
    c_ops = [np.sqrt(0.1) * a]
    psi0 = basis(N, 1)
    taus = np.linspace(0.0, 1.0, 5)
    return dict(N=N, a=a, H=H, c_ops=c_ops, psi0=psi0, taus=taus,
                args={'w': 0.5})


def test_2op_1t_time_dependent_with_args(td_cavity):
    a, H, c_ops, psi0, taus = (td_cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    corr = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a,
                              args=td_cavity["args"])
    assert corr.shape == taus.shape
    assert np.all(np.isfinite(corr))
    # C(0) = <a^dag a> = 1 for Fock |1>
    assert corr[0] == pytest.approx(1.0, abs=1e-8)


def test_2op_1t_qobjevo_c_ops(td_cavity):
    a, psi0, taus = td_cavity["a"], td_cavity["psi0"], td_cavity["taus"]
    H = a.dag() * a
    c_qobj = correlation_2op_1t(H, psi0, taus, [np.sqrt(0.1) * a],
                                a.dag(), a)
    c_evo = correlation_2op_1t(H, psi0, taus, [QobjEvo(np.sqrt(0.1) * a)],
                               a.dag(), a)
    assert np.allclose(c_qobj, c_evo)


def test_2op_1t_args_constant_hamiltonian(td_cavity):
    a, psi0, taus = td_cavity["a"], td_cavity["psi0"], td_cavity["taus"]
    H = a.dag() * a
    corr = correlation_2op_1t(H, psi0, taus, [np.sqrt(0.1) * a],
                              a.dag(), a, args={'w': 0.5})
    assert np.allclose(corr,
                       correlation_2op_1t(H, psi0, taus, [np.sqrt(0.1) * a],
                                          a.dag(), a))


def test_3op_1t_time_dependent_args(td_cavity):
    a, H, c_ops, psi0, taus = (td_cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    corr = correlation_3op_1t(H, psi0, taus, c_ops,
                              a.dag() * a, a.dag(), a,
                              args=td_cavity["args"])
    assert corr.shape == taus.shape
    assert np.all(np.isfinite(corr))


def test_2op_2t_max_t_plus_tau_large_matches_full(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    tlist = np.array([0.0, 0.5])
    cut = correlation_2op_2t(H, psi0, tlist, taus, c_ops, a.dag(), a,
                             max_t_plus_tau=1e6)
    full = correlation_2op_2t(H, psi0, tlist, taus, c_ops, a.dag(), a)
    assert np.allclose(cut, full)


def test_2op_2t_reverse_shape(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    tlist = np.array([0.0, 0.5])
    corr = correlation_2op_2t(H, psi0, tlist, taus, c_ops, a.dag(), a,
                              reverse=True)
    assert corr.shape == (tlist.size, taus.size)


def test_2op_2t_diag_options_constant(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    tlist = np.array([0.0])
    ref = correlation_2op_2t(H, psi0, tlist, taus, c_ops, a.dag(), a)
    diag = correlation_2op_2t(H, psi0, tlist, taus, c_ops, a.dag(), a,
                              options={"method": "diag"})
    assert np.allclose(ref, diag, atol=1e-6)


def test_g1_none_state_uses_steady_state(td_cavity):
    a, taus = td_cavity["a"], td_cavity["taus"]
    H = a.dag() * a
    # The steady state of the damped cavity is vacuum (n=0), so the
    # normalization factor vanishes and g1 is NaN/inf (we do not assert
    # crash-free finiteness here, only that G1 is zero for vacuum).
    g1, G1 = coherence_function_g1(H, None, taus, [np.sqrt(0.1) * a], a)
    assert np.allclose(G1, 0.0, atol=1e-10)


def test_g1_g2_taulist_returned_shapes(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    g1, G1 = coherence_function_g1(H, psi0, taus, c_ops, a)
    g2, G2 = coherence_function_g2(H, psi0, taus, c_ops, a)
    for arr in (g1, G1, g2, G2):
        assert arr.shape == taus.shape


# ---------------------------------------------------------------------------
# HEOM solver dispatch
# ---------------------------------------------------------------------------

def test_correlation_3op_heom_raises_type_error():
    from qutip.solver.heom import HEOMSolver, DrudeLorentzBath
    N = 2
    a = destroy(N)
    H = a.dag() * a
    bath = DrudeLorentzBath(a, lam=0.1, gamma=1.0, T=0.5, Nk=2)
    heom = HEOMSolver(H, bath, max_depth=2)
    with pytest.raises(TypeError, match="HEOM is not supported"):
        correlation_3op(heom, basis(N, 1), [0], np.linspace(0, 1, 3),
                        None, a.dag(), a)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_repeated_calls_are_deterministic(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    c1 = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a)
    c2 = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a)
    assert np.array_equal(c1, c2)


def test_correlation_complex_dtype(cavity):
    a, H, c_ops, psi0, taus = (cavity[k] for k in
                               ("a", "H", "c_ops", "psi0", "taus"))
    corr = correlation_2op_1t(H, psi0, taus, c_ops, a.dag(), a)
    assert np.iscomplexobj(corr)
    assert corr.flags["C_CONTIGUOUS"] or corr.ndim == 1
