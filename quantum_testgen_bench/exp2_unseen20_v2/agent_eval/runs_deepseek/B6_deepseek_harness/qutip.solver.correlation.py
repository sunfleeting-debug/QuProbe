"""Generated pytest suite for the installed ``qutip.solver.correlation`` module.

The tests import exclusively from the real installed package and are
deterministic and self contained (no randomness, no file I/O).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from qutip import (
    Qobj,
    QobjEvo,
    coherent,
    destroy,
    expect,
    fock,
    ket2dm,
    qeye,
    steadystate,
    thermal_dm,
)
from qutip.solver.brmesolve import BRSolver
from qutip.solver.correlation import (
    _corr_3op_1row,
    _correlation_3op_dm,
    _make_solver,
    _maps,
    coherence_function_g1,
    coherence_function_g2,
    correlation_2op_1t,
    correlation_2op_2t,
    correlation_3op,
    correlation_3op_1t,
    correlation_3op_2t,
)
from qutip.solver.heom.bofin_solvers import HEOMSolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.mesolve import MESolver
from qutip.solver.parallel import serial_map

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sys():
    """A small damped cavity used by most tests."""
    n = 3
    a = destroy(n)
    H = 0.2 * a.dag() * a
    c_ops = [np.sqrt(0.1) * a]
    psi0 = coherent(n, 0.5)
    dm0 = ket2dm(psi0)
    taulist = np.linspace(0.0, 0.5, 5)
    return SimpleNamespace(
        n=n, a=a, H=H, c_ops=c_ops, psi0=psi0, dm0=dm0, taulist=taulist
    )


@pytest.fixture(scope="module")
def thermal_sys():
    """A cavity coupled to a thermal bath, so the steady state has n > 0."""
    n = 4
    a = destroy(n)
    H = 0 * a.dag() * a
    n_th = 0.5
    gamma = 0.2
    c_ops = [
        np.sqrt(gamma * (n_th + 1)) * a,
        np.sqrt(gamma * n_th) * a.dag(),
    ]
    taulist = np.linspace(0.0, 0.5, 4)
    return SimpleNamespace(n=n, a=a, H=H, c_ops=c_ops, taulist=taulist)


def _allclose(a, b, **kw):
    return np.allclose(np.asarray(a), np.asarray(b), **kw)


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------


def test_all_exports():
    import qutip.solver.correlation as corr

    expected = {
        "correlation_3op",
        "correlation_2op_1t",
        "correlation_2op_2t",
        "correlation_3op_1t",
        "correlation_3op_2t",
        "coherence_function_g1",
        "coherence_function_g2",
    }
    assert set(corr.__all__) == expected
    for name in expected:
        assert callable(getattr(corr, name))


# ---------------------------------------------------------------------------
# _make_solver
# ---------------------------------------------------------------------------


def test_make_solver_me_returns_mesolver(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, "me")
    assert isinstance(solver, MESolver)


def test_make_solver_es_forces_diag_method(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, {"method": "dop853"}, "es")
    assert isinstance(solver, MESolver)
    assert solver.options["method"] == "diag"


def test_make_solver_me_respects_options(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, {"method": "dop853"}, "me")
    assert solver.options["method"] == "dop853"


def test_make_solver_mc_raises_value_error(sys):
    with pytest.raises(ValueError, match="MC solver"):
        _make_solver(sys.H, sys.c_ops, None, None, "mc")


def test_make_solver_unknown_name_raises(sys):
    with pytest.raises(UnboundLocalError):
        _make_solver(sys.H, sys.c_ops, None, None, "not-a-solver")


def test_make_solver_accepts_args(sys):
    # Time-dependent Hamiltonian given as a coefficient string + args dict.
    h_td = [[sys.a.dag() * sys.a, "w"]]
    solver = _make_solver(h_td, sys.c_ops, {"w": 0.2}, None, "me")
    assert isinstance(solver, MESolver)


# ---------------------------------------------------------------------------
# correlation_2op_1t / correlation_3op_1t
# ---------------------------------------------------------------------------


def test_correlation_2op_1t_shape_and_dtype(sys):
    corr = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    assert corr.shape == sys.taulist.shape
    assert np.iscomplexobj(corr)


def test_correlation_3op_1t_shape(sys):
    corr = correlation_3op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, None, sys.a, sys.a.dag()
    )
    assert corr.shape == sys.taulist.shape


def test_identity_operators_give_one(sys):
    corr = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, qeye(sys.n), qeye(sys.n)
    )
    assert _allclose(corr, np.ones_like(corr), atol=1e-8)


def test_tau_zero_matches_expectation(sys):
    # <A(0)B(0)> == <A B> at tau = 0.
    got = correlation_2op_1t(
        sys.H, sys.dm0, [0.0], sys.c_ops, sys.a, sys.a.dag()
    )[0]
    expected = expect(sys.a * sys.a.dag(), sys.dm0)
    assert got == pytest.approx(expected, rel=1e-9, abs=1e-12)

    got2 = correlation_2op_1t(
        sys.H, sys.dm0, [0.0], sys.c_ops, sys.a.dag(), sys.a
    )[0]
    expected2 = expect(sys.a.dag() * sys.a, sys.dm0)
    assert got2 == pytest.approx(expected2, rel=1e-9, abs=1e-12)


def test_reverse_tau_zero_matches_expectation(sys):
    got = correlation_2op_1t(
        sys.H, sys.dm0, [0.0], sys.c_ops, sys.a, sys.a.dag(), reverse=True
    )[0]
    expected = expect(sys.a * sys.a.dag(), sys.dm0)
    assert got == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_reverse_matches_correlation_3op_1t(sys):
    fwd = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    ref_fwd = correlation_3op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, None, sys.a, sys.a.dag()
    )
    assert _allclose(fwd, ref_fwd, atol=1e-9)

    rev = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag(), reverse=True
    )
    ref_rev = correlation_3op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag(), None
    )
    assert _allclose(rev, ref_rev, atol=1e-9)


def test_correlation_2op_1t_accepts_list_taulist(sys):
    as_list = correlation_2op_1t(
        sys.H, sys.dm0, list(sys.taulist), sys.c_ops, sys.a, sys.a.dag()
    )
    as_array = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    assert _allclose(as_list, as_array, atol=1e-12)


def test_ket_and_density_matrix_agree(sys):
    from_ket = correlation_2op_1t(
        sys.H, sys.psi0, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    from_dm = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    assert _allclose(from_ket, from_dm, atol=1e-9)


def test_es_solver_matches_me(sys):
    me = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag(), solver="me"
    )
    es = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag(), solver="es"
    )
    assert _allclose(me, es, atol=1e-5)


def test_args_are_forwarded(sys):
    static = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    td = correlation_2op_1t(
        [[sys.a.dag() * sys.a, "w"]],
        sys.dm0,
        sys.taulist,
        sys.c_ops,
        sys.a,
        sys.a.dag(),
        args={"w": 0.2},
    )
    assert _allclose(static, td, atol=1e-9)


# ---------------------------------------------------------------------------
# Steady-state initial condition
# ---------------------------------------------------------------------------


def test_state0_none_uses_steady_state(sys):
    ss = steadystate(sys.H, sys.c_ops)
    auto = correlation_2op_1t(
        sys.H, None, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    explicit = correlation_2op_1t(
        sys.H, ss, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    assert _allclose(auto, explicit, atol=1e-8)


def test_state0_none_nondissipative_raises(sys):
    with pytest.raises(TypeError):
        correlation_2op_1t(sys.H, None, [0.0], [], sys.a, sys.a.dag())


# ---------------------------------------------------------------------------
# correlation_2op_2t / correlation_3op_2t
# ---------------------------------------------------------------------------


def test_correlation_2op_2t_shape(sys):
    corr = correlation_2op_2t(
        sys.H, sys.dm0, [0.0, 0.2], sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    assert corr.shape == (2, sys.taulist.size)
    assert np.iscomplexobj(corr)


def test_correlation_2op_2t_tlist_none(sys):
    corr = correlation_2op_2t(
        sys.H, sys.dm0, None, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    assert corr.shape == (1, sys.taulist.size)
    ref = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    assert _allclose(corr[0], ref, atol=1e-9)


def test_correlation_3op_2t_tlist_none(sys):
    corr = correlation_3op_2t(
        sys.H, sys.dm0, None, sys.taulist, sys.c_ops, None, sys.a, sys.a.dag()
    )
    assert corr.shape == (1, sys.taulist.size)


def test_3op_2t_with_single_t_matches_1t(sys):
    two_t = correlation_3op_2t(
        sys.H, sys.dm0, [0.0], sys.taulist, sys.c_ops, None, sys.a, sys.a.dag()
    )
    one_t = correlation_3op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, None, sys.a, sys.a.dag()
    )
    assert _allclose(two_t[0], one_t, atol=1e-9)


def test_2op_2t_first_row_is_1t(sys):
    two_t = correlation_2op_2t(
        sys.H, sys.dm0, [0.0, 0.25], sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    one_t = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    assert _allclose(two_t[0], one_t, atol=1e-9)


def test_max_t_plus_tau_skips_entries(sys):
    tlist = [0.0, 0.1]
    taulist = np.array([0.0, 0.1])
    full = correlation_2op_2t(
        sys.H, sys.dm0, tlist, taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    masked = correlation_2op_2t(
        sys.H,
        sys.dm0,
        tlist,
        taulist,
        sys.c_ops,
        sys.a,
        sys.a.dag(),
        max_t_plus_tau=0.05,
    )
    assert masked[0, 0] == pytest.approx(full[0, 0], rel=1e-9)
    assert masked[0, 1] == 0
    assert masked[1, 0] == 0
    assert masked[1, 1] == 0


def test_max_t_plus_tau_none_equals_inf(sys):
    tlist = [0.0, 0.2]
    none = correlation_2op_2t(
        sys.H, sys.dm0, tlist, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    inf = correlation_2op_2t(
        sys.H,
        sys.dm0,
        tlist,
        sys.taulist,
        sys.c_ops,
        sys.a,
        sys.a.dag(),
        max_t_plus_tau=np.inf,
    )
    assert _allclose(none, inf, atol=1e-9)


def test_max_t_plus_tau_negative_all_zero(sys):
    out = correlation_2op_2t(
        sys.H,
        sys.dm0,
        [0.0, 0.1],
        sys.taulist,
        sys.c_ops,
        sys.a,
        sys.a.dag(),
        max_t_plus_tau=-1.0,
    )
    assert _allclose(out, 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# map / map_kw plumbing
# ---------------------------------------------------------------------------


def test_maps_registry_has_serial():
    assert "serial" in _maps
    assert _maps["serial"] is serial_map


def test_map_serial_matches_default(sys):
    default = correlation_2op_2t(
        sys.H, sys.dm0, [0.0, 0.2], sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    serial = correlation_2op_2t(
        sys.H,
        sys.dm0,
        [0.0, 0.2],
        sys.taulist,
        sys.c_ops,
        sys.a,
        sys.a.dag(),
        map="serial",
    )
    assert _allclose(default, serial, atol=1e-12)


def test_map_kw_is_forwarded(sys):
    out = correlation_2op_2t(
        sys.H,
        sys.dm0,
        [0.0, 0.2],
        sys.taulist,
        sys.c_ops,
        sys.a,
        sys.a.dag(),
        map="serial",
        map_kw={"num_cpus": 1},
    )
    assert out.shape == (2, sys.taulist.size)


def test_invalid_map_raises_keyerror(sys):
    with pytest.raises(KeyError):
        correlation_2op_2t(
            sys.H,
            sys.dm0,
            [0.0],
            sys.taulist,
            sys.c_ops,
            sys.a,
            sys.a.dag(),
            map="not-a-map",
        )


# ---------------------------------------------------------------------------
# correlation_3op dispatch
# ---------------------------------------------------------------------------


def test_correlation_3op_shape(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, "me")
    out = correlation_3op(
        solver, sys.dm0, [0.0, 0.2], sys.taulist, None, sys.a, sys.a.dag()
    )
    assert out.shape == (2, sys.taulist.size)
    assert np.iscomplexobj(out)


def test_correlation_3op_only_a_gives_expectation(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, "me")
    tlist = [0.0, 0.3]
    out = correlation_3op(
        solver, sys.dm0, tlist, sys.taulist, sys.a.dag() * sys.a, None, None
    )
    expected = solver.run(
        sys.dm0, tlist, e_ops=[sys.a.dag() * sys.a]
    ).expect[0]
    assert _allclose(out[:, 0], expected, atol=1e-9)
    assert out[0, 0] == pytest.approx(
        expect(sys.a.dag() * sys.a, sys.dm0), rel=1e-9
    )


def test_correlation_3op_accepts_qobjevo_operators(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, "me")
    out = correlation_3op(
        solver,
        sys.dm0,
        [0.0],
        sys.taulist,
        QobjEvo(qeye(sys.n)),
        QobjEvo(sys.a),
        QobjEvo(sys.a.dag()),
    )
    ref = correlation_3op(
        solver, sys.dm0, [0.0], sys.taulist, None, sys.a, sys.a.dag()
    )
    assert _allclose(out, ref, atol=1e-9)


def test_correlation_3op_accepts_scalar_one(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, "me")
    out = correlation_3op(
        solver, sys.dm0, [0.0], sys.taulist, 1, sys.a, 1
    )
    ref = correlation_3op(
        solver, sys.dm0, [0.0], sys.taulist, None, sys.a, None
    )
    assert _allclose(out, ref, atol=1e-9)


def test_correlation_3op_monte_carlo_raises(sys):
    uninitialized = MCSolver.__new__(MCSolver)
    assert isinstance(uninitialized, MCSolver)
    with pytest.raises(TypeError, match="Monte Carlo"):
        correlation_3op(
            uninitialized, sys.dm0, [0.0], sys.taulist, None, sys.a, sys.a.dag()
        )


def test_correlation_3op_heom_raises(sys):
    uninitialized = HEOMSolver.__new__(HEOMSolver)
    assert isinstance(uninitialized, HEOMSolver)
    with pytest.raises(TypeError, match="HEOM"):
        correlation_3op(
            uninitialized, sys.dm0, [0.0], sys.taulist, None, sys.a, sys.a.dag()
        )


def test_correlation_3op_unsupported_solver_raises(sys):
    with pytest.raises(TypeError, match="Only solvers"):
        correlation_3op(
            object(), sys.dm0, [0.0], sys.taulist, None, sys.a, sys.a.dag()
        )


def test_correlation_3op_brmesolver(sys):
    br = BRSolver(0 * sys.a.dag() * sys.a, [], [])
    out = correlation_3op(
        br,
        sys.dm0,
        [0.0],
        sys.taulist,
        qeye(sys.n),
        qeye(sys.n),
        qeye(sys.n),
    )
    assert _allclose(out, np.ones_like(out), atol=1e-8)


def test_correlation_3op_tlist_none_fails(sys):
    # correlation_3op itself does not special-case ``tlist=None``.
    solver = _make_solver(sys.H, sys.c_ops, None, None, "me")
    with pytest.raises(TypeError):
        correlation_3op(
            solver, sys.dm0, None, sys.taulist, None, sys.a, sys.a.dag()
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def test_correlation_3op_dm_direct(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, "me")
    out = _correlation_3op_dm(
        solver,
        sys.dm0,
        [0.0, 0.2],
        sys.taulist,
        QobjEvo(qeye(sys.n)),
        QobjEvo(sys.a),
        QobjEvo(sys.a.dag()),
        map_func=serial_map,
    )
    assert out.shape == (2, sys.taulist.size)
    ref = correlation_3op(
        solver, sys.dm0, [0.0, 0.2], sys.taulist, None, sys.a, sys.a.dag()
    )
    assert _allclose(out, ref, atol=1e-9)


def test_solver_options_are_restored(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, "me")
    snapshot = dict(solver.options)
    correlation_3op(
        solver, sys.dm0, [0.0, 0.1], sys.taulist, None, sys.a, sys.a.dag()
    )
    assert dict(solver.options) == snapshot
    assert solver.options["normalize_output"] == snapshot.get(
        "normalize_output", True
    )
    assert solver.options["progress_bar"] == snapshot.get("progress_bar", "")


def test_corr_3op_1row_zero_padding(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, "me")
    solver.options["normalize_output"] = False
    B = QobjEvo(sys.a.dag() * sys.a)

    row_empty = _corr_3op_1row((sys.dm0, np.array([]), 0), solver, B, 3)
    assert row_empty.shape == (3,)
    assert np.iscomplexobj(row_empty)
    assert _allclose(row_empty, 0.0, atol=1e-12)

    shifted = np.array([0.0, 0.1])
    row = _corr_3op_1row((sys.dm0, shifted, 2), solver, B, 3)
    assert row[2] == 0
    direct = solver.run(sys.dm0, shifted, e_ops=B).expect[0]
    assert _allclose(row[:2], direct, atol=1e-9)


# ---------------------------------------------------------------------------
# coherence functions
# ---------------------------------------------------------------------------


def test_g1_returns_tuple_and_matches_correlation(sys):
    g1, G1 = coherence_function_g1(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a
    )
    ref = correlation_3op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, None, sys.a.dag(), sys.a
    )
    assert g1.shape == G1.shape == sys.taulist.shape
    assert _allclose(G1, ref, atol=1e-9)


def test_g1_tau_zero_is_one(sys):
    g1, _ = coherence_function_g1(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a
    )
    assert g1[0] == pytest.approx(1.0, rel=1e-8, abs=1e-10)


def test_g1_free_coherent_stays_one():
    n = 4
    a = destroy(n)
    psi0 = coherent(n, 0.7)
    tau = np.linspace(0.0, 0.5, 4)
    g1, _ = coherence_function_g1(0 * a.dag() * a, psi0, tau, [], a)
    assert _allclose(g1, np.ones_like(g1), atol=1e-8)


def test_g1_normalization_is_g1_over_n0():
    # The implementation divides by ``n[0]`` (not by ``sqrt(n0 n(tau))``);
    # pin down this behaviour for a non-stationary photon number.
    n = 4
    a = destroy(n)
    H = 0.5 * (a + a.dag())
    psi0 = coherent(n, 0.6)
    tau = np.linspace(0.0, 0.5, 4)

    g1, G1 = coherence_function_g1(H, psi0, tau, [], a)
    n_t = _make_solver(H, [], None, None, "me").run(
        psi0, tau, e_ops=[a.dag() * a]
    ).expect[0]
    assert not _allclose(n_t, n_t[0] * np.ones_like(n_t))
    assert _allclose(g1, G1 / n_t[0], atol=1e-9)


def test_g1_state0_none(thermal_sys):
    g1, G1 = coherence_function_g1(
        thermal_sys.H, None, thermal_sys.taulist, thermal_sys.c_ops,
        thermal_sys.a,
    )
    assert g1.shape == thermal_sys.taulist.shape
    assert np.all(np.isfinite(g1))
    assert g1[0] == pytest.approx(1.0, rel=1e-7)


def test_g1_vacuum_steady_state_is_nan(sys):
    # The steady state of the damped cavity is the vacuum, n = 0, so the
    # normalization in ``coherence_function_g1`` divides by zero.
    with pytest.warns(RuntimeWarning):
        g1, _ = coherence_function_g1(
            sys.H, None, sys.taulist, sys.c_ops, sys.a
        )
    assert np.all(np.isnan(g1))


def test_g2_returns_tuple_and_matches_correlation(sys):
    g2, G2 = coherence_function_g2(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a
    )
    ref = correlation_3op_1t(
        sys.H,
        sys.dm0,
        sys.taulist,
        sys.c_ops,
        sys.a.dag(),
        sys.a.dag() * sys.a,
        sys.a,
    )
    assert g2.shape == G2.shape == sys.taulist.shape
    assert _allclose(G2, ref, atol=1e-9)


def test_g2_fock_states():
    n = 4
    a = destroy(n)
    H = 0 * a.dag() * a
    tau = np.linspace(0.0, 0.5, 3)

    g2_one, _ = coherence_function_g2(H, fock(n, 1), tau, [], a)
    assert _allclose(g2_one, 0.0, atol=1e-9)

    g2_two, _ = coherence_function_g2(H, fock(n, 2), tau, [], a)
    assert _allclose(g2_two, 0.5, atol=1e-9)


def test_g2_thermal_state_approaches_two():
    n = 8
    a = destroy(n)
    H = 0 * a.dag() * a
    tau = np.array([0.0, 0.3])
    g2, _ = coherence_function_g2(H, thermal_dm(n, 0.5), tau, [], a)
    assert _allclose(g2, 2.0, atol=0.1)


def test_g2_state0_none(thermal_sys):
    g2, G2 = coherence_function_g2(
        thermal_sys.H, None, thermal_sys.taulist, thermal_sys.c_ops,
        thermal_sys.a,
    )
    assert g2.shape == thermal_sys.taulist.shape
    assert np.all(np.isfinite(g2))
    assert np.all(g2 > 0)


def test_g2_vacuum_steady_state_is_nan(sys):
    with pytest.warns(RuntimeWarning):
        g2, _ = coherence_function_g2(
            sys.H, None, sys.taulist, sys.c_ops, sys.a
        )
    assert np.all(np.isnan(g2))


def test_coherence_functions_accept_es_solver(sys):
    g1_me, G1_me = coherence_function_g1(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, solver="me"
    )
    g1_es, G1_es = coherence_function_g1(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, solver="es"
    )
    assert _allclose(G1_me, G1_es, atol=1e-5)
    assert _allclose(g1_me, g1_es, atol=1e-5)


def test_g2_es_solver_matches_me(sys):
    g2_me, G2_me = coherence_function_g2(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, solver="me"
    )
    g2_es, G2_es = coherence_function_g2(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, solver="es"
    )
    assert _allclose(G2_me, G2_es, atol=1e-5)
    assert _allclose(g2_me, g2_es, atol=1e-5)


# ---------------------------------------------------------------------------
# Additional refinements: operator ordering, options, boundaries, plumbing
# ---------------------------------------------------------------------------


def test_make_solver_accepts_qobjevo_c_ops(sys):
    c_ops_evo = [QobjEvo(c_op) for c_op in sys.c_ops]
    plain = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    wrapped = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, c_ops_evo, sys.a, sys.a.dag()
    )
    assert _allclose(plain, wrapped, atol=1e-9)


def test_operator_order_matters(sys):
    a_first = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    a_dag_first = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a.dag(), sys.a
    )
    assert not _allclose(a_first, a_dag_first)
    assert a_first[0] == pytest.approx(
        expect(sys.a * sys.a.dag(), sys.dm0), rel=1e-9
    )
    assert a_dag_first[0] == pytest.approx(
        expect(sys.a.dag() * sys.a, sys.dm0), rel=1e-9
    )


def test_reverse_conjugates_off_diagonal_part(sys):
    fwd = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    rev = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag(),
        reverse=True,
    )
    # Same at tau = 0, conjugate-related for tau > 0 in this system.
    assert fwd[0] == pytest.approx(rev[0], rel=1e-9)
    assert not _allclose(fwd, rev)
    assert _allclose(fwd[1:], np.conj(rev[1:]), atol=1e-8)


def test_options_diag_matches_es_solver(sys):
    by_option = correlation_2op_1t(
        sys.H,
        sys.dm0,
        sys.taulist,
        sys.c_ops,
        sys.a,
        sys.a.dag(),
        options={"method": "diag"},
    )
    by_name = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag(),
        solver="es",
    )
    assert _allclose(by_option, by_name, atol=1e-9)


def test_max_t_plus_tau_boundary_is_inclusive(sys):
    tlist = [0.0]
    taulist = np.array([0.0, 0.1])
    full = correlation_2op_2t(
        sys.H, sys.dm0, tlist, taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    masked = correlation_2op_2t(
        sys.H,
        sys.dm0,
        tlist,
        taulist,
        sys.c_ops,
        sys.a,
        sys.a.dag(),
        max_t_plus_tau=0.1,
    )
    # t + tau == max_t_plus_tau is kept (searchsorted side="right").
    assert _allclose(masked, full, atol=1e-9)


def test_correlation_3op_2t_max_t_plus_tau(sys):
    tlist = [0.0, 0.1]
    taulist = np.array([0.0, 0.1])
    full = correlation_3op_2t(
        sys.H, sys.dm0, tlist, taulist, sys.c_ops, None, sys.a, sys.a.dag()
    )
    masked = correlation_3op_2t(
        sys.H,
        sys.dm0,
        tlist,
        taulist,
        sys.c_ops,
        None,
        sys.a,
        sys.a.dag(),
        max_t_plus_tau=0.05,
    )
    assert masked[0, 0] == pytest.approx(full[0, 0], rel=1e-9)
    assert _allclose(masked[0, 1:], 0.0, atol=1e-12)
    assert _allclose(masked[1, :], 0.0, atol=1e-12)


def test_correlation_2op_2t_state0_none_uses_steady_state(sys):
    ss = steadystate(sys.H, sys.c_ops)
    auto = correlation_2op_2t(
        sys.H, None, [0.0, 0.2], sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    explicit = correlation_2op_2t(
        sys.H, ss, [0.0, 0.2], sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    assert _allclose(auto, explicit, atol=1e-8)


def test_correlation_3op_2t_state0_none_uses_steady_state(sys):
    ss = steadystate(sys.H, sys.c_ops)
    auto = correlation_3op_2t(
        sys.H, None, [0.0], sys.taulist, sys.c_ops, None, sys.a, sys.a.dag()
    )
    explicit = correlation_3op_2t(
        sys.H, ss, [0.0], sys.taulist, sys.c_ops, None, sys.a, sys.a.dag()
    )
    assert _allclose(auto, explicit, atol=1e-8)


def test_correlation_3op_all_identity(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, "me")
    out = correlation_3op(
        solver, sys.dm0, [0.0, 0.2], sys.taulist, 1, 1, 1
    )
    assert _allclose(out, np.ones_like(out), atol=1e-8)


def test_correlation_3op_map_serial(sys):
    solver = _make_solver(sys.H, sys.c_ops, None, None, "me")
    via_map = correlation_3op(
        solver,
        sys.dm0,
        [0.0, 0.2],
        sys.taulist,
        None,
        sys.a,
        sys.a.dag(),
        map="serial",
    )
    default = correlation_3op(
        solver, sys.dm0, [0.0, 0.2], sys.taulist, None, sys.a, sys.a.dag()
    )
    assert _allclose(via_map, default, atol=1e-12)


def test_correlation_3op_2t_map_kw(sys):
    out = correlation_3op_2t(
        sys.H,
        sys.dm0,
        [0.0],
        sys.taulist,
        sys.c_ops,
        None,
        sys.a,
        sys.a.dag(),
        map="serial",
        map_kw={"num_cpus": 1},
    )
    assert out.shape == (1, sys.taulist.size)


def test_maps_registry_keys():
    for key in ("serial", "serial_map", "parallel", "parallel_map"):
        assert key in _maps
        assert callable(_maps[key])


def test_2op_1t_b_identity_gives_single_operator_expectation(sys):
    # <A(tau) B(0)> with B = identity reduces to <A(tau)>.
    got = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, None
    )
    solver = _make_solver(sys.H, sys.c_ops, None, None, "me")
    direct = solver.run(sys.dm0, sys.taulist, e_ops=[sys.a]).expect[0]
    assert _allclose(got, direct, atol=1e-9)


def test_2op_2t_reverse_matches_3op_2t(sys):
    rev = correlation_2op_2t(
        sys.H,
        sys.dm0,
        [0.0],
        sys.taulist,
        sys.c_ops,
        sys.a,
        sys.a.dag(),
        reverse=True,
    )
    ref = correlation_3op_2t(
        sys.H, sys.dm0, [0.0], sys.taulist, sys.c_ops, sys.a, sys.a.dag(), None
    )
    assert _allclose(rev, ref, atol=1e-9)


def test_3op_1t_state0_none_uses_steady_state(sys):
    ss = steadystate(sys.H, sys.c_ops)
    auto = correlation_3op_1t(
        sys.H, None, sys.taulist, sys.c_ops, None, sys.a, sys.a.dag()
    )
    explicit = correlation_3op_1t(
        sys.H, ss, sys.taulist, sys.c_ops, None, sys.a, sys.a.dag()
    )
    assert _allclose(auto, explicit, atol=1e-8)


def test_correlation_values_are_finite(sys):
    corr = correlation_2op_1t(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a, sys.a.dag()
    )
    assert np.all(np.isfinite(corr))
    g1, G1 = coherence_function_g1(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a
    )
    g2, G2 = coherence_function_g2(
        sys.H, sys.dm0, sys.taulist, sys.c_ops, sys.a
    )
    assert np.all(np.isfinite(g1)) and np.all(np.isfinite(G1))
    assert np.all(np.isfinite(g2)) and np.all(np.isfinite(G2))
    assert np.iscomplexobj(g1) and np.iscomplexobj(g2)


def test_single_element_taulist(sys):
    corr = correlation_2op_1t(
        sys.H, sys.dm0, [0.0], sys.c_ops, sys.a, sys.a.dag()
    )
    assert corr.shape == (1,)
    assert corr[0] == pytest.approx(
        expect(sys.a * sys.a.dag(), sys.dm0), rel=1e-9
    )
