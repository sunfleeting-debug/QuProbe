"""Deterministic, self-contained pytest suite for :mod:`qutip.solver.correlation`.

All symbols under test are imported from the *installed* package
``qutip.solver.correlation`` (never from ``target_source_readonly``).
"""

import numpy as np
import pytest

import qutip
from qutip import (
    Qobj,
    QobjEvo,
    basis,
    expect,
    mesolve,
    qeye,
    sigmam,
    sigmap,
    sigmaz,
    steadystate,
)
from qutip.solver import correlation as corr
from qutip.solver.brmesolve import BRSolver
from qutip.solver.heom import DrudeLorentzBath, HEOMSolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.mesolve import MESolver
from qutip.solver.parallel import serial_map

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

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
    return {
        "H": H,
        "psi0": psi0,
        "rho0": rho0,
        "c_ops": c_ops,
        "taulist": taulist,
    }


@pytest.fixture
def thermal_tls():
    """Two-level system coupled to a thermal bath (nonzero steady-state n)."""
    H = 0.5 * W0 * sigmaz()
    c_ops = [np.sqrt(0.3) * sigmam(), np.sqrt(0.12) * sigmap()]
    taulist = np.linspace(0.0, 5.0, 16)
    return {
        "H": H,
        "c_ops": c_ops,
        "taulist": taulist,
        "ss": steadystate(H, c_ops),
    }


def qrm_1t(H, rho0, taulist, c_ops, a_op, b_op):
    """Reference ``<A(t+tau) B(t)>`` via the quantum regression theorem."""
    rho_mod = b_op @ rho0
    res = mesolve(
        H, rho_mod, taulist, c_ops, e_ops=[a_op],
        options={"normalize_output": False},
    )
    return np.asarray(res.expect[0])


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------

def test_all_exports_are_present_and_callable():
    expected = {
        "correlation_3op",
        "correlation_2op_1t",
        "correlation_2op_2t",
        "correlation_3op_1t",
        "correlation_3op_2t",
        "coherence_function_g1",
        "coherence_function_g2",
    }
    assert expected.issubset(set(corr.__all__))
    for name in expected:
        assert callable(getattr(corr, name))


def test_reexported_dependencies():
    # The module imports these names into its namespace; they should be usable.
    assert corr.expect is expect
    assert corr.Qobj is Qobj
    assert corr.isket is not None
    assert corr.serial_map is serial_map


# ---------------------------------------------------------------------------
# _make_solver
# ---------------------------------------------------------------------------

def test_make_solver_me_returns_mesolver(tls):
    solver = corr._make_solver(tls["H"], tls["c_ops"], None, None, "me")
    assert isinstance(solver, MESolver)


def test_make_solver_es_forces_diag_method(tls):
    solver = corr._make_solver(tls["H"], tls["c_ops"], None, None, "es")
    assert isinstance(solver, MESolver)
    assert solver.options["method"] == "diag"


def test_make_solver_mc_raises_value_error(tls):
    with pytest.raises(ValueError, match="MC solver for correlation"):
        corr._make_solver(tls["H"], tls["c_ops"], None, None, "mc")


def test_make_solver_unknown_name_raises(tls):
    # Unknown solver names never bind a solver instance -> UnboundLocalError.
    with pytest.raises(UnboundLocalError):
        corr._make_solver(tls["H"], tls["c_ops"], None, None, "not-a-solver")


def test_make_solver_accepts_pythonic_args_callable():
    def Hf(t, w):
        return 0.5 * w * sigmaz()

    solver = corr._make_solver(Hf, [sigmam()], {"w": 2.0}, None, "me")
    assert isinstance(solver, MESolver)


# ---------------------------------------------------------------------------
# correlation_2op_1t
# ---------------------------------------------------------------------------

def test_2op_1t_shape_and_dtype(tls):
    g = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    assert isinstance(g, np.ndarray)
    assert g.shape == tls["taulist"].shape
    assert np.iscomplexobj(g)


def test_2op_1t_zero_tau_value(tls):
    g = corr.correlation_2op_1t(
        tls["H"], tls["rho0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    # At tau=0 the two-operator correlation is Tr(A B rho0).
    assert g[0] == pytest.approx(expect(sigmap() * sigmam(), tls["rho0"]))


def test_2op_1t_matches_quantum_regression(tls):
    g = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    ref = qrm_1t(tls["H"], tls["rho0"], tls["taulist"],
                 tls["c_ops"], sigmap(), sigmam())
    assert np.allclose(g, ref, atol=1e-6)


def test_2op_1t_reverse_matches_quantum_regression(tls):
    g = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), reverse=True,
    )
    # reverse -> <A(t) B(t+tau)>: rho_mod = rho0 @ A, e_op = B.
    rho_mod = tls["rho0"] @ sigmap()
    ref = np.asarray(mesolve(
        tls["H"], rho_mod, tls["taulist"], tls["c_ops"], e_ops=[sigmam()],
        options={"normalize_output": False},
    ).expect[0])
    assert np.allclose(g, ref, atol=1e-6)


def test_2op_1t_reverse_differs_from_forward(tls):
    fwd = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    rev = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), reverse=True,
    )
    assert not np.allclose(fwd, rev)


def test_2op_1t_identity_operators(tls):
    g = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        qeye(2), qeye(2),
    )
    # <1(tau) 1(0)> == trace(rho) == 1.
    assert np.allclose(g, 1.0, atol=1e-6)


def test_2op_1t_state0_none_uses_steady_state(tls):
    got = corr.correlation_2op_1t(
        tls["H"], None, tls["taulist"], tls["c_ops"], sigmap(), sigmam(),
    )
    ss = steadystate(tls["H"], tls["c_ops"])
    ref = corr.correlation_2op_1t(
        tls["H"], ss, tls["taulist"], tls["c_ops"], sigmap(), sigmam(),
    )
    assert np.allclose(got, ref, atol=1e-6)


def test_2op_1t_es_agrees_with_me(tls):
    me = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), solver="me",
    )
    es = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), solver="es",
    )
    assert np.allclose(me, es, atol=1e-4)


def test_2op_1t_accepts_list_taulist(tls):
    tlist = list(tls["taulist"])
    g = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tlist, tls["c_ops"], sigmap(), sigmam(),
    )
    assert g.shape == (len(tlist),)


def test_2op_1t_with_args_time_dependent(tls):
    def Hf(t, w):
        return 0.5 * w * sigmaz()

    g = corr.correlation_2op_1t(
        Hf, tls["psi0"], tls["taulist"], tls["c_ops"], sigmap(), sigmam(),
        args={"w": W0},
    )
    ref = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    assert np.allclose(g, ref, atol=1e-6)


def test_2op_1t_mc_solver_raises(tls):
    with pytest.raises(ValueError, match="MC solver for correlation"):
        corr.correlation_2op_1t(
            tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
            sigmap(), sigmam(), solver="mc",
        )


# ---------------------------------------------------------------------------
# correlation_2op_2t
# ---------------------------------------------------------------------------

def test_2op_2t_shape(tls):
    tlist = [0.0, 1.0, 2.0]
    m = corr.correlation_2op_2t(
        tls["H"], tls["psi0"], tlist, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    assert m.shape == (len(tlist), tls["taulist"].size)


def test_2op_2t_tlist_none_defaults_to_single_row(tls):
    m = corr.correlation_2op_2t(
        tls["H"], tls["psi0"], None, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    assert m.shape == (1, tls["taulist"].size)


def test_2op_2t_single_tlist_row_equals_2op_1t(tls):
    g = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    m = corr.correlation_2op_2t(
        tls["H"], tls["psi0"], [0.0], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    assert np.allclose(m[0], g, atol=1e-7)


def test_2op_2t_steady_state_rows_are_equal(tls):
    ss = steadystate(tls["H"], tls["c_ops"])
    tlist = [0.0, 0.5, 1.5, 3.0]
    m = corr.correlation_2op_2t(
        tls["H"], ss, tlist, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    for row in m[1:]:
        assert np.allclose(row, m[0], atol=1e-5)


def test_2op_2t_state0_none(tls):
    got = corr.correlation_2op_2t(
        tls["H"], None, [0.0, 1.0], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    ss = steadystate(tls["H"], tls["c_ops"])
    ref = corr.correlation_2op_2t(
        tls["H"], ss, [0.0, 1.0], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    assert np.allclose(got, ref, atol=1e-6)


def test_2op_2t_max_t_plus_tau_zero_pads(tls):
    tlist = [0.0, 1.0, 2.0]
    max_t = 3.0
    full = corr.correlation_2op_2t(
        tls["H"], tls["psi0"], tlist, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    limited = corr.correlation_2op_2t(
        tls["H"], tls["psi0"], tlist, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), max_t_plus_tau=max_t,
    )
    for i, t in enumerate(tlist):
        n = int(np.searchsorted(tls["taulist"], max_t - t, side="right"))
        assert np.allclose(limited[i, :n], full[i, :n], atol=1e-7)
        assert np.all(limited[i, n:] == 0)


# ---------------------------------------------------------------------------
# correlation_3op_1t / correlation_3op_2t
# ---------------------------------------------------------------------------

def test_3op_1t_shape_and_zero_tau(tls):
    g = corr.correlation_3op_1t(
        tls["H"], tls["rho0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), sigmap(),
    )
    assert g.shape == tls["taulist"].shape
    # At tau=0: <A B C rho>.
    assert g[0] == pytest.approx(
        expect(sigmap() * sigmam() * sigmap(), tls["rho0"])
    )


def test_3op_1t_state0_none(tls):
    got = corr.correlation_3op_1t(
        tls["H"], None, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), sigmap(),
    )
    ss = steadystate(tls["H"], tls["c_ops"])
    ref = corr.correlation_3op_1t(
        tls["H"], ss, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), sigmap(),
    )
    assert np.allclose(got, ref, atol=1e-6)


def test_3op_2t_shape_and_tlist_none(tls):
    tlist = [0.0, 1.0]
    m = corr.correlation_3op_2t(
        tls["H"], tls["psi0"], tlist, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), sigmap(),
    )
    assert m.shape == (len(tlist), tls["taulist"].size)

    m0 = corr.correlation_3op_2t(
        tls["H"], tls["psi0"], None, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), sigmap(),
    )
    assert m0.shape == (1, tls["taulist"].size)


def test_3op_2t_single_tlist_row_equals_3op_1t(tls):
    g = corr.correlation_3op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), sigmap(),
    )
    m = corr.correlation_3op_2t(
        tls["H"], tls["psi0"], [0.0], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), sigmap(),
    )
    assert np.allclose(m[0], g, atol=1e-7)


# ---------------------------------------------------------------------------
# coherence_function_g1 / g2
# ---------------------------------------------------------------------------

def test_g1_returns_tuple_and_normalization(thermal_tls):
    H, c_ops, tau, ss = (
        thermal_tls["H"], thermal_tls["c_ops"],
        thermal_tls["taulist"], thermal_tls["ss"],
    )
    g1, G1 = corr.coherence_function_g1(H, ss, tau, c_ops, sigmam())
    assert g1.shape == tau.shape
    assert G1.shape == tau.shape
    # normalized function equals one at zero delay.
    assert g1[0] == pytest.approx(1.0)
    n0 = expect(sigmam().dag() * sigmam(), ss)
    assert np.allclose(g1, G1 / n0, atol=1e-6)


def test_g1_state0_none_matches_explicit_steady_state(thermal_tls):
    H, c_ops, tau, ss = (
        thermal_tls["H"], thermal_tls["c_ops"],
        thermal_tls["taulist"], thermal_tls["ss"],
    )
    got = corr.coherence_function_g1(H, None, tau, c_ops, sigmam())
    ref = corr.coherence_function_g1(H, ss, tau, c_ops, sigmam())
    assert np.allclose(got[0], ref[0], atol=1e-6)
    assert np.allclose(got[1], ref[1], atol=1e-6)


def test_g2_returns_tuple_and_normalization(thermal_tls):
    H, c_ops, tau, ss = (
        thermal_tls["H"], thermal_tls["c_ops"],
        thermal_tls["taulist"], thermal_tls["ss"],
    )
    g2, G2 = corr.coherence_function_g2(H, ss, tau, c_ops, sigmam())
    assert g2.shape == tau.shape
    assert G2.shape == tau.shape
    n0 = expect(sigmam().dag() * sigmam(), ss)
    n = np.asarray(mesolve(H, ss, tau, c_ops).states)
    n_t = np.array([expect(state, sigmam().dag() * sigmam()) for state in n])
    assert np.allclose(g2, G2 / (n0 * n_t), atol=1e-6)
    # For a two-level system A^2 = 0, so G2(0) == 0.
    assert G2[0] == pytest.approx(0.0, abs=1e-8)
    assert g2[0] == pytest.approx(0.0, abs=1e-8)


def test_g2_state0_none_matches_explicit_steady_state(thermal_tls):
    H, c_ops, tau, ss = (
        thermal_tls["H"], thermal_tls["c_ops"],
        thermal_tls["taulist"], thermal_tls["ss"],
    )
    got = corr.coherence_function_g2(H, None, tau, c_ops, sigmam())
    ref = corr.coherence_function_g2(H, ss, tau, c_ops, sigmam())
    assert np.allclose(got[0], ref[0], atol=1e-6)
    assert np.allclose(got[1], ref[1], atol=1e-6)


# ---------------------------------------------------------------------------
# correlation_3op (low level, solver-based)
# ---------------------------------------------------------------------------

def test_3op_with_mesolver_shape_and_ket_input(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    tlist = [0.0, 1.0, 2.0]
    out = corr.correlation_3op(
        solver, tls["psi0"], tlist, tls["taulist"], sigmap(), sigmam(),
    )
    assert out.shape == (len(tlist), tls["taulist"].size)
    assert np.iscomplexobj(out)


def test_3op_ket_and_dm_inputs_agree(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    tlist = [0.0, 1.0]
    from_ket = corr.correlation_3op(
        solver, tls["psi0"], tlist, tls["taulist"], sigmap(), sigmam(),
    )
    from_dm = corr.correlation_3op(
        solver, tls["rho0"], tlist, tls["taulist"], sigmap(), sigmam(),
    )
    assert np.allclose(from_ket, from_dm, atol=1e-7)


def test_3op_default_identity_operators_give_trace(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    out = corr.correlation_3op(solver, tls["rho0"], [0.0], tls["taulist"])
    # <1(t) 1(t+tau) 1(t)> == 1.
    assert np.allclose(out[0], 1.0, atol=1e-6)


def test_3op_integer_identity_operators(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    out = corr.correlation_3op(
        solver, tls["rho0"], [0.0], tls["taulist"], 1, 1, 1,
    )
    assert np.allclose(out[0], 1.0, atol=1e-6)


def test_3op_preserves_solver_options(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    before = dict(solver.options)
    corr.correlation_3op(
        solver, tls["rho0"], [0.0], tls["taulist"], sigmap(), sigmam(),
    )
    after = dict(solver.options)
    assert after == before


def test_3op_restores_options_on_exception(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    before = dict(solver.options)

    def boom_map(func, tasks, task_args=None, progress_bar=None,
                 progress_bar_kwargs=None, map_kw=None):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        corr._correlation_3op_dm(
            solver, tls["rho0"], [0.0], tls["taulist"],
            QobjEvo(qeye(2)), QobjEvo(sigmap()), QobjEvo(qeye(2)),
            map_func=boom_map,
        )
    assert dict(solver.options) == before


def test_3op_map_serial_explicit(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    out = corr.correlation_3op(
        solver, tls["rho0"], [0.0, 1.0], tls["taulist"],
        sigmap(), sigmam(), map="serial",
    )
    assert out.shape == (2, tls["taulist"].size)


def test_3op_unknown_map_raises_keyerror(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    with pytest.raises(KeyError):
        corr.correlation_3op(
            solver, tls["rho0"], [0.0], tls["taulist"],
            sigmap(), sigmam(), map="definitely_not_a_map",
        )


def test_3op_mc_solver_typeerror(tls):
    solver = MCSolver(tls["H"], tls["c_ops"])
    with pytest.raises(TypeError, match="Monte Carlo support for correlation"):
        corr.correlation_3op(
            solver, tls["rho0"], [0.0], tls["taulist"], sigmap(), sigmam(),
        )


def test_3op_heom_solver_typeerror(tls):
    bath = DrudeLorentzBath(sigmam(), lam=0.1, gamma=1.0, T=1.0, Nk=2)
    solver = HEOMSolver(tls["H"], bath, max_depth=2)
    with pytest.raises(TypeError, match="HEOM is not supported"):
        corr.correlation_3op(
            solver, tls["rho0"], [0.0], tls["taulist"], sigmap(), sigmam(),
        )


def test_3op_unsupported_solver_typeerror(tls):
    class NotASolver:
        pass

    with pytest.raises(TypeError, match="Only solvers able to evolve"):
        corr.correlation_3op(
            NotASolver(), tls["rho0"], [0.0], tls["taulist"],
            sigmap(), sigmam(),
        )


def test_3op_brsolver_branch(tls):
    def spectrum(w):
        return 0.1 * w * np.exp(-abs(w))

    solver = BRSolver(
        tls["H"], [(sigmam(), qutip.coefficient(spectrum))]
    )
    out = corr.correlation_3op(
        solver, tls["rho0"], [0.0, 1.0], tls["taulist"], sigmap(), sigmam(),
    )
    assert out.shape == (2, tls["taulist"].size)
    assert np.iscomplexobj(out)


def test_3op_matches_2op_1t(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    ref = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    out = corr.correlation_3op(
        solver, tls["psi0"], [0.0], tls["taulist"],
        1, sigmap(), sigmam(),
    )
    assert np.allclose(out[0], ref, atol=1e-6)


# ---------------------------------------------------------------------------
# internal helper: _corr_3op_1row
# ---------------------------------------------------------------------------

def test_corr_3op_1row_zero_compute_returns_zeros(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    solver.options["normalize_output"] = False
    row = corr._corr_3op_1row(
        (tls["rho0"], np.array([]), 0), solver, QobjEvo(sigmap()), 5,
    )
    assert row.shape == (5,)
    assert row.dtype == complex
    assert np.all(row == 0)


def test_corr_3op_1row_fills_prefix(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    solver.options["normalize_output"] = False
    n_tau = 6
    n_compute = 3
    shifted = tls["taulist"][:n_compute]
    row = corr._corr_3op_1row(
        (tls["rho0"], shifted, n_compute), solver, QobjEvo(sigmap()), n_tau,
    )
    expected = solver.run(
        tls["rho0"], shifted, e_ops=QobjEvo(sigmap())
    ).expect[0]
    assert np.allclose(row[:n_compute], expected, atol=1e-7)
    assert np.all(row[n_compute:] == 0)


# ---------------------------------------------------------------------------
# internal helper: _correlation_3op_dm
# ---------------------------------------------------------------------------

def test_correlation_3op_dm_default_map(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    out = corr._correlation_3op_dm(
        solver, tls["rho0"], [0.0, 1.0], tls["taulist"],
        QobjEvo(qeye(2)), QobjEvo(sigmap()), QobjEvo(sigmam()),
    )
    assert out.shape == (2, tls["taulist"].size)
    assert np.iscomplexobj(out)


# ---------------------------------------------------------------------------
# Additional edge cases and stronger invariants
# ---------------------------------------------------------------------------

def test_2op_1t_no_collapse_matches_qrm():
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    tau = np.linspace(0.0, 4.0, 12)
    g = corr.correlation_2op_1t(H, psi0, tau, [], sigmap(), sigmam())
    ref = qrm_1t(H, psi0.proj(), tau, [], sigmap(), sigmam())
    assert np.allclose(g, ref, atol=1e-6)
    # Unitary evolution preserves the norm -> |g| constant.
    assert np.allclose(np.abs(g), np.abs(g[0]), atol=1e-6)


def test_2op_1t_unknown_solver_raises(tls):
    with pytest.raises(UnboundLocalError):
        corr.correlation_2op_1t(
            tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
            sigmap(), sigmam(), solver="bogus",
        )


def test_2op_1t_options_method_diag(tls):
    got = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), options={"method": "diag"},
    )
    ref = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    assert np.allclose(got, ref, atol=1e-4)


def test_2op_2t_reverse_matches_direct(tls):
    ss = steadystate(tls["H"], tls["c_ops"])
    tlist = [0.0, 1.0]
    got = corr.correlation_2op_2t(
        tls["H"], ss, tlist, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), reverse=True,
    )
    # reverse -> <A(t) B(t+tau)>: rho_mod = rho0 @ A, e_op = B.
    rho_mod = ss @ sigmap()
    ref = np.array([
        mesolve(
            tls["H"], rho_mod, tls["taulist"] + t, tls["c_ops"],
            e_ops=[sigmam()], options={"normalize_output": False},
        ).expect[0]
        for t in tlist
    ])
    assert np.allclose(got, ref, atol=1e-6)


def test_3op_max_t_plus_tau_fully_skipped_row(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    out = corr.correlation_3op(
        solver, tls["rho0"], [0.0, 10.0], tls["taulist"],
        sigmap(), sigmam(), max_t_plus_tau=3.0,
    )
    # Second time is past the horizon -> entire row is zero.
    assert np.all(out[1] == 0)
    # First row still has some nonzero entries below the horizon.
    assert np.any(out[0] != 0)


def test_3op_2t_max_t_plus_tau_zero_pads(tls):
    tlist = [0.0, 1.0, 2.0]
    max_t = 3.0
    full = corr.correlation_3op_2t(
        tls["H"], tls["psi0"], tlist, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), sigmap(),
    )
    limited = corr.correlation_3op_2t(
        tls["H"], tls["psi0"], tlist, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), sigmap(), max_t_plus_tau=max_t,
    )
    for i, t in enumerate(tlist):
        n = int(np.searchsorted(tls["taulist"], max_t - t, side="right"))
        assert np.allclose(limited[i, :n], full[i, :n], atol=1e-7)
        assert np.all(limited[i, n:] == 0)


def test_3op_accepts_explicit_qobjevo_operators(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    out = corr.correlation_3op(
        solver, tls["rho0"], [0.0], tls["taulist"],
        QobjEvo(qeye(2)), QobjEvo(sigmap()), QobjEvo(sigmam()),
    )
    assert out.shape == (1, tls["taulist"].size)


def test_3op_accepts_list_taulist(tls):
    # The public entry point coerces ``taulist`` via ``np.asarray`` before it
    # reaches the internal density-matrix worker, so plain Python lists work.
    solver = MESolver(tls["H"], tls["c_ops"])
    as_list = list(tls["taulist"])
    out = corr.correlation_3op(
        solver, tls["rho0"], [0.0], as_list,
        QobjEvo(qeye(2)), QobjEvo(sigmap()), QobjEvo(sigmam()),
    )
    assert out.shape == (1, len(as_list))

    ref = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    got = corr.correlation_3op(
        solver, tls["psi0"], [0.0], as_list, 1, sigmap(), sigmam(),
    )
    assert np.allclose(got[0], ref, atol=1e-6)


def test_make_solver_returns_independent_instances(tls):
    a = corr._make_solver(tls["H"], tls["c_ops"], None, None, "me")
    b = corr._make_solver(tls["H"], tls["c_ops"], None, None, "me")
    assert a is not b


def test_g1_unnormalized_matches_2op_1t(thermal_tls):
    H, c_ops, tau, ss = (
        thermal_tls["H"], thermal_tls["c_ops"],
        thermal_tls["taulist"], thermal_tls["ss"],
    )
    _, G1 = corr.coherence_function_g1(H, ss, tau, c_ops, sigmam())
    ref = corr.correlation_2op_1t(
        H, ss, tau, c_ops, sigmam().dag(), sigmam(),
    )
    assert np.allclose(G1, ref, atol=1e-7)


def test_g1_es_agrees_with_me(thermal_tls):
    H, c_ops, tau, ss = (
        thermal_tls["H"], thermal_tls["c_ops"],
        thermal_tls["taulist"], thermal_tls["ss"],
    )
    me = corr.coherence_function_g1(H, ss, tau, c_ops, sigmam(), solver="me")
    es = corr.coherence_function_g1(H, ss, tau, c_ops, sigmam(), solver="es")
    assert np.allclose(me[0], es[0], atol=1e-4)
    assert np.allclose(me[1], es[1], atol=1e-4)


def test_2op_2t_matches_3op_wrapper(tls):
    # correlation_2op_2t is a thin wrapper over correlation_3op.
    solver = MESolver(tls["H"], tls["c_ops"])
    tlist = [0.0, 1.0]
    direct = corr.correlation_3op(
        solver, tls["psi0"], tlist, tls["taulist"], 1, sigmap(), sigmam(),
    )
    wrapped = corr.correlation_2op_2t(
        tls["H"], tls["psi0"], tlist, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    assert np.allclose(direct, wrapped, atol=1e-6)


# ---------------------------------------------------------------------------
# Refinement pass: boundary values, wrappers, and normalization invariants
# ---------------------------------------------------------------------------

def test_2op_2t_max_t_plus_tau_inf_equals_full(tls):
    # ``max_t_plus_tau=np.inf`` skips nothing -> equals the unlimited result.
    tlist = [0.0, 1.0, 2.0]
    full = corr.correlation_2op_2t(
        tls["H"], tls["psi0"], tlist, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(),
    )
    inf = corr.correlation_2op_2t(
        tls["H"], tls["psi0"], tlist, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), max_t_plus_tau=np.inf,
    )
    assert np.allclose(full, inf, atol=1e-7)


def test_3op_2t_steady_state_rows_are_equal(tls):
    ss = steadystate(tls["H"], tls["c_ops"])
    tlist = [0.0, 0.5, 1.5, 3.0]
    m = corr.correlation_3op_2t(
        tls["H"], ss, tlist, tls["taulist"], tls["c_ops"],
        1, sigmap(), 1,
    )
    for row in m[1:]:
        assert np.allclose(row, m[0], atol=1e-5)


def test_3op_1t_wrapper_matches_lowlevel(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    low = corr.correlation_3op(
        solver, tls["psi0"], [0.0], tls["taulist"],
        sigmap(), sigmam(), sigmap(),
    )[0]
    wrapped = corr.correlation_3op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), sigmap(),
    )
    assert np.allclose(low, wrapped, atol=1e-6)


def test_3op_2t_wrapper_matches_lowlevel(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    tlist = [0.0, 1.0]
    low = corr.correlation_3op(
        solver, tls["psi0"], tlist, tls["taulist"],
        sigmap(), sigmam(), sigmap(),
    )
    wrapped = corr.correlation_3op_2t(
        tls["H"], tls["psi0"], tlist, tls["taulist"], tls["c_ops"],
        sigmap(), sigmam(), sigmap(),
    )
    assert np.allclose(low, wrapped, atol=1e-6)


def test_2op_1t_reverse_state0_none_uses_steady_state(tls):
    got = corr.correlation_2op_1t(
        tls["H"], None, tls["taulist"], tls["c_ops"], sigmap(), sigmam(),
        reverse=True,
    )
    ss = steadystate(tls["H"], tls["c_ops"])
    ref = corr.correlation_2op_1t(
        tls["H"], ss, tls["taulist"], tls["c_ops"], sigmap(), sigmam(),
        reverse=True,
    )
    assert np.allclose(got, ref, atol=1e-6)


def test_g2_es_agrees_with_me(thermal_tls):
    H, c_ops, tau, ss = (
        thermal_tls["H"], thermal_tls["c_ops"],
        thermal_tls["taulist"], thermal_tls["ss"],
    )
    me = corr.coherence_function_g2(H, ss, tau, c_ops, sigmam(), solver="me")
    es = corr.coherence_function_g2(H, ss, tau, c_ops, sigmam(), solver="es")
    assert np.allclose(me[0], es[0], atol=1e-4)
    assert np.allclose(me[1], es[1], atol=1e-4)


def test_correlation_3op_taulist_as_tuple(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    out = corr.correlation_3op(
        solver, tls["rho0"], [0.0], tuple(tls["taulist"]),
        sigmap(), sigmam(),
    )
    assert out.shape == (1, tls["taulist"].size)


def test_corr_3op_1row_dtype_and_shape_full(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    solver.options["normalize_output"] = False
    n_tau = int(tls["taulist"].size)
    row = corr._corr_3op_1row(
        (tls["rho0"], tls["taulist"], n_tau),
        solver, QobjEvo(sigmap()), n_tau,
    )
    assert row.shape == (n_tau,)
    assert np.iscomplexobj(row)
    expected = solver.run(
        tls["rho0"], tls["taulist"], e_ops=QobjEvo(sigmap())
    ).expect[0]
    assert np.allclose(row, expected, atol=1e-7)


def test_make_solver_es_overrides_user_options(tls):
    # ``es`` forcibly replaces options with the diagonalization method.
    solver = corr._make_solver(
        tls["H"], tls["c_ops"], None, {"method": "dopri5"}, "es"
    )
    assert isinstance(solver, MESolver)
    assert solver.options["method"] == "diag"


def test_3op_default_identity_operators_ket_input(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    out = corr.correlation_3op(solver, tls["psi0"], [0.0], tls["taulist"])
    assert np.allclose(out[0], 1.0, atol=1e-6)


def test_2op_1t_reverse_identity_operators(tls):
    g = corr.correlation_2op_1t(
        tls["H"], tls["psi0"], tls["taulist"], tls["c_ops"],
        qeye(2), qeye(2), reverse=True,
    )
    assert np.allclose(g, 1.0, atol=1e-6)


def test_correlation_3op_dm_forwards_map_kw(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    seen = {}

    def recording_map(func, tasks, task_args=None, progress_bar=None,
                      progress_bar_kwargs=None, map_kw=None):
        seen["map_kw"] = map_kw
        return [func(task, *task_args) for task in tasks]

    out = corr._correlation_3op_dm(
        solver, tls["rho0"], [0.0], tls["taulist"],
        QobjEvo(qeye(2)), QobjEvo(sigmap()), QobjEvo(qeye(2)),
        map_func=recording_map, map_kw={"num_cpus": 2},
    )
    assert seen["map_kw"] == {"num_cpus": 2}
    assert out.shape == (1, tls["taulist"].size)


def test_correlation_3op_dm_max_t_plus_tau_slicing(tls):
    solver = MESolver(tls["H"], tls["c_ops"])
    tlist = [0.0, 1.0, 2.0]
    max_t = 3.0
    ops = (QobjEvo(qeye(2)), QobjEvo(sigmap()), QobjEvo(qeye(2)))
    full = corr._correlation_3op_dm(
        solver, tls["rho0"], tlist, tls["taulist"], *ops,
    )
    limited = corr._correlation_3op_dm(
        solver, tls["rho0"], tlist, tls["taulist"], *ops,
        max_t_plus_tau=max_t,
    )
    for i, t in enumerate(tlist):
        n = int(np.searchsorted(tls["taulist"], max_t - t, side="right"))
        assert np.allclose(limited[i, :n], full[i, :n], atol=1e-7)
        assert np.all(limited[i, n:] == 0)
