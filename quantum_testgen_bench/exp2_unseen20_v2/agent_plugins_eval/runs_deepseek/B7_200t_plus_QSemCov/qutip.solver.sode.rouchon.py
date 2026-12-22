# === Segment 0 ===
"""Tests for :mod:`qutip.solver.sode.rouchon` (Rouchon stochastic integrator)."""

import warnings

import numpy as np
import pytest
from qutip import (
    Qobj,
    QobjEvo,
    basis,
    destroy,
    qeye,
    sigmax,
    sigmay,
    sigmaz,
    spre,
    stack_columns,
    unstack_columns,
)

from qutip.core import data as _data
from qutip.solver.sode._noise import PreSetWiener, Wiener
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.stochastic import (
    StochasticSolver,
    _StochasticRHS,
    smesolve,
    ssesolve,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_rhs(
    H=None,
    sc_ops=None,
    c_ops=None,
    issuper=False,
    heterodyne=False,
):
    """Build the private stochastic RHS object consumed by RouchonSODE."""
    if H is None:
        H = 0.5 * sigmax()
    if sc_ops is None:
        sc_ops = [0.1 * sigmaz()]
    if c_ops is None:
        c_ops = []
    return _StochasticRHS(issuper, H, sc_ops, c_ops, heterodyne=heterodyne)


def make_integrator(options=None, **rhs_kwargs):
    rhs = make_rhs(**rhs_kwargs)
    return RouchonSODE(rhs, dict(options or {}))


def rho_of(state):
    """Convert stacked-columns data to a Qobj density matrix."""
    return Qobj(unstack_columns(state), dims=[[2], [2]])


# ---------------------------------------------------------------------------
# Module-level registration and metadata
# ---------------------------------------------------------------------------

class TestModule:
    def test_exported_in_dunder_all(self):
        import qutip.solver.sode.rouchon as mod

        assert mod.__all__ == ["RouchonSODE"]

    def test_registered_in_stochastic_solver(self):
        avail = StochasticSolver.avail_integrators()
        assert "rouchon" in avail
        assert avail["rouchon"] is RouchonSODE

    def test_default_integrator_options(self):
        assert RouchonSODE.integrator_options == {"dt": 0.0001, "tol": 1e-7}

    def test_default_options_are_a_copy_per_instance(self):
        rhs = make_rhs()
        i1 = RouchonSODE(rhs, {})
        i2 = RouchonSODE(rhs, {})
        assert i1.options == RouchonSODE.integrator_options
        assert i2.options == RouchonSODE.integrator_options
        assert i1.options is not RouchonSODE.integrator_options
        assert i1.options is not i2.options
        i1.options["dt"] = 123.0
        # Instances must not share mutable state.
        assert i2.options["dt"] == RouchonSODE.integrator_options["dt"]
        assert RouchonSODE.integrator_options["dt"] == 0.0001


# ---------------------------------------------------------------------------
# Construction and _make_operators
# ---------------------------------------------------------------------------

class TestMakeOperators:
    def test_basic_attributes(self):
        rhs = make_rhs()
        integ = RouchonSODE(rhs, {"dt": 1e-3})
        assert integ.rhs is rhs
        assert integ.options["dt"] == 1e-3
        assert integ.options["tol"] == 1e-7
        assert integ.num_collapses == 1
        assert len(integ.cpcds) == 1
        assert len(integ.scc) == 1
        assert len(integ.scc[0]) == 1
        assert integ._issuper is False

    def test_unknown_options_ignored_and_none_not_applied(self):
        rhs = make_rhs()
        integ = RouchonSODE(rhs, {"dt": 0.02, "tol": None, "bogus": 99})
        assert integ.options == {"dt": 0.02, "tol": 1e-7}

    def test_issuper_flag_propagated(self):
        integ = make_integrator(issuper=True, c_ops=[0.2 * sigmaz()])
        assert integ._issuper is True
        assert isinstance(integ.rhs, _StochasticRHS)

    def test_H_is_the_hamiltonian_qobjevo(self):
        H = 0.7 * sigmaz()
        integ = make_integrator(H=H)
        expected = (H * basis(2, 0)).full()
        got = Qobj(
            integ.H.matmul_data(0.0, basis(2, 0).data), dims=[[2], [1]]
        ).full()
        np.testing.assert_allclose(got, expected, atol=1e-14)

    def test_premade_liouvillian_raises_type_error(self):
        class StubRHS:
            H = QobjEvo(spre(sigmax()))
            issuper = True
            c_ops = []
            sc_ops = []

        with pytest.raises(TypeError, match="premade Liouvillian"):
            RouchonSODE(StubRHS(), {})

    def test_cpcds_are_hermitian_part(self):
        sc = 0.3 * sigmaz() + 0.2 * destroy(2)
        integ = make_integrator(sc_ops=[sc])
        got = integ.cpcds[0](0)
        assert got.isherm
        np.testing.assert_allclose(got.full(), (sc + sc.dag()).full())

    def test_M_expression(self):
        H = 0.5 * sigmax()
        sc = [0.2 * sigmaz(), 0.1 * sigmay()]
        c = [0.3 * destroy(2)]
        integ = make_integrator(H=H, sc_ops=sc, c_ops=c)
        expected = (
            -1j * H
            - 0.5 * sum(op.dag() @ op for op in c)
            - 0.5 * sum(op.dag() @ op for op in sc)
        )
        got = integ.M(0)
        np.testing.assert_allclose(got.full(), expected.full(), atol=1e-14)

    def test_scc_lower_triangular_products(self):
        sc = [0.2 * sigmaz(), 0.1 * sigmay(), 0.05 * sigmax()]
        integ = make_integrator(sc_ops=sc)
        assert integ.num_collapses == 3
        assert len(integ.scc) == 3
        for j in range(3):
            assert len(integ.scc[j]) == j + 1
            for i in range(j + 1):
                expected = (sc[i] @ sc[j]).full()
                np.testing.assert_allclose(
                    integ.scc[j][i](0).full(), expected, atol=1e-14
                )

    def test_no_collapse_operators(self):
        integ = make_integrator(sc_ops=[])
        assert integ.num_collapses == 0
        assert integ.cpcds == []
        assert integ.scc == []
        assert integ.M is not None


# ---------------------------------------------------------------------------
# set_state
# ---------------------------------------------------------------------------

class TestSetState:
    def test_sets_basic_state_fields(self):
        integ = make_integrator()
        psi0 = basis(2, 0).data
        rng = np.random.default_rng(0)
        integ.set_state(1.25, psi0, rng)
        assert integ.t == 1.25
        assert integ.state is psi0
        assert integ._is_set is True
        assert isinstance(integ.wiener, Wiener)
        assert not isinstance(integ.wiener, PreSetWiener)
        assert integ.wiener.t0 == 1.25
        assert integ.wiener.dt == integ.options["dt"]
        assert integ.wiener.shape == (1, 1)
        assert integ.wiener.generator is rng

    def test_wiener_shape_tracks_number_of_collapses(self):
        integ = make_integrator(sc_ops=[0.1 * sigmaz(), 0.1 * sigmay(), 0.1 * sigmax()])
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        assert integ.wiener.shape == (1, 3)

    def test_existing_wiener_is_reused(self):
        integ = make_integrator()
        wiener = Wiener(0.0, 1e-3, np.random.default_rng(1), (1, 1))
        integ.set_state(0.0, basis(2, 0).data, wiener)
        assert integ.wiener is wiener

    def test_preset_wiener_is_kept(self):
        integ = make_integrator()
        noise = np.array([[0.01, -0.02, 0.03]])
        wiener = PreSetWiener(
            noise, np.arange(4) * 1e-3, 1, heterodyne=False, is_measurement=False
        )
        integ.set_state(0.0, basis(2, 0).data, wiener)
        assert integ.wiener is wiener

    def test_registers_feedback_and_rebuilds_operators(self):
        integ = make_integrator()
        old_M = integ.M
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        # _make_operators is called again at set_state
        assert integ.M is not old_M
        np.testing.assert_allclose(integ.M(0).full(), old_M(0).full())

    def test_super_state_allocates_tmp_and_out(self):
        integ = make_integrator(issuper=True, c_ops=[0.2 * sigmaz()])
        rho0 = basis(2, 0) * basis(2, 0).dag()
        integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(0))
        assert integ._tmp.shape == (2, 2)
        assert integ._out.shape == (2, 2)
        assert integ.state.shape == (4, 1)

    def test_non_super_state_allocates_matching_tmp_and_out(self):
        integ = make_integrator()
        psi0 = basis(2, 1).data
        integ.set_state(0.0, psi0, np.random.default_rng(0))
        assert integ._tmp.shape == psi0.shape
        assert integ._out.shape == psi0.shape


# ---------------------------------------------------------------------------
# integrate
# ---------------------------------------------------------------------------

class TestIntegrate:
    def test_negative_delta_t_raises(self):
        integ = make_integrator(options={"dt": 1e-3})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        with pytest.raises(ValueError, match="increasing times"):
            integ.integrate(-1e-3)

    def test_integrate_backwards_after_progress_raises(self):
        integ = make_integrator(options={"dt": 1e-3})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        integ.integrate(0.01)
        with pytest.raises(ValueError, match="increasing times"):
            integ.integrate(0.005)

    def test_step_below_half_dt_warns_and_skips(self):
        integ = make_integrator(options={"dt": 1e-3})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        before_state = integ.state
        with pytest.warns(RuntimeWarning, match="Step under minimum step"):
            t, state, noise = integ.integrate(1e-4)
        assert t == 0.0
        assert integ.t == 0.0
        assert state is before_state
        assert np.array_equal(noise, np.zeros(1))

    def test_step_exactly_half_dt_does_no_step(self):
        # delta_t is not *strictly* smaller than 0.5*dt, so no warning is
        # emitted, but N rounds to 0 and the state is not advanced.
        integ = make_integrator(
            options={"dt": 1e-3}, sc_ops=[0.1 * sigmaz(), 0.1 * sigmay()]
        )
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        before_state = integ.state
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t, state, noise = integ.integrate(0.5e-3)
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert t == 0.0
        assert integ.t == 0.0
        assert state.to_array() == pytest.approx(before_state.to_array())
        assert np.array_equal(noise, np.zeros(2))

    def test_zero_delta_t_warns(self):
        integ = make_integrator(options={"dt": 1e-3})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        with pytest.warns(RuntimeWarning):
            t, state, noise = integ.integrate(0.0)
        assert t == 0.0

    def test_whole_number_of_steps(self):
        dt = 1e-3
        integ = make_integrator(options={"dt": dt})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        t, state, noise = integ.integrate(5 * dt)
        assert t == pytest.approx(5 * dt)
        assert integ.t == pytest.approx(5 * dt)
        assert noise.shape == (1,)

    def test_partial_step_rounds_up_when_extra_above_half(self):
        dt = 1e-3
        integ = make_integrator(options={"dt": dt})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        t, _, _ = integ.integrate(2 * dt + 0.6 * dt)
        assert t == pytest.approx(3 * dt)

    def test_partial_step_rounds_down_when_extra_below_half(self):
        dt = 1e-3
        integ = make_integrator(options={"dt": dt})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        t, _, _ = integ.integrate(2 * dt + 0.4 * dt)
        assert t == pytest.approx(2 * dt)

    def test_returned_noise_is_sum_of_dW(self):
        dt = 1e-3
        integ = make_integrator(
            options={"dt": dt}, sc_ops=[0.1 * sigmaz(), 0.1 * sigmay()]
        )
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(42))
        t, state, noise = integ.integrate(4 * dt)
        # Deterministically re-create the Wiener increments used internally.
        wiener = Wiener(0.0, dt, np.random.default_rng(42), (1, 2))
        expected = np.sum(wiener.dW(0.0, 4)[:, 0, :], axis=0)
        np.testing.assert_allclose(noise, expected)
        assert noise.shape == (2,)

    def test_ket_remains_normalized(self):
        dt = 1e-3
        integ = make_integrator(
            options={"dt": dt},
            H=0.5 * sigmax(),
            sc_ops=[0.1 * sigmaz()],
            c_ops=[0.05 * destroy(2)],
        )
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(7))
        t, state, _ = integ.integrate(0.02)
        vec = state.to_array().ravel()
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-12)
        assert np.all(np.isfinite(vec))

    def test_ket_matches_manual_non_super_evolution(self):
        dt = 1e-3
        H = 0.5 * sigmax()
        sc = [0.1 * sigmaz(), 0.05 * sigmay()]
        c = [0.2 * sigmaz()]
        integ = make_integrator(options={"dt": dt}, H=H, sc_ops=sc, c_ops=c)
        rng_seed = 123
        psi0 = basis(2, 1)
        integ.set_state(0.0, psi0.data, np.random.default_rng(rng_seed))

        # Reproduce exact per-step recursion in numpy.
        wiener = Wiener(0.0, dt, np.random.default_rng(rng_seed), (1, 2))
        dW = wiener.dW(0.0, 3)[:, 0, :]
        t, state, noise = integ.integrate(3 * dt)

        M = (-1j * H - 0.5 * sum(o.dag() @ o for o in c)
             - 0.5 * sum(o.dag() @ o for o in sc)).full()
        scm = [o.full() for o in sc]
        cpcds = [(o + o.dag()).full() for o in sc]
        psi = psi0.full()
        for dw in dW:
            dys = [np.real(psi.conj().T @ cp @ psi) * dt + x
                   for cp, x in zip(cpcds, dw)]
            tmp = psi + dt * M @ psi
            for i in range(len(scm)):
                tmp = tmp + scm[i] @ psi * dys[i]
                tmp = tmp + scm[i] @ scm[i] @ psi * (dys[i] ** 2 - dt) / 2
                for j in range(i):
                    # scc[i][j] == sc_ops[j] @ sc_ops[i]
                    tmp = tmp + scm[j] @ scm[i] @ psi * dys[i] * dys[j]
            psi = tmp / np.linalg.norm(tmp)

        np.testing.assert_allclose(state.to_array(), psi, atol=1e-12)
        assert t == pytest.approx(3 * dt)

    def test_super_positivity_and_trace(self):
        dt = 1e-3
        H = 0.5 * sigmax()
        sc = [0.2 * sigmaz(), 0.15 * sigmay()]
        c = [0.3 * sigmaz()]
        integ = make_integrator(options={"dt": dt}, H=H, sc_ops=sc, c_ops=c, issuper=True)
        rho0 = (0.7 * basis(2, 0) * basis(2, 0).dag()
                + 0.3 * basis(2, 1) * basis(2, 1).dag()
                + 0.1 * basis(2, 0) * basis(2, 1).dag()
                + 0.1 * basis(2, 1) * basis(2, 0).dag())
        integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(11))
        t, state, noise = integ.integrate(0.01)
        rho = rho_of(state)
        assert rho.tr() == pytest.approx(1.0, abs=1e-12)
        eigs = np.linalg.eigvalsh(rho.full())
        assert np.all(eigs >= -1e-12)
        assert rho.full() == pytest.approx(rho.full().conj().T, abs=1e-12)

    def test_super_matches_manual_step(self):
        dt = 1e-3
        H = 0.5 * sigmax()
        sc = [0.1 * sigmaz(), 0.05 * sigmay()]
        c = [0.2 * sigmaz()]
        integ = make_integrator(options={"dt": dt}, H=H, sc_ops=sc, c_ops=c, issuper=True)
        rho0 = (0.6 * basis(2, 0) * basis(2, 1).dag()
                + 0.6 * basis(2, 1) * basis(2, 0).dag()
                + 0.6 * basis(2, 0) * basis(2, 0).dag()
                + 0.4 * basis(2, 1) * basis(2, 1).dag())
        seed = 17
        integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(seed))
        wiener = Wiener(0.0, dt, np.random.default_rng(seed), (1, 2))
        dW = wiener.dW(0.0, 1)[:, 0, :]
        t, state, noise = integ.integrate(dt)

        M = (-1j * H - 0.5 * sum(o.dag() @ o for o in c)
             - 0.5 * sum(o.dag() @ o for o in sc)).full()
        A = np.eye(2) + dt * M
        dys = [np.real((rho0 * (o + o.dag())).tr()) * dt + dw
               for o, dw in zip(sc, dW[0])]
        for i in range(len(sc)):
            A = A + sc[i].full() * dys[i]
            A = A + (sc[i] @ sc[i]).full() * (dys[i] ** 2 - dt) / 2
            for j in range(i):
                A = A + (sc[j] @ sc[i]).full() * dys[i] * dys[j]
        expected = A @ rho0.full() @ A.conj().T
        expected += dt * sum(
            cop.full() @ rho0.full() @ cop.full().conj().T for cop in c
        )
        expected /= np.trace(expected)
        np.testing.assert_allclose(rho_of(state).full(), expected, atol=1e-12)

    def test_copy_true_returns_independent_state(self):
        integ = make_integrator(options={"dt": 1e-3})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        t, state, _ = integ.integrate(0.002, copy=True)
        assert state is not integ.state
        state_vals_before = np.asarray(state).copy()
        integ.integrate(0.004)
        np.testing.assert_array_equal(np.asarray(state), state_vals_before)

    def test_copy_false_returns_internal_state(self):
        integ = make_integrator(options={"dt": 1e-3})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        t, state, _ = integ.integrate(0.002, copy=False)
        assert state is integ.state

    def test_deterministic_with_fixed_seed(self):
        def run():
            integ = make_integrator(
                options={"dt": 1e-3},
                H=0.5 * sigmax(),
                sc_ops=[0.1 * sigmaz(), 0.05 * sigmay()],
            )
            integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(99))
            return integ.integrate(0.01)

        t1, s1, n1 = run()
        t2, s2, n2 = run()
        assert t1 == t2
        np.testing.assert_array_equal(s1.to_array(), s2.to_array())
        np.testing.assert_array_equal(n1, n2)

    def test_multiple_calls_advance_time_monotonically(self):
        dt = 1e-3
        integ = make_integrator(options={"dt": dt})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(3))
        ts = []
        for target in [dt, 2 * dt, 5 * dt, 10 * dt]:
            t, _, _ = integ.integrate(target)
            ts.append(t)
        assert ts == pytest.approx([dt, 2 * dt, 5 * dt, 10 * dt])
        assert np.all(np.diff(ts) > 0)

    def test_superstate_uses_full_density_matrix_evolution(self):
        # Even without collapses the drift should act like unitary evolution.
        dt = 1e-4
        H = 0.5 * sigmax()
        integ = make_integrator(
            options={"dt": dt}, H=H, sc_ops=[], c_ops=[], issuper=True
        )
        rho0 = basis(2, 0) * basis(2, 0).dag()
        integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(0))
        t, state, noise = integ.integrate(1e-2)
        assert noise.shape == (0,)
        # Unitary evolution: rho(t) ~ exp(-iHt)|0><0| exp(iHt)
        U = (-1j * H * 1e-2).expm()
        expected = U * rho0 * U.dag()
        np.testing.assert_allclose(
            rho_of(state).full(), expected.full(), atol=1e-4
        )

    def test_no_collapse_non_super_uses_drift_only(self):
        dt = 1e-4
        H = 0.5 * sigmax()
        integ = make_integrator(options={"dt": dt}, H=H, sc_ops=[])
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        t, state, noise = integ.integrate(1e-2)
        assert noise.shape == (0,)
        vec = state.to_array().ravel()
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-12)

    def test_time_dependent_hamiltonian(self):
        H = QobjEvo([0.5 * sigmax(), [sigmaz(), lambda t: 0.2 * t]])
        integ = make_integrator(
            options={"dt": 1e-3}, H=H, sc_ops=[0.1 * sigmaz()]
        )
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(4))
        t, state, _ = integ.integrate(0.005)
        assert t == pytest.approx(0.005)
        assert np.all(np.isfinite(state.to_array()))

    def test_different_dt_gives_different_noise_but_same_order_state(self):
        H = 0.5 * sigmax()
        sc = [0.1 * sigmaz()]
        i1 = make_integrator(options={"dt": 1e-3}, H=H, sc_ops=sc)
        i2 = make_integrator(options={"dt": 2e-3}, H=H, sc_ops=sc)
        i1.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        i2.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        _, s1, _ = i1.integrate(0.01)
        _, s2, _ = i2.integrate(0.01)
        assert np.allclose(s1.to_array(), s2.to_array(), atol=0.2)
        assert +s1.to_array() != pytest.approx(s2.to_array(), abs=1e-12)


# ---------------------------------------------------------------------------
# _step
# ---------------------------------------------------------------------------

class TestStep:
    def test_step_returns_normalized_ket(self):
        integ = make_integrator(options={"dt": 1e-3})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        out = integ._step(0.0, basis(2, 1).data, 1e-3, np.array([0.001]))
        assert out.shape == (2, 1)
        assert np.linalg.norm(out.to_array()) == pytest.approx(1.0, abs=1e-12)

    def test_step_zero_noise_zero_dt_is_identity_like(self):
        dt = 1e-6
        integ = make_integrator(options={"dt": dt}, sc_ops=[])
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        out = integ._step(0.0, basis(2, 0).data, dt, np.zeros(0))
        vec = out.to_array().ravel()
        expected = np.array([1.0, 0.0], dtype=complex)
        np.testing.assert_allclose(vec, expected, atol=1e-6)

    def test_step_super_returns_trace_one_positive(self):
        integ = make_integrator(
            options={"dt": 1e-3}, issuper=True, c_ops=[0.2 * sigmaz()]
        )
        rho0 = basis(2, 0) * basis(2, 0).dag()
        integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(0))
        out = integ._step(0.0, unstack_columns(integ.state), 1e-3, np.array([0.001]))
        rho = Qobj(out, dims=[[2], [2]])
        assert rho.tr() == pytest.approx(1.0, abs=1e-12)
        assert np.all(np.linalg.eigvalsh(rho.full()) >= -1e-12)

    def test_step_super_applies_adjoint_right_multiplication(self):
        # With a Hermitian collapse operator and H = 0, the Rouchon update
        # should be rho -> A rho A^dag / tr(...), i.e. the adjoint (right)
        # multiplication must not be omitted.
        dt = 1e-3
        op = 0.3 * sigmaz()
        integ = make_integrator(
            options={"dt": dt}, H=0 * qeye(2), sc_ops=[op], issuper=True
        )
        rho0 = (
            0.6 * basis(2, 0) * basis(2, 0).dag()
            + 0.4 * basis(2, 1) * basis(2, 1).dag()
            + 0.1 * basis(2, 0) * basis(2, 1).dag()
            + 0.1 * basis(2, 1) * basis(2, 0).dag()
        )
        integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(0))
        dW = np.array([0.004])
        out = integ._step(0.0, rho0.data, dt, dW)

        dy = np.real((rho0 * (op + op.dag())).tr()) * dt + dW[0]
        A = (
            np.eye(2)
            - 0.5 * (op.dag() @ op).full() * dt
            + op.full() * dy
            + (op @ op).full() * (dy ** 2 - dt) / 2
        )
        expected = A @ rho0.full() @ A.conj().T
        expected /= np.trace(expected)
        np.testing.assert_allclose(
            Qobj(out, dims=[[2], [2]]).full(), expected, atol=1e-12
        )
        # The right-multiplication genuinely contributes off-diagonal terms.
        assert abs(expected[0, 1]) > 0
        np.testing.assert_allclose(
            Qobj(out, dims=[[2], [2]]).full(),
            Qobj(out, dims=[[2], [2]]).full().conj().T,
            atol=1e-12,
        )

    def test_step_with_multiple_dW_values(self):
        integ = make_integrator(
            options={"dt": 1e-3}, sc_ops=[0.1 * sigmaz(), 0.05 * sigmay()]
        )
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        out = integ._step(0.0, basis(2, 0).data, 1e-3, np.array([0.001, -0.002]))
        assert np.all(np.isfinite(out.to_array()))
        assert np.linalg.norm(out.to_array()) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Options property / setter
# ---------------------------------------------------------------------------

class TestOptions:
    def test_options_property_returns_internal_dict(self):
        integ = make_integrator(options={"dt": 0.5})
        assert integ.options is integ._options

    def test_options_setter_filters_known_keys(self):
        integ = make_integrator(options={"dt": 0.5})
        integ.options = {"tol": 1e-3, "unknown": "ignored"}
        assert integ.options == {"dt": 0.5, "tol": 1e-3}

    def test_options_setter_ignores_none(self):
        integ = make_integrator(options={"dt": 0.5})
        integ.options = {"dt": None, "tol": 1e-4}
        assert integ.options["dt"] == 0.5
        assert integ.options["tol"] == 1e-4


# ---------------------------------------------------------------------------
# reset
# ---------------------------------------------------------------------------

class TestReset:
    def test_reset_before_set_is_noop(self):
        integ = make_integrator()
        integ.reset()
        assert integ._is_set is False

    def test_reset_restores_state_and_time(self):
        dt = 1e-3
        integ = make_integrator(options={"dt": dt})
        integ.set_state(0.5, basis(2, 0).data, np.random.default_rng(2))
        t, state, noise = integ.integrate(0.505)
        assert t > 0.5
        integ.reset()
        assert integ.t == pytest.approx(t)
        assert np.allclose(integ.state.to_array(), state.to_array())
        assert integ._is_set is True

    def test_reset_keeps_wiener(self):
        integ = make_integrator(options={"dt": 1e-3})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(2))
        integ.integrate(0.003)
        wiener = integ.wiener
        integ.reset()
        assert integ.wiener is wiener

    def test_reset_hard_raises(self):
        integ = make_integrator()
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        with pytest.raises(NotImplementedError, match="not supported"):
            integ.reset(hard=True)

    def test_reset_hard_raises_even_before_set(self):
        integ = make_integrator()
        with pytest.raises(NotImplementedError):
            integ.reset(hard=True)


# ---------------------------------------------------------------------------
# End-to-end use with solvers
# ---------------------------------------------------------------------------

class TestSolverIntegration:
    def test_ssesolve_with_rouchon_method(self):
        tlist = np.linspace(0, 0.004, 3)
        result = ssesolve(
            0.5 * sigmax(),
            basis(2, 0),
            tlist,
            sc_ops=[0.1 * sigmaz()],
            ntraj=2,
            options={
                "method": "rouchon",
                "dt": 1e-3,
                "store_states": True,
                "progress_bar": False,
            },
            seeds=42,
        )
        final = result.states[-1]
        assert final.shape == (2, 2)
        assert final.tr() == pytest.approx(1.0, abs=1e-10)
        assert np.all(np.linalg.eigvalsh(final.full()) >= -1e-10)

    def test_smesolve_with_rouchon_method_preserves_positivity(self):
        tlist = np.linspace(0, 0.004, 3)
        result = smesolve(
            0.5 * sigmax(),
            basis(2, 0) * basis(2, 0).dag(),
            tlist,
            c_ops=[0.2 * sigmaz()],
            sc_ops=[0.1 * sigmaz()],
            ntraj=2,
            options={
                "method": "rouchon",
                "dt": 1e-3,
                "store_states": True,
                "progress_bar": False,
            },
            seeds=42,
        )
        final = result.final_state
        assert final.tr() == pytest.approx(1.0, abs=1e-10)
        assert np.all(np.linalg.eigvalsh(final.full()) >= -1e-10)
        assert final.isherm

    def test_solver_result_deterministic_with_fixed_seeds(self):
        kwargs = dict(
            sc_ops=[0.1 * sigmaz()],
            ntraj=2,
            options={
                "method": "rouchon",
                "dt": 1e-3,
                "store_states": True,
                "progress_bar": False,
            },
            seeds=7,
        )
        r1 = ssesolve(0.5 * sigmax(), basis(2, 0), np.linspace(0, 0.003, 3), **kwargs)
        r2 = ssesolve(0.5 * sigmax(), basis(2, 0), np.linspace(0, 0.003, 3), **kwargs)
        for a, b in zip(r1.states, r2.states):
            np.testing.assert_allclose(a.full(), b.full(), atol=1e-14)

    def test_heterodyne_super_evolution_stays_valid(self):
        H = sigmax()
        sc = [sigmaz()]
        c = [0.5 * sigmaz()]
        integ = make_integrator(
            options={"dt": 0.05}, H=H, sc_ops=sc, c_ops=c, issuper=True, heterodyne=True
        )
        # heterodyne splits each sc_op into two.
        assert integ.num_collapses == 2
        integ.set_state(0.0, stack_columns((basis(2, 0) * basis(2, 0).dag()).data),
                        np.random.default_rng(2))
        t, state, noise = integ.integrate(0.5)
        rho = rho_of(state)
        assert rho.tr() == pytest.approx(1.0, abs=1e-10)
        assert np.all(np.linalg.eigvalsh(rho.full()) >= -1e-10)
        assert noise.shape == (2,)


# ---------------------------------------------------------------------------
# Further edge cases: reuse of temporaries, higher dimension, inherited API
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_step_does_not_mutate_input_state(self):
        H = 0.5 * sigmax()
        sc = [0.1 * sigmaz(), 0.05 * sigmay()]
        integ = make_integrator(options={"dt": 1e-3}, H=H, sc_ops=sc)
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        state = basis(2, 1).data
        before = state.to_array().copy()
        integ._step(0.0, state, 1e-3, np.array([0.001, -0.002]))
        np.testing.assert_array_equal(state.to_array(), before)

    def test_step_with_three_collapse_ops_matches_manual(self):
        dt = 1e-3
        H = 0.5 * sigmax()
        sc = [0.1 * sigmaz(), 0.05 * sigmay(), 0.08 * sigmax()]
        c = [0.2 * sigmaz()]
        integ = make_integrator(options={"dt": dt}, H=H, sc_ops=sc, c_ops=c)
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        dW = np.array([0.001, -0.002, 0.0005])
        psi0 = basis(2, 1)
        out = integ._step(0.0, psi0.data, dt, dW)

        psi = psi0.full()
        M = (-1j * H - 0.5 * sum(o.dag() @ o for o in c)
             - 0.5 * sum(o.dag() @ o for o in sc)).full()
        scm = [o.full() for o in sc]
        cpcds = [(o + o.dag()).full() for o in sc]
        dys = [np.real(psi.conj().T @ cp @ psi) * dt + x
               for cp, x in zip(cpcds, dW)]
        tmp = psi + dt * M @ psi
        for i in range(3):
            tmp = tmp + scm[i] @ psi * dys[i]
            tmp = tmp + scm[i] @ scm[i] @ psi * (dys[i] ** 2 - dt) / 2
            for j in range(i):
                tmp = tmp + scm[j] @ scm[i] @ psi * dys[i] * dys[j]
        expected = tmp / np.linalg.norm(tmp)
        np.testing.assert_allclose(
            Qobj(out, dims=[[2], [1]]).full(), expected, atol=1e-12
        )

    def test_repeated_step_with_same_inputs_is_stable(self):
        # _tmp / _out buffers must be reset before each step.
        integ = make_integrator(options={"dt": 1e-3})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        a = integ._step(0.0, basis(2, 0).data, 1e-3, np.array([0.002]))
        b = integ._step(0.0, basis(2, 0).data, 1e-3, np.array([0.002]))
        np.testing.assert_allclose(a.to_array(), b.to_array(), atol=1e-14)

    def test_super_tmp_buffer_is_zeroed_after_steps(self):
        integ = make_integrator(
            options={"dt": 1e-3}, issuper=True, c_ops=[0.2 * sigmaz()]
        )
        rho0 = basis(2, 0) * basis(2, 0).dag()
        integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(0))
        integ.integrate(0.01)
        np.testing.assert_array_equal(
            Qobj(integ._tmp, dims=[[2], [2]]).full(), np.zeros((2, 2))
        )
        # _out holds the previous iterate.
        assert not np.allclose(Qobj(integ._out, dims=[[2], [2]]).full(), 0)

    def test_qutrit_super_evolution_preserves_validity(self):
        H = 0.3 * destroy(3) + 0.3 * destroy(3).dag()
        sc = [0.2 * destroy(3)]
        c = [0.1 * destroy(3)]
        integ = make_integrator(
            options={"dt": 1e-3}, H=H, sc_ops=sc, c_ops=c, issuper=True
        )
        rho0 = basis(3, 0) * basis(3, 0).dag()
        integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(0))
        t, state, noise = integ.integrate(0.005)
        rho = Qobj(unstack_columns(state), dims=[[3], [3]])
        assert rho.tr() == pytest.approx(1.0, abs=1e-12)
        assert rho.isherm
        assert np.linalg.eigvalsh(rho.full()).min() >= -1e-12

    def test_qutrit_ket_evolution_normalized(self):
        H = 0.3 * destroy(3) + 0.3 * destroy(3).dag()
        sc = [0.2 * destroy(3)]
        integ = make_integrator(options={"dt": 1e-3}, H=H, sc_ops=sc)
        integ.set_state(0.0, basis(3, 1).data, np.random.default_rng(0))
        t, state, _ = integ.integrate(0.005)
        assert state.shape == (3, 1)
        assert np.linalg.norm(state.to_array()) == pytest.approx(1.0, abs=1e-12)

    def test_large_dt_still_returns_positive_density_matrix(self):
        # Documented behaviour: the Rouchon method keeps states physical even
        # when dt is too large for accurate integration.
        integ = make_integrator(
            options={"dt": 0.1},
            H=sigmax(),
            sc_ops=[sigmaz()],
            c_ops=[0.5 * sigmaz()],
            issuper=True,
        )
        rho0 = basis(2, 0) * basis(2, 0).dag()
        integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(2))
        t, state, _ = integ.integrate(1.0)
        rho = rho_of(state)
        assert rho.tr() == pytest.approx(1.0, abs=1e-10)
        assert np.all(np.linalg.eigvalsh(rho.full()) >= -1e-10)

    def test_mcstep_is_not_implemented(self):
        integ = make_integrator(options={"dt": 1e-3})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        with pytest.raises(NotImplementedError):
            integ.mcstep(0.002)

    def test_run_yields_integrated_times(self):
        dt = 1e-3
        integ = make_integrator(options={"dt": dt})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(0))
        results = list(integ.run([0.0, dt, 2 * dt]))
        # run() integrates for each time after the first.
        assert [round(t, 12) for t, _, _ in results] == [round(dt, 12), round(2 * dt, 12)]
        assert np.all(np.diff([t for t, _, _ in results]) > 0)

    def test_get_state_returns_time_state_wiener(self):
        dt = 1e-3
        integ = make_integrator(options={"dt": dt})
        integ.set_state(0.25, basis(2, 0).data, np.random.default_rng(0))
        t, state, wiener = integ.get_state()
        assert t == 0.25
        assert state is not integ.state
        assert wiener is integ.wiener
        t2, state2, _ = integ.get_state(copy=False)
        assert state2 is integ.state

    def test_reset_then_continue_keeps_evolution_consistent(self):
        dt = 1e-3
        integ = make_integrator(options={"dt": dt})
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(4))
        t1, s1, _ = integ.integrate(3 * dt)
        integ.reset()
        t2, s2, _ = integ.integrate(6 * dt)
        # After reset the integrator resumes from its stored (t, state, wiener)
        # point, so the state at 6*dt is a further evolution from 3*dt.
        assert t2 == pytest.approx(6 * dt)
        assert np.linalg.norm(s2.to_array()) == pytest.approx(1.0, abs=1e-12)
        assert not np.allclose(s1.to_array(), s2.to_array())

    def test_preset_wiener_reproduces_exact_noise(self):
        dt = 1e-3
        sc = [0.1 * sigmaz(), 0.05 * sigmay()]
        rhs = make_rhs(sc_ops=sc)
        integ = RouchonSODE(rhs, {"dt": dt})
        noise = np.array([[0.001, -0.002, 0.003], [0.0, 0.001, -0.001]])
        tlist = np.arange(4) * dt
        wiener = PreSetWiener(
            noise, tlist, 2, heterodyne=False, is_measurement=False
        )
        integ.set_state(0.0, basis(2, 0).data, wiener)
        t, state, out_noise = integ.integrate(3 * dt)
        assert t == pytest.approx(3 * dt)
        np.testing.assert_allclose(out_noise, np.sum(noise, axis=1), atol=1e-14)

    def test_heterodyne_ket_evolution_produces_valid_state(self):
        integ = make_integrator(
            options={"dt": 1e-3}, H=0.5 * sigmax(), sc_ops=[0.1 * sigmaz()],
            heterodyne=True,
        )
        # Heterodyne doubles the number of stochastic collapse channels.
        assert integ.num_collapses == 2
        integ.set_state(0.0, basis(2, 0).data, np.random.default_rng(1))
        t, state, noise = integ.integrate(0.005)
        assert noise.shape == (2,)
        assert np.linalg.norm(state.to_array()) == pytest.approx(1.0, abs=1e-12)
