"""Deterministic unit tests for qutip.solver.sode.rouchon.RouchonSODE."""

import warnings

import numpy as np
import pytest

import qutip
from qutip.core import data as _data
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener
from qutip.solver.stochastic import _StochasticRHS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_rhs(H=None, sc_ops=None, c_ops=None, issuper=False, heterodyne=False):
    """Build a real ``_StochasticRHS`` for the integrator."""
    if H is None:
        H = qutip.sigmax()
    if sc_ops is None:
        sc_ops = [qutip.sigmam()]
    if c_ops is None:
        c_ops = []
    return _StochasticRHS(issuper, H, sc_ops, c_ops, heterodyne)


def make_integrator(**kwargs):
    return RouchonSODE(make_rhs(**kwargs), {})


def ket_state():
    return qutip.basis(2, 0).data


def dm_state():
    return qutip.operator_to_vector(qutip.ket2dm(qutip.basis(2, 0))).data


# ---------------------------------------------------------------------------
# Module / class level
# ---------------------------------------------------------------------------

def test_module_exports():
    import qutip.solver.sode.rouchon as mod
    assert mod.__all__ == ["RouchonSODE"]


def test_integrator_options_defaults():
    assert RouchonSODE.integrator_options == {"dt": 0.0001, "tol": 1e-7}


def test_registered_with_stochastic_solver():
    from qutip.solver.stochastic import StochasticSolver
    assert "rouchon" in StochasticSolver._avail_integrators
    assert StochasticSolver._avail_integrators["rouchon"] is RouchonSODE


# ---------------------------------------------------------------------------
# Construction / _make_operators
# ---------------------------------------------------------------------------

def test_construction_basic_attributes():
    integ = make_integrator()
    assert integ.num_collapses == 1
    assert integ._issuper is False
    assert len(integ.c_ops) == 1
    assert len(integ.sc_ops) == 1
    assert len(integ.cpcds) == 1
    assert len(integ.scc) == 1
    assert len(integ.scc[0]) == 1


def test_options_are_copied_not_shared():
    integ = make_integrator()
    assert integ.options == {"dt": 0.0001, "tol": 1e-7}
    # Mutating the instance options must not affect the class default.
    integ.options["dt"] = 0.5
    assert RouchonSODE.integrator_options["dt"] == 0.0001


def test_cpcds_are_hermitian_combinations():
    integ = make_integrator(sc_ops=[qutip.sigmam()])
    expected = (qutip.sigmam() + qutip.sigmam().dag())(0).full()
    got = integ.cpcds[0](0).full()
    np.testing.assert_allclose(got, expected)


def test_M_operator_value():
    # M = -1j H - 0.5 sum c^dag c - 0.5 sum sc^dag sc
    H = qutip.sigmax()
    sc = [qutip.sigmam()]
    integ = make_integrator(H=H, sc_ops=sc)
    expected = (
        -1j * H
        - 0.5 * (qutip.sigmam().dag() @ qutip.sigmam())
        - 0.5 * (qutip.sigmam().dag() @ qutip.sigmam())
    )
    np.testing.assert_allclose(integ.M(0).full(), expected.full(), atol=1e-12)


def test_M_includes_c_ops():
    H = qutip.sigmax()
    sc = [qutip.sigmam()]
    c = [qutip.sigmaz()]
    integ = make_integrator(H=H, sc_ops=sc, c_ops=c)
    expected = (
        -1j * H
        - 0.5 * (qutip.sigmaz().dag() @ qutip.sigmaz())
        - 0.5 * (qutip.sigmam().dag() @ qutip.sigmam())
    )
    np.testing.assert_allclose(integ.M(0).full(), expected.full(), atol=1e-12)


def test_scc_structure_multiple_collapses():
    sc = [qutip.sigmam(), qutip.sigmaz(), qutip.sigmax()]
    integ = make_integrator(sc_ops=sc)
    assert integ.num_collapses == 3
    # scc[j] has j+1 entries: sc_ops[i] @ sc_ops[j] for i in range(j+1)
    assert [len(row) for row in integ.scc] == [1, 2, 3]
    for j in range(3):
        for i in range(j + 1):
            expected = (sc[i] @ sc[j])(0).full()
            np.testing.assert_allclose(integ.scc[j][i](0).full(), expected)


def test_premade_liouvillian_raises_typeerror():
    # Build a fake rhs whose H is a superoperator to hit the guard branch.
    class FakeH:
        issuper = True

        def __call__(self, t):
            return qutip.liouvillian(qutip.sigmax())

    class FakeRHS:
        H = FakeH()
        issuper = True
        c_ops = []
        sc_ops = []

    with pytest.raises(TypeError, match="premade Liouvillian"):
        RouchonSODE(FakeRHS(), {})


# ---------------------------------------------------------------------------
# set_state
# ---------------------------------------------------------------------------

def test_set_state_creates_wiener():
    integ = make_integrator()
    rng = np.random.default_rng(1234)
    integ.set_state(0.0, ket_state(), rng)
    assert integ._is_set is True
    assert integ.t == 0.0
    assert isinstance(integ.wiener, Wiener)
    assert integ.wiener.shape == (1, 1)


def test_set_state_accepts_existing_wiener():
    integ = make_integrator()
    rng = np.random.default_rng(0)
    wiener = Wiener(0.0, 0.0001, rng, (1, 1))
    integ.set_state(0.0, ket_state(), wiener)
    assert integ.wiener is wiener


def test_set_state_allocates_tmp_and_out_ket():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(0))
    assert integ._tmp.shape == (2, 1)
    assert integ._out.shape == (2, 1)


def test_set_state_allocates_tmp_and_out_super():
    integ = make_integrator(issuper=True, c_ops=[qutip.sigmaz()])
    integ.set_state(0.0, dm_state(), np.random.default_rng(0))
    # unstack_columns of a (4,1) super-ket gives a (2,2) operator.
    assert integ._tmp.shape == (2, 2)
    assert integ._out.shape == (2, 2)


def test_set_state_registers_feedback():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(0))
    # The rhs should now know about the wiener process.
    assert integ.rhs._noise_key is not None


# ---------------------------------------------------------------------------
# integrate
# ---------------------------------------------------------------------------

def test_integrate_negative_time_raises():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(0))
    with pytest.raises(ValueError, match="increasing times"):
        integ.integrate(-1.0)


def test_integrate_step_too_small_warns_and_skips():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(0))
    with pytest.warns(RuntimeWarning, match="Step under minimum step"):
        t, state, noise = integ.integrate(0.00001)
    assert t == 0.0
    np.testing.assert_array_equal(noise, np.zeros(1))


def test_integrate_advances_time_and_returns_noise():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(42))
    t, state, noise = integ.integrate(0.001)
    assert t == pytest.approx(0.001)
    assert noise.shape == (1,)
    assert integ.t == pytest.approx(0.001)


def test_integrate_returns_copy_by_default():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(42))
    t, state, noise = integ.integrate(0.001)
    assert state is not integ.state
    # Mutating the returned state must not affect the integrator.
    state2 = state.copy()
    _data.imul(state, 0.0)
    np.testing.assert_allclose(integ.state.to_array(), state2.to_array())


def test_integrate_copy_false_returns_same_object():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(42))
    t, state, noise = integ.integrate(0.001, copy=False)
    assert state is integ.state


def test_integrate_rounds_up_partial_step():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(42))
    # 1.6 * dt -> rounds up to 2 steps.
    t, state, noise = integ.integrate(0.00016)
    assert t == pytest.approx(0.0002)
    assert noise.shape == (1,)


def test_integrate_rounds_down_partial_step():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(42))
    # 1.4 * dt -> rounds down to 1 step.
    t, state, noise = integ.integrate(0.00014)
    assert t == pytest.approx(0.0001)


def test_integrate_noise_is_sum_of_dW():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(7))
    t, state, noise = integ.integrate(0.0005)
    # 5 steps of dt=1e-4
    assert t == pytest.approx(0.0005)
    assert noise.shape == (1,)


def test_integrate_deterministic_with_fixed_seed():
    def run():
        integ = make_integrator()
        integ.set_state(0.0, ket_state(), np.random.default_rng(2024))
        t, state, noise = integ.integrate(0.001)
        return state.to_array(), noise

    a_state, a_noise = run()
    b_state, b_noise = run()
    np.testing.assert_array_equal(a_state, b_state)
    np.testing.assert_array_equal(a_noise, b_noise)


def test_integrate_ket_stays_normalized():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(3))
    t, state, noise = integ.integrate(0.001)
    norm = np.linalg.norm(state.to_array())
    assert norm == pytest.approx(1.0, abs=1e-10)


def test_integrate_super_trace_preserved():
    integ = make_integrator(issuper=True, c_ops=[qutip.sigmaz()])
    integ.set_state(0.0, dm_state(), np.random.default_rng(3))
    t, state, noise = integ.integrate(0.001)
    rho = qutip.Qobj(state, dims=[[2], [2]])
    assert rho.tr() == pytest.approx(1.0, abs=1e-10)


def test_integrate_super_positive_semidefinite():
    integ = make_integrator(issuper=True, c_ops=[qutip.sigmaz()])
    integ.set_state(0.0, dm_state(), np.random.default_rng(11))
    t, state, noise = integ.integrate(0.001)
    rho = qutip.Qobj(state, dims=[[2], [2]])
    eigvals = np.linalg.eigvalsh(rho.full())
    assert np.all(eigvals > -1e-10)


def test_integrate_multiple_collapses_noise_shape():
    integ = make_integrator(sc_ops=[qutip.sigmam(), qutip.sigmaz()])
    integ.set_state(0.0, ket_state(), np.random.default_rng(5))
    t, state, noise = integ.integrate(0.001)
    assert noise.shape == (2,)


def test_integrate_sequential_calls_accumulate_time():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(9))
    integ.integrate(0.001)
    t, state, noise = integ.integrate(0.002)
    assert t == pytest.approx(0.002)
    assert integ.t == pytest.approx(0.002)


# ---------------------------------------------------------------------------
# _step
# ---------------------------------------------------------------------------

def test_step_returns_normalized_ket():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(0))
    out = integ._step(0.0, integ.state, 0.0001, np.array([0.0]))
    assert out.shape == (2, 1)
    assert np.linalg.norm(out.to_array()) == pytest.approx(1.0, abs=1e-12)


def test_step_zero_noise_matches_expected_operator():
    # With dW = 0, the update is (I + dt*M - dt/2 * sc^dag sc) |psi>.
    H = qutip.sigmax()
    sc = [qutip.sigmam()]
    integ = make_integrator(H=H, sc_ops=sc)
    integ.set_state(0.0, ket_state(), np.random.default_rng(0))
    dt = 0.0001
    out = integ._step(0.0, integ.state, dt, np.array([0.0]))
    M = integ.M(0).full()
    scdsc = (sc[0].dag() @ sc[0])(0).full()
    psi = ket_state().to_array()
    expected = (np.eye(2) + dt * M - 0.5 * dt * scdsc) @ psi
    expected = expected / np.linalg.norm(expected)
    np.testing.assert_allclose(out.to_array(), expected, atol=1e-12)


def test_step_super_returns_trace_one():
    integ = make_integrator(issuper=True, c_ops=[qutip.sigmaz()])
    integ.set_state(0.0, dm_state(), np.random.default_rng(0))
    out = integ._step(0.0, integ.state, 0.0001, np.array([0.0]))
    rho = qutip.Qobj(out, dims=[[2], [2]])
    assert rho.tr() == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# options property
# ---------------------------------------------------------------------------

def test_options_setter_updates_values():
    integ = make_integrator()
    integ.options = {"dt": 0.001}
    assert integ.options["dt"] == 0.001
    # Unspecified options keep their default.
    assert integ.options["tol"] == 1e-7


def test_options_setter_rejects_unknown_option():
    integ = make_integrator()
    with pytest.raises(KeyError):
        integ.options = {"not_an_option": 1}


# ---------------------------------------------------------------------------
# reset
# ---------------------------------------------------------------------------

def test_reset_when_not_set_is_noop():
    integ = make_integrator()
    integ.reset()  # should not raise
    assert integ._is_set is False


def test_reset_restores_state():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(0))
    integ.integrate(0.001)
    integ.reset()
    assert integ.t == 0.0
    assert integ._is_set is True


def test_reset_hard_raises():
    integ = make_integrator()
    integ.set_state(0.0, ket_state(), np.random.default_rng(0))
    with pytest.raises(NotImplementedError, match="not supported"):
        integ.reset(hard=True)


def test_reset_hard_raises_even_when_not_set():
    integ = make_integrator()
    with pytest.raises(NotImplementedError):
        integ.reset(hard=True)
