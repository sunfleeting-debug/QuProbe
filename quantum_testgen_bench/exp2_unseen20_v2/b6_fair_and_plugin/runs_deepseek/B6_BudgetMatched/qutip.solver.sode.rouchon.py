"""Deterministic unit tests for ``qutip.solver.sode.rouchon``.

The suite only imports the *real installed* package symbols; the
``target_source_readonly.py`` file is never imported.
"""

import warnings

import numpy as np
import pytest
from qutip import (
    Qobj,
    QobjEvo,
    basis,
    ket2dm,
    liouvillian,
    sigmax,
    sigmay,
    sigmaz,
    stack_columns,
    unstack_columns,
)
from qutip.solver.sode._noise import Wiener
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode.sode import SIntegrator
from qutip.solver.stochastic import StochasticSolver


# --------------------------------------------------------------------------
# helpers / fixtures
# --------------------------------------------------------------------------
class _RHSStub:
    """Minimal rhs implementing the interface required by RouchonSODE."""

    def __init__(self, H, c_ops=(), sc_ops=(), issuper=False):
        self.H = H
        self.c_ops = list(c_ops)
        self.sc_ops = list(sc_ops)
        self.issuper = issuper
        self.feedback = None

    def _register_feedback(self, wiener):
        self.feedback = wiener


def _closed_rhs():
    return StochasticSolver(0.5 * sigmaz(), [sigmax(), sigmay()], False).rhs


def _open_rhs(super_mode=False):
    rhs = StochasticSolver(
        0.5 * sigmaz(), [sigmax()], False, c_ops=[sigmaz()]
    ).rhs
    if super_mode:
        rhs.issuper = True
    return rhs


@pytest.fixture
def ket():
    return basis(2, 0).data


@pytest.fixture
def rhs():
    return _closed_rhs()


@pytest.fixture
def rouchon(rhs):
    return RouchonSODE(rhs, {})


# --------------------------------------------------------------------------
# module level / registration
# --------------------------------------------------------------------------
def test_all_exports_only_rouchon():
    import qutip.solver.sode.rouchon as mod

    assert mod.__all__ == ["RouchonSODE"]


def test_is_sintegrator_subclass():
    assert issubclass(RouchonSODE, SIntegrator)


def test_registered_in_stochastic_solver():
    registry = StochasticSolver.avail_integrators()
    assert "rouchon" in registry
    assert registry["rouchon"] is RouchonSODE


# --------------------------------------------------------------------------
# options
# --------------------------------------------------------------------------
def test_default_integrator_options():
    assert RouchonSODE.integrator_options == {"dt": 0.0001, "tol": 1e-7}


def test_instance_options_start_as_copy(rouchon):
    assert rouchon.options == RouchonSODE.integrator_options
    assert rouchon.options is not RouchonSODE.integrator_options
    rouchon.options["dt"] = 42.0
    assert RouchonSODE.integrator_options["dt"] == 0.0001


def test_options_setter_merges_and_ignores_unknown(rhs):
    r = RouchonSODE(rhs, {"dt": 0.5})
    assert r.options["dt"] == 0.5
    assert r.options["tol"] == 1e-7
    r.options = {"tol": 1e-3, "not_a_real_option": 1}
    assert r.options["tol"] == 1e-3
    assert "not_a_real_option" not in r.options


# --------------------------------------------------------------------------
# _make_operators
# --------------------------------------------------------------------------
def test_make_operators_attributes(rhs):
    r = RouchonSODE(rhs, {})
    assert r.H is rhs.H
    assert r.c_ops is rhs.c_ops
    assert r.sc_ops is rhs.sc_ops
    assert r._issuper == rhs.issuper
    assert r.num_collapses == len(rhs.sc_ops) == 2


def test_cpcds_are_sc_ops_plus_dagger(rhs):
    r = RouchonSODE(rhs, {})
    assert len(r.cpcds) == len(r.sc_ops)
    for cpcd, op in zip(r.cpcds, r.sc_ops):
        expected = (op + op.dag())(0).full()
        assert np.allclose(cpcd(0).full(), expected)
        # cpcd must be self-adjoint
        assert np.allclose(cpcd(0).full(), cpcd(0).full().conj().T)


def test_M_matches_formula():
    H = QobjEvo(0.5 * sigmaz())
    c_ops = [QobjEvo(sigmaz())]
    sc_ops = [QobjEvo(sigmax()), QobjEvo(sigmay())]
    r = RouchonSODE(_RHSStub(H, c_ops, sc_ops), {})
    expected = (
        -1j * H
        - 0.5 * sum(op.dag() @ op for op in c_ops)
        - 0.5 * sum(op.dag() @ op for op in sc_ops)
    )
    assert np.allclose(r.M(0).full(), expected(0).full())


def test_scc_structure_and_values():
    sc_ops = [QobjEvo(sigmax()), QobjEvo(sigmay())]
    r = RouchonSODE(_RHSStub(QobjEvo(0.5 * sigmaz()), sc_ops=sc_ops), {})
    assert [len(row) for row in r.scc] == [1, 2]
    for i in range(len(sc_ops)):
        for j in range(i + 1):
            expected = (sc_ops[i] @ sc_ops[j])(0).full()
            assert np.allclose(r.scc[i][j](0).full(), expected)


def test_premade_liouvillian_raises():
    H = liouvillian(0.5 * sigmaz(), [sigmaz()])
    with pytest.raises(TypeError, match="premade Liouvillian"):
        RouchonSODE(_RHSStub(H), {})


# --------------------------------------------------------------------------
# set_state
# --------------------------------------------------------------------------
def test_set_state_non_super(rhs, ket):
    r = RouchonSODE(rhs, {})
    rng = np.random.default_rng(0)
    r.set_state(2.5, ket, rng)
    assert r.t == 2.5
    assert r.state is ket
    assert isinstance(r.wiener, Wiener)
    assert r._is_set is True
    assert r._tmp.shape == ket.shape
    assert r._out.shape == ket.shape
    assert r._issuper == rhs.issuper


def test_set_state_super_shapes():
    r = RouchonSODE(_open_rhs(super_mode=True), {})
    rho = ket2dm(basis(2, 0))
    r.set_state(0.0, stack_columns(rho.data), np.random.default_rng(0))
    assert r._issuper is True
    assert r._tmp.shape == rho.shape == (2, 2)
    assert r._out.shape == rho.shape


def test_set_state_reuses_given_wiener(rhs, ket):
    r = RouchonSODE(rhs, {})
    wiener = Wiener(1.0, 1e-4, np.random.default_rng(0), (1, 2))
    r.set_state(1.0, ket, wiener)
    assert r.wiener is wiener


def test_set_state_registers_feedback(ket):
    rhs = _RHSStub(QobjEvo(0.5 * sigmaz()), sc_ops=[QobjEvo(sigmax())])
    r = RouchonSODE(rhs, {})
    r.set_state(0.0, ket, np.random.default_rng(0))
    assert rhs.feedback is r.wiener


# --------------------------------------------------------------------------
# integrate
# --------------------------------------------------------------------------
def test_integrate_negative_time_raises(rouchon, ket):
    rouchon.set_state(0.0, ket, np.random.default_rng(0))
    with pytest.raises(ValueError, match="increasing times"):
        rouchon.integrate(-1e-6)


def test_integrate_small_step_warns_and_skips(rouchon, ket):
    rouchon.set_state(0.0, ket, np.random.default_rng(0))
    with pytest.warns(RuntimeWarning, match="skipped"):
        t, state, dW = rouchon.integrate(0.1 * rouchon.options["dt"])
    assert t == 0.0
    assert rouchon.t == 0.0
    assert state is rouchon.state  # short-circuit branch ignores ``copy``
    assert dW.shape == (2,)
    assert np.all(dW == 0)


def test_integrate_exact_half_step_no_warning(rouchon, ket):
    rouchon.set_state(0.0, ket, np.random.default_rng(0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t, state, dW = rouchon.integrate(0.5 * rouchon.options["dt"])
    assert t == 0.0
    assert dW.shape == (2,)
    assert np.all(dW == 0)


def test_integrate_advances_and_returns(rouchon, ket):
    rouchon.set_state(0.0, ket, np.random.default_rng(1))
    t, state, dW = rouchon.integrate(1e-3)
    assert t == pytest.approx(1e-3)
    assert rouchon.t == pytest.approx(1e-3)
    assert dW.shape == (2,)
    assert state.shape == ket.shape
    q = Qobj(state, dims=[[2], [1]])
    assert q.norm() == pytest.approx(1.0, abs=1e-9)


def test_integrate_rounds_partial_step_up(rouchon, ket):
    rouchon.set_state(0.0, ket, np.random.default_rng(0))
    dt = rouchon.options["dt"]
    t, _, _ = rouchon.integrate(1.8 * dt)
    assert t == pytest.approx(2 * dt)


def test_integrate_copy_semantics(rhs, ket):
    r = RouchonSODE(rhs, {})
    r.set_state(0.0, ket, np.random.default_rng(0))
    _, copied, _ = r.integrate(1e-4, copy=True)
    assert copied is not r.state
    _, internal, _ = r.integrate(r.t + 1e-4, copy=False)
    assert internal is r.state


def test_integrate_is_deterministic(rhs, ket):
    def run(seed):
        r = RouchonSODE(rhs, {})
        r.set_state(0.0, ket, np.random.default_rng(seed))
        return r.integrate(1e-3)

    t1, s1, d1 = run(7)
    t2, s2, d2 = run(7)
    assert t1 == t2
    assert np.allclose(s1.to_array(), s2.to_array())
    assert np.array_equal(d1, d2)


def test_integrate_super_trace_and_positivity():
    r = RouchonSODE(_open_rhs(super_mode=True), {"dt": 1e-4})
    rho = ket2dm(basis(2, 0))
    r.set_state(0.0, stack_columns(rho.data), np.random.default_rng(0))
    t, out, dW = r.integrate(1e-3)
    assert t == pytest.approx(1e-3)
    assert dW.shape == (1,)
    dm = Qobj(unstack_columns(out), dims=rho.dims)
    assert abs(dm.tr() - 1.0) < 1e-9
    assert np.allclose(dm.full(), dm.full().conj().T)
    assert np.min(np.linalg.eigvalsh(dm.full())) > -1e-9


# --------------------------------------------------------------------------
# _step
# --------------------------------------------------------------------------
def test_step_non_super_matches_reference_formula():
    H = 0.5 * sigmaz()
    sc = sigmax()
    r = RouchonSODE(
        _RHSStub(QobjEvo(H), sc_ops=[QobjEvo(sc)]), {"dt": 1e-3}
    )
    psi = basis(2, 0)
    r.set_state(0.0, psi.data, np.random.default_rng(0))

    dt, dw = 1e-3, 0.003
    out = r._step(0.0, psi.data, dt, np.array([dw]))

    M = -1j * H.full() - 0.5 * (sc.dag() * sc).full()
    cpcd = (sc + sc.dag()).full()
    dy = np.vdot(psi.full().ravel(), cpcd @ psi.full().ravel()) * dt + dw
    vec = psi.full().ravel()
    tmp = (
        np.eye(2) + dt * M + dy * cpcd + 0.5 * (dy**2 - dt) * (cpcd @ cpcd)
    ) @ vec
    expected = tmp / np.linalg.norm(tmp)
    assert np.allclose(out.to_array().ravel(), expected)


def test_step_non_super_unit_norm_and_shape(rhs, ket):
    r = RouchonSODE(rhs, {})
    r.set_state(0.0, ket, np.random.default_rng(2))
    out = r._step(0.0, ket, 1e-4, np.array([0.01, -0.02]))
    assert out.shape == ket.shape
    assert np.linalg.norm(out.to_array()) == pytest.approx(1.0, abs=1e-12)


def test_step_super_is_trace_one_and_positive():
    r = RouchonSODE(_open_rhs(super_mode=True), {})
    rho = ket2dm(basis(2, 0))
    r.set_state(0.0, stack_columns(rho.data), np.random.default_rng(3))
    out = r._step(0.0, rho.data, 1e-3, np.array([0.004]))
    dm = Qobj(unstack_columns(out), dims=rho.dims)
    assert abs(dm.tr() - 1.0) < 1e-9
    assert np.min(np.linalg.eigvalsh(dm.full())) > -1e-9


def test_step_with_no_collapse_operators():
    rhs = _RHSStub(QobjEvo(0.5 * sigmaz()), sc_ops=[])
    r = RouchonSODE(rhs, {})
    psi = basis(2, 0)
    r.set_state(0.0, psi.data, np.random.default_rng(0))
    assert r.num_collapses == 0
    assert r.scc == []
    out = r._step(0.0, psi.data, 1e-3, np.zeros(0))
    assert np.linalg.norm(out.to_array()) == pytest.approx(1.0, abs=1e-12)
    t, state, dW = r.integrate(1e-3)
    assert dW.shape == (0,)


def test_positivity_survives_large_dt():
    # The defining property of the Rouchon scheme: even with a large dt the
    # density matrix stays positive and normalized.
    r = RouchonSODE(_open_rhs(super_mode=True), {"dt": 1e-2})
    rho = ket2dm(basis(2, 0))
    r.set_state(0.0, stack_columns(rho.data), np.random.default_rng(11))
    _, out, _ = r.integrate(0.1)
    dm = Qobj(unstack_columns(out), dims=rho.dims)
    assert abs(dm.tr() - 1.0) < 1e-9
    assert np.min(np.linalg.eigvalsh(dm.full())) > -1e-9


# --------------------------------------------------------------------------
# reset
# --------------------------------------------------------------------------
def test_reset_hard_raises(rhs, ket):
    r = RouchonSODE(rhs, {})
    with pytest.raises(NotImplementedError, match="not supported"):
        r.reset(hard=True)
    r.set_state(0.0, ket, np.random.default_rng(0))
    with pytest.raises(NotImplementedError, match="not supported"):
        r.reset(hard=True)


def test_reset_soft_restores_state(rhs, ket):
    r = RouchonSODE(rhs, {})
    r.set_state(0.0, ket, np.random.default_rng(0))
    t0, state0, _ = r.get_state()
    r.integrate(1e-3)
    assert r.t != t0
    r.reset()
    assert r._is_set is True
    assert r.t == t0
    assert np.allclose(r.state.to_array(), state0.to_array())


def test_reset_unset_is_noop(rhs):
    r = RouchonSODE(rhs, {})
    assert r._is_set is False
    r.reset()  # must not raise
    assert r._is_set is False
