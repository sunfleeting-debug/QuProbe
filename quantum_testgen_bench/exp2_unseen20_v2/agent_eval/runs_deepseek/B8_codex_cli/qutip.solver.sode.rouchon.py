"""
Deterministic pytest unit tests for the installed module
``qutip.solver.sode.rouchon`` (class ``RouchonSODE``).

All symbols are imported from the *real* installed package, never from the
read-only copy in this directory.
"""

import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import numpy as np
    import pytest
    import qutip as qt
    from qutip.solver.sode.rouchon import RouchonSODE
    from qutip.solver.sode.sode import SIntegrator
    from qutip.solver.sode._noise import Wiener
    from qutip.solver.stochastic import _StochasticRHS, StochasticSolver
    from qutip import unstack_columns, stack_columns


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_rhs_wf(sc_ops=None, c_ops=None, H=None):
    """A wave-function (issuper=False) stochastic RHS."""
    if H is None:
        H = qt.QobjEvo([qt.sigmaz()])
    if sc_ops is None:
        sc_ops = [qt.sigmam()]
    if c_ops is None:
        c_ops = []
    return _StochasticRHS(False, H, list(sc_ops), list(c_ops), False)


def make_rhs_sme(sc_ops=None, c_ops=None, H=None):
    """A density-matrix (issuper=True) stochastic RHS (SME)."""
    if H is None:
        H = qt.QobjEvo([qt.sigmaz()])
    if sc_ops is None:
        sc_ops = [qt.sigmam()]
    if c_ops is None:
        c_ops = [qt.sigmam()]
    return _StochasticRHS(True, H, list(sc_ops), list(c_ops), False)


def make_integrator(rhs, options=None):
    return RouchonSODE(rhs, {} if options is None else options)


def phased_set_state(integ, t=0.0, state=None, seed=1234):
    if state is None:
        state = qt.basis(2, 0).data
    integ.set_state(t, state, np.random.default_rng(seed))
    return integ


class _StubRHS:
    """Minimal duck-typed RHS letting us inject arbitrary ``H`` objects."""

    def __init__(self, H, issuper=False, c_ops=(), sc_ops=()):
        self.H = H
        self.issuper = issuper
        self.c_ops = list(c_ops)
        self.sc_ops = list(sc_ops)
        self.registered = None

    def _register_feedback(self, wiener):
        self.registered = wiener


class _FakeWiener:
    """Deterministic stand-in for :class:`Wiener` returning preset increments."""

    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=float)

    def dW(self, t, N):
        return self.arr[:N]


# --------------------------------------------------------------------------- #
# Module / class level
# --------------------------------------------------------------------------- #
def test_all_exports():
    import qutip.solver.sode.rouchon as mod
    assert mod.__all__ == ["RouchonSODE"]


def test_is_sintegrator_subclass():
    assert issubclass(RouchonSODE, SIntegrator)


def test_registered_with_stochastic_solver():
    assert "rouchon" in StochasticSolver._avail_integrators
    assert StochasticSolver._avail_integrators["rouchon"] is RouchonSODE


def test_default_integrator_options():
    assert RouchonSODE.integrator_options == {"dt": 0.0001, "tol": 1e-7}


def test_options_are_copied_not_shared():
    integ = make_integrator(make_rhs_wf())
    # Default behaviour: instance options match the class defaults ...
    assert integ.options == RouchonSODE.integrator_options
    # ... but must be a distinct object so callers cannot mutate the class.
    assert integ.options is not RouchonSODE.integrator_options
    integ.options["dt"] = 0.5
    assert RouchonSODE.integrator_options["dt"] == 0.0001


def test_options_merges_user_values():
    integ = make_integrator(make_rhs_wf(), {"dt": 0.1})
    assert integ.options["dt"] == 0.1
    assert integ.options["tol"] == 1e-7  # untouched default retained


def test_options_setter_merges():
    integ = make_integrator(make_rhs_wf(), {"dt": 0.1})
    integ.options = {"dt": 0.2}
    assert integ.options["dt"] == 0.2
    assert integ.options["tol"] == 1e-7


def test_unknown_option_is_ignored():
    # qutip's Integrator options setter silently ignores unknown keys and
    # keeps the defaults.
    integ = make_integrator(make_rhs_wf(), {"bogus": 1})
    assert integ.options == RouchonSODE.integrator_options


def test_options_docstring_mentions_supported_options():
    doc = RouchonSODE.options.fget.__doc__
    assert "dt" in doc
    assert "tol" in doc


# --------------------------------------------------------------------------- #
# _make_operators / construction
# --------------------------------------------------------------------------- #
def test_make_operators_basic_attributes():
    sc = [qt.sigmam()]
    c = [qt.sigmap()]
    integ = make_integrator(make_rhs_wf(sc_ops=sc, c_ops=c))
    assert integ.num_collapses == 1
    assert integ._issuper is False
    assert len(integ.c_ops) == 1
    assert len(integ.sc_ops) == 1


def test_cpcds_are_op_plus_dag():
    sc = [qt.sigmam(), qt.sigmap()]
    integ = make_integrator(make_rhs_wf(sc_ops=sc))
    assert len(integ.cpcds) == 2
    for cpc, op in zip(integ.cpcds, sc):
        expected = (op + op.dag()).full()
        assert np.allclose(cpc(0).full(), expected)


def test_M_matches_formula():
    H = qt.QobjEvo([qt.sigmaz(), [qt.sigmax(), lambda t: 0.3]])
    sc = [qt.sigmam()]
    c = [0.5 * qt.sigmaz()]
    integ = make_integrator(make_rhs_wf(sc_ops=sc, c_ops=c, H=H))
    t = 0.0
    expected = (
        -1j * H(t)
        - sum(op.dag() @ op for op in c) * 0.5
        - sum(op.dag() @ op for op in sc) * 0.5
    )
    got = integ.M(t)
    assert (got - expected).norm() < 1e-12


def test_scc_is_lower_triangular_product():
    sc = [qt.sigmam(), qt.sigmap()]
    integ = make_integrator(make_rhs_wf(sc_ops=sc))
    # scc[j] has length j+1, with scc[j][i] == sc_ops[i] @ sc_ops[j]
    assert [len(row) for row in integ.scc] == [1, 2]
    for j in range(2):
        for i in range(j + 1):
            expected = (sc[i] @ sc[j]).full()
            got = integ.scc[j][i](0).full()
            assert np.allclose(got, expected)


def test_num_collapses_matches_sc_ops():
    for n in (0, 1, 3):
        sc = [qt.sigmam()] * n
        integ = make_integrator(make_rhs_wf(sc_ops=sc))
        assert integ.num_collapses == n
        assert len(integ.scc) == n


def test_premade_liouvillian_raises_typeerror():
    # A pre-built Liouvillian has ``issuper`` True -> must be rejected.
    liouv = qt.liouvillian(qt.qeye(2), [qt.sigmam()])
    assert liouv.issuper
    rhs = _StubRHS(liouv, issuper=True, sc_ops=[qt.sigmam()])
    with pytest.raises(TypeError, match="premade Liouvillian"):
        RouchonSODE(rhs, {})


# --------------------------------------------------------------------------- #
# set_state
# --------------------------------------------------------------------------- #
def test_set_state_wavefunction():
    integ = make_integrator(make_rhs_wf())
    rng = np.random.default_rng(0)
    state = qt.basis(2, 0).data
    integ.set_state(0.5, state, rng)
    assert integ.t == 0.5
    assert integ.state is state
    assert integ._is_set is True
    assert isinstance(integ.wiener, Wiener)
    # tmp/out scratch buffers must be shaped like the state (a column).
    assert integ._tmp.shape == state.shape
    assert integ._out.shape == state.shape


def test_set_state_registers_feedback():
    rhs = _StubRHS(qt.QobjEvo([qt.sigmaz()]),
                   sc_ops=[qt.QobjEvo([qt.sigmam()])])
    integ = RouchonSODE(rhs, {})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    assert rhs.registered is integ.wiener


def test_set_state_accepts_existing_wiener():
    integ = make_integrator(make_rhs_wf())
    w = Wiener(0.0, 0.0001, np.random.default_rng(5), (1, 1))
    integ.set_state(0.0, qt.basis(2, 0).data, w)
    assert integ.wiener is w


def test_set_state_rebuilds_operators():
    integ = make_integrator(make_rhs_wf())
    first_M = integ.M(0)
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(2))
    # Rebuilding is idempotent; the physical operator must be unchanged.
    assert (integ.M(0) - first_M).norm() < 1e-12


def test_set_state_sme_uses_stacked_columns():
    integ = make_integrator(make_rhs_sme())
    rho0 = qt.Qobj(np.diag([1.0, 0.0]))
    state = stack_columns(rho0.data)
    integ.set_state(0.0, state, np.random.default_rng(3))
    assert integ._is_set is True
    assert integ._issuper is True
    # Scratch buffers live in the *unstacked* (density-matrix) representation.
    assert integ._tmp.shape == (2, 2)
    assert integ._out.shape == (2, 2)


def test_set_state_sme_non_column_raises():
    integ = make_integrator(make_rhs_sme())
    bad = qt.Qobj(np.diag([1.0, 0.0])).data  # (2, 2), not a single column
    with pytest.raises(TypeError):
        integ.set_state(0.0, bad, np.random.default_rng(4))


# --------------------------------------------------------------------------- #
# integrate
# --------------------------------------------------------------------------- #
def test_integrate_advances_time_and_returns_dW():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(11))
    t, state, dW = integ.integrate(0.01)
    assert t == pytest.approx(0.01, abs=1e-12)
    assert np.shape(dW) == (1,)
    # State stays normalized (wave-function branch renormalizes).
    assert np.linalg.norm(qt.Qobj(state).full()) == pytest.approx(1.0, abs=1e-10)


def test_integrate_copy_true_returns_new_object():
    integ = make_integrator(make_rhs_wf(), {"dt": 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    t, out, dW = integ.integrate(0.1, copy=True)
    assert out is not integ.state


def test_integrate_copy_false_returns_internal_state():
    integ = make_integrator(make_rhs_wf(), {"dt": 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    t, out, dW = integ.integrate(0.1, copy=False)
    assert out is integ.state


def test_integrate_negative_time_raises():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    with pytest.raises(ValueError, match="increasing times"):
        integ.integrate(-1e-3)


def test_integrate_tiny_step_warns_and_skips():
    integ = make_integrator(make_rhs_wf(), {"dt": 1e-4})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    with pytest.warns(RuntimeWarning, match="under minimum step"):
        t, state, dW = integ.integrate(1e-5)  # < 0.5 * dt
    assert t == 0.0
    assert state is integ.state
    assert np.all(dW == 0)
    assert np.shape(dW) == (1,)


def test_integrate_zero_step_warns_and_skips():
    integ = make_integrator(make_rhs_wf(), {"dt": 1e-4})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    with pytest.warns(RuntimeWarning, match="under minimum step"):
        t, state, dW = integ.integrate(0.0)
    assert t == 0.0
    assert np.all(dW == 0)


@pytest.mark.parametrize(
    "delta_t, expected_t",
    [
        (0.1, 0.1),    # exactly one step
        (0.2, 0.2),    # exactly two steps
        (0.25, 0.2),   # extra == 0.5*dt is NOT rounded up (strict >)
        (0.26, 0.3),   # extra > 0.5*dt rounds up
    ],
)
def test_integrate_step_rounding(delta_t, expected_t):
    integ = make_integrator(make_rhs_wf(), {"dt": 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    t, state, dW = integ.integrate(delta_t)
    assert t == pytest.approx(expected_t, abs=1e-12)


def test_integrate_uses_wiener_increments():
    # Inject a deterministic noise source and check the summation contract.
    integ = make_integrator(make_rhs_wf(), {"dt": 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    arr = np.arange(1 * 1 * 5, dtype=float).reshape(5, 1, 1) * 0.01
    integ.wiener = _FakeWiener(arr)
    t, state, dW = integ.integrate(0.2)  # N == 2
    assert t == pytest.approx(0.2, abs=1e-12)
    expected = np.sum(arr[:2, 0, :], axis=0)
    assert np.allclose(dW, expected)


def test_integrate_multi_collapse_dW_shape():
    integ = make_integrator(make_rhs_wf(sc_ops=[qt.sigmam(), qt.sigmap()]))
    integ.set_state(0.0, qt.basis(2, 1).data, np.random.default_rng(2))
    t, state, dW = integ.integrate(0.01)
    assert np.shape(dW) == (2,)


def test_integrate_deterministic_with_fixed_seed():
    def run():
        integ = make_integrator(make_rhs_wf())
        integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(2024))
        t, state, dW = integ.integrate(0.01)
        return qt.Qobj(state).full(), dW

    s1, d1 = run()
    s2, d2 = run()
    assert np.allclose(s1, s2)
    assert np.allclose(d1, d2)


def test_integrate_trajectory_stays_normalized_and_increasing():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(3))
    last_t = 0.0
    for k in range(1, 6):
        t, state, dW = integ.integrate(0.002 * k)
        assert t > last_t
        last_t = t
        assert np.linalg.norm(qt.Qobj(state).full()) == pytest.approx(1.0, abs=1e-9)


def test_integrate_sme_preserves_trace_and_positivity():
    integ = make_integrator(make_rhs_sme())
    rho0 = qt.Qobj(np.diag([0.7, 0.3]))
    integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(4))
    t, state, dW = integ.integrate(0.02)
    rho = qt.Qobj(unstack_columns(state), dims=[[2], [2]])
    assert rho.tr() == pytest.approx(1.0, abs=1e-10)
    assert np.all(rho.eigenenergies() > -1e-9)


# --------------------------------------------------------------------------- #
# _step
# --------------------------------------------------------------------------- #
def test_step_wavefunction_returns_normalized_state():
    integ = make_integrator(make_rhs_wf(), {"dt": 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    out = integ._step(0.0, integ.state, 0.1, np.array([0.0]))
    assert type(out) is type(integ.state)
    assert np.linalg.norm(qt.Qobj(out).full()) == pytest.approx(1.0, abs=1e-10)


def test_step_sme_returns_unit_trace():
    integ = make_integrator(make_rhs_sme(), {"dt": 0.1})
    rho0 = qt.Qobj(np.diag([1.0, 0.0]))
    integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(2))
    # ``_step`` operates on the unstacked density-matrix representation.
    unstacked = unstack_columns(integ.state)
    out = integ._step(0.0, unstacked, 0.1, np.array([0.0]))
    rho = qt.Qobj(out, dims=[[2], [2]])
    assert rho.tr() == pytest.approx(1.0, abs=1e-10)


def test_step_does_not_mutate_input_state():
    integ = make_integrator(make_rhs_wf(), {"dt": 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    before = qt.Qobj(integ.state).full().copy()
    integ._step(0.0, integ.state, 0.1, np.array([0.5]))
    after = qt.Qobj(integ.state).full()
    assert np.allclose(before, after)


# --------------------------------------------------------------------------- #
# reset
# --------------------------------------------------------------------------- #
def test_reset_hard_raises():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    with pytest.raises(NotImplementedError, match="not supported"):
        integ.reset(hard=True)


def test_reset_soft_preserves_current_time_and_state():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    integ.integrate(0.01)
    assert integ.t != 0.0
    t_before = integ.t
    state_before = qt.Qobj(integ.state).full().copy()
    integ.reset()
    # ``reset`` re-initialises scratch buffers from the *current* state/time.
    assert integ._is_set is True
    assert integ.t == pytest.approx(t_before, abs=1e-15)
    assert np.allclose(qt.Qobj(integ.state).full(), state_before)


def test_reset_without_state_is_noop():
    integ = make_integrator(make_rhs_wf())
    # Never called set_state -> must not raise.
    integ.reset()
    assert not getattr(integ, "_is_set", False)


def test_reset_hard_before_set_raises():
    integ = make_integrator(make_rhs_wf())
    with pytest.raises(NotImplementedError):
        integ.reset(hard=True)


# --------------------------------------------------------------------------- #
# End-to-end through the public solver
# --------------------------------------------------------------------------- #
def test_solver_rouchon_end_to_end():
    H = qt.QobjEvo([qt.sigmaz()])
    res = qt.solver.stochastic.ssesolve(
        H,
        qt.basis(2, 0),
        np.linspace(0.0, 0.02, 3),
        [qt.sigmam()],
        ntraj=1,
        options={"method": "rouchon", "store_states": True},
        seeds=1,
    )
    final = res.states[-1]
    assert final.norm() == pytest.approx(1.0, abs=1e-8)


def test_solver_default_options_percolate():
    # The integrator must expose the documented default dt through the solver.
    integ = make_integrator(make_rhs_wf())
    assert integ.options["dt"] == 0.0001


# --------------------------------------------------------------------------- #
# Refinements: invariants, edge cases and stronger assertions
# --------------------------------------------------------------------------- #
def test_cpcds_are_hermitian():
    sc = [qt.sigmam(), 0.5 * qt.sigmax()]
    integ = make_integrator(make_rhs_wf(sc_ops=sc))
    for cpc in integ.cpcds:
        got = cpc(0)
        assert np.allclose(got.full(), got.dag().full())


def test_M_is_dissipative():
    # M = -iH - 1/2 sum L^dag L ; hence M + M^dag must be negative semi-definite
    # for physical (loss) collapse operators.
    H = qt.QobjEvo([qt.sigmaz()])
    integ = make_integrator(
        make_rhs_wf(sc_ops=[qt.sigmam()], c_ops=[0.3 * qt.sigmam()], H=H)
    )
    A = integ.M(0) + integ.M(0).dag()
    assert np.max(A.eigenenergies()) <= 1e-12


def test_time_dependent_operators_supported():
    H = qt.QobjEvo([qt.sigmaz(), [qt.sigmax(), lambda t, w=0.5: np.sin(w * t)]])
    rhs = _StochasticRHS(False, H, [qt.sigmam()], [], False)
    integ = make_integrator(rhs)
    assert rhs.H.isconstant is False
    integ.arguments = {"w": 0.5}
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    t, state, dW = integ.integrate(0.005)
    assert t == pytest.approx(0.005, abs=1e-12)
    assert np.linalg.norm(qt.Qobj(state).full()) == pytest.approx(1.0, abs=1e-9)


def test_heterodyne_rhs_supported():
    H = qt.QobjEvo([qt.sigmaz()])
    rhs = _StochasticRHS(False, H, [qt.sigmam()], [], True)
    assert rhs.heterodyne is True
    integ = make_integrator(rhs)
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    t, state, dW = integ.integrate(0.005)
    # Heterodyne doubles the noise dimension for each complex collapse op.
    assert integ.num_collapses == 2
    assert np.shape(dW) == (integ.num_collapses,)
    assert t == pytest.approx(0.005, abs=1e-12)


def test_integrate_exact_half_step_boundary_does_not_warn():
    # delta_t == 0.5*dt -> not "< 0.5*dt", so it is *not* skipped; N rounds
    # down to 0 and no warning is emitted.
    integ = make_integrator(make_rhs_wf(), {"dt": 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    integ.wiener = _FakeWiener(np.ones((5, 1, 1)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning would fail the test
        t, state, dW = integ.integrate(0.05)
    assert t == 0.0
    assert np.all(dW == 0)
    assert np.shape(dW) == (1,)


def test_integrate_rounds_up_and_consumes_extra_increment():
    integ = make_integrator(make_rhs_wf(), {"dt": 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    arr = np.arange(1, 6, dtype=float).reshape(5, 1, 1)  # 1,2,3,4,5
    integ.wiener = _FakeWiener(arr)
    t, state, dW = integ.integrate(0.26)  # N == 3
    assert t == pytest.approx(0.3, abs=1e-12)
    assert np.allclose(dW, np.sum(arr[:3, 0, :], axis=0))


def test_split_integration_matches_single_step_state():
    rhs = make_rhs_wf()

    def run(split):
        integ = make_integrator(rhs, {"dt": 0.001})
        integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(99))
        if split:
            integ.integrate(0.005)
        t, state, _ = integ.integrate(0.01)
        return qt.Qobj(state).full()

    assert np.allclose(run(False), run(True))


def test_integrate_copy_equals_internal_state():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(7))
    t, out, dW = integ.integrate(0.01, copy=True)
    assert np.allclose(qt.Qobj(out).full(), qt.Qobj(integ.state).full())


def test_set_state_twice_reinitializes_time_and_state():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    integ.integrate(0.01)
    # Re-initialise at a new time with a new state.
    integ.set_state(0.5, qt.basis(2, 1).data, np.random.default_rng(2))
    assert integ.t == 0.5
    assert np.allclose(qt.Qobj(integ.state).full(), qt.basis(2, 1).full())


def test_different_seeds_give_different_trajectories():
    rhs = make_rhs_wf()

    def run(seed):
        integ = make_integrator(rhs)
        integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(seed))
        t, state, _ = integ.integrate(0.01)
        return qt.Qobj(state).full()

    assert not np.allclose(run(1), run(2))


def test_integrate_returns_float_time_and_ndarray_dw():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    t, state, dW = integ.integrate(0.01)
    assert isinstance(t, float)
    assert isinstance(dW, np.ndarray)


def test_zero_collapse_operators_wavefunction():
    H = qt.QobjEvo([qt.sigmaz()])
    rhs = _StochasticRHS(False, H, [], [], False)
    integ = make_integrator(rhs)
    assert integ.num_collapses == 0
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    t, state, dW = integ.integrate(0.01)
    assert t == pytest.approx(0.01, abs=1e-12)
    assert np.shape(dW) == (0,)
    assert np.linalg.norm(qt.Qobj(state).full()) == pytest.approx(1.0, abs=1e-10)


def test_sme_integrate_returns_stacked_columns():
    integ = make_integrator(make_rhs_sme())
    rho0 = qt.Qobj(np.diag([1.0, 0.0]))
    integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(1))
    t, state, dW = integ.integrate(0.01)
    # The externally visible state is re-stacked to a single column.
    assert state.shape == (4, 1)
    rho = qt.Qobj(unstack_columns(state), dims=[[2], [2]])
    assert rho.tr() == pytest.approx(1.0, abs=1e-10)


def test_reset_reregisters_feedback():
    rhs = _StubRHS(qt.QobjEvo([qt.sigmaz()]),
                   sc_ops=[qt.QobjEvo([qt.sigmam()])])
    integ = RouchonSODE(rhs, {})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    assert rhs.registered is integ.wiener
    rhs.registered = None  # clear to prove reset re-runs set_state
    integ.reset()
    assert rhs.registered is integ.wiener


def test_options_expose_tol():
    integ = make_integrator(make_rhs_wf())
    assert "tol" in integ.options
    assert integ.options["tol"] == 1e-7
