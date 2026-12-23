# === Segment 0 ===
"""
Deterministic pytest unit tests for the installed module
``qutip.solver.sode.rouchon`` (class ``RouchonSODE``).

All symbols are imported from the *real* installed package, never from the
read-only copy in this directory.
"""
import warnings
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    import numpy as np
    import pytest
    import qutip as qt
    from qutip.solver.sode.rouchon import RouchonSODE
    from qutip.solver.sode.sode import SIntegrator
    from qutip.solver.sode._noise import Wiener
    from qutip.solver.stochastic import _StochasticRHS, StochasticSolver
    from qutip import unstack_columns, stack_columns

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

def test_all_exports_s0_1():
    import qutip.solver.sode.rouchon as mod
    assert mod.__all__ == ['RouchonSODE']

def test_is_sintegrator_subclass_s0_2():
    assert issubclass(RouchonSODE, SIntegrator)

def test_registered_with_stochastic_solver_s0_3():
    assert 'rouchon' in StochasticSolver._avail_integrators
    assert StochasticSolver._avail_integrators['rouchon'] is RouchonSODE

def test_default_integrator_options_s0_4():
    assert RouchonSODE.integrator_options == {'dt': 0.0001, 'tol': 1e-07}

def test_options_are_copied_not_shared_s0_5():
    integ = make_integrator(make_rhs_wf())
    assert integ.options == RouchonSODE.integrator_options
    assert integ.options is not RouchonSODE.integrator_options
    integ.options['dt'] = 0.5
    assert RouchonSODE.integrator_options['dt'] == 0.0001

def test_options_merges_user_values_s0_6():
    integ = make_integrator(make_rhs_wf(), {'dt': 0.1})
    assert integ.options['dt'] == 0.1
    assert integ.options['tol'] == 1e-07

def test_options_setter_merges_s0_7():
    integ = make_integrator(make_rhs_wf(), {'dt': 0.1})
    integ.options = {'dt': 0.2}
    assert integ.options['dt'] == 0.2
    assert integ.options['tol'] == 1e-07

def test_unknown_option_is_ignored_s0_8():
    integ = make_integrator(make_rhs_wf(), {'bogus': 1})
    assert integ.options == RouchonSODE.integrator_options

def test_options_docstring_mentions_supported_options_s0_9():
    doc = RouchonSODE.options.fget.__doc__
    assert 'dt' in doc
    assert 'tol' in doc

def test_make_operators_basic_attributes_s0_10():
    sc = [qt.sigmam()]
    c = [qt.sigmap()]
    integ = make_integrator(make_rhs_wf(sc_ops=sc, c_ops=c))
    assert integ.num_collapses == 1
    assert integ._issuper is False
    assert len(integ.c_ops) == 1
    assert len(integ.sc_ops) == 1

def test_cpcds_are_op_plus_dag_s0_11():
    sc = [qt.sigmam(), qt.sigmap()]
    integ = make_integrator(make_rhs_wf(sc_ops=sc))
    assert len(integ.cpcds) == 2
    for cpc, op in zip(integ.cpcds, sc):
        expected = (op + op.dag()).full()
        assert np.allclose(cpc(0).full(), expected)

def test_M_matches_formula_s0_12():
    H = qt.QobjEvo([qt.sigmaz(), [qt.sigmax(), lambda t: 0.3]])
    sc = [qt.sigmam()]
    c = [0.5 * qt.sigmaz()]
    integ = make_integrator(make_rhs_wf(sc_ops=sc, c_ops=c, H=H))
    t = 0.0
    expected = -1j * H(t) - sum((op.dag() @ op for op in c)) * 0.5 - sum((op.dag() @ op for op in sc)) * 0.5
    got = integ.M(t)
    assert (got - expected).norm() < 1e-12

def test_scc_is_lower_triangular_product_s0_13():
    sc = [qt.sigmam(), qt.sigmap()]
    integ = make_integrator(make_rhs_wf(sc_ops=sc))
    assert [len(row) for row in integ.scc] == [1, 2]
    for j in range(2):
        for i in range(j + 1):
            expected = (sc[i] @ sc[j]).full()
            got = integ.scc[j][i](0).full()
            assert np.allclose(got, expected)

def test_num_collapses_matches_sc_ops_s0_14():
    for n in (0, 1, 3):
        sc = [qt.sigmam()] * n
        integ = make_integrator(make_rhs_wf(sc_ops=sc))
        assert integ.num_collapses == n
        assert len(integ.scc) == n

def test_premade_liouvillian_raises_typeerror_s0_15():
    liouv = qt.liouvillian(qt.qeye(2), [qt.sigmam()])
    assert liouv.issuper
    rhs = _StubRHS(liouv, issuper=True, sc_ops=[qt.sigmam()])
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {})

def test_set_state_wavefunction_s0_16():
    integ = make_integrator(make_rhs_wf())
    rng = np.random.default_rng(0)
    state = qt.basis(2, 0).data
    integ.set_state(0.5, state, rng)
    assert integ.t == 0.5
    assert integ.state is state
    assert integ._is_set is True
    assert isinstance(integ.wiener, Wiener)
    assert integ._tmp.shape == state.shape
    assert integ._out.shape == state.shape

def test_set_state_registers_feedback_s0_17():
    rhs = _StubRHS(qt.QobjEvo([qt.sigmaz()]), sc_ops=[qt.QobjEvo([qt.sigmam()])])
    integ = RouchonSODE(rhs, {})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    assert rhs.registered is integ.wiener

def test_set_state_accepts_existing_wiener_s0_18():
    integ = make_integrator(make_rhs_wf())
    w = Wiener(0.0, 0.0001, np.random.default_rng(5), (1, 1))
    integ.set_state(0.0, qt.basis(2, 0).data, w)
    assert integ.wiener is w

def test_set_state_rebuilds_operators_s0_19():
    integ = make_integrator(make_rhs_wf())
    first_M = integ.M(0)
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(2))
    assert (integ.M(0) - first_M).norm() < 1e-12

def test_set_state_sme_uses_stacked_columns_s0_20():
    integ = make_integrator(make_rhs_sme())
    rho0 = qt.Qobj(np.diag([1.0, 0.0]))
    state = stack_columns(rho0.data)
    integ.set_state(0.0, state, np.random.default_rng(3))
    assert integ._is_set is True
    assert integ._issuper is True
    assert integ._tmp.shape == (2, 2)
    assert integ._out.shape == (2, 2)

def test_set_state_sme_non_column_raises_s0_21():
    integ = make_integrator(make_rhs_sme())
    bad = qt.Qobj(np.diag([1.0, 0.0])).data
    with pytest.raises(TypeError):
        integ.set_state(0.0, bad, np.random.default_rng(4))

def test_integrate_advances_time_and_returns_dW_s0_22():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(11))
    t, state, dW = integ.integrate(0.01)
    assert t == pytest.approx(0.01, abs=1e-12)
    assert np.shape(dW) == (1,)
    assert np.linalg.norm(qt.Qobj(state).full()) == pytest.approx(1.0, abs=1e-10)

def test_integrate_copy_true_returns_new_object_s0_23():
    integ = make_integrator(make_rhs_wf(), {'dt': 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    t, out, dW = integ.integrate(0.1, copy=True)
    assert out is not integ.state

def test_integrate_copy_false_returns_internal_state_s0_24():
    integ = make_integrator(make_rhs_wf(), {'dt': 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    t, out, dW = integ.integrate(0.1, copy=False)
    assert out is integ.state

def test_integrate_negative_time_raises_s0_25():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    with pytest.raises(ValueError, match='increasing times'):
        integ.integrate(-0.001)

def test_integrate_tiny_step_warns_and_skips_s0_26():
    integ = make_integrator(make_rhs_wf(), {'dt': 0.0001})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    with pytest.warns(RuntimeWarning, match='under minimum step'):
        t, state, dW = integ.integrate(1e-05)
    assert t == 0.0
    assert state is integ.state
    assert np.all(dW == 0)
    assert np.shape(dW) == (1,)

def test_integrate_zero_step_warns_and_skips_s0_27():
    integ = make_integrator(make_rhs_wf(), {'dt': 0.0001})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    with pytest.warns(RuntimeWarning, match='under minimum step'):
        t, state, dW = integ.integrate(0.0)
    assert t == 0.0
    assert np.all(dW == 0)

@pytest.mark.parametrize('delta_t, expected_t', [(0.1, 0.1), (0.2, 0.2), (0.25, 0.2), (0.26, 0.3)])
def test_integrate_step_rounding_s0_28(delta_t, expected_t):
    integ = make_integrator(make_rhs_wf(), {'dt': 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    t, state, dW = integ.integrate(delta_t)
    assert t == pytest.approx(expected_t, abs=1e-12)

def test_integrate_uses_wiener_increments_s0_29():
    integ = make_integrator(make_rhs_wf(), {'dt': 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    arr = np.arange(1 * 1 * 5, dtype=float).reshape(5, 1, 1) * 0.01
    integ.wiener = _FakeWiener(arr)
    t, state, dW = integ.integrate(0.2)
    assert t == pytest.approx(0.2, abs=1e-12)
    expected = np.sum(arr[:2, 0, :], axis=0)
    assert np.allclose(dW, expected)

def test_integrate_multi_collapse_dW_shape_s0_30():
    integ = make_integrator(make_rhs_wf(sc_ops=[qt.sigmam(), qt.sigmap()]))
    integ.set_state(0.0, qt.basis(2, 1).data, np.random.default_rng(2))
    t, state, dW = integ.integrate(0.01)
    assert np.shape(dW) == (2,)

def test_integrate_deterministic_with_fixed_seed_s0_31():

    def run():
        integ = make_integrator(make_rhs_wf())
        integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(2024))
        t, state, dW = integ.integrate(0.01)
        return (qt.Qobj(state).full(), dW)
    s1, d1 = run()
    s2, d2 = run()
    assert np.allclose(s1, s2)
    assert np.allclose(d1, d2)

def test_integrate_trajectory_stays_normalized_and_increasing_s0_32():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(3))
    last_t = 0.0
    for k in range(1, 6):
        t, state, dW = integ.integrate(0.002 * k)
        assert t > last_t
        last_t = t
        assert np.linalg.norm(qt.Qobj(state).full()) == pytest.approx(1.0, abs=1e-09)

def test_integrate_sme_preserves_trace_and_positivity_s0_33():
    integ = make_integrator(make_rhs_sme())
    rho0 = qt.Qobj(np.diag([0.7, 0.3]))
    integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(4))
    t, state, dW = integ.integrate(0.02)
    rho = qt.Qobj(unstack_columns(state), dims=[[2], [2]])
    assert rho.tr() == pytest.approx(1.0, abs=1e-10)
    assert np.all(rho.eigenenergies() > -1e-09)

def test_step_wavefunction_returns_normalized_state_s0_34():
    integ = make_integrator(make_rhs_wf(), {'dt': 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    out = integ._step(0.0, integ.state, 0.1, np.array([0.0]))
    assert type(out) is type(integ.state)
    assert np.linalg.norm(qt.Qobj(out).full()) == pytest.approx(1.0, abs=1e-10)

def test_step_sme_returns_unit_trace_s0_35():
    integ = make_integrator(make_rhs_sme(), {'dt': 0.1})
    rho0 = qt.Qobj(np.diag([1.0, 0.0]))
    integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(2))
    unstacked = unstack_columns(integ.state)
    out = integ._step(0.0, unstacked, 0.1, np.array([0.0]))
    rho = qt.Qobj(out, dims=[[2], [2]])
    assert rho.tr() == pytest.approx(1.0, abs=1e-10)

def test_step_does_not_mutate_input_state_s0_36():
    integ = make_integrator(make_rhs_wf(), {'dt': 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    before = qt.Qobj(integ.state).full().copy()
    integ._step(0.0, integ.state, 0.1, np.array([0.5]))
    after = qt.Qobj(integ.state).full()
    assert np.allclose(before, after)

def test_reset_hard_raises_s0_37():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    with pytest.raises(NotImplementedError, match='not supported'):
        integ.reset(hard=True)

def test_reset_soft_preserves_current_time_and_state_s0_38():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    integ.integrate(0.01)
    assert integ.t != 0.0
    t_before = integ.t
    state_before = qt.Qobj(integ.state).full().copy()
    integ.reset()
    assert integ._is_set is True
    assert integ.t == pytest.approx(t_before, abs=1e-15)
    assert np.allclose(qt.Qobj(integ.state).full(), state_before)

def test_reset_without_state_is_noop_s0_39():
    integ = make_integrator(make_rhs_wf())
    integ.reset()
    assert not getattr(integ, '_is_set', False)

def test_reset_hard_before_set_raises_s0_40():
    integ = make_integrator(make_rhs_wf())
    with pytest.raises(NotImplementedError):
        integ.reset(hard=True)

def test_solver_rouchon_end_to_end_s0_41():
    H = qt.QobjEvo([qt.sigmaz()])
    res = qt.solver.stochastic.ssesolve(H, qt.basis(2, 0), np.linspace(0.0, 0.02, 3), [qt.sigmam()], ntraj=1, options={'method': 'rouchon', 'store_states': True}, seeds=1)
    final = res.states[-1]
    assert final.norm() == pytest.approx(1.0, abs=1e-08)

def test_solver_default_options_percolate_s0_42():
    integ = make_integrator(make_rhs_wf())
    assert integ.options['dt'] == 0.0001

def test_cpcds_are_hermitian_s0_43():
    sc = [qt.sigmam(), 0.5 * qt.sigmax()]
    integ = make_integrator(make_rhs_wf(sc_ops=sc))
    for cpc in integ.cpcds:
        got = cpc(0)
        assert np.allclose(got.full(), got.dag().full())

def test_M_is_dissipative_s0_44():
    H = qt.QobjEvo([qt.sigmaz()])
    integ = make_integrator(make_rhs_wf(sc_ops=[qt.sigmam()], c_ops=[0.3 * qt.sigmam()], H=H))
    A = integ.M(0) + integ.M(0).dag()
    assert np.max(A.eigenenergies()) <= 1e-12

def test_time_dependent_operators_supported_s0_45():
    H = qt.QobjEvo([qt.sigmaz(), [qt.sigmax(), lambda t, w=0.5: np.sin(w * t)]])
    rhs = _StochasticRHS(False, H, [qt.sigmam()], [], False)
    integ = make_integrator(rhs)
    assert rhs.H.isconstant is False
    integ.arguments = {'w': 0.5}
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    t, state, dW = integ.integrate(0.005)
    assert t == pytest.approx(0.005, abs=1e-12)
    assert np.linalg.norm(qt.Qobj(state).full()) == pytest.approx(1.0, abs=1e-09)

def test_heterodyne_rhs_supported_s0_46():
    H = qt.QobjEvo([qt.sigmaz()])
    rhs = _StochasticRHS(False, H, [qt.sigmam()], [], True)
    assert rhs.heterodyne is True
    integ = make_integrator(rhs)
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    t, state, dW = integ.integrate(0.005)
    assert integ.num_collapses == 2
    assert np.shape(dW) == (integ.num_collapses,)
    assert t == pytest.approx(0.005, abs=1e-12)

def test_integrate_exact_half_step_boundary_does_not_warn_s0_47():
    integ = make_integrator(make_rhs_wf(), {'dt': 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    integ.wiener = _FakeWiener(np.ones((5, 1, 1)))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        t, state, dW = integ.integrate(0.05)
    assert t == 0.0
    assert np.all(dW == 0)
    assert np.shape(dW) == (1,)

def test_integrate_rounds_up_and_consumes_extra_increment_s0_48():
    integ = make_integrator(make_rhs_wf(), {'dt': 0.1})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    arr = np.arange(1, 6, dtype=float).reshape(5, 1, 1)
    integ.wiener = _FakeWiener(arr)
    t, state, dW = integ.integrate(0.26)
    assert t == pytest.approx(0.3, abs=1e-12)
    assert np.allclose(dW, np.sum(arr[:3, 0, :], axis=0))

def test_split_integration_matches_single_step_state_s0_49():
    rhs = make_rhs_wf()

    def run(split):
        integ = make_integrator(rhs, {'dt': 0.001})
        integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(99))
        if split:
            integ.integrate(0.005)
        t, state, _ = integ.integrate(0.01)
        return qt.Qobj(state).full()
    assert np.allclose(run(False), run(True))

def test_integrate_copy_equals_internal_state_s0_50():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(7))
    t, out, dW = integ.integrate(0.01, copy=True)
    assert np.allclose(qt.Qobj(out).full(), qt.Qobj(integ.state).full())

def test_set_state_twice_reinitializes_time_and_state_s0_51():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    integ.integrate(0.01)
    integ.set_state(0.5, qt.basis(2, 1).data, np.random.default_rng(2))
    assert integ.t == 0.5
    assert np.allclose(qt.Qobj(integ.state).full(), qt.basis(2, 1).full())

def test_different_seeds_give_different_trajectories_s0_52():
    rhs = make_rhs_wf()

    def run(seed):
        integ = make_integrator(rhs)
        integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(seed))
        t, state, _ = integ.integrate(0.01)
        return qt.Qobj(state).full()
    assert not np.allclose(run(1), run(2))

def test_integrate_returns_float_time_and_ndarray_dw_s0_53():
    integ = make_integrator(make_rhs_wf())
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    t, state, dW = integ.integrate(0.01)
    assert isinstance(t, float)
    assert isinstance(dW, np.ndarray)

def test_zero_collapse_operators_wavefunction_s0_54():
    H = qt.QobjEvo([qt.sigmaz()])
    rhs = _StochasticRHS(False, H, [], [], False)
    integ = make_integrator(rhs)
    assert integ.num_collapses == 0
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    t, state, dW = integ.integrate(0.01)
    assert t == pytest.approx(0.01, abs=1e-12)
    assert np.shape(dW) == (0,)
    assert np.linalg.norm(qt.Qobj(state).full()) == pytest.approx(1.0, abs=1e-10)

def test_sme_integrate_returns_stacked_columns_s0_55():
    integ = make_integrator(make_rhs_sme())
    rho0 = qt.Qobj(np.diag([1.0, 0.0]))
    integ.set_state(0.0, stack_columns(rho0.data), np.random.default_rng(1))
    t, state, dW = integ.integrate(0.01)
    assert state.shape == (4, 1)
    rho = qt.Qobj(unstack_columns(state), dims=[[2], [2]])
    assert rho.tr() == pytest.approx(1.0, abs=1e-10)

def test_reset_reregisters_feedback_s0_56():
    rhs = _StubRHS(qt.QobjEvo([qt.sigmaz()]), sc_ops=[qt.QobjEvo([qt.sigmam()])])
    integ = RouchonSODE(rhs, {})
    integ.set_state(0.0, qt.basis(2, 0).data, np.random.default_rng(1))
    assert rhs.registered is integ.wiener
    rhs.registered = None
    integ.reset()
    assert rhs.registered is integ.wiener

def test_options_expose_tol_s0_57():
    integ = make_integrator(make_rhs_wf())
    assert 'tol' in integ.options
    assert integ.options['tol'] == 1e-07

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, destroy, tensor
from qutip.core import data as _data
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _complex_ket(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _complex_op(d=2, seed=42):
    rng = np.random.default_rng(42 + seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(A, dims=[[d], [d]])

def _make_rhs(H, c_ops=(), sc_ops=()):
    """Build a minimal rhs-like object accepted by RouchonSODE._make_operators."""

    class _RHS:
        pass
    rhs = _RHS()
    rhs.H = H
    rhs.issuper = False
    rhs.c_ops = list(c_ops)
    rhs.sc_ops = list(sc_ops)
    rhs._register_feedback = lambda w: None
    return rhs

def _make_integrator(H, c_ops=(), sc_ops=(), options=None):
    rhs = _make_rhs(H, c_ops, sc_ops)
    opts = {'dt': 0.001, 'tol': 1e-07}
    if options:
        opts.update(options)
    return RouchonSODE(rhs, opts)

def test_qsc_noobs_r1_make_operators_rejects_super_liouvillian_s1_1():
    """Premade Liouvillian (issuper=True) must raise TypeError."""
    L = qutip.liouvillian(sigmaz(), [sigmay()])
    rhs = _make_rhs(L)
    rhs.issuper = True
    with pytest.raises(TypeError):
        RouchonSODE(rhs, {'dt': 0.001, 'tol': 1e-07})

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, destroy, sigmax, sigmay, sigmaz, qeye, tensor
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _make_rhs_s2(H, c_ops, sc_ops):
    """Build a minimal rhs-like object accepted by RouchonSODE._make_operators."""

    class _RHS:
        pass
    rhs = _RHS()
    rhs.H = H
    rhs.c_ops = c_ops
    rhs.sc_ops = sc_ops
    rhs.issuper = False
    rhs._register_feedback = lambda wiener: None
    return rhs

def _make_rouchon(H, c_ops, sc_ops, dt=0.001):
    rhs = _make_rhs_s2(H, c_ops, sc_ops)
    return RouchonSODE(rhs, {'dt': dt, 'tol': 1e-07})

def _complex_ket_s2(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s2(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_op_s2(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(A, dims=[[d], [d]])

def test_qsc_noobs_r2_rouchon_make_operators_rejects_super_liouvillian_s2_1():
    """Documented contract: premade Liouvillian (issuper H) raises TypeError."""
    L = qutip.liouvillian(sigmax(), [0.1 * sigmaz()])
    rhs = _make_rhs_s2(L, [], [])
    with pytest.raises(TypeError):
        RouchonSODE(rhs, {'dt': 0.001, 'tol': 1e-07})
