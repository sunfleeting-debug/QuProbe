# === Segment 0 ===
"""Deterministic unit tests for ``qutip.solver.sode.rouchon``.

The tests import exclusively from the real installed ``qutip`` package.  They
construct :class:`RouchonSODE` directly (using the solver's internal
stochastic-RHS container) so that every branch of the class can be exercised
without running a full Monte-Carlo simulation, and they also check the
module-level registration with ``StochasticSolver``.
"""
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, sigmam, sigmax, sigmay, sigmaz, spre
from qutip.solver.sode import SIntegrator
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener
from qutip.solver.stochastic import StochasticSolver, _StochasticRHS
import qutip.solver.sode.rouchon as rouchon_module
DEFAULT_DT = 0.0001

def make_rhs(H=None, sc_ops=None, c_ops=(), issuper=False, heterodyne=False):
    """Build the private stochastic RHS container used by the integrator."""
    if H is None:
        H = sigmax() * 0.5
    if sc_ops is None:
        sc_ops = [sigmaz() * 0.1]
    return _StochasticRHS(issuper, H, list(sc_ops), list(c_ops), heterodyne)

def make_integrator(H=None, sc_ops=None, c_ops=(), issuper=False, options=None):
    rhs = make_rhs(H, sc_ops, c_ops, issuper)
    integ = RouchonSODE(rhs, {} if options is None else options)
    return (integ, rhs)

def ket_data(vec):
    return Qobj(np.asarray(vec, dtype=complex).reshape(-1, 1), dims=[[2], [1]]).to('CSR').data

def rho_data(mat):
    return qutip.stack_columns(Qobj(np.asarray(mat, dtype=complex), dims=[[2], [2]]).to('CSR').data)

def plain_rho(mat):
    return Qobj(np.asarray(mat, dtype=complex), dims=[[2], [2]])

class _StubRHS:
    """Minimal duck-typed RHS used to trigger the Liouvillian guard."""

    def __init__(self, H, sc_ops=(), c_ops=(), issuper=False):
        self.H = H
        self.sc_ops = list(sc_ops)
        self.c_ops = list(c_ops)
        self.issuper = issuper

    def _register_feedback(self, wiener):
        pass

class _RecordingRHS:
    """Wraps a real RHS and records feedback registration."""

    def __init__(self, inner):
        self.inner = inner
        self.feedback = []

    @property
    def H(self):
        return self.inner.H

    @property
    def sc_ops(self):
        return self.inner.sc_ops

    @property
    def c_ops(self):
        return self.inner.c_ops

    @property
    def issuper(self):
        return self.inner.issuper

    def _register_feedback(self, wiener):
        self.feedback.append(wiener)

def manual_ops(H, sc_ops, c_ops):
    """Independent numpy evaluation of the operators built in ``_make_operators``."""
    Hm = H.full()
    scm = [s.full() for s in sc_ops]
    cm = [c.full() for c in c_ops]
    M = -1j * Hm
    for c in cm:
        M = M - 0.5 * c.conj().T @ c
    for s in scm:
        M = M - 0.5 * s.conj().T @ s
    cpcd = [s + s.conj().T for s in scm]
    scc = [[scm[i] @ scm[j] for i in range(j + 1)] for j in range(len(scm))]
    return (M, cpcd, scc)

def manual_closed_step(psi, M, scm, cpcd, scc, dt, dW):
    dy = [(psi.conj().T @ cpcd[i] @ psi).item() * dt + dW[i] for i in range(len(scm))]
    tmp = psi + dt * (M @ psi)
    for i in range(len(scm)):
        tmp = tmp + dy[i] * (scm[i] @ psi)
        tmp = tmp + (dy[i] ** 2 - dt) / 2 * (scc[i][i] @ psi)
        for j in range(i):
            tmp = tmp + dy[i] * dy[j] * (scc[i][j] @ psi)
    return tmp / np.linalg.norm(tmp)

def manual_open_step(rho, M, scm, cm, cpcd, scc, dt, dW):
    dy = [np.trace(rho @ cpcd[i]) * dt + dW[i] for i in range(len(scm))]
    tmp = rho + dt * (M @ rho)
    for i in range(len(scm)):
        tmp = tmp + dy[i] * (scm[i] @ rho)
        tmp = tmp + (dy[i] ** 2 - dt) / 2 * (scc[i][i] @ rho)
        for j in range(i):
            tmp = tmp + dy[i] * dy[j] * (scc[i][j] @ rho)
    out = tmp + dt * (tmp @ M.conj().T)
    for i in range(len(scm)):
        out = out + dy[i] * (tmp @ scm[i].conj().T)
        out = out + (dy[i] ** 2 - dt) / 2 * (tmp @ scc[i][i].conj().T)
        for j in range(i):
            out = out + dy[i] * dy[j] * (tmp @ scc[i][j].conj().T)
    for c in cm:
        t2 = c @ rho
        out = out + dt * (t2 @ c.conj().T)
    return out / np.trace(out)

def test_all_exports_only_rouchon_s0_1():
    assert rouchon_module.__all__ == ['RouchonSODE']

def test_rouchon_is_sintegrator_subclass_s0_2():
    assert issubclass(RouchonSODE, SIntegrator)

def test_registered_with_stochastic_solver_s0_3():
    assert 'rouchon' in StochasticSolver.avail_integrators()
    assert StochasticSolver.avail_integrators()['rouchon'] is RouchonSODE

def test_integrator_options_defaults_s0_4():
    assert RouchonSODE.integrator_options == {'dt': 0.0001, 'tol': 1e-07}

def test_init_stores_rhs_and_default_options_s0_5():
    integ, rhs = make_integrator()
    assert integ.rhs is rhs
    assert integ.H is rhs.H
    assert integ._issuper is False
    assert integ.options == {'dt': 0.0001, 'tol': 1e-07}
    assert integ.options is not RouchonSODE.integrator_options

def test_init_accepts_custom_options_s0_6():
    integ, _ = make_integrator(options={'dt': 0.02, 'tol': 1e-05})
    assert integ.options['dt'] == 0.02
    assert integ.options['tol'] == 1e-05

def test_class_options_not_mutated_by_instance_s0_7():
    _ = make_integrator(options={'dt': 0.5})
    assert RouchonSODE.integrator_options == {'dt': 0.0001, 'tol': 1e-07}

def test_make_operators_stores_issuper_and_collapse_count_s0_8():
    sc = [sigmaz() * 0.1, sigmam() * 0.2, sigmax() * 0.05]
    integ, _ = make_integrator(sc_ops=sc)
    assert integ._issuper is False
    assert integ.num_collapses == 3
    assert len(integ.cpcds) == 3
    assert len(integ.scc) == 3

def test_cpcds_equal_op_plus_dag_s0_9():
    H = sigmax() * 0.3
    sc = [sigmam() * 0.4, sigmaz() * 0.2]
    integ, _ = make_integrator(H=H, sc_ops=sc)
    for k, op in enumerate(sc):
        expected = (op + op.dag()).full()
        got = integ.cpcds[k](0.0).full()
        assert np.allclose(got, expected)

def test_M_matches_independent_formula_s0_10():
    H = sigmax() * 0.7 + sigmaz() * 0.3
    sc = [sigmam() * 0.4, sigmaz() * 0.2]
    cops = [sigmam() * 0.15]
    integ, _ = make_integrator(H=H, sc_ops=sc, c_ops=cops)
    M_expected, _, _ = manual_ops(H, sc, cops)
    assert np.allclose(integ.M(0.0).full(), M_expected)

def test_scc_triangular_structure_and_values_s0_11():
    H = sigmax() * 0.2
    sc = [sigmam() * 0.4, sigmaz() * 0.2, sigmax() * 0.1]
    integ, _ = make_integrator(H=H, sc_ops=sc)
    scm = [s.full() for s in sc]
    assert [len(row) for row in integ.scc] == [1, 2, 3]
    for j in range(len(sc)):
        for i in range(j + 1):
            expected = scm[i] @ scm[j]
            assert np.allclose(integ.scc[j][i](0.0).full(), expected)

def test_zero_collapse_operators_s0_12():
    H = sigmax() * 0.5
    integ, _ = make_integrator(H=H, sc_ops=[])
    assert integ.num_collapses == 0
    assert integ.cpcds == []
    assert integ.scc == []
    M_expected, _, _ = manual_ops(H, [], [])
    assert np.allclose(integ.M(0.0).full(), M_expected)

def test_premade_liouvillian_raises_type_error_s0_13():
    H = spre(sigmax())
    assert H.issuper
    rhs = _StubRHS(H, [sigmaz()])
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {})

def test_set_state_sets_time_state_and_flag_s0_14():
    integ, _ = make_integrator()
    state = ket_data([1.0, 0.0])
    rng = np.random.default_rng(0)
    integ.set_state(0.25, state, rng)
    assert integ.t == 0.25
    assert integ.state is state
    assert integ._is_set is True

def test_set_state_creates_wiener_from_numpy_generator_s0_15():
    integ, _ = make_integrator()
    rng = np.random.default_rng(1)
    integ.set_state(0.0, ket_data([1.0, 0.0]), rng)
    assert isinstance(integ.wiener, Wiener)

def test_set_state_keeps_wiener_instance_identity_s0_16():
    integ, _ = make_integrator()
    wiener = Wiener(0.0, DEFAULT_DT, np.random.default_rng(2), (1, 1))
    integ.set_state(0.0, ket_data([1.0, 0.0]), wiener)
    assert integ.wiener is wiener

def test_set_state_registers_feedback_with_rhs_s0_17():
    rhs = _RecordingRHS(make_rhs())
    integ = RouchonSODE(rhs, {})
    rng = np.random.default_rng(3)
    integ.set_state(0.0, ket_data([1.0, 0.0]), rng)
    assert rhs.feedback == [integ.wiener]
    assert isinstance(rhs.feedback[0], Wiener)

def test_set_state_temporary_shapes_closed_system_s0_18():
    integ, _ = make_integrator(issuper=False)
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(4))
    assert integ._tmp.shape == (2, 1)
    assert integ._out.shape == (2, 1)

def test_set_state_temporary_shapes_open_system_s0_19():
    integ, _ = make_integrator(issuper=True, c_ops=[sigmam() * 0.1])
    integ.set_state(0.0, rho_data([[1.0, 0.0], [0.0, 0.0]]), np.random.default_rng(4))
    assert integ._tmp.shape == (2, 2)
    assert integ._out.shape == (2, 2)

def test_set_state_rebuilds_operators_on_rhs_change_s0_20():
    integ, _ = make_integrator(sc_ops=[sigmaz()])
    assert integ.num_collapses == 1
    integ.rhs = make_rhs(sc_ops=[sigmaz(), sigmax()])
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    assert integ.num_collapses == 2

def test_wiener_num_collapse_dependent_shape_s0_21():
    integ, _ = make_integrator(sc_ops=[sigmaz(), sigmax(), sigmam()])
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    dW = integ.wiener.dW(0.0, 2)
    assert dW.shape == (2, 1, 3)

def test_integrate_negative_time_raises_s0_22():
    integ, _ = make_integrator()
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    with pytest.raises(ValueError, match='increasing times'):
        integ.integrate(-0.001)

def test_integrate_under_minimum_step_warns_and_skips_s0_23():
    integ, _ = make_integrator()
    state = ket_data([1.0, 0.0])
    integ.set_state(0.0, state, np.random.default_rng(0))
    with pytest.warns(RuntimeWarning, match='Step under minimum step'):
        t_out, state_out, dW = integ.integrate(0.4 * integ.options['dt'])
    assert t_out == 0.0
    assert state_out is state
    assert integ.t == 0.0
    assert dW.shape == (1,)
    assert np.all(dW == 0)

def test_integrate_exactly_half_step_does_not_advance_or_warn_s0_24():
    integ, _ = make_integrator()
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        t_out, state_out, dW = integ.integrate(0.5 * integ.options['dt'])
    assert t_out == 0.0
    assert integ.t == 0.0
    assert dW.shape == (1,)
    assert np.all(dW == 0)

def test_integrate_advances_by_whole_steps_s0_25():
    integ, _ = make_integrator()
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    dt = integ.options['dt']
    t_out, _, _ = integ.integrate(3.4 * dt)
    assert t_out == pytest.approx(3 * dt, rel=0, abs=1e-15)
    assert integ.t == pytest.approx(3 * dt, rel=0, abs=1e-15)

def test_integrate_rounds_partial_step_upward_s0_26():
    integ, _ = make_integrator()
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    dt = integ.options['dt']
    t_out, _, _ = integ.integrate(3.6 * dt)
    assert t_out == pytest.approx(4 * dt, rel=0, abs=1e-15)

def test_integrate_returns_sum_of_noise_shape_s0_27():
    integ, _ = make_integrator(sc_ops=[sigmaz(), sigmax()])
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(7))
    _, _, dW = integ.integrate(10 * DEFAULT_DT)
    assert dW.shape == (2,)

def test_integrate_zero_collapse_returns_empty_noise_s0_28():
    integ, _ = make_integrator(sc_ops=[])
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    _, state, dW = integ.integrate(5 * DEFAULT_DT)
    assert dW.shape == (0,)
    vec = np.asarray(state.to_array()).reshape(-1)
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-12)

def test_integrate_copy_true_returns_independent_state_s0_29():
    integ, _ = make_integrator()
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    _, out, _ = integ.integrate(5 * DEFAULT_DT, copy=True)
    assert out is not integ.state
    assert np.allclose(out.to_array(), integ.state.to_array())

def test_integrate_copy_false_returns_internal_state_s0_30():
    integ, _ = make_integrator()
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    _, out, _ = integ.integrate(5 * DEFAULT_DT, copy=False)
    assert out is integ.state

def test_integrate_closed_state_stays_normalized_s0_31():
    integ, _ = make_integrator(sc_ops=[sigmaz() * 0.3])
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(11))
    _, state, _ = integ.integrate(20 * DEFAULT_DT)
    vec = np.asarray(state.to_array()).reshape(-1)
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-12)

def test_integrate_open_state_trace_and_positivity_s0_32():
    integ, _ = make_integrator(H=sigmax() * 0.7, sc_ops=[sigmam() * 0.3, sigmaz() * 0.2], c_ops=[sigmam() * 0.1], issuper=True)
    integ.set_state(0.0, rho_data([[0.6, 0.1j], [-0.1j, 0.4]]), np.random.default_rng(13))
    _, state, _ = integ.integrate(50 * DEFAULT_DT)
    rho = qutip.Qobj(qutip.unstack_columns(state), dims=[[2], [2]])
    assert rho.tr() == pytest.approx(1.0, abs=1e-12)
    assert rho.isherm
    assert np.all(rho.eigenenergies() > -1e-12)

def test_integrate_is_deterministic_for_fixed_seed_s0_33():

    def run(seed):
        integ, _ = make_integrator(sc_ops=[sigmaz() * 0.25, sigmax() * 0.1])
        integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(seed))
        _, state, dW = integ.integrate(15 * DEFAULT_DT)
        return (np.asarray(state.to_array()), dW)
    a_state, a_dW = run(1234)
    b_state, b_dW = run(1234)
    assert np.array_equal(a_state, b_state)
    assert np.array_equal(a_dW, b_dW)
    c_state, _ = run(4321)
    assert not np.array_equal(a_state, c_state)

def test_integrate_successive_calls_advance_time_s0_34():
    integ, _ = make_integrator()
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    t1, _, _ = integ.integrate(4 * DEFAULT_DT)
    t2, _, _ = integ.integrate(10 * DEFAULT_DT)
    assert t1 == pytest.approx(4 * DEFAULT_DT)
    assert t2 == pytest.approx(10 * DEFAULT_DT)

def test_integrate_super_round_trip_preserves_dimensions_s0_35():
    integ, _ = make_integrator(issuper=True, c_ops=[sigmam() * 0.1])
    integ.set_state(0.0, rho_data([[1.0, 0.0], [0.0, 0.0]]), np.random.default_rng(0))
    _, state, _ = integ.integrate(3 * DEFAULT_DT)
    rho = qutip.Qobj(qutip.unstack_columns(state), dims=[[2], [2]])
    assert rho.dims == [[2], [2]]
    assert rho.tr() == pytest.approx(1.0, abs=1e-12)

def test_step_closed_matches_manual_reference_s0_36():
    H = sigmax() * 0.7 + sigmaz() * 0.3
    sc = [sigmam() * 0.4, sigmaz() * 0.2]
    integ, _ = make_integrator(H=H, sc_ops=sc)
    psi = np.array([0.8, 0.6j]).reshape(-1, 1)
    integ.set_state(0.0, ket_data([0.8, 0.6j]), np.random.default_rng(0))
    M, cpcd, scc = manual_ops(H, sc, [])
    scm = [s.full() for s in sc]
    dt = DEFAULT_DT
    dW = np.array([0.003, -0.002])
    expected = manual_closed_step(psi, M, scm, cpcd, scc, dt, dW)
    got = np.asarray(integ._step(0.0, ket_data([0.8, 0.6j]), dt, dW).to_array())
    assert np.allclose(got, expected, atol=1e-14)

def test_step_open_matches_manual_reference_s0_37():
    H = sigmax() * 0.7 + sigmaz() * 0.3
    sc = [sigmam() * 0.4, sigmaz() * 0.2]
    cops = [sigmam() * 0.15]
    integ, _ = make_integrator(H=H, sc_ops=sc, c_ops=cops, issuper=True)
    rho = np.array([[0.6, 0.1j], [-0.1j, 0.4]])
    integ.set_state(0.0, rho_data(rho), np.random.default_rng(0))
    M, cpcd, scc = manual_ops(H, sc, cops)
    scm = [s.full() for s in sc]
    cm = [c.full() for c in cops]
    dt = DEFAULT_DT
    dW = np.array([0.003, -0.002])
    expected = manual_open_step(rho, M, scm, cm, cpcd, scc, dt, dW)
    got = np.asarray(integ._step(0.0, plain_rho(rho).to('CSR').data, dt, dW).to_array())
    assert np.allclose(got, expected, atol=1e-14)

def test_step_zero_collapse_closed_matches_manual_reference_s0_38():
    H = sigmax() * 0.5 + sigmay() * 0.1
    integ, _ = make_integrator(H=H, sc_ops=[])
    psi = np.array([1.0, 0.0]).reshape(-1, 1)
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    M, cpcd, scc = manual_ops(H, [], [])
    dt = DEFAULT_DT
    expected = manual_closed_step(psi, M, [], cpcd, scc, dt, np.array([]))
    got = np.asarray(integ._step(0.0, ket_data([1.0, 0.0]), dt, np.array([])).to_array())
    assert np.allclose(got, expected, atol=1e-14)

def test_step_closed_returns_unit_norm_for_random_noise_s0_39():
    integ, _ = make_integrator(sc_ops=[sigmaz() * 0.3, sigmax() * 0.1])
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    for dW in ([0.01, -0.02], [-0.05, 0.03], [0.0, 0.0]):
        out = integ._step(0.0, ket_data([1.0, 0.0]), DEFAULT_DT, np.asarray(dW))
        vec = np.asarray(out.to_array()).reshape(-1)
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-12)

def test_step_open_returns_unit_trace_and_positive_s0_40():
    integ, _ = make_integrator(sc_ops=[sigmam() * 0.3], c_ops=[sigmam() * 0.1], issuper=True)
    rho0 = plain_rho(np.array([[0.5, 0.2], [0.2, 0.5]]) / 1.0)
    integ.set_state(0.0, rho_data([[0.5, 0.2], [0.2, 0.5]]), np.random.default_rng(0))
    for dW in ([0.01], [-0.05], [0.0]):
        out = integ._step(0.0, rho0.to('CSR').data, DEFAULT_DT, np.asarray(dW))
        rho = qutip.Qobj(out, dims=[[2], [2]])
        assert rho.tr() == pytest.approx(1.0, abs=1e-12)
        assert np.all(rho.eigenenergies() > -1e-12)

def test_reset_hard_raises_not_implemented_s0_41():
    integ, _ = make_integrator()
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    with pytest.raises(NotImplementedError, match='not supported'):
        integ.reset(hard=True)

def test_reset_hard_raises_even_when_unset_s0_42():
    integ, _ = make_integrator()
    assert integ._is_set is False
    with pytest.raises(NotImplementedError):
        integ.reset(hard=True)

def test_reset_soft_when_unset_is_noop_s0_43():
    integ, _ = make_integrator()
    integ.reset()
    assert integ._is_set is False

def test_reset_soft_reinitializes_state_s0_44():
    integ, _ = make_integrator()
    wiener = Wiener(0.0, DEFAULT_DT, np.random.default_rng(0), (1, 1))
    state = ket_data([1.0, 0.0])
    integ.set_state(0.0, state, wiener)
    integ.integrate(4 * DEFAULT_DT)
    t_before = integ.t
    integ.reset()
    assert integ._is_set is True
    assert integ.t == t_before
    assert integ.wiener is wiener
    assert integ.num_collapses == 1

def test_options_setter_merges_defaults_s0_45():
    integ, _ = make_integrator()
    integ.options = {'dt': 0.02}
    assert integ.options['dt'] == 0.02
    assert integ.options['tol'] == 1e-07

def test_options_setter_ignores_unknown_keys_s0_46():
    integ, _ = make_integrator()
    integ.options = {'unknown': 42}
    assert integ.options == {'dt': 0.0001, 'tol': 1e-07}
    assert 'unknown' not in integ.options

def test_options_are_per_instance_s0_47():
    a, _ = make_integrator(options={'dt': 0.01})
    b, _ = make_integrator()
    a.options = {'dt': 0.02}
    assert b.options['dt'] == 0.0001
    assert a.options['dt'] == 0.02

def test_options_property_returns_internal_dict_s0_48():
    integ, _ = make_integrator()
    assert integ.options is integ._options

def test_solver_runs_with_rouchon_method_closed_system_s0_49():
    H = sigmax() * 0.5
    solver = StochasticSolver(H, [sigmaz() * 0.1], heterodyne=False, options={'store_states': True, 'method': 'rouchon', 'dt': DEFAULT_DT})
    result = solver.run(basis(2, 0), tlist=[0.0, 5 * DEFAULT_DT], ntraj=2, seeds=1)
    assert len(result.states) >= 1
    for state in result.states:
        assert state.norm() == pytest.approx(1.0, abs=1e-10)

def test_integrator_options_has_exactly_dt_and_tol_s0_50():
    assert set(RouchonSODE.integrator_options) == {'dt', 'tol'}

def test_options_setter_updates_only_requested_key_s0_51():
    integ, _ = make_integrator()
    integ.options = {'tol': 0.001}
    assert integ.options['tol'] == 0.001
    assert integ.options['dt'] == 0.0001

def test_get_state_returns_triple_with_identities_s0_52():
    integ, _ = make_integrator()
    wiener = Wiener(0.0, DEFAULT_DT, np.random.default_rng(0), (1, 1))
    state = ket_data([1.0, 0.0])
    integ.set_state(0.5, state, wiener)
    t, out_state, out_wiener = integ.get_state(copy=False)
    assert t == 0.5
    assert out_state is state
    assert out_wiener is wiener

def test_get_state_copy_flag_s0_53():
    integ, _ = make_integrator()
    state = ket_data([1.0, 0.0])
    integ.set_state(0.0, state, np.random.default_rng(0))
    copied = integ.get_state(copy=True)[1]
    same = integ.get_state(copy=False)[1]
    assert copied is not state
    assert same is state

def test_integrate_returns_exact_noise_sum_with_supplied_wiener_s0_54():
    integ, _ = make_integrator(sc_ops=[sigmaz() * 0.1, sigmax() * 0.05])
    wiener = Wiener(0.0, DEFAULT_DT, np.random.default_rng(9), (1, 2))
    expected = wiener.dW(0.0, 5)[:, 0, :].sum(axis=0)
    integ.set_state(0.0, ket_data([1.0, 0.0]), wiener)
    _, _, dW = integ.integrate(5 * DEFAULT_DT)
    assert np.allclose(dW, expected)

def test_integrate_skipped_step_does_not_consume_noise_s0_55():
    integ, _ = make_integrator()
    wiener = Wiener(0.0, DEFAULT_DT, np.random.default_rng(9), (1, 1))
    integ.set_state(0.0, ket_data([1.0, 0.0]), wiener)
    expected = wiener.dW(0.0, 3)[:, 0, :].sum(axis=0)
    with pytest.warns(RuntimeWarning):
        integ.integrate(0.4 * DEFAULT_DT)
    _, _, dW = integ.integrate(3 * DEFAULT_DT)
    assert np.allclose(dW, expected)

def test_integrate_open_copy_false_returns_internal_stacked_state_s0_56():
    integ, _ = make_integrator(issuper=True, c_ops=[sigmam() * 0.1])
    integ.set_state(0.0, rho_data([[1.0, 0.0], [0.0, 0.0]]), np.random.default_rng(0))
    _, out, _ = integ.integrate(3 * DEFAULT_DT, copy=False)
    assert out is integ.state
    assert out.shape == (4, 1)

def test_step_open_zero_collapse_with_c_ops_is_valid_state_s0_57():
    integ, _ = make_integrator(sc_ops=[], c_ops=[sigmam() * 0.2], issuper=True)
    rho = plain_rho(np.array([[0.7, 0.0], [0.0, 0.3]]))
    integ.set_state(0.0, rho_data([[0.7, 0.0], [0.0, 0.3]]), np.random.default_rng(0))
    out = integ._step(0.0, rho.to('CSR').data, DEFAULT_DT, np.array([]))
    out_rho = qutip.Qobj(out, dims=[[2], [2]])
    assert out_rho.tr() == pytest.approx(1.0, abs=1e-12)
    assert np.all(out_rho.eigenenergies() > -1e-12)

def test_reset_preserves_current_state_values_s0_58():
    integ, _ = make_integrator(sc_ops=[sigmaz() * 0.2])
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(3))
    _, state, _ = integ.integrate(6 * DEFAULT_DT)
    before = np.asarray(state.to_array()).copy()
    integ.reset()
    after = np.asarray(integ.state.to_array())
    assert np.array_equal(before, after)

def test_step_is_pure_function_of_inputs_s0_59():
    integ, _ = make_integrator(sc_ops=[sigmaz() * 0.3])
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    dW = np.array([0.02])
    first = np.asarray(integ._step(0.0, ket_data([1.0, 0.0]), DEFAULT_DT, dW).to_array())
    second = np.asarray(integ._step(0.0, ket_data([1.0, 0.0]), DEFAULT_DT, dW).to_array())
    assert np.array_equal(first, second)

def test_integrate_partial_step_between_half_and_full_rounds_up_s0_60():
    integ, _ = make_integrator()
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    dt = integ.options['dt']
    t_out, _, _ = integ.integrate(0.9 * dt)
    assert t_out == pytest.approx(dt, rel=0, abs=1e-15)

def test_integrate_state_type_is_data_s0_61():
    from qutip.core import data as _data
    integ, _ = make_integrator()
    integ.set_state(0.0, ket_data([1.0, 0.0]), np.random.default_rng(0))
    _, state, _ = integ.integrate(2 * DEFAULT_DT)
    assert isinstance(state, _data.Data)

def test_open_system_multistep_positivity_stress_s0_62():
    integ, _ = make_integrator(H=sigmax() * 0.5 + sigmaz() * 0.2, sc_ops=[sigmam() * 0.4, sigmaz() * 0.3], c_ops=[sigmam() * 0.2], issuper=True)
    integ.set_state(0.0, rho_data([[1.0, 0.0], [0.0, 0.0]]), np.random.default_rng(21))
    _, state, _ = integ.integrate(200 * DEFAULT_DT)
    rho = qutip.Qobj(qutip.unstack_columns(state), dims=[[2], [2]])
    assert rho.tr() == pytest.approx(1.0, abs=1e-10)
    assert rho.isherm
    assert np.all(rho.eigenenergies() > -1e-10)

def test_reset_reregisters_feedback_s0_63():
    rhs = _RecordingRHS(make_rhs())
    integ = RouchonSODE(rhs, {})
    wiener = Wiener(0.0, DEFAULT_DT, np.random.default_rng(0), (1, 1))
    integ.set_state(0.0, ket_data([1.0, 0.0]), wiener)
    assert len(rhs.feedback) == 1
    integ.reset()
    assert len(rhs.feedback) == 2
    assert rhs.feedback[-1] is wiener

def test_multiple_collapse_ops_open_with_c_ops_manual_match_s0_64():
    H = sigmax() * 0.4 + sigmay() * 0.2
    sc = [sigmam() * 0.3, sigmaz() * 0.15]
    cops = [sigmam() * 0.2, sigmax() * 0.05]
    integ, _ = make_integrator(H=H, sc_ops=sc, c_ops=cops, issuper=True)
    rho = np.array([[0.4, 0.2 - 0.1j], [0.2 + 0.1j, 0.6]])
    integ.set_state(0.0, rho_data(rho), np.random.default_rng(0))
    M, cpcd, scc = manual_ops(H, sc, cops)
    scm = [s.full() for s in sc]
    cm = [c.full() for c in cops]
    dt = 0.0001
    dW = np.array([0.004, -0.003])
    expected = manual_open_step(rho, M, scm, cm, cpcd, scc, dt, dW)
    got = np.asarray(integ._step(0.0, plain_rho(rho).to('CSR').data, dt, dW).to_array())
    assert np.allclose(got, expected, atol=1e-13)

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, sigmam, sigmax, sigmay, sigmaz, spre
from qutip.solver.sode import SIntegrator
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener
from qutip.solver.stochastic import StochasticSolver, _StochasticRHS
import qutip.solver.sode.rouchon as rouchon_module

def _make_rhs(H, c_ops, sc_ops, seed=42):
    rng = np.random.default_rng(seed)
    return _StochasticRHS(H, sc_ops, c_ops, generator=rng)

def _complex_hamiltonian(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = (A + A.conj().T) / 2
    return Qobj(H)

def _complex_c_ops(d=2, n=1, seed=42):
    rng = np.random.default_rng(seed)
    ops = []
    for _ in range(n):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ops.append(Qobj(A))
    return ops

def _complex_sc_ops(d=2, n=1, seed=42):
    rng = np.random.default_rng(seed)
    ops = []
    for _ in range(n):
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ops.append(Qobj(A))
    return ops

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _complex_ket(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1))

def _to_arr(x):
    if hasattr(x, 'to_array'):
        return x.to_array()
    return np.asarray(x)

def test_qsc_r1_hamiltonian_hermiticity_check_s1_1():
    H = _complex_hamiltonian(2, seed=640)
    np.testing.assert_allclose(H.full(), H.full().conj().T, rtol=1e-12, atol=1e-14)

def test_qsc_r1_rho_hermiticity_check_s1_2():
    rho = _complex_rho(2, seed=650)
    np.testing.assert_allclose(rho.full(), rho.full().conj().T, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.trace(rho.full()), 1.0, rtol=1e-12, atol=1e-14)
