# === Segment 0 ===
import pytest
import qutip
from qutip.solver.mcsolve import MCIntegrator

class _DummyIntegrator:

    def __init__(self):
        self.method = 'dummy'
        self.received_args = None

    def arguments(self, args):
        self.received_args = args

class _DummyOp:

    def __init__(self, issuper=False):
        self.issuper = issuper
        self.received_args = None

    def arguments(self, args):
        self.received_args = args

class _DummySystem:

    def __init__(self, c_ops, n_ops):
        self.c_ops = c_ops
        self.n_ops = n_ops

def test_mcintegrator_arguments_with_args_s0_1():
    dummy_integrator = _DummyIntegrator()
    c_ops = [_DummyOp(), _DummyOp()]
    n_ops = [_DummyOp(), _DummyOp()]
    system = _DummySystem(c_ops, n_ops)
    mc = MCIntegrator(dummy_integrator, system)
    args = {'foo': 1, 'bar': 2}
    mc.arguments(args)
    assert dummy_integrator.received_args == args
    for c_op in c_ops:
        assert c_op.received_args == args
    for n_op in n_ops:
        assert n_op.received_args == args

def test_mcintegrator_arguments_without_args_s0_2():
    dummy_integrator = _DummyIntegrator()
    c_ops = [_DummyOp()]
    n_ops = [_DummyOp()]
    system = _DummySystem(c_ops, n_ops)
    mc = MCIntegrator(dummy_integrator, system)
    mc.arguments(None)
    assert dummy_integrator.received_args is None
    for c_op in c_ops:
        assert c_op.received_args is None
    for n_op in n_ops:
        assert n_op.received_args is None

def test_mcintegrator_arguments_with_empty_dict_s0_3():
    dummy_integrator = _DummyIntegrator()
    c_ops = [_DummyOp()]
    n_ops = [_DummyOp()]
    system = _DummySystem(c_ops, n_ops)
    mc = MCIntegrator(dummy_integrator, system)
    mc.arguments({})
    assert dummy_integrator.received_args is None
    for c_op in c_ops:
        assert c_op.received_args is None
    for n_op in n_ops:
        assert n_op.received_args is None

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip.solver.mcsolve import MCIntegrator, MCSolver

def _make_solver():
    H = qutip.sigmax()
    c_ops = [qutip.sigmam()]
    return MCSolver(H, c_ops)

def _state_data():
    return qutip.basis(2, 0).to('CSR').data

def test_mcintegrator_set_state_no_jump_s1_1():
    solver = _make_solver()
    integrator = solver._integrator
    state0 = _state_data()
    rng = np.random.default_rng(1234)
    integrator.set_state(0.0, state0, rng, no_jump=True)
    assert integrator.collapses == []
    assert integrator._generator is rng
    assert integrator.target_norm == 0.0
    assert integrator._is_set is True

def test_mcintegrator_set_state_with_jump_s1_2():
    solver = _make_solver()
    integrator = solver._integrator
    state0 = _state_data()
    rng = np.random.default_rng(1234)
    integrator.set_state(0.0, state0, rng, no_jump=False, jump_prob_floor=0.25)
    assert integrator.collapses == []
    assert integrator._generator is rng
    assert 0.25 <= integrator.target_norm <= 1.0
    assert integrator._is_set is True

def test_mcintegrator_set_state_default_args_s1_3():
    solver = _make_solver()
    integrator = solver._integrator
    state0 = _state_data()
    rng = np.random.default_rng(42)
    integrator.set_state(0.0, state0, rng)
    assert integrator.collapses == []
    assert integrator._generator is rng
    assert 0.0 <= integrator.target_norm <= 1.0
    assert integrator._is_set is True

def test_mcintegrator_set_state_resets_collapses_s1_4():
    solver = _make_solver()
    integrator = solver._integrator
    state0 = _state_data()
    rng = np.random.default_rng(7)
    integrator.set_state(0.0, state0, rng, no_jump=True)
    integrator.collapses.append((0.5, 0))
    assert len(integrator.collapses) == 1
    integrator.set_state(0.0, state0, rng, no_jump=True)
    assert integrator.collapses == []

# === Segment 2 ===
import pytest
from qutip.solver.mcsolve import MCSolver
from qutip.solver.solver_base import Solver

def test_mcsolver_avail_integrators_when_cls_is_solver_s2_1(monkeypatch):
    sentinel = {'__sentinel_integrator__': object()}
    monkeypatch.setattr(Solver, '_avail_integrators', sentinel, raising=False)
    result = MCSolver.avail_integrators.__func__(Solver)
    assert result == sentinel
    assert result is not sentinel

def test_mcsolver_avail_integrators_when_cls_is_mcsolver_s2_2(monkeypatch):
    solver_integrators = {'solver_only': object()}
    mc_integrators = {'mc_only': object()}
    monkeypatch.setattr(Solver, '_avail_integrators', solver_integrators, raising=False)
    monkeypatch.setattr(MCSolver, '_avail_integrators', mc_integrators, raising=False)
    result = MCSolver.avail_integrators()
    assert 'solver_only' in result
    assert 'mc_only' in result
    assert result['solver_only'] is solver_integrators['solver_only']
    assert result['mc_only'] is mc_integrators['mc_only']

# === Segment 3 ===
import pytest
from qutip.solver.mcsolve import MCSolver
from qutip.solver._feedback import _QobjFeedback, _DataFeedback

def test_state_feedback_raw_data_true_returns_data_feedback_s3_1():
    fb = MCSolver.StateFeedback(raw_data=True)
    assert isinstance(fb, _DataFeedback)
    assert not isinstance(fb, _QobjFeedback)

def test_state_feedback_raw_data_false_returns_qobj_feedback_s3_2():
    fb = MCSolver.StateFeedback(raw_data=False)
    assert isinstance(fb, _QobjFeedback)
    assert not isinstance(fb, _DataFeedback)

def test_state_feedback_default_raw_data_returns_qobj_feedback_s3_3():
    fb = MCSolver.StateFeedback()
    assert isinstance(fb, _QobjFeedback)

def test_state_feedback_raw_data_true_with_default_s3_4():
    sentinel = object()
    fb = MCSolver.StateFeedback(default=sentinel, raw_data=True)
    assert isinstance(fb, _DataFeedback)
    assert fb.default is sentinel

def test_state_feedback_raw_data_false_with_default_s3_5():
    sentinel = object()
    fb = MCSolver.StateFeedback(default=sentinel, raw_data=False)
    assert isinstance(fb, _QobjFeedback)
    assert fb.default is sentinel

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip.solver.mcsolve import MCIntegrator, MCSolver

def test_mcintegrator_run_yields_integrate_results_s4_1(monkeypatch):
    """Execute lines 304-305: MCIntegrator.run iterates over tlist[1:] and yields integrate."""
    H = qutip.Qobj([[0, 1], [1, 0]])
    c_ops = [qutip.Qobj([[0, 1], [0, 0]])]
    solver = MCSolver(H, c_ops, options={'method': 'vern7', 'norm_steps': 25})
    integrator = solver._integrator
    assert isinstance(integrator, MCIntegrator)
    psi0 = qutip.basis(2, 0)
    tlist = [0.0, 0.1, 0.2, 0.3]
    rng = np.random.default_rng(1234)
    integrator.set_state(0.0, psi0.to('CSR').data, rng)
    calls = []
    original_integrate = integrator.integrate

    def spy_integrate(t, copy=False):
        calls.append((t, copy))
        return original_integrate(t, copy=copy)
    monkeypatch.setattr(integrator, 'integrate', spy_integrate)
    results = list(integrator.run(tlist))
    assert len(results) == len(tlist) - 1
    assert calls == [(0.1, False), (0.2, False), (0.3, False)]
    for (t, state), expected_t in zip(results, tlist[1:]):
        assert t == pytest.approx(expected_t)
        assert state is not None
    t_final, _ = integrator._integrator.get_state(copy=False)
    assert t_final == pytest.approx(tlist[-1])

def test_mcintegrator_run_single_element_tlist_yields_nothing_s4_2(monkeypatch):
    """Branch: tlist[1:] is empty, so run yields nothing (loop body not entered)."""
    H = qutip.Qobj([[0, 1], [1, 0]])
    c_ops = [qutip.Qobj([[0, 1], [0, 0]])]
    solver = MCSolver(H, c_ops, options={'method': 'vern7'})
    integrator = solver._integrator
    psi0 = qutip.basis(2, 0)
    rng = np.random.default_rng(42)
    integrator.set_state(0.0, psi0.to('CSR').data, rng)
    called = []
    monkeypatch.setattr(integrator, 'integrate', lambda t, copy=False: called.append(t) or (t, None))
    results = list(integrator.run([0.0]))
    assert results == []
    assert called == []

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip.solver.mcsolve import MCSolver, MCIntegrator

def _make_solver_s5():
    H = qutip.sigmax()
    c_ops = [qutip.sigmam()]
    return MCSolver(H, c_ops, options={'method': 'vern7'})

def test_mcintegrator_get_state_returns_generator_s5_1():
    """Execute line 283: MCIntegrator.get_state returns (*state, generator)."""
    solver = _make_solver_s5()
    integrator = solver._integrator
    assert isinstance(integrator, MCIntegrator)
    psi0 = qutip.basis(2, 0)
    tlist = np.linspace(0, 1, 5)
    solver.run(psi0, tlist, ntraj=1)
    result = integrator.get_state(copy=True)
    assert isinstance(result, tuple)
    assert len(result) == 3
    t, state, generator = result
    assert isinstance(t, (float, np.floating))
    assert state is not None
    assert generator is not None
    result_nocopy = integrator.get_state(copy=False)
    assert len(result_nocopy) == 3
    assert result_nocopy[2] is generator

def test_mcintegrator_get_state_after_set_state_s5_2():
    """Execute line 283 via set_state + get_state round-trip."""
    solver = _make_solver_s5()
    integrator = solver._integrator
    psi0 = qutip.basis(2, 0)
    rng = np.random.default_rng(42)
    data0 = psi0.data
    integrator.set_state(0.0, data0, rng)
    t, state, generator = integrator.get_state(copy=True)
    assert t == 0.0
    assert generator is rng
    assert state is not None
    assert np.allclose(state.to_array(), psi0.full())

def test_mcintegrator_get_state_after_integrate_s5_3():
    """Execute line 283 after integrating a step."""
    solver = _make_solver_s5()
    integrator = solver._integrator
    psi0 = qutip.basis(2, 0)
    rng = np.random.default_rng(123)
    data0 = psi0.data
    integrator.set_state(0.0, data0, rng)
    t, state = integrator.integrate(0.5, copy=False)
    assert t == pytest.approx(0.5, abs=1e-06)
    t2, state2, generator = integrator.get_state(copy=True)
    assert t2 == pytest.approx(0.5, abs=1e-06)
    assert generator is rng
    assert state2 is not None
