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
from qutip.solver.mcsolve import MCIntegrator

class _FakeIntegrator:
    """Minimal stand-in for the underlying ODE integrator."""

    def __init__(self):
        self.method = 'fake'
        self.state = None
        self.t = None
        self.set_state_calls = []
        self.reset_calls = []

    def set_state(self, t, state0):
        self.t = t
        self.state = state0
        self.set_state_calls.append((t, state0))

    def get_state(self, copy=True):
        return (self.t, self.state)

    def reset(self, hard=False):
        self.reset_calls.append(hard)

class _FakeSystem:
    """Minimal stand-in for the system object used by MCIntegrator."""

    def __init__(self, c_ops, n_ops):
        self.c_ops = c_ops
        self.n_ops = n_ops
        self.feedback = {}

    def _register_feedback(self, name, value):
        self.feedback[name] = value

def _make_integrator(no_jump=False, jump_prob_floor=0.0, seed=42):
    c_ops = [qutip.destroy(2)]
    n_ops = [qutip.destroy(2).dag() * qutip.destroy(2)]
    system = _FakeSystem(c_ops, n_ops)
    fake = _FakeIntegrator()
    options = {'mc_corr_eps': 1e-10}
    mc = MCIntegrator(fake, system, options=options)
    rng = np.random.default_rng(seed)
    state0 = qutip.basis(2, 0).to('csr')
    mc.set_state(0.0, state0, rng, no_jump=no_jump, jump_prob_floor=jump_prob_floor)
    return (mc, fake, system, rng, state0)

def test_set_state_no_jump_branch_s1_1():
    """Covers lines 271-282 with no_jump=True (target_norm == 0.0)."""
    mc, fake, system, rng, state0 = _make_integrator(no_jump=True)
    assert mc.collapses == []
    assert 'CollapseFeedback' in system.feedback
    assert system.feedback['CollapseFeedback'] is mc.collapses
    assert mc._generator is rng
    assert mc.target_norm == 0.0
    assert fake.set_state_calls == [(0.0, state0)]
    assert fake.t == 0.0
    assert fake.state is state0
    assert mc._is_set is True

def test_set_state_jump_branch_s1_2():
    """Covers lines 271-282 with no_jump=False (random target_norm)."""
    mc, fake, system, rng, state0 = _make_integrator(no_jump=False, jump_prob_floor=0.25, seed=7)
    assert mc.collapses == []
    assert system.feedback['CollapseFeedback'] is mc.collapses
    assert mc._generator is rng
    assert 0.25 <= mc.target_norm < 1.0
    assert fake.set_state_calls == [(0.0, state0)]
    assert mc._is_set is True

def test_set_state_jump_branch_default_floor_s1_3():
    """Covers lines 277-280 with default jump_prob_floor=0.0."""
    mc, fake, system, rng, state0 = _make_integrator(no_jump=False, jump_prob_floor=0.0, seed=123)
    assert 0.0 <= mc.target_norm < 1.0
    assert mc._is_set is True

def test_set_state_resets_collapses_between_calls_s1_4():
    """Calling set_state twice must reset collapses and re-register feedback."""
    mc, fake, system, rng, state0 = _make_integrator(no_jump=True)
    mc.collapses.append((0.5, 0))
    assert len(mc.collapses) == 1
    state1 = qutip.basis(2, 1).to('csr')
    mc.set_state(1.0, state1, rng, no_jump=False, jump_prob_floor=0.1)
    assert mc.collapses == []
    assert system.feedback['CollapseFeedback'] is mc.collapses
    assert fake.set_state_calls[-1] == (1.0, state1)
    assert 0.1 <= mc.target_norm < 1.0
    assert mc._is_set is True

# === Segment 2 ===
import pytest
from qutip.solver.mcsolve import MCSolver
from qutip.solver.solver_base import Solver

def test_mcsolver_avail_integrators_merges_solver_and_cls_s2_1(monkeypatch):
    """Lines 907-909: cls is not Solver, so the merged dict branch runs."""
    monkeypatch.setattr(Solver, '_avail_integrators', {'base_int': object()}, raising=False)
    monkeypatch.setattr(MCSolver, '_avail_integrators', {'mc_int': object()}, raising=False)
    result = MCSolver.avail_integrators()
    assert 'base_int' in result
    assert 'mc_int' in result
    assert result['base_int'] is Solver._avail_integrators['base_int']
    assert result['mc_int'] is MCSolver._avail_integrators['mc_int']
    assert result is not MCSolver._avail_integrators
    assert result is not Solver._avail_integrators

def test_mcsolver_avail_integrators_cls_overrides_base_s2_2(monkeypatch):
    """Merged branch: cls entries take precedence over Solver entries."""
    monkeypatch.setattr(Solver, '_avail_integrators', {'shared': 'base', 'only_base': 1}, raising=False)
    monkeypatch.setattr(MCSolver, '_avail_integrators', {'shared': 'mc', 'only_mc': 2}, raising=False)
    result = MCSolver.avail_integrators()
    assert result == {'shared': 'mc', 'only_base': 1, 'only_mc': 2}

def test_mcsolver_avail_integrators_does_not_mutate_class_attrs_s2_3(monkeypatch):
    """Merged branch must not mutate the underlying class-level dicts."""
    base = {'a': 1}
    mc = {'b': 2}
    monkeypatch.setattr(Solver, '_avail_integrators', base, raising=False)
    monkeypatch.setattr(MCSolver, '_avail_integrators', mc, raising=False)
    result = MCSolver.avail_integrators()
    result['c'] = 3
    assert base == {'a': 1}
    assert mc == {'b': 2}

# === Segment 3 ===
import pytest
import qutip
from qutip.solver.mcsolve import MCSolver
from qutip.solver._feedback import _QobjFeedback, _DataFeedback

def test_statefeedback_raw_data_true_returns_data_feedback_s3_1():
    fb = MCSolver.StateFeedback(raw_data=True)
    assert isinstance(fb, _DataFeedback)
    assert fb.open is False
    assert fb.default is None

def test_statefeedback_raw_data_true_with_open_and_default_s3_2():
    default = qutip.basis(2, 0)
    fb = MCSolver.StateFeedback(default=default, raw_data=True, open=True)
    assert isinstance(fb, _DataFeedback)
    assert fb.open is True
    assert fb.default is default

def test_statefeedback_raw_data_false_returns_qobj_feedback_s3_3():
    fb = MCSolver.StateFeedback(raw_data=False)
    assert isinstance(fb, _QobjFeedback)
    assert fb.open is False
    assert fb.default is None

def test_statefeedback_default_returns_qobj_feedback_s3_4():
    default = qutip.basis(2, 0)
    fb = MCSolver.StateFeedback(default=default, open=True)
    assert isinstance(fb, _QobjFeedback)
    assert fb.open is True
    assert fb.default is default
