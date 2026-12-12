# === Segment 0 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

class _FakeOp:
    """Minimal operator-like object supporting the operations used by
    RouchonSODE._make_operators and set_state."""

    def __init__(self, data, issuper=False):
        self.data = data
        self.issuper = issuper

    def __call__(self, t):
        return self

    def __add__(self, other):
        return _FakeOp(self.data + other.data)

    def __radd__(self, other):
        if other == 0:
            return self
        return _FakeOp(other.data + self.data)

    def __sub__(self, other):
        return _FakeOp(self.data - other.data)

    def __rsub__(self, other):
        return _FakeOp(other.data - self.data)

    def __neg__(self):
        return _FakeOp(-self.data)

    def __mul__(self, other):
        if isinstance(other, _FakeOp):
            return _FakeOp(self.data * other.data)
        return _FakeOp(self.data * other)

    def __rmul__(self, other):
        return _FakeOp(other * self.data)

    def dag(self):
        return _FakeOp(self.data.adjoint())

    def compress(self):
        return None

    def __matmul__(self, other):
        return _FakeOp(self.data @ other.data)

class _FakeRHS:
    """Minimal stochastic RHS used to drive RouchonSODE.set_state."""

    def __init__(self, H, c_ops, sc_ops, issuper):
        self.H = H
        self.c_ops = c_ops
        self.sc_ops = sc_ops
        self.issuper = issuper
        self.registered_feedback = None

    def _register_feedback(self, wiener):
        self.registered_feedback = wiener

def _make_rhs(issuper):
    H_data = _data.create(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex))
    c_data = _data.create(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    sc_data = _data.create(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex))
    H = _FakeOp(H_data, issuper=False)
    c_ops = [_FakeOp(c_data)]
    sc_ops = [_FakeOp(sc_data)]
    return _FakeRHS(H, c_ops, sc_ops, issuper)

def _make_solver(issuper):
    rhs = _make_rhs(issuper)
    solver = RouchonSODE(rhs, {'dt': 0.001, 'tol': 1e-07})
    return (solver, rhs)

def test_set_state_with_wiener_instance_s0_1():
    """Cover the branch where generator is already a Wiener instance."""
    solver, rhs = _make_solver(issuper=False)
    state0 = _data.create(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    rng = np.random.default_rng(1234)
    wiener = Wiener(0.0, solver.options['dt'], rng, (1, solver.num_collapses))
    solver.set_state(0.0, state0, wiener)
    assert solver.t == 0.0
    assert solver.state is state0
    assert solver.wiener is wiener
    assert rhs.registered_feedback is wiener
    assert solver._is_set is True
    assert solver._tmp.shape == state0.shape
    assert solver._out.shape == state0.shape

def test_set_state_with_raw_generator_non_super_s0_2():
    """Cover the else branch (raw generator) and the non-super _tmp/_out path."""
    solver, rhs = _make_solver(issuper=False)
    state0 = _data.create(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    rng = np.random.default_rng(42)
    solver.set_state(0.5, state0, rng)
    assert isinstance(solver.wiener, Wiener)
    assert solver.wiener.generator is rng
    assert solver.wiener.t0 == 0.5
    assert solver.wiener.dt == solver.options['dt']
    assert solver.wiener.shape == (1, solver.num_collapses)
    assert rhs.registered_feedback is solver.wiener
    assert solver._is_set is True
    assert solver._tmp.shape == state0.shape
    assert solver._out.shape == state0.shape

def test_set_state_super_branch_s0_3():
    """Cover the _issuper True branch creating _tmp/_out from unstacked columns."""
    solver, rhs = _make_solver(issuper=True)
    state0 = _data.create(np.array([[1.0], [0.0], [0.0], [0.0]], dtype=complex))
    rng = np.random.default_rng(7)
    solver.set_state(0.0, state0, rng)
    assert solver._is_set is True
    assert isinstance(solver.wiener, Wiener)
    assert solver._tmp.shape == (2, 2)
    assert solver._out.shape == (2, 2)
    assert rhs.registered_feedback is solver.wiener

def test_set_state_super_branch_with_wiener_s0_4():
    """Cover the _issuper True branch combined with a Wiener instance."""
    solver, rhs = _make_solver(issuper=True)
    state0 = _data.create(np.array([[1.0], [0.0], [0.0], [0.0]], dtype=complex))
    rng = np.random.default_rng(99)
    wiener = Wiener(0.0, solver.options['dt'], rng, (1, solver.num_collapses))
    solver.set_state(0.0, state0, wiener)
    assert solver.wiener is wiener
    assert solver._tmp.shape == (2, 2)
    assert solver._out.shape == (2, 2)
    assert rhs.registered_feedback is wiener

# === Segment 1 ===
import numpy as np
import pytest
from qutip.solver.sode.rouchon import RouchonSODE

def _make_rouchon():
    """Build a minimal RouchonSODE instance without a full system."""
    obj = RouchonSODE.__new__(RouchonSODE)
    obj._is_set = False
    return obj

def test_reset_hard_when_set_raises_and_restores_s1_1(monkeypatch):
    """hard=True with _is_set True: get_state called, then NotImplementedError."""
    obj = _make_rouchon()
    obj._is_set = True
    sentinel_state = ('t', 'state0', 'generator')
    get_calls = []
    set_calls = []

    def fake_get_state(copy=True):
        get_calls.append(copy)
        return sentinel_state

    def fake_set_state(*args):
        set_calls.append(args)
    monkeypatch.setattr(obj, 'get_state', fake_get_state)
    monkeypatch.setattr(obj, 'set_state', fake_set_state)
    with pytest.raises(NotImplementedError):
        obj.reset(hard=True)
    assert len(get_calls) == 1
    assert set_calls == []

def test_reset_soft_when_set_restores_state_s1_2(monkeypatch):
    """hard=False with _is_set True: get_state then set_state (lines 194-195, 201-202)."""
    obj = _make_rouchon()
    obj._is_set = True
    sentinel_state = ('t', 'state0', 'generator')
    get_calls = []
    set_calls = []

    def fake_get_state(copy=True):
        get_calls.append(copy)
        return sentinel_state

    def fake_set_state(*args):
        set_calls.append(args)
    monkeypatch.setattr(obj, 'get_state', fake_get_state)
    monkeypatch.setattr(obj, 'set_state', fake_set_state)
    obj.reset(hard=False)
    assert len(get_calls) == 1
    assert set_calls == [sentinel_state]

def test_reset_hard_when_not_set_raises_s1_3(monkeypatch):
    """hard=True with _is_set False: skips get_state, raises NotImplementedError."""
    obj = _make_rouchon()
    obj._is_set = False
    get_calls = []
    set_calls = []

    def fake_get_state(copy=True):
        get_calls.append(copy)
        return ('t', 'state0', 'generator')

    def fake_set_state(*args):
        set_calls.append(args)
    monkeypatch.setattr(obj, 'get_state', fake_get_state)
    monkeypatch.setattr(obj, 'set_state', fake_set_state)
    with pytest.raises(NotImplementedError):
        obj.reset(hard=True)
    assert get_calls == []
    assert set_calls == []

def test_reset_soft_when_not_set_is_noop_s1_4(monkeypatch):
    """hard=False with _is_set False: no get_state, no set_state."""
    obj = _make_rouchon()
    obj._is_set = False
    get_calls = []
    set_calls = []

    def fake_get_state(copy=True):
        get_calls.append(copy)
        return ('t', 'state0', 'generator')

    def fake_set_state(*args):
        set_calls.append(args)
    monkeypatch.setattr(obj, 'get_state', fake_get_state)
    monkeypatch.setattr(obj, 'set_state', fake_set_state)
    obj.reset(hard=False)
    assert get_calls == []
    assert set_calls == []

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip.solver.sode.rouchon import RouchonSODE

class _FakeRHS_s2:
    """Minimal stand-in for a StochasticSystem exposing the attributes
    that RouchonSODE._make_operators reads."""

    def __init__(self, H, sc_ops, c_ops=()):
        self.H = qutip.QobjEvo(H)
        self.issuper = H.issuper
        self.sc_ops = [qutip.QobjEvo(op) for op in sc_ops]
        self.c_ops = [qutip.QobjEvo(op) for op in c_ops]

def test_rouchon_raises_on_premade_liouvillian_s2_1():
    """Line 46: passing a superoperator H must raise TypeError."""
    N = 2
    a = qutip.destroy(N)
    L = qutip.liouvillian(a)
    assert L.issuper
    rhs = _FakeRHS_s2(L, sc_ops=[a])
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {})

def test_rouchon_no_sc_ops_skips_compress_loop_s2_2():
    """Branch 54->56: with no sc_ops, the cpcds loop body never runs."""
    N = 2
    a = qutip.destroy(N)
    H = a.dag() * a
    rhs = _FakeRHS_s2(H, sc_ops=[])
    integrator = RouchonSODE(rhs, {})
    assert integrator.cpcds == []
    assert integrator.num_collapses == 0
    assert integrator.scc == []
    assert integrator.M is not None
    assert integrator._issuper == rhs.issuper

def test_rouchon_with_sc_ops_compresses_cpcds_s2_3():
    """Sanity check: with sc_ops, cpcds are built and compressed."""
    N = 2
    a = qutip.destroy(N)
    H = a.dag() * a
    rhs = _FakeRHS_s2(H, sc_ops=[a])
    integrator = RouchonSODE(rhs, {})
    assert len(integrator.cpcds) == 1
    assert integrator.num_collapses == 1
    assert len(integrator.scc) == 1
    assert integrator.M is not None

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmaz, basis, destroy
from qutip.core import data as _data
from qutip.solver.sode.rouchon import RouchonSODE

def _make_rhs_s3(H, sc_ops, c_ops=(), issuper=False):
    """Build a StochasticSystem-like RHS for the Rouchon integrator."""
    from qutip.solver.stochastic import _StochasticRHS
    return _StochasticRHS(issuper, H, sc_ops, c_ops, False)

def _make_integrator(H, sc_ops, c_ops=(), dt=0.01, issuper=False):
    rhs = _make_rhs_s3(H, sc_ops, c_ops, issuper=issuper)
    integrator = RouchonSODE(rhs, {'dt': dt})
    return integrator

def test_rouchon_integrate_basic_s3_1():
    """Cover the main integrate path (lines 104-133) for a non-super state."""
    H = sigmaz() * 0.5
    sc_ops = [sigmax()]
    integrator = _make_integrator(H, sc_ops, dt=0.01)
    rng = np.random.default_rng(1234)
    state0 = basis(2, 0).data
    integrator.set_state(0.0, state0, rng)
    t_out, state_out, dW_sum = integrator.integrate(0.05)
    assert t_out == pytest.approx(0.05)
    assert state_out.shape == (2, 1)
    assert dW_sum.shape == (1,)
    assert _data.norm.l2(state_out) == pytest.approx(1.0, abs=1e-06)
    assert state_out is not integrator.state

def test_rouchon_integrate_copy_false_s3_2():
    """Cover the copy=False branch (line 131)."""
    H = sigmaz() * 0.5
    sc_ops = [sigmax()]
    integrator = _make_integrator(H, sc_ops, dt=0.01)
    rng = np.random.default_rng(7)
    state0 = basis(2, 0).data
    integrator.set_state(0.0, state0, rng)
    t_out, state_out, dW_sum = integrator.integrate(0.03, copy=False)
    assert t_out == pytest.approx(0.03)
    assert state_out is integrator.state

def test_rouchon_integrate_negative_time_raises_s3_3():
    """Cover the ValueError branch (lines 106-107)."""
    H = sigmaz() * 0.5
    sc_ops = [sigmax()]
    integrator = _make_integrator(H, sc_ops, dt=0.01)
    rng = np.random.default_rng(0)
    integrator.set_state(1.0, basis(2, 0).data, rng)
    with pytest.raises(ValueError, match='increasing times'):
        integrator.integrate(0.5)

def test_rouchon_integrate_step_too_small_warns_s3_4():
    """Cover the warning + early-return branch (lines 108-113)."""
    H = sigmaz() * 0.5
    sc_ops = [sigmax()]
    dt = 0.1
    integrator = _make_integrator(H, sc_ops, dt=dt)
    rng = np.random.default_rng(0)
    integrator.set_state(0.0, basis(2, 0).data, rng)
    with pytest.warns(RuntimeWarning, match='Step under minimum step'):
        t_out, state_out, dW_sum = integrator.integrate(0.01)
    assert t_out == pytest.approx(0.0)
    assert dW_sum.shape == (1,)
    assert np.all(dW_sum == 0)

def test_rouchon_integrate_rounds_up_extra_s3_5():
    """Cover the branch where extra > 0.5*dt rounds N up (lines 117-119)."""
    H = sigmaz() * 0.5
    sc_ops = [sigmax()]
    dt = 0.1
    integrator = _make_integrator(H, sc_ops, dt=dt)
    rng = np.random.default_rng(3)
    integrator.set_state(0.0, basis(2, 0).data, rng)
    t_out, state_out, dW_sum = integrator.integrate(0.16)
    assert t_out == pytest.approx(0.2)
    assert dW_sum.shape == (1,)

def test_rouchon_integrate_super_operator_s3_6():
    """Cover the _issuper branch (lines 122-123, 128-129)."""
    H = sigmaz() * 0.5
    sc_ops = [sigmax()]
    c_ops = [destroy(2)]
    integrator = _make_integrator(H, sc_ops, c_ops=c_ops, dt=0.01, issuper=True)
    assert integrator._issuper is True
    rng = np.random.default_rng(11)
    rho0 = qutip.ket2dm(basis(2, 0))
    state0 = qutip.stack_columns(rho0.data)
    integrator.set_state(0.0, state0, rng)
    t_out, state_out, dW_sum = integrator.integrate(0.05)
    assert t_out == pytest.approx(0.05)
    assert state_out.shape == (4, 1)
    rho = qutip.unstack_columns(state_out)
    assert _data.trace(rho) == pytest.approx(1.0, abs=1e-06)
    assert dW_sum.shape == (1,)

def test_rouchon_integrate_super_operator_copy_false_s3_7():
    """Cover _issuper with copy=False."""
    H = sigmaz() * 0.5
    sc_ops = [sigmax()]
    c_ops = [destroy(2)]
    integrator = _make_integrator(H, sc_ops, c_ops=c_ops, dt=0.01, issuper=True)
    rng = np.random.default_rng(21)
    rho0 = qutip.ket2dm(basis(2, 1))
    state0 = qutip.stack_columns(rho0.data)
    integrator.set_state(0.0, state0, rng)
    t_out, state_out, dW_sum = integrator.integrate(0.03, copy=False)
    assert t_out == pytest.approx(0.03)
    assert state_out is integrator.state
    assert state_out.shape == (4, 1)

def test_rouchon_integrate_multiple_collapse_ops_s3_8():
    """Cover the loop over multiple dW entries (lines 124-127)."""
    H = sigmaz() * 0.5
    sc_ops = [sigmax(), sigmaz()]
    integrator = _make_integrator(H, sc_ops, dt=0.01)
    rng = np.random.default_rng(99)
    integrator.set_state(0.0, basis(2, 0).data, rng)
    t_out, state_out, dW_sum = integrator.integrate(0.05)
    assert t_out == pytest.approx(0.05)
    assert dW_sum.shape == (2,)
    assert _data.norm.l2(state_out) == pytest.approx(1.0, abs=1e-06)
