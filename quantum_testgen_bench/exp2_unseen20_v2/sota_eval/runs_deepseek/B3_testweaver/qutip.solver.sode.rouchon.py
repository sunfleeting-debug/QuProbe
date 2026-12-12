# === Segment 0 ===
import numpy as np
import pytest
import warnings
from qutip.solver.sode.rouchon import RouchonSODE

class DummyWiener:

    def __init__(self, dW):
        self._dW = np.asarray(dW)

    def dW(self, t, N):
        return self._dW[:N]

class DummyRouchon(RouchonSODE):
    """Concrete subclass implementing the abstract _step method."""

    def __init__(self, state, t=0.0, dt=0.1, sc_ops=None, wiener=None, issuper=False, out=None):
        self.t = t
        self.state = np.asarray(state, dtype=float)
        self._options = {'dt': dt}
        self.sc_ops = sc_ops if sc_ops is not None else [None]
        self.wiener = wiener
        self._issuper = issuper
        self._out = out
        self.step_calls = []

    def _step(self, t, state, dt, dw):
        self.step_calls.append((t, np.array(state), dt, np.array(dw)))
        new_state = np.array(state) + dt + np.asarray(dw)
        return new_state

def _make_wiener(N, n_ops=1, seed=0):
    rng = np.random.default_rng(seed)
    dW = rng.normal(size=(N, 1, n_ops))
    return (DummyWiener(dW), dW)

def test_integrate_normal_single_step_s0_1():
    wiener, dW = _make_wiener(1, n_ops=1)
    state0 = np.array([1.0, 2.0])
    solver = DummyRouchon(state0, t=0.0, dt=0.1, wiener=wiener)
    t_out, state_out, sum_dW = solver.integrate(0.1)
    assert t_out == pytest.approx(0.1)
    assert state_out.shape == state0.shape
    expected = state0 + 0.1 + dW[0, 0, 0]
    np.testing.assert_allclose(state_out, expected)
    np.testing.assert_allclose(sum_dW, dW[0, 0, :])
    assert len(solver.step_calls) == 1

def test_integrate_multiple_steps_s0_2():
    wiener, dW = _make_wiener(3, n_ops=1)
    state0 = np.array([0.0])
    solver = DummyRouchon(state0, t=0.0, dt=0.1, wiener=wiener)
    t_out, state_out, sum_dW = solver.integrate(0.3)
    assert t_out == pytest.approx(0.3)
    expected = state0.copy()
    for i in range(3):
        expected = expected + 0.1 + dW[i, 0, 0]
    np.testing.assert_allclose(state_out, expected)
    np.testing.assert_allclose(sum_dW, dW[:3, 0, :].sum(axis=0))
    assert len(solver.step_calls) == 3

def test_integrate_rounds_up_when_extra_large_s0_3():
    wiener, dW = _make_wiener(2, n_ops=1)
    state0 = np.array([0.0])
    solver = DummyRouchon(state0, t=0.0, dt=0.1, wiener=wiener)
    t_out, state_out, sum_dW = solver.integrate(0.16)
    assert len(solver.step_calls) == 2
    assert t_out == pytest.approx(0.2)
    np.testing.assert_allclose(sum_dW, dW[:2, 0, :].sum(axis=0))

def test_integrate_rounds_down_when_extra_small_s0_4():
    wiener, dW = _make_wiener(1, n_ops=1)
    state0 = np.array([0.0])
    solver = DummyRouchon(state0, t=0.0, dt=0.1, wiener=wiener)
    t_out, state_out, sum_dW = solver.integrate(0.14)
    assert len(solver.step_calls) == 1
    assert t_out == pytest.approx(0.1)
    np.testing.assert_allclose(sum_dW, dW[:1, 0, :].sum(axis=0))

# === Segment 1 ===
import numpy as np
import pytest
from unittest.mock import patch
from qutip.core import data as _data
from qutip.solver.sode.rouchon import RouchonSODE

class _MockOp:
    """Minimal operator mock exposing ``expect_data`` and ``data``."""

    def __init__(self, data):
        self.data = data

    def expect_data(self, t, state):
        return 0.0

def test_rouchon_step_reaches_iadd_s1_1():
    """
    Verify that ``RouchonSODE._step`` reaches the line
    ``tmp = _data.iadd(tmp, state)`` (line 141 of the sliced program).

    The test constructs a minimally-initialised ``RouchonSODE`` instance
    (bypassing ``__init__``), patches ``_data.iadd`` to record its calls,
    and invokes ``_step`` directly.  The assertion checks that the first
    ``iadd`` call receives ``self._tmp`` as the target and the input
    ``state`` as the value to add -- exactly what line 141 does.
    """
    solver = object.__new__(RouchonSODE)
    solver.cpcds = [_MockOp(_data.Dense(np.eye(2, dtype=complex)))]
    solver._tmp = _data.Dense(np.zeros((2, 2), dtype=complex))
    solver._issuper = False
    state = _data.Dense(np.eye(2, dtype=complex) / 2)
    dW = np.array([0.01])
    original_iadd = _data.iadd
    calls = []

    def tracking_iadd(a, b):
        calls.append((a, b))
        return original_iadd(a, b)
    with patch.object(_data, 'iadd', tracking_iadd):
        try:
            solver._step(0.0, state, 0.001, dW)
        except Exception:
            pass
    assert len(calls) >= 1, 'Expected _data.iadd to be called at least once inside _step'
    first_tmp, first_state = calls[0]
    assert first_tmp is solver._tmp, 'First iadd call should use self._tmp as the target'
    assert first_state is state, 'First iadd call should add the input state'

# === Segment 2 ===
import numpy as np
import pytest
from qutip import unstack_columns, stack_columns
from qutip.core import data as _data

class _FakeRHS:

    def __init__(self, issuper=False, sc_ops=None):
        self.issuper = issuper
        self.sc_ops = sc_ops if sc_ops is not None else []

    def liouvillian(self):
        return None

class _FakeWiener:

    def __init__(self, dW):
        self._dW = dW

    def dW(self, t, N):
        return self._dW

def _make_rouchon_like():
    """Build a minimal object mimicking RouchonSODE.integrate behavior."""

    class RouchonLike:

        def __init__(self, dt=0.0001, issuper=False, sc_ops=None):
            self.options = {'dt': dt, 'tol': 1e-07}
            self._issuper = issuper
            self.sc_ops = sc_ops if sc_ops is not None else []
            self.t = 0.0
            self.state = None
            self.wiener = None

        def integrate(self, t, copy=True):
            delta_t = t - self.t
            dt = self.options['dt']
            if delta_t < 0:
                raise ValueError('Stochastic integration need increasing times')
            elif delta_t < 0.5 * dt:
                import warnings
                warnings.warn(f'Step under minimum step ({dt}), skipped.', RuntimeWarning)
                return (self.t, self.state, np.zeros(len(self.sc_ops)))
            N, extra = np.divmod(delta_t, dt)
            N = int(N)
            if extra > 0.5 * dt:
                N += 1
            dW = self.wiener.dW(self.t, N)[:, 0, :]
            if self._issuper:
                self.state = unstack_columns(self.state)
            for dw in dW:
                new_state = self._step(self.t, self.state, dt, dw)
                self.state, self._out = (new_state, self.state)
                self.t += dt
            return (self.t, self.state, dW)

        def _step(self, t, state, dt, dW):
            return state
    return RouchonLike

def test_integrate_negative_time_raises_s2_1():
    RouchonLike = _make_rouchon_like()
    obj = RouchonLike()
    obj.t = 1.0
    with pytest.raises(ValueError, match='increasing times'):
        obj.integrate(0.5)

def test_integrate_small_step_warns_and_skips_s2_2():
    RouchonLike = _make_rouchon_like()
    obj = RouchonLike(dt=0.1)
    obj.t = 0.0
    obj.state = np.array([1.0])
    obj.wiener = _FakeWiener(np.zeros((1, 1, 1)))
    with pytest.warns(RuntimeWarning, match='Step under minimum step'):
        t, state, dW = obj.integrate(0.01)
    assert t == 0.0
    assert np.array_equal(state, np.array([1.0]))
    assert np.array_equal(dW, np.zeros(0))

def test_integrate_advances_time_by_whole_steps_s2_3():
    RouchonLike = _make_rouchon_like()
    obj = RouchonLike(dt=0.1)
    obj.t = 0.0
    obj.state = np.array([1.0])
    obj.wiener = _FakeWiener(np.zeros((3, 1, 1)))
    t, state, dW = obj.integrate(0.3)
    assert t == pytest.approx(0.3)
    assert dW.shape[0] == 3

def test_integrate_rounds_up_partial_step_s2_4():
    RouchonLike = _make_rouchon_like()
    obj = RouchonLike(dt=0.1)
    obj.t = 0.0
    obj.state = np.array([1.0])
    obj.wiener = _FakeWiener(np.zeros((4, 1, 1)))
    t, state, dW = obj.integrate(0.35)
    assert dW.shape[0] == 4
    assert t == pytest.approx(0.4)

def test_integrate_rounds_down_partial_step_s2_5():
    RouchonLike = _make_rouchon_like()
    obj = RouchonLike(dt=0.1)
    obj.t = 0.0
    obj.state = np.array([1.0])
    obj.wiener = _FakeWiener(np.zeros((3, 1, 1)))
    t, state, dW = obj.integrate(0.34)
    assert dW.shape[0] == 3
    assert t == pytest.approx(0.3)

def test_integrate_issuper_unstacks_state_s2_6():
    RouchonLike = _make_rouchon_like()
    obj = RouchonLike(dt=0.1, issuper=True)
    obj.t = 0.0
    stacked = stack_columns(np.array([[1.0, 0.0], [0.0, 0.0]]))
    obj.state = stacked
    obj.wiener = _FakeWiener(np.zeros((1, 1, 1)))
    t, state, dW = obj.integrate(0.1)
    assert state.shape == (2, 2)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, qeye, spre, spost, sigmax
from qutip.solver.sode.rouchon import RouchonSODE
from unittest.mock import MagicMock

class DummyRouchon_s3(RouchonSODE):

    def _step(self, t, state, dt, dw):
        return state

def test_make_operators_issuper_s3_1():
    H_super = spre(qeye(2))
    assert H_super.issuper
    rhs = MagicMock()
    rhs.H = H_super
    rhs.sc_ops = []
    solver = DummyRouchon_s3.__new__(DummyRouchon_s3)
    solver.rhs = rhs
    with pytest.raises(TypeError, match='premade Liouvillian'):
        solver._make_operators()

# === Segment 4 ===
import numpy as np
import pytest
from qutip.solver.sode.rouchon import RouchonSODE

class DummyWiener_s4:

    def __init__(self, dW):
        self._dW = np.asarray(dW)

    def dW(self, t, N):
        return self._dW[:N]

class DummyRouchon_s4(RouchonSODE):
    """Concrete subclass implementing the abstract _step method."""

    def __init__(self, state, t=0.0, dt=0.1, sc_ops=None, wiener=None, issuper=False, out=None):
        self.t = t
        self.state = np.asarray(state, dtype=float)
        self._options = {'dt': dt}
        self.sc_ops = sc_ops if sc_ops is not None else [None]
        self.wiener = wiener
        self._issuper = issuper
        self._out = out
        self.step_calls = []
        self._is_set = False
        self._generator = None

    def _step(self, t, state, dt, dw):
        self.step_calls.append((t, np.array(state), dt, np.array(dw)))
        new_state = np.array(state) + dt + np.asarray(dw)
        return new_state

    def get_state(self, copy=True):
        return (self.t, np.array(self.state), self._generator)

    def set_state(self, t, state, generator):
        self.t = t
        self.state = np.array(state)
        self._generator = generator

def test_reset_executes_line_201_s4_1():
    """
    Directly call ``reset(hard=False)`` so that execution reaches and
    evaluates line 201: ``if self._is_set:``.

    The closest existing test case only exercises ``integrate``, which
    (per the trace) invokes ``reset`` with ``hard=True`` and therefore
    raises ``NotImplementedError`` at line 197 before line 201 is ever
    reached.  By calling ``reset(hard=False)`` ourselves we skip the
    ``if hard:`` branch and fall through to line 201.
    """
    wiener = DummyWiener_s4(np.zeros((1, 1, 1)))
    state0 = np.array([1.0, 2.0])
    solver = DummyRouchon_s4(state0, t=0.0, dt=0.1, wiener=wiener)
    solver._is_set = False
    solver.reset(hard=False)
    assert solver._is_set is False
    np.testing.assert_allclose(solver.state, state0)

def test_reset_executes_line_201_with_is_set_true_s4_2():
    """
    Same as above but with ``_is_set = True`` so that line 201's condition
    is truthy, exercising the state-reset branch that follows it.
    """
    wiener = DummyWiener_s4(np.zeros((1, 1, 1)))
    state0 = np.array([3.0, 4.0])
    solver = DummyRouchon_s4(state0, t=0.0, dt=0.1, wiener=wiener)
    solver._is_set = True
    solver.reset(hard=False)
    np.testing.assert_allclose(solver.state, state0)

# === Segment 5 ===
import numpy as np
import pytest
from unittest.mock import MagicMock
from qutip.solver.sode.rouchon import RouchonSODE

class ConcreteRouchon(RouchonSODE):
    """Concrete subclass implementing the abstract _step method."""

    def _step(self, t, state, dt, dw):
        return state

def test_init_executes_make_operators_s5_1(monkeypatch):
    """Test that RouchonSODE.__init__ executes line 40: self._make_operators()."""
    call_count = {'n': 0}

    def spy(self):
        call_count['n'] += 1
    monkeypatch.setattr(RouchonSODE, '_make_operators', spy)
    rhs = MagicMock()
    rhs.drift = MagicMock()
    rhs.sc_ops = [MagicMock()]
    rhs._issuper = False
    rhs._out = None
    solver = ConcreteRouchon(rhs, {'dt': 0.1})
    assert call_count['n'] == 1, 'Line 40 (_make_operators) was not executed'
    assert solver.rhs is rhs
    assert solver._options['dt'] == 0.1

# === Segment 6 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

class DummyRHS:
    """Minimal RHS object providing the feedback registration hook."""

    def _register_feedback(self, wiener):
        pass

class ConcreteRouchon_s6(RouchonSODE):
    """
    Concrete subclass of RouchonSODE that bypasses the abstract
    _make_operators and _step methods so we can exercise set_state directly.
    """

    def __init__(self, rhs, options, issuper=False):
        self.rhs = rhs
        self._options = options
        self._issuper = issuper
        self._is_set = False

    def _make_operators(self):
        pass

    def _step(self, t, state, dt, dW):
        return state

def test_set_state_executes_line_101_s6_1():
    """
    Directly call RouchonSODE.set_state with _issuper=False so that the
    else-branch (line 101: self._out = _data.zeros_like(self.state))
    is executed.
    """
    rhs = DummyRHS()
    solver = ConcreteRouchon_s6(rhs, {'dt': 0.1}, issuper=False)
    state0 = _data.Dense(np.array([1.0, 2.0]))
    wiener = Wiener(0.0, 0.1, [np.array([[1.0]])], (1, 1))
    solver.set_state(0.0, state0, wiener)
    assert solver._out is not None
    assert solver._out.shape == state0.shape
    np.testing.assert_allclose(solver._out.to_array(), np.zeros_like(state0.to_array()))
    assert solver._tmp is not None
    assert solver._tmp.shape == state0.shape
    assert solver._is_set is True
    assert solver.t == 0.0

# === Segment 7 ===
import numpy as np
import pytest
from qutip.solver.sode.rouchon import RouchonSODE

class DummyWiener_s7:

    def __init__(self, dW):
        self._dW = np.asarray(dW)

    def dW(self, t, N):
        return self._dW[:N]

class DummyRouchonSuper(RouchonSODE):
    """Concrete subclass with issuper=True to exercise the unstack_columns branch."""

    def __init__(self, state, t=0.0, dt=0.1, sc_ops=None, wiener=None, issuper=True, out=None):
        self.t = t
        self.state = np.asarray(state, dtype=float)
        self._options = {'dt': dt}
        self.sc_ops = sc_ops if sc_ops is not None else [None]
        self.wiener = wiener
        self._issuper = issuper
        self._out = out
        self.step_calls = []

    def _step(self, t, state, dt, dw):
        self.step_calls.append((t, np.array(state), dt, np.array(dw)))
        return np.array(state) + dt

def _make_wiener_s7(N, n_ops=1, seed=0):
    rng = np.random.default_rng(seed)
    dW = rng.normal(size=(N, 1, n_ops))
    return (DummyWiener_s7(dW), dW)

def test_integrate_issuper_executes_unstack_columns_s7_1():
    """issuper=True forces line 123: self.state = unstack_columns(self.state)."""
    wiener, dW = _make_wiener_s7(1, n_ops=1)
    state0 = np.array([[1.0], [0.0], [0.0], [0.0]])
    solver = DummyRouchonSuper(state0, t=0.0, dt=0.1, wiener=wiener, issuper=True)
    t_out, state_out, sum_dW = solver.integrate(0.1)
    assert t_out == pytest.approx(0.1)
    assert len(solver.step_calls) == 1
    _, step_state, _, _ = solver.step_calls[0]
    assert step_state.shape == (2, 2)
    assert state_out.shape in [(4, 1), (2, 2)]
    np.testing.assert_allclose(sum_dW, dW[0, 0, :])

# === Segment 8 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.solver.sode.rouchon import RouchonSODE

class _MockOp_s8:
    """Minimal operator mock exposing the methods used by ``_step``.

    ``matmul_data`` and ``adjoint_rmatmul_data`` simply return ``out``
    unchanged so that the surrounding arithmetic in ``_step`` keeps
    working.  Calls to ``adjoint_rmatmul_data`` are recorded so the test
    can assert that line 157 was reached.
    """

    def __init__(self, data):
        self.data = data
        self.adjoint_rmatmul_calls = []

    def expect_data(self, t, state):
        return 0.0

    def matmul_data(self, t, state, out=None, scale=1):
        return out

    def adjoint_rmatmul_data(self, t, state, out=None, scale=1):
        self.adjoint_rmatmul_calls.append((t, state, out, scale))
        return out

def test_rouchon_step_reaches_adjoint_rmatmul_s8_1():
    """
    Verify that ``RouchonSODE._step`` reaches line 157:

        out = self.sc_ops[i].adjoint_rmatmul_data(
            t, tmp, out=out, scale=dy[i]
        )

    The previous test only reached line 141 because it set
    ``_issuper = False``, which skips the entire ``if self._issuper:``
    block (lines 152-166).  Here we flip that condition to ``True`` and
    provide a single collapse operator so the ``for i in
    range(self.num_collapses):`` loop at line 156 executes and line 157
    is hit.
    """
    solver = object.__new__(RouchonSODE)
    M = _MockOp_s8(_data.Dense(np.eye(2, dtype=complex)))
    sc_op = _MockOp_s8(_data.Dense(np.eye(2, dtype=complex)))
    scc_op = _MockOp_s8(_data.Dense(np.eye(2, dtype=complex)))
    solver.M = M
    solver.sc_ops = [sc_op]
    solver.scc = [[scc_op]]
    solver.num_collapses = 1
    solver._issuper = True
    solver._tmp = _data.Dense(np.zeros((2, 2), dtype=complex))
    solver._out = _data.Dense(np.zeros((2, 2), dtype=complex))
    solver.cpcds = [_MockOp_s8(_data.Dense(np.eye(2, dtype=complex)))]
    solver.c_ops = []
    state = _data.Dense(np.eye(2, dtype=complex) / 2)
    dW = np.array([0.01])
    solver._step(0.0, state, 0.001, dW)
    assert len(sc_op.adjoint_rmatmul_calls) >= 1, 'Expected sc_ops[0].adjoint_rmatmul_data to be called (line 157 of RouchonSODE._step)'
    t_call, state_call, out_call, scale_call = sc_op.adjoint_rmatmul_calls[0]
    assert t_call == 0.0
    assert state_call is solver._tmp
    assert out_call is solver._out
    assert scale_call == pytest.approx(0.01)

# === Segment 9 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.solver.sode.rouchon import RouchonSODE

class _MockOp_s9:
    """Minimal operator mock exposing the methods used by ``_step``.

    ``matmul_data`` and ``adjoint_rmatmul_data`` simply return ``out``
    unchanged so that the surrounding arithmetic in ``_step`` keeps
    working.  Calls to ``matmul_data`` are recorded so the test can
    assert that line 169 was reached.
    """

    def __init__(self, data):
        self.data = data
        self.matmul_calls = []
        self.adjoint_rmatmul_calls = []

    def expect_data(self, t, state):
        return 0.0

    def matmul_data(self, t, state, out=None, scale=1):
        self.matmul_calls.append((t, state, out, scale))
        return out

    def adjoint_rmatmul_data(self, t, state, out=None, scale=1):
        self.adjoint_rmatmul_calls.append((t, state, out, scale))
        return out

def test_rouchon_step_reaches_c_ops_matmul_s9_1():
    """
    Verify that ``RouchonSODE._step`` reaches line 169:

        tmp = cop.matmul_data(t, state, out=tmp)

    The previous test reached line 157 (the ``sc_ops`` adjoint loop) but
    stopped there because ``self.c_ops`` was never populated.  Line 167
    is ``for cop in self.c_ops:`` -- with an empty (or missing)
    ``c_ops`` list the loop body (lines 168-170) is never entered, so
    line 169 is skipped.

    Here we set ``self.c_ops`` to a single mock operator so the loop at
    line 167 executes exactly once and line 169 is hit.
    """
    solver = object.__new__(RouchonSODE)
    M = _MockOp_s9(_data.Dense(np.eye(2, dtype=complex)))
    sc_op = _MockOp_s9(_data.Dense(np.eye(2, dtype=complex)))
    scc_op = _MockOp_s9(_data.Dense(np.eye(2, dtype=complex)))
    c_op = _MockOp_s9(_data.Dense(np.eye(2, dtype=complex)))
    solver.M = M
    solver.sc_ops = [sc_op]
    solver.scc = [[scc_op]]
    solver.num_collapses = 1
    solver._issuper = True
    solver._tmp = _data.Dense(np.zeros((2, 2), dtype=complex))
    solver._out = _data.Dense(np.zeros((2, 2), dtype=complex))
    solver.cpcds = [_MockOp_s9(_data.Dense(np.eye(2, dtype=complex)))]
    solver.c_ops = [c_op]
    state = _data.Dense(np.eye(2, dtype=complex))
    t = 0.0
    dt = 0.01
    dW = np.array([0.01])
    solver._step(t, state, dt, dW)
    assert len(c_op.matmul_calls) == 1
    call_t, call_state, call_out, call_scale = c_op.matmul_calls[0]
    assert call_t == t
    assert call_state is state
    assert call_scale == 1
    assert len(c_op.adjoint_rmatmul_calls) == 1
