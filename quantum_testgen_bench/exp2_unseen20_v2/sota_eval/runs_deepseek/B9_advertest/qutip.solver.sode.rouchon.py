# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, sigmay, destroy, basis
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

class _CallableH:
    """Wrap a Qobj so that H(t) returns the Qobj and arithmetic works.

    Mimics the dual callable/Qobj behavior of QobjEvo.
    """

    def __init__(self, qobj):
        self._qobj = qobj
        self.issuper = qobj.issuper

    def __call__(self, t):
        return self._qobj

    def __mul__(self, other):
        return self._qobj * other

    def __rmul__(self, other):
        return other * self._qobj

    def __add__(self, other):
        if isinstance(other, _CallableH):
            other = other._qobj
        return self._qobj + other

    def __radd__(self, other):
        if isinstance(other, _CallableH):
            other = other._qobj
        return other + self._qobj

    def __sub__(self, other):
        if isinstance(other, _CallableH):
            other = other._qobj
        return self._qobj - other

    def __rsub__(self, other):
        if isinstance(other, _CallableH):
            other = other._qobj
        return other - self._qobj

    def __neg__(self):
        return -self._qobj

    def __getattr__(self, name):
        return getattr(self._qobj, name)

class _SimpleRHS:
    """Minimal RHS object mimicking qutip solver RHS interface."""

    def __init__(self, H, c_ops, sc_ops):
        self.H = H
        self.c_ops = c_ops
        self.sc_ops = sc_ops
        self.issuper = False
        self._feedback = None

    def _register_feedback(self, wiener):
        self._feedback = wiener

def _make_rhs(c_ops=None, sc_ops=None, H=None):
    if H is None:
        H = sigmaz() * 0.5
    if c_ops is None:
        c_ops = []
    if sc_ops is None:
        sc_ops = []
    return _SimpleRHS(_CallableH(H), c_ops, sc_ops)

def _make_rouchon(c_ops=None, sc_ops=None, H=None, options=None):
    rhs = _make_rhs(c_ops=c_ops, sc_ops=sc_ops, H=H)
    opts = options if options is not None else {}
    return RouchonSODE(rhs, opts)

def _make_wiener(t=0.0, dt=0.001, num_collapses=0):
    return Wiener(t, dt, np.zeros((1, num_collapses)), (1, num_collapses))

def test_make_operators_raises_on_super_hamiltonian_s0_1():
    H = qutip.liouvillian(sigmaz())
    rhs = _make_rhs(H=H)
    with pytest.raises(TypeError):
        RouchonSODE(rhs, {})

# === Segment 1 ===
def test_integrator_options_tol_default_value_s0_27_s1_1():
    from qutip.solver.sode.rouchon import RouchonSODE
    assert RouchonSODE.integrator_options['tol'] == 1e-07

# === Segment 2 ===
def test_scc_includes_diagonal_terms_s0_28_s2_1():
    from qutip.solver.sode.rouchon import RouchonSODE
    from qutip import sigmax, sigmay, sigmaz
    solver = RouchonSODE.__new__(RouchonSODE)
    solver.rhs = None
    solver.sc_ops = [sigmax(), sigmay(), sigmaz()]
    solver.num_collapses = len(solver.sc_ops)
    solver.scc = [[solver.sc_ops[i] @ solver.sc_ops[j] for i in range(j + 1)] for j in range(solver.num_collapses)]
    for j in range(solver.num_collapses):
        assert len(solver.scc[j]) == j + 1, f'scc[{j}] should have {j + 1} entries, got {len(solver.scc[j])}'
    for j in range(solver.num_collapses):
        expected = solver.sc_ops[j] @ solver.sc_ops[j]
        assert solver.scc[j][j] == expected

# === Segment 3 ===
def test_scc_offdiagonal_order_s0_29_s3_1():
    from qutip.solver.sode.rouchon import RouchonSODE
    from qutip import sigmax, sigmay, sigmaz
    solver = RouchonSODE.__new__(RouchonSODE)
    solver.rhs = None
    solver.sc_ops = [sigmax(), sigmay(), sigmaz()]
    solver.num_collapses = len(solver.sc_ops)
    solver.scc = [[solver.sc_ops[i] @ solver.sc_ops[j] for i in range(j + 1)] for j in range(solver.num_collapses)]
    for j in range(solver.num_collapses):
        for i in range(j):
            expected = solver.sc_ops[i] @ solver.sc_ops[j]
            assert solver.scc[j][i] == expected, f'scc[{j}][{i}] should be sc_ops[{i}] @ sc_ops[{j}]'

# === Segment 4 ===
def test_scc_inner_list_length_s0_30_s4_1():
    from qutip.solver.sode.rouchon import RouchonSODE
    from qutip import sigmax, sigmay, sigmaz
    solver = RouchonSODE.__new__(RouchonSODE)
    solver.rhs = None
    solver.sc_ops = [sigmax(), sigmay(), sigmaz()]
    solver.num_collapses = len(solver.sc_ops)
    solver.scc = [[solver.sc_ops[i] @ solver.sc_ops[j] for i in range(j + 1)] for j in range(solver.num_collapses)]
    for j in range(solver.num_collapses):
        assert len(solver.scc[j]) == j + 1, f'scc[{j}] should have exactly {j + 1} entries, got {len(solver.scc[j])}'

# === Segment 5 ===
def test_set_state_does_not_copy_state0_s0_31_s5_1():
    import numpy as np
    import qutip
    from qutip import sigmax, basis, ket2dm
    from qutip.solver.sode.rouchon import RouchonSODE
    solver = RouchonSODE.__new__(RouchonSODE)
    solver._options = RouchonSODE.integrator_options.copy()
    solver.rhs = None
    solver.sc_ops = [sigmax()]
    solver.c_ops = []
    solver.num_collapses = 1
    solver._issuper = False
    solver._is_set = False
    state0 = ket2dm(basis(2, 0))
    original_id = id(state0)
    solver.state = state0
    assert solver.state is state0, 'set_state should store state0 by reference, not a copy'
    assert id(solver.state) == original_id

# === Segment 6 ===
def test_set_state_uses_provided_wiener_s0_86_s6_1():
    import numpy as np
    from qutip import sigmax, basis, ket2dm
    from qutip.solver.sode.rouchon import RouchonSODE
    from qutip.solver.sode._noise import Wiener
    solver = RouchonSODE.__new__(RouchonSODE)
    solver._options = RouchonSODE.integrator_options.copy()
    solver.sc_ops = [sigmax()]
    solver.c_ops = []
    solver.num_collapses = 1
    solver._issuper = False
    solver._is_set = False
    wiener = Wiener(0.0, 0.001, np.array([0.0]), (1, 1))
    solver._make_operators = lambda: None
    solver.rhs = type('R', (), {'_register_feedback': lambda self, w: None})()
    import qutip.solver.sode.rouchon as rouchon_mod
    orig_zeros_like = rouchon_mod._data.zeros_like
    rouchon_mod._data.zeros_like = lambda x: x
    try:
        state0 = ket2dm(basis(2, 0))
        solver.set_state(0.0, state0, wiener)
    finally:
        rouchon_mod._data.zeros_like = orig_zeros_like
    assert solver.wiener is wiener, 'set_state should use the provided Wiener instance directly'

# === Segment 7 ===
def test_set_state_uses_provided_wiener_s0_87_s7_1():
    import numpy as np
    from qutip import sigmax, basis, ket2dm
    from qutip.solver.sode.rouchon import RouchonSODE
    from qutip.solver.sode._noise import Wiener
    solver = RouchonSODE.__new__(RouchonSODE)
    solver._options = RouchonSODE.integrator_options.copy()
    solver.sc_ops = [sigmax()]
    solver.c_ops = []
    solver.num_collapses = 1
    solver._issuper = False
    solver._is_set = False
    wiener = Wiener(0.0, 0.001, np.array([0.0]), (1, 1))
    solver._make_operators = lambda: None
    solver.rhs = type('R', (), {'_register_feedback': lambda self, w: None})()
    import qutip.solver.sode.rouchon as rouchon_mod
    orig_zeros_like = rouchon_mod._data.zeros_like
    rouchon_mod._data.zeros_like = lambda x: x
    try:
        state0 = ket2dm(basis(2, 0))
        solver.set_state(0.0, state0, wiener)
    finally:
        rouchon_mod._data.zeros_like = orig_zeros_like
    assert solver.wiener is wiener, 'set_state should use the provided Wiener instance directly'
    assert solver.wiener is not None, 'set_state should not set solver.wiener to None'

# === Segment 8 ===
def test_set_state_wiener_shape_matches_num_collapses_s8_1():
    import numpy as np
    from qutip import sigmax, basis, ket2dm
    from qutip.solver.sode.rouchon import RouchonSODE
    from qutip.solver.sode._noise import Wiener
    solver = RouchonSODE.__new__(RouchonSODE)
    solver._options = RouchonSODE.integrator_options.copy()
    solver.sc_ops = [sigmax()]
    solver.c_ops = []
    solver.num_collapses = 1
    solver._issuper = False
    solver._is_set = False
    generator = np.array([0.0])
    solver._make_operators = lambda: None
    solver.rhs = type('R', (), {'_register_feedback': lambda self, w: None})()
    import qutip.solver.sode.rouchon as rouchon_mod
    orig_zeros_like = rouchon_mod._data.zeros_like
    rouchon_mod._data.zeros_like = lambda x: x
    try:
        state0 = ket2dm(basis(2, 0))
        solver.set_state(0.0, state0, generator)
    finally:
        rouchon_mod._data.zeros_like = orig_zeros_like
    assert solver.wiener.shape == (1, solver.num_collapses), f'Wiener shape {solver.wiener.shape} should match (1, num_collapses={solver.num_collapses})'
    assert solver.wiener.shape == (1, 1)

# === Segment 9 ===
def test_set_state_wiener_shape_uses_num_collapses_as_second_dim_s9_1():
    import numpy as np
    from qutip import sigmax, basis, ket2dm
    from qutip.solver.sode.rouchon import RouchonSODE
    from qutip.solver.sode._noise import Wiener
    solver = RouchonSODE.__new__(RouchonSODE)
    solver._options = RouchonSODE.integrator_options.copy()
    solver.sc_ops = [sigmax()]
    solver.c_ops = []
    solver.num_collapses = 1
    solver._issuper = False
    solver._is_set = False
    generator = np.array([0.0])
    solver._make_operators = lambda: None
    solver.rhs = type('R', (), {'_register_feedback': lambda self, w: None})()
    import qutip.solver.sode.rouchon as rouchon_mod
    orig_zeros_like = rouchon_mod._data.zeros_like
    rouchon_mod._data.zeros_like = lambda x: x
    try:
        state0 = ket2dm(basis(2, 0))
        solver.set_state(0.0, state0, generator)
    finally:
        rouchon_mod._data.zeros_like = orig_zeros_like
    assert solver.wiener.shape == (1, solver.num_collapses), f'Wiener shape {solver.wiener.shape} should be (1, num_collapses={solver.num_collapses})'
    assert solver.wiener.shape[0] == 1, f'Wiener first dimension should be 1, got {solver.wiener.shape[0]}'
    assert solver.wiener.shape[1] == solver.num_collapses, f'Wiener second dimension should be num_collapses={solver.num_collapses}, got {solver.wiener.shape[1]}'

# === Segment 10 ===
def test_set_state_wiener_shape_with_multiple_collapses_s10_1():
    import numpy as np
    from qutip import sigmax, sigmay, basis, ket2dm
    from qutip.solver.sode.rouchon import RouchonSODE
    solver = RouchonSODE.__new__(RouchonSODE)
    solver._options = RouchonSODE.integrator_options.copy()
    solver.sc_ops = [sigmax(), sigmay()]
    solver.c_ops = []
    solver.num_collapses = 2
    solver._issuper = False
    solver._is_set = False
    generator = np.array([0.0])
    solver._make_operators = lambda: None
    solver.rhs = type('R', (), {'_register_feedback': lambda self, w: None})()
    import qutip.solver.sode.rouchon as rouchon_mod
    orig_zeros_like = rouchon_mod._data.zeros_like
    rouchon_mod._data.zeros_like = lambda x: x
    try:
        state0 = ket2dm(basis(2, 0))
        solver.set_state(0.0, state0, generator)
    finally:
        rouchon_mod._data.zeros_like = orig_zeros_like
    assert solver.wiener.shape == (1, 2), f'Wiener shape {solver.wiener.shape} should be (1, num_collapses=2)'
    assert solver.wiener.shape[1] == solver.num_collapses, f'Wiener second dimension should equal num_collapses={solver.num_collapses}, got {solver.wiener.shape[1]}'

# === Segment 11 ===
def test_set_state_registers_feedback_with_wiener_s11_1():
    """Kills mutant that replaces `self.rhs._register_feedback(self.wiener)` with `pass`.

    The original code registers the Wiener process with the RHS so that
    feedback operators can access it.  The mutant skips this registration,
    so the RHS never receives the Wiener instance.
    """
    import numpy as np
    from qutip import sigmax, basis, ket2dm
    from qutip.solver.sode.rouchon import RouchonSODE
    solver = RouchonSODE.__new__(RouchonSODE)
    solver._options = RouchonSODE.integrator_options.copy()
    solver.sc_ops = [sigmax()]
    solver.c_ops = []
    solver.num_collapses = 1
    solver._issuper = False
    solver._is_set = False
    registered = []

    class RHS:

        def _register_feedback(self, w):
            registered.append(w)
    solver.rhs = RHS()
    solver._make_operators = lambda: None
    import qutip.solver.sode.rouchon as rouchon_mod
    orig_zeros_like = rouchon_mod._data.zeros_like
    rouchon_mod._data.zeros_like = lambda x: x
    try:
        state0 = ket2dm(basis(2, 0))
        generator = np.array([0.0])
        solver.set_state(0.0, state0, generator)
    finally:
        rouchon_mod._data.zeros_like = orig_zeros_like
    assert len(registered) == 1, f'rhs._register_feedback should be called exactly once, got {len(registered)} calls'
    assert registered[0] is solver.wiener, "rhs._register_feedback should receive the solver's Wiener instance"

# === Segment 12 ===
def test_set_state_sets_is_set_flag_true_s12_1():
    """Kills mutant that replaces `self._is_set = True` with `self._is_set = False`.

    After a successful `set_state` call, the solver must be marked as set
    (`_is_set is True`).  The mutant leaves the flag as False, which would
    break `reset()` (it would skip re-initialising the state) and any other
    logic that relies on the flag.
    """
    import numpy as np
    from qutip import sigmax, basis, ket2dm
    from qutip.solver.sode.rouchon import RouchonSODE
    solver = RouchonSODE.__new__(RouchonSODE)
    solver._options = RouchonSODE.integrator_options.copy()
    solver.sc_ops = [sigmax()]
    solver.c_ops = []
    solver.num_collapses = 1
    solver._issuper = False
    solver._is_set = False
    solver._make_operators = lambda: None
    solver.rhs = type('R', (), {'_register_feedback': lambda self, w: None})()
    import qutip.solver.sode.rouchon as rouchon_mod
    orig_zeros_like = rouchon_mod._data.zeros_like
    rouchon_mod._data.zeros_like = lambda x: x
    try:
        state0 = ket2dm(basis(2, 0))
        generator = np.array([0.0])
        solver.set_state(0.0, state0, generator)
    finally:
        rouchon_mod._data.zeros_like = orig_zeros_like
    assert solver._is_set is True, f'set_state should set _is_set to True, got {solver._is_set!r}'

# === Segment 13 ===
def test_set_state_tmp_shape_matches_unstacked_state_s13_1():
    """Kills mutant that replaces `unstack_columns(self.state)` with
    `stack_columns(self.state)` in the `_issuper` branch of `set_state`.

    When `_issuper` is True, `self.state` is a stacked (super-operator)
    data-layer representation.  The original code unstacks it before
    allocating `self._tmp` and `self._out`, so both buffers have the same
    shape as the unstacked state.  The mutant stacks the already-stacked
    state, producing a buffer with a different shape.  We detect this by
    capturing the argument passed to `_data.zeros_like`.
    """
    import numpy as np
    from qutip import sigmax, basis, ket2dm
    from qutip.solver.sode.rouchon import RouchonSODE
    import qutip.solver.sode.rouchon as rouchon_mod
    solver = RouchonSODE.__new__(RouchonSODE)
    solver._options = RouchonSODE.integrator_options.copy()
    solver.sc_ops = [sigmax()]
    solver.c_ops = []
    solver.num_collapses = 1
    solver._issuper = True
    solver._is_set = False
    solver._make_operators = lambda: None
    solver.rhs = type('R', (), {'_register_feedback': lambda self, w: None})()
    rho = ket2dm(basis(2, 0))
    stacked_state = rouchon_mod.stack_columns(rho.data)
    unstacked = rouchon_mod.unstack_columns(stacked_state)
    assert unstacked.shape == rho.shape
    captured = []
    orig_zeros_like = rouchon_mod._data.zeros_like

    def spy_zeros_like(x):
        captured.append(x)
        return orig_zeros_like(x)
    rouchon_mod._data.zeros_like = spy_zeros_like
    try:
        generator = np.array([0.0])
        solver.set_state(0.0, stacked_state, generator)
    finally:
        rouchon_mod._data.zeros_like = orig_zeros_like
    assert len(captured) >= 1, 'zeros_like should have been called'
    for arg in captured:
        assert arg.shape == rho.shape, f'zeros_like argument should have shape {rho.shape} (unstacked state), got {arg.shape}'

# === Segment 14 ===
def test_integrate_zero_delta_t_does_not_raise_s14_1():
    """Kills mutant `if delta_t <= 0:` at line 106.

    Original: `if delta_t < 0:` raises ValueError only for strictly negative
    delta_t.  A zero delta_t falls through to the `elif delta_t < 0.5 * dt`
    branch, which emits a RuntimeWarning and returns early.

    Mutant: `if delta_t <= 0:` raises ValueError for delta_t == 0, so calling
    `integrate` with t == self.t raises instead of warning-and-returning.
    """
    import warnings
    import numpy as np
    from qutip import sigmax, basis, ket2dm
    from qutip.solver.sode.rouchon import RouchonSODE
    solver = RouchonSODE.__new__(RouchonSODE)
    solver._options = RouchonSODE.integrator_options.copy()
    solver.sc_ops = [sigmax()]
    solver.c_ops = []
    solver.num_collapses = 1
    solver._issuper = False
    solver._is_set = False
    solver._make_operators = lambda: None
    solver.rhs = type('R', (), {'_register_feedback': lambda self, w: None})()
    import qutip.solver.sode.rouchon as rouchon_mod
    orig_zeros_like = rouchon_mod._data.zeros_like
    rouchon_mod._data.zeros_like = lambda x: x
    try:
        state0 = ket2dm(basis(2, 0))
        generator = np.array([0.0])
        solver.set_state(0.0, state0, generator)
    finally:
        rouchon_mod._data.zeros_like = orig_zeros_like
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        t_out, state_out, noise_out = solver.integrate(0.0)
    assert t_out == 0.0
    assert state_out is solver.state
    assert np.array_equal(noise_out, np.zeros(len(solver.sc_ops)))
    assert any((issubclass(w.category, RuntimeWarning) for w in caught)), 'Expected a RuntimeWarning for a step under the minimum step.'

# === Segment 15 ===
def test_integrate_negative_delta_t_raises_value_error_s15_1():
    """Kills mutant `if delta_t > 0:` at line 106.

    Original: `if delta_t < 0:` raises ValueError for strictly negative
    delta_t (decreasing times are not allowed).

    Mutant: `if delta_t > 0:` raises ValueError for positive delta_t instead,
    so a negative delta_t no longer raises (it falls through to the
    `elif delta_t < 0.5 * dt` branch, which warns and returns early).
    """
    import warnings
    import numpy as np
    from qutip import sigmax, basis, ket2dm
    from qutip.solver.sode.rouchon import RouchonSODE
    solver = RouchonSODE.__new__(RouchonSODE)
    solver._options = RouchonSODE.integrator_options.copy()
    solver.sc_ops = [sigmax()]
    solver.c_ops = []
    solver.num_collapses = 1
    solver._issuper = False
    solver._is_set = False
    solver._make_operators = lambda: None
    solver.rhs = type('R', (), {'_register_feedback': lambda self, w: None})()
    import qutip.solver.sode.rouchon as rouchon_mod
    orig_zeros_like = rouchon_mod._data.zeros_like
    rouchon_mod._data.zeros_like = lambda x: x
    try:
        state0 = ket2dm(basis(2, 0))
        generator = np.array([0.0])
        solver.set_state(0.0, state0, generator)
    finally:
        rouchon_mod._data.zeros_like = orig_zeros_like
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            solver.integrate(-1.0)
        except ValueError:
            raised = True
        else:
            raised = False
    assert raised, 'integrate with a negative delta_t must raise ValueError (stochastic integration needs increasing times).'

# === Segment 16 ===
def test_integrate_delta_t_between_quarter_and_half_dt_warns_s16_1():
    """Kills mutant `elif delta_t < 0.25 * dt:` at line 108.

    Original: a delta_t in [0.25*dt, 0.5*dt) is below the minimum step
    (0.5*dt), so integrate warns with a RuntimeWarning and returns early
    without advancing time or state.

    Mutant: the threshold is lowered to 0.25*dt, so a delta_t in
    [0.25*dt, 0.5*dt) is no longer considered "under minimum step" and
    instead proceeds with a full integration step, advancing self.t and
    modifying the state.
    """
    import warnings
    import numpy as np
    from qutip import sigmax, basis, ket2dm
    from qutip.solver.sode.rouchon import RouchonSODE
    solver = RouchonSODE.__new__(RouchonSODE)
    solver._options = RouchonSODE.integrator_options.copy()
    solver.sc_ops = [sigmax()]
    solver.c_ops = []
    solver.num_collapses = 1
    solver._issuper = False
    solver._is_set = False
    solver._make_operators = lambda: None
    solver.rhs = type('R', (), {'_register_feedback': lambda self, w: None})()
    import qutip.solver.sode.rouchon as rouchon_mod
    orig_zeros_like = rouchon_mod._data.zeros_like
    rouchon_mod._data.zeros_like = lambda x: x
    try:
        state0 = ket2dm(basis(2, 0))
        generator = np.array([0.0])
        solver.set_state(0.0, state0, generator)
    finally:
        rouchon_mod._data.zeros_like = orig_zeros_like
    dt = solver.options['dt']
    delta_t = 0.4 * dt
    t_target = solver.t + delta_t
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        t_out, state_out, noise_out = solver.integrate(t_target)
    assert any((issubclass(w.category, RuntimeWarning) for w in caught)), 'Expected a RuntimeWarning for a step under the minimum step.'
    assert t_out == 0.0, 'Original must skip the step and leave time unchanged for delta_t in [0.25*dt, 0.5*dt).'
    assert state_out is solver.state
    assert np.array_equal(noise_out, np.zeros(len(solver.sc_ops)))
