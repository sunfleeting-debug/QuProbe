# === Segment 0 ===
import warnings
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, basis, destroy, sigmaz, sigmax, qeye, ket2dm
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS
from qutip.solver.mesolve import MESolver

def _two_level_system():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 1, 5)
    return (H, c_ops, psi0, tlist)

def test_mcsolve_no_c_ops_falls_back_to_mesolve_s0_1_s0_1_s0_1_s0_1():
    """With no collapse operators, mcsolve should delegate to mesolve."""
    H = sigmaz()
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 1, 5)
    res = mcsolve(H, psi0, tlist, c_ops=[], e_ops=[sigmaz()], ntraj=1)
    assert not hasattr(res, 'runs_expect')
    assert len(res.expect) == 1

def test_mcsolve_no_c_ops_filters_options_s0_2_s0_2_s0_2_s0_2():
    """Options not supported by MESolver should be silently dropped."""
    H = sigmaz()
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 1, 5)
    options = {'store_final_state': True, 'not_a_real_option': 42}
    res = mcsolve(H, psi0, tlist, c_ops=[], options=options)
    assert res is not None

def test_mcsolve_no_c_ops_none_options_s0_3_s0_3_s0_3_s0_3():
    H = sigmaz()
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 1, 5)
    res = mcsolve(H, psi0, tlist, c_ops=[])
    assert res is not None

def test_mcsolve_state_not_qobj_raises_typeerror_s0_4_s0_4_s0_4_s0_4():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    tlist = np.linspace(0, 1, 5)
    with pytest.raises(TypeError, match='must be a Qobj'):
        mcsolve(H, np.array([1, 0]), tlist, c_ops=c_ops, ntraj=1)

def test_mcsolve_ntraj_list_raises_typeerror_s0_5_s0_5_s0_5_s0_5():
    H, c_ops, psi0, tlist = _two_level_system()
    with pytest.raises(TypeError, match='ntraj must be an integer'):
        mcsolve(H, psi0, tlist, c_ops=c_ops, ntraj=[1, 2])

def test_mcsolve_ntraj_tuple_raises_typeerror_s0_6_s0_6_s0_6_s0_6():
    H, c_ops, psi0, tlist = _two_level_system()
    with pytest.raises(TypeError, match='ntraj must be an integer'):
        mcsolve(H, psi0, tlist, c_ops=c_ops, ntraj=(1, 2))

def test_mcsolver_avail_integrators_s0_7_s0_7_s0_7_s0_7():
    integrators = MCSolver.avail_integrators()
    assert 'vern7' in integrators
    assert 'vern9' in integrators

def test_mcsolver_collapse_feedback_s0_8_s0_8_s0_8_s0_8():
    fb = MCSolver.CollapseFeedback()
    assert fb is not None

def test_mcsolver_collapse_feedback_with_default_s0_9_s0_9_s0_9_s0_9():
    default = []
    fb = MCSolver.CollapseFeedback(default=default)
    assert fb is not None

def test_mcsolver_state_feedback_qobj_s0_10_s0_10_s0_10_s0_10():
    fb = MCSolver.StateFeedback()
    assert fb is not None

def test_mcsolver_state_feedback_raw_data_s0_11_s0_11_s0_11_s0_11():
    fb = MCSolver.StateFeedback(raw_data=True)
    assert fb is not None

def test_mcsolver_state_feedback_open_s0_12_s0_12_s0_12_s0_12():
    fb = MCSolver.StateFeedback(open=True)
    assert fb is not None

def test_mcrhs_call_returns_rhs_s0_13_s0_13_s0_13_s0_13():
    H = QobjEvo(sigmaz())
    c_ops = [QobjEvo(0.1 * destroy(2))]
    n_ops = [c_op.dag() * c_op for c_op in c_ops]
    rhs = _MCRHS(H, c_ops, n_ops)
    assert rhs() is H

def test_mcrhs_arguments_s0_14_s0_14_s0_14_s0_14():
    H = QobjEvo(sigmaz())
    c_ops = [QobjEvo(0.1 * destroy(2))]
    n_ops = [c_op.dag() * c_op for c_op in c_ops]
    rhs = _MCRHS(H, c_ops, n_ops)
    rhs.arguments({'a': 1.0})

def test_mcrhs_register_feedback_s0_15_s0_15_s0_15_s0_15():
    H = QobjEvo(sigmaz())
    c_ops = [QobjEvo(0.1 * destroy(2))]
    n_ops = [c_op.dag() * c_op for c_op in c_ops]
    rhs = _MCRHS(H, c_ops, n_ops)
    rhs._register_feedback('test_key', lambda: None)

def test_unpack_arguments_s0_16_s0_16_s0_16_s0_16():
    from qutip.solver.mcsolve import _unpack_arguments

    def func(a, b, c=0):
        return a + b + c
    unpacked = _unpack_arguments(func, ('a', 'b'))
    result = unpacked((1, 2), c=3)
    assert result == 6

def test_unpack_arguments_kwargs_override_s0_17_s0_17_s0_17_s0_17():
    from qutip.solver.mcsolve import _unpack_arguments

    def func(a, b):
        return a * b
    unpacked = _unpack_arguments(func, ('a', 'b'))
    result = unpacked((3, 4))
    assert result == 12

def test_integrate_collapses_when_norm_equals_target_norm_s1_1_s0_18_s0_18():
    from qutip.solver.mcsolve import MCIntegrator
    from qutip.core import data as _data

    class FakeIntegrator:

        def __init__(self):
            self.calls = 0
            self.state = 1.0

        def get_state(self, copy=False):
            return (0.0, self.state)

        def mcstep(self, t, copy=False):
            self.calls += 1
            return (1.0, 0.5)

    class FakeMCIntegrator(MCIntegrator):

        def __init__(self):
            self._integrator = FakeIntegrator()
            self.target_norm = 0.5
            self.collapse_called = False
            self.collapse_time = None

        def _prob_func(self, state):
            return state

        def _norm_func(self, state):
            return 1.0

        def _find_collapse_time(self, norm_old, norm, t_old, t_step):
            return (0.5, 0.25)

        def _do_collapse(self, t_col, state):
            self.collapse_called = True
            self.collapse_time = t_col
            self._integrator.state = 1.0
            self._integrator.get_state = lambda copy=False: (1.0, 1.0)
    obj = FakeMCIntegrator()
    orig_mul = _data.mul
    _data.mul = lambda x, y: x * y
    try:
        t_old, y_old = obj.integrate(1.0)
    finally:
        _data.mul = orig_mul
    assert obj.collapse_called is True
    assert obj.collapse_time == 0.5
    assert t_old == 1.0

def test_mcintegrator_init_is_set_false_s1_1_s0_19():
    from qutip.solver.mcsolve import MCIntegrator
    from qutip import QobjEvo, sigmaz, destroy

    class FakeIntegrator:
        method = 'fake'

    class FakeSystem:
        c_ops = [QobjEvo(0.1 * destroy(2))]
        n_ops = [c_ops.dag() * c_ops for c_ops in c_ops]
    obj = MCIntegrator(FakeIntegrator(), FakeSystem())
    assert obj._is_set is False

# === Segment 1 ===
def test_mcintegrator_run_iterates_from_second_time_s1_1():
    from qutip.solver.mcsolve import MCIntegrator

    class FakeMCIntegrator(MCIntegrator):

        def __init__(self):
            self.integrated = []

        def integrate(self, t, copy=False):
            self.integrated.append(t)
            return t
    obj = FakeMCIntegrator()
    tlist = [0.0, 1.0, 2.0, 3.0]
    results = list(obj.run(tlist))
    assert obj.integrated == [1.0, 2.0, 3.0]
    assert results == [1.0, 2.0, 3.0]
