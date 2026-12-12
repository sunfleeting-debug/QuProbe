# === Segment 0 ===
import numpy as np
import pytest
import warnings
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, destroy, basis, ket2dm, tensor, qeye
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _as_evo(op):
    if isinstance(op, QobjEvo):
        return op
    return QobjEvo(op)

def _make_rhs(H=None, c_ops=None, sc_ops=None, issuper=False):
    """Build a minimal RHS-like object compatible with RouchonSODE."""
    if H is None:
        H = sigmaz() * 0.5
    if c_ops is None:
        c_ops = []
    if sc_ops is None:
        sc_ops = [sigmax()]
    H = _as_evo(H)
    c_ops = [_as_evo(op) for op in c_ops]
    sc_ops = [_as_evo(op) for op in sc_ops]

    class _RHS:

        def __init__(self):
            self.H = H
            self.c_ops = c_ops
            self.sc_ops = sc_ops
            self.issuper = issuper
            self._feedback = None

        def _register_feedback(self, wiener):
            self._feedback = wiener
    return _RHS()

def _make_integrator(H=None, c_ops=None, sc_ops=None, issuper=False, options=None):
    rhs = _make_rhs(H=H, c_ops=c_ops, sc_ops=sc_ops, issuper=issuper)
    if options is None:
        options = {}
    return RouchonSODE(rhs, options)

def test_rouchon_initialization_defaults_s0_1():
    integ = _make_integrator()
    assert integ.options['dt'] == 0.0001
    assert integ.options['tol'] == 1e-07
    assert integ.num_collapses == 1
    assert integ._issuper is False
    assert integ.H is not None
    assert integ.M is not None

def test_rouchon_initialization_custom_options_s0_2():
    integ = _make_integrator(options={'dt': 0.01, 'tol': 1e-05})
    assert integ.options['dt'] == 0.01
    assert integ.options['tol'] == 1e-05

def test_rouchon_rejects_premade_liouvillian_s0_3():
    L = qutip.liouvillian(sigmaz(), [sigmax()])
    rhs = _make_rhs(H=L, sc_ops=[sigmax()])
    with pytest.raises(TypeError):
        RouchonSODE(rhs, {})

def test_rouchon_make_operators_structure_s0_4():
    integ = _make_integrator(sc_ops=[sigmax(), sigmay()])
    assert integ.num_collapses == 2
    assert len(integ.cpcds) == 2
    assert len(integ.scc) == 2
    assert len(integ.scc[0]) == 1
    assert len(integ.scc[1]) == 2

def test_rouchon_options_setter_s0_5():
    integ = _make_integrator()
    integ.options = {'dt': 0.005}
    assert integ.options['dt'] == 0.005

# === Segment 1 ===
import numpy as np
import pytest
import warnings
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, qeye, destroy, basis, ket2dm
from qutip.core import data as _data
from qutip.solver.sode.rouchon import RouchonSODE
from qutip.solver.sode._noise import Wiener

def _make_rhs_s1(H=None, c_ops=None, sc_ops=None, issuper=False):
    """Helper to build a minimal RHS-like object for RouchonSODE."""
    if H is None:
        H = sigmaz() * 0.5
    if c_ops is None:
        c_ops = []
    if sc_ops is None:
        sc_ops = [sigmaz() * 0.1]

    class _RHS:

        def __init__(self):
            self.H = H if isinstance(H, QobjEvo) else QobjEvo(H)
            self.c_ops = [c if isinstance(c, QobjEvo) else QobjEvo(c) for c in c_ops]
            self.sc_ops = [s if isinstance(s, QobjEvo) else QobjEvo(s) for s in sc_ops]
            self.issuper = issuper
            self._feedback = None

        def _register_feedback(self, wiener):
            self._feedback = wiener
    return _RHS()

def _make_integrator_s1(H=None, c_ops=None, sc_ops=None, issuper=False, options=None):
    rhs = _make_rhs_s1(H=H, c_ops=c_ops, sc_ops=sc_ops, issuper=issuper)
    opts = options if options is not None else {}
    return RouchonSODE(rhs, opts)

def test_rouchon_default_options_s1_1():
    integ = _make_integrator_s1()
    assert integ.options['dt'] == 0.0001
    assert integ.options['tol'] == 1e-07

def test_rouchon_custom_options_s1_2():
    integ = _make_integrator_s1(options={'dt': 0.01, 'tol': 0.001})
    assert integ.options['dt'] == 0.01
    assert integ.options['tol'] == 0.001

def test_rouchon_premade_liouvillian_raises_s1_3():
    L = Qobj(np.zeros((4, 4)), dims=[[[2], [2]], [[2], [2]]], superrep='super')
    rhs = _make_rhs_s1(H=L, sc_ops=[sigmaz() * 0.1])
    with pytest.raises(TypeError):
        RouchonSODE(rhs, {})

def test_rouchon_no_sc_ops_s1_4():
    integ = _make_integrator_s1(sc_ops=[])
    assert integ.num_collapses == 0
    assert integ.scc == []

def test_rouchon_multiple_sc_ops_scc_structure_s1_5():
    sc_ops = [sigmaz() * 0.1, sigmax() * 0.1, sigmay() * 0.1]
    integ = _make_integrator_s1(sc_ops=sc_ops)
    assert integ.num_collapses == 3
    assert len(integ.scc) == 3
    assert len(integ.scc[0]) == 1
    assert len(integ.scc[1]) == 2
    assert len(integ.scc[2]) == 3

def test_rouchon_reset_before_set_does_nothing_s1_6():
    integ = _make_integrator_s1()
    integ.reset(hard=False)

def test_rouchon_options_setter_updates_s1_7():
    integ = _make_integrator_s1()
    integ.options = {'dt': 0.05}
    assert integ.options['dt'] == 0.05
