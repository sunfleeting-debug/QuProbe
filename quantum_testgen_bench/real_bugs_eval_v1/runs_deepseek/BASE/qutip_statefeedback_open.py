# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.solver.multitrajresult import McResult

def _qubit_setup():
    """Simple 2-level system: H = 0.5*w*sigmaz, c_ops = [sqrt(g)*sigmam]."""
    w = 1.0
    g = 0.1
    H = 0.5 * w * sigmaz()
    c_ops = [np.sqrt(g) * sigmam()]
    psi0 = basis(2, 0)
    return (H, c_ops, psi0)

def _tlist(n=6, tmax=1.0):
    return np.linspace(0.0, tmax, n)

def test_mcsolve_no_collapse_ops_falls_back_to_mesolve_s0_1():
    H, _, psi0 = _qubit_setup()
    tlist = _tlist()
    e_ops = [sigmaz()]
    res = mcsolve(H, psi0, tlist, [], e_ops=e_ops, ntraj=5, seeds=42)
    res_me = mesolve(H, psi0, tlist, [], e_ops=e_ops)
    assert np.allclose(res.expect[0], res_me.expect[0])

def test_mcsolve_ntraj_list_raises_s0_2():
    H, c_ops, psi0 = _qubit_setup()
    tlist = _tlist()
    with pytest.raises(TypeError):
        mcsolve(H, psi0, tlist, c_ops, ntraj=[1, 2], seeds=42)

def test_mcsolve_non_qobj_state_raises_s0_3():
    H, c_ops, _ = _qubit_setup()
    tlist = _tlist()
    with pytest.raises(TypeError):
        mcsolve(H, np.array([1.0, 0.0]), tlist, c_ops, ntraj=2, seeds=42)

def test_mcsolver_avail_integrators_s0_4():
    integrators = MCSolver.avail_integrators()
    assert 'vern7' in integrators
    assert 'dop853' in integrators

def test_mcsolver_collapse_feedback_s0_5():
    fb = MCSolver.CollapseFeedback()
    assert fb is not None

def test_mcsolver_state_feedback_s0_6():
    fb = MCSolver.StateFeedback()
    assert fb is not None
    fb_raw = MCSolver.StateFeedback(raw_data=True)
    assert fb_raw is not None

def test_unpack_arguments_s0_7():

    def f(a, b, c=0):
        return a + b + c
    unpacked = _unpack_arguments(f, ('a', 'b'))
    assert unpacked([1, 2], c=3) == 6
    assert unpacked([10, 20]) == 30
