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

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.solver.multitrajresult import McResult

def _complex_ket(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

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
    return U

def test_fceg_r1_mcsolve_no_cops_matches_mesolve_complex_s1_1():
    """[I1]+[O1]: mcsolve with no c_ops delegates to mesolve; compare complex
    expectation values against explicit unitary evolution."""
    psi = _complex_ket(2, seed=1)
    H = Qobj(0.5 * sigmax() + 0.3 * sigmay() + 0.2 * sigmaz())
    tlist = np.linspace(0, 1.0, 6)
    e_ops = [sigmax(), sigmay(), sigmaz()]
    res_mc = mcsolve(H, psi, tlist, c_ops=[], e_ops=e_ops, ntraj=1, seeds=42)
    res_me = mesolve(H, psi, tlist, c_ops=[], e_ops=e_ops)
    for i in range(3):
        np.testing.assert_allclose(np.asarray(res_mc.expect[i]), np.asarray(res_me.expect[i]), rtol=1e-06, atol=1e-07)

def test_fceg_r1_mcsolve_requires_qobj_state_s1_2():
    """[O4]: mcsolve raises TypeError when state is not a Qobj (with c_ops)."""
    H = Qobj(sigmaz())
    c_ops = [0.1 * sigmam()]
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(TypeError):
        mcsolve(H, np.array([1.0, 0.0]), tlist, c_ops=c_ops, ntraj=1, seeds=42)

def test_fceg_r1_mcsolve_ntraj_list_raises_s1_3():
    """[O4]: mcsolve raises TypeError when ntraj is a list."""
    psi = _complex_ket(2, seed=3)
    H = Qobj(sigmaz())
    c_ops = [0.1 * sigmam()]
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(TypeError):
        mcsolve(H, psi, tlist, c_ops=c_ops, ntraj=[1, 2], seeds=42)

def test_fceg_r1_unpack_arguments_rearranges_s1_4():
    """[O1]: _unpack_arguments maps positional args to keyword names."""

    def f(a, b, c=0):
        return a + b + c
    g = _unpack_arguments(f, ('a', 'b'))
    assert g([1, 2]) == 3
    assert g([1, 2], c=10) == 13

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.solver.multitrajresult import McResult

def _rng(seed=42):
    return np.random.default_rng(seed)

def _complex_ket_s2(d=2, seed=42):
    rng = _rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_ham(d=2, seed=42):
    rng = _rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def _complex_cops(d=2, seed=42):
    rng = _rng(seed + 1)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return [Qobj(A, dims=[[d], [d]])]

def test_fceg_r2_no_cops_reduces_to_mesolve_s2_1():
    H = _complex_ham(2, seed=7)
    psi = _complex_ket_s2(2, seed=11)
    tlist = np.linspace(0, 0.5, 6)
    e_ops = [sigmax(), sigmay(), sigmaz()]
    mc_res = mcsolve(H, psi, tlist, c_ops=[], e_ops=e_ops, ntraj=1, seeds=42)
    me_res = mesolve(H, psi, tlist, c_ops=[], e_ops=e_ops)
    for i in range(len(e_ops)):
        np.testing.assert_allclose(np.asarray(mc_res.expect[i], dtype=complex), np.asarray(me_res.expect[i], dtype=complex), rtol=1e-06, atol=1e-07)

def test_fceg_r2_ntraj_list_raises_s2_2():
    H = _complex_ham(2, seed=1)
    psi = _complex_ket_s2(2, seed=2)
    c_ops = _complex_cops(2, seed=3)
    tlist = np.linspace(0, 0.2, 4)
    with pytest.raises(TypeError):
        mcsolve(H, psi, tlist, c_ops=c_ops, ntraj=[1, 2], seeds=42)

def test_fceg_r2_non_qobj_state_raises_s2_3():
    H = _complex_ham(2, seed=1)
    c_ops = _complex_cops(2, seed=3)
    tlist = np.linspace(0, 0.2, 4)
    with pytest.raises(TypeError):
        mcsolve(H, np.array([1.0, 0.0]), tlist, c_ops=c_ops, ntraj=1, seeds=42)

def test_fceg_r2_unpack_arguments_rearranges_s2_4():
    captured = {}

    def f(a, b, c=0):
        captured['a'] = a
        captured['b'] = b
        captured['c'] = c
        return a + b + c
    unpacked = _unpack_arguments(f, ('a', 'b'))
    result = unpacked([10, 20], c=5)
    assert result == 35
    assert captured == {'a': 10, 'b': 20, 'c': 5}

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.solver.multitrajresult import McResult
from qutip.core import QobjEvo

def _rng_s3(seed=42):
    return np.random.default_rng(seed)

def _complex_ket_s3(d=2, seed=42):
    rng = _rng_s3(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_ham_s3(d=2, seed=42):
    rng = _rng_s3(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def _complex_cops_s3(d=2, seed=42):
    rng = _rng_s3(seed + 1)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return [Qobj(A, dims=[[d], [d]])]

def test_fceg_r2_mcrhs_call_returns_rhs_s3_1():
    H = _complex_ham_s3(2, seed=4)
    c_ops = _complex_cops_s3(2, seed=6)
    rhs = -1j * QobjEvo(H)
    n_ops = [c.dag() * c for c in c_ops]
    mcrhs = _MCRHS(rhs, c_ops, n_ops)
    out = mcrhs()
    assert isinstance(out, QobjEvo)
    np.testing.assert_allclose(out(0).full(), rhs(0).full(), rtol=1e-06, atol=1e-07)

def test_fceg_r2_unsupported_method_raises_s3_2():
    H = _complex_ham_s3(2, seed=8)
    c_ops = _complex_cops_s3(2, seed=10)
    with pytest.raises((ValueError, KeyError)):
        MCSolver(H, c_ops, options={'method': 'not_a_real_method'})

def test_fceg_r2_nonconstant_matrix_integrator_raises_s3_3():
    H = [[sigmax(), lambda t, args: 1.0 + 0.1 * t]]
    c_ops = _complex_cops_s3(2, seed=12)
    with pytest.raises((TypeError, ValueError, AttributeError)):
        solver = MCSolver(H, c_ops, options={'method': 'euler'})
        solver._get_integrator()
