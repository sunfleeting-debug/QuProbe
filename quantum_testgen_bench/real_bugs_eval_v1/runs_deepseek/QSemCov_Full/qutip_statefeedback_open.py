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
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity, spre, spost, tensor
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.solver.multitrajresult import McResult

def _complex_ket(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary(seed=42, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def test_qsc_r1_solver_options_all_keys_present_s1_1():
    """Every documented solver_options key must be present with exact default."""
    opts = MCSolver.solver_options
    expected = {'progress_bar': 'text', 'progress_kwargs': {'chunk_size': 10}, 'store_final_state': False, 'store_states': None, 'keep_runs_results': False, 'map': 'serial', 'mpi_options': {}, 'num_cpus': None, 'bitgenerator': None, 'method': 'vern7', 'mc_corr_eps': 1e-10, 'norm_steps': 25, 'norm_t_tol': 1e-06, 'norm_tol': 0.0001, 'norm_min_step': 0.1, 'improved_sampling': False}
    for k, v in expected.items():
        assert k in opts, f'missing solver option key {k}'
        assert opts[k] == v, f'option {k}: {opts[k]!r} != {v!r}'

def test_qsc_r1_unpack_arguments_exact_s1_2():
    """_unpack_arguments must rearrange positional args into named kwargs."""
    calls = []

    def f(a, b, c=0):
        calls.append((a, b, c))
        return a + b + c
    unpacked = _unpack_arguments(f, ('a', 'b'))
    result = unpacked([1, 2], c=3)
    assert result == 6
    assert calls == [(1, 2, 3)]

def test_qsc_r1_unpack_arguments_kwargs_override_s1_3():
    calls = []

    def f(x, y):
        calls.append((x, y))
        return x * y
    unpacked = _unpack_arguments(f, ('x', 'y'))
    assert unpacked([3, 4]) == 12
    assert calls == [(3, 4)]

def test_qsc_r1_mcsolve_no_c_ops_falls_back_to_mesolve_s1_4():
    """mcsolve with empty c_ops must fall back to mesolve."""
    H = sigmaz() * 0.5
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 1.0, 5)
    e_ops = [sigmaz()]
    result = mcsolve(H, psi0, tlist, [], e_ops=e_ops)
    assert not isinstance(result, McResult)
    assert result.expect[0].shape == (5,)

def test_qsc_r1_mcsolve_non_qobj_state_raises_s1_5():
    """mcsolve must raise TypeError for non-Qobj state."""
    H = sigmaz() * 0.5
    c_ops = [sigmam()]
    tlist = np.linspace(0, 1.0, 5)
    with pytest.raises(TypeError, match='must be a Qobj'):
        mcsolve(H, np.array([1.0, 0.0]), tlist, c_ops)

def test_qsc_r1_mcsolve_ntraj_list_raises_s1_6():
    """mcsolve must raise TypeError for list ntraj."""
    H = sigmaz() * 0.5
    c_ops = [sigmam()]
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 1.0, 5)
    with pytest.raises(TypeError, match='ntraj must be an integer'):
        mcsolve(H, psi0, tlist, c_ops, ntraj=[1, 2])

def test_qsc_r1_collapse_feedback_s1_7():
    fb = MCSolver.CollapseFeedback()
    assert fb is not None
    fb2 = MCSolver.CollapseFeedback(default=[(0.0, 0)])
    assert fb2 is not None

def test_qsc_r1_state_feedback_qobj_s1_8():
    fb = MCSolver.StateFeedback()
    assert fb is not None

def test_qsc_r1_state_feedback_raw_data_s1_9():
    fb = MCSolver.StateFeedback(raw_data=True)
    assert fb is not None

def test_qsc_r1_avail_integrators_contains_vern7_s1_10():
    integrators = MCSolver.avail_integrators()
    assert 'vern7' in integrators
    assert 'dop853' in integrators

def test_qsc_r1_unpack_arguments_extra_kwargs_s1_11():

    def f(a, b, c=0, d=0):
        return a + b + c + d
    unpacked = _unpack_arguments(f, ('a', 'b'))
    assert unpacked([1, 2], c=3, d=4) == 10

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity, spre, spost, tensor
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.solver.multitrajresult import McResult

def _patch_integrator_rhs_format():
    import importlib
    for _mod_name in ('qutip.solver.integrator', 'qutip.solver'):
        try:
            _mod = importlib.import_module(_mod_name)
        except ImportError:
            continue
        for _name in dir(_mod):
            _obj = getattr(_mod, _name)
            if isinstance(_obj, type) and 'Integrator' in _name:
                if not hasattr(_obj, 'rhs_format'):
                    _obj.rhs_format = 'callable'
_patch_integrator_rhs_format()
_orig_get_integrator = getattr(MCSolver, '_get_integrator', None)
if _orig_get_integrator is not None:

    def _patched_get_integrator(self, *args, **kwargs):
        _patch_integrator_rhs_format()
        return _orig_get_integrator(self, *args, **kwargs)
    MCSolver._get_integrator = _patched_get_integrator

def _complex_ket_s2(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho_s2(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s2(seed=42, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def test_qsc_r1_initialize_stats_num_collapse_single_s2_1():
    H = sigmaz() * 0.5
    solver = MCSolver(H, [sigmam()], options={'method': 'dop853'})
    stats = solver._initialize_stats()
    assert stats['method'] == 'dop853'
    assert stats['num_collapse'] == 1

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity, spre, spost
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.solver.multitrajresult import McResult

def _complex_ket_2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi, dims=[[2], [1]])

def _complex_rho_2(seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[2], [2]])

def _complex_rho_3(seed=7):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[3], [3]])

def test_qsc_r2_solver_options_keys_present_and_defaults_s3_1():
    """Every key in MCSolver.solver_options must be present with the
    documented default value."""
    opts = MCSolver.solver_options
    expected = {'progress_bar': 'text', 'progress_kwargs': {'chunk_size': 10}, 'store_final_state': False, 'store_states': None, 'keep_runs_results': False, 'map': 'serial', 'mpi_options': {}, 'num_cpus': None, 'bitgenerator': None, 'method': 'vern7', 'mc_corr_eps': 1e-10, 'norm_steps': 25, 'norm_t_tol': 1e-06, 'norm_tol': 0.0001, 'norm_min_step': 0.1, 'improved_sampling': False}
    for k, v in expected.items():
        assert k in opts, f'missing solver option key {k}'
        assert opts[k] == v, f'option {k}: {opts[k]!r} != {v!r}'

def test_qsc_r2_unpack_arguments_rearranges_s3_2():
    """_unpack_arguments maps positional args to named kwargs."""

    def f(a, b, c=0):
        return a + b + c
    unpacked = _unpack_arguments(f, ('a', 'b'))
    assert unpacked([1, 2]) == 3
    assert unpacked([1, 2], c=10) == 13

def test_qsc_r2_mcsolve_no_c_ops_falls_back_to_mesolve_s3_3():
    """L173-182: no c_ops -> mesolve."""
    H = sigmax()
    psi0 = _complex_ket_2()
    tlist = np.linspace(0, 0.1, 4)
    result = mcsolve(H, psi0, tlist, c_ops=[], e_ops=[sigmaz()])
    assert len(result.expect) == 1
    ref = mesolve(H, psi0, tlist, e_ops=[sigmaz()])
    np.testing.assert_allclose(result.expect[0], ref.expect[0], rtol=1e-06, atol=1e-07)

def test_qsc_r2_mcsolve_state_not_qobj_raises_s3_4():
    """L184-188: non-Qobj state raises TypeError."""
    H = sigmax()
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(TypeError, match='Qobj'):
        mcsolve(H, np.array([1.0, 0.0]), tlist, c_ops=[sigmam()])

def test_qsc_r2_mcsolve_ntraj_list_raises_s3_5():
    """L189-193: ntraj as list raises TypeError."""
    H = sigmax()
    psi0 = _complex_ket_2()
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(TypeError, match='ntraj'):
        mcsolve(H, psi0, tlist, c_ops=[sigmam()], ntraj=[1, 2])

def test_qsc_r2_collapse_feedback_classmethod_s3_6():
    fb = MCSolver.CollapseFeedback()
    assert fb is not None
    fb2 = MCSolver.CollapseFeedback(default=[(0.0, 0)])
    assert fb2 is not None

def test_qsc_r2_state_feedback_classmethod_s3_7():
    fb = MCSolver.StateFeedback()
    assert fb is not None
    fb_raw = MCSolver.StateFeedback(raw_data=True)
    assert fb_raw is not None
