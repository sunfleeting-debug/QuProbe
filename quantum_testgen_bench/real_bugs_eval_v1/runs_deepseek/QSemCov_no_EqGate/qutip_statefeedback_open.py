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
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity, spre, spost, QobjEvo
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

def test_qsc_r1_tds_solver_options_all_keys_present_s1_1():
    """Verify all 16 solver_options keys exist with correct defaults."""
    opts = MCSolver.solver_options
    expected_keys = {'progress_bar', 'progress_kwargs', 'store_final_state', 'store_states', 'keep_runs_results', 'map', 'mpi_options', 'num_cpus', 'bitgenerator', 'method', 'mc_corr_eps', 'norm_steps', 'norm_t_tol', 'norm_tol', 'norm_min_step', 'improved_sampling'}
    assert set(opts.keys()) == expected_keys
    assert opts['progress_bar'] == 'text'
    assert opts['progress_kwargs'] == {'chunk_size': 10}
    assert opts['store_final_state'] is False
    assert opts['store_states'] is None
    assert opts['keep_runs_results'] is False
    assert opts['map'] == 'serial'
    assert opts['mpi_options'] == {}
    assert opts['num_cpus'] is None
    assert opts['bitgenerator'] is None
    assert opts['method'] == 'vern7'
    assert opts['mc_corr_eps'] == 1e-10
    assert opts['norm_steps'] == 25
    assert opts['norm_t_tol'] == 1e-06
    assert opts['norm_tol'] == 0.0001
    assert opts['norm_min_step'] == 0.1
    assert opts['improved_sampling'] is False

def test_qsc_r1_unpack_arguments_exact_s1_2():
    """_unpack_arguments rearranges positional args into kwargs."""
    calls = []

    def f(a, b, c=0):
        calls.append((a, b, c))
        return a + b + c
    unpacked = _unpack_arguments(f, ('a', 'b'))
    result = unpacked([1, 2], c=3)
    assert result == 6
    assert calls == [(1, 2, 3)]
    result2 = unpacked([10, 20])
    assert result2 == 30
    assert calls[-1] == (10, 20, 0)

def test_qsc_r1_mcsolve_no_c_ops_delegates_to_mesolve_s1_3():
    """mcsolve with no c_ops delegates to mesolve."""
    H = sigmaz()
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 0.5, 5)
    res = mcsolve(H, psi0, tlist, c_ops=[])
    assert res is not None

def test_qsc_r1_mcsolve_type_error_non_qobj_state_s1_4():
    """mcsolve raises TypeError for non-Qobj state."""
    H = sigmaz()
    c = sigmam()
    tlist = np.linspace(0, 0.5, 5)
    with pytest.raises(TypeError, match='must be a Qobj'):
        mcsolve(H, np.array([1.0, 0.0]), tlist, c_ops=[c])

def test_qsc_r1_mcsolve_type_error_ntraj_list_s1_5():
    """mcsolve raises TypeError for list ntraj."""
    H = sigmaz()
    c = sigmam()
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 0.5, 5)
    with pytest.raises(TypeError, match='ntraj must be an integer'):
        mcsolve(H, psi0, tlist, c_ops=[c], ntraj=[1, 2])

def test_qsc_r1_collapse_feedback_s1_6():
    """MCSolver.CollapseFeedback returns a _CollapseFeedback instance."""
    fb = MCSolver.CollapseFeedback()
    assert fb is not None
    fb2 = MCSolver.CollapseFeedback(default=[(0.0, 0)])
    assert fb2 is not None

def test_qsc_r1_state_feedback_s1_7():
    """MCSolver.StateFeedback returns feedback objects."""
    fb = MCSolver.StateFeedback()
    assert fb is not None
    fb_raw = MCSolver.StateFeedback(raw_data=True)
    assert fb_raw is not None
    fb_open = MCSolver.StateFeedback(open=True)
    assert fb_open is not None

def test_qsc_r1_avail_integrators_s1_8():
    """MCSolver.avail_integrators returns a dict of integrators."""
    integs = MCSolver.avail_integrators()
    assert isinstance(integs, dict)
    assert 'vern7' in integs
    assert 'dop853' in integs

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.solver.multitrajresult import McResult

def _complex_ket_s2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi, dims=[[2], [1]])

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

def test_qsc_r2_solver_options_keys_exist_and_defaults_s2_1():
    """Every key in MCSolver.solver_options must be present with exact default."""
    opts = MCSolver.solver_options
    expected = {'progress_bar': 'text', 'progress_kwargs': {'chunk_size': 10}, 'store_final_state': False, 'store_states': None, 'keep_runs_results': False, 'map': 'serial', 'mpi_options': {}, 'num_cpus': None, 'bitgenerator': None, 'method': 'vern7', 'mc_corr_eps': 1e-10, 'norm_steps': 25, 'norm_t_tol': 1e-06, 'norm_tol': 0.0001, 'norm_min_step': 0.1, 'improved_sampling': False}
    for k, v in expected.items():
        assert k in opts, f'missing key {k}'
        assert opts[k] == v, f'key {k}: {opts[k]!r} != {v!r}'

def test_qsc_r2_mcsolve_no_c_ops_equals_mesolve_s2_2():
    """mcsolve with no c_ops delegates to mesolve (L173-182)."""
    H = sigmaz() * 0.5
    psi0 = _complex_ket_s2()
    tlist = np.linspace(0, 0.3, 5)
    res_mc = mcsolve(H, psi0, tlist, [], ntraj=1, seeds=42)
    res_me = mesolve(H, psi0, tlist)
    for k in res_me.e_data:
        np.testing.assert_allclose(np.asarray(res_mc.e_data[k]), np.asarray(res_me.e_data[k]), rtol=1e-06, atol=1e-08)

def test_qsc_r2_mcsolve_requires_qobj_state_s2_3():
    """L184-188: non-Qobj state raises TypeError."""
    H = sigmaz() * 0.5
    tlist = np.linspace(0, 0.2, 4)
    with pytest.raises(TypeError, match='Qobj'):
        mcsolve(H, np.array([1.0, 0.0]), tlist, [0.1 * sigmam()], ntraj=1)

def test_qsc_r2_mcsolve_ntraj_list_raises_s2_4():
    """L189-193: ntraj list raises TypeError."""
    H = sigmaz() * 0.5
    psi0 = _complex_ket_s2()
    tlist = np.linspace(0, 0.2, 4)
    with pytest.raises(TypeError, match='ntraj'):
        mcsolve(H, psi0, tlist, [0.1 * sigmam()], ntraj=[1, 2])

def test_qsc_r2_unpack_arguments_basic_s2_5():
    """_unpack_arguments rearranges positional args into kwargs."""

    def f(a, b):
        return a + b
    g = _unpack_arguments(f, ('a', 'b'))
    assert g([1, 2]) == 3
    assert g([10, 20]) == 30

def test_qsc_r2_unpack_arguments_with_kwargs_s2_6():
    """_unpack_arguments passes through extra kwargs."""

    def f(a, b, c=0):
        return a + b + c
    g = _unpack_arguments(f, ('a', 'b'))
    assert g([1, 2], c=10) == 13

def test_qsc_r2_collapse_feedback_s2_7():
    """CollapseFeedback returns a _CollapseFeedback instance."""
    fb = MCSolver.CollapseFeedback()
    assert fb is not None
    fb2 = MCSolver.CollapseFeedback(default=[(0.0, 0)])
    assert fb2 is not None

def test_qsc_r2_state_feedback_s2_8():
    """StateFeedback returns feedback objects."""
    fb = MCSolver.StateFeedback()
    assert fb is not None
    fb_raw = MCSolver.StateFeedback(raw_data=True)
    assert fb_raw is not None

def test_qsc_r2_avail_integrators_contains_vern7_s2_9():
    """avail_integrators includes vern7."""
    av = MCSolver.avail_integrators()
    assert 'vern7' in av

def test_qsc_r2_solver_class_attributes_s2_10():
    """MCSolver class attributes are correct."""
    assert MCSolver.name == 'mcsolve'
    assert MCSolver._resultclass is McResult
    assert MCSolver._mc_integrator_class is MCIntegrator

def test_qsc_r2_mc_integrator_name_s2_11():
    """MCIntegrator.name is 'mcsolve'."""
    assert MCIntegrator.name == 'mcsolve'
