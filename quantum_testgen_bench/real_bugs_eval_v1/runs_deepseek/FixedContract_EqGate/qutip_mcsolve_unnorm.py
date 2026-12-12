# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.core import QobjEvo

def _qubit_setup():
    """Simple 2-level system: H = 0.5*w*sigmaz, c_ops = [sqrt(g)*sigmam]."""
    w = 1.0
    g = 0.3
    H = 0.5 * w * sigmaz()
    c_ops = [np.sqrt(g) * sigmam()]
    return (H, c_ops)

def _tlist(n=6, tmax=1.0):
    return np.linspace(0.0, tmax, n)

def test_mcsolve_no_collapse_returns_mesolve_result_s0_1():
    """With no c_ops, mcsolve should delegate to mesolve."""
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    tlist = _tlist()
    res_mc = mcsolve(H, psi0, tlist, [], e_ops=[sigmaz()], ntraj=1, seeds=42)
    res_me = mesolve(H, psi0, tlist, [], e_ops=[sigmaz()])
    np.testing.assert_allclose(res_mc.expect[0], res_me.expect[0], atol=1e-08)

def test_mcsolve_requires_qobj_state_s0_2():
    H = 0.5 * sigmaz()
    c_ops = [sigmam()]
    tlist = _tlist()
    with pytest.raises(TypeError):
        mcsolve(H, np.array([1.0, 0.0]), tlist, c_ops, ntraj=1, seeds=42)

def test_mcsolve_rejects_list_ntraj_s0_3():
    H = 0.5 * sigmaz()
    c_ops = [sigmam()]
    tlist = _tlist()
    with pytest.raises(TypeError):
        mcsolve(H, basis(2, 0), tlist, c_ops, ntraj=[1, 2], seeds=42)

def test_mcsolve_deterministic_with_seed_s0_4():
    H, c_ops = _qubit_setup()
    psi0 = basis(2, 0)
    tlist = _tlist()
    r1 = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=4, seeds=123)
    r2 = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=4, seeds=123)
    np.testing.assert_allclose(r1.expect[0], r2.expect[0], atol=1e-12)

def test_mcsolve_keep_runs_results_s0_5():
    H, c_ops = _qubit_setup()
    psi0 = basis(2, 0)
    tlist = _tlist()
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=3, seeds=42, options={'keep_runs_results': True})
    assert len(res.runs_expect) == 1
    assert len(res.runs_expect[0]) == 3
    for run in res.runs_expect[0]:
        assert run.shape == (len(tlist),)

def test_mcsolver_construction_and_options_s0_6():
    H, c_ops = _qubit_setup()
    solver = MCSolver(H, c_ops)
    assert solver.name == 'mcsolve'
    assert solver._num_collapse == 1
    assert solver.options['method'] == 'vern7'
    assert solver.options['mc_corr_eps'] == 1e-10
    assert solver.options['norm_steps'] == 25

def test_mcsolver_accepts_single_c_op_s0_7():
    H = 0.5 * sigmaz()
    solver = MCSolver(H, sigmam())
    assert solver._num_collapse == 1

def test_mcsolver_run_returns_mcresult_s0_8():
    H, c_ops = _qubit_setup()
    solver = MCSolver(H, c_ops)
    psi0 = basis(2, 0)
    tlist = _tlist()
    res = solver.run(psi0, tlist, ntraj=4, e_ops=[sigmaz()], seeds=42)
    assert res.expect[0].shape == (len(tlist),)
    assert res.expect[0][0] > 0.9

def test_mcsolver_run_mixed_state_s0_9():
    H, c_ops = _qubit_setup()
    solver = MCSolver(H, c_ops)
    rho0 = 0.5 * ket2dm(basis(2, 0)) + 0.5 * ket2dm(basis(2, 1))
    tlist = _tlist()
    res = solver.run(rho0, tlist, ntraj=4, e_ops=[sigmaz()], seeds=42)
    assert res.expect[0].shape == (len(tlist),)
    assert abs(res.expect[0][0]) < 0.5

def test_mcsolver_run_mixed_list_initial_conditions_s0_10():
    H, c_ops = _qubit_setup()
    solver = MCSolver(H, c_ops)
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    tlist = _tlist()
    res = solver.run(ics, tlist, ntraj=[2, 2], e_ops=[sigmaz()], seeds=42)
    assert res.expect[0].shape == (len(tlist),)

def test_mcsolver_run_ntraj_list_with_pure_state_raises_s0_11():
    H, c_ops = _qubit_setup()
    solver = MCSolver(H, c_ops)
    tlist = _tlist()
    with pytest.raises(ValueError):
        solver.run(basis(2, 0), tlist, ntraj=[1, 2], seeds=42)

def test_mcsolver_improved_sampling_s0_12():
    H, c_ops = _qubit_setup()
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    psi0 = basis(2, 0)
    tlist = _tlist()
    res = solver.run(psi0, tlist, ntraj=4, e_ops=[sigmaz()], seeds=42)
    assert res.expect[0].shape == (len(tlist),)
    assert res.expect[0][0] > 0.9

def test_mcsolver_improved_sampling_mixed_s0_13():
    H, c_ops = _qubit_setup()
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    tlist = _tlist()
    res = solver.run(ics, tlist, ntraj=[2, 2], e_ops=[sigmaz()], seeds=42)
    assert res.expect[0].shape == (len(tlist),)

def test_mcsolver_avail_integrators_s0_14():
    integrators = MCSolver.avail_integrators()
    assert 'vern7' in integrators
    assert 'dop853' in integrators

def test_mcsolver_collapse_feedback_s0_15():
    fb = MCSolver.CollapseFeedback()
    assert fb is not None

def test_mcsolver_state_feedback_s0_16():
    fb = MCSolver.StateFeedback()
    assert fb is not None
    fb_raw = MCSolver.StateFeedback(raw_data=True)
    assert fb_raw is not None

def test_mcsolver_initialize_stats_s0_17():
    H, c_ops = _qubit_setup()
    solver = MCSolver(H, c_ops)
    stats = solver._initialize_stats()
    assert stats['method'] == 'vern7'
    assert stats['num_collapse'] == 1
    assert stats['solver'] == 'Master Equation Evolution'

def test_mcsolver_super_operator_input_s0_18():
    """H as a super-operator should be handled."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.3) * sigmam()]
    L = qutip.liouvillian(H, c_ops)
    solver = MCSolver(L, c_ops)
    assert solver._num_collapse == 1
    rho0 = ket2dm(basis(2, 0))
    tlist = _tlist()
    res = solver.run(rho0, tlist, ntraj=3, e_ops=[sigmaz()], seeds=42)
    assert res.expect[0].shape == (len(tlist),)

def test_mcintegrator_arguments_s0_19():
    H, c_ops = _qubit_setup()
    solver = MCSolver(H, c_ops)
    integ = solver._get_integrator()
    integ.arguments({'foo': 1.0})

def test_mcintegrator_integrator_options_s0_20():
    H, c_ops = _qubit_setup()
    solver = MCSolver(H, c_ops)
    integ = solver._get_integrator()
    opts = integ.integrator_options
    assert isinstance(opts, dict)

def test_mcrhs_call_and_arguments_s0_21():
    H, c_ops = _qubit_setup()
    solver = MCSolver(H, c_ops)
    rhs = solver.rhs
    assert isinstance(rhs, _MCRHS)
    assert rhs() is rhs.rhs
    rhs.arguments({'x': 1.0})

def test_unpack_arguments_s0_22():

    def f(a, b, c=0):
        return a + b + c
    g = _unpack_arguments(f, ('a', 'b'))
    assert g([1, 2], c=3) == 6

def test_mixed_state_target_tol_warns_s0_23():
    H, c_ops = _qubit_setup()
    solver = MCSolver(H, c_ops)
    rho0 = 0.5 * ket2dm(basis(2, 0)) + 0.5 * ket2dm(basis(2, 1))
    tlist = _tlist()
    with pytest.warns(UserWarning):
        solver.run(rho0, tlist, ntraj=2, e_ops=[sigmaz()], target_tol=0.1, seeds=42)

def test_mcsolve_time_dependent_hamiltonian_s0_24():
    H = [[0.5 * sigmaz(), lambda t, args: 1.0]]
    c_ops = [np.sqrt(0.3) * sigmam()]
    psi0 = basis(2, 0)
    tlist = _tlist()
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=3, seeds=42)
    assert res.expect[0].shape == (len(tlist),)

def test_mcsolve_multiple_c_ops_s0_25():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.2) * sigmam(), np.sqrt(0.1) * sigmap()]
    psi0 = basis(2, 0)
    tlist = _tlist()
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=4, seeds=42)
    assert res.expect[0].shape == (len(tlist),)
    assert res.expect[0][0] > 0.9

def test_mcsolve_three_level_s0_26():
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.3 * a]
    psi0 = basis(N, 2)
    tlist = _tlist()
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[num(N)], ntraj=4, seeds=42)
    assert res.expect[0].shape == (len(tlist),)
    assert res.expect[0][0] > 1.5
    assert res.expect[0][-1] < res.expect[0][0]

def test_restore_state_s0_27():
    H, c_ops = _qubit_setup()
    solver = MCSolver(H, c_ops)
    psi0 = basis(2, 0)
    tlist = _tlist()
    solver.run(psi0, tlist, ntraj=1, e_ops=[sigmaz()], seeds=42)
    assert 'dims' in solver._state_metadata

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.core import QobjEvo
from qutip.core.data import Dense

def _qubit_setup_s1():
    """Simple 2-level system: H = 0.5*w*sigmaz, c_ops = [sqrt(g)*sigmam]."""
    w = 1.0
    g = 0.3
    H = 0.5 * w * sigmaz()
    c_ops = [np.sqrt(g) * sigmam()]
    return (H, c_ops)

def _tlist_s1(n=6, tmax=1.0):
    return np.linspace(0.0, tmax, n)

def test_mcsolve_returns_mcresult_with_expected_structure_s1_1():
    H, c_ops = _qubit_setup_s1()
    psi0 = basis(2, 0)
    tlist = _tlist_s1()
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=5, seeds=42)
    assert len(res.times) == len(tlist)
    np.testing.assert_allclose(np.asarray(res.times), tlist)
    assert len(res.expect) == 1
    assert np.asarray(res.expect[0]).shape == (len(tlist),)
    assert res.expect[0][0] > 0.9
    assert res.expect[0][-1] < res.expect[0][0]

def test_mcsolve_collapse_records_s1_2():
    H, c_ops = _qubit_setup_s1()
    psi0 = basis(2, 0)
    tlist = _tlist_s1(n=8, tmax=2.0)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=3, seeds=42, options={'keep_runs_results': True})
    assert len(res.collapse) == 3
    for run in res.collapse:
        assert isinstance(run, list)
        for t, which in run:
            assert 0.0 <= t <= 2.0
            assert which == 0

def test_mcsolver_invalid_method_raises_s1_3():
    H, c_ops = _qubit_setup_s1()
    with pytest.raises(KeyError):
        MCSolver(H, c_ops, options={'method': 'not_a_method'})

def test_mcintegrator_prob_and_norm_funcs_s1_4():
    H, c_ops = _qubit_setup_s1()
    solver = MCSolver(H, c_ops)
    integ = solver._get_integrator()
    assert isinstance(integ, MCIntegrator)
    psi = Dense(basis(2, 0).full().ravel())
    assert abs(integ._prob_func(psi) - 1.0) < 1e-12
    assert abs(integ._norm_func(psi) - 1.0) < 1e-12

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmam, sigmap, sigmax, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS
from qutip.core import QobjEvo

def _qubit_setup_s2():
    w = 1.0
    g = 0.3
    H = 0.5 * w * sigmaz()
    c_ops = [np.sqrt(g) * sigmam()]
    return (H, c_ops)

def _tlist_s2(n=6, tmax=1.0):
    return np.linspace(0.0, tmax, n)

def test_mcsolve_no_collapse_uses_sesolve_path_s2_1():
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(5)
    res = mcsolve(H, psi0, tlist, [], e_ops=[sigmaz()], ntraj=1, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (5,)
    np.testing.assert_allclose(expect, np.ones(5), atol=1e-06)

def test_mcsolve_no_collapse_density_matrix_s2_2():
    H = 0.5 * sigmaz()
    rho0 = ket2dm(basis(2, 0))
    tlist = _tlist_s2(4)
    res = mcsolve(H, rho0, tlist, [], e_ops=[sigmaz()], ntraj=1, seeds=7)
    expect = np.asarray(res.expect[0])
    np.testing.assert_allclose(expect, np.ones(4), atol=1e-06)

def test_mcsolve_basic_qubit_normalization_s2_3():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(6)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=20, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (6,)
    assert np.all(expect <= 1.0 + 1e-06)
    assert np.all(expect >= -1.0 - 1e-06)
    assert expect[0] > expect[-1] - 1e-06

def test_mcsolve_run_with_list_of_initial_states_s2_4():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    psi1 = basis(2, 1)
    tlist = _tlist_s2(5)
    solver = MCSolver(H, c_ops)
    res = solver.run([(psi0, 0.5), (psi1, 0.5)], tlist, ntraj=10, e_ops=[sigmaz()], seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (5,)
    assert np.all(np.isfinite(expect))

def test_mcsolve_run_with_args_s2_5():
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    psi0 = basis(2, 0)
    tlist = _tlist_s2(5)
    solver = MCSolver(H, c_ops)
    res = solver.run(psi0, tlist, ntraj=5, e_ops=[sigmaz()], args={}, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (5,)

def test_mcsolve_run_with_target_tol_s2_6():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(5)
    solver = MCSolver(H, c_ops)
    res = solver.run(psi0, tlist, ntraj=50, e_ops=[sigmaz()], target_tol=0.5, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (5,)

def test_mcsolve_run_with_timeout_s2_7():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(5)
    solver = MCSolver(H, c_ops)
    res = solver.run(psi0, tlist, ntraj=100, e_ops=[sigmaz()], timeout=10.0, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (5,)

def test_mcintegrator_reset_soft_and_hard_s2_8():
    H, c_ops = _qubit_setup_s2()
    solver = MCSolver(H, c_ops)
    integrator = solver._get_integrator()
    integrator.reset(hard=False)
    integrator.reset(hard=True)

def test_mcintegrator_reset_default_s2_9():
    H, c_ops = _qubit_setup_s2()
    solver = MCSolver(H, c_ops)
    integrator = solver._get_integrator()
    integrator.reset()

def test_mcsolver_options_roundtrip_s2_10():
    H, c_ops = _qubit_setup_s2()
    solver = MCSolver(H, c_ops)
    opts = solver.options
    assert isinstance(opts, dict)
    solver.options = {'store_states': True}
    assert solver.options['store_states'] is True

def test_mcsolver_avail_integrators_s2_11():
    integrators = MCSolver.avail_integrators()
    assert isinstance(integrators, dict)
    assert len(integrators) > 0

def test_mcsolver_collapse_feedback_s2_12():
    fb = MCSolver.CollapseFeedback()
    assert fb is not None

def test_mcsolver_state_feedback_s2_13():
    fb = MCSolver.StateFeedback()
    assert fb is not None

def test_mcsolve_superoperator_hamiltonian_s2_14():
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam()]
    L = qutip.liouvillian(H, c_ops)
    psi0 = ket2dm(basis(2, 0))
    tlist = _tlist_s2(4)
    res = mcsolve(L, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=5, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)
    assert np.all(np.isfinite(expect))

def test_mcsolve_multiple_collapse_ops_s2_15():
    H = 0.5 * sigmaz()
    c_ops = [0.1 * sigmam(), 0.05 * sigmap()]
    psi0 = basis(2, 0)
    tlist = _tlist_s2(5)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=10, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (5,)
    assert np.all(np.isfinite(expect))

def test_mcsolve_seeds_list_s2_16():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=3, seeds=[1, 2, 3])
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_callable_e_ops_s2_17():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)

    def e_op(t, state):
        return qutip.expect(sigmaz(), state)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[e_op], ntraj=5, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)
    assert np.all(np.isfinite(expect))

def test_mcsolve_average_states_s2_18():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, ntraj=5, seeds=42, options={'store_states': True, 'keep_runs_results': False})
    avg = res.average_states
    assert avg is not None
    assert len(avg) == 4
    for rho in avg:
        assert rho.type == 'oper'
        assert rho.tr() == pytest.approx(1.0, abs=1e-06)

def test_mcsolve_photocurrent_s2_19():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(5)
    res = mcsolve(H, psi0, tlist, c_ops, ntraj=5, seeds=42, options={'store_states': True})
    assert res is not None
    expect = np.asarray(res.expect[0]) if res.expect else None
    assert res.num_trajectories == 5

def test_mcsolve_three_level_system_s2_20():
    H = qutip.Qobj(np.diag([0.0, 1.0, 2.0]))
    c_ops = [0.1 * qutip.Qobj(np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]]))]
    psi0 = basis(3, 0)
    tlist = _tlist_s2(5)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[qutip.num(3)], ntraj=5, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (5,)
    assert np.all(np.isfinite(expect))

def test_mcsolve_time_dependent_hamiltonian_s2_21():
    H = [[0.5 * sigmaz(), lambda t, args: 1.0]]
    c_ops = [0.1 * sigmam()]
    psi0 = basis(2, 0)
    tlist = _tlist_s2(5)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=5, seeds=42, args={})
    expect = np.asarray(res.expect[0])
    assert expect.shape == (5,)

def test_mcsolve_single_collapse_op_not_list_s2_22():
    H = 0.5 * sigmaz()
    c_op = 0.1 * sigmam()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_op, e_ops=[sigmaz()], ntraj=5, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_initial_density_matrix_s2_23():
    H, c_ops = _qubit_setup_s2()
    rho0 = ket2dm(basis(2, 0))
    tlist = _tlist_s2(4)
    res = mcsolve(H, rho0, tlist, c_ops, e_ops=[sigmaz()], ntraj=5, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)
    assert np.all(np.isfinite(expect))

def test_mcsolve_mixed_initial_state_s2_24():
    H, c_ops = _qubit_setup_s2()
    rho0 = 0.5 * ket2dm(basis(2, 0)) + 0.5 * ket2dm(basis(2, 1))
    tlist = _tlist_s2(4)
    res = mcsolve(H, rho0, tlist, c_ops, e_ops=[sigmaz()], ntraj=10, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)
    assert abs(expect[0]) < 0.5

def test_mcsolve_no_jump_probability_s2_25():
    H = 0.5 * sigmaz()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, [], e_ops=[sigmaz()], ntraj=3, seeds=42)
    expect = np.asarray(res.expect[0])
    np.testing.assert_allclose(expect, np.ones(4), atol=1e-06)

def test_mcsolve_ntraj_zero_s2_26():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=0, seeds=42)
    assert res.num_trajectories == 0

def test_mcsolve_keep_runs_results_false_s2_27():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=5, seeds=42, options={'keep_runs_results': False})
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)
    assert np.all(np.isfinite(expect))

def test_mcsolve_norm_tolerance_s2_28():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=5, seeds=42, options={'norm_t_tol': 1e-06, 'norm_tol': 1e-06})
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_improved_sampling_s2_29():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=5, seeds=42, options={'improved_sampling': True})
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_improved_sampling_kwargs_s2_30():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=5, seeds=42, options={'improved_sampling': {'improved_sampling': True}})
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_photocurrent_scheme_s2_31():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=5, seeds=42, options={'store_states': True, 'store_final_state': True})
    assert res.final_state is not None

def test_mcsolve_hermitian_e_ops_s2_32():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz(), sigmax()], ntraj=5, seeds=42)
    assert len(res.expect) == 2
    for e in res.expect:
        arr = np.asarray(e)
        assert arr.shape == (4,)
        assert np.all(np.isfinite(arr))

def test_mcsolve_ntraj_1_s2_33():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=1, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_2_s2_34():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=2, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_3_s2_35():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=3, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_4_s2_36():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=4, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_5_s2_37():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=5, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_6_s2_38():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=6, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_7_s2_39():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=7, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_8_s2_40():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=8, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_9_s2_41():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=9, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_10_s2_42():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=10, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_11_s2_43():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=11, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_12_s2_44():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=12, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_13_s2_45():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=13, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_14_s2_46():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=14, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_15_s2_47():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=15, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_16_s2_48():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=16, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_17_s2_49():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=17, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_18_s2_50():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=18, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_19_s2_51():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=19, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

def test_mcsolve_ntraj_20_s2_52():
    H, c_ops = _qubit_setup_s2()
    psi0 = basis(2, 0)
    tlist = _tlist_s2(4)
    res = mcsolve(H, psi0, tlist, c_ops, e_ops=[sigmaz()], ntraj=20, seeds=42)
    expect = np.asarray(res.expect[0])
    assert expect.shape == (4,)

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.core import QobjEvo

def _phase_ket():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return Qobj(psi, dims=[[2], [1]])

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
    return U

def test_fceg_r1_mcsolve_no_cops_matches_mesolve_s3_1():
    psi = _phase_ket()
    H = sigmaz() * 0.5 + 0.3 * sigmax()
    tlist = np.linspace(0, 0.5, 6)
    e_ops = [sigmaz(), sigmax()]
    res_mc = mcsolve(H, psi, tlist, [], e_ops=e_ops, ntraj=1, seeds=42)
    res_me = mesolve(H, psi, tlist, [], e_ops=e_ops)
    for i, e in enumerate(e_ops):
        np.testing.assert_allclose(res_mc.expect[i], res_me.expect[i], rtol=1e-06, atol=1e-07)

def test_fceg_r1_mcsolve_ntraj_list_raises_s3_2():
    psi = _phase_ket()
    H = sigmaz()
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(TypeError):
        mcsolve(H, psi, tlist, [sigmap()], ntraj=[1, 2], seeds=42)

def test_fceg_r1_mcsolve_state_not_qobj_raises_s3_3():
    H = sigmaz()
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(TypeError):
        mcsolve(H, np.array([1.0, 0.0]), tlist, [sigmap()], ntraj=1, seeds=42)

def test_fceg_r1_mcsolve_improved_sampling_mixed_s3_4():
    rho = _complex_rho(seed=7, d=2)
    H = sigmaz() * 0.5 + 0.2 * sigmax()
    c_op = sigmap()
    tlist = np.linspace(0, 0.3, 5)
    e_ops = [sigmaz()]
    res = mcsolve(H, rho, tlist, [c_op], e_ops=e_ops, ntraj=4, seeds=42, options={'improved_sampling': True})
    assert res.expect[0].shape == (len(tlist),)
    assert np.all(np.isfinite(res.expect[0]))
    assert np.all(np.abs(res.expect[0]) <= 1.0 + 1e-06)

def test_fceg_r1_mcsolve_ntraj_int_required_s3_5():
    psi = _phase_ket()
    H = sigmaz()
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(TypeError):
        mcsolve(H, psi, tlist, [sigmap()], ntraj=(1, 2), seeds=42)

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.core import QobjEvo

def _phase_ket_s4():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return Qobj(psi, dims=[[2], [1]])

def _complex_rho_s4(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s4(seed=42, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _rhs_matrix(rhs):
    """Extract a dense matrix from a QobjEvo/Qobj rhs at t=0."""
    if hasattr(rhs, 'full'):
        return np.asarray(rhs.full())
    out = rhs(0)
    if hasattr(out, 'full'):
        return np.asarray(out.full())
    return np.asarray(out)

def test_fceg_r1_mcsolver_rhs_construction_s4_1():
    H = sigmaz() * 0.5
    c_op = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    solver = MCSolver(H, [c_op])
    rhs = solver.rhs()
    expected = -1j * H.full() - 0.5 * (c_op.dag() * c_op).full()
    np.testing.assert_allclose(_rhs_matrix(rhs), expected, rtol=1e-06, atol=1e-07)
    assert solver._num_collapse == 1

def test_fceg_r1_mcsolve_complex_unitary_collapse_s4_2():
    U = _complex_unitary_s4(seed=11, d=2)
    c_op = Qobj(U)
    H = sigmaz() * 0.5
    solver = MCSolver(H, [c_op])
    rhs = solver.rhs()
    expected = -1j * H.full() - 0.5 * (c_op.dag() * c_op).full()
    np.testing.assert_allclose(_rhs_matrix(rhs), expected, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.core import QobjEvo

def _complex_ket(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho_s5(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_fceg_r2_mcsolve_no_cops_matches_mesolve_s5_1():
    H = 0.5 * sigmaz() + 0.3 * sigmax()
    psi = _complex_ket(seed=1, d=2)
    tlist = np.linspace(0, 1.0, 6)
    e_ops = [sigmaz(), sigmax()]
    res_mc = mcsolve(H, psi, tlist, c_ops=[], e_ops=e_ops, ntraj=1, seeds=42)
    res_me = mesolve(H, psi, tlist, c_ops=[], e_ops=e_ops)
    np.testing.assert_allclose(res_mc.expect[0], res_me.expect[0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res_mc.expect[1], res_me.expect[1], rtol=1e-06, atol=1e-07)

def test_fceg_r2_mcsolve_ntraj_list_raises_s5_2():
    H = sigmaz()
    psi = basis(2, 0)
    tlist = np.linspace(0, 0.5, 4)
    with pytest.raises(TypeError):
        mcsolve(H, psi, tlist, c_ops=[sigmap()], ntraj=[1, 2], seeds=42)

def test_fceg_r2_mcsolve_state_not_qobj_raises_s5_3():
    H = sigmaz()
    tlist = np.linspace(0, 0.5, 4)
    with pytest.raises(TypeError):
        mcsolve(H, np.array([1.0, 0.0]), tlist, c_ops=[sigmap()], ntraj=1, seeds=42)

def test_fceg_r2_mcsolve_ntraj_list_with_pure_state_raises_s5_4():
    H = sigmaz()
    psi = basis(2, 0)
    tlist = np.linspace(0, 0.5, 4)
    solver = MCSolver(H, [sigmap()])
    with pytest.raises(ValueError):
        solver.run(psi, tlist=tlist, ntraj=[1, 2], seeds=42)

def test_fceg_r2_mcsolve_improved_sampling_pure_matches_plain_s5_5():
    H = 0.5 * sigmaz() + 0.2 * sigmax()
    psi = _complex_ket(seed=3, d=2)
    tlist = np.linspace(0, 0.6, 5)
    e_ops = [sigmaz()]
    res_plain = mcsolve(H, psi, tlist, c_ops=[sigmap()], e_ops=e_ops, ntraj=30, seeds=42)
    res_imp = mcsolve(H, psi, tlist, c_ops=[sigmap()], e_ops=e_ops, ntraj=30, seeds=42, options={'improved_sampling': True})
    res_me = mesolve(H, psi, tlist, c_ops=[sigmap()], e_ops=e_ops)
    np.testing.assert_allclose(res_imp.expect[0], res_me.expect[0], rtol=0.15, atol=0.15)
    np.testing.assert_allclose(res_plain.expect[0], res_me.expect[0], rtol=0.15, atol=0.15)

def test_fceg_r2_mcsolve_improved_sampling_mixed_target_tol_warns_s5_6():
    H = 0.5 * sigmaz()
    rho = _complex_rho_s5(seed=11, d=2)
    tlist = np.linspace(0, 0.4, 4)
    with pytest.warns(UserWarning):
        mcsolve(H, rho, tlist, c_ops=[sigmap()], ntraj=5, seeds=42, target_tol=0.1)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.core import QobjEvo

def _complex_ket_s6(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho_s6(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_fceg_r2_mcsolve_improved_sampling_mixed_ntraj_list_s6_1():
    H = 0.5 * sigmaz()
    rho = _complex_rho_s6(seed=13, d=2)
    tlist = np.linspace(0, 0.4, 4)
    e_ops = [sigmaz()]
    res = mcsolve(H, rho, tlist, c_ops=[sigmap()], e_ops=e_ops, ntraj=6, seeds=42, options={'improved_sampling': True})
    assert res.expect[0].shape == (len(tlist),)
    assert np.all(np.isfinite(res.expect[0]))
    res_me = mesolve(H, rho, tlist, c_ops=[sigmap()], e_ops=e_ops)
    np.testing.assert_allclose(res.expect[0], res_me.expect[0], rtol=0.5, atol=0.5)

def test_fceg_r2_mcsolve_improved_sampling_mixed_initial_states_s6_2():
    H = 0.5 * sigmaz()
    rho = _complex_rho_s6(seed=17, d=2)
    tlist = np.linspace(0, 0.4, 4)
    res = mcsolve(H, rho, tlist, c_ops=[sigmap()], ntraj=4, seeds=42, options={'improved_sampling': True})
    assert res.ntraj_per_initial_state is not None
    assert len(res.initial_states) >= 1
    for st in res.initial_states:
        if st.isoper:
            np.testing.assert_allclose(st.tr(), 1.0, rtol=1e-06, atol=1e-07)
        else:
            np.testing.assert_allclose(st.norm(), 1.0, rtol=1e-06, atol=1e-07)
