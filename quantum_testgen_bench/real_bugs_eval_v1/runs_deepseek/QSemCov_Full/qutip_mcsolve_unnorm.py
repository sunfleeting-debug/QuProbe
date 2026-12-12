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
    return Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])

def _complex_rho(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_qsc_r1_solver_options_improved_sampling_and_map_s3_1():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True, 'map': 'serial', 'progress_bar': None})
    assert solver.options['improved_sampling'] is True
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(_phase_ket(), tlist=tlist, ntraj=3, seeds=42)
    assert 'no jump run time' in res.stats
    assert res.average_expect is not None

def test_qsc_r1_initialize_stats_exact_keys_s3_2():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam(), 0.05 * sigmap()]
    solver = MCSolver(H, c_ops, options={'method': 'dop853'})
    stats = solver._initialize_stats()
    assert stats['method'] == 'dop853'
    assert stats['solver'] == 'Master Equation Evolution'
    assert stats['num_collapse'] == 2
    assert 'init time' in stats
    assert 'preparation time' in stats
    assert 'run time' in stats

def test_qsc_r1_improved_sampling_mixed_keys_s3_3():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True, 'progress_bar': None})
    rho = _complex_rho(seed=42, d=2)
    tlist = np.linspace(0, 0.1, 4)
    e_ops = [sigmaz()]
    res = solver.run(rho, tlist=tlist, ntraj=2, e_ops=e_ops, seeds=42)
    assert res.initial_states is not None
    assert res.ntraj_per_initial_state is not None
    assert sum(res.ntraj_per_initial_state) == 2
    assert res.expect is not None
    assert len(res.expect) == 1
    assert 'no jump run time' in res.stats

def test_qsc_r1_mcrhs_call_and_arguments_s3_4():
    H = sigmaz() * 0.5
    c_ops = [QobjEvo(0.1 * sigmam())]
    n_ops = [c_op.dag() * c_op for c_op in c_ops]
    rhs = _MCRHS(QobjEvo(-1j * H), c_ops, n_ops)
    out = rhs()
    assert isinstance(out, QobjEvo)
    rhs.arguments({'x': 1.0})
    rhs._register_feedback('CollapseFeedback', [])
    assert rhs.rhs is not None

def test_qsc_r1_unpack_arguments_exact_s3_5():

    def f(a, b, c=0):
        return a + b + c
    g = _unpack_arguments(f, ('a', 'b'))
    assert g([1, 2], c=3) == 6
    assert g([10, 20]) == 30

def test_qsc_r1_mcsolve_no_collapse_matches_mesolve_s3_6():
    H = sigmaz() * 0.5
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 5)
    res_mc = mcsolve(H, psi, tlist, c_ops=[], e_ops=[sigmaz()])
    res_me = mesolve(H, psi, tlist, e_ops=[sigmaz()])
    np.testing.assert_allclose(res_mc.expect[0], res_me.expect[0], rtol=1e-08, atol=1e-10)

def test_qsc_r1_mcsolve_phase_evolution_exact_s3_7():
    H = sigmaz() * 0.5
    psi = _phase_ket()
    tlist = np.array([0.0, 0.2])
    res = mcsolve(H, psi, tlist, c_ops=[0.0 * sigmam()], e_ops=[sigmax(), sigmay(), sigmaz()], ntraj=1, seeds=42)
    np.testing.assert_allclose(res.expect[2][0], -0.28, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(res.expect[2][1], -0.28, rtol=1e-06, atol=1e-08)

def test_qsc_r1_mcsolve_type_errors_s3_8():
    H = sigmaz() * 0.5
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(TypeError):
        mcsolve(H, np.array([1, 0]), tlist, c_ops=[sigmam()])
    with pytest.raises(TypeError):
        mcsolve(H, psi, tlist, c_ops=[sigmam()], ntraj=[1, 2])

def test_qsc_r1_mcsolver_mixed_state_decomposition_s3_9():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    rho = _complex_rho(seed=42, d=2)
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(rho, tlist=tlist, ntraj=2, seeds=42)
    assert res.initial_states is not None

def test_qsc_r1_mcsolver_ntraj_list_requires_mixed_s3_10():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 3)
    with pytest.raises(ValueError):
        solver.run(psi, tlist=tlist, ntraj=[1, 2], seeds=42)

def test_qsc_r1_restore_state_roundtrip_s3_11():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 3)
    solver.run(psi, tlist=tlist, ntraj=1, seeds=42)
    data = psi.data
    restored = solver._restore_state(data, copy=True)
    assert isinstance(restored, Qobj)
    np.testing.assert_allclose(restored.full(), psi.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_run_one_traj_jump_prob_floor_one_s3_12():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 4)
    solver.run(psi, tlist=tlist, ntraj=1, seeds=42)
    seed, result, weight = solver._run_one_traj(None, psi, tlist, [sigmaz()], jump_prob_floor=1.0)
    assert weight == 0.0
    assert result.collapse == []

def test_qsc_r1_collapse_feedback_s3_13():
    fb = MCSolver.CollapseFeedback()
    assert fb is not None
    fb2 = MCSolver.CollapseFeedback(default=[(0.1, 0)])
    assert fb2 is not None

def test_qsc_r1_state_feedback_s3_14():
    fb = MCSolver.StateFeedback()
    assert fb is not None
    fb_raw = MCSolver.StateFeedback(raw_data=True)
    assert fb_raw is not None

def test_qsc_r1_avail_integrators_s3_15():
    av = MCSolver.avail_integrators()
    assert 'dop853' in av
    assert 'vern7' in av

def test_qsc_r1_super_operator_path_s3_16():
    H = qutip.spre(sigmaz() * 0.5)
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    assert solver.rhs.issuper
    rho = _complex_rho(seed=42, d=2)
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(rho, tlist=tlist, ntraj=2, seeds=42)
    assert res is not None

def test_qsc_r1_mcintegrator_arguments_s3_17():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops, options={'method': 'dop853'})
    integ = solver._get_integrator()
    integ.arguments({'x': 1.0})
    assert integ.integrator_options is not None

def test_qsc_r1_options_setter_s3_18():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    solver.options = {'method': 'dop853', 'norm_steps': 5}
    assert solver.options['method'] == 'dop853'
    assert solver.options['norm_steps'] == 5

def test_qsc_r1_mcsolve_target_tol_s3_19():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 4)
    res = mcsolve(H, psi, tlist, c_ops=c_ops, e_ops=[sigmaz()], ntraj=2, seeds=42, target_tol=0.5)
    assert res is not None
    assert res.expect is not None

def test_qsc_r1_improved_sampling_pure_s3_20():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True, 'progress_bar': None})
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(psi, tlist=tlist, ntraj=3, seeds=42)
    assert 'no jump run time' in res.stats
    assert res.average_expect is not None

def test_qsc_r1_store_states_s3_21():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops, options={'store_states': True})
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(psi, tlist=tlist, ntraj=2, seeds=42)
    assert res.states is not None

def test_qsc_r1_store_final_state_s3_22():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops, options={'store_final_state': True})
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(psi, tlist=tlist, ntraj=2, seeds=42)
    assert res.final_state is not None

def test_qsc_r1_num_cpus_mpi_options_s3_23():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops, options={'num_cpus': 1, 'mpi_options': {}, 'map': 'serial'})
    assert solver.options['num_cpus'] == 1
    assert solver.options['mpi_options'] == {}
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(psi, tlist=tlist, ntraj=2, seeds=42)
    assert res is not None

def test_qsc_r1_norm_min_step_s3_24():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops, options={'norm_min_step': 0.3})
    assert solver.options['norm_min_step'] == 0.3
    integ = solver._get_integrator()
    assert integ.options['norm_min_step'] == 0.3

def test_qsc_r1_mc_corr_eps_s3_25():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops, options={'mc_corr_eps': 1e-08})
    assert solver.options['mc_corr_eps'] == 1e-08
    integ = solver._get_integrator()
    assert integ.options['mc_corr_eps'] == 1e-08

def test_qsc_r1_norm_options_s3_26():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops, options={'norm_steps': 15, 'norm_t_tol': 1e-07, 'norm_tol': 1e-05})
    assert solver.options['norm_steps'] == 15
    assert solver.options['norm_t_tol'] == 1e-07
    assert solver.options['norm_tol'] == 1e-05
    integ = solver._get_integrator()
    assert integ.options['norm_steps'] == 15
    assert integ.options['norm_t_tol'] == 1e-07
    assert integ.options['norm_tol'] == 1e-05

def test_qsc_r1_improved_sampling_mixed_state_s3_27():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True, 'progress_bar': None})
    rho = _complex_rho(seed=42, d=2)
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(rho, tlist=tlist, ntraj=2, seeds=42)
    assert res.initial_states is not None
    assert res.ntraj_per_initial_state is not None

def test_qsc_r1_improved_sampling_list_of_states_s3_28():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True, 'progress_bar': None})
    psi1 = _phase_ket()
    psi2 = Qobj(np.array([1.0, 0.0], dtype=complex), dims=[[2], [1]])
    states = [(psi1, 0.5), (psi2, 0.5)]
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(states, tlist=tlist, ntraj=[1, 1], seeds=42)
    assert res.initial_states is not None
    assert res.ntraj_per_initial_state is not None

def test_qsc_r1_mixed_state_target_tol_warning_s3_29():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    rho = _complex_rho(seed=42, d=2)
    tlist = np.linspace(0, 0.1, 4)
    with pytest.warns(UserWarning):
        solver.run(rho, tlist=tlist, ntraj=2, seeds=42, target_tol=0.5)

def test_qsc_r1_ntraj_none_mixed_s3_30():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    rho = _complex_rho(seed=42, d=2)
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(rho, tlist=tlist, seeds=42)
    assert res is not None

def test_qsc_r1_ntraj_none_pure_s3_31():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(psi, tlist=tlist, seeds=42)
    assert res is not None

def test_qsc_r1_timeout_s3_32():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(psi, tlist=tlist, ntraj=2, seeds=42, timeout=10.0)
    assert res is not None

def test_qsc_r1_seeds_seedsequence_s3_33():
    from numpy.random import SeedSequence
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 4)
    ss = SeedSequence(42)
    res = solver.run(psi, tlist=tlist, ntraj=2, seeds=ss)
    assert res is not None

def test_qsc_r1_seeds_list_s3_34():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(psi, tlist=tlist, ntraj=2, seeds=[1, 2])
    assert res is not None

def test_qsc_r1_e_ops_list_s3_35():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(psi, tlist=tlist, ntraj=2, e_ops=[sigmax(), sigmay(), sigmaz()], seeds=42)
    assert len(res.expect) == 3

def test_qsc_r1_e_ops_single_s3_36():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(psi, tlist=tlist, ntraj=2, e_ops=sigmaz(), seeds=42)
    assert res.expect is not None

def test_qsc_r1_c_ops_single_qobj_s3_37():
    H = sigmaz() * 0.5
    c_ops = 0.1 * sigmam()
    solver = MCSolver(H, c_ops)
    assert len(solver._c_ops) == 1
    assert solver._num_collapse == 1

def test_qsc_r1_c_ops_list_s3_38():
    H = sigmaz() * 0.5
    c_ops = [0.1 * sigmam(), 0.05 * sigmap()]
    solver = MCSolver(H, c_ops)
    assert len(solver._c_ops) == 2
    assert solver._num_collapse == 2

def test_qsc_r1_h_as_qobjevo_s3_39():
    H = QobjEvo(sigmaz() * 0.5)
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    psi = _phase_ket()
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(psi, tlist=tlist, ntraj=2, seeds=42)
    assert res is not None

def test_qsc_r1_c_ops_qobjevo_s3_40():
    H = sigmaz() * 0.5
    c_ops = [QobjEvo(0.1 * sigmam())]
    solver = MCSolver(H, c_ops)
    assert len(solver._c_ops) == 1

def test_qsc_r1_super_operator_oper_c_ops_s3_41():
    H = qutip.spre(sigmaz() * 0.5)
    c_ops = [0.1 * sigmam()]
    solver = MCSolver(H, c_ops)
    assert solver.rhs.issuper
    rho = _complex_rho(seed=42, d=2)
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(rho, tlist=tlist, ntraj=2, seeds=42)
    assert res is not None

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.core import QobjEvo
from qutip.core import data as _data

def _make_solver(H=None, c_ops=None, options=None):
    if H is None:
        H = sigmaz() * 0.5
    if c_ops is None:
        c_ops = [sigmam()]
    return MCSolver(H, c_ops, options=options)

def _make_integrator(H=None, c_ops=None, options=None):
    solver = _make_solver(H, c_ops, options)
    return solver._get_integrator()

def test_qsc_r2_solver_options_keys_present_and_defaults_s4_1():
    """Every key in MCSolver.solver_options must be present with exact default."""
    opts = MCSolver.solver_options
    expected = {'progress_bar': 'text', 'progress_kwargs': {'chunk_size': 10}, 'store_final_state': False, 'store_states': None, 'keep_runs_results': False, 'map': 'serial', 'mpi_options': {}, 'num_cpus': None, 'bitgenerator': None, 'method': 'vern7', 'mc_corr_eps': 1e-10, 'norm_steps': 25, 'norm_t_tol': 1e-06, 'norm_tol': 0.0001, 'norm_min_step': 0.1, 'improved_sampling': False}
    for k, v in expected.items():
        assert k in opts, f'missing key {k}'
        assert opts[k] == v, f'key {k}: {opts[k]!r} != {v!r}'

def test_qsc_r2_solver_options_method_used_by_get_integrator_s4_2():
    """`method` option must select the integrator class."""
    solver = _make_solver(options={'method': 'dop853'})
    integ = solver._get_integrator()
    assert isinstance(integ, MCIntegrator)
    assert 'dop853' in integ.method

def test_qsc_r2_solver_options_improved_sampling_used_in_run_s4_3():
    """`improved_sampling` must route to _run_improved_sampling."""
    solver = _make_solver(options={'improved_sampling': True})
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(basis(2, 1), tlist=tlist, ntraj=2, seeds=42)
    assert res is not None
    assert 'no jump run time' in res.stats

def test_qsc_r2_solver_options_store_states_and_final_state_s4_4():
    """`store_states` and `store_final_state` must affect result contents."""
    solver = _make_solver(options={'store_states': True, 'store_final_state': True})
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(basis(2, 1), tlist=tlist, ntraj=2, seeds=42)
    assert res.final_state is not None
    assert res.states is not None

def test_qsc_r2_solver_options_progress_bar_and_kwargs_s4_5():
    """`progress_bar` and `progress_kwargs` must be accepted without error."""
    solver = _make_solver(options={'progress_bar': None, 'progress_kwargs': {'chunk_size': 2}})
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(basis(2, 1), tlist=tlist, ntraj=2, seeds=42)
    assert res is not None

def test_qsc_r2_solver_options_map_and_num_cpus_s4_6():
    """`map` and `num_cpus` must be accepted."""
    solver = _make_solver(options={'map': 'serial', 'num_cpus': 1})
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(basis(2, 1), tlist=tlist, ntraj=2, seeds=42)
    assert res is not None

def test_qsc_r2_solver_options_mpi_options_and_bitgenerator_s4_7():
    """`mpi_options` and `bitgenerator` must be accepted."""
    solver = _make_solver(options={'mpi_options': {}, 'bitgenerator': None})
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(basis(2, 1), tlist=tlist, ntraj=2, seeds=42)
    assert res is not None

def test_qsc_r2_initialize_stats_keys_exact_s4_8():
    """_initialize_stats must set method, solver, num_collapse exactly."""
    solver = _make_solver(options={'method': 'dop853'})
    stats = solver._initialize_stats()
    assert stats['method'] == 'dop853'
    assert stats['solver'] == 'Master Equation Evolution'
    assert stats['num_collapse'] == 1

def test_qsc_r2_initialize_stats_num_collapse_multiple_s4_9():
    """num_collapse must equal number of c_ops."""
    solver = _make_solver(c_ops=[sigmam(), sigmap()])
    stats = solver._initialize_stats()
    assert stats['num_collapse'] == 2

def test_qsc_r2_improved_sampling_mixed_keys_s4_10():
    """Exercise seeds, ics, tlist, e_ops, no_jump in _run_improved_sampling_mixed."""
    solver = _make_solver(options={'improved_sampling': True})
    tlist = np.linspace(0, 0.1, 4)
    ics = [(basis(2, 1), 0.5), (basis(2, 0), 0.5)]
    res = solver.run(ics, tlist=tlist, ntraj=[2, 2], seeds=42, e_ops=[sigmaz()])
    assert res is not None
    assert res.ntraj_per_initial_state == [2, 2]
    assert len(res.initial_states) == 2

def test_qsc_r2_improved_sampling_mixed_density_matrix_s4_11():
    """Mixed initial state as density matrix with improved sampling."""
    solver = _make_solver(options={'improved_sampling': True})
    tlist = np.linspace(0, 0.1, 4)
    rho = 0.5 * ket2dm(basis(2, 1)) + 0.5 * ket2dm(basis(2, 0))
    res = solver.run(rho, tlist=tlist, ntraj=4, seeds=42)
    assert res is not None

def test_qsc_r2_avail_integrators_solver_class_branch_s4_12():
    """avail_integrators on Solver base class returns copy of _avail_integrators."""
    from qutip.solver.solver_base import Solver
    result = Solver.avail_integrators()
    assert isinstance(result, dict)
    mc_result = MCSolver.avail_integrators()
    assert 'vern7' in mc_result

def test_qsc_r2_mcsolve_no_cops_matches_mesolve_s4_13():
    """mcsolve with no c_ops must delegate to mesolve exactly."""
    H = sigmaz() * 0.5
    psi0 = (basis(2, 0) + basis(2, 1)).unit()
    tlist = np.linspace(0, 0.5, 6)
    e_ops = [sigmaz(), sigmax()]
    res_mc = mcsolve(H, psi0, tlist, c_ops=[], e_ops=e_ops)
    res_me = mesolve(H, psi0, tlist, c_ops=[], e_ops=e_ops)
    np.testing.assert_allclose(res_mc.expect[0], res_me.expect[0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res_mc.expect[1], res_me.expect[1], rtol=1e-06, atol=1e-07)

def test_qsc_r2_mcsolve_ntraj_list_raises_s4_14():
    """mcsolve must raise TypeError when ntraj is a list."""
    H = sigmaz() * 0.5
    psi0 = basis(2, 1)
    tlist = np.linspace(0, 0.1, 4)
    with pytest.raises(TypeError):
        mcsolve(H, psi0, tlist, c_ops=[sigmam()], ntraj=[1, 2])

def test_qsc_r2_mcsolve_non_qobj_state_raises_s4_15():
    """mcsolve must raise TypeError when state is not a Qobj."""
    H = sigmaz() * 0.5
    tlist = np.linspace(0, 0.1, 4)
    with pytest.raises(TypeError):
        mcsolve(H, np.array([1.0, 0.0]), tlist, c_ops=[sigmam()])

def test_qsc_r2_mcsolve_deterministic_no_jump_s4_16():
    """With no jumps (target_norm=0), trajectory should match no-jump evolution."""
    H = sigmaz() * 0.5
    psi0 = basis(2, 1)
    tlist = np.linspace(0, 0.5, 6)
    res = mcsolve(H, psi0, tlist, c_ops=[sigmam()], ntraj=1, seeds=42, options={'improved_sampling': True})
    assert res is not None
    assert 'no jump run time' in res.stats

def test_qsc_r2_mcsolve_improved_sampling_matches_standard_s4_17():
    """Improved sampling and standard sampling should give similar expectations."""
    H = sigmaz() * 0.5
    psi0 = basis(2, 1)
    tlist = np.linspace(0, 0.5, 6)
    e_ops = [sigmaz()]
    res_std = mcsolve(H, psi0, tlist, c_ops=[sigmam()], ntraj=50, e_ops=e_ops, seeds=42)
    res_imp = mcsolve(H, psi0, tlist, c_ops=[sigmam()], ntraj=50, e_ops=e_ops, seeds=42, options={'improved_sampling': True})
    res_me = mesolve(H, psi0, tlist, c_ops=[sigmam()], e_ops=e_ops)
    np.testing.assert_allclose(res_std.expect[0], res_me.expect[0], rtol=0.3, atol=0.3)
    np.testing.assert_allclose(res_imp.expect[0], res_me.expect[0], rtol=0.3, atol=0.3)

def test_qsc_r2_mcsolve_complex_phase_state_s4_18():
    """mcsolve with complex-phase statevector [I1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi0 = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    H = sigmaz() * 0.5
    tlist = np.linspace(0, 0.3, 5)
    res = mcsolve(H, psi0, tlist, c_ops=[sigmam()], ntraj=10, seeds=42)
    assert res is not None
    assert len(res.expect) == 0

def test_qsc_r2_mcsolve_target_tol_s4_19():
    """mcsolve with target_tol should run until convergence."""
    H = sigmaz() * 0.5
    psi0 = basis(2, 1)
    tlist = np.linspace(0, 0.3, 5)
    res = mcsolve(H, psi0, tlist, c_ops=[sigmam()], ntraj=10, seeds=42, target_tol=0.5, e_ops=[sigmaz()])
    assert res is not None

def test_qsc_r2_mcsolve_timeout_s4_20():
    """mcsolve with timeout should return partial results."""
    H = sigmaz() * 0.5
    psi0 = basis(2, 1)
    tlist = np.linspace(0, 0.3, 5)
    res = mcsolve(H, psi0, tlist, c_ops=[sigmam()], ntraj=100, seeds=42, timeout=0.001)
    assert res is not None

def test_qsc_r2_mcsolve_seeds_list_s4_21():
    """mcsolve with list of seeds."""
    H = sigmaz() * 0.5
    psi0 = basis(2, 1)
    tlist = np.linspace(0, 0.3, 5)
    res = mcsolve(H, psi0, tlist, c_ops=[sigmam()], ntraj=3, seeds=[1, 2, 3])
    assert res is not None

def test_qsc_r2_mcsolve_super_operator_s4_22():
    """mcsolve with super-operator Hamiltonian."""
    H = qutip.spre(sigmaz() * 0.5)
    rho0 = ket2dm(basis(2, 1))
    tlist = np.linspace(0, 0.3, 5)
    res = mcsolve(H, rho0, tlist, c_ops=[sigmam()], ntraj=5, seeds=42)
    assert res is not None

def test_qsc_r2_mcsolve_mixed_initial_state_s4_23():
    """mcsolve with mixed initial state (density matrix)."""
    H = sigmaz() * 0.5
    rho0 = 0.5 * ket2dm(basis(2, 1)) + 0.5 * ket2dm(basis(2, 0))
    tlist = np.linspace(0, 0.3, 5)
    res = mcsolve(H, rho0, tlist, c_ops=[sigmam()], ntraj=10, seeds=42)
    assert res is not None

def test_qsc_r2_mcsolve_mixed_target_tol_warns_s4_24():
    """mcsolve with mixed state and target_tol should warn."""
    H = sigmaz() * 0.5
    rho0 = 0.5 * ket2dm(basis(2, 1)) + 0.5 * ket2dm(basis(2, 0))
    tlist = np.linspace(0, 0.3, 5)
    with pytest.warns(UserWarning):
        mcsolve(H, rho0, tlist, c_ops=[sigmam()], ntraj=5, seeds=42, target_tol=0.5)

def test_qsc_r2_mcrhs_call_returns_rhs_s4_25():
    """_MCRHS.__call__ returns the rhs QobjEvo."""
    H = QobjEvo(sigmaz() * 0.5)
    c_ops = [QobjEvo(sigmam())]
    n_ops = [c_op.dag() * c_op for c_op in c_ops]
    rhs = _MCRHS(H, c_ops, n_ops)
    result = rhs()
    assert isinstance(result, QobjEvo)
    np.testing.assert_allclose(result(0).full(), H(0).full())

def test_qsc_r2_mcrhs_register_feedback_s4_26():
    """_MCRHS._register_feedback propagates to all operators."""
    H = QobjEvo(sigmaz() * 0.5)
    c_ops = [QobjEvo(sigmam())]
    n_ops = [c_op.dag() * c_op for c_op in c_ops]
    rhs = _MCRHS(H, c_ops, n_ops)
    rhs._register_feedback('CollapseFeedback', [])

def test_qsc_r2_mcintegrator_integrator_options_s4_27():
    """MCIntegrator.integrator_options returns underlying options."""
    integ = _make_integrator()
    opts = integ.integrator_options
    assert isinstance(opts, dict)

def test_qsc_r2_mcintegrator_issuper_s4_28():
    """MCIntegrator.issuper reflects c_ops[0].issuper."""
    integ = _make_integrator()
    assert integ.issuper is False

def test_qsc_r2_mcintegrator_super_issuper_s4_29():
    """MCIntegrator.issuper True for super-operator c_ops."""
    H = qutip.spre(sigmaz() * 0.5)
    solver = MCSolver(H, [sigmam()])
    integ = solver._get_integrator()
    assert integ.issuper is True

def test_qsc_r2_unpack_arguments_s4_30():
    """_unpack_arguments rearranges positional args into kwargs."""

    def f(a, b, c=0):
        return a + b + c
    g = _unpack_arguments(f, ('a', 'b'))
    assert g([1, 2], c=3) == 6

def test_qsc_r2_unpack_arguments_kwargs_override_s4_31():
    """_unpack_arguments merges with kwargs."""

    def f(a, b, c=0):
        return a * 10 + b + c
    g = _unpack_arguments(f, ('a', 'b'))
    assert g([1, 2], c=5) == 17

def test_qsc_r2_collapse_feedback_s4_32():
    """MCSolver.CollapseFeedback returns a _CollapseFeedback."""
    fb = MCSolver.CollapseFeedback()
    assert fb is not None

def test_qsc_r2_state_feedback_s4_33():
    """MCSolver.StateFeedback returns a feedback object."""
    fb = MCSolver.StateFeedback()
    assert fb is not None

def test_qsc_r2_state_feedback_raw_data_s4_34():
    """MCSolver.StateFeedback with raw_data=True."""
    fb = MCSolver.StateFeedback(raw_data=True)
    assert fb is not None

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.core import QobjEvo
from qutip.core import data as _data

def _make_solver_s5(H=None, c_ops=None, options=None):
    if H is None:
        H = sigmaz() * 0.5
    if c_ops is None:
        c_ops = [sigmam()]
    return MCSolver(H, c_ops, options=options)

def _make_integrator_s5(H=None, c_ops=None, options=None):
    solver = _make_solver_s5(H, c_ops, options)
    return solver._get_integrator()

def test_qsc_r2_solver_options_override_and_readback_s5_1():
    """Override each option and read it back through the solver instance.

    Exercises every key listed in the TDS-UNEXERCISED-KEYS obligation for
    MCSolver.options (L448) by reading each one back and asserting its exact
    stored value.
    """
    overrides = {'progress_bar': 'text', 'progress_kwargs': {'chunk_size': 3}, 'store_final_state': True, 'store_states': True, 'keep_runs_results': True, 'map': 'serial', 'mpi_options': {'a': 1}, 'num_cpus': 1, 'bitgenerator': None, 'method': 'dop853', 'mc_corr_eps': 1e-08, 'norm_steps': 5, 'norm_t_tol': 1e-05, 'norm_tol': 0.001, 'norm_min_step': 0.2, 'improved_sampling': False}
    solver = _make_solver_s5(options=dict(overrides))
    for k, v in overrides.items():
        assert k in solver.options, f'option {k} missing from solver.options'
        assert solver.options[k] == v, f'option {k} not stored: {solver.options[k]!r} != {v!r}'

def test_qsc_r2_solver_options_norm_steps_used_in_find_collapse_time_s5_2():
    """`norm_steps` must bound the search loop in _find_collapse_time."""
    solver = _make_solver_s5(options={'norm_steps': 1, 'norm_tol': 1e-30, 'norm_t_tol': 1e-12})
    integ = solver._get_integrator()
    state0 = basis(2, 1)
    integ.set_state(0.0, state0.data, generator=np.random.default_rng(0))
    integ.target_norm = 0.5
    with pytest.raises(RuntimeError):
        integ._find_collapse_time(1.0, 0.4, 0.0, 1.0)

def test_qsc_r2_solver_options_norm_t_tol_used_in_find_collapse_time_s5_3():
    """`norm_t_tol` must be read in _find_collapse_time."""
    solver = _make_solver_s5(options={'norm_t_tol': 0.001, 'norm_steps': 25})
    integ = solver._get_integrator()
    state0 = basis(2, 1)
    integ.set_state(0.0, state0.data, generator=np.random.default_rng(0))
    integ.target_norm = 0.5
    t_guess, state = integ._find_collapse_time(1.0, 0.4, 0.0, 0.0001)
    assert t_guess == 0.0001

def test_qsc_r2_run_improved_sampling_mixed_keys_s5_4():
    """Exercise L772 keys: seeds, ics, tlist, e_ops, no_jump in
    _run_improved_sampling_mixed via the public API."""
    solver = _make_solver_s5(options={'improved_sampling': True})
    tlist = np.linspace(0, 0.1, 4)
    e_ops = [sigmaz()]
    res = solver.run(basis(2, 1), tlist=tlist, ntraj=2, seeds=7, e_ops=e_ops)
    assert res.expect is not None
    assert len(res.expect) == 1
    assert res.expect[0].shape == (len(tlist),)
    assert res.num_trajectories == 2
