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

def _complex_unitary(seed=42, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _make_mc_integrator(options=None):
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    solver = MCSolver(H, c_ops, options=options)
    return (solver._get_integrator(), solver)

def test_qsc_r1_solver_options_keys_exist_and_defaults_s3_1():
    """Every key in MCSolver.solver_options must be present with exact default."""
    opts = MCSolver.solver_options
    expected = {'progress_bar': 'text', 'progress_kwargs': {'chunk_size': 10}, 'store_final_state': False, 'store_states': None, 'keep_runs_results': False, 'map': 'serial', 'mpi_options': {}, 'num_cpus': None, 'bitgenerator': None, 'method': 'vern7', 'mc_corr_eps': 1e-10, 'norm_steps': 25, 'norm_t_tol': 1e-06, 'norm_tol': 0.0001, 'norm_min_step': 0.1, 'improved_sampling': False}
    for k, v in expected.items():
        assert k in opts, f'missing key {k}'
        assert opts[k] == v, f'key {k}: {opts[k]!r} != {v!r}'

def test_qsc_r1_solver_options_keys_consumed_by_run_s3_2():
    """Exercise each option key through the public API and assert semantics."""
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    psi0 = _phase_ket()
    tlist = np.linspace(0, 0.2, 5)
    options = {'progress_bar': None, 'progress_kwargs': {'chunk_size': 2}, 'store_final_state': True, 'store_states': True, 'keep_runs_results': True, 'map': 'serial', 'mpi_options': {}, 'num_cpus': 1, 'bitgenerator': None, 'method': 'vern7', 'mc_corr_eps': 1e-10, 'norm_steps': 25, 'norm_t_tol': 1e-06, 'norm_tol': 0.0001, 'norm_min_step': 0.1, 'improved_sampling': False}
    solver = MCSolver(H, c_ops, options=options)
    res = solver.run(psi0, tlist=tlist, ntraj=3, seeds=42)
    assert res.final_state is not None
    assert res.states is not None
    assert res.runs_states is not None
    assert res.stats['method'] == 'vern7'
    assert res.stats['num_collapse'] == 1

def test_qsc_r1_initialize_stats_keys_exact_s3_3():
    H = sigmax()
    c_ops = [0.3 * sigmaz(), 0.1 * sigmax()]
    solver = MCSolver(H, c_ops, options={'method': 'dop853'})
    stats = solver._initialize_stats()
    assert stats['method'] == 'dop853'
    assert stats['solver'] == 'Master Equation Evolution'
    assert stats['num_collapse'] == 2

def test_qsc_r1_initialize_stats_num_collapse_matches_c_ops_s3_4():
    H = sigmax()
    for n in [1, 2, 3]:
        c_ops = [0.1 * sigmaz() for _ in range(n)]
        solver = MCSolver(H, c_ops)
        stats = solver._initialize_stats()
        assert stats['num_collapse'] == n

def test_qsc_r1_improved_sampling_mixed_keys_s3_5():
    """Exercise seeds, ics, tlist, e_ops, no_jump through improved sampling."""
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    rho0 = _complex_rho(seed=7, d=2)
    tlist = np.linspace(0, 0.2, 5)
    e_ops = [sigmaz()]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    res = solver.run(rho0, tlist=tlist, ntraj=4, e_ops=e_ops, seeds=42)
    assert res.initial_states is not None
    assert res.ntraj_per_initial_state is not None
    assert res.expect is not None
    assert len(res.expect) == 1
    assert res.expect[0].shape == (len(tlist),)

def test_qsc_r1_improved_sampling_pure_keys_s3_6():
    """Exercise improved sampling pure path (no_jump, jump_prob_floor)."""
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    psi0 = _phase_ket()
    tlist = np.linspace(0, 0.2, 5)
    e_ops = [sigmaz()]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    res = solver.run(psi0, tlist=tlist, ntraj=4, e_ops=e_ops, seeds=42)
    assert 'no jump run time' in res.stats
    assert 'run time' in res.stats
    assert res.expect[0].shape == (len(tlist),)

def test_qsc_r1_mcrhs_call_returns_rhs_s3_7():
    H = sigmax()
    c_ops = [QobjEvo(0.3 * sigmaz())]
    n_ops = [c_op.dag() * c_op for c_op in c_ops]
    rhs = -1j * QobjEvo(H)
    for n_op in n_ops:
        rhs -= 0.5 * n_op
    mcrhs = _MCRHS(rhs, c_ops, n_ops)
    out = mcrhs()
    assert isinstance(out, QobjEvo)
    expected = (-1j * H - 0.5 * (0.3 * sigmaz()).dag() * (0.3 * sigmaz())).full()
    got = out(0).full()
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_mcrhs_arguments_propagates_s3_8():
    H = sigmax()
    c_ops = [QobjEvo([[sigmaz(), lambda t, a: a]], args={'a': 1.0})]
    n_ops = [c_op.dag() * c_op for c_op in c_ops]
    rhs = -1j * QobjEvo(H)
    mcrhs = _MCRHS(rhs, c_ops, n_ops)
    mcrhs.arguments({'a': 2.0})
    val = c_ops[0](0.0).full()
    np.testing.assert_allclose(val, 2.0 * sigmaz().full(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_mcrhs_register_feedback_s3_9():
    H = sigmax()
    c_ops = [QobjEvo(0.3 * sigmaz())]
    n_ops = [c_op.dag() * c_op for c_op in c_ops]
    rhs = -1j * QobjEvo(H)
    mcrhs = _MCRHS(rhs, c_ops, n_ops)
    mcrhs._register_feedback('CollapseFeedback', [])

def test_qsc_r1_mcintegrator_prob_and_norm_funcs_s3_10():
    mc, solver = _make_mc_integrator()
    psi = _phase_ket()
    data = psi.data
    p = mc._prob_func(data)
    np.testing.assert_allclose(p, 1.0, rtol=1e-12, atol=1e-12)
    n = mc._norm_func(data)
    np.testing.assert_allclose(n, 1.0, rtol=1e-12, atol=1e-12)
    scaled = data * 0.5
    np.testing.assert_allclose(mc._prob_func(scaled), 0.25, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mc._norm_func(scaled), 0.5, rtol=1e-12, atol=1e-12)

def test_qsc_r1_mcintegrator_set_state_and_get_state_s3_11():
    mc, solver = _make_mc_integrator()
    psi = _phase_ket()
    gen = np.random.default_rng(42)
    mc.set_state(0.0, psi.data, gen, no_jump=False, jump_prob_floor=0.0)
    t, state, g = mc.get_state()
    assert t == 0.0
    assert g is gen
    np.testing.assert_allclose(state.to_array(), psi.full(), rtol=1e-12, atol=1e-12)

def test_qsc_r1_mcintegrator_set_state_no_jump_s3_12():
    mc, solver = _make_mc_integrator()
    psi = _phase_ket()
    gen = np.random.default_rng(42)
    mc.set_state(0.0, psi.data, gen, no_jump=True)
    assert mc.target_norm == 0.0

def test_qsc_r1_mcintegrator_integrate_returns_normalized_state_s3_13():
    mc, solver = _make_mc_integrator()
    psi = _phase_ket()
    gen = np.random.default_rng(42)
    mc.set_state(0.0, psi.data, gen, no_jump=True)
    t, state = mc.integrate(0.1)
    np.testing.assert_allclose(t, 0.1, rtol=1e-12, atol=1e-12)
    n = mc._norm_func(state)
    np.testing.assert_allclose(n, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_mcintegrator_run_yields_tlist_s3_14():
    mc, solver = _make_mc_integrator()
    psi = _phase_ket()
    gen = np.random.default_rng(42)
    mc.set_state(0.0, psi.data, gen, no_jump=True)
    tlist = np.linspace(0, 0.2, 4)
    results = list(mc.run(tlist))
    assert len(results) == len(tlist) - 1
    for t, state in results:
        assert t in tlist[1:]

def test_qsc_r1_mcintegrator_do_collapse_single_op_s3_15():
    mc, solver = _make_mc_integrator()
    psi = _phase_ket()
    gen = np.random.default_rng(42)
    mc.set_state(0.0, psi.data, gen, no_jump=False)
    mc._do_collapse(0.05, psi.data)
    assert len(mc.collapses) == 1
    t_col, which = mc.collapses[0]
    assert t_col == 0.05
    assert which == 0

def test_qsc_r1_mcintegrator_do_collapse_multi_op_s3_16():
    H = sigmax()
    c_ops = [0.3 * sigmaz(), 0.2 * sigmax()]
    solver = MCSolver(H, c_ops)
    mc = solver._get_integrator()
    psi = _phase_ket()
    gen = np.random.default_rng(42)
    mc.set_state(0.0, psi.data, gen, no_jump=False)
    mc._do_collapse(0.05, psi.data)
    assert len(mc.collapses) == 1
    _, which = mc.collapses[0]
    assert which in (0, 1)

def test_qsc_r1_mcintegrator_arguments_s3_17():
    H = sigmax()
    c_ops = [QobjEvo([[sigmaz(), lambda t, a: a]], args={'a': 1.0})]
    solver = MCSolver(H, c_ops)
    mc = solver._get_integrator()
    mc.arguments({'a': 3.0})
    val = mc._c_ops[0](0.0).full()
    np.testing.assert_allclose(val, 3.0 * sigmaz().full(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_mcintegrator_integrator_options_s3_18():
    mc, solver = _make_mc_integrator()
    opts = mc.integrator_options
    assert isinstance(opts, dict)

def test_qsc_r1_run_pure_state_s3_19():
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    solver = MCSolver(H, c_ops)
    psi = _phase_ket()
    tlist = np.linspace(0, 0.2, 5)
    res = solver.run(psi, tlist=tlist, ntraj=3, seeds=42)
    assert res.expect is None or len(res.expect) == 0

def test_qsc_r1_run_mixed_state_s3_20():
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    solver = MCSolver(H, c_ops)
    rho = _complex_rho(seed=5, d=2)
    tlist = np.linspace(0, 0.2, 5)
    res = solver.run(rho, tlist=tlist, ntraj=3, seeds=42)
    assert res is not None

def test_qsc_r1_run_mixed_list_raises_with_ntraj_list_s3_21():
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    solver = MCSolver(H, c_ops)
    psi = _phase_ket()
    tlist = np.linspace(0, 0.2, 5)
    with pytest.raises(ValueError):
        solver.run(psi, tlist=tlist, ntraj=[1, 2])

def test_qsc_r1_run_mixed_target_tol_warns_s3_22():
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    solver = MCSolver(H, c_ops)
    rho = _complex_rho(seed=5, d=2)
    tlist = np.linspace(0, 0.2, 5)
    with pytest.warns(UserWarning):
        solver.run(rho, tlist=tlist, ntraj=3, target_tol=0.1, seeds=42)

def test_qsc_r1_mcsolve_basic_s3_23():
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    psi = _phase_ket()
    tlist = np.linspace(0, 0.2, 5)
    res = mcsolve(H, psi, tlist, c_ops, ntraj=3, seeds=42)
    assert res is not None

def test_qsc_r1_mcsolve_no_c_ops_falls_back_to_mesolve_s3_24():
    H = sigmax()
    psi = _phase_ket()
    tlist = np.linspace(0, 0.2, 5)
    res = mcsolve(H, psi, tlist, [], ntraj=3, seeds=42)
    assert res is not None

def test_qsc_r1_mcsolve_non_qobj_state_raises_s3_25():
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    tlist = np.linspace(0, 0.2, 5)
    with pytest.raises(TypeError):
        mcsolve(H, np.array([1.0, 0.0]), tlist, c_ops, ntraj=3)

def test_qsc_r1_mcsolve_ntraj_list_raises_s3_26():
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    psi = _phase_ket()
    tlist = np.linspace(0, 0.2, 5)
    with pytest.raises(TypeError):
        mcsolve(H, psi, tlist, c_ops, ntraj=[1, 2])

def test_qsc_r1_mcsolve_with_e_ops_s3_27():
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    psi = _phase_ket()
    tlist = np.linspace(0, 0.2, 5)
    res = mcsolve(H, psi, tlist, c_ops, e_ops=[sigmaz()], ntraj=3, seeds=42)
    assert res.expect is not None
    assert len(res.expect) == 1
    assert res.expect[0].shape == (len(tlist),)

def test_qsc_r1_unpack_arguments_s3_28():

    def f(a, b, c=0):
        return a + b + c
    g = _unpack_arguments(f, ('a', 'b'))
    assert g([1, 2], c=3) == 6
    assert g([10, 20]) == 30

def test_qsc_r1_unpack_arguments_kwargs_override_s3_29():

    def f(a, b):
        return a * b
    g = _unpack_arguments(f, ('a', 'b'))
    assert g([2, 3]) == 6

def test_qsc_r1_collapse_feedback_s3_30():
    fb = MCSolver.CollapseFeedback()
    assert fb is not None

def test_qsc_r1_state_feedback_s3_31():
    fb = MCSolver.StateFeedback()
    assert fb is not None
    fb_raw = MCSolver.StateFeedback(raw_data=True)
    assert fb_raw is not None

def test_qsc_r1_avail_integrators_s3_32():
    ints = MCSolver.avail_integrators()
    assert 'vern7' in ints
    assert 'dop853' in ints

def test_qsc_r1_options_property_s3_33():
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    solver = MCSolver(H, c_ops, options={'method': 'dop853'})
    assert solver.options['method'] == 'dop853'

def test_qsc_r1_super_operator_path_s3_34():
    """H.issuper=True path in MCSolver.__init__."""
    H = qutip.spre(sigmax())
    c_ops = [0.3 * sigmaz()]
    solver = MCSolver(H, c_ops)
    assert solver._num_collapse == 1
    expected = qutip.spre(0.3 * sigmaz()) * qutip.spost((0.3 * sigmaz()).dag())
    np.testing.assert_allclose(solver._c_ops[0](0).full(), expected.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_seed_determinism_s3_35():
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    psi = _phase_ket()
    tlist = np.linspace(0, 0.2, 5)
    e_ops = [sigmaz()]
    res1 = mcsolve(H, psi, tlist, c_ops, e_ops=e_ops, ntraj=3, seeds=42)
    res2 = mcsolve(H, psi, tlist, c_ops, e_ops=e_ops, ntraj=3, seeds=42)
    np.testing.assert_allclose(res1.expect[0], res2.expect[0], rtol=1e-10, atol=1e-12)

def test_qsc_r1_complex_collapse_op_s3_36():
    """Use a non-Hermitian complex collapse operator."""
    H = sigmax()
    c_ops = [0.2 * (sigmam() + 0.3j * sigmap())]
    psi = _phase_ket()
    tlist = np.linspace(0, 0.2, 5)
    res = mcsolve(H, psi, tlist, c_ops, ntraj=3, seeds=42)
    assert res is not None

def test_qsc_r1_three_level_system_s3_37():
    H = qutip.Qobj(np.diag([0.0, 1.0, 2.0]))
    c_ops = [0.1 * destroy(3)]
    psi = Qobj(np.array([1.0, 1j, 0.5], dtype=complex) / np.sqrt(2.25), dims=[[3], [1]])
    tlist = np.linspace(0, 0.2, 5)
    res = mcsolve(H, psi, tlist, c_ops, ntraj=3, seeds=42)
    assert res is not None

def test_qsc_r1_improved_sampling_mixed_multiple_ics_s3_38():
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    psi1 = _phase_ket()
    psi2 = Qobj(np.array([1.0, 0.0], dtype=complex), dims=[[2], [1]])
    ics = [(psi1, 0.5), (psi2, 0.5)]
    tlist = np.linspace(0, 0.2, 5)
    e_ops = [sigmaz()]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    res = solver.run(ics, tlist=tlist, ntraj=[2, 2], e_ops=e_ops, seeds=42)
    assert res.initial_states is not None
    assert len(res.initial_states) == 2
    assert res.ntraj_per_initial_state == [2, 2]

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.core import QobjEvo

def _phase_ket_s4():
    return Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex), dims=[[2], [1]])

def _complex_rho_s4(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _make_mc_integrator_s4(options=None):
    H = sigmax()
    c_ops = [0.3 * sigmaz()]
    solver = MCSolver(H, c_ops, options=options)
    return (solver._get_integrator(), solver)

def test_qsc_r1_solver_options_method_override_s4_1():
    """method option must select the integrator; verify via stats."""
    H = sigmax()
    c_ops = [0.2 * sigmaz()]
    psi0 = _phase_ket_s4()
    tlist = np.linspace(0, 0.1, 4)
    for method in ['vern7', 'dop853']:
        solver = MCSolver(H, c_ops, options={'method': method})
        res = solver.run(psi0, tlist=tlist, ntraj=2, seeds=1)
        assert res.stats['method'] == method

def test_qsc_r1_solver_options_invalid_method_raises_s4_2():
    H = sigmax()
    c_ops = [0.2 * sigmaz()]
    with pytest.raises((ValueError, KeyError)):
        MCSolver(H, c_ops, options={'method': 'not_a_method'})

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, num, basis, ket2dm, identity
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS, _unpack_arguments
from qutip.solver.mesolve import mesolve
from qutip.core import QobjEvo

def _make_solver(seed=42, options=None):
    H = 0.5 * sigmaz() + 0.3 * sigmax()
    c_ops = [0.4 * sigmam()]
    return MCSolver(H, c_ops, options=options)

def _make_rhs():
    H = 0.5 * sigmaz()
    c_ops = [QobjEvo(0.4 * sigmam())]
    n_ops = [c_op.dag() * c_op for c_op in c_ops]
    return _MCRHS(-1j * QobjEvo(H), c_ops, n_ops)

def test_qsc_r2_solver_options_keys_present_and_defaults_s5_1():
    """Every key in MCSolver.solver_options must be present with the documented default."""
    opts = MCSolver.solver_options
    expected = {'progress_bar': 'text', 'progress_kwargs': {'chunk_size': 10}, 'store_final_state': False, 'store_states': None, 'keep_runs_results': False, 'map': 'serial', 'mpi_options': {}, 'num_cpus': None, 'bitgenerator': None, 'method': 'vern7', 'mc_corr_eps': 1e-10, 'norm_steps': 25, 'norm_t_tol': 1e-06, 'norm_tol': 0.0001, 'norm_min_step': 0.1, 'improved_sampling': False}
    for k, v in expected.items():
        assert k in opts, f'missing solver option key {k}'
        assert opts[k] == v, f'option {k}: {opts[k]!r} != {v!r}'

def test_qsc_r2_solver_options_consumed_by_run_s5_2():
    """Exercise each solver option key through the public run API."""
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    tlist = np.linspace(0, 0.5, 6)
    psi0 = (basis(2, 0) + 1j * basis(2, 1)).unit()
    options = {'progress_bar': None, 'progress_kwargs': {'chunk_size': 5}, 'store_final_state': True, 'store_states': True, 'keep_runs_results': True, 'map': 'serial', 'mpi_options': {}, 'num_cpus': 1, 'bitgenerator': None, 'method': 'vern7', 'mc_corr_eps': 1e-10, 'norm_steps': 25, 'norm_t_tol': 1e-06, 'norm_tol': 0.0001, 'norm_min_step': 0.1, 'improved_sampling': False}
    solver = MCSolver(H, c_ops, options=options)
    res = solver.run(psi0, tlist=tlist, ntraj=3, seeds=42)
    assert res.final_state is not None
    assert res.states is not None
    assert res.runs_states is not None
    assert res.stats['method'] == 'vern7'
    assert res.stats['solver'] == 'Master Equation Evolution'
    assert res.stats['num_collapse'] == 1

def test_qsc_r2_solver_options_improved_sampling_true_s5_3():
    """improved_sampling=True must route through _run_improved_sampling."""
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    tlist = np.linspace(0, 0.4, 5)
    psi0 = (basis(2, 0) + 1j * basis(2, 1)).unit()
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    res = solver.run(psi0, tlist=tlist, ntraj=3, seeds=42)
    assert 'no jump run time' in res.stats
    assert 'run time' in res.stats
    assert res.average_expect is not None

def test_qsc_r2_initialize_stats_keys_s5_4():
    solver = _make_solver()
    stats = solver._initialize_stats()
    assert stats['method'] == 'vern7'
    assert stats['solver'] == 'Master Equation Evolution'
    assert stats['num_collapse'] == 1
    assert 'init time' in stats
    assert 'preparation time' in stats
    assert 'run time' in stats

def test_qsc_r2_initialize_stats_num_collapse_multiple_s5_5():
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam(), 0.2 * sigmap()]
    solver = MCSolver(H, c_ops)
    stats = solver._initialize_stats()
    assert stats['num_collapse'] == 2

def test_qsc_r2_improved_sampling_mixed_keys_s5_6():
    """Exercise seeds, ics, tlist, e_ops, no_jump in _run_improved_sampling_mixed."""
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    tlist = np.linspace(0, 0.4, 5)
    psi_a = basis(2, 0)
    psi_b = (basis(2, 0) + 1j * basis(2, 1)).unit()
    ics = [(psi_a, 0.5), (psi_b, 0.5)]
    e_ops = [sigmaz()]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    res = solver.run(ics, tlist=tlist, ntraj=[2, 2], e_ops=e_ops, seeds=42)
    assert res.ntraj_per_initial_state == [2, 2]
    assert len(res.initial_states) == 2
    for st, ref in zip(res.initial_states, [psi_a, psi_b]):
        np.testing.assert_allclose(np.outer(st.full().ravel(), st.full().ravel().conj()), np.outer(ref.full().ravel(), ref.full().ravel().conj()), rtol=1e-06, atol=1e-07)
    assert 'no jump run time' in res.stats
    assert 'run time' in res.stats

def test_qsc_r2_mcrhs_arguments_and_feedback_s5_7():
    rhs = _make_rhs()
    rhs.arguments({'x': 1.0})
    rhs._register_feedback('CollapseFeedback', [])

def test_qsc_r2_mcintegrator_prob_norm_funcs_s5_8():
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    solver = MCSolver(H, c_ops)
    integ = solver._get_integrator()
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    data = psi.data
    assert abs(integ._prob_func(data) - 1.0) < 1e-10
    assert abs(integ._norm_func(data) - 1.0) < 1e-10

def test_qsc_r2_mcintegrator_set_state_and_integrate_s5_9():
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    solver = MCSolver(H, c_ops)
    integ = solver._get_integrator()
    psi0 = (basis(2, 0) + 1j * basis(2, 1)).unit()
    rng = np.random.default_rng(42)
    integ.set_state(0.0, psi0.data, rng)
    t, state = integ.integrate(0.2)
    assert abs(t - 0.2) < 1e-10
    norm = integ._norm_func(state)
    assert abs(norm - 1.0) < 1e-06

def test_qsc_r2_mcintegrator_do_collapse_single_op_s5_10():
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    solver = MCSolver(H, c_ops)
    integ = solver._get_integrator()
    psi0 = (basis(2, 0) + 1j * basis(2, 1)).unit()
    rng = np.random.default_rng(42)
    integ.set_state(0.0, psi0.data, rng)
    integ._do_collapse(0.1, psi0.data)
    assert len(integ.collapses) == 1
    t_col, which = integ.collapses[0]
    assert abs(t_col - 0.1) < 1e-10
    assert which == 0

def test_qsc_r2_mcintegrator_do_collapse_multiple_ops_s5_11():
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam(), 0.2 * sigmap()]
    solver = MCSolver(H, c_ops)
    integ = solver._get_integrator()
    psi0 = (basis(2, 0) + 1j * basis(2, 1)).unit()
    rng = np.random.default_rng(42)
    integ.set_state(0.0, psi0.data, rng)
    integ._do_collapse(0.1, psi0.data)
    assert len(integ.collapses) == 1
    _, which = integ.collapses[0]
    assert which in (0, 1)

def test_qsc_r2_mcintegrator_run_generator_s5_12():
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    solver = MCSolver(H, c_ops)
    integ = solver._get_integrator()
    psi0 = (basis(2, 0) + 1j * basis(2, 1)).unit()
    rng = np.random.default_rng(42)
    integ.set_state(0.0, psi0.data, rng)
    tlist = np.linspace(0, 0.3, 4)
    out = list(integ.run(tlist))
    assert len(out) == 3
    for t, st in out:
        assert abs(integ._norm_func(st) - 1.0) < 1e-06

def test_qsc_r2_unpack_arguments_s5_13():

    def f(a, b, c=0):
        return a + b + c
    g = _unpack_arguments(f, ('a', 'b'))
    assert g([1, 2], c=3) == 6

def test_qsc_r2_mcsolve_no_c_ops_delegates_to_mesolve_s5_14():
    """No c_ops -> mesolve path (lines 171-180)."""
    H = 0.5 * sigmaz()
    tlist = np.linspace(0, 0.3, 4)
    psi0 = (basis(2, 0) + 1j * basis(2, 1)).unit()
    res = mcsolve(H, psi0, tlist, c_ops=[], e_ops=[sigmaz()])
    ref = mesolve(H, psi0, tlist, c_ops=[], e_ops=[sigmaz()])
    np.testing.assert_allclose(res.expect[0], ref.expect[0], rtol=1e-06, atol=1e-07)

def test_qsc_r2_mcsolve_state_not_qobj_raises_s5_15():
    H = 0.5 * sigmaz()
    tlist = np.linspace(0, 0.3, 4)
    with pytest.raises(TypeError, match='must be a Qobj'):
        mcsolve(H, np.array([1, 0], dtype=complex), tlist, c_ops=[0.3 * sigmam()])

def test_qsc_r2_mcsolve_ntraj_list_raises_s5_16():
    H = 0.5 * sigmaz()
    tlist = np.linspace(0, 0.3, 4)
    psi0 = basis(2, 0)
    with pytest.raises(TypeError, match='ntraj must be an integer'):
        mcsolve(H, psi0, tlist, c_ops=[0.3 * sigmam()], ntraj=[1, 2])

def test_qsc_r2_mcsolve_basic_expectation_s5_17():
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    tlist = np.linspace(0, 0.5, 6)
    psi0 = (basis(2, 0) + 1j * basis(2, 1)).unit()
    res = mcsolve(H, psi0, tlist, c_ops=c_ops, e_ops=[sigmaz()], ntraj=10, seeds=42)
    assert res.expect[0].shape == (6,)
    assert abs(res.expect[0][0]) < 1e-06

def test_qsc_r2_run_mixed_target_tol_warns_s5_18():
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    tlist = np.linspace(0, 0.3, 4)
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops)
    with pytest.warns(UserWarning, match='target tolerance'):
        solver.run(ics, tlist=tlist, ntraj=[2, 2], target_tol=0.1, seeds=42)

def test_qsc_r2_run_ntraj_list_with_pure_state_raises_s5_19():
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    tlist = np.linspace(0, 0.3, 4)
    solver = MCSolver(H, c_ops)
    with pytest.raises(ValueError, match='ntraj parameter can only be a list'):
        solver.run(basis(2, 0), tlist=tlist, ntraj=[1, 2], seeds=42)

def test_qsc_r2_get_integrator_custom_class_s5_20():
    from qutip.solver.solver_base import Integrator
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    solver = MCSolver(H, c_ops, options={'method': 'vern7'})
    integ = solver._get_integrator()
    assert isinstance(integ, MCIntegrator)
    assert integ.name == 'mcsolve'

def test_qsc_r2_collapse_feedback_s5_21():
    fb = MCSolver.CollapseFeedback()
    assert fb is not None

def test_qsc_r2_state_feedback_s5_22():
    fb = MCSolver.StateFeedback()
    assert fb is not None
    fb_raw = MCSolver.StateFeedback(raw_data=True)
    assert fb_raw is not None

def test_qsc_r2_mcsolve_vs_mesolve_differential_s5_23():
    """With many trajectories, mcsolve should approximate mesolve."""
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    tlist = np.linspace(0, 0.5, 6)
    psi0 = (basis(2, 0) + 1j * basis(2, 1)).unit()
    e_ops = [sigmaz(), sigmax()]
    mc_res = mcsolve(H, psi0, tlist, c_ops=c_ops, e_ops=e_ops, ntraj=200, seeds=42)
    me_res = mesolve(H, psi0, tlist, c_ops=c_ops, e_ops=e_ops)
    np.testing.assert_allclose(mc_res.expect[0], me_res.expect[0], rtol=0.15, atol=0.15)
    np.testing.assert_allclose(mc_res.expect[1], me_res.expect[1], rtol=0.15, atol=0.15)

def test_qsc_r2_noncommuting_hamiltonian_s5_24():
    """Use non-commuting H and c_ops with complex phases."""
    H = 0.3 * sigmax() + 0.5 * sigmay() + 0.2 * sigmaz()
    c_ops = [0.2 * sigmam(), 0.1 * sigmap()]
    tlist = np.linspace(0, 0.4, 5)
    psi0 = (basis(2, 0) + np.exp(1j * np.pi / 3) * basis(2, 1)).unit()
    res = mcsolve(H, psi0, tlist, c_ops=c_ops, e_ops=[sigmaz()], ntraj=20, seeds=42)
    assert res.expect[0].shape == (5,)
    assert abs(res.expect[0][0]) < 1e-06

def test_qsc_r2_super_operator_path_s5_25():
    """H.issuper=True path in MCSolver.__init__ (lines 480-489)."""
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    from qutip import spre, spost
    H_super = spre(H) - spost(H)
    solver = MCSolver(H_super, c_ops)
    assert solver._num_collapse == 1
    assert solver._c_ops[0].issuper

def test_qsc_r2_no_jump_simulation_s5_26():
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    tlist = np.linspace(0, 0.3, 4)
    psi0 = (basis(2, 0) + 1j * basis(2, 1)).unit()
    solver = MCSolver(H, c_ops)
    solver._initialize_run(psi0, 1, args=None, e_ops=[sigmaz()], timeout=None, target_tol=None, seeds=42)
    no_jump_result, no_jump_prob = solver._no_jump_simulation(psi0.data, tlist, [sigmaz()])
    assert 0.0 <= no_jump_prob <= 1.0
    assert no_jump_result is not None

def test_qsc_r2_run_one_traj_jump_prob_floor_high_s5_27():
    """jump_prob_floor >= 1 - norm_tol -> zero trajectory (lines 543-557)."""
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmam()]
    tlist = np.linspace(0, 0.3, 4)
    psi0 = (basis(2, 0) + 1j * basis(2, 1)).unit()
    solver = MCSolver(H, c_ops)
    solver._initialize_run(psi0, 1, args=None, e_ops=[sigmaz()], timeout=None, target_tol=None, seeds=42)
    seed, result, weight = solver._run_one_traj(None, psi0.data, tlist, [sigmaz()], jump_prob_floor=1.0)
    assert weight == 0.0
    assert result.collapse == []
