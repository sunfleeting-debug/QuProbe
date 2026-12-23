# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, destroy, sigmaz, sigmax, qeye
from qutip.solver.mcsolve import mcsolve, MCSolver
from qutip.solver.multitrajresult import McResult

@pytest.fixture
def two_level():
    """Simple two-level system: H = 0.5 * sigma_z, one collapse operator."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 1, 11)
    return (H, c_ops, psi0, tlist)

@pytest.fixture
def three_level():
    """Three-level system with two collapse operators."""
    H = qeye(3)
    c_ops = [destroy(3), 0.5 * destroy(3) * destroy(3)]
    psi0 = basis(3, 0)
    tlist = np.linspace(0, 0.5, 6)
    return (H, c_ops, psi0, tlist)

def test_mcsolve_returns_mcresult_s0_1_s0_1_s0_1_s0_1_s0_1(two_level):
    H, c_ops, psi0, tlist = two_level
    result = mcsolve(H, psi0, tlist, c_ops, ntraj=5, seeds=1)
    assert isinstance(result, McResult)

def test_mcsolve_expectation_values_shape_s0_2_s0_2_s0_2_s0_2_s0_2(two_level):
    H, c_ops, psi0, tlist = two_level
    e_ops = [sigmaz()]
    result = mcsolve(H, psi0, tlist, c_ops, e_ops=e_ops, ntraj=5, seeds=1)
    assert len(result.expect) == 1
    assert len(result.expect[0]) == len(tlist)

def test_mcsolve_multiple_e_ops_s0_3_s0_3_s0_3_s0_3_s0_3(two_level):
    H, c_ops, psi0, tlist = two_level
    e_ops = [sigmaz(), sigmax()]
    result = mcsolve(H, psi0, tlist, c_ops, e_ops=e_ops, ntraj=5, seeds=1)
    assert len(result.expect) == 2
    assert len(result.expect[0]) == len(tlist)
    assert len(result.expect[1]) == len(tlist)

def test_mcsolve_no_c_ops_falls_back_to_mesolve_s0_4_s0_4_s0_4_s0_4_s0_4(two_level):
    H, _, psi0, tlist = two_level
    result = mcsolve(H, psi0, tlist, c_ops=[], ntraj=1, seeds=1)
    assert not isinstance(result, McResult)
    assert hasattr(result, 'expect')

def test_mcsolve_state_not_qobj_raises_s0_5_s0_5_s0_5_s0_5_s0_5(two_level):
    H, c_ops, _, tlist = two_level
    with pytest.raises(TypeError, match='must be a Qobj'):
        mcsolve(H, np.array([1, 0]), tlist, c_ops, ntraj=1, seeds=1)

def test_mcsolve_ntraj_list_raises_s0_6_s0_6_s0_6_s0_6_s0_6(two_level):
    H, c_ops, psi0, tlist = two_level
    with pytest.raises(TypeError, match='ntraj must be an integer'):
        mcsolve(H, psi0, tlist, c_ops, ntraj=[1, 2], seeds=1)

def test_mcsolve_single_c_op_not_list_s0_7_s0_7_s0_7_s0_7_s0_7(two_level):
    H, c_ops, psi0, tlist = two_level
    result = mcsolve(H, psi0, tlist, c_ops[0], ntraj=3, seeds=1)
    assert isinstance(result, McResult)

def test_mcsolve_seeds_reproducible_s0_8_s0_8_s0_8_s0_8_s0_8(two_level):
    H, c_ops, psi0, tlist = two_level
    e_ops = [sigmaz()]
    r1 = mcsolve(H, psi0, tlist, c_ops, e_ops=e_ops, ntraj=5, seeds=42)
    r2 = mcsolve(H, psi0, tlist, c_ops, e_ops=e_ops, ntraj=5, seeds=42)
    np.testing.assert_allclose(r1.expect[0], r2.expect[0])

def test_mcsolve_three_level_s0_9_s0_9_s0_9_s0_9_s0_9(three_level):
    H, c_ops, psi0, tlist = three_level
    e_ops = [qeye(3)]
    result = mcsolve(H, psi0, tlist, c_ops, e_ops=e_ops, ntraj=5, seeds=1)
    assert isinstance(result, McResult)
    assert len(result.expect) == 1
    assert len(result.expect[0]) == len(tlist)

def test_mcsolve_with_args_s0_10_s0_10_s0_10_s0_10_s0_10(two_level):
    H, c_ops, psi0, tlist = two_level
    H_td = [sigmaz(), [sigmax(), lambda t, a: a * np.sin(t)]]
    result = mcsolve(H_td, psi0, tlist, c_ops, args={'a': 0.1}, ntraj=3, seeds=1)
    assert isinstance(result, McResult)

def test_mcsolve_with_options_s0_11_s0_11_s0_11_s0_11_s0_11(two_level):
    H, c_ops, psi0, tlist = two_level
    result = mcsolve(H, psi0, tlist, c_ops, ntraj=3, seeds=1, options={'store_states': True})
    assert isinstance(result, McResult)

def test_mcsolve_keep_runs_results_s0_12_s0_12_s0_12_s0_12_s0_12(two_level):
    H, c_ops, psi0, tlist = two_level
    e_ops = [sigmaz()]
    result = mcsolve(H, psi0, tlist, c_ops, e_ops=e_ops, ntraj=3, seeds=1, options={'keep_runs_results': True})
    assert len(result.runs_expect) == 1
    assert result.runs_expect[0].shape == (3, len(tlist))

def test_mcsolve_target_tol_s0_13_s0_13_s0_13_s0_13_s0_13(two_level):
    H, c_ops, psi0, tlist = two_level
    e_ops = [sigmaz()]
    result = mcsolve(H, psi0, tlist, c_ops, e_ops=e_ops, ntraj=10, seeds=1, target_tol=0.5)
    assert isinstance(result, McResult)

def test_mcsolve_timeout_s0_14_s0_14_s0_14_s0_14_s0_14(two_level):
    H, c_ops, psi0, tlist = two_level
    e_ops = [sigmaz()]
    result = mcsolve(H, psi0, tlist, c_ops, e_ops=e_ops, ntraj=100, seeds=1, timeout=0.001)
    assert isinstance(result, McResult)

def test_mcsolver_instantiation_s0_15_s0_15_s0_15_s0_15_s0_15(two_level):
    H, c_ops, _, _ = two_level
    solver = MCSolver(H, c_ops)
    assert solver.name == 'mcsolve'
    assert solver._num_collapse == 1

def test_mcsolver_single_c_op_s0_16_s0_16_s0_16_s0_16_s0_16(two_level):
    H, c_ops, _, _ = two_level
    solver = MCSolver(H, c_ops[0])
    assert solver._num_collapse == 1

def test_mcsolver_run_returns_mcresult_s0_17_s0_17_s0_17_s0_17_s0_17(two_level):
    H, c_ops, psi0, tlist = two_level
    solver = MCSolver(H, c_ops)
    result = solver.run(psi0, tlist, ntraj=5, seeds=1)
    assert isinstance(result, McResult)

def test_mcsolver_run_with_e_ops_s0_18_s0_18_s0_18_s0_18_s0_18(two_level):
    H, c_ops, psi0, tlist = two_level
    solver = MCSolver(H, c_ops)
    result = solver.run(psi0, tlist, ntraj=5, e_ops=[sigmaz()], seeds=1)
    assert len(result.expect) == 1
    assert len(result.expect[0]) == len(tlist)

def test_mcsolver_run_default_ntraj_s0_19_s0_19_s0_19_s0_19_s0_19(two_level):
    H, c_ops, psi0, tlist = two_level
    solver = MCSolver(H, c_ops)
    result = solver.run(psi0, tlist, seeds=1)
    assert isinstance(result, McResult)

def test_mcsolver_run_mixed_state_s0_20_s0_20_s0_20_s0_20_s0_20(two_level):
    H, c_ops, _, tlist = two_level
    rho0 = 0.5 * qeye(2)
    solver = MCSolver(H, c_ops)
    result = solver.run(rho0, tlist, ntraj=5, seeds=1)
    assert isinstance(result, McResult)

def test_mcsolver_run_mixed_state_list_s0_21_s0_21_s0_21_s0_21_s0_21(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops)
    result = solver.run(ics, tlist, ntraj=[3, 3], seeds=1)
    assert isinstance(result, McResult)

def test_mcsolver_run_mixed_state_ntraj_list_raises_s0_22_s0_22_s0_22_s0_22_s0_22(two_level):
    H, c_ops, psi0, tlist = two_level
    solver = MCSolver(H, c_ops)
    with pytest.raises(ValueError, match='ntraj parameter can only be a list'):
        solver.run(psi0, tlist, ntraj=[1, 2], seeds=1)

def test_mcsolver_run_mixed_target_tol_warns_s0_23_s0_23_s0_23_s0_23_s0_23(two_level):
    H, c_ops, _, tlist = two_level
    rho0 = 0.5 * qeye(2)
    solver = MCSolver(H, c_ops)
    with pytest.warns(UserWarning, match='mixed initial state'):
        solver.run(rho0, tlist, ntraj=5, seeds=1, target_tol=0.5)

def test_mcsolver_improved_sampling_s0_24_s0_24_s0_24_s0_24_s0_24(two_level):
    H, c_ops, psi0, tlist = two_level
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(psi0, tlist, ntraj=5, e_ops=[sigmaz()], seeds=1)
    assert isinstance(result, McResult)

def test_mcsolver_improved_sampling_mixed_s0_25_s0_25_s0_25_s0_25_s0_25(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=[3, 3], seeds=1)
    assert isinstance(result, McResult)

def test_mcsolver_avail_integrators_s0_26_s0_26_s0_26_s0_26_s0_26(two_level):
    H, c_ops, _, _ = two_level
    solver = MCSolver(H, c_ops)
    integrators = solver.avail_integrators()
    assert 'vern7' in integrators

def test_mcsolver_superoperator_hamiltonian_s0_27_s0_27_s0_27_s0_27_s0_27(two_level):
    H, c_ops, _, tlist = two_level
    H_super = qutip.spre(H)
    solver = MCSolver(H_super, c_ops)
    assert solver._num_collapse == 1

def test_mcsolver_collapse_feedback_s0_28_s0_28_s0_28_s0_28_s0_28(two_level):
    H, c_ops, _, _ = two_level
    fb = MCSolver.CollapseFeedback()
    assert fb is not None

def test_mcsolver_state_feedback_s0_29_s0_29_s0_29_s0_29_s0_29(two_level):
    H, c_ops, _, _ = two_level
    fb = MCSolver.StateFeedback()
    assert fb is not None

def test_mcsolver_state_feedback_raw_data_s0_30_s0_30_s0_30_s0_30_s0_30(two_level):
    H, c_ops, _, _ = two_level
    fb = MCSolver.StateFeedback(raw_data=True)
    assert fb is not None

def test_mcsolver_options_defaults_s0_31_s0_31_s0_31_s0_31_s0_31(two_level):
    H, c_ops, _, _ = two_level
    solver = MCSolver(H, c_ops)
    assert solver.options['method'] == 'vern7'
    assert solver.options['norm_steps'] == 25
    assert solver.options['mc_corr_eps'] == 1e-10

def test_mcsolver_options_setter_s0_32_s0_32_s0_32_s0_32_s0_32(two_level):
    H, c_ops, _, _ = two_level
    solver = MCSolver(H, c_ops)
    solver.options = {'method': 'vern9'}
    assert solver.options['method'] == 'vern9'

def test_mcsolver_run_keep_runs_results_s0_33_s0_33_s0_33_s0_33_s0_33(two_level):
    H, c_ops, psi0, tlist = two_level
    solver = MCSolver(H, c_ops, options={'keep_runs_results': True})
    result = solver.run(psi0, tlist, ntraj=3, e_ops=[sigmaz()], seeds=1)
    assert len(result.runs_expect) == 1
    assert result.runs_expect[0].shape == (3, len(tlist))

def test_mcsolver_run_store_states_s0_34_s0_34_s0_34_s0_34_s0_34(two_level):
    H, c_ops, psi0, tlist = two_level
    solver = MCSolver(H, c_ops, options={'store_states': True})
    result = solver.run(psi0, tlist, ntraj=3, seeds=1)
    assert result.states is not None

def test_mcsolver_run_store_final_state_s0_35_s0_35_s0_35_s0_35_s0_35(two_level):
    H, c_ops, psi0, tlist = two_level
    solver = MCSolver(H, c_ops, options={'store_final_state': True})
    result = solver.run(psi0, tlist, ntraj=3, seeds=1)
    assert result.final_state is not None

def test_mcsolver_run_seeds_reproducible_s0_36_s0_36_s0_36_s0_36_s0_36(two_level):
    H, c_ops, psi0, tlist = two_level
    solver = MCSolver(H, c_ops)
    r1 = solver.run(psi0, tlist, ntraj=5, e_ops=[sigmaz()], seeds=7)
    r2 = solver.run(psi0, tlist, ntraj=5, e_ops=[sigmaz()], seeds=7)
    np.testing.assert_allclose(r1.expect[0], r2.expect[0])

def test_mcsolver_run_three_level_s0_37_s0_37_s0_37_s0_37_s0_37(three_level):
    H, c_ops, psi0, tlist = three_level
    solver = MCSolver(H, c_ops)
    result = solver.run(psi0, tlist, ntraj=5, e_ops=[qeye(3)], seeds=1)
    assert isinstance(result, McResult)
    assert len(result.expect) == 1
    assert len(result.expect[0]) == len(tlist)

def test_mcsolver_run_timeout_s0_38_s0_38_s0_38_s0_38_s0_38(two_level):
    H, c_ops, psi0, tlist = two_level
    solver = MCSolver(H, c_ops)
    result = solver.run(psi0, tlist, ntraj=100, e_ops=[sigmaz()], seeds=1, timeout=0.001)
    assert isinstance(result, McResult)

def test_mcsolver_run_target_tol_s0_39_s0_39_s0_39_s0_39_s0_39(two_level):
    H, c_ops, psi0, tlist = two_level
    solver = MCSolver(H, c_ops)
    result = solver.run(psi0, tlist, ntraj=10, e_ops=[sigmaz()], seeds=1, target_tol=0.5)
    assert isinstance(result, McResult)

def test_mcsolver_run_improved_sampling_target_tol_s0_40_s0_40_s0_40_s0_40_s0_40(two_level):
    H, c_ops, psi0, tlist = two_level
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(psi0, tlist, ntraj=10, e_ops=[sigmaz()], seeds=1, target_tol=0.5)
    assert isinstance(result, McResult)

def test_mcsolver_run_improved_sampling_timeout_s0_41_s0_41_s0_41_s0_41_s0_41(two_level):
    H, c_ops, psi0, tlist = two_level
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(psi0, tlist, ntraj=100, e_ops=[sigmaz()], seeds=1, timeout=0.001)
    assert isinstance(result, McResult)

def test_mcsolver_run_improved_sampling_mixed_timeout_s0_42_s0_42_s0_42_s0_42_s0_42(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=[50, 50], seeds=1, timeout=0.001)
    assert isinstance(result, McResult)

def test_mcsolver_run_improved_sampling_mixed_initial_states_s0_43_s0_43_s0_43_s0_43_s0_43(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=[3, 3], seeds=1)
    assert result.initial_states is not None
    assert result.ntraj_per_initial_state == [3, 3]

def test_mcsolver_run_mixed_state_list_improved_sampling_s0_44_s0_44_s0_44_s0_44_s0_44(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=[3, 3], seeds=1)
    assert isinstance(result, McResult)

def test_mcsolver_run_mixed_state_default_ntraj_s0_45_s0_45_s0_45_s0_45_s0_45(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops)
    result = solver.run(ics, tlist, seeds=1)
    assert isinstance(result, McResult)

def test_mcsolver_run_mixed_state_improved_sampling_default_ntraj_s0_46_s0_46_s0_46_s0_46_s0_46(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, seeds=1)
    assert isinstance(result, McResult)

def test_mcsolver_run_improved_sampling_no_jump_stats_s0_47_s0_47_s0_47_s0_47_s0_47(two_level):
    H, c_ops, psi0, tlist = two_level
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(psi0, tlist, ntraj=5, e_ops=[sigmaz()], seeds=1)
    assert 'no jump run time' in result.stats
    assert 'run time' in result.stats

def test_mcsolver_run_improved_sampling_mixed_no_jump_stats_s0_48_s0_48_s0_48_s0_48_s0_48(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=[3, 3], seeds=1)
    assert 'no jump run time' in result.stats
    assert 'run time' in result.stats

def test_mcsolver_run_improved_sampling_mixed_initial_states_restored_s0_49_s0_49_s0_49_s0_49_s0_49(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=[3, 3], seeds=1)
    assert len(result.initial_states) == 2
    assert all((isinstance(s, Qobj) for s in result.initial_states))

def test_mcsolver_run_improved_sampling_mixed_ntraj_per_initial_state_s0_50_s0_50_s0_50_s0_50_s0_50(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=[3, 3], seeds=1)
    assert result.ntraj_per_initial_state == [3, 3]

def test_mcsolver_run_improved_sampling_mixed_ntraj_list_s0_51_s0_51_s0_51_s0_51_s0_51(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=[2, 4], seeds=1)
    assert result.ntraj_per_initial_state == [2, 4]

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_s0_52_s0_52_s0_52_s0_52_s0_52(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=3, seeds=1)
    assert isinstance(result, McResult)

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_initial_states_s0_53_s0_53_s0_53_s0_53_s0_53(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=3, seeds=1)
    assert len(result.initial_states) == 2

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_no_jump_stats_s0_54_s0_54_s0_54_s0_54_s0_54(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=3, seeds=1)
    assert 'no jump run time' in result.stats
    assert 'run time' in result.stats

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_expect_s0_55_s0_55_s0_55_s0_55_s0_55(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=3, e_ops=[sigmaz()], seeds=1)
    assert len(result.expect) == 1
    assert len(result.expect[0]) == len(tlist)

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_store_states_s0_56_s0_56_s0_56_s0_56_s0_56(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True, 'store_states': True})
    result = solver.run(ics, tlist, ntraj=3, seeds=1)
    assert result.states is not None

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_store_final_state_s0_57_s0_57_s0_57_s0_57_s0_57(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True, 'store_final_state': True})
    result = solver.run(ics, tlist, ntraj=3, seeds=1)
    assert result.final_state is not None

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_seeds_reproducible_s0_58_s0_58_s0_58_s0_58_s0_58(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    r1 = solver.run(ics, tlist, ntraj=3, e_ops=[sigmaz()], seeds=11)
    r2 = solver.run(ics, tlist, ntraj=3, e_ops=[sigmaz()], seeds=11)
    np.testing.assert_allclose(r1.expect[0], r2.expect[0])

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_timeout_s0_59_s0_59_s0_59_s0_59_s0_59(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=100, seeds=1, timeout=0.001)
    assert isinstance(result, McResult)

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_target_tol_warns_s0_60_s0_60_s0_60_s0_60_s0_60(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    with pytest.warns(UserWarning, match='mixed initial state'):
        solver.run(ics, tlist, ntraj=3, seeds=1, target_tol=0.5)

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_ntraj_list_s0_61_s0_61_s0_61_s0_61_s0_61(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=[2, 4], seeds=1)
    assert result.ntraj_per_initial_state == [2, 4]

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_ntraj_list_expect_s0_62_s0_62_s0_62_s0_62_s0_62(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=[2, 4], e_ops=[sigmaz()], seeds=1)
    assert len(result.expect) == 1
    assert len(result.expect[0]) == len(tlist)

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_ntraj_list_keep_runs_s0_63_s0_63_s0_63_s0_63_s0_63(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True, 'keep_runs_results': True})
    result = solver.run(ics, tlist, ntraj=[2, 4], e_ops=[sigmaz()], seeds=1)
    assert len(result.runs_expect) == 1
    assert result.runs_expect[0].shape == (6, len(tlist))

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_ntraj_list_store_states_s0_64_s0_64_s0_64_s0_64_s0_64(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True, 'store_states': True})
    result = solver.run(ics, tlist, ntraj=[2, 4], seeds=1)
    assert result.states is not None

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_ntraj_list_store_final_state_s0_65_s0_65_s0_65_s0_65_s0_65(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True, 'store_final_state': True})
    result = solver.run(ics, tlist, ntraj=[2, 4], seeds=1)
    assert result.final_state is not None

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_ntraj_list_seeds_reproducible_s0_66_s0_66_s0_66_s0_66_s0_66(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    r1 = solver.run(ics, tlist, ntraj=[2, 4], e_ops=[sigmaz()], seeds=13)
    r2 = solver.run(ics, tlist, ntraj=[2, 4], e_ops=[sigmaz()], seeds=13)
    np.testing.assert_allclose(r1.expect[0], r2.expect[0])

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_ntraj_list_timeout_s0_67_s0_67_s0_67_s0_67_s0_67(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=[50, 50], seeds=1, timeout=0.001)
    assert isinstance(result, McResult)

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_ntraj_list_target_tol_warns_s0_68_s0_68_s0_68_s0_68_s0_68(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    with pytest.warns(UserWarning, match='mixed initial state'):
        solver.run(ics, tlist, ntraj=[2, 4], seeds=1, target_tol=0.5)

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_ntraj_list_initial_states_s0_69_s0_69_s0_69_s0_69_s0_69(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=[2, 4], seeds=1)
    assert len(result.initial_states) == 2

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_ntraj_list_no_jump_stats_s0_70_s0_70_s0_70_s0_70_s0_70(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=[2, 4], seeds=1)
    assert 'no jump run time' in result.stats
    assert 'run time' in result.stats

def test_mcsolver_run_improved_sampling_mixed_ntraj_int_ntraj_list_ntraj_per_initial_state_s0_71_s0_71_s0_71_s0_71_s0_71(two_level):
    H, c_ops, _, tlist = two_level
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    result = solver.run(ics, tlist, ntraj=[2, 4], seeds=1)
    assert result.ntraj_per_initial_state == [2, 4]
import warnings
import pytest
import numpy as np
import qutip
from qutip import Qobj, QobjEvo, basis, destroy, sigmaz, sigmax, qeye, tensor
from qutip.solver.mcsolve import mcsolve, MCSolver, MCIntegrator, _MCRHS
from qutip.solver.mesolve import MESolver

def _two_level_system():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 1, 5)
    return (H, c_ops, psi0, tlist)

def test_mcsolve_empty_c_ops_falls_back_to_mesolve_s1_1_s0_72_s0_72_s0_72_s0_72():
    """With no collapse operators, mcsolve should delegate to mesolve."""
    H = sigmaz()
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 1, 5)
    res = mcsolve(H, psi0, tlist, c_ops=[], e_ops=[sigmaz()])
    assert not hasattr(res, 'runs_expect')
    assert res.expect[0].shape == (5,)

def test_mcsolve_empty_c_ops_filters_options_s1_2_s0_73_s0_73_s0_73_s0_73():
    """Options not valid for MESolver should be silently dropped."""
    H = sigmaz()
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 1, 5)
    options = {'norm_steps': 10, 'atol': 1e-08, 'progress_bar': False}
    res = mcsolve(H, psi0, tlist, c_ops=[], e_ops=[sigmaz()], options=options)
    assert res.expect[0].shape == (5,)

def test_mcsolve_non_qobj_state_raises_typeerror_s1_3_s0_74_s0_74_s0_74_s0_74():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    tlist = np.linspace(0, 1, 5)
    with pytest.raises(TypeError, match='must be a Qobj'):
        mcsolve(H, np.array([1, 0]), tlist, c_ops=c_ops)

def test_mcsolve_ntraj_list_raises_typeerror_s1_4_s0_75_s0_75_s0_75_s0_75():
    H, c_ops, psi0, tlist = _two_level_system()
    with pytest.raises(TypeError, match='ntraj must be an integer'):
        mcsolve(H, psi0, tlist, c_ops=c_ops, ntraj=[10, 10])

def test_mcsolve_ntraj_tuple_raises_typeerror_s1_5_s0_76_s0_76_s0_76_s0_76():
    H, c_ops, psi0, tlist = _two_level_system()
    with pytest.raises(TypeError, match='ntraj must be an integer'):
        mcsolve(H, psi0, tlist, c_ops=c_ops, ntraj=(5, 5))

def test_mcsolve_single_c_op_not_in_list_s1_6_s0_77_s0_77_s0_77_s0_77():
    """A single Qobj c_op (not wrapped in a list) should be accepted."""
    H = sigmaz()
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 1, 5)
    res = mcsolve(H, psi0, tlist, c_ops=0.1 * destroy(2), ntraj=2, e_ops=[sigmaz()], seeds=1)
    assert res.expect[0].shape == (5,)

def test_mcsolve_with_args_s1_7_s0_78_s0_78_s0_78_s0_78():
    """Time-dependent Hamiltonian with args should work."""
    H = [sigmaz(), [sigmax(), lambda t, w: np.cos(w * t)]]
    c_ops = [0.1 * destroy(2)]
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 1, 5)
    res = mcsolve(H, psi0, tlist, c_ops=c_ops, args={'w': 1.0}, ntraj=2, e_ops=[sigmaz()], seeds=1)
    assert res.expect[0].shape == (5,)

def test_mcsolve_seeds_reproducibility_s1_8_s0_79_s0_79_s0_79_s0_79():
    H, c_ops, psi0, tlist = _two_level_system()
    r1 = mcsolve(H, psi0, tlist, c_ops=c_ops, ntraj=3, e_ops=[sigmaz()], seeds=42)
    r2 = mcsolve(H, psi0, tlist, c_ops=c_ops, ntraj=3, e_ops=[sigmaz()], seeds=42)
    np.testing.assert_allclose(r1.expect[0], r2.expect[0])

def test_mcsolve_timeout_returns_result_s1_9_s0_80_s0_80_s0_80_s0_80():
    H, c_ops, psi0, tlist = _two_level_system()
    res = mcsolve(H, psi0, tlist, c_ops=c_ops, ntraj=5, e_ops=[sigmaz()], timeout=0.0, seeds=1)
    assert res is not None

def test_mcsolver_single_c_op_wrapped_s1_10_s0_81_s0_81_s0_81_s0_81():
    H = sigmaz()
    c_op = 0.1 * destroy(2)
    solver = MCSolver(H, c_op)
    assert solver._num_collapse == 1

def test_mcsolver_super_operator_hamiltonian_s1_11_s0_82_s0_82_s0_82_s0_82():
    """If H is a superoperator, c_ops should be converted to spre/spost."""
    H = qutip.liouvillian(sigmaz(), [0.1 * destroy(2)])
    c_ops = [0.1 * destroy(2)]
    solver = MCSolver(H, c_ops)
    assert solver._num_collapse == 1
    assert solver.rhs.issuper

def test_mcsolver_avail_integrators_contains_default_s1_12_s0_83_s0_83_s0_83_s0_83():
    integrators = MCSolver.avail_integrators()
    assert 'vern7' in integrators

def test_mcsolver_options_setter_s1_13_s0_84_s0_84_s0_84_s0_84():
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops)
    solver.options = {'norm_steps': 5}
    assert solver.options['norm_steps'] == 5

def test_mcsolver_initialize_stats_s1_14_s0_85_s0_85_s0_85_s0_85():
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops)
    stats = solver._initialize_stats()
    assert stats['solver'] == 'Master Equation Evolution'
    assert stats['num_collapse'] == 1
    assert 'method' in stats

def test_mcsolver_run_ntraj_list_with_pure_state_raises_s1_15_s0_86_s0_86_s0_86_s0_86():
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops)
    with pytest.raises(ValueError, match='ntraj parameter can only be a list'):
        solver.run(psi0, tlist, ntraj=[2, 2])

def test_mcsolver_run_mixed_state_with_target_tol_warns_s1_16_s0_87_s0_87_s0_87_s0_87():
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops)
    rho0 = 0.5 * qeye(2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        solver.run(rho0, tlist, ntraj=2, target_tol=0.1, seeds=1)
    assert any(('mixed initial state' in str(x.message) for x in w))

def test_mcsolver_run_mixed_state_default_ntraj_s1_17_s0_88_s0_88_s0_88_s0_88():
    """For a mixed state, ntraj defaults to number of eigenstates."""
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops)
    rho0 = 0.5 * qeye(2)
    res = solver.run(rho0, tlist, seeds=1)
    assert res is not None

def test_mcsolver_run_pure_state_default_ntraj_s1_18_s0_89_s0_89_s0_89_s0_89():
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops)
    res = solver.run(psi0, tlist, seeds=1)
    assert res is not None

def test_mcsolver_run_list_of_pure_states_s1_19_s0_90_s0_90_s0_90_s0_90():
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops)
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    res = solver.run(ics, tlist, ntraj=[2, 2], seeds=1)
    assert res is not None

def test_mcsolver_run_improved_sampling_pure_s1_20_s0_91_s0_91_s0_91_s0_91():
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    res = solver.run(psi0, tlist, ntraj=2, e_ops=[sigmaz()], seeds=1)
    assert res.expect[0].shape == (5,)

def test_mcsolver_run_improved_sampling_mixed_s1_21_s0_92_s0_92_s0_92_s0_92():
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops, options={'improved_sampling': True})
    ics = [(basis(2, 0), 0.5), (basis(2, 1), 0.5)]
    res = solver.run(ics, tlist, ntraj=[2, 2], e_ops=[sigmaz()], seeds=1)
    assert res is not None

def test_mcintegrator_arguments_noop_when_empty_s1_22_s0_93_s0_93_s0_93_s0_93():
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops)
    integ = solver._get_integrator()
    integ.arguments({})

def test_mcintegrator_integrator_options_property_s1_23_s0_94_s0_94_s0_94_s0_94():
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops)
    integ = solver._get_integrator()
    assert isinstance(integ.integrator_options, dict)

def test_mcintegrator_reset_s1_24_s0_95_s0_95_s0_95_s0_95():
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops)
    integ = solver._get_integrator()
    integ.reset(hard=False)

def test_mcrhs_call_returns_rhs_s1_25_s0_96_s0_96_s0_96_s0_96():
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops)
    rhs = solver.rhs
    assert isinstance(rhs, _MCRHS)
    assert rhs() is rhs.rhs

def test_collapse_feedback_classmethod_s1_26_s0_97_s0_97_s0_97_s0_97():
    fb = MCSolver.CollapseFeedback()
    assert fb is not None

def test_state_feedback_classmethod_qobj_s1_27_s0_98_s0_98_s0_98_s0_98():
    fb = MCSolver.StateFeedback()
    assert fb is not None

def test_state_feedback_classmethod_raw_data_s1_28_s0_99_s0_99_s0_99_s0_99():
    fb = MCSolver.StateFeedback(raw_data=True)
    assert fb is not None

def test_run_one_traj_jump_prob_floor_near_one_s1_29_s0_100_s0_100_s0_100_s0_100():
    """When jump_prob_floor is ~1, trajectory should be zero."""
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops)
    solver._initialize_run(psi0, 1, args=None, e_ops=[sigmaz()], timeout=None, target_tol=None, seeds=1)
    seed, result, weight = solver._run_one_traj(None, psi0.full().ravel(), tlist, [sigmaz()], jump_prob_floor=1.0)
    assert weight == 0.0
    assert result.collapse == []

def test_restore_state_roundtrip_s1_30_s0_101_s0_101_s0_101_s0_101():
    H, c_ops, psi0, tlist = _two_level_system()
    solver = MCSolver(H, c_ops)
    solver._initialize_run(psi0, 1, args=None, e_ops=None, timeout=None, target_tol=None, seeds=1)
    data = psi0.full().ravel()
    restored = solver._restore_state(data)
    assert isinstance(restored, Qobj)
    assert restored.shape == psi0.shape
import numpy as np
import pytest
from qutip import basis, sigmaz, Qobj
from qutip.core.data import Dense
from qutip.solver.mcsolve import MCSolver

def _two_level_system_s1():
    H = sigmaz()
    c_ops = [basis(2, 0) * basis(2, 1).dag()]
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 1, 5)
    return (H, c_ops, psi0, tlist)

def test_set_state_target_norm_uses_jump_prob_floor_correctly_s1_1_s0_102_s0_102_s0_102():
    """target_norm must be in [jump_prob_floor, 1] and equal
    random()*(1-jump_prob_floor) + jump_prob_floor."""
    H, c_ops, psi0, tlist = _two_level_system_s1()
    solver = MCSolver(H, c_ops)
    integ = solver._get_integrator()

    class FixedRNG:

        def __init__(self, value):
            self._value = value

        def random(self):
            return self._value
    state0 = Dense(psi0.full().ravel())
    for floor in (0.0, 0.1, 0.25, 0.75, 0.9):
        for r in (0.0, 0.3, 0.7, 1.0):
            rng = FixedRNG(r)
            integ.set_state(0.0, state0, rng, no_jump=False, jump_prob_floor=floor)
            expected = r * (1 - floor) + floor
            assert integ.target_norm == pytest.approx(expected), f'floor={floor}, r={r}: got {integ.target_norm}, expected {expected}'
            assert floor - 1e-12 <= integ.target_norm <= 1.0 + 1e-12
import numpy as np
import pytest
from qutip import basis, sigmaz, Qobj, spre, spost, qeye, tensor
from qutip.solver.mcsolve import MCSolver

def test_superoperator_rhs_uses_plus_not_minus_in_collapse_term_s1_1_s0_103_s0_103():
    """In the H.issuper branch, the RHS must subtract 0.5*(spre(cdc) + spost(cdc)),
    not 0.5*(spre(cdc) - spost(cdc))."""
    H_super = spre(sigmaz())
    c_op = basis(2, 0) * basis(2, 1).dag()
    solver = MCSolver(H_super, [c_op])
    rhs = solver.rhs
    cdc = c_op.dag() @ c_op
    expected = Qobj(H_super) - 0.5 * (spre(cdc) + spost(cdc))
    got_mat = rhs.rhs(0).full()
    exp_mat = expected.full()
    assert np.allclose(got_mat, exp_mat, atol=1e-10), f'RHS mismatch: got\n{got_mat}\nexpected\n{exp_mat}'
    mutated = Qobj(H_super) - 0.5 * (spre(cdc) - spost(cdc))
    assert not np.allclose(got_mat, mutated.full(), atol=1e-10), 'RHS matches the mutated (minus) form; expected the correct (plus) form.'
import pytest
from qutip import sigmaz
from qutip.solver.mcsolve import MCSolver

def test_mc_integrator_init_empty_c_ops_raises_index_error_s1_1_s0_104():
    """Original MCIntegrator.__init__ indexes self._c_ops[0] unconditionally,
    so an empty c_ops list must raise IndexError. The mutant guards with
    `if self._c_ops else False` and silently sets issuper=False instead."""
    H = sigmaz()
    with pytest.raises(IndexError):
        MCSolver(H, [])

# === Segment 1 ===
import numpy as np
import pytest
from qutip import basis, sigmaz, Qobj
from qutip.solver.mcsolve import MCSolver

def test_mc_integrator_run_passes_collapse_false_to_integrate_s1_1():
    """MCIntegrator.run must call self.integrate(t, False) for each t in tlist[1:].
    The mutant passes True (collapse=True), which would apply collapse operators
    during the step and change the yielded results."""
    H = sigmaz()
    c_ops = [basis(2, 0) * basis(2, 1).dag()]
    psi0 = basis(2, 0)
    tlist = np.linspace(0, 1, 5)
    solver = MCSolver(H, c_ops)
    solver._initialize_run(psi0, 1, args=None, e_ops=None, timeout=None, target_tol=None, seeds=1)
    integ = solver._get_integrator()
    calls = []

    def spy_integrate(t, collapse):
        calls.append((t, collapse))
        return None
    integ.integrate = spy_integrate
    results = list(integ.run(tlist))
    assert len(calls) == len(tlist) - 1
    for (t, collapse), expected_t in zip(calls, tlist[1:]):
        assert t == pytest.approx(expected_t)
        assert collapse is False, f'integrate called with collapse={collapse!r} at t={t}; expected False'
    assert len(results) == len(tlist) - 1
