# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Statevector
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_dirty_i15, _synth_mcx_special_cases, synth_mcx_n_clean_m15, synth_mcx_1_clean_b95, synth_mcx_gray_code, synth_mcx_noaux_v24, synth_mcx_noaux_hp24, _n_parallel_ccx_x, _linear_depth_ladder_ops, synth_mcx_1_kg24, synth_mcx_1_clean_kg24, synth_mcx_1_dirty_kg24, _build_logn_depth_ccx_ladder, synth_mcx_2_kg24, synth_mcx_2_clean_kg24, synth_mcx_2_dirty_kg24, synth_c3x, synth_c4x

def _mcx_reference(num_ctrl_qubits):
    """Reference MCX circuit: X on target controlled on all controls."""
    qc = QuantumCircuit(num_ctrl_qubits + 1)
    qc.mcx(list(range(num_ctrl_qubits)), num_ctrl_qubits)
    return qc

def _assert_mcx_equivalent(circ, num_ctrl_qubits, ignore_phase=False):
    """Check that circ implements MCX on num_ctrl_qubits controls + 1 target.

    The circuit may use additional ancilla qubits. We verify that the
    circuit's action on the computational basis states (with ancillas
    starting in |0>) matches the reference MCX on the first n qubits,
    with ancillas returning to |0>.
    """
    assert circ.num_qubits >= num_ctrl_qubits + 1
    ref = _mcx_reference(num_ctrl_qubits)
    n = num_ctrl_qubits + 1
    total = circ.num_qubits
    anc_dim = 2 ** (total - n)
    ref_full = QuantumCircuit(total)
    ref_full.compose(ref, qubits=list(range(n)), inplace=True)
    if ignore_phase:
        for i in range(2 ** n):
            sv_in = Statevector.from_int(i * anc_dim, 2 ** total)
            sv_out = sv_in.evolve(circ)
            sv_ref = sv_in.evolve(ref_full)
            overlap = np.vdot(sv_ref.data, sv_out.data)
            assert np.isclose(abs(overlap), 1.0, atol=1e-08)
    else:
        op = Operator(circ)
        ref_op = Operator(ref_full)
        for i in range(2 ** n):
            idx = i * anc_dim
            col = op.data[:, idx]
            ref_col = ref_op.data[:, idx]
            for j in range(2 ** n):
                out_idx = j * anc_dim
                assert np.isclose(col[out_idx], ref_col[out_idx], atol=1e-08), f'Mismatch at input {i}, output {j}: got {col[out_idx]}, expected {ref_col[out_idx]}'

def test_synth_mcx_n_dirty_i15_negative_raises_s0_1():
    with pytest.raises(QiskitError):
        synth_mcx_n_dirty_i15(-1)

def test_synth_mcx_n_dirty_i15_zero_controls_s0_2():
    circ = synth_mcx_n_dirty_i15(0)
    assert circ.num_qubits == 1
    _assert_mcx_equivalent(circ, 0)

def test_synth_mcx_n_dirty_i15_one_control_s0_3():
    circ = synth_mcx_n_dirty_i15(1)
    assert circ.num_qubits == 2
    _assert_mcx_equivalent(circ, 1)

def test_synth_mcx_n_dirty_i15_two_controls_s0_4():
    circ = synth_mcx_n_dirty_i15(2)
    assert circ.num_qubits == 3
    _assert_mcx_equivalent(circ, 2)

def test_synth_mcx_n_dirty_i15_three_controls_s0_5():
    circ = synth_mcx_n_dirty_i15(3)
    assert circ.num_qubits >= 4
    _assert_mcx_equivalent(circ, 3)

def test_synth_mcx_n_dirty_i15_five_controls_s0_6():
    circ = synth_mcx_n_dirty_i15(5)
    assert circ.num_qubits >= 6
    _assert_mcx_equivalent(circ, 5)

def test_synth_mcx_n_dirty_i15_relative_phase_s0_7():
    circ = synth_mcx_n_dirty_i15(4, relative_phase=True)
    assert circ.num_qubits >= 5
    _assert_mcx_equivalent(circ, 4, ignore_phase=True)

def test_synth_mcx_n_dirty_i15_action_only_s0_8():
    circ = synth_mcx_n_dirty_i15(4, action_only=True)
    assert circ.num_qubits >= 5
    _assert_mcx_equivalent(circ, 4, ignore_phase=True)

def test_synth_mcx_special_cases_zero_s0_9():
    circ = _synth_mcx_special_cases(0)
    assert circ.num_qubits == 1
    _assert_mcx_equivalent(circ, 0)

def test_synth_mcx_special_cases_one_s0_10():
    circ = _synth_mcx_special_cases(1)
    assert circ.num_qubits == 2
    _assert_mcx_equivalent(circ, 1)

def test_synth_mcx_special_cases_two_s0_11():
    circ = _synth_mcx_special_cases(2)
    assert circ.num_qubits == 3
    _assert_mcx_equivalent(circ, 2)

def test_synth_mcx_special_cases_three_raises_s0_12():
    with pytest.raises(QiskitError):
        _synth_mcx_special_cases(3)

def test_synth_mcx_special_cases_negative_raises_s0_13():
    with pytest.raises(QiskitError):
        _synth_mcx_special_cases(-1)

def test_synth_mcx_n_clean_m15_negative_raises_s0_14():
    with pytest.raises(QiskitError):
        synth_mcx_n_clean_m15(-1)

def test_synth_mcx_n_clean_m15_zero_s0_15():
    circ = synth_mcx_n_clean_m15(0)
    assert circ.num_qubits == 1
    _assert_mcx_equivalent(circ, 0)

def test_synth_mcx_n_clean_m15_one_s0_16():
    circ = synth_mcx_n_clean_m15(1)
    assert circ.num_qubits == 2
    _assert_mcx_equivalent(circ, 1)

def test_synth_mcx_n_clean_m15_two_s0_17():
    circ = synth_mcx_n_clean_m15(2)
    assert circ.num_qubits == 3
    _assert_mcx_equivalent(circ, 2)

def test_synth_mcx_n_clean_m15_three_s0_18():
    circ = synth_mcx_n_clean_m15(3)
    assert circ.num_qubits == 2 * 3 - 1
    _assert_mcx_equivalent(circ, 3)

def test_synth_mcx_n_clean_m15_five_s0_19():
    circ = synth_mcx_n_clean_m15(5)
    assert circ.num_qubits == 2 * 5 - 1
    _assert_mcx_equivalent(circ, 5)

def test_synth_mcx_1_clean_b95_negative_raises_s0_20():
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_b95(-1)

def test_synth_mcx_1_clean_b95_zero_s0_21():
    circ = synth_mcx_1_clean_b95(0)
    assert circ.num_qubits == 1
    _assert_mcx_equivalent(circ, 0)

def test_synth_mcx_1_clean_b95_one_s0_22():
    circ = synth_mcx_1_clean_b95(1)
    assert circ.num_qubits == 2
    _assert_mcx_equivalent(circ, 1)

def test_synth_mcx_1_clean_b95_two_s0_23():
    circ = synth_mcx_1_clean_b95(2)
    assert circ.num_qubits == 3
    _assert_mcx_equivalent(circ, 2)

def test_synth_mcx_1_clean_b95_three_s0_24():
    circ = synth_mcx_1_clean_b95(3)
    assert circ.num_qubits == 4
    _assert_mcx_equivalent(circ, 3)

def test_synth_mcx_1_clean_b95_four_s0_25():
    circ = synth_mcx_1_clean_b95(4)
    assert circ.num_qubits == 5
    _assert_mcx_equivalent(circ, 4)

def test_synth_mcx_1_clean_b95_five_s0_26():
    circ = synth_mcx_1_clean_b95(5)
    assert circ.num_qubits == 5 + 2
    _assert_mcx_equivalent(circ, 5)

def test_synth_mcx_1_clean_b95_six_s0_27():
    circ = synth_mcx_1_clean_b95(6)
    assert circ.num_qubits == 6 + 2
    _assert_mcx_equivalent(circ, 6)

def test_synth_mcx_gray_code_negative_raises_s0_28():
    with pytest.raises(QiskitError):
        synth_mcx_gray_code(-1)

def test_synth_mcx_gray_code_zero_s0_29():
    circ = synth_mcx_gray_code(0)
    assert circ.num_qubits == 1
    _assert_mcx_equivalent(circ, 0)

def test_synth_mcx_gray_code_one_s0_30():
    circ = synth_mcx_gray_code(1)
    assert circ.num_qubits == 2
    _assert_mcx_equivalent(circ, 1)

def test_synth_mcx_gray_code_two_s0_31():
    circ = synth_mcx_gray_code(2)
    assert circ.num_qubits == 3
    _assert_mcx_equivalent(circ, 2)

def test_synth_mcx_gray_code_three_s0_32():
    circ = synth_mcx_gray_code(3)
    assert circ.num_qubits == 4
    _assert_mcx_equivalent(circ, 3)

def test_synth_mcx_gray_code_four_s0_33():
    circ = synth_mcx_gray_code(4)
    assert circ.num_qubits == 5
    _assert_mcx_equivalent(circ, 4)

def test_synth_mcx_gray_code_five_s0_34():
    circ = synth_mcx_gray_code(5)
    assert circ.num_qubits == 6
    _assert_mcx_equivalent(circ, 5)

def test_synth_mcx_noaux_v24_negative_raises_s0_35():
    with pytest.raises(QiskitError):
        synth_mcx_noaux_v24(-1)

def test_synth_mcx_noaux_v24_zero_s0_36():
    circ = synth_mcx_noaux_v24(0)
    assert circ.num_qubits == 1
    _assert_mcx_equivalent(circ, 0)

def test_synth_mcx_noaux_v24_one_s0_37():
    circ = synth_mcx_noaux_v24(1)
    assert circ.num_qubits == 2
    _assert_mcx_equivalent(circ, 1)

def test_synth_mcx_noaux_v24_two_s0_38():
    circ = synth_mcx_noaux_v24(2)
    assert circ.num_qubits == 3
    _assert_mcx_equivalent(circ, 2)

def test_synth_mcx_noaux_v24_three_s0_39():
    circ = synth_mcx_noaux_v24(3)
    assert circ.num_qubits == 4
    _assert_mcx_equivalent(circ, 3)

def test_synth_mcx_noaux_v24_four_s0_40():
    circ = synth_mcx_noaux_v24(4)
    assert circ.num_qubits == 5
    _assert_mcx_equivalent(circ, 4)

def test_synth_mcx_noaux_v24_five_s0_41():
    circ = synth_mcx_noaux_v24(5)
    assert circ.num_qubits == 6
    _assert_mcx_equivalent(circ, 5)

def test_synth_mcx_noaux_hp24_negative_raises_s0_42():
    with pytest.raises(QiskitError):
        synth_mcx_noaux_hp24(-1)

def test_synth_mcx_noaux_hp24_zero_s0_43():
    circ = synth_mcx_noaux_hp24(0)
    assert circ.num_qubits == 1
    _assert_mcx_equivalent(circ, 0)

def test_synth_mcx_noaux_hp24_one_s0_44():
    circ = synth_mcx_noaux_hp24(1)
    assert circ.num_qubits == 2
    _assert_mcx_equivalent(circ, 1)

def test_synth_mcx_noaux_hp24_two_s0_45():
    circ = synth_mcx_noaux_hp24(2)
    assert circ.num_qubits == 3
    _assert_mcx_equivalent(circ, 2)

def test_synth_mcx_noaux_hp24_three_s0_46():
    circ = synth_mcx_noaux_hp24(3)
    assert circ.num_qubits == 4
    _assert_mcx_equivalent(circ, 3)

def test_synth_mcx_noaux_hp24_four_s0_47():
    circ = synth_mcx_noaux_hp24(4)
    assert circ.num_qubits == 5
    _assert_mcx_equivalent(circ, 4)

def test_synth_mcx_noaux_hp24_five_s0_48():
    circ = synth_mcx_noaux_hp24(5)
    assert circ.num_qubits == 6
    _assert_mcx_equivalent(circ, 5)

def test_n_parallel_ccx_x_one_apply_x_s0_49():
    circ = _n_parallel_ccx_x(1, apply_x=True)
    assert circ.num_qubits == 3
    ref = QuantumCircuit(3)
    ref.x(2)
    ref.ccx(0, 1, 2)
    assert Operator(circ).equiv(Operator(ref))

def test_n_parallel_ccx_x_one_no_apply_x_s0_50():
    circ = _n_parallel_ccx_x(1, apply_x=False)
    assert circ.num_qubits == 3
    ref = QuantumCircuit(3)
    ref.ccx(0, 1, 2)
    assert Operator(circ).equiv(Operator(ref))

def test_n_parallel_ccx_x_two_apply_x_s0_51():
    circ = _n_parallel_ccx_x(2, apply_x=True)
    assert circ.num_qubits == 6
    ref = QuantumCircuit(6)
    ref.x([4, 5])
    ref.ccx(0, 2, 4)
    ref.ccx(1, 3, 5)
    assert Operator(circ).equiv(Operator(ref))

def test_n_parallel_ccx_x_three_no_apply_x_s0_52():
    circ = _n_parallel_ccx_x(3, apply_x=False)
    assert circ.num_qubits == 9
    ref = QuantumCircuit(9)
    ref.ccx(0, 3, 6)
    ref.ccx(1, 4, 7)
    ref.ccx(2, 5, 8)
    assert Operator(circ).equiv(Operator(ref))

def test_linear_depth_ladder_ops_too_few_raises_s0_53():
    with pytest.raises(QiskitError):
        _linear_depth_ladder_ops(2)
    with pytest.raises(QiskitError):
        _linear_depth_ladder_ops(1)
    with pytest.raises(QiskitError):
        _linear_depth_ladder_ops(0)

def test_linear_depth_ladder_ops_three_s0_54():
    circ, final_ctrl = _linear_depth_ladder_ops(3)
    assert circ.num_qubits == 4
    assert isinstance(final_ctrl, int)

def test_linear_depth_ladder_ops_four_s0_55():
    circ, final_ctrl = _linear_depth_ladder_ops(4)
    assert circ.num_qubits == 5
    assert isinstance(final_ctrl, int)

def test_linear_depth_ladder_ops_five_s0_56():
    circ, final_ctrl = _linear_depth_ladder_ops(5)
    assert circ.num_qubits == 6
    assert isinstance(final_ctrl, int)

def test_linear_depth_ladder_ops_six_s0_57():
    circ, final_ctrl = _linear_depth_ladder_ops(6)
    assert circ.num_qubits == 7
    assert isinstance(final_ctrl, int)

def test_synth_mcx_1_kg24_negative_raises_s0_58():
    with pytest.raises(QiskitError):
        synth_mcx_1_kg24(-1)

def test_synth_mcx_1_kg24_zero_s0_59():
    circ = synth_mcx_1_kg24(0)
    assert circ.num_qubits == 1
    _assert_mcx_equivalent(circ, 0)

def test_synth_mcx_1_kg24_one_s0_60():
    circ = synth_mcx_1_kg24(1)
    assert circ.num_qubits == 2
    _assert_mcx_equivalent(circ, 1)

def test_synth_mcx_1_kg24_two_s0_61():
    circ = synth_mcx_1_kg24(2)
    assert circ.num_qubits == 3
    _assert_mcx_equivalent(circ, 2)

def test_synth_mcx_1_kg24_three_clean_s0_62():
    circ = synth_mcx_1_kg24(3, clean=True)
    assert circ.num_qubits == 5
    _assert_mcx_equivalent(circ, 3)

def test_synth_mcx_1_kg24_three_dirty_s0_63():
    circ = synth_mcx_1_kg24(3, clean=False)
    assert circ.num_qubits == 5
    _assert_mcx_equivalent(circ, 3)

def test_synth_mcx_1_kg24_four_clean_s0_64():
    circ = synth_mcx_1_kg24(4, clean=True)
    assert circ.num_qubits == 6
    _assert_mcx_equivalent(circ, 4)

def test_synth_mcx_1_kg24_five_dirty_s0_65():
    circ = synth_mcx_1_kg24(5, clean=False)
    assert circ.num_qubits == 7
    _assert_mcx_equivalent(circ, 5)

def test_synth_mcx_1_clean_kg24_negative_raises_s0_66():
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_kg24(-1)

def test_synth_mcx_1_clean_kg24_zero_s0_67():
    circ = synth_mcx_1_clean_kg24(0)
    assert circ.num_qubits == 1
    _assert_mcx_equivalent(circ, 0)

def test_synth_mcx_1_clean_kg24_one_s0_68():
    circ = synth_mcx_1_clean_kg24(1)
    assert circ.num_qubits == 2
    _assert_mcx_equivalent(circ, 1)

def test_synth_mcx_1_clean_kg24_two_s0_69():
    circ = synth_mcx_1_clean_kg24(2)
    assert circ.num_qubits == 3
    _assert_mcx_equivalent(circ, 2)

def test_synth_mcx_1_clean_kg24_three_s0_70():
    circ = synth_mcx_1_clean_kg24(3)
    assert circ.num_qubits == 5
    _assert_mcx_equivalent(circ, 3)

def test_synth_mcx_1_clean_kg24_four_s0_71():
    circ = synth_mcx_1_clean_kg24(4)
    assert circ.num_qubits == 6
    _assert_mcx_equivalent(circ, 4)

def test_synth_mcx_1_dirty_kg24_negative_raises_s0_72():
    with pytest.raises(QiskitError):
        synth_mcx_1_dirty_kg24(-1)

def test_synth_mcx_1_dirty_kg24_zero_s0_73():
    circ = synth_mcx_1_dirty_kg24(0)
    assert circ.num_qubits == 1
    _assert_mcx_equivalent(circ, 0)

def test_synth_mcx_1_dirty_kg24_one_s0_74():
    circ = synth_mcx_1_dirty_kg24(1)
    assert circ.num_qubits == 2
    _assert_mcx_equivalent(circ, 1)

def test_synth_mcx_1_dirty_kg24_two_s0_75():
    circ = synth_mcx_1_dirty_kg24(2)
    assert circ.num_qubits == 3
    _assert_mcx_equivalent(circ, 2)

def test_synth_mcx_1_dirty_kg24_three_s0_76():
    circ = synth_mcx_1_dirty_kg24(3)
    assert circ.num_qubits == 5
    _assert_mcx_equivalent(circ, 3)

def test_synth_mcx_1_dirty_kg24_four_s0_77():
    circ = synth_mcx_1_dirty_kg24(4)
    assert circ.num_qubits == 6
    _assert_mcx_equivalent(circ, 4)

def test_build_logn_depth_ccx_ladder_three_s0_78():
    circ, final_ctrls = _build_logn_depth_ccx_ladder(3, [0, 1, 2])
    assert circ.num_qubits == 4
    assert isinstance(final_ctrls, list)

def test_build_logn_depth_ccx_ladder_four_s0_79():
    circ, final_ctrls = _build_logn_depth_ccx_ladder(4, [0, 1, 2, 3])
    assert circ.num_qubits == 5
    assert isinstance(final_ctrls, list)

def test_build_logn_depth_ccx_ladder_five_s0_80():
    circ, final_ctrls = _build_logn_depth_ccx_ladder(5, [0, 1, 2, 3, 4])
    assert circ.num_qubits == 6
    assert isinstance(final_ctrls, list)

def test_build_logn_depth_ccx_ladder_skip_cond_clean_s0_81():
    circ, final_ctrls = _build_logn_depth_ccx_ladder(4, [0, 1, 2, 3], skip_cond_clean=True)
    assert circ.num_qubits == 5
    assert isinstance(final_ctrls, list)

def test_synth_mcx_2_kg24_negative_raises_s0_82():
    with pytest.raises(QiskitError):
        synth_mcx_2_kg24(-1)

def test_synth_mcx_2_kg24_zero_s0_83():
    circ = synth_mcx_2_kg24(0)
    assert circ.num_qubits == 1
    _assert_mcx_equivalent(circ, 0)

def test_synth_mcx_2_kg24_one_s0_84():
    circ = synth_mcx_2_kg24(1)
    assert circ.num_qubits == 2
    _assert_mcx_equivalent(circ, 1)

def test_synth_mcx_2_kg24_two_s0_85():
    circ = synth_mcx_2_kg24(2)
    assert circ.num_qubits == 3
    _assert_mcx_equivalent(circ, 2)

def test_synth_mcx_2_kg24_three_clean_s0_86():
    circ = synth_mcx_2_kg24(3, clean=True)
    assert circ.num_qubits == 6
    _assert_mcx_equivalent(circ, 3)

def test_synth_mcx_2_kg24_three_dirty_s0_87():
    circ = synth_mcx_2_kg24(3, clean=False)
    assert circ.num_qubits == 6
    _assert_mcx_equivalent(circ, 3)

def test_synth_mcx_2_kg24_four_clean_s0_88():
    circ = synth_mcx_2_kg24(4, clean=True)
    assert circ.num_qubits == 7
    _assert_mcx_equivalent(circ, 4)

def test_synth_mcx_2_kg24_five_dirty_s0_89():
    circ = synth_mcx_2_kg24(5, clean=False)
    assert circ.num_qubits == 8
    _assert_mcx_equivalent(circ, 5)

def test_synth_mcx_2_clean_kg24_negative_raises_s0_90():
    with pytest.raises(QiskitError):
        synth_mcx_2_clean_kg24(-1)

def test_synth_mcx_2_clean_kg24_zero_s0_91():
    circ = synth_mcx_2_clean_kg24(0)
    assert circ.num_qubits == 1
    _assert_mcx_equivalent(circ, 0)

def test_synth_mcx_2_clean_kg24_one_s0_92():
    circ = synth_mcx_2_clean_kg24(1)
    assert circ.num_qubits == 2
    _assert_mcx_equivalent(circ, 1)

def test_synth_mcx_2_clean_kg24_two_s0_93():
    circ = synth_mcx_2_clean_kg24(2)
    assert circ.num_qubits == 3
    _assert_mcx_equivalent(circ, 2)

def test_synth_mcx_2_clean_kg24_three_s0_94():
    circ = synth_mcx_2_clean_kg24(3)
    assert circ.num_qubits == 6
    _assert_mcx_equivalent(circ, 3)

def test_synth_mcx_2_clean_kg24_four_s0_95():
    circ = synth_mcx_2_clean_kg24(4)
    assert circ.num_qubits == 7
    _assert_mcx_equivalent(circ, 4)

def test_synth_mcx_2_dirty_kg24_negative_raises_s0_96():
    with pytest.raises(QiskitError):
        synth_mcx_2_dirty_kg24(-1)

def test_synth_mcx_2_dirty_kg24_zero_s0_97():
    circ = synth_mcx_2_dirty_kg24(0)
    assert circ.num_qubits == 1
    _assert_mcx_equivalent(circ, 0)

def test_synth_mcx_2_dirty_kg24_one_s0_98():
    circ = synth_mcx_2_dirty_kg24(1)
    assert circ.num_qubits == 2
    _assert_mcx_equivalent(circ, 1)

def test_synth_mcx_2_dirty_kg24_two_s0_99():
    circ = synth_mcx_2_dirty_kg24(2)
    assert circ.num_qubits == 3
    _assert_mcx_equivalent(circ, 2)

def test_synth_mcx_2_dirty_kg24_three_s0_100():
    circ = synth_mcx_2_dirty_kg24(3)
    assert circ.num_qubits == 6
    _assert_mcx_equivalent(circ, 3)

def test_synth_mcx_2_dirty_kg24_four_s0_101():
    circ = synth_mcx_2_dirty_kg24(4)
    assert circ.num_qubits == 7
    _assert_mcx_equivalent(circ, 4)

def test_synth_c3x_num_qubits_s0_102():
    circ = synth_c3x()
    assert circ.num_qubits == 4

def test_synth_c3x_equivalent_s0_103():
    circ = synth_c3x()
    _assert_mcx_equivalent(circ, 3)

def test_synth_c4x_num_qubits_s0_104():
    circ = synth_c4x()
    assert circ.num_qubits == 5

def test_synth_c4x_equivalent_s0_105():
    circ = synth_c4x()
    _assert_mcx_equivalent(circ, 4)

# === Segment 1 ===
def test_synth_mcx_n_clean_m15_num_qubits_s1_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_clean_m15
    for k in (3, 4, 5):
        circ = synth_mcx_n_clean_m15(k)
        assert circ.num_qubits == 2 * k - 1

# === Segment 2 ===
def test_synth_mcx_n_clean_m15_loop_bound_s2_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_clean_m15
    from qiskit.quantum_info import Statevector
    import numpy as np
    for k in (4, 5):
        circ = synth_mcx_n_clean_m15(k)
        n = circ.num_qubits
        init = ['0'] * n
        for c in range(k):
            init[c] = '1'
        init_str = ''.join(reversed(init))
        sv = Statevector.from_label(init_str).evolve(circ)
        expected = list(init)
        expected[k] = '1'
        expected_str = ''.join(reversed(expected))
        assert sv.equiv(Statevector.from_label(expected_str)), f'MCX mismatch for k={k}'

# === Segment 3 ===
def test_synth_mcx_n_clean_m15_loop_bound_reversed_s3_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_clean_m15
    from qiskit.quantum_info import Statevector
    for k in (4, 5):
        circ = synth_mcx_n_clean_m15(k)
        n = circ.num_qubits
        init = ['0'] * n
        for c in range(k):
            init[c] = '1'
        init_str = ''.join(reversed(init))
        sv = Statevector.from_label(init_str).evolve(circ)
        expected = list(init)
        expected[k] = '1'
        expected_str = ''.join(reversed(expected))
        assert sv.equiv(Statevector.from_label(expected_str)), f'MCX mismatch for k={k}'

# === Segment 4 ===
def test_synth_mcx_1_clean_b95_negative_control_raises_s4_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_clean_b95
    from qiskit.exceptions import QiskitError
    import pytest
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_b95(-1)

# === Segment 5 ===
def test_synth_mcx_1_clean_b95_middle_split_s5_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_clean_b95
    from qiskit.quantum_info import Statevector
    for k in (5, 6, 7):
        circ = synth_mcx_1_clean_b95(k)
        n = circ.num_qubits
        init = ['0'] * n
        for c in range(k):
            init[c] = '1'
        init_str = ''.join(reversed(init))
        sv = Statevector.from_label(init_str).evolve(circ)
        expected = list(init)
        expected[k] = '1'
        expected_str = ''.join(reversed(expected))
        assert sv.equiv(Statevector.from_label(expected_str)), f'MCX mismatch for k={k}'

# === Segment 6 ===
def test_synth_mcx_noaux_hp24_odd_even_parity_s6_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.quantum_info import Statevector
    for k in (3, 4, 5, 6):
        circ = synth_mcx_noaux_hp24(k)
        n = circ.num_qubits
        init = ['0'] * n
        for c in range(k):
            init[c] = '1'
        init_str = ''.join(reversed(init))
        sv = Statevector.from_label(init_str).evolve(circ)
        expected = list(init)
        expected[k] = '1'
        expected_str = ''.join(reversed(expected))
        assert sv.equiv(Statevector.from_label(expected_str)), f'MCX mismatch for k={k}'

# === Segment 7 ===
def test_synth_mcx_noaux_v24_odd_control_count_s7_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_v24
    from qiskit.quantum_info import Statevector
    for k in (3, 5, 7):
        circ = synth_mcx_noaux_v24(k)
        n = circ.num_qubits
        init = ['0'] * n
        for c in range(k):
            init[c] = '1'
        init_str = ''.join(reversed(init))
        sv = Statevector.from_label(init_str).evolve(circ)
        expected = list(init)
        expected[k] = '1'
        expected_str = ''.join(reversed(expected))
        assert sv.equiv(Statevector.from_label(expected_str)), f'MCX mismatch for k={k}'

# === Segment 8 ===
def test_synth_mcx_1_clean_b95_k5_action_s8_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_clean_b95
    from qiskit.quantum_info import Statevector
    k = 5
    circ = synth_mcx_1_clean_b95(k)
    n = circ.num_qubits
    init = ['0'] * n
    for c in range(k):
        init[c] = '1'
    init_str = ''.join(reversed(init))
    sv = Statevector.from_label(init_str).evolve(circ)
    expected = list(init)
    expected[k] = '1'
    expected_str = ''.join(reversed(expected))
    assert sv.equiv(Statevector.from_label(expected_str)), f'MCX mismatch for k={k}'

# === Segment 9 ===
def test_synth_mcx_1_kg24_clean_flag_s9_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_kg24
    from qiskit.quantum_info import Statevector
    k = 5
    circ = synth_mcx_1_kg24(k)
    n = circ.num_qubits
    init = ['0'] * n
    for c in range(k):
        init[c] = '1'
    init_str = ''.join(reversed(init))
    sv = Statevector.from_label(init_str).evolve(circ)
    expected = list(init)
    expected[k] = '1'
    expected_str = ''.join(reversed(expected))
    assert sv.equiv(Statevector.from_label(expected_str)), f'MCX mismatch for k={k}'

# === Segment 10 ===
def test_synth_mcx_noaux_hp24_odd_control_count_s10_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.quantum_info import Statevector
    for k in (3, 5, 7):
        circ = synth_mcx_noaux_hp24(k)
        n = circ.num_qubits
        init = ['0'] * n
        for c in range(k):
            init[c] = '1'
        init_str = ''.join(reversed(init))
        sv = Statevector.from_label(init_str).evolve(circ)
        expected = list(init)
        expected[k] = '1'
        expected_str = ''.join(reversed(expected))
        assert sv.equiv(Statevector.from_label(expected_str)), f'MCX mismatch for k={k}'

# === Segment 11 ===
def test_synth_mcx_noaux_hp24_batch_length_s11_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.quantum_info import Statevector
    for k in (3, 4, 5, 6, 7, 8, 9):
        circ = synth_mcx_noaux_hp24(k)
        n = circ.num_qubits
        init = ['0'] * n
        for c in range(k):
            init[c] = '1'
        init_str = ''.join(reversed(init))
        sv = Statevector.from_label(init_str).evolve(circ)
        expected = list(init)
        expected[k] = '1'
        expected_str = ''.join(reversed(expected))
        assert sv.equiv(Statevector.from_label(expected_str)), f'MCX mismatch for k={k}'

# === Segment 12 ===
def test_synth_mcx_1_kg24_zero_controls_s12_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_kg24
    from qiskit.quantum_info import Statevector
    k = 5
    circ = synth_mcx_1_kg24(k)
    n = circ.num_qubits
    init = ['0'] * n
    for c in range(k):
        init[c] = '1'
    init_str = ''.join(reversed(init))
    sv = Statevector.from_label(init_str).evolve(circ)
    expected = list(init)
    expected[k] = '1'
    expected_str = ''.join(reversed(expected))
    assert sv.equiv(Statevector.from_label(expected_str)), f'MCX mismatch for k={k}'

# === Segment 13 ===
def test_synth_mcx_2_kg24_clean_flag_s13_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_2_kg24
    from qiskit.quantum_info import Statevector
    for k in (3, 4, 5, 6, 7, 8):
        circ = synth_mcx_2_kg24(k)
        n = circ.num_qubits
        init = ['0'] * n
        for c in range(k):
            init[c] = '1'
        init_str = ''.join(reversed(init))
        sv = Statevector.from_label(init_str).evolve(circ)
        expected = list(init)
        expected[k] = '1'
        expected_str = ''.join(reversed(expected))
        assert sv.equiv(Statevector.from_label(expected_str)), f'MCX mismatch for k={k}'

# === Segment 14 ===
def test_synth_mcx_1_clean_b95_negative_controls_raises_s14_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_clean_b95
    from qiskit.exceptions import QiskitError
    import pytest
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_b95(-1)

# === Segment 15 ===
def test_synth_mcx_1_clean_b95_middle_split_s15_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_clean_b95
    from qiskit.quantum_info import Statevector
    k = 5
    circ = synth_mcx_1_clean_b95(k)
    n = circ.num_qubits
    init = ['0'] * n
    for c in range(k):
        init[c] = '1'
    init_str = ''.join(reversed(init))
    sv = Statevector.from_label(init_str).evolve(circ)
    expected = list(init)
    expected[k] = '1'
    expected_str = ''.join(reversed(expected))
    assert sv.equiv(Statevector.from_label(expected_str)), f'MCX mismatch for k={k}'

# === Segment 16 ===
def test_synth_mcx_noaux_hp24_odd_even_parity_s16_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.quantum_info import Statevector
    for k in (3, 4, 5, 6, 7, 8):
        circ = synth_mcx_noaux_hp24(k)
        n = circ.num_qubits
        init = ['0'] * n
        for c in range(k):
            init[c] = '1'
        init_str = ''.join(reversed(init))
        sv = Statevector.from_label(init_str).evolve(circ)
        expected = list(init)
        expected[k] = '1'
        expected_str = ''.join(reversed(expected))
        assert sv.equiv(Statevector.from_label(expected_str)), f'MCX mismatch for k={k}'

# === Segment 17 ===
def test_synth_mcx_noaux_hp24_odd_parity_kills_mutant_s17_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.quantum_info import Statevector
    k = 5
    circ = synth_mcx_noaux_hp24(k)
    n = circ.num_qubits
    init = ['0'] * n
    for c in range(k):
        init[c] = '1'
    init_str = ''.join(reversed(init))
    sv = Statevector.from_label(init_str).evolve(circ)
    expected = list(init)
    expected[k] = '1'
    expected_str = ''.join(reversed(expected))
    assert sv.equiv(Statevector.from_label(expected_str)), f'MCX mismatch for k={k}'
    k_even = 6
    circ_even = synth_mcx_noaux_hp24(k_even)
    n_even = circ_even.num_qubits
    init_even = ['0'] * n_even
    for c in range(k_even):
        init_even[c] = '1'
    init_str_even = ''.join(reversed(init_even))
    sv_even = Statevector.from_label(init_str_even).evolve(circ_even)
    expected_even = list(init_even)
    expected_even[k_even] = '1'
    expected_str_even = ''.join(reversed(expected_even))
    assert sv_even.equiv(Statevector.from_label(expected_str_even)), f'MCX mismatch for k={k_even}'

# === Segment 18 ===
def test_synth_mcx_noaux_hp24_loop_bound_mutation_s18_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.quantum_info import Operator
    import numpy as np
    k = 4
    circ = synth_mcx_noaux_hp24(k)
    n = circ.num_qubits
    dim = 2 ** n
    expected = np.eye(dim, dtype=complex)
    for state in range(dim):
        if all((state >> c & 1 for c in range(k))):
            flipped = state ^ 1 << k
            expected[flipped, state] = 1.0
            expected[state, state] = 0.0
    actual = Operator(circ).data
    assert np.allclose(actual, expected), f'MCX unitary mismatch for k={k}'

# === Segment 19 ===
def test_synth_mcx_noaux_hp24_loop_bound_zero_mutation_s19_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.quantum_info import Operator
    import numpy as np
    for k in range(3, 9):
        circ = synth_mcx_noaux_hp24(k)
        n = circ.num_qubits
        dim = 2 ** n
        expected = np.eye(dim, dtype=complex)
        for state in range(dim):
            if all((state >> c & 1 for c in range(k))):
                flipped = state ^ 1 << k
                expected[flipped, state] = 1.0
                expected[state, state] = 0.0
        actual = Operator(circ).data
        assert np.allclose(actual, expected), f'MCX unitary mismatch for k={k}'

# === Segment 20 ===
def test_synth_mcx_noaux_hp24_loop_bound_step_mutation_s20_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.quantum_info import Operator
    import numpy as np
    for k in range(3, 9):
        circ = synth_mcx_noaux_hp24(k)
        n = circ.num_qubits
        dim = 2 ** n
        expected = np.eye(dim, dtype=complex)
        for state in range(dim):
            if all((state >> c & 1 for c in range(k))):
                flipped = state ^ 1 << k
                expected[flipped, state] = 1.0
                expected[state, state] = 0.0
        actual = Operator(circ).data
        assert np.allclose(actual, expected), f'MCX unitary mismatch for k={k}'

# === Segment 21 ===
def test_synth_mcx_noaux_hp24_x_gate_mutation_s21_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.quantum_info import Operator
    import numpy as np
    for k in range(3, 9):
        circ = synth_mcx_noaux_hp24(k)
        n = circ.num_qubits
        dim = 2 ** n
        expected = np.eye(dim, dtype=complex)
        for state in range(dim):
            if all((state >> c & 1 for c in range(k))):
                flipped = state ^ 1 << k
                expected[flipped, state] = 1.0
                expected[state, state] = 0.0
        actual = Operator(circ).data
        assert np.allclose(actual, expected), f'MCX unitary mismatch for k={k}'

# === Segment 22 ===
def test_synth_mcx_noaux_hp24_x_gate_return_none_mutation_s22_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info import Operator
    import numpy as np
    for k in range(3, 9):
        circ = synth_mcx_noaux_hp24(k)
        assert isinstance(circ, QuantumCircuit), f'synth_mcx_noaux_hp24({k}) returned {type(circ)} instead of QuantumCircuit'
        n = circ.num_qubits
        dim = 2 ** n
        expected = np.eye(dim, dtype=complex)
        for state in range(dim):
            if all((state >> c & 1 for c in range(k))):
                flipped = state ^ 1 << k
                expected[flipped, state] = 1.0
                expected[state, state] = 0.0
        actual = Operator(circ).data
        assert np.allclose(actual, expected), f'MCX unitary mismatch for k={k}'

# === Segment 23 ===
def test_synth_mcx_noaux_hp24_mid_second_ctrl_boundary_s23_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.quantum_info import Operator
    import numpy as np
    k = 6
    circ = synth_mcx_noaux_hp24(k)
    n = circ.num_qubits
    dim = 2 ** n
    expected = np.eye(dim, dtype=complex)
    for state in range(dim):
        if all((state >> c & 1 for c in range(k))):
            flipped = state ^ 1 << k
            expected[flipped, state] = 1.0
            expected[state, state] = 0.0
    actual = Operator(circ).data
    assert np.allclose(actual, expected), f'MCX unitary mismatch for k={k}'

# === Segment 24 ===
def test_synth_mcx_noaux_hp24_mid_second_ctrl_boundary_4_s24_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.quantum_info import Operator
    import numpy as np
    for k in (5, 6):
        circ = synth_mcx_noaux_hp24(k)
        n = circ.num_qubits
        dim = 2 ** n
        expected = np.eye(dim, dtype=complex)
        for state in range(dim):
            if all((state >> c & 1 for c in range(k))):
                flipped = state ^ 1 << k
                expected[flipped, state] = 1.0
                expected[state, state] = 0.0
        actual = Operator(circ).data
        assert np.allclose(actual, expected), f'MCX unitary mismatch for k={k}'

# === Segment 25 ===
def test_synth_mcx_noaux_hp24_mid_second_ctrl_boundary_5_s25_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.quantum_info import Operator
    import numpy as np
    for k in (5, 6, 7):
        circ = synth_mcx_noaux_hp24(k)
        n = circ.num_qubits
        dim = 2 ** n
        expected = np.eye(dim, dtype=complex)
        for state in range(dim):
            if all((state >> c & 1 for c in range(k))):
                flipped = state ^ 1 << k
                expected[flipped, state] = 1.0
                expected[state, state] = 0.0
        actual = Operator(circ).data
        assert np.allclose(actual, expected), f'MCX unitary mismatch for k={k}'

# === Segment 26 ===
def test_synth_mcx_1_kg24_clean_flag_s26_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_kg24
    from qiskit.quantum_info import Operator
    import numpy as np
    for k in (3, 4, 5, 6):
        circ = synth_mcx_1_kg24(k)
        n = circ.num_qubits
        dim = 2 ** n
        expected = np.eye(dim, dtype=complex)
        for state in range(dim):
            if all((state >> c & 1 for c in range(k))):
                flipped = state ^ 1 << k
                expected[flipped, state] = 1.0
                expected[state, state] = 0.0
        actual = Operator(circ).data
        assert np.allclose(actual, expected), f'MCX unitary mismatch for k={k}; the `clean` flag was likely mutated.'

# === Segment 27 ===
def test_synth_mcx_noaux_hp24_while_ctrls_boundary_s27_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.quantum_info import Operator
    import numpy as np
    for k in (3, 4, 5, 6, 7):
        circ = synth_mcx_noaux_hp24(k)
        n = circ.num_qubits
        dim = 2 ** n
        expected = np.eye(dim, dtype=complex)
        for state in range(dim):
            if all((state >> c & 1 for c in range(k))):
                flipped = state ^ 1 << k
                expected[flipped, state] = 1.0
                expected[state, state] = 0.0
        actual = Operator(circ).data
        assert np.allclose(actual, expected), f'MCX unitary mismatch for k={k}; the while-loop condition was likely mutated.'

# === Segment 28 ===
def test_synth_mcx_noaux_hp24_while_ctrls_gt_2_s28_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_noaux_hp24
    from qiskit.quantum_info import Operator
    import numpy as np
    for k in (3, 4, 5, 6, 7):
        circ = synth_mcx_noaux_hp24(k)
        n = circ.num_qubits
        dim = 2 ** n
        expected = np.eye(dim, dtype=complex)
        for state in range(dim):
            if all((state >> c & 1 for c in range(k))):
                flipped = state ^ 1 << k
                expected[flipped, state] = 1.0
                expected[state, state] = 0.0
        actual = Operator(circ).data
        assert np.allclose(actual, expected), f'MCX unitary mismatch for k={k}; the while-loop condition was likely mutated.'

# === Segment 29 ===
def test_synth_mcx_1_kg24_clean_flag_s29_1():
    from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_1_kg24, synth_mcx_2_kg24
    from qiskit.quantum_info import Operator
    import numpy as np
    for k in (3, 4, 5, 6):
        circ = synth_mcx_1_kg24(k)
        ref = synth_mcx_2_kg24(k, clean=True)
        assert circ.num_qubits == ref.num_qubits, f'num_qubits mismatch for k={k}; the `clean` flag was likely mutated.'
        assert np.allclose(Operator(circ).data, Operator(ref).data), f'MCX unitary mismatch for k={k}; the `clean` flag was likely mutated.'
