# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import QuantumRegister, AncillaRegister
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Statevector
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_dirty_i15, synth_mcx_n_clean_m15, synth_mcx_1_clean_b95, synth_mcx_gray_code, synth_mcx_noaux_v24, synth_mcx_noaux_hp24, synth_mcx_1_kg24, synth_mcx_1_clean_kg24, synth_mcx_1_dirty_kg24, synth_mcx_2_kg24, synth_mcx_2_clean_kg24, synth_mcx_2_dirty_kg24, synth_c3x, synth_c4x

def _mcx_reference(num_ctrl_qubits: int) -> QuantumCircuit:
    """Reference MCX circuit built from a plain multi-controlled X."""
    qc = QuantumCircuit(num_ctrl_qubits + 1)
    qc.mcx(list(range(num_ctrl_qubits)), num_ctrl_qubits)
    return qc

def _assert_mcx_equivalent(circuit: QuantumCircuit, num_ctrl_qubits: int):
    """Check that ``circuit`` implements an MCX on its first ``num_ctrl_qubits`` qubits.

    Uses a statevector check on the all-ones control basis state, which is
    cheap even for larger circuits (avoids building dense unitaries).
    """
    assert circuit.num_qubits >= num_ctrl_qubits + 1
    n = circuit.num_qubits
    prep = QuantumCircuit(n)
    for i in range(num_ctrl_qubits):
        prep.x(i)
    prep.compose(circuit, inplace=True)
    sv = Statevector(prep)
    expected = QuantumCircuit(n)
    for i in range(num_ctrl_qubits + 1):
        expected.x(i)
    assert sv == Statevector(expected)

def _assert_mcx_equivalent_dense(circuit: QuantumCircuit, num_ctrl_qubits: int):
    """Dense-unitary equivalence check (only for small circuits)."""
    assert circuit.num_qubits >= num_ctrl_qubits + 1
    ref = _mcx_reference(num_ctrl_qubits)
    if circuit.num_qubits > ref.num_qubits:
        padded = QuantumCircuit(circuit.num_qubits)
        padded.compose(ref, qubits=list(range(ref.num_qubits)), inplace=True)
        ref = padded
    assert Operator(circuit) == Operator(ref)

@pytest.mark.parametrize('num_ctrl_qubits', [0, 1, 2, 3, 4])
def test_synth_mcx_n_dirty_i15_basic_s0_1(num_ctrl_qubits):
    circuit = synth_mcx_n_dirty_i15(num_ctrl_qubits)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1
    _assert_mcx_equivalent(circuit, num_ctrl_qubits)

@pytest.mark.parametrize('num_ctrl_qubits', [3, 4])
def test_synth_mcx_n_dirty_i15_relative_phase_s0_2(num_ctrl_qubits):
    circuit = synth_mcx_n_dirty_i15(num_ctrl_qubits, relative_phase=True)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1

@pytest.mark.parametrize('num_ctrl_qubits', [3, 4])
def test_synth_mcx_n_dirty_i15_action_only_s0_3(num_ctrl_qubits):
    circuit = synth_mcx_n_dirty_i15(num_ctrl_qubits, action_only=True)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1

def test_synth_mcx_n_dirty_i15_negative_raises_s0_4():
    with pytest.raises(QiskitError):
        synth_mcx_n_dirty_i15(-1)

@pytest.mark.parametrize('num_ctrl_qubits', [0, 1, 2, 3, 4])
def test_synth_mcx_n_clean_m15_basic_s0_5(num_ctrl_qubits):
    circuit = synth_mcx_n_clean_m15(num_ctrl_qubits)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1
    _assert_mcx_equivalent(circuit, num_ctrl_qubits)

def test_synth_mcx_n_clean_m15_negative_raises_s0_6():
    with pytest.raises(QiskitError):
        synth_mcx_n_clean_m15(-1)

@pytest.mark.parametrize('num_ctrl_qubits', [0, 1, 2, 3, 4])
def test_synth_mcx_1_clean_b95_basic_s0_7(num_ctrl_qubits):
    circuit = synth_mcx_1_clean_b95(num_ctrl_qubits)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1
    _assert_mcx_equivalent(circuit, num_ctrl_qubits)

def test_synth_mcx_1_clean_b95_negative_raises_s0_8():
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_b95(-1)

@pytest.mark.parametrize('num_ctrl_qubits', [0, 1, 2, 3, 4])
def test_synth_mcx_gray_code_basic_s0_9(num_ctrl_qubits):
    circuit = synth_mcx_gray_code(num_ctrl_qubits)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1
    _assert_mcx_equivalent(circuit, num_ctrl_qubits)

def test_synth_mcx_gray_code_negative_raises_s0_10():
    with pytest.raises(QiskitError):
        synth_mcx_gray_code(-1)

@pytest.mark.parametrize('num_ctrl_qubits', [0, 1, 2, 3, 4])
def test_synth_mcx_noaux_v24_basic_s0_11(num_ctrl_qubits):
    circuit = synth_mcx_noaux_v24(num_ctrl_qubits)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1
    _assert_mcx_equivalent(circuit, num_ctrl_qubits)

def test_synth_mcx_noaux_v24_negative_raises_s0_12():
    with pytest.raises(QiskitError):
        synth_mcx_noaux_v24(-1)

@pytest.mark.parametrize('num_ctrl_qubits', [0, 1, 2, 3, 4])
def test_synth_mcx_noaux_hp24_basic_s0_13(num_ctrl_qubits):
    circuit = synth_mcx_noaux_hp24(num_ctrl_qubits)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1
    _assert_mcx_equivalent(circuit, num_ctrl_qubits)

def test_synth_mcx_noaux_hp24_negative_raises_s0_14():
    with pytest.raises(QiskitError):
        synth_mcx_noaux_hp24(-1)

@pytest.mark.parametrize('num_ctrl_qubits', [0, 1, 2, 3, 4])
def test_synth_mcx_1_kg24_clean_s0_15(num_ctrl_qubits):
    circuit = synth_mcx_1_kg24(num_ctrl_qubits, clean=True)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1
    _assert_mcx_equivalent(circuit, num_ctrl_qubits)

@pytest.mark.parametrize('num_ctrl_qubits', [3, 4])
def test_synth_mcx_1_kg24_dirty_s0_16(num_ctrl_qubits):
    circuit = synth_mcx_1_kg24(num_ctrl_qubits, clean=False)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1

def test_synth_mcx_1_kg24_negative_raises_s0_17():
    with pytest.raises(QiskitError):
        synth_mcx_1_kg24(-1)

@pytest.mark.parametrize('num_ctrl_qubits', [0, 1, 2, 3, 4])
def test_synth_mcx_1_clean_kg24_basic_s0_18(num_ctrl_qubits):
    circuit = synth_mcx_1_clean_kg24(num_ctrl_qubits)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1
    _assert_mcx_equivalent(circuit, num_ctrl_qubits)

def test_synth_mcx_1_clean_kg24_negative_raises_s0_19():
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_kg24(-1)

@pytest.mark.parametrize('num_ctrl_qubits', [0, 1, 2, 3, 4])
def test_synth_mcx_1_dirty_kg24_basic_s0_20(num_ctrl_qubits):
    circuit = synth_mcx_1_dirty_kg24(num_ctrl_qubits)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1

def test_synth_mcx_1_dirty_kg24_negative_raises_s0_21():
    with pytest.raises(QiskitError):
        synth_mcx_1_dirty_kg24(-1)

@pytest.mark.parametrize('num_ctrl_qubits', [0, 1, 2, 3, 4])
def test_synth_mcx_2_kg24_clean_s0_22(num_ctrl_qubits):
    circuit = synth_mcx_2_kg24(num_ctrl_qubits, clean=True)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1
    _assert_mcx_equivalent(circuit, num_ctrl_qubits)

@pytest.mark.parametrize('num_ctrl_qubits', [3, 4])
def test_synth_mcx_2_kg24_dirty_s0_23(num_ctrl_qubits):
    circuit = synth_mcx_2_kg24(num_ctrl_qubits, clean=False)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1

def test_synth_mcx_2_kg24_negative_raises_s0_24():
    with pytest.raises(QiskitError):
        synth_mcx_2_kg24(-1)

@pytest.mark.parametrize('num_ctrl_qubits', [0, 1, 2, 3, 4])
def test_synth_mcx_2_clean_kg24_basic_s0_25(num_ctrl_qubits):
    circuit = synth_mcx_2_clean_kg24(num_ctrl_qubits)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1
    _assert_mcx_equivalent(circuit, num_ctrl_qubits)

def test_synth_mcx_2_clean_kg24_negative_raises_s0_26():
    with pytest.raises(QiskitError):
        synth_mcx_2_clean_kg24(-1)

@pytest.mark.parametrize('num_ctrl_qubits', [0, 1, 2, 3, 4])
def test_synth_mcx_2_dirty_kg24_basic_s0_27(num_ctrl_qubits):
    circuit = synth_mcx_2_dirty_kg24(num_ctrl_qubits)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits >= num_ctrl_qubits + 1

def test_synth_mcx_2_dirty_kg24_negative_raises_s0_28():
    with pytest.raises(QiskitError):
        synth_mcx_2_dirty_kg24(-1)

def test_synth_c3x_basic_s0_29():
    circuit = synth_c3x()
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits == 4
    _assert_mcx_equivalent_dense(circuit, 3)

def test_synth_c4x_basic_s0_30():
    circuit = synth_c4x()
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits == 5
    _assert_mcx_equivalent_dense(circuit, 4)

@pytest.mark.parametrize('num_ctrl_qubits', [3, 4])
def test_noaux_synthesizers_agree_s0_31(num_ctrl_qubits):
    ref = _mcx_reference(num_ctrl_qubits)
    for synth in (synth_mcx_noaux_v24, synth_mcx_noaux_hp24, synth_mcx_gray_code):
        circuit = synth(num_ctrl_qubits)
        padded = QuantumCircuit(circuit.num_qubits)
        padded.compose(ref, qubits=list(range(ref.num_qubits)), inplace=True)
        assert Operator(circuit) == Operator(padded)

def test_synth_mcx_n_dirty_i15_statevector_s0_32():
    circuit = synth_mcx_n_dirty_i15(3)
    prep = QuantumCircuit(circuit.num_qubits)
    for i in range(3):
        prep.x(i)
    prep.compose(circuit, inplace=True)
    sv = Statevector(prep)
    expected = QuantumCircuit(circuit.num_qubits)
    for i in range(4):
        expected.x(i)
    assert sv == Statevector(expected)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import QuantumRegister, AncillaRegister
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Statevector
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_dirty_i15, synth_mcx_n_clean_m15, synth_mcx_1_clean_b95, synth_mcx_gray_code, synth_mcx_noaux_v24, synth_mcx_noaux_hp24, synth_mcx_1_kg24, synth_mcx_1_clean_kg24, synth_mcx_1_dirty_kg24, synth_mcx_2_kg24, synth_mcx_2_clean_kg24, synth_mcx_2_dirty_kg24, synth_c3x, synth_c4x, _synth_mcx_special_cases, _n_parallel_ccx_x, _linear_depth_ladder_ops, _build_logn_depth_ccx_ladder
NEGATIVE_ERROR_FUNCS = [synth_mcx_n_dirty_i15, synth_mcx_n_clean_m15, synth_mcx_1_clean_b95, synth_mcx_gray_code, synth_mcx_noaux_v24, synth_mcx_noaux_hp24, synth_mcx_1_kg24, synth_mcx_1_clean_kg24, synth_mcx_1_dirty_kg24, synth_mcx_2_kg24, synth_mcx_2_clean_kg24, synth_mcx_2_dirty_kg24]

@pytest.mark.parametrize('func', NEGATIVE_ERROR_FUNCS)
def test_negative_num_ctrl_qubits_raises_s1_1(func):
    """All public synthesis functions must reject negative control counts."""
    with pytest.raises(QiskitError):
        func(-1)
    with pytest.raises(QiskitError):
        func(-5)

def test_special_cases_zero_controls_s1_2():
    qc = _synth_mcx_special_cases(0)
    assert qc.num_qubits == 1
    assert qc.count_ops().get('x', 0) == 1

def test_special_cases_one_control_s1_3():
    qc = _synth_mcx_special_cases(1)
    assert qc.num_qubits == 2
    assert qc.count_ops().get('cx', 0) == 1

def test_special_cases_two_controls_s1_4():
    qc = _synth_mcx_special_cases(2)
    assert qc.num_qubits == 3
    assert qc.count_ops().get('ccx', 0) == 1

def test_special_cases_invalid_raises_s1_5():
    with pytest.raises(QiskitError):
        _synth_mcx_special_cases(3)
    with pytest.raises(QiskitError):
        _synth_mcx_special_cases(-1)

@pytest.mark.parametrize('num_ctrl', [0, 1, 2])
def test_special_case_dispatch_consistency_s1_6(num_ctrl):
    """Functions that fall back to special cases should agree with each other."""
    funcs = [synth_mcx_n_clean_m15, synth_mcx_1_clean_b95, synth_mcx_gray_code, synth_mcx_1_clean_kg24, synth_mcx_1_dirty_kg24, synth_mcx_2_clean_kg24, synth_mcx_2_dirty_kg24]
    reference = Operator(_synth_mcx_special_cases(num_ctrl))
    for func in funcs:
        qc = func(num_ctrl)
        assert qc.num_qubits == num_ctrl + 1
        assert Operator(qc).equiv(reference)

def test_synth_mcx_n_dirty_i15_relative_phase_and_action_only_s1_7():
    """Optional flags should produce valid circuits with the expected qubit count."""
    qc_default = synth_mcx_n_dirty_i15(4)
    qc_rel = synth_mcx_n_dirty_i15(4, relative_phase=True)
    qc_act = synth_mcx_n_dirty_i15(4, action_only=True)
    qc_both = synth_mcx_n_dirty_i15(4, relative_phase=True, action_only=True)
    for qc in (qc_default, qc_rel, qc_act, qc_both):
        assert qc.num_qubits == 7
    assert qc_default != qc_rel

def test_synth_mcx_n_dirty_i15_zero_controls_s1_8():
    qc = synth_mcx_n_dirty_i15(0)
    assert qc.num_qubits == 1
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(0)))

def test_synth_mcx_n_clean_m15_qubit_count_s1_9():
    for num_ctrl in range(3, 8):
        qc = synth_mcx_n_clean_m15(num_ctrl)
        assert qc.num_qubits == 2 * num_ctrl - 1

def test_synth_mcx_1_clean_b95_qubit_count_s1_10():
    for num_ctrl in range(3, 8):
        qc = synth_mcx_1_clean_b95(num_ctrl)
        assert qc.num_qubits == num_ctrl + 1

def test_synth_mcx_1_clean_b95_three_and_four_controls_s1_11():
    qc3 = synth_mcx_1_clean_b95(3)
    qc4 = synth_mcx_1_clean_b95(4)
    assert qc3.num_qubits == 4
    assert qc4.num_qubits == 5
    assert Operator(qc3).equiv(Operator(synth_c3x()))
    assert Operator(qc4).equiv(Operator(synth_c4x()))

def test_synth_mcx_gray_code_qubit_count_and_hadamard_s1_12():
    for num_ctrl in range(3, 7):
        qc = synth_mcx_gray_code(num_ctrl)
        assert qc.num_qubits == num_ctrl + 1
        assert qc.count_ops().get('h', 0) == 2

def test_synth_mcx_noaux_v24_qubit_count_s1_13():
    for num_ctrl in range(0, 6):
        qc = synth_mcx_noaux_v24(num_ctrl)
        assert qc.num_qubits == num_ctrl + 1

def test_synth_mcx_noaux_hp24_qubit_count_s1_14():
    for num_ctrl in range(0, 6):
        qc = synth_mcx_noaux_hp24(num_ctrl)
        assert qc.num_qubits == num_ctrl + 1

def test_synth_mcx_noaux_v24_zero_controls_s1_15():
    qc = synth_mcx_noaux_v24(0)
    assert qc.num_qubits == 1
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(0)))

def test_synth_mcx_noaux_hp24_zero_controls_s1_16():
    qc = synth_mcx_noaux_hp24(0)
    assert qc.num_qubits == 1
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(0)))

def test_n_parallel_ccx_x_apply_x_flag_s1_17():
    qc_with = _n_parallel_ccx_x(2, apply_x=True)
    qc_without = _n_parallel_ccx_x(2, apply_x=False)
    assert qc_with.num_qubits == 6
    assert qc_without.num_qubits == 6
    assert qc_with.count_ops().get('x', 0) == 2
    assert qc_without.count_ops().get('x', 0) == 0
    assert qc_with.count_ops().get('rccx', 0) == 2
    assert qc_without.count_ops().get('rccx', 0) == 2

def test_n_parallel_ccx_x_single_s1_18():
    qc = _n_parallel_ccx_x(1)
    assert qc.num_qubits == 3
    assert qc.count_ops().get('rccx', 0) == 1

def test_linear_depth_ladder_ops_too_few_qubits_raises_s1_19():
    with pytest.raises(QiskitError):
        _linear_depth_ladder_ops(2)
    with pytest.raises(QiskitError):
        _linear_depth_ladder_ops(1)
    with pytest.raises(QiskitError):
        _linear_depth_ladder_ops(0)

def test_linear_depth_ladder_ops_valid_s1_20():
    for n in range(3, 8):
        qc, final_ctrl = _linear_depth_ladder_ops(n)
        assert qc.num_qubits == n + 1
        assert isinstance(final_ctrl, int)

def test_synth_mcx_1_kg24_clean_flag_effect_s1_21():
    qc_clean = synth_mcx_1_kg24(4, clean=True)
    qc_dirty = synth_mcx_1_kg24(4, clean=False)
    assert qc_clean.num_qubits == 6
    assert qc_dirty.num_qubits == 6
    assert qc_dirty.size() > qc_clean.size()

def test_synth_mcx_1_kg24_qubit_count_s1_22():
    for num_ctrl in range(3, 7):
        qc = synth_mcx_1_kg24(num_ctrl)
        assert qc.num_qubits == num_ctrl + 2

def test_synth_mcx_1_clean_kg24_matches_kg24_clean_s1_23():
    for num_ctrl in range(3, 6):
        qc1 = synth_mcx_1_clean_kg24(num_ctrl)
        qc2 = synth_mcx_1_kg24(num_ctrl, clean=True)
        assert qc1 == qc2

def test_synth_mcx_1_dirty_kg24_matches_kg24_dirty_s1_24():
    for num_ctrl in range(3, 6):
        qc1 = synth_mcx_1_dirty_kg24(num_ctrl)
        qc2 = synth_mcx_1_kg24(num_ctrl, clean=False)
        assert qc1 == qc2

def test_synth_mcx_2_kg24_clean_flag_effect_s1_25():
    qc_clean = synth_mcx_2_kg24(4, clean=True)
    qc_dirty = synth_mcx_2_kg24(4, clean=False)
    assert qc_clean.num_qubits == 7
    assert qc_dirty.num_qubits == 7
    assert qc_dirty.size() > qc_clean.size()

def test_synth_mcx_2_kg24_qubit_count_s1_26():
    for num_ctrl in range(3, 7):
        qc = synth_mcx_2_kg24(num_ctrl)
        assert qc.num_qubits == num_ctrl + 3

def test_synth_mcx_2_clean_kg24_matches_kg24_clean_s1_27():
    for num_ctrl in range(3, 6):
        qc1 = synth_mcx_2_clean_kg24(num_ctrl)
        qc2 = synth_mcx_2_kg24(num_ctrl, clean=True)
        assert qc1 == qc2

def test_synth_mcx_2_dirty_kg24_matches_kg24_dirty_s1_28():
    for num_ctrl in range(3, 6):
        qc1 = synth_mcx_2_dirty_kg24(num_ctrl)
        qc2 = synth_mcx_2_kg24(num_ctrl, clean=False)
        assert qc1 == qc2

def test_build_logn_depth_ccx_ladder_skip_cond_clean_s1_29():
    qc_default, final_default = _build_logn_depth_ccx_ladder(4, list(range(4)))
    qc_skip, final_skip = _build_logn_depth_ccx_ladder(4, list(range(4)), skip_cond_clean=True)
    assert qc_default.num_qubits == 5
    assert qc_skip.num_qubits == 5
    assert final_default == final_skip

def test_build_logn_depth_ccx_ladder_single_ctrl_s1_30():
    qc, final_ctrls = _build_logn_depth_ccx_ladder(1, [0])
    assert qc.num_qubits == 2
    assert final_ctrls == [0]

def test_synth_c3x_and_c4x_qubit_counts_s1_31():
    qc3 = synth_c3x()
    qc4 = synth_c4x()
    assert qc3.num_qubits == 5
    assert qc4.num_qubits == 6

def test_synth_c3x_truth_table_s1_32():
    """Verify c3x flips target only when all three controls are 1."""
    qc = synth_c3x()
    op = Operator(qc)
    for i in range(2 ** qc.num_qubits):
        bits = [i >> qc.num_qubits - 1 - j & 1 for j in range(qc.num_qubits)]
        controls = bits[:3]
        target = bits[3]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[4:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_c4x_truth_table_s1_33():
    qc = synth_c4x()
    op = Operator(qc)
    for i in range(2 ** qc.num_qubits):
        bits = [i >> qc.num_qubits - 1 - j & 1 for j in range(qc.num_qubits)]
        controls = bits[:4]
        target = bits[4]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[5:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_noaux_v24_equivalence_small_s1_34():
    """noaux_v24 should implement the MCX unitary for small control counts."""
    for num_ctrl in range(0, 4):
        qc = synth_mcx_noaux_v24(num_ctrl)
        op = Operator(qc)
        n = qc.num_qubits
        for i in range(2 ** n):
            bits = [i >> n - 1 - j & 1 for j in range(n)]
            controls = bits[:num_ctrl]
            target = bits[num_ctrl]
            expected_target = target ^ (1 if all(controls) else 0)
            expected_bits = controls + [expected_target]
            expected_idx = 0
            for b in expected_bits:
                expected_idx = expected_idx << 1 | b
            col = op.data[:, i]
            assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_noaux_hp24_equivalence_small_s1_35():
    for num_ctrl in range(0, 4):
        qc = synth_mcx_noaux_hp24(num_ctrl)
        op = Operator(qc)
        n = qc.num_qubits
        for i in range(2 ** n):
            bits = [i >> n - 1 - j & 1 for j in range(n)]
            controls = bits[:num_ctrl]
            target = bits[num_ctrl]
            expected_target = target ^ (1 if all(controls) else 0)
            expected_bits = controls + [expected_target]
            expected_idx = 0
            for b in expected_bits:
                expected_idx = expected_idx << 1 | b
            col = op.data[:, i]
            assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_gray_code_equivalence_small_s1_36():
    for num_ctrl in range(3, 5):
        qc = synth_mcx_gray_code(num_ctrl)
        op = Operator(qc)
        n = qc.num_qubits
        for i in range(2 ** n):
            bits = [i >> n - 1 - j & 1 for j in range(n)]
            controls = bits[:num_ctrl]
            target = bits[num_ctrl]
            expected_target = target ^ (1 if all(controls) else 0)
            expected_bits = controls + [expected_target]
            expected_idx = 0
            for b in expected_bits:
                expected_idx = expected_idx << 1 | b
            col = op.data[:, i]
            assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_n_clean_m15_equivalence_small_s1_37():
    for num_ctrl in range(3, 5):
        qc = synth_mcx_n_clean_m15(num_ctrl)
        op = Operator(qc)
        n = qc.num_qubits
        for i in range(2 ** n):
            bits = [i >> n - 1 - j & 1 for j in range(n)]
            controls = bits[:num_ctrl]
            target = bits[num_ctrl]
            expected_target = target ^ (1 if all(controls) else 0)
            expected_bits = controls + [expected_target] + bits[num_ctrl + 1:]
            expected_idx = 0
            for b in expected_bits:
                expected_idx = expected_idx << 1 | b
            col = op.data[:, i]
            assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_1_clean_b95_equivalence_small_s1_38():
    for num_ctrl in range(3, 5):
        qc = synth_mcx_1_clean_b95(num_ctrl)
        op = Operator(qc)
        n = qc.num_qubits
        for i in range(2 ** n):
            bits = [i >> n - 1 - j & 1 for j in range(n)]
            controls = bits[:num_ctrl]
            target = bits[num_ctrl]
            expected_target = target ^ (1 if all(controls) else 0)
            expected_bits = controls + [expected_target] + bits[num_ctrl + 1:]
            expected_idx = 0
            for b in expected_bits:
                expected_idx = expected_idx << 1 | b
            col = op.data[:, i]
            assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_1_clean_kg24_equivalence_small_s1_39():
    for num_ctrl in range(3, 5):
        qc = synth_mcx_1_clean_kg24(num_ctrl)
        op = Operator(qc)
        n = qc.num_qubits
        for i in range(2 ** n):
            bits = [i >> n - 1 - j & 1 for j in range(n)]
            controls = bits[:num_ctrl]
            target = bits[num_ctrl]
            expected_target = target ^ (1 if all(controls) else 0)
            expected_bits = controls + [expected_target] + bits[num_ctrl + 1:]
            expected_idx = 0
            for b in expected_bits:
                expected_idx = expected_idx << 1 | b
            col = op.data[:, i]
            assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_2_clean_kg24_equivalence_small_s1_40():
    for num_ctrl in range(3, 5):
        qc = synth_mcx_2_clean_kg24(num_ctrl)
        op = Operator(qc)
        n = qc.num_qubits
        for i in range(2 ** n):
            bits = [i >> n - 1 - j & 1 for j in range(n)]
            controls = bits[:num_ctrl]
            target = bits[num_ctrl]
            expected_target = target ^ (1 if all(controls) else 0)
            expected_bits = controls + [expected_target] + bits[num_ctrl + 1:]
            expected_idx = 0
            for b in expected_bits:
                expected_idx = expected_idx << 1 | b
            col = op.data[:, i]
            assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_1_dirty_kg24_equivalence_small_s1_41():
    """Dirty ancilla version should still implement the correct unitary on the
    control/target subspace when ancilla starts in |0>."""
    for num_ctrl in range(3, 5):
        qc = synth_mcx_1_dirty_kg24(num_ctrl)
        op = Operator(qc)
        n = qc.num_qubits
        for i in range(2 ** n):
            bits = [i >> n - 1 - j & 1 for j in range(n)]
            controls = bits[:num_ctrl]
            target = bits[num_ctrl]
            expected_target = target ^ (1 if all(controls) else 0)
            expected_bits = controls + [expected_target] + bits[num_ctrl + 1:]
            expected_idx = 0
            for b in expected_bits:
                expected_idx = expected_idx << 1 | b
            col = op.data[:, i]
            assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_2_dirty_kg24_equivalence_small_s1_42():
    for num_ctrl in range(3, 5):
        qc = synth_mcx_2_dirty_kg24(num_ctrl)
        op = Operator(qc)
        n = qc.num_qubits
        for i in range(2 ** n):
            bits = [i >> n - 1 - j & 1 for j in range(n)]
            controls = bits[:num_ctrl]
            target = bits[num_ctrl]
            expected_target = target ^ (1 if all(controls) else 0)
            expected_bits = controls + [expected_target] + bits[num_ctrl + 1:]
            expected_idx = 0
            for b in expected_bits:
                expected_idx = expected_idx << 1 | b
            col = op.data[:, i]
            assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_n_dirty_i15_equivalence_small_s1_43():
    for num_ctrl in range(3, 5):
        qc = synth_mcx_n_dirty_i15(num_ctrl)
        op = Operator(qc)
        n = qc.num_qubits
        for i in range(2 ** n):
            bits = [i >> n - 1 - j & 1 for j in range(n)]
            controls = bits[:num_ctrl]
            target = bits[num_ctrl]
            expected_target = target ^ (1 if all(controls) else 0)
            expected_bits = controls + [expected_target] + bits[num_ctrl + 1:]
            expected_idx = 0
            for b in expected_bits:
                expected_idx = expected_idx << 1 | b
            col = op.data[:, i]
            assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_1_kg24_ancilla_register_name_s1_44():
    qc = synth_mcx_1_kg24(4)
    reg_names = {reg.name for reg in qc.qregs}
    assert 'ctrl' in reg_names
    assert 'targ' in reg_names
    assert 'anc' in reg_names

def test_synth_mcx_2_kg24_ancilla_register_name_s1_45():
    qc = synth_mcx_2_kg24(4)
    reg_names = {reg.name for reg in qc.qregs}
    assert 'ctrl' in reg_names
    assert 'targ' in reg_names
    assert 'anc' in reg_names

def test_synth_mcx_1_kg24_circuit_name_s1_46():
    qc = synth_mcx_1_kg24(4)
    assert qc.name == 'mcx_linear_depth'

def test_synth_mcx_2_kg24_circuit_name_s1_47():
    qc = synth_mcx_2_kg24(4)
    assert qc.name == 'mcx_logn_depth'

def test_synth_mcx_n_clean_m15_register_name_s1_48():
    qc = synth_mcx_n_clean_m15(4)
    assert qc.qregs[0].name == 'q'

def test_synth_mcx_gray_code_register_name_s1_49():
    qc = synth_mcx_gray_code(4)
    assert qc.qregs[0].name == 'q'

def test_synth_mcx_1_clean_b95_register_name_s1_50():
    qc = synth_mcx_1_clean_b95(5)
    assert qc.qregs[0].name == 'q'

def test_synth_mcx_n_dirty_i15_returns_quantum_circuit_s1_51():
    qc = synth_mcx_n_dirty_i15(3)
    assert isinstance(qc, QuantumCircuit)

def test_synth_mcx_noaux_v24_returns_quantum_circuit_s1_52():
    qc = synth_mcx_noaux_v24(3)
    assert isinstance(qc, QuantumCircuit)

def test_synth_mcx_noaux_hp24_returns_quantum_circuit_s1_53():
    qc = synth_mcx_noaux_hp24(3)
    assert isinstance(qc, QuantumCircuit)

def test_synth_c3x_returns_quantum_circuit_s1_54():
    qc = synth_c3x()
    assert isinstance(qc, QuantumCircuit)

def test_synth_c4x_returns_quantum_circuit_s1_55():
    qc = synth_c4x()
    assert isinstance(qc, QuantumCircuit)

def test_synth_mcx_1_kg24_clean_false_has_more_gates_s1_56():
    """Dirty version should have strictly more gates than clean version."""
    for num_ctrl in range(3, 6):
        qc_clean = synth_mcx_1_kg24(num_ctrl, clean=True)
        qc_dirty = synth_mcx_1_kg24(num_ctrl, clean=False)
        assert qc_dirty.size() > qc_clean.size()

def test_synth_mcx_2_kg24_clean_false_has_more_gates_s1_57():
    for num_ctrl in range(3, 6):
        qc_clean = synth_mcx_2_kg24(num_ctrl, clean=True)
        qc_dirty = synth_mcx_2_kg24(num_ctrl, clean=False)
        assert qc_dirty.size() > qc_clean.size()

def test_synth_mcx_1_kg24_clean_default_is_true_s1_58():
    qc_default = synth_mcx_1_kg24(4)
    qc_clean = synth_mcx_1_kg24(4, clean=True)
    assert qc_default == qc_clean

def test_synth_mcx_2_kg24_clean_default_is_true_s1_59():
    qc_default = synth_mcx_2_kg24(4)
    qc_clean = synth_mcx_2_kg24(4, clean=True)
    assert qc_default == qc_clean

def test_synth_mcx_n_dirty_i15_relative_phase_default_false_s1_60():
    qc_default = synth_mcx_n_dirty_i15(4)
    qc_explicit = synth_mcx_n_dirty_i15(4, relative_phase=False)
    assert qc_default == qc_explicit

def test_synth_mcx_n_dirty_i15_action_only_default_false_s1_61():
    qc_default = synth_mcx_n_dirty_i15(4)
    qc_explicit = synth_mcx_n_dirty_i15(4, action_only=False)
    assert qc_default == qc_explicit

def test_synth_mcx_n_dirty_i15_large_control_count_s1_62():
    """Ensure large control counts do not raise and produce expected qubit count."""
    qc = synth_mcx_n_dirty_i15(10)
    assert qc.num_qubits == 13

def test_synth_mcx_noaux_v24_large_control_count_s1_63():
    qc = synth_mcx_noaux_v24(10)
    assert qc.num_qubits == 11

def test_synth_mcx_noaux_hp24_large_control_count_s1_64():
    qc = synth_mcx_noaux_hp24(10)
    assert qc.num_qubits == 11

def test_synth_mcx_gray_code_large_control_count_s1_65():
    qc = synth_mcx_gray_code(10)
    assert qc.num_qubits == 11

def test_synth_mcx_n_clean_m15_large_control_count_s1_66():
    qc = synth_mcx_n_clean_m15(10)
    assert qc.num_qubits == 2 * 10 - 1

def test_synth_mcx_1_clean_b95_large_control_count_s1_67():
    qc = synth_mcx_1_clean_b95(10)
    assert qc.num_qubits == 11

def test_synth_mcx_1_kg24_large_control_count_s1_68():
    qc = synth_mcx_1_kg24(10)
    assert qc.num_qubits == 12

def test_synth_mcx_2_kg24_large_control_count_s1_69():
    qc = synth_mcx_2_kg24(10)
    assert qc.num_qubits == 13

def test_synth_mcx_1_clean_kg24_large_control_count_s1_70():
    qc = synth_mcx_1_clean_kg24(10)
    assert qc.num_qubits == 12

def test_synth_mcx_1_dirty_kg24_large_control_count_s1_71():
    qc = synth_mcx_1_dirty_kg24(10)
    assert qc.num_qubits == 12

def test_synth_mcx_2_clean_kg24_large_control_count_s1_72():
    qc = synth_mcx_2_clean_kg24(10)
    assert qc.num_qubits == 13

def test_synth_mcx_2_dirty_kg24_large_control_count_s1_73():
    qc = synth_mcx_2_dirty_kg24(10)
    assert qc.num_qubits == 13

def test_synth_mcx_1_clean_b95_three_controls_uses_c3x_s1_74():
    qc = synth_mcx_1_clean_b95(3)
    assert qc == synth_c3x()

def test_synth_mcx_1_clean_b95_four_controls_uses_c4x_s1_75():
    qc = synth_mcx_1_clean_b95(4)
    assert qc == synth_c4x()

def test_synth_mcx_1_kg24_three_controls_equivalence_s1_76():
    qc = synth_mcx_1_kg24(3)
    op = Operator(qc)
    n = qc.num_qubits
    for i in range(2 ** n):
        bits = [i >> n - 1 - j & 1 for j in range(n)]
        controls = bits[:3]
        target = bits[3]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[4:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_2_kg24_three_controls_equivalence_s1_77():
    qc = synth_mcx_2_kg24(3)
    op = Operator(qc)
    n = qc.num_qubits
    for i in range(2 ** n):
        bits = [i >> n - 1 - j & 1 for j in range(n)]
        controls = bits[:3]
        target = bits[3]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[4:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_1_kg24_ancilla_register_type_s1_78():
    qc = synth_mcx_1_kg24(4)
    anc_regs = [reg for reg in qc.qregs if reg.name == 'anc']
    assert len(anc_regs) == 1
    assert isinstance(anc_regs[0], AncillaRegister)

def test_synth_mcx_2_kg24_ancilla_register_type_s1_79():
    qc = synth_mcx_2_kg24(4)
    anc_regs = [reg for reg in qc.qregs if reg.name == 'anc']
    assert len(anc_regs) == 1
    assert isinstance(anc_regs[0], AncillaRegister)
    assert anc_regs[0].size == 2

def test_synth_mcx_1_kg24_ancilla_size_s1_80():
    qc = synth_mcx_1_kg24(4)
    anc_regs = [reg for reg in qc.qregs if reg.name == 'anc']
    assert anc_regs[0].size == 1

def test_synth_mcx_1_kg24_control_register_size_s1_81():
    qc = synth_mcx_1_kg24(5)
    ctrl_regs = [reg for reg in qc.qregs if reg.name == 'ctrl']
    assert ctrl_regs[0].size == 5

def test_synth_mcx_2_kg24_control_register_size_s1_82():
    qc = synth_mcx_2_kg24(5)
    ctrl_regs = [reg for reg in qc.qregs if reg.name == 'ctrl']
    assert ctrl_regs[0].size == 5

def test_synth_mcx_1_kg24_target_register_size_s1_83():
    qc = synth_mcx_1_kg24(5)
    targ_regs = [reg for reg in qc.qregs if reg.name == 'targ']
    assert targ_regs[0].size == 1

def test_synth_mcx_2_kg24_target_register_size_s1_84():
    qc = synth_mcx_2_kg24(5)
    targ_regs = [reg for reg in qc.qregs if reg.name == 'targ']
    assert targ_regs[0].size == 1

def test_synth_mcx_n_dirty_i15_relative_phase_equivalence_s1_85():
    """relative_phase=True should still implement the MCX unitary up to phase."""
    qc = synth_mcx_n_dirty_i15(4, relative_phase=True)
    op = Operator(qc)
    n = qc.num_qubits
    for i in range(2 ** n):
        bits = [i >> n - 1 - j & 1 for j in range(n)]
        controls = bits[:4]
        target = bits[4]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[5:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_n_dirty_i15_action_only_equivalence_s1_86():
    qc = synth_mcx_n_dirty_i15(4, action_only=True)
    op = Operator(qc)
    n = qc.num_qubits
    for i in range(2 ** n):
        bits = [i >> n - 1 - j & 1 for j in range(n)]
        controls = bits[:4]
        target = bits[4]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[5:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_n_dirty_i15_both_flags_equivalence_s1_87():
    qc = synth_mcx_n_dirty_i15(4, relative_phase=True, action_only=True)
    op = Operator(qc)
    n = qc.num_qubits
    for i in range(2 ** n):
        bits = [i >> n - 1 - j & 1 for j in range(n)]
        controls = bits[:4]
        target = bits[4]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[5:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_n_dirty_i15_one_control_s1_88():
    qc = synth_mcx_n_dirty_i15(1)
    assert qc.num_qubits == 2
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(1)))

def test_synth_mcx_n_dirty_i15_two_controls_s1_89():
    qc = synth_mcx_n_dirty_i15(2)
    assert qc.num_qubits == 3
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(2)))

def test_synth_mcx_noaux_v24_one_control_s1_90():
    qc = synth_mcx_noaux_v24(1)
    assert qc.num_qubits == 2
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(1)))

def test_synth_mcx_noaux_v24_two_controls_s1_91():
    qc = synth_mcx_noaux_v24(2)
    assert qc.num_qubits == 3
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(2)))

def test_synth_mcx_noaux_hp24_one_control_s1_92():
    qc = synth_mcx_noaux_hp24(1)
    assert qc.num_qubits == 2
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(1)))

def test_synth_mcx_noaux_hp24_two_controls_s1_93():
    qc = synth_mcx_noaux_hp24(2)
    assert qc.num_qubits == 3
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(2)))

def test_synth_mcx_gray_code_one_control_s1_94():
    qc = synth_mcx_gray_code(1)
    assert qc.num_qubits == 2
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(1)))

def test_synth_mcx_gray_code_two_controls_s1_95():
    qc = synth_mcx_gray_code(2)
    assert qc.num_qubits == 3
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(2)))

def test_synth_mcx_n_clean_m15_one_control_s1_96():
    qc = synth_mcx_n_clean_m15(1)
    assert qc.num_qubits == 2
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(1)))

def test_synth_mcx_n_clean_m15_two_controls_s1_97():
    qc = synth_mcx_n_clean_m15(2)
    assert qc.num_qubits == 3
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(2)))

def test_synth_mcx_1_clean_b95_one_control_s1_98():
    qc = synth_mcx_1_clean_b95(1)
    assert qc.num_qubits == 2
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(1)))

def test_synth_mcx_1_clean_b95_two_controls_s1_99():
    qc = synth_mcx_1_clean_b95(2)
    assert qc.num_qubits == 3
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(2)))

def test_synth_mcx_1_kg24_one_control_s1_100():
    qc = synth_mcx_1_kg24(1)
    assert qc.num_qubits == 2
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(1)))

def test_synth_mcx_1_kg24_two_controls_s1_101():
    qc = synth_mcx_1_kg24(2)
    assert qc.num_qubits == 3
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(2)))

def test_synth_mcx_2_kg24_one_control_s1_102():
    qc = synth_mcx_2_kg24(1)
    assert qc.num_qubits == 2
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(1)))

def test_synth_mcx_2_kg24_two_controls_s1_103():
    qc = synth_mcx_2_kg24(2)
    assert qc.num_qubits == 3
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(2)))

def test_synth_mcx_1_clean_kg24_one_control_s1_104():
    qc = synth_mcx_1_clean_kg24(1)
    assert qc.num_qubits == 2
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(1)))

def test_synth_mcx_1_clean_kg24_two_controls_s1_105():
    qc = synth_mcx_1_clean_kg24(2)
    assert qc.num_qubits == 3
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(2)))

def test_synth_mcx_1_dirty_kg24_one_control_s1_106():
    qc = synth_mcx_1_dirty_kg24(1)
    assert qc.num_qubits == 2
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(1)))

def test_synth_mcx_1_dirty_kg24_two_controls_s1_107():
    qc = synth_mcx_1_dirty_kg24(2)
    assert qc.num_qubits == 3
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(2)))

def test_synth_mcx_2_clean_kg24_one_control_s1_108():
    qc = synth_mcx_2_clean_kg24(1)
    assert qc.num_qubits == 2
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(1)))

def test_synth_mcx_2_clean_kg24_two_controls_s1_109():
    qc = synth_mcx_2_clean_kg24(2)
    assert qc.num_qubits == 3
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(2)))

def test_synth_mcx_2_dirty_kg24_one_control_s1_110():
    qc = synth_mcx_2_dirty_kg24(1)
    assert qc.num_qubits == 2
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(1)))

def test_synth_mcx_2_dirty_kg24_two_controls_s1_111():
    qc = synth_mcx_2_dirty_kg24(2)
    assert qc.num_qubits == 3
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(2)))

def test_synth_mcx_n_dirty_i15_zero_controls_equivalence_s1_112():
    qc = synth_mcx_n_dirty_i15(0)
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(0)))

def test_synth_mcx_n_clean_m15_zero_controls_equivalence_s1_113():
    qc = synth_mcx_n_clean_m15(0)
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(0)))

def test_synth_mcx_1_clean_b95_zero_controls_equivalence_s1_114():
    qc = synth_mcx_1_clean_b95(0)
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(0)))

def test_synth_mcx_gray_code_zero_controls_equivalence_s1_115():
    qc = synth_mcx_gray_code(0)
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(0)))

def test_synth_mcx_1_kg24_zero_controls_equivalence_s1_116():
    qc = synth_mcx_1_kg24(0)
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(0)))

def test_synth_mcx_2_kg24_zero_controls_equivalence_s1_117():
    qc = synth_mcx_2_kg24(0)
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(0)))

def test_synth_mcx_1_clean_kg24_zero_controls_equivalence_s1_118():
    qc = synth_mcx_1_clean_kg24(0)
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(0)))

def test_synth_mcx_1_dirty_kg24_zero_controls_equivalence_s1_119():
    qc = synth_mcx_1_dirty_kg24(0)
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(0)))

def test_synth_mcx_2_clean_kg24_zero_controls_equivalence_s1_120():
    qc = synth_mcx_2_clean_kg24(0)
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(0)))

def test_synth_mcx_2_dirty_kg24_zero_controls_equivalence_s1_121():
    qc = synth_mcx_2_dirty_kg24(0)
    assert Operator(qc).equiv(Operator(_synth_mcx_special_cases(0)))

def test_synth_mcx_1_kg24_clean_false_ancilla_register_s1_122():
    qc = synth_mcx_1_kg24(4, clean=False)
    anc_regs = [reg for reg in qc.qregs if reg.name == 'anc']
    assert len(anc_regs) == 1
    assert isinstance(anc_regs[0], AncillaRegister)

def test_synth_mcx_2_kg24_clean_false_ancilla_register_s1_123():
    qc = synth_mcx_2_kg24(4, clean=False)
    anc_regs = [reg for reg in qc.qregs if reg.name == 'anc']
    assert len(anc_regs) == 1
    assert isinstance(anc_regs[0], AncillaRegister)
    assert anc_regs[0].size == 2

def test_synth_mcx_1_kg24_clean_false_qubit_count_s1_124():
    for num_ctrl in range(3, 7):
        qc = synth_mcx_1_kg24(num_ctrl, clean=False)
        assert qc.num_qubits == num_ctrl + 2

def test_synth_mcx_2_kg24_clean_false_qubit_count_s1_125():
    for num_ctrl in range(3, 7):
        qc = synth_mcx_2_kg24(num_ctrl, clean=False)
        assert qc.num_qubits == num_ctrl + 3

def test_synth_mcx_1_kg24_clean_true_qubit_count_s1_126():
    for num_ctrl in range(3, 7):
        qc = synth_mcx_1_kg24(num_ctrl, clean=True)
        assert qc.num_qubits == num_ctrl + 2

def test_synth_mcx_2_kg24_clean_true_qubit_count_s1_127():
    for num_ctrl in range(3, 7):
        qc = synth_mcx_2_kg24(num_ctrl, clean=True)
        assert qc.num_qubits == num_ctrl + 3

def test_synth_mcx_1_kg24_clean_false_equivalence_s1_128():
    for num_ctrl in range(3, 5):
        qc = synth_mcx_1_kg24(num_ctrl, clean=False)
        op = Operator(qc)
        n = qc.num_qubits
        for i in range(2 ** n):
            bits = [i >> n - 1 - j & 1 for j in range(n)]
            controls = bits[:num_ctrl]
            target = bits[num_ctrl]
            expected_target = target ^ (1 if all(controls) else 0)
            expected_bits = controls + [expected_target] + bits[num_ctrl + 1:]
            expected_idx = 0
            for b in expected_bits:
                expected_idx = expected_idx << 1 | b
            col = op.data[:, i]
            assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_2_kg24_clean_false_equivalence_s1_129():
    for num_ctrl in range(3, 5):
        qc = synth_mcx_2_kg24(num_ctrl, clean=False)
        op = Operator(qc)
        n = qc.num_qubits
        for i in range(2 ** n):
            bits = [i >> n - 1 - j & 1 for j in range(n)]
            controls = bits[:num_ctrl]
            target = bits[num_ctrl]
            expected_target = target ^ (1 if all(controls) else 0)
            expected_bits = controls + [expected_target] + bits[num_ctrl + 1:]
            expected_idx = 0
            for b in expected_bits:
                expected_idx = expected_idx << 1 | b
            col = op.data[:, i]
            assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_1_kg24_clean_true_equivalence_s1_130():
    for num_ctrl in range(3, 5):
        qc = synth_mcx_1_kg24(num_ctrl, clean=True)
        op = Operator(qc)
        n = qc.num_qubits
        for i in range(2 ** n):
            bits = [i >> n - 1 - j & 1 for j in range(n)]
            controls = bits[:num_ctrl]
            target = bits[num_ctrl]
            expected_target = target ^ (1 if all(controls) else 0)
            expected_bits = controls + [expected_target] + bits[num_ctrl + 1:]
            expected_idx = 0
            for b in expected_bits:
                expected_idx = expected_idx << 1 | b
            col = op.data[:, i]
            assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_2_kg24_clean_true_equivalence_s1_131():
    for num_ctrl in range(3, 5):
        qc = synth_mcx_2_kg24(num_ctrl, clean=True)
        op = Operator(qc)
        n = qc.num_qubits
        for i in range(2 ** n):
            bits = [i >> n - 1 - j & 1 for j in range(n)]
            controls = bits[:num_ctrl]
            target = bits[num_ctrl]
            expected_target = target ^ (1 if all(controls) else 0)
            expected_bits = controls + [expected_target] + bits[num_ctrl + 1:]
            expected_idx = 0
            for b in expected_bits:
                expected_idx = expected_idx << 1 | b
            col = op.data[:, i]
            assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_1_kg24_clean_false_has_ancilla_s1_132():
    qc = synth_mcx_1_kg24(4, clean=False)
    anc_regs = [reg for reg in qc.qregs if reg.name == 'anc']
    assert len(anc_regs) == 1

def test_synth_mcx_2_kg24_clean_false_has_ancilla_s1_133():
    qc = synth_mcx_2_kg24(4, clean=False)
    anc_regs = [reg for reg in qc.qregs if reg.name == 'anc']
    assert len(anc_regs) == 1
    assert anc_regs[0].size == 2

def test_synth_mcx_1_kg24_clean_true_has_ancilla_s1_134():
    qc = synth_mcx_1_kg24(4, clean=True)
    anc_regs = [reg for reg in qc.qregs if reg.name == 'anc']
    assert len(anc_regs) == 1

def test_synth_mcx_2_kg24_clean_true_has_ancilla_s1_135():
    qc = synth_mcx_2_kg24(4, clean=True)
    anc_regs = [reg for reg in qc.qregs if reg.name == 'anc']
    assert len(anc_regs) == 1
    assert anc_regs[0].size == 2

def test_synth_mcx_1_kg24_clean_false_has_more_gates_than_clean_true_s1_136():
    for num_ctrl in range(3, 6):
        qc_clean = synth_mcx_1_kg24(num_ctrl, clean=True)
        qc_dirty = synth_mcx_1_kg24(num_ctrl, clean=False)
        assert qc_dirty.size() > qc_clean.size()

def test_synth_mcx_2_kg24_clean_false_has_more_gates_than_clean_true_s1_137():
    for num_ctrl in range(3, 6):
        qc_clean = synth_mcx_2_kg24(num_ctrl, clean=True)
        qc_dirty = synth_mcx_2_kg24(num_ctrl, clean=False)
        assert qc_dirty.size() > qc_clean.size()

def test_synth_mcx_1_kg24_clean_false_equivalence_three_controls_s1_138():
    qc = synth_mcx_1_kg24(3, clean=False)
    op = Operator(qc)
    n = qc.num_qubits
    for i in range(2 ** n):
        bits = [i >> n - 1 - j & 1 for j in range(n)]
        controls = bits[:3]
        target = bits[3]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[4:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_2_kg24_clean_false_equivalence_three_controls_s1_139():
    qc = synth_mcx_2_kg24(3, clean=False)
    op = Operator(qc)
    n = qc.num_qubits
    for i in range(2 ** n):
        bits = [i >> n - 1 - j & 1 for j in range(n)]
        controls = bits[:3]
        target = bits[3]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[4:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_1_kg24_clean_true_equivalence_three_controls_s1_140():
    qc = synth_mcx_1_kg24(3, clean=True)
    op = Operator(qc)
    n = qc.num_qubits
    for i in range(2 ** n):
        bits = [i >> n - 1 - j & 1 for j in range(n)]
        controls = bits[:3]
        target = bits[3]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[4:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_2_kg24_clean_true_equivalence_three_controls_s1_141():
    qc = synth_mcx_2_kg24(3, clean=True)
    op = Operator(qc)
    n = qc.num_qubits
    for i in range(2 ** n):
        bits = [i >> n - 1 - j & 1 for j in range(n)]
        controls = bits[:3]
        target = bits[3]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[4:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_1_kg24_clean_false_equivalence_four_controls_s1_142():
    qc = synth_mcx_1_kg24(4, clean=False)
    op = Operator(qc)
    n = qc.num_qubits
    for i in range(2 ** n):
        bits = [i >> n - 1 - j & 1 for j in range(n)]
        controls = bits[:4]
        target = bits[4]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[5:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_2_kg24_clean_false_equivalence_four_controls_s1_143():
    qc = synth_mcx_2_kg24(4, clean=False)
    op = Operator(qc)
    n = qc.num_qubits
    for i in range(2 ** n):
        bits = [i >> n - 1 - j & 1 for j in range(n)]
        controls = bits[:4]
        target = bits[4]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[5:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_1_kg24_clean_true_equivalence_four_controls_s1_144():
    qc = synth_mcx_1_kg24(4, clean=True)
    op = Operator(qc)
    n = qc.num_qubits
    for i in range(2 ** n):
        bits = [i >> n - 1 - j & 1 for j in range(n)]
        controls = bits[:4]
        target = bits[4]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[5:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)

def test_synth_mcx_2_kg24_clean_true_equivalence_four_controls_s1_145():
    qc = synth_mcx_2_kg24(4, clean=True)
    op = Operator(qc)
    n = qc.num_qubits
    for i in range(2 ** n):
        bits = [i >> n - 1 - j & 1 for j in range(n)]
        controls = bits[:4]
        target = bits[4]
        expected_target = target ^ (1 if all(controls) else 0)
        expected_bits = controls + [expected_target] + bits[5:]
        expected_idx = 0
        for b in expected_bits:
            expected_idx = expected_idx << 1 | b
        col = op.data[:, i]
        assert np.isclose(abs(col[expected_idx]), 1.0)
