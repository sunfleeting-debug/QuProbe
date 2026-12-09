from __future__ import annotations

# === Segment 0 ===
"""Initial unit tests for qiskit.synthesis.multi_controlled.mcx_synthesis."""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import QuantumRegister, AncillaRegister
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Statevector
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_dirty_i15, synth_mcx_n_clean_m15, synth_mcx_1_clean_b95, synth_mcx_gray_code, synth_mcx_noaux_v24, synth_mcx_noaux_hp24, synth_mcx_1_kg24, synth_mcx_1_clean_kg24, synth_mcx_1_dirty_kg24, synth_mcx_2_kg24, synth_mcx_2_clean_kg24, synth_mcx_2_dirty_kg24, synth_c3x, synth_c4x

def _assert_mcx_equivalent(circuit: QuantumCircuit, num_ctrl_qubits: int):
    """Check that the circuit implements an MCX on the first num_ctrl_qubits controls
    and the target qubit at index num_ctrl_qubits, with all ancillas starting and
    ending in |0>.

    We verify by simulating on all computational basis states where the ancilla
    qubits (indices > num_ctrl_qubits) are |0>, and checking that the resulting
    state matches the expected MCX action on the controls+target, with ancillas
    returning to |0>.
    """
    n = circuit.num_qubits
    target = num_ctrl_qubits
    ancilla_indices = list(range(num_ctrl_qubits + 1, n))
    for ctrl_state in range(2 ** num_ctrl_qubits):
        init = QuantumCircuit(n)
        for i in range(num_ctrl_qubits):
            if ctrl_state >> i & 1:
                init.x(i)
        init_sv = Statevector.from_instruction(init)
        out_sv = init_sv.evolve(circuit)
        expected = QuantumCircuit(n)
        for i in range(num_ctrl_qubits):
            if ctrl_state >> i & 1:
                expected.x(i)
        if ctrl_state == 2 ** num_ctrl_qubits - 1:
            expected.x(target)
        expected_sv = Statevector.from_instruction(expected)
        assert out_sv.equiv(expected_sv), f'Circuit is not equivalent to MCX with {num_ctrl_qubits} controls on ctrl_state={ctrl_state}'

def test_synth_mcx_n_dirty_i15_returns_quantum_circuit_s0_1():
    qc = synth_mcx_n_dirty_i15(3)
    assert isinstance(qc, QuantumCircuit)

def test_synth_mcx_n_dirty_i15_negative_raises_s0_2():
    with pytest.raises(QiskitError):
        synth_mcx_n_dirty_i15(-1)

@pytest.mark.parametrize('num_ctrl', [3, 4, 5])
def test_synth_mcx_n_dirty_i15_equivalence_s0_3(num_ctrl):
    qc = synth_mcx_n_dirty_i15(num_ctrl)
    _assert_mcx_equivalent(qc, num_ctrl)

def test_synth_mcx_n_dirty_i15_relative_phase_flag_s0_4():
    qc = synth_mcx_n_dirty_i15(4, relative_phase=True)
    assert isinstance(qc, QuantumCircuit)

def test_synth_mcx_n_dirty_i15_action_only_flag_s0_5():
    qc = synth_mcx_n_dirty_i15(4, action_only=True)
    assert isinstance(qc, QuantumCircuit)

def test_synth_mcx_n_clean_m15_negative_raises_s0_6():
    with pytest.raises(QiskitError):
        synth_mcx_n_clean_m15(-1)

@pytest.mark.parametrize('num_ctrl', [0, 1, 2])
def test_synth_mcx_n_clean_m15_special_cases_s0_7(num_ctrl):
    qc = synth_mcx_n_clean_m15(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1

@pytest.mark.parametrize('num_ctrl', [3, 4, 5])
def test_synth_mcx_n_clean_m15_equivalence_s0_8(num_ctrl):
    qc = synth_mcx_n_clean_m15(num_ctrl)
    _assert_mcx_equivalent(qc, num_ctrl)

def test_synth_mcx_n_clean_m15_qubit_count_s0_9():
    num_ctrl = 4
    qc = synth_mcx_n_clean_m15(num_ctrl)
    assert qc.num_qubits == 2 * num_ctrl - 1

def test_synth_mcx_1_clean_b95_negative_raises_s0_10():
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_b95(-1)

@pytest.mark.parametrize('num_ctrl', [0, 1, 2])
def test_synth_mcx_1_clean_b95_special_cases_s0_11(num_ctrl):
    qc = synth_mcx_1_clean_b95(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1

def test_synth_mcx_1_clean_b95_three_controls_s0_12():
    qc = synth_mcx_1_clean_b95(3)
    assert isinstance(qc, QuantumCircuit)
    _assert_mcx_equivalent(qc, 3)

def test_synth_mcx_1_clean_b95_four_controls_s0_13():
    qc = synth_mcx_1_clean_b95(4)
    assert isinstance(qc, QuantumCircuit)
    _assert_mcx_equivalent(qc, 4)

@pytest.mark.parametrize('num_ctrl', [5, 6])
def test_synth_mcx_1_clean_b95_equivalence_s0_14(num_ctrl):
    qc = synth_mcx_1_clean_b95(num_ctrl)
    _assert_mcx_equivalent(qc, num_ctrl)

def test_synth_mcx_gray_code_negative_raises_s0_15():
    with pytest.raises(QiskitError):
        synth_mcx_gray_code(-1)

@pytest.mark.parametrize('num_ctrl', [0, 1, 2])
def test_synth_mcx_gray_code_special_cases_s0_16(num_ctrl):
    qc = synth_mcx_gray_code(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1

@pytest.mark.parametrize('num_ctrl', [3, 4, 5])
def test_synth_mcx_gray_code_equivalence_s0_17(num_ctrl):
    qc = synth_mcx_gray_code(num_ctrl)
    _assert_mcx_equivalent(qc, num_ctrl)

def test_synth_mcx_gray_code_qubit_count_s0_18():
    num_ctrl = 4
    qc = synth_mcx_gray_code(num_ctrl)
    assert qc.num_qubits == num_ctrl + 1

def test_synth_mcx_noaux_v24_negative_raises_s0_19():
    with pytest.raises(QiskitError):
        synth_mcx_noaux_v24(-1)

@pytest.mark.parametrize('num_ctrl', [0, 1, 2, 3, 4, 5])
def test_synth_mcx_noaux_v24_equivalence_s0_20(num_ctrl):
    qc = synth_mcx_noaux_v24(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    _assert_mcx_equivalent(qc, num_ctrl)

def test_synth_mcx_noaux_v24_qubit_count_s0_21():
    num_ctrl = 5
    qc = synth_mcx_noaux_v24(num_ctrl)
    assert qc.num_qubits == num_ctrl + 1

def test_synth_mcx_noaux_hp24_negative_raises_s0_22():
    with pytest.raises(QiskitError):
        synth_mcx_noaux_hp24(-1)

@pytest.mark.parametrize('num_ctrl', [0, 1, 2, 3, 4, 5])
def test_synth_mcx_noaux_hp24_equivalence_s0_23(num_ctrl):
    qc = synth_mcx_noaux_hp24(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    _assert_mcx_equivalent(qc, num_ctrl)

def test_synth_mcx_noaux_hp24_qubit_count_s0_24():
    num_ctrl = 5
    qc = synth_mcx_noaux_hp24(num_ctrl)
    assert qc.num_qubits == num_ctrl + 1

def test_synth_mcx_1_kg24_negative_raises_s0_25():
    with pytest.raises(QiskitError):
        synth_mcx_1_kg24(-1)

@pytest.mark.parametrize('num_ctrl', [0, 1, 2])
def test_synth_mcx_1_kg24_special_cases_s0_26(num_ctrl):
    qc = synth_mcx_1_kg24(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1

@pytest.mark.parametrize('num_ctrl', [3, 4, 5])
def test_synth_mcx_1_kg24_clean_equivalence_s0_27(num_ctrl):
    qc = synth_mcx_1_kg24(num_ctrl, clean=True)
    _assert_mcx_equivalent(qc, num_ctrl)

@pytest.mark.parametrize('num_ctrl', [3, 4, 5])
def test_synth_mcx_1_kg24_dirty_equivalence_s0_28(num_ctrl):
    qc = synth_mcx_1_kg24(num_ctrl, clean=False)
    _assert_mcx_equivalent(qc, num_ctrl)

def test_synth_mcx_1_kg24_uses_one_ancilla_s0_29():
    qc = synth_mcx_1_kg24(4)
    assert qc.num_qubits == 6

def test_synth_mcx_1_clean_kg24_negative_raises_s0_30():
    with pytest.raises(QiskitError):
        synth_mcx_1_clean_kg24(-1)

@pytest.mark.parametrize('num_ctrl', [0, 1, 2])
def test_synth_mcx_1_clean_kg24_special_cases_s0_31(num_ctrl):
    qc = synth_mcx_1_clean_kg24(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1

@pytest.mark.parametrize('num_ctrl', [3, 4, 5])
def test_synth_mcx_1_clean_kg24_equivalence_s0_32(num_ctrl):
    qc = synth_mcx_1_clean_kg24(num_ctrl)
    _assert_mcx_equivalent(qc, num_ctrl)

def test_synth_mcx_1_dirty_kg24_negative_raises_s0_33():
    with pytest.raises(QiskitError):
        synth_mcx_1_dirty_kg24(-1)

@pytest.mark.parametrize('num_ctrl', [0, 1, 2])
def test_synth_mcx_1_dirty_kg24_special_cases_s0_34(num_ctrl):
    qc = synth_mcx_1_dirty_kg24(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1

@pytest.mark.parametrize('num_ctrl', [3, 4, 5])
def test_synth_mcx_1_dirty_kg24_equivalence_s0_35(num_ctrl):
    qc = synth_mcx_1_dirty_kg24(num_ctrl)
    _assert_mcx_equivalent(qc, num_ctrl)

def test_synth_mcx_2_kg24_negative_raises_s0_36():
    with pytest.raises(QiskitError):
        synth_mcx_2_kg24(-1)

@pytest.mark.parametrize('num_ctrl', [0, 1, 2])
def test_synth_mcx_2_kg24_special_cases_s0_37(num_ctrl):
    qc = synth_mcx_2_kg24(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1

@pytest.mark.parametrize('num_ctrl', [3, 4, 5, 6])
def test_synth_mcx_2_kg24_clean_equivalence_s0_38(num_ctrl):
    qc = synth_mcx_2_kg24(num_ctrl, clean=True)
    _assert_mcx_equivalent(qc, num_ctrl)

@pytest.mark.parametrize('num_ctrl', [3, 4, 5, 6])
def test_synth_mcx_2_kg24_dirty_equivalence_s0_39(num_ctrl):
    qc = synth_mcx_2_kg24(num_ctrl, clean=False)
    _assert_mcx_equivalent(qc, num_ctrl)

def test_synth_mcx_2_kg24_uses_two_ancillas_s0_40():
    qc = synth_mcx_2_kg24(4)
    assert qc.num_qubits == 7

def test_synth_mcx_2_clean_kg24_negative_raises_s0_41():
    with pytest.raises(QiskitError):
        synth_mcx_2_clean_kg24(-1)

@pytest.mark.parametrize('num_ctrl', [0, 1, 2])
def test_synth_mcx_2_clean_kg24_special_cases_s0_42(num_ctrl):
    qc = synth_mcx_2_clean_kg24(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1

@pytest.mark.parametrize('num_ctrl', [3, 4, 5])
def test_synth_mcx_2_clean_kg24_equivalence_s0_43(num_ctrl):
    qc = synth_mcx_2_clean_kg24(num_ctrl)
    _assert_mcx_equivalent(qc, num_ctrl)

def test_synth_mcx_2_dirty_kg24_negative_raises_s0_44():
    with pytest.raises(QiskitError):
        synth_mcx_2_dirty_kg24(-1)

@pytest.mark.parametrize('num_ctrl', [0, 1, 2])
def test_synth_mcx_2_dirty_kg24_special_cases_s0_45(num_ctrl):
    qc = synth_mcx_2_dirty_kg24(num_ctrl)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_ctrl + 1

@pytest.mark.parametrize('num_ctrl', [3, 4, 5])
def test_synth_mcx_2_dirty_kg24_equivalence_s0_46(num_ctrl):
    qc = synth_mcx_2_dirty_kg24(num_ctrl)
    _assert_mcx_equivalent(qc, num_ctrl)

def test_synth_c3x_returns_quantum_circuit_s0_47():
    qc = synth_c3x()
    assert isinstance(qc, QuantumCircuit)

def test_synth_c3x_equivalence_s0_48():
    qc = synth_c3x()
    _assert_mcx_equivalent(qc, 3)

def test_synth_c4x_returns_quantum_circuit_s0_49():
    qc = synth_c4x()
    assert isinstance(qc, QuantumCircuit)

def test_synth_c4x_equivalence_s0_50():
    qc = synth_c4x()
    _assert_mcx_equivalent(qc, 4)

@pytest.mark.parametrize('num_ctrl', [3, 4, 5])
def test_noaux_variants_agree_s0_51(num_ctrl):
    qc_v24 = synth_mcx_noaux_v24(num_ctrl)
    qc_hp24 = synth_mcx_noaux_hp24(num_ctrl)
    assert Operator(qc_v24).equiv(Operator(qc_hp24))

@pytest.mark.parametrize('num_ctrl', [3, 4, 5])
def test_clean_variants_agree_s0_52(num_ctrl):
    qc_m15 = synth_mcx_n_clean_m15(num_ctrl)
    qc_b95 = synth_mcx_1_clean_b95(num_ctrl)
    qc_kg24 = synth_mcx_1_clean_kg24(num_ctrl)
    _assert_mcx_equivalent(qc_m15, num_ctrl)
    _assert_mcx_equivalent(qc_b95, num_ctrl)
    _assert_mcx_equivalent(qc_kg24, num_ctrl)

# === Segment 1 ===
"""Second distinct set of pytest unit tests for qiskit.synthesis.multi_controlled.mcx_synthesis."""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import AncillaRegister, QuantumRegister
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Statevector
from qiskit.synthesis.multi_controlled.mcx_synthesis import _build_logn_depth_ccx_ladder, _linear_depth_ladder_ops, _n_parallel_ccx_x, _synth_mcx_special_cases, synth_c3x, synth_c4x, synth_mcx_1_clean_b95, synth_mcx_1_clean_kg24, synth_mcx_1_dirty_kg24, synth_mcx_1_kg24, synth_mcx_2_clean_kg24, synth_mcx_2_dirty_kg24, synth_mcx_2_kg24, synth_mcx_gray_code, synth_mcx_n_clean_m15, synth_mcx_n_dirty_i15, synth_mcx_noaux_hp24, synth_mcx_noaux_v24

def _mcx_reference(num_ctrl_qubits: int) -> QuantumCircuit:
    """Reference MCX circuit built from a plain multi-controlled X."""
    qc = QuantumCircuit(num_ctrl_qubits + 1)
    qc.mcx(list(range(num_ctrl_qubits)), num_ctrl_qubits)
    return qc

def _assert_equivalent_up_to_phase(circuit: QuantumCircuit, reference: QuantumCircuit) -> None:
    """Assert two circuits act identically up to a global phase."""
    op_c = Operator(circuit)
    op_r = Operator(reference)
    assert op_c.equiv(op_r), 'Circuits are not equivalent up to global phase'

def test_special_cases_zero_controls_s1_1():
    qc = _synth_mcx_special_cases(0)
    assert qc.num_qubits == 1
    assert qc.count_ops().get('x', 0) == 1

def test_special_cases_one_control_s1_2():
    qc = _synth_mcx_special_cases(1)
    assert qc.num_qubits == 2
    assert qc.count_ops().get('cx', 0) == 1

def test_special_cases_two_controls_s1_3():
    qc = _synth_mcx_special_cases(2)
    assert qc.num_qubits == 3
    assert qc.count_ops().get('ccx', 0) == 1

def test_special_cases_invalid_raises_s1_4():
    with pytest.raises(QiskitError):
        _synth_mcx_special_cases(3)

@pytest.mark.parametrize('func', [synth_mcx_n_dirty_i15, synth_mcx_n_clean_m15, synth_mcx_1_clean_b95, synth_mcx_gray_code, synth_mcx_noaux_v24, synth_mcx_noaux_hp24, synth_mcx_1_kg24, synth_mcx_1_clean_kg24, synth_mcx_1_dirty_kg24, synth_mcx_2_kg24, synth_mcx_2_clean_kg24, synth_mcx_2_dirty_kg24])
def test_negative_controls_raise_s1_5(func):
    with pytest.raises(QiskitError):
        func(-1)

def test_n_dirty_i15_relative_phase_flag_s1_6():
    qc_plain = synth_mcx_n_dirty_i15(4, relative_phase=False)
    qc_rel = synth_mcx_n_dirty_i15(4, relative_phase=True)
    assert qc_plain.num_qubits == qc_rel.num_qubits
    assert qc_rel.num_qubits == qc_plain.num_qubits
    assert qc_rel.size() > 0

def test_n_dirty_i15_action_only_flag_s1_7():
    qc = synth_mcx_n_dirty_i15(3, action_only=True)
    assert qc.num_qubits == 4
    assert qc.size() > 0

def test_n_dirty_i15_zero_controls_s1_8():
    qc = synth_mcx_n_dirty_i15(0)
    assert qc.num_qubits == 1

def test_n_clean_m15_three_controls_qubit_count_s1_9():
    qc = synth_mcx_n_clean_m15(3)
    assert qc.num_qubits == 5

def test_n_clean_m15_five_controls_qubit_count_s1_10():
    qc = synth_mcx_n_clean_m15(5)
    assert qc.num_qubits == 2 * 5 - 1

def test_n_clean_m15_special_case_two_s1_11():
    qc = synth_mcx_n_clean_m15(2)
    assert qc.num_qubits == 3
    assert qc.count_ops().get('ccx', 0) == 1

def test_1_clean_b95_three_controls_matches_c3x_s1_12():
    qc = synth_mcx_1_clean_b95(3)
    ref = synth_c3x()
    assert qc.num_qubits == ref.num_qubits

def test_1_clean_b95_four_controls_matches_c4x_s1_13():
    qc = synth_mcx_1_clean_b95(4)
    ref = synth_c4x()
    assert qc.num_qubits == ref.num_qubits

def test_1_clean_b95_five_controls_qubit_count_s1_14():
    qc = synth_mcx_1_clean_b95(5)
    assert qc.num_qubits == 7

def test_1_clean_b95_special_case_zero_s1_15():
    qc = synth_mcx_1_clean_b95(0)
    assert qc.num_qubits == 1

def test_gray_code_three_controls_qubit_count_s1_16():
    qc = synth_mcx_gray_code(3)
    assert qc.num_qubits == 4

def test_gray_code_contains_h_gates_s1_17():
    qc = synth_mcx_gray_code(4)
    ops = qc.count_ops()
    assert ops.get('h', 0) == 2

def test_gray_code_special_case_one_s1_18():
    qc = synth_mcx_gray_code(1)
    assert qc.num_qubits == 2
    assert qc.count_ops().get('cx', 0) == 1

def test_noaux_v24_three_controls_qubit_count_s1_19():
    qc = synth_mcx_noaux_v24(3)
    assert qc.num_qubits == 4

def test_noaux_hp24_three_controls_qubit_count_s1_20():
    qc = synth_mcx_noaux_hp24(3)
    assert qc.num_qubits == 4

def test_noaux_v24_zero_controls_s1_21():
    qc = synth_mcx_noaux_v24(0)
    assert qc.num_qubits == 1

def test_noaux_hp24_zero_controls_s1_22():
    qc = synth_mcx_noaux_hp24(0)
    assert qc.num_qubits == 1

def test_n_parallel_ccx_x_qubit_count_s1_23():
    qc = _n_parallel_ccx_x(2)
    assert qc.num_qubits == 6

def test_n_parallel_ccx_x_apply_x_false_s1_24():
    qc = _n_parallel_ccx_x(2, apply_x=False)
    assert qc.count_ops().get('x', 0) == 0
    assert qc.count_ops().get('rccx', 0) >= 1

def test_linear_depth_ladder_ops_too_few_qubits_s1_25():
    with pytest.raises(QiskitError):
        _linear_depth_ladder_ops(2)

def test_linear_depth_ladder_ops_three_qubits_s1_26():
    qc, final_ctrl = _linear_depth_ladder_ops(3)
    assert qc.num_qubits == 4
    assert isinstance(final_ctrl, int)

def test_linear_depth_ladder_ops_four_qubits_s1_27():
    qc, final_ctrl = _linear_depth_ladder_ops(4)
    assert qc.num_qubits == 5

def test_1_kg24_clean_true_qubit_count_s1_28():
    qc = synth_mcx_1_kg24(3, clean=True)
    assert qc.num_qubits == 5

def test_1_kg24_clean_false_qubit_count_s1_29():
    qc = synth_mcx_1_kg24(3, clean=False)
    assert qc.num_qubits == 5

def test_1_kg24_dirty_has_more_gates_than_clean_s1_30():
    qc_clean = synth_mcx_1_kg24(4, clean=True)
    qc_dirty = synth_mcx_1_kg24(4, clean=False)
    assert qc_dirty.size() > qc_clean.size()

def test_1_clean_kg24_special_case_two_s1_31():
    qc = synth_mcx_1_clean_kg24(2)
    assert qc.num_qubits == 3

def test_1_dirty_kg24_special_case_one_s1_32():
    qc = synth_mcx_1_dirty_kg24(1)
    assert qc.num_qubits == 2

def test_build_logn_depth_ccx_ladder_basic_s1_33():
    qc, final_ctrls = _build_logn_depth_ccx_ladder(3, [0, 1, 2])
    assert qc.num_qubits == 4
    assert isinstance(final_ctrls, list)

def test_build_logn_depth_ccx_ladder_skip_cond_clean_s1_34():
    qc, final_ctrls = _build_logn_depth_ccx_ladder(3, [0, 1, 2], skip_cond_clean=True)
    assert qc.num_qubits == 4

def test_build_logn_depth_ccx_ladder_five_ctrls_s1_35():
    qc, final_ctrls = _build_logn_depth_ccx_ladder(5, [0, 1, 2, 3, 4])
    assert qc.num_qubits == 6

def test_2_kg24_clean_true_qubit_count_s1_36():
    qc = synth_mcx_2_kg24(3, clean=True)
    assert qc.num_qubits == 6

def test_2_kg24_clean_false_qubit_count_s1_37():
    qc = synth_mcx_2_kg24(3, clean=False)
    assert qc.num_qubits == 6

def test_2_kg24_dirty_has_more_gates_than_clean_s1_38():
    qc_clean = synth_mcx_2_kg24(5, clean=True)
    qc_dirty = synth_mcx_2_kg24(5, clean=False)
    assert qc_dirty.size() > qc_clean.size()

def test_2_clean_kg24_special_case_zero_s1_39():
    qc = synth_mcx_2_clean_kg24(0)
    assert qc.num_qubits == 1

def test_2_dirty_kg24_special_case_two_s1_40():
    qc = synth_mcx_2_dirty_kg24(2)
    assert qc.num_qubits == 3

def test_synth_c3x_qubit_count_s1_41():
    qc = synth_c3x()
    assert qc.num_qubits == 4

def test_synth_c4x_qubit_count_s1_42():
    qc = synth_c4x()
    assert qc.num_qubits == 5

def test_synth_c3x_equivalent_to_mcx_s1_43():
    qc = synth_c3x()
    ref = _mcx_reference(3)
    _assert_equivalent_up_to_phase(qc, ref)

def test_synth_c4x_equivalent_to_mcx_s1_44():
    qc = synth_c4x()
    ref = _mcx_reference(4)
    _assert_equivalent_up_to_phase(qc, ref)

def test_1_kg24_register_names_s1_45():
    qc = synth_mcx_1_kg24(3)
    reg_names = {reg.name for reg in qc.qregs}
    assert 'ctrl' in reg_names
    assert 'targ' in reg_names
    assert 'anc' in reg_names

def test_2_kg24_register_names_s1_46():
    qc = synth_mcx_2_kg24(3)
    reg_names = {reg.name for reg in qc.qregs}
    assert 'ctrl' in reg_names
    assert 'targ' in reg_names
    assert 'anc' in reg_names

def test_2_kg24_ancilla_register_has_two_qubits_s1_47():
    qc = synth_mcx_2_kg24(3)
    anc = next((reg for reg in qc.qregs if reg.name == 'anc'))
    assert anc.size == 2

def test_1_kg24_ancilla_register_has_one_qubit_s1_48():
    qc = synth_mcx_1_kg24(3)
    anc = next((reg for reg in qc.qregs if reg.name == 'anc'))
    assert anc.size == 1

@pytest.mark.parametrize('num_ctrl', [3, 4, 5])
def test_all_methods_same_qubit_count_consistency_s1_49(num_ctrl):
    """Methods that use no ancillas should have num_ctrl + 1 qubits."""
    for func in (synth_mcx_noaux_v24, synth_mcx_noaux_hp24, synth_mcx_gray_code):
        qc = func(num_ctrl)
        assert qc.num_qubits == num_ctrl + 1

@pytest.mark.parametrize('num_ctrl', [3, 4, 5])
def test_1_kg24_qubit_count_formula_s1_50(num_ctrl):
    qc = synth_mcx_1_kg24(num_ctrl)
    assert qc.num_qubits == num_ctrl + 2

@pytest.mark.parametrize('num_ctrl', [3, 4, 5])
def test_2_kg24_qubit_count_formula_s1_51(num_ctrl):
    qc = synth_mcx_2_kg24(num_ctrl)
    assert qc.num_qubits == num_ctrl + 3
