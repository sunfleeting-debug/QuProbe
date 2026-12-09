from __future__ import annotations

# === Segment 0 ===
"""Tests for qiskit.synthesis.multi_controlled.mcx_synthesis."""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import QuantumRegister, AncillaRegister
from qiskit.circuit.library import HGate, CU1Gate
from qiskit.exceptions import QiskitError
from qiskit.synthesis.multi_controlled import mcx_synthesis as mcx
from qiskit.synthesis.multi_controlled.mcx_synthesis import synth_mcx_n_dirty_i15, synth_mcx_n_clean_m15, synth_mcx_1_clean_b95, synth_mcx_gray_code, synth_mcx_noaux_v24, synth_mcx_noaux_hp24, synth_mcx_1_kg24, synth_mcx_1_clean_kg24, synth_mcx_1_dirty_kg24, synth_mcx_2_kg24, synth_mcx_2_clean_kg24, synth_mcx_2_dirty_kg24, synth_c3x, synth_c4x, _synth_mcx_special_cases, _n_parallel_ccx_x, _linear_depth_ladder_ops, _build_logn_depth_ccx_ladder
SPECIAL_CASE_FUNCS = [synth_mcx_n_clean_m15, synth_mcx_1_clean_b95, synth_mcx_gray_code, synth_mcx_1_kg24, synth_mcx_1_clean_kg24, synth_mcx_1_dirty_kg24, synth_mcx_2_kg24, synth_mcx_2_clean_kg24, synth_mcx_2_dirty_kg24]
RUST_BACKED_FUNCS = [synth_mcx_n_dirty_i15, synth_mcx_noaux_v24, synth_mcx_noaux_hp24]
ALL_SYNTH_FUNCS = SPECIAL_CASE_FUNCS + RUST_BACKED_FUNCS

def _assert_special_case(circ, k):
    """Assert that circ is the expected special-case circuit for k controls."""
    if k == 0:
        assert circ.num_qubits == 1
        assert circ.num_clbits == 0
        assert len(circ.data) == 1
        assert circ.data[0].operation.name == 'x'
        assert circ.data[0].qubits == (circ.qubits[0],)
    elif k == 1:
        assert circ.num_qubits == 2
        assert len(circ.data) == 1
        assert circ.data[0].operation.name == 'cx'
        assert circ.data[0].qubits == (circ.qubits[0], circ.qubits[1])
    elif k == 2:
        assert circ.num_qubits == 3
        assert len(circ.data) == 1
        assert circ.data[0].operation.name == 'ccx'
        assert circ.data[0].qubits == (circ.qubits[0], circ.qubits[1], circ.qubits[2])

def test_special_cases_k0_s0_1():
    _assert_special_case(_synth_mcx_special_cases(0), 0)

def test_special_cases_k1_s0_2():
    _assert_special_case(_synth_mcx_special_cases(1), 1)

def test_special_cases_k2_s0_3():
    _assert_special_case(_synth_mcx_special_cases(2), 2)

@pytest.mark.parametrize('k', [3, 4, 5, 10])
def test_special_cases_raises_for_k_ge_3_s0_4(k):
    with pytest.raises(QiskitError):
        _synth_mcx_special_cases(k)

@pytest.mark.parametrize('func', ALL_SYNTH_FUNCS)
def test_negative_controls_raise_s0_5(func):
    with pytest.raises(QiskitError):
        func(-1)

@pytest.mark.parametrize('func', ALL_SYNTH_FUNCS)
def test_negative_controls_error_message_contains_name_s0_6(func):
    with pytest.raises(QiskitError) as excinfo:
        func(-1)
    assert func.__name__ in str(excinfo.value)

@pytest.mark.parametrize('k', [-1, -5, -100])
def test_negative_controls_various_values_s0_7(k):
    for func in ALL_SYNTH_FUNCS:
        with pytest.raises(QiskitError):
            func(k)

@pytest.mark.parametrize('func', SPECIAL_CASE_FUNCS)
@pytest.mark.parametrize('k', [0, 1, 2])
def test_special_cases_via_public_api_s0_8(func, k):
    circ = func(k)
    _assert_special_case(circ, k)

@pytest.mark.parametrize('func', RUST_BACKED_FUNCS)
@pytest.mark.parametrize('k', [0, 1, 2])
def test_rust_backed_small_k_valid_s0_9(func, k):
    circ = func(k)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits >= k + 1
    assert circ.num_clbits == 0
    assert len(circ.data) > 0

def test_dirty_i15_returns_quantum_circuit_s0_10():
    circ = synth_mcx_n_dirty_i15(3)
    assert isinstance(circ, QuantumCircuit)

def test_dirty_i15_num_qubits_at_least_k_plus_1_s0_11():
    for k in range(0, 8):
        circ = synth_mcx_n_dirty_i15(k)
        assert circ.num_qubits >= k + 1

def test_dirty_i15_relative_phase_flag_s0_12():
    circ = synth_mcx_n_dirty_i15(4, relative_phase=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits >= 5

def test_dirty_i15_action_only_flag_s0_13():
    circ = synth_mcx_n_dirty_i15(4, action_only=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits >= 5

def test_dirty_i15_relative_phase_and_action_only_s0_14():
    circ = synth_mcx_n_dirty_i15(4, relative_phase=True, action_only=True)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits >= 5

def test_dirty_i15_defaults_s0_15():
    circ = synth_mcx_n_dirty_i15(3)
    circ2 = synth_mcx_n_dirty_i15(3, relative_phase=False, action_only=False)
    assert circ == circ2

@pytest.mark.parametrize('k', [3, 4, 5, 6, 7, 8])
def test_n_clean_m15_num_qubits_s0_16(k):
    circ = synth_mcx_n_clean_m15(k)
    assert circ.num_qubits == 2 * k - 1

@pytest.mark.parametrize('k', [3, 4, 5, 6])
def test_n_clean_m15_returns_quantum_circuit_s0_17(k):
    circ = synth_mcx_n_clean_m15(k)
    assert isinstance(circ, QuantumCircuit)

def test_n_clean_m15_k3_structure_s0_18():
    circ = synth_mcx_n_clean_m15(3)
    assert circ.num_qubits == 5
    names = [inst.operation.name for inst in circ.data]
    assert names == ['rccx', 'ccx', 'rccx']

def test_n_clean_m15_k4_structure_s0_19():
    circ = synth_mcx_n_clean_m15(4)
    assert circ.num_qubits == 7
    names = [inst.operation.name for inst in circ.data]
    assert names == ['rccx', 'rccx', 'ccx', 'rccx', 'rccx']

def test_n_clean_m15_k5_structure_s0_20():
    circ = synth_mcx_n_clean_m15(5)
    assert circ.num_qubits == 9
    names = [inst.operation.name for inst in circ.data]
    assert names == ['rccx', 'rccx', 'rccx', 'ccx', 'rccx', 'rccx', 'rccx']

def test_b95_k3_returns_c3x_s0_21():
    circ = synth_mcx_1_clean_b95(3)
    expected = synth_c3x()
    assert circ == expected

def test_b95_k4_returns_c4x_s0_22():
    circ = synth_mcx_1_clean_b95(4)
    expected = synth_c4x()
    assert circ == expected

@pytest.mark.parametrize('k', [5, 6, 7, 8, 9])
def test_b95_num_qubits_s0_23(k):
    circ = synth_mcx_1_clean_b95(k)
    assert circ.num_qubits == k + 2

@pytest.mark.parametrize('k', [5, 6, 7, 8])
def test_b95_returns_quantum_circuit_s0_24(k):
    circ = synth_mcx_1_clean_b95(k)
    assert isinstance(circ, QuantumCircuit)

def test_b95_k5_has_operations_s0_25():
    circ = synth_mcx_1_clean_b95(5)
    assert len(circ.data) > 0

@pytest.mark.parametrize('k', [3, 4, 5, 6, 7])
def test_gray_code_num_qubits_s0_26(k):
    circ = synth_mcx_gray_code(k)
    assert circ.num_qubits == k + 1

@pytest.mark.parametrize('k', [3, 4, 5, 6])
def test_gray_code_returns_quantum_circuit_s0_27(k):
    circ = synth_mcx_gray_code(k)
    assert isinstance(circ, QuantumCircuit)

def test_gray_code_starts_and_ends_with_h_s0_28():
    for k in [3, 4, 5, 6]:
        circ = synth_mcx_gray_code(k)
        assert circ.data[0].operation.name == 'h'
        assert circ.data[-1].operation.name == 'h'
        assert circ.data[0].qubits == (circ.qubits[-1],)
        assert circ.data[-1].qubits == (circ.qubits[-1],)

def test_gray_code_h_gate_is_hgate_s0_29():
    circ = synth_mcx_gray_code(4)
    assert isinstance(circ.data[0].operation, HGate)
    assert isinstance(circ.data[-1].operation, HGate)

@pytest.mark.parametrize('k', [0, 1, 2, 3, 4, 5, 6, 7])
def test_noaux_v24_num_qubits_s0_30(k):
    circ = synth_mcx_noaux_v24(k)
    assert circ.num_qubits == k + 1

@pytest.mark.parametrize('k', [0, 1, 2, 3, 4, 5, 6, 7])
def test_noaux_hp24_num_qubits_s0_31(k):
    circ = synth_mcx_noaux_hp24(k)
    assert circ.num_qubits == k + 1

@pytest.mark.parametrize('k', [3, 4, 5, 6])
def test_noaux_v24_returns_quantum_circuit_s0_32(k):
    circ = synth_mcx_noaux_v24(k)
    assert isinstance(circ, QuantumCircuit)

@pytest.mark.parametrize('k', [3, 4, 5, 6])
def test_noaux_hp24_returns_quantum_circuit_s0_33(k):
    circ = synth_mcx_noaux_hp24(k)
    assert isinstance(circ, QuantumCircuit)

@pytest.mark.parametrize('n', [1, 2, 3, 4, 5])
def test_n_parallel_ccx_x_num_qubits_s0_34(n):
    circ = _n_parallel_ccx_x(n)
    assert circ.num_qubits == 3 * n

def test_n_parallel_ccx_x_name_s0_35():
    circ = _n_parallel_ccx_x(3)
    assert circ.name == 'ccxn_3'

def test_n_parallel_ccx_x_apply_x_default_true_s0_36():
    circ = _n_parallel_ccx_x(2)
    assert circ.data[0].operation.name == 'x'

@pytest.mark.parametrize('n', [0, 1, 2, -1, -5])
def test_linear_depth_ladder_ops_raises_for_n_le_2_s0_37(n):
    with pytest.raises(QiskitError):
        _linear_depth_ladder_ops(n)

def test_linear_depth_ladder_ops_error_message_s0_38():
    with pytest.raises(QiskitError) as excinfo:
        _linear_depth_ladder_ops(2)
    assert 'n_ctrls >= 3' in str(excinfo.value)

@pytest.mark.parametrize('n', [3, 4, 5, 6, 7, 8])
def test_linear_depth_ladder_ops_returns_tuple_s0_39(n):
    result = _linear_depth_ladder_ops(n)
    assert isinstance(result, tuple)
    assert len(result) == 2
    qc, final_ctrl = result
    assert isinstance(qc, QuantumCircuit)
    assert isinstance(final_ctrl, int)

@pytest.mark.parametrize('n', [3, 4, 5, 6, 7, 8])
def test_linear_depth_ladder_ops_num_qubits_s0_40(n):
    qc, _ = _linear_depth_ladder_ops(n)
    assert qc.num_qubits == n + 1

@pytest.mark.parametrize('k', [3, 4, 5, 6, 7, 8])
def test_1_kg24_num_qubits_s0_41(k):
    circ = synth_mcx_1_kg24(k)
    assert circ.num_qubits == k + 2

@pytest.mark.parametrize('k', [3, 4, 5, 6])
def test_1_kg24_returns_quantum_circuit_s0_42(k):
    circ = synth_mcx_1_kg24(k)
    assert isinstance(circ, QuantumCircuit)

def test_1_kg24_name_s0_43():
    circ = synth_mcx_1_kg24(4)
    assert circ.name == 'mcx_linear_depth'

def test_1_kg24_has_ancilla_register_s0_44():
    circ = synth_mcx_1_kg24(4)
    anc_regs = [reg for reg in circ.qregs if reg.name == 'anc']
    assert len(anc_regs) == 1
    assert anc_regs[0].size == 1

def test_1_kg24_clean_true_vs_false_differ_s0_45():
    circ_clean = synth_mcx_1_kg24(4, clean=True)
    circ_dirty = synth_mcx_1_kg24(4, clean=False)
    assert circ_clean != circ_dirty

def test_1_kg24_clean_default_true_s0_46():
    circ_default = synth_mcx_1_kg24(4)
    circ_clean = synth_mcx_1_kg24(4, clean=True)
    assert circ_default == circ_clean

def test_1_clean_kg24_matches_1_kg24_clean_true_s0_47():
    for k in [3, 4, 5, 6]:
        assert synth_mcx_1_clean_kg24(k) == synth_mcx_1_kg24(k, clean=True)

def test_1_dirty_kg24_matches_1_kg24_clean_false_s0_48():
    for k in [3, 4, 5, 6]:
        assert synth_mcx_1_dirty_kg24(k) == synth_mcx_1_kg24(k, clean=False)

@pytest.mark.parametrize('k', [3, 4, 5, 6])
def test_1_clean_kg24_num_qubits_s0_49(k):
    circ = synth_mcx_1_clean_kg24(k)
    assert circ.num_qubits == k + 2

@pytest.mark.parametrize('k', [3, 4, 5, 6])
def test_1_dirty_kg24_num_qubits_s0_50(k):
    circ = synth_mcx_1_dirty_kg24(k)
    assert circ.num_qubits == k + 2

def test_build_logn_depth_ccx_ladder_returns_tuple_s0_51():
    result = _build_logn_depth_ccx_ladder(3, [0, 1, 2])
    assert isinstance(result, tuple)
    assert len(result) == 2
    qc, final_ctrls = result
    assert isinstance(qc, QuantumCircuit)
    assert isinstance(final_ctrls, list)

def test_build_logn_depth_ccx_ladder_num_qubits_s0_52():
    qc, _ = _build_logn_depth_ccx_ladder(3, [0, 1, 2])
    assert qc.num_qubits == 4

def test_build_logn_depth_ccx_ladder_final_ctrls_excludes_ancilla_s0_53():
    ancilla_idx = 3
    qc, final_ctrls = _build_logn_depth_ccx_ladder(ancilla_idx, [0, 1, 2])
    assert ancilla_idx not in final_ctrls

def test_build_logn_depth_ccx_ladder_skip_cond_clean_s0_54():
    qc1, fc1 = _build_logn_depth_ccx_ladder(3, [0, 1, 2], skip_cond_clean=False)
    qc2, fc2 = _build_logn_depth_ccx_ladder(3, [0, 1, 2], skip_cond_clean=True)
    assert isinstance(qc1, QuantumCircuit)
    assert isinstance(qc2, QuantumCircuit)

@pytest.mark.parametrize('n_ctrls', [3, 4, 5, 6, 7, 8])
def test_build_logn_depth_ccx_ladder_various_sizes_s0_55(n_ctrls):
    ctrls = list(range(n_ctrls))
    ancilla_idx = n_ctrls
    qc, final_ctrls = _build_logn_depth_ccx_ladder(ancilla_idx, ctrls)
    assert qc.num_qubits == n_ctrls + 1
    assert ancilla_idx not in final_ctrls

@pytest.mark.parametrize('k', [3, 4, 5, 6, 7, 8])
def test_2_kg24_num_qubits_s0_56(k):
    circ = synth_mcx_2_kg24(k)
    assert circ.num_qubits == k + 3

@pytest.mark.parametrize('k', [3, 4, 5, 6])
def test_2_kg24_returns_quantum_circuit_s0_57(k):
    circ = synth_mcx_2_kg24(k)
    assert isinstance(circ, QuantumCircuit)

def test_2_kg24_name_s0_58():
    circ = synth_mcx_2_kg24(4)
    assert circ.name == 'mcx_logn_depth'

def test_2_kg24_has_two_ancillas_s0_59():
    circ = synth_mcx_2_kg24(4)
    anc_regs = [reg for reg in circ.qregs if reg.name == 'anc']
    assert len(anc_regs) == 1
    assert anc_regs[0].size == 2

def test_2_kg24_clean_true_vs_false_differ_s0_60():
    circ_clean = synth_mcx_2_kg24(4, clean=True)
    circ_dirty = synth_mcx_2_kg24(4, clean=False)
    assert circ_clean != circ_dirty

def test_2_kg24_clean_default_true_s0_61():
    circ_default = synth_mcx_2_kg24(4)
    circ_clean = synth_mcx_2_kg24(4, clean=True)
    assert circ_default == circ_clean

def test_2_clean_kg24_matches_2_kg24_clean_true_s0_62():
    for k in [3, 4, 5, 6]:
        assert synth_mcx_2_clean_kg24(k) == synth_mcx_2_kg24(k, clean=True)

def test_2_dirty_kg24_matches_2_kg24_clean_false_s0_63():
    for k in [3, 4, 5, 6]:
        assert synth_mcx_2_dirty_kg24(k) == synth_mcx_2_kg24(k, clean=False)

@pytest.mark.parametrize('k', [3, 4, 5, 6])
def test_2_clean_kg24_num_qubits_s0_64(k):
    circ = synth_mcx_2_clean_kg24(k)
    assert circ.num_qubits == k + 3

@pytest.mark.parametrize('k', [3, 4, 5, 6])
def test_2_dirty_kg24_num_qubits_s0_65(k):
    circ = synth_mcx_2_dirty_kg24(k)
    assert circ.num_qubits == k + 3

def test_synth_c3x_returns_quantum_circuit_s0_66():
    circ = synth_c3x()
    assert isinstance(circ, QuantumCircuit)

def test_synth_c3x_num_qubits_s0_67():
    circ = synth_c3x()
    assert circ.num_qubits == 4

def test_synth_c4x_returns_quantum_circuit_s0_68():
    circ = synth_c4x()
    assert isinstance(circ, QuantumCircuit)

def test_synth_c4x_num_qubits_s0_69():
    circ = synth_c4x()
    assert circ.num_qubits == 5

def test_synth_c3x_deterministic_s0_70():
    assert synth_c3x() == synth_c3x()

def test_synth_c4x_deterministic_s0_71():
    assert synth_c4x() == synth_c4x()

def test_synth_c3x_has_operations_s0_72():
    circ = synth_c3x()
    assert len(circ.data) > 0

def test_synth_c4x_has_operations_s0_73():
    circ = synth_c4x()
    assert len(circ.data) > 0

@pytest.mark.parametrize('k', [0, 1, 2])
def test_all_delegating_functions_agree_on_special_cases_s0_74(k):
    circuits = [func(k) for func in SPECIAL_CASE_FUNCS]
    for circ in circuits[1:]:
        assert circ == circuits[0]

@pytest.mark.parametrize('func', ALL_SYNTH_FUNCS)
@pytest.mark.parametrize('k', [3, 4, 5])
def test_determinism_s0_75(func, k):
    assert func(k) == func(k)

@pytest.mark.parametrize('func', ALL_SYNTH_FUNCS)
@pytest.mark.parametrize('k', [0, 1, 2, 3, 4, 5])
def test_return_type_is_quantum_circuit_s0_76(func, k):
    circ = func(k)
    assert isinstance(circ, QuantumCircuit)

@pytest.mark.parametrize('func', ALL_SYNTH_FUNCS)
@pytest.mark.parametrize('k', [0, 1, 2, 3, 4, 5])
def test_no_classical_bits_s0_77(func, k):
    circ = func(k)
    assert circ.num_clbits == 0

@pytest.mark.parametrize('func', ALL_SYNTH_FUNCS)
@pytest.mark.parametrize('k', [0, 1, 2, 3, 4, 5])
def test_num_qubits_at_least_k_plus_1_s0_78(func, k):
    circ = func(k)
    assert circ.num_qubits >= k + 1

def test_module_exports_expected_symbols_s0_79():
    for name in ['synth_mcx_n_dirty_i15', 'synth_mcx_n_clean_m15', 'synth_mcx_1_clean_b95', 'synth_mcx_gray_code', 'synth_mcx_noaux_v24', 'synth_mcx_noaux_hp24', 'synth_mcx_1_kg24', 'synth_mcx_1_clean_kg24', 'synth_mcx_1_dirty_kg24', 'synth_mcx_2_kg24', 'synth_mcx_2_clean_kg24', 'synth_mcx_2_dirty_kg24', 'synth_c3x', 'synth_c4x']:
        assert hasattr(mcx, name)

def test_private_helpers_present_s0_80():
    for name in ['_synth_mcx_special_cases', '_n_parallel_ccx_x', '_linear_depth_ladder_ops', '_build_logn_depth_ccx_ladder']:
        assert hasattr(mcx, name)
