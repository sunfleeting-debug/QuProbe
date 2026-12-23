# === Segment 0 ===
import warnings
import numpy as np
import pytest
import cirq
from cirq.ops import gate_operation

def _make_op(gate=None, qubits=None):
    if gate is None:
        gate = cirq.X
    if qubits is None:
        qubits = [cirq.LineQubit(0)]
    return gate_operation.GateOperation(gate, qubits)

def test_init_and_properties_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1():
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.CNOT
    op = gate_operation.GateOperation(gate, [q0, q1])
    assert op.gate is gate
    assert op.qubits == (q0, q1)
    assert isinstance(op.qubits, tuple)

def test_init_validates_args_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2():
    q0 = cirq.LineQubit(0)
    with pytest.raises(ValueError):
        gate_operation.GateOperation(cirq.CNOT, [q0])

def test_with_qubits_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3():
    q0, q1 = cirq.LineQubit.range(2)
    op = _make_op(cirq.X, [q0])
    new_op = op.with_qubits(q1)
    assert new_op.qubits == (q1,)
    assert new_op.gate is cirq.X

def test_with_gate_same_returns_self_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    assert op.with_gate(cirq.X) is op

def test_with_gate_different_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    new_op = op.with_gate(cirq.Y)
    assert new_op.gate is cirq.Y
    assert new_op.qubits == (q0,)

def test_repr_simple_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    r = repr(op)
    assert 'X' in r
    assert 'LineQubit(0)' in r

def test_repr_roundtrip_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7():
    q0, q1 = cirq.LineQubit.range(2)
    op = _make_op(cirq.CNOT, [q0, q1])
    r = repr(op)
    assert 'CNOT' in r

def test_str_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    s = str(op)
    assert 'X' in s
    assert 'q(0)' in s

def test_str_no_qubits_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9():
    op = gate_operation.GateOperation(cirq.GlobalPhaseGate(1j), [])
    assert str(op) == str(cirq.GlobalPhaseGate(1j))

def test_json_dict_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    d = op._json_dict_()
    assert d['gate'] is cirq.X
    assert d['qubits'] == (q0,)

def test_value_equality_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = _make_op(cirq.X, [q0])
    op2 = _make_op(cirq.X, [q0])
    op3 = _make_op(cirq.X, [q1])
    assert op1 == op2
    assert op1 != op3
    assert hash(op1) == hash(op2)

def test_value_equality_interchangeable_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = _make_op(cirq.CZ, [q0, q1])
    op2 = _make_op(cirq.CZ, [q1, q0])
    assert op1 == op2

def test_qid_shape_and_num_qubits_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13():
    q0, q1 = cirq.LineQubit.range(2)
    op = _make_op(cirq.CNOT, [q0, q1])
    assert op._num_qubits_() == 2
    assert op._qid_shape_() == (2, 2)

def test_unitary_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    np.testing.assert_allclose(cirq.unitary(op), cirq.unitary(cirq.X))

def test_has_unitary_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    assert cirq.has_unitary(op)

def test_apply_unitary_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    result = cirq.apply_unitary(op, cirq.ApplyUnitaryArgs(target_tensor=np.array([1, 0], dtype=np.complex128), available_buffer=np.zeros(2, dtype=np.complex128), axes=(0,)))
    np.testing.assert_allclose(result, [0, 1])

def test_decompose_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    decomposed = cirq.decompose_once(op, default=None)
    assert decomposed is None

def test_pow_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    op2 = op ** 2
    assert op2.gate == cirq.X ** 2
    assert op2.qubits == (q0,)

def test_pow_not_implemented_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    with pytest.raises(TypeError):
        _ = op ** 'not_a_number'

def test_mul_and_rmul_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    result = 2 * op
    assert result is not NotImplemented

def test_add_operation_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    result = op + op
    assert result is not NotImplemented

def test_add_number_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    result = op + 1
    assert result is not NotImplemented

def test_add_invalid_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    assert op.__add__('invalid') is NotImplemented

def test_sub_operation_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    result = op - op
    assert result is not NotImplemented

def test_neg_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    result = -op
    assert result is not NotImplemented

def test_controlled_by_no_controls_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    assert op.controlled_by() is op

def test_controlled_by_one_control_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27():
    q0, q1 = cirq.LineQubit.range(2)
    op = _make_op(cirq.X, [q1])
    controlled = op.controlled_by(q0)
    assert controlled.qubits == (q0, q1)

def test_controlled_by_multiple_controls_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28():
    q0, q1, q2 = cirq.LineQubit.range(3)
    op = _make_op(cirq.X, [q2])
    controlled = op.controlled_by(q0, q1)
    assert controlled.qubits == (q0, q1, q2)

def test_controlled_by_with_control_values_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29():
    q0, q1 = cirq.LineQubit.range(2)
    op = _make_op(cirq.X, [q1])
    controlled = op.controlled_by(q0, control_values=[0])
    assert controlled.qubits == (q0, q1)

def test_measurement_key_methods_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.measure(q0, key='m'), [q0])
    assert cirq.is_measurement(op)
    assert cirq.measurement_key_name(op) == 'm'
    assert 'm' in cirq.measurement_key_names(op)

def test_measurement_key_obj_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.measure(q0, key='m'), [q0])
    key_obj = cirq.measurement_key_obj(op)
    assert key_obj.name == 'm'

def test_circuit_diagram_info_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    info = cirq.circuit_diagram_info(op)
    assert info is not None

def test_commutes_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33():
    q0 = cirq.LineQubit(0)
    op1 = _make_op(cirq.X, [q0])
    op2 = _make_op(cirq.X, [q0])
    assert cirq.commutes(op1, op2)

def test_commutes_different_qubits_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = _make_op(cirq.X, [q0])
    op2 = _make_op(cirq.X, [q1])
    assert cirq.commutes(op1, op2)

def test_equal_up_to_global_phase_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35():
    q0 = cirq.LineQubit(0)
    op1 = _make_op(cirq.X, [q0])
    op2 = _make_op(cirq.X, [q0])
    assert cirq.equal_up_to_global_phase(op1, op2)

def test_equal_up_to_global_phase_different_qubits_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = _make_op(cirq.X, [q0])
    op2 = _make_op(cirq.X, [q1])
    assert not cirq.equal_up_to_global_phase(op1, op2)

def test_phase_by_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    phased = cirq.phase_by(op, 0.25, 0)
    assert phased is not None
    assert phased.qubits == (q0,)

def test_qasm_global_phase_warns_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38():
    op = gate_operation.GateOperation(cirq.GlobalPhaseGate(1j), [])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        result = op._qasm_(cirq.QasmArgs())
        assert result == ''
        assert len(w) == 1

def test_trace_distance_bound_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    bound = cirq.trace_distance_bound(op)
    assert bound >= 0

def test_pauli_expansion_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    expansion = cirq.pauli_expansion(op)
    assert expansion is not NotImplemented

def test_has_mixture_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    assert cirq.has_mixture(op)

def test_mixture_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    mixture = cirq.mixture(op)
    assert mixture is not None

def test_has_kraus_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    assert cirq.has_kraus(op)

def test_kraus_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    kraus = cirq.kraus(op)
    assert kraus is not None

def test_decompose_into_clifford_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45():
    q0 = cirq.LineQubit(0)
    op = _make_op(cirq.X, [q0])
    result = op._decompose_into_clifford_()
    assert result is not NotImplemented

def test_group_interchangeable_qubits_non_interchangeable_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46():
    q0, q1 = cirq.LineQubit.range(2)
    op = _make_op(cirq.CNOT, [q0, q1])
    groups = op._group_interchangeable_qubits()
    assert groups == (q0, q1)

def test_group_interchangeable_qubits_interchangeable_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47():
    q0, q1 = cirq.LineQubit.range(2)
    op = _make_op(cirq.CZ, [q0, q1])
    groups = op._group_interchangeable_qubits()
    assert len(groups) == 1
    assert groups[0][1] == frozenset([q0, q1])
import warnings
from unittest import mock
import numpy as np
import pytest
import cirq
from cirq.ops import gate_operation

def test_gate_operation_init_validates_args_s1_1_s0_48_s0_48_s0_48_s0_48_s0_48():
    gate = cirq.X
    qubits = [cirq.LineQubit(0)]
    op = gate_operation.GateOperation(gate, qubits)
    assert op.gate is gate
    assert op.qubits == tuple(qubits)

def test_gate_operation_init_raises_on_wrong_qubit_count_s1_2_s0_49_s0_49_s0_49_s0_49_s0_49():
    with pytest.raises(ValueError):
        gate_operation.GateOperation(cirq.CNOT, [cirq.LineQubit(0)])

def test_gate_operation_init_raises_on_wrong_qid_shape_s1_3_s0_50_s0_50_s0_50_s0_50_s0_50():
    q0 = cirq.LineQid(0, dimension=3)
    with pytest.raises(ValueError):
        gate_operation.GateOperation(cirq.X, [q0])

def test_gate_operation_with_qubits_returns_new_operation_s1_4_s0_51_s0_51_s0_51_s0_51_s0_51():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q0)
    new_op = op.with_qubits(q1)
    assert new_op.qubits == (q1,)
    assert op.qubits == (q0,)

def test_gate_operation_with_gate_same_gate_returns_self_s1_5_s0_52_s0_52_s0_52_s0_52_s0_52():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    assert op.with_gate(cirq.X) is op

def test_gate_operation_with_gate_different_gate_s1_6_s0_53_s0_53_s0_53_s0_53_s0_53():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    new_op = op.with_gate(cirq.Y)
    assert new_op.gate is cirq.Y
    assert new_op.qubits == (q0,)

def test_gate_operation_with_measurement_key_mapping_not_implemented_s1_7_s0_54_s0_54_s0_54_s0_54_s0_54():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = op._with_measurement_key_mapping_({'a': 'b'})
    assert result is NotImplemented

def test_gate_operation_with_measurement_key_mapping_same_gate_returns_self_s1_8_s0_55_s0_55_s0_55_s0_55_s0_55():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    with mock.patch.object(cirq.protocols, 'with_measurement_key_mapping', return_value=cirq.X):
        result = op._with_measurement_key_mapping_({'a': 'b'})
    assert result is op

def test_gate_operation_with_key_path_not_implemented_s1_9_s0_56_s0_56_s0_56_s0_56_s0_56():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    assert op._with_key_path_(('a',)) is NotImplemented

def test_gate_operation_with_key_path_same_gate_returns_self_s1_10_s0_57_s0_57_s0_57_s0_57_s0_57():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    with mock.patch.object(cirq.protocols, 'with_key_path', return_value=cirq.X):
        assert op._with_key_path_(('a',)) is op

def test_gate_operation_with_key_path_prefix_not_implemented_s1_11_s0_58_s0_58_s0_58_s0_58_s0_58():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    assert op._with_key_path_prefix_(('a',)) is NotImplemented

def test_gate_operation_with_key_path_prefix_same_gate_returns_self_s1_12_s0_59_s0_59_s0_59_s0_59_s0_59():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    with mock.patch.object(cirq.protocols, 'with_key_path_prefix', return_value=cirq.X):
        assert op._with_key_path_prefix_(('a',)) is op

def test_gate_operation_with_rescoped_keys_same_gate_returns_self_s1_13_s0_60_s0_60_s0_60_s0_60_s0_60():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    with mock.patch.object(cirq.protocols, 'with_rescoped_keys', return_value=cirq.X):
        assert op._with_rescoped_keys_(('a',), frozenset()) is op

def test_gate_operation_repr_uses_op_repr_s1_14_s0_61_s0_61_s0_61_s0_61_s0_61():
    q0 = cirq.LineQubit(0)

    class CustomGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _op_repr_(self, qubits):
            return f'CUSTOM({qubits[0]})'
    op = gate_operation.GateOperation(CustomGate(), [q0])
    assert repr(op) == f'CUSTOM({q0})'

def test_gate_operation_repr_falls_back_when_op_repr_returns_not_implemented_s1_15_s0_62_s0_62_s0_62_s0_62_s0_62():
    q0 = cirq.LineQubit(0)

    class CustomGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _op_repr_(self, qubits):
            return NotImplemented
    op = gate_operation.GateOperation(CustomGate(), [q0])
    r = repr(op)
    assert 'GateOperation' in r or 'on' in r or '(' in r

def test_gate_operation_str_no_qubits_s1_16_s0_63_s0_63_s0_63_s0_63_s0_63():

    class ZeroQubitGate(cirq.Gate):

        def _num_qubits_(self):
            return 0

        def __str__(self):
            return 'ZERO'
    op = gate_operation.GateOperation(ZeroQubitGate(), [])
    assert str(op) == 'ZERO'

def test_gate_operation_str_with_qubits_s1_17_s0_64_s0_64_s0_64_s0_64_s0_64():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    assert str(op) == f'X({q0})'

def test_gate_operation_group_interchangeable_qubits_non_interchangeable_s1_18_s0_65_s0_65_s0_65_s0_65_s0_65():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CNOT(q0, q1)
    assert op._group_interchangeable_qubits() == (q0, q1)

def test_gate_operation_group_interchangeable_qubits_interchangeable_s1_19_s0_66_s0_66_s0_66_s0_66_s0_66():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.SWAP(q0, q1)
    groups = op._group_interchangeable_qubits()
    assert len(groups) == 1
    assert groups[0][1] == frozenset([q0, q1])

def test_gate_operation_value_equality_s1_20_s0_67_s0_67_s0_67_s0_67_s0_67():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.SWAP(q0, q1)
    op2 = cirq.SWAP(q1, q0)
    assert op1 == op2

def test_gate_operation_qid_shape_and_num_qubits_s1_21_s0_68_s0_68_s0_68_s0_68_s0_68():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CNOT(q0, q1)
    assert op._qid_shape_() == (2, 2)
    assert op._num_qubits_() == 2

def test_gate_operation_decompose_with_context_s1_22_s0_69_s0_69_s0_69_s0_69_s0_69():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    ctx = cirq.DecompositionContext(cirq.QubitOrder.DEFAULT)
    result = op._decompose_with_context_(context=ctx)
    assert result is None

def test_gate_operation_pauli_expansion_not_implemented_s1_23_s0_70_s0_70_s0_70_s0_70_s0_70():
    q0 = cirq.LineQubit(0)

    class NoPauliGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoPauliGate(), [q0])
    assert op._pauli_expansion_() is NotImplemented

def test_gate_operation_apply_unitary_not_implemented_s1_24_s0_71_s0_71_s0_71_s0_71_s0_71():
    q0 = cirq.LineQubit(0)

    class NoUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoUnitaryGate(), [q0])
    args = mock.MagicMock()
    assert op._apply_unitary_(args) is NotImplemented

def test_gate_operation_has_unitary_not_implemented_s1_25_s0_72_s0_72_s0_72_s0_72_s0_72():
    q0 = cirq.LineQubit(0)

    class NoUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoUnitaryGate(), [q0])
    assert op._has_unitary_() is NotImplemented

def test_gate_operation_unitary_not_implemented_s1_26_s0_73_s0_73_s0_73_s0_73_s0_73():
    q0 = cirq.LineQubit(0)

    class NoUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoUnitaryGate(), [q0])
    assert op._unitary_() is NotImplemented

def test_gate_operation_commutes_falls_back_to_super_s1_27_s0_74_s0_74_s0_74_s0_74_s0_74():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    other = cirq.Y(q0)
    result = op._commutes_(other)
    assert result is False

def test_gate_operation_has_mixture_not_implemented_s1_28_s0_75_s0_75_s0_75_s0_75_s0_75():
    q0 = cirq.LineQubit(0)

    class NoMixtureGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoMixtureGate(), [q0])
    assert op._has_mixture_() is NotImplemented

def test_gate_operation_mixture_not_implemented_s1_29_s0_76_s0_76_s0_76_s0_76_s0_76():
    q0 = cirq.LineQubit(0)

    class NoMixtureGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoMixtureGate(), [q0])
    assert op._mixture_() is NotImplemented

def test_gate_operation_apply_channel_not_implemented_s1_30_s0_77_s0_77_s0_77_s0_77_s0_77():
    q0 = cirq.LineQubit(0)

    class NoChannelGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoChannelGate(), [q0])
    args = mock.MagicMock()
    assert op._apply_channel_(args) is NotImplemented

def test_gate_operation_has_kraus_not_implemented_s1_31_s0_78_s0_78_s0_78_s0_78_s0_78():
    q0 = cirq.LineQubit(0)

    class NoKrausGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoKrausGate(), [q0])
    assert op._has_kraus_() is NotImplemented

def test_gate_operation_kraus_not_implemented_s1_32_s0_79_s0_79_s0_79_s0_79_s0_79():
    q0 = cirq.LineQubit(0)

    class NoKrausGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoKrausGate(), [q0])
    assert op._kraus_() is NotImplemented

def test_gate_operation_is_measurement_not_implemented_s1_33_s0_80_s0_80_s0_80_s0_80_s0_80():
    q0 = cirq.LineQubit(0)

    class NoMeasureGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoMeasureGate(), [q0])
    assert op._is_measurement_() is NotImplemented

def test_gate_operation_measurement_key_name_not_implemented_s1_34_s0_81_s0_81_s0_81_s0_81_s0_81():
    q0 = cirq.LineQubit(0)

    class NoMeasureGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoMeasureGate(), [q0])
    assert op._measurement_key_name_() is NotImplemented

def test_gate_operation_measurement_key_names_not_implemented_s1_35_s0_82_s0_82_s0_82_s0_82_s0_82():
    q0 = cirq.LineQubit(0)

    class NoMeasureGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoMeasureGate(), [q0])
    assert op._measurement_key_names_() is NotImplemented

def test_gate_operation_measurement_key_obj_not_implemented_s1_36_s0_83_s0_83_s0_83_s0_83_s0_83():
    q0 = cirq.LineQubit(0)

    class NoMeasureGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoMeasureGate(), [q0])
    assert op._measurement_key_obj_() is NotImplemented

def test_gate_operation_measurement_key_objs_not_implemented_s1_37_s0_84_s0_84_s0_84_s0_84_s0_84():
    q0 = cirq.LineQubit(0)

    class NoMeasureGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoMeasureGate(), [q0])
    assert op._measurement_key_objs_() is NotImplemented

def test_gate_operation_act_on_not_implemented_s1_38_s0_85_s0_85_s0_85_s0_85_s0_85():
    q0 = cirq.LineQubit(0)

    class NoActGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoActGate(), [q0])
    assert op._act_on_(mock.MagicMock()) is NotImplemented

def test_gate_operation_is_parameterized_not_implemented_s1_39_s0_86_s0_86_s0_86_s0_86_s0_86():
    q0 = cirq.LineQubit(0)

    class NoParamGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoParamGate(), [q0])
    assert op._is_parameterized_() is NotImplemented

def test_gate_operation_parameter_names_not_implemented_s1_40_s0_87_s0_87_s0_87_s0_87_s0_87():
    q0 = cirq.LineQubit(0)

    class NoParamGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoParamGate(), [q0])
    assert op._parameter_names_() is NotImplemented

def test_gate_operation_resolve_parameters_s1_41_s0_88_s0_88_s0_88_s0_88_s0_88():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0) ** 0.5
    resolved = op._resolve_parameters_(cirq.ParamResolver({}), recursive=True)
    assert resolved == op

def test_gate_operation_circuit_diagram_info_s1_42_s0_89_s0_89_s0_89_s0_89_s0_89():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    args = cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT
    info = op._circuit_diagram_info_(args)
    assert info is not NotImplemented

def test_gate_operation_decompose_into_clifford_not_implemented_s1_43_s0_90_s0_90_s0_90_s0_90_s0_90():
    q0 = cirq.LineQubit(0)

    class NoCliffordGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoCliffordGate(), [q0])
    assert op._decompose_into_clifford_() is NotImplemented

def test_gate_operation_trace_distance_bound_not_implemented_s1_44_s0_91_s0_91_s0_91_s0_91_s0_91():
    q0 = cirq.LineQubit(0)

    class NoTraceGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoTraceGate(), [q0])
    assert op._trace_distance_bound_() is NotImplemented

def test_gate_operation_phase_by_not_implemented_s1_45_s0_92_s0_92_s0_92_s0_92_s0_92():
    q0 = cirq.LineQubit(0)

    class NoPhaseGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoPhaseGate(), [q0])
    assert op._phase_by_(0.5, 0) is NotImplemented

def test_gate_operation_phase_by_returns_new_operation_s1_46_s0_93_s0_93_s0_93_s0_93_s0_93():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    phased = op._phase_by_(0.5, 0)
    assert isinstance(phased, gate_operation.GateOperation)
    assert phased.qubits == (q0,)

def test_gate_operation_pow_not_implemented_s1_47_s0_94_s0_94_s0_94_s0_94_s0_94():
    q0 = cirq.LineQubit(0)

    class NoPowGate(cirq.Gate):

        def _num_qubits_(self):
            return 1
    op = gate_operation.GateOperation(NoPowGate(), [q0])
    assert op.__pow__(2) is NotImplemented

def test_gate_operation_pow_returns_new_operation_s1_48_s0_95_s0_95_s0_95_s0_95_s0_95():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    squared = op ** 2
    assert squared == cirq.X(q0) ** 2
    assert squared.gate == cirq.X ** 2

def test_gate_operation_mul_with_qubits_s1_49_s0_96_s0_96_s0_96_s0_96_s0_96():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = op * 1j
    assert result is not NotImplemented

def test_gate_operation_mul_falls_back_to_rmul_s1_50_s0_97_s0_97_s0_97_s0_97_s0_97():
    q0 = cirq.LineQubit(0)
    op1 = cirq.X(q0)
    op2 = cirq.Y(q0)
    result = op1 * op2
    assert result is not NotImplemented

def test_gate_operation_rmul_s1_51_s0_98_s0_98_s0_98_s0_98_s0_98():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = 1j * op
    assert result is not NotImplemented

def test_gate_operation_add_with_operation_s1_52_s0_99_s0_99_s0_99_s0_99_s0_99():
    q0 = cirq.LineQubit(0)
    op1 = cirq.X(q0)
    op2 = cirq.Y(q0)
    result = op1 + op2
    assert result is not NotImplemented

def test_gate_operation_add_with_number_s1_53_s0_100_s0_100_s0_100_s0_100_s0_100():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = op + 1
    assert result is not NotImplemented

def test_gate_operation_add_with_invalid_type_returns_not_implemented_s1_54_s0_101_s0_101_s0_101_s0_101_s0_101():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    assert op.__add__('invalid') is NotImplemented

def test_gate_operation_radd_s1_55_s0_102_s0_102_s0_102_s0_102_s0_102():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = 1 + op
    assert result is not NotImplemented

def test_gate_operation_sub_with_operation_s1_56_s0_103_s0_103_s0_103_s0_103_s0_103():
    q0 = cirq.LineQubit(0)
    op1 = cirq.X(q0)
    op2 = cirq.Y(q0)
    result = op1 - op2
    assert result is not NotImplemented

def test_gate_operation_sub_with_invalid_type_returns_not_implemented_s1_57_s0_104_s0_104_s0_104_s0_104_s0_104():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    assert op.__sub__('invalid') is NotImplemented

def test_gate_operation_rsub_s1_58_s0_105_s0_105_s0_105_s0_105_s0_105():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = 1 - op
    assert result is not NotImplemented

def test_gate_operation_neg_s1_59_s0_106_s0_106_s0_106_s0_106_s0_106():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = -op
    assert result is not NotImplemented

def test_gate_operation_qasm_global_phase_warns_s1_60_s0_107_s0_107_s0_107_s0_107_s0_107():
    op = cirq.GlobalPhaseGate(1j).on()
    args = cirq.QasmArgs()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        result = op._qasm_(args)
    assert result == ''
    assert len(w) == 1
    assert 'global phase' in str(w[0].message).lower()

def test_gate_operation_equal_up_to_global_phase_not_implemented_for_other_type_s1_61_s0_108_s0_108_s0_108_s0_108_s0_108():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    assert op._equal_up_to_global_phase_('not an op') is NotImplemented

def test_gate_operation_equal_up_to_global_phase_different_qubits_s1_62_s0_109_s0_109_s0_109_s0_109_s0_109():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.X(q0)
    op2 = cirq.X(q1)
    assert op1._equal_up_to_global_phase_(op2) is False

def test_gate_operation_equal_up_to_global_phase_same_s1_63_s0_110_s0_110_s0_110_s0_110_s0_110():
    q0 = cirq.LineQubit(0)
    op1 = cirq.X(q0)
    op2 = cirq.X(q0)
    assert op1._equal_up_to_global_phase_(op2) is True

def test_gate_operation_controlled_by_no_controls_returns_self_s1_64_s0_111_s0_111_s0_111_s0_111_s0_111():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    assert op.controlled_by() is op

def test_gate_operation_controlled_by_with_controls_s1_65_s0_112_s0_112_s0_112_s0_112_s0_112():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1)
    controlled = op.controlled_by(q0)
    assert controlled.qubits == (q0, q1)

def test_gate_operation_controlled_by_with_control_values_s1_66_s0_113_s0_113_s0_113_s0_113_s0_113():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1)
    controlled = op.controlled_by(q0, control_values=[0])
    assert controlled.qubits == (q0, q1)

def test_gate_operation_controlled_by_qutrit_control_s1_67_s0_114_s0_114_s0_114_s0_114_s0_114():
    q0 = cirq.LineQid(0, dimension=3)
    q1 = cirq.LineQubit(1)
    op = cirq.X(q1)
    controlled = op.controlled_by(q0)
    assert controlled.qubits == (q0, q1)
import cirq

def test_gate_operation_pow_uses_positive_exponent_s1_1_s0_115_s0_115_s0_115_s0_115():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = op ** 1.5
    expected_gate = cirq.X ** 1.5
    mutated_gate = cirq.X ** (-1.5)
    assert result.gate == expected_gate
    assert result.gate != mutated_gate
import cirq
import pytest

def test_gate_operation_init_validates_qubits_in_original_order_s1_1_s0_116_s0_116_s0_116():

    class OrderSensitiveGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def validate_args(self, qubits):
            if len(qubits) != 2:
                raise ValueError('Expected 2 qubits')
            if not isinstance(qubits[0], cirq.LineQubit):
                raise ValueError('First qubit must be a LineQubit')
            if not isinstance(qubits[1], cirq.GridQubit):
                raise ValueError('Second qubit must be a GridQubit')

        def _unitary_(self):
            return None
    line_q = cirq.LineQubit(0)
    grid_q = cirq.GridQubit(0, 0)
    op = cirq.GateOperation(OrderSensitiveGate(), [line_q, grid_q])
    assert op.qubits == (line_q, grid_q)
import cirq

def test_gate_operation_mul_falls_back_to_rmul_for_gate_operation_s1_1_s0_117_s0_117():
    q0 = cirq.LineQubit(0)

    class LeftGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _mul_with_qubits(self, qubits, other):
            return NotImplemented

    class RightGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _rmul_with_qubits(self, qubits, other):
            return 'rmul-called'
    left_op = cirq.GateOperation(LeftGate(), [q0])
    right_op = cirq.GateOperation(RightGate(), [q0])
    result = left_op * right_op
    assert result == 'rmul-called'
import cirq
import pytest

def test_gate_operation_sub_with_number_s1_1_s0_118():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = op - 1
    expected = 1 * op - 1
    assert result == expected
    assert result != 1 * op + 1

def test_gate_operation_sub_with_operation_s1_2_s0_119():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.X(q0)
    op2 = cirq.Y(q1)
    result = op1 - op2
    expected = 1 * op1 - op2
    assert result == expected
    assert result != 1 * op1 + op2

# === Segment 1 ===
import cirq

def test_group_interchangeable_qubits_includes_singleton_groups_s1_1():

    class MixedInterchangeableGate(cirq.Gate, cirq.InterchangeableQubitsGate):

        def _num_qubits_(self):
            return 3

        def qubit_index_to_equivalence_group_key(self, index):
            return 0 if index in (0, 1) else 1
    q0, q1, q2 = cirq.LineQubit.range(3)
    op = cirq.GateOperation(MixedInterchangeableGate(), [q0, q1, q2])
    result = op._group_interchangeable_qubits()
    assert result == ((0, frozenset({q0, q1})), (1, frozenset({q2})))
