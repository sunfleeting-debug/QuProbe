# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.ops.gate_operation import GateOperation

def test_gate_operation_validate_args_rejects_wrong_arity_s0_1():
    q0, q1 = cirq.LineQubit.range(2)
    with pytest.raises(ValueError):
        GateOperation(cirq.X, [q0, q1])
    with pytest.raises(ValueError):
        GateOperation(cirq.CNOT, [q0])

def test_with_qubits_and_with_gate_s0_2():
    q0, q1, q2 = cirq.LineQubit.range(3)
    op = cirq.X(q0)
    op2 = op.with_qubits(q1)
    assert op2.qubits == (q1,)
    assert op2.gate == cirq.X
    op3 = op.with_gate(cirq.Y)
    assert op3.gate == cirq.Y
    assert op3.qubits == (q0,)
    assert op.with_gate(cirq.X) is op

def test_value_equality_and_hash_s0_3():
    q0, q1 = cirq.LineQubit.range(2)
    a = cirq.X(q0)
    b = cirq.X(q0)
    c = cirq.X(q1)
    assert a == b
    assert hash(a) == hash(b)
    assert a != c
    assert a != cirq.Y(q0)

def test_value_equality_interchangeable_qubits_s0_4():
    q0, q1 = cirq.LineQubit.range(2)
    a = cirq.CNOT(q0, q1)
    b = cirq.CNOT(q1, q0)
    assert a != b
    c = cirq.CZ(q0, q1)
    d = cirq.CZ(q1, q0)
    assert c == d
    assert hash(c) == hash(d)

def test_repr_and_str_s0_5():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q0)
    r = repr(op)
    assert 'X' in r
    s = str(op)
    assert 'X' in s
    op2 = cirq.CNOT(q0, q1)
    assert 'CNOT' in repr(op2)
    assert 'CNOT' in str(op2)

def test_has_unitary_s0_6():
    q0 = cirq.LineQubit(0)
    assert cirq.has_unitary(cirq.X(q0))
    assert not cirq.has_unitary(cirq.measure(q0))

def test_pauli_expansion_s0_7():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    expansion = cirq.pauli_expansion(op)
    assert expansion['X'] == 1
    assert expansion['I'] == 0

def test_measurement_protocols_s0_8():
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0, key='m')
    assert cirq.is_measurement(op)
    assert cirq.measurement_key_name(op) == 'm'
    assert cirq.measurement_key_names(op) == frozenset(['m'])

def test_pow_s0_9():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    op2 = op ** 2
    np.testing.assert_allclose(cirq.unitary(op2), np.eye(2), atol=1e-08)
    op_half = op ** 0.5
    np.testing.assert_allclose(cirq.unitary(op_half), cirq.unitary(cirq.XPowGate(exponent=0.5)), atol=1e-08)

def test_controlled_by_s0_10():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q0)
    controlled = op.controlled_by(q1)
    assert controlled.qubits == (q1, q0)
    np.testing.assert_allclose(cirq.unitary(controlled), cirq.unitary(cirq.CNOT(q1, q0)), atol=1e-08)
    assert op.controlled_by() is op

def test_controlled_by_with_control_values_s0_11():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q0)
    controlled = op.controlled_by(q1, control_values=[0])
    u = cirq.unitary(controlled)
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 1] = 1
    expected[1, 0] = 1
    expected[2, 2] = 1
    expected[3, 3] = 1
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_equal_up_to_global_phase_s0_12():
    q0 = cirq.LineQubit(0)
    op1 = cirq.X(q0)
    op2 = cirq.X(q0)
    assert cirq.equal_up_to_global_phase(op1, op2)
    op3 = cirq.Y(q0)
    assert not cirq.equal_up_to_global_phase(op1, op3)
    q1 = cirq.LineQubit(1)
    op4 = cirq.X(q1)
    assert not cirq.equal_up_to_global_phase(op1, op4)

def test_decompose_s0_13():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CNOT(q0, q1)
    decomposed = cirq.decompose_once(op)
    assert decomposed is not None

def test_circuit_diagram_info_s0_14():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CNOT(q0, q1)
    info = cirq.circuit_diagram_info(op)
    assert info.wire_symbols == ('@', 'X')

def test_json_roundtrip_s0_15():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CNOT(q0, q1)
    d = cirq.to_json(op)
    restored = cirq.read_json(json_text=d)
    assert restored == op

def test_measurement_key_mapping_s0_16():
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0, key='m')
    mapped = cirq.with_measurement_key_mapping(op, {'m': 'n'})
    assert cirq.measurement_key_name(mapped) == 'n'

def test_phase_by_s0_17():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    phased = cirq.phase_by(op, 0.25, 0)
    assert cirq.equal_up_to_global_phase(phased, cirq.Y(q0))

def test_trace_distance_bound_s0_18():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    bound = cirq.trace_distance_bound(op)
    assert bound > 0

def test_group_interchangeable_qubits_s0_19():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CZ(q0, q1)
    groups = op._group_interchangeable_qubits()
    assert len(groups) == 1
    assert groups[0][1] == frozenset([q0, q1])
    op2 = cirq.CNOT(q0, q1)
    groups2 = op2._group_interchangeable_qubits()
    assert groups2 == (q0, q1)

def test_operation_equality_with_different_gate_types_s0_20():
    q0 = cirq.LineQubit(0)
    op1 = cirq.X(q0)
    op2 = cirq.Y(q0)
    assert op1 != op2
    assert not op1 == op2

def test_operation_equality_with_non_operation_s0_21():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    assert op != 'not an operation'
    assert op != 42

def test_operation_hash_consistency_s0_22():
    q0, q1 = cirq.LineQubit.range(2)
    ops = [cirq.X(q0), cirq.Y(q0), cirq.CNOT(q0, q1), cirq.CZ(q0, q1)]
    for op in ops:
        assert hash(op) == hash(op)
        if op == op:
            assert hash(op) == hash(op)

def test_operation_with_qubits_preserves_gate_s0_23():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q0)
    new_op = op.with_qubits(q1)
    assert new_op.gate == op.gate
    assert new_op.qubits == (q1,)

def test_operation_with_gate_preserves_qubits_s0_24():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    new_op = op.with_gate(cirq.Y)
    assert new_op.gate == cirq.Y
    assert new_op.qubits == (q0,)

def test_operation_neg_s0_25():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = -op
    np.testing.assert_allclose(cirq.unitary(result), -cirq.unitary(op), atol=1e-08)

def test_operation_equality_not_approximate_s0_26():
    q0 = cirq.LineQubit(0)
    op1 = cirq.XPowGate(exponent=0.5)(q0)
    op2 = cirq.XPowGate(exponent=0.6)(q0)
    assert op1 != op2

def test_operation_repr_with_op_repr_s0_27():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    r = repr(op)
    assert 'X' in r

def test_operation_qid_shape_s0_28():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    assert op._qid_shape_() == (2,)
    q = cirq.LineQid(0, dimension=3)
    op2 = cirq.XPowGate(dimension=3)(q)
    assert op2._qid_shape_() == (3,)

def test_operation_num_qubits_s0_29():
    q0, q1, q2 = cirq.LineQubit.range(3)
    op = cirq.CCNOT(q0, q1, q2)
    assert op._num_qubits_() == 3

def test_operation_decompose_with_context_s0_30():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CNOT(q0, q1)
    context = cirq.DecompositionContext(qubit_manager=cirq.GreedyQubitManager(prefix='anc'))
    decomposed = op._decompose_with_context_(context=context)
    assert decomposed is not None

def test_operation_pauli_expansion_not_implemented_s0_31():
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0)
    result = op._pauli_expansion_()
    assert result is NotImplemented

def test_operation_apply_unitary_not_implemented_s0_32():
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0)
    result = op._apply_unitary_(None)
    assert result is NotImplemented

def test_operation_unitary_not_implemented_s0_33():
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0)
    result = op._unitary_()
    assert result is NotImplemented

def test_operation_has_mixture_not_implemented_s0_34():
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0)
    result = op._has_mixture_()
    assert result is NotImplemented

def test_operation_mixture_not_implemented_s0_35():
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0)
    result = op._mixture_()
    assert result is NotImplemented

def test_operation_is_measurement_not_implemented_s0_36():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = op._is_measurement_()
    assert result is NotImplemented

def test_operation_measurement_key_name_not_implemented_s0_37():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = op._measurement_key_name_()
    assert result is NotImplemented

def test_operation_measurement_key_names_not_implemented_s0_38():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = op._measurement_key_names_()
    assert result is NotImplemented

def test_operation_measurement_key_obj_not_implemented_s0_39():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = op._measurement_key_obj_()
    assert result is NotImplemented

def test_operation_act_on_not_implemented_s0_40():
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0)
    result = op._act_on_(None)
    assert result is NotImplemented

def test_operation_trace_distance_bound_not_implemented_s0_41():
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0)
    result = op._trace_distance_bound_()
    assert result is NotImplemented

def test_operation_phase_by_not_implemented_s0_42():
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0)
    result = op._phase_by_(0.5, 0)
    assert result is NotImplemented

def test_operation_decompose_into_clifford_not_implemented_s0_43():
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0)
    result = op._decompose_into_clifford_()
    assert result is NotImplemented

def test_operation_commutes_not_implemented_s0_44():
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0)
    result = op._commutes_(cirq.X(q0))
    assert result is NotImplemented

def test_operation_with_measurement_key_mapping_not_implemented_s0_45():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = op._with_measurement_key_mapping_({'a': 'b'})
    assert result is NotImplemented

def test_operation_with_key_path_not_implemented_s0_46():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = op._with_key_path_(('a',))
    assert result is NotImplemented

def test_operation_with_key_path_prefix_not_implemented_s0_47():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = op._with_key_path_prefix_(('a',))
    assert result is NotImplemented

def test_operation_equal_up_to_global_phase_not_implemented_s0_48():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = op._equal_up_to_global_phase_('not an operation')
    assert result is NotImplemented

def test_operation_equal_up_to_global_phase_different_qubits_s0_49():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.X(q0)
    op2 = cirq.X(q1)
    result = op1._equal_up_to_global_phase_(op2)
    assert result is False

def test_operation_equal_up_to_global_phase_same_s0_50():
    q0 = cirq.LineQubit(0)
    op1 = cirq.X(q0)
    op2 = cirq.X(q0)
    result = op1._equal_up_to_global_phase_(op2)
    assert result is True

def test_operation_equal_up_to_global_phase_different_gates_s0_51():
    q0 = cirq.LineQubit(0)
    op1 = cirq.X(q0)
    op2 = cirq.Y(q0)
    result = op1._equal_up_to_global_phase_(op2)
    assert result is False

def test_operation_controlled_by_multiple_controls_s0_52():
    q0, q1, q2 = cirq.LineQubit.range(3)
    op = cirq.X(q0)
    controlled = op.controlled_by(q1, q2)
    assert controlled.qubits == (q1, q2, q0)
    u = cirq.unitary(controlled)
    assert u.shape == (8, 8)

def test_operation_controlled_by_control_values_sequence_s0_53():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q0)
    controlled = op.controlled_by(q1, control_values=[1])
    u = cirq.unitary(controlled)
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 0] = 1
    expected[1, 1] = 1
    expected[2, 3] = 1
    expected[3, 2] = 1
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_operation_controlled_by_control_values_collection_s0_54():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q0)
    controlled = op.controlled_by(q1, control_values=[{0, 1}])
    u = cirq.unitary(controlled)
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 1] = 1
    expected[1, 0] = 1
    expected[2, 3] = 1
    expected[3, 2] = 1
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_operation_controlled_by_abstract_control_values_s0_55():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q0)
    control_values = cirq.ProductOfSums([1])
    controlled = op.controlled_by(q1, control_values=control_values)
    u = cirq.unitary(controlled)
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 0] = 1
    expected[1, 1] = 1
    expected[2, 3] = 1
    expected[3, 2] = 1
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_operation_controlled_by_no_controls_s0_56():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    assert op.controlled_by() is op

def test_operation_controlled_by_qutrit_control_s0_57():
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQid(1, dimension=3)
    op = cirq.X(q0)
    controlled = op.controlled_by(q1)
    assert controlled.qubits == (q1, q0)
    u = cirq.unitary(controlled)
    assert u.shape == (6, 6)

def test_operation_equality_with_interchangeable_qubits_different_groups_s0_58():
    q0, q1, q2 = cirq.LineQubit.range(3)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZ(q1, q0)
    assert op1 == op2
    op3 = cirq.CZ(q0, q2)
    assert op1 != op3

def test_operation_equality_with_interchangeable_qubits_same_group_s0_59():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZ(q1, q0)
    assert op1 == op2
    assert hash(op1) == hash(op2)

def test_operation_equality_with_non_interchangeable_qubits_s0_60():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CNOT(q0, q1)
    op2 = cirq.CNOT(q1, q0)
    assert op1 != op2

def test_operation_equality_with_different_gate_types_same_qubits_s0_61():
    q0 = cirq.LineQubit(0)
    op1 = cirq.X(q0)
    op2 = cirq.Y(q0)
    assert op1 != op2

def test_operation_equality_with_different_qubits_same_gate_s0_62():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.X(q0)
    op2 = cirq.X(q1)
    assert op1 != op2

def test_operation_equality_with_same_gate_and_qubits_s0_63():
    q0 = cirq.LineQubit(0)
    op1 = cirq.X(q0)
    op2 = cirq.X(q0)
    assert op1 == op2

def test_operation_equality_with_non_approximate_gate_s0_64():
    q0 = cirq.LineQubit(0)
    op1 = cirq.XPowGate(exponent=0.5)(q0)
    op2 = cirq.XPowGate(exponent=0.6)(q0)
    assert op1 != op2

def test_operation_equality_with_different_qubit_order_s0_65():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CNOT(q0, q1)
    op2 = cirq.CNOT(q1, q0)
    assert op1 != op2

def test_operation_equality_with_same_qubit_order_s0_66():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CNOT(q0, q1)
    op2 = cirq.CNOT(q0, q1)
    assert op1 == op2

def test_operation_equality_with_interchangeable_qubits_and_different_gates_s0_67():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CNOT(q0, q1)
    assert op1 != op2

def test_operation_equality_with_interchangeable_qubits_and_same_gate_s0_68():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZ(q1, q0)
    assert op1 == op2

def test_operation_equality_with_interchangeable_qubits_and_different_qubits_s0_69():
    q0, q1, q2 = cirq.LineQubit.range(3)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZ(q0, q2)
    assert op1 != op2

def test_operation_equality_with_interchangeable_qubits_and_same_qubits_s0_70():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZ(q0, q1)
    assert op1 == op2

def test_operation_equality_with_interchangeable_qubits_and_different_order_s0_71():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZ(q1, q0)
    assert op1 == op2

def test_operation_equality_with_interchangeable_qubits_and_same_order_s0_72():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZ(q0, q1)
    assert op1 == op2

def test_operation_equality_with_interchangeable_qubits_and_different_gate_types_s0_73():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZPowGate(exponent=1)(q0, q1)
    assert op1 == op2

def test_operation_equality_with_interchangeable_qubits_and_same_gate_types_s0_74():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZ(q0, q1)
    assert op1 == op2

def test_operation_equality_with_interchangeable_qubits_and_different_gate_types_same_qubits_s0_75():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZPowGate(exponent=1)(q0, q1)
    assert op1 == op2

def test_operation_equality_with_interchangeable_qubits_and_same_gate_types_same_qubits_s0_76():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZ(q0, q1)
    assert op1 == op2

def test_operation_equality_with_interchangeable_qubits_and_different_gate_types_different_qubits_s0_77():
    q0, q1, q2 = cirq.LineQubit.range(3)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZPowGate(exponent=1)(q0, q2)
    assert op1 != op2

def test_operation_equality_with_interchangeable_qubits_and_same_gate_types_different_qubits_s0_78():
    q0, q1, q2 = cirq.LineQubit.range(3)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZ(q0, q2)
    assert op1 != op2

def test_operation_equality_with_interchangeable_qubits_and_different_gate_types_same_qubits_different_order_s0_79():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZPowGate(exponent=1)(q1, q0)
    assert op1 == op2

def test_operation_equality_with_interchangeable_qubits_and_same_gate_types_same_qubits_different_order_s0_80():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZ(q1, q0)
    assert op1 == op2

def test_operation_equality_with_interchangeable_qubits_and_different_gate_types_different_qubits_different_order_s0_81():
    q0, q1, q2 = cirq.LineQubit.range(3)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZPowGate(exponent=1)(q2, q0)
    assert op1 != op2

def test_operation_equality_with_interchangeable_qubits_and_same_gate_types_different_qubits_different_order_s0_82():
    q0, q1, q2 = cirq.LineQubit.range(3)
    op1 = cirq.CZ(q0, q1)
    op2 = cirq.CZ(q2, q0)
    assert op1 != op2

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.ops.gate_operation import GateOperation

def test_gate_operation_basic_properties_s1_1():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q0)
    assert isinstance(op, GateOperation)
    assert op.gate == cirq.X
    assert op.qubits == (q0,)
    assert len(op.qubits) == 1
    assert op._qid_shape_() == (2,)
    op2 = cirq.CNOT(q0, q1)
    assert op2.gate == cirq.CNOT
    assert op2.qubits == (q0, q1)
    assert len(op2.qubits) == 2
    assert op2._qid_shape_() == (2, 2)

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.ops.gate_operation import GateOperation

def test_mul_with_qubits_returns_result_s2_1():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op * 2
    assert result is not None

def test_add_with_operation_s2_2():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    other = cirq.Y(q)
    result = op + other
    assert result is not None

def test_add_with_number_s2_3():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op + 3
    assert result is not None

def test_add_with_invalid_type_returns_notimplemented_s2_4():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__add__('not a valid operand')
    assert result is NotImplemented

def test_add_with_list_returns_notimplemented_s2_5():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__add__([1, 2, 3])
    assert result is NotImplemented

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.ops.gate_operation import GateOperation

def test_repr_uses_op_repr_when_available_s3_1():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    r = repr(op)
    assert r == 'cirq.X(cirq.LineQubit(0))'
    assert 'GateOperation' not in r

def test_repr_op_repr_returns_notimplemented_falls_back_s3_2():

    class MyGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _op_repr_(self, qubits):
            return NotImplemented

        def _unitary_(self):
            return np.eye(2)
    q = cirq.LineQubit(0)
    op = GateOperation(MyGate(), [q])
    r = repr(op)
    assert r.endswith('.on(cirq.LineQubit(0))')

def test_repr_op_repr_returns_none_falls_back_s3_3():

    class MyGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _op_repr_(self, qubits):
            return None

        def _unitary_(self):
            return np.eye(2)
    q = cirq.LineQubit(0)
    op = GateOperation(MyGate(), [q])
    r = repr(op)
    assert r.endswith('.on(cirq.LineQubit(0))')

def test_repr_abbreviated_call_form_s3_4():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    r = repr(op)
    assert r == 'cirq.X(cirq.LineQubit(0))'
    assert eval(r, {'cirq': cirq}) == op

def test_repr_on_form_when_call_not_equal_s3_5():

    class MyGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _unitary_(self):
            return np.eye(2)

        def __repr__(self):
            return 'MyGate'

        def __eq__(self, other):
            return isinstance(other, MyGate)

        def __hash__(self):
            return hash(MyGate)
    q = cirq.LineQubit(0)
    op = GateOperation(MyGate(), [q])
    r = repr(op)
    assert r == 'MyGate(cirq.LineQubit(0))'

def test_mul_with_qubits_returns_result_s3_6():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op * 2
    assert result is not None

def test_add_with_operation_s3_7():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    other = cirq.Y(q)
    result = op + other
    assert result is not None

def test_add_with_number_s3_8():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op + 3
    assert result is not None

def test_add_with_invalid_type_returns_notimplemented_s3_9():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__add__('not a valid operand')
    assert result is NotImplemented

def test_add_with_list_returns_notimplemented_s3_10():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__add__([1, 2, 3])
    assert result is NotImplemented

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.ops.gate_operation import GateOperation

def test_mul_with_qubits_returns_result_s4_1():
    q = cirq.LineQubit.range(2)
    op = cirq.X(q[0])
    result = op * 2
    assert result is not NotImplemented
    assert not isinstance(result, GateOperation)

def test_mul_notimplemented_same_type_falls_back_to_rmul_s4_2():

    class NoMulGate(cirq.Gate):

        def num_qubits(self):
            return 1

        def _mul_with_qubits(self, qubits, other):
            return NotImplemented

        def _rmul_with_qubits(self, qubits, other):
            return 'rmul_result'
    q = cirq.LineQubit(0)
    op1 = GateOperation(NoMulGate(), [q])
    op2 = GateOperation(NoMulGate(), [q])
    result = op1 * op2
    assert result == 'rmul_result'

def test_sub_with_operation_s4_3():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op - op
    assert result is not NotImplemented

def test_sub_with_number_s4_4():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op - 1
    assert result is not NotImplemented

def test_sub_with_invalid_type_returns_notimplemented_s4_5():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__sub__('not_a_number_or_op')
    assert result is NotImplemented

def test_repr_uses_op_repr_when_available_s4_6():

    class ReprGate(cirq.Gate):

        def num_qubits(self):
            return 1

        def _op_repr_(self, qubits):
            return 'CUSTOM_REPR'
    q = cirq.LineQubit(0)
    op = GateOperation(ReprGate(), [q])
    assert repr(op) == 'CUSTOM_REPR'

def test_repr_falls_back_when_op_repr_returns_notimplemented_s4_7():

    class ReprGate(cirq.Gate):

        def num_qubits(self):
            return 1

        def _op_repr_(self, qubits):
            return NotImplemented
    q = cirq.LineQubit(0)
    op = GateOperation(ReprGate(), [q])
    r = repr(op)
    assert 'CUSTOM_REPR' not in r
    assert 'GateOperation' in r or 'ReprGate' in r

def test_repr_falls_back_when_op_repr_returns_none_s4_8():

    class ReprGate(cirq.Gate):

        def num_qubits(self):
            return 1

        def _op_repr_(self, qubits):
            return None
    q = cirq.LineQubit(0)
    op = GateOperation(ReprGate(), [q])
    r = repr(op)
    assert 'GateOperation' in r or 'ReprGate' in r

def test_repr_abbreviated_call_form_s4_9():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    r = repr(op)
    assert 'GateOperation' not in r

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.ops.gate_operation import GateOperation

def test_mul_with_qubits_returns_result_s5_1():
    q = cirq.LineQubit.range(2)
    op = cirq.X(q[0])
    result = op * 2
    assert result is not NotImplemented
    assert not isinstance(result, GateOperation)

def test_mul_notimplemented_same_type_falls_back_to_rmul_s5_2():

    class NoMulGate(cirq.Gate):

        def num_qubits(self):
            return 1

        def _mul_with_qubits(self, qubits, other):
            return NotImplemented

        def _rmul_with_qubits(self, qubits, other):
            return 'rmul_result'
    q = cirq.LineQubit(0)
    op1 = GateOperation(NoMulGate(), [q])
    op2 = GateOperation(NoMulGate(), [q])
    result = op1 * op2
    assert result == 'rmul_result'

def test_mul_notimplemented_non_gate_operation_returns_notimplemented_s5_3():

    class NoMulGate(cirq.Gate):

        def num_qubits(self):
            return 1

        def _mul_with_qubits(self, qubits, other):
            return NotImplemented
    q = cirq.LineQubit(0)
    op = GateOperation(NoMulGate(), [q])
    result = op.__mul__(5)
    assert result is NotImplemented

def test_sub_with_operation_s5_4():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op - op
    assert result is not NotImplemented

def test_sub_with_number_s5_5():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op - 1
    assert result is not NotImplemented

def test_sub_with_invalid_type_returns_notimplemented_s5_6():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__sub__('not_a_number_or_op')
    assert result is NotImplemented

def test_repr_uses_op_repr_when_available_s5_7():

    class ReprGate(cirq.Gate):

        def num_qubits(self):
            return 1

        def _op_repr_(self, qubits):
            return 'CUSTOM_REPR'
    q = cirq.LineQubit(0)
    op = GateOperation(ReprGate(), [q])
    assert repr(op) == 'CUSTOM_REPR'

def test_repr_falls_back_when_op_repr_returns_notimplemented_s5_8():

    class ReprGate(cirq.Gate):

        def num_qubits(self):
            return 1

        def _op_repr_(self, qubits):
            return NotImplemented
    q = cirq.LineQubit(0)
    op = GateOperation(ReprGate(), [q])
    r = repr(op)
    assert 'CUSTOM_REPR' not in r
    assert 'GateOperation' in r or 'ReprGate' in r

def test_repr_falls_back_when_op_repr_returns_none_s5_9():

    class ReprGate(cirq.Gate):

        def num_qubits(self):
            return 1

        def _op_repr_(self, qubits):
            return None
    q = cirq.LineQubit(0)
    op = GateOperation(ReprGate(), [q])
    r = repr(op)
    assert 'GateOperation' in r or 'ReprGate' in r

def test_repr_abbreviated_call_form_s5_10():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    r = repr(op)
    assert 'GateOperation' not in r

def test_repr_full_form_when_not_abbreviatable_s5_11():

    class WeirdGate(cirq.Gate):

        def num_qubits(self):
            return 1

        def __repr__(self):
            return 'Weird Gate!'

        def _op_repr_(self, qubits):
            return NotImplemented
    q = cirq.LineQubit(0)
    op = GateOperation(WeirdGate(), [q])
    r = repr(op)
    assert 'Weird Gate!' in r
    assert 'cirq.LineQubit(0)' in r

# === Segment 6 ===
import numpy as np
import pytest
import cirq
from cirq.ops.gate_operation import GateOperation

def test_with_qubits_returns_new_operation_on_new_qubits_s6_1():
    q0, q1, q2 = cirq.LineQubit.range(3)
    op = cirq.X(q0)
    new_op = op.with_qubits(q1)
    assert isinstance(new_op, GateOperation)
    assert new_op.gate == cirq.X
    assert new_op.qubits == (q1,)
    assert op.qubits == (q0,)
    np.testing.assert_allclose(cirq.unitary(new_op), cirq.unitary(cirq.X), atol=1e-08)

def test_with_qubits_multi_qubit_gate_s6_2():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    op = cirq.CNOT(q0, q1)
    new_op = op.with_qubits(q2, q3)
    assert new_op.qubits == (q2, q3)
    assert new_op.gate == cirq.CNOT
    np.testing.assert_allclose(cirq.unitary(new_op), cirq.unitary(cirq.CNOT), atol=1e-08)

def test_with_qubits_wrong_arity_raises_s6_3():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CNOT(q0, q1)
    with pytest.raises(ValueError):
        op.with_qubits(q0)

def test_repr_abbreviated_call_form_s6_4():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    r = repr(op)
    assert r == 'cirq.X(cirq.LineQubit(0))'

def test_repr_on_form_for_gate_with_dot_in_name_s6_5():
    q0 = cirq.LineQubit(0)
    op = cirq.PhasedXPowGate(phase_exponent=0.25, exponent=0.5).on(q0)
    r = repr(op)
    assert r.startswith('cirq.PhasedXPowGate(')
    assert '.on(cirq.LineQubit(0))' in r

def test_pow_returns_new_operation_for_extrapolatable_s6_6():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    powered = op ** 0.5
    assert isinstance(powered, GateOperation)
    assert powered.qubits == (q0,)
    squared = powered ** 2
    np.testing.assert_allclose(cirq.unitary(squared), cirq.unitary(cirq.X), atol=1e-08)

def test_pow_integer_exponent_s6_7():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    powered = op ** 2
    np.testing.assert_allclose(cirq.unitary(powered), np.eye(2), atol=1e-08)

def test_pow_zero_gives_identity_s6_8():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    powered = op ** 0
    np.testing.assert_allclose(cirq.unitary(powered), np.eye(2), atol=1e-08)

# === Segment 7 ===
import numpy as np
import pytest
import cirq
from cirq.ops.gate_operation import GateOperation

def _rng(seed=42):
    return np.random.default_rng(seed)

def _random_unitary(d, seed=42):
    rng = _rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def protocols_phase_by(op, phase_turns, qubit_index):
    return cirq.phase_by(op, phase_turns, qubit_index)

def test_qsc_r1_aic_with_gate_changes_gate_and_preserves_qubits_s7_1():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    new_op = op.with_gate(cirq.Y)
    assert isinstance(new_op, GateOperation)
    assert new_op.gate == cirq.Y
    assert new_op.qubits == (q,)
    np.testing.assert_allclose(cirq.unitary(new_op), cirq.unitary(cirq.Y), atol=1e-08)
    same = op.with_gate(cirq.X)
    assert same is op

def test_qsc_r1_aic_with_gate_returns_new_operation_for_different_gate_s7_2():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    new_op = op.with_gate(cirq.Z)
    assert new_op is not op
    np.testing.assert_allclose(cirq.unitary(new_op), cirq.unitary(cirq.Z), atol=1e-08)

def test_qsc_r1_aic_with_qubits_returns_new_operation_s7_3():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q0)
    new_op = op.with_qubits(q1)
    assert new_op.qubits == (q1,)
    assert new_op.gate == cirq.X
    np.testing.assert_allclose(cirq.unitary(new_op), cirq.unitary(cirq.X), atol=1e-08)

def test_qsc_r1_aic_pow_returns_new_operation_s7_4():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    op_half = op ** 0.5
    np.testing.assert_allclose(cirq.unitary(op_half) @ cirq.unitary(op_half), cirq.unitary(cirq.X), atol=1e-06)
    op2 = op ** 2
    np.testing.assert_allclose(cirq.unitary(op2), np.eye(2), atol=1e-06)

def test_qsc_r1_aic_controlled_by_adds_control_s7_5():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1)
    ctrl = op.controlled_by(q0)
    assert ctrl.qubits == (q0, q1)
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = cirq.unitary(cirq.X)
    np.testing.assert_allclose(cirq.unitary(ctrl), expected, atol=1e-08)

def test_qsc_r1_aic_controlled_by_no_controls_returns_self_s7_6():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert op.controlled_by() is op

def test_qsc_r1_aic_phase_by_changes_gate_s7_7():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    phased = protocols_phase_by(op, 0.25, 0)
    u = cirq.unitary(phased)
    y = cirq.unitary(cirq.Y)
    ratio = np.trace(y.conj().T @ u) / 2
    assert abs(abs(ratio) - 1.0) < 1e-06

def test_qsc_r1_pcv_phase_by_nonzero_imaginary_s7_8():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    phased = cirq.phase_by(op, 0.25, 0)
    u = cirq.unitary(phased)
    assert abs(u[0, 1].imag) > 0.5
    assert abs(u[1, 0].imag) > 0.5

def test_qsc_r1_pcv_pow_fractional_phase_s7_9():
    q = cirq.LineQubit(0)
    op = cirq.Z(q)
    op_quarter = op ** 0.25
    u = cirq.unitary(op_quarter)
    expected = np.diag([1.0, np.exp(1j * np.pi / 4)])
    np.testing.assert_allclose(u, expected, atol=1e-06)

def test_qsc_r1_pcv_pow_negative_fractional_s7_10():
    q = cirq.LineQubit(0)
    op = cirq.Z(q)
    op_neg = op ** (-0.5)
    u = cirq.unitary(op_neg)
    expected = np.diag([1.0, np.exp(-1j * np.pi / 2)])
    np.testing.assert_allclose(u, expected, atol=1e-06)

def test_qsc_r1_pcv_controlled_by_control_values_s7_11():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1)
    ctrl = op.controlled_by(q0, control_values=[0])
    u = cirq.unitary(ctrl)
    expected = np.eye(4, dtype=complex)
    expected[0:2, 0:2] = cirq.unitary(cirq.X)
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_qsc_r1_tds_measurement_key_name_s7_12():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    assert op._measurement_key_name_() == 'm'
    assert op._is_measurement_() is True

def test_qsc_r1_tds_measurement_key_names_returns_notimplemented_s7_13():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._measurement_key_names_()
    assert result is NotImplemented

def test_qsc_r1_tds_measurement_key_obj_s7_14():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    obj = op._measurement_key_obj_()
    assert obj == cirq.MeasurementKey('m')

def test_qsc_r1_tds_pauli_expansion_s7_15():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    expansion = op._pauli_expansion_()
    assert abs(expansion['X'] - 1.0) < 1e-08
    assert abs(expansion['I']) < 1e-08

def test_qsc_r1_tds_has_unitary_and_unitary_s7_16():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert op._has_unitary_() is True
    np.testing.assert_allclose(op._unitary_(), cirq.unitary(cirq.X), atol=1e-08)

def test_qsc_r1_tds_qid_shape_and_num_qubits_s7_17():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CNOT(q0, q1)
    assert op._qid_shape_() == (2, 2)
    assert op._num_qubits_() == 2

def test_qsc_r1_tds_value_equality_values_s7_18():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    vals = op._value_equality_values_()
    assert vals[0] == cirq.X
    assert vals[1] == (q,)

def test_qsc_r1_tds_value_equality_values_cls_s7_19():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    cls = op._value_equality_values_cls_()
    assert cls is GateOperation

def test_qsc_r1_tds_group_interchangeable_qubits_s7_20():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    groups = op._group_interchangeable_qubits()
    assert groups == (q,)

def test_qsc_r1_tds_group_interchangeable_qubits_two_qubit_s7_21():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CNOT(q0, q1)
    groups = op._group_interchangeable_qubits()
    assert groups == (q0, q1)

def test_qsc_r1_tds_is_parameterized_and_parameter_names_s7_22():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert op._is_parameterized_() is False
    assert op._parameter_names_() == set()

def test_qsc_r1_tds_resolve_parameters_s7_23():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    resolved = op._resolve_parameters_(cirq.ParamResolver({}), False)
    assert resolved == op

def test_qsc_r1_tds_trace_distance_bound_s7_24():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    bound = op._trace_distance_bound_()
    assert bound >= 0

def test_qsc_r1_tds_commutes_s7_25():
    q = cirq.LineQubit(0)
    op_x = cirq.X(q)
    op_z = cirq.Z(q)
    assert op_x._commutes_(op_z) is False
    assert op_x._commutes_(op_x) is True

def test_qsc_r1_tds_apply_unitary_s7_26():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    args = cirq.ApplyUnitaryArgs(target_tensor=np.array([1.0, 0.0], dtype=complex).reshape(2, 1), available_buffer=np.zeros((2, 1), dtype=complex), axes=(0,))
    result = op._apply_unitary_(args)
    assert result is not None
    np.testing.assert_allclose(result.reshape(-1), [0.0, 1.0], atol=1e-08)

def test_qsc_r1_tds_apply_channel_s7_27():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    args = cirq.ApplyChannelArgs(target_tensor=np.array([1.0, 0.0], dtype=complex).reshape(2, 1), out_buffer=np.zeros((2, 1), dtype=complex), auxiliary_buffer0=np.zeros((2, 1), dtype=complex), auxiliary_buffer1=np.zeros((2, 1), dtype=complex), left_axes=(0,), right_axes=(0,))
    result = op._apply_channel_(args)
    assert result is not None

def test_qsc_r1_tds_circuit_diagram_info_s7_28():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    args = cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT
    info = op._circuit_diagram_info_(args)
    assert info is not None

def test_qsc_r1_tds_equal_up_to_global_phase_s7_29():
    q = cirq.LineQubit(0)
    op1 = cirq.X(q)
    op2 = cirq.X(q)
    assert op1._equal_up_to_global_phase_(op2) is True
    op3 = cirq.Y(q)
    assert op1._equal_up_to_global_phase_(op3) is False

def test_qsc_r1_tds_with_measurement_key_mapping_s7_30():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    new_op = op._with_measurement_key_mapping_({'m': 'n'})
    assert new_op is not NotImplemented
    assert new_op._measurement_key_name_() == 'n'

def test_qsc_r1_tds_with_key_path_s7_31():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    new_op = op._with_key_path_(('a',))
    assert new_op is not NotImplemented
    assert new_op._measurement_key_name_() == 'a:m'

def test_qsc_r1_tds_with_key_path_prefix_s7_32():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    new_op = op._with_key_path_prefix_(('a',))
    assert new_op is not NotImplemented
    assert new_op._measurement_key_name_() == 'a:m'

def test_qsc_r1_tds_with_rescoped_keys_s7_33():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    new_op = op._with_rescoped_keys_(('a',), frozenset())
    assert new_op is not NotImplemented

def test_qsc_r1_tds_repr_and_str_s7_34():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    r = repr(op)
    s = str(op)
    assert 'X' in r
    assert 'X' in s

def test_qsc_r1_tds_decompose_into_clifford_s7_35():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._decompose_into_clifford_()
    assert result is not NotImplemented

def test_qsc_r1_shallow_unitary_exact_values_s7_36():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    u = cirq.unitary(op)
    expected = np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_qsc_r1_shallow_y_unitary_imaginary_s7_37():
    q = cirq.LineQubit(0)
    op = cirq.Y(q)
    u = cirq.unitary(op)
    expected = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_qsc_r1_shallow_cnot_unitary_s7_38():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CNOT(q0, q1)
    u = cirq.unitary(op)
    expected = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_qsc_r1_shallow_controlled_by_exact_s7_39():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1).controlled_by(q0)
    u = cirq.unitary(op)
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = np.array([[0, 1], [1, 0]])
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_qsc_r1_shallow_pow_exact_s7_40():
    q = cirq.LineQubit(0)
    op = cirq.X(q) ** 0.5
    u = cirq.unitary(op)
    np.testing.assert_allclose(u @ u, cirq.unitary(cirq.X), atol=1e-06)

def test_qsc_r1_shallow_neg_exact_s7_41():
    q = cirq.LineQubit(0)
    op = -cirq.X(q)
    u = cirq.unitary(op)
    np.testing.assert_allclose(u, -np.array([[0, 1], [1, 0]], dtype=complex), atol=1e-08)

def test_qsc_r1_shallow_add_operations_s7_42():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op + op
    assert result is not None

def test_qsc_r1_shallow_sub_operations_s7_43():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op - op
    assert result is not None

def test_qsc_r1_shallow_radd_s7_44():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = 1 + op
    assert result is not None

def test_qsc_r1_shallow_rsub_s7_45():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = 1 - op
    assert result is not None

def test_qsc_r1_shallow_mul_operation_s7_46():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op * op
    assert result is not None

def test_qsc_r1_shallow_rmul_s7_47():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__rmul__(2)
    assert result is not None

def test_qsc_r1_breadth_gate_operation_equality_s7_48():
    q = cirq.LineQubit(0)
    op1 = cirq.X(q)
    op2 = cirq.X(q)
    op3 = cirq.Y(q)
    assert op1 == op2
    assert op1 != op3

def test_qsc_r1_breadth_gate_operation_hash_s7_49():
    q = cirq.LineQubit(0)
    op1 = cirq.X(q)
    op2 = cirq.X(q)
    assert hash(op1) == hash(op2)

def test_qsc_r1_breadth_gate_operation_qubits_property_s7_50():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CNOT(q0, q1)
    assert op.qubits == (q0, q1)
    assert op.gate == cirq.CNOT

def test_qsc_r1_breadth_gate_operation_validate_args_s7_51():
    q = cirq.LineQubit(0)
    with pytest.raises(ValueError):
        GateOperation(cirq.CNOT, [q])

def test_qsc_r1_breadth_gate_operation_repr_roundtrip_s7_52():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    r = repr(op)
    assert 'X' in r

def test_qsc_r1_breadth_gate_operation_str_s7_53():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    s = str(op)
    assert 'X' in s

def test_qsc_r1_breadth_gate_operation_commutes_s7_54():
    q = cirq.LineQubit(0)
    op_x = cirq.X(q)
    op_z = cirq.Z(q)
    assert not cirq.commutes(op_x, op_z)
    assert cirq.commutes(op_x, op_x)

def test_qsc_r1_breadth_gate_operation_measurement_s7_55():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    assert cirq.is_measurement(op)
    assert op._measurement_key_name_() == 'm'

def test_qsc_r1_breadth_gate_operation_parameterized_s7_56():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert not cirq.is_parameterized(op)

def test_qsc_r1_breadth_gate_operation_resolve_s7_57():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    resolved = cirq.resolve_parameters(op, cirq.ParamResolver({}))
    assert resolved == op

def test_qsc_r1_breadth_gate_operation_pow_identity_s7_58():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    op1 = op ** 1
    np.testing.assert_allclose(cirq.unitary(op1), cirq.unitary(cirq.X), atol=1e-08)

def test_qsc_r1_breadth_gate_operation_pow_zero_s7_59():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    op0 = op ** 0
    np.testing.assert_allclose(cirq.unitary(op0), np.eye(2), atol=1e-08)

def test_qsc_r1_breadth_gate_operation_controlled_by_multiple_s7_60():
    q0, q1, q2 = cirq.LineQubit.range(3)
    op = cirq.X(q2)
    ctrl = op.controlled_by(q0, q1)
    assert ctrl.qubits == (q0, q1, q2)
    u = cirq.unitary(ctrl)
    assert u.shape == (8, 8)

def test_qsc_r1_breadth_gate_operation_controlled_by_control_values_sequence_s7_61():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1)
    ctrl = op.controlled_by(q0, control_values=[1])
    u = cirq.unitary(ctrl)
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = cirq.unitary(cirq.X)
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_qsc_r1_breadth_gate_operation_with_qubits_multiple_s7_62():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    op = cirq.CNOT(q0, q1)
    new_op = op.with_qubits(q2, q3)
    assert new_op.qubits == (q2, q3)
    np.testing.assert_allclose(cirq.unitary(new_op), cirq.unitary(cirq.CNOT), atol=1e-08)

def test_qsc_r1_breadth_gate_operation_trace_distance_bound_s7_63():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    bound = cirq.trace_distance_bound(op)
    assert bound >= 0

def test_qsc_r1_breadth_gate_operation_decompose_s7_64():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    decomposed = cirq.decompose(op)
    assert len(decomposed) >= 0

def test_qsc_r1_breadth_gate_operation_diagram_s7_65():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    info = cirq.circuit_diagram_info(op)
    assert info is not None

def test_qsc_r1_breadth_gate_operation_global_phase_qasm_warning_s7_66():
    op = cirq.GlobalPhaseGate(1j).on()
    with pytest.warns(UserWarning):
        result = op._qasm_(cirq.QasmArgs())
    assert result == ''

def test_qsc_r1_breadth_gate_operation_apply_unitary_returns_none_for_non_unitary_s7_67():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    args = cirq.ApplyUnitaryArgs(target_tensor=np.array([1.0, 0.0], dtype=complex).reshape(2, 1), available_buffer=np.zeros((2, 1), dtype=complex), axes=(0,))
    result = op._apply_unitary_(args)
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_unitary_notimplemented_for_measurement_s7_68():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._unitary_()
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_pauli_expansion_notimplemented_s7_69():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._pauli_expansion_()
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_act_on_s7_70():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    state = cirq.StateVectorSimulationState(qubits=[q], initial_state=0)
    result = op._act_on_(state)
    assert result is not None

def test_qsc_r1_breadth_gate_operation_is_measurement_false_s7_71():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._is_measurement_()
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_measurement_key_name_notimplemented_s7_72():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._measurement_key_name_()
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_measurement_key_obj_notimplemented_s7_73():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._measurement_key_obj_()
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_has_mixture_notimplemented_s7_74():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._has_mixture_()
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_mixture_notimplemented_s7_75():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._mixture_()
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_apply_channel_notimplemented_s7_76():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    args = cirq.ApplyChannelArgs(target_tensor=np.array([1.0, 0.0], dtype=complex).reshape(2, 1), out_buffer=np.zeros((2, 1), dtype=complex), auxiliary_buffer0=np.zeros((2, 1), dtype=complex), auxiliary_buffer1=np.zeros((2, 1), dtype=complex), left_axes=(0,), right_axes=(0,))
    result = op._apply_channel_(args)
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_trace_distance_bound_notimplemented_s7_77():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._trace_distance_bound_()
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_phase_by_notimplemented_s7_78():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._phase_by_(0.25, 0)
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_with_measurement_key_mapping_notimplemented_s7_79():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._with_measurement_key_mapping_({'m': 'n'})
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_with_key_path_notimplemented_s7_80():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._with_key_path_(('a',))
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_with_key_path_prefix_notimplemented_s7_81():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._with_key_path_prefix_(('a',))
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_with_rescoped_keys_s7_82():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._with_rescoped_keys_(('a',), frozenset())
    assert result is not NotImplemented

def test_qsc_r1_breadth_gate_operation_decompose_into_clifford_notimplemented_s7_83():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._decompose_into_clifford_()
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_equal_up_to_global_phase_notimplemented_s7_84():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._equal_up_to_global_phase_('not an operation')
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_equal_up_to_global_phase_different_qubits_s7_85():
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.X(q0)
    op2 = cirq.X(q1)
    result = op1._equal_up_to_global_phase_(op2)
    assert result is False

def test_qsc_r1_breadth_gate_operation_add_non_operation_s7_86():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__add__('not an operation')
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_sub_non_operation_s7_87():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__sub__('not an operation')
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_mul_returns_notimplemented_s7_88():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__mul__('not an operation')
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_rmul_returns_notimplemented_s7_89():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__rmul__('not an operation')
    assert result is NotImplemented

def test_qsc_r1_breadth_gate_operation_repr_with_op_repr_s7_90():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    r = repr(op)
    assert 'X' in r

def test_qsc_r1_breadth_gate_operation_str_no_qubits_s7_91():
    op = cirq.GlobalPhaseGate(1j).on()
    s = str(op)
    assert s is not None

def test_qsc_r1_breadth_gate_operation_controlled_by_abstract_control_values_s7_92():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1)
    ctrl = op.controlled_by(q0, control_values=cirq.ProductOfSums([0]))
    u = cirq.unitary(ctrl)
    expected = np.eye(4, dtype=complex)
    expected[0:2, 0:2] = cirq.unitary(cirq.X)
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_qsc_r1_breadth_gate_operation_controlled_by_control_values_none_s7_93():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1)
    ctrl = op.controlled_by(q0, control_values=None)
    u = cirq.unitary(ctrl)
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = cirq.unitary(cirq.X)
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_qsc_r1_breadth_gate_operation_controlled_by_control_values_collection_s7_94():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1)
    ctrl = op.controlled_by(q0, control_values={0})
    u = cirq.unitary(ctrl)
    expected = np.eye(4, dtype=complex)
    expected[0:2, 0:2] = cirq.unitary(cirq.X)
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_qsc_r1_breadth_gate_operation_controlled_by_control_values_sequence_of_collections_s7_95():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1)
    ctrl = op.controlled_by(q0, control_values=[{0, 1}])
    u = cirq.unitary(ctrl)
    expected = np.eye(4, dtype=complex)
    expected[0:2, 0:2] = cirq.unitary(cirq.X)
    expected[2:, 2:] = cirq.unitary(cirq.X)
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_qsc_r1_breadth_gate_operation_controlled_by_control_values_abstract_s7_96():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1)
    ctrl = op.controlled_by(q0, control_values=cirq.SumOfProducts([[0]]))
    u = cirq.unitary(ctrl)
    expected = np.eye(4, dtype=complex)
    expected[0:2, 0:2] = cirq.unitary(cirq.X)
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_qsc_r1_breadth_gate_operation_controlled_by_control_values_abstract_sum_s7_97():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1)
    ctrl = op.controlled_by(q0, control_values=cirq.SumOfProducts([[0], [1]]))
    u = cirq.unitary(ctrl)
    expected = np.eye(4, dtype=complex)
    expected[0:2, 0:2] = cirq.unitary(cirq.X)
    expected[2:, 2:] = cirq.unitary(cirq.X)
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_qsc_r1_breadth_gate_operation_controlled_by_control_values_abstract_product_s7_98():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1)
    ctrl = op.controlled_by(q0, control_values=cirq.ProductOfSums([0]))
    u = cirq.unitary(ctrl)
    expected = np.eye(4, dtype=complex)
    expected[0:2, 0:2] = cirq.unitary(cirq.X)
    np.testing.assert_allclose(u, expected, atol=1e-08)

# === Segment 8 ===
import numpy as np
import pytest
import cirq
from cirq.ops.gate_operation import GateOperation

def test_qsc_r1_tds_qasm_s8_1():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    args = cirq.QasmArgs(qubit_id_map={q: 'q[0]'})
    result = op._qasm_(args)
    assert result is not None

# === Segment 9 ===
import numpy as np
import pytest
import cirq
from cirq.ops.gate_operation import GateOperation

def test_qsc_r2_has_kraus_lines_210_213_s9_1():
    """Exercise GateOperation._has_kraus_ both branches (lines 210-213)."""

    class KrausGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _has_kraus_(self):
            return True

        def _kraus_(self):
            return (np.eye(2, dtype=complex),)

        def _value_equality_values_(self):
            return ()

    class NoKrausGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _value_equality_values_(self):
            return ()
    q = cirq.LineQubit(0)
    op_k = GateOperation(KrausGate(), [q])
    assert op_k._has_kraus_() is True
    op_nk = GateOperation(NoKrausGate(), [q])
    assert op_nk._has_kraus_() is NotImplemented

def test_qsc_r2_pow_quantitative_identity_s9_2():
    """Verify __pow__ on a phase gate matches explicit unitary power."""
    q = cirq.LineQubit(0)
    op = cirq.X(q) ** 0.5
    u = cirq.unitary(op)
    expected = cirq.unitary(cirq.X) ** 0.5
    ref = cirq.unitary(cirq.X ** 0.5)
    np.testing.assert_allclose(u, ref, rtol=1e-06, atol=1e-07)
    op2 = op ** 2
    np.testing.assert_allclose(cirq.unitary(op2), cirq.unitary(cirq.X), rtol=1e-06, atol=1e-07)

def test_qsc_r2_repr_roundtrip_consistency_s9_3():
    """Verify repr of a standard gate operation is evaluable and consistent."""
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    r = repr(op)
    reconstructed = eval(r, {'cirq': cirq})
    assert reconstructed == op
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(op), rtol=1e-06, atol=1e-07)

def test_qsc_r2_has_kraus_false_branch_s9_4():
    """Exercise _has_kraus_ when gate returns False explicitly."""

    class FalseKrausGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _has_kraus_(self):
            return False

        def _value_equality_values_(self):
            return ()
    q = cirq.LineQubit(0)
    op = GateOperation(FalseKrausGate(), [q])
    assert op._has_kraus_() is False

# === Segment 10 ===
import numpy as np
import pytest
import cirq
from cirq.ops.gate_operation import GateOperation

def test_qsc_r2_has_kraus_quantitative_channel_action_s10_1():
    """Verify Kraus channel action matches explicit sum for a non-trivial channel."""
    rng = np.random.default_rng(42)
    U = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    K0 = U[:2, :2]
    K1 = U[2:, :2]

    class MyKrausGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _has_kraus_(self):
            return True

        def _kraus_(self):
            return (K0, K1)

        def _value_equality_values_(self):
            return ()
    q = cirq.LineQubit(0)
    op = GateOperation(MyKrausGate(), [q])
    assert op._has_kraus_() is True
    ks = op._kraus_()
    assert len(ks) == 2
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = B @ B.conj().T
    rho = rho / np.trace(rho)
    expected = sum((K @ rho @ K.conj().T for K in ks))
    np.testing.assert_allclose(np.trace(expected), 1.0, rtol=1e-06, atol=1e-07)
    args = cirq.ApplyChannelArgs(target_tensor=rho.reshape(2, 2), left_axes=[0], right_axes=[1], out_buffer=np.zeros((2, 2), dtype=np.complex128), auxiliary_buffer0=np.zeros((2, 2), dtype=np.complex128), auxiliary_buffer1=np.zeros((2, 2), dtype=np.complex128))
    actual = cirq.apply_channel(op, args=args)
    np.testing.assert_allclose(actual.reshape(2, 2), expected, rtol=1e-06, atol=1e-07)
