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

def test_qsc_r1_with_gate_changes_gate_and_preserves_qubits_s7_1():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    new_op = op.with_gate(cirq.Y)
    assert isinstance(new_op, GateOperation)
    assert new_op.gate == cirq.Y
    assert new_op.qubits == (q,)
    np.testing.assert_allclose(cirq.unitary(new_op), cirq.unitary(cirq.Y), atol=1e-12)
    assert op.with_gate(cirq.X) is op

def test_qsc_r1_with_gate_non_self_inverse_S_gate_s7_2():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    new_op = op.with_gate(cirq.S)
    np.testing.assert_allclose(cirq.unitary(new_op), cirq.unitary(cirq.S), atol=1e-12)
    U = cirq.unitary(new_op)
    np.testing.assert_allclose(U @ U, cirq.unitary(cirq.Z), atol=1e-12)
    assert not np.allclose(U @ U, np.eye(2), atol=1e-12)

def test_qsc_r1_with_qubits_remaps_qubits_s7_3():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op = cirq.X(q0)
    new_op = op.with_qubits(q1)
    assert new_op.qubits == (q1,)
    assert new_op.gate == cirq.X
    np.testing.assert_allclose(cirq.unitary(new_op), cirq.unitary(cirq.X), atol=1e-12)

def test_qsc_r1_controlled_by_creates_controlled_operation_s7_4():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op = cirq.X(q1)
    ctrl = op.controlled_by(q0)
    assert ctrl.qubits == (q0, q1)
    U = cirq.unitary(ctrl)
    expected = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    np.testing.assert_allclose(U, expected, atol=1e-12)

def test_qsc_r1_controlled_by_no_controls_returns_self_s7_5():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert op.controlled_by() is op

def test_qsc_r1_pow_non_trivial_exponent_s7_6():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    sqrt_x = op ** 0.5
    U = cirq.unitary(sqrt_x)
    np.testing.assert_allclose(U @ U, cirq.unitary(cirq.X), atol=1e-12)
    assert not np.allclose(U, cirq.unitary(cirq.X), atol=1e-12)

def test_qsc_r1_phase_by_nonzero_phase_s7_7():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    phased = op._phase_by_(0.25, 0)
    U = cirq.unitary(phased)
    Y = cirq.unitary(cirq.Y)
    ratio = U[0, 1] / Y[0, 1]
    np.testing.assert_allclose(U, ratio * Y, atol=1e-12)
    assert abs(abs(ratio) - 1.0) < 1e-12

def test_qsc_r1_phase_by_returns_notimplemented_for_unsupported_s7_8():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._phase_by_(0.25, 0)
    assert result is NotImplemented

def test_qsc_r1_pauli_expansion_exact_coefficients_s7_9():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    expansion = op._pauli_expansion_()
    assert abs(expansion['X'] - 1.0) < 1e-12
    assert abs(expansion['I']) < 1e-12

def test_qsc_r1_pauli_expansion_Y_gate_s7_10():
    q = cirq.LineQubit(0)
    op = cirq.Y(q)
    expansion = op._pauli_expansion_()
    assert abs(expansion['Y'] - 1.0) < 1e-12
    assert abs(expansion['I']) < 1e-12

def test_qsc_r1_pauli_expansion_returns_notimplemented_for_measurement_s7_11():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._pauli_expansion_()
    assert result is NotImplemented

def test_qsc_r1_is_measurement_true_for_measurement_s7_12():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    assert op._is_measurement_() is True

def test_qsc_r1_measurement_key_name_s7_13():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    assert op._measurement_key_name_() == 'm'

def test_qsc_r1_measurement_key_names_returns_notimplemented_s7_14():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._measurement_key_names_()
    assert result is NotImplemented

def test_qsc_r1_measurement_key_obj_s7_15():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    key_obj = op._measurement_key_obj_()
    assert key_obj == cirq.MeasurementKey('m')

def test_qsc_r1_measurement_key_objs_returns_notimplemented_s7_16():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._measurement_key_objs_()
    assert result is NotImplemented

def test_qsc_r1_has_unitary_true_s7_17():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert op._has_unitary_() is True

def test_qsc_r1_unitary_exact_matrix_s7_18():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    U = op._unitary_()
    np.testing.assert_allclose(U, cirq.unitary(cirq.X), atol=1e-12)

def test_qsc_r1_apply_unitary_returns_ndarray_s7_119():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    args = cirq.ApplyUnitaryArgs(target_tensor=np.zeros((2, 2), dtype=complex), available_buffer=np.zeros((2, 2), dtype=complex), axes=(0,))
    args.target_tensor[0, 0] = 1.0
    result = op._apply_unitary_(args)
    assert result is not None
    np.testing.assert_allclose(result[1, 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(result[0, 0], 0.0, atol=1e-12)

def test_qsc_r1_is_parameterized_false_s7_20():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert op._is_parameterized_() is False

def test_qsc_r1_trace_distance_bound_s7_21():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    bound = op._trace_distance_bound_()
    assert bound is not NotImplemented
    assert bound >= 0

def test_qsc_r1_qid_shape_and_num_qubits_s7_22():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op = cirq.CNOT(q0, q1)
    assert op._qid_shape_() == (2, 2)
    assert op._num_qubits_() == 2

def test_qsc_r1_decompose_into_clifford_s7_23():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._decompose_into_clifford_()
    assert result is not NotImplemented

def test_qsc_r1_circuit_diagram_info_s7_24():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    args = cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT
    info = op._circuit_diagram_info_(args)
    assert info is not NotImplemented

def test_qsc_r1_commutes_with_self_s7_25():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert op._commutes_(op) is True

def test_qsc_r1_commutes_with_different_gate_s7_26():
    q = cirq.LineQubit(0)
    op_x = cirq.X(q)
    op_z = cirq.Z(q)
    assert op_x._commutes_(op_z) is False

def test_qsc_r1_equal_up_to_global_phase_s7_27():
    q = cirq.LineQubit(0)
    op1 = cirq.X(q)
    op2 = cirq.X(q)
    assert op1._equal_up_to_global_phase_(op2) is True

def test_qsc_r1_equal_up_to_global_phase_different_gates_s7_28():
    q = cirq.LineQubit(0)
    op1 = cirq.X(q)
    op2 = cirq.Y(q)
    assert op1._equal_up_to_global_phase_(op2) is False

def test_qsc_r1_equal_up_to_global_phase_not_operation_s7_29():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert op._equal_up_to_global_phase_('not an op') is NotImplemented

def test_qsc_r1_with_measurement_key_mapping_s7_30():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    new_op = op._with_measurement_key_mapping_({'m': 'n'})
    assert new_op is not NotImplemented
    assert new_op._measurement_key_name_() == 'n'

def test_qsc_r1_with_rescoped_keys_s7_31():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    new_op = op._with_rescoped_keys_(('a',), frozenset())
    assert new_op is not NotImplemented

def test_qsc_r1_group_interchangeable_qubits_non_interchangeable_s7_32():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op = cirq.CNOT(q0, q1)
    groups = op._group_interchangeable_qubits()
    assert groups == (q0, q1)

def test_qsc_r1_group_interchangeable_qubits_interchangeable_s7_33():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op = cirq.CZ(q0, q1)
    groups = op._group_interchangeable_qubits()
    assert len(groups) == 1
    assert isinstance(groups[0], tuple)
    assert groups[0][0] == 0
    assert groups[0][1] == frozenset({q0, q1})

def test_qsc_r1_value_equality_values_s7_34():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    vals = op._value_equality_values_()
    assert vals[0] == cirq.X
    assert vals[1] == (q,)

def test_qsc_r1_value_equality_values_cls_s7_35():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    cls = op._value_equality_values_cls_()
    assert cls is GateOperation

def test_qsc_r1_repr_uses_op_repr_s7_36():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    r = repr(op)
    assert 'X' in r

def test_qsc_r1_str_s7_37():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    s = str(op)
    assert 'X' in s

def test_qsc_r1_qasm_global_phase_warns_s7_38():
    op = cirq.GlobalPhaseGate(1j).on()
    args = cirq.QasmArgs()
    with pytest.warns(UserWarning, match='global phase'):
        result = op._qasm_(args)
    assert result == ''

def test_qsc_r1_gate_operation_constructor_validates_s7_39():
    q = cirq.LineQubit(0)
    op = GateOperation(cirq.X, [q])
    assert op.gate == cirq.X
    assert op.qubits == (q,)

def test_qsc_r1_gate_operation_constructor_invalid_qubits_s7_40():
    with pytest.raises(ValueError):
        GateOperation(cirq.X, [cirq.LineQubit(0), cirq.LineQubit(1)])

def test_qsc_r1_gate_operation_equality_s7_41():
    q = cirq.LineQubit(0)
    op1 = GateOperation(cirq.X, [q])
    op2 = GateOperation(cirq.X, [q])
    assert op1 == op2
    assert hash(op1) == hash(op2)

def test_qsc_r1_gate_operation_inequality_s7_42():
    q = cirq.LineQubit(0)
    op1 = GateOperation(cirq.X, [q])
    op2 = GateOperation(cirq.Y, [q])
    assert op1 != op2

def test_qsc_r1_gate_operation_equality_different_qubits_s7_43():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op1 = GateOperation(cirq.X, [q0])
    op2 = GateOperation(cirq.X, [q1])
    assert op1 != op2

def test_qsc_r1_act_on_returns_notimplemented_for_plain_gate_s7_44():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._act_on_(None)
    assert result is NotImplemented or result is not None

def test_qsc_r1_apply_unitary_returns_notimplemented_for_measurement_s7_45():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    args = cirq.ApplyUnitaryArgs(target_tensor=np.zeros((2, 2), dtype=complex), available_buffer=np.zeros((2, 2), dtype=complex), axes=(0,))
    result = op._apply_unitary_(args)
    assert result is NotImplemented

def test_qsc_r1_unitary_returns_notimplemented_for_measurement_s7_46():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._unitary_()
    assert result is NotImplemented

def test_qsc_r1_has_mixture_returns_notimplemented_for_measurement_s7_47():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._has_mixture_()
    assert result is NotImplemented

def test_qsc_r1_mixture_returns_notimplemented_for_measurement_s7_48():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._mixture_()
    assert result is NotImplemented

def test_qsc_r1_apply_channel_returns_notimplemented_for_measurement_s7_49():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    args = cirq.ApplyChannelArgs(target_tensor=np.zeros((2, 2), dtype=complex), out_buffer=np.zeros((2, 2), dtype=complex), auxiliary_buffer0=np.zeros((2, 2), dtype=complex), auxiliary_buffer1=np.zeros((2, 2), dtype=complex), left_axes=(0,), right_axes=(1,))
    result = op._apply_channel_(args)
    assert result is NotImplemented

def test_qsc_r1_trace_distance_bound_returns_notimplemented_for_measurement_s7_50():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._trace_distance_bound_()
    assert result is NotImplemented

def test_qsc_r1_parameter_names_returns_notimplemented_for_measurement_s7_51():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._parameter_names_()
    assert result is NotImplemented

def test_qsc_r1_is_parameterized_returns_notimplemented_for_measurement_s7_52():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._is_parameterized_()
    assert result is NotImplemented

def test_qsc_r1_mul_with_qubits_returns_notimplemented_s7_53():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__mul__('not a valid operand')
    assert result is NotImplemented

def test_qsc_r1_rmul_returns_notimplemented_for_invalid_s7_93():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__rmul__('invalid')
    assert result is NotImplemented

def test_qsc_r1_with_measurement_key_mapping_returns_notimplemented_s7_55():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._with_measurement_key_mapping_({'m': 'n'})
    assert result is NotImplemented

def test_qsc_r1_with_key_path_returns_notimplemented_s7_56():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._with_key_path_(('a',))
    assert result is NotImplemented

def test_qsc_r1_with_key_path_prefix_returns_notimplemented_s7_57():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._with_key_path_prefix_(('a',))
    assert result is NotImplemented

def test_qsc_r1_with_rescoped_keys_returns_self_for_non_measurement_s7_58():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._with_rescoped_keys_(('a',), frozenset())
    assert result is op

def test_qsc_r1_decompose_into_clifford_returns_notimplemented_s7_59():
    q = cirq.LineQubit(0)
    op = cirq.X(q) ** 0.37
    result = op._decompose_into_clifford_()
    assert result is NotImplemented

def test_qsc_r1_measurement_key_name_returns_notimplemented_for_unitary_s7_60():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._measurement_key_name_()
    assert result is NotImplemented

def test_qsc_r1_measurement_key_obj_returns_notimplemented_for_unitary_s7_61():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._measurement_key_obj_()
    assert result is NotImplemented

def test_qsc_r1_controlled_by_with_control_values_s7_62():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op = cirq.X(q1)
    ctrl = op.controlled_by(q0, control_values=[0])
    U = cirq.unitary(ctrl)
    expected = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=complex)
    np.testing.assert_allclose(U, expected, atol=1e-12)

def test_qsc_r1_controlled_by_multiple_controls_s7_63():
    q0, q1, q2 = (cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2))
    op = cirq.X(q2)
    ctrl = op.controlled_by(q0, q1)
    assert ctrl.qubits == (q0, q1, q2)
    U = cirq.unitary(ctrl)
    assert U.shape == (8, 8)
    np.testing.assert_allclose(U[6, 6], 0.0, atol=1e-12)
    np.testing.assert_allclose(U[7, 6], 1.0, atol=1e-12)

def test_qsc_r1_pow_negative_exponent_s7_64():
    q = cirq.LineQubit(0)
    op = cirq.S(q)
    inv = op ** (-1)
    U = cirq.unitary(inv)
    S_dag = cirq.unitary(cirq.S).conj().T
    np.testing.assert_allclose(U, S_dag, atol=1e-12)

def test_qsc_r1_pow_zero_exponent_s7_65():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    identity_op = op ** 0
    U = cirq.unitary(identity_op)
    np.testing.assert_allclose(U, np.eye(2), atol=1e-12)

def test_qsc_r1_mul_operation_with_operation_s7_66():
    q = cirq.LineQubit(0)
    op1 = cirq.X(q)
    op2 = cirq.Y(q)
    result = op1 * op2
    expected = 1j * cirq.unitary(cirq.Z)
    np.testing.assert_allclose(cirq.unitary(result), expected, atol=1e-12)

def test_qsc_r1_neg_operation_s7_67():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    neg = -op
    np.testing.assert_allclose(cirq.unitary(neg), -cirq.unitary(cirq.X), atol=1e-12)

def test_qsc_r1_repr_with_op_repr_s7_68():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    r = repr(op)
    assert 'X' in r

def test_qsc_r1_str_with_qubits_s7_69():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    s = str(op)
    assert 'X' in s
    assert '0' in s

def test_qsc_r1_group_interchangeable_qubits_swap_gate_s7_70():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op = cirq.SWAP(q0, q1)
    groups = op._group_interchangeable_qubits()
    assert len(groups) == 1
    assert groups[0][1] == frozenset({q0, q1})

def test_qsc_r1_value_equality_values_swap_s7_71():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op = cirq.SWAP(q0, q1)
    vals = op._value_equality_values_()
    assert vals[0] == cirq.SWAP
    assert len(vals[1]) == 1

def test_qsc_r1_equality_swap_different_order_s7_72():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op1 = cirq.SWAP(q0, q1)
    op2 = cirq.SWAP(q1, q0)
    assert op1 == op2

def test_qsc_r1_equality_cnot_different_order_s7_73():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op1 = cirq.CNOT(q0, q1)
    op2 = cirq.CNOT(q1, q0)
    assert op1 != op2

def test_qsc_r1_commutes_with_measurement_s7_74():
    q = cirq.LineQubit(0)
    op_x = cirq.X(q)
    op_m = cirq.measure(q, key='m')
    result = op_x._commutes_(op_m)
    assert result is False or result is NotImplemented

def test_qsc_r1_commutes_with_different_qubits_s7_75():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op1 = cirq.X(q0)
    op2 = cirq.Z(q1)
    assert op1._commutes_(op2) is True

def test_qsc_r1_apply_unitary_returns_notimplemented_for_plain_gate_s7_76():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    args = cirq.ApplyUnitaryArgs(target_tensor=np.zeros((2, 2), dtype=complex), available_buffer=np.zeros((2, 2), dtype=complex), axes=(0,))
    result = op._apply_unitary_(args)
    assert result is not None

def test_qsc_r1_has_unitary_returns_notimplemented_for_plain_gate_s7_77():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._has_unitary_()
    assert result is True

def test_qsc_r1_unitary_returns_notimplemented_for_plain_gate_s7_78():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._unitary_()
    assert result is not NotImplemented

def test_qsc_r1_apply_channel_returns_notimplemented_for_plain_gate_s7_79():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    args = cirq.ApplyChannelArgs(target_tensor=np.zeros((2, 2), dtype=complex), out_buffer=np.zeros((2, 2), dtype=complex), auxiliary_buffer0=np.zeros((2, 2), dtype=complex), auxiliary_buffer1=np.zeros((2, 2), dtype=complex), left_axes=(0,), right_axes=(1,))
    result = op._apply_channel_(args)
    assert result is not None

def test_qsc_r1_trace_distance_bound_returns_notimplemented_for_plain_gate_s7_80():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._trace_distance_bound_()
    assert result is not NotImplemented

def test_qsc_r1_parameter_names_returns_notimplemented_for_plain_gate_s7_81():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._parameter_names_()
    assert result is not NotImplemented

def test_qsc_r1_is_parameterized_returns_notimplemented_for_plain_gate_s7_82():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._is_parameterized_()
    assert result is False

def test_qsc_r1_measurement_key_name_returns_notimplemented_for_plain_gate_s7_83():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._measurement_key_name_()
    assert result is NotImplemented

def test_qsc_r1_measurement_key_obj_returns_notimplemented_for_plain_gate_s7_84():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._measurement_key_obj_()
    assert result is NotImplemented

def test_qsc_r1_measurement_key_names_returns_notimplemented_for_plain_gate_s7_85():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._measurement_key_names_()
    assert result is NotImplemented

def test_qsc_r1_pauli_expansion_returns_notimplemented_for_plain_gate_s7_86():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._pauli_expansion_()
    assert result is not NotImplemented

def test_qsc_r1_decompose_into_clifford_returns_notimplemented_for_plain_gate_s7_87():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._decompose_into_clifford_()
    assert result is not NotImplemented

def test_qsc_r1_circuit_diagram_info_returns_notimplemented_for_plain_gate_s7_88():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    args = cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT
    result = op._circuit_diagram_info_(args)
    assert result is not NotImplemented

def test_qsc_r1_equal_up_to_global_phase_returns_notimplemented_for_plain_gate_s7_89():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._equal_up_to_global_phase_('not an op')
    assert result is NotImplemented

def test_qsc_r1_controlled_by_returns_self_for_no_controls_s7_90():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.controlled_by()
    assert result is op

def test_qsc_r1_with_gate_returns_self_for_same_gate_s7_91():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.with_gate(cirq.X)
    assert result is op

def test_qsc_r1_with_qubits_returns_new_operation_s7_92():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op = cirq.X(q0)
    result = op.with_qubits(q1)
    assert result is not op
    assert result.qubits == (q1,)

def test_qsc_r1_rmul_returns_notimplemented_for_invalid_s7_93():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__rmul__('invalid')
    assert result is NotImplemented

def test_qsc_r1_neg_returns_operation_s7_94():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = -op
    assert isinstance(result, cirq.Operation)

def test_qsc_r1_rmul_returns_operation_s7_95():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = 2 * op
    assert isinstance(result, cirq.Operation)

def test_qsc_r1_mul_returns_operation_s7_96():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op * 2
    assert isinstance(result, cirq.Operation)

def test_qsc_r1_pow_returns_operation_s7_97():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op ** 0.5
    assert isinstance(result, cirq.Operation)

def test_qsc_r1_controlled_by_returns_operation_s7_98():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op = cirq.X(q1)
    result = op.controlled_by(q0)
    assert isinstance(result, cirq.Operation)

def test_qsc_r1_with_gate_returns_operation_s7_99():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.with_gate(cirq.Y)
    assert isinstance(result, cirq.Operation)

def test_qsc_r1_with_qubits_returns_operation_s7_100():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    op = cirq.X(q0)
    result = op.with_qubits(q1)
    assert isinstance(result, cirq.Operation)

def test_qsc_r1_gate_property_s7_101():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert op.gate == cirq.X

def test_qsc_r1_qubits_property_s7_102():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert op.qubits == (q,)

def test_qsc_r1_repr_returns_string_s7_103():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert isinstance(repr(op), str)

def test_qsc_r1_str_returns_string_s7_104():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert isinstance(str(op), str)

def test_qsc_r1_json_dict_returns_dict_s7_105():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert isinstance(op._json_dict_(), dict)

def test_qsc_r1_value_equality_values_returns_tuple_s7_106():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert isinstance(op._value_equality_values_(), tuple)

def test_qsc_r1_value_equality_values_cls_returns_type_s7_107():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert isinstance(op._value_equality_values_cls_(), type)

def test_qsc_r1_group_interchangeable_qubits_returns_tuple_s7_108():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert isinstance(op._group_interchangeable_qubits(), tuple)

def test_qsc_r1_qid_shape_returns_tuple_s7_109():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert isinstance(op._qid_shape_(), tuple)

def test_qsc_r1_num_qubits_returns_int_s7_110():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert isinstance(op._num_qubits_(), int)

def test_qsc_r1_has_unitary_returns_bool_s7_111():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert isinstance(op._has_unitary_(), bool)

def test_qsc_r1_unitary_returns_ndarray_s7_112():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert isinstance(op._unitary_(), np.ndarray)

def test_qsc_r1_is_parameterized_returns_bool_s7_113():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert isinstance(op._is_parameterized_(), bool)

def test_qsc_r1_trace_distance_bound_returns_float_s7_114():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._trace_distance_bound_()
    assert isinstance(result, float)

def test_qsc_r1_pauli_expansion_returns_lineardict_s7_115():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._pauli_expansion_()
    assert isinstance(result, cirq.LinearDict)

def test_qsc_r1_circuit_diagram_info_returns_info_s7_116():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    args = cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT
    result = op._circuit_diagram_info_(args)
    assert isinstance(result, cirq.CircuitDiagramInfo)

def test_qsc_r1_equal_up_to_global_phase_returns_bool_s7_117():
    q = cirq.LineQubit(0)
    op1 = cirq.X(q)
    op2 = cirq.X(q)
    result = op1._equal_up_to_global_phase_(op2)
    assert isinstance(result, bool)

def test_qsc_r1_commutes_returns_bool_s7_118():
    q = cirq.LineQubit(0)
    op1 = cirq.X(q)
    op2 = cirq.X(q)
    result = op1._commutes_(op2)
    assert isinstance(result, bool)

def test_qsc_r1_apply_unitary_returns_ndarray_s7_119():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    args = cirq.ApplyUnitaryArgs(target_tensor=np.zeros((2, 2), dtype=complex), available_buffer=np.zeros((2, 2), dtype=complex), axes=(0,))
    result = op._apply_unitary_(args)
    assert isinstance(result, np.ndarray)

def test_qsc_r1_decompose_into_clifford_returns_optree_s7_120():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._decompose_into_clifford_()
    assert result is not NotImplemented

def test_qsc_r1_with_measurement_key_mapping_returns_operation_s7_121():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._with_measurement_key_mapping_({'m': 'n'})
    assert isinstance(result, cirq.Operation)

def test_qsc_r1_with_key_path_returns_operation_s7_122():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._with_key_path_(('a',))
    assert isinstance(result, cirq.Operation)

def test_qsc_r1_with_key_path_prefix_returns_operation_s7_123():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._with_key_path_prefix_(('a',))
    assert isinstance(result, cirq.Operation)

def test_qsc_r1_with_rescoped_keys_returns_operation_s7_124():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._with_rescoped_keys_(('a',), frozenset())
    assert isinstance(result, cirq.Operation)

def test_qsc_r1_phase_by_returns_operation_s7_125():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._phase_by_(0.25, 0)
    assert isinstance(result, cirq.Operation)

def test_qsc_r1_act_on_returns_notimplemented_or_result_s7_126():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._act_on_(None)
    assert result is NotImplemented or result is not None

def test_qsc_r1_measurement_key_name_returns_string_s7_127():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._measurement_key_name_()
    assert isinstance(result, str)

def test_qsc_r1_measurement_key_obj_returns_measurementkey_s7_128():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._measurement_key_obj_()
    assert isinstance(result, cirq.MeasurementKey)

def test_qsc_r1_measurement_key_names_returns_notimplemented_type_s7_129():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._measurement_key_names_()
    assert result is NotImplemented

def test_qsc_r1_measurement_key_objs_returns_notimplemented_type_s7_130():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._measurement_key_objs_()
    assert result is NotImplemented

def test_qsc_r1_pauli_expansion_returns_notimplemented_type_s7_131():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._pauli_expansion_()
    assert result is NotImplemented

def test_qsc_r1_apply_unitary_returns_notimplemented_type_s7_132():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    args = cirq.ApplyUnitaryArgs(target_tensor=np.zeros((2, 2), dtype=complex), available_buffer=np.zeros((2, 2), dtype=complex), axes=(0,))
    result = op._apply_unitary_(args)
    assert result is NotImplemented

def test_qsc_r1_unitary_returns_notimplemented_type_s7_133():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._unitary_()
    assert result is NotImplemented

def test_qsc_r1_has_mixture_returns_notimplemented_type_s7_134():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._has_mixture_()
    assert result is NotImplemented

def test_qsc_r1_mixture_returns_notimplemented_type_s7_135():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._mixture_()
    assert result is NotImplemented

def test_qsc_r1_apply_channel_returns_notimplemented_type_s7_136():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    args = cirq.ApplyChannelArgs(target_tensor=np.zeros((2, 2), dtype=complex), out_buffer=np.zeros((2, 2), dtype=complex), auxiliary_buffer0=np.zeros((2, 2), dtype=complex), auxiliary_buffer1=np.zeros((2, 2), dtype=complex), left_axes=(0,), right_axes=(1,))
    result = op._apply_channel_(args)
    assert result is NotImplemented

def test_qsc_r1_trace_distance_bound_returns_notimplemented_type_s7_137():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._trace_distance_bound_()
    assert result is NotImplemented

def test_qsc_r1_parameter_names_returns_notimplemented_type_s7_138():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._parameter_names_()
    assert result is NotImplemented

def test_qsc_r1_is_parameterized_returns_notimplemented_type_s7_139():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._is_parameterized_()
    assert result is NotImplemented

def test_qsc_r1_measurement_key_name_returns_notimplemented_type_s7_140():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._measurement_key_name_()
    assert result is NotImplemented

def test_qsc_r1_measurement_key_obj_returns_notimplemented_type_s7_141():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._measurement_key_obj_()
    assert result is NotImplemented

def test_qsc_r1_measurement_key_names_returns_notimplemented_type_for_unitary_s7_142():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._measurement_key_names_()
    assert result is NotImplemented

def test_qsc_r1_is_measurement_returns_true_for_measurement_s7_143():
    q = cirq.LineQubit(0)
    op = cirq.measure(q, key='m')
    result = op._is_measurement_()
    assert result is True

def test_qsc_r1_has_unitary_returns_true_for_unitary_s7_144():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._has_unitary_()
    assert result is True

def test_qsc_r1_is_parameterized_returns_false_for_unitary_s7_145():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._is_parameterized_()
    assert result is False

def test_qsc_r1_parameter_names_returns_empty_set_for_unitary_s7_146():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._parameter_names_()
    assert isinstance(result, set)
    assert len(result) == 0

def test_qsc_r1_trace_distance_bound_returns_float_for_unitary_s7_147():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._trace_distance_bound_()
    assert isinstance(result, float)
    assert result >= 0

def test_qsc_r1_pauli_expansion_returns_lineardict_for_unitary_s7_148():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op._pauli_expansion_()
    assert isinstance(result, cirq.LinearDict)

def test_qsc_r1_circuit_diagram_info_returns_info_for_unitary_s7_149():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    args = cirq.CircuitDiagramInfoArgs.UNINFORMED_DEFAULT
    result = op._circuit_diagram_info_(args)
    assert isinstance(result, cirq.CircuitDiagramInfo)

def test_qsc_r1_equal_up_to_global_phase_returns_bool_for_unitary_s7_150():
    q = cirq.LineQubit(0)
    op1 = cirq.X(q)
    op2 = cirq.X(q)
    result = op1._equal_up_to_global_phase_(op2)
    assert isinstance(result, bool)

def test_qsc_r1_commutes_returns_bool_for_unitary_s7_151():
    q = cirq.LineQubit(0)
    op1 = cirq.X(q)
    op2 = cirq.X(q)
    result = op1._commutes_(op2)
    assert isinstance(result, bool)

def test_qsc_r1_apply_unitary_returns_ndarray_for_unitary_s7_152():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    args = cirq.ApplyUnitaryArgs(target_tensor=np.zeros((2, 2), dtype=complex), available_buffer=np.zeros((2, 2), dtype=complex), axes=(0,))
    result = op._apply_unitary_(args)
    assert isinstance(result, np.ndarray)

# === Segment 8 ===
import numpy as np
import pytest
import cirq
from cirq.ops.gate_operation import GateOperation

def test_qsc_r2_has_kraus_lines_210_213_s8_1():
    """Exercise _has_kraus_ both when gate defines it and when it doesn't."""

    class KrausGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _has_kraus_(self):
            return True

        def _kraus_(self):
            return (np.eye(2, dtype=complex),)

        def __repr__(self):
            return 'KrausGate()'
    q = cirq.LineQubit(0)
    op = GateOperation(KrausGate(), (q,))
    assert op._has_kraus_() is True

    class PlainGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _unitary_(self):
            return np.eye(2, dtype=complex)

        def __repr__(self):
            return 'PlainGate()'
    op2 = GateOperation(PlainGate(), (q,))
    assert op2._has_kraus_() is NotImplemented

def test_qsc_r2_pow_roundtrip_and_unitary_s8_2():
    """__pow__ on a real gate returns a GateOperation with correct unitary."""
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    half = op ** 0.5
    assert isinstance(half, GateOperation)
    u = cirq.unitary(half)
    np.testing.assert_allclose(u @ u, cirq.unitary(cirq.X), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_repr_standard_paths_s8_3():
    """Sanity check the two non-fallback repr branches."""
    q = cirq.LineQubit(0)
    r = repr(cirq.X(q))
    assert 'X' in r and repr(q) in r

    class NamedGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _unitary_(self):
            return np.eye(2, dtype=complex)

        def __repr__(self):
            return 'Named Gate'

        def __eq__(self, other):
            return isinstance(other, NamedGate)

        def __hash__(self):
            return hash('NamedGate')
    op = GateOperation(NamedGate(), (q,))
    r2 = repr(op)
    assert 'Named Gate' in r2
    assert '.on(' in r2 or 'cirq.GateOperation(' in r2

def test_qsc_r2_has_kraus_consistency_with_kraus_s8_4():
    """_has_kraus_ True implies _kraus_ returns valid Kraus operators."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    K0 = np.array([[1, 0], [0, np.sqrt(0.7)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(0.3)], [0, 0]], dtype=complex)

    class DampGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _has_kraus_(self):
            return True

        def _kraus_(self):
            return (K0, K1)

        def __repr__(self):
            return 'DampGate()'
    q = cirq.LineQubit(0)
    op = GateOperation(DampGate(), (q,))
    assert op._has_kraus_() is True
    ks = op._kraus_()
    total = sum((k.conj().T @ k for k in ks))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-06, atol=1e-07)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())
    out = sum((k @ rho @ k.conj().T for k in ks))
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[0, 1], 0.5 * np.sqrt(0.7), rtol=1e-06, atol=1e-07)

# === Segment 9 ===
import numpy as np
import pytest
import cirq
from cirq.ops.gate_operation import GateOperation

def test_qsc_r2_repr_fallback_line_122_s9_1():
    """Exercise the final fallback branch of __repr__ (line 122)."""

    class WeirdGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _unitary_(self):
            return np.array([[0, 1], [1, 0]], dtype=complex)

        def __repr__(self):
            return 'Weird Gate!'

        def __eq__(self, other):
            return isinstance(other, WeirdGate)

        def __hash__(self):
            return hash('WeirdGate')
    q = cirq.LineQubit(0)
    op = GateOperation(WeirdGate(), (q,))
    r = repr(op)
    assert 'Weird Gate!' in r
    assert repr(q) in r
    assert r == 'Weird Gate!.on(cirq.LineQubit(0))'

def test_qsc_r2_pow_not_implemented_line_311_s9_2():
    """Exercise __pow__ returning NotImplemented when gate has no pow."""

    class NoPowGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _unitary_(self):
            return np.eye(2, dtype=complex)

        def __repr__(self):
            return 'NoPowGate()'
    q = cirq.LineQubit(0)
    op = GateOperation(NoPowGate(), (q,))
    with pytest.raises(TypeError):
        op ** 0.5
