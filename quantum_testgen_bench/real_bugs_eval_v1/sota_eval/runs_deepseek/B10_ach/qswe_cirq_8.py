# === Segment 0 ===
import pytest
import cirq
from cirq.transformers import diagonal_optimization
from cirq.transformers.diagonal_optimization import drop_diagonal_before_measurement, _is_z_or_cz_pow_gate

def test_is_z_or_cz_pow_gate_recognizes_z_s0_1():
    q = cirq.LineQubit(0)
    assert _is_z_or_cz_pow_gate(cirq.Z(q))
    assert _is_z_or_cz_pow_gate(cirq.S(q))
    assert _is_z_or_cz_pow_gate(cirq.T(q))
    assert _is_z_or_cz_pow_gate(cirq.Z(q) ** 0.5)

def test_is_z_or_cz_pow_gate_recognizes_cz_s0_2():
    q0, q1 = cirq.LineQubit.range(2)
    assert _is_z_or_cz_pow_gate(cirq.CZ(q0, q1))
    assert _is_z_or_cz_pow_gate(cirq.CZ(q0, q1) ** 0.5)

def test_is_z_or_cz_pow_gate_recognizes_identity_s0_3():
    q = cirq.LineQubit(0)
    assert _is_z_or_cz_pow_gate(cirq.I(q))

def test_is_z_or_cz_pow_gate_rejects_other_gates_s0_4():
    q0, q1 = cirq.LineQubit.range(2)
    assert not _is_z_or_cz_pow_gate(cirq.X(q0))
    assert not _is_z_or_cz_pow_gate(cirq.H(q0))
    assert not _is_z_or_cz_pow_gate(cirq.CNOT(q0, q1))
    assert not _is_z_or_cz_pow_gate(cirq.measure(q0))

def test_drop_diagonal_before_measurement_drops_z_before_measure_s0_5():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.measure(q))
    result = drop_diagonal_before_measurement(circuit)
    assert result == cirq.Circuit(cirq.measure(q))

def test_drop_diagonal_before_measurement_drops_cz_before_measure_s0_6():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CZ(q0, q1), cirq.measure(q0, q1))
    result = drop_diagonal_before_measurement(circuit)
    assert result == cirq.Circuit(cirq.measure(q0, q1))

def test_drop_diagonal_before_measurement_keeps_z_without_measurement_s0_7():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q))
    result = drop_diagonal_before_measurement(circuit)
    assert result == circuit

def test_drop_diagonal_before_measurement_keeps_z_before_non_measurement_gate_s0_8():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.X(q), cirq.measure(q))
    result = drop_diagonal_before_measurement(circuit)
    ops_list = [op for moment in result for op in moment]
    assert cirq.measure(q) in ops_list
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert len(ops_list) == 2

def test_drop_diagonal_before_measurement_keeps_z_on_unmeasured_qubit_s0_9():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Z(q0), cirq.measure(q1))
    result = drop_diagonal_before_measurement(circuit)
    assert cirq.Z(q0) in [op for moment in result for op in moment]

def test_drop_diagonal_before_measurement_drops_multiple_z_before_measure_s0_10():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.S(q), cirq.measure(q))
    result = drop_diagonal_before_measurement(circuit)
    assert result == cirq.Circuit(cirq.measure(q))

def test_drop_diagonal_before_measurement_drops_cz_then_z_before_measure_s0_11():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CZ(q0, q1), cirq.Z(q0), cirq.measure(q0, q1))
    result = drop_diagonal_before_measurement(circuit)
    assert result == cirq.Circuit(cirq.measure(q0, q1))

def test_drop_diagonal_before_measurement_keeps_ignored_tagged_z_s0_12():
    q = cirq.LineQubit(0)
    tagged_z = cirq.Z(q).with_tags('keep')
    circuit = cirq.Circuit(tagged_z, cirq.measure(q))
    context = cirq.TransformerContext(tags_to_ignore=('keep',))
    result = drop_diagonal_before_measurement(circuit, context=context)
    assert tagged_z in [op for moment in result for op in moment]

def test_drop_diagonal_before_measurement_drops_untagged_z_with_ignore_context_s0_13():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.measure(q))
    context = cirq.TransformerContext(tags_to_ignore=('keep',))
    result = drop_diagonal_before_measurement(circuit, context=context)
    assert result == cirq.Circuit(cirq.measure(q))

def test_drop_diagonal_before_measurement_empty_circuit_s0_14():
    circuit = cirq.Circuit()
    result = drop_diagonal_before_measurement(circuit)
    assert result == cirq.Circuit()

def test_drop_diagonal_before_measurement_only_measurements_s0_15():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.measure(q0), cirq.measure(q1))
    result = drop_diagonal_before_measurement(circuit)
    assert result == circuit

def test_drop_diagonal_before_measurement_preserves_non_diagonal_gates_s0_16():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.H(q), cirq.X(q), cirq.measure(q))
    result = drop_diagonal_before_measurement(circuit)
    assert result == circuit

def test_drop_diagonal_before_measurement_returns_circuit_type_s0_17():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.measure(q))
    result = drop_diagonal_before_measurement(circuit)
    assert isinstance(result, cirq.Circuit)

def test_drop_diagonal_before_measurement_handles_mixed_qubits_s0_18():
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Z(q0), cirq.CZ(q0, q1), cirq.measure(q0, q1), cirq.Z(q2))
    result = drop_diagonal_before_measurement(circuit)
    ops_list = [op for moment in result for op in moment]
    assert cirq.Z(q2) in ops_list
    assert cirq.Z(q0) not in ops_list
    assert cirq.CZ(q0, q1) not in ops_list

def test_drop_diagonal_before_measurement_with_context_none_s0_19():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.measure(q))
    result = drop_diagonal_before_measurement(circuit, context=None)
    assert result == cirq.Circuit(cirq.measure(q))

def test_drop_diagonal_before_measurement_ejects_z_first_s0_20():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.X(q), cirq.measure(q))
    result = drop_diagonal_before_measurement(circuit)
    ops_list = [op for moment in result for op in moment]
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert cirq.measure(q) in ops_list
    assert len(ops_list) == 2

def test_drop_diagonal_before_measurement_identity_before_measure_s0_21():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.I(q), cirq.measure(q))
    result = drop_diagonal_before_measurement(circuit)
    assert result == cirq.Circuit(cirq.measure(q))

def test_drop_diagonal_before_measurement_multiple_measurements_same_qubit_s0_22():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.measure(q), cirq.Z(q), cirq.measure(q))
    result = drop_diagonal_before_measurement(circuit)
    ops_list = [op for moment in result for op in moment]
    assert cirq.Z(q) not in ops_list
    assert sum((1 for op in ops_list if cirq.is_measurement(op))) == 2

# === Segment 1 ===
import pytest
import cirq
from cirq.transformers import diagonal_optimization
from cirq.transformers import transformer_api

def test_drop_diagonal_before_measurement_empty_circuit_s1_1():
    circuit = cirq.Circuit()
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    assert result == cirq.Circuit()

def test_drop_diagonal_before_measurement_no_measurements_s1_2():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.CZ(q, cirq.LineQubit(1)))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    assert cirq.Z(q) in result.all_operations() or any((isinstance(op.gate, cirq.ZPowGate) for op in result.all_operations()))

def test_drop_diagonal_before_measurement_drops_z_before_measure_s1_3():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.measure(q))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_drop_diagonal_before_measurement_drops_cz_before_measure_s1_4():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CZ(q0, q1), cirq.measure(q0, q1))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_drop_diagonal_before_measurement_keeps_z_after_measure_s1_5():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.measure(q), cirq.Z(q))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 2
    assert cirq.is_measurement(ops_list[0])
    assert isinstance(ops_list[1].gate, cirq.ZPowGate)

def test_drop_diagonal_before_measurement_keeps_z_when_other_qubit_measured_s1_6():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Z(q0), cirq.measure(q1))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 2
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_drop_diagonal_before_measurement_keeps_cz_when_only_one_qubit_measured_s1_7():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CZ(q0, q1), cirq.measure(q0))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 2
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_drop_diagonal_before_measurement_respects_tags_to_ignore_s1_8():
    q = cirq.LineQubit(0)
    tagged_z = cirq.Z(q).with_tags('keep')
    circuit = cirq.Circuit(tagged_z, cirq.measure(q))
    context = transformer_api.TransformerContext(tags_to_ignore=('keep',))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit, context=context)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 2
    assert any(('keep' in op.tags for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_drop_diagonal_before_measurement_drops_untagged_when_other_tag_ignored_s1_9():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.measure(q))
    context = transformer_api.TransformerContext(tags_to_ignore=('other',))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit, context=context)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_drop_diagonal_before_measurement_identity_gate_dropped_s1_10():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.I(q), cirq.measure(q))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_drop_diagonal_before_measurement_multiple_measurements_s1_11():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Z(q0), cirq.Z(q1), cirq.measure(q0), cirq.measure(q1))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    ops_list = list(result.all_operations())
    assert all((cirq.is_measurement(op) for op in ops_list))
    assert len(ops_list) == 2

def test_drop_diagonal_before_measurement_z_pow_gate_variants_s1_12():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q) ** 0.5, cirq.measure(q))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_drop_diagonal_before_measurement_cz_pow_gate_variants_s1_13():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CZ(q0, q1) ** 0.5, cirq.measure(q0, q1))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_drop_diagonal_before_measurement_returns_circuit_type_s1_14():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.measure(q))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    assert isinstance(result, cirq.Circuit)

def test_drop_diagonal_before_measurement_context_none_default_s1_15():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.measure(q))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit, context=None)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_drop_diagonal_before_measurement_measurement_gate_with_tags_s1_16():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.measure(q).with_tags('m'))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])
    assert 'm' in ops_list[0].tags

def test_drop_diagonal_before_measurement_ignored_tag_on_measurement_still_drops_z_s1_17():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q), cirq.measure(q).with_tags('keep'))
    context = transformer_api.TransformerContext(tags_to_ignore=('keep',))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit, context=context)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_drop_diagonal_before_measurement_measurement_then_z_then_measurement_s1_18():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.measure(q), cirq.Z(q), cirq.measure(q))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    ops_list = list(result.all_operations())
    assert all((cirq.is_measurement(op) for op in ops_list))
    assert len(ops_list) == 2

def test_drop_diagonal_before_measurement_qubit_measured_then_other_gate_clears_s1_19():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Z(q0), cirq.measure(q0), cirq.X(q0), cirq.Z(q0))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    ops_list = list(result.all_operations())
    assert any((isinstance(op.gate, cirq.XPowGate) for op in ops_list))
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_drop_diagonal_before_measurement_deep_context_s1_20():
    q = cirq.LineQubit(0)
    subcircuit = cirq.Circuit(cirq.Z(q), cirq.measure(q))
    circuit = cirq.Circuit(cirq.CircuitOperation(subcircuit.freeze()))
    context = transformer_api.TransformerContext(deep=True)
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit, context=context)
    assert isinstance(result, cirq.Circuit)

def test_drop_diagonal_before_measurement_preserves_moment_structure_s1_21():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Moment(cirq.Z(q0), cirq.Z(q1)), cirq.Moment(cirq.measure(q0), cirq.measure(q1)))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    assert len(result) == 1
    assert cirq.is_measurement(list(result.all_operations())[0])

def test_drop_diagonal_before_measurement_empty_moments_removed_s1_22():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Moment(cirq.Z(q)), cirq.Moment(cirq.measure(q)))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    assert len(result) == 1
    assert all((len(m) > 0 for m in result))

def test_drop_diagonal_before_measurement_identity_gate_not_dropped_when_qubit_unmeasured_s1_23():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.I(q0), cirq.measure(q1))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 2
    assert any((isinstance(op.gate, cirq.IdentityGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_drop_diagonal_before_measurement_measurement_gate_qubits_updated_s1_24():
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Z(q0), cirq.Z(q1), cirq.measure(q0, q1), cirq.Z(q2), cirq.measure(q2))
    result = diagonal_optimization.drop_diagonal_before_measurement(circuit)
    ops_list = list(result.all_operations())
    assert all((cirq.is_measurement(op) for op in ops_list))
    assert len(ops_list) == 2
