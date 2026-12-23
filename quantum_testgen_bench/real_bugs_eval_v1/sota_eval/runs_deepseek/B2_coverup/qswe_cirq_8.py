# === Segment 0 ===
import cirq
import pytest

def test_drop_diagonal_before_measurement_simple_z_s0_1():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.H(q0), cirq.Z(q0), cirq.measure(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert optimized == cirq.Circuit(cirq.H(q0), cirq.measure(q0))

def test_drop_diagonal_before_measurement_z_cz_both_measured_s0_2():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Z(q0), cirq.CZ(q0, q1), cirq.measure(q0), cirq.measure(q1))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert optimized == cirq.Circuit(cirq.measure(q0), cirq.measure(q1))

def test_drop_diagonal_before_measurement_z_cz_only_one_measured_s0_3():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Z(q0), cirq.CZ(q0, q1), cirq.measure(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert cirq.CZ(q0, q1) in optimized.all_operations()
    assert cirq.measure(q0) in optimized.all_operations()
    assert cirq.Z(q0) not in optimized.all_operations()

def test_drop_diagonal_before_measurement_non_diagonal_breaks_chain_s0_4():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q0), cirq.X(q0), cirq.measure(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert cirq.Z(q0) not in optimized.all_operations()
    assert cirq.measure(q0) in optimized.all_operations()
    assert any((isinstance(op.gate, cirq.PhasedXPowGate) for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_tags_to_ignore_s0_5():
    q0 = cirq.LineQubit(0)
    tag = 'ignore_me'
    circuit = cirq.Circuit(cirq.Z(q0).with_tags(tag), cirq.measure(q0))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.Z and tag in op.tags for op in optimized.all_operations()))
    assert cirq.measure(q0) in optimized.all_operations()

def test_drop_diagonal_before_measurement_identity_gate_s0_6():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.I(q0), cirq.measure(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert cirq.I(q0) not in optimized.all_operations()
    assert cirq.measure(q0) in optimized.all_operations()

def test_drop_diagonal_before_measurement_no_measurement_s0_7():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q0), cirq.H(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert cirq.Z(q0) in optimized.all_operations()
    assert cirq.H(q0) in optimized.all_operations()

def test_drop_diagonal_before_measurement_empty_circuit_s0_8():
    circuit = cirq.Circuit()
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert optimized == cirq.Circuit()

def test_drop_diagonal_before_measurement_context_none_s0_9():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Z(q0), cirq.measure(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=None)
    assert optimized == cirq.Circuit(cirq.measure(q0))

def test_drop_diagonal_before_measurement_s_gate_s0_10():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.S(q0), cirq.measure(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert optimized == cirq.Circuit(cirq.measure(q0))

def test_drop_diagonal_before_measurement_t_gate_s0_11():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.T(q0), cirq.measure(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert optimized == cirq.Circuit(cirq.measure(q0))

def test_drop_diagonal_before_measurement_rz_gate_s0_12():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.rz(0.5)(q0), cirq.measure(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert optimized == cirq.Circuit(cirq.measure(q0))

def test_drop_diagonal_before_measurement_cz_pow_gate_s0_13():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CZ(q0, q1) ** 0.5, cirq.measure(q0), cirq.measure(q1))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert optimized == cirq.Circuit(cirq.measure(q0), cirq.measure(q1))

def test_drop_diagonal_before_measurement_moment_with_only_removed_ops_s0_14():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.Moment(cirq.Z(q0)), cirq.Moment(cirq.measure(q0)))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert len(optimized) == 1
    assert optimized == cirq.Circuit(cirq.measure(q0))

def test_drop_diagonal_before_measurement_multiple_measurements_s0_15():
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Z(q0), cirq.Z(q1), cirq.CZ(q0, q1), cirq.measure(q0), cirq.measure(q1), cirq.measure(q2))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert cirq.Z(q0) not in optimized.all_operations()
    assert cirq.Z(q1) not in optimized.all_operations()
    assert cirq.CZ(q0, q1) not in optimized.all_operations()
    assert cirq.measure(q0) in optimized.all_operations()
    assert cirq.measure(q1) in optimized.all_operations()
    assert cirq.measure(q2) in optimized.all_operations()

def test_drop_diagonal_before_measurement_measurement_then_diagonal_s0_16():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.measure(q0), cirq.Z(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert cirq.measure(q0) in optimized.all_operations()
    assert cirq.Z(q0) in optimized.all_operations()

def test_drop_diagonal_before_measurement_measurement_then_diagonal_then_measurement_s0_17():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.measure(q0), cirq.Z(q0), cirq.measure(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert cirq.Z(q0) not in optimized.all_operations()
    assert len(list(optimized.all_operations())) == 2

def test_drop_diagonal_before_measurement_ignored_tag_on_cz_s0_18():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.CZ(q0, q1).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.CZ and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_ignored_tag_on_z_s0_19():
    q0 = cirq.LineQubit(0)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.Z(q0).with_tags(tag), cirq.measure(q0))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.Z and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_ignored_tag_on_measurement_s0_20():
    q0 = cirq.LineQubit(0)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.Z(q0), cirq.measure(q0).with_tags(tag))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert cirq.measure(q0).with_tags(tag) in optimized.all_operations()

def test_drop_diagonal_before_measurement_measurement_gate_multi_qubit_s0_21():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Z(q0), cirq.Z(q1), cirq.measure(q0, q1))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert cirq.Z(q0) not in optimized.all_operations()
    assert cirq.Z(q1) not in optimized.all_operations()
    assert cirq.measure(q0, q1) in optimized.all_operations()

def test_drop_diagonal_before_measurement_measurement_gate_multi_qubit_partial_s0_22():
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Z(q0), cirq.Z(q1), cirq.Z(q2), cirq.measure(q0, q1))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert cirq.Z(q0) not in optimized.all_operations()
    assert cirq.Z(q1) not in optimized.all_operations()
    assert cirq.Z(q2) in optimized.all_operations()
    assert cirq.measure(q0, q1) in optimized.all_operations()

def test_drop_diagonal_before_measurement_identity_on_unmeasured_qubit_s0_23():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.I(q0), cirq.I(q1), cirq.measure(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert cirq.I(q0) not in optimized.all_operations()
    assert cirq.I(q1) in optimized.all_operations()
    assert cirq.measure(q0) in optimized.all_operations()

def test_drop_diagonal_before_measurement_identity_on_unmeasured_qubit_only_s0_24():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.I(q0), cirq.H(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert cirq.I(q0) in optimized.all_operations()
    assert cirq.H(q0) in optimized.all_operations()

def test_drop_diagonal_before_measurement_identity_after_measurement_s0_25():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.measure(q0), cirq.I(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert cirq.measure(q0) in optimized.all_operations()
    assert cirq.I(q0) in optimized.all_operations()

def test_drop_diagonal_before_measurement_identity_between_measurements_s0_26():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.measure(q0), cirq.I(q0), cirq.measure(q0))
    optimized = cirq.drop_diagonal_before_measurement(circuit)
    assert cirq.I(q0) not in optimized.all_operations()
    assert len(list(optimized.all_operations())) == 2

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_s0_27():
    q0 = cirq.LineQubit(0)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_unmeasured_s0_28():
    q0 = cirq.LineQubit(0)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.H(q0))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_after_measurement_s0_29():
    q0 = cirq.LineQubit(0)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.measure(q0), cirq.I(q0).with_tags(tag))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_between_measurements_s0_30():
    q0 = cirq.LineQubit(0)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.measure(q0), cirq.I(q0).with_tags(tag), cirq.measure(q0))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_measured_s0_31():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_s0_32():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_2_s0_33():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_3_s0_34():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_4_s0_35():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_5_s0_36():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_6_s0_37():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_7_s0_38():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_8_s0_39():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_9_s0_40():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_10_s0_41():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_11_s0_42():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_12_s0_43():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_13_s0_44():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_14_s0_45():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_15_s0_46():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_16_s0_47():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_17_s0_48():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_18_s0_49():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_19_s0_50():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_20_s0_51():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_21_s0_52():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_22_s0_53():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_23_s0_54():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_24_s0_55():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_25_s0_56():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_26_s0_57():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_27_s0_58():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_28_s0_59():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_29_s0_60():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_30_s0_61():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_31_s0_62():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_32_s0_63():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_33_s0_64():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_34_s0_65():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_35_s0_66():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_36_s0_67():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_37_s0_68():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_38_s0_69():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_39_s0_70():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_40_s0_71():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_41_s0_72():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_42_s0_73():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_43_s0_74():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_44_s0_75():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_45_s0_76():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_46_s0_77():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_47_s0_78():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_48_s0_79():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_49_s0_80():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))

def test_drop_diagonal_before_measurement_identity_with_ignored_tag_and_other_qubit_not_measured_50_s0_81():
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'keep'
    circuit = cirq.Circuit(cirq.I(q0).with_tags(tag), cirq.measure(q0), cirq.measure(q1))
    context = cirq.TransformerContext(tags_to_ignore=(tag,))
    optimized = cirq.drop_diagonal_before_measurement(circuit, context=context)
    assert any((op.gate == cirq.I and tag in op.tags for op in optimized.all_operations()))
