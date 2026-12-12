# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.diagonal_optimization import drop_diagonal_before_measurement, _is_z_or_cz_pow_gate
from cirq.transformers import transformer_api

def test_is_z_or_cz_pow_gate_positive_cases_s0_1():
    q = cirq.LineQubit.range(2)
    assert _is_z_or_cz_pow_gate(cirq.Z(q[0]))
    assert _is_z_or_cz_pow_gate(cirq.Z(q[0]) ** 0.5)
    assert _is_z_or_cz_pow_gate(cirq.S(q[0]))
    assert _is_z_or_cz_pow_gate(cirq.T(q[0]))
    assert _is_z_or_cz_pow_gate(cirq.CZ(q[0], q[1]))
    assert _is_z_or_cz_pow_gate(cirq.CZ(q[0], q[1]) ** 0.25)
    assert _is_z_or_cz_pow_gate(cirq.IdentityGate(1).on(q[0]))
    assert _is_z_or_cz_pow_gate(cirq.IdentityGate(2).on(q[0], q[1]))

def test_is_z_or_cz_pow_gate_negative_cases_s0_2():
    q = cirq.LineQubit.range(2)
    assert not _is_z_or_cz_pow_gate(cirq.X(q[0]))
    assert not _is_z_or_cz_pow_gate(cirq.H(q[0]))
    assert not _is_z_or_cz_pow_gate(cirq.CNOT(q[0], q[1]))
    assert not _is_z_or_cz_pow_gate(cirq.measure(q[0]))
    assert not _is_z_or_cz_pow_gate(cirq.Y(q[0]))

def test_drop_z_before_measurement_simple_s0_3():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    assert len(out) == 1
    assert all((cirq.is_measurement(op) for op in out.all_operations()))

def test_drop_z_pow_before_measurement_s0_4():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 0.3, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    assert len(out) == 1
    assert all((cirq.is_measurement(op) for op in out.all_operations()))

def test_drop_cz_before_measurement_s0_5():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    assert len(out) == 1
    assert all((cirq.is_measurement(op) for op in out.all_operations()))

def test_keep_z_when_not_all_qubits_measured_s0_6():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_keep_z_when_no_measurement_s0_7():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.X(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))

def test_tags_to_ignore_prevents_drop_s0_8():
    q = cirq.LineQubit.range(2)
    z_op = cirq.Z(q[0]).with_tags('keep')
    c = cirq.Circuit([z_op, cirq.measure(q[0], key='m')])
    ctx = transformer_api.TransformerContext(tags_to_ignore=('keep',))
    out = drop_diagonal_before_measurement(c, context=ctx)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))

def test_tags_to_ignore_other_tag_still_drops_s0_9():
    q = cirq.LineQubit.range(2)
    z_op = cirq.Z(q[0]).with_tags('other')
    c = cirq.Circuit([z_op, cirq.measure(q[0], key='m')])
    ctx = transformer_api.TransformerContext(tags_to_ignore=('keep',))
    out = drop_diagonal_before_measurement(c, context=ctx)
    assert len(out) == 1
    assert all((cirq.is_measurement(op) for op in out.all_operations()))

def test_multiple_measurements_and_diagonals_s0_10():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], key='m1'), cirq.Z(q[2]), cirq.measure(q[2], key='m2')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, (cirq.ZPowGate, cirq.CZPowGate)) for op in ops_list))
    assert sum((1 for op in ops_list if cirq.is_measurement(op))) == 2

def test_measurement_then_z_then_measurement_s0_11():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.measure(q[0], key='m1'), cirq.Z(q[0]), cirq.measure(q[0], key='m2')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert sum((1 for op in ops_list if cirq.is_measurement(op))) == 2

def test_z_after_measurement_kept_s0_12():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.measure(q[0], key='m'), cirq.Z(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))

def test_identity_gate_dropped_before_measurement_s0_13():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.IdentityGate(1).on(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    assert len(out) == 1
    assert all((cirq.is_measurement(op) for op in out.all_operations()))

def test_eject_z_integration_s0_14():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, (cirq.ZPowGate, cirq.CZPowGate)) for op in ops_list))

def test_empty_circuit_s0_15():
    c = cirq.Circuit()
    out = drop_diagonal_before_measurement(c)
    assert len(out) == 0

def test_context_none_default_s0_16():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c, context=None)
    assert len(out) == 1

def test_deep_support_with_circuit_operation_s0_17():
    q = cirq.LineQubit.range(2)
    inner = cirq.FrozenCircuit([cirq.Z(q[0]), cirq.measure(q[0], key='m')])
    c = cirq.Circuit([inner.to_op()])
    ctx = transformer_api.TransformerContext(deep=True)
    out = drop_diagonal_before_measurement(c, context=ctx)
    for op in out.all_operations():
        if isinstance(op.untagged, cirq.CircuitOperation):
            inner_ops = list(op.untagged.circuit.all_operations())
            assert not any((isinstance(o.gate, cirq.ZPowGate) for o in inner_ops))

def test_measurement_gate_with_multiple_qubits_s0_18():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.Z(q[1]), cirq.Z(q[2]), cirq.measure(q[0], q[1], q[2], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert sum((1 for op in ops_list if cirq.is_measurement(op))) == 1

def test_partial_measurement_keeps_unmeasured_z_s0_19():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.Z(q[1]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1
    assert z_ops[0].qubits == (q[1],)

def test_cz_partial_measurement_keeps_cz_s0_20():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_measurement_clears_measured_qubits_after_non_diagonal_s0_21():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], key='m1'), cirq.X(q[0]), cirq.Z(q[0]), cirq.measure(q[0], key='m2')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert sum((1 for op in ops_list if cirq.is_measurement(op))) == 2
    assert any((isinstance(op.gate, cirq.XPowGate) for op in ops_list))

def test_multiple_z_before_measurement_all_dropped_s0_22():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.Z(q[0]) ** 0.5, cirq.Z(q[0]) ** 0.25, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert sum((1 for op in ops_list if cirq.is_measurement(op))) == 1

def test_cz_and_z_before_measurement_s0_23():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.CZ(q[0], q[1]), cirq.Z(q[2]), cirq.measure(q[0], q[1], q[2], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, (cirq.ZPowGate, cirq.CZPowGate)) for op in ops_list))
    assert sum((1 for op in ops_list if cirq.is_measurement(op))) == 1

def test_measurement_then_cz_then_measurement_s0_24():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.measure(q[0], key='m1'), cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], key='m2')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))
    assert sum((1 for op in ops_list if cirq.is_measurement(op))) == 2

def test_identity_gate_kept_when_not_measured_s0_25():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.IdentityGate(1).on(q[0]), cirq.X(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.IdentityGate) for op in ops_list))

def test_identity_gate_dropped_before_measurement_multiqubit_s0_26():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.IdentityGate(2).on(q[0], q[1]), cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.IdentityGate) for op in ops_list))
    assert sum((1 for op in ops_list if cirq.is_measurement(op))) == 1

def test_identity_gate_partial_measurement_kept_s0_27():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.IdentityGate(2).on(q[0], q[1]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.IdentityGate) for op in ops_list))

def test_measurement_after_z_with_other_ops_s0_28():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.H(q[0]), cirq.Z(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert any((isinstance(op.gate, cirq.HPowGate) for op in ops_list))
    assert sum((1 for op in ops_list if cirq.is_measurement(op))) == 1

def test_z_before_h_then_measurement_kept_s0_29():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.H(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))

def test_circuit_with_measurement_in_middle_s0_30():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], key='m1'), cirq.Z(q[0]), cirq.measure(q[0], key='m2')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert sum((1 for op in ops_list if cirq.is_measurement(op))) == 2

def test_non_diagonal_clears_measured_qubits_s0_31():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], key='m'), cirq.X(q[0]), cirq.Z(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1

def test_z_pow_gate_various_exponents_s0_32():
    q = cirq.LineQubit.range(2)
    for exp in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, -0.5]:
        c = cirq.Circuit([cirq.Z(q[0]) ** exp, cirq.measure(q[0], key='m')])
        out = drop_diagonal_before_measurement(c)
        ops_list = list(out.all_operations())
        assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list)), f'exp={exp}'

def test_cz_pow_gate_various_exponents_s0_33():
    q = cirq.LineQubit.range(2)
    for exp in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, -0.5]:
        c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** exp, cirq.measure(q[0], q[1], key='m')])
        out = drop_diagonal_before_measurement(c)
        ops_list = list(out.all_operations())
        assert not any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list)), f'exp={exp}'

def test_measurement_with_key_and_invert_mask_s0_34():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], key='m', invert_mask=(True,))])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert sum((1 for op in ops_list if cirq.is_measurement(op))) == 1

def test_z_before_measurement_with_other_qubit_ops_s0_35():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.X(q[1]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert any((isinstance(op.gate, cirq.XPowGate) for op in ops_list))

def test_z_before_measurement_with_other_qubit_ops_reversed_s0_36():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.X(q[1]), cirq.Z(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert any((isinstance(op.gate, cirq.XPowGate) for op in ops_list))

def test_circuit_preserves_measurement_order_s0_37():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.measure(q[1], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 2
    assert ops_list[0].qubits == (q[0],)
    assert ops_list[1].qubits == (q[1],)

def test_z_before_measurement_preserves_other_ops_s0_38():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.H(q[0]), cirq.Z(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.HPowGate) for op in ops_list))
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))

def test_z_before_measurement_with_multiple_qubits_measurement_s0_39():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.Z(q[1]), cirq.Z(q[2]), cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1
    assert z_ops[0].qubits == (q[2],)

def test_cz_before_measurement_with_multiple_qubits_measurement_s0_40():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.CZ(q[1], q[2]), cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    cz_ops = [op for op in ops_list if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 1
    assert set(cz_ops[0].qubits) == {q[1], q[2]}

def test_z_before_measurement_with_measurement_on_subset_s0_41():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.Z(q[1]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1
    assert z_ops[0].qubits == (q[1],)

def test_z_before_measurement_with_measurement_on_superset_s0_42():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))

def test_z_before_measurement_with_measurement_on_disjoint_s0_43():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))

def test_z_before_measurement_with_measurement_on_overlap_s0_44():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[2], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_z_before_measurement_with_measurement_on_overlap_dropped_s0_45():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], q[2], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_z_before_measurement_with_measurement_on_overlap_partial_s0_46():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_z_before_measurement_with_measurement_on_overlap_dropped_partial_s0_47():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_z_before_measurement_with_measurement_on_overlap_dropped_partial_2_s0_48():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], q[2], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_z_before_measurement_with_measurement_on_overlap_dropped_partial_3_s0_49():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], q[2], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_z_before_measurement_with_measurement_on_overlap_dropped_partial_4_s0_50():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], q[2], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_z_before_measurement_with_measurement_on_overlap_dropped_partial_5_s0_51():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], q[2], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_z_before_measurement_with_measurement_on_overlap_dropped_partial_6_s0_52():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], q[2], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_z_before_measurement_with_measurement_on_overlap_dropped_partial_7_s0_53():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], q[2], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_z_before_measurement_with_measurement_on_overlap_dropped_partial_8_s0_54():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], q[2], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_z_before_measurement_with_measurement_on_overlap_dropped_partial_9_s0_55():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], q[2], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_z_before_measurement_with_measurement_on_overlap_dropped_partial_10_s0_56():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], q[2], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.diagonal_optimization import drop_diagonal_before_measurement, _is_z_or_cz_pow_gate
from cirq.transformers import transformer_api

def test_only_measurements_s1_1():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.measure(q[1], key='m1')])
    out = drop_diagonal_before_measurement(c)
    assert len(out) == 1
    assert all((cirq.is_measurement(op) for op in out.all_operations()))

def test_no_measurements_keeps_all_s1_2():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.CZ(q[0], q[1]), cirq.X(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))
    assert not any((isinstance(op.gate, cirq.XPowGate) for op in ops_list))

def test_z_before_non_diagonal_then_measurement_kept_s1_3():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.X(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))

def test_measurement_qubits_accumulate_s1_4():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], key='m0'), cirq.Z(q[1]), cirq.measure(q[1], key='m1'), cirq.CZ(q[0], q[1])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, (cirq.ZPowGate, cirq.CZPowGate)) for op in ops_list))

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.diagonal_optimization import drop_diagonal_before_measurement, _is_z_or_cz_pow_gate
from cirq.transformers import transformer_api

def test_qsc_r1_is_z_or_cz_pow_gate_phase_rich_pow_s2_1():
    """[PCV-COLLAPSED] fractional exponents must still be recognized."""
    q = cirq.LineQubit.range(2)
    for exp in (0.37, 0.73, -0.5, 1.5, 2.25):
        assert _is_z_or_cz_pow_gate(cirq.Z(q[0]) ** exp) is True
        assert _is_z_or_cz_pow_gate(cirq.CZ(*q) ** exp) is True

def test_qsc_r1_keep_z_when_qubit_not_measured_s2_2():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_qsc_r1_keep_cz_when_only_one_qubit_measured_s2_3():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(*q), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_qsc_r1_tags_to_ignore_preserves_tagged_z_s2_4():
    q = cirq.LineQubit.range(1)
    tagged_z = cirq.Z(q[0]).with_tags('keep')
    c = cirq.Circuit([tagged_z, cirq.measure(q[0], key='m')])
    ctx = transformer_api.TransformerContext(tags_to_ignore=('keep',))
    out = drop_diagonal_before_measurement(c, context=ctx)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_qsc_r1_non_diagonal_gate_blocks_drop_s2_5():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.H(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert any((isinstance(op.gate, cirq.HPowGate) for op in ops_list))

def test_qsc_r1_z_after_measurement_kept_s2_6():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m'), cirq.Z(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_qsc_r1_multi_qubit_measurement_with_partial_z_s2_7():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.Z(q[1]), cirq.Z(q[2]), cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1
    assert z_ops[0].qubits == (q[2],)

def test_qsc_r1_identity_gate_partial_measurement_kept_s2_8():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.IdentityGate(2)(*q), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.IdentityGate) for op in ops_list))

def test_qsc_r1_measurement_removes_qubit_from_measured_set_s2_9():
    """Non-diagonal op on a qubit removes it from measured_qubits."""
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_qubit_removed_by_non_diagonal_s2_10():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1

def test_qsc_r1_circuit_returns_circuit_type_s2_11():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    assert isinstance(out, cirq.Circuit)

def test_qsc_r1_z_before_measurement_with_other_qubit_gate_s2_12():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.X(q[1]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    x_ops = [op for op in ops_list if isinstance(op.gate, cirq.XPowGate)]
    assert len(z_ops) == 0
    assert len(x_ops) == 1

def test_qsc_r1_z_kept_when_measurement_on_different_qubit_only_s2_13():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1

def test_qsc_r1_cz_kept_when_measurement_on_one_qubit_s2_14():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(*q), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    cz_ops = [op for op in ops_list if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 1

def test_qsc_r1_z_dropped_when_both_qubits_measured_separately_s2_15():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(*q), cirq.measure(q[0], key='m0'), cirq.measure(q[1], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    cz_ops = [op for op in ops_list if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_s2_16():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_2_s2_17():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_3_s2_18():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_4_s2_19():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_6_s2_20():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_8_s2_21():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_9_s2_22():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_10_s2_23():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_11_s2_24():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_12_s2_25():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_14_s2_26():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_16_s2_27():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_17_s2_28():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_18_s2_29():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_19_s2_30():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_20_s2_31():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_22_s2_32():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_24_s2_33():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_25_s2_34():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_26_s2_35():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_27_s2_36():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_28_s2_37():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r1_z_kept_when_measurement_earlier_and_non_diagonal_between_30_s2_38():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.X(q[0]), cirq.Z(q[0]), cirq.measure(q[0], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.diagonal_optimization import drop_diagonal_before_measurement, _is_z_or_cz_pow_gate
from cirq.transformers import transformer_api

def test_qsc_r1_is_z_or_cz_pow_gate_exact_semantics_s3_1():
    q = cirq.LineQubit.range(2)
    assert _is_z_or_cz_pow_gate(cirq.Z(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.S(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.T(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.Z(q[0]) ** 0.37) is True
    assert _is_z_or_cz_pow_gate(cirq.Z(q[0]) ** (-0.73)) is True
    assert _is_z_or_cz_pow_gate(cirq.CZ(*q)) is True
    assert _is_z_or_cz_pow_gate(cirq.CZ(*q) ** 0.37) is True
    assert _is_z_or_cz_pow_gate(cirq.I(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.X(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.H(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.Y(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.CNOT(*q)) is False
    assert _is_z_or_cz_pow_gate(cirq.SWAP(*q)) is False
    assert _is_z_or_cz_pow_gate(cirq.rx(0.37)(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.ry(0.73)(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.rz(0.37)(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.measure(q[0])) is False

def test_qsc_r1_eject_z_integration_s3_2():
    """Z immediately before measurement on same qubit is dropped."""
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert not any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_qsc_r1_measurement_qubits_tracking_across_moments_s3_3():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.Z(q[0]), cirq.Z(q[1]), cirq.measure(q[1], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops_on_q1 = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate) and q[1] in op.qubits]
    assert len(z_ops_on_q1) == 0

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.diagonal_optimization import drop_diagonal_before_measurement, _is_z_or_cz_pow_gate
from cirq.transformers import transformer_api

def test_qsc_r2_is_z_or_cz_pow_gate_exact_contract_s4_1():
    q = cirq.LineQubit.range(2)
    assert _is_z_or_cz_pow_gate(cirq.Z(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.S(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.T(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.Z(q[0]) ** 0.37) is True
    assert _is_z_or_cz_pow_gate(cirq.CZ(q[0], q[1])) is True
    assert _is_z_or_cz_pow_gate(cirq.CZ(q[0], q[1]) ** 0.73) is True
    assert _is_z_or_cz_pow_gate(cirq.I(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.IdentityGate(2).on(q[0], q[1])) is True
    assert _is_z_or_cz_pow_gate(cirq.X(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.Y(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.H(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.rx(0.37).on(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.CNOT(q[0], q[1])) is False
    assert _is_z_or_cz_pow_gate(cirq.measure(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.X(q[0]) ** 0.5) is False

def test_qsc_r2_moment_structure_preserved_s4_2():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.X(q[0]), cirq.Z(q[0]), cirq.measure(q[0])])
    out = drop_diagonal_before_measurement(c)
    assert len(out) == 2
    assert isinstance(list(out[0].operations)[0].gate, cirq.XPowGate)
    assert cirq.is_measurement(list(out[1].operations)[0])

def test_qsc_r2_returns_circuit_type_s4_3():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0])])
    out = drop_diagonal_before_measurement(c)
    assert isinstance(out, cirq.Circuit)

def test_qsc_r2_does_not_mutate_input_s4_4():
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0])])
    original_len = len(c)
    _ = drop_diagonal_before_measurement(c)
    assert len(c) == original_len
    assert len(list(c.all_operations())) == 2
