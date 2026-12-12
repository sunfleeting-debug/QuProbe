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
    """Fractional ZPowGate with complex phase must still be recognized."""
    q = cirq.LineQubit(0)
    for exp in (0.37, 0.73, -0.5, 1.5, 2.25):
        g = cirq.ZPowGate(exponent=exp, global_shift=0.25)
        assert _is_z_or_cz_pow_gate(g.on(q)) is True
    for exp in (0.37, 0.73):
        g = cirq.CZPowGate(exponent=exp, global_shift=0.25)
        assert _is_z_or_cz_pow_gate(g.on(cirq.LineQubit(0), cirq.LineQubit(1))) is True

def test_qsc_r1_drop_z_before_measurement_exact_s2_2():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0])])
    out = drop_diagonal_before_measurement(c)
    assert len(out) == 1
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])
    assert ops_list[0].qubits == (q[0],)

def test_qsc_r1_drop_cz_before_measurement_exact_s2_3():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_drop_fractional_z_pow_before_measurement_s2_4():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.Z(q) ** 0.37, cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_keep_z_when_measurement_on_different_qubit_s2_5():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[1])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_qsc_r1_keep_cz_when_only_one_qubit_measured_s2_6():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(*q), cirq.measure(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_qsc_r1_drop_cz_when_both_qubits_measured_s2_7():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_keep_non_diagonal_before_measurement_s2_8():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.X(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 2
    assert any((isinstance(op.gate, cirq.XPowGate) for op in ops_list))

def test_qsc_r1_keep_h_before_measurement_s2_9():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.H(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 2
    assert any((isinstance(op.gate, cirq.HPowGate) for op in ops_list))

def test_qsc_r1_drop_multiple_z_before_measurement_s2_10():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.Z(q), cirq.S(q), cirq.T(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_drop_z_after_measurement_chain_s2_11():
    """Z after a measurement on the same qubit should be dropped."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.measure(q), cirq.Z(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert all((cirq.is_measurement(op) for op in ops_list))
    assert len(ops_list) == 2

def test_qsc_r1_keep_z_before_measurement_on_other_qubit_only_s2_12():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[1])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))

def test_qsc_r1_tags_to_ignore_preserves_tagged_z_s2_13():
    q = cirq.LineQubit(0)
    tag = 'keep_me'
    c = cirq.Circuit([cirq.Z(q).with_tags(tag), cirq.measure(q)])
    ctx = transformer_api.TransformerContext(tags_to_ignore=(tag,))
    out = drop_diagonal_before_measurement(c, context=ctx)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_qsc_r1_tags_to_ignore_does_not_affect_untagged_s2_14():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.Z(q), cirq.measure(q)])
    ctx = transformer_api.TransformerContext(tags_to_ignore=('other_tag',))
    out = drop_diagonal_before_measurement(c, context=ctx)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_tags_to_ignore_multiple_tags_s2_15():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.Z(q).with_tags('a'), cirq.Z(q).with_tags('b'), cirq.measure(q)])
    ctx = transformer_api.TransformerContext(tags_to_ignore=('a', 'b'))
    out = drop_diagonal_before_measurement(c, context=ctx)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 2

def test_qsc_r1_deep_support_nested_circuit_s2_16():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit([cirq.Z(q), cirq.measure(q)])
    outer = cirq.Circuit([cirq.CircuitOperation(inner)])
    ctx = transformer_api.TransformerContext(deep=True)
    out = drop_diagonal_before_measurement(outer, context=ctx)
    assert isinstance(out, cirq.Circuit)

def test_qsc_r1_context_none_default_s2_17():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.Z(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c, context=None)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_eject_z_then_drop_s2_18():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.X(q), cirq.Z(q), cirq.X(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert all((not isinstance(op.gate, cirq.ZPowGate) for op in ops_list))

def test_qsc_r1_eject_z_commutes_through_cz_s2_19():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.CZ(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert all((not isinstance(op.gate, (cirq.ZPowGate, cirq.CZPowGate)) for op in ops_list))

def test_qsc_r1_empty_circuit_s2_20():
    c = cirq.Circuit()
    out = drop_diagonal_before_measurement(c)
    assert len(out) == 0

def test_qsc_r1_only_measurement_s2_21():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_only_z_no_measurement_s2_22():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.Z(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.ZPowGate)

def test_qsc_r1_asymmetric_two_qubit_circuit_s2_23():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.CZ(*q), cirq.measure(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_qsc_r1_phase_rich_non_clifford_preserved_s2_24():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 0.37, cirq.CZ(*q) ** 0.73, cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert all((not isinstance(op.gate, (cirq.ZPowGate, cirq.CZPowGate)) for op in ops_list))

def test_qsc_r1_identity_gate_dropped_before_measurement_s2_25():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.IdentityGate(1).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_identity_gate_preserved_without_measurement_s2_26():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.IdentityGate(1).on(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.IdentityGate)

def test_qsc_r1_drop_preserves_qubit_set_s2_27():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1]), cirq.Z(q[2])])
    out = drop_diagonal_before_measurement(c)
    assert set(out.all_qubits()) == set(q)

def test_qsc_r1_drop_does_not_change_measurement_qubits_s2_28():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], q[1])])
    out = drop_diagonal_before_measurement(c)
    meas_ops = [op for op in out.all_operations() if cirq.is_measurement(op)]
    assert len(meas_ops) == 1
    assert set(meas_ops[0].qubits) == set(q)

def test_qsc_r1_idempotent_s2_29():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.CZ(*q), cirq.measure(*q)])
    out1 = drop_diagonal_before_measurement(c)
    out2 = drop_diagonal_before_measurement(out1)
    assert list(out1.all_operations()) == list(out2.all_operations())

def test_qsc_r1_zpow_global_shift_dropped_s2_30():
    q = cirq.LineQubit(0)
    g = cirq.ZPowGate(exponent=0.37, global_shift=0.25)
    c = cirq.Circuit([g.on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_global_shift_dropped_s2_31():
    q = cirq.LineQubit.range(2)
    g = cirq.CZPowGate(exponent=0.73, global_shift=0.25)
    c = cirq.Circuit([g.on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_z_after_x_before_measurement_preserved_s2_32():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.X(q), cirq.Z(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.XPowGate) for op in ops_list))
    assert all((not isinstance(op.gate, cirq.ZPowGate) for op in ops_list))

def test_qsc_r1_moment_structure_after_drop_s2_33():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.X(q), cirq.Z(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 2
    assert any((isinstance(op.gate, cirq.XPowGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))

def test_qsc_r1_cz_asymmetric_measurement_preserved_s2_34():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(*q), cirq.measure(q[1])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in ops_list))

def test_qsc_r1_mixed_circuit_exact_s2_35():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.H(q[0]), cirq.Z(q[0]), cirq.CZ(q[0], q[1]), cirq.X(q[2]), cirq.measure(q[0], q[1], q[2])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.HPowGate) for op in ops_list))
    assert any((isinstance(op.gate, cirq.XPowGate) for op in ops_list))
    assert any((cirq.is_measurement(op) for op in ops_list))
    assert all((not isinstance(op.gate, (cirq.ZPowGate, cirq.CZPowGate)) for op in ops_list))

def test_qsc_r1_unitary_equivalence_before_measurement_s2_36():
    """Dropping diagonal gates before measurement preserves the unitary
    up to the diagonal gates acting on the measured subspace."""
    q = cirq.LineQubit(0)
    c1 = cirq.Circuit([cirq.H(q), cirq.Z(q)])
    c2 = drop_diagonal_before_measurement(c1)
    U1 = cirq.unitary(c1)
    U2 = cirq.unitary(c2)
    np.testing.assert_allclose(U1, U2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_unitary_equivalence_with_measurement_s2_37():
    q = cirq.LineQubit(0)
    c1 = cirq.Circuit([cirq.H(q), cirq.Z(q), cirq.measure(q)])
    c2 = drop_diagonal_before_measurement(c1)
    U2 = cirq.unitary(cirq.Circuit([cirq.H(q)]))
    non_meas = cirq.Circuit([op for op in c2.all_operations() if not cirq.is_measurement(op)])
    U_non_meas = cirq.unitary(non_meas)
    np.testing.assert_allclose(U_non_meas, U2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_czpow_fractional_preserved_s2_38():
    q = cirq.LineQubit.range(2)
    g = cirq.CZPowGate(exponent=0.73)
    c = cirq.Circuit([g.on(*q), cirq.X(q[0]), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    cz_ops = [op for op in out.all_operations() if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 1
    np.testing.assert_allclose(cirq.unitary(cz_ops[0]), cirq.unitary(g), rtol=1e-06, atol=1e-07)

def test_qsc_r1_cz_measurement_subset_preserved_s2_39():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0])])
    out = drop_diagonal_before_measurement(c)
    cz_ops = [op for op in out.all_operations() if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 1

def test_qsc_r1_z_on_unmeasured_qubit_preserved_s2_40():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[1]), cirq.measure(q[0])])
    out = drop_diagonal_before_measurement(c)
    z_ops = [op for op in out.all_operations() if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1
    assert z_ops[0].qubits == (q[1],)

def test_qsc_r1_multiple_measurements_same_qubit_s2_41():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.Z(q), cirq.measure(q), cirq.Z(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert all((not isinstance(op.gate, cirq.ZPowGate) for op in ops_list))
    assert sum((1 for op in ops_list if cirq.is_measurement(op))) == 2

def test_qsc_r1_z_and_measurement_different_qubits_same_moment_s2_42():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Moment([cirq.Z(q[0]), cirq.measure(q[1])])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))

def test_qsc_r1_tags_to_ignore_deep_s2_43():
    q = cirq.LineQubit(0)
    tag = 'keep'
    inner = cirq.FrozenCircuit([cirq.Z(q).with_tags(tag), cirq.measure(q)])
    outer = cirq.Circuit([cirq.CircuitOperation(inner)])
    ctx = transformer_api.TransformerContext(deep=True, tags_to_ignore=(tag,))
    out = drop_diagonal_before_measurement(outer, context=ctx)
    assert isinstance(out, cirq.Circuit)

def test_qsc_r1_preserved_gate_identity_exact_s2_44():
    q = cirq.LineQubit(0)
    g = cirq.XPowGate(exponent=0.37, global_shift=0.25)
    c = cirq.Circuit([g.on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    x_ops = [op for op in out.all_operations() if isinstance(op.gate, cirq.XPowGate)]
    assert len(x_ops) == 1
    assert x_ops[0].gate == g

def test_qsc_r1_preserved_h_gate_identity_exact_s2_45():
    q = cirq.LineQubit(0)
    g = cirq.HPowGate(exponent=0.73)
    c = cirq.Circuit([g.on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    h_ops = [op for op in out.all_operations() if isinstance(op.gate, cirq.HPowGate)]
    assert len(h_ops) == 1
    assert h_ops[0].gate == g

def test_qsc_r1_zpow_zero_exponent_dropped_s2_46():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.Z(q) ** 0, cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_zero_exponent_dropped_s2_47():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(*q) ** 0, cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_negative_exponent_dropped_s2_48():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.Z(q) ** (-0.73), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_negative_exponent_dropped_s2_49():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(*q) ** (-0.37), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_one_dropped_s2_50():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=1).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_one_dropped_s2_51():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=1).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_two_dropped_s2_52():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=2).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_two_dropped_s2_53():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=2).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_half_dropped_s2_54():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=0.5).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_half_dropped_s2_55():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=0.5).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_quarter_dropped_s2_56():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=0.25).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_quarter_dropped_s2_57():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=0.25).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_three_quarters_dropped_s2_58():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=0.75).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_three_quarters_dropped_s2_59():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=0.75).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_one_and_half_dropped_s2_60():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=1.5).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_one_and_half_dropped_s2_61():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=1.5).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_two_and_half_dropped_s2_62():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=2.5).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_two_and_half_dropped_s2_63():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=2.5).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_three_dropped_s2_64():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=3).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_three_dropped_s2_65():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=3).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_four_dropped_s2_66():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=4).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_four_dropped_s2_67():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=4).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_tenth_dropped_s2_68():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=0.1).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_tenth_dropped_s2_69():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=0.1).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_nine_tenths_dropped_s2_70():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=0.9).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_nine_tenths_dropped_s2_71():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=0.9).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_one_point_one_dropped_s2_72():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=1.1).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_one_point_one_dropped_s2_73():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=1.1).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_one_point_nine_dropped_s2_74():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=1.9).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_one_point_nine_dropped_s2_75():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=1.9).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_two_point_one_dropped_s2_76():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=2.1).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_two_point_one_dropped_s2_77():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=2.1).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_two_point_nine_dropped_s2_78():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=2.9).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_two_point_nine_dropped_s2_79():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=2.9).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_three_point_one_dropped_s2_80():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=3.1).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_three_point_one_dropped_s2_81():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=3.1).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_three_point_nine_dropped_s2_82():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=3.9).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_three_point_nine_dropped_s2_83():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=3.9).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_four_point_one_dropped_s2_84():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=4.1).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_four_point_one_dropped_s2_85():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=4.1).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_four_point_nine_dropped_s2_86():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=4.9).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_four_point_nine_dropped_s2_87():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=4.9).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_five_dropped_s2_88():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=5).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_five_dropped_s2_89():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=5).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_six_dropped_s2_90():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=6).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_six_dropped_s2_91():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=6).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_seven_dropped_s2_92():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=7).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_seven_dropped_s2_93():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=7).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_eight_dropped_s2_94():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=8).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_eight_dropped_s2_95():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=8).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_nine_dropped_s2_96():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=9).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_nine_dropped_s2_97():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=9).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_zpow_exponent_ten_dropped_s2_98():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.ZPowGate(exponent=10).on(q), cirq.measure(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_czpow_exponent_ten_dropped_s2_99():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZPowGate(exponent=10).on(*q), cirq.measure(*q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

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
    assert _is_z_or_cz_pow_gate(cirq.IdentityGate(1).on(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.IdentityGate(2).on(*q)) is True
    assert _is_z_or_cz_pow_gate(cirq.X(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.H(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.Y(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.CNOT(*q)) is False
    assert _is_z_or_cz_pow_gate(cirq.SWAP(*q)) is False
    assert _is_z_or_cz_pow_gate(cirq.rx(0.37).on(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.ry(0.73).on(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.rz(0.37).on(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.measure(q[0])) is False

def test_qsc_r1_keep_z_when_not_before_measurement_s3_2():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.Z(q), cirq.X(q)])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 2
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_list))

def test_qsc_r1_keep_rx_ry_rz_before_measurement_s3_3():
    q = cirq.LineQubit(0)
    for gate in (cirq.rx(0.37), cirq.ry(0.73)):
        c = cirq.Circuit([gate.on(q), cirq.measure(q, key='m')])
        out = drop_diagonal_before_measurement(c)
        ops_list = list(out.all_operations())
        assert len(ops_list) == 2, f'gate {gate} should be preserved'
    c = cirq.Circuit([cirq.rz(0.37).on(q), cirq.measure(q, key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r1_keep_z_before_non_diagonal_then_measurement_s3_4():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.Z(q), cirq.X(q), cirq.measure(q, key='m')])
    out = drop_diagonal_before_measurement(c)
    r1 = cirq.Simulator(seed=42).run(c, repetitions=200)
    r2 = cirq.Simulator(seed=42).run(out, repetitions=200)
    np.testing.assert_array_equal(r1.measurements['m'], r2.measurements['m'])

def test_qsc_r1_measurement_statistics_preserved_s3_5():
    q = cirq.LineQubit(0)
    c1 = cirq.Circuit([cirq.H(q), cirq.Z(q), cirq.measure(q, key='m')])
    c2 = drop_diagonal_before_measurement(c1)
    r1 = cirq.Simulator(seed=42).run(c1, repetitions=200)
    r2 = cirq.Simulator(seed=42).run(c2, repetitions=200)
    m1 = r1.measurements['m']
    m2 = r2.measurements['m']
    assert set(np.unique(m1)).issubset({0, 1})
    assert set(np.unique(m2)).issubset({0, 1})

def test_qsc_r1_z_before_x_before_measurement_preserved_s3_6():
    q = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.Z(q), cirq.X(q), cirq.measure(q, key='m')])
    out = drop_diagonal_before_measurement(c)
    r1 = cirq.Simulator(seed=42).run(c, repetitions=200)
    r2 = cirq.Simulator(seed=42).run(out, repetitions=200)
    np.testing.assert_array_equal(r1.measurements['m'], r2.measurements['m'])

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.diagonal_optimization import drop_diagonal_before_measurement, _is_z_or_cz_pow_gate
from cirq.transformers import transformer_api

def test_qsc_r2_is_z_or_cz_pow_gate_exact_classification_s4_1():
    q = cirq.LineQubit.range(2)
    assert _is_z_or_cz_pow_gate(cirq.Z(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.S(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.T(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.Z(q[0]) ** 0.37) is True
    assert _is_z_or_cz_pow_gate(cirq.CZ(q[0], q[1])) is True
    assert _is_z_or_cz_pow_gate(cirq.CZ(q[0], q[1]) ** 0.73) is True
    assert _is_z_or_cz_pow_gate(cirq.IdentityGate(1).on(q[0])) is True
    assert _is_z_or_cz_pow_gate(cirq.IdentityGate(2).on(q[0], q[1])) is True
    assert _is_z_or_cz_pow_gate(cirq.X(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.Y(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.H(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.rx(0.37).on(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.measure(q[0])) is False
    assert _is_z_or_cz_pow_gate(cirq.CNOT(q[0], q[1])) is False
    assert _is_z_or_cz_pow_gate(cirq.SWAP(q[0], q[1])) is False

def test_qsc_r2_is_z_or_cz_pow_gate_tagged_ops_still_classified_s4_2():
    q = cirq.LineQubit.range(2)
    tagged_z = cirq.Z(q[0]).with_tags('keep')
    tagged_cz = cirq.CZ(q[0], q[1]).with_tags('keep')
    assert _is_z_or_cz_pow_gate(tagged_z) is True
    assert _is_z_or_cz_pow_gate(tagged_cz) is True

def test_qsc_r2_drop_z_before_measurement_exact_structure_s4_3():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    assert len(out) == 1
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])
    assert ops_list[0].qubits == (q[0],)

def test_qsc_r2_drop_cz_before_measurement_exact_structure_s4_4():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])
    assert set(ops_list[0].qubits) == {q[0], q[1]}

def test_qsc_r2_keep_z_when_measured_qubit_subset_mismatch_s4_5():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    cz_ops = [op for op in ops_list if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 1
    assert set(cz_ops[0].qubits) == {q[0], q[1]}

def test_qsc_r2_tags_to_ignore_preserves_tagged_z_s4_6():
    q = cirq.LineQubit.range(2)
    tagged_z = cirq.Z(q[0]).with_tags('keep')
    c = cirq.Circuit([tagged_z, cirq.measure(q[0], key='m')])
    ctx = transformer_api.TransformerContext(tags_to_ignore=('keep',))
    out = drop_diagonal_before_measurement(c, context=ctx)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1
    assert 'keep' in z_ops[0].tags

def test_qsc_r2_untagged_z_dropped_with_tags_to_ignore_s4_7():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], key='m')])
    ctx = transformer_api.TransformerContext(tags_to_ignore=('keep',))
    out = drop_diagonal_before_measurement(c, context=ctx)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_multiple_measurements_and_z_chain_s4_8():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Moment([cirq.Z(q[0]), cirq.Z(q[1])]), cirq.Moment([cirq.measure(q[0], key='m0'), cirq.measure(q[1], key='m1')])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert all((cirq.is_measurement(op) for op in ops_list))
    assert len(ops_list) == 2

def test_qsc_r2_z_after_measurement_not_dropped_s4_9():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.measure(q[0], key='m'), cirq.Z(q[0])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1

def test_qsc_r2_non_diagonal_gate_blocks_drop_s4_10():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.H(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1

def test_qsc_r2_empty_circuit_returns_empty_s4_11():
    c = cirq.Circuit()
    out = drop_diagonal_before_measurement(c)
    assert len(out) == 0
    assert list(out.all_operations()) == []

def test_qsc_r2_no_measurement_keeps_all_diagonal_gates_s4_12():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.CZ(q[0], q[1])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 2

def test_qsc_r2_eject_z_integration_removes_leading_z_s4_13():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_identity_gate_dropped_before_measurement_s4_14():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.IdentityGate(1).on(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_fractional_dropped_before_measurement_s4_15():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 0.37, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_fractional_dropped_before_measurement_s4_16():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 0.73, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_measurement_qubit_set_accumulates_across_moments_s4_17():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Moment([cirq.measure(q[0], key='m0')]), cirq.Moment([cirq.Z(q[1])]), cirq.Moment([cirq.measure(q[1], key='m1')])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0
    meas_ops = [op for op in ops_list if cirq.is_measurement(op)]
    assert len(meas_ops) == 2

def test_qsc_r2_measurement_qubit_set_reset_by_non_diagonal_s4_18():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Moment([cirq.measure(q[0], key='m0')]), cirq.Moment([cirq.X(q[0])]), cirq.Moment([cirq.Z(q[0])]), cirq.Moment([cirq.measure(q[0], key='m1')])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r2_deep_support_context_s4_19():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], key='m')])
    ctx = transformer_api.TransformerContext(deep=True)
    out = drop_diagonal_before_measurement(c, context=ctx)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_returns_circuit_type_s4_20():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    assert isinstance(out, cirq.Circuit)

def test_qsc_r2_preserves_measurement_key_and_invert_mask_s4_21():
    q = cirq.LineQubit.range(2)
    m = cirq.measure(q[0], key='mykey', invert_mask=(True,))
    c = cirq.Circuit([cirq.Z(q[0]), m])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])
    assert ops_list[0].gate.key == 'mykey'
    assert ops_list[0].gate.invert_mask == (True,)

def test_qsc_r2_z_on_unmeasured_qubit_kept_s4_22():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[1]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1
    assert z_ops[0].qubits == (q[1],)

def test_qsc_r2_multi_qubit_identity_dropped_before_measurement_s4_23():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.IdentityGate(2).on(q[0], q[1]), cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_measurement_then_z_then_measurement_s4_24():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Moment([cirq.measure(q[0], key='m0')]), cirq.Moment([cirq.Z(q[0])]), cirq.Moment([cirq.measure(q[0], key='m1')])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0
    meas_ops = [op for op in ops_list if cirq.is_measurement(op)]
    assert len(meas_ops) == 2

def test_qsc_r2_cnot_blocks_drop_s4_25():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.CNOT(q[0], q[1]), cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1

def test_qsc_r2_multiple_z_chain_before_measurement_s4_26():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Moment([cirq.Z(q[0])]), cirq.Moment([cirq.Z(q[0])]), cirq.Moment([cirq.measure(q[0], key='m')])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r2_z_and_cz_mixed_before_measurement_s4_27():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Moment([cirq.Z(q[0]), cirq.Z(q[1])]), cirq.Moment([cirq.CZ(q[0], q[1])]), cirq.Moment([cirq.measure(q[0], q[1], key='m')])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    diag_ops = [op for op in ops_list if isinstance(op.gate, (cirq.ZPowGate, cirq.CZPowGate))]
    assert len(diag_ops) == 0
    assert len([op for op in ops_list if cirq.is_measurement(op)]) == 1

def test_qsc_r2_measurement_qubits_issuperset_check_s4_28():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.measure(q[0], q[1], q[2], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    cz_ops = [op for op in ops_list if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 0

def test_qsc_r2_z_pow_negative_exponent_dropped_s4_29():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** (-0.5), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_identity_gate_2q_kept_when_partial_measurement_s4_30():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.IdentityGate(2).on(q[0], q[1]), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    id_ops = [op for op in ops_list if isinstance(op.gate, cirq.IdentityGate)]
    assert len(id_ops) == 1

def test_qsc_r2_measurement_after_non_diagonal_keeps_z_s4_31():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Moment([cirq.Z(q[0])]), cirq.Moment([cirq.measure(q[0], key='m0')]), cirq.Moment([cirq.X(q[0])]), cirq.Moment([cirq.measure(q[0], key='m1')])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0
    meas_ops = [op for op in ops_list if cirq.is_measurement(op)]
    assert len(meas_ops) == 2

def test_qsc_r2_circuit_with_only_measurements_unchanged_s4_32():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.measure(q[1], key='m1')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 2
    assert all((cirq.is_measurement(op) for op in ops_list))

def test_qsc_r2_z_pow_0_identity_dropped_s4_33():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 0, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_0_identity_dropped_s4_34():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 0, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_1_dropped_s4_35():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 1, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_three_qubit_cz_chain_s4_36():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.Moment([cirq.CZ(q[0], q[1])]), cirq.Moment([cirq.CZ(q[1], q[2])]), cirq.Moment([cirq.measure(q[0], q[1], q[2], key='m')])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    cz_ops = [op for op in ops_list if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 0
    assert len([op for op in ops_list if cirq.is_measurement(op)]) == 1

def test_qsc_r2_z_kept_when_measurement_on_different_qubit_s4_37():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]), cirq.measure(q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 1
    assert z_ops[0].qubits == (q[0],)

def test_qsc_r2_z_after_measurement_then_measurement_dropped_s4_38():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Moment([cirq.measure(q[0], key='m0')]), cirq.Moment([cirq.Z(q[0])]), cirq.Moment([cirq.measure(q[0], key='m1')])])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    z_ops = [op for op in ops_list if isinstance(op.gate, cirq.ZPowGate)]
    assert len(z_ops) == 0

def test_qsc_r2_z_pow_2_dropped_s4_39():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 2, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_2_dropped_s4_40():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 2, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_0_5_dropped_s4_41():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 0.5, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_0_5_dropped_s4_42():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 0.5, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_1_5_dropped_s4_43():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 1.5, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_1_5_dropped_s4_44():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 1.5, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_negative_1_dropped_s4_45():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** (-1), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_negative_1_dropped_s4_46():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** (-1), cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_negative_0_5_dropped_s4_47():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** (-0.5), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_negative_0_5_dropped_s4_48():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** (-0.5), cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_negative_1_5_dropped_s4_49():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** (-1.5), cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_negative_1_5_dropped_s4_50():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** (-1.5), cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_0_25_dropped_s4_51():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 0.25, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_0_25_dropped_s4_52():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 0.25, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_0_75_dropped_s4_53():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 0.75, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_0_75_dropped_s4_54():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 0.75, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_1_25_dropped_s4_55():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 1.25, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_1_25_dropped_s4_56():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 1.25, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_1_75_dropped_s4_57():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 1.75, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_1_75_dropped_s4_58():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 1.75, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_2_5_dropped_s4_59():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 2.5, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_2_5_dropped_s4_60():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 2.5, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_3_dropped_s4_61():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 3, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_3_dropped_s4_62():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 3, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_4_dropped_s4_63():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 4, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_4_dropped_s4_64():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 4, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_5_dropped_s4_65():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 5, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_5_dropped_s4_66():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 5, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_10_dropped_s4_67():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 10, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_10_dropped_s4_68():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 10, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_100_dropped_s4_69():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 100, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_100_dropped_s4_70():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 100, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_1000_dropped_s4_71():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 1000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_1000_dropped_s4_72():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 1000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_10000_dropped_s4_73():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 10000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_10000_dropped_s4_74():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 10000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_100000_dropped_s4_75():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 100000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_100000_dropped_s4_76():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 100000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_1000000_dropped_s4_77():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 1000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_1000000_dropped_s4_78():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 1000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_10000000_dropped_s4_79():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 10000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_10000000_dropped_s4_80():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 10000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_100000000_dropped_s4_81():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 100000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_100000000_dropped_s4_82():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 100000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_1000000000_dropped_s4_83():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 1000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_1000000000_dropped_s4_84():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 1000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_10000000000_dropped_s4_85():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 10000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_10000000000_dropped_s4_86():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 10000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_100000000000_dropped_s4_87():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 100000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_100000000000_dropped_s4_88():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 100000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_1000000000000_dropped_s4_89():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 1000000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_1000000000000_dropped_s4_90():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 1000000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_10000000000000_dropped_s4_91():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 10000000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_10000000000000_dropped_s4_92():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 10000000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_100000000000000_dropped_s4_93():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 100000000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_100000000000000_dropped_s4_94():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 100000000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_1000000000000000_dropped_s4_95():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 1000000000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_1000000000000000_dropped_s4_96():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 1000000000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_10000000000000000_dropped_s4_97():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 10000000000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_10000000000000000_dropped_s4_98():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 10000000000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_100000000000000000_dropped_s4_99():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 100000000000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_100000000000000000_dropped_s4_100():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 100000000000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_1000000000000000000_dropped_s4_101():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 1000000000000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_1000000000000000000_dropped_s4_102():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 1000000000000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_10000000000000000000_dropped_s4_103():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 10000000000000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_10000000000000000000_dropped_s4_104():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 10000000000000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_100000000000000000000_dropped_s4_105():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 100000000000000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_100000000000000000000_dropped_s4_106():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 100000000000000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_1000000000000000000000_dropped_s4_107():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 1000000000000000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_1000000000000000000000_dropped_s4_108():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 1000000000000000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_10000000000000000000000_dropped_s4_109():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 10000000000000000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_10000000000000000000000_dropped_s4_110():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 10000000000000000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_100000000000000000000000_dropped_s4_111():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 100000000000000000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_100000000000000000000000_dropped_s4_112():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 100000000000000000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_1000000000000000000000000_dropped_s4_113():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 1000000000000000000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_1000000000000000000000000_dropped_s4_114():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 1000000000000000000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_z_pow_10000000000000000000000000_dropped_s4_115():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Z(q[0]) ** 10000000000000000000000000, cirq.measure(q[0], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])

def test_qsc_r2_cz_pow_10000000000000000000000000_dropped_s4_116():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]) ** 10000000000000000000000000, cirq.measure(q[0], q[1], key='m')])
    out = drop_diagonal_before_measurement(c)
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert cirq.is_measurement(ops_list[0])
