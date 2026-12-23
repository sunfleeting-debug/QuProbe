# === Segment 0 ===
import numpy as np
import pytest
import cirq

def test_circuit_empty_construction_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1():
    c = cirq.Circuit()
    assert len(c) == 0
    assert list(c) == []
    assert c.moments == []
    assert c.all_qubits() == frozenset()
    assert list(c.all_operations()) == []
    assert not bool(c)
    assert c.tags == ()

def test_circuit_from_operations_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    assert len(c) == 1
    assert c.all_qubits() == frozenset([q0, q1])
    assert list(c.all_operations()) == [cirq.X(q0), cirq.Y(q1)]

def test_circuit_from_moments_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3():
    q0, q1 = cirq.LineQubit.range(2)
    m0 = cirq.Moment(cirq.X(q0))
    m1 = cirq.Moment(cirq.Y(q1))
    c = cirq.Circuit.from_moments(m0, m1)
    assert len(c) == 2
    assert c.moments == [m0, m1]

def test_circuit_from_moments_with_none_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit.from_moments(cirq.Moment(cirq.X(q0)), None, cirq.Moment(cirq.Y(q0)))
    assert len(c) == 2

def test_circuit_from_moments_with_circuit_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5():
    q0 = cirq.LineQubit(0)
    inner = cirq.Circuit(cirq.X(q0))
    c = cirq.Circuit.from_moments(inner)
    assert len(c) == 1

def test_circuit_from_moments_with_tags_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit.from_moments(cirq.Moment(cirq.X(q0)), tags=['a', 'b'])
    assert c.tags == ('a', 'b')

def test_circuit_equality_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.X(q0))
    c2 = cirq.Circuit(cirq.X(q0))
    c3 = cirq.Circuit(cirq.Y(q0))
    assert c1 == c2
    assert c1 != c3
    assert c1 != 'not a circuit'

def test_circuit_equality_with_tags_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.X(q0))
    c2 = cirq.Circuit(cirq.X(q0)).with_tags('a')
    assert c1 != c2

def test_circuit_approx_eq_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.X(q0) ** 0.5)
    c2 = cirq.Circuit(cirq.X(q0) ** 0.5)
    assert cirq.approx_eq(c1, c2)

def test_circuit_len_and_iter_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0), cirq.Z(q1))
    assert len(c) == 2
    assert len(list(c)) == 2

def test_circuit_getitem_int_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    assert c[0] == cirq.Moment(cirq.X(q0))
    assert c[1] == cirq.Moment(cirq.Y(q0))

def test_circuit_getitem_slice_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0), cirq.Z(q0))
    sub = c[1:3]
    assert len(sub) == 2
    assert sub[0] == cirq.Moment(cirq.Y(q0))

def test_circuit_getitem_slice_preserves_tags_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0)).with_tags('t')
    sub = c[0:1]
    assert sub.tags == ('t',)

def test_circuit_getitem_tuple_moment_qubit_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    assert c[0, q0] == cirq.X(q0)
    assert c[0, q1] == cirq.Y(q1)

def test_circuit_getitem_tuple_slice_qubit_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1), cirq.Z(q0))
    sub = c[0:2, q0]
    assert len(sub) == 2

def test_circuit_getitem_tuple_slice_qubits_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1), cirq.Z(q0))
    sub = c[0:2, [q0, q1]]
    assert len(sub) == 2

def test_circuit_getitem_invalid_key_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17():
    c = cirq.Circuit()
    with pytest.raises(TypeError):
        _ = c['invalid']

def test_circuit_getitem_tuple_wrong_length_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18():
    c = cirq.Circuit()
    with pytest.raises(ValueError):
        _ = c[0, 1, 2]

def test_circuit_str_and_repr_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    assert '0' in str(c)
    assert 'cirq.Circuit' in repr(c)

def test_circuit_repr_with_tags_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0)).with_tags('a')
    assert 'tags' in repr(c)

def test_circuit_repr_html_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    html_str = c._repr_html_()
    assert '<pre' in html_str
    assert '</pre>' in html_str

def test_circuit_repr_pretty_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))

    class FakePrinter:

        def __init__(self):
            self.texts = []

        def text(self, s):
            self.texts.append(s)
    p = FakePrinter()
    c._repr_pretty_(p, False)
    assert len(p.texts) == 1
    p2 = FakePrinter()
    c._repr_pretty_(p2, True)
    assert 'Circuit(...)' in p2.texts[0]

def test_circuit_bool_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23():
    q0 = cirq.LineQubit(0)
    assert not bool(cirq.Circuit())
    assert bool(cirq.Circuit(cirq.X(q0)))

def test_circuit_decompose_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    decomposed = list(cirq.decompose_once(c))
    assert len(decomposed) == 2

def test_circuit_next_moment_operating_on_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1), cirq.Z(q0))
    assert c.next_moment_operating_on([q0]) == 0
    assert c.next_moment_operating_on([q0], start_moment_index=1) == 1
    assert c.next_moment_operating_on([q1], start_moment_index=0) == 0
    assert c.next_moment_operating_on([q1], start_moment_index=1) is None
    assert c.next_moment_operating_on([q0], start_moment_index=2) is None

def test_circuit_next_moment_operating_on_max_distance_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0), cirq.Z(q0))
    assert c.next_moment_operating_on([q0], start_moment_index=0, max_distance=1) == 0
    assert c.next_moment_operating_on([q0], start_moment_index=1, max_distance=1) == 1

def test_circuit_next_moment_operating_on_negative_distance_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    with pytest.raises(ValueError):
        c.next_moment_operating_on([q0], max_distance=-1)

def test_circuit_next_moments_operating_on_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1), cirq.Z(q0))
    result = c.next_moments_operating_on([q0, q1])
    assert result[q0] == 0
    assert result[q1] == 0

def test_circuit_next_moments_operating_on_missing_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0))
    result = c.next_moments_operating_on([q0, q1])
    assert result[q0] == 0
    assert result[q1] == len(c)

def test_circuit_prev_moment_operating_on_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0), cirq.Z(q0))
    assert c.prev_moment_operating_on([q0]) == 2
    assert c.prev_moment_operating_on([q0], end_moment_index=2) == 1
    assert c.prev_moment_operating_on([q0], end_moment_index=1) == 0

def test_circuit_prev_moment_operating_on_none_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    assert c.prev_moment_operating_on([q0], end_moment_index=0) is None

def test_circuit_prev_moment_operating_on_negative_distance_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    with pytest.raises(ValueError):
        c.prev_moment_operating_on([q0], max_distance=-1)

def test_circuit_operation_at_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    assert c.operation_at(q0, 0) == cirq.X(q0)
    assert c.operation_at(q1, 0) == cirq.Y(q1)
    assert c.operation_at(q0, 1) is None
    assert c.operation_at(q0, -1) is None

def test_circuit_findall_operations_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1), cirq.Z(q0))
    results = list(c.findall_operations(lambda op: isinstance(op.gate, cirq.XPowGate)))
    assert len(results) == 1
    assert results[0][0] == 0

def test_circuit_findall_operations_with_gate_type_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    results = list(c.findall_operations_with_gate_type(cirq.XPowGate))
    assert len(results) == 1
    idx, gate_op, gate = results[0]
    assert idx == 0
    assert isinstance(gate, cirq.XPowGate)

def test_circuit_has_measurements_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.X(q0))
    c2 = cirq.Circuit(cirq.measure(q0))
    assert not c1.has_measurements()
    assert c2.has_measurements()

def test_circuit_are_all_measurements_terminal_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.X(q0), cirq.measure(q0))
    c2 = cirq.Circuit(cirq.measure(q0), cirq.X(q0))
    assert c1.are_all_measurements_terminal()
    assert not c2.are_all_measurements_terminal()

def test_circuit_are_any_measurements_terminal_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.measure(q0), cirq.X(q1))
    assert c.are_any_measurements_terminal()

def test_circuit_are_all_matches_terminal_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    assert c.are_all_matches_terminal(lambda op: isinstance(op.gate, cirq.YPowGate))

def test_circuit_are_any_matches_terminal_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    assert c.are_any_matches_terminal(lambda op: isinstance(op.gate, cirq.YPowGate))

def test_circuit_all_qubits_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41():
    q0, q1, q2 = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    assert c.all_qubits() == frozenset([q0, q1])

def test_circuit_all_operations_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    ops_list = list(c.all_operations())
    assert len(ops_list) == 2

def test_circuit_map_operations_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c2 = c.map_operations(lambda op: cirq.Y(op.qubits[0]))
    assert list(c2.all_operations()) == [cirq.Y(q0)]

def test_circuit_qid_shape_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    assert c.qid_shape() == (2,)

def test_circuit_qid_shape_qutrit_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45():
    q0 = cirq.LineQid(0, dimension=3)
    c = cirq.Circuit(cirq.XPowGate(dimension=3)(q0))
    assert c.qid_shape() == (3,)

def test_circuit_measurement_keys_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.measure(q0, key='a'), cirq.measure(q1, key='b'))
    assert c.all_measurement_key_names() == frozenset(['a', 'b'])
    assert len(c.all_measurement_key_objs()) == 2

def test_circuit_with_measurement_key_mapping_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0, key='a'))
    c2 = cirq.with_measurement_key_mapping(c, {'a': 'b'})
    assert c2.all_measurement_key_names() == frozenset(['b'])

def test_circuit_with_key_path_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0, key='a'))
    c2 = cirq.with_key_path(c, ('path',))
    assert 'path:a' in c2.all_measurement_key_names()

def test_circuit_with_key_path_prefix_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0, key='a'))
    c2 = cirq.with_key_path_prefix(c, ('prefix',))
    assert 'prefix:a' in c2.all_measurement_key_names()

def test_circuit_freeze_and_unfreeze_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    frozen = c.freeze()
    assert isinstance(frozen, cirq.FrozenCircuit)
    unfrozen = frozen.unfreeze()
    assert isinstance(unfrozen, cirq.Circuit)
    assert unfrozen == c

def test_circuit_with_tags_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c2 = c.with_tags('a', 'b')
    assert c2.tags == ('a', 'b')
    assert c.tags == ()

def test_circuit_with_tags_empty_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    assert c.with_tags() is c

def test_circuit_untagged_s0_53_s0_53_s0_53_s0_53_s0_53_s0_53_s0_53_s0_53():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0)).with_tags('a')
    assert c.untagged.tags == ()

def test_circuit_untagged_no_tags_s0_54_s0_54_s0_54_s0_54_s0_54_s0_54_s0_54_s0_54():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    assert c.untagged is c

def test_circuit_append_s0_55_s0_55_s0_55_s0_55_s0_55_s0_55_s0_55_s0_55():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit()
    c.append(cirq.X(q0))
    assert len(c) == 1
    c.append(cirq.Y(q0))
    assert len(c) == 2

def test_circuit_append_with_strategy_s0_56_s0_56_s0_56_s0_56_s0_56_s0_56_s0_56_s0_56():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c.append(cirq.Y(q0), strategy=cirq.InsertStrategy.NEW)
    assert len(c) == 2

def test_circuit_insert_s0_57_s0_57_s0_57_s0_57_s0_57_s0_57_s0_57_s0_57():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c.insert(0, cirq.Y(q0))
    assert len(c) == 2

def test_circuit_insert_into_range_bad_indices_s0_58_s0_58_s0_58_s0_58_s0_58_s0_58_s0_58_s0_58():
    c = cirq.Circuit()
    with pytest.raises(IndexError):
        c.insert_into_range(cirq.X(cirq.LineQubit(0)), 1, 0)

def test_circuit_insert_at_frontier_s0_59_s0_59_s0_59_s0_59_s0_59_s0_59_s0_59_s0_59():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    frontier = c.insert_at_frontier(cirq.Y(q0), 0)
    assert frontier[q0] == 1

def test_circuit_batch_remove_missing_s0_60_s0_60_s0_60_s0_60_s0_60_s0_60_s0_60_s0_60():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    with pytest.raises(ValueError):
        c.batch_remove([(0, cirq.Y(q0))])

def test_circuit_batch_replace_s0_61_s0_61_s0_61_s0_61_s0_61_s0_61_s0_61_s0_61():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c.batch_replace([(0, cirq.X(q0), cirq.Y(q0))])
    assert list(c.all_operations()) == [cirq.Y(q0)]

def test_circuit_batch_replace_missing_s0_62_s0_62_s0_62_s0_62_s0_62_s0_62_s0_62_s0_62():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    with pytest.raises(ValueError):
        c.batch_replace([(0, cirq.Y(q0), cirq.Z(q0))])

def test_circuit_batch_insert_into_s0_63_s0_63_s0_63_s0_63_s0_63_s0_63_s0_63_s0_63():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0))
    c.batch_insert_into([(0, cirq.Y(q1))])
    assert len(c) == 1
    assert len(list(c.all_operations())) == 2

def test_circuit_batch_insert_s0_64_s0_64_s0_64_s0_64_s0_64_s0_64_s0_64_s0_64():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c.batch_insert([(0, cirq.Y(q0))])
    assert len(c) == 2

def test_circuit_clear_operations_touching_s0_65_s0_65_s0_65_s0_65_s0_65_s0_65_s0_65_s0_65():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    c.clear_operations_touching([q0], [0])
    assert c.operation_at(q0, 0) is None
    assert c.operation_at(q1, 0) == cirq.Y(q1)

def test_circuit_clear_operations_touching_out_of_range_s0_66_s0_66_s0_66_s0_66_s0_66_s0_66_s0_66_s0_66():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c.clear_operations_touching([q0], [5, -1])
    assert len(c) == 1

def test_circuit_copy_s0_67_s0_67_s0_67_s0_67_s0_67_s0_67_s0_67_s0_67():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c2 = c.copy()
    assert c == c2
    c2.append(cirq.Y(q0))
    assert c != c2

def test_circuit_zip_s0_68_s0_68_s0_68_s0_68_s0_68_s0_68_s0_68_s0_68():
    q0, q1 = cirq.LineQubit.range(2)
    c1 = cirq.Circuit(cirq.X(q0))
    c2 = cirq.Circuit(cirq.Y(q1))
    zipped = cirq.Circuit.zip(c1, c2)
    assert len(zipped) == 1
    assert len(list(zipped.all_operations())) == 2

def test_circuit_zip_with_empty_s0_69_s0_69_s0_69_s0_69_s0_69_s0_69_s0_69_s0_69():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.X(q0))
    zipped = cirq.Circuit.zip(c1, cirq.Circuit())
    assert len(zipped) == 1

def test_circuit_zip_no_args_s0_70_s0_70_s0_70_s0_70_s0_70_s0_70_s0_70_s0_70():
    zipped = cirq.Circuit.zip()
    assert len(zipped) == 0

def test_circuit_plus_operator_s0_71_s0_71_s0_71_s0_71_s0_71_s0_71_s0_71_s0_71():
    q0, q1 = cirq.LineQubit.range(2)
    c1 = cirq.Circuit(cirq.X(q0))
    c2 = cirq.Circuit(cirq.Y(q1))
    combined = c1 + c2
    assert len(combined) == 2

def test_circuit_iadd_operator_s0_72_s0_72_s0_72_s0_72_s0_72_s0_72_s0_72_s0_72():
    q0, q1 = cirq.LineQubit.range(2)
    c1 = cirq.Circuit(cirq.X(q0))
    c1 += cirq.Circuit(cirq.Y(q1))
    assert len(c1) == 2

def test_circuit_mul_operator_s0_73_s0_73_s0_73_s0_73_s0_73_s0_73_s0_73_s0_73():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c2 = c * 3
    assert len(c2) == 3

def test_circuit_rmul_operator_s0_74_s0_74_s0_74_s0_74_s0_74_s0_74_s0_74_s0_74():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c2 = 3 * c
    assert len(c2) == 3

def test_circuit_mul_zero_s0_75_s0_75_s0_75_s0_75_s0_75_s0_75_s0_75_s0_75():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c2 = c * 0
    assert len(c2) == 0

def test_circuit_reachable_frontier_from_s0_76_s0_76_s0_76_s0_76_s0_76_s0_76_s0_76_s0_76():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.CNOT(q0, q1))
    frontier = c.reachable_frontier_from({q0: 0, q1: 0})
    assert frontier[q0] == 2
    assert frontier[q1] == 2

def test_circuit_reachable_frontier_from_with_blocker_s0_77_s0_77_s0_77_s0_77_s0_77_s0_77_s0_77_s0_77():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    frontier = c.reachable_frontier_from({q0: 0}, is_blocker=lambda op: isinstance(op.gate, cirq.XPowGate))
    assert frontier[q0] == 0

def test_circuit_findall_operations_between_s0_78_s0_78_s0_78_s0_78_s0_78_s0_78_s0_78_s0_78():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0), cirq.Z(q0))
    ops = c.findall_operations_between({q0: 0}, {q0: 2})
    assert len(ops) == 2

def test_circuit_findall_operations_between_omit_crossing_s0_79_s0_79_s0_79_s0_79_s0_79_s0_79_s0_79_s0_79():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.CNOT(q0, q1))
    ops = c.findall_operations_between({q0: 0}, {q0: 1}, omit_crossing_operations=True)
    assert len(ops) == 0

def test_circuit_findall_operations_until_blocked_s0_80_s0_80_s0_80_s0_80_s0_80_s0_80_s0_80_s0_80():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0), cirq.Z(q0))
    ops = c.findall_operations_until_blocked({q0: 0}, is_blocker=lambda op: isinstance(op.gate, cirq.YPowGate))
    assert len(ops) == 1

def test_circuit_findall_operations_until_blocked_empty_frontier_s0_81_s0_81_s0_81_s0_81_s0_81_s0_81_s0_81_s0_81():
    c = cirq.Circuit()
    ops = c.findall_operations_until_blocked({})
    assert ops == []

def test_circuit_with_noise_s0_82_s0_82_s0_82_s0_82_s0_82_s0_82_s0_82_s0_82():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    noisy = c.with_noise(cirq.depolarize(0.1))
    assert len(noisy) >= len(c)

def test_circuit_to_text_diagram_s0_83_s0_83_s0_83_s0_83_s0_83_s0_83_s0_83_s0_83():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    diagram = c.to_text_diagram()
    assert '0' in diagram

def test_circuit_to_text_diagram_unicode_s0_84_s0_84_s0_84_s0_84_s0_84_s0_84_s0_84_s0_84():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    diagram = c.to_text_diagram(use_unicode_characters=False)
    assert '0' in diagram

def test_circuit_to_text_diagram_transpose_s0_85_s0_85_s0_85_s0_85_s0_85_s0_85_s0_85_s0_85():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    diagram = c.to_text_diagram(transpose=True)
    assert '0' in diagram

def test_circuit_to_text_diagram_precision_s0_86_s0_86_s0_86_s0_86_s0_86_s0_86_s0_86_s0_86():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0) ** 0.5)
    diagram = c.to_text_diagram(precision=2)
    assert '0' in diagram

def test_circuit_to_text_diagram_include_tags_s0_87_s0_87_s0_87_s0_87_s0_87_s0_87_s0_87_s0_87():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0).with_tags('mytag'))
    diagram = c.to_text_diagram(include_tags=True)
    assert 'mytag' in diagram

def test_circuit_to_text_diagram_qubit_order_s0_88_s0_88_s0_88_s0_88_s0_88_s0_88_s0_88_s0_88():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    diagram = c.to_text_diagram(qubit_order=[q1, q0])
    assert '0' in diagram and '1' in diagram

def test_circuit_to_text_diagram_empty_s0_89_s0_89_s0_89_s0_89_s0_89_s0_89_s0_89_s0_89():
    c = cirq.Circuit()
    diagram = c.to_text_diagram()
    assert diagram == ''

def test_circuit_to_qasm_s0_90_s0_90_s0_90_s0_90_s0_90_s0_90_s0_90_s0_90():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    qasm = c.to_qasm()
    assert 'OPENQASM' in qasm

def test_circuit_to_qasm_version_s0_91_s0_91_s0_91_s0_91_s0_91_s0_91_s0_91_s0_91():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    qasm = c.to_qasm(version='2.0')
    assert 'OPENQASM 2.0' in qasm

def test_circuit_unitary_s0_92_s0_92_s0_92_s0_92_s0_92_s0_92_s0_92_s0_92():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    u = cirq.unitary(c)
    expected = cirq.unitary(cirq.X)
    np.testing.assert_allclose(u, expected)

def test_circuit_unitary_two_qubits_s0_93_s0_93_s0_93_s0_93_s0_93_s0_93_s0_93_s0_93():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    u = cirq.unitary(c)
    assert u.shape == (4, 4)

def test_circuit_unitary_empty_s0_94_s0_94_s0_94_s0_94_s0_94_s0_94_s0_94_s0_94():
    c = cirq.Circuit()
    u = cirq.unitary(c)
    assert u.shape == (1, 1)
import numpy as np
import pytest
import cirq
from cirq.circuits.circuit import Alignment, _formatted_phase, _get_global_phase_and_tags_for_op, _get_global_phase_and_tags_for_ops, _group_into_moment_compatible, _group_until_different, _list_repr_with_indented_item_lines, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index

def test_alignment_repr_s1_1_s0_95_s0_95_s0_95_s0_95_s0_95_s0_95_s0_95():
    assert repr(Alignment.LEFT) == 'cirq.Alignment.LEFT'
    assert repr(Alignment.RIGHT) == 'cirq.Alignment.RIGHT'
    assert repr(Alignment.FIRST) == 'cirq.Alignment.FIRST'

def test_circuit_bool_empty_and_nonempty_s1_2_s0_96_s0_96_s0_96_s0_96_s0_96_s0_96_s0_96():
    assert not bool(cirq.Circuit())
    assert bool(cirq.Circuit(cirq.X(cirq.LineQubit(0))))

def test_circuit_eq_with_non_circuit_returns_not_implemented_s1_3_s0_97_s0_97_s0_97_s0_97_s0_97_s0_97_s0_97():
    c = cirq.Circuit()
    assert c.__eq__(42) is NotImplemented
    assert c.__eq__('not a circuit') is NotImplemented

def test_circuit_approx_eq_with_non_circuit_returns_not_implemented_s1_4_s0_98_s0_98_s0_98_s0_98_s0_98_s0_98_s0_98():
    c = cirq.Circuit()
    assert c._approx_eq_(42, atol=1e-08) is NotImplemented

def test_circuit_approx_eq_tags_mismatch_s1_5_s0_99_s0_99_s0_99_s0_99_s0_99_s0_99_s0_99():
    q = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.X(q)).with_tags('a')
    c2 = cirq.Circuit(cirq.X(q)).with_tags('b')
    assert not cirq.approx_eq(c1, c2, atol=1e-08)

def test_circuit_getitem_tuple_wrong_length_raises_s1_6_s0_100_s0_100_s0_100_s0_100_s0_100_s0_100_s0_100():
    c = cirq.Circuit(cirq.X(cirq.LineQubit(0)))
    with pytest.raises(ValueError, match='pair'):
        _ = c[0, cirq.LineQubit(0), 1]

def test_circuit_getitem_invalid_key_type_raises_s1_7_s0_101_s0_101_s0_101_s0_101_s0_101_s0_101_s0_101():
    c = cirq.Circuit(cirq.X(cirq.LineQubit(0)))
    with pytest.raises(TypeError, match='__getitem__'):
        _ = c['not a valid key']

def test_circuit_getitem_slice_preserves_tags_s1_8_s0_102_s0_102_s0_102_s0_102_s0_102_s0_102_s0_102():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q), cirq.Y(q)).with_tags('tag1')
    sliced = c[:1]
    assert sliced.tags == ('tag1',)
    assert len(sliced) == 1

def test_circuit_getitem_tuple_slice_qubit_s1_9_s0_103_s0_103_s0_103_s0_103_s0_103_s0_103_s0_103():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1), cirq.Z(q0))
    sub = c[0:2, q0]
    assert isinstance(sub, cirq.Circuit)
    assert len(sub) == 2

def test_circuit_getitem_tuple_slice_iterable_qubits_s1_10_s0_104_s0_104_s0_104_s0_104_s0_104_s0_104_s0_104():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1), cirq.Z(q0))
    sub = c[0:2, [q0, q1]]
    assert isinstance(sub, cirq.Circuit)

def test_circuit_getitem_tuple_int_qubit_returns_op_s1_11_s0_105_s0_105_s0_105_s0_105_s0_105_s0_105_s0_105():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    op = c[0, q0]
    assert op == cirq.X(q0)

def test_circuit_getitem_tuple_int_missing_qubit_raises_keyerror_s1_12_s0_106_s0_106_s0_106_s0_106_s0_106_s0_106_s0_106():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0))
    with pytest.raises(KeyError):
        _ = c[0, q1]

def test_circuit_next_moment_operating_on_negative_max_distance_raises_s1_13_s0_107_s0_107_s0_107_s0_107_s0_107_s0_107_s0_107():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    with pytest.raises(ValueError, match='Negative max_distance'):
        c.next_moment_operating_on([q], max_distance=-1)

def test_circuit_prev_moment_operating_on_negative_max_distance_raises_s1_14_s0_108_s0_108_s0_108_s0_108_s0_108_s0_108_s0_108():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    with pytest.raises(ValueError, match='Negative max_distance'):
        c.prev_moment_operating_on([q], max_distance=-1)

def test_circuit_prev_moment_operating_on_end_beyond_length_s1_15_s0_109_s0_109_s0_109_s0_109_s0_109_s0_109_s0_109():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    result = c.prev_moment_operating_on([q], end_moment_index=100)
    assert result is None or result == 0

def test_circuit_prev_moment_operating_on_zero_max_distance_returns_none_s1_16_s0_110_s0_110_s0_110_s0_110_s0_110_s0_110_s0_110():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    assert c.prev_moment_operating_on([q], max_distance=0) is None

def test_circuit_operation_at_out_of_range_returns_none_s1_17_s0_111_s0_111_s0_111_s0_111_s0_111_s0_111_s0_111():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    assert c.operation_at(q, -1) is None
    assert c.operation_at(q, 100) is None

def test_circuit_findall_operations_between_omit_crossing_s1_18_s0_112_s0_112_s0_112_s0_112_s0_112_s0_112_s0_112():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.CNOT(q0, q1), cirq.X(q0))
    result = c.findall_operations_between({q0: 0}, {q0: 2}, omit_crossing_operations=True)
    ops = [op for _, op in result]
    assert cirq.CNOT(q0, q1) not in ops
    assert cirq.X(q0) in ops

def test_circuit_findall_operations_until_blocked_empty_frontier_s1_19_s0_113_s0_113_s0_113_s0_113_s0_113_s0_113_s0_113():
    c = cirq.Circuit(cirq.X(cirq.LineQubit(0)))
    assert c.findall_operations_until_blocked({}) == []

def test_circuit_findall_operations_until_blocked_with_blocker_s1_20_s0_114_s0_114_s0_114_s0_114_s0_114_s0_114_s0_114():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q), cirq.Y(q), cirq.Z(q))
    result = c.findall_operations_until_blocked({q: 0}, is_blocker=lambda op: op.gate == cirq.Y)
    ops = [op for _, op in result]
    assert cirq.X(q) in ops
    assert cirq.Y(q) not in ops
    assert cirq.Z(q) not in ops

def test_circuit_findall_operations_with_gate_type_s1_21_s0_115_s0_115_s0_115_s0_115_s0_115_s0_115_s0_115():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q), cirq.Y(q), cirq.H(q))
    results = list(c.findall_operations_with_gate_type(cirq.XPowGate))
    assert len(results) == 1
    idx, gate_op, gate = results[0]
    assert idx == 0
    assert isinstance(gate, cirq.XPowGate)

def test_circuit_are_all_matches_terminal_empty_circuit_s1_22_s0_116_s0_116_s0_116_s0_116_s0_116_s0_116_s0_116():
    c = cirq.Circuit()
    assert c.are_all_matches_terminal(lambda op: True)

def test_circuit_are_any_matches_terminal_empty_circuit_s1_23_s0_117_s0_117_s0_117_s0_117_s0_117_s0_117_s0_117():
    c = cirq.Circuit()
    assert not c.are_any_matches_terminal(lambda op: True)

def test_circuit_are_all_measurements_terminal_s1_24_s0_118_s0_118_s0_118_s0_118_s0_118_s0_118_s0_118():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q))
    assert c.are_all_measurements_terminal()
    c2 = cirq.Circuit(cirq.measure(q), cirq.X(q))
    assert not c2.are_all_measurements_terminal()

def test_circuit_are_any_measurements_terminal_s1_25_s0_119_s0_119_s0_119_s0_119_s0_119_s0_119_s0_119():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q), cirq.X(q))
    assert not c.are_any_measurements_terminal()
    c2 = cirq.Circuit(cirq.X(q), cirq.measure(q))
    assert c2.are_any_measurements_terminal()
    c3 = cirq.Circuit(cirq.X(q))
    assert not c3.are_any_measurements_terminal()

def test_circuit_has_measurements_s1_26_s0_120_s0_120_s0_120_s0_120_s0_120_s0_120_s0_120():
    q = cirq.LineQubit(0)
    assert not cirq.Circuit(cirq.X(q)).has_measurements()
    assert cirq.Circuit(cirq.measure(q)).has_measurements()

def test_circuit_all_measurement_key_names_s1_27_s0_121_s0_121_s0_121_s0_121_s0_121_s0_121_s0_121():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q, key='m1'), cirq.measure(q, key='m2'))
    assert c.all_measurement_key_names() == frozenset({'m1', 'm2'})

def test_circuit_all_measurement_key_objs_s1_28_s0_122_s0_122_s0_122_s0_122_s0_122_s0_122_s0_122():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q, key='m1'))
    keys = c.all_measurement_key_objs()
    assert len(keys) == 1
    assert next(iter(keys)) == cirq.MeasurementKey('m1')

def test_circuit_with_measurement_key_mapping_s1_29_s0_123_s0_123_s0_123_s0_123_s0_123_s0_123_s0_123():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q, key='m'))
    mapped = cirq.with_measurement_key_mapping(c, {'m': 'm_new'})
    assert mapped.all_measurement_key_names() == frozenset({'m_new'})

def test_circuit_with_key_path_s1_30_s0_124_s0_124_s0_124_s0_124_s0_124_s0_124_s0_124():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q, key='m'))
    pathed = cirq.with_key_path(c, ('a', 'b'))
    assert pathed.all_measurement_key_names() == frozenset({'a:b:m'})

def test_circuit_with_key_path_prefix_s1_31_s0_125_s0_125_s0_125_s0_125_s0_125_s0_125_s0_125():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q, key='m'))
    prefixed = cirq.with_key_path_prefix(c, ('p',))
    assert prefixed.all_measurement_key_names() == frozenset({'p:m'})

def test_circuit_insert_into_range_bad_indices_raises_s1_32_s0_126_s0_126_s0_126_s0_126_s0_126_s0_126_s0_126():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    with pytest.raises(IndexError, match='Bad insert indices'):
        c.insert_into_range(cirq.Y(q), -1, 1)
    with pytest.raises(IndexError, match='Bad insert indices'):
        c.insert_into_range(cirq.Y(q), 0, 5)
    with pytest.raises(IndexError, match='Bad insert indices'):
        c.insert_into_range(cirq.Y(q), 2, 1)

def test_circuit_insert_into_range_returns_insert_when_overflow_s1_33_s0_127_s0_127_s0_127_s0_127_s0_127_s0_127_s0_127():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q), cirq.Y(q))
    result = c.insert_into_range([cirq.Z(q), cirq.H(q), cirq.S(q)], 0, 2)
    assert result >= 2

def test_circuit_insert_operations_mismatched_lengths_raises_s1_34_s0_128_s0_128_s0_128_s0_128_s0_128_s0_128_s0_128():
    q = cirq.LineQubit(0)
    c = cirq.Circuit()
    with pytest.raises(ValueError, match='same length'):
        c._insert_operations([cirq.X(q)], [0, 1])

def test_circuit_insert_at_frontier_frontier_after_start_raises_s1_35_s0_129_s0_129_s0_129_s0_129_s0_129_s0_129_s0_129():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q), cirq.Y(q))
    with pytest.raises(ValueError, match='frontier'):
        c.insert_at_frontier(cirq.Z(q), start=0, frontier={q: 1})

def test_circuit_insert_at_frontier_empty_ops_returns_frontier_s1_36_s0_130_s0_130_s0_130_s0_130_s0_130_s0_130_s0_130():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    frontier = {q: 0}
    result = c.insert_at_frontier([], start=0, frontier=frontier)
    assert result is frontier

def test_circuit_batch_remove_missing_op_raises_s1_37_s0_131_s0_131_s0_131_s0_131_s0_131_s0_131_s0_131():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    with pytest.raises(ValueError, match="Can't remove"):
        c.batch_remove([(0, cirq.Y(q))])

def test_circuit_batch_replace_missing_op_raises_s1_38_s0_132_s0_132_s0_132_s0_132_s0_132_s0_132_s0_132():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    with pytest.raises(ValueError, match="Can't replace"):
        c.batch_replace([(0, cirq.Y(q), cirq.Z(q))])

def test_circuit_batch_remove_success_s1_39_s0_133_s0_133_s0_133_s0_133_s0_133_s0_133_s0_133():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q), cirq.Y(q))
    c.batch_remove([(0, cirq.X(q))])
    assert len(list(c.all_operations())) == 1
    assert cirq.Y(q) in list(c.all_operations())

def test_circuit_batch_replace_success_s1_40_s0_134_s0_134_s0_134_s0_134_s0_134_s0_134_s0_134():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    c.batch_replace([(0, cirq.X(q), cirq.Z(q))])
    assert cirq.Z(q) in list(c.all_operations())

def test_circuit_batch_insert_into_s1_41_s0_135_s0_135_s0_135_s0_135_s0_135_s0_135_s0_135():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0))
    c.batch_insert_into([(0, cirq.Y(q1))])
    assert cirq.Y(q1) in list(c.all_operations())

def test_circuit_batch_insert_s1_42_s0_136_s0_136_s0_136_s0_136_s0_136_s0_136_s0_136():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    c.batch_insert([(0, cirq.Y(q))])
    assert cirq.Y(q) in list(c.all_operations())

def test_circuit_clear_operations_touching_s1_43_s0_137_s0_137_s0_137_s0_137_s0_137_s0_137_s0_137():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    c.clear_operations_touching([q0], [0])
    ops = list(c.all_operations())
    assert cirq.X(q0) not in ops
    assert cirq.Y(q1) in ops

def test_circuit_clear_operations_touching_out_of_range_indices_s1_44_s0_138_s0_138_s0_138_s0_138_s0_138_s0_138_s0_138():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    c.clear_operations_touching([q], [-1, 100])
    assert cirq.X(q) in list(c.all_operations())

def test_circuit_with_tags_empty_returns_self_s1_45_s0_139_s0_139_s0_139_s0_139_s0_139_s0_139_s0_139():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    assert c.with_tags() is c

def test_circuit_with_tags_combines_s1_46_s0_140_s0_140_s0_140_s0_140_s0_140_s0_140_s0_140():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q)).with_tags('a')
    c2 = c.with_tags('b')
    assert c2.tags == ('a', 'b')

def test_circuit_untagged_returns_self_when_no_tags_s1_47_s0_141_s0_141_s0_141_s0_141_s0_141_s0_141_s0_141():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    assert c.untagged is c

def test_circuit_untagged_removes_tags_s1_48_s0_142_s0_142_s0_142_s0_142_s0_142_s0_142_s0_142():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q)).with_tags('a', 'b')
    assert c.untagged.tags == ()

def test_circuit_repr_with_tags_s1_49_s0_143_s0_143_s0_143_s0_143_s0_143_s0_143_s0_143():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q)).with_tags('mytag')
    r = repr(c)
    assert 'mytag' in r
    assert 'tags=' in r

def test_circuit_repr_empty_s1_50_s0_144_s0_144_s0_144_s0_144_s0_144_s0_144_s0_144():
    c = cirq.Circuit()
    assert repr(c) == 'cirq.Circuit()'

def test_circuit_repr_pretty_cycle_s1_51_s0_145_s0_145_s0_145_s0_145_s0_145_s0_145_s0_145():
    c = cirq.Circuit()

    class FakePrinter:

        def __init__(self):
            self.texts = []

        def text(self, s):
            self.texts.append(s)
    p = FakePrinter()
    c._repr_pretty_(p, cycle=True)
    assert p.texts == ['Circuit(...)']

def test_circuit_repr_html_escapes_s1_52_s0_146_s0_146_s0_146_s0_146_s0_146_s0_146_s0_146():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    html_str = c._repr_html_()
    assert html_str.startswith('<pre')
    assert html_str.endswith('</pre>')

def test_circuit_map_operations_s1_53_s0_147_s0_147_s0_147_s0_147_s0_147_s0_147_s0_147():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    mapped = c.map_operations(lambda op: cirq.Y(op.qubits[0]))
    assert cirq.Y(q) in list(mapped.all_operations())

def test_circuit_map_operations_preserves_tags_s1_54_s0_148_s0_148_s0_148_s0_148_s0_148_s0_148_s0_148():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q)).with_tags('t')
    mapped = c.map_operations(lambda op: op)
    assert mapped.tags == ('t',)

def test_circuit_qid_shape_s1_55_s0_149_s0_149_s0_149_s0_149_s0_149_s0_149_s0_149():
    q0 = cirq.LineQubit(0)
    q1 = cirq.GridQubit(0, 0)
    c = cirq.Circuit(cirq.X(q0), cirq.X(q1))
    shape = c.qid_shape()
    assert shape == (2, 2)

def test_circuit_qid_shape_qutrit_s1_56_s0_150_s0_150_s0_150_s0_150_s0_150_s0_150_s0_150():
    q = cirq.LineQid(0, dimension=3)
    c = cirq.Circuit(cirq.XPowGate(dimension=3).on(q))
    assert c.qid_shape() == (3,)

def test_circuit_from_moments_with_none_s1_57_s0_151_s0_151_s0_151_s0_151_s0_151_s0_151_s0_151():
    q = cirq.LineQubit(0)
    c = cirq.Circuit.from_moments(cirq.Moment(cirq.X(q)), None, cirq.Moment(cirq.Y(q)))
    assert len(c) == 2

def test_circuit_from_moments_with_circuit_s1_58_s0_152_s0_152_s0_152_s0_152_s0_152_s0_152_s0_152():
    q = cirq.LineQubit(0)
    inner = cirq.Circuit(cirq.X(q))
    c = cirq.Circuit.from_moments(inner)
    assert len(c) == 1

def test_circuit_from_moments_with_tags_s1_59_s0_153_s0_153_s0_153_s0_153_s0_153_s0_153_s0_153():
    q = cirq.LineQubit(0)
    c = cirq.Circuit.from_moments(cirq.Moment(cirq.X(q)), tags=('t1', 't2'))
    assert c.tags == ('t1', 't2')

def test_circuit_reachable_frontier_from_empty_s1_60_s0_154_s0_154_s0_154_s0_154_s0_154_s0_154_s0_154():
    c = cirq.Circuit(cirq.X(cirq.LineQubit(0)))
    assert c.reachable_frontier_from({}) == {}

def test_circuit_reachable_frontier_from_with_blocker_s1_61_s0_155_s0_155_s0_155_s0_155_s0_155_s0_155_s0_155():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q), cirq.Y(q), cirq.Z(q))
    frontier = c.reachable_frontier_from({q: 0}, is_blocker=lambda op: op.gate == cirq.Y)
    assert frontier[q] == 1

def test_circuit_next_moments_operating_on_s1_62_s0_156_s0_156_s0_156_s0_156_s0_156_s0_156_s0_156():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    result = c.next_moments_operating_on([q0, q1], start_moment_index=0)
    assert result[q0] == 0
    assert result[q1] == 0

def test_circuit_next_moments_operating_on_missing_qubit_s1_63_s0_157_s0_157_s0_157_s0_157_s0_157_s0_157_s0_157():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0))
    result = c.next_moments_operating_on([q0, q1], start_moment_index=0)
    assert result[q0] == 0
    assert result[q1] == len(c)

def test_circuit_append_with_strategy_s1_64_s0_158_s0_158_s0_158_s0_158_s0_158_s0_158_s0_158():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    c.append(cirq.Y(q), strategy=cirq.InsertStrategy.NEW)
    assert len(c) == 2

def test_circuit_insert_new_then_inline_s1_65_s0_159_s0_159_s0_159_s0_159_s0_159_s0_159_s0_159():
    q = cirq.LineQubit(0)
    c = cirq.Circuit()
    c.insert(0, [cirq.X(q), cirq.Y(q)], strategy=cirq.InsertStrategy.NEW_THEN_INLINE)
    assert len(c) == 2

def test_circuit_insert_earliest_s1_66_s0_160_s0_160_s0_160_s0_160_s0_160_s0_160_s0_160():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0))
    c.insert(0, cirq.Y(q1), strategy=cirq.InsertStrategy.EARLIEST)
    assert len(c) == 1

def test_circuit_insert_inline_s1_67_s0_161_s0_161_s0_161_s0_161_s0_161_s0_161_s0_161():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    c.insert(0, cirq.Y(q), strategy=cirq.InsertStrategy.INLINE)
    assert len(c) == 2

def test_circuit_with_noise_s1_68_s0_162_s0_162_s0_162_s0_162_s0_162_s0_162_s0_162():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    noisy = c.with_noise(cirq.depolarize(0.1))
    assert len(noisy) >= len(c)

def test_circuit_with_noise_preserves_tags_s1_69_s0_163_s0_163_s0_163_s0_163_s0_163_s0_163_s0_163():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q)).with_tags('t')
    noisy = c.with_noise(cirq.depolarize(0.1))
    assert noisy.tags == ('t',)

def test_circuit_freeze_and_unfreeze_s1_70_s0_164_s0_164_s0_164_s0_164_s0_164_s0_164_s0_164():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    frozen = c.freeze()
    assert isinstance(frozen, cirq.FrozenCircuit)
    unfrozen = frozen.unfreeze()
    assert isinstance(unfrozen, cirq.Circuit)
    assert unfrozen == c

def test_circuit_unfreeze_copy_false_s1_71_s0_165_s0_165_s0_165_s0_165_s0_165_s0_165_s0_165():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    frozen = c.freeze()
    unfrozen = frozen.unfreeze(copy=False)
    assert isinstance(unfrozen, cirq.Circuit)

def test_circuit_all_qubits_empty_s1_72_s0_166_s0_166_s0_166_s0_166_s0_166_s0_166_s0_166():
    c = cirq.Circuit()
    assert c.all_qubits() == frozenset()

def test_circuit_all_operations_empty_s1_73_s0_167_s0_167_s0_167_s0_167_s0_167_s0_167_s0_167():
    c = cirq.Circuit()
    assert list(c.all_operations()) == []

def test_circuit_len_and_iter_s1_74_s0_168_s0_168_s0_168_s0_168_s0_168_s0_168_s0_168():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q), cirq.Y(q))
    assert len(c) == 2
    moments = list(c)
    assert len(moments) == 2

def test_circuit_decompose_s1_75_s0_169_s0_169_s0_169_s0_169_s0_169_s0_169_s0_169():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    decomposed = list(cirq.decompose_once(c))
    assert len(decomposed) == 1

def test_circuit_str_returns_diagram_s1_76_s0_170_s0_170_s0_170_s0_170_s0_170_s0_170_s0_170():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    assert str(c) == c.to_text_diagram()

def test_circuit_operation_at_valid_s1_77_s0_171_s0_171_s0_171_s0_171_s0_171_s0_171_s0_171():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    assert c.operation_at(q, 0) == cirq.X(q)

def test_circuit_operation_at_empty_moment_s1_78_s0_172_s0_172_s0_172_s0_172_s0_172_s0_172_s0_172():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.Moment())
    assert c.operation_at(q, 0) is None

def test_circuit_findall_operations_s1_79_s0_173_s0_173_s0_173_s0_173_s0_173_s0_173_s0_173():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q), cirq.Y(q))
    results = list(c.findall_operations(lambda op: op.gate == cirq.X))
    assert len(results) == 1
    assert results[0][0] == 0

def test_circuit_findall_operations_between_empty_frontiers_s1_80_s0_174_s0_174_s0_174_s0_174_s0_174_s0_174_s0_174():
    c = cirq.Circuit(cirq.X(cirq.LineQubit(0)))
    result = c.findall_operations_between({}, {})
    assert result == []

def test_circuit_findall_operations_between_defaults_s1_81_s0_175_s0_175_s0_175_s0_175_s0_175_s0_175_s0_175():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q), cirq.Y(q))
    result = c.findall_operations_between({q: 0}, {q: 2})
    assert len(result) == 2

def test_circuit_has_op_at_out_of_range_s1_82_s0_176_s0_176_s0_176_s0_176_s0_176_s0_176_s0_176():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    assert not c._has_op_at(-1, [q])
    assert not c._has_op_at(100, [q])

def test_circuit_first_moment_operating_on_none_s1_83_s0_177_s0_177_s0_177_s0_177_s0_177_s0_177_s0_177():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    assert c._first_moment_operating_on([q], []) is None

def test_circuit_next_moment_operating_on_no_match_s1_84_s0_178_s0_178_s0_178_s0_178_s0_178_s0_178_s0_178():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0))
    assert c.next_moment_operating_on([q1]) is None

def test_circuit_prev_moment_operating_on_no_match_s1_85_s0_179_s0_179_s0_179_s0_179_s0_179_s0_179_s0_179():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0))
    assert c.prev_moment_operating_on([q1]) is None

def test_circuit_prev_moment_operating_on_default_end_s1_86_s0_180_s0_180_s0_180_s0_180_s0_180_s0_180_s0_180():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q), cirq.Y(q))
    assert c.prev_moment_operating_on([q]) == 1

def test_circuit_next_moment_operating_on_with_max_distance_s1_87_s0_181_s0_181_s0_181_s0_181_s0_181_s0_181_s0_181():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q), cirq.Y(q), cirq.Z(q))
    assert c.next_moment_operating_on([q], start_moment_index=1, max_distance=1) == 1
    assert c.next_moment_operating_on([q], start_moment_index=1, max_distance=2) == 1

def test_circuit_next_moment_operating_on_start_beyond_length_s1_88_s0_182_s0_182_s0_182_s0_182_s0_182_s0_182_s0_182():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    assert c.next_moment_operating_on([q], start_moment_index=100) is None

def test_circuit_are_all_matches_terminal_with_circuit_operation_s1_89_s0_183_s0_183_s0_183_s0_183_s0_183_s0_183_s0_183():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner))
    assert c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_with_circuit_operation_s1_90_s0_184_s0_184_s0_184_s0_184_s0_184_s0_184_s0_184():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner))
    assert c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_non_terminal_s1_91_s0_185_s0_185_s0_185_s0_185_s0_185_s0_185_s0_185():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_none_terminal_s1_92_s0_186_s0_186_s0_186_s0_186_s0_186_s0_186_s0_186():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_no_matches_s1_93_s0_187_s0_187_s0_187_s0_187_s0_187_s0_187_s0_187():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    assert c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_no_matches_s1_94_s0_188_s0_188_s0_188_s0_188_s0_188_s0_188_s0_188():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_non_terminal_s1_95_s0_189_s0_189_s0_189_s0_189_s0_189_s0_189_s0_189():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_non_terminal_s1_96_s0_190_s0_190_s0_190_s0_190_s0_190_s0_190_s0_190():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_non_terminal_s1_97_s0_191_s0_191_s0_191_s0_191_s0_191_s0_191_s0_191():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q), cirq.X(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_non_terminal_s1_98_s0_192_s0_192_s0_192_s0_192_s0_192_s0_192_s0_192():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q), cirq.X(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_but_outer_not_s1_99_s0_193_s0_193_s0_193_s0_193_s0_193_s0_193_s0_193():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_but_outer_not_s1_100_s0_194_s0_194_s0_194_s0_194_s0_194_s0_194_s0_194():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_s1_101_s0_195_s0_195_s0_195_s0_195_s0_195_s0_195_s0_195():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner))
    assert c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_s1_102_s0_196_s0_196_s0_196_s0_196_s0_196_s0_196_s0_196():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner))
    assert c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_2_s1_103_s0_197_s0_197_s0_197_s0_197_s0_197_s0_197_s0_197():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_2_s1_104_s0_198_s0_198_s0_198_s0_198_s0_198_s0_198_s0_198():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_3_s1_105_s0_199_s0_199_s0_199_s0_199_s0_199_s0_199_s0_199():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_3_s1_106_s0_200_s0_200_s0_200_s0_200_s0_200_s0_200_s0_200():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_4_s1_107_s0_201_s0_201_s0_201_s0_201_s0_201_s0_201_s0_201():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_4_s1_108_s0_202_s0_202_s0_202_s0_202_s0_202_s0_202_s0_202():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_5_s1_109_s0_203_s0_203_s0_203_s0_203_s0_203_s0_203_s0_203():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_5_s1_110_s0_204_s0_204_s0_204_s0_204_s0_204_s0_204_s0_204():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_6_s1_111_s0_205_s0_205_s0_205_s0_205_s0_205_s0_205_s0_205():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_6_s1_112_s0_206_s0_206_s0_206_s0_206_s0_206_s0_206_s0_206():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_7_s1_113_s0_207_s0_207_s0_207_s0_207_s0_207_s0_207_s0_207():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_7_s1_114_s0_208_s0_208_s0_208_s0_208_s0_208_s0_208_s0_208():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_8_s1_115_s0_209_s0_209_s0_209_s0_209_s0_209_s0_209_s0_209():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_8_s1_116_s0_210_s0_210_s0_210_s0_210_s0_210_s0_210_s0_210():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_9_s1_117_s0_211_s0_211_s0_211_s0_211_s0_211_s0_211_s0_211():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_9_s1_118_s0_212_s0_212_s0_212_s0_212_s0_212_s0_212_s0_212():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_10_s1_119_s0_213_s0_213_s0_213_s0_213_s0_213_s0_213_s0_213():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_10_s1_120_s0_214_s0_214_s0_214_s0_214_s0_214_s0_214_s0_214():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_11_s1_121_s0_215_s0_215_s0_215_s0_215_s0_215_s0_215_s0_215():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_11_s1_122_s0_216_s0_216_s0_216_s0_216_s0_216_s0_216_s0_216():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_12_s1_123_s0_217_s0_217_s0_217_s0_217_s0_217_s0_217_s0_217():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_12_s1_124_s0_218_s0_218_s0_218_s0_218_s0_218_s0_218_s0_218():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_13_s1_125_s0_219_s0_219_s0_219_s0_219_s0_219_s0_219_s0_219():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_13_s1_126_s0_220_s0_220_s0_220_s0_220_s0_220_s0_220_s0_220():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_14_s1_127_s0_221_s0_221_s0_221_s0_221_s0_221_s0_221_s0_221():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_14_s1_128_s0_222_s0_222_s0_222_s0_222_s0_222_s0_222_s0_222():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_15_s1_129_s0_223_s0_223_s0_223_s0_223_s0_223_s0_223_s0_223():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_15_s1_130_s0_224_s0_224_s0_224_s0_224_s0_224_s0_224_s0_224():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_16_s1_131_s0_225_s0_225_s0_225_s0_225_s0_225_s0_225_s0_225():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_16_s1_132_s0_226_s0_226_s0_226_s0_226_s0_226_s0_226_s0_226():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_17_s1_133_s0_227_s0_227_s0_227_s0_227_s0_227_s0_227_s0_227():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_17_s1_134_s0_228_s0_228_s0_228_s0_228_s0_228_s0_228_s0_228():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_18_s1_135_s0_229_s0_229_s0_229_s0_229_s0_229_s0_229_s0_229():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_18_s1_136_s0_230_s0_230_s0_230_s0_230_s0_230_s0_230_s0_230():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_19_s1_137_s0_231_s0_231_s0_231_s0_231_s0_231_s0_231_s0_231():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_19_s1_138_s0_232_s0_232_s0_232_s0_232_s0_232_s0_232_s0_232():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_20_s1_139_s0_233_s0_233_s0_233_s0_233_s0_233_s0_233_s0_233():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_20_s1_140_s0_234_s0_234_s0_234_s0_234_s0_234_s0_234_s0_234():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_21_s1_141_s0_235_s0_235_s0_235_s0_235_s0_235_s0_235_s0_235():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_21_s1_142_s0_236_s0_236_s0_236_s0_236_s0_236_s0_236_s0_236():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_22_s1_143_s0_237_s0_237_s0_237_s0_237_s0_237_s0_237_s0_237():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_22_s1_144_s0_238_s0_238_s0_238_s0_238_s0_238_s0_238_s0_238():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_23_s1_145_s0_239_s0_239_s0_239_s0_239_s0_239_s0_239_s0_239():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_23_s1_146_s0_240_s0_240_s0_240_s0_240_s0_240_s0_240_s0_240():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_24_s1_147_s0_241_s0_241_s0_241_s0_241_s0_241_s0_241_s0_241():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_24_s1_148_s0_242_s0_242_s0_242_s0_242_s0_242_s0_242_s0_242():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_25_s1_149_s0_243_s0_243_s0_243_s0_243_s0_243_s0_243_s0_243():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_25_s1_150_s0_244_s0_244_s0_244_s0_244_s0_244_s0_244_s0_244():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_26_s1_151_s0_245_s0_245_s0_245_s0_245_s0_245_s0_245_s0_245():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_26_s1_152_s0_246_s0_246_s0_246_s0_246_s0_246_s0_246_s0_246():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_27_s1_153_s0_247_s0_247_s0_247_s0_247_s0_247_s0_247_s0_247():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_27_s1_154_s0_248_s0_248_s0_248_s0_248_s0_248_s0_248_s0_248():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_28_s1_155_s0_249_s0_249_s0_249_s0_249_s0_249_s0_249_s0_249():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_28_s1_156_s0_250_s0_250_s0_250_s0_250_s0_250_s0_250_s0_250():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_29_s1_157_s0_251_s0_251_s0_251_s0_251_s0_251_s0_251_s0_251():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_29_s1_158_s0_252_s0_252_s0_252_s0_252_s0_252_s0_252_s0_252():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_30_s1_159_s0_253_s0_253_s0_253_s0_253_s0_253_s0_253_s0_253():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_30_s1_160_s0_254_s0_254_s0_254_s0_254_s0_254_s0_254_s0_254():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_31_s1_161_s0_255_s0_255_s0_255_s0_255_s0_255_s0_255_s0_255():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_31_s1_162_s0_256_s0_256_s0_256_s0_256_s0_256_s0_256_s0_256():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_32_s1_163_s0_257_s0_257_s0_257_s0_257_s0_257_s0_257_s0_257():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_32_s1_164_s0_258_s0_258_s0_258_s0_258_s0_258_s0_258_s0_258():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_33_s1_165_s0_259_s0_259_s0_259_s0_259_s0_259_s0_259_s0_259():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_33_s1_166_s0_260_s0_260_s0_260_s0_260_s0_260_s0_260_s0_260():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_34_s1_167_s0_261_s0_261_s0_261_s0_261_s0_261_s0_261_s0_261():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_34_s1_168_s0_262_s0_262_s0_262_s0_262_s0_262_s0_262_s0_262():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_35_s1_169_s0_263_s0_263_s0_263_s0_263_s0_263_s0_263_s0_263():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_35_s1_170_s0_264_s0_264_s0_264_s0_264_s0_264_s0_264_s0_264():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_36_s1_171_s0_265_s0_265_s0_265_s0_265_s0_265_s0_265_s0_265():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_36_s1_172_s0_266_s0_266_s0_266_s0_266_s0_266_s0_266_s0_266():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_37_s1_173_s0_267_s0_267_s0_267_s0_267_s0_267_s0_267_s0_267():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_37_s1_174_s0_268_s0_268_s0_268_s0_268_s0_268_s0_268_s0_268():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_38_s1_175_s0_269_s0_269_s0_269_s0_269_s0_269_s0_269_s0_269():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_38_s1_176_s0_270_s0_270_s0_270_s0_270_s0_270_s0_270_s0_270():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_39_s1_177_s0_271_s0_271_s0_271_s0_271_s0_271_s0_271_s0_271():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_39_s1_178_s0_272_s0_272_s0_272_s0_272_s0_272_s0_272_s0_272():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_40_s1_179_s0_273_s0_273_s0_273_s0_273_s0_273_s0_273_s0_273():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_40_s1_180_s0_274_s0_274_s0_274_s0_274_s0_274_s0_274_s0_274():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_41_s1_181_s0_275_s0_275_s0_275_s0_275_s0_275_s0_275_s0_275():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_41_s1_182_s0_276_s0_276_s0_276_s0_276_s0_276_s0_276_s0_276():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_42_s1_183_s0_277_s0_277_s0_277_s0_277_s0_277_s0_277_s0_277():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_42_s1_184_s0_278_s0_278_s0_278_s0_278_s0_278_s0_278_s0_278():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_43_s1_185_s0_279_s0_279_s0_279_s0_279_s0_279_s0_279_s0_279():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)

def test_circuit_are_any_matches_terminal_circuit_op_inner_terminal_outer_terminal_43_s1_186_s0_280_s0_280_s0_280_s0_280_s0_280_s0_280_s0_280():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_any_matches_terminal(cirq.is_measurement)

def test_circuit_are_all_matches_terminal_circuit_op_inner_terminal_outer_terminal_44_s1_187_s0_281_s0_281_s0_281_s0_281_s0_281_s0_281_s0_281():
    q = cirq.LineQubit(0)
    inner = cirq.FrozenCircuit(cirq.measure(q))
    c = cirq.Circuit(cirq.CircuitOperation(inner), cirq.X(q))
    assert not c.are_all_matches_terminal(cirq.is_measurement)
import cirq

def test_to_text_diagram_drawer_qubit_lines_not_doubled_s1_1_s0_282_s0_282_s0_282_s0_282_s0_282_s0_282():
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    c = cirq.Circuit(cirq.X(q0), cirq.CNOT(q0, q1))
    drawer = c.to_text_diagram_drawer()
    doubled_rows = set()
    for line in drawer.horizontal_lines:
        if line.doubled:
            doubled_rows.add(line.y)
    assert 0 not in doubled_rows
    assert 1 not in doubled_rows

def test_to_text_diagram_drawer_control_key_lines_doubled_s1_2_s0_283_s0_283_s0_283_s0_283_s0_283_s0_283():
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q).with_classical_controls('c'))
    drawer = c.to_text_diagram_drawer()
    doubled_rows = set()
    for line in drawer.horizontal_lines:
        if line.doubled:
            doubled_rows.add(line.y)
    assert 0 not in doubled_rows
    assert 1 in doubled_rows
import cirq

def test_insert_returns_index_after_inserted_operations_s1_1_s0_284_s0_284_s0_284_s0_284_s0_284():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit()
    result = c.insert(0, [cirq.X(q0), cirq.X(q1)], strategy=cirq.InsertStrategy.NEW)
    assert len(c) == 2
    assert result == 2

def test_insert_earliest_returns_index_after_inserted_operations_s1_2_s0_285_s0_285_s0_285_s0_285_s0_285():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit()
    result = c.insert(0, [cirq.X(q0), cirq.Y(q0)], strategy=cirq.InsertStrategy.EARLIEST)
    assert len(c) == 2
    assert result == 2
import cirq

def test_zip_right_alignment_includes_first_moment_of_shorter_circuit_s1_1_s0_286_s0_286_s0_286_s0_286():
    q0, q1 = cirq.LineQubit.range(2)
    circuit_a = cirq.Circuit(cirq.X(q0))
    circuit_b = cirq.Circuit(cirq.Y(q1), cirq.Z(q1))
    zipped = cirq.Circuit.zip(circuit_a, circuit_b, align=cirq.Alignment.RIGHT)
    assert len(zipped) == 2
    assert cirq.Y(q1) in zipped[0]
    assert cirq.X(q0) in zipped[1]
    assert cirq.Z(q1) in zipped[1]
import cirq

def test_get_earliest_accommodating_moment_index_control_key_conflicts_with_measurement_key_s1_1_s0_287_s0_287_s0_287():
    q = cirq.LineQubit(0)
    qubit_indices = {}
    mkey_indices = {}
    ckey_indices = {}
    m = cirq.measure(q, key='k')
    idx = cirq.circuits.circuit.get_earliest_accommodating_moment_index(m, qubit_indices, mkey_indices, ckey_indices)
    assert idx == 0
    assert mkey_indices[cirq.MeasurementKey('k')] == 0
    q2 = cirq.LineQubit(1)
    op = cirq.X(q2).with_classical_controls('k')
    idx2 = cirq.circuits.circuit.get_earliest_accommodating_moment_index(op, qubit_indices, mkey_indices, ckey_indices)
    assert idx2 == 1
import cirq
import numpy as np

def test_final_state_vector_ignore_terminal_measurements_flag_not_inverted_s1_1_s0_288_s0_288():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.X(q), cirq.measure(q))
    state = circuit.final_state_vector(ignore_terminal_measurements=True)
    np.testing.assert_allclose(state, np.array([0, 1], dtype=np.complex128))
    with np.testing.assert_raises(ValueError):
        circuit.final_state_vector(ignore_terminal_measurements=False)
import cirq
import numpy as np

def test_unitary_not_transposed_s1_1_s0_289():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.X(q))
    expected = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    np.testing.assert_allclose(circuit.unitary(), expected)
    q0, q1 = cirq.LineQubit.range(2)
    circuit2 = cirq.Circuit(cirq.X(q0), cirq.CNOT(q0, q1))
    u = circuit2.unitary()
    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
    expected2 = cnot @ np.kron(x, np.eye(2, dtype=np.complex128))
    np.testing.assert_allclose(u, expected2)
    assert not np.allclose(u, expected2.T)

# === Segment 1 ===
import cirq

def test_factorize_preserves_independent_qubit_set_order_s1_1():
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit()
    circuit.append(cirq.Moment(cirq.H(q2)))
    circuit.append(cirq.Moment(cirq.CZ(q0, q1)))
    circuit.append(cirq.H(q0))
    factors = list(circuit.factorize())
    assert len(factors) == 2
    assert set(factors[0].all_qubits()) == {q0, q1}
    assert set(factors[1].all_qubits()) == {q2}
    assert any((op == cirq.CZ(q0, q1) for op in factors[0].all_operations()))
    assert any((op == cirq.H(q0) for op in factors[0].all_operations()))
    assert any((op == cirq.H(q2) for op in factors[1].all_operations()))
