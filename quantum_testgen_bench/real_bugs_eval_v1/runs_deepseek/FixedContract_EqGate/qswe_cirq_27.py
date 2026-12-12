# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.circuits.circuit import AbstractCircuit, Alignment, Circuit, _apply_unitary_circuit, _decompose_measurement_inversions, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache
from cirq.circuits.insert_strategy import InsertStrategy

def _bell_circuit():
    q0, q1 = cirq.LineQubit.range(2)
    return cirq.Circuit([cirq.H(q0), cirq.CNOT(q0, q1)])

def test_alignment_repr_s0_1():
    assert repr(Alignment.LEFT) == 'cirq.Alignment.LEFT'
    assert repr(Alignment.RIGHT) == 'cirq.Alignment.RIGHT'
    assert repr(Alignment.FIRST) == 'cirq.Alignment.FIRST'

def test_from_moments_and_make_moments_s0_2():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit.from_moments([cirq.H(q0)], [cirq.CNOT(q0, q1)])
    assert len(c) == 2
    assert c[0] == cirq.Moment(cirq.H(q0))
    assert c[1] == cirq.Moment(cirq.CNOT(q0, q1))
    c2 = Circuit.from_moments(None, [cirq.X(q0)], None)
    assert len(c2) == 1
    inner = Circuit([cirq.H(q0)])
    c3 = Circuit.from_moments(inner)
    assert len(c3) == 1
    assert isinstance(c3[0].operations[0], cirq.CircuitOperation)

def test_bool_len_iter_eq_s0_3():
    q0 = cirq.LineQubit(0)
    empty = Circuit()
    assert not empty
    assert len(empty) == 0
    assert list(empty) == []
    c = Circuit([cirq.H(q0), cirq.X(q0)])
    assert bool(c)
    assert len(c) == 2
    assert list(c) == list(c.moments)
    c2 = Circuit([cirq.H(q0), cirq.X(q0)])
    assert c == c2
    assert not c != c2
    assert c != Circuit([cirq.H(q0)])
    assert c.__eq__(object()) is NotImplemented

def test_approx_eq_s0_4():
    q0 = cirq.LineQubit(0)
    c1 = Circuit([cirq.X(q0) ** 0.5])
    c2 = Circuit([cirq.X(q0) ** 0.5])
    assert cirq.approx_eq(c1, c2, atol=1e-06)
    c3 = Circuit([cirq.X(q0) ** 0.5], tags=['a'])
    assert not cirq.approx_eq(c1, c3, atol=1e-06)

def test_repr_and_str_s0_5():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.H(q0)])
    r = repr(c)
    assert r.startswith('cirq.Circuit(')
    assert 'tags=[]' not in r
    c_tagged = Circuit([cirq.H(q0)], tags=['t'])
    assert 'tags=[' in repr(c_tagged)
    assert isinstance(str(c), str)

def test_next_moment_operating_on_s0_6():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit([cirq.H(q0), cirq.CNOT(q0, q1), cirq.X(q1)])
    assert c.next_moment_operating_on([q0]) == 0
    assert c.next_moment_operating_on([q1]) == 1
    assert c.next_moment_operating_on([q0], start_moment_index=1) == 1
    assert c.next_moment_operating_on([q0], start_moment_index=2) is None
    assert c.next_moment_operating_on([q0], max_distance=1) == 0
    assert c.next_moment_operating_on([q1], start_moment_index=0, max_distance=1) is None
    with pytest.raises(ValueError):
        c.next_moment_operating_on([q0], max_distance=-1)

def test_next_moments_operating_on_s0_7():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit([cirq.H(q0), cirq.CNOT(q0, q1)])
    res = c.next_moments_operating_on([q0, q1])
    assert res[q0] == 0
    assert res[q1] == 1
    res2 = c.next_moments_operating_on([q0, q1], start_moment_index=2)
    assert res2[q0] == len(c)
    assert res2[q1] == len(c)

def test_prev_moment_operating_on_s0_8():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit([cirq.H(q0), cirq.CNOT(q0, q1), cirq.X(q1)])
    assert c.prev_moment_operating_on([q0]) == 1
    assert c.prev_moment_operating_on([q1]) == 2
    assert c.prev_moment_operating_on([q0], end_moment_index=1) == 0
    assert c.prev_moment_operating_on([q0], end_moment_index=0) is None
    with pytest.raises(ValueError):
        c.prev_moment_operating_on([q0], max_distance=-1)

def test_findall_operations_between_s0_9():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit([cirq.H(q0), cirq.CNOT(q0, q1), cirq.X(q1)])
    ops = c.findall_operations_between({q0: 0, q1: 0}, {q0: 3, q1: 3})
    assert len(ops) == 3
    ops2 = c.findall_operations_between({q0: 0, q1: 0}, {q0: 3, q1: 3}, omit_crossing_operations=True)
    assert len(ops2) == 3

def test_findall_operations_until_blocked_s0_10():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit([cirq.H(q0), cirq.CNOT(q0, q1), cirq.X(q1)])
    ops = c.findall_operations_until_blocked({q0: 0, q1: 0})
    assert len(ops) == 3
    ops2 = c.findall_operations_until_blocked({q0: 0, q1: 0}, is_blocker=lambda op: op.gate == cirq.CNOT)
    assert len(ops2) == 1
    assert c.findall_operations_until_blocked({}) == []

def test_operation_at_s0_11():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit([cirq.H(q0), cirq.CNOT(q0, q1)])
    assert c.operation_at(q0, 0) == cirq.H(q0)
    assert c.operation_at(q1, 0) is None
    assert c.operation_at(q0, 5) is None
    assert c.operation_at(q0, -1) is None

def test_findall_operations_and_gate_type_s0_12():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit([cirq.H(q0), cirq.CNOT(q0, q1), cirq.X(q1)])
    all_ops = list(c.findall_operations(lambda op: True))
    assert len(all_ops) == 3
    xs = list(c.findall_operations_with_gate_type(cirq.XPowGate))
    assert len(xs) == 1
    assert xs[0][0] == 2

def test_are_all_matches_terminal_s0_13():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.H(q0), cirq.X(q0)])
    assert c.are_all_matches_terminal(lambda op: op.gate == cirq.X)
    assert not c.are_all_matches_terminal(lambda op: op.gate == cirq.H)

def test_has_op_at_and_all_qubits_s0_14():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit([cirq.H(q0), cirq.CNOT(q0, q1)])
    assert c._has_op_at(0, [q0])
    assert not c._has_op_at(0, [q1])
    assert not c._has_op_at(5, [q0])
    assert c.all_qubits() == frozenset({q0, q1})

def test_all_operations_s0_15():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit([cirq.H(q0), cirq.CNOT(q0, q1)])
    ops = list(c.all_operations())
    assert ops == [cirq.H(q0), cirq.CNOT(q0, q1)]

def test_map_operations_s0_16():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.X(q0)])
    c2 = c.map_operations(lambda op: cirq.Y(op.qubits[0]))
    assert list(c2.all_operations()) == [cirq.Y(q0)]

def test_qid_shape_s0_17():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.X(q0)])
    assert c.qid_shape() == (2,)

def test_measurement_key_mapping_s0_18():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.measure(q0, key='m')])
    c2 = cirq.with_measurement_key_mapping(c, {'m': 'n'})
    assert c2.all_measurement_key_names() == frozenset({'n'})

def test_apply_unitary_circuit_s0_19():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.X(q0)])
    state = np.array([1, 0], dtype=np.complex128)
    out = _apply_unitary_circuit(c, state, (q0,), np.complex128)
    np.testing.assert_allclose(out, np.array([0, 1], dtype=np.complex128), atol=1e-08)

def test_decompose_measurement_inversions_s0_20():
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0, key='m', invert_mask=(True,))
    res = _decompose_measurement_inversions(op)
    assert res == [cirq.X(q0)]
    op2 = cirq.X(q0)
    assert _decompose_measurement_inversions(op2) is NotImplemented

def test_insert_and_append_s0_21():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit()
    c.append(cirq.H(q0))
    c.append(cirq.CNOT(q0, q1))
    assert len(c) == 2
    c.append(cirq.X(q0), strategy=InsertStrategy.NEW)
    assert len(c) == 3

def test_insert_at_frontier_s0_22():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit([cirq.H(q0), cirq.H(q1)])
    frontier = c.insert_at_frontier([cirq.CNOT(q0, q1)], 0)
    assert frontier[q0] == 1
    assert frontier[q1] == 1
    with pytest.raises(ValueError):
        c.insert_at_frontier([cirq.X(q0)], 0, {q0: 5})

def test_clear_operations_touching_s0_23():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit([cirq.H(q0), cirq.CNOT(q0, q1)])
    c.clear_operations_touching([q0], [0])
    assert cirq.H(q0) not in c.all_operations()
    assert cirq.CNOT(q0, q1) in c.all_operations()

def test_tags_and_with_tags_s0_24():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.H(q0)], tags=['a'])
    assert c.tags == ('a',)
    c2 = c.with_tags('b')
    assert c2.tags == ('a', 'b')
    assert c2.untagged.tags == ()
    assert c.with_tags() is c

def test_freeze_unfreeze_s0_25():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.H(q0)])
    f = c.freeze()
    assert isinstance(f, cirq.FrozenCircuit)
    c2 = f.unfreeze()
    assert isinstance(c2, Circuit)
    assert c2 == c

def test_with_noise_s0_26():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.X(q0)])
    noisy = c.with_noise(cirq.depolarize(0.1))
    assert len(noisy) >= len(c)

def test_pick_inserted_ops_moment_indices_s0_27():
    q0, q1 = cirq.LineQubit.range(2)
    ops = [cirq.H(q0), cirq.H(q1), cirq.CNOT(q0, q1)]
    indices, frontier = _pick_inserted_ops_moment_indices(ops)
    assert indices == [0, 0, 1]
    assert frontier[q0] == 2
    assert frontier[q1] == 2

def test_group_until_different_s0_28():
    items = [1, 1, 2, 2, 2, 3]
    groups = list(_group_until_different(items, key=lambda x: x))
    assert groups == [(1, [1, 1]), (2, [2, 2, 2]), (3, [3])]

def test_group_into_moment_compatible_s0_29():
    q0, q1 = cirq.LineQubit.range(2)
    ops = [cirq.H(q0), cirq.H(q1), cirq.CNOT(q0, q1)]
    groups = list(_group_into_moment_compatible(ops))
    assert len(groups) == 2
    assert groups[0] == [cirq.H(q0), cirq.H(q1)]
    assert groups[1] == [cirq.CNOT(q0, q1)]

def test_get_earliest_accommodating_moment_index_s0_30():
    q0 = cirq.LineQubit(0)
    qubit_indices = {}
    mkey_indices = {}
    ckey_indices = {}
    idx = get_earliest_accommodating_moment_index(cirq.H(q0), qubit_indices, mkey_indices, ckey_indices)
    assert idx == 0
    assert qubit_indices[q0] == 0
    idx2 = get_earliest_accommodating_moment_index(cirq.X(q0), qubit_indices, mkey_indices, ckey_indices)
    assert idx2 == 1

def test_placement_cache_s0_31():
    q0 = cirq.LineQubit(0)
    cache = _PlacementCache()
    idx = cache.append(cirq.H(q0))
    assert idx == 0
    idx2 = cache.append(cirq.X(q0))
    assert idx2 == 1
    assert cache._length == 2

def test_zip_and_align_s0_32():
    q0, q1 = cirq.LineQubit.range(2)
    c1 = Circuit([cirq.H(q0)])
    c2 = Circuit([cirq.H(q1)])
    zipped = Circuit.zip(c1, c2)
    assert len(zipped) == 1
    assert cirq.H(q0) in zipped.all_operations()
    assert cirq.H(q1) in zipped.all_operations()

def test_to_text_diagram_s0_33():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.H(q0)])
    diagram = c.to_text_diagram()
    assert 'H' in diagram
    assert '0' in diagram

def test_repr_html_and_pretty_s0_34():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.H(q0)])
    html = c._repr_html_()
    assert '<pre' in html
    assert 'H' in html

def test_equality_with_tags_s0_35():
    q0 = cirq.LineQubit(0)
    c1 = Circuit([cirq.H(q0)], tags=['a'])
    c2 = Circuit([cirq.H(q0)], tags=['a'])
    c3 = Circuit([cirq.H(q0)], tags=['b'])
    assert c1 == c2
    assert c1 != c3

def test_decompose_s0_36():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.H(q0)])
    decomposed = list(cirq.decompose(c))
    assert len(decomposed) >= 1

def test_qid_shape_protocol_s0_37():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.X(q0)])
    assert cirq.qid_shape(c) == (2,)

def test_measurement_key_objs_protocol_s0_38():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.measure(q0, key='m')])
    assert cirq.measurement_key_objs(c) == frozenset({cirq.MeasurementKey('m')})
    assert cirq.measurement_key_names(c) == frozenset({'m'})

def test_with_key_path_s0_39():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.measure(q0, key='m')])
    c2 = cirq.with_key_path(c, ('a',))
    assert cirq.measurement_key_names(c2) == frozenset({'a:m'})

def test_with_key_path_prefix_s0_40():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.measure(q0, key='m')])
    c2 = cirq.with_key_path_prefix(c, ('a',))
    assert cirq.measurement_key_names(c2) == frozenset({'a:m'})

def test_with_rescoped_keys_s0_41():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.measure(q0, key='m')])
    c2 = cirq.with_rescoped_keys(c, ('a',), frozenset())
    assert cirq.measurement_key_names(c2) == frozenset({'a:m'})

def test_earliest_available_moment_s0_42():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit([cirq.H(q0), cirq.H(q1)])
    idx = c.earliest_available_moment(cirq.CNOT(q0, q1))
    assert idx == 1

def test_findall_operations_between_empty_s0_43():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.H(q0)])
    ops = c.findall_operations_between({}, {})
    assert ops == []

def test_reachable_frontier_empty_s0_44():
    c = Circuit()
    frontier = c.reachable_frontier_from({})
    assert frontier == {}

def test_are_any_matches_terminal_s0_45():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.H(q0), cirq.X(q0)])
    assert c.are_any_matches_terminal(lambda op: op.gate == cirq.X)
    assert not c.are_any_matches_terminal(lambda op: op.gate == cirq.Y)

def test_untagged_s0_46():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.H(q0)], tags=['a'])
    u = c.untagged
    assert u.tags == ()
    assert len(u) == 1

def test_zip_align_s0_47():
    q0, q1 = cirq.LineQubit.range(2)
    c1 = Circuit([cirq.H(q0), cirq.X(q0)])
    c2 = Circuit([cirq.H(q1)])
    zipped = Circuit.zip(c1, c2)
    assert len(zipped) == 2

def test_placement_cache_with_measurement_s0_48():
    q0 = cirq.LineQubit(0)
    cache = _PlacementCache()
    idx = cache.append(cirq.measure(q0, key='m'))
    assert idx == 0
    assert cache._length == 1

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.circuits.circuit import AbstractCircuit, Alignment, Circuit, _apply_unitary_circuit, _decompose_measurement_inversions, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache
from cirq.circuits.insert_strategy import InsertStrategy

def _bell_circuit_s1():
    q0, q1 = cirq.LineQubit.range(2)
    return cirq.Circuit([cirq.H(q0), cirq.CNOT(q0, q1)])

def test_getitem_int_slice_tuple_s1_1():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit([cirq.H(q0), cirq.CNOT(q0, q1), cirq.X(q1)])
    assert c[0] == cirq.Moment(cirq.H(q0))
    assert c[1] == cirq.Moment(cirq.CNOT(q0, q1))
    sub = c[0:2]
    assert isinstance(sub, Circuit)
    assert len(sub) == 2
    op = c[1, q0]
    assert op == cirq.CNOT(q0, q1)
    m = c[1, [q0, q1]]
    assert isinstance(m, cirq.Moment)
    assert m == cirq.Moment(cirq.CNOT(q0, q1))
    with pytest.raises(ValueError):
        _ = c[0, q0, q1]
    with pytest.raises(TypeError):
        _ = c['bad']

def test_reachable_frontier_from_s1_2():
    q0, q1 = cirq.LineQubit.range(2)
    c = Circuit([cirq.H(q0), cirq.CNOT(q0, q1), cirq.X(q1)])
    frontier = c.reachable_frontier_from({q0: 0, q1: 0})
    assert frontier[q0] == 3
    assert frontier[q1] == 3
    frontier2 = c.reachable_frontier_from({q0: 0, q1: 0}, is_blocker=lambda op: op.gate == cirq.CNOT)
    assert frontier2[q0] == 1
    assert frontier2[q1] == 1

def test_measurements_s1_3():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.H(q0), cirq.measure(q0, key='m')])
    assert c.has_measurements()
    assert c.are_all_measurements_terminal()
    assert c.are_any_measurements_terminal()
    assert c.all_measurement_key_names() == frozenset({'m'})
    assert c.all_measurement_key_objs() == frozenset({cirq.MeasurementKey('m')})
    c2 = Circuit([cirq.measure(q0, key='m'), cirq.X(q0)])
    assert not c2.are_all_measurements_terminal()
    assert not c2.are_any_measurements_terminal()
    c3 = Circuit([cirq.H(q0)])
    assert not c3.has_measurements()
    assert c3.are_all_measurements_terminal()
    assert not c3.are_any_measurements_terminal()

def test_unitary_and_has_unitary_s1_4():
    q0 = cirq.LineQubit(0)
    c = Circuit([cirq.X(q0)])
    assert cirq.has_unitary(c)
    u = c.unitary()
    np.testing.assert_allclose(u, cirq.unitary(cirq.X), atol=1e-08)
    c2 = Circuit([cirq.measure(q0, key='m')])
    assert cirq.has_unitary(c2)

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.circuits.circuit import AbstractCircuit, Alignment, Circuit, _apply_unitary_circuit, _decompose_measurement_inversions, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache
from cirq.circuits.insert_strategy import InsertStrategy

def _bell_circuit_s2():
    q0, q1 = cirq.LineQubit.range(2)
    return cirq.Circuit([cirq.H(q0), cirq.CNOT(q0, q1)])

def test_insert_into_range_empty_ops_s2_1():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit()
    c.append(cirq.H(q0))
    c.insert_into_range([], 0, 1)
    assert c[0].operations == (cirq.H(q0),)

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.circuits.circuit import AbstractCircuit, Alignment, Circuit, _apply_unitary_circuit, _decompose_measurement_inversions, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache
from cirq.circuits.insert_strategy import InsertStrategy

def _bell_circuit_s3():
    q0, q1 = cirq.LineQubit.range(2)
    return cirq.Circuit([cirq.H(q0), cirq.CNOT(q0, q1)])
import sympy

def test_concat_ragged_empty_returns_empty_circuit_s3_1():
    result = Circuit.concat_ragged()
    assert isinstance(result, Circuit)
    assert len(result) == 0
    assert result.all_qubits() == frozenset()

def test_concat_ragged_single_circuit_returns_equivalent_s3_2():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    result = Circuit.concat_ragged(c)
    assert result == c
    assert len(result) == 1

def test_concat_ragged_string_align_left_s3_3():
    a, b = cirq.LineQubit.range(2)
    A = cirq.Circuit(cirq.H(a))
    B = cirq.Circuit(cirq.H(b))
    result = Circuit.concat_ragged(A, B, align='left')
    assert len(result) == 1
    assert set(result.all_qubits()) == {a, b}

def test_concat_ragged_string_align_right_s3_4():
    a, b = cirq.LineQubit.range(2)
    A = cirq.Circuit(cirq.H(a))
    B = cirq.Circuit(cirq.H(b))
    result = Circuit.concat_ragged(A, B, align='right')
    assert len(result) == 1
    assert set(result.all_qubits()) == {a, b}

def test_concat_ragged_string_align_first_s3_5():
    a, b = cirq.LineQubit.range(2)
    A = cirq.Circuit(cirq.H(a))
    B = cirq.Circuit(cirq.H(b))
    result = Circuit.concat_ragged(A, B, align='first')
    assert len(result) == 1
    assert set(result.all_qubits()) == {a, b}

def test_concat_ragged_enum_align_s3_6():
    a, b = cirq.LineQubit.range(2)
    A = cirq.Circuit(cirq.H(a))
    B = cirq.Circuit(cirq.H(b))
    result = Circuit.concat_ragged(A, B, align=Alignment.LEFT)
    assert len(result) == 1
    assert set(result.all_qubits()) == {a, b}

def test_concat_ragged_overlapping_qubits_s3_7():
    q0, q1 = cirq.LineQubit.range(2)
    A = cirq.Circuit(cirq.H(q0))
    B = cirq.Circuit(cirq.H(q0), cirq.H(q1))
    result = Circuit.concat_ragged(A, B)
    assert len(result) >= 2
    assert set(result.all_qubits()) == {q0, q1}

def test_concat_ragged_three_circuits_s3_8():
    a, b, c = cirq.LineQubit.range(3)
    A = cirq.Circuit(cirq.H(a))
    B = cirq.Circuit(cirq.H(b))
    C = cirq.Circuit(cirq.H(c))
    result = Circuit.concat_ragged(A, B, C)
    assert set(result.all_qubits()) == {a, b, c}
    assert len(result) == 1

def test_concat_ragged_not_associative_documented_s3_9():
    a, b = cirq.LineQubit.range(2)
    A = cirq.Circuit(cirq.H(a))
    B = cirq.Circuit(cirq.H(b))
    f = cirq.Circuit.concat_ragged
    assert f(f(A, B), A) != f(A, f(B, A))

def test_batch_insert_empty_list_s3_10():
    c = cirq.Circuit()
    c.batch_insert([])
    assert len(c) == 0

def test_placement_cache_append_returns_index_s3_11():
    q0 = cirq.LineQubit(0)
    op = cirq.H(q0)
    cache = _PlacementCache()
    idx = cache.append(op)
    assert idx == 0

def test_placement_cache_append_two_disjoint_s3_12():
    q0, q1 = cirq.LineQubit.range(2)
    cache = _PlacementCache()
    assert cache.append(cirq.H(q0)) == 0
    assert cache.append(cirq.H(q1)) == 0

def test_placement_cache_append_collision_s3_13():
    q0 = cirq.LineQubit(0)
    cache = _PlacementCache()
    assert cache.append(cirq.H(q0)) == 0
    assert cache.append(cirq.X(q0)) == 1

def test_circuit_freeze_returns_frozen_s3_14():
    c = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    frozen = c.freeze()
    assert isinstance(frozen, cirq.FrozenCircuit)
    assert frozen == c

def test_circuit_all_qubits_s3_15():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    assert c.all_qubits() == frozenset({q0})

def test_circuit_all_operations_s3_16():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    ops_list = list(c.all_operations())
    assert len(ops_list) == 1
    assert ops_list[0] == cirq.H(q0)

def test_circuit_repr_args_contains_moment_s3_17():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    args = AbstractCircuit._repr_args(c)
    assert 'cirq.Moment' in args
    assert 'cirq.H' in args

def test_next_moment_operating_on_negative_distance_raises_s3_18():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.H(q0), cirq.H(q1), cirq.H(q0)])
    with pytest.raises(ValueError):
        c.next_moment_operating_on([q0], max_distance=-1)

def test_prev_moment_operating_on_finds_moment_s3_19():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.H(q0), cirq.H(q1)])
    idx = c.prev_moment_operating_on([q0])
    assert idx == 0

def test_operation_at_returns_op_s3_20():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    assert c.operation_at(q0, 0) == cirq.H(q0)

def test_operation_at_returns_none_s3_21():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.H(q0))
    assert c.operation_at(q1, 0) is None

def test_findall_operations_s3_22():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0), cirq.X(q0))
    found = list(c.findall_operations(lambda op: op.gate == cirq.X))
    assert len(found) == 1
    assert found[0][1] == cirq.X(q0)

def test_has_measurements_true_s3_23():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0))
    assert c.has_measurements() is True

def test_has_measurements_false_s3_24():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    assert c.has_measurements() is False

def test_are_all_measurements_terminal_true_s3_25():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0), cirq.measure(q0))
    assert c.are_all_measurements_terminal() is True

def test_are_all_measurements_terminal_false_s3_26():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0), cirq.H(q0))
    assert c.are_all_measurements_terminal() is False

def test_circuit_from_moments_s3_27():
    q0 = cirq.LineQubit(0)
    m0 = cirq.Moment(cirq.H(q0))
    m1 = cirq.Moment(cirq.X(q0))
    c = cirq.Circuit.from_moments(m0, m1)
    assert len(c) == 2
    assert c[0] == m0
    assert c[1] == m1

def test_circuit_unfreeze_copy_s3_28():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    frozen = c.freeze()
    unfrozen = frozen.unfreeze()
    assert isinstance(unfrozen, cirq.Circuit)
    assert unfrozen == c

def test_circuit_findall_operations_with_gate_type_s3_29():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0), cirq.X(q0))
    found = list(c.findall_operations_with_gate_type(cirq.XPowGate))
    assert len(found) == 1
    assert found[0][2] == cirq.X

def test_circuit_findall_operations_between_s3_30():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.H(q0), cirq.CNOT(q0, q1), cirq.H(q1)])
    ops = list(c.findall_operations_between({q0: 0}, {q0: 3}))
    assert len(ops) >= 1

def test_circuit_findall_operations_until_blocked_s3_31():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.H(q0), cirq.X(q0), cirq.H(q0)])
    ops = list(c.findall_operations_until_blocked({q0: 0}))
    assert len(ops) >= 1

def test_circuit_are_all_matches_terminal_s3_32():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0), cirq.measure(q0))
    assert c.are_all_matches_terminal(lambda op: cirq.is_measurement(op)) is True

def test_circuit_are_any_measurements_terminal_s3_33():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0), cirq.measure(q0))
    assert c.are_any_measurements_terminal() is True

def test_circuit_are_any_measurements_terminal_false_s3_34():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    assert c.are_any_measurements_terminal() is False

def test_circuit_append_and_len_s3_35():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit()
    c.append(cirq.H(q0))
    c.append(cirq.X(q0))
    assert len(c) == 2

def test_circuit_equality_s3_36():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.H(q0))
    c2 = cirq.Circuit(cirq.H(q0))
    assert c1 == c2

def test_circuit_inequality_s3_37():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.H(q0))
    c2 = cirq.Circuit(cirq.X(q0))
    assert c1 != c2

def test_circuit_moments_property_s3_38():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    moments = c.moments
    assert len(moments) == 1
    assert moments[0] == cirq.Moment(cirq.H(q0))

def test_circuit_getitem_slice_s3_39():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0), cirq.X(q0))
    sub = c[0:1]
    assert len(sub) == 1

def test_circuit_apply_unitary_s3_40():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    result = c.unitary()
    expected = cirq.unitary(cirq.X)
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_circuit_bell_unitary_s3_41():
    c = _bell_circuit_s3()
    u = c.unitary()
    expected = cirq.unitary(cirq.Circuit(cirq.H(cirq.LineQubit(0)), cirq.CNOT(*cirq.LineQubit.range(2))))
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_circuit_diagram_contains_ops_s3_42():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    diagram = str(c)
    assert 'H' in diagram

def test_circuit_to_text_diagram_s3_43():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    diagram = c.to_text_diagram()
    assert 'H' in diagram

def test_circuit_zip_s3_44():
    q0, q1 = cirq.LineQubit.range(2)
    c1 = cirq.Circuit(cirq.H(q0))
    c2 = cirq.Circuit(cirq.H(q1))
    zipped = cirq.Circuit.zip(c1, c2)
    assert set(zipped.all_qubits()) == {q0, q1}

def test_circuit_concatenate_s3_45():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.H(q0))
    c2 = cirq.Circuit(cirq.X(q0))
    result = c1 + c2
    assert len(result) == 2

def test_circuit_repr_roundtrip_s3_46():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    r = repr(c)
    assert 'cirq.Circuit' in r or 'Circuit' in r

def test_circuit_is_measurement_s3_47():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0))
    assert c.has_measurements()

# === Segment 4 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.circuits.circuit import AbstractCircuit, Alignment, Circuit, _apply_unitary_circuit, _decompose_measurement_inversions, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache
from cirq.circuits.insert_strategy import InsertStrategy

def _bell_circuit_s4():
    q0, q1 = cirq.LineQubit.range(2)
    return cirq.Circuit([cirq.H(q0), cirq.CNOT(q0, q1)])

def test_concat_ragged_empty_returns_empty_circuit_s4_1():
    result = Circuit.concat_ragged()
    assert isinstance(result, Circuit)
    assert len(result) == 0
    assert result.all_qubits() == frozenset()

def test_concat_ragged_single_circuit_returns_equivalent_s4_2():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    result = Circuit.concat_ragged(c)
    assert result == c
    assert len(result) == 1

def test_concat_ragged_string_align_left_s4_3():
    a, b = cirq.LineQubit.range(2)
    A = cirq.Circuit(cirq.H(a))
    B = cirq.Circuit(cirq.H(b))
    result = Circuit.concat_ragged(A, B, align='left')
    assert len(result) == 1
    assert set(result.all_qubits()) == {a, b}

def test_concat_ragged_string_align_right_s4_4():
    a, b = cirq.LineQubit.range(2)
    A = cirq.Circuit(cirq.H(a))
    B = cirq.Circuit(cirq.H(b))
    result = Circuit.concat_ragged(A, B, align='right')
    assert len(result) == 1
    assert set(result.all_qubits()) == {a, b}

def test_concat_ragged_string_align_first_s4_5():
    a, b = cirq.LineQubit.range(2)
    A = cirq.Circuit(cirq.H(a))
    B = cirq.Circuit(cirq.H(b))
    result = Circuit.concat_ragged(A, B, align='first')
    assert len(result) == 1
    assert set(result.all_qubits()) == {a, b}

def test_concat_ragged_enum_align_s4_6():
    a, b = cirq.LineQubit.range(2)
    A = cirq.Circuit(cirq.H(a))
    B = cirq.Circuit(cirq.H(b))
    result = Circuit.concat_ragged(A, B, align=Alignment.LEFT)
    assert len(result) == 1
    assert set(result.all_qubits()) == {a, b}

def test_concat_ragged_overlapping_qubits_s4_7():
    q0, q1 = cirq.LineQubit.range(2)
    A = cirq.Circuit(cirq.H(q0))
    B = cirq.Circuit(cirq.H(q0), cirq.H(q1))
    result = Circuit.concat_ragged(A, B)
    assert len(result) >= 2
    assert set(result.all_qubits()) == {q0, q1}

def test_concat_ragged_three_circuits_s4_8():
    a, b, c = cirq.LineQubit.range(3)
    A = cirq.Circuit(cirq.H(a))
    B = cirq.Circuit(cirq.H(b))
    C = cirq.Circuit(cirq.H(c))
    result = Circuit.concat_ragged(A, B, C)
    assert set(result.all_qubits()) == {a, b, c}
    assert len(result) == 1

def test_concat_ragged_not_associative_documented_s4_9():
    a, b = cirq.LineQubit.range(2)
    A = cirq.Circuit(cirq.H(a))
    B = cirq.Circuit(cirq.H(b))
    f = cirq.Circuit.concat_ragged
    assert f(f(A, B), A) != f(A, f(B, A))

def test_insert_earliest_strategy_s4_10():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit()
    c.insert(0, cirq.H(q0))
    c.insert(0, cirq.H(q1))
    assert len(c) == 1
    assert set(c.all_qubits()) == {q0, q1}

def test_insert_new_earliest_strategy_s4_11():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit()
    c.insert(0, cirq.H(q0))
    c.insert(0, cirq.H(q0), strategy=InsertStrategy.NEW)
    assert len(c) == 2

def test_insert_new_then_earliest_s4_12():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit()
    c.insert(0, cirq.H(q0), strategy=InsertStrategy.NEW)
    c.insert(0, cirq.X(q0), strategy=InsertStrategy.EARLIEST)
    assert len(c) == 2

def test_insert_inline_strategy_s4_13():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit()
    c.insert(0, cirq.H(q0))
    c.insert(0, cirq.X(q0), strategy=InsertStrategy.INLINE)
    assert len(c) == 2

def test_insert_earliest_with_moment_index_s4_14():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit()
    c.insert(0, cirq.H(q0))
    c.insert(0, cirq.X(q0), strategy=InsertStrategy.EARLIEST)
    assert len(c) == 2

def test_insert_at_specific_moment_s4_15():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit()
    c.insert(0, cirq.H(q0))
    c.insert(0, cirq.H(q1))
    assert len(c) == 1
    assert set(c.all_qubits()) == {q0, q1}

def test_insert_moment_object_s4_16():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit()
    c.insert(0, cirq.Moment(cirq.H(q0)))
    assert len(c) == 1
    assert c[0] == cirq.Moment(cirq.H(q0))

def test_insert_negative_moment_index_s4_17():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    c.insert(-1, cirq.X(q0))
    assert len(c) == 2

def test_insert_earliest_after_measurement_s4_18():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit()
    c.append(cirq.measure(q0))
    c.insert(0, cirq.X(q0), strategy=InsertStrategy.EARLIEST)
    assert len(c) == 2

def test_batch_insert_empty_list_s4_19():
    c = cirq.Circuit()
    c.batch_insert([])
    assert len(c) == 0

def test_placement_cache_append_returns_index_s4_20():
    q0 = cirq.LineQubit(0)
    op = cirq.H(q0)
    cache = _PlacementCache()
    idx = cache.append(op)
    assert idx == 0

def test_placement_cache_append_two_disjoint_s4_21():
    q0, q1 = cirq.LineQubit.range(2)
    cache = _PlacementCache()
    assert cache.append(cirq.H(q0)) == 0
    assert cache.append(cirq.H(q1)) == 0

def test_placement_cache_append_collision_s4_22():
    q0 = cirq.LineQubit(0)
    cache = _PlacementCache()
    assert cache.append(cirq.H(q0)) == 0
    assert cache.append(cirq.X(q0)) == 1

def test_circuit_freeze_returns_frozen_s4_23():
    c = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    frozen = c.freeze()
    assert isinstance(frozen, cirq.FrozenCircuit)
    assert frozen == c

def test_circuit_all_qubits_s4_24():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    assert c.all_qubits() == frozenset({q0})

def test_circuit_all_operations_s4_25():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    ops_list = list(c.all_operations())
    assert len(ops_list) == 1
    assert ops_list[0] == cirq.H(q0)

def test_circuit_repr_args_contains_moment_s4_26():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    args = AbstractCircuit._repr_args(c)
    assert 'cirq.Moment' in args
    assert 'cirq.H' in args

def test_next_moment_operating_on_negative_distance_raises_s4_27():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.H(q0), cirq.H(q1), cirq.H(q0)])
    with pytest.raises(ValueError):
        c.next_moment_operating_on([q0], max_distance=-1)

def test_prev_moment_operating_on_finds_moment_s4_28():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.H(q0), cirq.H(q1)])
    idx = c.prev_moment_operating_on([q0])
    assert idx == 0

def test_operation_at_returns_op_s4_29():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    assert c.operation_at(q0, 0) == cirq.H(q0)

def test_operation_at_returns_none_s4_30():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.H(q0))
    assert c.operation_at(q1, 0) is None

def test_findall_operations_s4_31():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0), cirq.X(q0))
    found = list(c.findall_operations(lambda op: op.gate == cirq.X))
    assert len(found) == 1
    assert found[0][1] == cirq.X(q0)

def test_has_measurements_true_s4_32():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0))
    assert c.has_measurements() is True

def test_has_measurements_false_s4_33():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    assert c.has_measurements() is False

def test_are_all_measurements_terminal_true_s4_34():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0), cirq.measure(q0))
    assert c.are_all_measurements_terminal() is True

def test_are_all_measurements_terminal_false_s4_35():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0), cirq.H(q0))
    assert c.are_all_measurements_terminal() is False

def test_circuit_from_moments_s4_36():
    q0 = cirq.LineQubit(0)
    m0 = cirq.Moment(cirq.H(q0))
    m1 = cirq.Moment(cirq.X(q0))
    c = cirq.Circuit.from_moments(m0, m1)
    assert len(c) == 2
    assert c[0] == m0
    assert c[1] == m1

def test_circuit_unfreeze_copy_s4_37():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    frozen = c.freeze()
    unfrozen = frozen.unfreeze()
    assert isinstance(unfrozen, cirq.Circuit)
    assert unfrozen == c

def test_circuit_findall_operations_with_gate_type_s4_38():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0), cirq.X(q0))
    found = list(c.findall_operations_with_gate_type(cirq.XPowGate))
    assert len(found) == 1
    assert found[0][2] == cirq.X

def test_circuit_findall_operations_between_s4_39():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.H(q0), cirq.CNOT(q0, q1), cirq.H(q1)])
    ops = list(c.findall_operations_between({q0: 0}, {q0: 3}))
    assert len(ops) >= 1

def test_circuit_findall_operations_until_blocked_s4_40():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.H(q0), cirq.X(q0), cirq.H(q0)])
    ops = list(c.findall_operations_until_blocked({q0: 0}))
    assert len(ops) >= 1

def test_circuit_are_all_matches_terminal_s4_41():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0), cirq.measure(q0))
    assert c.are_all_matches_terminal(lambda op: cirq.is_measurement(op)) is True

def test_circuit_are_any_measurements_terminal_s4_42():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0), cirq.measure(q0))
    assert c.are_any_measurements_terminal() is True

def test_circuit_are_any_measurements_terminal_false_s4_43():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    assert c.are_any_measurements_terminal() is False

def test_circuit_append_and_len_s4_44():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit()
    c.append(cirq.H(q0))
    c.append(cirq.X(q0))
    assert len(c) == 2

def test_circuit_equality_s4_45():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.H(q0))
    c2 = cirq.Circuit(cirq.H(q0))
    assert c1 == c2

def test_circuit_inequality_s4_46():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.H(q0))
    c2 = cirq.Circuit(cirq.X(q0))
    assert c1 != c2

def test_circuit_moments_property_s4_47():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    moments = c.moments
    assert len(moments) == 1
    assert moments[0] == cirq.Moment(cirq.H(q0))

def test_circuit_getitem_slice_s4_48():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0), cirq.X(q0))
    sub = c[0:1]
    assert len(sub) == 1

def test_circuit_apply_unitary_s4_49():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    result = c.unitary()
    expected = cirq.unitary(cirq.X)
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_circuit_bell_unitary_s4_50():
    c = _bell_circuit_s4()
    u = c.unitary()
    expected = cirq.unitary(cirq.Circuit(cirq.H(cirq.LineQubit(0)), cirq.CNOT(*cirq.LineQubit.range(2))))
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_circuit_diagram_contains_ops_s4_51():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    diagram = str(c)
    assert 'H' in diagram

def test_circuit_to_text_diagram_s4_52():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    diagram = c.to_text_diagram()
    assert 'H' in diagram

def test_circuit_zip_s4_53():
    q0, q1 = cirq.LineQubit.range(2)
    c1 = cirq.Circuit(cirq.H(q0))
    c2 = cirq.Circuit(cirq.H(q1))
    zipped = cirq.Circuit.zip(c1, c2)
    assert set(zipped.all_qubits()) == {q0, q1}

def test_circuit_concatenate_s4_54():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.H(q0))
    c2 = cirq.Circuit(cirq.X(q0))
    result = c1 + c2
    assert len(result) == 2

def test_circuit_repr_roundtrip_s4_55():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    r = repr(c)
    assert 'cirq.Circuit' in r or 'Circuit' in r

def test_circuit_is_measurement_s4_56():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0))
    assert c.has_measurements()

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.circuits.circuit import Circuit
from cirq.circuits.insert_strategy import InsertStrategy

def _bell_circuit_s5():
    q0, q1 = cirq.LineQubit.range(2)
    return cirq.Circuit([cirq.H(q0), cirq.CNOT(q0, q1)])

def test_pow_non_integer_returns_not_implemented_s5_1():
    c = _bell_circuit_s5()
    result = c.__pow__(1.5)
    assert result is NotImplemented

def test_setitem_single_moment_s5_2():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.H(q0), cirq.X(q0)])
    c[0] = cirq.Moment(cirq.Y(q0))
    assert c[0] == cirq.Moment(cirq.Y(q0))
    assert c[1] == cirq.Moment(cirq.X(q0))

def test_setitem_slice_with_moments_s5_3():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.H(q0), cirq.X(q0), cirq.Y(q0)])
    c[0:2] = [cirq.Moment(cirq.Z(q0))]
    assert len(c) == 2
    assert c[0] == cirq.Moment(cirq.Z(q0))
    assert c[1] == cirq.Moment(cirq.Y(q0))

def test_setitem_slice_empty_replacement_s5_4():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.H(q0), cirq.X(q0), cirq.Y(q0)])
    c[0:2] = []
    assert len(c) == 1
    assert c[0] == cirq.Moment(cirq.Y(q0))

def test_setitem_slice_insert_more_s5_5():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.H(q0), cirq.X(q0)])
    c[0:1] = [cirq.Moment(cirq.Y(q0)), cirq.Moment(cirq.Z(q0))]
    assert len(c) == 3
    assert c[0] == cirq.Moment(cirq.Y(q0))
    assert c[1] == cirq.Moment(cirq.Z(q0))
    assert c[2] == cirq.Moment(cirq.X(q0))

def test_setitem_invalidates_cached_properties_s5_6():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.H(q0)])
    _ = c.all_qubits()
    c[0] = cirq.Moment(cirq.X(q0))
    assert c.all_qubits() == frozenset([q0])

def test_insert_into_range_basic_s5_7():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.H(q0), cirq.X(q0), cirq.Y(q0)])
    c.insert_into_range([cirq.Z(q0)], start=1, end=2)
    assert cirq.Z(q0) in c.all_operations()
    assert len(c) >= 3

def test_insert_into_range_multiple_ops_s5_8():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.H(q0), cirq.H(q1), cirq.X(q0), cirq.X(q1)])
    c.insert_into_range([cirq.CNOT(q0, q1)], start=0, end=2)
    assert cirq.CNOT(q0, q1) in c.all_operations()

def test_insert_into_range_invalidates_cache_s5_9():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit([cirq.H(q0)])
    _ = c.all_qubits()
    c.insert_into_range([cirq.X(q0)], start=0, end=1)
    assert c.all_qubits() == frozenset([q0])

# === Segment 6 ===
import numpy as np
import pytest
import cirq
from cirq.circuits.circuit import AbstractCircuit, Circuit, _apply_unitary_circuit, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache
from cirq.circuits.insert_strategy import InsertStrategy

def _random_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _hs_overlap(U, V):
    d = U.shape[0]
    return abs(np.trace(V.conj().T @ U)) / d

def test_fceg_r1_placement_cache_complex_ops_s6_1():
    q = cirq.LineQubit.range(2)
    cache = _PlacementCache()
    op1 = cirq.CZ(q[0], q[1]) ** 0.37
    op2 = cirq.rx(0.73).on(q[0])
    op3 = cirq.ry(0.21).on(q[1])
    i1 = cache.append(op1)
    i2 = cache.append(op2)
    i3 = cache.append(op3)
    assert i1 == 0
    assert i2 == 1
    assert i3 == 1
    i4 = cache.append(op1)
    assert i4 == 2

def test_fceg_r1_get_earliest_accommodating_moment_index_s6_2():
    q = cirq.LineQubit.range(2)
    qubit_indices = {}
    mkey_indices = {}
    ckey_indices = {}
    op1 = cirq.CZ(q[0], q[1]) ** 0.37
    op2 = cirq.rx(0.73).on(q[0])
    idx1 = get_earliest_accommodating_moment_index(op1, qubit_indices, mkey_indices, ckey_indices)
    idx2 = get_earliest_accommodating_moment_index(op2, qubit_indices, mkey_indices, ckey_indices)
    assert idx1 == 0
    assert idx2 == 1
    op3 = cirq.ry(0.21).on(q[1])
    idx3 = get_earliest_accommodating_moment_index(op3, qubit_indices, mkey_indices, ckey_indices)
    assert idx3 == 1

def test_fceg_r1_group_into_moment_compatible_complex_s6_3():
    q = cirq.LineQubit.range(2)
    op1 = cirq.CZ(q[0], q[1]) ** 0.37
    op2 = cirq.rx(0.73).on(q[0])
    op3 = cirq.ry(0.21).on(q[1])
    groups = list(_group_into_moment_compatible([op1, op2, op3]))
    assert len(groups) == 2
    assert groups[0] == [op1]
    assert set(groups[1]) == {op2, op3}

def test_fceg_r1_pick_inserted_ops_moment_indices_s6_4():
    q = cirq.LineQubit.range(2)
    op1 = cirq.CZ(q[0], q[1]) ** 0.37
    op2 = cirq.rx(0.73).on(q[0])
    op3 = cirq.ry(0.21).on(q[1])
    indices, frontier = _pick_inserted_ops_moment_indices([op1, op2, op3], start=0)
    assert list(indices) == [0, 1, 1]
    assert frontier[q[0]] == 2
    assert frontier[q[1]] == 2

def test_fceg_r1_group_until_different_s6_5():
    items = [1, 1, 2, 2, 2, 3, 1]
    groups = list(_group_until_different(items, key=lambda x: x))
    assert [k for k, _ in groups] == [1, 2, 3, 1]
    assert [v for _, v in groups] == [[1, 1], [2, 2, 2], [3], [1]]

def test_fceg_r1_circuit_roundtrip_unitary_inverse_s6_6():
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[1]) ** 0.37, cirq.rx(0.73).on(q[0]), cirq.ry(0.21).on(q[1]))
    U = circuit.unitary(qubit_order=q)
    U_inv = circuit ** (-1)
    U_inv_mat = U_inv.unitary(qubit_order=q)
    np.testing.assert_allclose(U_inv_mat @ U, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U @ U_inv_mat, np.eye(4), rtol=1e-06, atol=1e-07)

def test_fceg_r1_circuit_append_and_unitary_consistency_s6_7():
    q = cirq.LineQubit.range(2)
    c1 = cirq.Circuit()
    c1.append(cirq.CZ(q[0], q[1]) ** 0.37, strategy=InsertStrategy.EARLIEST)
    c1.append(cirq.rx(0.73).on(q[0]), strategy=InsertStrategy.EARLIEST)
    c1.append(cirq.ry(0.21).on(q[1]), strategy=InsertStrategy.EARLIEST)
    c2 = cirq.Circuit(cirq.CZ(q[0], q[1]) ** 0.37, [cirq.rx(0.73).on(q[0]), cirq.ry(0.21).on(q[1])])
    U1 = c1.unitary(qubit_order=q)
    U2 = c2.unitary(qubit_order=q)
    np.testing.assert_allclose(_hs_overlap(U1, U2), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import cirq
from cirq.circuits.circuit import AbstractCircuit, Circuit, _apply_unitary_circuit, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache
from cirq.circuits.insert_strategy import InsertStrategy

def _random_unitary_s7(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _hs_overlap_s7(U, V):
    d = U.shape[0]
    return abs(np.trace(V.conj().T @ U)) / d

def test_fceg_r1_apply_unitary_circuit_complex_state_s7_1():
    q = cirq.LineQubit.range(2)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi2 = np.kron(psi, np.array([1.0, 0.0], dtype=complex))
    circuit = cirq.Circuit(cirq.CZ(q[0], q[1]) ** 0.37, cirq.rx(0.73).on(q[0]))
    psi2_tensor = psi2.reshape((2, 2))
    out_tensor = _apply_unitary_circuit(circuit, psi2_tensor, tuple(q), np.complex128)
    out = np.asarray(out_tensor).reshape(-1)
    U = circuit.unitary(qubit_order=q)
    expected = U @ psi2
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(out), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 8 ===
import numpy as np
import pytest
import cirq
from cirq.circuits.circuit import AbstractCircuit, Alignment, Circuit, _apply_unitary_circuit, _decompose_measurement_inversions, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache
from cirq.circuits.insert_strategy import InsertStrategy

def test_fceg_r2_decompose_measurement_inversions_s8_1():
    """[O4] Measurement inversion decomposition yields X on inverted qubits only."""
    q = cirq.LineQubit.range(3)
    op = cirq.measure(*q, key='m', invert_mask=(True, False, True))
    result = list(_decompose_measurement_inversions(op))
    assert result == [cirq.X(q[0]), cirq.X(q[2])]
    assert _decompose_measurement_inversions(cirq.H(q[0])) is NotImplemented

def test_fceg_r2_group_until_different_boundaries_s8_2():
    """[O4] _group_until_different groups runs; boundary at change of key."""
    items = [1, 1, 2, 2, 2, 3, 1]
    groups = list(_group_until_different(items, key=lambda x: x))
    assert groups == [(1, [1, 1]), (2, [2, 2, 2]), (3, [3]), (1, [1])]
    groups2 = list(_group_until_different(items, key=lambda x: x, val=lambda x: x * 10))
    assert groups2 == [(1, [10, 10]), (2, [20, 20, 20]), (3, [30]), (1, [10])]
    assert list(_group_until_different([], key=lambda x: x)) == []

def test_fceg_r2_group_into_moment_compatible_asymmetric_s8_3():
    """[I5] _group_into_moment_compatible with qubit-asymmetric ops."""
    q = cirq.LineQubit.range(3)
    ops = [cirq.X(q[0]), cirq.Y(q[1]), cirq.Z(q[0]), cirq.H(q[2])]
    groups = list(_group_into_moment_compatible(ops))
    assert groups == [[ops[0], ops[1]], [ops[2], ops[3]]]
    m = cirq.Moment(cirq.X(q[0]))
    groups2 = list(_group_into_moment_compatible([cirq.Y(q[1]), m, cirq.Z(q[2])]))
    assert groups2 == [[cirq.Y(q[1])], [m], [cirq.Z(q[2])]]

def test_fceg_r2_pick_inserted_ops_moment_indices_s8_4():
    """[O4] _pick_inserted_ops_moment_indices greedy assignment."""
    q = cirq.LineQubit.range(3)
    ops = [cirq.X(q[0]), cirq.Y(q[0]), cirq.Z(q[1]), cirq.H(q[0])]
    indices, frontier = _pick_inserted_ops_moment_indices(ops, start=0)
    assert list(indices) == [0, 1, 0, 2]
    assert frontier[q[0]] == 3
    assert frontier[q[1]] == 1
    indices2, frontier2 = _pick_inserted_ops_moment_indices([cirq.X(q[0])], start=5, frontier={q[0]: 7})
    assert list(indices2) == [7]
    assert frontier2[q[0]] == 8

def test_fceg_r2_get_earliest_accommodating_moment_index_s8_5():
    """[O4] get_earliest_accommodating_moment_index with qubit conflicts."""
    q = cirq.LineQubit.range(3)
    qubit_indices = {q[0]: 2, q[1]: 0}
    mkey_indices = {}
    ckey_indices = {}
    idx = get_earliest_accommodating_moment_index(cirq.X(q[0]), qubit_indices, mkey_indices, ckey_indices)
    assert idx == 3
    assert qubit_indices[q[0]] == 3
    idx2 = get_earliest_accommodating_moment_index(cirq.X(q[2]), qubit_indices, mkey_indices, ckey_indices)
    assert idx2 == 0
    idx3 = get_earliest_accommodating_moment_index(cirq.Moment(cirq.X(q[0])), qubit_indices, mkey_indices, ckey_indices, length=5)
    assert idx3 == 5

def test_fceg_r2_placement_cache_append_s8_6():
    """[O4] _PlacementCache.append tracks indices and length."""
    q = cirq.LineQubit.range(2)
    cache = _PlacementCache()
    i0 = cache.append(cirq.X(q[0]))
    assert i0 == 0
    i1 = cache.append(cirq.Y(q[0]))
    assert i1 == 1
    i2 = cache.append(cirq.Z(q[1]))
    assert i2 == 0
    i3 = cache.append(cirq.H(q[0]))
    assert i3 == 2
    assert cache._length == 3

# === Segment 9 ===
import numpy as np
import pytest
import cirq
from cirq.circuits.circuit import AbstractCircuit, Alignment, Circuit, _apply_unitary_circuit, _decompose_measurement_inversions, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache
from cirq.circuits.insert_strategy import InsertStrategy

def test_fceg_r2_next_prev_moment_operating_on_boundaries_s9_1():
    """[O4] next/prev_moment_operating_on boundary and exception contracts."""
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.Moment(cirq.X(q[0]), cirq.Y(q[1])), cirq.Moment(cirq.Z(q[0])))
    assert c.next_moment_operating_on([q[0]], 0) == 0
    assert c.next_moment_operating_on([q[0]], 1) == 1
    assert c.next_moment_operating_on([q[0]], 2) is None
    assert c.prev_moment_operating_on([q[0]], 2) == 1
    assert c.prev_moment_operating_on([q[0]], 1) == 0
    with pytest.raises(ValueError, match='Negative max_distance'):
        c.next_moment_operating_on([q[0]], 0, max_distance=-1)
    with pytest.raises(ValueError, match='Negative max_distance'):
        c.prev_moment_operating_on([q[0]], 2, max_distance=-1)
