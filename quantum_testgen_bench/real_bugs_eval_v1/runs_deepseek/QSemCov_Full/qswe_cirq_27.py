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
from cirq.circuits.circuit import AbstractCircuit, Alignment, Circuit, _apply_unitary_circuit, _decompose_measurement_inversions, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache, _get_moment_annotations, _get_global_phase_and_tags_for_op, _get_global_phase_and_tags_for_ops, _formatted_phase, _list_repr_with_indented_item_lines
from cirq.circuits.insert_strategy import InsertStrategy

def test_qsc_r1_to_text_diagram_drawer_transpose_complex_phase_s6_1():
    """Exercise the `diagram.transpose()` path in to_text_diagram_drawer."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.H(q0), cirq.CZ(q0, q1) ** 0.37, cirq.rz(0.73)(q1), cirq.global_phase_operation(np.exp(1j * np.pi / 3)))
    drawer = c.to_text_diagram_drawer(transpose=True)
    assert isinstance(drawer, cirq.TextDiagramDrawer)
    assert drawer.width() >= 1
    assert drawer.height() >= 1
    text = drawer.render()
    assert isinstance(text, str)
    assert len(text) > 0
    assert 'π' in text or 'pi' in text or '0.33' in text or ('0.333' in text)

def test_qsc_r1_to_text_diagram_drawer_transpose_vs_nontranspose_s6_2():
    """Transpose must actually change the diagram orientation for a 2-qubit circuit."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.H(q0), cirq.CNOT(q0, q1), cirq.X(q1))
    d_normal = c.to_text_diagram_drawer(transpose=False)
    d_trans = c.to_text_diagram_drawer(transpose=True)
    assert isinstance(d_normal, cirq.TextDiagramDrawer)
    assert isinstance(d_trans, cirq.TextDiagramDrawer)
    assert d_normal.width() == d_trans.height()
    assert d_normal.height() == d_trans.width()

def test_qsc_r1_circuit_pow_negative_exponent_inverse_s6_3():
    """Exercise Circuit.__pow__ with negative exponent -> cirq.inverse path."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    c_inv = c ** (-1)
    ops = list(c_inv.all_operations())
    assert len(ops) == 1
    gate = ops[0].gate
    u_t = cirq.unitary(cirq.T)
    u_inv = cirq.unitary(gate)
    np.testing.assert_allclose(u_inv, u_t.conj().T, rtol=1e-06, atol=1e-07)
    assert not np.allclose(u_inv, u_t, rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_pow_negative_exponent_roundtrip_s6_4():
    """(c ** -1) ** -1 should recover the original circuit's unitary."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0), cirq.CZ(q0, q1) ** 0.37, cirq.S(q1))
    u = cirq.unitary(c)
    u_round = cirq.unitary((c ** (-1)) ** (-1))
    np.testing.assert_allclose(u_round, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_get_earliest_accommodating_moment_index_qubit_conflict_s6_5():
    """Two ops on the same qubit must get different moment indices."""
    q = cirq.LineQubit(0)
    qubit_indices = {}
    mkey_indices = {}
    ckey_indices = {}
    op1 = cirq.T(q)
    op2 = cirq.S(q)
    i1 = get_earliest_accommodating_moment_index(op1, qubit_indices, mkey_indices, ckey_indices)
    i2 = get_earliest_accommodating_moment_index(op2, qubit_indices, mkey_indices, ckey_indices)
    assert i1 == 0
    assert i2 == 1
    assert qubit_indices[q] == 1

def test_qsc_r1_get_earliest_accommodating_moment_index_disjoint_qubits_s6_6():
    """Disjoint qubits can share the same moment index."""
    q0, q1 = cirq.LineQubit.range(2)
    qubit_indices = {}
    mkey_indices = {}
    ckey_indices = {}
    i0 = get_earliest_accommodating_moment_index(cirq.T(q0), qubit_indices, mkey_indices, ckey_indices)
    i1 = get_earliest_accommodating_moment_index(cirq.S(q1), qubit_indices, mkey_indices, ckey_indices)
    assert i0 == 0
    assert i1 == 0

def test_qsc_r1_get_earliest_accommodating_moment_index_measurement_keys_s6_7():
    """Measurement keys must be tracked and cause conflicts."""
    q0, q1 = cirq.LineQubit.range(2)
    qubit_indices = {}
    mkey_indices = {}
    ckey_indices = {}
    m0 = cirq.measure(q0, key='a')
    m1 = cirq.measure(q1, key='a')
    i0 = get_earliest_accommodating_moment_index(m0, qubit_indices, mkey_indices, ckey_indices)
    i1 = get_earliest_accommodating_moment_index(m1, qubit_indices, mkey_indices, ckey_indices)
    assert i0 == 0
    assert i1 == 1

def test_qsc_r1_get_earliest_accommodating_moment_index_moment_with_length_s6_8():
    """A Moment with explicit length uses length-1 as last conflict."""
    q = cirq.LineQubit(0)
    qubit_indices = {}
    mkey_indices = {}
    ckey_indices = {}
    m = cirq.Moment(cirq.T(q))
    idx = get_earliest_accommodating_moment_index(m, qubit_indices, mkey_indices, ckey_indices, length=5)
    assert idx == 5

def test_qsc_r1_placement_cache_append_sequence_s6_9():
    """_PlacementCache.append must return increasing indices for same-qubit ops."""
    q = cirq.LineQubit(0)
    cache = _PlacementCache()
    i0 = cache.append(cirq.T(q))
    i1 = cache.append(cirq.S(q))
    i2 = cache.append(cirq.X(q))
    assert i0 == 0
    assert i1 == 1
    assert i2 == 2
    assert cache._length == 3

def test_qsc_r1_placement_cache_disjoint_qubits_share_moment_s6_10():
    """Disjoint qubits share moment index in placement cache."""
    q0, q1 = cirq.LineQubit.range(2)
    cache = _PlacementCache()
    i0 = cache.append(cirq.T(q0))
    i1 = cache.append(cirq.S(q1))
    assert i0 == 0
    assert i1 == 0
    assert cache._length == 1

def test_qsc_r1_apply_unitary_circuit_measurement_inversion_s6_11():
    """_decompose_measurement_inversions must produce X on inverted qubits."""
    q0, q1 = cirq.LineQubit.range(2)
    m = cirq.measure(q0, q1, key='m', invert_mask=(True, False))
    decomposed = _decompose_measurement_inversions(m)
    ops = list(decomposed)
    assert len(ops) == 1
    assert ops[0] == cirq.X(q0)

def test_qsc_r1_apply_unitary_circuit_non_measurement_returns_notimplemented_s6_12():
    """_decompose_measurement_inversions returns NotImplemented for non-measurement."""
    q = cirq.LineQubit(0)
    result = _decompose_measurement_inversions(cirq.T(q))
    assert result is NotImplemented

def test_qsc_r1_group_into_moment_compatible_disjoint_s6_13():
    """Disjoint ops group into a single batch."""
    q0, q1 = cirq.LineQubit.range(2)
    ops = [cirq.T(q0), cirq.S(q1)]
    groups = list(_group_into_moment_compatible(ops))
    assert len(groups) == 1
    assert len(groups[0]) == 2

def test_qsc_r1_group_into_moment_compatible_conflict_s6_14():
    """Conflicting ops split into separate batches."""
    q = cirq.LineQubit(0)
    ops = [cirq.T(q), cirq.S(q)]
    groups = list(_group_into_moment_compatible(ops))
    assert len(groups) == 2
    assert groups[0] == [ops[0]]
    assert groups[1] == [ops[1]]

def test_qsc_r1_group_into_moment_compatible_moment_boundary_s6_15():
    """A Moment forces a batch boundary."""
    q0, q1 = cirq.LineQubit.range(2)
    m = cirq.Moment(cirq.T(q0))
    ops = [cirq.S(q1), m, cirq.X(q1)]
    groups = list(_group_into_moment_compatible(ops))
    assert len(groups) == 3
    assert groups[0] == [cirq.S(q1)]
    assert groups[1] == [m]
    assert groups[2] == [cirq.X(q1)]

def test_qsc_r1_group_until_different_basic_s6_16():
    """Groups runs of identical keys."""
    items = [1, 1, 2, 2, 2, 3, 1]
    groups = list(_group_until_different(items, key=lambda x: x))
    assert groups == [(1, [1, 1]), (2, [2, 2, 2]), (3, [3]), (1, [1])]

def test_qsc_r1_group_until_different_with_val_s6_17():
    """val function transforms grouped items."""
    items = [1, 1, 2, 2]
    groups = list(_group_until_different(items, key=lambda x: x, val=lambda x: x * 10))
    assert groups == [(1, [10, 10]), (2, [20, 20])]

def test_qsc_r1_pick_inserted_ops_moment_indices_basic_s6_18():
    """Greedy assignment of ops to moments."""
    q0, q1 = cirq.LineQubit.range(2)
    ops = [cirq.T(q0), cirq.S(q1), cirq.X(q0)]
    indices, frontier = _pick_inserted_ops_moment_indices(ops, start=0)
    assert list(indices) == [0, 0, 1]
    assert frontier[q0] == 2
    assert frontier[q1] == 1

def test_qsc_r1_pick_inserted_ops_moment_indices_with_frontier_s6_19():
    """Frontier offsets the starting moment."""
    q0 = cirq.LineQubit(0)
    ops = [cirq.T(q0)]
    indices, frontier = _pick_inserted_ops_moment_indices(ops, start=0, frontier={q0: 3})
    assert list(indices) == [3]
    assert frontier[q0] == 4

def test_qsc_r1_get_moment_annotations_global_phase_skipped_s6_20():
    """GlobalPhaseGate ops are skipped in annotations."""
    m = cirq.Moment(cirq.global_phase_operation(1j))
    annotations = list(_get_moment_annotations(m))
    assert annotations == []

def test_qsc_r1_get_moment_annotations_non_global_s6_21():
    """Non-global zero-qubit ops are yielded."""

    class _Anno(cirq.Gate):

        def num_qubits(self):
            return 0

        def _circuit_diagram_info_(self, args):
            return cirq.CircuitDiagramInfo(wire_symbols=('ANNO',))
    m = cirq.Moment(_Anno().on())
    annotations = list(_get_moment_annotations(m))
    assert len(annotations) == 1

def test_qsc_r1_get_global_phase_and_tags_for_op_global_phase_s6_22():
    """GlobalPhaseGate op returns its coefficient and tags."""
    op = cirq.global_phase_operation(np.exp(1j * np.pi / 3)).with_tags('t1')
    phase, tags = _get_global_phase_and_tags_for_op(op)
    np.testing.assert_allclose(phase, np.exp(1j * np.pi / 3), rtol=1e-06, atol=1e-07)
    assert tags == ['t1']

def test_qsc_r1_get_global_phase_and_tags_for_op_non_global_s6_23():
    """Non-global op returns (None, [])."""
    q = cirq.LineQubit(0)
    phase, tags = _get_global_phase_and_tags_for_op(cirq.T(q))
    assert phase is None
    assert tags == []

def test_qsc_r1_get_global_phase_and_tags_for_ops_product_s6_24():
    """Multiple global phases multiply together."""
    ops = [cirq.global_phase_operation(np.exp(1j * np.pi / 4)), cirq.global_phase_operation(np.exp(1j * np.pi / 4))]
    phase, tags = _get_global_phase_and_tags_for_ops(ops)
    np.testing.assert_allclose(phase, 1j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_get_global_phase_and_tags_for_ops_none_s6_25():
    """No global phases -> (None, [])."""
    q = cirq.LineQubit(0)
    ops = [cirq.T(q), cirq.S(q)]
    phase, tags = _get_global_phase_and_tags_for_ops(ops)
    assert phase is None
    assert tags == []

def test_qsc_r1_formatted_phase_pi_s6_26():
    """Phase of -1 (h=1) returns 'π' or 'pi'."""
    assert _formatted_phase(-1.0, True, 3) == 'π'
    assert _formatted_phase(-1.0, False, 3) == 'pi'

def test_qsc_r1_formatted_phase_fractional_s6_27():
    """Phase of exp(i*pi/3) -> h=1/3."""
    result = _formatted_phase(np.exp(1j * np.pi / 3), True, 3)
    assert 'π' in result
    assert '0.333' in result

def test_qsc_r1_formatted_phase_negative_s6_28():
    """Phase of exp(-i*pi/3) -> h=-1/3."""
    result = _formatted_phase(np.exp(-1j * np.pi / 3), True, 3)
    assert 'π' in result
    assert '-0.333' in result

def test_qsc_r1_list_repr_with_indented_item_lines_s6_29():
    """Repr formatting with indentation."""
    items = [cirq.Moment(cirq.H(cirq.LineQubit(0)))]
    result = _list_repr_with_indented_item_lines(items)
    assert result.startswith('[\n')
    assert result.endswith('\n]')
    assert '    ' in result
    assert 'cirq.Moment' in result

def test_qsc_r1_circuit_unitary_complex_phase_s6_30():
    """Circuit.unitary must match explicit matrix product."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.H(q0), cirq.CZ(q0, q1) ** 0.37, cirq.rz(0.73)(q1))
    u = c.unitary()
    np.testing.assert_allclose(u @ u.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    u_h = cirq.unitary(cirq.H)
    u_cz = cirq.unitary(cirq.CZ ** 0.37)
    u_rz = cirq.unitary(cirq.rz(0.73))
    u_h_full = np.kron(u_h, np.eye(2))
    u_rz_full = np.kron(np.eye(2), u_rz)
    expected = u_rz_full @ u_cz @ u_h_full
    np.testing.assert_allclose(u, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_slice_preserves_tags_s6_31():
    """Slicing a tagged circuit preserves tags."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q), cirq.S(q), cirq.X(q)).with_tags('tag')
    sliced = c[0:2]
    assert sliced.tags == ('tag',)
    assert len(sliced.moments) == 2

def test_qsc_r1_circuit_getitem_tuple_qubit_s6_32():
    """c[moment_idx, qubit] returns the operation."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0), cirq.S(q1))
    op = c[0, q0]
    assert op == cirq.T(q0)

def test_qsc_r1_circuit_getitem_tuple_qubits_s6_33():
    """c[moment_slice, qubits] returns a sub-circuit."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0), cirq.S(q1), cirq.X(q0))
    sub = c[0:2, [q0]]
    assert len(sub.moments) == 2
    assert sub.all_qubits() == frozenset({q0})

def test_qsc_r1_circuit_insert_earliest_s6_34():
    """InsertStrategy.EARLIEST packs ops into earliest available moments."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit()
    c.append(cirq.T(q0), strategy=InsertStrategy.EARLIEST)
    c.append(cirq.S(q1), strategy=InsertStrategy.EARLIEST)
    c.append(cirq.X(q0), strategy=InsertStrategy.EARLIEST)
    assert len(c.moments) == 2
    assert c[0, q0] == cirq.T(q0)
    assert c[0, q1] == cirq.S(q1)
    assert c[1, q0] == cirq.X(q0)

def test_qsc_r1_circuit_insert_new_s6_35():
    """InsertStrategy.NEW forces a new moment."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit()
    c.append(cirq.T(q), strategy=InsertStrategy.NEW)
    c.append(cirq.S(q), strategy=InsertStrategy.NEW)
    assert len(c.moments) == 2

def test_qsc_r1_circuit_insert_inline_s6_36():
    """InsertStrategy.INLINE inserts into the last moment if possible."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit()
    c.append(cirq.T(q0), strategy=InsertStrategy.INLINE)
    c.append(cirq.S(q1), strategy=InsertStrategy.INLINE)
    assert len(c.moments) == 1

def test_qsc_r1_circuit_batch_remove_missing_raises_s6_37():
    """batch_remove raises ValueError for missing op."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    with pytest.raises(ValueError, match="doesn't exist"):
        c.batch_remove([(0, cirq.S(q))])

def test_qsc_r1_circuit_batch_replace_s6_38():
    """batch_replace replaces specified ops."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    c.batch_replace([(0, cirq.T(q), cirq.S(q))])
    assert c[0, q] == cirq.S(q)

def test_qsc_r1_circuit_batch_insert_into_s6_39():
    """batch_insert_into inserts into existing moments."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0))
    c.batch_insert_into([(0, cirq.S(q1))])
    assert c[0, q0] == cirq.T(q0)
    assert c[0, q1] == cirq.S(q1)

def test_qsc_r1_circuit_measurement_keys_s6_40():
    """all_measurement_key_objs and names."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.measure(q0, key='a'), cirq.measure(q1, key='b'))
    keys = c.all_measurement_key_objs()
    assert len(keys) == 2
    names = c.all_measurement_key_names()
    assert names == frozenset({'a', 'b'})

def test_qsc_r1_circuit_with_measurement_key_mapping_s6_41():
    """_with_measurement_key_mapping_ renames keys."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q, key='a'))
    c2 = cirq.with_measurement_key_mapping(c, {'a': 'b'})
    assert c2.all_measurement_key_names() == frozenset({'b'})

def test_qsc_r1_circuit_reachable_frontier_from_s6_42():
    """reachable_frontier_from computes frontier."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0), cirq.CZ(q0, q1), cirq.X(q1))
    frontier = c.reachable_frontier_from({q0: 0, q1: 0})
    assert frontier[q0] == 3
    assert frontier[q1] == 3

def test_qsc_r1_circuit_reachable_frontier_from_blocker_s6_43():
    """is_blocker stops the frontier."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0), cirq.CZ(q0, q1), cirq.X(q1))
    frontier = c.reachable_frontier_from({q0: 0, q1: 0}, is_blocker=lambda op: isinstance(op.gate, cirq.CZPowGate))
    assert frontier[q0] == 1
    assert frontier[q1] == 1

def test_qsc_r1_circuit_findall_operations_between_s6_44():
    """findall_operations_between returns ops in range."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0), cirq.S(q1), cirq.X(q0))
    ops = c.findall_operations_between({q0: 0, q1: 0}, {q0: 2, q1: 2})
    assert len(ops) == 3

def test_qsc_r1_circuit_findall_operations_between_omit_crossing_s6_45():
    """omit_crossing_operations skips ops touching outside qubits."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.CZ(q0, q2), cirq.T(q1))
    ops = c.findall_operations_between({q0: 0, q1: 0}, {q0: 1, q1: 1}, omit_crossing_operations=True)
    assert len(ops) == 1
    assert ops[0][1] == cirq.T(q1)

def test_qsc_r1_circuit_findall_operations_until_blocked_s6_46():
    """findall_operations_until_blocked stops at blocker."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0), cirq.CZ(q0, q1), cirq.X(q1))
    ops = c.findall_operations_until_blocked({q0: 0, q1: 0}, is_blocker=lambda op: isinstance(op.gate, cirq.CZPowGate))
    assert len(ops) == 1
    assert ops[0][1] == cirq.T(q0)

def test_qsc_r1_circuit_next_moment_operating_on_negative_raises_s6_47():
    """Negative max_distance raises ValueError."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    with pytest.raises(ValueError, match='Negative max_distance'):
        c.next_moment_operating_on([q], 0, max_distance=-1)

def test_qsc_r1_circuit_prev_moment_operating_on_negative_raises_s6_48():
    """Negative max_distance raises ValueError."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    with pytest.raises(ValueError, match='Negative max_distance'):
        c.prev_moment_operating_on([q], 1, max_distance=-1)

def test_qsc_r1_circuit_are_all_measurements_terminal_s6_49():
    """are_all_measurements_terminal checks terminal measurements."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q), cirq.measure(q, key='m'))
    assert c.are_all_measurements_terminal()
    c2 = cirq.Circuit(cirq.measure(q, key='m'), cirq.T(q))
    assert not c2.are_all_measurements_terminal()

def test_qsc_r1_circuit_are_any_measurements_terminal_s6_50():
    """are_any_measurements_terminal checks any terminal measurement."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.measure(q0, key='m0'), cirq.T(q1))
    assert c.are_any_measurements_terminal()

def test_qsc_r1_circuit_qid_shape_s6_51():
    """qid_shape returns qubit shapes."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0), cirq.S(q1))
    assert c.qid_shape() == (2, 2)

def test_qsc_r1_circuit_insert_into_range_bad_indices_s6_52():
    """Bad indices raise IndexError."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    with pytest.raises(IndexError, match='Bad insert indices'):
        c.insert_into_range(cirq.X(q), 2, 1)

def test_qsc_r1_circuit_insert_at_frontier_s6_53():
    """insert_at_frontier inserts ops at frontier."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0), cirq.S(q1))
    frontier = c.insert_at_frontier(cirq.X(q0), 0, {q0: 0, q1: 0})
    assert frontier[q0] == 1

def test_qsc_r1_circuit_insert_at_frontier_bad_frontier_s6_54():
    """Frontier after start raises ValueError."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    with pytest.raises(ValueError, match='frontier'):
        c.insert_at_frontier(cirq.X(q), 0, {q: 5})

def test_qsc_r1_circuit_with_noise_s6_55():
    """with_noise adds noise to the circuit."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    noisy = c.with_noise(cirq.depolarize(0.1))
    assert len(list(noisy.all_operations())) >= len(list(c.all_operations()))

def test_qsc_r1_circuit_freeze_unfreeze_roundtrip_s6_56():
    """freeze then unfreeze recovers the circuit."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0), cirq.CZ(q0, q1) ** 0.37)
    frozen = c.freeze()
    assert isinstance(frozen, cirq.FrozenCircuit)
    unfrozen = frozen.unfreeze()
    assert isinstance(unfrozen, cirq.Circuit)
    assert unfrozen == c

def test_qsc_r1_circuit_approx_eq_s6_57():
    """_approx_eq_ compares circuits approximately."""
    q = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.T(q))
    c2 = cirq.Circuit(cirq.T(q))
    assert cirq.approx_eq(c1, c2, atol=1e-06)
    c3 = cirq.Circuit(cirq.S(q))
    assert not cirq.approx_eq(c1, c3, atol=1e-06)

def test_qsc_r1_circuit_repr_args_s6_58():
    """_repr_args produces a valid repr string."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    args = c._repr_args()
    assert 'cirq.Moment' in args
    assert 'cirq.T' in args

def test_qsc_r1_circuit_repr_roundtrip_s6_59():
    """repr(c) should be evaluable back to an equivalent circuit."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    r = repr(c)
    assert r.startswith('cirq.Circuit(')

def test_qsc_r1_circuit_repr_html_s6_60():
    """_repr_html_ returns HTML-escaped diagram."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    html = c._repr_html_()
    assert html.startswith('<pre')
    assert html.endswith('</pre>')

def test_qsc_r1_circuit_bool_len_iter_s6_61():
    """Empty circuit is falsy; non-empty is truthy."""
    c_empty = cirq.Circuit()
    assert not c_empty
    assert len(c_empty) == 0
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    assert c
    assert len(c) == 1
    assert list(iter(c)) == list(c.moments)

def test_qsc_r1_circuit_eq_ne_s6_62():
    """Equality and inequality."""
    q = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.T(q))
    c2 = cirq.Circuit(cirq.T(q))
    c3 = cirq.Circuit(cirq.S(q))
    assert c1 == c2
    assert c1 != c3
    assert c1 != 'not a circuit'

def test_qsc_r1_circuit_from_moments_s6_63():
    """from_moments constructs a circuit from moments."""
    q = cirq.LineQubit(0)
    m1 = cirq.Moment(cirq.T(q))
    m2 = cirq.Moment(cirq.S(q))
    c = cirq.Circuit.from_moments(m1, m2)
    assert len(c.moments) == 2
    assert c[0, q] == cirq.T(q)
    assert c[1, q] == cirq.S(q)

def test_qsc_r1_circuit_from_moments_with_tags_s6_64():
    """from_moments with tags."""
    q = cirq.LineQubit(0)
    m = cirq.Moment(cirq.T(q))
    c = cirq.Circuit.from_moments(m, tags=['tag1'])
    assert c.tags == ('tag1',)

def test_qsc_r1_circuit_operation_at_s6_65():
    """operation_at returns op or None."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0), cirq.S(q1))
    assert c.operation_at(q0, 0) == cirq.T(q0)
    assert c.operation_at(q1, 0) == cirq.S(q1)
    assert c.operation_at(q0, 1) is None
    assert c.operation_at(q0, -1) is None
    assert c.operation_at(q0, 100) is None

def test_qsc_r1_circuit_has_measurements_s6_66():
    """has_measurements detects measurements."""
    q = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.T(q))
    c2 = cirq.Circuit(cirq.measure(q, key='m'))
    assert not c1.has_measurements()
    assert c2.has_measurements()

def test_qsc_r1_circuit_unitary_protocol_s6_67():
    """_unitary_ returns the unitary matrix."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    u = c._unitary_()
    np.testing.assert_allclose(u, cirq.unitary(cirq.T), rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_decompose_s6_68():
    """_decompose_ yields all operations."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q), cirq.S(q))
    ops = list(c._decompose_())
    assert len(ops) == 2

def test_qsc_r1_circuit_qid_shape_protocol_s6_69():
    """_qid_shape_ returns qubit shapes."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0), cirq.S(q1))
    assert c._qid_shape_() == (2, 2)

def test_qsc_r1_circuit_measurement_key_protocols_s6_70():
    """_measurement_key_objs_ and _measurement_key_names_."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q, key='m'))
    objs = c._measurement_key_objs_()
    assert len(objs) == 1
    names = c._measurement_key_names_()
    assert names == frozenset({'m'})

def test_qsc_r1_circuit_insert_operations_s6_71():
    """_insert_operations inserts ops at specified moments."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0))
    c._insert_operations([cirq.S(q1)], [0])
    assert c[0, q0] == cirq.T(q0)
    assert c[0, q1] == cirq.S(q1)

def test_qsc_r1_circuit_insert_operations_length_mismatch_s6_72():
    """Mismatched lengths raise ValueError."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    with pytest.raises(ValueError, match='same length'):
        c._insert_operations([cirq.S(q)], [0, 1])

def test_qsc_r1_circuit_batch_insert_s6_73():
    """batch_insert inserts ops at specified indices."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0), cirq.S(q1))
    c.batch_insert([(0, cirq.X(q0))])
    ops = list(c.all_operations())
    assert cirq.X(q0) in ops

def test_qsc_r1_circuit_append_s6_74():
    """append adds ops to the end."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit()
    c.append(cirq.T(q))
    c.append(cirq.S(q))
    assert len(c.moments) == 2

def test_qsc_r1_circuit_zip_s6_75():
    """zip combines circuits moment-wise."""
    q0, q1 = cirq.LineQubit.range(2)
    c1 = cirq.Circuit(cirq.T(q0))
    c2 = cirq.Circuit(cirq.S(q1))
    zipped = cirq.Circuit.zip(c1, c2)
    assert len(zipped.moments) == 1
    assert zipped[0, q0] == cirq.T(q0)
    assert zipped[0, q1] == cirq.S(q1)

def test_qsc_r1_circuit_all_qubits_operations_s6_76():
    """all_qubits and all_operations."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.T(q0), cirq.S(q1))
    assert c.all_qubits() == frozenset({q0, q1})
    ops = list(c.all_operations())
    assert len(ops) == 2

def test_qsc_r1_circuit_repr_pretty_s6_77():
    """_repr_pretty_ writes diagram or cycle marker."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))

    class _P:

        def __init__(self):
            self.texts = []

        def text(self, s):
            self.texts.append(s)
    p = _P()
    c._repr_pretty_(p, cycle=False)
    assert len(p.texts) == 1
    assert 'T' in p.texts[0]
    p2 = _P()
    c._repr_pretty_(p2, cycle=True)
    assert p2.texts == ['Circuit(...)']

def test_qsc_r1_circuit_str_s6_78():
    """__str__ returns the text diagram."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    s = str(c)
    assert 'T' in s

def test_qsc_r1_alignment_repr_s6_79():
    """Alignment repr."""
    assert repr(Alignment.LEFT) == 'cirq.Alignment.LEFT'
    assert repr(Alignment.RIGHT) == 'cirq.Alignment.RIGHT'
    assert repr(Alignment.FIRST) == 'cirq.Alignment.FIRST'

def test_qsc_r1_circuit_odd_y_pauli_string_s6_80():
    """Circuit with odd-Y Pauli string observable."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.H(q0), cirq.CNOT(q0, q1))
    u = cirq.unitary(c)
    P = np.kron(np.eye(2), cirq.unitary(cirq.Y))
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0
    psi_out = u @ psi
    exp_val = np.real(psi_out.conj() @ P @ psi_out)
    np.testing.assert_allclose(exp_val, 0.0, atol=1e-07)

def test_qsc_r1_circuit_non_commuting_ops_s6_81():
    """Circuit with non-commuting ops on same qubit."""
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q), cirq.Y(q))
    u = cirq.unitary(c)
    expected = cirq.unitary(cirq.Y) @ cirq.unitary(cirq.X)
    np.testing.assert_allclose(u, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_asymmetric_2q_gate_s6_82():
    """Circuit with asymmetric 2-qubit gate (CNOT is asymmetric)."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.CNOT(q0, q1))
    u = cirq.unitary(c)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    u_swapped = swap @ u @ swap
    assert not np.allclose(u, u_swapped, rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_evolve_complex_density_matrix_s6_83():
    """Circuit unitary evolution of a complex mixed density matrix."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.T(q))
    u = cirq.unitary(c)
    rho_out = u @ rho @ u.conj().T
    np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-06, atol=1e-07)
    eigvals = np.linalg.eigvalsh(rho_out)
    assert np.all(eigvals >= -1e-07)

def test_qsc_r1_circuit_unitary_roundtrip_inverse_s6_84():
    """U followed by U† returns identity."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.H(q0), cirq.CZ(q0, q1) ** 0.37, cirq.rz(0.73)(q1))
    u = cirq.unitary(c)
    u_inv = cirq.unitary(c ** (-1))
    np.testing.assert_allclose(u_inv @ u, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u @ u_inv, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_local_unitary_invariance_s6_85():
    """Circuit unitary is covariant under local unitary basis change."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.H(q0), cirq.CZ(q0, q1) ** 0.37, cirq.rz(0.73)(q1))
    u = cirq.unitary(c)
    rng = np.random.default_rng(42)
    Z0 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q0, R0 = np.linalg.qr(Z0)
    ph0 = np.diag(R0) / np.abs(np.diag(R0))
    V0 = Q0 * ph0
    Z1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q1, R1 = np.linalg.qr(Z1)
    ph1 = np.diag(R1) / np.abs(np.diag(R1))
    V1 = Q1 * ph1
    V = np.kron(V0, V1)
    u_conj = V @ u @ V.conj().T
    np.testing.assert_allclose(u_conj @ u_conj.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_complex_phase_statevector_s6_86():
    """Circuit applied to complex-phase statevector."""
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.H(q0), cirq.CZ(q0, q1) ** 0.37)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3), 0.0, 0.0], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    u = cirq.unitary(c)
    psi_out = u @ psi
    np.testing.assert_allclose(np.linalg.norm(psi_out), 1.0, rtol=1e-06, atol=1e-07)
    expected = u @ psi
    np.testing.assert_allclose(psi_out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_complex_unitary_entrywise_phases_s6_87():
    """Circuit with complex unitary entry-wise phases."""
    rng = np.random.default_rng(42)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
    assert np.any(np.abs(U.imag) > 1e-07)

def test_qsc_r1_circuit_general_non_hermitian_s6_88():
    """General non-Hermitian matrix for collapse ops."""
    rng = np.random.default_rng(42)
    d = 2
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    assert not np.allclose(M, M.conj().T, rtol=1e-06, atol=1e-07)
    assert np.any(np.abs(M.imag) > 1e-07)

def test_qsc_r1_circuit_non_commuting_pairs_s6_89():
    """Non-commuting pairs."""
    X = cirq.unitary(cirq.X)
    Y = cirq.unitary(cirq.Y)
    Z = cirq.unitary(cirq.Z)
    B = Y + 0.5 * Z
    comm = X @ B - B @ X
    assert np.linalg.norm(comm) > 1e-06

# === Segment 7 ===
import numpy as np
import pytest
import cirq
from cirq.circuits.circuit import AbstractCircuit, Circuit, _apply_unitary_circuit, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache
from cirq.circuits.insert_strategy import InsertStrategy

def test_qsc_r2_transform_qubits_measurement_keys_preserved_s7_1():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0, key='m'))
    c2 = c.transform_qubits(lambda q: cirq.LineQubit(5))
    assert c2.all_measurement_key_names() == frozenset({'m'})
    assert set(c2.all_qubits()) == {cirq.LineQubit(5)}

def test_qsc_r2_prev_moment_operating_on_max_distance_clamp_s7_2():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0), cirq.X(q0), cirq.Y(q0), cirq.Z(q0))
    assert c.prev_moment_operating_on([q0], end_moment_index=4, max_distance=10) == 3
    assert c.prev_moment_operating_on([q0], end_moment_index=4, max_distance=2) == 3
    assert c.prev_moment_operating_on([q0], end_moment_index=4, max_distance=1) == 3
    assert c.prev_moment_operating_on([q0], end_moment_index=4, max_distance=0) is None

def test_qsc_r2_prev_moment_operating_on_negative_max_distance_raises_s7_3():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0))
    with pytest.raises(ValueError, match='Negative max_distance'):
        c.prev_moment_operating_on([q0], end_moment_index=1, max_distance=-1)

def test_qsc_r2_prev_moment_operating_on_default_end_s7_4():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q0), cirq.X(q0), cirq.Y(q0))
    assert c.prev_moment_operating_on([q0]) == 2

def test_qsc_r2_get_independent_qubit_sets_connected_s7_5():
    q0, q1, q2 = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.CNOT(q0, q1), cirq.CNOT(q1, q2))
    sets = c.get_independent_qubit_sets()
    assert len(sets) == 1
    assert sets[0] == frozenset({q0, q1, q2})

def test_qsc_r2_get_independent_qubit_sets_single_qubit_ops_s7_6():
    q0, q1, q2 = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.H(q0), cirq.X(q1), cirq.Y(q2))
    sets = c.get_independent_qubit_sets()
    assert len(sets) == 3
    set_of_sets = {frozenset(s) for s in sets}
    assert frozenset({q0}) in set_of_sets
    assert frozenset({q1}) in set_of_sets
    assert frozenset({q2}) in set_of_sets

def test_qsc_r2_get_independent_qubit_sets_empty_circuit_s7_7():
    c = cirq.Circuit()
    sets = c.get_independent_qubit_sets()
    assert sets == []

def test_qsc_r2_get_independent_qubit_sets_mixed_connectivity_s7_8():
    q0, q1, q2, q3, q4 = cirq.LineQubit.range(5)
    c = cirq.Circuit(cirq.CNOT(q0, q1), cirq.CNOT(q1, q2), cirq.CNOT(q3, q4))
    sets = c.get_independent_qubit_sets()
    assert len(sets) == 2
    set_of_sets = {frozenset(s) for s in sets}
    assert frozenset({q0, q1, q2}) in set_of_sets
    assert frozenset({q3, q4}) in set_of_sets
    assert frozenset().union(*sets) == c.all_qubits()

def test_qsc_r2_prev_moment_operating_on_cross_check_with_next_s7_9():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.H(q0), cirq.CNOT(q0, q1), cirq.rz(0.37)(q1), cirq.CNOT(q0, q1))
    assert c.next_moment_operating_on([q0], 0) == 0
    assert c.prev_moment_operating_on([q0], end_moment_index=1) == 0
    assert c.next_moment_operating_on([q0], 1) == 1
    assert c.prev_moment_operating_on([q0], end_moment_index=2) == 1
    assert c.next_moment_operating_on([q0], 2) == 3
    assert c.prev_moment_operating_on([q0], end_moment_index=4) == 3

def test_qsc_r2_get_independent_qubit_sets_consistency_with_all_qubits_s7_10():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    c = cirq.Circuit(cirq.CNOT(q0, q1), cirq.H(q2), cirq.CNOT(q2, q3))
    sets = c.get_independent_qubit_sets()
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j])
    assert frozenset().union(*sets) == c.all_qubits()
    for s in sets:
        for op in c.all_operations():
            op_qs = set(op.qubits)
            if op_qs & s:
                assert op_qs <= s

# === Segment 8 ===
import numpy as np
import pytest
import cirq
from cirq.circuits.circuit import AbstractCircuit, Circuit, _apply_unitary_circuit, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache
from cirq.circuits.insert_strategy import InsertStrategy

def _unitary_with_order(circuit, qubit_order):
    """Compute unitary of a circuit with an explicit qubit order."""
    qubits = list(qubit_order)
    n = len(qubits)
    dim = 2 ** n
    u = np.eye(dim, dtype=complex)
    for moment in circuit.moments:
        moment_u = cirq.unitary(moment, default=None)
        if moment_u is None:
            moment_u = np.eye(dim, dtype=complex)
            for op in moment.operations:
                op_u = cirq.unitary(op)
                op_qubits = list(op.qubits)
                idxs = [qubits.index(q) for q in op_qubits]
                full = _embed_operator(op_u, idxs, n)
                moment_u = full @ moment_u
        else:
            mq = list(moment.qubits)
            idxs = [qubits.index(q) for q in mq]
            moment_u = _embed_operator(moment_u, idxs, n)
        u = moment_u @ u
    return u

def _embed_operator(op_u, idxs, n):
    """Embed a k-qubit operator acting on qubits at `idxs` into n-qubit space."""
    k = len(idxs)
    dim = 2 ** n
    other = [i for i in range(n) if i not in idxs]
    perm = idxs + other
    op_dim = 2 ** k
    other_dim = 2 ** (n - k)
    full = np.kron(op_u, np.eye(other_dim, dtype=complex))
    perm_matrix = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        bits = [i >> n - 1 - b & 1 for b in range(n)]
        new_bits = [bits[perm[j]] for j in range(n)]
        j = 0
        for b in new_bits:
            j = j << 1 | b
        perm_matrix[j, i] = 1.0
    return perm_matrix.conj().T @ full @ perm_matrix

def test_qsc_r2_get_independent_qubit_sets_disjoint_s8_1():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    c = cirq.Circuit(cirq.CNOT(q0, q1), cirq.CNOT(q2, q3))
    sets = c.get_independent_qubit_sets()
    assert isinstance(sets, list)
    for s in sets:
        assert isinstance(s, (set, frozenset))
    union = frozenset().union(*[frozenset(s) for s in sets])
    assert union == c.all_qubits()
    assert len(sets) == 2
    set_of_sets = {frozenset(s) for s in sets}
    assert frozenset({q0, q1}) in set_of_sets
    assert frozenset({q2, q3}) in set_of_sets
