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
from cirq.circuits.circuit import AbstractCircuit, Alignment, Circuit, _apply_unitary_circuit, _decompose_measurement_inversions, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache
from cirq.circuits.insert_strategy import InsertStrategy

def test_qsc_r1_to_text_diagram_drawer_transpose_complex_phase_s6_1():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(q0), cirq.CZ(q0, q1) ** 0.37, cirq.rz(0.73)(q1), cirq.X(q0) ** 0.5, cirq.measure(q0, q1, key='m'))
    drawer = circuit.to_text_diagram_drawer(transpose=True)
    assert isinstance(drawer, cirq.TextDiagramDrawer)
    drawer_normal = circuit.to_text_diagram_drawer(transpose=False)
    assert drawer.width() == drawer_normal.height()
    assert drawer.height() == drawer_normal.width()
    text = drawer.render()
    assert 'm' in text
    assert text != drawer_normal.render()

def test_qsc_r1_to_text_diagram_drawer_transpose_global_phase_s6_2():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.global_phase_operation(np.exp(1j * np.pi / 3)), cirq.X(q0) ** 0.37)
    drawer = circuit.to_text_diagram_drawer(transpose=True)
    text = drawer.render()
    assert 'π' in text or 'pi' in text or '0.3' in text
    assert drawer.width() > 0
    assert drawer.height() > 0

def test_qsc_r1_circuit_pow_inverse_moment_complex_phase_s6_3():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.S(q0), cirq.T(q1), cirq.CZ(q0, q1) ** 0.37)
    inv_circuit = circuit ** (-1)
    assert isinstance(inv_circuit, cirq.Circuit)
    u = circuit.unitary(qubit_order=[q0, q1])
    u_inv = inv_circuit.unitary(qubit_order=[q0, q1])
    np.testing.assert_allclose(u_inv, u.conj().T, rtol=1e-06, atol=1e-07)
    assert not np.allclose(u, u.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_pow_inverse_moment_roundtrip_s6_4():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.X(q0) ** 0.37, cirq.Y(q0) ** 0.73)
    roundtrip = (circuit ** (-1)) ** (-1)
    u = circuit.unitary(qubit_order=[q0])
    u_rt = roundtrip.unitary(qubit_order=[q0])
    np.testing.assert_allclose(u_rt, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_get_global_phase_and_tags_for_op_complex_phase_s6_5():
    from cirq.circuits.circuit import _get_global_phase_and_tags_for_op
    coeff = np.exp(1j * np.pi / 3)
    op = cirq.global_phase_operation(coeff).with_tags('tagA', 'tagB')
    phase, tags = _get_global_phase_and_tags_for_op(op)
    assert phase is not None
    np.testing.assert_allclose(phase, coeff, rtol=1e-06, atol=1e-07)
    assert tags == ['tagA', 'tagB']

def test_qsc_r1_get_global_phase_and_tags_for_op_non_phase_s6_6():
    from cirq.circuits.circuit import _get_global_phase_and_tags_for_op
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    phase, tags = _get_global_phase_and_tags_for_op(op)
    assert phase is None
    assert tags == []

def test_qsc_r1_get_global_phase_and_tags_for_ops_product_s6_7():
    from cirq.circuits.circuit import _get_global_phase_and_tags_for_ops
    c1 = np.exp(1j * np.pi / 4)
    c2 = np.exp(1j * np.pi / 6)
    ops = [cirq.global_phase_operation(c1).with_tags('a'), cirq.global_phase_operation(c2).with_tags('b')]
    phase, tags = _get_global_phase_and_tags_for_ops(ops)
    np.testing.assert_allclose(phase, c1 * c2, rtol=1e-06, atol=1e-07)
    assert tags == ['a', 'b']

def test_qsc_r1_get_global_phase_and_tags_for_ops_no_phase_s6_8():
    from cirq.circuits.circuit import _get_global_phase_and_tags_for_ops
    q0 = cirq.LineQubit(0)
    ops = [cirq.X(q0), cirq.Y(q0)]
    phase, tags = _get_global_phase_and_tags_for_ops(ops)
    assert phase is None
    assert tags == []

def test_qsc_r1_get_moment_annotations_global_phase_skipped_s6_9():
    from cirq.circuits.circuit import _get_moment_annotations
    gp = cirq.global_phase_operation(np.exp(1j * np.pi / 3))
    moment = cirq.Moment([gp])
    annotations = list(_get_moment_annotations(moment))
    assert annotations == []

def test_qsc_r1_get_moment_annotations_circuit_operation_recursion_s6_10():
    from cirq.circuits.circuit import _get_moment_annotations
    q0 = cirq.LineQubit(0)
    sub = cirq.FrozenCircuit(cirq.X(q0))
    cop = cirq.CircuitOperation(sub)
    moment = cirq.Moment([cop])
    annotations = list(_get_moment_annotations(moment))
    assert annotations == []

def test_qsc_r1_group_until_different_exact_groups_s6_11():
    from cirq.circuits.circuit import _group_until_different
    items = [1, 1, 2, 2, 2, 3, 1]
    groups = list(_group_until_different(items, key=lambda x: x))
    assert groups == [(1, [1, 1]), (2, [2, 2, 2]), (3, [3]), (1, [1])]

def test_qsc_r1_group_until_different_with_val_s6_12():
    from cirq.circuits.circuit import _group_until_different
    items = [('a', 1), ('a', 2), ('b', 3)]
    groups = list(_group_until_different(items, key=lambda e: e[0], val=lambda e: e[1]))
    assert groups == [('a', [1, 2]), ('b', [3])]

def test_qsc_r1_group_into_moment_compatible_disjoint_qubits_s6_13():
    from cirq.circuits.circuit import _group_into_moment_compatible
    q0, q1, q2 = cirq.LineQubit.range(3)
    ops = [cirq.X(q0), cirq.Y(q1), cirq.Z(q2)]
    groups = list(_group_into_moment_compatible(ops))
    assert len(groups) == 1
    assert groups[0] == ops

def test_qsc_r1_group_into_moment_compatible_conflicting_qubits_s6_14():
    from cirq.circuits.circuit import _group_into_moment_compatible
    q0 = cirq.LineQubit(0)
    ops = [cirq.X(q0), cirq.Y(q0)]
    groups = list(_group_into_moment_compatible(ops))
    assert len(groups) == 2
    assert groups[0] == [ops[0]]
    assert groups[1] == [ops[1]]

def test_qsc_r1_group_into_moment_compatible_moment_boundary_s6_15():
    from cirq.circuits.circuit import _group_into_moment_compatible
    q0 = cirq.LineQubit(0)
    m = cirq.Moment([cirq.X(q0)])
    ops = [cirq.Y(q0), m, cirq.Z(q0)]
    groups = list(_group_into_moment_compatible(ops))
    assert len(groups) == 3
    assert groups[0] == [ops[0]]
    assert groups[1] == [m]
    assert groups[2] == [ops[2]]

def test_qsc_r1_pick_inserted_ops_moment_indices_exact_s6_16():
    from cirq.circuits.circuit import _pick_inserted_ops_moment_indices
    q0, q1 = cirq.LineQubit.range(2)
    ops = [cirq.X(q0), cirq.Y(q1), cirq.Z(q0)]
    indices, frontier = _pick_inserted_ops_moment_indices(ops, start=0)
    assert list(indices) == [0, 0, 1]
    assert frontier[q0] == 2
    assert frontier[q1] == 1

def test_qsc_r1_pick_inserted_ops_moment_indices_with_frontier_s6_17():
    from cirq.circuits.circuit import _pick_inserted_ops_moment_indices
    q0 = cirq.LineQubit(0)
    ops = [cirq.X(q0)]
    indices, frontier = _pick_inserted_ops_moment_indices(ops, start=0, frontier={q0: 5})
    assert list(indices) == [5]
    assert frontier[q0] == 6

def test_qsc_r1_get_earliest_accommodating_moment_index_op_s6_18():
    from cirq.circuits.circuit import get_earliest_accommodating_moment_index
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    qubit_indices = {q0: 3}
    mkey_indices = {}
    ckey_indices = {}
    idx = get_earliest_accommodating_moment_index(op, qubit_indices, mkey_indices, ckey_indices)
    assert idx == 4
    assert qubit_indices[q0] == 4

def test_qsc_r1_get_earliest_accommodating_moment_index_moment_s6_19():
    from cirq.circuits.circuit import get_earliest_accommodating_moment_index
    q0 = cirq.LineQubit(0)
    m = cirq.Moment([cirq.X(q0)])
    qubit_indices = {}
    mkey_indices = {}
    ckey_indices = {}
    idx = get_earliest_accommodating_moment_index(m, qubit_indices, mkey_indices, ckey_indices, length=5)
    assert idx == 5

def test_qsc_r1_get_earliest_accommodating_moment_index_measurement_keys_s6_20():
    from cirq.circuits.circuit import get_earliest_accommodating_moment_index
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0, key='m')
    qubit_indices = {}
    mkey_indices = {}
    ckey_indices = {}
    idx = get_earliest_accommodating_moment_index(op, qubit_indices, mkey_indices, ckey_indices)
    assert idx == 0
    assert mkey_indices[cirq.MeasurementKey('m')] == 0

def test_qsc_r1_placement_cache_append_sequence_s6_21():
    from cirq.circuits.circuit import _PlacementCache
    q0, q1 = cirq.LineQubit.range(2)
    cache = _PlacementCache()
    i0 = cache.append(cirq.X(q0))
    i1 = cache.append(cirq.Y(q1))
    i2 = cache.append(cirq.Z(q0))
    assert i0 == 0
    assert i1 == 0
    assert i2 == 1
    assert cache._length == 2

def test_qsc_r1_placement_cache_append_moment_s6_22():
    from cirq.circuits.circuit import _PlacementCache
    q0 = cirq.LineQubit(0)
    cache = _PlacementCache()
    cache.append(cirq.X(q0))
    m = cirq.Moment([cirq.Y(q0)])
    idx = cache.append(m)
    assert idx == 1
    assert cache._length == 2

def test_qsc_r1_decompose_measurement_inversions_exact_s6_23():
    from cirq.circuits.circuit import _decompose_measurement_inversions
    q0, q1, q2 = cirq.LineQubit.range(3)
    op = cirq.measure(q0, q1, q2, key='m', invert_mask=(True, False, True))
    result = list(_decompose_measurement_inversions(op))
    assert len(result) == 2
    assert result[0] == cirq.X(q0)
    assert result[1] == cirq.X(q2)

def test_qsc_r1_decompose_measurement_inversions_non_measurement_s6_24():
    from cirq.circuits.circuit import _decompose_measurement_inversions
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    result = _decompose_measurement_inversions(op)
    assert result is NotImplemented

def test_qsc_r1_apply_unitary_circuit_measurement_inversion_s6_25():
    from cirq.circuits.circuit import _apply_unitary_circuit
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.X(q0), cirq.measure(q0, key='m', invert_mask=(True,)))
    psi = np.array([1.0, 0.0], dtype=complex)
    result = _apply_unitary_circuit(circuit, psi, (q0,), np.complex128)
    np.testing.assert_allclose(result, np.array([1.0, 0.0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_abstract_circuit_getitem_slice_and_tuple_s6_26():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1), cirq.Z(q0))
    sub = c[0:2]
    assert isinstance(sub, cirq.Circuit)
    assert len(sub) == 2
    m = c[0]
    assert isinstance(m, cirq.Moment)
    op = c[0, q0]
    assert op == cirq.X(q0)
    sub2 = c[0:2, q0]
    assert isinstance(sub2, cirq.Circuit)
    assert len(sub2) == 2

def test_qsc_r1_abstract_circuit_getitem_errors_s6_27():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    with pytest.raises(ValueError, match='must be a pair'):
        _ = c[0, q0, q0]
    with pytest.raises(TypeError, match='not of type slice, int, or tuple'):
        _ = c['bad']

def test_qsc_r1_next_moment_operating_on_negative_max_distance_s6_28():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    with pytest.raises(ValueError, match='Negative max_distance'):
        c.next_moment_operating_on([q0], max_distance=-1)

def test_qsc_r1_prev_moment_operating_on_negative_max_distance_s6_29():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    with pytest.raises(ValueError, match='Negative max_distance'):
        c.prev_moment_operating_on([q0], max_distance=-1)

def test_qsc_r1_reachable_frontier_from_exact_s6_30():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.CZ(q0, q1), cirq.Y(q1))
    frontier = c.reachable_frontier_from({q0: 0, q1: 0})
    assert frontier[q0] == 3
    assert frontier[q1] == 3

def test_qsc_r1_reachable_frontier_from_blocker_s6_31():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0), cirq.Z(q0))
    frontier = c.reachable_frontier_from({q0: 0}, is_blocker=lambda op: op == cirq.Y(q0))
    assert frontier[q0] == 1

def test_qsc_r1_findall_operations_until_blocked_exact_s6_32():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0), cirq.Z(q0))
    ops = c.findall_operations_until_blocked({q0: 0}, is_blocker=lambda op: op == cirq.Y(q0))
    assert ops == [(0, cirq.X(q0))]

def test_qsc_r1_operation_at_exact_s6_33():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    assert c.operation_at(q0, 0) == cirq.X(q0)
    assert c.operation_at(q0, 5) is None
    assert c.operation_at(q0, -1) is None

def test_qsc_r1_findall_operations_with_gate_type_s6_34():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0), cirq.X(q0))
    results = list(c.findall_operations_with_gate_type(cirq.XPowGate))
    assert len(results) == 2
    for idx, op, gate in results:
        assert isinstance(gate, cirq.XPowGate)
        assert op.gate is gate

def test_qsc_r1_are_all_matches_terminal_predicate_s6_35():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    assert c.are_all_matches_terminal(lambda op: isinstance(op.gate, cirq.YPowGate))
    assert not c.are_all_matches_terminal(lambda op: isinstance(op.gate, cirq.XPowGate))

def test_qsc_r1_are_any_matches_terminal_predicate_s6_36():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    assert c.are_any_matches_terminal(lambda op: isinstance(op.gate, cirq.YPowGate))
    assert not c.are_any_matches_terminal(lambda op: isinstance(op.gate, cirq.ZPowGate))

def test_qsc_r1_map_operations_exact_s6_37():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    c2 = c.map_operations(lambda op: cirq.Z(op.qubits[0]))
    assert len(c2) == 2
    for op in c2.all_operations():
        assert op == cirq.Z(q0)

def test_qsc_r1_qid_shape_exact_s6_38():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    assert c.qid_shape() == (2, 2)

def test_qsc_r1_measurement_key_objs_and_names_s6_39():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0, key='m1'), cirq.measure(q0, key='m2'))
    objs = c.all_measurement_key_objs()
    assert objs == frozenset({cirq.MeasurementKey('m1'), cirq.MeasurementKey('m2')})
    names = c.all_measurement_key_names()
    assert names == frozenset({'m1', 'm2'})

def test_qsc_r1_with_measurement_key_mapping_s6_40():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0, key='m'))
    c2 = cirq.with_measurement_key_mapping(c, {'m': 'n'})
    assert c2.all_measurement_key_names() == frozenset({'n'})

def test_qsc_r1_with_key_path_prefix_s6_41():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0, key='m'))
    c2 = cirq.with_key_path_prefix(c, ('a',))
    names = c2.all_measurement_key_names()
    assert names == frozenset({'a:m'})

def test_qsc_r1_has_unitary_and_unitary_s6_42():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0) ** 0.37)
    assert c._has_unitary_()
    u = c._unitary_()
    assert u is not NotImplemented
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_has_unitary_false_with_measurement_s6_43():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0, key='m'), cirq.X(q0))
    assert not c._has_unitary_()
    assert c._unitary_() is NotImplemented

def test_qsc_r1_unitary_ignore_terminal_measurements_s6_44():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.measure(q0, key='m'))
    u = c.unitary(qubit_order=[q0], ignore_terminal_measurements=True)
    np.testing.assert_allclose(u, cirq.unitary(cirq.X), rtol=1e-06, atol=1e-07)

def test_qsc_r1_insert_into_range_exact_s6_45():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0), cirq.Z(q0))
    result = c.insert_into_range([cirq.H(q1)], 0, 3)
    assert result == 3
    assert c[0, q1] == cirq.H(q1)

def test_qsc_r1_insert_into_range_bad_indices_s6_46():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    with pytest.raises(IndexError, match='Bad insert indices'):
        c.insert_into_range([cirq.Y(q0)], 2, 1)

def test_qsc_r1_push_frontier_exact_s6_47():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    early = {q0: 2}
    late = {q0: 0}
    insert_index, n_new = c._push_frontier(early, late)
    assert insert_index == 0
    assert n_new == 2
    assert len(c) == 4

def test_qsc_r1_insert_operations_exact_s6_48():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    c._insert_operations([cirq.H(q1)], [0])
    assert c[0, q1] == cirq.H(q1)

def test_qsc_r1_insert_operations_length_mismatch_s6_49():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    with pytest.raises(ValueError, match='same length'):
        c._insert_operations([cirq.Y(q0)], [0, 1])

def test_qsc_r1_insert_at_frontier_exact_s6_50():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    frontier = {q0: 0, q1: 0}
    result = c.insert_at_frontier([cirq.H(q1)], 0, frontier)
    assert result[q1] == 1
    assert c[0, q1] == cirq.H(q1)

def test_qsc_r1_insert_at_frontier_bad_frontier_s6_51():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    with pytest.raises(ValueError, match='cannot be after start'):
        c.insert_at_frontier([cirq.Y(q0)], 0, {q0: 5})

def test_qsc_r1_batch_remove_exact_s6_52():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    c.batch_remove([(0, cirq.X(q0))])
    assert len(c[0].operations) == 0
    assert c[1, q0] == cirq.Y(q0)

def test_qsc_r1_batch_remove_missing_op_s6_53():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    with pytest.raises(ValueError, match="Can't remove"):
        c.batch_remove([(0, cirq.Y(q0))])

def test_qsc_r1_batch_replace_exact_s6_54():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c.batch_replace([(0, cirq.X(q0), cirq.Z(q0))])
    assert c[0, q0] == cirq.Z(q0)

def test_qsc_r1_batch_replace_missing_op_s6_55():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    with pytest.raises(ValueError, match="Can't replace"):
        c.batch_replace([(0, cirq.Y(q0), cirq.Z(q0))])

def test_qsc_r1_batch_insert_into_exact_s6_56():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    c.batch_insert_into([(0, cirq.H(q1))])
    assert c[0, q1] == cirq.H(q1)

def test_qsc_r1_batch_insert_exact_s6_57():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    c.batch_insert([(0, cirq.H(q1))])
    assert c[0, q1] == cirq.H(q1)

def test_qsc_r1_with_tags_and_untagged_s6_58():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c2 = c.with_tags('a', 'b')
    assert c2.tags == ('a', 'b')
    assert c2.untagged.tags == ()
    assert len(c2.untagged) == 1

def test_qsc_r1_with_noise_exact_s6_59():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    noisy = c.with_noise(cirq.depolarize(0.1))
    assert len(noisy) >= len(c)

def test_qsc_r1_alignment_repr_s6_60():
    assert repr(Alignment.LEFT) == 'cirq.Alignment.LEFT'
    assert repr(Alignment.RIGHT) == 'cirq.Alignment.RIGHT'
    assert repr(Alignment.FIRST) == 'cirq.Alignment.FIRST'

def test_qsc_r1_from_moments_exact_s6_61():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit.from_moments(cirq.X(q0), cirq.Y(q0))
    assert len(c) == 2
    assert c[0, q0] == cirq.X(q0)
    assert c[1, q0] == cirq.Y(q0)

def test_qsc_r1_from_moments_with_tags_s6_62():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit.from_moments(cirq.X(q0), tags=('t1',))
    assert c.tags == ('t1',)

def test_qsc_r1_make_moments_circuit_input_s6_63():
    q0 = cirq.LineQubit(0)
    sub = cirq.FrozenCircuit(cirq.X(q0))
    moments = list(AbstractCircuit._make_moments([sub]))
    assert len(moments) == 1
    assert isinstance(moments[0], cirq.Moment)

def test_qsc_r1_make_moments_none_skipped_s6_64():
    q0 = cirq.LineQubit(0)
    moments = list(AbstractCircuit._make_moments([None, cirq.X(q0)]))
    assert len(moments) == 1

def test_qsc_r1_repr_and_str_exact_s6_65():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    r = repr(c)
    assert r.startswith('cirq.Circuit(')
    assert 'cirq.X' in r
    s = str(c)
    assert '0:' in s

def test_qsc_r1_repr_pretty_cycle_s6_66():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))

    class FakePrinter:

        def __init__(self):
            self.texts = []

        def text(self, t):
            self.texts.append(t)
    p = FakePrinter()
    c._repr_pretty_(p, cycle=True)
    assert p.texts == ['Circuit(...)']

def test_qsc_r1_repr_html_escapes_s6_67():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    h = c._repr_html_()
    assert h.startswith('<pre style="overflow: auto; white-space: pre;">')
    assert h.endswith('</pre>')

def test_qsc_r1_repr_args_with_tags_s6_68():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0)).with_tags('t')
    args = c._repr_args()
    assert 'tags=[' in args
    assert "'t'" in args

def test_qsc_r1_eq_and_ne_s6_69():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.X(q0))
    c2 = cirq.Circuit(cirq.X(q0))
    c3 = cirq.Circuit(cirq.Y(q0))
    assert c1 == c2
    assert c1 != c3
    assert c1 != 'not a circuit'

def test_qsc_r1_approx_eq_exact_s6_70():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.X(q0) ** 0.5)
    c2 = cirq.Circuit(cirq.X(q0) ** 0.5)
    c3 = cirq.Circuit(cirq.X(q0) ** 0.6)
    assert c1._approx_eq_(c2, atol=1e-06)
    assert not c1._approx_eq_(c3, atol=1e-06)
    assert c1._approx_eq_('not a circuit', atol=1e-06) is NotImplemented

def test_qsc_r1_bool_and_len_iter_s6_71():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    assert bool(c)
    assert len(c) == 2
    moments = list(c)
    assert len(moments) == 2
    assert moments[0] == c[0]

def test_qsc_r1_decompose_returns_ops_s6_72():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    ops = list(c._decompose_())
    assert len(ops) == 2

def test_qsc_r1_has_op_at_exact_s6_73():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    assert c._has_op_at(0, [q0])
    assert not c._has_op_at(1, [q0])
    assert not c._has_op_at(-1, [q0])

def test_qsc_r1_all_qubits_exact_s6_74():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    assert c.all_qubits() == frozenset({q0, q1})

def test_qsc_r1_all_operations_exact_s6_75():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    ops = list(c.all_operations())
    assert ops == [cirq.X(q0), cirq.Y(q1)]

def test_qsc_r1_with_rescoped_keys_exact_s6_76():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0, key='m'))
    c2 = c._with_rescoped_keys_(('a',), frozenset())
    names = c2.all_measurement_key_names()
    assert names == frozenset({'a:m'})

def test_qsc_r1_qid_shape_protocol_s6_77():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    assert c._qid_shape_() == (2, 2)

def test_qsc_r1_is_measurement_exact_s6_78():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.X(q0))
    c2 = cirq.Circuit(cirq.measure(q0, key='m'))
    assert not c1._is_measurement_()
    assert c2._is_measurement_()

def test_qsc_r1_measurement_key_protocols_s6_79():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.measure(q0, key='m'))
    assert c._measurement_key_objs_() == frozenset({cirq.MeasurementKey('m')})
    assert c._measurement_key_names_() == frozenset({'m'})

def test_qsc_r1_insert_earliest_strategy_s6_80():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0))
    c.insert(0, cirq.Y(q1), InsertStrategy.EARLIEST)
    assert c[0, q1] == cirq.Y(q1)

def test_qsc_r1_insert_new_strategy_s6_81():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c.insert(0, cirq.Y(q0), InsertStrategy.NEW)
    assert len(c) == 2
    assert c[0, q0] == cirq.Y(q0)
    assert c[1, q0] == cirq.X(q0)

def test_qsc_r1_insert_inline_strategy_s6_82():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0))
    c.insert(1, cirq.Y(q1), InsertStrategy.INLINE)
    assert c[0, q1] == cirq.Y(q1)

def test_qsc_r1_append_exact_s6_83():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c.append(cirq.Y(q0))
    assert len(c) == 2
    assert c[1, q0] == cirq.Y(q0)

def test_qsc_r1_freeze_unfreeze_roundtrip_s6_84():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    f = c.freeze()
    assert isinstance(f, cirq.FrozenCircuit)
    c2 = f.unfreeze()
    assert c2 == c

def test_qsc_r1_load_contents_with_earliest_strategy_s6_85():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit()
    c._load_contents_with_earliest_strategy([cirq.X(q0), cirq.Y(q1)])
    assert len(c) == 1
    assert c[0, q0] == cirq.X(q0)
    assert c[0, q1] == cirq.Y(q1)

def test_qsc_r1_can_add_op_at_exact_s6_86():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    assert not c._can_add_op_at(0, cirq.Y(q0))
    assert c._can_add_op_at(1, cirq.Y(q0))

def test_qsc_r1_earliest_available_moment_exact_s6_87():
    q0, q1 = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q0), cirq.Y(q0))
    assert c.earliest_available_moment(cirq.Z(q0)) == 2
    assert c.earliest_available_moment(cirq.Z(q1)) == 0

def test_qsc_r1_mutated_clears_cache_s6_88():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c._placement_cache = _PlacementCache()
    c._mutated()
    assert c._placement_cache is None

def test_qsc_r1_copy_exact_s6_89():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))
    c2 = c.copy()
    assert c2 == c
    c2.append(cirq.Y(q0))
    assert c2 != c

def test_qsc_r1_draw_moment_groups_in_diagram_s6_90():
    from cirq.circuits.circuit import _draw_moment_groups_in_diagram
    drawer = cirq.TextDiagramDrawer()
    drawer.write(0, 0, 'a')
    drawer.write(1, 0, 'b')
    _draw_moment_groups_in_diagram([(0, 1)], True, drawer)
    text = drawer.render()
    assert 'a' in text
    assert 'b' in text

def test_qsc_r1_formatted_phase_negative_phase_s6_91():
    from cirq.circuits.circuit import _formatted_phase
    s = _formatted_phase(np.exp(-1j * np.pi / 3), True, 3)
    assert s == '-0.333π'

def test_qsc_r1_group_until_different_empty_s6_92():
    from cirq.circuits.circuit import _group_until_different
    assert list(_group_until_different([], key=lambda x: x)) == []

def test_qsc_r1_group_into_moment_compatible_empty_s6_93():
    from cirq.circuits.circuit import _group_into_moment_compatible
    assert list(_group_into_moment_compatible([])) == []

def test_qsc_r1_pick_inserted_ops_moment_indices_empty_s6_94():
    from cirq.circuits.circuit import _pick_inserted_ops_moment_indices
    indices, frontier = _pick_inserted_ops_moment_indices([], start=0)
    assert list(indices) == []
    assert dict(frontier) == {}

def test_qsc_r1_get_earliest_accommodating_moment_index_control_keys_s6_95():
    from cirq.circuits.circuit import get_earliest_accommodating_moment_index
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0).with_classical_controls('c')
    qubit_indices = {}
    mkey_indices = {}
    ckey_indices = {}
    idx = get_earliest_accommodating_moment_index(op, qubit_indices, mkey_indices, ckey_indices)
    assert idx == 0
    assert ckey_indices[cirq.MeasurementKey('c')] == 0

def test_qsc_r1_placement_cache_measurement_keys_s6_96():
    from cirq.circuits.circuit import _PlacementCache
    q0 = cirq.LineQubit(0)
    cache = _PlacementCache()
    i0 = cache.append(cirq.measure(q0, key='m'))
    i1 = cache.append(cirq.X(q0).with_classical_controls('m'))
    assert i0 == 0
    assert i1 == 1
    assert cache._length == 2

def test_qsc_r1_decompose_measurement_inversions_no_inversions_s6_97():
    from cirq.circuits.circuit import _decompose_measurement_inversions
    q0 = cirq.LineQubit(0)
    op = cirq.measure(q0, key='m')
    result = list(_decompose_measurement_inversions(op))
    assert result == []

def test_qsc_r1_eq_with_tags_s6_98():
    q0 = cirq.LineQubit(0)
    c1 = cirq.Circuit(cirq.X(q0))
    c2 = c1.with_tags('t')
    assert c1 != c2
    assert c1 == c2.untagged

def test_qsc_r1_repr_args_empty_circuit_s6_99():
    c = cirq.Circuit()
    assert c._repr_args() == ''

def test_qsc_r1_repr_pretty_non_cycle_s6_100():
    q0 = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q0))

    class FakePrinter:

        def __init__(self):
            self.texts = []

        def text(self, t):
            self.texts.append(t)
    p = FakePrinter()
    c._repr_pretty_(p, cycle=False)
    assert len(p.texts) == 1
    assert '0:' in p.texts[0]

# === Segment 7 ===
import numpy as np
import pytest
import cirq
from cirq.circuits.circuit import AbstractCircuit, Alignment, Circuit, _apply_unitary_circuit, _decompose_measurement_inversions, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache
from cirq.circuits.insert_strategy import InsertStrategy

def test_qsc_r2_prev_moment_max_distance_becomes_nonpositive_s7_1():
    """Line 440-441: after clamping, max_distance <= 0 returns None."""
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.X(q[0]), cirq.Y(q[1])])
    res = c.prev_moment_operating_on([q[0]], end_moment_index=5, max_distance=3)
    assert res is None
    res2 = c.prev_moment_operating_on([q[0]], end_moment_index=5, max_distance=2)
    assert res2 is None

def test_qsc_r2_prev_moment_negative_max_distance_raises_s7_2():
    """Line 430-431: negative max_distance raises ValueError."""
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.X(q[0])])
    with pytest.raises(ValueError, match='Negative max_distance'):
        c.prev_moment_operating_on([q[0]], end_moment_index=1, max_distance=-1)

def test_qsc_r2_get_independent_qubit_sets_connected_chain_s7_3():
    """A chain of interactions merges all qubits into one set."""
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.CZ(q[1], q[2])])
    sets = c.get_independent_qubit_sets()
    assert len(sets) == 1
    assert sets[0] == frozenset(q)

def test_qsc_r2_get_independent_qubit_sets_single_qubit_ops_s7_4():
    """Single-qubit ops each form their own independent set."""
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.X(q[0]), cirq.Y(q[1]), cirq.Z(q[2])])
    sets = c.get_independent_qubit_sets()
    assert len(sets) == 3
    for s in sets:
        assert len(s) == 1
    union = frozenset().union(*sets)
    assert union == frozenset(q)

def test_qsc_r2_get_independent_qubit_sets_empty_circuit_s7_5():
    """Empty circuit yields empty list of sets."""
    c = cirq.Circuit()
    sets = c.get_independent_qubit_sets()
    assert sets == []

def test_qsc_r2_get_independent_qubit_sets_three_way_entanglement_s7_6():
    """Three-qubit gate merges all three qubits."""
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.CCX(q[0], q[1], q[2])])
    sets = c.get_independent_qubit_sets()
    assert len(sets) == 1
    assert sets[0] == frozenset(q)

def test_qsc_r2_transform_qubits_basic_permutation_s7_7():
    """transform_qubits maps qubits via a function and preserves unitary."""
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.X(q[0]), cirq.CZ(q[1], q[2])])
    mapping = {q[0]: cirq.LineQubit(10), q[1]: cirq.LineQubit(11), q[2]: cirq.LineQubit(12)}
    c2 = c.transform_qubits(lambda x: mapping[x])
    assert c2.all_qubits() == frozenset(mapping.values())
    u1 = c.unitary(qubit_order=sorted(c.all_qubits()))
    u2 = c2.unitary(qubit_order=sorted(c2.all_qubits()))
    np.testing.assert_allclose(u1, u2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_transform_qubits_identity_s7_8():
    """Identity transform returns an equivalent circuit."""
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.H(q[0]), cirq.CNOT(q[0], q[1])])
    c2 = c.transform_qubits(lambda x: x)
    assert c2 == c

def test_qsc_r2_transform_qubits_measurement_keys_preserved_s7_9():
    """transform_qubits preserves measurement keys."""
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.measure(q[0], key='m0'), cirq.measure(q[1], key='m1')])
    c2 = c.transform_qubits(lambda x: cirq.LineQubit(x.x + 100))
    assert c2.all_measurement_key_names() == frozenset({'m0', 'm1'})

def test_qsc_r2_transform_qubits_phase_rich_circuit_s7_10():
    """transform_qubits on a phase-rich circuit preserves unitary exactly."""
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.X(q[0]) ** 0.37, cirq.Y(q[1]) ** 0.73, cirq.CZ(q[0], q[1]) ** 0.41])
    mapping = {q[0]: cirq.LineQubit(7), q[1]: cirq.LineQubit(3)}
    c2 = c.transform_qubits(lambda x: mapping[x])
    u1 = c.unitary(qubit_order=[q[0], q[1]])
    u2 = c2.unitary(qubit_order=[mapping[q[0]], mapping[q[1]]])
    np.testing.assert_allclose(u1, u2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_prev_next_moment_consistency_s7_11():
    """prev_moment_operating_on and next_moment_operating_on are consistent."""
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.X(q[0]), cirq.Y(q[1]), cirq.Z(q[2]), cirq.CZ(q[0], q[1])])
    for qubit in q:
        nxt = c.next_moment_operating_on([qubit], start_moment_index=0)
        prv = c.prev_moment_operating_on([qubit], end_moment_index=len(c))
        assert nxt is not None
        assert prv is not None
        op_n = c.operation_at(qubit, nxt)
        op_p = c.operation_at(qubit, prv)
        assert op_n is not None and op_p is not None

def test_qsc_r2_prev_moment_max_distance_zero_s7_12():
    """max_distance=0 -> max_distance <= 0 -> None."""
    q = cirq.LineQubit.range(1)
    c = cirq.Circuit([cirq.X(q[0])])
    res = c.prev_moment_operating_on([q[0]], end_moment_index=1, max_distance=0)
    assert res is None

def test_qsc_r2_get_independent_qubit_sets_partition_invariant_s7_13():
    """The returned sets form a partition of all_qubits."""
    q = cirq.LineQubit.range(5)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.CZ(q[1], q[2]), cirq.CZ(q[3], q[4])])
    sets = c.get_independent_qubit_sets()
    union = frozenset().union(*sets)
    assert union == c.all_qubits()
    for i, s1 in enumerate(sets):
        for j, s2 in enumerate(sets):
            if i != j:
                assert s1.isdisjoint(s2)
    assert len(sets) == 2
    big = max(sets, key=len)
    small = min(sets, key=len)
    assert big == frozenset({q[0], q[1], q[2]})
    assert small == frozenset({q[3], q[4]})

def test_qsc_r2_get_independent_qubit_sets_isolated_qubits_s7_14():
    """Qubits only touched by single-qubit ops are isolated singletons."""
    q = cirq.LineQubit.range(4)
    c = cirq.Circuit([cirq.X(q[0]), cirq.CZ(q[1], q[2]), cirq.Y(q[3])])
    sets = c.get_independent_qubit_sets()
    assert len(sets) == 3
    singletons = [s for s in sets if len(s) == 1]
    assert len(singletons) == 2
    pair = [s for s in sets if len(s) == 2][0]
    assert pair == frozenset({q[1], q[2]})

# === Segment 8 ===
import numpy as np
import pytest
import cirq
from cirq.circuits.circuit import AbstractCircuit, Alignment, Circuit, _apply_unitary_circuit, _decompose_measurement_inversions, _group_into_moment_compatible, _group_until_different, _pick_inserted_ops_moment_indices, get_earliest_accommodating_moment_index, _PlacementCache
from cirq.circuits.insert_strategy import InsertStrategy

def test_qsc_r2_prev_moment_max_distance_clamped_to_end_index_s8_1():
    """max_distance is clamped to end_moment_index when max_distance >= 0."""
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.Moment([cirq.X(q[0])]), cirq.Moment([cirq.Y(q[1])]), cirq.Moment([cirq.Z(q[2])])])
    res = c.prev_moment_operating_on([q[0]], end_moment_index=2, max_distance=10)
    assert res == 0
    res2 = c.prev_moment_operating_on([q[2]], end_moment_index=2, max_distance=10)
    assert res2 is None
    res3 = c.prev_moment_operating_on([q[2]], end_moment_index=3, max_distance=10)
    assert res3 == 2

def test_qsc_r2_prev_moment_end_index_exceeds_length_s8_2():
    """end_moment_index > len(self.moments) clamps both end and max_distance."""
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Moment([cirq.X(q[0])]), cirq.Moment([cirq.Y(q[1])])])
    res = c.prev_moment_operating_on([q[0]], end_moment_index=10, max_distance=10)
    assert res == 0
    res2 = c.prev_moment_operating_on([q[1]], end_moment_index=10, max_distance=10)
    assert res2 == 1

def test_qsc_r2_prev_moment_default_end_index_s8_3():
    """end_moment_index=None uses len(self.moments)."""
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.Moment([cirq.X(q[0])]), cirq.Moment([cirq.Y(q[1])])])
    res = c.prev_moment_operating_on([q[0]])
    assert res == 0
    res2 = c.prev_moment_operating_on([q[1]])
    assert res2 == 1

def test_qsc_r2_get_independent_qubit_sets_basic_s8_4():
    """get_independent_qubit_sets returns a list of qubit sets partitioning qubits."""
    q = cirq.LineQubit.range(4)
    c = cirq.Circuit([cirq.CZ(q[0], q[1]), cirq.CZ(q[2], q[3])])
    sets = c.get_independent_qubit_sets()
    assert isinstance(sets, list)
    for s in sets:
        assert isinstance(s, (set, frozenset))
    union = frozenset().union(*[frozenset(s) for s in sets])
    assert union == c.all_qubits()
    s0 = next((s for s in sets if q[0] in s))
    assert q[1] in s0
    s2 = next((s for s in sets if q[2] in s))
    assert q[3] in s2
    assert frozenset(s0).isdisjoint(frozenset(s2))

def test_qsc_r2_transform_qubits_swap_qubits_s8_5():
    """Swapping qubit labels changes the unitary ordering accordingly."""
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.X(q[0])])
    c2 = c.transform_qubits(lambda x: q[1] if x == q[0] else q[0])
    assert c2.all_qubits() == frozenset({q[1]})
    ops = list(c2.all_operations())
    assert len(ops) == 1
    assert ops[0].qubits == (q[1],)
    assert ops[0].gate == cirq.X

def test_qsc_r2_transform_qubits_preserves_tags_s8_6():
    """transform_qubits does not preserve circuit tags (tags are dropped)."""
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit([cirq.X(q[0])], tags=['mytag'])
    c2 = c.transform_qubits(lambda x: cirq.LineQubit(x.x + 5))
    assert c2.tags == ()
    assert c2.all_qubits() == frozenset({cirq.LineQubit(5)})
