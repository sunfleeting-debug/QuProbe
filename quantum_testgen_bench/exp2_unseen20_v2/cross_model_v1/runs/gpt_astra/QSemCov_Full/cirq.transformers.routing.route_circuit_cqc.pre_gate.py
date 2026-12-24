# === Segment 0 ===
from collections import Counter
from unittest.mock import Mock
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations, mapping_manager

def _assert_unitary_routing(original, routed, initial, final, graph):
    """Check connectivity and the complete operator under boundary mappings."""
    logical_order = sorted(original.all_qubits())
    physical_order = sorted(initial.values())
    n = len(logical_order)
    assert 1 <= n <= 3
    assert set(initial) == set(logical_order)
    assert len(set(initial.values())) == n
    assert set(initial.values()) <= set(graph.nodes)
    assert set(final) == set(initial.values())
    assert set(final.values()) == set(initial.values())
    assert routed.all_qubits() <= set(initial.values())
    for op in routed.all_operations():
        assert cirq.num_qubits(op) <= 2
        if cirq.num_qubits(op) == 2:
            assert graph.has_edge(*op.qubits), op
    expected = original.unitary(qubit_order=logical_order)
    physical_unitary = routed.unitary(qubit_order=physical_order)
    output_axes = [physical_order.index(final[initial[q]]) for q in logical_order]
    input_axes = [n + physical_order.index(initial[q]) for q in logical_order]
    logical_unitary = physical_unitary.reshape((2,) * (2 * n)).transpose(output_axes + input_axes).reshape(2 ** n, 2 ** n)
    np.testing.assert_allclose(logical_unitary, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(physical_unitary.conj().T @ physical_unitary, np.eye(2 ** n), atol=1e-12, rtol=0)
    rng = np.random.default_rng(42)
    state = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    state /= np.linalg.norm(state)
    actual_state = logical_unitary @ state
    np.testing.assert_allclose(actual_state, expected @ state, atol=1e-12, rtol=0)
    assert np.vdot(actual_state, actual_state).real == pytest.approx(1.0, abs=1e-12)

def _three_node_manager(directed=False):
    a, b, c = cirq.LineQubit.range(3)
    if directed:
        graph = nx.DiGraph()
        graph.add_nodes_from([a, b, c])
        graph.add_edges_from([(b, a), (c, b)])
    else:
        graph = nx.path_graph([a, b, c])
    return mapping_manager.MappingManager(graph, {a: a, b: b, c: c})

@pytest.mark.parametrize('pairs, expected', [([], []), ([(0, 1)], []), ([(0, 1), (1, 2), (2, 0)], []), ([(0, 1), (2, 3), (0, 4), (5, 6)], [((0, 1), (2, 3)), ((0, 1), (5, 6)), ((2, 3), (0, 4)), ((2, 3), (5, 6)), ((0, 4), (5, 6))]), ([(0, 1), (0, 1), (2, 3)], [((0, 1), (2, 3)), ((0, 1), (2, 3))])])
def test_disjoint_combinations_preserve_order_and_multiplicity_s0_1(pairs, expected):
    before = list(pairs)
    result = _disjoint_nc2_combinations(pairs)
    assert result == expected
    assert pairs == before
    assert all((set(left).isdisjoint(right) for left, right in result))

def test_constructor_graph_equality_and_repr_round_trip_s0_2():
    a, b, c = cirq.LineQubit.range(3)
    graph = nx.path_graph([a, b, c])
    router = RouteCQC(graph)
    assert router.device_graph is graph
    assert router == RouteCQC(graph.copy())
    assert router != RouteCQC(nx.complete_graph([a, b, c]))
    changed_attributes = graph.copy()
    changed_attributes[a][b]['weight'] = 2
    assert router != RouteCQC(changed_attributes)
    reconstructed = eval(repr(router), {'cirq': cirq, 'nx': nx})
    assert reconstructed == router
    assert nx.utils.graphs_equal(reconstructed.device_graph, graph)
    forward = nx.DiGraph([(a, b), (b, c)])
    different_direction = nx.DiGraph([(b, a), (b, c)])
    assert RouteCQC(forward) == RouteCQC(forward.copy())
    assert RouteCQC(forward) != RouteCQC(different_direction)

@pytest.mark.parametrize('with_empty_moment', [False, True])
def test_empty_circuit_and_empty_mappings_s0_3(with_empty_moment):
    circuit = cirq.Circuit(cirq.Moment()) if with_empty_moment else cirq.Circuit()
    router = RouteCQC(nx.path_graph(cirq.LineQubit.range(3)))
    mapper = cirq.HardCodedInitialMapper({})
    assert RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit) == ([], [])
    routed, initial, final = router.route_circuit(circuit, initial_mapper=mapper, tag_inserted_swaps=True)
    assert routed == cirq.Circuit()
    assert initial == {}
    assert final == {}
    assert router(circuit, initial_mapper=mapper) == cirq.Circuit()

def test_single_qubit_operations_global_phase_and_nonidentity_placement_s0_4():
    a, b, c = cirq.NamedQubit.range(3, prefix='logical')
    p0, p1, p2 = cirq.LineQubit.range(3)
    placement = {a: p2, b: p0, c: p1}
    graph = nx.path_graph([p0, p1, p2])
    circuit = cirq.FrozenCircuit(cirq.global_phase_operation(np.exp(0.23j)), cirq.rx(0.31)(a), cirq.ry(-0.47)(b), cirq.rz(0.83)(c), cirq.Z(a) ** 0.19, cirq.X(c) ** (-0.27))
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper(placement), tag_inserted_swaps=True)
    assert initial == placement
    assert final == {p: p for p in placement.values()}
    assert Counter(routed.all_operations()) == Counter((op.transform_qubits(placement) for op in circuit.all_operations()))
    assert not any((cirq.RoutingSwapTag() in op.tags for op in routed.all_operations()))
    _assert_unitary_routing(circuit, routed, initial, final, graph)

@pytest.mark.parametrize('tag_inserted_swaps', [False, True])
@pytest.mark.parametrize('gate_kind', ['cnot', 'complex_unitary'])
def test_one_required_swap_preserves_operator_and_boundary_permutations_s0_5(tag_inserted_swaps, gate_kind):
    a, b, c = cirq.NamedQubit.range(3, prefix='logical')
    p0, p1, p2 = cirq.LineQubit.range(3)
    placement = {a: p2, b: p1, c: p0}
    graph = nx.path_graph([p0, p1, p2])
    if gate_kind == 'cnot':
        gate = cirq.CNOT
    else:
        rng = np.random.default_rng(42)
        matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        unitary, triangular = np.linalg.qr(matrix)
        diagonal = np.diag(triangular)
        unitary = unitary * (diagonal / np.abs(diagonal))
        gate = cirq.MatrixGate(unitary)
    circuit = cirq.Circuit(cirq.Moment([cirq.rx(0.37)(a), cirq.ry(-0.61)(b), cirq.rz(0.29)(c)]), cirq.Moment([gate(a, c).with_tags('logical-operation')]), cirq.Moment([cirq.ry(0.43)(a), cirq.rz(-0.17)(b), cirq.rx(-0.71)(c)]))
    before = circuit.freeze()
    mapper = cirq.HardCodedInitialMapper(placement)
    router = RouteCQC(graph)
    routed, initial, final = router.route_circuit(circuit, lookahead_radius=8, initial_mapper=mapper, tag_inserted_swaps=tag_inserted_swaps)
    operations = list(routed.all_operations())
    swaps = [op for op in operations if op.gate == cirq.SWAP]
    assert circuit.freeze() == before
    assert initial == placement
    assert len(swaps) == 1
    assert len(operations) == len(list(circuit.all_operations())) + 1
    assert swaps[0].tags == ((cirq.RoutingSwapTag(),) if tag_inserted_swaps else ())
    assert sum((cirq.RoutingSwapTag() in op.tags for op in operations)) == int(tag_inserted_swaps)
    left, right = swaps[0].qubits
    expected_final = {p: p for p in placement.values()}
    expected_final[left], expected_final[right] = (right, left)
    assert final == expected_final
    logical_operations = [op for op in operations if 'logical-operation' in op.tags]
    assert len(logical_operations) == 1
    assert logical_operations[0].gate == gate
    assert logical_operations[0].qubits == (final[initial[a]], final[initial[c]])
    _assert_unitary_routing(circuit, routed, initial, final, graph)
    called = router(circuit, lookahead_radius=8, initial_mapper=mapper, tag_inserted_swaps=tag_inserted_swaps, context=cirq.TransformerContext(deep=False))
    assert called.freeze() == routed.freeze()

@pytest.mark.parametrize('lookahead_radius', [0, 1, 8])
def test_default_mapper_on_fully_connected_device_needs_no_swaps_s0_6(lookahead_radius):
    a, b, c = cirq.NamedQubit.range(3, prefix='logical')
    physical = cirq.LineQubit.range(3)
    graph = nx.complete_graph(physical)
    circuit = cirq.Circuit(cirq.rx(0.41)(a), cirq.ry(-0.73)(b), cirq.rz(0.29)(c), cirq.CNOT(a, b), cirq.ISWAP(b, c) ** 0.23, cirq.CZ(a, c) ** (-0.37))
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, lookahead_radius=lookahead_radius, tag_inserted_swaps=True)
    assert set(initial.values()) == set(physical)
    assert final == {q: q for q in physical}
    assert Counter(routed.all_operations()) == Counter((op.transform_qubits(initial) for op in circuit.all_operations()))
    _assert_unitary_routing(circuit, routed, initial, final, graph)

def test_user_swap_is_preserved_and_only_routing_swaps_receive_routing_tag_s0_7():
    a, b, c = cirq.LineQubit.range(3)
    graph = nx.path_graph([a, b, c])
    circuit = cirq.Circuit(cirq.Moment([cirq.rx(0.23)(a), cirq.ry(0.51)(b), cirq.rz(-0.67)(c)]), cirq.Moment([cirq.SWAP(a, c).with_tags('user-swap')]), cirq.Moment([cirq.CNOT(a, b)]), cirq.Moment([cirq.CZ(a, c) ** 0.31]))
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper({q: q for q in (a, b, c)}), tag_inserted_swaps=True)
    operations = list(routed.all_operations())
    inserted = [op for op in operations if cirq.RoutingSwapTag() in op.tags]
    authored = [op for op in operations if 'user-swap' in op.tags]
    assert len(inserted) >= 1
    assert all((op.gate == cirq.SWAP for op in inserted))
    assert len(authored) == 1
    assert authored[0].gate == cirq.SWAP
    assert authored[0].tags == ('user-swap',)
    assert sum((op.gate == cirq.SWAP for op in operations)) == len(inserted) + 1
    assert len(operations) == len(list(circuit.all_operations())) + len(inserted)
    _assert_unitary_routing(circuit, routed, initial, final, graph)

def test_timestep_factorization_exact_schedule_and_operator_s0_8():
    a, b, c = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.X(a), cirq.Y(b), cirq.Z(c)]), cirq.Moment([cirq.CNOT(a, b)]), cirq.Moment([cirq.H(a), cirq.X(c)]), cirq.Moment([cirq.CZ(b, c)]), cirq.Moment([cirq.Z(b)]), cirq.Moment([cirq.CNOT(a, c)]), cirq.Moment([cirq.T(c)]))
    before = circuit.freeze()
    two_qubit, single_qubit = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit == [[cirq.CNOT(a, b)], [cirq.CZ(b, c)], [cirq.CNOT(a, c)], []]
    assert single_qubit == [[cirq.X(a), cirq.Y(b), cirq.Z(c), cirq.X(c)], [cirq.H(a)], [cirq.Z(b)], [cirq.T(c)]]
    assert circuit.freeze() == before
    reconstructed = cirq.Circuit((cirq.Circuit(single + double) for single, double in zip(single_qubit, two_qubit)))
    np.testing.assert_allclose(reconstructed.unitary(qubit_order=[a, b, c]), circuit.unitary(qubit_order=[a, b, c]), atol=1e-12, rtol=0)

@pytest.mark.parametrize('gate', [cirq.CCNOT, cirq.CCZ])
@pytest.mark.parametrize('deep', [False, True])
def test_three_qubit_nonmeasurement_gate_is_rejected_before_mapping_s0_9(gate, deep):
    qubits = cirq.LineQubit.range(3)
    mapper = Mock()
    with pytest.raises(ValueError, match='only have ops that act on 1 or 2 qubits'):
        RouteCQC(nx.path_graph(qubits)).route_circuit(cirq.Circuit(gate(*qubits)), initial_mapper=mapper, context=cirq.TransformerContext(deep=deep))
    mapper.initial_mapping.assert_not_called()

def test_deep_context_unrolls_repeated_circuit_operation_s0_10():
    a, b, c = cirq.LineQubit.range(3)
    graph = nx.path_graph([a, b, c])
    inner = cirq.FrozenCircuit(cirq.Moment([cirq.rx(0.27)(a), cirq.ry(-0.49)(b), cirq.rz(0.63)(c)]), cirq.Moment([cirq.CNOT(a, c)]), cirq.Moment([cirq.CZ(b, c) ** 0.31]))
    wrapped = cirq.CircuitOperation(inner).repeat(2).with_tags('<mapped_circuit_op>')
    circuit = cirq.Circuit(wrapped)
    before = circuit.freeze()
    router = RouteCQC(graph)
    mapper = cirq.HardCodedInitialMapper({q: q for q in (a, b, c)})
    for context in (None, cirq.TransformerContext(deep=False)):
        with pytest.raises(ValueError, match='only have ops that act on 1 or 2 qubits'):
            router.route_circuit(circuit, initial_mapper=mapper, context=context)
    routed, initial, final = router.route_circuit(circuit, initial_mapper=mapper, context=cirq.TransformerContext(deep=True), tag_inserted_swaps=True)
    assert circuit.freeze() == before
    assert not any((isinstance(op.untagged, cirq.CircuitOperation) for op in routed.all_operations()))
    assert sum((op.gate == cirq.CNOT for op in routed.all_operations())) == 2
    _assert_unitary_routing(circuit, routed, initial, final, graph)

def test_terminal_joint_measurement_preserves_key_order_tags_and_invert_mask_s0_11():
    a, b, c = cirq.LineQubit.range(3)
    measurement = cirq.measure(c, a, b, key='readout', invert_mask=(True, False, True)).with_tags('terminal-readout')
    circuit = cirq.Circuit(cirq.Moment([cirq.X(a), cirq.I(b), cirq.X(c)]), cirq.Moment([cirq.CNOT(a, c)]), cirq.Moment([measurement]))
    routed, initial, final = RouteCQC(nx.path_graph([a, b, c])).route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper({q: q for q in (a, b, c)}), tag_inserted_swaps=True)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1
    assert measurements[0].gate == measurement.gate
    assert measurements[0].tags == measurement.tags
    assert measurements[0].qubits == tuple((final[initial[q]] for q in measurement.qubits))
    assert sum((op.gate == cirq.SWAP for op in routed.all_operations())) == 1
    for candidate in (circuit, routed):
        result = cirq.Simulator(seed=42).run(candidate, repetitions=6)
        assert set(result.measurements) == {'readout'}
        np.testing.assert_array_equal(result.measurements['readout'], np.ones((6, 3), dtype=np.int8))

@pytest.mark.parametrize('key', [None, ''])
def test_intermediate_default_or_empty_key_measurement_is_split_s0_12(key):
    qubits = cirq.LineQubit.range(3)
    measurement = cirq.measure(*qubits) if key is None else cirq.measure(*qubits, key=key)
    circuit = cirq.Circuit(cirq.Moment([measurement]), cirq.Moment([cirq.X(qubits[0])]))
    expected_measurements = [cirq.measure(q) for q in qubits]
    two_qubit, single_qubit = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit == [[]]
    assert single_qubit == [expected_measurements + [cirq.X(qubits[0])]]
    routed, initial, final = RouteCQC(nx.path_graph(qubits)).route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper({q: q for q in qubits}))
    assert Counter(routed.all_operations()) == Counter(expected_measurements + [cirq.X(qubits[0])])
    assert initial == final == {q: q for q in qubits}
    result = cirq.Simulator(seed=42).run(routed, repetitions=4)
    assert set(result.measurements) == {str(q) for q in qubits}
    for q in qubits:
        np.testing.assert_array_equal(result.measurements[str(q)], np.zeros((4, 1), dtype=np.int8))

def test_intermediate_custom_key_joint_measurement_is_rejected_s0_13():
    qubits = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(*qubits, key='joint-result')]), cirq.Moment([cirq.X(qubits[0])]))
    message = 'Intermediate measurements on three or more qubits with a custom key are not supported'
    with pytest.raises(ValueError, match=message):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    with pytest.raises(ValueError, match=message):
        RouteCQC(nx.path_graph(qubits)).route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper({q: q for q in qubits}))

def test_nonadjacent_two_qubit_measurement_is_routed_without_splitting_s0_14():
    a, b, c = cirq.LineQubit.range(3)
    graph = nx.path_graph([a, b, c])
    measurement = cirq.measure(a, c, key='pair', invert_mask=(True, False))
    circuit = cirq.Circuit(cirq.Moment([cirq.X(a), cirq.I(b), cirq.X(c)]), cirq.Moment([measurement]))
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper({q: q for q in (a, b, c)}), tag_inserted_swaps=True)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1
    assert measurements[0].gate == measurement.gate
    assert measurements[0].qubits == tuple((final[initial[q]] for q in (a, c)))
    assert graph.has_edge(*measurements[0].qubits)
    assert sum((cirq.RoutingSwapTag() in op.tags for op in routed.all_operations())) == 1
    result = cirq.Simulator(seed=42).run(routed, repetitions=5)
    np.testing.assert_array_equal(result.measurements['pair'], np.tile([0, 1], (5, 1)))

@pytest.mark.parametrize('direction', ['forward', 'reverse', 'both', 'neither'])
@pytest.mark.parametrize('tagged', [False, True])
def test_directional_swap_replacement_gates_tags_and_exact_unitary_s0_15(direction, tagged):
    a, b, spectator = cirq.LineQubit.range(3)
    graph = nx.DiGraph()
    graph.add_nodes_from([a, b, spectator])
    if direction in ('forward', 'both'):
        graph.add_edge(a, b)
    if direction in ('reverse', 'both'):
        graph.add_edge(b, a)
    selected = cirq.SWAP(a, b)
    if tagged:
        selected = selected.with_tags('routing-origin', cirq.RoutingSwapTag())
    authored = cirq.SWAP(a, b).with_tags('authored-swap')
    spectator_op = cirq.Z(spectator).with_tags('spectator')
    circuit = cirq.Circuit(cirq.Moment([selected, spectator_op]), cirq.Moment([authored]))
    before = circuit.freeze()
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {selected})
    operations = list(result.all_operations())
    replacement = [op for op in operations if 'authored-swap' not in op.tags and 'spectator' not in op.tags]
    assert circuit.freeze() == before
    assert operations.count(authored) == 1
    assert operations.count(spectator_op) == 1
    if direction in ('forward', 'reverse'):
        control, target = (a, b) if direction == 'forward' else (b, a)
        expected = [cirq.CNOT(control, target), cirq.H(control), cirq.H(target), cirq.CNOT(control, target), cirq.H(control), cirq.H(target), cirq.CNOT(control, target)]
        expected = [op.with_tags(*selected.tags) for op in expected]
        assert Counter(replacement) == Counter(expected)
        assert len(replacement) == 7
        assert all((op.tags == selected.tags for op in replacement))
        assert all((graph.has_edge(*op.qubits) for op in replacement if len(op.qubits) == 2))
    else:
        assert replacement == [selected]
    np.testing.assert_allclose(result.unitary(qubit_order=[a, b, spectator]), circuit.unitary(qubit_order=[a, b, spectator]), atol=1e-12, rtol=0)

@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('tag_inserted_swaps', [False, True])
def test_directed_routing_decomposes_inserted_swap_s0_16(reverse, tag_inserted_swaps):
    a, b, c = cirq.LineQubit.range(3)
    graph = nx.DiGraph()
    graph.add_nodes_from([a, b, c])
    graph.add_edges_from([(b, a), (c, b)] if reverse else [(a, b), (b, c)])
    control, target = (c, a) if reverse else (a, c)
    circuit = cirq.Circuit(cirq.Moment([cirq.rx(0.29)(a), cirq.ry(-0.53)(b), cirq.rz(0.71)(c)]), cirq.Moment([cirq.CNOT(control, target).with_tags('original-cnot')]))
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper({q: q for q in (a, b, c)}), tag_inserted_swaps=tag_inserted_swaps)
    operations = list(routed.all_operations())
    assert sum((op.gate == cirq.SWAP for op in operations)) == 0
    assert sum((op.gate == cirq.CNOT for op in operations)) == 4
    assert sum((op.gate == cirq.H for op in operations)) == 4
    assert sum(('original-cnot' in op.tags for op in operations)) == 1
    assert sum((cirq.RoutingSwapTag() in op.tags for op in operations)) == (7 if tag_inserted_swaps else 0)
    assert len(operations) == len(list(circuit.all_operations())) + 7
    assert sum((q != final[q] for q in final)) == 2
    _assert_unitary_routing(circuit, routed, initial, final, graph)

def test_directed_executable_circuit_preserves_original_operations_s0_17():
    a, b, c = cirq.LineQubit.range(3)
    graph = nx.DiGraph([(a, b), (b, c)])
    identity = {q: q for q in (a, b, c)}
    circuit = cirq.Circuit(cirq.rx(0.19)(a), cirq.ry(-0.41)(b), cirq.rz(0.73)(c), cirq.CNOT(a, b), cirq.CNOT(b, c))
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper(identity), tag_inserted_swaps=True)
    assert initial == final == identity
    assert Counter(routed.all_operations()) == Counter(circuit.all_operations())
    _assert_unitary_routing(circuit, routed, initial, final, graph)

@pytest.mark.parametrize('directed', [False, True])
@pytest.mark.parametrize('pre_swap', [False, True])
def test_candidate_swaps_follow_current_mapping_and_ignore_edge_direction_s0_18(directed, pre_swap):
    manager = _three_node_manager(directed=directed)
    if pre_swap:
        manager.apply_swap(0, 1)
    logical_before = manager.logical_to_physical.copy()
    physical_before = manager.physical_to_logical.copy()
    candidates = RouteCQC._initial_candidate_swaps(manager, [(0, 2)])
    expected = {frozenset((0, 1)), frozenset((0, 2))} if pre_swap else {frozenset((0, 1)), frozenset((1, 2))}
    assert len(candidates) == 2
    assert {frozenset(pair) for pair in candidates} == expected
    assert RouteCQC._initial_candidate_swaps(manager, []) == []
    np.testing.assert_array_equal(manager.logical_to_physical, logical_before)
    np.testing.assert_array_equal(manager.physical_to_logical, physical_before)

@pytest.mark.parametrize('directed', [False, True])
@pytest.mark.parametrize('swaps, operations, expected', [((), [], (0, 0)), (((0, 1),), [], (0, 0)), ((), [(0, 2), (0, 1)], (2, 3)), (((0, 1),), [(0, 2), (0, 1)], (1, 2)), (((1, 2),), [(0, 2), (0, 1)], (2, 3)), (((0, 1),), [(0, 1), (1, 2), (0, 1)], (2, 4)), (((1, 2),), [(0, 1), (1, 2), (0, 1)], (2, 5))])
def test_cost_exact_maximum_sum_and_mapping_restoration_s0_19(directed, swaps, operations, expected):
    manager = _three_node_manager(directed=directed)
    logical_before = manager.logical_to_physical.copy()
    physical_before = manager.physical_to_logical.copy()
    operations_before = list(operations)
    for _ in range(2):
        assert RouteCQC._cost(manager, swaps, operations) == expected
        np.testing.assert_array_equal(manager.logical_to_physical, logical_before)
        np.testing.assert_array_equal(manager.physical_to_logical, physical_before)
    assert operations == operations_before

@pytest.mark.parametrize('layers, timestep, radius, expected', [([[(0, 2)], [(0, 1)]], 0, 0, None), ([[(0, 2)], [(0, 1)]], 0, 1, None), ([[(0, 2)], [(0, 1)]], 0, 2, ((0, 1),)), ([[(0, 2)], [(0, 1)]], 0, 8, ((0, 1),)), ([[(0, 2)]], 0, 1, None), ([[(0, 2)]], 0, 2, ((0, 1),)), ([[(0, 1)], [(0, 2)], [(1, 2)]], 1, 2, ((1, 2),)), ([[(0, 1), (1, 2), (0, 1)]], 0, 1, ((0, 1),)), ([[(1, 2)]], 0, 1, ((1, 2),)), ([[], [(1, 2)]], 0, 2, ((1, 2),))])
def test_optimal_swap_lookahead_ties_and_lexicographic_cost_s0_20(layers, timestep, radius, expected):
    manager = _three_node_manager()
    candidates = [((0, 1),), ((1, 2),)]
    layers_before = [list(layer) for layer in layers]
    logical_before = manager.logical_to_physical.copy()
    physical_before = manager.physical_to_logical.copy()
    result = RouteCQC._choose_optimal_swap(manager, layers, timestep, radius, candidates)
    assert result == expected
    assert candidates == [((0, 1),), ((1, 2),)]
    assert layers == layers_before
    np.testing.assert_array_equal(manager.logical_to_physical, logical_before)
    np.testing.assert_array_equal(manager.physical_to_logical, physical_before)

def test_optimal_swap_exhausted_lookahead_uses_first_tied_candidate_s0_21():
    manager = _three_node_manager()
    candidates = [((1, 2),), ((0, 1),)]
    assert RouteCQC._choose_optimal_swap(manager, [[(0, 2)]], 0, 2, candidates) == ((1, 2),)

def test_single_candidate_returns_without_cost_evaluation_s0_22(monkeypatch):
    cost = Mock(side_effect=AssertionError('No scoring is needed'))
    monkeypatch.setattr(RouteCQC, '_cost', cost)
    candidate = ((0, 1),)
    assert RouteCQC._choose_optimal_swap(_three_node_manager(), [[(0, 2)]], 0, 8, [candidate]) == candidate
    cost.assert_not_called()

@pytest.mark.parametrize('method_name, expected_candidates, selected', [('_choose_single_swap', [((0, 1),), ((1, 2),), ((2, 3),)], ((1, 2),)), ('_choose_pair_of_swaps', [((0, 1), (2, 3))], ((0, 1), (2, 3)))])
def test_strategy_candidate_construction_and_optimizer_forwarding_s0_23(monkeypatch, method_name, expected_candidates, selected):
    manager = object()
    layers = [[(0, 2)], [(0, 1)]]
    initial_candidates = Mock(return_value=[(0, 1), (1, 2), (2, 3)])
    optimizer = Mock(return_value=selected)
    monkeypatch.setattr(RouteCQC, '_initial_candidate_swaps', initial_candidates)
    monkeypatch.setattr(RouteCQC, '_choose_optimal_swap', optimizer)
    result = getattr(RouteCQC, method_name)(manager, layers, 0, 3)
    assert result == selected
    initial_candidates.assert_called_once_with(manager, layers[0])
    optimizer.assert_called_once_with(manager, layers, 0, 3, expected_candidates)

@pytest.mark.parametrize('directed', [False, True])
def test_brute_force_selects_farthest_pair_and_undirected_shortest_path_s0_24(directed):
    manager = _three_node_manager(directed=directed)
    layers = [[(0, 1)], [(0, 1), (0, 2)]]
    logical_before = manager.logical_to_physical.copy()
    physical_before = manager.physical_to_logical.copy()
    assert RouteCQC._brute_force_strategy(manager, layers, 0) == ()
    swaps = RouteCQC._brute_force_strategy(manager, layers, 1)
    assert swaps == ((0, 1),)
    np.testing.assert_array_equal(manager.logical_to_physical, logical_before)
    np.testing.assert_array_equal(manager.physical_to_logical, physical_before)
    for swap in swaps:
        assert manager.dist_on_device(*swap, undirected=True) == 1
        manager.apply_swap(*swap)
    assert manager.dist_on_device(0, 2, undirected=True) == 1

@pytest.mark.parametrize('strategy', ['single', 'pair', 'brute'])
@pytest.mark.parametrize('tag_inserted_swaps', [False, True])
def test_route_strategy_priority_fallback_and_exact_mapping_updates_s0_25(monkeypatch, strategy, tag_inserted_swaps):
    a, b, c = cirq.LineQubit.range(3)
    manager = _three_node_manager()
    chosen = ((0, 1),)
    single_strategy = Mock(return_value=chosen if strategy == 'single' else None)
    pair_strategy = Mock(return_value=chosen if strategy == 'pair' else None)
    brute_strategy = Mock(wraps=RouteCQC._brute_force_strategy)
    monkeypatch.setattr(RouteCQC, '_choose_single_swap', single_strategy)
    monkeypatch.setattr(RouteCQC, '_choose_pair_of_swaps', pair_strategy)
    monkeypatch.setattr(RouteCQC, '_brute_force_strategy', brute_strategy)
    preparation = [cirq.rx(0.23)(a), cirq.ry(-0.47)(b), cirq.rz(0.61)(c)]
    two_qubit = [[cirq.CNOT(a, c)]]
    single_qubit = [list(preparation)]
    routed_ops, inserted = RouteCQC._route(manager, two_qubit, single_qubit, lookahead_radius=8, tag_inserted_swaps=tag_inserted_swaps)
    expected_swap = cirq.SWAP(a, b)
    if tag_inserted_swaps:
        expected_swap = expected_swap.with_tags(cirq.RoutingSwapTag())
    assert routed_ops == [preparation + [expected_swap, cirq.CNOT(b, c)]]
    assert inserted == {expected_swap}
    assert two_qubit == [[]]
    assert single_qubit == [preparation]
    np.testing.assert_array_equal(manager.logical_to_physical, [1, 0, 2])
    np.testing.assert_array_equal(manager.physical_to_logical, [1, 0, 2])
    single_strategy.assert_called_once()
    assert pair_strategy.call_count == int(strategy != 'single')
    assert brute_strategy.call_count == int(strategy == 'brute')
    original = cirq.Circuit(preparation + [cirq.CNOT(a, c)])
    routed = cirq.Circuit(routed_ops[0])
    _assert_unitary_routing(original, routed, {a: a, b: b, c: c}, {a: b, b: a, c: c}, nx.path_graph([a, b, c]))

def test_repeated_strategy_choice_triggers_cycle_breaking_fallback_s0_26(monkeypatch):
    a, b, c = cirq.LineQubit.range(3)
    manager = _three_node_manager()
    adjacency = Mock(side_effect=[False, False, True])
    single_strategy = Mock(return_value=((0, 1),))
    pair_strategy = Mock(side_effect=AssertionError('The single-swap strategy already chose'))
    brute_strategy = Mock(wraps=RouteCQC._brute_force_strategy)
    monkeypatch.setattr(manager, 'is_adjacent', adjacency)
    monkeypatch.setattr(RouteCQC, '_choose_single_swap', single_strategy)
    monkeypatch.setattr(RouteCQC, '_choose_pair_of_swaps', pair_strategy)
    monkeypatch.setattr(RouteCQC, '_brute_force_strategy', brute_strategy)
    two_qubit = [[cirq.CNOT(a, c)]]
    routed_ops, inserted = RouteCQC._route(manager, two_qubit, [[]], lookahead_radius=8)
    assert adjacency.call_count == 3
    assert single_strategy.call_count == 2
    pair_strategy.assert_not_called()
    brute_strategy.assert_called_once()
    assert routed_ops == [[cirq.SWAP(a, b), cirq.CNOT(b, c)]]
    assert inserted == {cirq.SWAP(a, b)}
    assert two_qubit == [[]]
    np.testing.assert_array_equal(manager.logical_to_physical, [1, 0, 2])
    np.testing.assert_array_equal(manager.physical_to_logical, [1, 0, 2])

# === Segment 1 ===
from collections import Counter
from unittest.mock import Mock
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq import ops
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations, mapping_manager

def test_qsc_r2_disjoint_pair_combinations_are_exact_and_boundary_safe_s1_1():
    pairs = [(0, 1), (2, 3), (1, 4), (5, 6)]
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations(pairs) == [((0, 1), (2, 3)), ((0, 1), (5, 6)), ((2, 3), (1, 4)), ((2, 3), (5, 6)), ((1, 4), (5, 6))]
    assert all((set(left).isdisjoint(right) for left, right in _disjoint_nc2_combinations(pairs)))

def test_qsc_r2_routecqc_equality_and_repr_are_graph_based_s1_2():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.Graph()
    graph.add_edge(q0, q1)
    router = RouteCQC(graph)
    same_router = RouteCQC(nx.Graph(graph))
    different_graph = nx.Graph(graph)
    different_graph.add_node(q2)
    different_router = RouteCQC(different_graph)
    assert router == same_router
    assert not router == different_router
    assert repr(router) == f'cirq.RouteCQC(nx.Graph({dict(graph.adjacency())}))'

def test_qsc_r2_get_one_and_two_qubit_ops_handles_all_measurement_contracts_s1_3():
    q0, q1, q2 = cirq.LineQubit.range(3)
    intermediate_empty_key = cirq.measure(q0, q1, q2, key='')
    mixed_circuit = cirq.Circuit(cirq.CNOT(q0, q1), intermediate_empty_key, cirq.X(q2))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(mixed_circuit)
    assert two_qubit_ops == [[cirq.CNOT(q0, q1)], []]
    assert single_qubit_ops == [[cirq.X(q2)], [ops.measure(q0), ops.measure(q1), ops.measure(q2)]]
    default_measurement = cirq.measure(q0, q1, q2)
    intermediate_default_circuit = cirq.Circuit(default_measurement, cirq.X(q0))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(intermediate_default_circuit)
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[ops.measure(q0), ops.measure(q1), ops.measure(q2), cirq.X(q0)]]
    final_measurement = cirq.measure(q0, q1, q2, key='final')
    final_circuit = cirq.Circuit(final_measurement)
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(final_circuit)
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[final_measurement]]
    unsupported_intermediate = cirq.Circuit(cirq.measure(q0, q1, q2, key='custom'), cirq.X(q0))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits with a custom key are not supported'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(unsupported_intermediate)

def test_qsc_r2_route_circuit_accepts_final_multiqubit_measurement_and_rejects_ccz_s1_4():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.Graph()
    graph.add_edges_from([(q0, q1), (q1, q2)])
    router = RouteCQC(graph)
    identity_mapper = Mock()
    identity_mapping = {q0: q0, q1: q1, q2: q2}
    identity_mapper.initial_mapping.return_value = identity_mapping
    measurement = cirq.measure(q0, q1, q2, key='final')
    routed, initial_mapping, final_mapping = router.route_circuit(cirq.Circuit(measurement), initial_mapper=identity_mapper)
    assert list(routed.all_operations()) == [measurement]
    assert initial_mapping == identity_mapping
    assert final_mapping == identity_mapping
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits\\.'):
        router.route_circuit(cirq.Circuit(cirq.CCZ(q0, q1, q2)))

def test_qsc_r2_custom_initial_mapper_and_call_preserve_phase_rich_operations_s1_5():
    q0, q1 = cirq.LineQubit.range(2)
    graph = nx.Graph()
    graph.add_edge(q0, q1)
    router = RouteCQC(graph)
    circuit = cirq.Circuit(cirq.T(q0), cirq.CNOT(q0, q1))
    mapper = Mock()
    mapper.initial_mapping.return_value = {q0: q1, q1: q0}
    routed, initial_mapping, _ = router.route_circuit(circuit, initial_mapper=mapper)
    output_ops = list(routed.all_operations())
    assert [(op.gate, op.qubits) for op in output_ops] == [(cirq.T, (q1,)), (cirq.CNOT, (q1, q0))]
    assert initial_mapping == {q0: q1, q1: q0}
    mapper.initial_mapping.assert_called_once_with(circuit)
    call_mapper = Mock()
    call_mapper.initial_mapping.return_value = {q0: q1, q1: q0}
    called_result = router(circuit, initial_mapper=call_mapper)
    assert list(called_result.all_operations()) == output_ops
    call_mapper.initial_mapping.assert_called_once_with(circuit)

def test_qsc_r2_directional_swap_decomposition_preserves_unitary_and_tags_s1_6():
    q0, q1 = cirq.LineQubit.range(2)
    reverse_graph = nx.DiGraph()
    reverse_graph.add_edge(q1, q0)
    router = RouteCQC(reverse_graph)
    swap = ops.SWAP(q0, q1).with_tags('preserve')
    decomposed = router._replace_swaps_with_directional_decomposition(cirq.Circuit(swap), {swap})
    decomposed_ops = list(decomposed.all_operations())
    assert len(decomposed_ops) == 7
    assert Counter((op.gate for op in decomposed_ops)) == Counter({cirq.CNOT: 3, cirq.H: 4})
    assert Counter((op.qubits for op in decomposed_ops if op.gate == cirq.CNOT)) == Counter({(q1, q0): 3})
    assert Counter((op.qubits for op in decomposed_ops if op.gate == cirq.H)) == Counter({(q0,): 2, (q1,): 2})
    assert all((op.tags == swap.tags for op in decomposed_ops))
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(decomposed_ops)), cirq.unitary(ops.SWAP(q0, q1)), rtol=1e-06, atol=1e-07)
    with_extra = router._replace_swaps_with_directional_decomposition(cirq.Circuit(swap, cirq.X(q0)), {swap})
    assert any((op == cirq.X(q0) for op in with_extra.all_operations()))
    undirected_graph = nx.Graph()
    undirected_graph.add_edge(q0, q1)
    undirected_router = RouteCQC(undirected_graph)
    unchanged = undirected_router._replace_swaps_with_directional_decomposition(cirq.Circuit(swap), {swap})
    assert list(unchanged.all_operations()) == [swap]
    untouched = router._replace_swaps_with_directional_decomposition(cirq.Circuit(swap), set())
    assert list(untouched.all_operations()) == [swap]

def test_qsc_r2_directed_routing_replaces_only_inserted_swaps_and_handles_no_swap_path_s1_7():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.DiGraph()
    graph.add_edges_from([(q0, q1), (q1, q2)])
    router = RouteCQC(graph)
    identity_mapping = {q0: q0, q1: q1, q2: q2}
    mapper = Mock()
    mapper.initial_mapping.return_value = identity_mapping
    routed, initial_mapping, final_mapping = router.route_circuit(cirq.Circuit(cirq.CNOT(q0, q2)), initial_mapper=mapper, tag_inserted_swaps=True)
    all_ops = list(routed.all_operations())
    tagged = [op for op in all_ops if any((isinstance(tag, ops.RoutingSwapTag) for tag in op.tags))]
    assert initial_mapping == identity_mapping
    assert len(all_ops) == 8
    assert len(tagged) == 7
    assert all((op.tags for op in tagged))
    assert not any((op.gate == ops.SWAP for op in all_ops))
    assert Counter((op.gate for op in tagged)) == Counter({cirq.CNOT: 3, cirq.H: 4})
    tagged_cnot_ops = [op for op in tagged if op.gate == cirq.CNOT]
    tagged_h_ops = [op for op in tagged if op.gate == cirq.H]
    assert len(tagged_cnot_ops) == 3
    assert len(tagged_h_ops) == 4
    assert len({op.qubits for op in tagged_cnot_ops}) == 1
    assert Counter((op.qubits for op in tagged_h_ops)) == Counter({(tagged_cnot_ops[0].qubits[0],): 2, (tagged_cnot_ops[0].qubits[1],): 2})
    ctrl, tgt = tagged_cnot_ops[0].qubits
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(tagged)), cirq.unitary(ops.SWAP(ctrl, tgt)), rtol=1e-06, atol=1e-07)
    expected_final_mapping = dict(identity_mapping)
    for logical, physical in list(expected_final_mapping.items()):
        if physical == ctrl:
            expected_final_mapping[logical] = tgt
        elif physical == tgt:
            expected_final_mapping[logical] = ctrl
    assert final_mapping == expected_final_mapping
    original_cnot = [op for op in all_ops if op.gate == cirq.CNOT and (not any((isinstance(tag, ops.RoutingSwapTag) for tag in op.tags)))]
    assert len(original_cnot) == 1
    assert original_cnot[0].qubits == (final_mapping[q0], final_mapping[q2])
    adjacent_mapper = Mock()
    adjacent_mapper.initial_mapping.return_value = identity_mapping
    adjacent, _, _ = router.route_circuit(cirq.Circuit(cirq.CNOT(q0, q1)), initial_mapper=adjacent_mapper, tag_inserted_swaps=True)
    assert list(adjacent.all_operations()) == [cirq.CNOT(q0, q1)]
