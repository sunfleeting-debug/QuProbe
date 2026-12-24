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

def test_qsc_noobs_r1_route_rejects_nonmeasurement_three_qubit_operation_s1_1():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.Graph([(q0, q1), (q1, q2)])
    router = RouteCQC(graph)
    circuit = cirq.Circuit(cirq.Moment(cirq.TOFFOLI(q0, q1, q2)))
    with pytest.raises(ValueError) as exc_info:
        router.route_circuit(circuit)
    assert str(exc_info.value) == 'Input circuit must only have ops that act on 1 or 2 qubits.'

def test_qsc_noobs_r1_get_one_and_two_qubit_ops_schedules_exact_timesteps_s1_2():
    q0, q1, q2 = cirq.LineQubit.range(3)
    cnot = cirq.CNOT(q0, q1)
    single = cirq.X(q1)
    cz = cirq.CZ(q1, q2)
    circuit = cirq.Circuit(cirq.Moment(cnot), cirq.Moment(single), cirq.Moment(cz))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[cnot], [cz]]
    assert single_qubit_ops == [[], [single]]

def test_qsc_noobs_r1_get_ops_handles_measurement_contracts_and_other_multi_qubit_ops_s1_3():
    q0, q1, q2 = cirq.LineQubit.range(3)
    qubits = (q0, q1, q2)
    default_measurement = ops.MeasurementGate(3, key='').on(*qubits)
    later_cz = cirq.CZ(q0, q1)
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(cirq.Circuit(cirq.Moment(default_measurement), cirq.Moment(later_cz)))
    assert two_qubit_ops == [[later_cz]]
    assert single_qubit_ops == [[ops.measure(q0), ops.measure(q1), ops.measure(q2)]]
    final_measurement = ops.MeasurementGate(3, key='final').on(*qubits)
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(cirq.Circuit(cirq.Moment(final_measurement)))
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[final_measurement]]
    custom_intermediate_measurement = ops.MeasurementGate(3, key='custom').on(*qubits)
    with pytest.raises(ValueError) as exc_info:
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(cirq.Circuit(cirq.Moment(custom_intermediate_measurement), cirq.Moment(later_cz)))
    assert str(exc_info.value) == 'Intermediate measurements on three or more qubits with a custom key are not supported'
    ccnot = cirq.TOFFOLI(q0, q1, q2)
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(cirq.Circuit(cirq.Moment(ccnot)))
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[ccnot]]

# === Segment 2 ===
from unittest.mock import Mock
import cirq
import networkx as nx
import numpy as np
from cirq import ops
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations, mapping_manager

def test_qsc_noobs_r1_disjoint_nc2_combinations_exact_order_and_overlap_filtering_s2_1():
    pairs = [(0, 1), (2, 3), (1, 4), (5, 6)]
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations(pairs) == [((0, 1), (2, 3)), ((0, 1), (5, 6)), ((2, 3), (1, 4)), ((2, 3), (5, 6)), ((1, 4), (5, 6))]
    assert _disjoint_nc2_combinations([(0, 1), (1, 0), (2, 3)]) == [((0, 1), (2, 3)), ((1, 0), (2, 3))]

def test_qsc_noobs_r1_custom_initial_mapping_preserves_asymmetric_gate_semantics_s2_2():
    q0, q1 = cirq.LineQubit.range(2)
    graph = nx.Graph([(q0, q1)])
    router = RouteCQC(graph)
    circuit = cirq.Circuit(cirq.Moment(cirq.CNOT(q0, q1)), cirq.Moment(cirq.T(q0)))
    initial_mapper = Mock()
    initial_mapper.initial_mapping.return_value = {q0: q1, q1: q0}
    routed, initial_mapping, final_mapping = router.route_circuit(circuit, initial_mapper=initial_mapper)
    expected = cirq.Circuit(cirq.Moment(cirq.CNOT(q1, q0)), cirq.Moment(cirq.T(q1)))
    initial_mapper.initial_mapping.assert_called_once_with(circuit)
    assert initial_mapping == {q0: q1, q1: q0}
    assert final_mapping == {q0: q0, q1: q1}
    called_result = router(circuit, initial_mapper=initial_mapper)
    assert initial_mapper.initial_mapping.call_count == 2
    initial_mapper.initial_mapping.assert_called_with(circuit)
    reference = expected.unitary(qubit_order=[q0, q1])
    single_qubit_paulis = [np.eye(2, dtype=complex), cirq.unitary(cirq.X), cirq.unitary(cirq.Y), cirq.unitary(cirq.Z)]
    paulis = [np.kron(p, q) for p in single_qubit_paulis for q in single_qubit_paulis]
    reference_transfer = np.array([[np.real(np.trace(reference.conj().T @ p @ reference @ q)) / 4 for q in paulis] for p in paulis])
    for result in (routed, called_result):
        assert result.all_qubits() == {q0, q1}
        actual = result.unitary(qubit_order=[q0, q1])
        assert actual.shape == reference.shape == (4, 4)
        np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / actual.shape[0], 1.0, rtol=1e-06, atol=1e-07)
        actual_transfer = np.array([[np.real(np.trace(actual.conj().T @ p @ actual @ q)) / 4 for q in paulis] for p in paulis])
        np.testing.assert_allclose(actual_transfer, reference_transfer, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_deep_context_unrolls_circuit_operations_and_preserves_unitary_s2_3():
    q0, q1 = cirq.LineQubit.range(2)
    graph = nx.Graph([(q0, q1)])
    router = RouteCQC(graph)
    inner = cirq.FrozenCircuit(cirq.CNOT(q0, q1), cirq.T(q0))
    nested = cirq.Circuit(cirq.CircuitOperation(inner))
    expected = cirq.Circuit(cirq.CNOT(q0, q1), cirq.T(q0))
    routed, initial_mapping, final_mapping = router.route_circuit(nested, context=cirq.TransformerContext(deep=True))
    assert set(initial_mapping) == {q0, q1}
    assert set(initial_mapping.values()) == {q0, q1}
    assert final_mapping == {q0: q0, q1: q1}
    assert routed.all_qubits() == {q0, q1}
    for op in routed.all_operations():
        assert len(op.qubits) <= 2
        if len(op.qubits) == 2:
            assert graph.has_edge(*op.qubits)
    reference = expected.transform_qubits(initial_mapping).unitary(qubit_order=[q0, q1])
    actual = routed.unitary(qubit_order=[q0, q1])
    assert actual.shape == reference.shape == (4, 4)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / actual.shape[0], 1.0, rtol=1e-06, atol=1e-07)
    single_qubit_paulis = [np.eye(2, dtype=complex), cirq.unitary(cirq.X), cirq.unitary(cirq.Y), cirq.unitary(cirq.Z)]
    paulis = [np.kron(p, q) for p in single_qubit_paulis for q in single_qubit_paulis]
    actual_transfer = np.array([[np.real(np.trace(actual.conj().T @ p @ actual @ q)) / 4 for q in paulis] for p in paulis])
    reference_transfer = np.array([[np.real(np.trace(reference.conj().T @ p @ reference @ q)) / 4 for q in paulis] for p in paulis])
    np.testing.assert_allclose(actual_transfer, reference_transfer, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
from collections import Counter
from unittest.mock import Mock
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _qsc_noobs_r2_assert_unitary_equivalent(actual, reference):
    """Compare circuit unitaries without fixing their global phase."""
    actual = np.asarray(actual, dtype=complex)
    reference = np.asarray(reference, dtype=complex)
    assert actual.shape == reference.shape
    dimension = reference.shape[0]
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(dimension), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.diag([1, -1]).astype(complex)}
    n = dimension.bit_length() - 1
    assert dimension == 2 ** n and n in (2, 3)
    words = ['Y' + 'I' * (n - 1), 'X' * (n - 1) + 'Y', 'YY' + 'I' * (n - 2), 'Z' + 'X' * (n - 1)]
    observables = []
    for word in words:
        operator = np.ones((1, 1), dtype=complex)
        for letter in word:
            operator = np.kron(operator, paulis[letter])
        observables.append(operator)

    def pauli_transfer(unitary):
        return np.array([np.trace(unitary.conj().T @ p @ unitary @ q).real / dimension for p in observables for q in observables])
    np.testing.assert_allclose(pauli_transfer(actual), pauli_transfer(reference), rtol=1e-06, atol=1e-07)

def _qsc_noobs_r2_assert_routing_equivalent(source, routed, logical, physical, initial_mapping, final_mapping):
    """Decode both mappings using explicit computational-basis permutations."""
    logical = tuple(logical)
    physical = tuple(physical)
    assert set(initial_mapping) == set(logical)
    assert set(initial_mapping.values()) == set(physical)
    assert set(final_mapping) == set(physical)
    assert set(final_mapping.values()) == set(physical)
    assert routed.all_qubits() <= set(physical)
    n = len(logical)
    physical_index = {qubit: index for index, qubit in enumerate(physical)}

    def encoding(mapping):
        matrix = np.zeros((2 ** n, 2 ** n), dtype=complex)
        for column in range(2 ** n):
            row = 0
            for index, qubit in enumerate(logical):
                bit = column >> n - 1 - index & 1
                row |= bit << n - 1 - physical_index[mapping[qubit]]
            matrix[row, column] = 1
        np.testing.assert_array_equal(matrix.conj().T @ matrix, np.eye(2 ** n))
        return matrix
    initial_encoding = encoding(initial_mapping)
    final_encoding = encoding({qubit: final_mapping[initial_mapping[qubit]] for qubit in logical})
    decoded = final_encoding.conj().T @ routed.unitary(qubit_order=physical) @ initial_encoding
    _qsc_noobs_r2_assert_unitary_equivalent(decoded, source.unitary(qubit_order=logical))

@pytest.mark.parametrize('pairs, expected', [([], []), ([(7, 2)], []), ([(0, 1), (1, 2), (2, 0)], []), ([(2, 0), (1, 3), (0, 4), (5, 6)], [((2, 0), (1, 3)), ((2, 0), (5, 6)), ((1, 3), (0, 4)), ((1, 3), (5, 6)), ((0, 4), (5, 6))]), ([(0, 1), (2, 3), (1, 0), (3, 2)], [((0, 1), (2, 3)), ((0, 1), (3, 2)), ((2, 3), (1, 0)), ((1, 0), (3, 2))])])
def test_qsc_noobs_r2_disjoint_combinations_preserve_order_and_orientation_s3_1(pairs, expected):
    original = list(pairs)
    assert _disjoint_nc2_combinations(pairs) == expected
    assert pairs == original

def test_qsc_noobs_r2_timesteps_preserve_noncommuting_operation_order_s3_2():
    a, b, c = cirq.LineQubit.range(3)
    first_a = cirq.rx(0.37)(a)
    first_b = cirq.rz(0.73)(b)
    gate_ac = cirq.CNOT(a, c) ** 0.41
    middle_a = cirq.ry(0.29)(a)
    middle_b = cirq.S(b)
    gate_bc = cirq.CZ(b, c) ** 0.23
    middle_c = cirq.rz(0.61)(c)
    gate_ca = cirq.CNOT(c, a) ** 0.17
    measurement = cirq.measure(c, a, b, key='terminal', invert_mask=(True, False, True))
    circuit = cirq.Circuit(cirq.Moment([first_a, first_b]), cirq.Moment([gate_ac]), cirq.Moment([middle_a, middle_b]), cirq.Moment([gate_bc]), cirq.Moment([middle_c]), cirq.Moment([gate_ca]), cirq.Moment([measurement]))
    two_qubit, single_qubit = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit == [[gate_ac], [gate_bc], [gate_ca], []]
    assert single_qubit == [[first_a, first_b, middle_b], [middle_a], [middle_c], [measurement]]
    reconstructed = cirq.Circuit()
    for singles, doubles in zip(single_qubit[:-1], two_qubit[:-1]):
        reconstructed.append(singles)
        reconstructed.append(doubles)
    _qsc_noobs_r2_assert_unitary_equivalent(reconstructed.unitary(qubit_order=[a, b, c]), circuit[:-1].unitary(qubit_order=[a, b, c]))

@pytest.mark.parametrize('key_mode', ['default', 'empty'])
def test_qsc_noobs_r2_intermediate_default_measurements_split_exactly_s3_3(key_mode):
    qubits = cirq.LineQubit.range(3)
    measurement = cirq.measure(*qubits) if key_mode == 'default' else cirq.measure(*qubits, key='')
    following = cirq.rz(0.37)(qubits[0])
    circuit = cirq.Circuit(cirq.Moment([measurement]), cirq.Moment([following]))
    two_qubit, single_qubit = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit == [[]]
    assert single_qubit == [[*(cirq.measure(qubit) for qubit in qubits), following]]
    assert [cirq.measurement_key_name(op) for op in single_qubit[0][:-1]] == [str(qubit) for qubit in qubits]

def test_qsc_noobs_r2_intermediate_custom_measurement_rejected_s3_4():
    qubits = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(*qubits, key='custom')]), cirq.Moment([cirq.rz(0.37)(qubits[0])]))
    message = 'Intermediate measurements on three or more qubits with a custom key are not supported'
    with pytest.raises(ValueError, match=message):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    mapper = Mock()
    mapper.initial_mapping.return_value = dict(zip(qubits, qubits))
    with pytest.raises(ValueError, match=message):
        RouteCQC(nx.path_graph(qubits)).route_circuit(circuit, initial_mapper=mapper)

@pytest.mark.parametrize('gate', [cirq.TOFFOLI, cirq.CCZ ** 0.37])
def test_qsc_noobs_r2_three_qubit_nonmeasurement_rejected_before_mapping_s3_5(gate):
    qubits = cirq.LineQubit.range(3)
    router = RouteCQC(nx.path_graph(qubits))
    mapper = Mock()
    circuit = cirq.Circuit(gate(*qubits))
    for entry_point in (router.route_circuit, router):
        with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
            entry_point(circuit, initial_mapper=mapper)
    mapper.initial_mapping.assert_not_called()

@pytest.mark.parametrize('directed', [False, True])
@pytest.mark.parametrize('tag_inserted_swaps', [False, True])
@pytest.mark.parametrize('placement', [(0, 1, 2), (2, 0, 1)])
def test_qsc_noobs_r2_route_complex_gate_mapping_and_directional_swaps_s3_6(directed, tag_inserted_swaps, placement):
    logical = tuple((cirq.NamedQubit(name) for name in ('a', 'b', 'c')))
    physical = tuple(cirq.LineQubit.range(3))
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(physical)
    graph.add_edges_from(zip(physical[:-1], physical[1:]))
    initial = {logical[index]: physical[position] for index, position in enumerate(placement)}
    inverse_initial = {value: key for key, value in initial.items()}
    rng = np.random.default_rng(42)
    unitaries = []
    for dimension in (2, 4):
        z = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
        q, r = np.linalg.qr(z)
        unitaries.append(q * (np.diag(r) / np.abs(np.diag(r))))
    one_qubit, two_qubit = unitaries
    operations = [cirq.MatrixGate(one_qubit)(logical[0]), cirq.ry(0.73)(logical[1]), cirq.rz(0.37)(logical[2]), cirq.MatrixGate(two_qubit)(inverse_initial[physical[0]], inverse_initial[physical[2]]), cirq.rz(0.29)(logical[0]), cirq.rx(0.61)(logical[2])]
    operations = [op.with_tags('payload') for op in operations]
    circuit = cirq.Circuit((cirq.Moment([op]) for op in operations))
    mapper = Mock()
    mapper.initial_mapping.side_effect = lambda _: dict(initial)
    router = RouteCQC(graph)
    routed, returned_initial, final = router.route_circuit(circuit, initial_mapper=mapper, lookahead_radius=16, tag_inserted_swaps=tag_inserted_swaps)
    assert returned_initial == initial
    _qsc_noobs_r2_assert_routing_equivalent(circuit, routed, logical, physical, returned_initial, final)
    routed_operations = list(routed.all_operations())
    payload = [op for op in routed_operations if 'payload' in op.tags]
    inserted = [op for op in routed_operations if 'payload' not in op.tags]
    assert Counter((op.gate for op in payload)) == Counter((op.gate for op in operations))
    expected_tags = (cirq.RoutingSwapTag(),) if tag_inserted_swaps else ()
    assert all((op.tags == expected_tags for op in inserted))
    assert sum((final[qubit] != qubit for qubit in physical)) == 2
    assert all((final[final[qubit]] == qubit for qubit in physical))
    if directed:
        assert len(inserted) == 7
        assert Counter((op.gate for op in inserted)) == Counter({cirq.CNOT: 3, cirq.H: 4})
    else:
        assert len(inserted) == 1
        assert inserted[0].gate == cirq.SWAP
    for op in routed_operations:
        if len(op.qubits) == 2:
            assert graph.has_edge(*op.qubits)
    assert router(circuit, initial_mapper=mapper, lookahead_radius=16, tag_inserted_swaps=tag_inserted_swaps) == routed

@pytest.mark.parametrize('placement', [(0, 1, 2), (2, 1, 0)])
def test_qsc_noobs_r2_routing_accumulated_permutation_and_user_swap_s3_7(placement):
    logical = tuple((cirq.NamedQubit(name) for name in ('a', 'b', 'c')))
    physical = tuple(cirq.LineQubit.range(3))
    a, b, c = logical
    initial = {logical[index]: physical[position] for index, position in enumerate(placement)}
    rng = np.random.default_rng(1729)
    matrices = []
    for _ in range(3):
        z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        q, r = np.linalg.qr(z)
        matrices.append(q * (np.diag(r) / np.abs(np.diag(r))))
    operations = [cirq.rx(0.37)(a), cirq.ry(0.73)(b), cirq.rz(0.29)(c), cirq.MatrixGate(matrices[0])(a, c), cirq.rz(0.43)(a), cirq.MatrixGate(matrices[1])(c, b), cirq.SWAP(a, b).with_tags('user-swap'), cirq.MatrixGate(matrices[2])(b, a), cirq.ry(0.19)(c)]
    operations = [op.with_tags('payload') for op in operations]
    circuit = cirq.Circuit((cirq.Moment([op]) for op in operations))
    graph = nx.path_graph(physical)
    mapper = Mock()
    mapper.initial_mapping.side_effect = lambda _: dict(initial)
    routed, returned_initial, final = RouteCQC(graph).route_circuit(circuit, initial_mapper=mapper, lookahead_radius=16, tag_inserted_swaps=True)
    assert returned_initial == initial
    _qsc_noobs_r2_assert_routing_equivalent(circuit, routed, logical, physical, returned_initial, final)
    routing_tag = cirq.RoutingSwapTag()
    routed_operations = list(routed.all_operations())
    inserted = [op for op in routed_operations if routing_tag in op.tags]
    payload = [op for op in routed_operations if routing_tag not in op.tags]
    assert len(inserted) >= 2
    assert all((op.gate == cirq.SWAP for op in inserted))
    assert all((op.tags == (routing_tag,) for op in inserted))
    assert Counter(((op.gate, op.tags) for op in payload)) == Counter(((op.gate, op.tags) for op in operations))
    user_swaps = [op for op in payload if 'user-swap' in op.tags]
    assert len(user_swaps) == 1
    assert user_swaps[0].gate == cirq.SWAP
    assert user_swaps[0].tags == ('user-swap', 'payload')
    predicted_final = dict(zip(physical, physical))
    for op in routed_operations:
        if len(op.qubits) == 2:
            assert graph.has_edge(*op.qubits)
        if routing_tag in op.tags:
            left, right = op.qubits
            predicted_final = {original: right if current == left else left if current == right else current for original, current in predicted_final.items()}
    assert final == predicted_final
