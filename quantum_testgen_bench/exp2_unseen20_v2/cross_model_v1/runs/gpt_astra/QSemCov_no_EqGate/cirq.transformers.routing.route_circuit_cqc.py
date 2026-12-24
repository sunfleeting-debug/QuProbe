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
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations, mapping_manager

def _qsc_r2_complex_unitary(seed=42):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _qsc_r2_assert_unitary_equivalent(actual, expected):
    """Check physical equivalence without fixing a circuit's global phase."""
    assert actual.shape == expected.shape
    d = expected.shape[0]
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / d, 1.0, rtol=1e-06, atol=1e-07)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    observables = [np.kron(y, np.eye(d // 2)), np.kron(np.eye(d // 2), y), np.kron(np.kron(y, y), np.eye(d // 4)), np.kron(x, np.eye(d // 2))]
    for p in observables:
        actual_heisenberg = actual.conj().T @ p @ actual
        expected_heisenberg = expected.conj().T @ p @ expected
        for q in observables:
            np.testing.assert_allclose(np.real(np.trace(actual_heisenberg @ q)) / d, np.real(np.trace(expected_heisenberg @ q)) / d, rtol=1e-06, atol=1e-07)

def _qsc_r2_assert_routing_equivalent(original, routed, initial_mapping, final_mapping, graph):
    """Independently translate physical matrix indices to logical indices."""
    logical = sorted(original.all_qubits())
    physical = sorted(initial_mapping.values())
    n = len(logical)
    assert set(initial_mapping) == set(logical)
    assert len(physical) == n
    assert set(physical).issubset(graph.nodes)
    assert set(final_mapping) == set(physical)
    assert set(final_mapping.values()) == set(physical)
    undirected = graph.to_undirected()
    for op in routed.all_operations():
        assert set(op.qubits).issubset(physical)
        if len(op.qubits) == 2:
            assert undirected.has_edge(*op.qubits)
    physical_positions = {q: i for i, q in enumerate(physical)}

    def encode_logical_basis(placement):
        indices = []
        for basis in range(1 << n):
            physical_basis = 0
            for logical_position, physical_qubit in enumerate(placement):
                bit = basis >> n - 1 - logical_position & 1
                physical_position = physical_positions[physical_qubit]
                physical_basis |= bit << n - 1 - physical_position
            indices.append(physical_basis)
        return indices
    input_indices = encode_logical_basis([initial_mapping[q] for q in logical])
    output_indices = encode_logical_basis([final_mapping[initial_mapping[q]] for q in logical])
    physical_unitary = routed.unitary(qubit_order=physical)
    logical_unitary = physical_unitary[np.ix_(output_indices, input_indices)]
    reference_unitary = original.unitary(qubit_order=logical)
    _qsc_r2_assert_unitary_equivalent(logical_unitary, reference_unitary)

def _qsc_r2_routing_example():
    logical = tuple((cirq.NamedQubit(f'logical_{i}') for i in range(3)))
    physical = tuple(cirq.LineQubit.range(3))
    graph = nx.path_graph(physical)
    initial = {logical[0]: physical[2], logical[1]: physical[0], logical[2]: physical[1]}
    circuit = cirq.Circuit(cirq.Moment([cirq.rz(0.37)(logical[0]), cirq.ry(0.73)(logical[1]), cirq.rx(0.19)(logical[2])]), cirq.Moment([cirq.MatrixGate(_qsc_r2_complex_unitary()).on(logical[0], logical[1])]), cirq.Moment([cirq.CNOT(logical[1], logical[2])]), cirq.Moment([cirq.Z(logical[0]) ** 0.23]), cirq.Moment([cirq.CZ(logical[0], logical[2]) ** 0.31]))
    return (circuit, graph, initial)

@pytest.mark.parametrize('pairs, expected', [([], []), ([(0, 1)], []), ([(0, 1), (1, 2), (2, 3), (4, 5)], [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((1, 2), (4, 5)), ((2, 3), (4, 5))]), ([(0, 1), (1, 0), (2, 3), (2, 3)], [((0, 1), (2, 3)), ((0, 1), (2, 3)), ((1, 0), (2, 3)), ((1, 0), (2, 3))])])
def test_qsc_r2_disjoint_combinations_exact_order_and_multiplicity_s1_1(pairs, expected):
    assert _disjoint_nc2_combinations(pairs) == expected

@pytest.mark.parametrize('tag_swaps', [False, True])
def test_qsc_r2_routing_preserves_complex_unitary_and_mapping_s1_2(tag_swaps):
    circuit, graph, requested_initial = _qsc_r2_routing_example()
    before = cirq.FrozenCircuit(circuit)
    router = RouteCQC(graph)
    routed, initial, final = router.route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper(requested_initial), lookahead_radius=8, tag_inserted_swaps=tag_swaps)
    assert initial == requested_initial
    assert cirq.FrozenCircuit(circuit) == before
    _qsc_r2_assert_routing_equivalent(circuit, routed, initial, final, graph)
    swaps = [op for op in routed.all_operations() if op.gate == cirq.SWAP]
    assert swaps
    for op in swaps:
        assert (cirq.RoutingSwapTag() in op.tags) == tag_swaps
    replayed = {p: p for p in initial.values()}
    for swap in swaps:
        a, b = swap.qubits
        replayed = {start: b if current == a else a if current == b else current for start, current in replayed.items()}
    assert final == replayed
    assert router(circuit, initial_mapper=cirq.HardCodedInitialMapper(requested_initial), lookahead_radius=8, tag_inserted_swaps=tag_swaps) == routed

def test_qsc_r2_timestep_factoring_preserves_noncommuting_gate_order_s1_3():
    a, b, c = cirq.LineQubit.range(3)
    before_a = cirq.rz(0.37)(a)
    before_c = cirq.rx(0.73)(c)
    first_two = cirq.CNOT(a, b)
    after_b = cirq.ry(0.29)(b)
    after_c = cirq.rz(0.61)(c)
    second_two = cirq.CZ(b, c) ** 0.43
    tail_a = cirq.Z(a) ** 0.19
    circuit = cirq.Circuit(cirq.Moment([before_a, before_c]), cirq.Moment([first_two]), cirq.Moment([after_b, after_c]), cirq.Moment([second_two]), cirq.Moment([tail_a]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[first_two], [second_two]]
    assert single == [[before_a, before_c, after_c], [after_b, tail_a]]
    reconstructed = cirq.Circuit((op for singles, doubles in zip(single, two) for op in singles + doubles))
    _qsc_r2_assert_unitary_equivalent(reconstructed.unitary(qubit_order=[a, b, c]), circuit.unitary(qubit_order=[a, b, c]))

@pytest.mark.parametrize('key', [None, ''])
def test_qsc_r2_intermediate_default_wide_measurement_splits_exactly_s1_4(key):
    qubits = cirq.LineQubit.range(3)
    measurement = cirq.measure(*qubits) if key is None else cirq.measure(*qubits, key=key)
    tail = cirq.rz(0.37)(qubits[0])
    circuit = cirq.Circuit(cirq.Moment([measurement]), cirq.Moment([tail]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[]]
    assert single == [[cirq.measure(qubits[0]), cirq.measure(qubits[1]), cirq.measure(qubits[2]), tail]]
    assert [cirq.measurement_key_name(op) for op in single[0][:-1]] == [str(q) for q in qubits]

def test_qsc_r2_intermediate_custom_wide_measurement_rejected_s1_5():
    qubits = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(*qubits, key='custom_readout')]), cirq.Moment([cirq.X(qubits[0])]))
    message = 'Intermediate measurements on three or more qubits with a custom key are not supported'
    with pytest.raises(ValueError, match=message):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    with pytest.raises(ValueError, match=message):
        RouteCQC(nx.path_graph(qubits)).route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper({q: q for q in qubits}))

def test_qsc_r2_terminal_wide_measurement_retains_key_mask_and_bit_order_s1_6():
    logical = tuple((cirq.NamedQubit(f'm{i}') for i in range(3)))
    physical = tuple(cirq.LineQubit.range(3))
    graph = nx.path_graph(physical)
    requested_initial = {logical[0]: physical[0], logical[1]: physical[1], logical[2]: physical[2]}
    measurement = cirq.measure(*logical, key='readout', invert_mask=(False, True, True)).with_tags('terminal')
    circuit = cirq.Circuit(cirq.Moment([cirq.X(logical[0]), cirq.Z(logical[1]) ** 0.37]), cirq.Moment([cirq.CNOT(logical[0], logical[2])]), cirq.Moment([measurement]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[cirq.CNOT(logical[0], logical[2])], []]
    assert single == [[cirq.X(logical[0]), cirq.Z(logical[1]) ** 0.37], [measurement]]
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper(requested_initial), tag_inserted_swaps=True)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1
    actual_measurement = measurements[0]
    assert actual_measurement.gate == measurement.gate
    assert actual_measurement.tags == measurement.tags
    assert actual_measurement.qubits == tuple((final[initial[q]] for q in logical))
    expected = np.tile([1, 1, 0], (8, 1))
    for candidate in (circuit, routed):
        result = cirq.Simulator(seed=42).run(candidate, repetitions=8)
        assert set(result.measurements) == {'readout'}
        np.testing.assert_array_equal(result.measurements['readout'], expected)

@pytest.mark.parametrize('direction', ['forward', 'reverse', 'both'])
def test_qsc_r2_directional_swap_decomposition_exact_gates_tags_and_action_s1_7(direction):
    a, b = cirq.LineQubit.range(2)
    graph = nx.DiGraph()
    graph.add_nodes_from([a, b])
    if direction in ('forward', 'both'):
        graph.add_edge(a, b)
    if direction in ('reverse', 'both'):
        graph.add_edge(b, a)
    tags = (cirq.RoutingSwapTag(), 'preserve-this-tag')
    routing_swap = cirq.SWAP(a, b).with_tags(*tags)
    user_swap = cirq.SWAP(a, b).with_tags('user-swap')
    phase = cirq.rz(0.37)(a).with_tags('phase')
    circuit = cirq.Circuit(cirq.MatrixGate(_qsc_r2_complex_unitary()).on(a, b), routing_swap, phase, user_swap)
    routed = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {routing_swap})
    operations = list(routed.all_operations())
    assert operations.count(user_swap) == 1
    assert operations.count(phase) == 1
    tagged = [op for op in operations if op.tags == tags]
    if direction == 'both':
        assert operations == list(circuit.all_operations())
        assert tagged == [routing_swap]
    else:
        control, target = (a, b) if direction == 'forward' else (b, a)
        assert len(operations) == 10
        assert len(tagged) == 7
        assert Counter((op.untagged for op in tagged)) == Counter({cirq.CNOT(control, target): 3, cirq.H(a): 2, cirq.H(b): 2})
        assert routing_swap not in operations
        assert all((graph.has_edge(*op.qubits) for op in tagged if len(op.qubits) == 2))
    _qsc_r2_assert_unitary_equivalent(routed.unitary(qubit_order=[a, b]), circuit.unitary(qubit_order=[a, b]))

@pytest.mark.parametrize('reverse', [False, True])
def test_qsc_r2_directed_route_decomposes_only_inserted_swap_s1_8(reverse):
    qubits = tuple(cirq.LineQubit.range(3))
    edges = list(zip(qubits[:-1], qubits[1:]))
    if reverse:
        edges = [(b, a) for a, b in edges]
    graph = nx.DiGraph(edges)
    control, target = (qubits[2], qubits[0]) if reverse else (qubits[0], qubits[2])
    circuit = cirq.Circuit(cirq.Moment([cirq.rz(0.37)(qubits[1])]), cirq.Moment([cirq.CNOT(control, target)]))
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper({q: q for q in qubits}), tag_inserted_swaps=True)
    operations = list(routed.all_operations())
    tagged = [op for op in operations if cirq.RoutingSwapTag() in op.tags]
    assert len(tagged) == 7
    assert sum((op.gate == cirq.CNOT for op in tagged)) == 3
    assert sum((op.gate == cirq.H for op in tagged)) == 4
    assert sum((op.gate == cirq.CNOT for op in operations)) == 4
    assert not any((op.gate == cirq.SWAP for op in operations))
    assert sum((start != end for start, end in final.items())) == 2
    assert all((graph.has_edge(*op.qubits) for op in operations if len(op.qubits) == 2))
    _qsc_r2_assert_routing_equivalent(circuit, routed, initial, final, graph)

@pytest.mark.parametrize('directed', [False, True])
def test_qsc_r2_cost_and_candidates_use_current_mapping_and_restore_it_s1_9(directed):
    qubits = tuple(cirq.LineQubit.range(3))
    graph = nx.DiGraph([(qubits[1], qubits[0]), (qubits[1], qubits[2])]) if directed else nx.path_graph(qubits)
    mm = mapping_manager.MappingManager(graph, {q: q for q in qubits})
    mm.apply_swap(0, 1)
    before_logical = np.array(mm.logical_to_physical, copy=True)
    before_physical = np.array(mm.physical_to_logical, copy=True)
    np.testing.assert_array_equal(before_logical, [1, 0, 2])
    candidates = RouteCQC._initial_candidate_swaps(mm, [(1, 2)])
    assert len(candidates) == 2
    assert {frozenset(pair) for pair in candidates} == {frozenset((0, 1)), frozenset((0, 2))}
    operations = [(0, 2), (1, 2)]
    undirected = graph.to_undirected()
    for swaps in [(), ((0, 1),), ((0, 2),)]:
        hypothetical = before_logical.copy()
        for a, b in swaps:
            hypothetical[a], hypothetical[b] = (hypothetical[b], hypothetical[a])
        distances = [nx.shortest_path_length(undirected, qubits[int(hypothetical[a])], qubits[int(hypothetical[b])]) for a, b in operations]
        assert RouteCQC._cost(mm, swaps, operations) == (max(distances), sum(distances))
        np.testing.assert_array_equal(mm.logical_to_physical, before_logical)
        np.testing.assert_array_equal(mm.physical_to_logical, before_physical)
    assert RouteCQC._cost(mm, ((0, 1),), []) == (0, 0)
    np.testing.assert_array_equal(mm.logical_to_physical, before_logical)
    np.testing.assert_array_equal(mm.physical_to_logical, before_physical)
    assert mm.mapped_op(cirq.CNOT(qubits[0], qubits[2])) == cirq.CNOT(qubits[1], qubits[2])

@pytest.mark.parametrize('timesteps, timestep, radius, candidate_order, expected_index', [([[(0, 2)]], 0, 1, [0, 1], None), ([[(0, 2)]], 0, 2, [0, 1], 0), ([[(0, 2)]], 0, 2, [1, 0], 1), ([[(0, 2)], [(0, 1)]], 0, 1, [0, 1], None), ([[(0, 2)], [(0, 1)]], 0, 2, [1, 0], 0), ([[(0, 2)], [(0, 2)]], 0, 2, [0, 1], None), ([[(0, 2)], [(0, 2)]], 0, 3, [1, 0], 1), ([[(0, 2)]], 0, 1, [1], 1), ([[(0, 1)], [(0, 2)], [(0, 1)]], 1, 2, [1, 0], 0)])
def test_qsc_r2_optimal_swap_lookahead_boundaries_and_tie_order_s1_10(timesteps, timestep, radius, candidate_order, expected_index):
    qubits = tuple(cirq.LineQubit.range(3))
    mm = mapping_manager.MappingManager(nx.path_graph(qubits), {q: q for q in qubits})
    choices = [((0, 1),), ((1, 2),)]
    sigma = [choices[index] for index in candidate_order]
    before_logical = np.array(mm.logical_to_physical, copy=True)
    before_physical = np.array(mm.physical_to_logical, copy=True)
    result = RouteCQC._choose_optimal_swap(mm, timesteps, timestep, radius, sigma)
    expected = None if expected_index is None else choices[expected_index]
    assert result == expected
    np.testing.assert_array_equal(mm.logical_to_physical, before_logical)
    np.testing.assert_array_equal(mm.physical_to_logical, before_physical)

def test_qsc_r2_single_swap_strategy_resolves_future_asymmetry_s1_11():
    qubits = tuple(cirq.LineQubit.range(3))
    mm = mapping_manager.MappingManager(nx.path_graph(qubits), {q: q for q in qubits})
    timesteps = [[(0, 2)], [(0, 1)]]
    assert RouteCQC._choose_single_swap(mm, timesteps, 0, 1) is None
    assert RouteCQC._choose_single_swap(mm, timesteps, 0, 2) == ((0, 1),)
    np.testing.assert_array_equal(mm.logical_to_physical, [0, 1, 2])
    np.testing.assert_array_equal(mm.physical_to_logical, [0, 1, 2])

def test_qsc_r2_disjoint_pair_strategy_breaks_single_swap_tie_s1_12():
    qubits = tuple(cirq.LineQubit.range(4))
    mm = mapping_manager.MappingManager(nx.path_graph(qubits), {q: q for q in qubits})
    timesteps = [[(0, 3)]]
    assert RouteCQC._choose_single_swap(mm, timesteps, 0, 1) is None
    chosen = RouteCQC._choose_pair_of_swaps(mm, timesteps, 0, 1)
    assert chosen is not None
    assert len(chosen) == 2
    assert {frozenset(pair) for pair in chosen} == {frozenset((0, 1)), frozenset((2, 3))}
    assert RouteCQC._cost(mm, chosen, timesteps[0]) == (1, 1)
    np.testing.assert_array_equal(mm.logical_to_physical, [0, 1, 2, 3])
    np.testing.assert_array_equal(mm.physical_to_logical, [0, 1, 2, 3])

def test_qsc_r2_none_strategies_fall_back_to_real_shortest_path_s1_13(monkeypatch):
    qubits = tuple(cirq.LineQubit.range(3))
    graph = nx.path_graph(qubits)
    circuit = cirq.Circuit(cirq.Moment([cirq.rz(0.37)(qubits[1])]), cirq.Moment([cirq.MatrixGate(_qsc_r2_complex_unitary()).on(qubits[0], qubits[2])]))
    single = Mock(return_value=None)
    pair = Mock(return_value=None)
    brute = Mock(wraps=RouteCQC._brute_force_strategy)
    monkeypatch.setattr(RouteCQC, '_choose_single_swap', single)
    monkeypatch.setattr(RouteCQC, '_choose_pair_of_swaps', pair)
    monkeypatch.setattr(RouteCQC, '_brute_force_strategy', brute)
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper({q: q for q in qubits}), tag_inserted_swaps=True)
    single.assert_called_once()
    pair.assert_called_once()
    brute.assert_called_once()
    assert [op for op in routed.all_operations() if op.gate == cirq.SWAP] == [cirq.SWAP(qubits[0], qubits[1]).with_tags(cirq.RoutingSwapTag())]
    assert final == {qubits[0]: qubits[1], qubits[1]: qubits[0], qubits[2]: qubits[2]}
    _qsc_r2_assert_routing_equivalent(circuit, routed, initial, final, graph)

def test_qsc_r2_repeated_swap_triggers_fallback_before_undoing_progress_s1_14(monkeypatch):
    qubits = tuple(cirq.LineQubit.range(4))
    graph = nx.path_graph(qubits)
    mm = mapping_manager.MappingManager(graph, {q: q for q in qubits})
    assert RouteCQC._brute_force_strategy(mm, [[(0, 1), (2, 3)], [(1, 2), (0, 3)]], 1) == ((0, 1), (0, 2))
    single = Mock(return_value=((0, 1),))
    pair = Mock(side_effect=AssertionError('A successful single-swap strategy must stop strategy search'))
    brute = Mock(wraps=RouteCQC._brute_force_strategy)
    monkeypatch.setattr(RouteCQC, '_choose_single_swap', single)
    monkeypatch.setattr(RouteCQC, '_choose_pair_of_swaps', pair)
    monkeypatch.setattr(RouteCQC, '_brute_force_strategy', brute)
    routed, inserted = RouteCQC._route(mm, [[cirq.CNOT(qubits[0], qubits[3])]], [[]], lookahead_radius=8, tag_inserted_swaps=True)
    first_swap = cirq.SWAP(qubits[0], qubits[1]).with_tags(cirq.RoutingSwapTag())
    fallback_swap = cirq.SWAP(qubits[1], qubits[2]).with_tags(cirq.RoutingSwapTag())
    assert routed == [[first_swap, fallback_swap, cirq.CNOT(qubits[2], qubits[3])]]
    assert inserted == {first_swap, fallback_swap}
    assert single.call_count == 2
    pair.assert_not_called()
    brute.assert_called_once()
    np.testing.assert_array_equal(mm.logical_to_physical, [2, 0, 1, 3])
    np.testing.assert_array_equal(mm.physical_to_logical, [1, 2, 0, 3])
    for op in routed[0]:
        assert graph.has_edge(*op.qubits)

def test_qsc_r2_empty_circuit_and_three_qubit_gate_boundary_s1_15():
    qubits = tuple(cirq.LineQubit.range(3))
    router = RouteCQC(nx.path_graph(qubits))
    empty = cirq.Circuit()
    assert router.route_circuit(empty) == (cirq.Circuit(), {}, {})
    assert router(empty) == cirq.Circuit()
    assert RouteCQC._get_one_and_two_qubit_ops_as_timesteps(empty) == ([], [])
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(cirq.Circuit(cirq.CCNOT(*qubits)))

# === Segment 2 ===
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def _qsc_r2_complex_unitary_s2(seed=42):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _qsc_r2_assert_unitary_equivalent_s2(actual, expected):
    """Check physical equivalence without fixing a circuit's global phase."""
    assert actual.shape == expected.shape
    d = expected.shape[0]
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / d, 1.0, rtol=1e-06, atol=1e-07)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    observables = [np.kron(y, np.eye(d // 2)), np.kron(np.eye(d // 2), y), np.kron(np.kron(y, y), np.eye(d // 4)), np.kron(x, np.eye(d // 2))]
    for p in observables:
        actual_heisenberg = actual.conj().T @ p @ actual
        expected_heisenberg = expected.conj().T @ p @ expected
        for q in observables:
            np.testing.assert_allclose(np.real(np.trace(actual_heisenberg @ q)) / d, np.real(np.trace(expected_heisenberg @ q)) / d, rtol=1e-06, atol=1e-07)

def _qsc_r2_assert_routing_equivalent_s2(original, routed, initial_mapping, final_mapping, graph):
    """Independently translate physical matrix indices to logical indices."""
    logical = sorted(original.all_qubits())
    physical = sorted(initial_mapping.values())
    n = len(logical)
    assert set(initial_mapping) == set(logical)
    assert len(physical) == n
    assert len(set(physical)) == n
    assert set(physical).issubset(graph.nodes)
    assert set(final_mapping) == set(physical)
    assert set(final_mapping.values()) == set(physical)
    undirected = graph.to_undirected()
    for op in routed.all_operations():
        assert set(op.qubits).issubset(physical)
        if len(op.qubits) == 2:
            assert undirected.has_edge(*op.qubits)
    physical_positions = {q: i for i, q in enumerate(physical)}

    def encode_logical_basis(placement):
        indices = []
        for basis in range(1 << n):
            physical_basis = 0
            for logical_position, physical_qubit in enumerate(placement):
                bit = basis >> n - 1 - logical_position & 1
                physical_position = physical_positions[physical_qubit]
                physical_basis |= bit << n - 1 - physical_position
            indices.append(physical_basis)
        return indices
    input_indices = encode_logical_basis([initial_mapping[q] for q in logical])
    output_indices = encode_logical_basis([final_mapping[initial_mapping[q]] for q in logical])
    physical_unitary = routed.unitary(qubit_order=physical)
    logical_unitary = physical_unitary[np.ix_(output_indices, input_indices)]
    reference_unitary = original.unitary(qubit_order=logical)
    _qsc_r2_assert_unitary_equivalent_s2(logical_unitary, reference_unitary)

def _qsc_r2_routing_example_s2():
    logical = tuple((cirq.NamedQubit(f'logical_{i}') for i in range(3)))
    physical = tuple(cirq.LineQubit.range(3))
    graph = nx.path_graph(physical)
    initial = {logical[0]: physical[2], logical[1]: physical[0], logical[2]: physical[1]}
    circuit = cirq.Circuit(cirq.Moment([cirq.rz(0.37)(logical[0]), cirq.ry(0.73)(logical[1]), cirq.rx(0.19)(logical[2])]), cirq.Moment([cirq.MatrixGate(_qsc_r2_complex_unitary_s2()).on(logical[0], logical[1])]), cirq.Moment([cirq.CNOT(logical[1], logical[2])]), cirq.Moment([cirq.Z(logical[0]) ** 0.23]), cirq.Moment([cirq.CZ(logical[0], logical[2]) ** 0.31]))
    return (circuit, graph, initial)

def test_qsc_r2_deep_context_unrolls_repeated_three_qubit_circuit_op_s2_1():
    inner, graph, requested_initial = _qsc_r2_routing_example_s2()
    nested = cirq.Circuit(cirq.CircuitOperation(cirq.FrozenCircuit(inner)).repeat(2))
    router = RouteCQC(graph)
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(nested, initial_mapper=cirq.HardCodedInitialMapper(requested_initial))
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(nested, initial_mapper=cirq.HardCodedInitialMapper(requested_initial), context=cirq.TransformerContext(deep=True), tag_inserted_swaps=True)
    unrolled = cirq.unroll_circuit_op(nested, deep=True, tags_to_check=None)
    unrolled_ops = tuple(unrolled.all_operations())
    assert len(unrolled_ops) == 2 * len(tuple(inner.all_operations()))
    assert all((1 <= len(op.qubits) <= 2 for op in unrolled_ops))
    assert not any((isinstance(op.untagged, cirq.CircuitOperation) for op in unrolled_ops))
    routed, initial, final = router.route_circuit(unrolled, initial_mapper=cirq.HardCodedInitialMapper(requested_initial), context=cirq.TransformerContext(deep=True), tag_inserted_swaps=True)
    assert initial == requested_initial
    assert not any((isinstance(op.untagged, cirq.CircuitOperation) for op in routed.all_operations()))
    assert all((1 <= len(op.qubits) <= 2 for op in routed.all_operations()))
    _qsc_r2_assert_routing_equivalent_s2(nested, routed, initial, final, graph)
