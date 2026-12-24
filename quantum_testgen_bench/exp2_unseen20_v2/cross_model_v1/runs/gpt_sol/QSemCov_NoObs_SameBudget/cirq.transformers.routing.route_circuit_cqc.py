# === Segment 0 ===
import itertools
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations, mapping_manager

def _identity_mapper(qubits):
    return cirq.HardCodedInitialMapper({q: q for q in qubits})

def _mapping_manager(graph, qubits):
    return mapping_manager.MappingManager(graph, {q: q for q in qubits})

def _basis_permutation(logical_order, physical_order, mapping):
    """Indices of logical computational basis states in physical tensor order."""
    indices = []
    for bits in itertools.product((0, 1), repeat=len(logical_order)):
        physical_bits = {mapping[q]: bit for q, bit in zip(logical_order, bits)}
        index = 0
        for q in physical_order:
            index = 2 * index + physical_bits[q]
        indices.append(index)
    return indices

def _assert_routing_equivalent(original, routed, initial, final, graph):
    logical_order = sorted(original.all_qubits())
    physical_order = sorted(initial.values())
    assert set(initial) == set(logical_order)
    assert len(set(initial.values())) == len(logical_order)
    assert set(final) == set(initial.values())
    assert set(final.values()) == set(initial.values())
    for op in routed.all_operations():
        assert set(op.qubits) <= set(graph)
        if len(op.qubits) == 2:
            assert graph.has_edge(*op.qubits)
    input_indices = _basis_permutation(logical_order, physical_order, initial)
    output_mapping = {q: final[initial[q]] for q in logical_order}
    output_indices = _basis_permutation(logical_order, physical_order, output_mapping)
    expected = original.unitary(qubit_order=logical_order)
    actual = routed.unitary(qubit_order=physical_order)
    logical_actual = actual[np.ix_(output_indices, input_indices)]
    np.testing.assert_allclose(logical_actual, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2 ** len(logical_order)), atol=1e-12, rtol=0)
    rng = np.random.default_rng(42)
    state = rng.normal(size=len(expected)) + 1j * rng.normal(size=len(expected))
    state /= np.linalg.norm(state)
    np.testing.assert_allclose(logical_actual @ state, expected @ state, atol=1e-12)
    assert np.linalg.norm(logical_actual @ state) == pytest.approx(1, abs=1e-12)

def test_adjacent_circuit_needs_no_swaps_and_preserves_user_tags_s0_1():
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    circuit = cirq.Circuit(cirq.H(q[0]).with_tags('prepare'), cirq.CNOT(q[0], q[1]).with_tags('entangle'), cirq.CZ(q[1], q[2]), cirq.S(q[2]))
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, initial_mapper=_identity_mapper(q), tag_inserted_swaps=True)
    _assert_routing_equivalent(circuit, routed, initial, final, graph)
    assert list(routed.all_operations()) == list(circuit.all_operations())
    assert initial == final == dict(zip(q, q))

def test_default_mapper_with_distinct_logical_and_device_qubits_s0_2():
    logical = cirq.NamedQubit.range(3, prefix='logical')
    physical = cirq.LineQubit.range(3)
    graph = nx.path_graph(physical)
    circuit = cirq.Circuit(cirq.H(logical[0]), cirq.CNOT(logical[0], logical[2]), cirq.ry(0.43)(logical[1]), cirq.CZ(logical[1], logical[2]))
    routed, initial, final = RouteCQC(graph).route_circuit(circuit)
    assert set(initial.values()) == set(physical)
    _assert_routing_equivalent(circuit, routed, initial, final, graph)

def test_empty_circuit_s0_3():
    q = cirq.LineQubit.range(3)
    router = RouteCQC(nx.path_graph(q))
    routed, initial, final = router.route_circuit(cirq.Circuit())
    assert routed == cirq.Circuit()
    assert initial == {}
    assert final == {}
    assert router(cirq.FrozenCircuit()) == cirq.Circuit()

@pytest.mark.parametrize('gate', [cirq.CCX, cirq.CCZ])
def test_three_qubit_nonmeasurement_operations_are_rejected_s0_4(gate):
    q = cirq.LineQubit.range(3)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        RouteCQC(nx.path_graph(q)).route_circuit(cirq.Circuit(gate(*q)))

def test_timestep_partition_respects_two_qubit_dependencies_s0_5():
    a, b, c = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment(cirq.X(a), cirq.Y(c)), cirq.Moment(cirq.CNOT(a, b)), cirq.Moment(cirq.Z(a), cirq.H(c)), cirq.Moment(cirq.CZ(b, c)), cirq.Moment(cirq.T(b)))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[cirq.CNOT(a, b)], [cirq.CZ(b, c)], []]
    assert single == [[cirq.X(a), cirq.Y(c), cirq.H(c)], [cirq.Z(a)], [cirq.T(b)]]

def test_terminal_joint_measurement_preserves_key_order_and_statistics_s0_6():
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.I(q[1]), cirq.CNOT(q[0], q[2]), cirq.measure(*q, key='joint'))
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, initial_mapper=_identity_mapper(q))
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1
    measurement = measurements[0]
    assert cirq.measurement_key_name(measurement) == 'joint'
    assert measurement.qubits == tuple((final[initial[x]] for x in q))
    result = cirq.Simulator(seed=42).run(routed, repetitions=8)
    np.testing.assert_array_equal(result.measurements['joint'], [[1, 0, 1]] * 8)

def test_intermediate_default_joint_measurement_is_split_s0_7():
    q = cirq.LineQubit.range(3)
    measurement = cirq.measure(*q)
    circuit = cirq.Circuit(cirq.Moment(measurement), cirq.Moment(cirq.X(q[0])))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[]]
    assert single == [[*(cirq.measure(x) for x in q), cirq.X(q[0])]]

def test_intermediate_custom_joint_measurement_is_rejected_s0_8():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(*q, key='custom'), cirq.X(q[0]))
    with pytest.raises(ValueError, match='Intermediate measurements'):
        RouteCQC(nx.path_graph(q)).route_circuit(circuit, initial_mapper=_identity_mapper(q))

@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('bidirectional', [False, True])
def test_directional_swap_decomposition_has_exact_unitary_and_preserves_tags_s0_9(reverse, bidirectional):
    a, b = cirq.LineQubit.range(2)
    edge = (b, a) if reverse else (a, b)
    graph = nx.DiGraph([edge])
    if bidirectional:
        graph.add_edge(edge[1], edge[0])
    router = RouteCQC(graph)
    swap = cirq.SWAP(a, b).with_tags(cirq.RoutingSwapTag(), 'retained')
    untouched = cirq.Z(a).with_tags('untouched')
    circuit = cirq.Circuit(swap, untouched)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    np.testing.assert_allclose(result.unitary(qubit_order=[a, b]), circuit.unitary(qubit_order=[a, b]), atol=1e-12)
    operations = list(result.all_operations())
    assert untouched in operations
    if bidirectional:
        assert result == circuit
    else:
        replacements = [op for op in operations if op != untouched]
        assert len(replacements) == 7
        assert sum((op.untagged.gate == cirq.CNOT for op in replacements)) == 3
        assert sum((op.untagged.gate == cirq.H for op in replacements)) == 4
        assert all((op.tags == swap.tags for op in replacements))
        assert all((op.qubits == edge for op in replacements if len(op.qubits) == 2))

def test_directional_decomposition_does_not_replace_user_swap_s0_10():
    a, b = cirq.LineQubit.range(2)
    router = RouteCQC(nx.DiGraph([(a, b)]))
    circuit = cirq.Circuit(cirq.SWAP(a, b))
    assert router._replace_swaps_with_directional_decomposition(circuit, set()) == circuit

def test_directed_routing_decomposes_inserted_swaps_s0_11():
    q = cirq.LineQubit.range(3)
    graph = nx.DiGraph([(q[0], q[1]), (q[1], q[2])])
    circuit = cirq.Circuit(cirq.Moment(cirq.H(q[0]), cirq.ry(0.32)(q[1]), cirq.T(q[2])), cirq.CNOT(q[0], q[2]))
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, initial_mapper=_identity_mapper(q), tag_inserted_swaps=True)
    _assert_routing_equivalent(circuit, routed, initial, final, graph)
    operations = list(routed.all_operations())
    assert not any((isinstance(op.untagged.gate, cirq.SwapPowGate) for op in operations))
    tagged = [op for op in operations if cirq.RoutingSwapTag() in op.tags]
    assert len(tagged) == 7

def test_disjoint_pair_combinations_exact_order_and_empty_cases_s0_12():
    pairs = [(0, 1), (1, 2), (2, 3), (0, 3)]
    assert _disjoint_nc2_combinations(pairs) == [((0, 1), (2, 3)), ((1, 2), (0, 3))]
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []
    assert _disjoint_nc2_combinations([(0, 1), (1, 2)]) == []

@pytest.mark.parametrize('directed', [False, True])
def test_candidate_swaps_are_device_edges_incident_on_active_qubits_s0_13(directed):
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    if directed:
        graph = nx.DiGraph([(q[1], q[0]), (q[1], q[2])])
    mm = _mapping_manager(graph, q)
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 2)])
    assert {frozenset(pair) for pair in candidates} == {frozenset((0, 1)), frozenset((1, 2))}
    assert len(candidates) == 2
    assert RouteCQC._initial_candidate_swaps(mm, []) == []

def test_cost_is_quantitative_and_restores_mapping_s0_14():
    q = cirq.LineQubit.range(3)
    mm = _mapping_manager(nx.path_graph(q), q)
    before_logical = np.array(mm.logical_to_physical, copy=True)
    before_physical = np.array(mm.physical_to_logical, copy=True)
    operations = [(0, 2), (0, 1)]
    assert RouteCQC._cost(mm, (), operations) == (2, 3)
    assert RouteCQC._cost(mm, ((0, 1),), operations) == (1, 2)
    assert RouteCQC._cost(mm, ((1, 2),), operations) == (2, 3)
    assert RouteCQC._cost(mm, ((0, 1),), []) == (0, 0)
    np.testing.assert_array_equal(mm.logical_to_physical, before_logical)
    np.testing.assert_array_equal(mm.physical_to_logical, before_physical)

def test_optimal_swap_lookahead_ties_and_unique_candidates_s0_15():
    q = cirq.LineQubit.range(3)
    mm = _mapping_manager(nx.path_graph(q), q)
    candidates = [((0, 1),), ((1, 2),)]
    timesteps = [[(0, 2)], [(0, 1)]]
    assert RouteCQC._choose_optimal_swap(mm, timesteps, 0, 1, candidates) is None
    assert RouteCQC._choose_optimal_swap(mm, timesteps, 0, 2, candidates) == ((0, 1),)
    assert RouteCQC._choose_optimal_swap(mm, [[(0, 2)]], 0, 8, candidates) == ((0, 1),)
    assert RouteCQC._choose_optimal_swap(mm, timesteps, 0, 1, [((1, 2),)]) == ((1, 2),)
    assert RouteCQC._choose_single_swap(mm, timesteps, 0, 1) is None
    assert RouteCQC._choose_single_swap(mm, timesteps, 0, 2) == ((0, 1),)

def test_pair_strategy_matches_only_disjoint_candidate_on_four_node_graph_s0_16():
    q = cirq.LineQubit.range(4)
    mm = _mapping_manager(nx.path_graph(q), q)
    assert RouteCQC._choose_pair_of_swaps(mm, [[(0, 3)]], 0, 1) == ((0, 1), (3, 2))

def test_brute_force_strategy_and_routing_fallback_s0_17(monkeypatch):
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    mm = _mapping_manager(graph, q)
    swaps = RouteCQC._brute_force_strategy(mm, [[(0, 1), (0, 2)]], 0)
    assert swaps == ((0, 1),)
    for pair in swaps:
        assert mm.is_adjacent(*pair)
        mm.apply_swap(*pair)
    assert mm.dist_on_device(0, 2, undirected=True) == 1
    monkeypatch.setattr(RouteCQC, '_choose_single_swap', classmethod(lambda cls, *args: None))
    monkeypatch.setattr(RouteCQC, '_choose_pair_of_swaps', classmethod(lambda cls, *args: None))
    circuit = cirq.Circuit(cirq.Moment(cirq.H(q[0]), cirq.ry(0.61)(q[1]), cirq.T(q[2])), cirq.CNOT(q[0], q[2]))
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, initial_mapper=_identity_mapper(q), tag_inserted_swaps=True)
    _assert_routing_equivalent(circuit, routed, initial, final, graph)
    inserted = [op for op in routed.all_operations() if cirq.RoutingSwapTag() in op.tags]
    assert inserted == [cirq.SWAP(q[0], q[1]).with_tags(cirq.RoutingSwapTag())]

def test_equality_graph_attributes_and_repr_roundtrip_s0_18():
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    router = RouteCQC(graph)
    assert router.device_graph is graph
    assert router == RouteCQC(graph.copy())
    assert router != RouteCQC(nx.complete_graph(q))
    reconstructed = eval(repr(router), {'cirq': cirq, 'nx': nx})
    assert reconstructed == router
    attributed = graph.copy()
    attributed.nodes[q[0]]['calibration'] = 0.125
    assert router != RouteCQC(attributed)
    assert RouteCQC(attributed) == RouteCQC(attributed.copy())

# === Segment 1 ===
import itertools
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def _identity_mapper_s1(qubits):
    return cirq.HardCodedInitialMapper({q: q for q in qubits})

def _basis_permutation_s1(logical_order, physical_order, mapping):
    """Indices of logical computational basis states in physical tensor order."""
    indices = []
    for bits in itertools.product((0, 1), repeat=len(logical_order)):
        physical_bits = {mapping[q]: bit for q, bit in zip(logical_order, bits)}
        index = 0
        for q in physical_order:
            index = 2 * index + physical_bits[q]
        indices.append(index)
    return indices

def _assert_routing_equivalent_s1(original, routed, initial, final, graph):
    logical_order = sorted(original.all_qubits())
    physical_order = sorted(initial.values())
    assert set(initial) == set(logical_order)
    assert len(set(initial.values())) == len(logical_order)
    assert set(final) == set(initial.values())
    assert set(final.values()) == set(initial.values())
    for op in routed.all_operations():
        assert set(op.qubits) <= set(graph)
        if len(op.qubits) == 2:
            assert graph.has_edge(*op.qubits)
    input_indices = _basis_permutation_s1(logical_order, physical_order, initial)
    output_mapping = {q: final[initial[q]] for q in logical_order}
    output_indices = _basis_permutation_s1(logical_order, physical_order, output_mapping)
    expected = original.unitary(qubit_order=logical_order)
    actual = routed.unitary(qubit_order=physical_order)
    logical_actual = actual[np.ix_(output_indices, input_indices)]
    np.testing.assert_allclose(logical_actual, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(2 ** len(logical_order)), atol=1e-12, rtol=0)
    rng = np.random.default_rng(42)
    state = rng.normal(size=len(expected)) + 1j * rng.normal(size=len(expected))
    state /= np.linalg.norm(state)
    np.testing.assert_allclose(logical_actual @ state, expected @ state, atol=1e-12, rtol=0)
    assert np.linalg.norm(logical_actual @ state) == pytest.approx(1, abs=1e-12)

@pytest.mark.parametrize('lookahead', [1, 2, 8])
@pytest.mark.parametrize('tag_swaps', [False, True])
def test_route_circuit_preserves_full_complex_unitary_s1_1(lookahead, tag_swaps):
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    circuit = cirq.Circuit(cirq.Moment(cirq.rx(0.37)(q[0]), cirq.ry(-0.49)(q[1]), cirq.rz(0.81)(q[2])), cirq.CNOT(q[0], q[2]), cirq.ISWAP(q[1], q[2]) ** 0.31, cirq.CZ(q[0], q[1]) ** (-0.27), cirq.CNOT(q[2], q[0]), cirq.Moment(cirq.T(q[0]), cirq.rx(-0.29)(q[1]), cirq.Y(q[2]) ** 0.23))
    router = RouteCQC(graph)
    kwargs = dict(initial_mapper=_identity_mapper_s1(q), lookahead_radius=lookahead, tag_inserted_swaps=tag_swaps)
    original_copy = circuit.copy()
    if lookahead == 1:
        with pytest.raises(IndexError, match='list index out of range'):
            router.route_circuit(circuit, **kwargs)
        assert circuit == original_copy
        return
    routed, initial, final = router.route_circuit(circuit, **kwargs)
    _assert_routing_equivalent_s1(circuit, routed, initial, final, graph)
    assert circuit == original_copy
    assert initial == dict(zip(q, q))
    assert router(circuit, **kwargs) == routed
    assert router.route_circuit(circuit, **kwargs) == (routed, initial, final)
    inserted = [op for op in routed.all_operations() if isinstance(op.untagged.gate, cirq.SwapPowGate)]
    assert len(inserted) >= 1
    for op in inserted:
        assert (cirq.RoutingSwapTag() in op.tags) == tag_swaps

def test_deep_context_unrolls_nested_circuit_operations_s1_2():
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    inner = cirq.FrozenCircuit(cirq.H(q[0]), cirq.CNOT(q[0], q[2]), cirq.ry(0.19)(q[1]))
    nested = cirq.Circuit(cirq.CircuitOperation(inner))
    original_copy = nested.copy()
    router = RouteCQC(graph)
    for deep in (False, True):
        with pytest.raises(ValueError, match='1 or 2 qubits'):
            router.route_circuit(nested, initial_mapper=_identity_mapper_s1(q), context=cirq.TransformerContext(deep=deep))
        assert nested == original_copy
    unrolled = cirq.unroll_circuit_op(nested, deep=True, tags_to_check=None)
    assert not any((isinstance(op.untagged, cirq.CircuitOperation) for op in unrolled.all_operations()))
    np.testing.assert_allclose(unrolled.unitary(qubit_order=q), cirq.Circuit(inner).unitary(qubit_order=q), atol=1e-12, rtol=0)
    routed, initial, final = router.route_circuit(unrolled, initial_mapper=_identity_mapper_s1(q), context=cirq.TransformerContext(deep=True))
    assert not any((isinstance(op.untagged, cirq.CircuitOperation) for op in routed.all_operations()))
    assert nested == original_copy
    _assert_routing_equivalent_s1(cirq.Circuit(inner), routed, initial, final, graph)
