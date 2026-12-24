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

# === Segment 2 ===
import itertools
from unittest.mock import Mock
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def test_qsc_r1_disjoint_pair_combinations_match_exact_oracle_s2_1():
    pairs = [(0, 1), (2, 3), (4, 0), (5, 6)]
    expected = [(pairs[0], pairs[1]), (pairs[0], pairs[3]), (pairs[1], pairs[2]), (pairs[1], pairs[3]), (pairs[2], pairs[3])]
    assert _disjoint_nc2_combinations(pairs) == expected
    assert _disjoint_nc2_combinations([(0, 1), (2, 1)]) == []
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []
    oracle = [pair for pair in itertools.combinations(pairs, 2) if set(pair[0]).isdisjoint(pair[1])]
    assert _disjoint_nc2_combinations(pairs) == oracle

def test_qsc_r1_extracts_single_and_two_qubit_operations_by_timestep_s2_2():
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.X(q0), cirq.CZ(q1, q2)]), cirq.Moment([cirq.CNOT(q0, q1), cirq.Y(q2)]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_qubit_ops) == 2
    assert len(single_qubit_ops) == 2
    assert set(two_qubit_ops[0]) == {cirq.CZ(q1, q2)}
    assert set(two_qubit_ops[1]) == {cirq.CNOT(q0, q1)}
    assert set(single_qubit_ops[0]) == {cirq.X(q0)}
    assert set(single_qubit_ops[1]) == {cirq.Y(q2)}

def test_qsc_r1_routing_preserves_phase_rich_unitary_and_mapping_semantics_s2_3():
    logical_qubits = tuple(cirq.LineQubit.range(3))
    q0, q1, q2 = logical_qubits
    device_graph = nx.path_graph(logical_qubits)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.T(q1), cirq.rz(0.37).on(q2), cirq.CNOT(q0, q2), cirq.YPowGate(exponent=0.29).on(q0))
    fixed_mapping = dict(zip(logical_qubits, logical_qubits))
    initial_mapper = Mock()
    initial_mapper.initial_mapping.side_effect = lambda _: dict(fixed_mapping)
    routed, initial_mapping, final_mapping = router.route_circuit(circuit, initial_mapper=initial_mapper, tag_inserted_swaps=True)
    physical_qubits = tuple(sorted(device_graph.nodes()))
    assert set(initial_mapping) == set(logical_qubits)
    assert set(initial_mapping.values()) == set(physical_qubits)
    assert set(final_mapping) == set(logical_qubits)
    assert set(final_mapping.values()) == set(physical_qubits)
    assert initial_mapping == fixed_mapping
    routed_ops = list(routed.all_operations())
    assert routed_ops
    for op in routed_ops:
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b) or device_graph.has_edge(b, a)
    tagged_swaps = [op for op in routed_ops if isinstance(op.gate, cirq.SwapPowGate) and any((isinstance(tag, cirq.ops.RoutingSwapTag) for tag in op.tags))]
    assert tagged_swaps
    input_unitary = circuit.unitary(qubit_order=logical_qubits)
    routed_unitary = routed.unitary(qubit_order=physical_qubits)
    assert input_unitary.shape == (8, 8)
    assert routed_unitary.shape == (8, 8)
    for input_index in range(2 ** len(logical_qubits)):
        logical_input_bits = [input_index >> len(logical_qubits) - 1 - i & 1 for i in range(len(logical_qubits))]
        physical_input_bits = [0] * len(physical_qubits)
        for i, logical_qid in enumerate(logical_qubits):
            physical_index = physical_qubits.index(initial_mapping[logical_qid])
            physical_input_bits[physical_index] = logical_input_bits[i]
        physical_input_index = sum((bit << len(physical_qubits) - 1 - i for i, bit in enumerate(physical_input_bits)))
        routed_output = routed_unitary[:, physical_input_index]
        logical_output = np.empty(2 ** len(logical_qubits), dtype=complex)
        for logical_output_index in range(2 ** len(logical_qubits)):
            logical_output_bits = [logical_output_index >> len(logical_qubits) - 1 - i & 1 for i in range(len(logical_qubits))]
            physical_output_bits = [0] * len(physical_qubits)
            for i, logical_qid in enumerate(logical_qubits):
                physical_index = physical_qubits.index(final_mapping[logical_qid])
                physical_output_bits[physical_index] = logical_output_bits[i]
            physical_output_index = sum((bit << len(physical_qubits) - 1 - i for i, bit in enumerate(physical_output_bits)))
            logical_output[logical_output_index] = routed_output[physical_output_index]
        np.testing.assert_allclose(logical_output, input_unitary[:, input_index], rtol=1e-06, atol=1e-07)
    called_circuit = router(circuit, initial_mapper=initial_mapper, tag_inserted_swaps=True)
    np.testing.assert_allclose(called_circuit.unitary(qubit_order=physical_qubits), routed_unitary, rtol=1e-06, atol=1e-07)

def test_qsc_r1_directional_swap_decomposition_is_exact_and_respects_orientation_s2_4():
    q0, q1 = cirq.LineQubit.range(2)
    tagged_swap = cirq.SWAP(q0, q1).with_tags('routing-marker')
    source = cirq.Circuit(tagged_swap)
    for direction in ((q0, q1), (q1, q0)):
        graph = nx.DiGraph()
        graph.add_nodes_from((q0, q1))
        graph.add_edge(*direction)
        router = RouteCQC(graph)
        decomposed = router._replace_swaps_with_directional_decomposition(source, {tagged_swap})
        operations = list(decomposed.all_operations())
        assert len(operations) == 7
        cnot_ops = [op for op in operations if isinstance(op.gate, cirq.CNotPowGate)]
        h_ops = [op for op in operations if op.gate == cirq.H]
        assert len(cnot_ops) == 3
        assert len(h_ops) == 4
        assert all((op.qubits == direction for op in cnot_ops))
        assert all(('routing-marker' in op.tags for op in operations))
        np.testing.assert_allclose(decomposed.unitary(qubit_order=(q0, q1)), source.unitary(qubit_order=(q0, q1)), rtol=1e-06, atol=1e-07)
        unchanged = router._replace_swaps_with_directional_decomposition(source, set())
        assert len(list(unchanged.all_operations())) == 1
        np.testing.assert_allclose(unchanged.unitary(qubit_order=(q0, q1)), source.unitary(qubit_order=(q0, q1)), rtol=1e-06, atol=1e-07)
    bidirectional_graph = nx.DiGraph()
    bidirectional_graph.add_nodes_from((q0, q1))
    bidirectional_graph.add_edges_from(((q0, q1), (q1, q0)))
    bidirectional_router = RouteCQC(bidirectional_graph)
    bidirectional_result = bidirectional_router._replace_swaps_with_directional_decomposition(source, {tagged_swap})
    bidirectional_ops = list(bidirectional_result.all_operations())
    assert len(bidirectional_ops) == 1
    assert isinstance(bidirectional_ops[0].gate, cirq.SwapPowGate)
    np.testing.assert_allclose(bidirectional_result.unitary(qubit_order=(q0, q1)), source.unitary(qubit_order=(q0, q1)), rtol=1e-06, atol=1e-07)

def test_qsc_r1_route_cqc_equality_and_repr_reflect_device_graph_s2_5():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.path_graph((q0, q1, q2))
    equivalent_graph = nx.Graph()
    equivalent_graph.add_edges_from(((q0, q1), (q1, q2)))
    different_graph = nx.Graph()
    different_graph.add_edges_from(((q0, q1), (q0, q2)))
    router = RouteCQC(graph)
    assert router == RouteCQC(equivalent_graph)
    assert router != RouteCQC(different_graph)
    assert repr(router) == f'cirq.RouteCQC(nx.Graph({dict(graph.adjacency())}))'

# === Segment 3 ===
import itertools
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_qsc_r1_measurement_timestep_contracts_and_multiqubit_gate_rejection_s3_1():
    qubits = cirq.LineQubit.range(3)
    terminal_measurement = cirq.measure(*qubits, key='terminal-readout')
    terminal_circuit = cirq.Circuit(cirq.Moment([terminal_measurement]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(terminal_circuit)
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[terminal_measurement]]
    intermediate_default_measurement = cirq.measure(*qubits)
    intermediate_default_circuit = cirq.Circuit(cirq.Moment([intermediate_default_measurement]), cirq.Moment([cirq.X(qubits[0])]))
    split_two_qubit_ops, split_single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(intermediate_default_circuit)
    assert len(split_two_qubit_ops) == len(split_single_qubit_ops)
    assert not any(split_two_qubit_ops)
    flattened_ops = [op for timestep in split_single_qubit_ops for op in timestep]
    split_measurements = [op for op in flattened_ops if cirq.is_measurement(op)]
    assert len(split_measurements) == 3
    assert all((len(op.qubits) == 1 for op in split_measurements))
    assert set(split_measurements) == {cirq.measure(q) for q in qubits}
    assert [op for op in flattened_ops if not cirq.is_measurement(op)] == [cirq.X(qubits[0])]
    assert flattened_ops.index(cirq.measure(qubits[0])) < flattened_ops.index(cirq.X(qubits[0]))
    intermediate_custom_circuit = cirq.Circuit(cirq.Moment([cirq.measure(*qubits, key='custom-readout')]), cirq.Moment([cirq.X(qubits[0])]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(intermediate_custom_circuit)
    router = RouteCQC(nx.path_graph(qubits))
    invalid_circuit = cirq.Circuit(cirq.CCX(*qubits))
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(invalid_circuit)

def test_qsc_r1_deep_context_unrolls_circuit_operations_before_routing_s3_2():
    qubits = tuple(cirq.LineQubit.range(3))
    q0, q1, q2 = qubits
    router = RouteCQC(nx.path_graph(qubits))
    inner = cirq.FrozenCircuit(cirq.X(q0), cirq.T(q1), cirq.CNOT(q0, q2))
    compound = cirq.Circuit(cirq.CircuitOperation(inner))
    error = 'Input circuit must only have ops that act on 1 or 2 qubits'
    with pytest.raises(ValueError, match=error):
        router.route_circuit(compound, context=cirq.TransformerContext(deep=False))
    with pytest.raises(ValueError, match=error):
        router.route_circuit(compound, context=cirq.TransformerContext(deep=True))
    tagged_compound = cirq.Circuit(cirq.CircuitOperation(inner).with_tags('<mapped_circuit_op>'))
    with pytest.raises(ValueError, match=error):
        router.route_circuit(tagged_compound, context=cirq.TransformerContext(deep=False))
    routed, initial_mapping, final_mapping = router.route_circuit(tagged_compound, context=cirq.TransformerContext(deep=True))
    assert set(initial_mapping) == set(qubits)
    assert set(initial_mapping.values()) == set(qubits)
    assert set(final_mapping) == set(initial_mapping.values())
    assert set(final_mapping.values()) == set(initial_mapping.values())
    assert routed.all_qubits() == set(qubits)
    for op in routed.all_operations():
        assert not isinstance(op.untagged, cirq.CircuitOperation)
        assert 1 <= cirq.num_qubits(op) <= 2
        if len(op.qubits) == 2:
            assert router.device_graph.has_edge(*op.qubits)
    physical_order = tuple((initial_mapping[q] for q in qubits))
    output_axes = [physical_order.index(final_mapping[p]) for p in physical_order]
    unitary = routed.unitary(qubit_order=physical_order)
    unitary = unitary.reshape((2,) * 6).transpose(output_axes + [3, 4, 5]).reshape(8, 8)
    reference = inner.unitary(qubit_order=qubits)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ unitary)) / 8, 1.0, rtol=1e-06, atol=1e-07)
    identity = np.eye(2, dtype=complex)
    observables = []
    for index in range(3):
        for pauli in (cirq.X, cirq.Y, cirq.Z):
            factors = [identity] * 3
            factors[index] = cirq.unitary(pauli)
            observables.append(np.kron(np.kron(factors[0], factors[1]), factors[2]))
    for p in observables:
        actual_heisenberg = unitary.conj().T @ p @ unitary
        expected_heisenberg = reference.conj().T @ p @ reference
        for q in observables:
            np.testing.assert_allclose(np.real(np.trace(actual_heisenberg @ q)) / 8, np.real(np.trace(expected_heisenberg @ q)) / 8, rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjacent_circuit_routes_without_changing_its_exact_unitary_s3_3():
    q0, q1 = cirq.LineQubit.range(2)
    router = RouteCQC(nx.Graph([(q0, q1)]))
    circuit = cirq.Circuit(cirq.T(q0), cirq.CNOT(q0, q1), cirq.rz(0.73).on(q1))
    routed, initial_mapping, final_mapping = router.route_circuit(circuit)
    assert set(initial_mapping) == {q0, q1}
    assert set(initial_mapping.values()) == {q0, q1}
    assert final_mapping == {q0: q0, q1: q1}
    assert not any((isinstance(op.gate, cirq.SwapPowGate) for op in routed.all_operations()))
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            assert router.device_graph.has_edge(*op.qubits)
    physical_order = (initial_mapping[q0], initial_mapping[q1])
    unitary = routed.unitary(qubit_order=physical_order)
    reference = circuit.unitary(qubit_order=(q0, q1))
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ unitary)) / 4, 1.0, rtol=1e-06, atol=1e-07)
    single_qubit_paulis = [np.eye(2, dtype=complex), cirq.unitary(cirq.X), cirq.unitary(cirq.Y), cirq.unitary(cirq.Z)]
    paulis = [np.kron(a, b) for a, b in itertools.product(single_qubit_paulis, repeat=2)]
    for p in paulis:
        actual_heisenberg = unitary.conj().T @ p @ unitary
        expected_heisenberg = reference.conj().T @ p @ reference
        for q in paulis:
            np.testing.assert_allclose(np.real(np.trace(actual_heisenberg @ q)) / 4, np.real(np.trace(expected_heisenberg @ q)) / 4, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import itertools
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations, mapping_manager

def test_qsc_r2_lookahead_breaks_distance_tie_without_mutating_manager_s4_1():
    q = cirq.LineQubit.range(3)
    mm = mapping_manager.MappingManager(nx.path_graph(q), {x: x for x in q})
    a, b, c = [mm.logical_qid_to_int[x] for x in q]
    left, right = (((a, b),), ((b, c),))
    workloads = [[(a, c)], [(a, b)]]
    before = np.array(mm.logical_to_physical, copy=True)
    assert RouteCQC._cost(mm, left, workloads[0]) == (1, 1)
    assert RouteCQC._cost(mm, right, workloads[0]) == (1, 1)
    assert RouteCQC._cost(mm, left, workloads[1]) == (1, 1)
    assert RouteCQC._cost(mm, right, workloads[1]) == (2, 2)
    assert RouteCQC._choose_optimal_swap(mm, workloads, 0, 1, [right, left]) is None
    assert RouteCQC._choose_optimal_swap(mm, workloads, 0, 2, [right, left]) == left
    assert RouteCQC._choose_optimal_swap(mm, workloads, 0, 8, [right, left]) == left
    assert RouteCQC._choose_optimal_swap(mm, workloads, 0, 1, [left]) == left
    assert RouteCQC._choose_optimal_swap(mm, workloads[:1], 0, 2, [right, left]) == right
    np.testing.assert_array_equal(mm.logical_to_physical, before)

@pytest.mark.parametrize('tag_swaps', [False, True])
@pytest.mark.parametrize('force_fallback', [False, True])
def test_qsc_r2_routing_preserves_complex_unitary_and_mapping_s4_2(monkeypatch, tag_swaps, force_fallback):
    logical = cirq.NamedQubit.range(3, prefix='logical')
    physical = cirq.LineQubit.range(3)
    graph = nx.path_graph(physical)
    initial = dict(zip(logical, physical))
    mapper = cirq.HardCodedInitialMapper(initial)
    router = RouteCQC(graph)
    if force_fallback:
        monkeypatch.setattr(RouteCQC, '_choose_single_swap', lambda *args, **kwargs: None)
        monkeypatch.setattr(RouteCQC, '_choose_pair_of_swaps', lambda *args, **kwargs: None)
    rng = np.random.default_rng(42)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    unitary, r = np.linalg.qr(z)
    unitary = unitary * (np.diag(r) / np.abs(np.diag(r)))
    a, b, c = logical
    circuit = cirq.Circuit(cirq.ry(0.37)(a), cirq.rz(0.73)(b), cirq.rx(-0.29)(c), cirq.MatrixGate(unitary)(a, c), cirq.CNOT(c, b), cirq.ZPowGate(exponent=0.23)(a), cirq.CZPowGate(exponent=0.41)(a, b), cirq.YPowGate(exponent=-0.19)(c), cirq.CNOT(b, a))
    routed, returned_initial, final = router.route_circuit(circuit, initial_mapper=mapper, tag_inserted_swaps=tag_swaps)
    assert returned_initial == initial
    assert set(final) == set(physical)
    assert set(final.values()) == set(physical)
    assert all((len(op.qubits) != 2 or graph.has_edge(*op.qubits) for op in routed.all_operations()))
    swap_ops = [op for op in routed.all_operations() if op.gate == cirq.SWAP]
    assert len(swap_ops) >= 1
    for op in swap_ops:
        assert (cirq.RoutingSwapTag() in op.tags) == tag_swaps
    reference = circuit.unitary(qubit_order=logical)
    actual = routed.unitary(qubit_order=physical)
    input_indices, output_indices = ([], [])
    for index in range(8):
        bits = [index >> 2 - j & 1 for j in range(3)]
        input_bits = {initial[q]: bit for q, bit in zip(logical, bits)}
        output_bits = {final[initial[q]]: bit for q, bit in zip(logical, bits)}
        input_indices.append(sum((input_bits[q] << 2 - j for j, q in enumerate(physical))))
        output_indices.append(sum((output_bits[q] << 2 - j for j, q in enumerate(physical))))
    aligned = actual[np.ix_(output_indices, input_indices)]
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ aligned)) / 8, 1, rtol=1e-06, atol=1e-07)
    p = np.kron(np.kron(cirq.unitary(cirq.Y), np.eye(2)), cirq.unitary(cirq.X))
    q = np.kron(np.kron(cirq.unitary(cirq.Z), cirq.unitary(cirq.Y)), np.eye(2))
    np.testing.assert_allclose(np.trace(aligned.conj().T @ p @ aligned @ q).real / 8, np.trace(reference.conj().T @ p @ reference @ q).real / 8, rtol=1e-06, atol=1e-07)
    called = router(circuit, initial_mapper=mapper, tag_inserted_swaps=tag_swaps)
    assert called == routed

@pytest.mark.parametrize('orientation', ['forward', 'reverse', 'both', 'neither'])
def test_qsc_r2_directional_swap_decomposition_has_correct_action_and_tags_s4_3(orientation):
    a, b = cirq.LineQubit.range(2)
    graph = nx.DiGraph()
    graph.add_nodes_from([a, b])
    if orientation in ('forward', 'both'):
        graph.add_edge(a, b)
    if orientation in ('reverse', 'both'):
        graph.add_edge(b, a)
    router = RouteCQC(graph)
    inserted = cirq.SWAP(a, b).with_tags('inserted', cirq.RoutingSwapTag())
    original_swap = cirq.SWAP(a, b).with_tags('original')
    circuit = cirq.Circuit(cirq.ry(0.37)(a), cirq.rz(0.73)(b), inserted, cirq.CZPowGate(exponent=0.29)(a, b), original_swap)
    result = router._replace_swaps_with_directional_decomposition(circuit, {inserted})
    operations = list(result.all_operations())
    assert original_swap in operations
    replacement = [op for op in operations if 'inserted' in op.tags]
    if orientation in ('forward', 'reverse'):
        assert len(replacement) == 7
        assert all((op.tags == inserted.tags for op in replacement))
        cnots = [op for op in replacement if op.gate == cirq.CNOT]
        expected_qubits = (a, b) if orientation == 'forward' else (b, a)
        assert len(cnots) == 3
        assert all((op.qubits == expected_qubits for op in cnots))
        assert sum((op.gate == cirq.H for op in replacement)) == 4
        assert inserted not in operations
    else:
        assert replacement == [inserted]
    reference = circuit.unitary(qubit_order=[a, b])
    actual = result.unitary(qubit_order=[a, b])
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 4, 1, rtol=1e-06, atol=1e-07)
    p = np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.Z))
    np.testing.assert_allclose(actual.conj().T @ p @ actual, reference.conj().T @ p @ reference, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measurement_timestep_keys_and_terminal_preservation_s4_4():
    q = cirq.LineQubit.range(3)
    intermediate = cirq.measure(*q)
    after = cirq.rz(0.37)(q[0])
    circuit = cirq.Circuit(cirq.Moment([intermediate]), cirq.Moment([after]))
    two, singles = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert all((not timestep for timestep in two))
    flattened = list(itertools.chain.from_iterable(singles))
    assert flattened == [cirq.measure(x) for x in q] + [after]
    assert {cirq.measurement_key_name(op) for op in flattened[:-1]} == {str(x) for x in q}
    terminal = cirq.measure(*q, key='joint_result', invert_mask=(True, False, True))
    circuit = cirq.Circuit(cirq.Moment([after]), cirq.Moment([terminal]))
    two, singles = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert all((not timestep for timestep in two))
    assert list(itertools.chain.from_iterable(singles)) == [after, terminal]
    invalid = cirq.Circuit(cirq.Moment([cirq.measure(*q, key='joint_result')]), cirq.Moment([after]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(invalid)

def test_qsc_r2_disjoint_combinations_preserve_order_and_duplicate_multiplicity_s4_5():
    pairs = [(np.int64(0), np.int64(1)), (np.int64(2), np.int64(1)), (np.int64(2), np.int64(3)), (np.int64(0), np.int64(1))]
    assert _disjoint_nc2_combinations(pairs) == [(pairs[0], pairs[2]), (pairs[2], pairs[3])]
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations(pairs[:1]) == []
    assert _disjoint_nc2_combinations(pairs[:2]) == []

# === Segment 5 ===
import itertools
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, mapping_manager

@pytest.mark.parametrize('directed', [False, True])
def test_qsc_r2_cost_matches_independent_graph_oracle_and_restores_mapping_s5_1(directed):
    logical = cirq.NamedQubit.range(3, prefix='logical')
    physical = cirq.LineQubit.range(3)
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(physical)
    graph.add_edges_from([(physical[0], physical[1]), (physical[2], physical[1])])
    initial = dict(zip(logical, [physical[2], physical[0], physical[1]]))
    mm = mapping_manager.MappingManager(graph, initial)
    undirected = graph.to_undirected()
    ids = [mm.logical_qid_to_int[q] for q in logical]
    workloads = [[], [(ids[0], ids[1])], [(ids[0], ids[1]), (ids[1], ids[2]), (ids[0], ids[2])], [(ids[0], ids[1]), (ids[0], ids[1]), (ids[1], ids[2])]]
    before_l2p = np.array(mm.logical_to_physical, copy=True)
    before_p2l = np.array(mm.physical_to_logical, copy=True)
    for swap in itertools.combinations(ids, 2):
        qa, qb = (mm.int_to_logical_qid[i] for i in swap)
        pa, pb = (initial[qa], initial[qb])
        if not undirected.has_edge(pa, pb):
            continue
        for swaps in [(), (swap,)]:
            expected_positions = dict(initial)
            for a, b in swaps:
                logical_a = mm.int_to_logical_qid[a]
                logical_b = mm.int_to_logical_qid[b]
                expected_positions[logical_a], expected_positions[logical_b] = (expected_positions[logical_b], expected_positions[logical_a])
            for workload in workloads:
                distances = [nx.shortest_path_length(undirected, expected_positions[mm.int_to_logical_qid[a]], expected_positions[mm.int_to_logical_qid[b]]) for a, b in workload]
                expected = (max(distances, default=0), sum(distances))
                assert RouteCQC._cost(mm, swaps, workload) == expected
                np.testing.assert_array_equal(mm.logical_to_physical, before_l2p)
                np.testing.assert_array_equal(mm.physical_to_logical, before_p2l)

def test_qsc_r2_deep_context_preserves_two_qubit_circuit_contract_s5_2():
    q = cirq.LineQubit.range(3)
    inner = cirq.FrozenCircuit(cirq.ry(0.37)(q[0]), cirq.CNOT(q[0], q[1]), cirq.rz(0.73)(q[1]), cirq.CNOT(q[1], q[2]))
    nested = cirq.Circuit(cirq.CircuitOperation(inner))
    router = RouteCQC(nx.path_graph(q))
    mapper = cirq.HardCodedInitialMapper({x: x for x in q})
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(nested, initial_mapper=mapper)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(nested, initial_mapper=mapper, context=cirq.TransformerContext(deep=True))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(cirq.Circuit(cirq.TOFFOLI(*q)), initial_mapper=mapper)
    routed, initial, final = router.route_circuit(cirq.Circuit(inner), initial_mapper=mapper, context=cirq.TransformerContext(deep=True))
    assert initial == final == {x: x for x in q}
    assert all((len(op.qubits) <= 2 for op in routed.all_operations()))
    reference = cirq.Circuit(inner).unitary(qubit_order=q)
    actual = routed.unitary(qubit_order=q)
    d = actual.shape[0]
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / d, 1.0, rtol=1e-06, atol=1e-07)
    p = np.kron(np.kron(cirq.unitary(cirq.Y), np.eye(2)), cirq.unitary(cirq.Z))
    q_pauli = np.kron(np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y)), np.eye(2))
    reference_transfer = np.real(np.trace(reference.conj().T @ p @ reference @ q_pauli)) / d
    actual_transfer = np.real(np.trace(actual.conj().T @ p @ actual @ q_pauli)) / d
    np.testing.assert_allclose(actual_transfer, reference_transfer, rtol=1e-06, atol=1e-07)
