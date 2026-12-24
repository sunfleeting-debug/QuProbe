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
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations, mapping_manager

@pytest.mark.parametrize('directed', [False, True])
@pytest.mark.parametrize('tag_inserted_swaps', [False, True])
def test_qsc_r2_routing_complex_unitary_and_final_permutation_s2_1(directed, tag_inserted_swaps):
    q = cirq.LineQubit.range(3)
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_edges_from([(q[0], q[1]), (q[1], q[2])])
    rng = np.random.default_rng(42)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, r = np.linalg.qr(z)
    u = u * (np.diag(r) / np.abs(np.diag(r)))
    circuit = cirq.Circuit(cirq.Moment([cirq.rx(0.37)(q[0]), cirq.ry(0.73)(q[1]), cirq.T(q[2])]), cirq.Moment([cirq.MatrixGate(u)(q[0], q[2])]), cirq.Moment([cirq.CNOT(q[2], q[1]) ** 0.31]), cirq.Moment([cirq.rz(-0.41)(q[0]), cirq.rx(0.29)(q[2])]), cirq.Moment([cirq.CZ(q[0], q[2]) ** 0.23]))
    mapper = cirq.HardCodedInitialMapper(dict(zip(q, q)))
    router = RouteCQC(graph)
    routed, initial, final = router.route_circuit(circuit, initial_mapper=mapper, tag_inserted_swaps=tag_inserted_swaps)
    assert initial == dict(zip(q, q))
    assert set(final) == set(q)
    assert set(final.values()) == set(q)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert graph.has_edge(a, b) or graph.has_edge(b, a)
    reference = circuit.unitary(qubit_order=q)
    expected = np.empty_like(reference)
    for logical_row in range(8):
        bits = [logical_row >> 2 - i & 1 for i in range(3)]
        physical_bits = {final[initial[logical]]: bit for logical, bit in zip(q, bits)}
        physical_row = sum((physical_bits[wire] << 2 - i for i, wire in enumerate(q)))
        expected[physical_row, :] = reference[logical_row, :]
    actual = routed.unitary(qubit_order=q)
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 8, 1, rtol=1e-06, atol=1e-07)
    for observable, probe in [(np.kron(np.kron(cirq.unitary(cirq.Y), np.eye(2)), cirq.unitary(cirq.X)), np.kron(np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y)), np.eye(2))), (np.kron(np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.Y)), np.eye(2)), np.kron(np.kron(np.eye(2), cirq.unitary(cirq.Z)), cirq.unitary(cirq.X)))]:
        np.testing.assert_allclose(np.trace(actual.conj().T @ observable @ actual @ probe).real / 8, np.trace(expected.conj().T @ observable @ expected @ probe).real / 8, rtol=1e-06, atol=1e-07)
    if tag_inserted_swaps:
        tagged = [op for op in routed.all_operations() if cirq.RoutingSwapTag() in op.tags]
        assert tagged
        if directed:
            assert all((op.gate in (cirq.H, cirq.CNOT) for op in tagged))
        else:
            assert all((op.gate == cirq.SWAP for op in tagged))
    else:
        assert all((cirq.RoutingSwapTag() not in op.tags for op in routed.all_operations()))
    called = router(circuit, initial_mapper=mapper, tag_inserted_swaps=tag_inserted_swaps)
    assert called == routed

@pytest.mark.parametrize('orientation', ['forward', 'reverse', 'both', 'neither'])
def test_qsc_r2_directional_swap_decomposition_exact_structure_and_action_s2_2(orientation):
    a, b = cirq.LineQubit.range(2)
    graph = nx.DiGraph()
    graph.add_nodes_from([a, b])
    if orientation in ('forward', 'both'):
        graph.add_edge(a, b)
    if orientation in ('reverse', 'both'):
        graph.add_edge(b, a)
    selected = cirq.SWAP(a, b).with_tags('selected', cirq.RoutingSwapTag())
    untouched = cirq.SWAP(a, b).with_tags('user-swap')
    circuit = cirq.Circuit(cirq.Moment([cirq.ry(0.37)(a), cirq.rz(0.73)(b)]), cirq.Moment([selected]), cirq.Moment([cirq.CNOT(b, a) ** 0.29]), cirq.Moment([untouched]))
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {selected})
    operations = list(result.all_operations())
    assert untouched in operations
    assert cirq.CNOT(b, a) ** 0.29 in operations
    if orientation in ('forward', 'reverse'):
        ctrl, tgt = (a, b) if orientation == 'forward' else (b, a)
        replaced = [op for op in operations if 'selected' in op.tags]
        assert len(replaced) == 7
        assert all((op.tags == selected.tags for op in replaced))
        assert [op.untagged for op in replaced if len(op.qubits) == 2] == [cirq.CNOT(ctrl, tgt)] * 3
        assert sum((op.untagged == cirq.H(a) for op in replaced)) == 2
        assert sum((op.untagged == cirq.H(b) for op in replaced)) == 2
        assert selected not in operations
    else:
        assert selected in operations
        assert len(operations) == 5
    actual = result.unitary(qubit_order=[a, b])
    expected = circuit.unitary(qubit_order=[a, b])
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 4, 1, atol=1e-07)
    yx = np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.X))
    np.testing.assert_allclose(actual.conj().T @ yx @ actual, expected.conj().T @ yx @ expected, atol=1e-07)

def test_qsc_r2_lookahead_ties_boundary_and_brute_force_progress_s2_3():
    q = cirq.LineQubit.range(3)
    mm = mapping_manager.MappingManager(nx.path_graph(q), dict(zip(q, q)))
    a, b, c = [mm.logical_qid_to_int[x] for x in q]
    left, right = (((a, b),), ((b, c),))
    candidates = [left, right]
    timesteps = [[(a, c)], [(a, b)]]
    before = np.array(mm.logical_to_physical, copy=True)
    assert RouteCQC._choose_optimal_swap(mm, timesteps, 0, 1, candidates) is None
    assert RouteCQC._choose_optimal_swap(mm, timesteps, 0, 2, candidates) == left
    assert RouteCQC._choose_optimal_swap(mm, timesteps, 0, 0, [right]) == right
    tied = [[(a, c)]]
    assert RouteCQC._choose_optimal_swap(mm, tied, 0, 1, candidates) is None
    assert RouteCQC._choose_optimal_swap(mm, tied, 0, 2, candidates) == left
    np.testing.assert_array_equal(mm.logical_to_physical, before)
    swaps = RouteCQC._brute_force_strategy(mm, [[(a, b), (a, c)]], 0)
    assert len(swaps) == 1
    assert frozenset(swaps[0]) in {frozenset((a, b)), frozenset((b, c))}
    for swap in swaps:
        mm.apply_swap(*swap)
    assert mm.dist_on_device(a, c, undirected=True) == 1

@pytest.mark.parametrize('directed', [False, True])
def test_qsc_r2_candidate_swaps_use_undirected_neighbors_s2_4(directed):
    q = cirq.LineQubit.range(3)
    graph = nx.DiGraph([(q[1], q[0]), (q[2], q[1])]) if directed else nx.path_graph(q)
    mm = mapping_manager.MappingManager(graph, dict(zip(q, q)))
    a, b, c = [mm.logical_qid_to_int[x] for x in q]
    candidates = RouteCQC._initial_candidate_swaps(mm, [(a, c)])
    assert len(candidates) == 2
    assert {frozenset(pair) for pair in candidates} == {frozenset((a, b)), frozenset((b, c))}
    assert _disjoint_nc2_combinations(candidates) == []

def test_qsc_r2_disjoint_combinations_preserve_order_and_multiplicity_s2_5():
    pairs = [(0, 1), (2, 3), (1, 2), (4, 5), (0, 1)]
    expected = [(left, right) for left, right in itertools.combinations(pairs, 2) if all((x != y for x in left for y in right))]
    assert _disjoint_nc2_combinations(pairs) == expected
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []
    assert _disjoint_nc2_combinations([(0, 1), (2, 3)]) == [((0, 1), (2, 3))]

@pytest.mark.parametrize('key', ['', None])
def test_qsc_r2_intermediate_default_measurement_splits_into_individual_keys_s2_6(key):
    q = cirq.LineQubit.range(3)
    measurement = cirq.measure(*q) if key is None else cirq.measure(*q, key=key)
    circuit = cirq.Circuit(cirq.Moment([measurement]), cirq.Moment([cirq.X(q[0])]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[]]
    assert single == [[*(cirq.measure(x) for x in q), cirq.X(q[0])]]
    assert [cirq.measurement_key_name(op) for op in single[0][:-1]] == [str(x) for x in q]

def test_qsc_r2_measurement_terminal_key_and_intermediate_key_contract_s2_7():
    q = cirq.LineQubit.range(3)
    measurement = cirq.measure(*q, key='readout', invert_mask=(True, False, True))
    terminal = cirq.Circuit(cirq.Moment([cirq.X(q[1])]), cirq.Moment([measurement]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(terminal)
    assert two == [[]]
    assert single == [[cirq.X(q[1]), measurement]]
    routed, initial, final = RouteCQC(nx.path_graph(q)).route_circuit(terminal, initial_mapper=cirq.HardCodedInitialMapper(dict(zip(q, q))))
    assert initial == final == dict(zip(q, q))
    result = cirq.Simulator(seed=42).run(routed, repetitions=4)
    np.testing.assert_array_equal(result.measurements['readout'], np.ones((4, 3), dtype=np.uint8))
    intermediate = cirq.Circuit(cirq.Moment([measurement]), cirq.Moment([cirq.X(q[0])]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits with a custom key'):
        RouteCQC(nx.path_graph(q)).route_circuit(intermediate)

# === Segment 3 ===
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, mapping_manager

def test_qsc_r2_swap_cost_matches_graph_distances_and_restores_mapping_s3_1():
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    mm = mapping_manager.MappingManager(graph, dict(zip(q, q)))
    ids = [mm.logical_qid_to_int[x] for x in q]
    mm.apply_swap(ids[0], ids[1])
    before_l2p = np.array(mm.logical_to_physical, copy=True)
    before_p2l = np.array(mm.physical_to_logical, copy=True)
    interactions = [(ids[0], ids[2]), (ids[1], ids[2])]
    for swaps in [(), ((ids[0], ids[1]),), ((ids[0], ids[2]),)]:
        reference_mapping = before_l2p.copy()
        for a, b in swaps:
            reference_mapping[a], reference_mapping[b] = (reference_mapping[b], reference_mapping[a])
        distances = [nx.shortest_path_length(graph, mm.int_to_physical_qid[reference_mapping[a]], mm.int_to_physical_qid[reference_mapping[b]]) for a, b in interactions]
        assert RouteCQC._cost(mm, swaps, interactions) == (max(distances), sum(distances))
        np.testing.assert_array_equal(mm.logical_to_physical, before_l2p)
        np.testing.assert_array_equal(mm.physical_to_logical, before_p2l)
    with pytest.raises(ValueError, match='not adjacent'):
        RouteCQC._cost(mm, ((ids[1], ids[2]),), interactions)
    np.testing.assert_array_equal(mm.logical_to_physical, before_l2p)
    np.testing.assert_array_equal(mm.physical_to_logical, before_p2l)
    assert RouteCQC._cost(mm, (), []) == (0, 0)
    np.testing.assert_array_equal(mm.logical_to_physical, before_l2p)
    np.testing.assert_array_equal(mm.physical_to_logical, before_p2l)

def test_qsc_r2_deep_unrolling_and_multiqubit_gate_rejection_s3_2():
    q = cirq.LineQubit.range(3)
    router = RouteCQC(nx.path_graph(q))
    mapper = cirq.HardCodedInitialMapper(dict(zip(q, q)))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(cirq.Circuit(cirq.CCX(*q)), initial_mapper=mapper)
    inner = cirq.FrozenCircuit(cirq.rx(0.37)(q[0]), cirq.CNOT(q[0], q[1]) ** 0.73, cirq.CNOT(q[1], q[2]) ** 0.29, cirq.rz(0.41)(q[2]))
    nested = cirq.Circuit(cirq.CircuitOperation(inner))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(nested, initial_mapper=mapper)
    unrolled = cirq.unroll_circuit_op(nested, deep=True, tags_to_check=None)
    assert list(unrolled.all_operations()) == list(inner.all_operations())
    actual, initial, final = router.route_circuit(unrolled, initial_mapper=mapper, context=cirq.TransformerContext(deep=True))
    assert initial == final == dict(zip(q, q))
    assert all((len(op.qubits) <= 2 for op in actual.all_operations()))
    for op in actual.all_operations():
        if len(op.qubits) == 2:
            assert router.device_graph.has_edge(*op.qubits)
    u = actual.unitary(qubit_order=q)
    reference = cirq.Circuit(inner).unitary(qubit_order=q)
    d = u.shape[0]
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ u)) / d, 1.0, rtol=1e-06, atol=1e-07)
    identity = np.eye(2)
    for position in range(len(q)):
        for pauli in (cirq.X, cirq.Y, cirq.Z):
            factors = [identity] * len(q)
            factors[position] = cirq.unitary(pauli)
            p = np.kron(np.kron(factors[0], factors[1]), factors[2])
            actual_transfer = u.conj().T @ p @ u
            reference_transfer = reference.conj().T @ p @ reference
            np.testing.assert_allclose(actual_transfer, reference_transfer, rtol=1e-06, atol=1e-07)
