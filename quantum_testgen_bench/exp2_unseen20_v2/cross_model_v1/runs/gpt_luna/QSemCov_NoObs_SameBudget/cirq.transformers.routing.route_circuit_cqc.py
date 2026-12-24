# === Segment 0 ===
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing.mapping_manager import MappingManager

def _identity_mapper(qubits):
    """Return a deterministic mapper with a prescribed initial placement."""
    from unittest.mock import Mock
    return Mock(initial_mapping=Mock(return_value={q: q for q in qubits}))

def _physical_state(logical_state, logical_to_physical, qubits):
    """Express a logical state in the device's qubit order."""
    logical_axis = {q: i for i, q in enumerate(qubits)}
    inverse = {physical: logical for logical, physical in logical_to_physical.items()}
    axes = [logical_axis[inverse[physical]] for physical in qubits]
    return logical_state.reshape((2,) * len(qubits)).transpose(axes).reshape(-1)

def test_disjoint_pair_combinations_excludes_overlaps_and_preserves_order_s0_1():
    pairs = [(0, 1), (1, 2), (2, 3), (0, 2)]
    assert _disjoint_nc2_combinations(pairs) == [((0, 1), (2, 3))]
    assert _disjoint_nc2_combinations([(0, 1), (1, 2)]) == []

def test_timestep_factorization_and_multiqubit_measurement_branches_s0_2():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.CZ(q[0], q[1]), cirq.X(q[2])]), cirq.Moment([cirq.CNOT(q[1], q[2])]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[cirq.CZ(q[0], q[1])], [cirq.CNOT(q[1], q[2])]]
    assert single == [[cirq.X(q[2])], []]
    terminal = cirq.Circuit(cirq.measure(*q, key='result'))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(terminal)
    assert two == [[]]
    assert single == [[cirq.measure(*q, key='result')]]
    intermediate = cirq.Circuit(cirq.Moment([cirq.measure(*q)]), cirq.Moment([cirq.X(q[0])]))
    _, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(intermediate)
    measurements = [op for step in single for op in step if cirq.is_measurement(op)]
    assert len(measurements) == 3
    assert {op.qubits[0] for op in measurements} == set(q)
    assert all((len(op.qubits) == 1 for op in measurements))
    keyed = cirq.Circuit(cirq.Moment([cirq.measure(*q, key='custom')]), cirq.Moment([cirq.X(q[0])]))
    with pytest.raises(ValueError, match='Intermediate measurements.*custom key'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(keyed)

def test_swap_cost_selection_and_brute_force_do_not_mutate_mapping_s0_3():
    q = cirq.LineQubit.range(3)
    mm = MappingManager(nx.path_graph(q), {v: v for v in q})
    a, b, c = (mm.logical_qid_to_int[v] for v in q)
    before = tuple(mm.logical_to_physical)
    assert RouteCQC._cost(mm, ((a, b),), [(a, c)]) == (1, 1)
    assert RouteCQC._cost(mm, ((b, c),), [(a, c), (a, b)]) == (2, 3)
    assert tuple(mm.logical_to_physical) == before
    candidates = [((a, b),), ((b, c),)]
    assert RouteCQC._choose_optimal_swap(mm, [[(a, c)], [(a, b)]], 0, 2, candidates) == ((a, b),)
    assert RouteCQC._choose_optimal_swap(mm, [[(a, c)]], 0, 1, candidates) is None
    assert RouteCQC._brute_force_strategy(mm, [[(a, c)]], 0) == ((a, b),)
    assert tuple(mm.logical_to_physical) == before

def test_invalid_three_qubit_gate_deep_unrolling_and_graph_equality_s0_4():
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    router = RouteCQC(graph)
    with pytest.raises(ValueError, match='only have ops that act on 1 or 2 qubits'):
        router.route_circuit(cirq.Circuit(cirq.CCZ(*q)), initial_mapper=_identity_mapper(q))
    nested = cirq.Circuit(cirq.CircuitOperation(cirq.FrozenCircuit(cirq.CZ(q[0], q[2]))))
    routed, initial, final = router.route_circuit(nested, initial_mapper=_identity_mapper(q), context=cirq.TransformerContext(deep=True))
    assert initial == {v: v for v in q}
    assert set(final.values()) == set(q)
    assert all((len(op.qubits) != 2 or graph.has_edge(*op.qubits) for op in routed.all_operations()))
    assert router == RouteCQC(nx.path_graph(q))
    assert router != RouteCQC(nx.complete_graph(q))
    assert 'RouteCQC' in repr(router)

# === Segment 1 ===
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def _identity_mapper_s1(qubits):
    """Return a deterministic mapper with a prescribed initial placement."""
    from unittest.mock import Mock
    return Mock(initial_mapping=Mock(return_value={q: q for q in qubits}))

def _physical_state_s1(logical_state, logical_to_physical, qubits):
    """Express a logical state in the device's qubit order."""
    logical_axis = {q: i for i, q in enumerate(qubits)}
    inverse = {physical: logical for logical, physical in logical_to_physical.items()}
    axes = [logical_axis[inverse[physical]] for physical in qubits]
    return logical_state.reshape((2,) * len(qubits)).transpose(axes).reshape(-1)

def test_routing_preserves_complex_state_and_reports_final_permutation_s1_1():
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    circuit = cirq.Circuit(cirq.H(q[0]), cirq.ZPowGate(exponent=0.37).on(q[1]), cirq.CNOT(q[0], q[2]), cirq.SWAP(q[0], q[1]), cirq.CZ(q[1], q[2]))
    router = RouteCQC(graph)
    routed, initial, final = router.route_circuit(circuit, initial_mapper=_identity_mapper_s1(q), tag_inserted_swaps=True)
    assert initial == {v: v for v in q}
    assert set(final) == set(q)
    assert set(final.values()) == set(q)
    assert all((len(op.qubits) != 2 or graph.has_edge(*op.qubits) for op in routed.all_operations()))
    tagged = [op for op in routed.all_operations() if any((isinstance(tag, cirq.RoutingSwapTag) for tag in op.tags))]
    assert tagged
    assert all((isinstance(op.gate, cirq.SwapPowGate) for op in tagged))
    rng = np.random.default_rng(42)
    state = rng.normal(size=8) + 1j * rng.normal(size=8)
    state /= np.linalg.norm(state)
    expected = cirq.unitary(circuit) @ state
    actual = cirq.unitary(routed) @ _physical_state_s1(state, initial, q)
    np.testing.assert_allclose(actual, _physical_state_s1(expected, final, q), atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(actual), 1, atol=1e-12)
    called = router(circuit, initial_mapper=_identity_mapper_s1(q))
    assert all((len(op.qubits) != 2 or graph.has_edge(*op.qubits) for op in called.all_operations()))
    assert cirq.unitary(called).shape == (8, 8)

def test_directional_swap_decomposition_uses_only_allowed_cnot_direction_s1_2():
    q = cirq.LineQubit.range(2)
    forward = nx.DiGraph([(q[0], q[1])])
    tagged_swap = cirq.SWAP(*q).with_tags(cirq.RoutingSwapTag())
    router = RouteCQC(forward)
    decomposed = router._replace_swaps_with_directional_decomposition(cirq.Circuit(tagged_swap), {tagged_swap})
    operations = list(decomposed.all_operations())
    cnots = [op for op in operations if op.gate == cirq.CNOT]
    hadamards = [op for op in operations if op.gate == cirq.H]
    assert len(operations) == 7
    assert len(cnots) == 3
    assert all((op.qubits == (q[0], q[1]) for op in cnots))
    assert len(hadamards) == 4
    assert all((cirq.RoutingSwapTag() in op.tags for op in operations))
    np.testing.assert_allclose(cirq.unitary(decomposed), cirq.unitary(cirq.Circuit(cirq.SWAP(*q))), atol=1e-12)
    untouched = router._replace_swaps_with_directional_decomposition(cirq.Circuit(cirq.SWAP(*q)), {tagged_swap})
    assert list(untouched.all_operations()) == [cirq.SWAP(*q)]
    bidirectional = RouteCQC(nx.DiGraph([(q[0], q[1]), (q[1], q[0])]))
    unchanged = bidirectional._replace_swaps_with_directional_decomposition(cirq.Circuit(tagged_swap), {tagged_swap})
    assert list(unchanged.all_operations()) == [tagged_swap]

# === Segment 2 ===
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC
from cirq.transformers.routing.mapping_manager import MappingManager

def test_choose_pair_of_swaps_returns_valid_disjoint_candidate_s2_1():
    qubits = cirq.LineQubit.range(4)
    graph = nx.Graph([(qubits[0], qubits[1]), (qubits[1], qubits[2]), (qubits[2], qubits[3])])
    mm = MappingManager(graph, {q: q for q in qubits})
    chosen = RouteCQC._choose_pair_of_swaps(mm, [[(0, 3), (1, 2)]], 0, 1)
    assert chosen is not None
    assert len(chosen) == 2
    assert len(set(chosen[0]) | set(chosen[1])) == 4

# === Segment 3 ===
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing.mapping_manager import MappingManager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_setup(n):
    qubits = cirq.LineQubit.range(n)
    graph = nx.path_graph(qubits)
    mapping = {q: q for q in qubits}
    return (qubits, graph, mapping)

def _permutation_matrix(logical_qubits, physical_qubits, final_mapping):
    """Map logical-basis coordinates into final physical-basis coordinates."""
    n = len(logical_qubits)
    inverse = {physical: logical for logical, physical in final_mapping.items()}
    logical_positions = {q: i for i, q in enumerate(logical_qubits)}
    axes = [logical_positions[inverse[q]] for q in physical_qubits]
    return np.stack([np.transpose(np.eye(2 ** n, dtype=complex)[:, column].reshape((2,) * n), axes=axes).reshape(-1) for column in range(2 ** n)], axis=1)

def _assert_routed_unitary(circuit, routed, logical_qubits, physical_qubits, final_mapping):
    reference = cirq.unitary(circuit, qubit_order=logical_qubits)
    actual = cirq.unitary(routed, qubit_order=physical_qubits)
    expected = _permutation_matrix(logical_qubits, physical_qubits, final_mapping) @ reference
    dimension = expected.shape[0]
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(42)
    psi = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    psi /= np.linalg.norm(psi)
    observed = actual @ psi
    predicted = expected @ psi
    np.testing.assert_allclose(np.outer(observed, observed.conj()), np.outer(predicted, predicted.conj()), rtol=1e-06, atol=1e-07)
    y_on_last = np.kron(np.eye(dimension // 2), np.array([[0, -1j], [1j, 0]]))
    np.testing.assert_allclose(np.vdot(observed, y_on_last @ observed), np.vdot(predicted, y_on_last @ predicted), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_disjoint_pairs_enumerates_only_nonoverlapping_edges_s3_1():
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]
    expected = [(a, b) for i, a in enumerate(pairs) for b in pairs[i + 1:] if set(a).isdisjoint(b)]
    assert _disjoint_nc2_combinations(pairs) == expected
    assert _disjoint_nc2_combinations([(0, 1), (1, 2)]) == []

def test_qsc_noobs_r1_cost_matches_graph_distances_and_restores_mapping_s3_2():
    qubits, graph, mapping = _line_setup(4)
    manager = MappingManager(graph, mapping)
    ids = manager.logical_qid_to_int
    operations = [(ids[qubits[0]], ids[qubits[3]]), (ids[qubits[0]], ids[qubits[2]])]
    candidate_swaps = [(), ((ids[qubits[0]], ids[qubits[1]]),), ((ids[qubits[1]], ids[qubits[2]]),), ((ids[qubits[0]], ids[qubits[1]]), (ids[qubits[2]], ids[qubits[3]]))]
    original_mapping = manager.logical_to_physical.copy()
    for swaps in candidate_swaps:
        placement = dict(mapping)
        for left, right in swaps:
            a, b = (manager.int_to_logical_qid[left], manager.int_to_logical_qid[right])
            placement[a], placement[b] = (placement[b], placement[a])
        distances = [nx.shortest_path_length(graph, placement[manager.int_to_logical_qid[a]], placement[manager.int_to_logical_qid[b]]) for a, b in operations]
        assert RouteCQC._cost(manager, swaps, operations) == (max(distances), sum(distances))
        np.testing.assert_array_equal(manager.logical_to_physical, original_mapping)

def test_qsc_noobs_r1_swap_choice_uses_lookahead_to_break_a_real_tie_s3_3():
    qubits, graph, mapping = _line_setup(4)
    manager = MappingManager(graph, mapping)
    ids = manager.logical_qid_to_int
    first = (ids[qubits[0]], ids[qubits[3]])
    second = (ids[qubits[0]], ids[qubits[2]])
    left = ((ids[qubits[0]], ids[qubits[1]]),)
    right = ((ids[qubits[2]], ids[qubits[3]]),)
    timesteps = [[first], [second]]
    assert RouteCQC._cost(manager, left, timesteps[0]) == (2, 2)
    assert RouteCQC._cost(manager, right, timesteps[0]) == (2, 2)
    assert RouteCQC._cost(manager, left, timesteps[1]) == (1, 1)
    assert RouteCQC._cost(manager, right, timesteps[1]) == (3, 3)
    assert RouteCQC._choose_optimal_swap(manager, timesteps, 0, 1, [left, right]) is None
    assert RouteCQC._choose_optimal_swap(manager, timesteps, 0, 2, [left, right]) == left
    assert RouteCQC._choose_optimal_swap(manager, timesteps, 0, 0, [left]) == left

def test_qsc_noobs_r1_candidate_and_fallback_swaps_are_physically_meaningful_s3_4():
    qubits, graph, mapping = _line_setup(4)
    manager = MappingManager(graph, mapping)
    ids = manager.logical_qid_to_int
    endpoints = (ids[qubits[0]], ids[qubits[3]])
    candidates = RouteCQC._initial_candidate_swaps(manager, [endpoints])
    candidate_edges = {frozenset((manager.int_to_logical_qid[i] for i in edge)) for edge in candidates}
    assert candidate_edges == {frozenset((qubits[0], qubits[1])), frozenset((qubits[2], qubits[3]))}
    pair = RouteCQC._choose_pair_of_swaps(manager, [[endpoints]], 0, 1)
    assert pair is not None
    assert {frozenset(edge) for edge in pair} == {frozenset((ids[qubits[0]], ids[qubits[1]])), frozenset((ids[qubits[2]], ids[qubits[3]]))}
    assert RouteCQC._cost(manager, pair, [endpoints]) == (1, 1)
    assert RouteCQC._choose_single_swap(manager, [[endpoints]], 0, 1) is None
    fallback = RouteCQC._brute_force_strategy(manager, [[endpoints]], 0)
    assert fallback == ((ids[qubits[0]], ids[qubits[1]]), (ids[qubits[0]], ids[qubits[2]]))
    for swap in fallback:
        manager.apply_swap(*swap)
    assert manager.dist_on_device(*endpoints, undirected=True) == 1

def test_qsc_noobs_r1_three_qubit_measurement_key_contract_s3_5():
    qubits, graph, mapping = _line_setup(3)
    a, b, c = qubits
    router = RouteCQC(graph)
    final_measurement = cirq.Circuit(cirq.ry(0.37)(a), cirq.CNOT(a, b), cirq.measure(a, b, c, key='readout'))
    routed, initial, final = router.route_circuit(final_measurement, initial_mapper=cirq.HardCodedInitialMapper(mapping))
    assert initial == mapping
    assert set(final.values()) == set(qubits)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1
    assert cirq.measurement_key_name(measurements[0]) == 'readout'
    assert set(measurements[0].qubits) == set(final.values())
    intermediate_custom = cirq.Circuit(cirq.measure(a, b, c, key='custom'), cirq.X(a))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        router.route_circuit(intermediate_custom, initial_mapper=cirq.HardCodedInitialMapper(mapping))

def test_qsc_noobs_r1_router_equality_reflects_device_connectivity_s3_6():
    qubits, graph, _ = _line_setup(3)
    same_graph = nx.Graph(graph)
    different_graph = nx.Graph(graph)
    different_graph.add_edge(qubits[0], qubits[2])
    assert RouteCQC(graph) == RouteCQC(same_graph)
    assert RouteCQC(graph) != RouteCQC(different_graph)

# === Segment 4 ===
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing.mapping_manager import MappingManager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_setup_s4(n):
    qubits = cirq.LineQubit.range(n)
    graph = nx.path_graph(qubits)
    mapping = {q: q for q in qubits}
    return (qubits, graph, mapping)

def _permutation_matrix_s4(logical_qubits, physical_qubits, final_mapping):
    """Map logical-basis coordinates into final physical-basis coordinates."""
    n = len(logical_qubits)
    inverse = {physical: logical for logical, physical in final_mapping.items()}
    logical_positions = {q: i for i, q in enumerate(logical_qubits)}
    axes = [logical_positions[inverse[q]] for q in physical_qubits]
    return np.stack([np.transpose(np.eye(2 ** n, dtype=complex)[:, column].reshape((2,) * n), axes=axes).reshape(-1) for column in range(2 ** n)], axis=1)

def _assert_routed_unitary_s4(circuit, routed, logical_qubits, physical_qubits, final_mapping):
    reference = cirq.unitary(circuit)
    actual = cirq.unitary(routed)
    expected = _permutation_matrix_s4(logical_qubits, physical_qubits, final_mapping) @ reference
    dimension = expected.shape[0]
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(42)
    psi = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
    psi /= np.linalg.norm(psi)
    observed = actual @ psi
    predicted = expected @ psi
    np.testing.assert_allclose(np.outer(observed, observed.conj()), np.outer(predicted, predicted.conj()), rtol=1e-06, atol=1e-07)
    y_on_last = np.kron(np.eye(dimension // 2), np.array([[0, -1j], [1j, 0]]))
    np.testing.assert_allclose(np.vdot(observed, y_on_last @ observed), np.vdot(predicted, y_on_last @ predicted), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phase_rich_routing_preserves_unitary_up_to_final_permutation_s4_1():
    qubits, graph, mapping = _line_setup_s4(3)
    a, b, c = qubits
    circuit = cirq.Circuit(cirq.Moment([cirq.H(a), cirq.T(b), cirq.ry(0.37)(c)]), cirq.CNOT(a, c), cirq.rz(0.73)(a), cirq.CZPowGate(exponent=0.37).on(b, c), cirq.rx(0.41)(b), cirq.CNOT(c, a))
    router = RouteCQC(graph)
    routed, initial, final = router.route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper(mapping), tag_inserted_swaps=True)
    assert initial == mapping
    assert set(final) == set(qubits)
    assert set(final.values()) == set(qubits)
    swaps = [op for op in routed.all_operations() if isinstance(op.gate, cirq.SwapPowGate)]
    assert swaps
    assert all((cirq.RoutingSwapTag() in op.tags for op in swaps))
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            assert graph.has_edge(*op.qubits)
    _assert_routed_unitary_s4(circuit, routed, qubits, qubits, final)

def test_qsc_noobs_r1_directed_swap_decomposition_preserves_tags_and_action_s4_2():
    a, b = cirq.LineQubit.range(2)
    graph = nx.DiGraph()
    graph.add_edge(a, b)
    router = RouteCQC(graph)
    tag = 'routing-marker'
    routing_swap = cirq.SWAP(a, b).with_tags(tag)
    circuit = cirq.Circuit(cirq.T(a), routing_swap, cirq.ry(0.37)(b))
    decomposed = router._replace_swaps_with_directional_decomposition(circuit, {routing_swap})
    assert not any((isinstance(op.gate, cirq.SwapPowGate) for op in decomposed.all_operations()))
    assert sum((op.gate == cirq.CNOT for op in decomposed.all_operations())) == 3
    assert all((op.qubits == (a, b) for op in decomposed.all_operations() if op.gate == cirq.CNOT))
    assert sum((tag in op.tags for op in decomposed.all_operations())) == 7
    _assert_routed_unitary_s4(circuit, decomposed, (a, b), (a, b), {a: a, b: b})

def test_qsc_noobs_r1_directed_router_decomposes_inserted_swaps_s4_3():
    qubits, undirected, mapping = _line_setup_s4(3)
    a, b, c = qubits
    directed = nx.DiGraph()
    directed.add_nodes_from(qubits)
    directed.add_edges_from([(a, b), (b, c)])
    circuit = cirq.Circuit(cirq.ry(0.37)(a), cirq.T(c), cirq.CNOT(a, c), cirq.rz(0.73)(b))
    mapper = cirq.HardCodedInitialMapper(mapping)
    undirected_result, _, _ = RouteCQC(undirected).route_circuit(circuit, initial_mapper=mapper, tag_inserted_swaps=True)
    assert any((isinstance(op.gate, cirq.SwapPowGate) for op in undirected_result.all_operations()))
    routed, initial, final = RouteCQC(directed).route_circuit(circuit, initial_mapper=mapper, tag_inserted_swaps=True)
    assert initial == mapping
    assert not any((isinstance(op.gate, cirq.SwapPowGate) and cirq.RoutingSwapTag() in op.tags for op in routed.all_operations()))
    assert sum((cirq.RoutingSwapTag() in op.tags for op in routed.all_operations())) >= 7
    _assert_routed_unitary_s4(circuit, routed, qubits, qubits, final)

def test_qsc_noobs_r1_multiqubit_operation_rejected_unless_deeply_unrolled_s4_4():
    qubits, graph, mapping = _line_setup_s4(3)
    a, b, c = qubits
    router = RouteCQC(graph)
    with pytest.raises(ValueError, match='only have ops that act on 1 or 2 qubits'):
        router.route_circuit(cirq.Circuit(cirq.CCZ(a, b, c)), initial_mapper=cirq.HardCodedInitialMapper(mapping))
    inner = cirq.FrozenCircuit(cirq.ry(0.37)(a), cirq.CNOT(a, b), cirq.T(c), cirq.CZ(b, c))
    wrapped = cirq.Circuit(cirq.CircuitOperation(inner))
    with pytest.raises(ValueError, match='only have ops that act on 1 or 2 qubits'):
        router.route_circuit(wrapped, initial_mapper=cirq.HardCodedInitialMapper(mapping))
    unrolled = cirq.Circuit(inner)
    routed, initial, final = router.route_circuit(unrolled, initial_mapper=cirq.HardCodedInitialMapper(mapping))
    assert initial == mapping
    _assert_routed_unitary_s4(unrolled, routed, qubits, qubits, final)

# === Segment 5 ===
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def _assert_routed_zero_state_matches_logical_circuit(logical_circuit, routed_circuit, final_mapping, logical_qubits, physical_qubits):
    """Compare states after accounting for the router's final qubit permutation."""
    reference = cirq.final_state_vector(logical_circuit, qubit_order=logical_qubits)
    routed = cirq.final_state_vector(routed_circuit, qubit_order=physical_qubits)
    logical_axis_at_physical = [logical_qubits.index(next((q for q in logical_qubits if final_mapping[q] == p))) for p in physical_qubits]
    expected = reference.reshape((2,) * len(logical_qubits)).transpose(logical_axis_at_physical).reshape(-1)
    np.testing.assert_allclose(np.outer(routed, routed.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_brute_force_fallback_routes_nonadjacent_gate_s5_1(monkeypatch):
    q = tuple(cirq.LineQubit.range(3))
    graph = nx.path_graph(q)
    circuit = cirq.Circuit(cirq.H(q[0]), cirq.Y(q[1]) ** 0.73, cirq.X(q[2]) ** 0.37, cirq.CNotPowGate(exponent=0.37).on(q[0], q[2]), cirq.Z(q[0]) ** 0.19)

    class IdentityMapper:

        def initial_mapping(self, unused_circuit):
            return {qubit: qubit for qubit in q}
    fallback_calls = []
    original_fallback = RouteCQC._brute_force_strategy

    def decline_strategy(cls, mm, two_qubit_ops_ints, timestep, lookahead_radius):
        return None

    def recorded_fallback(cls, mm, two_qubit_ops_ints, timestep):
        swaps = original_fallback(mm, two_qubit_ops_ints, timestep)
        fallback_calls.append(swaps)
        return swaps
    monkeypatch.setattr(RouteCQC, '_choose_single_swap', classmethod(decline_strategy))
    monkeypatch.setattr(RouteCQC, '_choose_pair_of_swaps', classmethod(decline_strategy))
    monkeypatch.setattr(RouteCQC, '_brute_force_strategy', classmethod(recorded_fallback))
    routed, initial_mapping, final_mapping = RouteCQC(graph).route_circuit(circuit, initial_mapper=IdentityMapper(), tag_inserted_swaps=True)
    assert initial_mapping == {qubit: qubit for qubit in q}
    assert fallback_calls == [((0, 1),)]
    assert final_mapping == {q[0]: q[1], q[1]: q[0], q[2]: q[2]}
    tagged_swaps = [op for op in routed.all_operations() if isinstance(op.gate, cirq.SwapPowGate) and cirq.RoutingSwapTag() in op.tags]
    assert len(tagged_swaps) == 1
    assert set(tagged_swaps[0].qubits) == {q[0], q[1]}
    assert all((graph.has_edge(*op.qubits) for op in routed.all_operations() if len(op.qubits) == 2))
    _assert_routed_zero_state_matches_logical_circuit(circuit, routed, final_mapping, q, q)

# === Segment 6 ===
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def _assert_routed_zero_state_matches_logical_circuit_s6(logical_circuit, routed_circuit, initial_mapping, final_mapping, logical_qubits, physical_qubits):
    """Compare states using the initial placement and its final permutation."""
    reference = cirq.final_state_vector(logical_circuit, qubit_order=logical_qubits)
    routed = cirq.final_state_vector(routed_circuit, qubit_order=physical_qubits)
    logical_at_physical = {final_mapping[initial_mapping[q]]: q for q in logical_qubits}
    axes = [logical_qubits.index(logical_at_physical[p]) for p in physical_qubits]
    expected = reference.reshape((2,) * len(logical_qubits)).transpose(axes).reshape(-1)
    np.testing.assert_allclose(np.outer(routed, routed.conj()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)
    y = np.array([[0, -1j], [1j, 0]])
    identity = np.eye(2)
    for axis in range(len(physical_qubits)):
        pauli = np.array([[1]], dtype=complex)
        for position in range(len(physical_qubits)):
            pauli = np.kron(pauli, y if position == axis else identity)
        np.testing.assert_allclose(np.vdot(routed, pauli @ routed), np.vdot(expected, pauli @ expected), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_default_initial_mapper_preserves_phase_rich_circuit_s6_1():
    q = tuple(cirq.LineQubit.range(3))
    graph = nx.path_graph(q)
    circuit = cirq.Circuit(cirq.H(q[0]), cirq.Y(q[1]) ** 0.73, cirq.X(q[2]) ** 0.37, cirq.CNotPowGate(exponent=0.37).on(q[0], q[2]), cirq.Z(q[1]) ** 0.19, cirq.CZPowGate(exponent=0.73).on(q[1], q[2]))
    routed, initial_mapping, final_mapping = RouteCQC(graph).route_circuit(circuit)
    assert set(initial_mapping) == set(q)
    assert set(initial_mapping.values()) == set(q)
    assert set(final_mapping) == set(q)
    assert set(final_mapping.values()) == set(q)
    assert all((graph.has_edge(*op.qubits) for op in routed.all_operations() if len(op.qubits) == 2))
    _assert_routed_zero_state_matches_logical_circuit_s6(circuit, routed, initial_mapping, final_mapping, q, q)
