from __future__ import annotations

# === Segment 0 ===
import networkx as nx
import pytest
import cirq
from cirq import ops
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

class _FakeMappingManager:
    """Small deterministic MappingManager substitute for focused private-method tests."""

    def __init__(self) -> None:
        self.logical_to_physical = [0, 1, 2]
        self.physical_to_logical = {0: 0, 1: 1, 2: 2}
        self.logical_qid_to_int = {0: 0, 1: 1, 2: 2}
        self.int_to_logical_qid = {0: 0, 1: 1, 2: 2}
        self.induced_subgraph_int = nx.path_graph(3)

    def apply_swap(self, first: int, second: int) -> None:
        self.logical_to_physical[first], self.logical_to_physical[second] = (self.logical_to_physical[second], self.logical_to_physical[first])
        self.physical_to_logical[self.logical_to_physical[first]] = first
        self.physical_to_logical[self.logical_to_physical[second]] = second

    def dist_on_device(self, first: int, second: int, undirected: bool=False) -> int:
        assert undirected
        first_physical = self.logical_to_physical[first]
        second_physical = self.logical_to_physical[second]
        return abs(first_physical - second_physical)

    def shortest_path(self, first: int, second: int, undirected: bool=False) -> list[int]:
        assert undirected
        first_physical = self.logical_to_physical[first]
        second_physical = self.logical_to_physical[second]
        path = nx.shortest_path(self.induced_subgraph_int, first_physical, second_physical)
        return [self.physical_to_logical[node] for node in path]

def _line_graph(num_qubits: int, directed: bool=False) -> nx.Graph:
    graph: nx.Graph = nx.DiGraph() if directed else nx.Graph()
    qubits = cirq.LineQubit.range(num_qubits)
    graph.add_nodes_from(qubits)
    graph.add_edges_from(zip(qubits, qubits[1:]))
    return graph

def test_disjoint_nc2_combinations_with_no_disjoint_pairs_s0_1() -> None:
    pairs = [(0, 1), (0, 2), (1, 2)]
    assert _disjoint_nc2_combinations(pairs) == []

def test_route_cqc_call_matches_route_circuit_result_s0_2() -> None:
    graph = _line_graph(3)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q0, q2))
    router = RouteCQC(graph)
    routed, _, _ = router.route_circuit(circuit)
    assert router(circuit) == routed

def test_route_cqc_rejects_nonmeasurement_three_qubit_operation_s0_3() -> None:
    graph = _line_graph(3)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.TOFFOLI(q0, q1, q2))
    with pytest.raises(ValueError, match='only have ops that act on 1 or 2 qubits'):
        RouteCQC(graph)(circuit)

def test_route_cqc_splits_intermediate_multi_qubit_measurement_s0_4() -> None:
    graph = _line_graph(3)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(q0, q1, q2), cirq.I(q0))
    routed = RouteCQC(graph)(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 3
    assert all((len(op.qubits) == 1 for op in measurements))
    assert {op.qubits[0] for op in measurements} == {q0, q1, q2}
    assert len({op.gate.key for op in measurements}) == 3

def test_route_cqc_rejects_intermediate_custom_key_multi_qubit_measurement_s0_5() -> None:
    graph = _line_graph(3)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(q0, q1, q2, key='custom-key'), cirq.I(q0))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits with a custom key are not supported'):
        RouteCQC(graph)(circuit)

def test_route_cqc_preserves_final_multi_qubit_measurement_s0_6() -> None:
    graph = _line_graph(3)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(q0, q1, q2, key='final-measurement'))
    routed = RouteCQC(graph)(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1
    assert len(measurements[0].qubits) == 3
    assert measurements[0].gate.key == 'final-measurement'
    assert set(measurements[0].qubits) == {q0, q1, q2}

def test_replace_swaps_preserves_swap_when_both_directions_are_available_s0_7() -> None:
    graph = _line_graph(2, directed=True)
    graph.add_edge(cirq.LineQubit(1), cirq.LineQubit(0))
    q0, q1 = cirq.LineQubit.range(2)
    swap = cirq.SWAP(q0, q1)
    router = RouteCQC(graph)
    result = router._replace_swaps_with_directional_decomposition(cirq.Circuit(swap), {swap})
    operations = list(result.all_operations())
    assert len(operations) == 1
    assert operations[0].gate == cirq.SWAP
    assert operations[0].qubits == (q0, q1)

def test_cost_computes_max_and_sum_distances_without_leaving_mapping_changed_s0_8() -> None:
    manager = _FakeMappingManager()
    original_physical_mapping = list(manager.logical_to_physical)
    cost = RouteCQC._cost(manager, ((0, 1),), [(0, 2)])
    assert cost == (1, 1)
    assert manager.logical_to_physical == original_physical_mapping
    assert manager.physical_to_logical == {0: 0, 1: 1, 2: 2}

def test_brute_force_strategy_returns_swaps_along_shortest_path_s0_9() -> None:
    manager = _FakeMappingManager()
    swaps = RouteCQC._brute_force_strategy(manager, [[(0, 2)]], 0)
    assert swaps == ((0, 1),)
    assert swaps[0][0] != swaps[0][1]

def test_route_cqc_equality_depends_only_on_device_graph_s0_10() -> None:
    first = RouteCQC(_line_graph(3))
    equivalent = RouteCQC(_line_graph(3))
    different = RouteCQC(_line_graph(2))
    assert first == equivalent
    assert first != different
    assert 'cirq.RouteCQC' in repr(first)
    assert 'LineQubit' in repr(first)

# === Segment 1 ===
from typing import Any
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

class _FakeMappingManager_s1:
    """Minimal deterministic MappingManager for focused _route tests."""

    def __init__(self) -> None:
        self.logical_to_physical = [0, 1, 2]
        self.physical_to_logical = {0: 0, 1: 1, 2: 2}
        self.logical_qid_to_int = {cirq.NamedQubit('q0'): 0, cirq.NamedQubit('q1'): 1, cirq.NamedQubit('q2'): 2}
        self.int_to_logical_qid = {0: cirq.NamedQubit('q0'), 1: cirq.NamedQubit('q1'), 2: cirq.NamedQubit('q2')}
        self.induced_subgraph_int = nx.path_graph(3)

    def is_adjacent(self, first: int, second: int) -> bool:
        first_physical = self.logical_to_physical[first]
        second_physical = self.logical_to_physical[second]
        return abs(first_physical - second_physical) == 1

    def mapped_op(self, op: cirq.Operation) -> cirq.Operation:
        mapped_qubits = tuple((cirq.LineQubit(self.logical_to_physical[self.logical_qid_to_int[qid]]) for qid in op.qubits))
        return op.gate(*mapped_qubits)

    def apply_swap(self, first: int, second: int) -> None:
        self.logical_to_physical[first], self.logical_to_physical[second] = (self.logical_to_physical[second], self.logical_to_physical[first])
        self.physical_to_logical[self.logical_to_physical[first]] = first
        self.physical_to_logical[self.logical_to_physical[second]] = second

    def dist_on_device(self, first: int, second: int, undirected: bool=False) -> int:
        assert undirected
        return abs(self.logical_to_physical[first] - self.logical_to_physical[second])

    def get_possible_swaps(self, *args: Any, **kwargs: Any) -> list[tuple[int, int]]:
        return [(0, 1), (1, 2)]

def test_choose_optimal_swap_keeps_only_candidate_without_costing_s1_1() -> None:
    candidate = ((0, 1),)
    result = RouteCQC._choose_optimal_swap(_FakeMappingManager_s1(), two_qubit_ops_ints=[((0, 2),)], timestep=0, lookahead_radius=3, sigma=[candidate])
    assert result == candidate

def test_choose_optimal_swap_selects_unique_minimum_cost_s1_2(monkeypatch: pytest.MonkeyPatch) -> None:
    candidates = [((0, 1),), ((1, 2),)]

    def fake_cost(manager: _FakeMappingManager_s1, swaps: tuple[tuple[int, int], ...], timestep_ops: tuple[tuple[int, int], ...]) -> int:
        assert manager.logical_to_physical == [0, 1, 2]
        assert timestep_ops == ((0, 2),)
        return 0 if swaps == ((1, 2),) else 1
    monkeypatch.setattr(RouteCQC, '_cost', staticmethod(fake_cost))
    result = RouteCQC._choose_optimal_swap(_FakeMappingManager_s1(), two_qubit_ops_ints=[((0, 2),)], timestep=0, lookahead_radius=1, sigma=candidates)
    assert result == ((1, 2),)

def test_choose_optimal_swap_returns_none_when_tie_survives_lookahead_s1_3(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RouteCQC, '_cost', staticmethod(lambda manager, swaps, timestep_ops: 0))
    result = RouteCQC._choose_optimal_swap(_FakeMappingManager_s1(), two_qubit_ops_ints=[((0, 2),), ((0, 2),), ((0, 2),)], timestep=0, lookahead_radius=2, sigma=[((0, 1),), ((1, 2),)])
    assert result is None

def test_choose_optimal_swap_returns_candidate_when_lookahead_exceeds_circuit_s1_4(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RouteCQC, '_cost', staticmethod(lambda manager, swaps, timestep_ops: 0))
    result = RouteCQC._choose_optimal_swap(_FakeMappingManager_s1(), two_qubit_ops_ints=[((0, 2),)], timestep=0, lookahead_radius=4, sigma=[((0, 1),), ((1, 2),)])
    assert result == ((0, 1),)

def test_route_inserts_swap_and_routes_gate_to_adjacent_physical_qubits_s1_5(monkeypatch: pytest.MonkeyPatch) -> None:
    manager = _FakeMappingManager_s1()
    q0 = manager.int_to_logical_qid[0]
    q2 = manager.int_to_logical_qid[2]
    two_qubit_ops = [[cirq.CZ(q0, q2)]]
    single_qubit_ops = [[]]
    monkeypatch.setattr(RouteCQC, '_choose_optimal_swap', classmethod(lambda cls, mm, ops_ints, timestep, lookahead_radius, sigma: ((0, 1),)))
    routed_ops, inserted_swaps = RouteCQC._route(manager, two_qubit_ops, single_qubit_ops, lookahead_radius=1, tag_inserted_swaps=True)
    all_ops = [op for timestep in routed_ops for op in timestep]
    cz_ops = [op for op in all_ops if op.gate == cirq.CZ]
    swap_ops = [op for op in all_ops if op.gate == cirq.SWAP]
    assert len(cz_ops) == 1
    assert swap_ops
    assert inserted_swaps
    assert len(cz_ops[0].qubits) == 2
    assert abs(cz_ops[0].qubits[0].x - cz_ops[0].qubits[1].x) == 1
    assert all((op.tags for op in swap_ops))

def test_route_circuit_rejects_three_qubit_operation_s1_6() -> None:
    qubits = cirq.LineQubit.range(3)
    router = RouteCQC(nx.path_graph(3))
    with pytest.raises(ValueError):
        router.route_circuit(cirq.Circuit(cirq.CCZ(*qubits)))

# === Segment 2 ===
from collections.abc import Sequence
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_circuit_rejects_operation_on_more_than_two_qubits_s2_1() -> None:
    router = RouteCQC(nx.path_graph(3))
    qubits = [cirq.NamedQubit(f'q{i}') for i in range(3)]
    circuit = cirq.Circuit(cirq.TOFFOLI(*qubits))
    with pytest.raises(ValueError):
        router.route_circuit(circuit)

def test_replace_swaps_leaves_non_routing_operations_unchanged_s2_2() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    router = RouteCQC(nx.DiGraph([(q0, q1)]))
    circuit = cirq.Circuit(cirq.X(q0))
    routing_swap = cirq.SWAP(q0, q1)
    routed = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps={routing_swap})
    assert routed == circuit
    assert list(routed.all_operations()) == [cirq.X(q0)]

# === Segment 3 ===
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq import ops
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def test_qsc_r1_disjoint_nc2_combinations_exact_order_and_content_s3_1():
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3)), ((0, 1), (3, 4)), ((1, 2), (3, 4))]
    assert all((set(left).isdisjoint(right) for left, right in result))
    assert len(result) == 3

def test_qsc_r1_directional_swap_decomposition_exercises_complex_hadamards_s3_2():
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    device_graph = nx.DiGraph()
    device_graph.add_edge(q0, q1)
    router = RouteCQC(device_graph)
    phase_gate = cirq.ZPowGate(exponent=0.37)
    phase_op = phase_gate(q0)
    swap_op = ops.SWAP(q0, q1)
    circuit = cirq.Circuit(cirq.Moment(phase_op), cirq.Moment(swap_op))
    decomposed = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps={swap_op})
    actual_operations = list(decomposed.all_operations())
    expected_operations = [phase_op, ops.CNOT(q0, q1), ops.H(q0), ops.H(q1), ops.CNOT(q0, q1), ops.H(q0), ops.H(q1), ops.CNOT(q0, q1)]
    assert actual_operations == expected_operations
    assert sum((op.gate == ops.CNOT and op.qubits == (q0, q1) for op in actual_operations)) == 3
    assert sum((op.gate == ops.H and op.qubits == (q0,) for op in actual_operations)) == 2
    assert sum((op.gate == ops.H and op.qubits == (q1,) for op in actual_operations)) == 2
    reference = cirq.Circuit(cirq.Moment(phase_op), cirq.Moment(ops.SWAP(q0, q1)))
    actual_u = cirq.unitary(decomposed)
    reference_u = cirq.unitary(reference)
    dimension = actual_u.shape[0]
    overlap = abs(np.trace(reference_u.conj().T @ actual_u)) / dimension
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    x = cirq.unitary(ops.X(q0))
    y = cirq.unitary(ops.Y(q0))
    y1 = cirq.unitary(ops.Y(q1))
    identity = np.eye(2, dtype=complex)
    p = np.kron(x, identity)
    q = np.kron(y, y1)
    actual_transfer = np.real(np.trace(reference_u.conj().T @ p @ actual_u @ q)) / dimension
    reference_transfer = np.real(np.trace(reference_u.conj().T @ p @ reference_u @ q)) / dimension
    np.testing.assert_allclose(actual_transfer, reference_transfer, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual_transfer, 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_reverse_directional_swap_decomposition_has_correct_control_s3_3():
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    device_graph = nx.DiGraph()
    device_graph.add_edge(q1, q0)
    router = RouteCQC(device_graph)
    swap_op = ops.SWAP(q0, q1)
    circuit = cirq.Circuit(swap_op)
    decomposed = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps={swap_op})
    assert list(decomposed.all_operations()) == [ops.CNOT(q1, q0), ops.H(q1), ops.H(q0), ops.CNOT(q1, q0), ops.H(q1), ops.H(q0), ops.CNOT(q1, q0)]

def test_qsc_r1_replace_swaps_preserves_non_routing_operations_and_tags_s3_4():
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    device_graph = nx.DiGraph()
    device_graph.add_edge(q0, q1)
    router = RouteCQC(device_graph)
    tagged_phase = cirq.ZPowGate(exponent=0.73)(q0).with_tags('phase-rich')
    routing_swap = ops.SWAP(q0, q1).with_tags(ops.RoutingSwapTag())
    ordinary_swap = ops.SWAP(q0, q1)
    circuit = cirq.Circuit(tagged_phase, routing_swap, ordinary_swap)
    decomposed = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps={routing_swap})
    operations = list(decomposed.all_operations())
    assert operations[0] == tagged_phase
    assert ordinary_swap in operations
    assert sum((op.gate == ops.CNOT for op in operations)) == 3
    assert sum((op.gate == ops.H for op in operations)) == 4
    assert sum((op == ordinary_swap for op in operations)) == 1

def test_qsc_r1_get_one_and_two_qubit_ops_as_timesteps_exact_partition_s3_5():
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    q2 = cirq.LineQubit(2)
    phase = cirq.ZPowGate(exponent=0.73)(q2)
    circuit = cirq.Circuit(cirq.Moment(ops.X(q0), ops.Y(q1)), cirq.Moment(ops.CZ(q0, q1), phase))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_qubit_ops) == 1
    assert len(single_qubit_ops) == 1
    assert two_qubit_ops[0] == [ops.CZ(q0, q1)]
    assert single_qubit_ops[0] == [ops.X(q0), ops.Y(q1), phase]

def test_qsc_r1_route_rejects_operations_on_more_than_two_qubits_s3_6():
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    q2 = cirq.LineQubit(2)
    router = RouteCQC(nx.Graph({q0: {q1: {}}, q1: {q2: {}}, q2: {q0: {}}}))
    circuit = cirq.Circuit(ops.CCZ(q0, q1, q2))
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router(circuit)

def test_qsc_r1_directed_disconnected_device_raises_networkx_error_s3_7():
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    router = RouteCQC(nx.DiGraph({q0: {q1: {}}}))
    circuit = cirq.Circuit(ops.CZ(q0, q1))
    with pytest.raises(nx.NetworkXError, match='infinite path length'):
        router.route_circuit(circuit)
    with pytest.raises(nx.NetworkXError, match='infinite path length'):
        router(circuit)

def test_qsc_r1_equality_and_representation_are_graph_sensitive_s3_8():
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    graph_a = nx.Graph({q0: {q1: {}}})
    graph_b = nx.Graph({q0: {q1: {}}})
    graph_c = nx.Graph({q0: {}, q1: {}})
    router_a = RouteCQC(graph_a)
    router_b = RouteCQC(graph_b)
    router_c = RouteCQC(graph_c)
    assert router_a == router_b
    assert router_a != router_c
    assert repr(router_a).startswith('cirq.RouteCQC(')
    assert 'LineQubit' in repr(router_a)

# === Segment 4 ===
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing import mapping_manager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_graph_s4(num_qubits: int=4, directed: bool=False) -> nx.Graph:
    qubits = [cirq.LineQubit(i) for i in range(num_qubits)]
    if directed:
        graph = nx.DiGraph()
        graph.add_nodes_from(qubits)
        graph.add_edges_from(zip(qubits, qubits[1:] + qubits[:1]))
        return graph
    graph = nx.Graph()
    graph.add_nodes_from(qubits)
    graph.add_edges_from(zip(qubits, qubits[1:]))
    return graph

def _mapping_manager(graph: nx.Graph) -> mapping_manager.MappingManager:
    initial_mapping = {qubit: qubit for qubit in graph.nodes}
    return mapping_manager.MappingManager(graph, initial_mapping)

def test_qsc_r2_choose_pair_of_swaps_executes_disjoint_candidate_path_s4_1():
    graph = _line_graph_s4(4)
    mm = _mapping_manager(graph)
    chosen = RouteCQC._choose_pair_of_swaps(mm, [[(0, 2), (1, 3)]], timestep=0, lookahead_radius=1)
    assert chosen is not None
    assert len(chosen) == 2
    assert {frozenset(swap) for swap in chosen} == {frozenset((0, 1)), frozenset((2, 3))}
    assert all((left != right for left, right in chosen))

def test_qsc_r2_route_uses_brute_force_when_swap_strategies_fail_s4_2(monkeypatch: pytest.MonkeyPatch):
    graph = _line_graph_s4(3)
    mm = _mapping_manager(graph)

    def no_strategy(cls, *args, **kwargs):
        return None
    monkeypatch.setattr(RouteCQC, '_choose_single_swap', classmethod(no_strategy))
    monkeypatch.setattr(RouteCQC, '_choose_pair_of_swaps', classmethod(no_strategy))
    q0, q1, q2 = (cirq.LineQubit(i) for i in range(3))
    circuit = cirq.Circuit(cirq.CZ(q0, q2))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, lookahead_radius=1)
    assert len(routed_ops) == 1
    assert len(routed_ops[0]) == 2
    assert len(inserted_swaps) == 1
    swap_op = routed_ops[0][0]
    assert swap_op.gate == cirq.SWAP
    assert {swap_op.qubits[0], swap_op.qubits[1]} == {q0, q1}
    routed_cz = routed_ops[0][1]
    assert routed_cz.gate == cirq.CZ
    assert {routed_cz.qubits[0], routed_cz.qubits[1]} == {q1, q2}

# === Segment 5 ===
import networkx as nx
import cirq
from cirq.transformers.routing import mapping_manager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_graph_s5(num_qubits: int=4, directed: bool=False) -> nx.Graph:
    qubits = [cirq.LineQubit(i) for i in range(num_qubits)]
    if directed:
        graph = nx.DiGraph()
        graph.add_nodes_from(qubits)
        graph.add_edges_from(zip(qubits, qubits[1:] + qubits[:1]))
        return graph
    graph = nx.Graph()
    graph.add_nodes_from(qubits)
    graph.add_edges_from(zip(qubits, qubits[1:]))
    return graph

def _mapping_manager_s5(graph: nx.Graph) -> mapping_manager.MappingManager:
    initial_mapping = {qubit: qubit for qubit in graph.nodes}
    return mapping_manager.MappingManager(graph, initial_mapping)

def test_qsc_r2_deep_transformer_context_unrolls_circuit_operations_s5_1():
    graph = _line_graph_s5(2)
    router = RouteCQC(graph)
    q0, q1 = (cirq.LineQubit(i) for i in range(2))
    nested = cirq.CircuitOperation(cirq.FrozenCircuit(cirq.X(q0) ** 0.5, cirq.Y(q1) ** 0.5))
    circuit = cirq.Circuit(nested)
    context = cirq.TransformerContext(deep=True)
    routed_circuit, _, _ = router.route_circuit(circuit, context=context)
    operations = list(routed_circuit.all_operations())
    assert operations
    assert len(operations) == 1
    routed_nested = operations[0].untagged
    assert isinstance(routed_nested, cirq.CircuitOperation)
    inner_operations = list(routed_nested.circuit.all_operations())
    assert len(inner_operations) == 2
    assert sum((op.gate == cirq.X ** 0.5 for op in inner_operations)) == 1
    assert sum((op.gate == cirq.Y ** 0.5 for op in inner_operations)) == 1
