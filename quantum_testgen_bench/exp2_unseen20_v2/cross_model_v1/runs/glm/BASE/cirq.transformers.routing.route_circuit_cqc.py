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
