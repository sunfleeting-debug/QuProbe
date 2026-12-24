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

def test_qsc_r1_disjoint_nc2_combinations_exact_s3_1():
    pairs = [(0, 1), (1, 2), (2, 3), (0, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3)), ((1, 2), (0, 3))]
    assert all((set(left).isdisjoint(right) for left, right in result))
    assert len(result) == 2

def test_qsc_r1_directional_decomposition_preserves_inserted_swap_tags_s3_2():
    q0, q1 = cirq.LineQubit.range(2)
    graph = nx.DiGraph()
    graph.add_edge(q0, q1)
    router = RouteCQC(graph)
    tagged_swap = ops.SWAP(q0, q1).with_tags(ops.RoutingSwapTag())
    circuit = cirq.Circuit(tagged_swap)
    decomposed = router._replace_swaps_with_directional_decomposition(circuit, {tagged_swap})
    operations = list(decomposed.all_operations())
    assert len(operations) == 7
    assert operations == [ops.CNOT(q0, q1).with_tags(ops.RoutingSwapTag()), ops.H(q0).with_tags(ops.RoutingSwapTag()), ops.H(q1).with_tags(ops.RoutingSwapTag()), ops.CNOT(q0, q1).with_tags(ops.RoutingSwapTag()), ops.H(q0).with_tags(ops.RoutingSwapTag()), ops.H(q1).with_tags(ops.RoutingSwapTag()), ops.CNOT(q0, q1).with_tags(ops.RoutingSwapTag())]

def test_qsc_r1_bidirectional_and_missing_edges_keep_swap_intact_s3_3():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    bidirectional_graph = nx.DiGraph()
    bidirectional_graph.add_edge(q0, q1)
    bidirectional_graph.add_edge(q1, q0)
    bidirectional_router = RouteCQC(bidirectional_graph)
    bidirectional_swap = ops.SWAP(q0, q1)
    bidirectional_result = bidirectional_router._replace_swaps_with_directional_decomposition(cirq.Circuit(bidirectional_swap), {bidirectional_swap})
    assert list(bidirectional_result.all_operations()) == [bidirectional_swap]
    missing_edge_graph = nx.DiGraph()
    missing_edge_graph.add_edge(q2, q3)
    missing_edge_router = RouteCQC(missing_edge_graph)
    missing_edge_swap = ops.SWAP(q0, q1)
    missing_edge_result = missing_edge_router._replace_swaps_with_directional_decomposition(cirq.Circuit(missing_edge_swap), {missing_edge_swap})
    assert list(missing_edge_result.all_operations()) == [missing_edge_swap]

def test_qsc_r1_directed_routing_uses_directional_hadamard_decomposition_s3_4():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.DiGraph()
    graph.add_edges_from([(q0, q1), (q1, q2), (q2, q0)])
    router = RouteCQC(graph)
    phase0 = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19).on(q0)
    phase1 = cirq.PhasedXZGate(x_exponent=0.61, z_exponent=0.29, axis_phase_exponent=0.43).on(q1)
    circuit = cirq.Circuit(cirq.Moment(ops.CZ(q0, q2)), cirq.Moment(phase0, phase1))
    routed, initial_mapping, final_mapping = router.route_circuit(circuit)
    operations = list(routed.all_operations())
    assert not any((op.gate == ops.SWAP for op in operations))
    assert sum((op.gate == ops.CNOT for op in operations)) == 3
    assert sum((op.gate == ops.H for op in operations)) == 4
    assert sum((op.gate == ops.CZ for op in operations)) == 1
    assert sum((op.gate == phase0.gate for op in operations)) == 1
    assert sum((op.gate == phase1.gate for op in operations)) == 1
    assert set(initial_mapping) == set(final_mapping) == {q0, q1, q2}
    assert sorted(final_mapping.values(), key=str) == sorted([q0, q1, q2], key=str)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert graph.has_edge(a, b) or graph.has_edge(b, a)
    called_circuit = router(circuit)
    assert called_circuit == routed

def test_qsc_r1_get_one_and_two_qubit_ops_as_timesteps_exact_s3_5():
    q0, q1, q2 = cirq.LineQubit.range(3)
    x = ops.X(q0)
    cz = ops.CZ(q0, q1)
    measurement = ops.measure(q0, q1, q2)
    circuit = cirq.Circuit(cirq.Moment(x), cirq.Moment(cz), cirq.Moment(measurement))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[cz], []]
    assert single_qubit_ops == [[x], [measurement]]

def test_qsc_r1_disconnected_directed_graph_raises_networkx_error_s3_6():
    q0, q1 = cirq.LineQubit.range(2)
    graph = nx.DiGraph()
    graph.add_edge(q0, q1)
    router = RouteCQC(graph)
    with pytest.raises(nx.NetworkXError, match='infinite path length|not strongly connected'):
        router.route_circuit(cirq.Circuit(ops.CNOT(q0, q1)))

# === Segment 4 ===
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq import ops
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _without_tags(operation):
    return operation.untagged if isinstance(operation, cirq.TaggedOperation) else operation

def _assert_circuit_equivalent(actual: cirq.Circuit, reference: cirq.Circuit, qubit_order) -> None:
    """Assert equivalence up to global phase using unitary and Pauli invariants."""
    actual_u = actual.unitary(qubit_order=qubit_order)
    reference_u = reference.unitary(qubit_order=qubit_order)
    dimension = actual_u.shape[0]
    np.testing.assert_allclose(np.abs(np.trace(reference_u.conj().T @ actual_u)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    paulis = (np.array([[0, 1], [1, 0]], dtype=np.complex128), np.array([[0, -1j], [1j, 0]], dtype=np.complex128), np.array([[1, 0], [0, -1]], dtype=np.complex128))
    for qubit_index in range(len(qubit_order)):
        for pauli in paulis:
            embedded_p = np.array([[1.0 + 0j]])
            embedded_q = np.array([[1.0 + 0j]])
            for index, _ in enumerate(qubit_order):
                embedded_p = np.kron(embedded_p, pauli if index == qubit_index else np.eye(2))
                embedded_q = np.kron(embedded_q, pauli if index == qubit_index else np.eye(2))
            actual_value = np.real(np.trace(actual_u.conj().T @ embedded_p @ actual_u @ embedded_q)) / dimension
            reference_value = np.real(np.trace(reference_u.conj().T @ embedded_p @ reference_u @ embedded_q)) / dimension
            np.testing.assert_allclose(actual_value, reference_value, rtol=1e-06, atol=1e-07)

def test_qsc_r1_invalid_multi_qubit_and_measurement_contracts_s4_1():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.Graph()
    graph.add_edges_from([(q0, q1), (q1, q2)])
    router = RouteCQC(graph)
    with pytest.raises(ValueError, match='only have ops that act on 1 or 2 qubits'):
        router.route_circuit(cirq.Circuit(ops.TOFFOLI(q0, q1, q2)))
    custom_measurement = ops.measure(q0, q1, q2, key='custom-key')
    intermediate_circuit = cirq.Circuit(cirq.Moment(custom_measurement), cirq.Moment(ops.X(q0)))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        router.route_circuit(intermediate_circuit)

def test_qsc_r1_directional_decomposition_preserves_inserted_swap_tags_s4_2():
    q0, q1 = cirq.LineQubit.range(2)
    graph = nx.DiGraph()
    graph.add_edge(q0, q1)
    router = RouteCQC(graph)
    tagged_swap = ops.SWAP(q0, q1).with_tags(ops.RoutingSwapTag())
    circuit = cirq.Circuit(tagged_swap)
    decomposed = router._replace_swaps_with_directional_decomposition(circuit, {tagged_swap})
    operations = list(decomposed.all_operations())
    assert len(operations) == 7
    assert sum((op.gate == ops.CNOT for op in operations)) == 3
    assert sum((op.gate == ops.H for op in operations)) == 4
    assert all((any((isinstance(tag, ops.RoutingSwapTag) for tag in op.tags)) for op in operations))
    untagged_circuit = cirq.Circuit((_without_tags(op) for op in operations))
    _assert_circuit_equivalent(untagged_circuit, cirq.Circuit(ops.SWAP(q0, q1)), [q0, q1])

def test_qsc_r1_bidirectional_and_missing_edges_keep_swap_intact_s4_3():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    bidirectional_graph = nx.DiGraph()
    bidirectional_graph.add_edge(q0, q1)
    bidirectional_graph.add_edge(q1, q0)
    bidirectional_router = RouteCQC(bidirectional_graph)
    bidirectional_swap = ops.SWAP(q0, q1)
    bidirectional_result = bidirectional_router._replace_swaps_with_directional_decomposition(cirq.Circuit(bidirectional_swap), {bidirectional_swap})
    bidirectional_operations = list(bidirectional_result.all_operations())
    assert len(bidirectional_operations) == 1
    assert bidirectional_operations[0].gate == ops.SWAP
    assert bidirectional_operations[0].qubits == (q0, q1)
    _assert_circuit_equivalent(bidirectional_result, cirq.Circuit(bidirectional_swap), [q0, q1])
    missing_edge_graph = nx.DiGraph()
    missing_edge_graph.add_edge(q2, q3)
    missing_edge_router = RouteCQC(missing_edge_graph)
    missing_edge_swap = ops.SWAP(q0, q1)
    missing_edge_result = missing_edge_router._replace_swaps_with_directional_decomposition(cirq.Circuit(missing_edge_swap), {missing_edge_swap})
    missing_edge_operations = list(missing_edge_result.all_operations())
    assert len(missing_edge_operations) == 1
    assert missing_edge_operations[0].gate == ops.SWAP
    assert missing_edge_operations[0].qubits == (q0, q1)
    _assert_circuit_equivalent(missing_edge_result, cirq.Circuit(missing_edge_swap), [q0, q1])

def test_qsc_r1_directed_routing_uses_directional_hadamard_decomposition_s4_4():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.DiGraph()
    graph.add_edges_from([(q0, q1), (q1, q2), (q2, q0)])
    router = RouteCQC(graph)
    phase0 = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19).on(q0)
    phase1 = cirq.PhasedXZGate(x_exponent=0.61, z_exponent=0.29, axis_phase_exponent=0.43).on(q1)
    circuit = cirq.Circuit(cirq.Moment(ops.CZ(q0, q2)), cirq.Moment(phase0, phase1))
    routed, initial_mapping, final_mapping = router.route_circuit(circuit)
    operations = list(routed.all_operations())
    assert not any((op.gate == ops.SWAP for op in operations))
    assert sum((op.gate == ops.CNOT for op in operations)) == 3
    assert sum((op.gate == ops.H for op in operations)) == 4
    assert sum((op.gate == ops.CZ for op in operations)) == 1
    assert sum((op.gate == phase0.gate for op in operations)) == 1
    assert sum((op.gate == phase1.gate for op in operations)) == 1
    assert set(initial_mapping) == set(final_mapping) == {q0, q1, q2}
    assert sorted(final_mapping.values(), key=str) == sorted([q0, q1, q2], key=str)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert graph.has_edge(a, b) or graph.has_edge(b, a)
    called_circuit = router(circuit)
    _assert_circuit_equivalent(called_circuit, routed, [q0, q1, q2])

# === Segment 5 ===
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq import ops
from cirq.transformers.routing import mapping_manager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def _line_device(qubits):
    graph = nx.Graph()
    graph.add_nodes_from(qubits)
    graph.add_edges_from(zip(qubits, qubits[1:]))
    return graph

def _pauli_transfer_matrix(circuit, qubits):
    unitary = cirq.unitary(circuit)
    paulis = [cirq.I]
    for qubit in qubits:
        paulis.extend([cirq.X(qubit), cirq.Y(qubit), cirq.Z(qubit)])
    pauli_matrices = [cirq.unitary(pauli) for pauli in paulis]
    transfer = np.empty((len(pauli_matrices), len(pauli_matrices)), dtype=np.complex128)
    for i, input_pauli in enumerate(pauli_matrices):
        conjugated = unitary.conj().T @ input_pauli @ unitary
        for j, output_pauli in enumerate(pauli_matrices):
            transfer[i, j] = np.trace(conjugated @ output_pauli)
    return transfer

def test_qsc_r2_choose_pair_of_swaps_returns_exact_disjoint_candidate_s5_1():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device = _line_device([q0, q1, q2, q3])
    initial_mapping = {q0: q0, q1: q1, q2: q2, q3: q3}
    manager = mapping_manager.MappingManager(device, initial_mapping)
    chosen = RouteCQC._choose_pair_of_swaps(manager, [[(0, 1), (2, 3)]], timestep=0, lookahead_radius=0)
    assert chosen == ((0, 1), (2, 3))
    assert len(chosen) == 2
    assert set(chosen[0]).isdisjoint(chosen[1])
    assert {frozenset(swap) for swap in chosen} == {frozenset({0, 1}), frozenset({2, 3})}

def test_qsc_r2_route_uses_brute_force_fallback_and_routes_adjacent_s5_2():
    q0, q1, q2 = cirq.LineQubit.range(3)
    device = _line_device([q0, q1, q2])
    initial_mapping = {q0: q0, q1: q1, q2: q2}
    manager = mapping_manager.MappingManager(device, initial_mapping)

    def no_strategy(cls, *args, **kwargs):
        return None
    original_brute_force = RouteCQC._brute_force_strategy.__func__
    fallback_calls = []

    def recording_brute_force(cls, mm, two_qubit_ops_ints, timestep):
        result = original_brute_force(cls, mm, two_qubit_ops_ints, timestep)
        fallback_calls.append({'ops': tuple((tuple(op) for op in two_qubit_ops_ints[timestep])), 'result': result})
        return result
    original_choose_single = RouteCQC._choose_single_swap
    original_choose_pair = RouteCQC._choose_pair_of_swaps
    try:
        RouteCQC._choose_single_swap = classmethod(no_strategy)
        RouteCQC._choose_pair_of_swaps = classmethod(no_strategy)
        RouteCQC._brute_force_strategy = classmethod(recording_brute_force)
        routed_ops, inserted_swaps = RouteCQC._route(manager, two_qubit_ops=[[cirq.CNOT(q0, q2)]], single_qubit_ops=[[]], lookahead_radius=8)
    finally:
        RouteCQC._choose_single_swap = original_choose_single
        RouteCQC._choose_pair_of_swaps = original_choose_pair
        RouteCQC._brute_force_strategy = classmethod(original_brute_force)
    assert len(fallback_calls) == 1
    assert fallback_calls[0]['ops'] == ((0, 2),)
    assert fallback_calls[0]['result'] == ((0, 1),)
    assert len(routed_ops) == 1
    assert len(routed_ops[0]) == 2
    routed_swap, routed_cnot = routed_ops[0]
    assert routed_swap.gate == cirq.SWAP
    assert routed_cnot.gate == cirq.CNOT
    assert routed_swap.qubits == (q0, q1)
    assert routed_cnot.qubits == (q1, q2)
    assert device.has_edge(*routed_swap.qubits)
    assert device.has_edge(*routed_cnot.qubits)
    assert len(inserted_swaps) == 1
    inserted_swap = next(iter(inserted_swaps))
    assert inserted_swap.gate == cirq.SWAP
    assert inserted_swap.qubits == (q0, q1)

def test_qsc_r2_route_rejects_operations_on_more_than_two_qubits_s5_3():
    q0, q1, q2 = cirq.LineQubit.range(3)
    device = _line_device([q0, q1, q2])
    circuit = cirq.Circuit(cirq.TOFFOLI(q0, q1, q2))
    with pytest.raises(ValueError, match='^Input circuit must only have ops that act on 1 or 2 qubits\\.$'):
        RouteCQC(device).route_circuit(circuit)
