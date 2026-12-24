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
from cirq.transformers.routing import mapping_manager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

class _IdentityInitialMapper:

    def initial_mapping(self, circuit):
        return {qubit: qubit for qubit in sorted(circuit.all_qubits())}

def _permutation_from_logical_to_physical(mapping):
    logical_qubits = sorted(mapping)
    physical_qubits = sorted(set(mapping.values()))
    permutation = np.zeros((len(physical_qubits), len(logical_qubits)), dtype=complex)
    for logical_index, logical_qubit in enumerate(logical_qubits):
        physical_index = physical_qubits.index(mapping[logical_qubit])
        permutation[physical_index, logical_index] = 1.0
    return (permutation, logical_qubits, physical_qubits)

def _two_qubit_pauli_product(first, second):
    return np.kron(first, second)

def _heisenberg_transfer(unitary, first_observable, second_observable):
    return np.real(np.trace(unitary.conj().T @ first_observable @ unitary @ second_observable)) / unitary.shape[0]

def test_qsc_noobs_r1_disjoint_combinations_empty_and_overlapping_s3_1():
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []
    assert _disjoint_nc2_combinations([(0, 1), (1, 2)]) == []
    assert _disjoint_nc2_combinations([(0, 1), (2, 3)]) == [((0, 1), (2, 3))]

def test_qsc_noobs_r1_timestep_factoring_preserves_complex_two_qubit_gate_s3_2():
    q0, q1, q2 = cirq.LineQubit.range(3)
    phase = cirq.ZPowGate(exponent=0.37, global_shift=-0.5).on(q0)
    fsim = cirq.FSimGate(0.37, 0.73).on(q0, q1)
    circuit = cirq.Circuit(cirq.Moment(phase), cirq.Moment(fsim))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_qubit_ops) == 1
    assert two_qubit_ops[0] == [fsim]
    assert len(single_qubit_ops) == 1
    assert single_qubit_ops[0] == [phase]
    expected_fsim = np.array([[1, 0, 0, 0], [0, np.cos(0.37), -1j * np.sin(0.37), 0], [0, -1j * np.sin(0.37), np.cos(0.37), 0], [0, 0, 0, np.exp(-1j * 0.73)]], dtype=complex)
    np.testing.assert_allclose(cirq.unitary(cirq.FSimGate(0.37, 0.73)), expected_fsim, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_intermediate_custom_key_measurement_rejected_s3_3():
    q0, q1, q2 = cirq.LineQubit.range(3)
    measurement = cirq.measure(q0, q1, q2, key='intermediate-register')
    circuit = cirq.Circuit(cirq.Moment(measurement), cirq.Moment(cirq.X(q0)))
    with pytest.raises(ValueError, match='custom key are not supported'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_qsc_noobs_r1_route_circuit_inserts_edge_swaps_and_tracks_mapping_s3_4():
    q0, q1, q2 = cirq.LineQubit.range(3)
    device = nx.Graph()
    device.add_edges_from([(q0, q1), (q1, q2)])
    circuit = cirq.Circuit(cirq.Moment(cirq.X(q1)), cirq.Moment(cirq.FSimGate(0.37, 0.73).on(q0, q2)))
    router = RouteCQC(device)
    routed, initial_mapping, final_mapping = router.route_circuit(circuit, initial_mapper=_IdentityInitialMapper(), tag_inserted_swaps=True)
    assert initial_mapping == {q0: q0, q1: q1, q2: q2}
    assert final_mapping != initial_mapping
    assert set(final_mapping) == {q0, q1, q2}
    assert set(final_mapping.values()) == {q0, q1, q2}
    tagged_swaps = [op for op in routed.all_operations() if op.gate == cirq.SWAP and any((isinstance(tag, ops.RoutingSwapTag) for tag in op.tags))]
    assert tagged_swaps
    assert all((device.has_edge(op.qubits[0], op.qubits[1]) for op in tagged_swaps))
    assert all((device.has_edge(op.qubits[0], op.qubits[1]) for op in routed.all_operations() if len(op.qubits) == 2 and op.gate != cirq.SWAP))
    expected_swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    for tagged_swap in tagged_swaps:
        np.testing.assert_allclose(cirq.unitary(tagged_swap), expected_swap, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_route_rejects_operations_on_more_than_two_qubits_s3_5():
    q0, q1, q2 = cirq.LineQubit.range(3)
    device = nx.Graph()
    device.add_edges_from([(q0, q1), (q1, q2)])
    circuit = cirq.Circuit(cirq.TOFFOLI(q0, q1, q2))
    with pytest.raises(ValueError, match='only have ops that act on 1 or 2 qubits'):
        RouteCQC(device).route_circuit(circuit)

def test_qsc_noobs_r1_non_strongly_connected_directed_device_contract_s3_6():
    q0, q1 = cirq.LineQubit.range(2)
    device = nx.DiGraph()
    device.add_edge(q0, q1)
    router = RouteCQC(device)
    circuit = cirq.Circuit(cirq.CNOT(q0, q1))
    with pytest.raises(nx.NetworkXError, match='strongly connected|infinite path'):
        router.route_circuit(circuit)
    with pytest.raises(nx.NetworkXError, match='strongly connected|infinite path'):
        router(circuit)

def test_qsc_noobs_r1_route_cqc_equality_compares_device_graphs_s3_7():
    q0, q1 = cirq.LineQubit.range(2)
    first_graph = nx.Graph()
    first_graph.add_edge(q0, q1)
    second_graph = nx.Graph()
    second_graph.add_edge(q0, q1)
    different_graph = nx.Graph()
    different_graph.add_edge(q0, q1)
    different_graph.add_edge(q1, cirq.LineQubit(2))
    assert RouteCQC(first_graph) == RouteCQC(second_graph)
    assert RouteCQC(first_graph) != RouteCQC(different_graph)

# === Segment 4 ===
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq import ops
from cirq.transformers.routing import mapping_manager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

class _IdentityInitialMapper_s4:

    def initial_mapping(self, circuit):
        return {qubit: qubit for qubit in sorted(circuit.all_qubits())}

def _permutation_from_logical_to_physical_s4(mapping):
    logical_qubits = sorted(mapping)
    physical_qubits = sorted(set(mapping.values()))
    permutation = np.zeros((len(physical_qubits), len(logical_qubits)), dtype=complex)
    for logical_index, logical_qubit in enumerate(logical_qubits):
        physical_index = physical_qubits.index(mapping[logical_qubit])
        permutation[physical_index, logical_index] = 1.0
    return (permutation, logical_qubits, physical_qubits)

def _two_qubit_pauli_product_s4(first, second):
    return np.kron(first, second)

def _heisenberg_transfer_s4(unitary, first_observable, second_observable):
    return np.real(np.trace(unitary.conj().T @ first_observable @ unitary @ second_observable)) / unitary.shape[0]

def _pauli_transfer_matrix(unitary):
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
    observables = [_two_qubit_pauli_product_s4(first, second) for first in (identity, pauli_x, pauli_y, pauli_z) for second in (identity, pauli_x, pauli_y, pauli_z)]
    dimension = unitary.shape[0]
    return np.array([[_heisenberg_transfer_s4(unitary, first, second) for second in observables] for first in observables], dtype=float)

def test_qsc_noobs_r1_disjoint_combinations_exact_membership_s4_1():
    pairs = [(0, 1), (1, 2), (2, 3)]
    combinations = _disjoint_nc2_combinations(pairs)
    assert combinations == [((0, 1), (2, 3))]
    assert all((set(left).isdisjoint(right) for left, right in combinations))
    assert len(combinations) == len(set(combinations))

def test_qsc_noobs_r1_intermediate_three_qubit_measurement_is_split_s4_2():
    q0, q1, q2 = cirq.LineQubit.range(3)
    measurement = cirq.measure(q0, q1, q2)
    circuit = cirq.Circuit(cirq.Moment(measurement), cirq.Moment(cirq.X(q0)))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[]]
    assert len(single_qubit_ops) == 1
    assert [op.qubits for op in single_qubit_ops[0][:3]] == [(q0,), (q1,), (q2,)]
    assert all((cirq.is_measurement(op) for op in single_qubit_ops[0][:3]))
    assert single_qubit_ops[0][3] == cirq.X(q0)

def test_qsc_noobs_r1_final_custom_key_three_qubit_measurement_is_preserved_s4_3():
    q0, q1, q2 = cirq.LineQubit.range(3)
    measurement = cirq.measure(q0, q1, q2, key='terminal-register')
    circuit = cirq.Circuit(cirq.Moment(measurement))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[measurement]]
    assert single_qubit_ops[0][0].gate.key == 'terminal-register'

def test_qsc_noobs_r1_route_circuit_preserves_phase_rich_unitary_semantics_s4_4():
    q0, q1 = cirq.LineQubit.range(2)
    device = nx.Graph()
    device.add_edge(q0, q1)
    phase_gate = cirq.ZPowGate(exponent=0.37, global_shift=-0.5)
    fsim_gate = cirq.FSimGate(0.37, 0.73)
    circuit = cirq.Circuit(cirq.Moment(phase_gate.on(q0)), cirq.Moment(fsim_gate.on(q0, q1)))
    router = RouteCQC(device)
    routed, initial_mapping, final_mapping = router.route_circuit(circuit, initial_mapper=_IdentityInitialMapper_s4())
    assert initial_mapping == {q0: q0, q1: q1}
    assert final_mapping == initial_mapping
    assert all((device.has_edge(op.qubits[0], op.qubits[1]) for op in routed.all_operations() if len(op.qubits) == 2))
    original_unitary = cirq.unitary(circuit)
    routed_unitary = cirq.unitary(routed)
    expected_phase = np.diag([1.0, np.exp(1j * np.pi * 0.37)])
    expected_fsim = np.array([[1, 0, 0, 0], [0, np.cos(0.37), -1j * np.sin(0.37), 0], [0, -1j * np.sin(0.37), np.cos(0.37), 0], [0, 0, 0, np.exp(-1j * 0.73)]], dtype=complex)
    phase_on_q0 = np.kron(expected_phase, np.eye(2))
    reference = expected_fsim @ phase_on_q0
    original_overlap = abs(np.trace(reference.conj().T @ original_unitary)) / original_unitary.shape[0]
    np.testing.assert_allclose(original_overlap, 1.0, rtol=1e-06, atol=1e-07)
    routed_overlap = abs(np.trace(reference.conj().T @ routed_unitary)) / routed_unitary.shape[0]
    np.testing.assert_allclose(routed_overlap, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_pauli_transfer_matrix(routed_unitary), _pauli_transfer_matrix(reference), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_cost_function_is_exact_and_restores_mapping_s4_5():
    q0, q1, q2 = cirq.LineQubit.range(3)
    device = nx.Graph()
    device.add_edges_from([(q0, q1), (q1, q2)])
    mm = mapping_manager.MappingManager(device, {q0: q0, q1: q1, q2: q2})
    i0 = mm.logical_qid_to_int[q0]
    i1 = mm.logical_qid_to_int[q1]
    i2 = mm.logical_qid_to_int[q2]
    cost = RouteCQC._cost(mm, ((i0, i1),), [(i0, i2)])
    assert cost == (1, 1)
    assert int(mm.logical_to_physical[i0]) == 0
    assert int(mm.logical_to_physical[i1]) == 1
    assert int(mm.logical_to_physical[i2]) == 2

# === Segment 5 ===
import itertools
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def test_qsc_noobs_r2_directed_route_replaces_inserted_swap_with_directional_gates_s5_1():
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.DiGraph([(q0, q1), (q1, q2), (q2, q0)])

    class IdentityInitialMapper(cirq.AbstractInitialMapper):

        def initial_mapping(self, circuit):
            return {q0: q0, q1: q1, q2: q2}
    rng = np.random.default_rng(42)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    unitary = q * phases
    matrix_gate = cirq.MatrixGate(unitary, qid_shape=(2, 2))
    np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(4), rtol=1e-06, atol=1e-07)
    circuit = cirq.Circuit(matrix_gate.on(q0, q2))
    routed, initial_mapping, final_mapping = RouteCQC(device_graph).route_circuit(circuit, initial_mapper=IdentityInitialMapper(), tag_inserted_swaps=True)
    operations = list(routed.all_operations())
    cnot_operations = [op for op in operations if op.gate == cirq.CNOT]
    matrix_operations = [op for op in operations if isinstance(op.gate, cirq.MatrixGate)]
    assert cnot_operations, 'routing must insert a directional SWAP decomposition'
    assert len(matrix_operations) == 1
    assert not any((op.gate == cirq.SWAP for op in operations))
    for op in cnot_operations:
        control, target = op.qubits
        assert device_graph.has_edge(control, target)
        assert cirq.RoutingSwapTag() in op.tags
    routed_matrix_op = matrix_operations[0]
    np.testing.assert_allclose(cirq.unitary(routed_matrix_op.gate), unitary, rtol=1e-06, atol=1e-07)
    assert routed_matrix_op.qubits == (final_mapping[q0], final_mapping[q2])
    assert initial_mapping == {q0: q0, q1: q1, q2: q2}
    assert set(final_mapping) == {q0, q1, q2}
    assert final_mapping[q0] != q0

def test_qsc_noobs_r2_route_falls_back_to_brute_force_shortest_path_s5_2(monkeypatch):
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.Graph([(q0, q1), (q1, q2)])

    class IdentityInitialMapper(cirq.AbstractInitialMapper):

        def initial_mapping(self, circuit):
            return {q0: q0, q1: q1, q2: q2}
    monkeypatch.setattr(RouteCQC, '_choose_single_swap', classmethod(lambda cls, *args, **kwargs: None))
    monkeypatch.setattr(RouteCQC, '_choose_pair_of_swaps', classmethod(lambda cls, *args, **kwargs: None))
    circuit = cirq.Circuit(cirq.CNOT(q0, q2))
    routed, initial_mapping, final_mapping = RouteCQC(device_graph).route_circuit(circuit, initial_mapper=IdentityInitialMapper())
    operations = list(routed.all_operations())
    swap_operations = [op for op in operations if op.gate == cirq.SWAP]
    cnot_operations = [op for op in operations if op.gate == cirq.CNOT]
    assert swap_operations == [cirq.SWAP(q0, q1)]
    assert cnot_operations == [cirq.CNOT(q1, q2)]
    assert initial_mapping == {q0: q0, q1: q1, q2: q2}
    assert final_mapping == {q0: q1, q1: q0, q2: q2}
    assert device_graph.has_edge(*cnot_operations[0].qubits)
