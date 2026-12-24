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
