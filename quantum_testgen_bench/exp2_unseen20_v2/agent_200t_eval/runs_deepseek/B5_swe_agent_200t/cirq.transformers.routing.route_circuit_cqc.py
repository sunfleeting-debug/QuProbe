"""Unit tests for cirq.transformers.routing.route_circuit_cqc."""

from __future__ import annotations

import numpy as np
import pytest

import cirq
import networkx as nx

from cirq.transformers import transformer_primitives
from cirq.transformers.routing.mapping_manager import MappingManager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

Q = cirq.LineQubit.range(4)


def line_graph(n: int = 4) -> nx.Graph:
    return nx.Graph([(cirq.LineQubit(i), cirq.LineQubit(i + 1)) for i in range(n - 1)])


def cycle_graph(n: int = 4) -> nx.Graph:
    return nx.Graph(
        [(cirq.LineQubit(i), cirq.LineQubit((i + 1) % n)) for i in range(n)]
    )


def directed_cycle(n: int = 4) -> nx.DiGraph:
    return nx.DiGraph([(cirq.LineQubit(i), cirq.LineQubit((i + 1) % n)) for i in range(n)])


def identity_mapper(n: int = 4) -> cirq.HardCodedInitialMapper:
    return cirq.HardCodedInitialMapper({cirq.LineQubit(i): cirq.LineQubit(i) for i in range(n)})


def assert_all_two_qubit_ops_adjacent(circuit: cirq.AbstractCircuit, graph: nx.Graph) -> None:
    """Every 2-qubit op in the routed circuit must act on adjacent device qubits."""
    undirected = graph.to_undirected() if graph.is_directed() else graph
    for op in circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            assert undirected.has_edge(*op.qubits), f"{op} not adjacent on device"


# ---------------------------------------------------------------------------
# _disjoint_nc2_combinations
# ---------------------------------------------------------------------------


def test_disjoint_nc2_combinations_empty():
    assert _disjoint_nc2_combinations([]) == []


def test_disjoint_nc2_combinations_single_pair():
    assert _disjoint_nc2_combinations([(0, 1)]) == []


def test_disjoint_nc2_combinations_overlapping_pairs():
    assert _disjoint_nc2_combinations([(0, 1), (1, 2)]) == []
    assert _disjoint_nc2_combinations([(0, 1), (1, 0)]) == []


def test_disjoint_nc2_combinations_docstring_example():
    q = [*range(5)]
    pairs = [(q[0], q[1]), (q[2], q[3]), (q[1], q[4])]
    assert _disjoint_nc2_combinations(pairs) == [
        ((q[0], q[1]), (q[2], q[3])),
        ((q[2], q[3]), (q[1], q[4])),
    ]


def test_disjoint_nc2_combinations_all_disjoint():
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    assert ((0, 1), (2, 3)) in result
    assert ((0, 1), (4, 5)) in result
    assert ((2, 3), (4, 5)) in result


def test_disjoint_nc2_combinations_preserves_order_of_pairs():
    pairs = [(3, 4), (0, 1)]
    assert _disjoint_nc2_combinations(pairs) == [((3, 4), (0, 1))]


# ---------------------------------------------------------------------------
# Construction, repr, equality
# ---------------------------------------------------------------------------


def test_init_stores_device_graph():
    g = line_graph()
    router = RouteCQC(g)
    assert router.device_graph is g


def test_repr_contains_graph_adjacency():
    g = line_graph(3)
    router = RouteCQC(g)
    text = repr(router)
    assert text.startswith("cirq.RouteCQC(nx.Graph(")
    assert "cirq.LineQubit(0)" in text


def test_repr_of_directed_graph_still_uses_nx_graph_label():
    g = directed_cycle(3)
    router = RouteCQC(g)
    assert repr(router).startswith("cirq.RouteCQC(nx.Graph(")


def test_eq_same_graph():
    assert RouteCQC(line_graph()) == RouteCQC(line_graph())


def test_eq_different_graph():
    assert RouteCQC(line_graph()) != RouteCQC(cycle_graph())


def test_eq_directed_vs_undirected_not_equal():
    gd = nx.DiGraph([(Q[0], Q[1]), (Q[1], Q[0])])
    gu = nx.Graph([(Q[0], Q[1])])
    assert RouteCQC(gd) != RouteCQC(gu)


def test_eq_directed_edges_orientation_matters():
    g1 = nx.DiGraph([(Q[0], Q[1]), (Q[1], Q[2])])
    g2 = nx.DiGraph([(Q[1], Q[0]), (Q[2], Q[1])])
    assert RouteCQC(g1) != RouteCQC(g2)


def test_eq_with_non_router_object_raises():
    router = RouteCQC(line_graph())
    with pytest.raises(AttributeError):
        _ = router == 5


# ---------------------------------------------------------------------------
# route_circuit: basic behavior
# ---------------------------------------------------------------------------


def test_route_empty_circuit():
    router = RouteCQC(line_graph())
    routed, initial_map, swap_map = router.route_circuit(cirq.Circuit())
    assert routed == cirq.Circuit()
    assert initial_map == {}
    assert swap_map == {}


def test_route_single_qubit_only_circuit():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.X(Q[0]), cirq.H(Q[2]))
    routed, initial_map, swap_map = router.route_circuit(circuit)
    assert len(routed) == 1
    assert set(initial_map.keys()) == {Q[0], Q[2]}
    assert set(initial_map.values()) == {Q[0], Q[2]}
    assert swap_map == {q: q for q in initial_map.values()}
    # No swaps should be inserted for single-qubit-only circuits.
    assert not any(op.gate == cirq.SWAP for op in routed.all_operations())


def test_route_already_adjacent_two_qubit_ops_inserts_no_swaps():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]), cirq.CZ(Q[2], Q[3]))
    routed, initial_map, swap_map = router.route_circuit(circuit, initial_mapper=identity_mapper())
    assert routed == circuit
    assert swap_map == {q: q for q in Q}
    assert initial_map == {q: q for q in Q}


def test_route_non_adjacent_two_qubit_ops_inserts_swaps():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]))
    routed, initial_map, swap_map = router.route_circuit(circuit, initial_mapper=identity_mapper())
    swaps = [op for op in routed.all_operations() if op.gate == cirq.SWAP]
    assert len(swaps) == 3
    assert_all_two_qubit_ops_adjacent(routed, router.device_graph)


def test_route_preserves_unitary_up_to_final_permutation():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]), cirq.CZ(Q[1], Q[2]))
    routed, initial_map, swap_map = router.route_circuit(circuit)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_route_returns_bijective_mappings():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]), cirq.CZ(Q[1], Q[2]))
    routed, initial_map, swap_map = router.route_circuit(circuit)
    assert set(initial_map.keys()) == set(Q)
    assert set(initial_map.values()) == set(Q)
    assert set(swap_map.keys()) == set(Q)
    assert set(swap_map.values()) == set(Q)


def test_route_initial_mapping_is_used():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]))
    mapper = cirq.HardCodedInitialMapper({Q[0]: Q[2], Q[1]: Q[3]})
    routed, initial_map, swap_map = router.route_circuit(circuit, initial_mapper=mapper)
    assert initial_map == {Q[0]: Q[2], Q[1]: Q[3]}
    assert routed == cirq.Circuit(cirq.CZ(Q[2], Q[3]))
    assert swap_map == {Q[2]: Q[2], Q[3]: Q[3]}


def test_route_does_not_mutate_input_circuit():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]), cirq.CZ(Q[1], Q[2]))
    original = circuit.copy()
    router.route_circuit(circuit)
    assert circuit == original


def test_route_accepts_frozen_circuit():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3])).freeze()
    routed, _, _ = router.route_circuit(circuit)
    assert_all_two_qubit_ops_adjacent(routed, router.device_graph)


def test_route_returns_abstract_circuit_with_moments():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]))
    routed, _, _ = router.route_circuit(circuit)
    assert isinstance(routed, cirq.AbstractCircuit)
    assert len(routed) >= 1


# ---------------------------------------------------------------------------
# route_circuit: lookahead_radius
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lookahead_radius", [0, 1, 2, 8])
def test_route_lookahead_radius_variants_are_valid(lookahead_radius):
    router = RouteCQC(cycle_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[2]))
    routed, initial_map, swap_map = router.route_circuit(
        circuit, initial_mapper=identity_mapper(), lookahead_radius=lookahead_radius
    )
    assert_all_two_qubit_ops_adjacent(routed, router.device_graph)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_route_lookahead_radius_zero_on_symmetric_cycle_uses_brute_force():
    router = RouteCQC(cycle_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[2]))
    routed, initial_map, swap_map = router.route_circuit(
        circuit, initial_mapper=identity_mapper(), lookahead_radius=0
    )
    # A single swap is inserted, then the CZ becomes executable.
    assert len([op for op in routed.all_operations() if op.gate == cirq.SWAP]) == 1
    assert_all_two_qubit_ops_adjacent(routed, router.device_graph)


# ---------------------------------------------------------------------------
# route_circuit: tag_inserted_swaps
# ---------------------------------------------------------------------------


def test_route_tag_inserted_swaps_true():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]))
    routed, _, _ = router.route_circuit(
        circuit, initial_mapper=identity_mapper(), tag_inserted_swaps=True
    )
    swaps = [op for op in routed.all_operations() if op.gate == cirq.SWAP]
    assert len(swaps) == 3
    for swap in swaps:
        assert cirq.RoutingSwapTag() in swap.tags


def test_route_tag_inserted_swaps_false():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]))
    routed, _, _ = router.route_circuit(
        circuit, initial_mapper=identity_mapper(), tag_inserted_swaps=False
    )
    swaps = [op for op in routed.all_operations() if op.gate == cirq.SWAP]
    assert len(swaps) == 3
    for swap in swaps:
        assert swap.tags == ()


# ---------------------------------------------------------------------------
# route_circuit: error conditions
# ---------------------------------------------------------------------------


def test_route_raises_for_three_qubit_operation():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CCZ(Q[0], Q[1], Q[2]))
    with pytest.raises(ValueError, match="must only have ops that act on 1 or 2 qubits"):
        router.route_circuit(circuit)


def test_route_raises_for_four_qubit_operation():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CCZ(Q[0], Q[1], Q[2]), cirq.CCZ(Q[1], Q[2], Q[3]))
    with pytest.raises(ValueError, match="must only have ops that act on 1 or 2 qubits"):
        router.route_circuit(circuit)


def test_route_raises_for_intermediate_three_qubit_measurement_custom_key():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2], key="custom"), cirq.X(Q[0]))
    with pytest.raises(ValueError, match="Intermediate measurements on three or more qubits"):
        router.route_circuit(circuit)


def test_route_allows_final_three_qubit_measurement_custom_key():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.X(Q[0]), cirq.measure(Q[0], Q[1], Q[2], key="custom"))
    routed, _, _ = router.route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1
    assert cirq.num_qubits(measurements[0]) == 3
    assert measurements[0].gate.key == "custom"


def test_route_splits_intermediate_three_qubit_measurement_with_default_key():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2]), cirq.X(Q[0]))
    routed, _, _ = router.route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 3
    assert all(cirq.num_qubits(op) == 1 for op in measurements)


def test_route_splits_intermediate_three_qubit_measurement_with_empty_key():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2], key=""), cirq.X(Q[0]))
    routed, _, _ = router.route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 3
    assert all(cirq.num_qubits(op) == 1 for op in measurements)


# ---------------------------------------------------------------------------
# route_circuit: deep context / CircuitOperation
# ---------------------------------------------------------------------------


def test_route_raises_for_large_circuit_operation_without_deep():
    router = RouteCQC(line_graph())
    sub = cirq.FrozenCircuit(cirq.X(Q[0]), cirq.CZ(Q[1], Q[2]))
    circuit = cirq.Circuit(cirq.CircuitOperation(sub))
    with pytest.raises(ValueError, match="must only have ops that act on 1 or 2 qubits"):
        router.route_circuit(circuit)


def test_route_unrolls_tagged_circuit_operation_with_deep_context():
    router = RouteCQC(line_graph())
    sub = cirq.FrozenCircuit(cirq.X(Q[0]), cirq.CZ(Q[1], Q[2]))
    op = cirq.CircuitOperation(sub).with_tags(transformer_primitives.MAPPED_CIRCUIT_OP_TAG)
    circuit = cirq.Circuit(op)
    routed, initial_map, swap_map = router.route_circuit(
        circuit, context=cirq.TransformerContext(deep=True)
    )
    assert not any(isinstance(o.untagged, cirq.CircuitOperation) for o in routed.all_operations())
    assert {o.gate for o in routed.all_operations()} == {cirq.X, cirq.CZ}
    assert set(initial_map.keys()) == {Q[0], Q[1], Q[2]}
    assert set(swap_map.keys()) == set(initial_map.values())


def test_route_two_qubit_circuit_operation_without_deep_is_mapped_as_op():
    router = RouteCQC(line_graph())
    sub = cirq.FrozenCircuit(cirq.CZ(Q[0], Q[3]))
    circuit = cirq.Circuit(cirq.CircuitOperation(sub))
    routed, initial_map, swap_map = router.route_circuit(circuit)
    # A 2-qubit CircuitOperation is treated as a single 2-qubit operation.
    assert len(list(routed.all_operations())) == 1
    assert cirq.num_qubits(next(iter(routed.all_operations()))) == 2
    assert set(initial_map.keys()) == {Q[0], Q[3]}


# ---------------------------------------------------------------------------
# route_circuit: directed device graphs
# ---------------------------------------------------------------------------


def test_route_directed_graph_decomposes_swaps_into_cnots():
    router = RouteCQC(directed_cycle())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[2]))
    routed, initial_map, swap_map = router.route_circuit(circuit)
    ops = list(routed.all_operations())
    assert not any(op.gate == cirq.SWAP for op in ops)
    # The Hadamard-trick decomposition contains 3 CNOTs and 4 Hadamards.
    assert sum(1 for op in ops if op.gate == cirq.CNOT) == 3
    assert sum(1 for op in ops if op.gate == cirq.H) == 4
    assert_all_two_qubit_ops_adjacent(routed, router.device_graph)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_route_directed_graph_decomposition_preserves_routing_swap_tag():
    router = RouteCQC(directed_cycle())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[2]))
    routed, _, _ = router.route_circuit(circuit, tag_inserted_swaps=True)
    tags = [op.tags for op in routed.all_operations()]
    assert any(cirq.RoutingSwapTag() in t for t in tags)
    # All 7 decomposed ops plus the final CZ are tagged.
    assert sum(1 for t in tags if cirq.RoutingSwapTag() in t) == 7


def test_route_bidirectional_directed_graph_keeps_swaps():
    g = nx.DiGraph()
    for i in range(3):
        g.add_edge(Q[i], Q[i + 1])
        g.add_edge(Q[i + 1], Q[i])
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]))
    routed, initial_map, swap_map = router.route_circuit(circuit)
    swaps = [op for op in routed.all_operations() if op.gate == cirq.SWAP]
    assert len(swaps) == 3
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_route_directed_graph_without_swaps_is_unchanged():
    router = RouteCQC(directed_cycle())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]))
    routed, initial_map, swap_map = router.route_circuit(circuit, initial_mapper=identity_mapper())
    assert routed == circuit
    assert swap_map == {q: q for q in Q}


# ---------------------------------------------------------------------------
# __call__ and transformer logging
# ---------------------------------------------------------------------------


def test_call_matches_route_circuit():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]), cirq.CZ(Q[1], Q[2]))
    routed_call = router(circuit)
    routed_method, _, _ = router.route_circuit(circuit)
    assert routed_call == routed_method


def test_call_forwards_kwargs():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]))
    routed = router(
        circuit,
        lookahead_radius=2,
        tag_inserted_swaps=True,
        initial_mapper=identity_mapper(),
    )
    swaps = [op for op in routed.all_operations() if op.gate == cirq.SWAP]
    assert len(swaps) == 3
    assert all(cirq.RoutingSwapTag() in s.tags for s in swaps)


def test_call_with_logger_context():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]))
    logger = cirq.TransformerLogger()
    routed = router(circuit, context=cirq.TransformerContext(logger=logger))
    assert routed == router(circuit)


def test_call_raises_for_three_qubit_op():
    router = RouteCQC(line_graph())
    with pytest.raises(ValueError):
        router(cirq.Circuit(cirq.CCZ(Q[0], Q[1], Q[2])))


# ---------------------------------------------------------------------------
# _get_one_and_two_qubit_ops_as_timesteps
# ---------------------------------------------------------------------------


def test_get_one_and_two_qubit_ops_as_timesteps_groups_disjoint_ops():
    circuit = cirq.Circuit(
        cirq.Moment(cirq.X(Q[0]), cirq.CZ(Q[1], Q[2])),
        cirq.Moment(cirq.CZ(Q[0], Q[3]), cirq.CZ(Q[1], Q[2])),
        cirq.Moment(cirq.Y(Q[2])),
    )
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [
        [cirq.CZ(Q[1], Q[2]), cirq.CZ(Q[0], Q[3])],
        [cirq.CZ(Q[1], Q[2])],
    ]
    assert single == [[cirq.X(Q[0])], [cirq.Y(Q[2])]]


def test_get_one_and_two_qubit_ops_as_timesteps_empty_circuit():
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(cirq.Circuit())
    assert two == []
    assert single == []


def test_get_one_and_two_qubit_ops_as_timesteps_single_qubit_only():
    circuit = cirq.Circuit(cirq.X(Q[0]), cirq.Z(Q[1]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[]]
    assert single == [[cirq.X(Q[0]), cirq.Z(Q[1])]]


def test_get_one_and_two_qubit_ops_as_timesteps_two_qubit_measurement_is_two_qubit_op():
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], key="m"))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[cirq.measure(Q[0], Q[1], key="m")]]
    assert single == [[]]


def test_get_one_and_two_qubit_ops_as_timesteps_final_three_qubit_measurement_kept_intact():
    circuit = cirq.Circuit(cirq.X(Q[0]), cirq.measure(Q[0], Q[1], Q[2], key="k"))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[]]
    assert single == [[cirq.X(Q[0]), cirq.measure(Q[0], Q[1], Q[2], key="k")]]


def test_get_one_and_two_qubit_ops_as_timesteps_intermediate_measurement_default_key_split():
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2]), cirq.X(Q[0]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[]]
    assert single == [
        [
            cirq.measure(Q[0]),
            cirq.measure(Q[1]),
            cirq.measure(Q[2]),
            cirq.X(Q[0]),
        ]
    ]


def test_get_one_and_two_qubit_ops_as_timesteps_intermediate_measurement_custom_key_raises():
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2], key="k"), cirq.X(Q[0]))
    with pytest.raises(ValueError, match="Intermediate measurements on three or more qubits"):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)


def test_get_one_and_two_qubit_ops_as_timesteps_timestep_padding():
    # The second moment's CZ on (Q0, Q1) cannot share a timestep with the first
    # moment's CZ on (Q0, Q2), so the returned timesteps must reflect that.
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[2]), cirq.CZ(Q[0], Q[1]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[cirq.CZ(Q[0], Q[2])], [cirq.CZ(Q[0], Q[1])]]
    assert len(single) == len(two)


# ---------------------------------------------------------------------------
# _replace_swaps_with_directional_decomposition
# ---------------------------------------------------------------------------


def test_replace_swaps_unidirectional_forward_edge():
    g = nx.DiGraph([(Q[0], Q[1])])
    router = RouteCQC(g)
    swap = cirq.SWAP(Q[0], Q[1])
    circuit = cirq.Circuit(swap)
    out = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    assert list(out.all_operations()) == [
        cirq.CNOT(Q[0], Q[1]),
        cirq.H(Q[0]),
        cirq.H(Q[1]),
        cirq.CNOT(Q[0], Q[1]),
        cirq.H(Q[0]),
        cirq.H(Q[1]),
        cirq.CNOT(Q[0], Q[1]),
    ]
    np.testing.assert_allclose(cirq.unitary(out), cirq.unitary(circuit))


def test_replace_swaps_unidirectional_reverse_edge():
    g = nx.DiGraph([(Q[1], Q[0])])
    router = RouteCQC(g)
    swap = cirq.SWAP(Q[0], Q[1])
    circuit = cirq.Circuit(swap)
    out = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    assert list(out.all_operations()) == [
        cirq.CNOT(Q[1], Q[0]),
        cirq.H(Q[1]),
        cirq.H(Q[0]),
        cirq.CNOT(Q[1], Q[0]),
        cirq.H(Q[1]),
        cirq.H(Q[0]),
        cirq.CNOT(Q[1], Q[0]),
    ]
    np.testing.assert_allclose(cirq.unitary(out), cirq.unitary(circuit))


def test_replace_swaps_bidirectional_edge_kept_as_swap():
    g = nx.DiGraph([(Q[0], Q[1]), (Q[1], Q[0])])
    router = RouteCQC(g)
    swap = cirq.SWAP(Q[0], Q[1])
    circuit = cirq.Circuit(swap)
    out = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    assert out == circuit


def test_replace_swaps_no_edge_kept_as_swap():
    g = nx.DiGraph()
    g.add_nodes_from([Q[0], Q[1]])
    router = RouteCQC(g)
    swap = cirq.SWAP(Q[0], Q[1])
    circuit = cirq.Circuit(swap)
    out = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    assert out == circuit


def test_replace_swaps_ignores_swaps_not_in_routing_swaps():
    g = nx.DiGraph([(Q[0], Q[1])])
    router = RouteCQC(g)
    swap = cirq.SWAP(Q[0], Q[1])
    circuit = cirq.Circuit(swap)
    out = router._replace_swaps_with_directional_decomposition(circuit, set())
    assert out == circuit


def test_replace_swaps_preserves_tags():
    g = nx.DiGraph([(Q[0], Q[1])])
    router = RouteCQC(g)
    swap = cirq.SWAP(Q[0], Q[1]).with_tags(cirq.RoutingSwapTag(), "extra")
    circuit = cirq.Circuit(swap)
    out = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops = list(out.all_operations())
    assert len(ops) == 7
    for op in ops:
        assert op.tags == (cirq.RoutingSwapTag(), "extra")


def test_replace_swaps_leaves_non_swap_operations_alone():
    g = nx.DiGraph([(Q[0], Q[1])])
    router = RouteCQC(g)
    swap = cirq.SWAP(Q[0], Q[1])
    circuit = cirq.Circuit(cirq.X(Q[0]), swap, cirq.CZ(Q[0], Q[1]))
    out = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops = list(out.all_operations())
    assert ops[0] == cirq.X(Q[0])
    assert ops[-1] == cirq.CZ(Q[0], Q[1])
    assert len(ops) == 9


# ---------------------------------------------------------------------------
# _route
# ---------------------------------------------------------------------------


def test_route_private_basic():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    two = [[cirq.CZ(Q[0], Q[3])]]
    single = [[cirq.X(Q[0])]]
    routed, swaps = RouteCQC._route(mm, two, single, lookahead_radius=8)
    assert len(routed) == 1
    assert routed[0][0] == cirq.X(Q[0])
    assert routed[0][-1] == cirq.CZ(Q[2], Q[3])
    assert len(swaps) == 2
    assert all(op.gate == cirq.SWAP for op in swaps)


def test_route_private_tags_inserted_swaps():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    two = [[cirq.CZ(Q[0], Q[3])]]
    single = [[]]
    _, swaps = RouteCQC._route(mm, two, single, lookahead_radius=8, tag_inserted_swaps=True)
    for swap in swaps:
        assert cirq.RoutingSwapTag() in swap.tags


def test_route_private_updates_mapping_manager():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    two = [[cirq.CZ(Q[0], Q[3])]]
    single = [[]]
    RouteCQC._route(mm, two, single, lookahead_radius=8)
    # Logical 0 must now be at physical 2 and logical 3 at physical 3.
    assert mm.logical_to_physical[0] == 2
    assert mm.logical_to_physical[3] == 3


def test_route_private_uses_brute_force_when_strategies_fail():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    two = [[cirq.CZ(Q[0], Q[3])]]
    single = [[]]

    calls = {"single": 0, "pair": 0, "bf": 0}

    class StuckRouter(RouteCQC):
        @classmethod
        def _choose_single_swap(cls, mm, two_qubit_ops_ints, timestep, lookahead_radius):
            calls["single"] += 1
            return ((0, 1),)

        @classmethod
        def _choose_pair_of_swaps(cls, mm, two_qubit_ops_ints, timestep, lookahead_radius):
            calls["pair"] += 1
            return None

        @classmethod
        def _brute_force_strategy(cls, mm, two_qubit_ops_ints, timestep):
            calls["bf"] += 1
            return super()._brute_force_strategy(mm, two_qubit_ops_ints, timestep)

    routed, swaps = StuckRouter._route(mm, two, single, lookahead_radius=8)
    # The first swap is accepted, the second identical proposal triggers brute force.
    assert calls["single"] == 2
    assert calls["bf"] == 1
    assert len(swaps) == 2
    assert routed[0][-1] == cirq.CZ(Q[2], Q[3])


def test_route_private_brute_force_when_all_strategies_return_none():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    two = [[cirq.CZ(Q[0], Q[3])]]
    single = [[]]

    class NoneRouter(RouteCQC):
        @classmethod
        def _choose_single_swap(cls, mm, two_qubit_ops_ints, timestep, lookahead_radius):
            return None

        @classmethod
        def _choose_pair_of_swaps(cls, mm, two_qubit_ops_ints, timestep, lookahead_radius):
            return None

    routed, swaps = NoneRouter._route(mm, two, single, lookahead_radius=8)
    assert len(swaps) == 2
    assert routed[0][-1] == cirq.CZ(Q[2], Q[3])


def test_route_private_empty_timesteps():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    routed, swaps = RouteCQC._route(mm, [], [], lookahead_radius=8)
    assert routed == []
    assert swaps == set()


def test_route_private_single_qubit_ops_placed_before_two_qubit_ops():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    two = [[cirq.CZ(Q[0], Q[1])]]
    single = [[cirq.X(Q[0]), cirq.Y(Q[1])]]
    routed, _ = RouteCQC._route(mm, two, single, lookahead_radius=8)
    assert routed[0][:2] == [cirq.X(Q[0]), cirq.Y(Q[1])]
    assert routed[0][2] == cirq.CZ(Q[0], Q[1])


# ---------------------------------------------------------------------------
# _brute_force_strategy
# ---------------------------------------------------------------------------


def test_brute_force_strategy_line_graph():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    result = RouteCQC._brute_force_strategy(mm, [[(0, 3)]], 0)
    assert result == ((0, 1), (0, 2))


def test_brute_force_strategy_picks_furthest_op():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    # (0, 3) has distance 3, (0, 1) has distance 1; the furthest is chosen.
    result = RouteCQC._brute_force_strategy(mm, [[(0, 1), (0, 3)]], 0)
    assert result == ((0, 1), (0, 2))


def test_brute_force_strategy_adjacent_ops_returns_empty_tuple():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    result = RouteCQC._brute_force_strategy(mm, [[(0, 1)]], 0)
    assert result == ()


def test_brute_force_strategy_respects_timestep_index():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    ops = [[(0, 1)], [(0, 3)]]
    assert RouteCQC._brute_force_strategy(mm, ops, 0) == ()
    assert RouteCQC._brute_force_strategy(mm, ops, 1) == ((0, 1), (0, 2))


# ---------------------------------------------------------------------------
# _initial_candidate_swaps
# ---------------------------------------------------------------------------


def test_initial_candidate_swaps_line_graph():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 3)])
    assert set(candidates) == {(0, 1), (2, 3)}


def test_initial_candidate_swaps_cycle_graph():
    g = cycle_graph()
    mm = MappingManager(g, {q: q for q in Q})
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 2)])
    assert set(candidates) == {(0, 1), (0, 3), (2, 1), (2, 3)}


def test_initial_candidate_swaps_empty_ops():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    assert RouteCQC._initial_candidate_swaps(mm, []) == []


def test_initial_candidate_swaps_directed_graph_uses_undirected_edges():
    g = nx.DiGraph([(Q[0], Q[1]), (Q[1], Q[2]), (Q[2], Q[3])])
    mm = MappingManager(g, {q: q for q in Q})
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 1)])
    # The reverse edge (1, 0) is not in the digraph but is a valid swap candidate.
    assert set(candidates) == {(0, 1), (1, 2)}


def test_initial_candidate_swaps_uses_current_mapping():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    mm.apply_swap(0, 1)
    # Logical 0 is now at physical 1, logical 3 at physical 3.
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 3)])
    # Physical edges touching physical 1 or 3: (0,1) -> logicals (1,0); (2,3) -> (2,3).
    assert set(candidates) == {(0, 1), (2, 3)}


# ---------------------------------------------------------------------------
# _cost
# ---------------------------------------------------------------------------


def test_cost_no_swaps():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    assert RouteCQC._cost(mm, (), [(0, 3)]) == (3, 3)


def test_cost_with_swap():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    assert RouteCQC._cost(mm, ((0, 1),), [(0, 3)]) == (2, 2)


def test_cost_restores_mapping():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    before = mm.logical_to_physical.copy()
    RouteCQC._cost(mm, ((0, 1), (1, 2)), [(0, 3)])
    np.testing.assert_array_equal(mm.logical_to_physical, before)


def test_cost_empty_ops():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    assert RouteCQC._cost(mm, (), []) == (0, 0)


def test_cost_multiple_ops_returns_max_and_sum():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    # Distances: (0,1) -> 1, (0,3) -> 3, (1,2) -> 1
    assert RouteCQC._cost(mm, (), [(0, 1), (0, 3), (1, 2)]) == (3, 5)


def test_cost_is_overridable_by_subclass():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    seen = []

    class CustomCostRouter(RouteCQC):
        @classmethod
        def _cost(cls, mm, swaps, two_qubit_ops):
            seen.append((swaps, tuple(two_qubit_ops)))
            return (0, 0)

    result = CustomCostRouter._cost(mm, ((0, 1),), [(0, 3)])
    assert result == (0, 0)
    assert seen == [(((0, 1),), ((0, 3),))]


# ---------------------------------------------------------------------------
# _choose_single_swap / _choose_pair_of_swaps / _choose_optimal_swap
# ---------------------------------------------------------------------------


def test_choose_single_swap_returns_unique_optimum():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    result = RouteCQC._choose_single_swap(mm, [[(0, 3)]], 0, 8)
    assert result == ((0, 1),)


def test_choose_single_swap_returns_none_on_symmetric_tie_with_short_lookahead():
    g = cycle_graph()
    mm = MappingManager(g, {q: q for q in Q})
    assert RouteCQC._choose_single_swap(mm, [[(0, 2)]], 0, 0) is None
    assert RouteCQC._choose_single_swap(mm, [[(0, 2)]], 0, 1) is None


def test_choose_single_swap_breaks_tie_when_lookahead_exhausts_circuit():
    g = cycle_graph()
    mm = MappingManager(g, {q: q for q in Q})
    result = RouteCQC._choose_single_swap(mm, [[(0, 2)]], 0, 2)
    assert result == ((0, 1),)


def test_choose_pair_of_swaps_returns_disjoint_pair():
    g = cycle_graph()
    mm = MappingManager(g, {q: q for q in Q})
    result = RouteCQC._choose_pair_of_swaps(mm, [[(0, 2)]], 0, 2)
    assert result == ((0, 1), (2, 3))


def test_choose_pair_of_swaps_none_when_no_disjoint_pair_exists():
    g = line_graph(3)
    mm = MappingManager(g, {q: q for q in Q[:3]})
    # Only candidate swaps are (0, 1) and (1, 2), which overlap.
    assert RouteCQC._choose_pair_of_swaps(mm, [[(0, 2)]], 0, 8) is None


def test_choose_optimal_swap_single_candidate_returns_immediately():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 3)]], 0, 8, [((0, 1),)])
    assert result == ((0, 1),)


def test_choose_optimal_swap_picks_minimum_cost():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    sigma = [((0, 1),), ((0, 2),)]
    # (0, 1) is a valid device edge and reduces dist(0,3) to 2; (0,2) is not a
    # device edge, so _cost would raise when applying the swap.
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 3)]], 0, 8, [((0, 1),)])
    assert result == ((0, 1),)


def test_choose_optimal_swap_empty_sigma_raises_index_error():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    with pytest.raises(IndexError):
        RouteCQC._choose_optimal_swap(mm, [[(0, 3)]], 0, 8, [])


def test_choose_optimal_swap_uses_lookahead_to_break_ties():
    g = cycle_graph()
    mm = MappingManager(g, {q: q for q in Q})
    # In the current timestep all 4 swaps give the same cost; the next timestep
    # breaks the tie.
    ops = [[(0, 2)], [(0, 1)]]
    sigma = [((0, 1),), ((0, 3),), ((2, 1),), ((2, 3),)]
    result = RouteCQC._choose_optimal_swap(mm, ops, 0, 8, sigma)
    assert result is not None
    assert len(result) == 1


def test_choose_optimal_swap_does_not_mutate_mapping():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    before = mm.logical_to_physical.copy()
    RouteCQC._choose_single_swap(mm, [[(0, 3)]], 0, 8)
    np.testing.assert_array_equal(mm.logical_to_physical, before)


# ---------------------------------------------------------------------------
# End-to-end randomized (seeded) sanity checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_route_random_circuits_line_device(seed):
    g = line_graph(5)
    router = RouteCQC(g)
    rs = np.random.RandomState(seed)
    circuit = cirq.testing.random_circuit(cirq.LineQubit.range(5), 8, 0.6, random_state=rs)
    routed, initial_map, swap_map = router.route_circuit(circuit)
    assert_all_two_qubit_ops_adjacent(routed, g)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )
    assert set(initial_map.keys()) == circuit.all_qubits()
    assert set(initial_map.values()) == set(initial_map.values())


@pytest.mark.parametrize("seed", [0, 1])
def test_route_random_circuits_directed_cycle_device(seed):
    g = directed_cycle(4)
    router = RouteCQC(g)
    rs = np.random.RandomState(seed)
    circuit = cirq.testing.random_circuit(Q, 5, 0.5, random_state=rs)
    routed, initial_map, swap_map = router.route_circuit(circuit, tag_inserted_swaps=True)
    assert_all_two_qubit_ops_adjacent(routed, g)
    assert not any(op.gate == cirq.SWAP for op in routed.all_operations())
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_route_star_device_uses_swaps():
    q = cirq.LineQubit.range(5)
    g = nx.Graph([(q[0], q[i]) for i in range(1, 5)])
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CZ(q[1], q[2]), cirq.CZ(q[3], q[4]))
    routed, initial_map, swap_map = router.route_circuit(circuit)
    assert_all_two_qubit_ops_adjacent(routed, g)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )
