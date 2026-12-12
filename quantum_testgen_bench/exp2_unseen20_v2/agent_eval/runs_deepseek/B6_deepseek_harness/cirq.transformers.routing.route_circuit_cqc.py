"""Deterministic unit tests for ``cirq.transformers.routing.route_circuit_cqc``.

The tests import the *installed* module (never ``target_source_readonly``) and cover
the public transformer surface (``RouteCQC``, ``route_circuit``), the module level
helper ``_disjoint_nc2_combinations`` and the private routing primitives
(``_get_one_and_two_qubit_ops_as_timesteps``, ``_initial_candidate_swaps``,
``_cost``, ``_brute_force_strategy``, ``_choose_*``, ``_route`` and the directed
graph swap decomposition).
"""

from __future__ import annotations

import networkx as nx
import pytest

import cirq
from cirq.transformers.routing import mapping_manager as _mm_module
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def line_graph(n: int) -> tuple[list[cirq.LineQubit], nx.Graph]:
    """Returns ``(qubits, path_graph)`` for an ``n`` qubit line device."""
    q = cirq.LineQubit.range(n)
    return q, nx.Graph([(q[i], q[i + 1]) for i in range(n - 1)])


def bidirected_line_graph(n: int) -> tuple[list[cirq.LineQubit], nx.DiGraph]:
    """Path graph in which every edge exists in both directions."""
    q = cirq.LineQubit.range(n)
    graph = nx.DiGraph()
    for i in range(n - 1):
        graph.add_edge(q[i], q[i + 1])
        graph.add_edge(q[i + 1], q[i])
    return q, graph


def directed_cycle(n: int) -> tuple[list[cirq.LineQubit], nx.DiGraph]:
    """Directed cycle ``0 -> 1 -> ... -> n-1 -> 0`` (strongly connected)."""
    q = cirq.LineQubit.range(n)
    graph = nx.DiGraph()
    for i in range(n):
        graph.add_edge(q[i], q[(i + 1) % n])
    return q, graph


class IdentityMapper(cirq.AbstractInitialMapper):
    """Initial mapper that places every logical qubit onto itself."""

    def initial_mapping(self, circuit: cirq.AbstractCircuit) -> dict[cirq.Qid, cirq.Qid]:
        return {qubit: qubit for qubit in circuit.all_qubits()}


def identity_manager(graph: nx.Graph) -> _mm_module.MappingManager:
    """Mapping manager that maps every device qubit onto itself."""
    q = sorted(graph.nodes, key=lambda x: int(x.x))
    return _mm_module.MappingManager(graph, {a: a for a in q})


def two_qubit_ops_are_on_edges(circuit: cirq.AbstractCircuit, graph: nx.Graph) -> bool:
    return all(
        graph.has_edge(*op.qubits) for op in circuit.all_operations() if cirq.num_qubits(op) == 2
    )


def num_swaps(circuit: cirq.AbstractCircuit) -> int:
    return sum(1 for op in circuit.all_operations() if isinstance(op.gate, cirq.SwapPowGate))


# --------------------------------------------------------------------------------------
# _disjoint_nc2_combinations
# --------------------------------------------------------------------------------------


def test_disjoint_nc2_combinations_docstring_example():
    q = [*range(5)]
    assert _disjoint_nc2_combinations([(q[0], q[1]), (q[2], q[3]), (q[1], q[4])]) == [
        ((q[0], q[1]), (q[2], q[3])),
        ((q[2], q[3]), (q[1], q[4])),
    ]


@pytest.mark.parametrize("pairs", [[], [(0, 1)], [(0, 1), (1, 0)]])
def test_disjoint_nc2_combinations_degenerate_inputs(pairs):
    # ``(0, 1)`` and ``(1, 0)`` share qubits, so there is no disjoint combination.
    assert _disjoint_nc2_combinations(pairs) == []


def test_disjoint_nc2_combinations_skips_overlapping_pairs():
    pairs = [(0, 1), (1, 2), (2, 3)]
    assert _disjoint_nc2_combinations(pairs) == [((0, 1), (2, 3))]


def test_disjoint_nc2_combinations_order_and_types():
    pairs = [(10, 11), (12, 13), (14, 15)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((10, 11), (12, 13)), ((10, 11), (14, 15)), ((12, 13), (14, 15))]
    assert all(isinstance(combo, tuple) and len(combo) == 2 for combo in result)


# --------------------------------------------------------------------------------------
# RouteCQC construction / equality / repr
# --------------------------------------------------------------------------------------


def test_init_stores_device_graph():
    q, graph = line_graph(4)
    router = RouteCQC(graph)
    assert router.device_graph is graph
    assert set(router.device_graph.nodes) == set(q)


def test_eq_ignores_edge_insertion_order():
    q, graph = line_graph(4)
    reordered = nx.Graph()
    for i in reversed(range(3)):
        reordered.add_edge(q[i], q[i + 1])
    assert RouteCQC(graph) == RouteCQC(reordered)
    assert not (RouteCQC(graph) != RouteCQC(reordered))


def test_eq_false_for_different_topologies():
    q, graph = line_graph(4)
    star = nx.Graph([(q[0], q[1]), (q[0], q[2]), (q[0], q[3])])
    assert RouteCQC(graph) != RouteCQC(star)
    assert not RouteCQC(graph) == RouteCQC(star)  # noqa: SIM300  (explicit __eq__ check)


def test_eq_compares_directed_and_undirected_graphs_as_different():
    q, _ = line_graph(3)
    undirected = nx.Graph([(q[0], q[1]), (q[1], q[2])])
    directed = nx.DiGraph([(q[0], q[1]), (q[1], q[2])])
    assert RouteCQC(undirected) != RouteCQC(directed)


def test_repr_round_trips_through_eval():
    q, graph = line_graph(4)
    router = RouteCQC(graph)
    text = repr(router)
    assert text.startswith('cirq.RouteCQC(nx.Graph(')
    assert eval(text, {'cirq': cirq, 'nx': nx}) == router  # noqa: S307


def test_route_cqc_is_unhashable_because_eq_is_defined():
    _, graph = line_graph(3)
    with pytest.raises(TypeError):
        hash(RouteCQC(graph))


def test_eq_raises_for_objects_without_a_device_graph():
    _, graph = line_graph(3)
    # ``__eq__`` compares device graphs directly, so comparing against an unrelated
    # object surfaces the missing attribute rather than silently returning False.
    with pytest.raises(AttributeError):
        RouteCQC(graph) == object()


# --------------------------------------------------------------------------------------
# Public routing behaviour
# --------------------------------------------------------------------------------------


def test_call_matches_route_circuit():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    router = RouteCQC(graph)
    assert router(circuit) == router.route_circuit(circuit)[0]


def test_call_forwards_keyword_arguments():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    router = RouteCQC(graph)
    assert router(circuit, tag_inserted_swaps=True) == router.route_circuit(
        circuit, tag_inserted_swaps=True
    )[0]


def test_call_forwards_initial_mapper_context_and_lookahead():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    router = RouteCQC(graph)
    kwargs = dict(
        lookahead_radius=3,
        initial_mapper=IdentityMapper(),
        context=cirq.TransformerContext(deep=True),
        tag_inserted_swaps=True,
    )
    assert router(circuit, **kwargs) == router.route_circuit(circuit, **kwargs)[0]
    # The forwarded arguments really take effect: the identity placement makes every
    # interaction adjacent, so no swap is required.
    assert num_swaps(router(circuit, **kwargs)) == 0


def test_route_circuit_does_not_mutate_input_circuit():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    snapshot = circuit.copy()
    RouteCQC(graph).route_circuit(circuit, tag_inserted_swaps=True)
    assert circuit == snapshot


def test_empty_circuit_returns_empty_circuit_and_maps():
    _, graph = line_graph(4)
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(cirq.Circuit())
    assert routed == cirq.Circuit()
    assert initial_map == {}
    assert swap_map == {}


def test_single_qubit_circuit_is_only_mapped():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.X(q[0]), cirq.Y(q[2])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit)
    assert num_swaps(routed) == 0
    assert set(initial_map) == {q[0], q[2]}
    assert set(initial_map.values()) <= set(q)
    # The routed circuit is the original circuit with qubits renamed by the initial map.
    assert routed == circuit.transform_qubits(initial_map)
    assert swap_map == {v: v for v in initial_map.values()}


def test_two_qubit_interactions_become_executable_on_the_device():
    q, graph = line_graph(3)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[1], q[2])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit)
    assert two_qubit_ops_are_on_edges(routed, graph)
    assert set(initial_map) == set(q)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_routing_inserts_swaps_for_long_range_gate():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit)
    assert num_swaps(routed) == 2
    assert two_qubit_ops_are_on_edges(routed, graph)
    # Initial mapping is what forces the long range interaction to be routed.
    assert initial_map != {a: a for a in q}
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_inserted_swaps_are_tagged_when_requested():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    router = RouteCQC(graph)
    tagged, _, _ = router.route_circuit(circuit, tag_inserted_swaps=True)
    untagged, _, _ = router.route_circuit(circuit, tag_inserted_swaps=False)

    tag = cirq.RoutingSwapTag()
    swap_ops = [op for op in tagged.all_operations() if isinstance(op.gate, cirq.SwapPowGate)]
    assert swap_ops and all(tag in op.tags for op in swap_ops)
    assert all(tuple(op.tags) == () for op in untagged.all_operations())
    # Tags do not change which qubits the routing acts on.
    assert num_swaps(tagged) == num_swaps(untagged) == 2


@pytest.mark.parametrize("lookahead_radius", [0, 1, 3, 8])
def test_routing_respects_device_adjacency_for_every_lookahead(lookahead_radius):
    q, graph = line_graph(6)
    circuit = cirq.testing.random_circuit(
        q, n_moments=8, op_density=0.7, random_state=0, gate_domain={cirq.CNOT: 2, cirq.X: 1}
    )
    routed, _, _ = RouteCQC(graph).route_circuit(circuit, lookahead_radius=lookahead_radius)
    assert two_qubit_ops_are_on_edges(routed, graph)
    assert num_swaps(routed) > 0


def test_routing_preserves_operation_multiplicity():
    q, graph = line_graph(6)
    circuit = cirq.testing.random_circuit(
        q, n_moments=6, op_density=0.6, random_state=1, gate_domain={cirq.CNOT: 2, cirq.X: 1}
    )

    def gate_counts(c: cirq.AbstractCircuit) -> dict:
        counts: dict = {}
        for op in c.all_operations():
            if isinstance(op.gate, cirq.SwapPowGate):
                continue
            key = op.gate
            counts[key] = counts.get(key, 0) + 1
        return counts

    routed, _, _ = RouteCQC(graph).route_circuit(circuit)
    assert gate_counts(routed) == gate_counts(circuit)


def test_routing_on_grid_device_is_adjacent_unitary_and_deterministic():
    grid_qubits = cirq.GridQubit.rect(2, 3)
    graph = nx.Graph()
    for a in grid_qubits:
        for b in grid_qubits:
            if a != b and abs(a.row - b.row) + abs(a.col - b.col) == 1:
                graph.add_edge(a, b)
    circuit = cirq.testing.random_circuit(
        grid_qubits,
        n_moments=8,
        op_density=0.7,
        random_state=3,
        gate_domain={cirq.CNOT: 2, cirq.X: 1},
    )
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit)
    assert two_qubit_ops_are_on_edges(routed, graph)
    assert num_swaps(routed) > 0
    assert set(initial_map) == set(grid_qubits)
    assert set(initial_map.values()) <= set(grid_qubits)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )
    again, _, _ = RouteCQC(graph).route_circuit(circuit)
    assert again == routed


def test_random_circuit_on_directed_cycle_is_adjacent_and_unitary():
    q, graph = directed_cycle(5)
    circuit = cirq.testing.random_circuit(
        q, n_moments=6, op_density=0.6, random_state=5, gate_domain={cirq.CNOT: 2, cirq.X: 1}
    )
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(
        circuit, tag_inserted_swaps=True
    )
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            assert graph.has_edge(*op.qubits)
    # Every directed edge is unidirectional, so every inserted SWAP is decomposed.
    assert not any(isinstance(op.gate, cirq.SwapPowGate) for op in routed.all_operations())
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


@pytest.mark.parametrize(
    'build',
    [
        lambda q: cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])]),
        lambda q: cirq.Circuit([cirq.CNOT(q[0], q[2]), cirq.CNOT(q[1], q[3])]),
        lambda q: cirq.Circuit([cirq.CNOT(q[0], q[3])]),
    ],
)
def test_unitary_is_preserved_up_to_final_permutation(build):
    q, graph = line_graph(4)
    circuit = build(q)
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_initial_map_keys_are_exactly_the_circuit_qubits():
    q, graph = line_graph(5)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[4]), cirq.X(q[2])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit)
    assert set(initial_map) == circuit.all_qubits()
    assert set(swap_map) == set(initial_map.values())
    assert set(swap_map.values()) == set(initial_map.values())
    assert set(routed.all_qubits()) == set(initial_map.values())


def test_routing_is_deterministic():
    q, graph = line_graph(6)
    circuit = cirq.testing.random_circuit(
        q, n_moments=8, op_density=0.7, random_state=0, gate_domain={cirq.CNOT: 2, cirq.X: 1}
    )
    first = RouteCQC(graph).route_circuit(circuit)
    second = RouteCQC(graph).route_circuit(circuit)
    assert first == second


def test_custom_initial_mapper_is_used():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])

    routed, initial_map, _ = RouteCQC(graph).route_circuit(
        circuit, initial_mapper=IdentityMapper()
    )
    assert initial_map == {a: a for a in q}
    # With the identity placement every interaction is already adjacent.
    assert num_swaps(routed) == 0
    assert two_qubit_ops_are_on_edges(routed, graph)


def test_tags_to_ignore_do_not_break_routing():
    q, graph = line_graph(4)
    tag = 'some_tag'
    tagged_cnot = cirq.CNOT(q[0], q[1]).with_tags(tag)
    circuit = cirq.Circuit([cirq.Moment([tagged_cnot, cirq.CNOT(q[2], q[3])])])
    routed, _, _ = RouteCQC(graph).route_circuit(
        circuit, context=cirq.TransformerContext(tags_to_ignore=(tag,))
    )
    assert two_qubit_ops_are_on_edges(routed, graph)
    assert any(tag in op.tags for op in routed.all_operations())


# --------------------------------------------------------------------------------------
# Error conditions
# --------------------------------------------------------------------------------------


def test_three_qubit_gate_raises_value_error():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CCX(q[0], q[1], q[2])])
    with pytest.raises(ValueError, match='must only have ops that act on 1 or 2 qubits'):
        RouteCQC(graph).route_circuit(circuit)


def test_three_qubit_measurement_in_last_moment_is_allowed():
    q, graph = line_graph(4)
    measurement = cirq.measure(q[0], q[1], q[2])
    circuit = cirq.Circuit([cirq.Moment([cirq.CNOT(q[0], q[1])]), cirq.Moment([measurement])])
    routed, initial_map, _ = RouteCQC(graph).route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1
    assert cirq.num_qubits(measurements[0]) == 3
    assert measurements[0].gate.key == measurement.gate.key
    assert set(measurements[0].qubits) == {initial_map[q[0]], initial_map[q[1]], initial_map[q[2]]}


def test_intermediate_three_qubit_measurement_with_custom_key_raises():
    q, graph = line_graph(4)
    circuit = cirq.Circuit(
        cirq.Moment([cirq.measure(q[0], q[1], q[2], key='custom')]),
        cirq.Moment([cirq.X(q[3])]),
    )
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        RouteCQC(graph).route_circuit(circuit)


def test_intermediate_three_qubit_measurement_default_key_is_split():
    q, graph = line_graph(4)
    circuit = cirq.Circuit(
        cirq.Moment([cirq.measure(q[0], q[1], q[2])]), cirq.Moment([cirq.X(q[3])])
    )
    routed, initial_map, _ = RouteCQC(graph).route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 3
    assert all(cirq.num_qubits(op) == 1 for op in measurements)
    assert {op.qubits[0] for op in measurements} == {
        initial_map[q[0]],
        initial_map[q[1]],
        initial_map[q[2]],
    }


def test_intermediate_three_qubit_measurement_explicit_empty_key_is_split():
    q, graph = line_graph(4)
    measurement = cirq.measure(q[0], q[1], q[2], key='')
    assert measurement.gate.key == ''
    circuit = cirq.Circuit(cirq.Moment([measurement]), cirq.Moment([cirq.X(q[3])]))
    routed, _, _ = RouteCQC(graph).route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert [op.gate.key for op in measurements] == ['q(0)', 'q(1)', 'q(2)']


def test_intermediate_three_qubit_measurement_explicit_default_key_is_split():
    q, graph = line_graph(4)
    default_key = cirq.measure(q[0], q[1], q[2]).gate.key
    assert default_key == 'q(0),q(1),q(2)'
    measurement = cirq.measure(q[0], q[1], q[2], key=default_key)
    circuit = cirq.Circuit(cirq.Moment([measurement]), cirq.Moment([cirq.X(q[3])]))
    routed, _, _ = RouteCQC(graph).route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert [op.gate.key for op in measurements] == ['q(0)', 'q(1)', 'q(2)']


def test_last_moment_measurement_with_custom_key_is_kept_whole():
    q, graph = line_graph(4)
    measurement = cirq.measure(q[0], q[1], q[2], key='custom')
    # The last-moment exemption takes precedence over the custom-key restriction.
    circuit = cirq.Circuit([cirq.Moment([measurement])])
    routed, initial_map, _ = RouteCQC(graph).route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1
    assert measurements[0].gate.key == 'custom'
    assert set(measurements[0].qubits) == {initial_map[q[i]] for i in range(3)}


def test_two_qubit_measurement_is_routed_to_adjacent_qubits():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.measure(q[0], q[2], key='m')])
    routed, initial_map, _ = RouteCQC(graph).route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1
    assert cirq.num_qubits(measurements[0]) == 2
    assert measurements[0].gate.key == 'm'
    assert graph.has_edge(*measurements[0].qubits)
    assert set(measurements[0].qubits) == {initial_map[q[0]], initial_map[q[2]]}


@pytest.mark.parametrize("deep", [False, True])
def test_three_qubit_circuit_operation_raises(deep):
    q, graph = line_graph(4)
    circuit_op = cirq.CircuitOperation(cirq.FrozenCircuit(cirq.CCX(q[0], q[1], q[2])))
    circuit = cirq.Circuit([circuit_op])
    with pytest.raises(ValueError, match='must only have ops that act on 1 or 2 qubits'):
        RouteCQC(graph).route_circuit(circuit, context=cirq.TransformerContext(deep=deep))


def test_deep_context_unrolls_mapped_circuit_operations():
    q, graph = line_graph(4)
    inner = cirq.FrozenCircuit(cirq.CNOT(q[0], q[2]))
    circuit_op = cirq.CircuitOperation(inner).with_tags('<mapped_circuit_op>')
    circuit = cirq.Circuit([circuit_op])

    deep, initial_map, _ = RouteCQC(graph).route_circuit(
        circuit, context=cirq.TransformerContext(deep=True)
    )
    assert not any(isinstance(op.untagged, cirq.CircuitOperation) for op in deep.all_operations())
    assert list(deep.all_operations()) == [
        cirq.CNOT(initial_map[q[0]], initial_map[q[2]])
    ]

    shallow, _, _ = RouteCQC(graph).route_circuit(
        circuit, context=cirq.TransformerContext(deep=False)
    )
    assert any(isinstance(op.untagged, cirq.CircuitOperation) for op in shallow.all_operations())


def test_deep_context_does_not_unroll_untagged_circuit_operations():
    q, graph = line_graph(4)
    inner = cirq.FrozenCircuit(cirq.CNOT(q[0], q[2]))
    # Only CircuitOperations tagged '<mapped_circuit_op>' are meant to be unrolled.
    circuit_op = cirq.CircuitOperation(inner)
    circuit = cirq.Circuit([circuit_op])

    routed, initial_map, _ = RouteCQC(graph).route_circuit(
        circuit, context=cirq.TransformerContext(deep=True)
    )
    ops = list(routed.all_operations())
    assert len(ops) == 1
    assert isinstance(ops[0].untagged, cirq.CircuitOperation)
    assert not any(op.gate == cirq.H for op in routed.all_operations())
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed,
        circuit.transform_qubits(initial_map),
        {v: v for v in initial_map.values()},
    )


# --------------------------------------------------------------------------------------
# _get_one_and_two_qubit_ops_as_timesteps
# --------------------------------------------------------------------------------------


def test_get_timesteps_empty_circuit():
    assert RouteCQC._get_one_and_two_qubit_ops_as_timesteps(cirq.Circuit()) == ([], [])


def test_get_timesteps_packs_ops_greedily():
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(
        cirq.Moment([cirq.X(q[0]), cirq.CNOT(q[1], q[2])]),
        cirq.Moment([cirq.Y(q[0]), cirq.CNOT(q[2], q[3])]),
        cirq.Moment([cirq.Z(q[1])]),
    )
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[cirq.CNOT(q[1], q[2])], [cirq.CNOT(q[2], q[3])]]
    assert single_qubit_ops == [[cirq.X(q[0]), cirq.Y(q[0])], [cirq.Z(q[1])]]


def test_get_timesteps_single_qubit_only_has_no_two_qubit_timesteps():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.X(q[0]), cirq.Y(q[1]), cirq.Z(q[2])])
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[cirq.X(q[0]), cirq.Y(q[1]), cirq.Z(q[2])]]


def test_get_timesteps_disjoint_two_qubit_gates_share_a_timestep():
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    two_qubit_ops, _ = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])]]


def test_get_timesteps_last_moment_measurement_is_kept_whole():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.measure(q[0], q[1], q[2])])
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[cirq.measure(q[0], q[1], q[2])]]


def test_get_timesteps_intermediate_measurement_default_key_is_split():
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(
        cirq.Moment([cirq.measure(q[0], q[1], q[2])]), cirq.Moment([cirq.X(q[3])])
    )
    _, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert single_qubit_ops == [
        [cirq.measure(q[0]), cirq.measure(q[1]), cirq.measure(q[2]), cirq.X(q[3])]
    ]


def test_get_timesteps_intermediate_measurement_custom_key_raises():
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(
        cirq.Moment([cirq.measure(q[0], q[1], q[2], key='k')]), cirq.Moment([cirq.X(q[3])])
    )
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)


def test_get_timesteps_two_qubit_measurement_is_not_split():
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(
        cirq.Moment([cirq.measure(q[0], q[1], key='k')]), cirq.Moment([cirq.X(q[3])])
    )
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[cirq.measure(q[0], q[1], key='k')]]
    assert single_qubit_ops == [[cirq.X(q[3])]]


# --------------------------------------------------------------------------------------
# Mapping manager interactions and swap candidate helpers
# --------------------------------------------------------------------------------------


def test_initial_candidate_swaps_are_edges_incident_to_the_involved_qubits():
    q, graph = line_graph(5)
    manager = identity_manager(graph)
    candidates = RouteCQC._initial_candidate_swaps(manager, [(1, 3)])
    assert set(candidates) == {(1, 0), (1, 2), (3, 2), (3, 4)}
    assert all(graph.has_edge(q[a], q[b]) for a, b in candidates)


def test_initial_candidate_swaps_uses_undirected_view_of_directed_graph():
    q, graph = directed_cycle(4)
    manager = identity_manager(graph)
    candidates = RouteCQC._initial_candidate_swaps(manager, [(0, 2)])
    assert set(candidates) == {(0, 1), (0, 3), (2, 1), (2, 3)}
    # The candidates are all real directed edges of the device graph in some direction.
    assert all(graph.has_edge(q[a], q[b]) or graph.has_edge(q[b], q[a]) for a, b in candidates)


def test_is_adjacent_is_direction_sensitive_for_directed_graphs():
    q, graph = directed_cycle(4)
    manager = identity_manager(graph)
    assert manager.is_adjacent(0, 1)
    assert not manager.is_adjacent(1, 0)
    assert manager.dist_on_device(0, 1, undirected=True) == 1


def test_cost_returns_max_and_sum_of_distances_and_restores_mapping():
    q, graph = line_graph(5)
    manager = identity_manager(graph)
    before = list(manager.logical_to_physical)

    # Swapping 1 <-> 2 brings logical qubits 1 and 3 adjacent to each other.
    assert RouteCQC._cost(manager, ((1, 2),), [(1, 3)]) == (1, 1)
    # Reverting the swap reproduces the original distance (max, sum) = (2, 2).
    assert RouteCQC._cost(manager, ((1, 2), (1, 2)), [(1, 3)]) == (2, 2)
    # No swaps leaves the cost unchanged and is idempotent.
    assert RouteCQC._cost(manager, (), [(1, 3)]) == (2, 2)
    assert list(manager.logical_to_physical) == before


def test_cost_uses_undirected_distance_on_directed_graphs():
    _, graph = directed_cycle(4)
    manager = identity_manager(graph)
    # Under the directed graph 0 -> 1 exists but 1 -> 0 does not; routing still uses
    # the undirected distance.
    assert RouteCQC._cost(manager, (), [(0, 1)]) == (1, 1)
    assert RouteCQC._cost(manager, (), [(1, 0)]) == (1, 1)
    assert RouteCQC._cost(manager, (), [(0, 2)]) == (2, 2)


def test_brute_force_strategy_swaps_along_shortest_path_of_furthest_pair():
    _, graph = line_graph(5)
    manager = identity_manager(graph)
    before = list(manager.logical_to_physical)
    result = RouteCQC._brute_force_strategy(manager, [[(1, 3), (0, 4)]], 0)
    # ``(0, 4)`` is the furthest pair, its shortest path is 0-1-2-3-4 so logical qubit
    # 0 is walked to physical qubit 4 with the swaps ``(0, 1), (0, 2), (0, 3)``.
    assert result == ((0, 1), (0, 2), (0, 3))
    # The strategy only proposes swaps; it does not apply them.
    assert list(manager.logical_to_physical) == before


def test_brute_force_strategy_single_non_adjacent_pair():
    _, graph = line_graph(4)
    manager = identity_manager(graph)
    assert RouteCQC._brute_force_strategy(manager, [[(0, 2)]], 0) == ((0, 1),)


def test_choose_single_swap_picks_minimum_cost_swap():
    _, graph = line_graph(5)
    manager = identity_manager(graph)
    choice = RouteCQC._choose_single_swap(manager, [[(1, 3)]], 0, lookahead_radius=8)
    assert choice == ((1, 2),)


def test_choose_pair_of_swaps_picks_first_best_disjoint_pair():
    _, graph = line_graph(5)
    manager = identity_manager(graph)
    choice = RouteCQC._choose_pair_of_swaps(manager, [[(1, 3)]], 0, lookahead_radius=8)
    assert choice == ((1, 0), (3, 2))


def test_choose_optimal_swap_returns_only_candidate():
    _, graph = line_graph(5)
    manager = identity_manager(graph)
    assert (
        RouteCQC._choose_optimal_swap(manager, [[(1, 3)]], 0, 8, [((1, 2),)]) == ((1, 2),)
    )


def test_choose_optimal_swap_breaks_tie_with_first_candidate_when_lookahead_last():
    _, graph = line_graph(5)
    manager = identity_manager(graph)
    # Both swaps give cost (3, 3). With a lookahead radius that reaches beyond the
    # available timesteps the tie can no longer be refined and the first candidate wins.
    tie = [((1, 0),), ((3, 4),)]
    assert RouteCQC._choose_optimal_swap(manager, [[(1, 3)]], 0, 8, tie) == ((1, 0),)


def test_choose_optimal_swap_returns_none_when_lookahead_is_exhausted():
    _, graph = line_graph(5)
    manager = identity_manager(graph)
    tie = [((1, 0),), ((3, 4),)]
    # With a zero radius the loop body never runs and there are still ties left.
    assert RouteCQC._choose_optimal_swap(manager, [[(1, 3)]], 0, 0, tie) is None
    # A radius of one still lets the (single) remaining timestep decide that refining
    # the tie is impossible, so ``None`` is returned and the caller falls back to the
    # brute force strategy.
    assert RouteCQC._choose_optimal_swap(manager, [[(1, 3)]], 0, 1, tie) is None


def test_route_inserts_swaps_directly_and_updates_mapping():
    q, graph = line_graph(4)
    manager = identity_manager(graph)
    routed_ops, swaps = RouteCQC._route(
        manager, [[cirq.CNOT(q[0], q[2])]], [[]], lookahead_radius=8, tag_inserted_swaps=True
    )
    expected_swap = cirq.SWAP(q[0], q[1]).with_tags(cirq.RoutingSwapTag())
    assert swaps == {expected_swap}
    assert routed_ops == [[expected_swap, cirq.CNOT(q[1], q[2])]]
    assert list(manager.logical_to_physical) == [1, 0, 2, 3]


def test_route_without_tagging_returns_untagged_swaps():
    q, graph = line_graph(4)
    manager = identity_manager(graph)
    routed_ops, swaps = RouteCQC._route(
        manager, [[cirq.CNOT(q[0], q[2])]], [[]], lookahead_radius=8
    )
    # The returned swap set always tracks the inserted swaps, whether or not they carry
    # the ``RoutingSwapTag``.
    assert swaps == {cirq.SWAP(q[0], q[1])}
    assert routed_ops == [[cirq.SWAP(q[0], q[1]), cirq.CNOT(q[1], q[2])]]
    assert all(tuple(op.tags) == () for op in routed_ops[0])
    assert list(manager.logical_to_physical) == [1, 0, 2, 3]


def test_route_with_executable_op_does_not_insert_swaps():
    q, graph = line_graph(4)
    manager = identity_manager(graph)
    routed_ops, swaps = RouteCQC._route(manager, [[cirq.CNOT(q[1], q[2])]], [[]], lookahead_radius=8)
    assert swaps == set()
    assert routed_ops == [[cirq.CNOT(q[1], q[2])]]


def test_route_rejects_repeated_swap_and_falls_back_to_brute_force():
    q, graph = line_graph(4)
    manager = identity_manager(graph)

    class RepeatSwapRouter(RouteCQC):
        brute_force_calls = 0

        @classmethod
        def _choose_single_swap(cls, mm, two_qubit_ops_ints, timestep, lookahead_radius):
            # Always propose the same logical swap: the second time around it is already
            # in the router's "seen" set, which forces the brute force fallback.
            return ((0, 1),)

        @classmethod
        def _choose_pair_of_swaps(cls, mm, two_qubit_ops_ints, timestep, lookahead_radius):
            return None

        @classmethod
        def _brute_force_strategy(cls, mm, two_qubit_ops_ints, timestep):
            RepeatSwapRouter.brute_force_calls += 1
            assert RepeatSwapRouter.brute_force_calls <= 5, 'routing did not converge'
            return super()._brute_force_strategy(mm, two_qubit_ops_ints, timestep)

    routed_ops, swaps = RepeatSwapRouter._route(manager, [[cirq.CNOT(q[0], q[3])]], [[]], 8)
    # Since `_choose_single_swap` never returns None here, brute force can only have been
    # reached through the repeated-swap guard.
    assert RepeatSwapRouter.brute_force_calls == 1
    assert sum(1 for op in routed_ops[0] if op == cirq.SWAP(q[0], q[1])) == 1
    final_op = routed_ops[0][-1]
    assert final_op.gate == cirq.CNOT
    assert graph.has_edge(*final_op.qubits)
    assert swaps == set(routed_ops[0][:-1])


def test_choose_single_swap_index_error_with_no_candidates():
    # Degenerate configuration: the two logical qubits are placed on non-adjacent
    # physical qubits with no edges between them, so there are no candidate swaps.
    q, graph = line_graph(5)
    manager = _mm_module.MappingManager(graph, {q[0]: q[0], q[4]: q[4]})
    assert RouteCQC._initial_candidate_swaps(manager, [(0, 1)]) == []
    with pytest.raises(IndexError):
        RouteCQC._choose_single_swap(manager, [[(0, 1)]], 0, lookahead_radius=8)


# --------------------------------------------------------------------------------------
# Custom cost function / subclassing
# --------------------------------------------------------------------------------------


def test_subclass_can_override_cost_function():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])

    class CountingRouter(RouteCQC):
        calls = 0

        @classmethod
        def _cost(cls, mm, swaps, two_qubit_ops):
            CountingRouter.calls += 1
            return super()._cost(mm, swaps, two_qubit_ops)

    CountingRouter.calls = 0
    routed, initial_map, swap_map = CountingRouter(graph).route_circuit(circuit)
    assert CountingRouter.calls > 0
    assert num_swaps(routed) == 2
    assert two_qubit_ops_are_on_edges(routed, graph)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_subclass_constant_cost_still_terminates_via_brute_force():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])

    class ConstantCostRouter(RouteCQC):
        @classmethod
        def _cost(cls, mm, swaps, two_qubit_ops):
            return (0, 0)

    routed, initial_map, swap_map = ConstantCostRouter(graph).route_circuit(circuit)
    assert two_qubit_ops_are_on_edges(routed, graph)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


# --------------------------------------------------------------------------------------
# Directed device graphs
# --------------------------------------------------------------------------------------


def test_directed_graph_decomposes_swaps_into_directional_gates():
    q, graph = directed_cycle(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit, tag_inserted_swaps=True)

    assert num_swaps(routed) == 0
    ops = list(routed.all_operations())
    # A single inserted swap is expanded into CNOT, H, H, CNOT, H, H, CNOT.
    assert len(ops) == 8
    decomposition = ops[:7]
    assert [op.gate for op in decomposition] == [
        cirq.CNOT,
        cirq.H,
        cirq.H,
        cirq.CNOT,
        cirq.H,
        cirq.H,
        cirq.CNOT,
    ]
    assert all(set(op.qubits) <= {q[0], q[1]} for op in decomposition)
    assert all(cirq.RoutingSwapTag() in op.tags for op in decomposition)
    # ... followed by the routed version of the original gate, which is untagged.
    original = ops[7]
    assert original.gate == cirq.CNOT
    assert set(original.qubits) == {q[0], q[1]}
    assert tuple(original.tags) == ()
    # Every two qubit gate moves information along a real directed edge.
    for op in ops:
        if cirq.num_qubits(op) == 2:
            assert graph.has_edge(*op.qubits)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_directed_graph_swap_decomposition_has_no_tags_when_not_requested():
    q, graph = directed_cycle(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1])])
    routed, _, _ = RouteCQC(graph).route_circuit(circuit)
    assert num_swaps(routed) == 0
    assert all(tuple(op.tags) == () for op in routed.all_operations())
    assert sum(1 for op in routed.all_operations() if op.gate == cirq.H) == 4


def test_directed_graph_without_inserted_swaps_is_not_decomposed():
    q, graph = directed_cycle(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(
        circuit, initial_mapper=IdentityMapper(), tag_inserted_swaps=True
    )
    assert initial_map == {q[0]: q[0], q[1]: q[1]}
    assert routed == circuit
    assert num_swaps(routed) == 0
    assert not any(op.gate == cirq.H for op in routed.all_operations())
    assert swap_map == {q[0]: q[0], q[1]: q[1]}


def test_directed_graph_with_bidirectional_edges_keeps_swaps():
    q, graph = bidirected_line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit, tag_inserted_swaps=True)
    swaps = [op for op in routed.all_operations() if isinstance(op.gate, cirq.SwapPowGate)]
    assert len(swaps) == 2
    assert all(cirq.RoutingSwapTag() in op.tags for op in swaps)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_replace_swaps_unidirectional_edge_decomposes_swap():
    q = cirq.LineQubit.range(2)
    graph = nx.DiGraph([(q[0], q[1])])
    swap = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit([swap])
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {swap})
    assert list(result.all_operations()) == [
        cirq.CNOT(q[0], q[1]),
        cirq.H(q[0]),
        cirq.H(q[1]),
        cirq.CNOT(q[0], q[1]),
        cirq.H(q[0]),
        cirq.H(q[1]),
        cirq.CNOT(q[0], q[1]),
    ]


def test_replace_swaps_reverse_only_edge_uses_reverse_direction():
    q = cirq.LineQubit.range(2)
    graph = nx.DiGraph([(q[1], q[0])])
    swap = cirq.SWAP(q[0], q[1])
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(
        cirq.Circuit([swap]), {swap}
    )
    cnots = [op for op in result.all_operations() if op.gate == cirq.CNOT]
    assert cnots == [cirq.CNOT(q[1], q[0])] * 3
    assert all(graph.has_edge(*op.qubits) for op in cnots)


def test_replace_swaps_preserves_existing_tags():
    q = cirq.LineQubit.range(2)
    graph = nx.DiGraph([(q[0], q[1])])
    swap = cirq.SWAP(q[0], q[1]).with_tags('swap_tag')
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(
        cirq.Circuit([swap]), {swap}
    )
    assert list(result.all_operations()) == [
        cirq.CNOT(q[0], q[1]).with_tags('swap_tag'),
        cirq.H(q[0]).with_tags('swap_tag'),
        cirq.H(q[1]).with_tags('swap_tag'),
        cirq.CNOT(q[0], q[1]).with_tags('swap_tag'),
        cirq.H(q[0]).with_tags('swap_tag'),
        cirq.H(q[1]).with_tags('swap_tag'),
        cirq.CNOT(q[0], q[1]).with_tags('swap_tag'),
    ]


def test_replace_swaps_bidirectional_edge_keeps_swap():
    q = cirq.LineQubit.range(2)
    graph = nx.DiGraph([(q[0], q[1]), (q[1], q[0])])
    swap = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit([swap])
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {swap})
    assert list(result.all_operations()) == [swap]


def test_replace_swaps_missing_edge_keeps_swap():
    q = cirq.LineQubit.range(3)
    graph = nx.DiGraph([(q[0], q[1])])
    swap = cirq.SWAP(q[1], q[2])
    circuit = cirq.Circuit([swap])
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {swap})
    assert list(result.all_operations()) == [swap]


def test_replace_swaps_ignores_swaps_not_inserted_by_routing():
    q = cirq.LineQubit.range(2)
    graph = nx.DiGraph([(q[0], q[1])])
    swap = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit([swap])
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, set())
    assert list(result.all_operations()) == [swap]


def test_directional_swap_decomposition_is_unitary_equivalent_to_swap():
    q = cirq.LineQubit.range(2)
    graph = nx.DiGraph([(q[0], q[1])])
    swap = cirq.SWAP(q[0], q[1])
    decomposed = RouteCQC(graph)._replace_swaps_with_directional_decomposition(
        cirq.Circuit([swap]), {swap}
    )
    cirq.testing.assert_allclose_up_to_global_phase(
        cirq.unitary(decomposed), cirq.unitary(cirq.Circuit([swap])), atol=1e-8
    )


def test_directed_graph_routing_uses_undirected_distances_for_swaps():
    # On a directed cycle the mapper may place a pair whose two-qubit op is reversed
    # w.r.t. the directed edge; routing inserts a swap and the decomposition orients
    # the CNOTs along the device edges.
    q, graph = directed_cycle(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit)
    assert initial_map[q[0]] != q[0] or initial_map[q[1]] != q[1]
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )
