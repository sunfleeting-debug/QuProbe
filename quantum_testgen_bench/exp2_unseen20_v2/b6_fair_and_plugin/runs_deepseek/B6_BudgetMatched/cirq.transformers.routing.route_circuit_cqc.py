"""Deterministic pytest suite for ``cirq.transformers.routing.route_circuit_cqc``.

All symbols are imported from the real installed ``cirq`` package (never from
``target_source_readonly``).
"""

import networkx as nx
import pytest

import cirq
import cirq.transformers.routing.route_circuit_cqc as rcm
from cirq.transformers.routing.mapping_manager import MappingManager

Q = cirq.LineQubit.range(6)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def line_graph(n: int) -> nx.Graph:
    return nx.Graph([(Q[i], Q[i + 1]) for i in range(n - 1)])


def cycle_digraph(n: int) -> nx.DiGraph:
    return nx.DiGraph([(Q[i], Q[(i + 1) % n]) for i in range(n)])


def triangle_graph() -> nx.Graph:
    return nx.Graph([(Q[0], Q[1]), (Q[1], Q[2]), (Q[2], Q[0])])


def mm_for(graph: nx.Graph, n: int) -> MappingManager:
    return MappingManager(graph, {Q[i]: Q[i] for i in range(n)})


def assert_all_two_qubit_ops_adjacent(circuit: cirq.AbstractCircuit, graph) -> None:
    for op in circuit.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert graph.has_edge(a, b) or graph.has_edge(b, a), (op, a, b)


def assert_routing_equivalence(rc, circuit, initial_mapping, swap_mapping) -> None:
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        rc, circuit.transform_qubits(initial_mapping), swap_mapping
    )


# --------------------------------------------------------------------------- #
# module surface
# --------------------------------------------------------------------------- #
def test_module_exports_route_cqc():
    assert rcm.RouteCQC is cirq.RouteCQC
    assert rcm.QidIntPair == tuple[int, int]
    assert callable(rcm._disjoint_nc2_combinations)


# --------------------------------------------------------------------------- #
# _disjoint_nc2_combinations
# --------------------------------------------------------------------------- #
def test_disjoint_nc2_combinations_docstring_example():
    q = [*range(5)]
    assert rcm._disjoint_nc2_combinations([(q[0], q[1]), (q[2], q[3]), (q[1], q[4])]) == [
        ((q[0], q[1]), (q[2], q[3])),
        ((q[2], q[3]), (q[1], q[4])),
    ]


def test_disjoint_nc2_combinations_edge_cases():
    assert rcm._disjoint_nc2_combinations([]) == []
    assert rcm._disjoint_nc2_combinations([(0, 1)]) == []
    # Every pair shares a qubit.
    assert rcm._disjoint_nc2_combinations([(0, 1), (0, 2), (1, 2)]) == []
    # All three disjoint pairs are compatible.
    assert rcm._disjoint_nc2_combinations([(0, 1), (2, 3), (4, 5)]) == [
        ((0, 1), (2, 3)),
        ((0, 1), (4, 5)),
        ((2, 3), (4, 5)),
    ]
    # Repeated pairs are fine (they share both qubits).
    assert rcm._disjoint_nc2_combinations([(0, 1), (0, 1), (2, 3)]) == [((0, 1), (2, 3))]


# --------------------------------------------------------------------------- #
# constructor / equality / repr
# --------------------------------------------------------------------------- #
def test_init_stores_device_graph():
    graph = line_graph(3)
    router = cirq.RouteCQC(graph)
    assert router.device_graph is graph


def test_eq_compares_graphs():
    assert cirq.RouteCQC(line_graph(3)) == cirq.RouteCQC(line_graph(3))
    assert not (cirq.RouteCQC(line_graph(3)) == cirq.RouteCQC(line_graph(4)))
    assert cirq.RouteCQC(cycle_digraph(3)) != cirq.RouteCQC(line_graph(3))


def test_eq_with_unrelated_object_raises_attribute_error():
    with pytest.raises(AttributeError):
        _ = cirq.RouteCQC(line_graph(3)) == 5


def test_repr_mentions_route_cqc_and_graph():
    text = repr(cirq.RouteCQC(line_graph(3)))
    assert text.startswith('cirq.RouteCQC(nx.Graph(')
    assert 'LineQubit' in text


# --------------------------------------------------------------------------- #
# routing: happy paths
# --------------------------------------------------------------------------- #
def test_no_swaps_needed_when_all_gates_are_adjacent():
    graph = line_graph(3)
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]), cirq.X(Q[0]), cirq.CZ(Q[1], Q[2]))
    rc, initial_mapping, swap_mapping = cirq.RouteCQC(graph).route_circuit(circuit)

    assert isinstance(rc, cirq.Circuit)
    assert len(list(rc.all_operations())) == len(list(circuit.all_operations()))
    assert not any(isinstance(op.gate, cirq.SwapPowGate) for op in rc.all_operations())
    assert set(initial_mapping) == set(circuit.all_qubits())
    assert swap_mapping == {q: q for q in initial_mapping.values()}
    assert_all_two_qubit_ops_adjacent(rc, graph)
    assert_routing_equivalence(rc, circuit, initial_mapping, swap_mapping)


def test_swap_is_inserted_when_gates_are_far_apart():
    graph = line_graph(3)
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[2]))
    rc, initial_mapping, swap_mapping = cirq.RouteCQC(graph).route_circuit(circuit)

    assert any(isinstance(op.gate, cirq.SwapPowGate) for op in rc.all_operations())
    assert_all_two_qubit_ops_adjacent(rc, graph)
    assert_routing_equivalence(rc, circuit, initial_mapping, swap_mapping)
    # The final permutation map is non-trivial because a swap was applied.
    assert len(swap_mapping) >= 1
    assert any(k != v for k, v in swap_mapping.items())


def test_route_circuit_returns_valid_mappings():
    graph = line_graph(5)
    circuit = cirq.testing.random_circuit(5, 10, 0.6, random_state=1234)
    rc, initial_mapping, swap_mapping = cirq.RouteCQC(graph).route_circuit(circuit)

    assert set(initial_mapping) == set(circuit.all_qubits())
    assert len(set(initial_mapping.values())) == len(initial_mapping)
    assert set(initial_mapping.values()) <= set(graph.nodes)
    assert set(swap_mapping) <= set(initial_mapping.values())
    assert len(set(swap_mapping.values())) == len(swap_mapping)
    assert_all_two_qubit_ops_adjacent(rc, graph)
    assert_routing_equivalence(rc, circuit, initial_mapping, swap_mapping)


def test_random_circuit_routing_on_larger_device():
    graph = line_graph(6)
    circuit = cirq.testing.random_circuit(4, 12, 0.7, random_state=99)
    rc, initial_mapping, swap_mapping = cirq.RouteCQC(graph).route_circuit(circuit)

    assert len(initial_mapping) == 4
    assert_all_two_qubit_ops_adjacent(rc, graph)
    assert_routing_equivalence(rc, circuit, initial_mapping, swap_mapping)


def test_single_qubit_gate_only_circuit():
    graph = line_graph(3)
    circuit = cirq.Circuit(cirq.X(Q[0]), cirq.Y(Q[1]), cirq.Z(Q[2]))
    rc, initial_mapping, swap_mapping = cirq.RouteCQC(graph).route_circuit(circuit)

    assert len(list(rc.all_operations())) == 3
    assert not any(len(op.qubits) == 2 for op in rc.all_operations())
    assert set(initial_mapping) == set(circuit.all_qubits())
    assert_routing_equivalence(rc, circuit, initial_mapping, swap_mapping)


def test_empty_circuit():
    rc, initial_mapping, swap_mapping = cirq.RouteCQC(line_graph(2)).route_circuit(cirq.Circuit())
    assert len(list(rc.all_operations())) == 0
    assert initial_mapping == {}
    assert swap_mapping == {}


def test_routing_is_deterministic():
    circuit = cirq.testing.random_circuit(5, 10, 0.6, random_state=11)
    router = cirq.RouteCQC(line_graph(5))
    first = router.route_circuit(circuit)
    second = router.route_circuit(circuit)
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]


def test_call_delegates_to_route_circuit():
    graph = line_graph(3)
    circuit = cirq.testing.random_circuit(3, 6, 0.5, random_state=7)
    router = cirq.RouteCQC(graph)
    routed = router(circuit)
    assert isinstance(routed, cirq.Circuit)
    assert routed == router.route_circuit(circuit)[0]


@pytest.mark.parametrize('radius', [0, 1, 3, 8, 100])
def test_lookahead_radius_still_produces_valid_routing(radius):
    graph = line_graph(4)
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]), cirq.CZ(Q[1], Q[2]), cirq.CZ(Q[0], Q[1]))
    rc, initial_mapping, swap_mapping = cirq.RouteCQC(graph).route_circuit(
        circuit, lookahead_radius=radius
    )
    assert_all_two_qubit_ops_adjacent(rc, graph)
    assert_routing_equivalence(rc, circuit, initial_mapping, swap_mapping)


# --------------------------------------------------------------------------- #
# tagging
# --------------------------------------------------------------------------- #
def test_tag_inserted_swaps_true_tags_only_inserted_swaps():
    graph = line_graph(3)
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[2]))
    rc, _, _ = cirq.RouteCQC(graph).route_circuit(circuit, tag_inserted_swaps=True)

    tagged = [op for op in rc.all_operations() if cirq.RoutingSwapTag() in op.tags]
    assert tagged, 'expected at least one tagged inserted swap'
    assert all(isinstance(op.gate, cirq.SwapPowGate) for op in tagged)
    # The original CZ must not be tagged.
    cz_ops = [op for op in rc.all_operations() if isinstance(op.gate, cirq.CZPowGate)]
    assert all(cirq.RoutingSwapTag() not in op.tags for op in cz_ops)


def test_tag_inserted_swaps_false_leaves_everything_untagged():
    graph = line_graph(3)
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[2]))
    rc, _, _ = cirq.RouteCQC(graph).route_circuit(circuit, tag_inserted_swaps=False)
    assert all(cirq.RoutingSwapTag() not in op.tags for op in rc.all_operations())


# --------------------------------------------------------------------------- #
# initial mappers / context
# --------------------------------------------------------------------------- #
class _RecordingMapper:
    """Duck-typed initial mapper recording how often it was consulted."""

    def __init__(self, mapping):
        self.mapping = dict(mapping)
        self.calls = 0

    def initial_mapping(self, circuit):  # pragma: no cover - trivial
        self.calls += 1
        return dict(self.mapping)


def test_custom_initial_mapper_is_honoured():
    graph = line_graph(3)
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]))
    mapper = _RecordingMapper({Q[0]: Q[2], Q[1]: Q[1]})
    rc, initial_mapping, swap_mapping = cirq.RouteCQC(graph).route_circuit(
        circuit, initial_mapper=mapper
    )

    assert mapper.calls == 1
    assert initial_mapping == {Q[0]: Q[2], Q[1]: Q[1]}
    assert set(rc.all_qubits()) <= {Q[2], Q[1]}
    assert_all_two_qubit_ops_adjacent(rc, graph)
    assert_routing_equivalence(rc, circuit, initial_mapping, swap_mapping)
    # Placed on adjacent physical qubits, so no swap was required.
    assert swap_mapping == {Q[2]: Q[2], Q[1]: Q[1]}


def test_default_initial_mapper_matches_explicit_line_initial_mapper():
    graph = line_graph(4)
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]), cirq.CZ(Q[2], Q[3]))
    default_mapping = cirq.RouteCQC(graph).route_circuit(circuit)[1]
    explicit_mapping = cirq.RouteCQC(graph).route_circuit(
        circuit, initial_mapper=cirq.LineInitialMapper(graph)
    )[1]
    assert default_mapping == explicit_mapping


def test_context_tags_to_ignore_does_not_affect_routing():
    graph = line_graph(3)
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[2]))
    context = cirq.TransformerContext(tags_to_ignore=('some_tag',))
    plain = cirq.RouteCQC(graph).route_circuit(circuit)
    with_ctx = cirq.RouteCQC(graph).route_circuit(circuit, context=context)
    assert plain[0] == with_ctx[0]
    assert plain[1] == with_ctx[1]
    assert plain[2] == with_ctx[2]


def test_context_deep_unrolls_circuit_operations():
    graph = line_graph(3)
    sub = cirq.FrozenCircuit(cirq.CZ(Q[0], Q[1]), cirq.CZ(Q[1], Q[2]))
    circuit = cirq.Circuit(cirq.CircuitOperation(sub))
    router = cirq.RouteCQC(graph)

    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

    rc, initial_mapping, swap_mapping = router.route_circuit(
        circuit, context=cirq.TransformerContext(deep=True)
    )
    assert not any(isinstance(op.gate, cirq.CircuitOperation) for op in rc.all_operations())
    assert set(initial_mapping) == {Q[0], Q[1], Q[2]}
    assert_all_two_qubit_ops_adjacent(rc, graph)
    assert_routing_equivalence(rc, circuit, initial_mapping, swap_mapping)


# --------------------------------------------------------------------------- #
# error conditions
# --------------------------------------------------------------------------- #
def test_three_qubit_operation_raises():
    circuit = cirq.Circuit(cirq.CCX(Q[0], Q[1], Q[2]))
    router = cirq.RouteCQC(line_graph(3))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router(circuit)


def test_three_qubit_gate_in_middle_raises():
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]), cirq.CCX(Q[0], Q[1], Q[2]))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        cirq.RouteCQC(line_graph(3)).route_circuit(circuit)


# --------------------------------------------------------------------------- #
# timestep decomposition
# --------------------------------------------------------------------------- #
def test_get_timesteps_conflicting_ops_split_into_timesteps():
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]), cirq.CZ(Q[1], Q[2]))
    two_qubit_ops, single_qubit_ops = rcm.RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

    assert len(two_qubit_ops) == len(single_qubit_ops) == 2
    assert two_qubit_ops[0] == [cirq.CZ(Q[0], Q[1])]
    assert two_qubit_ops[1] == [cirq.CZ(Q[1], Q[2])]
    assert single_qubit_ops == [[], []]


def test_get_timesteps_places_disjoint_ops_in_same_timestep():
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]), cirq.CZ(Q[2], Q[3]))
    two_qubit_ops, _ = rcm.RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_qubit_ops) == 1
    assert set(two_qubit_ops[0]) == {cirq.CZ(Q[0], Q[1]), cirq.CZ(Q[2], Q[3])}


def test_get_timesteps_single_qubit_ops_are_collected():
    circuit = cirq.Circuit(cirq.X(Q[0]), cirq.CZ(Q[1], Q[2]), cirq.Y(Q[0]))
    two_qubit_ops, single_qubit_ops = rcm.RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

    assert len(two_qubit_ops) == len(single_qubit_ops)
    assert two_qubit_ops == [[cirq.CZ(Q[1], Q[2])]]
    all_singles = [op for timestep in single_qubit_ops for op in timestep]
    assert {op.gate for op in all_singles} == {cirq.X, cirq.Y}
    assert {op.qubits[0] for op in all_singles} == {Q[0]}


def test_final_multi_qubit_measurement_is_kept_whole():
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]), cirq.measure(Q[0], Q[1], Q[2]))
    _, single_qubit_ops = rcm.RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

    measurements = [op for ts in single_qubit_ops for op in ts if cirq.is_measurement(op)]
    assert len(measurements) == 1
    assert len(measurements[0].qubits) == 3


def test_intermediate_multi_qubit_measurement_is_split_per_qubit():
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2]), cirq.CZ(Q[0], Q[1]))
    _, single_qubit_ops = rcm.RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

    measurements = [op for ts in single_qubit_ops for op in ts if cirq.is_measurement(op)]
    assert len(measurements) == 3
    assert all(len(op.qubits) == 1 for op in measurements)
    assert {op.qubits[0] for op in measurements} == {Q[0], Q[1], Q[2]}


def test_intermediate_multi_qubit_measurement_with_empty_key_is_split():
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2], key=''), cirq.CZ(Q[0], Q[1]))
    _, single_qubit_ops = rcm.RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    measurements = [op for ts in single_qubit_ops for op in ts if cirq.is_measurement(op)]
    assert len(measurements) == 3
    assert all(len(op.qubits) == 1 for op in measurements)


def test_intermediate_multi_qubit_measurement_with_custom_key_raises():
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2], key='custom'), cirq.CZ(Q[0], Q[1]))
    with pytest.raises(ValueError, match='custom key'):
        rcm.RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    with pytest.raises(ValueError, match='custom key'):
        cirq.RouteCQC(line_graph(3)).route_circuit(circuit)


def test_route_circuit_preserves_final_measurement_key():
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]), cirq.measure(Q[0], Q[1], Q[2], key='out'))
    rc, _, _ = cirq.RouteCQC(line_graph(3)).route_circuit(circuit)
    keys = {op.gate.key for op in rc.all_operations() if cirq.is_measurement(op)}
    assert keys == {'out'}


def test_route_circuit_with_intermediate_measurement_is_executable():
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2]), cirq.CZ(Q[0], Q[1]))
    rc, _, _ = cirq.RouteCQC(line_graph(3)).route_circuit(circuit)
    measurements = [op for op in rc.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 3
    assert all(len(op.qubits) == 1 for op in measurements)
    assert_all_two_qubit_ops_adjacent(rc, line_graph(3))


# --------------------------------------------------------------------------- #
# internal helpers
# --------------------------------------------------------------------------- #
def test_cost_returns_max_and_sum_and_restores_mapping():
    graph = line_graph(3)
    mm = mm_for(graph, 3)
    li = mm.logical_qid_to_int
    before = list(mm.logical_to_physical)

    cost = rcm.RouteCQC._cost(mm, ((li[Q[0]], li[Q[1]]),), [(li[Q[0]], li[Q[2]])])
    assert cost == (1, 1)
    assert list(mm.logical_to_physical) == before

    assert rcm.RouteCQC._cost(mm, (), [(li[Q[0]], li[Q[1]])]) == (0, 0)
    assert rcm.RouteCQC._cost(mm, (), []) == (0, 0)


def test_initial_candidate_swaps_are_incident_edges():
    graph = line_graph(4)
    mm = mm_for(graph, 4)
    li = mm.logical_qid_to_int

    assert rcm.RouteCQC._initial_candidate_swaps(mm, []) == []

    adjacent = rcm.RouteCQC._initial_candidate_swaps(mm, [(li[Q[0]], li[Q[1]])])
    assert {tuple(int(x) for x in pair) for pair in adjacent} == {
        (int(li[Q[0]]), int(li[Q[1]])),
        (int(li[Q[1]]), int(li[Q[2]])),
    }

    far = rcm.RouteCQC._initial_candidate_swaps(mm, [(li[Q[0]], li[Q[2]])])
    assert (int(li[Q[0]]), int(li[Q[2]])) not in {tuple(int(x) for x in p) for p in far}
    assert all(
        graph.has_edge(mm.int_to_physical_qid[int(a)], mm.int_to_physical_qid[int(b)])
        or graph.has_edge(mm.int_to_physical_qid[int(b)], mm.int_to_physical_qid[int(a)])
        for a, b in far
    )


def test_brute_force_strategy_swaps_along_shortest_path():
    graph = line_graph(4)
    mm = mm_for(graph, 4)
    li = mm.logical_qid_to_int
    result = rcm.RouteCQC._brute_force_strategy(mm, [[(li[Q[0]], li[Q[3]])]], 0)

    assert tuple(tuple(int(x) for x in pair) for pair in result) == (
        (int(li[Q[0]]), int(li[Q[1]])),
        (int(li[Q[0]]), int(li[Q[2]])),
    )


def test_choose_optimal_swap_single_candidate_is_returned():
    mm = mm_for(triangle_graph(), 3)
    li = mm.logical_qid_to_int
    sigma = [((li[Q[0]], li[Q[1]]),)]
    assert rcm.RouteCQC._choose_optimal_swap(mm, [[(li[Q[0]], li[Q[2]])]], 0, 8, sigma) == sigma[0]


def test_choose_optimal_swap_picks_minimum_cost():
    mm = mm_for(line_graph(4), 4)
    li = mm.logical_qid_to_int
    ops = [[(li[Q[0]], li[Q[3]])]]
    result = rcm.RouteCQC._choose_optimal_swap(
        mm, ops, 0, 8, [((li[Q[0]], li[Q[1]]),), ((li[Q[1]], li[Q[2]]),)]
    )
    assert tuple(int(x) for x in result[0]) == (int(li[Q[0]]), int(li[Q[1]]))


def test_choose_optimal_swap_tie_returns_none_when_lookahead_runs_out():
    mm = mm_for(triangle_graph(), 3)
    li = mm.logical_qid_to_int
    ops = [[(li[Q[0]], li[Q[2]])], [(li[Q[0]], li[Q[2]])]]
    sigma = [((li[Q[0]], li[Q[1]]),), ((li[Q[1]], li[Q[2]]),)]

    # Costs stay tied through the lookahead window -> symmetry not broken.
    assert rcm.RouteCQC._choose_optimal_swap(mm, ops, 0, 2, sigma) is None
    # Lookahead extends past the end of the timesteps -> first candidate wins.
    assert rcm.RouteCQC._choose_optimal_swap(mm, ops, 0, 8, sigma) == sigma[0]


def test_choose_single_and_pair_of_swaps_shapes():
    mm = mm_for(line_graph(4), 4)
    li = mm.logical_qid_to_int
    ops = [[(li[Q[0]], li[Q[3]])]]

    single = rcm.RouteCQC._choose_single_swap(mm, ops, 0, 8)
    assert single is not None and len(single) == 1

    pair = rcm.RouteCQC._choose_pair_of_swaps(mm, ops, 0, 8)
    assert pair is None or len(pair) == 2
    if pair is not None:
        assert set(pair[0]).isdisjoint(pair[1])


# --------------------------------------------------------------------------- #
# directed graphs / directional swap decomposition
# --------------------------------------------------------------------------- #
def test_replace_swaps_unidirectional_edge_decomposes_with_hadamard_trick():
    graph = nx.DiGraph([(Q[0], Q[1])])
    swap = cirq.SWAP(Q[0], Q[1])
    out = cirq.RouteCQC(graph)._replace_swaps_with_directional_decomposition(
        cirq.Circuit(swap), {swap}
    )

    expected = [
        cirq.CNOT(Q[0], Q[1]),
        cirq.H(Q[0]),
        cirq.H(Q[1]),
        cirq.CNOT(Q[0], Q[1]),
        cirq.H(Q[0]),
        cirq.H(Q[1]),
        cirq.CNOT(Q[0], Q[1]),
    ]
    assert list(out.all_operations()) == list(cirq.Circuit(expected).all_operations())
    cirq.testing.assert_allclose_up_to_global_phase(
        cirq.unitary(cirq.Circuit(swap)), cirq.unitary(out), atol=1e-8
    )


def test_replace_swaps_uses_reverse_edge_direction():
    graph = nx.DiGraph([(Q[1], Q[0])])
    swap = cirq.SWAP(Q[0], Q[1])
    out = cirq.RouteCQC(graph)._replace_swaps_with_directional_decomposition(
        cirq.Circuit(swap), {swap}
    )
    op_list = list(out.all_operations())
    assert op_list[0] == cirq.CNOT(Q[1], Q[0])
    assert op_list[-1] == cirq.CNOT(Q[1], Q[0])


@pytest.mark.parametrize(
    'graph',
    [
        nx.DiGraph([(Q[0], Q[1]), (Q[1], Q[0])]),
        nx.Graph([(Q[0], Q[1])]),
    ],
)
def test_replace_swaps_bidirectional_edge_keeps_swap(graph):
    swap = cirq.SWAP(Q[0], Q[1])
    out = cirq.RouteCQC(graph)._replace_swaps_with_directional_decomposition(
        cirq.Circuit(swap), {swap}
    )
    assert list(out.all_operations()) == [swap]


def test_replace_swaps_ignores_swaps_not_added_by_router():
    graph = nx.DiGraph([(Q[0], Q[1])])
    swap = cirq.SWAP(Q[0], Q[1])
    other = cirq.SWAP(Q[2], Q[3])
    circuit = cirq.Circuit(swap)
    out = cirq.RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {other})
    assert list(out.all_operations()) == [swap]


def test_replace_swaps_preserves_tags_on_decomposed_ops():
    graph = nx.DiGraph([(Q[0], Q[1])])
    swap = cirq.SWAP(Q[0], Q[1]).with_tags(cirq.RoutingSwapTag())
    out = cirq.RouteCQC(graph)._replace_swaps_with_directional_decomposition(
        cirq.Circuit(swap), {swap}
    )
    op_list = list(out.all_operations())
    assert len(op_list) == 7
    assert all(cirq.RoutingSwapTag() in op.tags for op in op_list)


def test_replace_swaps_keeps_unrelated_operations():
    graph = nx.DiGraph([(Q[0], Q[1])])
    swap = cirq.SWAP(Q[0], Q[1])
    circuit = cirq.Circuit(cirq.X(Q[0]), swap)
    out = cirq.RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {swap})
    gates = [op.gate for op in out.all_operations()]
    assert cirq.X in gates
    assert not any(isinstance(op.gate, cirq.SwapPowGate) for op in out.all_operations())


def test_directed_cycle_device_graph_routing_decomposes_swaps():
    graph = cycle_digraph(4)
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[2]))
    rc, initial_mapping, swap_mapping = cirq.RouteCQC(graph).route_circuit(
        circuit, tag_inserted_swaps=True
    )

    op_list = list(rc.all_operations())
    assert not any(isinstance(op.gate, cirq.SwapPowGate) for op in op_list)
    assert any(isinstance(op.gate, cirq.CNotPowGate) for op in op_list)
    assert any(isinstance(op.gate, cirq.HPowGate) for op in op_list)
    # Every CNOT/H came from a decomposed routing swap and keeps its tag.
    for op in op_list:
        if isinstance(op.gate, (cirq.CNotPowGate, cirq.HPowGate)):
            assert cirq.RoutingSwapTag() in op.tags
    assert_all_two_qubit_ops_adjacent(rc, graph)
    assert_routing_equivalence(rc, circuit, initial_mapping, swap_mapping)


def test_directed_cycle_with_no_swaps_needed_is_unchanged():
    graph = cycle_digraph(4)
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]))
    rc, _, _ = cirq.RouteCQC(graph).route_circuit(circuit)
    assert not any(isinstance(op.gate, cirq.CNotPowGate) for op in rc.all_operations())
    assert_all_two_qubit_ops_adjacent(rc, graph)
