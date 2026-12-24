# === Segment 0 ===
from types import SimpleNamespace
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations, mapping_manager, ops

def _fixed_mapper(mapping):
    return SimpleNamespace(initial_mapping=lambda _: dict(mapping))

def _routing_tags(operation):
    return [tag for tag in operation.tags if isinstance(tag, ops.RoutingSwapTag)]

def _logical_final_order(logical_qubits, initial_mapping, final_mapping):
    return [final_mapping[initial_mapping[q]] for q in logical_qubits]

def test_disjoint_nc2_combinations_returns_only_disjoint_pairs_in_input_order_s0_1():
    pairs = [(0, 1), (2, 3), (1, 2), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5)), ((1, 2), (4, 5))]
    assert all((set(first).isdisjoint(second) for first, second in result))
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_route_cqc_equality_and_repr_round_trip_preserve_graph_s0_2():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.Graph([(q0, q1), (q1, q2)])
    router = RouteCQC(graph)
    equal_router = RouteCQC(graph.copy())
    different_graph = graph.copy()
    different_graph.add_node(cirq.LineQubit(3))
    assert router == equal_router
    assert not router == RouteCQC(different_graph)
    representation = repr(router)
    assert representation.startswith('cirq.RouteCQC(nx.Graph(')
    rebuilt = eval(representation, {'cirq': cirq, 'nx': nx})
    assert rebuilt == router
    assert nx.utils.graphs_equal(rebuilt.device_graph, graph)

def test_get_one_and_two_qubit_ops_as_timesteps_respects_two_qubit_dependencies_s0_3():
    a, b, c = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.X(a), cirq.CNOT(b, c)]), cirq.Moment([cirq.CNOT(a, b)]), cirq.Moment([cirq.Y(a), cirq.Z(c)]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[cirq.CNOT(b, c)], [cirq.CNOT(a, b)], []]
    assert single_qubit_ops == [[cirq.X(a)], [cirq.Z(c)], [cirq.Y(a)]]
    assert sum(map(len, two_qubit_ops)) == 2
    assert sum(map(len, single_qubit_ops)) == 3

def test_multiqubit_measurement_timestep_handling_and_terminal_routing_s0_4():
    logical = list(cirq.LineQubit.range(3))
    physical = list(cirq.GridQubit.rect(1, 3))
    graph = nx.path_graph(physical)
    mapping = dict(zip(logical, physical))
    terminal_measurement = cirq.measure(*logical, key='readout')
    terminal_circuit = cirq.Circuit(terminal_measurement)
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(terminal_circuit)
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[terminal_measurement]]
    routed, initial_mapping, final_mapping = RouteCQC(graph).route_circuit(terminal_circuit, initial_mapper=_fixed_mapper(mapping))
    assert list(routed.all_operations()) == [cirq.measure(*physical, key='readout')]
    assert initial_mapping == mapping
    assert final_mapping == {q: q for q in physical}
    default_measurement = cirq.measure(*logical)
    intermediate = cirq.Circuit(cirq.Moment([default_measurement]), cirq.Moment([cirq.X(logical[0])]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(intermediate)
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[cirq.measure(logical[0]), cirq.measure(logical[1]), cirq.measure(logical[2]), cirq.X(logical[0])]]

def test_intermediate_custom_key_multiqubit_measurement_is_rejected_s0_5():
    qubits = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(*qubits, key='custom')]), cirq.Moment([cirq.X(qubits[0])]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits with a custom key'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_route_circuit_rejects_nonmeasurement_operations_over_two_qubits_s0_6():
    logical = cirq.LineQubit.range(3)
    physical = cirq.GridQubit.rect(1, 3)
    graph = nx.path_graph(physical)
    circuit = cirq.Circuit(cirq.CCX(*logical))
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        RouteCQC(graph).route_circuit(circuit, initial_mapper=_fixed_mapper(dict(zip(logical, physical))))

def test_routing_inserts_expected_lookahead_swap_and_preserves_complex_state_s0_7():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    graph = nx.path_graph(physical)
    mapping = dict(zip(logical, physical))
    circuit = cirq.Circuit(cirq.rx(0.37)(logical[0]), cirq.ry(-0.29)(logical[1]), cirq.XPowGate(exponent=0.31, global_shift=-0.5)(logical[2]), cirq.CNOT(logical[0], logical[2]), cirq.CZ(logical[1], logical[2]), cirq.rz(0.23)(logical[0]))
    router = RouteCQC(graph)
    routed, initial_mapping, final_mapping = router.route_circuit(circuit, initial_mapper=_fixed_mapper(mapping), lookahead_radius=8, tag_inserted_swaps=True)
    tagged_swaps = [op for op in routed.all_operations() if op.untagged.gate == cirq.SWAP and _routing_tags(op)]
    assert len(tagged_swaps) == 1
    assert len(_routing_tags(tagged_swaps[0])) == 1
    assert initial_mapping == mapping
    assert final_mapping == {physical[0]: physical[0], physical[1]: physical[2], physical[2]: physical[1]}
    assert all((graph.has_edge(*op.qubits) for op in routed.all_operations() if cirq.num_qubits(op) == 2))
    expected_state = cirq.final_state_vector(circuit, qubit_order=logical, dtype=np.complex128)
    actual_state = cirq.final_state_vector(routed, qubit_order=_logical_final_order(logical, initial_mapping, final_mapping), dtype=np.complex128)
    assert np.isclose(np.vdot(actual_state, actual_state).real, 1.0, atol=1e-12)
    cirq.testing.assert_allclose_up_to_global_phase(actual_state, expected_state, atol=1e-08)
    called_result = router(circuit, initial_mapper=_fixed_mapper(mapping), lookahead_radius=8, tag_inserted_swaps=True)
    assert called_result == routed

def test_public_routing_on_directed_graph_decomposes_inserted_swap_s0_8():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    graph = nx.DiGraph([(physical[0], physical[1]), (physical[1], physical[2])])
    mapping = dict(zip(logical, physical))
    circuit = cirq.Circuit(cirq.ry(0.43)(logical[0]), cirq.rx(-0.17)(logical[2]), cirq.CNOT(logical[0], logical[2]))
    routed, initial_mapping, final_mapping = RouteCQC(graph).route_circuit(circuit, initial_mapper=_fixed_mapper(mapping), tag_inserted_swaps=True)
    operations = list(routed.all_operations())
    assert sum((op.untagged.gate == cirq.SWAP for op in operations)) == 0
    assert sum((op.untagged.gate == cirq.CNOT for op in operations)) == 4
    tagged_decomposition_ops = [op for op in operations if _routing_tags(op)]
    assert len(tagged_decomposition_ops) == 7
    assert all((len(_routing_tags(op)) == 1 for op in tagged_decomposition_ops))
    assert all((graph.has_edge(*op.qubits) for op in operations if op.untagged.gate == cirq.CNOT))
    assert initial_mapping == mapping
    assert set(final_mapping) == set(physical)
    assert set(final_mapping.values()) == set(physical)
    expected_state = cirq.final_state_vector(circuit, qubit_order=logical, dtype=np.complex128)
    actual_state = cirq.final_state_vector(routed, qubit_order=_logical_final_order(logical, initial_mapping, final_mapping), dtype=np.complex128)
    cirq.testing.assert_allclose_up_to_global_phase(actual_state, expected_state, atol=1e-08)

def test_directional_swap_decomposition_handles_forward_and_reverse_edges_s0_9():
    q0, q1 = cirq.LineQubit.range(2)
    routing_tag = ops.RoutingSwapTag()
    tagged_swap = cirq.SWAP(q0, q1).with_tags('inserted', routing_tag)
    for ctrl, target in ((q0, q1), (q1, q0)):
        graph = nx.DiGraph([(ctrl, target)])
        result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(cirq.Circuit(tagged_swap), {tagged_swap})
        expected_untagged = [cirq.CNOT(ctrl, target), cirq.H(ctrl), cirq.H(target), cirq.CNOT(ctrl, target), cirq.H(ctrl), cirq.H(target), cirq.CNOT(ctrl, target)]
        expected = [op.with_tags('inserted', routing_tag) for op in expected_untagged]
        assert list(result.all_operations()) == expected
        assert all((op.tags == tagged_swap.tags for op in result.all_operations()))
        assert np.allclose(cirq.unitary(result), cirq.unitary(cirq.Circuit(cirq.SWAP(q0, q1))), atol=1e-08)

def test_directional_swap_replacement_leaves_nonrouting_and_bidirectional_swaps_s0_10():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.DiGraph([(q0, q1), (q1, q0)])
    bidirectional_swap = cirq.SWAP(q0, q1).with_tags('routing')
    no_edge_swap = cirq.SWAP(q1, q2).with_tags('routing')
    nonrouting_swap = cirq.SWAP(q0, q1).with_tags('user')
    circuit = cirq.Circuit(bidirectional_swap, no_edge_swap, nonrouting_swap)
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {bidirectional_swap, no_edge_swap})
    assert list(result.all_operations()) == [bidirectional_swap, no_edge_swap, nonrouting_swap]

def test_initial_candidate_swaps_uses_undirected_view_of_directed_device_s0_11():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    graph = nx.DiGraph([(physical[0], physical[1]), (physical[2], physical[1])])
    mm = mapping_manager.MappingManager(graph, dict(zip(logical, physical)))
    i0, i1, i2 = [mm.logical_qid_to_int[q] for q in logical]
    candidates = RouteCQC._initial_candidate_swaps(mm, [(i0, i2)])
    assert {frozenset(swap) for swap in candidates} == {frozenset((i0, i1)), frozenset((i1, i2))}
    assert len(candidates) == 2

def test_brute_force_strategy_moves_furthest_pair_along_shortest_path_s0_12():
    logical = cirq.NamedQubit.range(4, prefix='l')
    physical = cirq.LineQubit.range(4)
    mm = mapping_manager.MappingManager(nx.path_graph(physical), dict(zip(logical, physical)))
    i0, i1, i2, i3 = [mm.logical_qid_to_int[q] for q in logical]
    swaps = RouteCQC._brute_force_strategy(mm, [[(i0, i2), (i0, i3)]], timestep=0)
    assert swaps == ((i0, i1), (i0, i2))
    assert len(swaps) == mm.dist_on_device(i0, i3, undirected=True) - 1
    for swap in swaps:
        mm.apply_swap(*swap)
    assert mm.dist_on_device(i0, i3, undirected=True) == 1

def test_route_falls_back_to_brute_force_and_tags_inserted_swap_s0_13(monkeypatch):
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    mm = mapping_manager.MappingManager(nx.path_graph(physical), dict(zip(logical, physical)))

    def no_choice(cls, manager, two_qubit_ops_ints, timestep, lookahead_radius):
        return None
    monkeypatch.setattr(RouteCQC, '_choose_single_swap', classmethod(no_choice))
    monkeypatch.setattr(RouteCQC, '_choose_pair_of_swaps', classmethod(no_choice))
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_qubit_ops=[[cirq.CNOT(logical[0], logical[2])]], single_qubit_ops=[[cirq.X(logical[1])]], lookahead_radius=1, tag_inserted_swaps=True)
    assert len(routed_ops) == 1
    assert len(routed_ops[0]) == 3
    assert routed_ops[0][0] == cirq.X(physical[1])
    inserted_swap = routed_ops[0][1]
    assert inserted_swap.untagged == cirq.SWAP(physical[0], physical[1])
    assert len(_routing_tags(inserted_swap)) == 1
    assert inserted_swaps == {inserted_swap}
    assert routed_ops[0][2] == cirq.CNOT(physical[1], physical[2])
    logical_zero_int = mm.logical_qid_to_int[logical[0]]
    final_physical_int = mm.logical_to_physical[logical_zero_int]
    assert mm.int_to_physical_qid[final_physical_int] == physical[1]

# === Segment 1 ===
from types import SimpleNamespace
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, mapping_manager

def _fixed_mapper_s1(mapping):
    return SimpleNamespace(initial_mapping=lambda _: dict(mapping))

def _logical_final_order_s1(logical_qubits, initial_mapping, final_mapping):
    return [final_mapping[initial_mapping[q]] for q in logical_qubits]

def test_deep_context_unrolls_three_qubit_circuit_operation_before_routing_s1_1():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    graph = nx.path_graph(physical)
    mapping = dict(zip(logical, physical))
    inner = cirq.FrozenCircuit(cirq.CNOT(logical[0], logical[1]), cirq.CNOT(logical[1], logical[2]))
    circuit = cirq.Circuit(cirq.CircuitOperation(inner))
    router = RouteCQC(graph)
    for deep in (False, True):
        with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits\\.'):
            router.route_circuit(circuit, initial_mapper=_fixed_mapper_s1(mapping), context=cirq.TransformerContext(deep=deep))
    explicitly_unrolled = cirq.Circuit(inner.all_operations())
    routed, initial_mapping, final_mapping = router.route_circuit(explicitly_unrolled, initial_mapper=_fixed_mapper_s1(mapping), context=cirq.TransformerContext(deep=True))
    assert list(routed.all_operations()) == [cirq.CNOT(physical[0], physical[1]), cirq.CNOT(physical[1], physical[2])]
    assert initial_mapping == mapping
    assert final_mapping == {q: q for q in physical}

def test_default_line_mapper_routes_embeddable_line_without_swaps_and_preserves_state_s1_2():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    graph = nx.path_graph(physical)
    circuit = cirq.Circuit(cirq.H(logical[0]), cirq.rx(0.21)(logical[1]), cirq.CNOT(logical[0], logical[1]), cirq.CNOT(logical[1], logical[2]))
    routed, initial_mapping, final_mapping = RouteCQC(graph).route_circuit(circuit)
    assert set(initial_mapping) == set(logical)
    assert set(initial_mapping.values()) == set(physical)
    assert len(set(initial_mapping.values())) == len(logical)
    assert final_mapping == {physical[0]: physical[1], physical[1]: physical[0], physical[2]: physical[2]}
    swap_operations = [op for op in routed.all_operations() if op.untagged.gate == cirq.SWAP]
    assert len(swap_operations) == 1
    assert frozenset(swap_operations[0].qubits) == frozenset(physical[:2])
    assert all((graph.has_edge(*op.qubits) for op in routed.all_operations() if cirq.num_qubits(op) == 2))
    expected_state = cirq.final_state_vector(circuit, qubit_order=logical, dtype=np.complex128)
    actual_state = cirq.final_state_vector(routed, qubit_order=_logical_final_order_s1(logical, initial_mapping, final_mapping), dtype=np.complex128)
    assert np.isclose(np.linalg.norm(actual_state), 1.0, atol=1e-12)
    cirq.testing.assert_allclose_up_to_global_phase(actual_state, expected_state, atol=1e-08)

def test_cost_returns_lexicographic_distance_metrics_and_restores_mapping_s1_3():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    graph = nx.path_graph(physical)
    mm = mapping_manager.MappingManager(graph, dict(zip(logical, physical)))
    i0, i1, i2 = [mm.logical_qid_to_int[q] for q in logical]
    original_logical_to_physical = np.array(mm.logical_to_physical, copy=True)
    original_physical_to_logical = np.array(mm.physical_to_logical, copy=True)
    timestep_ops = [(i0, i2), (i0, i1)]
    unchanged_cost = RouteCQC._cost(mm, (), timestep_ops)
    swap_cost = RouteCQC._cost(mm, ((i0, i1),), timestep_ops)
    assert unchanged_cost == (2, 3)
    assert swap_cost == (1, 2)
    np.testing.assert_array_equal(mm.logical_to_physical, original_logical_to_physical)
    np.testing.assert_array_equal(mm.physical_to_logical, original_physical_to_logical)

def test_choose_optimal_swap_resolves_with_lookahead_and_reports_unresolved_tie_s1_4():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    mm = mapping_manager.MappingManager(nx.path_graph(physical), dict(zip(logical, physical)))
    i0, i1, i2 = [mm.logical_qid_to_int[q] for q in logical]
    swap_left = ((i0, i1),)
    swap_right = ((i1, i2),)
    original_logical_to_physical = np.array(mm.logical_to_physical, copy=True)
    original_physical_to_logical = np.array(mm.physical_to_logical, copy=True)
    unresolved = RouteCQC._choose_optimal_swap(mm, [[(i0, i2)], [(i0, i2)]], timestep=0, lookahead_radius=1, sigma=[swap_left, swap_right])
    assert unresolved is None
    resolved = RouteCQC._choose_optimal_swap(mm, [[(i0, i2)], [(i1, i2)]], timestep=0, lookahead_radius=2, sigma=[swap_left, swap_right])
    assert resolved == swap_right
    end_of_circuit_tie = RouteCQC._choose_optimal_swap(mm, [[(i0, i2)]], timestep=0, lookahead_radius=2, sigma=[swap_left, swap_right])
    assert end_of_circuit_tie == swap_left
    np.testing.assert_array_equal(mm.logical_to_physical, original_logical_to_physical)
    np.testing.assert_array_equal(mm.physical_to_logical, original_physical_to_logical)

def test_choose_single_and_pair_of_swaps_use_candidate_costs_s1_5():
    logical3 = cirq.NamedQubit.range(3, prefix='a')
    physical3 = cirq.LineQubit.range(3)
    mm3 = mapping_manager.MappingManager(nx.path_graph(physical3), dict(zip(logical3, physical3)))
    a0, a1, a2 = [mm3.logical_qid_to_int[q] for q in logical3]
    chosen_single = RouteCQC._choose_single_swap(mm3, [[(a0, a2)], [(a1, a2)]], timestep=0, lookahead_radius=2)
    assert len(chosen_single) == 1
    assert frozenset(chosen_single[0]) == frozenset((a1, a2))
    logical4 = cirq.NamedQubit.range(4, prefix='b')
    physical4 = cirq.LineQubit.range(4)
    mm4 = mapping_manager.MappingManager(nx.path_graph(physical4), dict(zip(logical4, physical4)))
    b0, b1, b2, b3 = [mm4.logical_qid_to_int[q] for q in logical4]
    chosen_pair = RouteCQC._choose_pair_of_swaps(mm4, [[(b0, b2), (b1, b3)]], timestep=0, lookahead_radius=1)
    assert len(chosen_pair) == 2
    assert {frozenset(swap) for swap in chosen_pair} == {frozenset((b0, b1)), frozenset((b2, b3))}
    assert set(chosen_pair[0]).isdisjoint(chosen_pair[1])

# === Segment 2 ===
from types import SimpleNamespace
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations, mapping_manager, ops

def test_qsc_r1_disjoint_nc2_combinations_exact_order_and_overlap_semantics_s2_1():
    pairs = [(0, 1), (2, 3), (1, 2), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5)), ((1, 2), (4, 5))]
    for first, second in result:
        assert set(first).isdisjoint(second)

def test_qsc_r1_timestep_factoring_preserves_complex_gates_and_dependencies_s2_2():
    q0, q1, q2 = cirq.LineQubit.range(3)
    rng = np.random.default_rng(42)
    z2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    u2, r2 = np.linalg.qr(z2)
    u2 = u2 * (np.diag(r2) / np.abs(np.diag(r2)))
    z4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u4, r4 = np.linalg.qr(z4)
    u4 = u4 * (np.diag(r4) / np.abs(np.diag(r4)))
    op_u = cirq.MatrixGate(u2).on(q0)
    op_phase = cirq.ZPowGate(exponent=0.37, global_shift=0.19).on(q1)
    op_entangling = cirq.MatrixGate(u4).on(q0, q1)
    op_y = cirq.YPowGate(exponent=0.73, global_shift=-0.11).on(q1)
    op_cnot = cirq.CNOT(q1, q2)
    circuit = cirq.Circuit(cirq.Moment([op_u, op_phase]), cirq.Moment([op_entangling]), cirq.Moment([op_y]), cirq.Moment([op_cnot]))
    two_qubit, single_qubit = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit == [[op_entangling], [op_cnot]]
    assert single_qubit == [[op_u, op_phase], [op_y]]
    np.testing.assert_allclose(cirq.unitary(single_qubit[0][0]), u2, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(cirq.unitary(two_qubit[0][0]), u4, rtol=1e-07, atol=1e-08)
    expected_phase = np.diag([np.exp(1j * np.pi * 0.37 * 0.19), np.exp(1j * np.pi * 0.37 * (1 + 0.19))])
    np.testing.assert_allclose(cirq.unitary(single_qubit[0][1]), expected_phase, rtol=1e-07, atol=1e-08)
    assert abs(expected_phase[1, 1].imag) > 0.1

def test_qsc_r1_multiqubit_measurement_splitting_terminal_and_error_contracts_s2_3():
    q0, q1, q2 = cirq.LineQubit.range(3)
    default_measurement = cirq.measure(q0, q1, q2)
    intermediate = cirq.Circuit(cirq.Moment([default_measurement]), cirq.Moment([cirq.X(q0)]))
    two_qubit, single_qubit = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(intermediate)
    assert two_qubit == [[]]
    assert single_qubit == [[cirq.measure(q0), cirq.measure(q1), cirq.measure(q2), cirq.X(q0)]]
    assert [cirq.measurement_key_name(op) for op in single_qubit[0][:3]] == [str(q0), str(q1), str(q2)]
    terminal_op = cirq.measure(q0, q1, q2, key='terminal-result')
    terminal = cirq.Circuit(cirq.Moment([terminal_op]))
    terminal_two, terminal_single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(terminal)
    assert terminal_two == [[]]
    assert terminal_single == [[terminal_op]]
    assert cirq.measurement_key_name(terminal_single[0][0]) == 'terminal-result'
    custom_intermediate = cirq.Circuit(cirq.Moment([cirq.measure(q0, q1, q2, key='custom')]), cirq.Moment([cirq.X(q0)]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits with a custom key are not supported'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(custom_intermediate)
    physical = cirq.LineQubit.range(3, 6)
    graph = nx.path_graph(physical)
    mapper = SimpleNamespace(initial_mapping=lambda _: {q0: physical[0], q1: physical[1], q2: physical[2]})
    routed, initial, final = RouteCQC(graph).route_circuit(terminal, initial_mapper=mapper)
    routed_ops = list(routed.all_operations())
    assert initial == {q0: physical[0], q1: physical[1], q2: physical[2]}
    assert final == {q: q for q in physical}
    assert len(routed_ops) == 1
    assert routed_ops[0].qubits == tuple(physical)
    assert cirq.measurement_key_name(routed_ops[0]) == 'terminal-result'

def test_qsc_r1_route_phase_rich_nonlocal_gate_preserves_logical_state_and_tags_swaps_s2_4():
    logical = cirq.NamedQubit.range(3, prefix='q')
    physical = cirq.LineQubit.range(3)
    graph = nx.path_graph(physical)
    rng = np.random.default_rng(42)
    z2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    u2, r2 = np.linalg.qr(z2)
    u2 = u2 * (np.diag(r2) / np.abs(np.diag(r2)))
    z4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u4, r4 = np.linalg.qr(z4)
    u4 = u4 * (np.diag(r4) / np.abs(np.diag(r4)))
    circuit = cirq.Circuit(cirq.Moment([cirq.MatrixGate(u2).on(logical[0]), cirq.ZPowGate(exponent=0.37, global_shift=0.13).on(logical[1])]), cirq.Moment([cirq.MatrixGate(u4).on(logical[0], logical[2])]), cirq.Moment([cirq.XPowGate(exponent=0.73).on(logical[2])]))
    initial_mapping = dict(zip(logical, physical))
    mapper = SimpleNamespace(initial_mapping=lambda _: initial_mapping.copy())
    router = RouteCQC(graph)
    routed, returned_initial, final_mapping = router.route_circuit(circuit, initial_mapper=mapper, tag_inserted_swaps=True, lookahead_radius=3)
    routed_via_call = router(circuit, initial_mapper=mapper, tag_inserted_swaps=True, lookahead_radius=3)
    assert routed_via_call == routed
    assert returned_initial == initial_mapping
    assert set(final_mapping) == set(physical)
    assert set(final_mapping.values()) == set(physical)
    routed_operations = list(routed.all_operations())
    inserted_swaps = [op for op in routed_operations if op.untagged.gate == cirq.SWAP and any((isinstance(tag, ops.RoutingSwapTag) for tag in op.tags))]
    assert len(inserted_swaps) >= 1
    for op in routed_operations:
        assert set(op.qubits) <= set(physical)
        if len(op.qubits) == 2:
            assert graph.has_edge(*op.qubits) or graph.has_edge(*reversed(op.qubits))
    preserved_complex_ops = [op for op in routed_operations if len(op.qubits) == 2 and op.untagged.gate != cirq.SWAP]
    assert len(preserved_complex_ops) == 1
    np.testing.assert_allclose(cirq.unitary(preserved_complex_ops[0]), u4, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(u4.imag)) > 0.1
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    expected_state = cirq.final_state_vector(circuit, initial_state=psi, qubit_order=logical)
    physical_state = cirq.final_state_vector(routed, initial_state=psi, qubit_order=physical)
    final_physical_for_logical = [final_mapping[initial_mapping[q]] for q in logical]
    axes = [physical.index(q) for q in final_physical_for_logical]
    recovered_logical_state = physical_state.reshape((2, 2, 2)).transpose(axes).reshape(8)
    np.testing.assert_allclose(np.outer(recovered_logical_state, recovered_logical_state.conj()), np.outer(expected_state, expected_state.conj()), rtol=1e-06, atol=1e-07)
    pauli_yii = np.kron(np.kron(cirq.unitary(cirq.Y), np.eye(2)), np.eye(2))
    recovered_y = np.vdot(recovered_logical_state, pauli_yii @ recovered_logical_state)
    expected_y = np.vdot(expected_state, pauli_yii @ expected_state)
    np.testing.assert_allclose(recovered_y, expected_y, rtol=1e-06, atol=1e-07)

def test_qsc_r1_directional_swap_decomposition_preserves_phase_rich_action_and_tags_s2_5():
    q0, q1 = cirq.LineQubit.range(2)
    rng = np.random.default_rng(42)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    u, r = np.linalg.qr(z)
    u = u * (np.diag(r) / np.abs(np.diag(r)))
    tag = 'routing-swap'
    tagged_swap = cirq.SWAP(q0, q1).with_tags(tag)
    circuit = cirq.Circuit(cirq.Moment([cirq.MatrixGate(u).on(q0)]), cirq.Moment([tagged_swap]))
    graph = nx.DiGraph()
    graph.add_nodes_from([q0, q1])
    graph.add_edge(q1, q0)
    transformed = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {tagged_swap})
    transformed_ops = list(transformed.all_operations())
    cnot_ops = [op for op in transformed_ops if op.untagged.gate == cirq.CNOT]
    assert len(transformed_ops) == 8
    assert len(cnot_ops) == 3
    assert all((op.qubits == (q1, q0) for op in cnot_ops))
    assert all((tag in op.tags for op in transformed_ops[1:]))
    expected_u = circuit.unitary(qubit_order=[q0, q1])
    actual_u = transformed.unitary(qubit_order=[q0, q1])
    overlap = abs(np.trace(expected_u.conj().T @ actual_u)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-07, atol=1e-08)
    pauli_yx = np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.X))
    pauli_zy = np.kron(cirq.unitary(cirq.Z), cirq.unitary(cirq.Y))
    expected_transfer = np.real(np.trace(expected_u.conj().T @ pauli_yx @ expected_u @ pauli_zy)) / 4
    actual_transfer = np.real(np.trace(actual_u.conj().T @ pauli_yx @ actual_u @ pauli_zy)) / 4
    np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-07, atol=1e-08)
    psi = np.array([0.31, 0.47j, 0.53 * np.exp(0.37j), 0.63 * np.exp(-0.73j)], dtype=complex)
    psi /= np.linalg.norm(psi)
    expected_state = expected_u @ psi
    actual_state = actual_u @ psi
    np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(expected_state, expected_state.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r1_directional_swap_replacement_leaves_nonrouting_and_bidirectional_swaps_s2_6():
    q0, q1 = cirq.LineQubit.range(2)
    selected = cirq.SWAP(q0, q1).with_tags('selected')
    unselected = cirq.SWAP(q0, q1).with_tags('unselected')
    bidirectional = nx.DiGraph()
    bidirectional.add_edges_from([(q0, q1), (q1, q0)])
    selected_circuit = cirq.Circuit(cirq.Moment([selected]))
    bidirectional_result = RouteCQC(bidirectional)._replace_swaps_with_directional_decomposition(selected_circuit, {selected})
    assert list(bidirectional_result.all_operations()) == [selected]
    edgeless = nx.DiGraph()
    edgeless.add_nodes_from([q0, q1])
    edgeless_result = RouteCQC(edgeless)._replace_swaps_with_directional_decomposition(selected_circuit, {selected})
    assert list(edgeless_result.all_operations()) == [selected]
    forward_only = nx.DiGraph([(q0, q1)])
    unselected_circuit = cirq.Circuit(cirq.Moment([unselected]))
    unselected_result = RouteCQC(forward_only)._replace_swaps_with_directional_decomposition(unselected_circuit, {selected})
    assert list(unselected_result.all_operations()) == [unselected]

def test_qsc_r1_route_repeated_heuristic_choice_uses_seen_fallback_s2_7(monkeypatch):
    physical = cirq.LineQubit.range(4)
    logical = cirq.NamedQubit.range(4, prefix='l')
    manager = mapping_manager.MappingManager(nx.path_graph(physical), dict(zip(logical, physical)))
    ids = [manager.logical_qid_to_int[q] for q in logical]
    l0, l1, _, l3 = ids
    rng = np.random.default_rng(42)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    unitary, r = np.linalg.qr(z)
    unitary = unitary * (np.diag(r) / np.abs(np.diag(r)))
    two_qubit_op = cirq.MatrixGate(unitary).on(logical[0], logical[3])
    phase_op = cirq.ZPowGate(exponent=0.37, global_shift=0.21).on(logical[2])
    calls = {'count': 0}

    def repeated_choice(cls, mm, two_qubit_ops, timestep, lookahead_radius):
        calls['count'] += 1
        return ((l0, l1),)
    monkeypatch.setattr(RouteCQC, '_choose_single_swap', classmethod(repeated_choice))
    routed, inserted = RouteCQC._route(manager, [[two_qubit_op]], [[phase_op]], lookahead_radius=1, tag_inserted_swaps=True)
    assert calls['count'] == 2
    assert len(routed) == 1
    assert len(routed[0]) == 4
    assert routed[0][0].qubits == (physical[2],)
    assert routed[0][1].untagged == cirq.SWAP(physical[0], physical[1])
    assert routed[0][2].untagged == cirq.SWAP(physical[1], physical[2])
    assert routed[0][3].qubits == (physical[2], physical[3])
    assert inserted == {routed[0][1], routed[0][2]}
    for swap in routed[0][1:3]:
        assert any((isinstance(tag, ops.RoutingSwapTag) for tag in swap.tags))
    np.testing.assert_allclose(cirq.unitary(routed[0][3]), unitary, rtol=1e-07, atol=1e-08)
    expected_phase = np.diag([np.exp(1j * np.pi * 0.37 * 0.21), np.exp(1j * np.pi * 0.37 * 1.21)])
    np.testing.assert_allclose(cirq.unitary(routed[0][0]), expected_phase, rtol=1e-07, atol=1e-08)

def test_qsc_r1_route_none_heuristics_uses_bruteforce_fallback_s2_8(monkeypatch):
    physical = cirq.LineQubit.range(4)
    logical = cirq.NamedQubit.range(4, prefix='l')
    manager = mapping_manager.MappingManager(nx.path_graph(physical), dict(zip(logical, physical)))
    rng = np.random.default_rng(91)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    unitary, r = np.linalg.qr(z)
    unitary = unitary * (np.diag(r) / np.abs(np.diag(r)))
    gate_op = cirq.MatrixGate(unitary).on(logical[0], logical[3])
    monkeypatch.setattr(RouteCQC, '_choose_single_swap', classmethod(lambda cls, mm, two, timestep, radius: None))
    monkeypatch.setattr(RouteCQC, '_choose_pair_of_swaps', classmethod(lambda cls, mm, two, timestep, radius: None))
    routed, inserted = RouteCQC._route(manager, [[gate_op]], [[]], lookahead_radius=1, tag_inserted_swaps=False)
    assert routed[0][0] == cirq.SWAP(physical[0], physical[1])
    assert routed[0][1] == cirq.SWAP(physical[1], physical[2])
    assert routed[0][2].qubits == (physical[2], physical[3])
    assert inserted == {routed[0][0], routed[0][1]}
    assert all((op.tags == () for op in inserted))
    np.testing.assert_allclose(cirq.unitary(routed[0][2]), unitary, rtol=1e-07, atol=1e-08)

def test_qsc_r1_repr_and_equality_encode_graph_structure_s2_9():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.Graph()
    graph.add_edges_from([(q0, q1), (q1, q2)])
    router = RouteCQC(graph)
    rebuilt = eval(repr(router), {'cirq': cirq, 'nx': nx})
    assert rebuilt == router
    assert router == RouteCQC(graph.copy())
    assert router != RouteCQC(nx.Graph([(q0, q1)]))
    assert repr(router).startswith('cirq.RouteCQC(nx.Graph(')
    assert set(rebuilt.device_graph.nodes) == {q0, q1, q2}
    assert set(map(frozenset, rebuilt.device_graph.edges)) == {frozenset((q0, q1)), frozenset((q1, q2))}

# === Segment 3 ===
from types import SimpleNamespace
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations, mapping_manager, ops

def test_qsc_r2_disjoint_nc2_combinations_preserves_exact_order_and_orientation_s3_1():
    pairs = [(0, 1), (2, 3), (1, 2), (4, 5)]
    assert _disjoint_nc2_combinations(pairs) == [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5)), ((1, 2), (4, 5))]
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_qsc_r2_factor_timesteps_preserves_one_and_two_qubit_dependencies_s3_2():
    q0, q1, q2 = cirq.LineQubit.range(3)
    first_two_qubit = cirq.CZ(q1, q2)
    second_two_qubit = cirq.CNOT(q0, q2)
    circuit = cirq.Circuit(cirq.Moment([cirq.X(q0), first_two_qubit]), cirq.Moment([cirq.Y(q1)]), cirq.Moment([second_two_qubit]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[first_two_qubit], [second_two_qubit]]
    assert single_qubit_ops == [[cirq.X(q0)], [cirq.Y(q1)]]

def test_qsc_r2_multiqubit_measurement_key_and_terminal_contracts_s3_3():
    q0, q1, q2 = cirq.LineQubit.range(3)
    default_measurement = cirq.measure(q0, q1, q2)
    intermediate_default = cirq.Circuit(cirq.Moment([default_measurement]), cirq.Moment([cirq.X(q0)]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(intermediate_default)
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[cirq.measure(q0), cirq.measure(q1), cirq.measure(q2), cirq.X(q0)]]
    terminal_custom = cirq.measure(q0, q1, q2, key='joint-result')
    terminal_circuit = cirq.Circuit(terminal_custom)
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(terminal_circuit)
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[terminal_custom]]
    intermediate_custom = cirq.Circuit(cirq.Moment([terminal_custom]), cirq.Moment([cirq.X(q0)]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits with a custom key are not supported'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(intermediate_custom)

def test_qsc_r2_route_terminal_custom_measurement_maps_all_qubits_and_key_exactly_s3_4():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    graph = nx.path_graph(physical)
    initial_mapping = {logical[0]: physical[2], logical[1]: physical[0], logical[2]: physical[1]}
    mapper = SimpleNamespace(initial_mapping=lambda _: initial_mapping.copy())
    measurement = cirq.measure(*logical, key='joint-result')
    routed, returned_initial, final_permutation = RouteCQC(graph).route_circuit(cirq.Circuit(measurement), initial_mapper=mapper)
    assert returned_initial == initial_mapping
    assert final_permutation == {q: q for q in physical}
    assert list(routed.all_operations()) == [cirq.measure(physical[2], physical[0], physical[1], key='joint-result')]

def test_qsc_r2_rejects_nonmeasurement_three_qubit_operation_before_mapping_s3_5():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.path_graph([q0, q1, q2])

    def mapping_must_not_be_requested(_):
        raise AssertionError('validation must occur before initial mapping')
    mapper = SimpleNamespace(initial_mapping=mapping_must_not_be_requested)
    circuit = cirq.Circuit(cirq.CCX(q0, q1, q2))
    with pytest.raises(ValueError, match='^Input circuit must only have ops that act on 1 or 2 qubits\\.$'):
        RouteCQC(graph).route_circuit(circuit, initial_mapper=mapper)

def test_qsc_r2_directional_swap_decomposition_exact_unitary_tags_and_controls_s3_6():
    q0, q1 = cirq.LineQubit.range(2)
    for edge, expected_cnot in [((q0, q1), cirq.CNOT(q0, q1)), ((q1, q0), cirq.CNOT(q1, q0))]:
        graph = nx.DiGraph()
        graph.add_nodes_from([q0, q1])
        graph.add_edge(*edge)
        tagged_swap = cirq.SWAP(q0, q1).with_tags('route')
        circuit = cirq.Circuit(tagged_swap)
        decomposed = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {tagged_swap})
        flattened = list(decomposed.all_operations())
        assert len(flattened) == 7
        assert all((op.tags == ('route',) for op in flattened))
        assert sum((op.untagged == expected_cnot for op in flattened)) == 3
        assert sum((op.untagged == cirq.H(q0) for op in flattened)) == 2
        assert sum((op.untagged == cirq.H(q1) for op in flattened)) == 2
        expected_u = cirq.Circuit(cirq.SWAP(q0, q1)).unitary(qubit_order=[q0, q1])
        actual_u = decomposed.unitary(qubit_order=[q0, q1])
        np.testing.assert_allclose(actual_u, expected_u, rtol=1e-07, atol=1e-08)
    tagged_swap = cirq.SWAP(q0, q1).with_tags('route')
    original = cirq.Circuit(tagged_swap)
    bidirectional = nx.DiGraph([(q0, q1), (q1, q0)])
    unchanged = RouteCQC(bidirectional)._replace_swaps_with_directional_decomposition(original, {tagged_swap})
    assert list(unchanged.all_operations()) == [tagged_swap]
    disconnected = nx.DiGraph()
    disconnected.add_nodes_from([q0, q1])
    unchanged = RouteCQC(disconnected)._replace_swaps_with_directional_decomposition(original, {tagged_swap})
    assert list(unchanged.all_operations()) == [tagged_swap]
    one_direction = nx.DiGraph([(q0, q1)])
    not_selected = RouteCQC(one_direction)._replace_swaps_with_directional_decomposition(original, set())
    assert list(not_selected.all_operations()) == [tagged_swap]

def test_qsc_r2_cost_is_quantitative_and_restores_mapping_exactly_s3_7():
    physical = cirq.LineQubit.range(4)
    logical = cirq.NamedQubit.range(4, prefix='l')
    graph = nx.path_graph(physical)
    mm = mapping_manager.MappingManager(graph, {logical[i]: physical[i] for i in range(4)})
    ids = [mm.logical_qid_to_int[q] for q in logical]
    before_logical_to_physical = list(mm.logical_to_physical)
    before_physical_to_logical = list(mm.physical_to_logical)
    cost = RouteCQC._cost(mm, ((ids[0], ids[1]),), ((ids[0], ids[3]), (ids[1], ids[2])))
    assert cost == (2, 4)
    assert list(mm.logical_to_physical) == before_logical_to_physical
    assert list(mm.physical_to_logical) == before_physical_to_logical
    assert RouteCQC._cost(mm, (), ()) == (0, 0)
    assert list(mm.logical_to_physical) == before_logical_to_physical
    assert list(mm.physical_to_logical) == before_physical_to_logical

def test_qsc_r2_brute_force_strategy_matches_shortest_path_swap_sequence_s3_8():
    physical = cirq.LineQubit.range(5)
    logical = cirq.NamedQubit.range(5, prefix='l')
    graph = nx.path_graph(physical)
    mm = mapping_manager.MappingManager(graph, {logical[i]: physical[i] for i in range(5)})
    ids = [mm.logical_qid_to_int[q] for q in logical]
    swaps = RouteCQC._brute_force_strategy(mm, [[(ids[0], ids[4])]], timestep=0)
    assert swaps == ((ids[0], ids[1]), (ids[0], ids[2]), (ids[0], ids[3]))
    before = list(mm.logical_to_physical)
    for swap in swaps:
        mm.apply_swap(*swap)
    assert mm.dist_on_device(ids[0], ids[4], undirected=True) == 1
    for swap in reversed(swaps):
        mm.apply_swap(*swap)
    assert list(mm.logical_to_physical) == before

def test_qsc_r2_initial_candidates_use_undirected_view_of_directed_device_s3_9():
    physical = cirq.LineQubit.range(4)
    logical = cirq.NamedQubit.range(4, prefix='l')
    graph = nx.DiGraph()
    graph.add_nodes_from(physical)
    for left, right in zip(physical, physical[1:]):
        graph.add_edge(left, right)
        graph.add_edge(right, left)
    mm = mapping_manager.MappingManager(graph, {logical[i]: physical[i] for i in range(4)})
    ids = [mm.logical_qid_to_int[q] for q in logical]
    candidates = RouteCQC._initial_candidate_swaps(mm, [(ids[0], ids[3])])
    normalized = {frozenset(pair) for pair in candidates}
    assert normalized == {frozenset((ids[0], ids[1])), frozenset((ids[2], ids[3]))}
    assert all((len(pair) == 2 for pair in normalized))

def test_qsc_r2_choose_optimal_swap_lookahead_ties_and_boundaries_s3_10(monkeypatch):
    swap_a = ((0, 1),)
    swap_b = ((2, 3),)
    sigma = [swap_a, swap_b]
    timesteps = [[(10, 11)], [(12, 13)]]
    calls = []

    def fake_cost(cls, mm, swaps, two_qubit_ops):
        calls.append((swaps, tuple(two_qubit_ops)))
        if two_qubit_ops[0] == (10, 11):
            return (4, 8)
        return (3, 7) if swaps == swap_a else (2, 5)
    monkeypatch.setattr(RouteCQC, '_cost', classmethod(fake_cost))
    chosen = RouteCQC._choose_optimal_swap(None, timesteps, timestep=0, lookahead_radius=2, sigma=sigma)
    assert chosen == swap_b
    assert calls == [(swap_a, ((10, 11),)), (swap_b, ((10, 11),)), (swap_a, ((12, 13),)), (swap_b, ((12, 13),))]
    calls.clear()
    unresolved = RouteCQC._choose_optimal_swap(None, timesteps, timestep=0, lookahead_radius=1, sigma=sigma)
    assert unresolved is None
    assert calls == [(swap_a, ((10, 11),)), (swap_b, ((10, 11),))]
    calls.clear()
    zero_lookahead = RouteCQC._choose_optimal_swap(None, timesteps, timestep=0, lookahead_radius=0, sigma=sigma)
    assert zero_lookahead is None
    assert calls == []
    calls.clear()
    beyond_horizon = RouteCQC._choose_optimal_swap(None, [[(10, 11)]], timestep=0, lookahead_radius=2, sigma=sigma)
    assert beyond_horizon == swap_a
    assert calls == [(swap_a, ((10, 11),)), (swap_b, ((10, 11),))]
    calls.clear()
    sole_candidate = RouteCQC._choose_optimal_swap(None, timesteps, timestep=0, lookahead_radius=8, sigma=[swap_b])
    assert sole_candidate == swap_b
    assert calls == []

def test_qsc_r2_phase_rich_routing_matches_logical_unitary_up_to_global_phase_s3_11():
    rng = np.random.default_rng(42)
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    graph = nx.path_graph(physical)
    initial_mapping = {logical[0]: physical[0], logical[1]: physical[2], logical[2]: physical[1]}
    mapper = SimpleNamespace(initial_mapping=lambda _: initial_mapping.copy())
    z4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q4, r4 = np.linalg.qr(z4)
    phase4 = np.diag(r4) / np.abs(np.diag(r4))
    generic_two_qubit_u = q4 * phase4
    z2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q2, r2 = np.linalg.qr(z2)
    phase2 = np.diag(r2) / np.abs(np.diag(r2))
    generic_one_qubit_u = q2 * phase2
    circuit = cirq.Circuit(cirq.Moment([cirq.MatrixGate(generic_two_qubit_u)(logical[0], logical[1]), cirq.MatrixGate(generic_one_qubit_u)(logical[2])]), cirq.Moment([cirq.ISWAP(logical[1], logical[2]) ** 0.37]), cirq.Moment([cirq.ZPowGate(exponent=0.73)(logical[0])]))
    routed, returned_initial, final_permutation = RouteCQC(graph).route_circuit(circuit, lookahead_radius=2, tag_inserted_swaps=True, initial_mapper=mapper)
    assert returned_initial == initial_mapping
    assert set(final_permutation) == set(physical)
    assert set(final_permutation.values()) == set(physical)
    routed_operations = list(routed.all_operations())
    inserted_swaps = [op for op in routed_operations if op.gate == cirq.SWAP and any((isinstance(tag, ops.RoutingSwapTag) for tag in op.tags))]
    assert inserted_swaps
    for op in routed_operations:
        if cirq.num_qubits(op) == 2:
            assert graph.has_edge(*op.qubits) or graph.has_edge(*reversed(op.qubits))
    final_logical_to_physical = {logical_qubit: final_permutation[initial_mapping[logical_qubit]] for logical_qubit in logical}
    physical_index = {q: i for i, q in enumerate(physical)}
    logical_index = {q: i for i, q in enumerate(logical)}

    def logical_state_to_initial_physical(vector):
        axes = [logical_index[next((lq for lq, pq in initial_mapping.items() if pq == physical_qubit))] for physical_qubit in physical]
        return vector.reshape((2, 2, 2)).transpose(axes).reshape(8)

    def final_physical_state_to_logical(vector):
        axes = [physical_index[final_logical_to_physical[logical_qubit]] for logical_qubit in logical]
        return vector.reshape((2, 2, 2)).transpose(axes).reshape(8)
    input_permutation = np.column_stack([logical_state_to_initial_physical(np.eye(8, dtype=complex)[:, column]) for column in range(8)])
    output_permutation = np.column_stack([final_physical_state_to_logical(np.eye(8, dtype=complex)[:, column]) for column in range(8)])
    expected_u = circuit.unitary(qubit_order=logical)
    physical_u = routed.unitary(qubit_order=physical)
    effective_logical_u = output_permutation @ physical_u @ input_permutation
    overlap = abs(np.trace(expected_u.conj().T @ effective_logical_u)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-07, atol=1e-08)
    magnitudes = np.arange(1, 9, dtype=float)
    phases = np.exp(1j * np.array([0.13, 0.31, 0.57, 0.89, 1.21, 1.67, 2.03, 2.51]))
    psi = magnitudes * phases
    psi /= np.linalg.norm(psi)
    expected_state = expected_u @ psi
    actual_state = effective_logical_u @ psi
    np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(expected_state, expected_state.conj()), rtol=1e-06, atol=1e-07)
    x = cirq.unitary(cirq.X)
    y = cirq.unitary(cirq.Y)
    z = cirq.unitary(cirq.Z)
    pauli_p = np.kron(np.kron(y, x), np.eye(2))
    pauli_q = np.kron(np.kron(x, y), z)
    expected_transfer = np.real(np.trace(expected_u.conj().T @ pauli_p @ expected_u @ pauli_q)) / 8
    actual_transfer = np.real(np.trace(effective_logical_u.conj().T @ pauli_p @ effective_logical_u @ pauli_q)) / 8
    np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)
    expected_y_expectation = np.real(np.vdot(expected_state, pauli_p @ expected_state))
    actual_y_expectation = np.real(np.vdot(actual_state, pauli_p @ actual_state))
    np.testing.assert_allclose(actual_y_expectation, expected_y_expectation, rtol=1e-06, atol=1e-07)

def test_qsc_r2_call_matches_route_circuit_result_quantitatively_s3_12():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.path_graph([q0, q1, q2])
    circuit = cirq.Circuit(cirq.XPowGate(exponent=0.37)(q0), cirq.ISWAP(q0, q2) ** 0.73, cirq.YPowGate(exponent=0.41)(q1))
    router = RouteCQC(graph)
    via_call = router(circuit, tag_inserted_swaps=True)
    via_route, _, _ = router.route_circuit(circuit, tag_inserted_swaps=True)
    assert via_call == via_route
    assert list(via_call.all_operations()) == list(via_route.all_operations())

def test_qsc_r2_equality_and_repr_reconstruct_equivalent_router_s3_13():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.Graph([(q0, q1), (q1, q2)])
    same_graph = nx.Graph([(q1, q2), (q0, q1)])
    different_graph = nx.Graph([(q0, q2), (q1, q2)])
    router = RouteCQC(graph)
    assert router == RouteCQC(same_graph)
    assert router != RouteCQC(different_graph)
    reconstructed = eval(repr(router), {'cirq': cirq, 'nx': nx})
    assert reconstructed == router
    assert nx.utils.graphs_equal(reconstructed.device_graph, graph)

# === Segment 4 ===
from types import SimpleNamespace
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_qsc_r2_deep_context_rejects_multi_qubit_circuit_operation_then_routes_unrolled_s4_1():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.path_graph([q0, q1, q2])
    initial_mapping = {q0: q0, q1: q1, q2: q2}
    mapper = SimpleNamespace(initial_mapping=lambda _: initial_mapping.copy())
    subcircuit = cirq.FrozenCircuit(cirq.Moment([cirq.XPowGate(exponent=0.37)(q0), cirq.YPowGate(exponent=0.73)(q1), cirq.ZPowGate(exponent=0.41)(q2)]))
    wrapped = cirq.Circuit(cirq.CircuitOperation(subcircuit))
    error_pattern = '^Input circuit must only have ops that act on 1 or 2 qubits\\.$'
    with pytest.raises(ValueError, match=error_pattern):
        RouteCQC(graph).route_circuit(wrapped, initial_mapper=mapper)
        RouteCQC(graph).route_circuit(wrapped, initial_mapper=mapper, context=cirq.TransformerContext(deep=True))
    unrolled = cirq.Circuit(subcircuit.moments)
    routed, returned_initial, final_permutation = RouteCQC(graph).route_circuit(unrolled, initial_mapper=mapper)
    assert returned_initial == initial_mapping
    assert final_permutation == {q: q for q in (q0, q1, q2)}
    assert not any((isinstance(op, cirq.CircuitOperation) for op in routed.all_operations()))
    expected_u = wrapped.unitary(qubit_order=[q0, q1, q2])
    actual_u = routed.unitary(qubit_order=[q0, q1, q2])
    overlap = abs(np.trace(expected_u.conj().T @ actual_u)) / expected_u.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    x = cirq.unitary(cirq.X)
    y = cirq.unitary(cirq.Y)
    z = cirq.unitary(cirq.Z)
    pauli_p = np.kron(np.kron(z, x), y)
    pauli_q = pauli_p
    dimension = expected_u.shape[0]
    expected_transfer = np.real(np.trace(expected_u.conj().T @ pauli_p @ expected_u @ pauli_q)) / dimension
    actual_transfer = np.real(np.trace(actual_u.conj().T @ pauli_p @ actual_u @ pauli_q)) / dimension
    assert abs(expected_transfer) > 0.01
    np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)
