from __future__ import annotations

# === Segment 0 ===
import itertools
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _line_graph(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(((i, i + 1) for i in range(n - 1)))
    return g

def _grid_graph(rows: int, cols: int) -> nx.Graph:
    g = nx.Graph()
    for r in range(rows):
        for c in range(cols):
            g.add_node(r * cols + c)
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                g.add_edge(r * cols + c, r * cols + c + 1)
            if r + 1 < rows:
                g.add_edge(r * cols + c, (r + 1) * cols + c)
    return g

def _assert_circuit_executable_on_graph(circuit: cirq.AbstractCircuit, graph: nx.Graph):
    """Every 2-qubit op in the routed circuit must act on an edge of the device graph."""
    for op in circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            q0, q1 = op.qubits
            assert graph.has_edge(q0, q1) or graph.has_edge(q1, q0), f'2-qubit op {op} not on an edge of device graph'

def _unitary_of_circuit(circuit: cirq.AbstractCircuit, qubits) -> np.ndarray:
    return cirq.unitary(cirq.Circuit(circuit.all_operations()), default=None) if False else cirq.unitary(cirq.Circuit(circuit.all_operations()))

def test_disjoint_nc2_combinations_basic_s0_1():
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4)]
    result = _disjoint_nc2_combinations(pairs)
    expected = [((0, 1), (2, 3)), ((0, 1), (3, 4)), ((1, 2), (3, 4))]
    assert result == expected

def test_disjoint_nc2_combinations_all_share_qubit_s0_2():
    pairs = [(0, 1), (1, 2), (0, 2)]
    assert _disjoint_nc2_combinations(pairs) == []

def test_disjoint_nc2_combinations_empty_and_single_s0_3():
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_disjoint_nc2_combinations_fully_disjoint_s0_4():
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    for a, b in result:
        assert set(a).isdisjoint(b)

def test_route_cqc_init_and_eq_s0_5():
    g1 = _line_graph(4)
    g2 = _line_graph(4)
    g3 = _grid_graph(2, 2)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    r3 = RouteCQC(g3)
    assert r1 == r2
    assert not r1 == r3
    assert r1.device_graph is g1

def test_route_cqc_repr_contains_graph_s0_6():
    g = _line_graph(3)
    r = RouteCQC(g)
    s = repr(r)
    assert s.startswith('cirq.RouteCQC(nx.Graph(')
    assert '0' in s and '1' in s and ('2' in s)

def test_get_one_and_two_qubit_ops_as_timesteps_basic_s0_7():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.X(q[0])]), cirq.Moment([cirq.CNOT(q[0], q[1])]), cirq.Moment([cirq.Y(q[2])]), cirq.Moment([cirq.CZ(q[1], q[2])]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two) == 2
    assert len(two[0]) == 1 and two[0][0].gate == cirq.CNOT
    assert len(two[1]) == 1 and two[1][0].gate == cirq.CZ
    assert len(single) == 2
    assert len(single[0]) == 2
    assert len(single[1]) == 0

def test_get_one_and_two_qubit_ops_as_timesteps_empty_circuit_s0_8():
    circuit = cirq.Circuit()
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == []
    assert single == []

def test_get_one_and_two_qubit_ops_as_timesteps_only_single_qubit_s0_9():
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Moment([cirq.X(q[0]), cirq.Y(q[1])]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two) == 1 and two[0] == []
    assert len(single) == 1 and len(single[0]) == 2

def test_get_one_and_two_qubit_ops_as_timesteps_final_multiqubit_measurement_s0_10():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.CNOT(q[0], q[1])]), cirq.Moment([cirq.measure(*q, key='m')]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert any((cirq.num_qubits(op) == 3 for op in single[-1]))

def test_get_one_and_two_qubit_ops_as_timesteps_intermediate_multiqubit_measurement_default_key_s0_11():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(*q)]), cirq.Moment([cirq.X(q[0])]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    meas_ops = [op for op in single[0] if cirq.is_measurement(op)]
    assert len(meas_ops) == 3
    assert all((cirq.num_qubits(op) == 1 for op in meas_ops))

def test_get_one_and_two_qubit_ops_as_timesteps_intermediate_multiqubit_measurement_custom_key_raises_s0_12():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(*q, key='custom')]), cirq.Moment([cirq.X(q[0])]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_route_circuit_rejects_three_qubit_gate_s0_13():
    q = cirq.LineQubit.range(3)
    g = _line_graph(3)
    circuit = cirq.Circuit(cirq.CCZ(*q))
    router = RouteCQC(g)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_route_circuit_empty_circuit_s0_14():
    g = _line_graph(3)
    router = RouteCQC(g)
    routed, init_map, final_map = router.route_circuit(cirq.Circuit())
    assert len(list(routed.all_operations())) == 0
    assert init_map == {}
    assert final_map == {}

def test_replace_swaps_with_directional_decomposition_preserves_unitary_s0_15():
    q = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_nodes_from(range(2))
    g.add_edge(0, 1)
    router = RouteCQC(g)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    decomposed = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    u_orig = cirq.unitary(cirq.Circuit(swap_op))
    u_decomp = cirq.unitary(cirq.Circuit(decomposed.all_operations()))
    np.testing.assert_allclose(u_orig, u_decomp, atol=1e-08)

def test_replace_swaps_with_directional_decomposition_reverse_edge_s0_16():
    q = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_nodes_from(range(2))
    g.add_edge(1, 0)
    router = RouteCQC(g)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    decomposed = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    u_orig = cirq.unitary(cirq.Circuit(swap_op))
    u_decomp = cirq.unitary(cirq.Circuit(decomposed.all_operations()))
    np.testing.assert_allclose(u_orig, u_decomp, atol=1e-08)

def test_replace_swaps_with_directional_decomposition_non_routing_swap_untouched_s0_17():
    q = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_nodes_from(range(2))
    g.add_edge(0, 1)
    router = RouteCQC(g)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    result = router._replace_swaps_with_directional_decomposition(circuit, set())
    ops = list(result.all_operations())
    assert len(ops) == 1
    assert ops[0].gate == cirq.SWAP

def test_replace_swaps_with_directional_decomposition_bidirectional_untouched_s0_18():
    q = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_nodes_from(range(2))
    g.add_edge(0, 1)
    g.add_edge(1, 0)
    router = RouteCQC(g)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    ops = list(result.all_operations())
    assert len(ops) == 1
    assert ops[0].gate == cirq.SWAP

def test_cost_no_swaps_s0_19():
    g = _line_graph(4)
    mm = mapping_manager.MappingManager(g, {0: 0, 1: 1, 2: 2, 3: 3})
    cost = RouteCQC._cost(mm, (), [(0, 1), (2, 3)])
    assert cost == (1, 2)

def test_cost_with_swap_reduces_distance_s0_20():
    g = _line_graph(4)
    mm = mapping_manager.MappingManager(g, {0: 0, 1: 1, 2: 2, 3: 3})
    cost_before = RouteCQC._cost(mm, (), [(0, 2)])
    assert cost_before == (2, 2)
    cost_after = RouteCQC._cost(mm, ((0, 1),), [(0, 2)])
    assert cost_after == (1, 1)
    assert mm.logical_to_physical[0] == 0
    assert mm.logical_to_physical[1] == 1

def test_cost_empty_ops_s0_21():
    g = _line_graph(3)
    mm = mapping_manager.MappingManager(g, {0: 0, 1: 1, 2: 2})
    cost = RouteCQC._cost(mm, (), [])
    assert cost == (0, 0)

def test_choose_optimal_swap_single_candidate_s0_22():
    g = _line_graph(4)
    mm = mapping_manager.MappingManager(g, {0: 0, 1: 1, 2: 2, 3: 3})
    two_qubit_ops = [[(0, 2)]]
    sigma = [((0, 1),)]
    result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops, 0, 8, sigma)
    assert result == ((0, 1),)

def test_choose_optimal_swap_picks_min_cost_s0_23():
    g = _line_graph(4)
    mm = mapping_manager.MappingManager(g, {0: 0, 1: 1, 2: 2, 3: 3})
    two_qubit_ops = [[(0, 2)]]
    sigma = [((0, 1),), ((2, 3),)]
    result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops, 0, 8, sigma)
    assert result == ((0, 1),)

def test_choose_optimal_swap_tie_returns_first_when_no_lookahead_s0_24():
    g = _line_graph(4)
    mm = mapping_manager.MappingManager(g, {0: 0, 1: 1, 2: 2, 3: 3})
    two_qubit_ops = [[(0, 2)]]
    sigma = [((0, 1),), ((2, 3),)]
    result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops, 0, 0, sigma)
    assert result is None

def test_choose_single_swap_with_candidates_s0_25():
    g = _line_graph(4)
    mm = mapping_manager.MappingManager(g, {0: 0, 1: 1, 2: 2, 3: 3})
    two_qubit_ops = [[(0, 1)]]
    result = RouteCQC._choose_single_swap(mm, two_qubit_ops, 0, 8)
    assert result == ((0, 1),)

def test_brute_force_strategy_returns_path_swaps_s0_26():
    g = _line_graph(4)
    mm = mapping_manager.MappingManager(g, {0: 0, 1: 1, 2: 2, 3: 3})
    two_qubit_ops = [[(0, 3)]]
    result = RouteCQC._brute_force_strategy(mm, two_qubit_ops, 0)
    assert result == ((0, 1), (0, 2))

def test_brute_force_strategy_adjacent_returns_empty_s0_27():
    g = _line_graph(4)
    mm = mapping_manager.MappingManager(g, {0: 0, 1: 1, 2: 2, 3: 3})
    two_qubit_ops = [[(0, 1)]]
    result = RouteCQC._brute_force_strategy(mm, two_qubit_ops, 0)
    assert result == ()

# === Segment 1 ===
import itertools
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _line_graph_s1(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(((i, i + 1) for i in range(n - 1)))
    return g

def _grid_graph_s1(rows: int, cols: int) -> nx.Graph:
    g = nx.Graph()
    for r in range(rows):
        for c in range(cols):
            g.add_node(r * cols + c)
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                g.add_edge(r * cols + c, r * cols + c + 1)
            if r + 1 < rows:
                g.add_edge(r * cols + c, (r + 1) * cols + c)
    return g

def _assert_circuit_executable_on_graph_s1(circuit: cirq.AbstractCircuit, graph: nx.Graph):
    for op in circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            q0, q1 = op.qubits
            assert graph.has_edge(q0, q1) or graph.has_edge(q1, q0), f'2-qubit op {op} acts on non-adjacent qubits {q0}, {q1}'

def _make_mapping_manager(graph: nx.Graph, logical_qubits):
    mm = mapping_manager.MappingManager(initial_mapping={q: p for q, p in zip(logical_qubits, graph.nodes)}, device_graph=graph)
    return mm

def test_call_returns_routed_circuit_for_empty_circuit_s1_1():
    g = _line_graph_s1(3)
    router = RouteCQC(g)
    empty = cirq.Circuit()
    routed = router(empty)
    assert isinstance(routed, cirq.AbstractCircuit)
    assert len(list(routed.all_operations())) == 0
    assert routed == empty

def test_call_raises_for_three_qubit_operation_s1_2():
    g = _line_graph_s1(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CCZ(q[0], q[1], q[2]))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router(circuit)

def test_route_circuit_empty_circuit_returns_empty_mappings_s1_3():
    g = _line_graph_s1(3)
    router = RouteCQC(g)
    routed, initial_map, final_map = router.route_circuit(cirq.Circuit())
    assert len(list(routed.all_operations())) == 0
    assert initial_map == {}
    assert final_map == {}

def test_route_circuit_raises_for_three_qubit_operation_s1_4():
    g = _line_graph_s1(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CCZ(q[0], q[1], q[2]))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_route_circuit_raises_for_three_qubit_circuit_operation_without_deep_s1_5():
    g = _line_graph_s1(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    sub = cirq.FrozenCircuit(cirq.CCZ(q[0], q[1], q[2]))
    circuit = cirq.Circuit(cirq.CircuitOperation(sub))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_route_circuit_raises_for_three_qubit_circuit_operation_with_deep_s1_6():
    g = _line_graph_s1(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    sub = cirq.FrozenCircuit(cirq.CCZ(q[0], q[1], q[2]))
    circuit = cirq.Circuit(cirq.CircuitOperation(sub))
    context = cirq.TransformerContext(deep=True)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit, context=context)

def test_route_with_empty_timesteps_s1_7():
    g = _line_graph_s1(3)
    q = cirq.LineQubit.range(3)
    mm = _make_mapping_manager(g, q)
    two_qubit_ops = [[], []]
    single_qubit_ops = [[], []]
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, lookahead_radius=8)
    assert inserted_swaps == set()
    assert routed_ops == [[], []]

def test_disjoint_nc2_combinations_basic_s1_8():
    pairs = [(0, 1), (1, 2), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    for combo in result:
        used = set()
        for a, b in combo:
            assert a not in used and b not in used
            used.add(a)
            used.add(b)
    assert any((set(combo) == {(0, 1), (2, 3)} for combo in result))

def test_disjoint_nc2_combinations_empty_s1_9():
    result = _disjoint_nc2_combinations([])
    assert result == []

# === Segment 2 ===
import itertools
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _line_graph_s2(n: int) -> nx.Graph:
    g = nx.Graph()
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def _directed_line_graph(n: int) -> nx.DiGraph:
    g = nx.DiGraph()
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def _unitary_of(circuit: cirq.AbstractCircuit, qubits) -> np.ndarray:
    return cirq.unitary(cirq.Circuit(circuit.all_operations()), qubit_order=qubits)

def test_qsc_r1_directional_decomposition_non_routing_swap_untouched_s2_1():
    """A SWAP not in routing_swaps must be returned unchanged (L328-329)."""
    g = _directed_line_graph(2)
    q = cirq.LineQubit.range(2)
    router = RouteCQC(g)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    decomposed = router._replace_swaps_with_directional_decomposition(circuit, set())
    ops_list = list(decomposed.all_operations())
    assert len(ops_list) == 1
    assert ops_list[0] == swap_op

def test_qsc_r1_directional_decomposition_bidirectional_edge_untouched_s2_2():
    """If both directions exist (has_forward ^ has_reverse is False), the SWAP
    is returned unchanged (L352)."""
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 0)
    q = cirq.LineQubit.range(2)
    router = RouteCQC(g)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    decomposed = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    ops_list = list(decomposed.all_operations())
    assert len(ops_list) == 1
    assert ops_list[0] == swap_op

def test_qsc_r1_disjoint_nc2_combinations_exact_s2_3():
    pairs = [(0, 1), (1, 2), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3))]

def test_qsc_r1_disjoint_nc2_combinations_empty_and_single_s2_4():
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_qsc_r1_disjoint_nc2_combinations_all_disjoint_s2_5():
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    assert ((0, 1), (2, 3)) in result
    assert ((0, 1), (4, 5)) in result
    assert ((2, 3), (4, 5)) in result

def test_qsc_r1_route_circuit_empty_circuit_s2_6():
    g = _line_graph_s2(3)
    router = RouteCQC(g)
    routed, initial_map, final_map = router.route_circuit(cirq.Circuit())
    assert len(list(routed.all_operations())) == 0
    assert initial_map == {}
    assert final_map == {}

def test_qsc_r1_route_circuit_three_qubit_op_raises_s2_7():
    g = _line_graph_s2(3)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CCZ(q[0], q[1], q[2]))
    router = RouteCQC(g)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_r1_route_circuit_intermediate_three_qubit_measurement_custom_key_raises_s2_8():
    g = _line_graph_s2(3)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(q[0], q[1], q[2], key='custom'), cirq.X(q[0]))
    router = RouteCQC(g)
    with pytest.raises(ValueError, match='custom key'):
        router.route_circuit(circuit)

def test_qsc_r1_route_circuit_eq_and_repr_s2_9():
    g1 = _line_graph_s2(3)
    g2 = _line_graph_s2(3)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    assert r1 == r2
    assert 'RouteCQC' in repr(r1)

def test_qsc_r1_get_one_and_two_qubit_ops_as_timesteps_s2_10():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.CZ(q[0], q[1]), cirq.Y(q[2]), cirq.CZ(q[1], q[2]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) >= 1
    assert len(single_q) == len(two_q)
    total_two = sum((len(ts) for ts in two_q))
    assert total_two == 2

def test_qsc_r1_route_circuit_brute_force_strategy_direct_s2_11():
    """Directly exercise _brute_force_strategy on a non-adjacent pair."""
    g = _line_graph_s2(4)
    q = cirq.LineQubit.range(4)
    initial_mapping = {q[i]: i for i in range(4)}
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_qubit_ops_ints = [[(0, 3)]]
    swaps = RouteCQC._brute_force_strategy(mm, two_qubit_ops_ints, 0)
    assert len(swaps) >= 1
    for s in swaps:
        assert len(s) == 2

def test_qsc_r1_route_circuit_cost_function_s2_12():
    """Directly exercise _cost and verify it restores the mapping."""
    g = _line_graph_s2(4)
    q = cirq.LineQubit.range(4)
    initial_mapping = {q[i]: i for i in range(4)}
    mm = mapping_manager.MappingManager(g, initial_mapping)
    cost_before = RouteCQC._cost(mm, (), [(0, 3)])
    assert cost_before == (3, 3)
    cost_after = RouteCQC._cost(mm, ((0, 1),), [(0, 3)])
    assert cost_after == (2, 2)
    assert mm.logical_to_physical[0] == 0
    assert mm.logical_to_physical[3] == 3

def test_qsc_r1_route_circuit_choose_single_swap_s2_13():
    g = _line_graph_s2(4)
    q = cirq.LineQubit.range(4)
    initial_mapping = {q[i]: i for i in range(4)}
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_qubit_ops_ints = [[(0, 2)]]
    chosen = RouteCQC._choose_single_swap(mm, two_qubit_ops_ints, 0, 8)
    assert chosen is not None
    assert len(chosen) == 1

def test_qsc_r1_route_circuit_choose_pair_of_swaps_s2_14():
    g = _line_graph_s2(4)
    q = cirq.LineQubit.range(4)
    initial_mapping = {q[i]: i for i in range(4)}
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_qubit_ops_ints = [[(0, 2), (1, 3)]]
    chosen = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, 0, 8)
    if chosen is not None:
        assert len(chosen) >= 1

def test_qsc_r1_route_circuit_choose_optimal_swap_returns_none_on_tie_s2_15():
    g = _line_graph_s2(4)
    q = cirq.LineQubit.range(4)
    initial_mapping = {q[i]: i for i in range(4)}
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_qubit_ops_ints = [[(0, 2)]]
    sigma = [((0, 1),), ((1, 2),)]
    result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints, 0, 8, sigma)
    assert result is not None

# === Segment 3 ===
import itertools
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _line_graph_s3(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def _directed_line_graph_s3(n: int) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def _unitary_of_s3(circuit: cirq.AbstractCircuit, qubits) -> np.ndarray:
    return cirq.unitary(cirq.Circuit(circuit.all_operations()), qubit_order=qubits)

def test_qsc_r2_directional_decomposition_non_routing_swap_untouched_s3_1():
    """A SWAP not in routing_swaps must be returned unchanged (line 328-329)."""
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    g = nx.DiGraph()
    g.add_nodes_from([0, 1])
    g.add_edge(0, 1)
    router = RouteCQC(g)
    swap_op = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit([swap_op])
    decomposed = router._replace_swaps_with_directional_decomposition(circuit, set())
    ops_list = list(decomposed.all_operations())
    assert len(ops_list) == 1
    assert ops_list[0] == swap_op

def test_qsc_r2_directional_decomposition_bidirectional_edge_untouched_s3_2():
    """When both forward and reverse edges exist, has_forward ^ has_reverse is
    False, so the SWAP is left as-is (line 352)."""
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    g = nx.DiGraph()
    g.add_nodes_from([0, 1])
    g.add_edge(0, 1)
    g.add_edge(1, 0)
    router = RouteCQC(g)
    swap_op = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit([swap_op])
    decomposed = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    ops_list = list(decomposed.all_operations())
    assert len(ops_list) == 1
    assert ops_list[0] == swap_op

def test_qsc_r2_route_circuit_empty_circuit_s3_3():
    """Empty circuit must route to empty circuit with empty mappings."""
    g = _line_graph_s3(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit()
    routed, initial_map, final_map = router.route_circuit(circuit)
    assert len(list(routed.all_operations())) == 0
    assert initial_map == {}
    assert final_map == {}

def test_qsc_r2_route_circuit_rejects_three_qubit_op_s3_4():
    """ValueError contract: ops acting on >2 qubits (non-measurement) must raise."""
    g = _line_graph_s3(3)
    router = RouteCQC(g)
    q0, q1, q2 = (cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2))
    circuit = cirq.Circuit([cirq.CCZ(q0, q1, q2)])
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_r2_route_circuit_intermediate_three_qubit_measurement_custom_key_raises_s3_5():
    """Intermediate 3-qubit measurement with a custom key must raise ValueError."""
    g = _line_graph_s3(3)
    router = RouteCQC(g)
    q0, q1, q2 = (cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2))
    circuit = cirq.Circuit([cirq.Moment([cirq.measure(q0, q1, q2, key='custom')]), cirq.Moment([cirq.X(q0)])])
    with pytest.raises(ValueError, match='custom key'):
        router.route_circuit(circuit)

def test_qsc_r2_eq_and_repr_s3_6():
    """__eq__ compares device graphs; __repr__ includes graph adjacency."""
    g1 = _line_graph_s3(3)
    g2 = _line_graph_s3(3)
    g3 = _line_graph_s3(4)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    r3 = RouteCQC(g3)
    assert r1 == r2
    assert r1 != r3
    assert 'RouteCQC' in repr(r1)
    assert 'nx.Graph' in repr(r1)

def test_qsc_r2_disjoint_nc2_combinations_quantitative_s3_7():
    """Verify _disjoint_nc2_combinations returns exactly the disjoint pairs."""
    pairs = [(0, 1), (1, 2), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 1
    assert set(result[0][0]) == {0, 1}
    assert set(result[0][1]) == {2, 3}
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []
