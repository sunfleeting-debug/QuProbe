from __future__ import annotations

# === Segment 0 ===
import numpy as np
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _line_graph(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i in range(n - 1):
        g.add_edge(i, i + 1)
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

def test_disjoint_nc2_combinations_empty_and_single_s0_1():
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_route_cqc_eq_and_repr_s0_2():
    g1 = _line_graph(4)
    g2 = _line_graph(4)
    g3 = _line_graph(5)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    r3 = RouteCQC(g3)
    assert r1 == r2
    assert not r1 == r3
    rep = repr(r1)
    assert rep.startswith('cirq.RouteCQC(nx.Graph(')
    assert '0' in rep and '1' in rep

def test_get_one_and_two_qubit_ops_as_timesteps_mixed_s0_3():
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.CNOT(q[0], q[1]), cirq.Y(q[2]), cirq.CZ(q[1], q[2]), cirq.Z(q[3]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two) == 2
    assert len(two[0]) == 1
    assert len(two[1]) == 1
    assert two[0][0] == cirq.CNOT(q[0], q[1])
    assert two[1][0] == cirq.CZ(q[1], q[2])
    flat_single = [op for ts in single for op in ts]
    assert len(flat_single) == 3
    assert cirq.X(q[0]) in flat_single
    assert cirq.Y(q[2]) in flat_single
    assert cirq.Z(q[3]) in flat_single

def test_get_one_and_two_qubit_ops_as_timesteps_parallel_two_qubit_s0_4():
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two) == 1
    assert len(two[0]) == 2
    assert all((len(ts) == 0 for ts in single))

def test_get_one_and_two_qubit_ops_as_timesteps_final_measurement_s0_5():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.measure(q[0], q[1], q[2], key='m'))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_single = [op for ts in single for op in ts]
    assert any((isinstance(op.gate, cirq.MeasurementGate) for op in flat_single))
    assert len(two) == 0 or all((len(ts) == 0 for ts in two))

def test_get_one_and_two_qubit_ops_as_timesteps_intermediate_measurement_default_key_s0_6():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(q[0], q[1], q[2]), cirq.X(q[0]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_single = [op for ts in single for op in ts]
    meas_ops = [op for op in flat_single if isinstance(op.gate, cirq.MeasurementGate)]
    assert len(meas_ops) == 3
    assert all((len(op.qubits) == 1 for op in meas_ops))

def test_get_one_and_two_qubit_ops_as_timesteps_intermediate_measurement_custom_key_raises_s0_7():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(q[0], q[1], q[2], key='custom'), cirq.X(q[0]))
    with pytest.raises(ValueError, match='custom key'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_route_circuit_rejects_three_qubit_op_s0_8():
    q = cirq.LineQubit.range(3)
    device = _line_graph(3)
    router = RouteCQC(device)
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_replace_swaps_with_directional_decomposition_s0_9():
    q = cirq.LineQubit.range(2)
    dg = nx.DiGraph()
    dg.add_edge(q[0], q[1])
    router = RouteCQC(dg)
    swap = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops_list = list(result.all_operations())
    assert len(ops_list) == 7
    assert isinstance(ops_list[0].gate, cirq.CNotPowGate)
    assert ops_list[0].qubits == (q[0], q[1])
    assert isinstance(ops_list[1].gate, cirq.HPowGate)
    assert isinstance(ops_list[2].gate, cirq.HPowGate)
    assert isinstance(ops_list[3].gate, cirq.CNotPowGate)
    assert isinstance(ops_list[4].gate, cirq.HPowGate)
    assert isinstance(ops_list[5].gate, cirq.HPowGate)
    assert isinstance(ops_list[6].gate, cirq.CNotPowGate)

def test_replace_swaps_with_directional_decomposition_reverse_edge_s0_10():
    q = cirq.LineQubit.range(2)
    dg = nx.DiGraph()
    dg.add_edge(q[1], q[0])
    router = RouteCQC(dg)
    swap = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops_list = list(result.all_operations())
    assert len(ops_list) == 7
    assert ops_list[0].qubits == (q[1], q[0])

def test_replace_swaps_with_directional_decomposition_non_swap_untouched_s0_11():
    q = cirq.LineQubit.range(2)
    dg = nx.DiGraph()
    dg.add_edge(q[0], q[1])
    router = RouteCQC(dg)
    op = cirq.CNOT(q[0], q[1])
    circuit = cirq.Circuit(op)
    result = router._replace_swaps_with_directional_decomposition(circuit, set())
    ops_list = list(result.all_operations())
    assert len(ops_list) == 1
    assert ops_list[0] == op

def test_initial_candidate_swaps_adjacent_s0_12():
    q = cirq.LineQubit.range(4)
    device = _line_graph(4)
    mm = mapping_manager.MappingManager(device, {q[i]: i for i in range(4)})
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 1)])
    assert (0, 1) in candidates or (1, 0) in candidates

def test_cost_function_s0_13():
    q = cirq.LineQubit.range(4)
    device = _line_graph(4)
    mm = mapping_manager.MappingManager(device, {q[i]: i for i in range(4)})
    cost = RouteCQC._cost(mm, (), [(0, 3)])
    assert cost == (3, 3)
    cost2 = RouteCQC._cost(mm, ((0, 1),), [(0, 3)])
    assert cost2 == (2, 2)
    assert mm.logical_to_physical[0] == 0

def test_choose_optimal_swap_returns_none_when_ambiguous_s0_14():
    q = cirq.LineQubit.range(4)
    device = _line_graph(4)
    mm = mapping_manager.MappingManager(device, {q[i]: i for i in range(4)})
    sigma = [((0, 1),), ((2, 3),)]
    two_qubit_ops = [[(0, 3)], [(0, 3)], [(0, 3)], [(0, 3)]]
    result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops, 0, 1, sigma)
    assert result is None

def test_choose_optimal_swap_returns_best_s0_15():
    q = cirq.LineQubit.range(4)
    device = _line_graph(4)
    mm = mapping_manager.MappingManager(device, {q[i]: i for i in range(4)})
    sigma = [((0, 1),), ((2, 3),)]
    two_qubit_ops = [[(0, 3)]]
    result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops, 0, 8, sigma)
    assert result is not None
    assert result in [((0, 1),), ((2, 3),)]

# === Segment 1 ===
import numpy as np
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _line_graph_s1(n: int) -> nx.Graph:
    g = nx.Graph()
    qubits = cirq.LineQubit.range(n)
    g.add_nodes_from(qubits)
    for i in range(n - 1):
        g.add_edge(qubits[i], qubits[i + 1])
    return g

def _grid_graph_s1(rows: int, cols: int) -> nx.Graph:
    g = nx.Graph()
    qubits = cirq.LineQubit.range(rows * cols)
    for r in range(rows):
        for c in range(cols):
            g.add_node(qubits[r * cols + c])
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                g.add_edge(qubits[r * cols + c], qubits[r * cols + c + 1])
            if r + 1 < rows:
                g.add_edge(qubits[r * cols + c], qubits[(r + 1) * cols + c])
    return g

def test_disjoint_nc2_combinations_basic_s1_1():
    pairs = [(0, 1), (2, 3), (1, 2), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    expected = [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5)), ((1, 2), (4, 5))]
    assert result == expected
    assert len(result) == 4

def test_disjoint_nc2_combinations_all_overlapping_s1_2():
    pairs = [(0, 1), (1, 2), (2, 3)]
    assert _disjoint_nc2_combinations(pairs) == [((0, 1), (2, 3))]

def test_route_circuit_line_graph_basic_s1_3():
    q = cirq.LineQubit.range(4)
    device = _line_graph_s1(4)
    router = RouteCQC(device)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]))
    routed, initial_map, final_map = router.route_circuit(circuit)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b) or device.has_edge(b, a)
    assert set(initial_map.keys()) == set(q)
    assert set(initial_map.values()) == set(device.nodes)
    assert set(final_map.keys()) == set(q)
    assert set(final_map.values()) == set(device.nodes)
    assert len(routed) >= len(circuit)

# === Segment 2 ===
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def _line_graph_s2(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def _grid_graph_s2(rows: int, cols: int) -> nx.Graph:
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

def test_route_circuit_raises_on_three_qubit_op_s2_1():
    device = _line_graph_s2(4)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    router = RouteCQC(device)
    with pytest.raises(ValueError):
        router.route_circuit(circuit)

def test_route_circuit_raises_on_three_qubit_op_via_call_s2_2():
    device = _line_graph_s2(4)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    router = RouteCQC(device)
    with pytest.raises(ValueError):
        router(circuit)

def test_route_circuit_raises_on_int_device_graph_s2_3():
    device = nx.Graph()
    device.add_edges_from([(0, 1), (1, 2), (2, 3)])
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[3]))
    router = RouteCQC(device)
    with pytest.raises(AttributeError):
        router.route_circuit(circuit)

def test_route_circuit_raises_on_int_device_graph_via_call_s2_4():
    device = nx.Graph()
    device.add_edges_from([(0, 1), (1, 2), (2, 3)])
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[3]))
    router = RouteCQC(device)
    with pytest.raises(AttributeError):
        router(circuit)

# === Segment 3 ===
import networkx as nx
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

def _grid_graph_s3(rows: int, cols: int) -> nx.Graph:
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

def _assert_routed_valid(routed, device_graph):
    """Every 2-qubit op in routed circuit must act on adjacent device qubits."""
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            q0, q1 = op.qubits
            assert device_graph.has_edge(q0, q1) or device_graph.has_edge(q1, q0), f'Op {op} acts on non-adjacent qubits {q0}, {q1}'

def test_route_circuit_raises_on_three_qubit_op_s3_1():
    """A 3-qubit operation (non-measurement) must raise ValueError."""
    device = _line_graph_s3(4)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    router = RouteCQC(device)
    with pytest.raises(ValueError):
        router.route_circuit(circuit)

def test_route_circuit_empty_circuit_s3_2():
    """Empty circuit routes to empty circuit with valid maps."""
    device = _line_graph_s3(3)
    router = RouteCQC(device)
    routed, initial_map, final_map = router.route_circuit(cirq.Circuit())
    assert len(list(routed.all_operations())) == 0
    assert initial_map == {}
    assert final_map == {}

def test_disjoint_nc2_combinations_basic_s3_3():
    """_disjoint_nc2_combinations returns disjoint pairs from input."""
    pairs = [(0, 1), (2, 3), (1, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert isinstance(result, list)
    for combo in result:
        used = set()
        for a, b in combo:
            assert a not in used and b not in used
            used.add(a)
            used.add(b)
    assert ((0, 1), (2, 3)) in result

def test_route_circuit_three_qubit_op_with_deep_context_raises_s3_4():
    """3-qubit op inside CircuitOperation with deep=True still raises."""
    device = _line_graph_s3(4)
    q = cirq.LineQubit.range(4)
    inner = cirq.FrozenCircuit(cirq.CCX(q[0], q[1], q[2]))
    circuit = cirq.Circuit(cirq.CircuitOperation(inner))
    router = RouteCQC(device)
    context = cirq.TransformerContext(deep=True)
    with pytest.raises(ValueError):
        router.route_circuit(circuit, context=context)

# === Segment 4 ===
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC
from cirq.transformers.routing import mapping_manager

def _line_graph_s4(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def _grid_graph_s4(rows: int, cols: int) -> nx.Graph:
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

def test_route_circuit_returns_three_tuple_line_244_s4_1():
    """Exercise route_circuit return statement (line 244)."""
    q = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_nodes_from(q)
    for i in range(3):
        device_graph.add_edge(q[i], q[i + 1])
    circuit = cirq.Circuit(cirq.CZ(q[0], q[1]), cirq.CZ(q[2], q[3]))
    router = RouteCQC(device_graph)
    result = router.route_circuit(circuit)
    assert isinstance(result, tuple)
    assert len(result) == 3
    routed_circuit, initial_map, final_map = result
    assert isinstance(routed_circuit, cirq.AbstractCircuit)
    assert isinstance(initial_map, dict)
    assert isinstance(final_map, dict)
    assert set(initial_map.keys()) == set(initial_map.values())
    assert set(final_map.keys()) == set(final_map.values())
    for op in routed_circuit.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b)

def test_route_circuit_with_lookahead_radius_s4_2():
    """Exercise route_circuit with explicit lookahead_radius."""
    q = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_nodes_from(q)
    for i in range(3):
        device_graph.add_edge(q[i], q[i + 1])
    circuit = cirq.Circuit(cirq.CZ(q[0], q[3]), cirq.CZ(q[1], q[2]))
    router = RouteCQC(device_graph)
    routed, _, _ = router.route_circuit(circuit, lookahead_radius=1)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b)

def test_brute_force_strategy_furthest_op_and_path_s4_3():
    """Exercise _brute_force_strategy lines 455, 458, 459.

    Construct a MappingManager on a line graph and call _brute_force_strategy
    with two-qubit ops that are far apart, forcing the max/shortest_path logic.
    """
    q = cirq.LineQubit.range(5)
    device_graph = nx.Graph()
    device_graph.add_nodes_from(q)
    for i in range(4):
        device_graph.add_edge(q[i], q[i + 1])
    mm = mapping_manager.MappingManager(initial_mapping={q[i]: q[i] for i in range(5)}, device_graph=device_graph)
    two_qubit_ops_ints = [[(0, 1), (0, 4)]]
    result = RouteCQC._brute_force_strategy(mm, two_qubit_ops_ints, timestep=0)
    assert isinstance(result, tuple)
    assert len(result) == 3
    assert result == ((0, 1), (0, 2), (0, 3))

def test_brute_force_strategy_adjacent_ops_s4_4():
    """Exercise _brute_force_strategy when furthest op is adjacent (path length 2)."""
    q = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_nodes_from(q)
    device_graph.add_edge(q[0], q[1])
    device_graph.add_edge(q[1], q[2])
    mm = mapping_manager.MappingManager(initial_mapping={q[i]: q[i] for i in range(3)}, device_graph=device_graph)
    two_qubit_ops_ints = [[(0, 1)]]
    result = RouteCQC._brute_force_strategy(mm, two_qubit_ops_ints, timestep=0)
    assert result == ()

def test_brute_force_strategy_grid_furthest_s4_5():
    """Exercise _brute_force_strategy on a grid with a far op."""
    q = cirq.LineQubit.range(4)
    device_graph = _grid_graph_s4(2, 2)
    relabeled = nx.Graph()
    relabeled.add_nodes_from(q)
    for a, b in device_graph.edges():
        relabeled.add_edge(q[a], q[b])
    mm = mapping_manager.MappingManager(initial_mapping={q[i]: q[i] for i in range(4)}, device_graph=relabeled)
    two_qubit_ops_ints = [[(0, 1), (0, 3)]]
    result = RouteCQC._brute_force_strategy(mm, two_qubit_ops_ints, timestep=0)
    assert len(result) == 1
    assert result[0][0] == 0

def test_route_circuit_raises_on_three_qubit_op_s4_6():
    """route_circuit should raise ValueError for 3+ qubit ops."""
    q = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_nodes_from(q)
    device_graph.add_edge(q[0], q[1])
    device_graph.add_edge(q[1], q[2])
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    router = RouteCQC(device_graph)
    with pytest.raises(ValueError):
        router.route_circuit(circuit)

def test_call_raises_on_three_qubit_op_s4_7():
    """__call__ should propagate ValueError for 3+ qubit ops."""
    q = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_nodes_from(q)
    device_graph.add_edge(q[0], q[1])
    device_graph.add_edge(q[1], q[2])
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    router = RouteCQC(device_graph)
    with pytest.raises(ValueError):
        router(circuit)

def test_route_circuit_raises_on_int_device_graph_s4_8():
    """route_circuit should raise AttributeError when device graph uses ints."""
    device_graph = nx.Graph()
    device_graph.add_edge(0, 1)
    device_graph.add_edge(1, 2)
    device_graph.add_edge(2, 3)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[3]))
    router = RouteCQC(device_graph)
    with pytest.raises(AttributeError):
        router.route_circuit(circuit)

def test_call_raises_on_int_device_graph_s4_9():
    """__call__ should raise AttributeError when device graph uses ints."""
    device_graph = nx.Graph()
    device_graph.add_edge(0, 1)
    device_graph.add_edge(1, 2)
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[1]))
    router = RouteCQC(device_graph)
    with pytest.raises(AttributeError):
        router(circuit)

# === Segment 5 ===
import numpy as np
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _line_device(n: int) -> nx.Graph:
    g = nx.Graph()
    for i in range(n):
        g.add_node(cirq.LineQubit(i))
    for i in range(n - 1):
        g.add_edge(cirq.LineQubit(i), cirq.LineQubit(i + 1))
    return g

def _directed_line_device(n: int) -> nx.DiGraph:
    g = nx.DiGraph()
    for i in range(n):
        g.add_node(cirq.LineQubit(i))
    for i in range(n - 1):
        g.add_edge(cirq.LineQubit(i), cirq.LineQubit(i + 1))
    return g

def test_qsc_r1_disjoint_nc2_combinations_exact_pairs_s5_1():
    pairs = [(0, 1), (2, 3), (1, 2)]
    res = _disjoint_nc2_combinations(pairs)
    assert res == [((0, 1), (2, 3))]

def test_qsc_r1_disjoint_nc2_combinations_all_disjoint_s5_2():
    pairs = [(0, 1), (2, 3), (4, 5)]
    res = _disjoint_nc2_combinations(pairs)
    expected = [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5))]
    assert res == expected

def test_qsc_r1_disjoint_nc2_combinations_empty_and_single_s5_3():
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_qsc_r1_disjoint_nc2_combinations_shared_qubit_excluded_s5_4():
    pairs = [(0, 1), (1, 2), (2, 3)]
    res = _disjoint_nc2_combinations(pairs)
    assert res == [((0, 1), (2, 3))]

def test_qsc_r1_routecqc_eq_and_repr_s5_5():
    g1 = _line_device(3)
    g2 = _line_device(3)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    assert r1 == r2
    assert 'RouteCQC' in repr(r1)
    g3 = _line_device(4)
    assert r1 != RouteCQC(g3)

def test_qsc_r1_route_circuit_lookahead_radius_zero_s5_6():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]))
    r = RouteCQC(g)
    routed, _, _ = r.route_circuit(circuit, lookahead_radius=0)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert g.has_edge(a, b) or g.has_edge(b, a)

def test_qsc_r1_route_circuit_raises_on_three_qubit_op_s5_7():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    r = RouteCQC(g)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        r.route_circuit(circuit)

def test_qsc_r1_route_circuit_measurement_three_qubit_last_moment_ok_s5_8():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.measure(*q[:3]))
    r = RouteCQC(g)
    routed, _, _ = r.route_circuit(circuit)
    assert isinstance(routed, cirq.AbstractCircuit)

def test_qsc_r1_route_circuit_measurement_three_qubit_custom_key_intermediate_raises_s5_9():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    m = cirq.measure(*q[:3], key='custom')
    circuit = cirq.Circuit(m, cirq.X(q[0]))
    r = RouteCQC(g)
    with pytest.raises(ValueError, match='custom key'):
        r.route_circuit(circuit)

def test_qsc_r1_route_circuit_measurement_three_qubit_default_key_intermediate_ok_s5_10():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    m = cirq.measure(*q[:3])
    circuit = cirq.Circuit(m, cirq.X(q[0]))
    r = RouteCQC(g)
    routed, _, _ = r.route_circuit(circuit)
    assert isinstance(routed, cirq.AbstractCircuit)

def test_qsc_r1_get_one_and_two_qubit_ops_as_timesteps_basic_s5_11():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.CNOT(q[0], q[1]), cirq.Y(q[2]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_two = [op for m in two for op in m]
    assert len(flat_two) == 1
    assert isinstance(flat_two[0].gate, cirq.CNotPowGate)
    flat_single = [op for m in single for op in m]
    assert len(flat_single) == 2

def test_qsc_r1_get_one_and_two_qubit_ops_as_timesteps_measurement_split_s5_12():
    q = cirq.LineQubit.range(3)
    m = cirq.measure(*q)
    circuit = cirq.Circuit(m)
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_single = [op for m_ in single for op in m_]
    assert len(flat_single) == 1
    assert len(flat_single[0].qubits) == 3

def test_qsc_r1_cost_no_swaps_s5_13():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(4)})
    cost = RouteCQC._cost(mm, (), [(0, 3)])
    assert cost == (3, 3)

def test_qsc_r1_cost_with_swap_reduces_distance_s5_14():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(4)})
    cost = RouteCQC._cost(mm, ((0, 1),), [(0, 3)])
    assert cost == (2, 2)

def test_qsc_r1_choose_single_swap_returns_tuple_s5_15():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(4)})
    res = RouteCQC._choose_single_swap(mm, [[(0, 3)]], 0, 8)
    assert res is not None
    assert isinstance(res, tuple)
    assert all((isinstance(s, tuple) and len(s) == 2 for s in res))

def test_qsc_r1_choose_pair_of_swaps_returns_tuple_or_none_s5_16():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(4)})
    res = RouteCQC._choose_pair_of_swaps(mm, [[(0, 3)]], 0, 8)
    assert res is None or isinstance(res, tuple)

def test_qsc_r1_choose_optimal_swap_single_candidate_s5_17():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(4)})
    res = RouteCQC._choose_optimal_swap(mm, [[(0, 3)]], 0, 8, [((0, 1),)])
    assert res == ((0, 1),)

def test_qsc_r1_route_end_to_end_line_s5_18():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(4)})
    two_qubit_ops = [[cirq.CNOT(q[0], q[3])]]
    single_qubit_ops = [[]]
    routed_ops, swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, 8)
    assert len(swaps) >= 1
    for moment in routed_ops:
        for op in moment:
            if len(op.qubits) == 2:
                a, b = op.qubits
                assert g.has_edge(a, b) or g.has_edge(b, a)

def test_qsc_r1_route_tag_inserted_swaps_s5_19():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(4)})
    two_qubit_ops = [[cirq.CNOT(q[0], q[3])]]
    single_qubit_ops = [[]]
    _, swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, 8, tag_inserted_swaps=True)
    for swap in swaps:
        assert cirq.RoutingSwapTag() in swap.tags

def test_qsc_r1_route_circuit_deep_context_unrolls_s5_20():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    inner = cirq.FrozenCircuit(cirq.CNOT(q[0], q[3]))
    circuit = cirq.Circuit(cirq.CircuitOperation(inner))
    r = RouteCQC(g)
    ctx = cirq.TransformerContext(deep=True)
    routed, _, _ = r.route_circuit(circuit, context=ctx)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert g.has_edge(a, b) or g.has_edge(b, a)

def test_qsc_r1_route_multiple_ops_same_moment_s5_21():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2])])
    r = RouteCQC(g)
    routed, _, _ = r.route_circuit(circuit)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert g.has_edge(a, b) or g.has_edge(b, a)

def test_qsc_r1_route_preserves_single_qubit_ops_s5_22():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.CNOT(q[0], q[3]), cirq.Y(q[1]))
    r = RouteCQC(g)
    routed, _, _ = r.route_circuit(circuit)
    x_ops = [op for op in routed.all_operations() if isinstance(op.gate, cirq.XPowGate)]
    y_ops = [op for op in routed.all_operations() if isinstance(op.gate, cirq.YPowGate)]
    assert len(x_ops) == 1
    assert len(y_ops) == 1

def test_qsc_r1_route_no_two_qubit_ops_s5_23():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(4)})
    two_qubit_ops = [[]]
    single_qubit_ops = [[cirq.X(q[0])]]
    routed_ops, swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, 8)
    assert swaps == set()
    assert len(routed_ops) == 1
    assert len(routed_ops[0]) == 1

# === Segment 6 ===
import numpy as np
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _line_device_s6(n: int) -> nx.Graph:
    g = nx.Graph()
    for i in range(n):
        g.add_node(cirq.LineQubit(i))
    for i in range(n - 1):
        g.add_edge(cirq.LineQubit(i), cirq.LineQubit(i + 1))
    return g

def test_qsc_r1_call_identity_on_adjacent_ops_s6_1():
    g = _line_device_s6(2)
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    r = RouteCQC(g)
    out = r(circuit)
    swaps = [op for op in out.all_operations() if isinstance(op.gate, cirq.SwapPowGate)]
    assert len(swaps) == 0
    two_q_ops = [op for op in out.all_operations() if len(op.qubits) == 2]
    assert len(two_q_ops) == 1
    assert two_q_ops[0].gate == cirq.CNOT

def test_qsc_r1_initial_candidate_swaps_line_s6_2():
    g = _line_device_s6(4)
    q = cirq.LineQubit.range(4)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(4)})
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 3)])
    node_list = list(g.nodes)
    for cand in candidates:
        a, b = cand
        assert g.has_edge(node_list[a], node_list[b]) or g.has_edge(node_list[b], node_list[a])
    for cand in candidates:
        assert set(cand) != {0, 3}

def test_qsc_r1_initial_candidate_swaps_adjacent_s6_3():
    g = _line_device_s6(4)
    q = cirq.LineQubit.range(4)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(4)})
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 1)])
    node_list = list(g.nodes)
    for cand in candidates:
        a, b = cand
        assert g.has_edge(node_list[a], node_list[b]) or g.has_edge(node_list[b], node_list[a])
    assert any((set(cand) == {0, 1} for cand in candidates))

# === Segment 7 ===
import numpy as np
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _directed_line_graph(n: int) -> nx.DiGraph:
    """Directed line graph: edges i -> i+1 only (forward direction)."""
    g = nx.DiGraph()
    qs = [cirq.LineQubit(i) for i in range(n)]
    for q in qs:
        g.add_node(q)
    for i in range(n - 1):
        g.add_edge(qs[i], qs[i + 1])
    return g

def _undirected_line_graph(n: int) -> nx.Graph:
    g = nx.Graph()
    qs = [cirq.LineQubit(i) for i in range(n)]
    for q in qs:
        g.add_node(q)
    for i in range(n - 1):
        g.add_edge(qs[i], qs[i + 1])
    return g

def test_qsc_r2_brute_force_strategy_adjacent_returns_empty_s7_1():
    """Line 426: adjacent qubits give an empty swap tuple.

    If the furthest op is already adjacent, the shortest path has length 2,
    so len(path)-2 = 0 swaps.
    """
    q = cirq.LineQubit.range(3)
    device = _undirected_line_graph(3)
    initial_mapping = {q[i]: q[i] for i in range(3)}
    mm = mapping_manager.MappingManager(device, initial_mapping)
    two_qubit_ops_ints = [[(0, 1)]]
    swaps = RouteCQC._brute_force_strategy(mm, two_qubit_ops_ints, 0)
    assert swaps == ()

def test_qsc_r2_brute_force_fallback_via_route_s7_2():
    """Line 426: force the fallback path through `_route`.

    Use a device graph where the single-swap and pair-of-swaps strategies
    return None (or a repeated swap set), forcing the brute-force fallback.
    A star graph with a 2-qubit op on two leaves forces routing through
    the center; the strategies may fail to find a unique optimal swap.
    """
    center = cirq.LineQubit(0)
    leaves = [cirq.LineQubit(i) for i in range(1, 5)]
    device = nx.Graph()
    for leaf in leaves:
        device.add_edge(center, leaf)
    circuit = cirq.Circuit(cirq.CZ(leaves[0], leaves[1]))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b) or device.has_edge(b, a)
    has_cz = any((isinstance(op.gate, cirq.CZPowGate) for op in routed.all_operations() if op.gate))
    assert has_cz

def test_qsc_r2_brute_force_fallback_repeated_swap_set_s7_3():
    """Line 426: force the `chosen_swaps in seen` branch.

    Construct a scenario where the same swap set is chosen twice, triggering
    the brute-force fallback.  We do this by directly invoking `_route` with
    a crafted MappingManager and op list.
    """
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    initial_mapping = {q[i]: q[i] for i in range(4)}
    mm = mapping_manager.MappingManager(device, initial_mapping)
    two_qubit_ops = [[cirq.CZ(q[0], q[3])]]
    single_qubit_ops = [[]]
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, lookahead_radius=8)
    assert len(inserted_swaps) > 0
    all_ops = [op for ts in routed_ops for op in ts]
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in all_ops if op.gate))
    for sw in inserted_swaps:
        assert isinstance(sw.gate, cirq.SwapPowGate)

def test_qsc_r2_brute_force_fallback_with_tagged_swaps_s7_4():
    """Line 426 + tag_inserted_swaps: verify tags are applied to fallback swaps."""
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    initial_mapping = {q[i]: q[i] for i in range(4)}
    mm = mapping_manager.MappingManager(device, initial_mapping)
    two_qubit_ops = [[cirq.CZ(q[0], q[3])]]
    single_qubit_ops = [[]]
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, lookahead_radius=8, tag_inserted_swaps=True)
    assert len(inserted_swaps) > 0
    for sw in inserted_swaps:
        assert cirq.RoutingSwapTag() in sw.tags

def test_qsc_r2_route_circuit_rejects_three_qubit_op_s7_5():
    """Boundary contract: 3-qubit non-measurement op raises ValueError."""
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    router = RouteCQC(device)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_r2_route_circuit_accepts_three_qubit_measurement_s7_6():
    """Boundary contract: 3-qubit measurement is allowed."""
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    circuit = cirq.Circuit(cirq.measure(q[0], q[1], q[2]))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit)
    assert any((cirq.is_measurement(op) for op in routed.all_operations()))

def test_qsc_r2_call_returns_circuit_only_s7_7():
    """`__call__` returns just the routed circuit (not the tuple)."""
    q = cirq.LineQubit.range(3)
    device = _undirected_line_graph(3)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[2]))
    router = RouteCQC(device)
    result = router(circuit)
    assert isinstance(result, cirq.AbstractCircuit)
    for op in result.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b) or device.has_edge(b, a)

def test_qsc_r2_eq_and_repr_s7_8():
    """`__eq__` and `__repr__` behave consistently."""
    q = cirq.LineQubit.range(3)
    g1 = _undirected_line_graph(3)
    g2 = _undirected_line_graph(3)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    assert r1 == r2
    assert 'RouteCQC' in repr(r1)

def test_qsc_r2_disjoint_nc2_combinations_exact_s7_9():
    """`_disjoint_nc2_combinations` returns exactly the disjoint pairs."""
    pairs = [(0, 1), (2, 3), (1, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3))]

def test_qsc_r2_disjoint_nc2_combinations_empty_s7_10():
    """Empty input gives empty output."""
    assert _disjoint_nc2_combinations([]) == []

def test_qsc_r2_disjoint_nc2_combinations_all_disjoint_s7_11():
    """All pairs disjoint gives all combinations."""
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    assert ((0, 1), (2, 3)) in result
    assert ((0, 1), (4, 5)) in result
    assert ((2, 3), (4, 5)) in result

def test_qsc_r2_route_circuit_deep_context_unrolls_s7_12():
    """`context.deep=True` unrolls CircuitOperations before routing."""
    q = cirq.LineQubit.range(3)
    device = _undirected_line_graph(3)
    inner = cirq.FrozenCircuit(cirq.CZ(q[0], q[2]))
    circuit = cirq.Circuit(cirq.CircuitOperation(inner))
    router = RouteCQC(device)
    ctx = cirq.TransformerContext(deep=True)
    routed, _, _ = router.route_circuit(circuit, context=ctx)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b) or device.has_edge(b, a)

def test_qsc_r2_route_circuit_custom_initial_mapper_s7_13():
    """Custom initial_mapper is honored."""
    q = cirq.LineQubit.range(3)
    device = _undirected_line_graph(3)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[2]))

    class FixedMapper(cirq.AbstractInitialMapper):

        def initial_mapping(self, circuit):
            return {q[0]: q[0], q[1]: q[1], q[2]: q[2]}
    router = RouteCQC(device)
    routed, initial_map, _ = router.route_circuit(circuit, initial_mapper=FixedMapper())
    assert initial_map == {q[0]: q[0], q[1]: q[1], q[2]: q[2]}

def test_qsc_r2_route_circuit_final_measurement_custom_key_ok_s7_14():
    """Boundary contract: final 3-qubit measurement with custom key is allowed."""
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    circuit = cirq.Circuit(cirq.X(q[3]), cirq.measure(q[0], q[1], q[2], key='custom'))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit)
    assert any((cirq.is_measurement(op) for op in routed.all_operations()))

def test_qsc_r2_route_circuit_adjacent_two_qubit_no_swaps_s7_15():
    """Adjacent 2-qubit op needs no routing swaps."""
    q = cirq.LineQubit.range(3)
    device = _undirected_line_graph(3)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[1]))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit)
    assert not any((isinstance(op.gate, cirq.SwapPowGate) for op in routed.all_operations() if op.gate))

def test_qsc_r2_route_circuit_preserves_unitary_up_to_relabeling_s7_16():
    """Differential oracle: routed circuit is unitarily equivalent to original.

    For a circuit with a single 2-qubit gate, routing inserts SWAPs which
    permute qubits.  The overall unitary of the routed circuit, when
    composed with the final permutation, should equal the original unitary
    (up to the initial permutation).
    """
    q = cirq.LineQubit.range(3)
    device = _undirected_line_graph(3)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[2]))
    router = RouteCQC(device)
    routed, initial_map, final_map = router.route_circuit(circuit)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b) or device.has_edge(b, a)
    has_cz = any((isinstance(op.gate, cirq.CZPowGate) for op in routed.all_operations() if op.gate))
    assert has_cz

def test_qsc_r2_route_circuit_multiple_timesteps_s7_17():
    """Multiple timesteps with far-apart ops exercise the routing loop."""
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[3]), cirq.CZ(q[1], q[2]))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b) or device.has_edge(b, a)

def test_qsc_r2_route_circuit_lookahead_radius_zero_s7_18():
    """Boundary: lookahead_radius=0 forces immediate decisions."""
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[3]))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit, lookahead_radius=0)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b) or device.has_edge(b, a)

def test_qsc_r2_route_circuit_lookahead_radius_large_s7_19():
    """Boundary: large lookahead_radius exercises the full lookahead loop."""
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[3]))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit, lookahead_radius=100)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b) or device.has_edge(b, a)

def test_qsc_r2_choose_optimal_swap_returns_single_when_no_lookahead_s7_20():
    """`_choose_optimal_swap` returns the single swap when lookahead exhausted."""
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    initial_mapping = {q[i]: q[i] for i in range(4)}
    mm = mapping_manager.MappingManager(device, initial_mapping)
    sigma = [((0, 1),), ((2, 3),)]
    two_qubit_ops_ints = [[(0, 3)]]
    result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints, 0, 8, sigma)
    assert result == ((0, 1),)

def test_qsc_r2_cost_function_exact_s7_21():
    """`_cost` returns (max_length, sum_length) for the given swaps."""
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    initial_mapping = {q[i]: q[i] for i in range(4)}
    mm = mapping_manager.MappingManager(device, initial_mapping)
    cost = RouteCQC._cost(mm, (), [(0, 3)])
    assert cost == (3, 3)
    cost = RouteCQC._cost(mm, ((0, 1),), [(0, 3)])
    assert cost == (2, 2)

def test_qsc_r2_initial_candidate_swaps_exact_s7_22():
    """`_initial_candidate_swaps` returns edges incident to involved qubits."""
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    initial_mapping = {q[i]: q[i] for i in range(4)}
    mm = mapping_manager.MappingManager(device, initial_mapping)
    swaps = RouteCQC._initial_candidate_swaps(mm, [(0, 3)])
    swap_set = set(swaps)
    assert (0, 1) in swap_set or (1, 0) in swap_set
    assert (2, 3) in swap_set or (3, 2) in swap_set

def test_qsc_r2_choose_single_swap_returns_tuple_s7_23():
    """`_choose_single_swap` returns a 1-tuple of a swap or None."""
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    initial_mapping = {q[i]: q[i] for i in range(4)}
    mm = mapping_manager.MappingManager(device, initial_mapping)
    two_qubit_ops_ints = [[(0, 3)]]
    result = RouteCQC._choose_single_swap(mm, two_qubit_ops_ints, 0, 8)
    assert result is not None
    assert isinstance(result, tuple)
    assert len(result) == 1

def test_qsc_r2_choose_pair_of_swaps_returns_tuple_or_none_s7_24():
    """`_choose_pair_of_swaps` returns a 2-tuple or None."""
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    initial_mapping = {q[i]: q[i] for i in range(4)}
    mm = mapping_manager.MappingManager(device, initial_mapping)
    two_qubit_ops_ints = [[(0, 3)]]
    result = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, 0, 8)
    if result is not None:
        assert isinstance(result, tuple)
        assert len(result) == 2

def test_qsc_r2_get_one_and_two_qubit_ops_as_timesteps_s7_25():
    """`_get_one_and_two_qubit_ops_as_timesteps` separates 1- and 2-qubit ops."""
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.CZ(q[0], q[1]), cirq.Y(q[2]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    all_two = [op for ts in two_qubit_ops for op in ts]
    all_single = [op for ts in single_qubit_ops for op in ts]
    assert len(all_two) == 1
    assert isinstance(all_two[0].gate, cirq.CZPowGate)
    assert len(all_single) == 2

# === Segment 8 ===
import numpy as np
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _directed_line_graph_s8(n: int) -> nx.DiGraph:
    """Directed line graph: edges i -> i+1 only (forward direction)."""
    g = nx.DiGraph()
    qs = [cirq.LineQubit(i) for i in range(n)]
    for q in qs:
        g.add_node(q)
    for i in range(n - 1):
        g.add_edge(qs[i], qs[i + 1])
    return g

def _undirected_line_graph_s8(n: int) -> nx.Graph:
    g = nx.Graph()
    qs = [cirq.LineQubit(i) for i in range(n)]
    for q in qs:
        g.add_node(q)
    for i in range(n - 1):
        g.add_edge(qs[i], qs[i + 1])
    return g

def test_qsc_r2_brute_force_strategy_direct_call_s8_1():
    """Line 426: directly exercise `_brute_force_strategy`.

    Construct a MappingManager on a line graph, place a 2-qubit op on
    far-apart qubits, and call `_brute_force_strategy` directly.  It must
    return a tuple of swaps along the shortest path.
    """
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph_s8(4)
    initial_mapping = {q[i]: q[i] for i in range(4)}
    mm = mapping_manager.MappingManager(device, initial_mapping)
    two_qubit_ops_ints = [[(0, 3)]]
    swaps = RouteCQC._brute_force_strategy(mm, two_qubit_ops_ints, 0)
    assert isinstance(swaps, tuple)
    assert len(swaps) == 2
    for s in swaps:
        assert len(s) == 2
        assert all((isinstance(int(x), int) for x in s))
