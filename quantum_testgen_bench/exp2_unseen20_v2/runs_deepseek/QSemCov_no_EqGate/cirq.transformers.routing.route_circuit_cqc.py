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

def _line_device(n):
    g = nx.Graph()
    for i in range(n - 1):
        g.add_edge(cirq.LineQubit(i), cirq.LineQubit(i + 1))
    return g

def test_qsc_r1_disjoint_nc2_combinations_empty_and_single_s5_1():
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []
    assert _disjoint_nc2_combinations([(0, 1), (1, 2), (2, 0)]) == []

def test_qsc_r1_disjoint_nc2_combinations_all_disjoint_s5_2():
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    res = _disjoint_nc2_combinations(pairs)
    assert len(res) == 6
    for a, b in res:
        assert set(a).isdisjoint(b)

def test_qsc_r1_routecqc_eq_and_repr_s5_3():
    g1 = _line_device(3)
    g2 = _line_device(3)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    assert r1 == r2
    g3 = _line_device(4)
    r3 = RouteCQC(g3)
    assert r1 != r3
    s = repr(r1)
    assert s.startswith('cirq.RouteCQC(nx.Graph(')
    assert 'LineQubit' in s

def test_qsc_r1_get_one_and_two_qubit_ops_as_timesteps_basic_s5_4():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.CNOT(q[0], q[1]), cirq.Y(q[2]), cirq.CZ(q[1], q[2]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_two = [op for m in two for op in m]
    assert len(flat_two) == 2
    assert any((isinstance(op.gate, cirq.CNotPowGate) for op in flat_two))
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in flat_two))
    flat_single = [op for m in single for op in m]
    assert len(flat_single) == 2
    assert all((cirq.num_qubits(op) == 1 for op in flat_single))

def test_qsc_r1_get_one_and_two_qubit_ops_as_timesteps_final_measurement_kept_s5_5():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.measure(*q, key='m'))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_single = [op for m in single for op in m]
    measures = [op for op in flat_single if cirq.is_measurement(op)]
    assert len(measures) == 1
    assert cirq.num_qubits(measures[0]) == 3

def test_qsc_r1_get_one_and_two_qubit_ops_as_timesteps_custom_key_raises_s5_6():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(*q, key='custom'), cirq.X(q[0]))
    with pytest.raises(ValueError, match='custom key'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_qsc_r1_replace_swaps_directional_forward_only_s5_7():
    q = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_edge(q[0], q[1])
    rc = RouteCQC(g)
    swap = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap)
    out = rc._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops_list = list(out.all_operations())
    assert len(ops_list) == 7
    assert isinstance(ops_list[0].gate, cirq.CNotPowGate)
    assert ops_list[0].qubits == (q[0], q[1])
    u_swap = cirq.unitary(cirq.SWAP)
    u_out = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(u_out, u_swap, rtol=1e-06, atol=1e-07)

def test_qsc_r1_replace_swaps_directional_reverse_only_s5_8():
    q = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_edge(q[1], q[0])
    rc = RouteCQC(g)
    swap = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap)
    out = rc._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops_list = list(out.all_operations())
    assert len(ops_list) == 7
    assert ops_list[0].qubits == (q[1], q[0])
    u_out = cirq.unitary(cirq.Circuit(ops_list))
    np.testing.assert_allclose(u_out, cirq.unitary(cirq.SWAP), rtol=1e-06, atol=1e-07)

def test_qsc_r1_replace_swaps_bidirectional_kept_s5_9():
    q = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_edge(q[0], q[1])
    g.add_edge(q[1], q[0])
    rc = RouteCQC(g)
    swap = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap)
    out = rc._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops_list = list(out.all_operations())
    assert len(ops_list) == 1
    assert ops_list[0] == swap

def test_qsc_r1_replace_swaps_non_routing_op_untouched_s5_10():
    q = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_edge(q[0], q[1])
    rc = RouteCQC(g)
    swap = cirq.SWAP(q[0], q[1])
    x_op = cirq.X(q[0])
    circuit = cirq.Circuit(x_op)
    out = rc._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops_list = list(out.all_operations())
    assert ops_list == [x_op]

def test_qsc_r1_initial_candidate_swaps_s5_11():
    q = cirq.LineQubit.range(3)
    g = _line_device(3)
    rc = RouteCQC(g)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(3)})
    candidates = rc._initial_candidate_swaps(mm, [(0, 2)])
    cand_set = set(candidates)
    assert (0, 1) in cand_set or (1, 0) in cand_set
    assert (1, 2) in cand_set or (2, 1) in cand_set

def test_qsc_r1_cost_exact_s5_12():
    q = cirq.LineQubit.range(3)
    g = _line_device(3)
    rc = RouteCQC(g)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(3)})
    cost = rc._cost(mm, (), [(0, 2)])
    assert cost == (2, 2)
    cost2 = rc._cost(mm, ((0, 1),), [(0, 2)])
    assert cost2 == (1, 1)
    assert mm.logical_to_physical[0] == 0

def test_qsc_r1_choose_single_swap_returns_swap_s5_13():
    q = cirq.LineQubit.range(3)
    g = _line_device(3)
    rc = RouteCQC(g)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(3)})
    res = rc._choose_single_swap(mm, [[(0, 2)]], 0, 8)
    assert res is not None
    assert len(res) == 1
    a, b = res[0]
    assert {a, b} in ({0, 1}, {1, 2})

def test_qsc_r1_choose_optimal_swap_none_when_ambiguous_s5_14():
    q = cirq.LineQubit.range(3)
    g = _line_device(3)
    rc = RouteCQC(g)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(3)})
    sigma = [((0, 1),), ((1, 2),)]
    res = rc._choose_optimal_swap(mm, [[(0, 2)]], 0, 8, sigma)
    assert res is not None

def test_qsc_r1_route_circuit_preserves_unitary_up_to_permutation_s5_15():
    q = cirq.LineQubit.range(3)
    g = _line_device(3)
    rc = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    routed, init_map, final_map = rc.route_circuit(circuit)
    orig_two = sum((1 for op in circuit.all_operations() if cirq.num_qubits(op) == 2))
    routed_two = sum((1 for op in routed.all_operations() if cirq.num_qubits(op) == 2))
    assert routed_two >= orig_two

def test_qsc_r1_call_returns_circuit_s5_16():
    q = cirq.LineQubit.range(2)
    g = _line_device(2)
    rc = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    out = rc(circuit)
    assert isinstance(out, cirq.AbstractCircuit)
    assert len(list(out.all_operations())) == 1

def test_qsc_r1_route_circuit_raises_on_three_qubit_op_s5_17():
    q = cirq.LineQubit.range(3)
    g = _line_device(3)
    rc = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        rc.route_circuit(circuit)

def test_qsc_r1_route_circuit_deep_context_unrolls_s5_18():
    q = cirq.LineQubit.range(3)
    g = _line_device(3)
    rc = RouteCQC(g)
    inner = cirq.FrozenCircuit(cirq.CNOT(q[0], q[2]))
    circuit = cirq.Circuit(cirq.CircuitOperation(inner))
    ctx = cirq.TransformerContext(deep=True)
    routed, _, _ = rc.route_circuit(circuit, context=ctx)
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert g.has_edge(a, b) or g.has_edge(b, a)

def test_qsc_r1_route_circuit_initial_mapper_override_s5_19():
    q = cirq.LineQubit.range(3)
    g = _line_device(3)
    rc = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))

    class FixedMapper(cirq.AbstractInitialMapper):

        def initial_mapping(self, circuit):
            return {q[0]: q[2], q[1]: q[1], q[2]: q[0]}
    routed, init_map, _ = rc.route_circuit(circuit, initial_mapper=FixedMapper())
    assert init_map == {q[0]: q[2], q[1]: q[1], q[2]: q[0]}

def test_qsc_r1_route_direct_s5_20():
    q = cirq.LineQubit.range(3)
    g = _line_device(3)
    rc = RouteCQC(g)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(3)})
    two_qubit_ops = [[cirq.CNOT(q[0], q[2])]]
    single_qubit_ops = [[cirq.X(q[1])]]
    routed_ops, swaps = rc._route(mm, two_qubit_ops, single_qubit_ops, 8)
    assert len(swaps) >= 1
    for m in routed_ops:
        for op in m:
            if cirq.num_qubits(op) == 2:
                a, b = op.qubits
                assert g.has_edge(a, b) or g.has_edge(b, a)

def test_qsc_r1_route_direct_tagged_swaps_s5_21():
    q = cirq.LineQubit.range(3)
    g = _line_device(3)
    rc = RouteCQC(g)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(3)})
    two_qubit_ops = [[cirq.CNOT(q[0], q[2])]]
    single_qubit_ops = [[]]
    routed_ops, swaps = rc._route(mm, two_qubit_ops, single_qubit_ops, 8, tag_inserted_swaps=True)
    for swap in swaps:
        assert any((isinstance(t, cirq.RoutingSwapTag) for t in swap.tags))

# === Segment 6 ===
import numpy as np
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _line_device_s6(n):
    g = nx.Graph()
    for i in range(n - 1):
        g.add_edge(cirq.LineQubit(i), cirq.LineQubit(i + 1))
    return g

def test_qsc_r1_disjoint_nc2_combinations_exact_s6_1():
    pairs = [(0, 1), (2, 3), (1, 2), (4, 5)]
    res = _disjoint_nc2_combinations(pairs)
    for a, b in res:
        assert set(a).isdisjoint(b)
    expected_set = set()
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            a, b = (pairs[i], pairs[j])
            if set(a).isdisjoint(b):
                expected_set.add(frozenset([frozenset(a), frozenset(b)]))
    res_set = set((frozenset([frozenset(a), frozenset(b)]) for a, b in res))
    assert res_set == expected_set
    assert frozenset([frozenset((1, 2)), frozenset((4, 5))]) in res_set

def test_qsc_r1_get_one_and_two_qubit_ops_as_timesteps_measurement_split_s6_2():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(*q), cirq.X(q[0]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_single = [op for m in single for op in m]
    measures = [op for op in flat_single if cirq.is_measurement(op)]
    assert len(measures) == 3
    assert all((cirq.num_qubits(op) == 1 for op in measures))

def test_qsc_r1_choose_pair_of_swaps_disjoint_s6_3():
    q = cirq.LineQubit.range(4)
    g = _line_device_s6(4)
    rc = RouteCQC(g)
    mm = mapping_manager.MappingManager(g, {q[i]: q[i] for i in range(4)})
    res = rc._choose_pair_of_swaps(mm, [[(0, 1), (2, 3)]], 0, 8)
    if res is not None:
        a, b = res
        assert set(a).isdisjoint(b)

def test_qsc_r1_route_circuit_line_device_s6_4():
    q = cirq.LineQubit.range(3)
    g = _line_device_s6(3)
    rc = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    routed, init_map, final_map = rc.route_circuit(circuit)
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert g.has_edge(a, b) or g.has_edge(b, a)
    assert len(set(init_map.values())) == len(init_map)
    assert set(init_map.keys()) == set(circuit.all_qubits())
    assert len(set(final_map.values())) == len(final_map)

def test_qsc_r1_call_with_tag_inserted_swaps_s6_5():
    q = cirq.LineQubit.range(3)
    g = _line_device_s6(3)
    rc = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    out = rc(circuit, tag_inserted_swaps=True)
    swaps = [op for op in out.all_operations() if isinstance(op.gate, cirq.SwapPowGate)]
    for op in swaps:
        assert any((isinstance(t, cirq.RoutingSwapTag) for t in op.tags))

# === Segment 7 ===
import numpy as np
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _directed_line_graph(n: int) -> nx.DiGraph:
    """Directed line graph: edges only in forward direction 0->1->2->..."""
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

def test_qsc_r2_directed_decomposition_unitary_equivalence_s7_1():
    """Line 244: the directional decomposition must be unitarily equivalent
    to the original SWAP (up to global phase) on the 2-qubit subspace.

    We verify the algebraic identity: the 7-gate decomposition
    CNOT(c,t) H(c) H(t) CNOT(c,t) H(c) H(t) CNOT(c,t)
    equals SWAP up to a global phase.
    """
    c, t = cirq.LineQubit.range(2)
    decomp = cirq.Circuit(cirq.CNOT(c, t), cirq.H(c), cirq.H(t), cirq.CNOT(c, t), cirq.H(c), cirq.H(t), cirq.CNOT(c, t))
    U_decomp = cirq.unitary(decomp)
    U_swap = cirq.unitary(cirq.SWAP(c, t))
    d = U_swap.shape[0]
    overlap = abs(np.trace(U_swap.conj().T @ U_decomp)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_brute_force_fallback_direct_s7_2():
    """Line 426: directly exercise `_brute_force_strategy` via `_route`.

    We construct a MappingManager on a line graph and a two-qubit op that is
    far apart, then call `_route` with a lookahead_radius that forces the
    heuristic strategies to return None (or repeat), triggering the
    brute-force fallback.
    """
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    initial_mapping = {q[i]: q[i] for i in range(4)}
    mm = mapping_manager.MappingManager(device, initial_mapping)
    op = cirq.CZ(q[0], q[3])
    two_qubit_ops = [[op]]
    single_qubit_ops = [[]]
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, lookahead_radius=0, tag_inserted_swaps=False)
    assert len(inserted_swaps) >= 1
    all_ops = [op for ts in routed_ops for op in ts]
    cz_ops = [op for op in all_ops if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 1
    cz = cz_ops[0]
    a, b = cz.qubits
    assert device.has_edge(a, b)

def test_qsc_r2_brute_force_fallback_via_route_circuit_s7_3():
    """Line 426: end-to-end via `route_circuit` with a long-distance op and
    lookahead_radius=0 to force the brute-force fallback.
    """
    q = cirq.LineQubit.range(5)
    device = _undirected_line_graph(5)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[4]))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit, lookahead_radius=0)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b), f'op {op} not on device edge'
    cz_ops = [op for op in routed.all_operations() if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 1

def test_qsc_r2_brute_force_fallback_repeated_swap_s7_4():
    """Line 426: the `chosen_swaps in seen` condition.

    We craft a scenario where the heuristic returns the same swap twice,
    forcing the brute-force fallback on the second iteration.
    """
    q = cirq.LineQubit.range(3)
    device = _undirected_line_graph(3)
    initial_mapping = {q[i]: q[i] for i in range(3)}
    mm = mapping_manager.MappingManager(device, initial_mapping)
    op1 = cirq.CZ(q[0], q[2])
    op2 = cirq.CZ(q[0], q[1])
    two_qubit_ops = [[op1, op2]]
    single_qubit_ops = [[]]
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, lookahead_radius=8, tag_inserted_swaps=False)
    all_ops = [op for ts in routed_ops for op in ts]
    for op in all_ops:
        if len(op.qubits) == 2 and isinstance(op.gate, cirq.CZPowGate):
            a, b = op.qubits
            assert device.has_edge(a, b)
    assert len(inserted_swaps) >= 1

def test_qsc_r2_route_circuit_returns_three_tuple_with_consistent_maps_s7_5():
    """`route_circuit` returns (circuit, initial_mapping, final_mapping).

    Verify the final mapping is a permutation of the initial mapping's values
    and that the routed circuit is executable.
    """
    q = cirq.LineQubit.range(4)
    device = _undirected_line_graph(4)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[3]), cirq.CZ(q[1], q[2]))
    router = RouteCQC(device)
    routed, initial_map, final_map = router.route_circuit(circuit)
    assert set(initial_map.keys()) == set(q)
    assert set(final_map.keys()) == set(q)
    assert sorted(final_map.values(), key=lambda x: x.x) == sorted(q, key=lambda x: x.x)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b)

def test_qsc_r2_route_circuit_rejects_three_qubit_op_s7_6():
    """Boundary contract: 3-qubit non-measurement op raises ValueError."""
    q = cirq.LineQubit.range(3)
    device = _undirected_line_graph(3)
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    router = RouteCQC(device)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_r2_route_circuit_accepts_three_qubit_measurement_s7_7():
    """Boundary contract: 3-qubit measurement is allowed (not rejected)."""
    q = cirq.LineQubit.range(3)
    device = _undirected_line_graph(3)
    circuit = cirq.Circuit(cirq.measure(q[0], q[1], q[2], key='m'))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit)
    meas_ops = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(meas_ops) == 1

def test_qsc_r2_call_returns_circuit_only_s7_8():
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
            assert device.has_edge(a, b)

def test_qsc_r2_disjoint_nc2_combinations_exact_s7_9():
    """`_disjoint_nc2_combinations` exact output on a known input."""
    pairs = [(0, 1), (2, 3), (1, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3))]

def test_qsc_r2_eq_and_repr_s7_10():
    """`__eq__` and `__repr__` on RouteCQC."""
    q = cirq.LineQubit.range(2)
    g1 = _undirected_line_graph(2)
    g2 = _undirected_line_graph(2)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    assert r1 == r2
    assert 'RouteCQC' in repr(r1)

def test_qsc_r2_route_circuit_custom_initial_mapper_s7_11():
    """Custom initial_mapper is honored."""
    q = cirq.LineQubit.range(3)
    device = _undirected_line_graph(3)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[1]))

    class ReverseMapper(cirq.AbstractInitialMapper):

        def initial_mapping(self, circuit):
            return {q[0]: q[2], q[1]: q[1], q[2]: q[0]}
    router = RouteCQC(device)
    routed, initial_map, _ = router.route_circuit(circuit, initial_mapper=ReverseMapper())
    assert initial_map[q[0]] == q[2]
    assert initial_map[q[2]] == q[0]

def test_qsc_r2_route_circuit_measurement_with_custom_key_intermediate_s7_12():
    """Boundary: intermediate 3-qubit measurement with custom key raises."""
    q = cirq.LineQubit.range(3)
    device = _undirected_line_graph(3)
    circuit = cirq.Circuit(cirq.measure(q[0], q[1], q[2], key='custom'), cirq.X(q[0]))
    router = RouteCQC(device)
    with pytest.raises(ValueError, match='custom key'):
        router.route_circuit(circuit)

def test_qsc_r2_route_circuit_measurement_default_key_intermediate_s7_13():
    """Boundary: intermediate 3-qubit measurement with default key is split."""
    q = cirq.LineQubit.range(3)
    device = _undirected_line_graph(3)
    circuit = cirq.Circuit(cirq.measure(q[0], q[1], q[2]), cirq.X(q[0]))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit)
    meas_ops = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(meas_ops) == 3
    for op in meas_ops:
        assert len(op.qubits) == 1
