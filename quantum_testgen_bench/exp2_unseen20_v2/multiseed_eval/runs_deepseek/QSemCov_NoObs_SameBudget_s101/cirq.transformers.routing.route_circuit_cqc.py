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
    qs = cirq.LineQubit.range(n)
    g = nx.Graph()
    g.add_nodes_from(qs)
    for i in range(n - 1):
        g.add_edge(qs[i], qs[i + 1])
    return g

def _directed_line_device(n: int) -> nx.DiGraph:
    qs = cirq.LineQubit.range(n)
    g = nx.DiGraph()
    g.add_nodes_from(qs)
    for i in range(n - 1):
        g.add_edge(qs[i], qs[i + 1])
    return g

def _unitary_of_circuit(circuit: cirq.AbstractCircuit, qubits) -> np.ndarray:
    return cirq.unitary(cirq.Circuit(circuit.all_operations()), qubit_order=qubits)

def _assert_same_unitary_up_to_global_phase(u: np.ndarray, v: np.ndarray, atol=1e-07):
    d = u.shape[0]
    overlap = abs(np.trace(u.conj().T @ v)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=atol)

def test_qsc_noobs_r1_disjoint_nc2_combinations_exact_s5_1():
    pairs = [(0, 1), (2, 3), (1, 2)]
    res = _disjoint_nc2_combinations(pairs)
    assert res == [((0, 1), (2, 3))]

def test_qsc_noobs_r1_disjoint_nc2_combinations_all_disjoint_s5_2():
    pairs = [(0, 1), (2, 3), (4, 5)]
    res = _disjoint_nc2_combinations(pairs)
    expected = [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5))]
    assert res == expected

def test_qsc_noobs_r1_disjoint_nc2_combinations_empty_and_single_s5_3():
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_qsc_noobs_r1_routecqc_eq_and_repr_s5_4():
    g1 = _line_device(3)
    g2 = _line_device(3)
    g3 = _line_device(4)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    r3 = RouteCQC(g3)
    assert r1 == r2
    assert not r1 == r3
    rep = repr(r1)
    assert rep.startswith('cirq.RouteCQC(nx.Graph(')
    assert 'LineQubit(0)' in rep

def test_qsc_noobs_r1_call_returns_routed_circuit_s5_5():
    q = cirq.LineQubit.range(3)
    device = _line_device(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    router = RouteCQC(device)
    routed = router(circuit)
    assert isinstance(routed, cirq.AbstractCircuit)
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b)

def test_qsc_noobs_r1_route_circuit_already_adjacent_no_swaps_s5_6():
    q = cirq.LineQubit.range(3)
    device = _line_device(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    router = RouteCQC(device)
    routed, initial_map, final_map = router.route_circuit(circuit)
    assert initial_map == final_map
    two_q_ops = [op for op in routed.all_operations() if cirq.num_qubits(op) == 2]
    assert len(two_q_ops) == 1

def test_qsc_noobs_r1_no_tag_by_default_s5_7():
    q = cirq.LineQubit.range(4)
    device = _line_device(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit, tag_inserted_swaps=False)
    tagged = [op for op in routed.all_operations() if any((isinstance(t, cirq.RoutingSwapTag) for t in op.tags))]
    assert tagged == []

def test_qsc_noobs_r1_get_one_and_two_qubit_ops_timesteps_s5_8():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.H(q[0]), cirq.CNOT(q[0], q[1]), cirq.X(q[2]), cirq.CNOT(q[1], q[2]))
    two_q, one_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) == 2
    assert len(two_q[0]) == 1
    assert len(two_q[1]) == 1
    flat_one_q = [op for ts in one_q for op in ts]
    assert len(flat_one_q) == 2

def test_qsc_noobs_r1_get_one_and_two_qubit_ops_disjoint_same_timestep_s5_9():
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3]))
    two_q, one_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) == 1
    assert len(two_q[0]) == 2

def test_qsc_noobs_r1_get_one_and_two_qubit_ops_multi_qubit_measurement_final_s5_10():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]), cirq.measure(q[0], q[1], q[2]))
    two_q, one_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_one_q = [op for ts in one_q for op in ts]
    assert any((cirq.is_measurement(op) and cirq.num_qubits(op) == 3 for op in flat_one_q))

def test_qsc_noobs_r1_get_one_and_two_qubit_ops_intermediate_multi_measurement_custom_key_raises_s5_11():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(q[0], q[1], q[2], key='custom'), cirq.CNOT(q[0], q[1]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_qsc_noobs_r1_get_one_and_two_qubit_ops_intermediate_multi_measurement_default_key_s5_12():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(q[0], q[1], q[2]), cirq.CNOT(q[0], q[1]))
    two_q, one_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_one_q = [op for ts in one_q for op in ts]
    meas_ops = [op for op in flat_one_q if cirq.is_measurement(op)]
    assert len(meas_ops) == 3
    for op in meas_ops:
        assert cirq.num_qubits(op) == 1

def test_qsc_noobs_r1_route_circuit_rejects_three_qubit_gate_s5_13():
    q = cirq.LineQubit.range(3)
    device = _line_device(3)
    circuit = cirq.Circuit(cirq.CCZ(q[0], q[1], q[2]))
    router = RouteCQC(device)
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_noobs_r1_route_circuit_rejects_int_device_graph_s5_14():
    g = nx.Graph()
    g.add_edges_from([(0, 1), (1, 2), (2, 3)])
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]))
    router = RouteCQC(g)
    with pytest.raises(AttributeError):
        router.route_circuit(circuit)

def test_qsc_noobs_r1_initial_candidate_swaps_s5_15():
    q = cirq.LineQubit.range(4)
    device = _line_device(4)
    mm = mapping_manager.MappingManager(device, {q[i]: q[i] for i in range(4)})
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 3)])
    assert isinstance(candidates, list)
    for a, b in candidates:
        assert a != b

def test_qsc_noobs_r1_choose_optimal_swap_single_candidate_s5_16():
    q = cirq.LineQubit.range(4)
    device = _line_device(4)
    mm = mapping_manager.MappingManager(device, {q[i]: q[i] for i in range(4)})
    sigma = [((0, 1),)]
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 3)]], 0, 8, sigma)
    assert result == ((0, 1),)

def test_qsc_noobs_r1_brute_force_strategy_returns_path_swaps_s5_17():
    q = cirq.LineQubit.range(4)
    device = _line_device(4)
    mm = mapping_manager.MappingManager(device, {q[i]: q[i] for i in range(4)})
    swaps = RouteCQC._brute_force_strategy(mm, [[(0, 3)]], 0)
    assert swaps == ((0, 1), (0, 2))

def test_qsc_noobs_r1_choose_single_swap_returns_tuple_s5_18():
    q = cirq.LineQubit.range(4)
    device = _line_device(4)
    mm = mapping_manager.MappingManager(device, {q[i]: q[i] for i in range(4)})
    result = RouteCQC._choose_single_swap(mm, [[(0, 3)]], 0, 8)
    assert result is not None
    assert isinstance(result, tuple)
    assert len(result) == 1

def test_qsc_noobs_r1_choose_pair_of_swaps_returns_tuple_or_none_s5_19():
    q = cirq.LineQubit.range(4)
    device = _line_device(4)
    mm = mapping_manager.MappingManager(device, {q[i]: q[i] for i in range(4)})
    result = RouteCQC._choose_pair_of_swaps(mm, [[(0, 3)]], 0, 8)
    if result is not None:
        assert isinstance(result, tuple)
        assert len(result) == 2

def test_qsc_noobs_r1_route_end_to_end_s5_20():
    q = cirq.LineQubit.range(4)
    device = _line_device(4)
    mm = mapping_manager.MappingManager(device, {q[i]: q[i] for i in range(4)})
    two_q = [[cirq.CNOT(q[0], q[3])]]
    one_q = [[]]
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_q, one_q, lookahead_radius=8)
    assert len(routed_ops) == 1
    assert len(inserted_swaps) >= 1
    for op in inserted_swaps:
        assert isinstance(op.gate, cirq.SwapPowGate)

def test_qsc_noobs_r1_route_circuit_deep_context_unrolls_s5_21():
    q = cirq.LineQubit.range(4)
    device = _line_device(4)
    sub = cirq.Circuit(cirq.CNOT(q[0], q[3]))
    circuit = cirq.Circuit(cirq.CircuitOperation(sub.freeze()))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit, context=cirq.TransformerContext(deep=True))
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b)

def test_qsc_noobs_r1_route_circuit_lookahead_radius_zero_s5_22():
    q = cirq.LineQubit.range(4)
    device = _line_device(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit, lookahead_radius=0)
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b)

def test_qsc_noobs_r1_route_circuit_multiple_nonadjacent_ops_s5_23():
    q = cirq.LineQubit.range(4)
    device = _line_device(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]))
    router = RouteCQC(device)
    routed, initial_map, final_map = router.route_circuit(circuit)
    assert set(initial_map.keys()) == set(q)
    assert set(final_map.keys()) == set(q)
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b)

def test_qsc_noobs_r1_route_circuit_custom_initial_mapper_s5_24():
    q = cirq.LineQubit.range(4)
    device = _line_device(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]))

    class FixedMapper(cirq.AbstractInitialMapper):

        def initial_mapping(self, circuit):
            return {q[i]: q[i] for i in range(4)}
    router = RouteCQC(device)
    routed, initial_map, final_map = router.route_circuit(circuit, initial_mapper=FixedMapper())
    assert initial_map == {q[i]: q[i] for i in range(4)}
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b)

# === Segment 6 ===
import numpy as np
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _line_device_s6(n: int) -> nx.Graph:
    qs = cirq.LineQubit.range(n)
    g = nx.Graph()
    g.add_nodes_from(qs)
    for i in range(n - 1):
        g.add_edge(qs[i], qs[i + 1])
    return g

def _directed_line_device_s6(n: int) -> nx.DiGraph:
    qs = cirq.LineQubit.range(n)
    g = nx.DiGraph()
    g.add_nodes_from(qs)
    for i in range(n - 1):
        g.add_edge(qs[i], qs[i + 1])
    return g

def _unitary_of_circuit_s6(circuit: cirq.AbstractCircuit, qubits) -> np.ndarray:
    ordered = cirq.Circuit(circuit.all_operations())
    return cirq.unitary(ordered, qubit_order=qubits) if False else _unitary_with_order(ordered, qubits)

def _unitary_with_order(circuit: cirq.Circuit, qubits) -> np.ndarray:
    from cirq.protocols.unitary_protocol import _strat_unitary_from_apply_unitary
    n = len(qubits)
    dim = 2 ** n
    index = {q: i for i, q in enumerate(qubits)}
    u = np.zeros((dim, dim), dtype=np.complex128)
    for col in range(dim):
        state = np.zeros(dim, dtype=np.complex128)
        state[col] = 1.0
        for moment in circuit:
            for op in moment:
                op_qubits = op.qubits
                if not all((q in index for q in op_qubits)):
                    continue
                op_u = cirq.unitary(op)
                k = len(op_qubits)
                tensor = state.reshape([2] * n)
                axes = [index[q] for q in op_qubits]
                perm = axes + [a for a in range(n) if a not in axes]
                inv_perm = np.argsort(perm)
                tensor = np.transpose(tensor, perm)
                shape_front = [2] * k
                rest = [2] * (n - k)
                tensor = tensor.reshape(shape_front + rest)
                tensor = np.tensordot(op_u.reshape([2] * (2 * k)), tensor, axes=(list(range(k, 2 * k)), list(range(k))))
                tensor = tensor.reshape([2] * n)
                tensor = np.transpose(tensor, inv_perm)
                state = tensor.reshape(dim)
        u[:, col] = state
    return u

def _assert_same_unitary_up_to_global_phase_s6(u: np.ndarray, v: np.ndarray, atol=1e-07):
    d = u.shape[0]
    overlap = abs(np.trace(u.conj().T @ v)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=atol)

def test_qsc_noobs_r1_disjoint_nc2_combinations_none_disjoint_s6_1():
    pairs = [(0, 1), (1, 2), (2, 3)]
    res = _disjoint_nc2_combinations(pairs)
    assert res == [((0, 1), (2, 3))]

# === Segment 7 ===
import numpy as np
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _line_graph_s7(n: int) -> nx.Graph:
    qs = cirq.LineQubit.range(n)
    g = nx.Graph()
    g.add_nodes_from(qs)
    for i in range(n - 1):
        g.add_edge(qs[i], qs[i + 1])
    return g

def _directed_line_graph(n: int) -> nx.DiGraph:
    qs = cirq.LineQubit.range(n)
    g = nx.DiGraph()
    g.add_nodes_from(qs)
    for i in range(n - 1):
        g.add_edge(qs[i], qs[i + 1])
    return g

def test_qsc_noobs_r2_route_brute_force_repeated_swap_line_426_s7_1():
    """Covers line 426 via repeated chosen_swaps triggering brute force."""
    qs = cirq.LineQubit.range(5)
    g = _line_graph_s7(5)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CZ(qs[0], qs[4]), cirq.CZ(qs[1], qs[3]))
    routed, _, _ = router.route_circuit(circuit, lookahead_radius=1)
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert g.has_edge(a, b)
    cz_ops = [op for op in routed.all_operations() if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 2

def test_qsc_noobs_r2_route_circuit_three_qubit_op_raises_s7_2():
    """Contract: 3-qubit non-measurement op raises ValueError."""
    qs = cirq.LineQubit.range(3)
    g = _line_graph_s7(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CCZ(qs[0], qs[1], qs[2]))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_noobs_r2_route_circuit_measurement_three_qubit_allowed_s7_3():
    """3-qubit measurement is allowed (not rejected by the 2-qubit check)."""
    qs = cirq.LineQubit.range(3)
    g = _line_graph_s7(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.measure(*qs, key='m'))
    routed, _, _ = router.route_circuit(circuit)
    meas_ops = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(meas_ops) >= 1

def test_qsc_noobs_r2_route_circuit_single_qubit_ops_preserved_s7_4():
    """Single-qubit ops are preserved through routing."""
    qs = cirq.LineQubit.range(3)
    g = _line_graph_s7(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.H(qs[0]), cirq.X(qs[1]), cirq.Z(qs[2]))
    routed, _, _ = router.route_circuit(circuit)
    gates = [op.gate for op in routed.all_operations() if cirq.num_qubits(op) == 1]
    assert len(gates) == 3

def test_qsc_noobs_r2_route_circuit_directed_graph_swap_unitary_equivalence_s7_5():
    """Directed-graph SWAP decomposition is unitarily equivalent to SWAP."""
    qs = cirq.LineQubit.range(2)
    g = _directed_line_graph(2)
    router = RouteCQC(g)
    swap_op = cirq.SWAP(qs[0], qs[1])
    circuit = cirq.Circuit(swap_op)
    decomposed = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    u_swap = cirq.unitary(cirq.Circuit(swap_op))
    u_decomp = cirq.unitary(decomposed)
    overlap = abs(np.trace(u_swap.conj().T @ u_decomp)) / u_swap.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_replace_swaps_bidirectional_graph_keeps_swap_s7_6():
    """Bidirectional graph: SWAP is kept (has_forward ^ has_reverse is False)."""
    qs = cirq.LineQubit.range(2)
    g = nx.Graph()
    g.add_edge(qs[0], qs[1])
    router = RouteCQC(g)
    swap_op = cirq.SWAP(qs[0], qs[1])
    circuit = cirq.Circuit(swap_op)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    assert any((isinstance(op.gate, cirq.SwapPowGate) for op in result.all_operations()))

def test_qsc_noobs_r2_disjoint_nc2_combinations_exact_s7_7():
    """Exact verification of _disjoint_nc2_combinations output."""
    pairs = [(0, 1), (2, 3), (1, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3))]

def test_qsc_noobs_r2_disjoint_nc2_combinations_empty_s7_8():
    """Empty input yields empty output."""
    assert _disjoint_nc2_combinations([]) == []

def test_qsc_noobs_r2_disjoint_nc2_combinations_all_overlapping_s7_9():
    """All overlapping pairs yield empty output."""
    pairs = [(0, 1), (1, 2), (2, 0)]
    assert _disjoint_nc2_combinations(pairs) == []

def test_qsc_noobs_r2_route_circuit_lookahead_radius_variants_s7_10():
    """Differential: different lookahead_radius values all produce valid routing."""
    qs = cirq.LineQubit.range(4)
    g = _line_graph_s7(4)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CZ(qs[0], qs[3]))
    results = []
    for radius in (0, 1, 2, 8):
        routed, _, _ = router.route_circuit(circuit, lookahead_radius=radius)
        for op in routed.all_operations():
            if cirq.num_qubits(op) == 2:
                a, b = op.qubits
                assert g.has_edge(a, b)
        results.append(routed)
    for routed in results:
        cz_ops = [op for op in routed.all_operations() if isinstance(op.gate, cirq.CZPowGate)]
        assert len(cz_ops) == 1

def test_qsc_noobs_r2_route_circuit_deep_context_unrolls_s7_11():
    """context.deep=True unrolls circuit operations before routing."""
    qs = cirq.LineQubit.range(3)
    g = _line_graph_s7(3)
    router = RouteCQC(g)
    sub = cirq.FrozenCircuit(cirq.CZ(qs[0], qs[2]))
    circuit = cirq.Circuit(cirq.CircuitOperation(sub))
    ctx = cirq.TransformerContext(deep=True)
    routed, _, _ = router.route_circuit(circuit, context=ctx)
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert g.has_edge(a, b)

def test_qsc_noobs_r2_route_circuit_directed_graph_reverse_edge_s7_12():
    """Directed graph with reverse edge: decomposition uses correct ctrl/tgt."""
    qs = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_nodes_from(qs)
    g.add_edge(qs[1], qs[0])
    router = RouteCQC(g)
    swap_op = cirq.SWAP(qs[0], qs[1])
    circuit = cirq.Circuit(swap_op)
    decomposed = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    u_swap = cirq.unitary(cirq.Circuit(swap_op))
    u_decomp = cirq.unitary(decomposed)
    overlap = abs(np.trace(u_swap.conj().T @ u_decomp)) / u_swap.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    for op in decomposed.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert g.has_edge(a, b)

def test_qsc_noobs_r2_route_circuit_brute_force_direct_call_s7_13():
    """Direct call to _brute_force_strategy returns valid swap tuple."""
    qs = cirq.LineQubit.range(4)
    g = _line_graph_s7(4)
    router = RouteCQC(g)
    initial_mapping = {q: q for q in qs}
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_qubit_ops_ints = [[(mm.logical_qid_to_int[qs[0]], mm.logical_qid_to_int[qs[3]])]]
    swaps = RouteCQC._brute_force_strategy(mm, two_qubit_ops_ints, 0)
    assert isinstance(swaps, tuple)
    assert len(swaps) >= 1
    for swap in swaps:
        assert len(swap) == 2
        assert swap[0] != swap[1]

def test_qsc_noobs_r2_route_circuit_brute_force_adjacent_returns_empty_s7_14():
    """_brute_force_strategy on adjacent qubits returns empty tuple."""
    qs = cirq.LineQubit.range(3)
    g = _line_graph_s7(3)
    initial_mapping = {q: q for q in qs}
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_qubit_ops_ints = [[(mm.logical_qid_to_int[qs[0]], mm.logical_qid_to_int[qs[1]])]]
    swaps = RouteCQC._brute_force_strategy(mm, two_qubit_ops_ints, 0)
    assert swaps == ()

def test_qsc_noobs_r2_route_circuit_initial_mapper_custom_s7_15():
    """Custom initial_mapper is respected."""
    qs = cirq.LineQubit.range(3)
    g = _line_graph_s7(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CZ(qs[0], qs[2]))

    class ReverseMapper(cirq.AbstractInitialMapper):

        def initial_mapping(self, circuit):
            return {qs[0]: qs[2], qs[1]: qs[1], qs[2]: qs[0]}
    routed, initial_map, _ = router.route_circuit(circuit, initial_mapper=ReverseMapper())
    assert initial_map == {qs[0]: qs[2], qs[1]: qs[1], qs[2]: qs[0]}
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert g.has_edge(a, b)

def test_qsc_noobs_r2_route_circuit_eq_and_repr_s7_16():
    """__eq__ and __repr__ behave correctly."""
    qs = cirq.LineQubit.range(2)
    g1 = _line_graph_s7(2)
    g2 = _line_graph_s7(2)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    assert r1 == r2
    assert 'RouteCQC' in repr(r1)
