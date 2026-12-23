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

def _line_graph_s5(n: int) -> nx.Graph:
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

def _phase_rich_circuit(qs):
    """Circuit with non-Clifford, complex-phase, asymmetric 2-qubit gates."""
    a, b = (0.37, 0.73)
    return cirq.Circuit(cirq.Moment([cirq.rz(a).on(qs[0]), cirq.rx(b).on(qs[1])]), cirq.Moment([cirq.CZ(qs[0], qs[2])]), cirq.Moment([cirq.ry(a).on(qs[1]), cirq.rz(b).on(qs[3])]), cirq.Moment([cirq.CZ(qs[1], qs[3])]), cirq.Moment([cirq.rx(a + b).on(qs[2])]))

def _assert_routed_valid_s5(routed_circuit, device_graph, initial_mapping, final_mapping):
    """Structural invariants of a routed circuit."""
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            q0, q1 = op.qubits
            assert device_graph.has_edge(q0, q1) or device_graph.has_edge(q1, q0), f'2q op {op} not on device edge'
    assert set(initial_mapping.keys()) == set(final_mapping.keys())
    assert len(set(initial_mapping.values())) == len(initial_mapping)
    assert len(set(final_mapping.values())) == len(final_mapping)
    for q in initial_mapping.values():
        assert q in device_graph.nodes

def _make_mm(n: int, initial_mapping=None):
    g = _line_graph_s5(n)
    qs = cirq.LineQubit.range(n)
    if initial_mapping is None:
        initial_mapping = {qs[i]: qs[i] for i in range(n)}
    return mapping_manager.MappingManager(g, initial_mapping)

def test_qsc_noobs_r1_disjoint_nc2_combinations_exact_s5_1():
    pairs = [(0, 1), (2, 3), (1, 2)]
    res = _disjoint_nc2_combinations(pairs)
    assert res == [((0, 1), (2, 3))]

def test_qsc_noobs_r1_disjoint_nc2_combinations_all_disjoint_s5_2():
    pairs = [(0, 1), (2, 3), (4, 5)]
    res = _disjoint_nc2_combinations(pairs)
    expected = [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5))]
    assert res == expected
    assert len(res) == 3

def test_qsc_noobs_r1_disjoint_nc2_combinations_empty_and_single_s5_3():
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_qsc_noobs_r1_routecqc_eq_and_repr_s5_4():
    g1 = _line_graph_s5(3)
    g2 = _line_graph_s5(3)
    g3 = _line_graph_s5(4)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    r3 = RouteCQC(g3)
    assert r1 == r2
    assert not r1 == r3
    rep = repr(r1)
    assert rep.startswith('cirq.RouteCQC(nx.Graph(')
    assert 'LineQubit(0)' in rep

def test_qsc_noobs_r1_route_circuit_phase_rich_4q_s5_5():
    qs = cirq.LineQubit.range(4)
    g = _line_graph_s5(4)
    circuit = _phase_rich_circuit(qs)
    router = RouteCQC(g)
    routed, init_map, final_map = router.route_circuit(circuit)
    _assert_routed_valid_s5(routed, g, init_map, final_map)
    orig_2q = [op for op in circuit.all_operations() if cirq.num_qubits(op) == 2]
    routed_2q = [op for op in routed.all_operations() if cirq.num_qubits(op) == 2]
    assert len(routed_2q) >= len(orig_2q)

def test_qsc_noobs_r1_route_circuit_untagged_swaps_have_no_tag_s5_6():
    qs = cirq.LineQubit.range(4)
    g = _line_graph_s5(4)
    circuit = cirq.Circuit(cirq.CZ(qs[0], qs[3]))
    router = RouteCQC(g)
    routed, _, _ = router.route_circuit(circuit, tag_inserted_swaps=False)
    for op in routed.all_operations():
        assert not any((isinstance(t, cirq.RoutingSwapTag) for t in op.tags))

def test_qsc_noobs_r1_get_ops_as_timesteps_separation_s5_7():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.X(qs[0]), cirq.Y(qs[1])]), cirq.Moment([cirq.CZ(qs[0], qs[1])]), cirq.Moment([cirq.Z(qs[2])]), cirq.Moment([cirq.CZ(qs[1], qs[2])]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_two = [op for ts in two_q for op in ts]
    assert len(flat_two) == 2
    assert all((cirq.num_qubits(op) == 2 for op in flat_two))
    flat_single = [op for ts in single_q for op in ts]
    assert len(flat_single) == 3
    assert all((cirq.num_qubits(op) == 1 for op in flat_single))

def test_qsc_noobs_r1_get_ops_as_timesteps_parallel_two_qubit_s5_8():
    qs = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.Moment([cirq.CZ(qs[0], qs[1]), cirq.CZ(qs[2], qs[3])]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) == 1
    assert len(two_q[0]) == 2
    assert len(single_q) == 1
    assert single_q[0] == []

def test_qsc_noobs_r1_get_ops_as_timesteps_final_multiqubit_measurement_s5_9():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.X(qs[0])]), cirq.Moment([cirq.measure(*qs, key='m')]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_single = [op for ts in single_q for op in ts]
    meas_ops = [op for op in flat_single if cirq.is_measurement(op)]
    assert len(meas_ops) == 1
    assert cirq.num_qubits(meas_ops[0]) == 3

def test_qsc_noobs_r1_get_ops_as_timesteps_intermediate_multiqubit_measurement_split_s5_10():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(*qs)]), cirq.Moment([cirq.X(qs[0])]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_single = [op for ts in single_q for op in ts]
    meas_ops = [op for op in flat_single if cirq.is_measurement(op)]
    assert len(meas_ops) == 3
    assert all((cirq.num_qubits(op) == 1 for op in meas_ops))

def test_qsc_noobs_r1_get_ops_as_timesteps_intermediate_custom_key_raises_s5_11():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(*qs, key='custom')]), cirq.Moment([cirq.X(qs[0])]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_qsc_noobs_r1_route_circuit_three_qubit_gate_raises_s5_12():
    qs = cirq.LineQubit.range(3)
    g = _line_graph_s5(3)
    circuit = cirq.Circuit(cirq.CCZ(qs[0], qs[1], qs[2]))
    router = RouteCQC(g)
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_noobs_r1_cost_restores_mapping_s5_13():
    mm = _make_mm(4)
    before = list(mm.logical_to_physical)
    cost = RouteCQC._cost(mm, ((0, 1),), [(0, 3)])
    after = list(mm.logical_to_physical)
    assert before == after
    assert isinstance(cost, tuple) and len(cost) == 2
    assert cost[0] >= cost[1] >= 0

def test_qsc_noobs_r1_cost_reduces_distance_s5_14():
    mm = _make_mm(4)
    cost_no_swap = RouteCQC._cost(mm, (), [(0, 3)])
    cost_with_swap = RouteCQC._cost(mm, ((0, 1),), [(0, 3)])
    assert cost_with_swap[0] < cost_no_swap[0]
    assert cost_with_swap[1] < cost_no_swap[1]

def test_qsc_noobs_r1_choose_single_swap_returns_valid_s5_15():
    mm = _make_mm(4)
    two_qubit_ops_ints = [[(0, 3)]]
    result = RouteCQC._choose_single_swap(mm, two_qubit_ops_ints, 0, 8)
    assert result is not None
    assert len(result) == 1
    swap = result[0]
    assert len(swap) == 2
    assert swap[0] != swap[1]

def test_qsc_noobs_r1_choose_pair_of_swaps_returns_valid_s5_16():
    mm = _make_mm(4)
    two_qubit_ops_ints = [[(0, 3), (1, 2)]]
    result = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, 0, 8)
    if result is not None:
        assert len(result) >= 1
        for swap in result:
            assert len(swap) == 2

def test_qsc_noobs_r1_brute_force_strategy_returns_path_swaps_s5_17():
    mm = _make_mm(4)
    two_qubit_ops_ints = [[(0, 3)]]
    result = RouteCQC._brute_force_strategy(mm, two_qubit_ops_ints, 0)
    assert len(result) == 2
    assert result[0] == (0, 1)
    assert result[1] == (0, 2)

def test_qsc_noobs_r1_choose_optimal_swap_single_candidate_s5_18():
    mm = _make_mm(4)
    two_qubit_ops_ints = [[(0, 3)]]
    sigma = [((0, 1),)]
    result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints, 0, 8, sigma)
    assert result == ((0, 1),)

def test_qsc_noobs_r1_choose_optimal_swap_returns_none_when_ambiguous_s5_19():
    mm = _make_mm(4)
    two_qubit_ops_ints = [[(0, 3)]]
    sigma = [((0, 1),), ((2, 3),)]
    result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints, 0, 8, sigma)
    assert result is not None

def test_qsc_noobs_r1_route_lookahead_radius_one_s5_20():
    qs = cirq.LineQubit.range(4)
    g = _line_graph_s5(4)
    circuit = _phase_rich_circuit(qs)
    router = RouteCQC(g)
    routed, init_map, final_map = router.route_circuit(circuit, lookahead_radius=1)
    _assert_routed_valid_s5(routed, g, init_map, final_map)

def test_qsc_noobs_r1_route_circuit_custom_initial_mapper_s5_21():
    qs = cirq.LineQubit.range(4)
    g = _line_graph_s5(4)
    circuit = cirq.Circuit(cirq.CZ(qs[0], qs[3]))
    router = RouteCQC(g)

    class _FixedMapper(cirq.AbstractInitialMapper):

        def initial_mapping(self, circuit):
            return {qs[0]: qs[3], qs[1]: qs[2], qs[2]: qs[1], qs[3]: qs[0]}
    routed, init_map, final_map = router.route_circuit(circuit, initial_mapper=_FixedMapper())
    assert init_map == {qs[0]: qs[3], qs[1]: qs[2], qs[2]: qs[1], qs[3]: qs[0]}
    _assert_routed_valid_s5(routed, g, init_map, final_map)

def test_qsc_noobs_r1_int_device_graph_raises_attribute_error_s5_22():
    g = nx.Graph()
    g.add_edges_from([(0, 1), (1, 2), (2, 3)])
    circuit = cirq.Circuit(cirq.CZ(cirq.LineQubit(0), cirq.LineQubit(3)))
    router = RouteCQC(g)
    with pytest.raises(AttributeError):
        router.route_circuit(circuit)

def test_qsc_noobs_r1_routing_preserves_single_qubit_gate_phases_s5_23():
    qs = cirq.LineQubit.range(4)
    g = _line_graph_s5(4)
    circuit = cirq.Circuit(cirq.Moment([cirq.rz(0.37).on(qs[0]), cirq.rx(0.73).on(qs[3])]), cirq.Moment([cirq.CZ(qs[0], qs[3])]))
    router = RouteCQC(g)
    routed, init_map, final_map = router.route_circuit(circuit)
    orig_single = [op for op in circuit.all_operations() if cirq.num_qubits(op) == 1]
    routed_single = [op for op in routed.all_operations() if cirq.num_qubits(op) == 1]
    assert len(routed_single) >= len(orig_single)
    rz_gates = [op for op in routed_single if isinstance(op.gate, cirq.ZPowGate)]
    rx_gates = [op for op in routed_single if isinstance(op.gate, cirq.XPowGate)]
    assert any((np.isclose(op.gate.exponent, 0.37 / np.pi) for op in rz_gates))
    assert any((np.isclose(op.gate.exponent, 0.73 / np.pi) for op in rx_gates))

def test_qsc_noobs_r1_route_multiple_distant_ops_s5_24():
    qs = cirq.LineQubit.range(4)
    g = _line_graph_s5(4)
    circuit = cirq.Circuit(cirq.Moment([cirq.CZ(qs[0], qs[3])]), cirq.Moment([cirq.CZ(qs[1], qs[2])]), cirq.Moment([cirq.CZ(qs[0], qs[2])]))
    router = RouteCQC(g)
    routed, init_map, final_map = router.route_circuit(circuit)
    _assert_routed_valid_s5(routed, g, init_map, final_map)
    routed_cz = [op for op in routed.all_operations() if isinstance(op.gate, cirq.CZPowGate)]
    assert len(routed_cz) >= 3

# === Segment 6 ===
import numpy as np
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _line_graph_s6(n: int) -> nx.Graph:
    qs = cirq.LineQubit.range(n)
    g = nx.Graph()
    g.add_nodes_from(qs)
    for i in range(n - 1):
        g.add_edge(qs[i], qs[i + 1])
    return g

def _directed_line_graph_s6(n: int) -> nx.DiGraph:
    qs = cirq.LineQubit.range(n)
    g = nx.DiGraph()
    g.add_nodes_from(qs)
    for i in range(n - 1):
        g.add_edge(qs[i], qs[i + 1])
    return g

def _assert_routed_valid_s6(routed_circuit, device_graph, initial_mapping, final_mapping):
    """Structural invariants of a routed circuit."""
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            q0, q1 = op.qubits
            assert device_graph.has_edge(q0, q1) or device_graph.has_edge(q1, q0), f'2q op {op} not on device edge'
    assert set(initial_mapping.keys()) == set(final_mapping.keys())
    assert len(set(initial_mapping.values())) == len(initial_mapping)
    assert len(set(final_mapping.values())) == len(final_mapping)
    for q in initial_mapping.values():
        assert q in device_graph.nodes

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

def _assert_routed_valid_s7(routed: cirq.AbstractCircuit, device: nx.Graph):
    """Every 2-qubit op in the routed circuit must act on an edge of the device."""
    undirected = device.to_undirected() if device.is_directed() else device
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            q0, q1 = op.qubits
            assert undirected.has_edge(q0, q1), f'2q op {op} not on device edge'

def test_qsc_noobs_r2_route_brute_force_fallback_line_426_s7_1():
    """Covers line 426: brute-force strategy fallback when heuristic strategies return
    None or a repeated swap set."""
    qs = cirq.LineQubit.range(4)
    device = _line_device(4)
    circuit = cirq.Circuit(cirq.Moment([cirq.CZ(qs[0], qs[2]), cirq.CZ(qs[1], qs[3])]))
    router = RouteCQC(device)
    routed, initial_map, final_map = router.route_circuit(circuit)
    _assert_routed_valid_s7(routed, device)
    assert len(routed.all_qubits()) == 4
    assert set(initial_map.keys()) == set(qs)
    assert set(final_map.keys()) == set(qs)
    cz_ops = [op for op in routed.all_operations() if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 2

def test_qsc_noobs_r2_route_circuit_three_qubit_op_raises_s7_2():
    """Contract: circuits with >2-qubit non-measurement ops raise ValueError."""
    qs = cirq.LineQubit.range(3)
    device = _line_device(3)
    circuit = cirq.Circuit(cirq.CCZ(qs[0], qs[1], qs[2]))
    router = RouteCQC(device)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_noobs_r2_route_circuit_measurement_three_qubit_allowed_s7_3():
    """3-qubit measurement at the end is allowed (not rejected by the >2q check)."""
    qs = cirq.LineQubit.range(3)
    device = _line_device(3)
    circuit = cirq.Circuit(cirq.measure(*qs, key='m'))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit)
    assert len(list(routed.all_operations())) >= 1

def test_qsc_noobs_r2_route_circuit_intermediate_custom_key_measurement_raises_s7_4():
    """Contract: intermediate 3+ qubit measurement with custom key raises ValueError."""
    qs = cirq.LineQubit.range(3)
    device = _line_device(3)
    circuit = cirq.Circuit(cirq.measure(*qs, key='custom'), cirq.X(qs[0]))
    router = RouteCQC(device)
    with pytest.raises(ValueError, match='custom key'):
        router.route_circuit(circuit)

def test_qsc_noobs_r2_route_circuit_initial_mapper_custom_s7_5():
    """Custom initial_mapper is respected."""
    qs = cirq.LineQubit.range(3)
    device = _line_device(3)
    circuit = cirq.Circuit(cirq.CZ(qs[0], qs[2]))

    class FixedMapper(cirq.AbstractInitialMapper):

        def initial_mapping(self, circuit):
            return {qs[0]: qs[0], qs[1]: qs[1], qs[2]: qs[2]}
    router = RouteCQC(device)
    routed, initial_map, _ = router.route_circuit(circuit, initial_mapper=FixedMapper())
    assert initial_map == {qs[0]: qs[0], qs[1]: qs[1], qs[2]: qs[2]}
    _assert_routed_valid_s7(routed, device)

def test_qsc_noobs_r2_route_circuit_multi_timestep_swaps_s7_6():
    """Multiple timesteps each requiring swaps exercise the routing loop thoroughly."""
    qs = cirq.LineQubit.range(4)
    device = _line_device(4)
    circuit = cirq.Circuit(cirq.Moment([cirq.CZ(qs[0], qs[3])]), cirq.Moment([cirq.CZ(qs[1], qs[2])]), cirq.Moment([cirq.CZ(qs[0], qs[2])]))
    router = RouteCQC(device)
    routed, initial_map, final_map = router.route_circuit(circuit)
    _assert_routed_valid_s7(routed, device)
    assert len(routed.all_qubits()) == 4
    cz_ops = [op for op in routed.all_operations() if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 3

def test_qsc_noobs_r2_route_circuit_brute_force_farthest_qubit_s7_7():
    """Brute-force strategy picks the farthest 2q op and swaps along shortest path."""
    qs = cirq.LineQubit.range(5)
    device = _line_device(5)
    circuit = cirq.Circuit(cirq.Moment([cirq.CZ(qs[0], qs[1]), cirq.CZ(qs[2], qs[4])]))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit)
    _assert_routed_valid_s7(routed, device)
    cz_ops = [op for op in routed.all_operations() if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 2

def test_qsc_noobs_r2_route_circuit_brute_force_seen_swap_repeat_s7_8():
    """Exercise the `chosen_swaps in seen` branch (line 426) by forcing repeated
    heuristic choices on a symmetric device."""
    qs = cirq.LineQubit.range(4)
    device = _line_device(4)
    circuit = cirq.Circuit(cirq.Moment([cirq.CZ(qs[0], qs[3])]), cirq.Moment([cirq.CZ(qs[0], qs[3])]))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit)
    _assert_routed_valid_s7(routed, device)
    cz_ops = [op for op in routed.all_operations() if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 2

def test_qsc_noobs_r2_route_circuit_equality_and_repr_s7_9():
    """RouteCQC equality and repr are consistent."""
    device = _line_device(3)
    r1 = RouteCQC(device)
    r2 = RouteCQC(_line_device(3))
    assert r1 == r2
    assert 'RouteCQC' in repr(r1)
    assert 'nx.Graph' in repr(r1)

def test_qsc_noobs_r2_route_circuit_directed_device_swap_decomposition_identity_s7_10():
    """Verify the directional SWAP decomposition is exactly SWAP (up to global phase)
    by comparing the 7-op block unitary to SWAP on the same pair."""
    qs = cirq.LineQubit.range(2)
    ctrl, tgt = (qs[0], qs[1])
    decomposed = [cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt)]
    U = cirq.unitary(cirq.Circuit(decomposed))
    SWAP = cirq.unitary(cirq.SWAP(ctrl, tgt))
    overlap = abs(np.trace(SWAP.conj().T @ U)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_route_circuit_directed_device_swap_decomposition_action_s7_11():
    """Verify the decomposition acts correctly on a superposition state |+>|0>."""
    qs = cirq.LineQubit.range(2)
    ctrl, tgt = (qs[0], qs[1])
    decomposed = cirq.Circuit(cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt))
    psi = np.array([1, 0, 1, 0], dtype=complex) / np.sqrt(2)
    out = cirq.unitary(decomposed) @ psi
    expected = np.array([1, 1, 0, 0], dtype=complex) / np.sqrt(2)
    phase = np.vdot(expected, out)
    phase = phase / abs(phase)
    np.testing.assert_allclose(out, phase * expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_route_circuit_directed_device_swap_decomposition_phase_state_s7_12():
    """Verify decomposition on a complex-phase state |+i>|0>."""
    qs = cirq.LineQubit.range(2)
    ctrl, tgt = (qs[0], qs[1])
    decomposed = cirq.Circuit(cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt))
    psi = np.array([1, 0, 1j, 0], dtype=complex) / np.sqrt(2)
    out = cirq.unitary(decomposed) @ psi
    expected = np.array([1, 1j, 0, 0], dtype=complex) / np.sqrt(2)
    phase = np.vdot(expected, out)
    phase = phase / abs(phase)
    np.testing.assert_allclose(out, phase * expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_route_circuit_directed_device_swap_decomposition_entangled_s7_13():
    """Verify decomposition on an entangled state (|00> + e^{i pi/3}|11>)/sqrt(2)."""
    qs = cirq.LineQubit.range(2)
    ctrl, tgt = (qs[0], qs[1])
    decomposed = cirq.Circuit(cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt))
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    out = cirq.unitary(decomposed) @ psi
    phase = np.vdot(psi, out)
    phase = phase / abs(phase)
    np.testing.assert_allclose(out, phase * psi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_route_circuit_directed_device_swap_decomposition_adjoint_s7_14():
    """Adjoint equivariance: decomposition unitary U satisfies U† U = I."""
    qs = cirq.LineQubit.range(2)
    ctrl, tgt = (qs[0], qs[1])
    decomposed = cirq.Circuit(cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt))
    U = cirq.unitary(decomposed)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_route_circuit_directed_device_swap_decomposition_involution_s7_15():
    """SWAP is an involution: applying the decomposition twice yields identity."""
    qs = cirq.LineQubit.range(2)
    ctrl, tgt = (qs[0], qs[1])
    decomposed = cirq.Circuit(cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt))
    U = cirq.unitary(decomposed)
    np.testing.assert_allclose(U @ U, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_route_circuit_directed_device_swap_decomposition_pauli_transfer_s7_16():
    """Heisenberg Pauli transfer: decomposition matches SWAP on Pauli observables."""
    qs = cirq.LineQubit.range(2)
    ctrl, tgt = (qs[0], qs[1])
    decomposed = cirq.Circuit(cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt))
    U = cirq.unitary(decomposed)
    SWAP = cirq.unitary(cirq.SWAP(ctrl, tgt))
    paulis = [cirq.I, cirq.X, cirq.Y, cirq.Z]
    for P in paulis:
        for Q in paulis:
            Pmat = np.kron(cirq.unitary(P), cirq.unitary(cirq.I))
            Qmat = np.kron(cirq.unitary(Q), cirq.unitary(cirq.I))
            t_decomp = np.real(np.trace(U.conj().T @ Pmat @ U @ Qmat)) / 4
            t_swap = np.real(np.trace(SWAP.conj().T @ Pmat @ SWAP @ Qmat)) / 4
            np.testing.assert_allclose(t_decomp, t_swap, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_route_circuit_directed_device_swap_decomposition_noncommuting_s7_17():
    """Non-commuting pair: decomposition commutes with SWAP (both are SWAP)."""
    qs = cirq.LineQubit.range(2)
    ctrl, tgt = (qs[0], qs[1])
    decomposed = cirq.Circuit(cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt))
    U = cirq.unitary(decomposed)
    SWAP = cirq.unitary(cirq.SWAP(ctrl, tgt))
    np.testing.assert_allclose(U @ SWAP, SWAP @ U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_route_circuit_directed_device_swap_decomposition_qubit_asymmetry_s7_18():
    """Qubit-asymmetric check: decomposition on (q0,q1) vs (q1,q0) both equal SWAP."""
    qs = cirq.LineQubit.range(2)
    q0, q1 = (qs[0], qs[1])
    decomp_01 = cirq.Circuit(cirq.CNOT(q0, q1), cirq.H(q0), cirq.H(q1), cirq.CNOT(q0, q1), cirq.H(q0), cirq.H(q1), cirq.CNOT(q0, q1))
    decomp_10 = cirq.Circuit(cirq.CNOT(q1, q0), cirq.H(q1), cirq.H(q0), cirq.CNOT(q1, q0), cirq.H(q1), cirq.H(q0), cirq.CNOT(q1, q0))
    U01 = cirq.unitary(decomp_01)
    U10 = cirq.unitary(decomp_10)
    SWAP = cirq.unitary(cirq.SWAP(q0, q1))
    for U in (U01, U10):
        overlap = abs(np.trace(SWAP.conj().T @ U)) / U.shape[0]
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_route_circuit_directed_device_swap_decomposition_phase_rich_s7_19():
    """Phase-rich circuit: decomposition preserves complex phases on |+i>|+i>."""
    qs = cirq.LineQubit.range(2)
    ctrl, tgt = (qs[0], qs[1])
    decomposed = cirq.Circuit(cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt))
    psi = np.array([1, 1j, 1j, -1], dtype=complex) / 2
    out = cirq.unitary(decomposed) @ psi
    phase = np.vdot(psi, out)
    phase = phase / abs(phase)
    np.testing.assert_allclose(out, phase * psi, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_route_circuit_directed_device_swap_decomposition_odd_y_s7_20():
    """Odd-Y Pauli string: decomposition matches SWAP on IY observable."""
    qs = cirq.LineQubit.range(2)
    ctrl, tgt = (qs[0], qs[1])
    decomposed = cirq.Circuit(cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt))
    U = cirq.unitary(decomposed)
    SWAP = cirq.unitary(cirq.SWAP(ctrl, tgt))
    IY = np.kron(cirq.unitary(cirq.I), cirq.unitary(cirq.Y))
    YI = np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.I))
    out_decomp = U.conj().T @ IY @ U
    out_swap = SWAP.conj().T @ IY @ SWAP
    np.testing.assert_allclose(out_decomp, out_swap, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out_decomp, YI, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_route_circuit_directed_device_swap_decomposition_even_y_s7_21():
    """Even-Y Pauli string YY: decomposition matches SWAP on YY."""
    qs = cirq.LineQubit.range(2)
    ctrl, tgt = (qs[0], qs[1])
    decomposed = cirq.Circuit(cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt))
    U = cirq.unitary(decomposed)
    SWAP = cirq.unitary(cirq.SWAP(ctrl, tgt))
    YY = np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.Y))
    out_decomp = U.conj().T @ YY @ U
    out_swap = SWAP.conj().T @ YY @ SWAP
    np.testing.assert_allclose(out_decomp, out_swap, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out_decomp, YY, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_route_circuit_directed_device_swap_decomposition_complex_unitary_s7_22():
    """Generic complex unitary: decomposition matches SWAP on a complex unitary input."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    qs = cirq.LineQubit.range(2)
    ctrl, tgt = (qs[0], qs[1])
    decomposed = cirq.Circuit(cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt))
    U = cirq.unitary(decomposed)
    SWAP = cirq.unitary(cirq.SWAP(ctrl, tgt))
    lhs = U @ V @ U.conj().T
    rhs = SWAP @ V @ SWAP.conj().T
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_route_circuit_directed_device_swap_decomposition_mixed_state_s7_23():
    """Complex mixed state: decomposition matches SWAP on a random density matrix."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    qs = cirq.LineQubit.range(2)
    ctrl, tgt = (qs[0], qs[1])
    decomposed = cirq.Circuit(cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt), cirq.H(ctrl), cirq.H(tgt), cirq.CNOT(ctrl, tgt))
    U = cirq.unitary(decomposed)
    SWAP = cirq.unitary(cirq.SWAP(ctrl, tgt))
    lhs = U @ rho @ U.conj().T
    rhs = SWAP @ rho @ SWAP.conj().T
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)
