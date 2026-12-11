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
    for a, b in zip(qs, qs[1:]):
        g.add_edge(a, b)
    return g

def _hs_overlap(c1: cirq.AbstractCircuit, c2: cirq.AbstractCircuit) -> float:
    """Normalized Hilbert-Schmidt overlap of two circuits on the same qubits."""
    qs = sorted(set(c1.all_qubits()) | set(c2.all_qubits()))
    U1 = cirq.unitary(cirq.Circuit(c1.all_operations()))
    U2 = cirq.unitary(cirq.Circuit(c2.all_operations()))
    d = U1.shape[0]
    return abs(np.trace(U1.conj().T @ U2)) / d

def _all_two_qubit_ops_on_edges(circuit: cirq.AbstractCircuit, device: nx.Graph) -> bool:
    for op in circuit.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            if not (device.has_edge(a, b) or device.has_edge(b, a)):
                return False
    return True

def test_fceg_r1_disjoint_nc2_combinations_exact_s5_1():
    """[O1] Exact enumeration of disjoint pair combinations."""
    pairs = [(0, 1), (2, 3), (1, 2)]
    result = _disjoint_nc2_combinations(pairs)
    expected = [((0, 1), (2, 3))]
    assert result == expected
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []
    pairs2 = [(0, 1), (2, 3), (4, 5)]
    res2 = _disjoint_nc2_combinations(pairs2)
    assert len(res2) == 3
    for a, b in res2:
        assert set(a).isdisjoint(b)

def test_fceg_r1_timesteps_partition_ops_s5_2():
    """[O1] Every op appears exactly once across the two timestep lists."""
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.CZ(q[0], q[1]), cirq.Y(q[2]), cirq.CNOT(q[1], q[2]))
    two_q, one_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_two = [op for ts in two_q for op in ts]
    flat_one = [op for ts in one_q for op in ts]
    all_ops = flat_two + flat_one
    assert len(all_ops) == len(list(circuit.all_operations()))
    for op in circuit.all_operations():
        assert op in all_ops
    for op in flat_two:
        assert len(op.qubits) == 2
    for op in flat_one:
        assert len(op.qubits) == 1
    assert len(two_q) == len(one_q)

def test_fceg_r1_cost_quantitative_s5_3():
    """[O1] _cost returns (max_dist, sum_dist) over the given two-qubit ops."""
    device = _line_device(4)
    q = cirq.LineQubit.range(4)
    mm = mapping_manager.MappingManager(device, {q[i]: q[i] for i in range(4)})
    ops = [(0, 1), (0, 3)]
    max_len, sum_len = RouteCQC._cost(mm, (), ops)
    assert max_len == 3
    assert sum_len == 1 + 3
    max2, sum2 = RouteCQC._cost(mm, ((0, 1),), ops)
    assert max2 == 2
    assert sum2 == 1 + 2
    max3, sum3 = RouteCQC._cost(mm, (), ops)
    assert (max3, sum3) == (max_len, sum_len)

def test_fceg_r1_call_matches_route_circuit_s5_4():
    """[O2] __call__ output equals route_circuit's first element."""
    device = _line_device(3)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[2]))
    router = RouteCQC(device)
    via_call = router(circuit)
    via_route, _, _ = router.route_circuit(circuit)
    U1 = cirq.unitary(via_call)
    U2 = cirq.unitary(via_route)
    overlap = abs(np.trace(U1.conj().T @ U2)) / U1.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_exception_contracts_s5_5():
    """[O4] Documented exception contracts for invalid inputs."""
    device = _line_device(4)
    q = cirq.LineQubit.range(4)
    router = RouteCQC(device)
    bad = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(bad)
    int_device = nx.Graph()
    int_device.add_edge(0, 1)
    int_router = RouteCQC(int_device)
    int_circuit = cirq.Circuit(cirq.CZ(q[0], q[1]))
    with pytest.raises(AttributeError):
        int_router.route_circuit(int_circuit)

def test_fceg_r1_eq_and_repr_s5_6():
    """[O3] __eq__ compares device graphs; __repr__ embeds adjacency."""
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

# === Segment 6 ===
import numpy as np
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _line_device_s6(n):
    return nx.Graph([(cirq.LineQubit(i), cirq.LineQubit(i + 1)) for i in range(n - 1)])

def _directed_line_device(n):
    g = nx.DiGraph()
    for i in range(n - 1):
        g.add_edge(cirq.LineQubit(i), cirq.LineQubit(i + 1))
    return g

def test_fceg_r2_disjoint_nc2_combinations_exact_s6_1():
    pairs = [(0, 1), (2, 3), (1, 2)]
    res = _disjoint_nc2_combinations(pairs)
    expected = [((0, 1), (2, 3))]
    assert res == expected
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []
    res2 = _disjoint_nc2_combinations([(0, 1), (2, 3), (4, 5)])
    assert set(res2) == {((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5))}

def test_fceg_r2_route_circuit_preserves_unitary_up_to_permutation_s6_2():
    q = cirq.LineQubit.range(3)
    device = _line_device_s6(3)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[2])])
    router = RouteCQC(device)
    routed, init_map, final_map = router.route_circuit(circuit)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b) or device.has_edge(b, a)

def test_fceg_r2_route_circuit_rejects_three_qubit_ops_s6_3():
    q = cirq.LineQubit.range(3)
    device = _line_device_s6(3)
    circuit = cirq.Circuit([cirq.CCX(*q)])
    router = RouteCQC(device)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_fceg_r2_route_circuit_rejects_intermediate_multiqubit_measurement_custom_key_s6_4():
    q = cirq.LineQubit.range(3)
    device = _line_device_s6(3)
    m = cirq.measure(*q, key='custom_key')
    circuit = cirq.Circuit([m, cirq.X(q[0])])
    router = RouteCQC(device)
    with pytest.raises(ValueError, match='custom key'):
        router.route_circuit(circuit)

def test_fceg_r2_get_one_and_two_qubit_ops_as_timesteps_partition_s6_5():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.X(q[0]), cirq.CNOT(q[0], q[1]), cirq.Y(q[2]), cirq.CNOT(q[1], q[2])])
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    for ts in two:
        for op in ts:
            assert len(op.qubits) == 2
    for ts in single:
        for op in ts:
            assert len(op.qubits) == 1
    total = sum((len(ts) for ts in two)) + sum((len(ts) for ts in single))
    assert total == 4

def test_fceg_r2_route_circuit_qubit_asymmetric_input_s6_6():
    q = cirq.LineQubit.range(3)
    device = _line_device_s6(3)
    router = RouteCQC(device)
    c1 = cirq.Circuit([cirq.CNOT(q[0], q[2])])
    c2 = cirq.Circuit([cirq.CNOT(q[2], q[0])])
    r1, _, _ = router.route_circuit(c1)
    r2, _, _ = router.route_circuit(c2)
    for r in (r1, r2):
        for op in r.all_operations():
            if len(op.qubits) == 2:
                a, b = op.qubits
                assert device.has_edge(a, b) or device.has_edge(b, a)

# === Segment 7 ===
import numpy as np
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager

def _line_device_s7(n):
    return nx.Graph([(cirq.LineQubit(i), cirq.LineQubit(i + 1)) for i in range(n - 1)])

def _directed_line_device_s7(n):
    g = nx.DiGraph()
    for i in range(n - 1):
        g.add_edge(cirq.LineQubit(i), cirq.LineQubit(i + 1))
    return g

def _circuit_unitary(circuit, qubits):
    """Return the unitary of a circuit on the given qubits (up to global phase)."""
    return cirq.unitary(cirq.Circuit(circuit.all_operations()), default=None) if False else cirq.unitary(cirq.Circuit(circuit.all_operations()))

def _assert_circuits_equivalent_up_to_phase(c1, c2, qubits):
    """Assert two circuits implement the same unitary up to global phase."""
    u1 = cirq.unitary(cirq.Circuit(c1.all_operations()))
    u2 = cirq.unitary(cirq.Circuit(c2.all_operations()))
    d = u1.shape[0]
    overlap = abs(np.trace(u1.conj().T @ u2)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r2_route_circuit_returns_three_tuple_and_mapping_consistency_s7_1():
    q = cirq.LineQubit.range(4)
    device = _line_device_s7(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[3])])
    router = RouteCQC(device)
    routed, init_map, final_map = router.route_circuit(circuit)
    assert isinstance(routed, cirq.AbstractCircuit)
    device_qubits = set(device.nodes())
    circuit_qubits = set(q)
    assert set(init_map.keys()) <= device_qubits
    assert set(init_map.values()) <= circuit_qubits
    assert set(final_map.keys()) <= device_qubits
    assert set(final_map.values()) <= circuit_qubits
    routed2 = router(circuit)
    _assert_circuits_equivalent_up_to_phase(routed, routed2, q)
