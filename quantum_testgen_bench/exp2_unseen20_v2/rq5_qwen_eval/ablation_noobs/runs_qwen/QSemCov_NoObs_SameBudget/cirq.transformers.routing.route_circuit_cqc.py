# === Segment 0 ===
import pytest
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_graph(n: int) -> nx.Graph:
    """Linear device graph: 0 -- 1 -- 2 -- ... -- n-1."""
    g = nx.Graph()
    g.add_edges_from([(i, i + 1) for i in range(n - 1)])
    return g

def _star_graph(n: int) -> nx.Graph:
    """Star device graph: 0 is the centre connected to 1..n-1."""
    g = nx.Graph()
    g.add_edges_from([(0, i) for i in range(1, n)])
    return g

def _complete_graph(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_edges_from(nx.complete_graph(n).edges())
    return g

def _directed_line(n: int) -> nx.DiGraph:
    """Directed line graph with edges in both directions."""
    g = nx.DiGraph()
    for i in range(n - 1):
        g.add_edge(i, i + 1)
        g.add_edge(i + 1, i)
    return g

def test_disjoint_nc2_combinations_empty_s0_1():
    assert _disjoint_nc2_combinations([]) == []

def test_disjoint_nc2_combinations_single_s0_2():
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_disjoint_nc2_combinations_all_disjoint_s0_3():
    pairs = [(0, 1), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3))]

def test_disjoint_nc2_combinations_some_overlap_s0_4():
    pairs = [(0, 1), (1, 2), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3))]

def test_disjoint_nc2_combinations_all_overlap_s0_5():
    pairs = [(0, 1), (0, 2), (0, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == []

def test_disjoint_nc2_combinations_count_s0_6():
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    for a, b in result:
        assert set(a).isdisjoint(b)

def test_route_cqc_eq_same_graph_s0_7():
    g = _line_graph(3)
    r1 = RouteCQC(g)
    r2 = RouteCQC(g)
    assert r1 == r2

def test_route_cqc_eq_different_graph_s0_8():
    r1 = RouteCQC(_line_graph(3))
    r2 = RouteCQC(_star_graph(3))
    assert r1 != r2

def test_route_cqc_repr_contains_class_name_s0_9():
    g = _line_graph(3)
    r = RouteCQC(g)
    assert 'RouteCQC' in repr(r)

def test_route_cqc_stores_device_graph_s0_10():
    g = _line_graph(4)
    r = RouteCQC(g)
    assert r.device_graph is g
    assert r.device_graph.number_of_nodes() == 4

def test_route_cqc_raises_on_three_qubit_gate_s0_11():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CCX(*q))
    device = _complete_graph(3)
    router = RouteCQC(device)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_route_cqc_empty_circuit_s0_12():
    device = _line_graph(3)
    router = RouteCQC(device)
    routed, init_map, final_map = router.route_circuit(cirq.Circuit())
    assert len(list(routed.all_operations())) == 0

def test_get_one_and_two_qubit_ops_timesteps_s0_13():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.H(q[0]), cirq.CNOT(q[0], q[1]), cirq.X(q[2])])
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    all_two = [op for ts in two_q for op in ts]
    assert len(all_two) == 1
    assert all_two[0].gate == cirq.CNOT
    all_single = [op for ts in single_q for op in ts]
    assert len(all_single) == 2

def test_cost_function_s0_14():
    device = _line_graph(3)
    from cirq.transformers.routing import mapping_manager, line_initial_mapper
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[1]))
    mapper = line_initial_mapper.LineInitialMapper(device)
    init_map = mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(device, init_map)
    cost = RouteCQC._cost(mm, (), [(0, 1)])
    max_len, sum_len = cost
    assert isinstance(max_len, (int, float))
    assert isinstance(sum_len, (int, float))
    assert max_len >= 0
    assert sum_len >= 0

def test_route_cqc_measurement_custom_key_intermediate_raises_s0_15():
    """Intermediate measurement on 3+ qubits with custom key should raise."""
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.H(q[0]), cirq.measure(*q, key='custom'), cirq.X(q[0])])
    device = _complete_graph(3)
    router = RouteCQC(device)
    with pytest.raises(ValueError, match='custom key'):
        router.route_circuit(circuit)

def test_choose_optimal_swap_single_candidate_s0_16():
    device = _line_graph(3)
    from cirq.transformers.routing import mapping_manager, line_initial_mapper
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[2]))
    mapper = line_initial_mapper.LineInitialMapper(device)
    init_map = mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(device, init_map)
    sigma = [((0, 1),)]
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 2)]], 0, 8, sigma)
    assert result == ((0, 1),)

# === Segment 1 ===
import pytest
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_graph_s1(n: int) -> nx.Graph:
    """Linear device graph: 0 -- 1 -- 2 -- ... -- n-1."""
    g = nx.Graph()
    g.add_edges_from([(i, i + 1) for i in range(n - 1)])
    return g

def _star_graph_s1(n: int) -> nx.Graph:
    """Star device graph: 0 is the centre connected to 1..n-1."""
    g = nx.Graph()
    g.add_edges_from([(0, i) for i in range(1, n)])
    return g

def _complete_graph_s1(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_edges_from(nx.complete_graph(n).edges())
    return g

def _directed_line_s1(n: int) -> nx.DiGraph:
    """Directed line graph with edges in both directions."""
    g = nx.DiGraph()
    for i in range(n - 1):
        g.add_edge(i, i + 1)
        g.add_edge(i + 1, i)
    return g

def test_call_empty_circuit_s1_1():
    """__call__ on an empty circuit returns an empty circuit."""
    device = _line_graph_s1(3)
    router = RouteCQC(device)
    circuit = cirq.Circuit()
    routed = router(circuit)
    assert isinstance(routed, cirq.Circuit)
    assert len(routed) == 0

def test_route_circuit_empty_circuit_s1_2():
    """route_circuit on empty circuit returns empty circuit and mappings."""
    device = _line_graph_s1(3)
    router = RouteCQC(device)
    circuit = cirq.Circuit()
    routed_circuit, l2p, p2l = router.route_circuit(circuit)
    assert len(routed_circuit) == 0
    assert isinstance(l2p, dict)
    assert isinstance(p2l, dict)

# === Segment 2 ===
import pytest
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager, line_initial_mapper

def _line_graph_s2(n=4):
    g = nx.Graph()
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def test_qsc_noobs_r1_disjoint_empty_s2_1():
    """Empty input returns empty list."""
    assert _disjoint_nc2_combinations([]) == []

def test_qsc_noobs_r1_disjoint_single_s2_2():
    """Single pair cannot form a combination of 2."""
    result = _disjoint_nc2_combinations([(0, 1)])
    assert result == []

def test_qsc_noobs_r1_disjoint_all_disjoint_s2_3():
    """Two pairs sharing no qubits should produce one combination."""
    pairs = [(0, 1), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 1
    assert result[0] == ((0, 1), (2, 3))

def test_qsc_noobs_r1_disjoint_overlapping_s2_4():
    """Pairs sharing a qubit should be excluded."""
    pairs = [(0, 1), (1, 2), (0, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == []

def test_qsc_noobs_r1_disjoint_mixed_s2_5():
    """Mix of overlapping and disjoint pairs."""
    pairs = [(0, 1), (2, 3), (0, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 1
    assert result[0] == ((0, 1), (2, 3))

def test_qsc_noobs_r1_disjoint_three_pairs_s2_6():
    """Three mutually disjoint pairs yield C(3,2)=3 combinations."""
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    expected = {frozenset({frozenset({0, 1}), frozenset({2, 3})}), frozenset({frozenset({0, 1}), frozenset({4, 5})}), frozenset({frozenset({2, 3}), frozenset({4, 5})})}
    for combo in result:
        fs = frozenset({frozenset(combo[0]), frozenset(combo[1])})
        assert fs in expected

def test_qsc_noobs_r1_disjoint_reversed_qubit_order_s2_7():
    """Qubit order within a pair should not affect disjointness."""
    pairs = [(1, 0), (3, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 1
    assert result[0] == ((1, 0), (3, 2))

def test_qsc_noobs_r1_route_cqc_eq_same_graph_s2_8():
    """Two RouteCQC instances with the same graph should be equal."""
    g = _line_graph_s2(3)
    r1 = RouteCQC(g)
    r2 = RouteCQC(g)
    assert r1 == r2

def test_qsc_noobs_r1_route_cqc_eq_different_graph_s2_9():
    """Two RouteCQC instances with different graphs should not be equal."""
    g1 = _line_graph_s2(3)
    g2 = nx.Graph()
    g2.add_edge(0, 1)
    g2.add_edge(1, 2)
    g2.add_edge(2, 0)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    assert r1 != r2

def test_qsc_noobs_r1_route_cqc_repr_s2_10():
    """__repr__ should contain 'RouteCQC' and 'nx.Graph'."""
    g = _line_graph_s2(3)
    r = RouteCQC(g)
    rep = repr(r)
    assert 'RouteCQC' in rep
    assert 'nx.Graph' in rep

def test_qsc_noobs_r1_route_cqc_device_graph_stored_s2_11():
    """The device_graph attribute should be the graph passed in."""
    g = _line_graph_s2(4)
    r = RouteCQC(g)
    assert r.device_graph is g
    assert set(r.device_graph.edges()) == {(0, 1), (1, 2), (2, 3)}

def test_qsc_noobs_r1_route_three_qubit_gate_raises_s2_12():
    """Circuit with 3-qubit gate should raise ValueError."""
    g = _line_graph_s2(4)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        r(circuit)

def test_qsc_noobs_r1_route_four_qubit_gate_raises_s2_13():
    """Circuit with 4-qubit gate should raise ValueError."""
    g = _line_graph_s2(4)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(4)

    class FourQGate(cirq.Gate):

        def num_qubits(self):
            return 4

        def _unitary_(self):
            return np.eye(16)
    circuit = cirq.Circuit(FourQGate().on(*q))
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        r(circuit)

def test_qsc_noobs_r1_get_ops_timesteps_empty_s2_14():
    """Empty circuit should return empty lists."""
    circuit = cirq.Circuit()
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_q == []
    assert single_q == []

def test_qsc_noobs_r1_get_ops_timesteps_two_qubit_s2_15():
    """Two-qubit ops should go to two_qubit_ops."""
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) >= 1
    all_two = [op for ts in two_q for op in ts]
    assert len(all_two) == 1
    assert cirq.num_qubits(all_two[0]) == 2

def test_qsc_noobs_r1_get_ops_timesteps_mixed_s2_16():
    """Mixed single and two-qubit ops should be separated correctly."""
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.H(q[0]), cirq.CNOT(q[0], q[1]), cirq.X(q[2]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    all_two = [op for ts in two_q for op in ts]
    all_single = [op for ts in single_q for op in ts]
    assert len(all_two) == 1
    assert len(all_single) == 2

def test_qsc_noobs_r1_choose_optimal_swap_empty_sigma_s2_17():
    """With empty sigma, should raise or return None (edge case)."""
    g = _line_graph_s2(4)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]))
    mapper = line_initial_mapper.LineInitialMapper(g)
    init_map = mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, init_map)
    two_q_ops_ints = [[(0, 3)]]
    with pytest.raises((IndexError, TypeError)):
        RouteCQC._choose_optimal_swap(mm, two_q_ops_ints, 0, 8, [])

def test_qsc_noobs_r1_replace_swaps_undirected_no_change_s2_18():
    """On an undirected graph, _replace_swaps_with_directional_decomposition should not change swaps."""
    g = _line_graph_s2(4)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.SWAP(q[0], q[1]))
    result = r._replace_swaps_with_directional_decomposition(circuit, {cirq.SWAP(q[0], q[1])})
    ops_list = list(result.all_operations())
    assert len(ops_list) >= 1

def test_qsc_noobs_r1_disjoint_four_pairs_s2_19():
    """Four mutually disjoint pairs yield C(4,2)=6 combinations."""
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 6
    for p1, p2 in result:
        assert set(p1).isdisjoint(set(p2))

def test_qsc_noobs_r1_disjoint_some_overlap_s2_20():
    """Pairs with some overlapping should filter correctly."""
    pairs = [(0, 1), (1, 2), (3, 4)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 2
    for p1, p2 in result:
        assert set(p1).isdisjoint(set(p2))

# === Segment 3 ===
import pytest
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager, line_initial_mapper

def _line_graph_s3(n=4):
    g = nx.Graph()
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def _directed_line_graph(n=4):
    g = nx.DiGraph()
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def test_qsc_noobs_r2_disjoint_nc2_combinations_basic_s3_1():
    """Verify disjoint pair combinations for known inputs."""
    pairs = [(0, 1), (2, 3), (0, 2), (1, 3)]
    result = _disjoint_nc2_combinations(pairs)
    for (a, b), (c, d) in result:
        assert set([a, b]).isdisjoint(set([c, d]))
    found_01_23 = any((set([a, b]) == {0, 1} and set([c, d]) == {2, 3} or (set([a, b]) == {2, 3} and set([c, d]) == {0, 1}) for (a, b), (c, d) in result))
    assert found_01_23

def test_qsc_noobs_r2_disjoint_nc2_combinations_empty_s3_2():
    """Empty input returns empty output."""
    assert _disjoint_nc2_combinations([]) == []

def test_qsc_noobs_r2_disjoint_nc2_combinations_single_s3_3():
    """Single pair has no combinations."""
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_qsc_noobs_r2_disjoint_nc2_combinations_all_overlap_s3_4():
    """All pairs share a qubit -> no disjoint combinations."""
    pairs = [(0, 1), (0, 2), (0, 3)]
    assert _disjoint_nc2_combinations(pairs) == []

def test_qsc_noobs_r2_route_circuit_raises_on_3qubit_ops_s3_5():
    """Verify ValueError for circuits with 3+ qubit operations."""
    graph = _line_graph_s3(3)
    router = RouteCQC(graph)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.H(q0), cirq.CCX(q0, q1, q2)])
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_noobs_r2_replace_swaps_directional_s3_6():
    """Directly test _replace_swaps_with_directional_decomposition."""
    graph = _directed_line_graph(3)
    router = RouteCQC(graph)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.SWAP(q0, q1)])
    routing_swaps = {circuit[0][0]}
    result = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
    assert len(result) == len(circuit)

def test_qsc_noobs_r2_initial_candidate_swaps_s3_7():
    """Verify _initial_candidate_swaps returns valid candidate swaps."""
    graph = _line_graph_s3(4)
    mm = mapping_manager.MappingManager(graph, {cirq.LineQubit(0): cirq.LineQubit(0), cirq.LineQubit(1): cirq.LineQubit(1), cirq.LineQubit(2): cirq.LineQubit(2), cirq.LineQubit(3): cirq.LineQubit(3)})
    two_qubit_ops = [(0, 2)]
    candidates = RouteCQC._initial_candidate_swaps(mm, two_qubit_ops)
    assert isinstance(candidates, list)
    for c in candidates:
        assert isinstance(c, tuple)
        assert len(c) == 2
        assert all((isinstance(x, int) for x in c))

def test_qsc_noobs_r2_disjoint_nc2_three_pairs_s3_8():
    """Test with 3 pairs where multiple disjoint combinations exist."""
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    for (a, b), (c, d) in result:
        assert set([a, b]).isdisjoint(set([c, d]))

def test_qsc_noobs_r2_equality_and_repr_s3_9():
    """Verify __eq__ and __repr__ work correctly."""
    graph1 = _line_graph_s3(3)
    graph2 = _line_graph_s3(3)
    graph3 = _line_graph_s3(4)
    router1 = RouteCQC(graph1)
    router2 = RouteCQC(graph2)
    router3 = RouteCQC(graph3)
    assert router1 == router2
    assert router1 != router3
    repr_str = repr(router1)
    assert 'RouteCQC' in repr_str
    assert 'nx.Graph' in repr_str

def test_qsc_noobs_r2_initial_candidate_swaps_adjacent_s3_10():
    """Verify _initial_candidate_swaps when qubits are already adjacent."""
    graph = _line_graph_s3(4)
    mm = mapping_manager.MappingManager(graph, {cirq.LineQubit(0): cirq.LineQubit(0), cirq.LineQubit(1): cirq.LineQubit(1), cirq.LineQubit(2): cirq.LineQubit(2), cirq.LineQubit(3): cirq.LineQubit(3)})
    two_qubit_ops = [(0, 1)]
    candidates = RouteCQC._initial_candidate_swaps(mm, two_qubit_ops)
    assert isinstance(candidates, list)

def test_qsc_noobs_r2_choose_optimal_swap_sigma_length_one_s3_11():
    """Exercise the break at line 509-510 when len(sigma) <= 1."""
    graph = _line_graph_s3(3)
    mm = mapping_manager.MappingManager(graph, {cirq.LineQubit(0): cirq.LineQubit(0), cirq.LineQubit(1): cirq.LineQubit(1), cirq.LineQubit(2): cirq.LineQubit(2)})
    two_qubit_ops_ints = [[(0, 2)]]
    sigma = [((0, 1),)]
    result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints, 0, 4, sigma)
    assert result == ((0, 1),)
