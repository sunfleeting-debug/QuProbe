# === Segment 0 ===
import pytest
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_graph(n: int) -> nx.Graph:
    """Linear device graph: 0 -- 1 -- 2 -- ... -- (n-1)."""
    g = nx.Graph()
    g.add_edges_from(((i, i + 1) for i in range(n - 1)))
    return g

def _star_graph(n: int) -> nx.Graph:
    """Star device graph: 0 is the centre connected to 1..n-1."""
    g = nx.Graph()
    g.add_edges_from(((0, i) for i in range(1, n)))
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

def _directed_unequal(n: int) -> nx.DiGraph:
    """Directed graph where only forward edges exist (0->1->2->...)."""
    g = nx.DiGraph()
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def test_disjoint_nc2_combinations_empty_s0_1():
    assert _disjoint_nc2_combinations([]) == []

def test_disjoint_nc2_combinations_single_s0_2():
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_disjoint_nc2_combinations_all_disjoint_s0_3():
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    for a, b in result:
        assert set(a).isdisjoint(b)

def test_disjoint_nc2_combinations_some_overlap_s0_4():
    pairs = [(0, 1), (1, 2), (3, 4)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 2
    for a, b in result:
        assert set(a).isdisjoint(b)

def test_disjoint_nc2_combinations_all_overlap_s0_5():
    pairs = [(0, 1), (0, 2), (0, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == []

def test_disjoint_nc2_combinations_four_pairs_s0_6():
    pairs = [(0, 1), (2, 3), (0, 2), (1, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 2
    for a, b in result:
        assert set(a).isdisjoint(b)

def test_routecqc_init_stores_graph_s0_7():
    g = _line_graph(3)
    r = RouteCQC(g)
    assert r.device_graph is g
    assert r.device_graph.number_of_nodes() == 3

def test_routecqc_eq_same_graph_s0_8():
    g1 = _line_graph(3)
    g2 = _line_graph(3)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    assert r1 == r2

def test_routecqc_neq_different_graph_s0_9():
    r1 = RouteCQC(_line_graph(3))
    r2 = RouteCQC(_star_graph(3))
    assert r1 != r2

def test_routecqc_repr_contains_class_name_s0_10():
    r = RouteCQC(_line_graph(3))
    rep = repr(r)
    assert 'RouteCQC' in rep
    assert 'nx.Graph' in rep

def test_empty_circuit_s0_11():
    r = RouteCQC(_line_graph(3))
    circuit = cirq.Circuit()
    routed, init_map, final_map = r.route_circuit(circuit)
    assert len(routed) == 0
    assert isinstance(init_map, dict)
    assert isinstance(final_map, dict)

def test_three_qubit_gate_raises_s0_12():
    q = cirq.LineQubit.range(3)
    r = RouteCQC(_line_graph(3))
    circuit = cirq.Circuit(cirq.CCX(*q))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        r.route_circuit(circuit)

def test_four_qubit_gate_raises_s0_13():
    q = cirq.LineQubit.range(4)
    r = RouteCQC(_line_graph(4))
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]), cirq.CNOT(q[0], q[3]))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        r.route_circuit(circuit)

def test_get_ops_as_timesteps_basic_s0_14():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.H(q[0]), cirq.X(q[1])]), cirq.Moment([cirq.CNOT(q[0], q[1])]), cirq.Moment([cirq.Y(q[2])]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) >= 1
    assert len(single_q) >= 1
    total_two = sum((len(t) for t in two_q))
    assert total_two == 1

def test_get_ops_as_timesteps_empty_s0_15():
    circuit = cirq.Circuit()
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_q == []
    assert single_q == []

def test_intermediate_measurement_custom_key_raises_s0_16():
    q = cirq.LineQubit.range(3)
    r = RouteCQC(_line_graph(3))
    circuit = cirq.Circuit(cirq.measure(*q, key='custom_key'), cirq.H(q[0]))
    with pytest.raises(ValueError, match='custom key'):
        r.route_circuit(circuit)

def test_graph_eq_different_construction_order_s0_17():
    g1 = nx.Graph()
    g1.add_edge(0, 1)
    g1.add_edge(1, 2)
    g2 = nx.Graph()
    g2.add_edge(2, 1)
    g2.add_edge(1, 0)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    assert r1 == r2

# === Segment 1 ===
import pytest
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_graph_s1(n: int) -> nx.Graph:
    """Linear device graph: 0 -- 1 -- 2 -- ... -- (n-1)."""
    g = nx.Graph()
    g.add_edges_from(((i, i + 1) for i in range(n - 1)))
    return g

def _star_graph_s1(n: int) -> nx.Graph:
    """Star device graph: 0 is the centre connected to 1..n-1."""
    g = nx.Graph()
    g.add_edges_from(((0, i) for i in range(1, n)))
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

def _directed_unequal_s1(n: int) -> nx.DiGraph:
    """Directed graph where only forward edges exist (0->1->2->...)."""
    g = nx.DiGraph()
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def device_graph_node(q):
    """Helper to get the integer node for a qubit in the device graph."""
    if isinstance(q, cirq.LineQubit):
        return q.x
    return int(str(q).split('_')[-1]) if '_' in str(q) else int(str(q))

def test_call_empty_circuit_s1_1():
    """__call__ on an empty circuit should return an empty circuit."""
    device = _line_graph_s1(3)
    circuit = cirq.Circuit()
    router = RouteCQC(device)
    result = router(circuit)
    assert isinstance(result, cirq.AbstractCircuit)
    assert len(result) == 0

def test_route_circuit_empty_circuit_s1_2():
    """route_circuit on empty circuit returns empty circuit and mappings."""
    device = _line_graph_s1(3)
    circuit = cirq.Circuit()
    router = RouteCQC(device)
    routed_circuit, log2phys, phys2log = router.route_circuit(circuit)
    assert len(routed_circuit) == 0
    assert isinstance(log2phys, dict)
    assert isinstance(phys2log, dict)

def test_disjoint_nc2_combinations_empty_s1_3():
    """Test _disjoint_nc2_combinations with empty list."""
    result = _disjoint_nc2_combinations([])
    assert result == []

def test_disjoint_nc2_combinations_two_disjoint_s1_4():
    """Test _disjoint_nc2_combinations with two disjoint pairs."""
    result = _disjoint_nc2_combinations([(0, 1), (2, 3)])
    assert isinstance(result, list)
    assert len(result) >= 1

def test_disjoint_nc2_combinations_overlapping_s1_5():
    """Test _disjoint_nc2_combinations with overlapping pairs."""
    result = _disjoint_nc2_combinations([(0, 1), (1, 2)])
    assert isinstance(result, list)
    assert isinstance(result, list)

# === Segment 2 ===
import pytest
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_graph_s2(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_edges_from(((i, i + 1) for i in range(n - 1)))
    return g

def _star_graph_s2(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_edges_from(((0, i) for i in range(1, n)))
    return g

def _complete_graph_s2(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_edges_from(nx.complete_graph(n).edges())
    return g

def _directed_line_s2(n: int) -> nx.DiGraph:
    g = nx.DiGraph()
    for i in range(n - 1):
        g.add_edge(i, i + 1)
        g.add_edge(i + 1, i)
    return g

def _directed_unequal_s2(n: int) -> nx.DiGraph:
    g = nx.DiGraph()
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def test_disjoint_nc2_combinations_empty_s2_1():
    result = _disjoint_nc2_combinations([])
    assert result == []

def test_disjoint_nc2_combinations_overlapping_pairs_s2_2():
    result = _disjoint_nc2_combinations([(0, 1), (0, 2)])
    for combo in result:
        qubits_used = []
        for pair in combo:
            qubits_used.extend(pair)
        assert len(qubits_used) == len(set(qubits_used))

def test_route_circuit_empty_circuit_s2_3():
    """Line 211: empty circuit early return path."""
    g = _line_graph_s2(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit()
    result, fwd, rev = router.route_circuit(circuit)
    assert isinstance(result, cirq.Circuit)
    assert len(result) == 0
    assert fwd == {}
    assert rev == {}

def test_replace_swaps_undirected_no_decomposition_s2_4():
    """Undirected graph: SWAP should remain unchanged (bidirectional)."""
    g = _line_graph_s2(3)
    router = RouteCQC(g)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.SWAP(q0, q1)])
    swap_op = cirq.SWAP(q0, q1)
    routing_swaps = {swap_op}
    result = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
    assert isinstance(result, cirq.AbstractCircuit)

def test_replace_swaps_op_not_in_routing_swaps_s2_5():
    """Line 328-329: op not in routing_swaps should be returned as-is."""
    g = _directed_unequal_s2(3)
    router = RouteCQC(g)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.CNOT(q0, q1)])
    routing_swaps = set()
    result = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
    assert len(result) == len(circuit)

def test_call_empty_circuit_s2_6():
    """__call__ on empty circuit."""
    g = _line_graph_s2(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit()
    result = router(circuit)
    assert isinstance(result, cirq.AbstractCircuit)
    assert len(result) == 0

def test_route_circuit_device_graph_is_stored_s2_7():
    """Verify device_graph is stored correctly."""
    g = _line_graph_s2(4)
    router = RouteCQC(g)
    assert router.device_graph is g
    assert list(router.device_graph.nodes) == [0, 1, 2, 3]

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
        g.add_edge(i + 1, i)
    return g

def test_qsc_noobs_r1_disjoint_empty_s3_1():
    """Empty input returns empty list."""
    assert _disjoint_nc2_combinations([]) == []

def test_qsc_noobs_r1_disjoint_single_s3_2():
    """Single pair cannot form a combination of 2."""
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_qsc_noobs_r1_disjoint_all_disjoint_s3_3():
    """Two pairs sharing no qubits should produce one combination."""
    pairs = [(0, 1), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 1
    assert result[0] == ((0, 1), (2, 3))

def test_qsc_noobs_r1_disjoint_overlapping_s3_4():
    """Pairs sharing a qubit should be excluded."""
    pairs = [(0, 1), (1, 2), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 1
    assert result[0] == ((0, 1), (2, 3))

def test_qsc_noobs_r1_disjoint_three_pairs_s3_5():
    """Three pairs on 6 qubits: C(3,2)=3 combos, all disjoint."""
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    expected = {frozenset({frozenset({0, 1}), frozenset({2, 3})}), frozenset({frozenset({0, 1}), frozenset({4, 5})}), frozenset({frozenset({2, 3}), frozenset({4, 5})})}
    for combo in result:
        fs = frozenset({frozenset(combo[0]), frozenset(combo[1])})
        assert fs in expected

def test_qsc_noobs_r1_disjoint_mixed_overlap_s3_6():
    """Mix of overlapping and disjoint pairs."""
    pairs = [(0, 1), (0, 2), (3, 4)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 2
    combos_set = {frozenset({frozenset(p[0]), frozenset(p[1])}) for p in result}
    assert frozenset({frozenset({0, 1}), frozenset({3, 4})}) in combos_set
    assert frozenset({frozenset({0, 2}), frozenset({3, 4})}) in combos_set

def test_qsc_noobs_r1_eq_same_graph_s3_7():
    """Two RouteCQC instances with the same graph are equal."""
    g = _line_graph_s3(3)
    r1 = RouteCQC(g)
    r2 = RouteCQC(g)
    assert r1 == r2

def test_qsc_noobs_r1_eq_different_graph_s3_8():
    """Two RouteCQC instances with different graphs are not equal."""
    g1 = _line_graph_s3(3)
    g2 = _line_graph_s3(4)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    assert r1 != r2

def test_qsc_noobs_r1_repr_contains_class_s3_9():
    """repr should contain 'cirq.RouteCQC'."""
    g = _line_graph_s3(3)
    r = RouteCQC(g)
    assert 'cirq.RouteCQC' in repr(r)

def test_qsc_noobs_r1_route_rejects_three_qubit_gate_s3_10():
    """Circuit with a 3-qubit gate should raise ValueError."""
    g = _line_graph_s3(3)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CCX(*q))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        r.route_circuit(circuit)

def test_qsc_noobs_r1_timesteps_empty_s3_11():
    """Empty circuit should return empty lists."""
    circuit = cirq.Circuit()
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_q == []
    assert single_q == []

def test_qsc_noobs_r1_timesteps_two_qubit_s3_12():
    """Two-qubit gates should appear in two_qubit_ops."""
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CX(q[0], q[1]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) >= 1
    all_two = [op for ts in two_q for op in ts]
    assert len(all_two) == 1
    assert cirq.num_qubits(all_two[0]) == 2

def test_qsc_noobs_r1_timesteps_mixed_s3_13():
    """Mixed single and two-qubit gates should be separated correctly."""
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.H(q[0]), cirq.CX(q[0], q[1]), cirq.T(q[2])])
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    all_two = [op for ts in two_q for op in ts]
    all_single = [op for ts in single_q for op in ts]
    assert len(all_two) == 1
    assert len(all_single) == 2

def test_qsc_noobs_r1_directional_decomposition_no_swaps_s3_14():
    """If routing_swaps is empty, circuit should be unchanged."""
    g = _directed_line_graph(3)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.H(q[0]))
    result = r._replace_swaps_with_directional_decomposition(circuit, set())
    assert len(result) == len(circuit)

def test_qsc_noobs_r1_choose_optimal_swap_single_candidate_s3_15():
    """With a single candidate, should return it directly."""
    g = _line_graph_s3(4)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CX(q[0], q[3]))
    initial_mapper = line_initial_mapper.LineInitialMapper(g)
    initial_mapping = initial_mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_q_ops_ints = [[(0, 3)]]
    sigma = [((0, 1),)]
    result = RouteCQC._choose_optimal_swap(mm, two_q_ops_ints, 0, lookahead_radius=8, sigma=sigma)
    assert result == ((0, 1),)

def test_qsc_noobs_r1_choose_optimal_swap_empty_sigma_s3_16():
    """With empty sigma, should raise IndexError or return None."""
    g = _line_graph_s3(4)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CX(q[0], q[3]))
    initial_mapper = line_initial_mapper.LineInitialMapper(g)
    initial_mapping = initial_mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_q_ops_ints = [[(0, 3)]]
    sigma = []
    with pytest.raises((IndexError, TypeError)):
        RouteCQC._choose_optimal_swap(mm, two_q_ops_ints, 0, lookahead_radius=8, sigma=sigma)

# === Segment 4 ===
import pytest
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing import mapping_manager, line_initial_mapper

def test_qsc_noobs_r2_route_circuit_raises_on_3qubit_gate_s4_1():
    """Verify ValueError for 3+ qubit gates."""
    graph = nx.Graph()
    graph.add_edge(0, 1)
    graph.add_edge(1, 2)
    router = RouteCQC(graph)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.TOFFOLI(q0, q1, q2)])
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(circuit)
