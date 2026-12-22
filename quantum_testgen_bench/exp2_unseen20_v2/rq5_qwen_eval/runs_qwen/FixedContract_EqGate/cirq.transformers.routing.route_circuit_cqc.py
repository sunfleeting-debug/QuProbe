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

def test_fceg_r1_disjoint_nc2_empty_s2_1():
    """Empty input returns empty list."""
    result = _disjoint_nc2_combinations([])
    assert result == []

def test_fceg_r1_disjoint_nc2_all_disjoint_s2_2():
    """All pairs act on disjoint qubits → all combinations returned."""
    pairs = [(0, 1), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3))]

def test_fceg_r1_disjoint_nc2_all_overlapping_s2_3():
    """All pairs share a qubit → no disjoint combinations."""
    pairs = [(0, 1), (0, 2), (0, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == []

def test_fceg_r1_disjoint_nc2_mixed_s2_4():
    """Mix of disjoint and overlapping pairs."""
    pairs = [(0, 1), (2, 3), (0, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3))]

def test_fceg_r1_disjoint_nc2_three_disjoint_s2_5():
    """Three mutually disjoint pairs yield C(3,2)=3 combinations."""
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    for a, b in result:
        assert set(a).isdisjoint(b)

def test_fceg_r1_route_raises_on_three_qubit_gate_s2_6():
    """Routing a circuit with 3-qubit gates raises ValueError."""
    g = nx.Graph({0: {1: {}}, 1: {0: {}, 2: {}}, 2: {1: {}}})
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.CCX(q[0], q[1], q[2])])
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(circuit)

def test_fceg_r1_eq_operator_s2_7():
    """RouteCQC equality is based on device graph equality."""
    g1 = nx.Graph({0: {1: {}}, 1: {0: {}, 2: {}}, 2: {1: {}}})
    g2 = nx.Graph({0: {1: {}}, 1: {0: {}, 2: {}}, 2: {1: {}}})
    g3 = nx.Graph({0: {1: {}}, 1: {0: {}}})
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    r3 = RouteCQC(g3)
    assert r1 == r2
    assert r1 != r3

def test_fceg_r1_repr_s2_8():
    """__repr__ returns expected string format."""
    g = nx.Graph({0: {1: {}}, 1: {0: {}}})
    router = RouteCQC(g)
    r = repr(router)
    assert 'cirq.RouteCQC' in r
    assert 'nx.Graph' in r

# === Segment 3 ===
import pytest
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def test_fceg_r2_disjoint_nc2_empty_and_single_s3_1():
    """Boundary: empty list and single-element list produce no combinations."""
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_fceg_r2_disjoint_nc2_shared_vs_disjoint_s3_2():
    """Pairs sharing a qubit are excluded; disjoint pairs are included."""
    pairs = [(0, 1), (0, 2), (1, 2), (3, 4)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    for a, b in result:
        assert set(a).isdisjoint(b)
    assert ((0, 1), (3, 4)) in result
    assert ((0, 2), (3, 4)) in result
    assert ((1, 2), (3, 4)) in result

def test_fceg_r2_disjoint_nc2_all_share_qubit_s3_3():
    """All pairs share qubit 0 -> no disjoint combinations."""
    pairs = [(0, 1), (0, 2), (0, 3)]
    assert _disjoint_nc2_combinations(pairs) == []

def test_fceg_r2_route_circuit_raises_on_three_qubit_gate_s3_4():
    """Circuit with 3-qubit gate raises ValueError."""
    g = nx.Graph({0: {1: {}}, 1: {0: {}, 2: {}}, 2: {1: {}}})
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(circuit)

def test_fceg_r2_eq_operator_s3_5():
    """RouteCQC equality is based on device graph equality."""
    g1 = nx.Graph({0: {1: {}}, 1: {0: {}, 2: {}}, 2: {1: {}}})
    g2 = nx.Graph({0: {1: {}}, 1: {0: {}, 2: {}}, 2: {1: {}}})
    g3 = nx.Graph({0: {1: {}}, 1: {0: {}}})
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    r3 = RouteCQC(g3)
    assert r1 == r2
    assert r1 != r3

def test_fceg_r2_repr_s3_6():
    """__repr__ returns expected string format."""
    g = nx.Graph({0: {1: {}}, 1: {0: {}}})
    router = RouteCQC(g)
    r = repr(router)
    assert r.startswith('cirq.RouteCQC(nx.Graph(')
    assert '})' in r
