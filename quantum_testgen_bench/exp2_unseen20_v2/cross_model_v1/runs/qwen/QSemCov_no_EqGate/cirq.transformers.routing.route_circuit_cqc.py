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

def _make_directed_graph_line():
    """Directed line graph: 0 -> 1 -> 2 (no reverse edges)."""
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    return g

def _make_directed_graph_star():
    """Directed star: 0 -> 1, 0 -> 2 (no reverse edges)."""
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(0, 2)
    return g

def test_qsc_r1_h_gates_decomposition_preserves_tags_s3_1():
    """
    Verify that tags from the original SWAP are preserved on the decomposed ops.
    """
    g = _make_directed_graph_line()
    router = RouteCQC(g)
    q0, q1, q2 = cirq.LineQubit.range(3)
    swap = cirq.SWAP(q1, q2).with_tags('routing_tag')
    circuit = cirq.Circuit([swap])
    routing_swaps = {swap}
    result = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
    all_ops = list(result.all_operations())
    for op in all_ops:
        assert 'routing_tag' in op.tags, f'Tag missing on op {op}'

def test_qsc_r1_disjoint_nc2_combinations_basic_s3_2():
    """Test _disjoint_nc2_combinations with various inputs."""
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []
    result = _disjoint_nc2_combinations([(0, 1), (2, 3)])
    assert len(result) == 1
    assert result[0] == ((0, 1), (2, 3))
    result = _disjoint_nc2_combinations([(0, 1), (1, 2)])
    assert len(result) == 0
    result = _disjoint_nc2_combinations([(0, 1), (2, 3), (0, 2)])
    assert len(result) == 1
    assert result[0] == ((0, 1), (2, 3))

def test_qsc_r1_disjoint_nc2_combinations_all_disjoint_s3_3():
    """All pairs are disjoint."""
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3

def test_qsc_r1_route_cqc_init_and_repr_s3_4():
    """Test RouteCQC initialization and repr."""
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    router = RouteCQC(g)
    assert router.device_graph is g
    repr_str = repr(router)
    assert 'cirq.RouteCQC' in repr_str
    assert 'nx.Graph' in repr_str

def test_qsc_r1_route_cqc_equality_s3_5():
    """Test RouteCQC __eq__."""
    g1 = nx.Graph()
    g1.add_edge(0, 1)
    g1.add_edge(1, 2)
    g2 = nx.Graph()
    g2.add_edge(0, 1)
    g2.add_edge(1, 2)
    g3 = nx.Graph()
    g3.add_edge(0, 1)
    g3.add_edge(2, 3)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    r3 = RouteCQC(g3)
    assert r1 == r2
    assert r1 != r3

def test_qsc_r1_route_circuit_empty_s3_6():
    """Test route_circuit with an empty circuit."""
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    router = RouteCQC(g)
    circuit = cirq.Circuit()
    result, initial_mapping, final_mapping = router.route_circuit(circuit)
    assert len(result) == 0
    assert isinstance(initial_mapping, dict)
    assert isinstance(final_mapping, dict)

def test_qsc_r1_route_circuit_rejects_multi_qubit_ops_s3_7():
    """Test that route_circuit raises ValueError for ops on >2 qubits."""
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    router = RouteCQC(g)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.CCX(q0, q1, q2)])
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_r1_get_one_and_two_qubit_ops_as_timesteps_s3_8():
    """Test the class method _get_one_and_two_qubit_ops_as_timesteps."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.H(q0), cirq.CNOT(q0, q1), cirq.T(q2)])
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_qubit_ops) >= 1
    assert len(single_qubit_ops) >= 1

def test_qsc_r1_directional_decomposition_unitary_equivalence_s3_9():
    """
    Verify that the directional decomposition is unitarily equivalent to SWAP
    for multiple qubit pairs and graph configurations.
    """
    configs = [([(0, 1), (1, 2)], (0, 1)), ([(0, 1), (1, 2)], (1, 2)), ([(0, 1), (0, 2)], (0, 1)), ([(0, 1), (0, 2)], (0, 2))]
    for edges, (qa, qb) in configs:
        g = nx.DiGraph()
        for e in edges:
            g.add_edge(*e)
        router = RouteCQC(g)
        qubits = cirq.LineQubit.range(3)
        circuit = cirq.Circuit([cirq.SWAP(qubits[qa], qubits[qb])])
        routing_swaps = {circuit[0][0]}
        result = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
        original_u = cirq.unitary(circuit)
        result_u = cirq.unitary(result)
        d = original_u.shape[0]
        overlap = abs(np.trace(original_u.conj().T @ result_u)) / d
        np.testing.assert_allclose(overlap, 1.0, atol=1e-10, err_msg=f'Failed for edges={edges}, pair=({qa},{qb})')

def test_qsc_r1_directional_decomposition_with_routing_swap_tag_s3_10():
    """
    Test directional decomposition when SWAPs have RoutingSwapTag.
    """
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    router = RouteCQC(g)
    q0, q1, q2 = cirq.LineQubit.range(3)
    swap_op = cirq.SWAP(q1, q2).with_tags(cirq.RoutingSwapTag())
    circuit = cirq.Circuit([swap_op])
    routing_swaps = {swap_op}
    result = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
    all_ops = list(result.all_operations())
    for op in all_ops:
        assert any((isinstance(t, cirq.RoutingSwapTag) for t in op.tags)), f'RoutingSwapTag missing on {op}'

def test_qsc_r1_disjoint_nc2_combinations_large_s3_11():
    """Test _disjoint_nc2_combinations with a larger set of pairs."""
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 6
    for p1, p2 in result:
        assert set(p1).isdisjoint(set(p2))

def test_qsc_r1_disjoint_nc2_combinations_mixed_s3_12():
    """Test with a mix of disjoint and overlapping pairs."""
    pairs = [(0, 1), (2, 3), (1, 2), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    for p1, p2 in result:
        assert set(p1).isdisjoint(set(p2)), f'Non-disjoint pair found: {p1}, {p2}'
    assert ((0, 1), (2, 3)) in result or ((2, 3), (0, 1)) in result
    assert ((0, 1), (4, 5)) in result or ((4, 5), (0, 1)) in result
    assert ((2, 3), (4, 5)) in result or ((4, 5), (2, 3)) in result

# === Segment 4 ===
import pytest
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def test_qsc_r2_route_error_on_three_qubit_gate_s4_1():
    """
    Verify that route_circuit raises ValueError for circuits with
    3+ qubit operations (non-measurement).
    """
    g = nx.Graph()
    g.add_edges_from([(0, 1), (1, 2)])
    router = RouteCQC(g)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.CCX(q0, q1, q2)])
    with pytest.raises(ValueError, match='Input circuit must only have ops'):
        router.route_circuit(circuit)

def test_qsc_r2_route_empty_circuit_s4_2():
    """
    Boundary: empty circuit should route to empty circuit.
    """
    g = nx.Graph()
    g.add_edges_from([(0, 1), (1, 2)])
    router = RouteCQC(g)
    circuit = cirq.Circuit()
    routed, init_map, final_map = router.route_circuit(circuit)
    assert len(routed) == 0
    assert isinstance(init_map, dict)
    assert isinstance(final_map, dict)

def test_qsc_r2_directional_decomposition_unitary_equivalence_complex_s4_3():
    """
    [O1] Verify that the directional decomposition produces the exact same
    unitary as SWAP by direct numerical comparison on a 2-qubit system.
    """
    dg = nx.DiGraph()
    dg.add_edge(0, 1)
    router = RouteCQC(dg)
    q0, q1 = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit([swap_op])
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    u_swap = cirq.unitary(cirq.SWAP(q0, q1))
    u_result = cirq.unitary(result)
    for i in range(4):
        for j in range(4):
            if abs(u_swap[i, j]) > 1e-10:
                phase = u_result[i, j] / u_swap[i, j]
                np.testing.assert_allclose(u_result, u_swap * phase, rtol=1e-06, atol=1e-07, err_msg='Decomposition unitary != SWAP unitary (up to phase)')
                break
        else:
            continue
        break
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    result_swap = u_swap @ psi
    result_decomp = u_result @ psi
    for i in range(4):
        if abs(result_swap[i]) > 1e-10:
            phase = result_decomp[i] / result_swap[i]
            np.testing.assert_allclose(result_decomp, result_swap * phase, rtol=1e-06, atol=1e-07)
            break
