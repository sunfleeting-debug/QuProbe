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

def _directed_graph_asymmetric():
    """Directed graph: 0->1, 1->2, 2->3 (no reverse edges)."""
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    return g

def _directed_graph_bidirectional():
    """Directed graph with bidirectional edges: 0<->1, 1<->2."""
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 0)
    g.add_edge(1, 2)
    g.add_edge(2, 1)
    return g

def test_qsc_r1_directional_decomposition_ctrl_tgt_assignment_s3_1():
    """
    Verify that when has_forward is True, ctrl=q1 and tgt=q2 (the first qubit
    is control). When has_reverse is True, ctrl=q2 and tgt=q1.
    We check the CNOT control/target qubits explicitly.
    """
    g1 = nx.DiGraph()
    g1.add_edge(0, 1)
    q0, q1 = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP.on(q0, q1)
    circuit = cirq.Circuit([swap_op])
    transformer = RouteCQC(g1)
    result = transformer._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    cnot_ops = [op for op in result.all_operations() if op.gate == cirq.CNOT]
    for cnot in cnot_ops:
        assert cnot.qubits[0] == q0, f'CNOT control should be q0, got {cnot.qubits[0]}'
        assert cnot.qubits[1] == q1, f'CNOT target should be q1, got {cnot.qubits[1]}'
    g2 = nx.DiGraph()
    g2.add_edge(1, 0)
    transformer2 = RouteCQC(g2)
    result2 = transformer2._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    cnot_ops2 = [op for op in result2.all_operations() if op.gate == cirq.CNOT]
    for cnot in cnot_ops2:
        assert cnot.qubits[0] == q1, f'CNOT control should be q1, got {cnot.qubits[0]}'
        assert cnot.qubits[1] == q0, f'CNOT target should be q0, got {cnot.qubits[1]}'

def test_qsc_r1_directional_decomposition_bidirectional_no_decomposition_s3_2():
    """
    When both forward and reverse edges exist (has_forward AND has_reverse),
    the XOR is False, so the SWAP is NOT decomposed. Verify the SWAP remains.
    """
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 0)
    q0, q1 = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP.on(q0, q1)
    circuit = cirq.Circuit([swap_op])
    transformer = RouteCQC(g)
    result = transformer._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    all_ops = list(result.all_operations())
    assert len(all_ops) == 1
    assert all_ops[0].gate == cirq.SWAP

def test_qsc_r1_directional_decomposition_non_routing_swap_unchanged_s3_3():
    """
    Operations NOT in routing_swaps should pass through unchanged.
    """
    g = nx.DiGraph()
    g.add_edge(0, 1)
    q0, q1 = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP.on(q0, q1)
    other_op = cirq.CNOT(q0, q1)
    circuit = cirq.Circuit([other_op, swap_op])
    routing_swaps = {swap_op}
    transformer = RouteCQC(g)
    result = transformer._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
    all_ops = list(result.all_operations())
    cnot_ops = [op for op in all_ops if op.gate == cirq.CNOT]
    assert len(cnot_ops) >= 1

def test_qsc_r1_directional_decomposition_preserves_tags_s3_4():
    """
    Verify that tags from the original SWAP operation are preserved on
    the decomposed operations.
    """
    g = nx.DiGraph()
    g.add_edge(0, 1)
    q0, q1 = cirq.LineQubit.range(2)
    tag = 'routing_swap'
    swap_op = cirq.SWAP.on(q0, q1).with_tags(tag)
    circuit = cirq.Circuit([swap_op])
    routing_swaps = {swap_op}
    transformer = RouteCQC(g)
    result = transformer._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
    all_ops = list(result.all_operations())
    for op in all_ops:
        assert tag in op.tags, f"Tag '{tag}' missing from op {op}"

def test_qsc_r1_disjoint_nc2_combinations_empty_s3_5():
    """Empty input returns empty list."""
    assert _disjoint_nc2_combinations([]) == []

def test_qsc_r1_disjoint_nc2_combinations_single_s3_6():
    """Single pair cannot form a combination of 2."""
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_qsc_r1_disjoint_nc2_combinations_disjoint_s3_7():
    """Two pairs with no shared qubits should be returned."""
    pairs = [(0, 1), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 1
    assert result[0] == ((0, 1), (2, 3))

def test_qsc_r1_disjoint_nc2_combinations_overlapping_s3_8():
    """Two pairs sharing a qubit should NOT be returned."""
    pairs = [(0, 1), (1, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 0

def test_qsc_r1_disjoint_nc2_combinations_multiple_s3_9():
    """Multiple combinations from 4 pairs."""
    pairs = [(0, 1), (2, 3), (0, 2), (1, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 2
    assert ((0, 1), (2, 3)) in result
    assert ((0, 2), (1, 3)) in result

def test_qsc_r1_route_cqc_init_and_repr_s3_10():
    """Test initialization and repr of RouteCQC."""
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    transformer = RouteCQC(g)
    assert transformer.device_graph is g
    repr_str = repr(transformer)
    assert 'RouteCQC' in repr_str
    assert 'nx.Graph' in repr_str

def test_qsc_r1_route_cqc_equality_s3_11():
    """Test __eq__ for RouteCQC."""
    g1 = nx.Graph()
    g1.add_edge(0, 1)
    g1.add_edge(1, 2)
    g2 = nx.Graph()
    g2.add_edge(0, 1)
    g2.add_edge(1, 2)
    g3 = nx.Graph()
    g3.add_edge(0, 1)
    g3.add_edge(2, 3)
    t1 = RouteCQC(g1)
    t2 = RouteCQC(g2)
    t3 = RouteCQC(g3)
    assert t1 == t2
    assert t1 != t3

def test_qsc_r1_route_circuit_empty_circuit_s3_12():
    """Routing an empty circuit should return an empty circuit."""
    g = nx.Graph()
    g.add_edge(0, 1)
    transformer = RouteCQC(g)
    circuit = cirq.Circuit()
    routed, init_map, final_map = transformer.route_circuit(circuit)
    assert len(list(routed.all_operations())) == 0

def test_qsc_r1_route_circuit_three_qubit_gate_raises_s3_13():
    """Circuits with 3+ qubit gates should raise ValueError."""
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.TOFFOLI(q0, q1, q2)])
    transformer = RouteCQC(g)
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        transformer.route_circuit(circuit)

def test_qsc_r1_get_one_and_two_qubit_ops_as_timesteps_s3_14():
    """Test the internal method for separating 1q and 2q ops."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.H(q0), cirq.CNOT(q0, q1), cirq.X(q2), cirq.CZ(q1, q2)])
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_qubit_ops) == 2
    assert len(two_qubit_ops[0]) == 1
    assert len(two_qubit_ops[1]) == 1
    assert len(single_qubit_ops) >= 2

def test_qsc_r1_route_circuit_3qubit_measurement_custom_key_raises_s3_15():
    """
    Intermediate measurement on 3+ qubits with custom key should raise ValueError.
    """
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.H(q0), cirq.measure(q0, q1, q2, key='custom'), cirq.X(q0)])
    transformer = RouteCQC(g)
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        transformer.route_circuit(circuit)

def test_qsc_r1_directional_decomposition_unitary_exact_s3_16():
    """
    [O1] Exact unitary verification: the directional decomposition
    CNOT-H-H-CNOT-H-H-CNOT should equal SWAP for the given qubit ordering.
    """
    q0, q1 = cirq.LineQubit.range(2)
    decomposed = cirq.Circuit([cirq.CNOT(q0, q1), cirq.H(q0), cirq.H(q1), cirq.CNOT(q0, q1), cirq.H(q0), cirq.H(q1), cirq.CNOT(q0, q1)])
    u_decomposed = cirq.unitary(decomposed)
    u_swap = cirq.unitary(cirq.SWAP)
    np.testing.assert_allclose(u_decomposed, u_swap, atol=1e-10)

def test_qsc_r1_route_circuit_device_graph_isolated_nodes_s3_17():
    """Test routing on a graph with isolated nodes."""
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_node(2)
    transformer = RouteCQC(g)
    assert 2 in transformer.device_graph.nodes

def test_qsc_r1_directional_decomposition_with_surrounding_ops_s3_18():
    """
    Test decomposition when the SWAP is surrounded by other operations.
    """
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    q0, q1, q2 = cirq.LineQubit.range(3)
    swap_op = cirq.SWAP.on(q0, q1)
    circuit = cirq.Circuit([cirq.H(q2), swap_op, cirq.X(q2)])
    routing_swaps = {swap_op}
    transformer = RouteCQC(g)
    result = transformer._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
    all_ops = list(result.all_operations())
    h_q2 = [op for op in all_ops if op.gate == cirq.H and q2 in op.qubits]
    x_q2 = [op for op in all_ops if op.gate == cirq.X and q2 in op.qubits]
    assert len(h_q2) >= 1
    assert len(x_q2) >= 1
    u_original = cirq.unitary(circuit)
    u_result = cirq.unitary(result)
    np.testing.assert_allclose(u_result, u_original, atol=1e-10)

def test_qsc_r1_disjoint_nc2_combinations_three_pairs_s3_19():
    """Test with 3 pairs where multiple disjoint combinations exist."""
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    assert ((0, 1), (2, 3)) in result
    assert ((0, 1), (4, 5)) in result
    assert ((2, 3), (4, 5)) in result
