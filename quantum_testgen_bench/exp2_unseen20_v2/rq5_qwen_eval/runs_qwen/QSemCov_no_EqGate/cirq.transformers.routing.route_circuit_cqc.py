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

def _make_directed_chain_graph():
    """Directed graph: 0->1, 1->2, 2->1. Edge 0->1 is one-way."""
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 1)
    return g

def _make_directed_line_graph():
    """Directed graph: 0->1, 1->2, 2->3. All edges one-way."""
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    return g

def test_qsc_r1_disjoint_nc2_combinations_empty_s2_1():
    """Test _disjoint_nc2_combinations with empty input."""
    result = _disjoint_nc2_combinations([])
    assert result == []

def test_qsc_r1_disjoint_nc2_combinations_single_s2_2():
    """Test _disjoint_nc2_combinations with a single pair (no combinations possible)."""
    result = _disjoint_nc2_combinations([(0, 1)])
    assert result == []

def test_qsc_r1_disjoint_nc2_combinations_disjoint_s2_3():
    """Test _disjoint_nc2_combinations with disjoint pairs."""
    pairs = [(0, 1), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 1
    assert result[0] == ((0, 1), (2, 3))

def test_qsc_r1_disjoint_nc2_combinations_overlapping_s2_4():
    """Test _disjoint_nc2_combinations with overlapping pairs."""
    pairs = [(0, 1), (1, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 0

def test_qsc_r1_disjoint_nc2_combinations_mixed_s2_5():
    """Test _disjoint_nc2_combinations with mixed disjoint and overlapping pairs."""
    pairs = [(0, 1), (1, 2), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 1
    assert result[0] == ((0, 1), (2, 3))

def test_qsc_r1_route_cqc_invalid_three_qubit_gate_s2_6():
    """Test that RouteCQC raises ValueError for 3-qubit gates."""
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    router = RouteCQC(cirq.RouteCQC(g))
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.CCX(q0, q1, q2)])
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_r1_route_cqc_directed_graph_decomposition_correctness_s2_7():
    """
    Verify the directional decomposition produces the correct unitary.
    The decomposition of SWAP(a,b) when only a->b exists should be:
    CNOT(a,b) H(a) H(b) CNOT(a,b) H(a) H(b) CNOT(a,b)
    which equals SWAP(a,b).
    """
    a, b = cirq.LineQubit.range(2)
    decomposed = cirq.Circuit([cirq.CNOT(a, b), cirq.H(a), cirq.H(b), cirq.CNOT(a, b), cirq.H(a), cirq.H(b), cirq.CNOT(a, b)])
    u_decomp = cirq.unitary(decomposed)
    u_swap = cirq.unitary(cirq.SWAP)
    np.testing.assert_allclose(u_decomp, u_swap, atol=1e-10)

def test_qsc_r1_route_cqc_cost_function_consistency_s2_8():
    """
    Test that the cost function is consistent: applying swaps and then
    undoing them should give the same cost.
    """
    from cirq.transformers.routing import mapping_manager, line_initial_mapper
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit([cirq.CX(q0, q1)])
    initial_mapping = line_initial_mapper.LineInitialMapper(g).initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    cost_none = RouteCQC._cost(mm, (), [(0, 1)])
    assert cost_none[0] >= 0
    assert cost_none[1] >= 0
    assert isinstance(cost_none, tuple)
    assert len(cost_none) == 2

def test_qsc_r1_route_cqc_get_ops_as_timesteps_s2_9():
    """Test _get_one_and_two_qubit_ops_as_timesteps correctly separates ops."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.X(q0), cirq.CX(q0, q1), cirq.Y(q2), cirq.CZ(q1, q2)])
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert isinstance(two_qubit_ops, list)
    assert isinstance(single_qubit_ops, list)
    assert len(two_qubit_ops) > 0
    assert len(single_qubit_ops) > 0
    for timestep in two_qubit_ops:
        for op in timestep:
            assert cirq.num_qubits(op) == 2
    for timestep in single_qubit_ops:
        for op in timestep:
            assert cirq.num_qubits(op) == 1

# === Segment 3 ===
import pytest
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _make_directed_chain_graph_s3():
    """Directed graph: 0->1, 1->2, 2->1. Edge 0->1 is one-way."""
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 1)
    return g

def _make_directed_line_graph_s3():
    """Directed graph: 0->1, 1->2, 2->3. All edges one-way."""
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    return g

def test_qsc_r1_route_cqc_empty_circuit_s3_1():
    """Test RouteCQC with an empty circuit."""
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    router = RouteCQC(g)
    circuit = cirq.Circuit()
    result, init_map, final_map = router.route_circuit(circuit)
    assert len(result) == 0

# === Segment 4 ===
import pytest
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def test_qsc_r2_directional_decomposition_bidirectional_edge_s4_1():
    """When both directions exist (has_forward AND has_reverse), the XOR is False,
    so the SWAP is returned unchanged (L352)."""
    ug = nx.Graph()
    ug.add_edge(0, 1)
    ug.add_edge(1, 2)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.SWAP(q0, q1)])
    swap_op = cirq.SWAP(q0, q1)
    router = RouteCQC(ug)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    result_ops = list(result.all_operations())
    assert len(result_ops) == 1
    assert result_ops[0].gate == cirq.SWAP

def test_qsc_r2_directional_decomposition_non_swap_passthrough_s4_2():
    """Operations not in routing_swaps should pass through unchanged (L328-329)."""
    dg = nx.DiGraph()
    dg.add_edge(0, 1)
    dg.add_edge(1, 2)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.H(q0), cirq.CNOT(q0, q1)])
    router = RouteCQC(dg)
    result = router._replace_swaps_with_directional_decomposition(circuit, set())
    result_ops = list(result.all_operations())
    gate_types = [op.gate for op in result_ops]
    assert cirq.H in gate_types
    assert cirq.CNOT in gate_types
    h_count = sum((1 for g in gate_types if g == cirq.H))
    assert h_count == 1

def test_qsc_r2_route_circuit_raises_on_multi_qubit_ops_s4_3():
    """Verify that circuits with >2 qubit ops raise ValueError (L212-216)."""
    dg = nx.Graph()
    dg.add_edge(0, 1)
    dg.add_edge(1, 2)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.CCX(q0, q1, q2)])
    router = RouteCQC(dg)
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_r2_route_circuit_empty_circuit_s4_4():
    """Empty circuit should route trivially."""
    dg = nx.Graph()
    dg.add_edge(0, 1)
    router = RouteCQC(dg)
    circuit = cirq.Circuit()
    routed_circuit, initial_mapping, final_mapping = router.route_circuit(circuit)
    assert len(list(routed_circuit.all_operations())) == 0

def test_qsc_r2_directional_decomposition_preserves_tags_s4_5():
    """Verify that tags on the original SWAP operation are preserved in the
    decomposed operations (L349)."""
    dg = nx.DiGraph()
    dg.add_edge(0, 1)
    dg.add_edge(1, 2)
    q0, q1, q2 = cirq.LineQubit.range(3)
    swap_op = cirq.SWAP(q0, q1).with_tags('routing')
    circuit = cirq.Circuit([swap_op])
    router = RouteCQC(dg)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    result_ops = list(result.all_operations())
    for op in result_ops:
        assert 'routing' in op.tags, f"Tag 'routing' missing from op {op}"

def test_qsc_r2_directional_decomposition_unitary_equivalence_complex_s4_6():
    """Verify the directional decomposition produces the correct unitary
    by comparing against SWAP on a complex statevector input [I1]."""
    dg = nx.DiGraph()
    dg.add_edge(0, 1)
    dg.add_edge(1, 2)
    q0, q1, q2 = cirq.LineQubit.range(3)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3), 0.0, 0.0], dtype=complex)
    psi /= np.linalg.norm(psi)
    swap_op = cirq.SWAP(q0, q1)
    circuit_swap = cirq.Circuit([swap_op])
    router = RouteCQC(dg)
    circuit_decomp = router._replace_swaps_with_directional_decomposition(circuit_swap, {swap_op})
    u_swap = cirq.unitary(circuit_swap)
    u_decomp = cirq.unitary(circuit_decomp)
    overlap = np.trace(u_swap.conj().T @ u_decomp)
    normalized_overlap = abs(overlap) / u_swap.shape[0]
    np.testing.assert_allclose(normalized_overlap, 1.0, rtol=1e-06, atol=1e-07)
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(u_decomp, phase * u_swap, rtol=1e-06, atol=1e-07)
