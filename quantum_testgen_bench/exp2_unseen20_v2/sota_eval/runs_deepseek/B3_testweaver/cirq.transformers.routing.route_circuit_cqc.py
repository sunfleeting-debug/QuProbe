# === Segment 0 ===
import networkx as nx
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_cqc_init_stores_device_graph_s0_1():
    device_graph = nx.Graph()
    device_graph.add_edge(0, 1)
    device_graph.add_edge(1, 2)
    transformer = RouteCQC(device_graph)
    assert transformer.device_graph is device_graph

def test_route_cqc_init_with_directed_graph_s0_2():
    device_graph = nx.DiGraph()
    device_graph.add_edge(0, 1)
    device_graph.add_edge(1, 2)
    transformer = RouteCQC(device_graph)
    assert transformer.device_graph is device_graph
    assert transformer.device_graph.is_directed()

def test_route_cqc_init_with_empty_graph_s0_3():
    device_graph = nx.Graph()
    transformer = RouteCQC(device_graph)
    assert transformer.device_graph is device_graph
    assert len(transformer.device_graph.nodes) == 0

def test_route_cqc_init_with_single_node_graph_s0_4():
    device_graph = nx.Graph()
    device_graph.add_node(0)
    transformer = RouteCQC(device_graph)
    assert transformer.device_graph is device_graph
    assert list(transformer.device_graph.nodes) == [0]

def test_route_cqc_init_with_multigraph_s0_5():
    device_graph = nx.MultiGraph()
    device_graph.add_edge(0, 1)
    device_graph.add_edge(0, 1)
    transformer = RouteCQC(device_graph)
    assert transformer.device_graph is device_graph
    assert transformer.device_graph.number_of_edges(0, 1) == 2

def test_route_cqc_init_does_not_copy_graph_s0_6():
    device_graph = nx.Graph()
    device_graph.add_edge(0, 1)
    transformer = RouteCQC(device_graph)
    device_graph.add_edge(1, 2)
    assert transformer.device_graph is device_graph
    assert transformer.device_graph.has_edge(1, 2)

# === Segment 1 ===
import networkx as nx
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def _make_route_cqc(graph: nx.Graph) -> RouteCQC:
    """Construct a RouteCQC instance with the given device graph."""
    return RouteCQC(device_graph=graph)

def test_eq_same_graph_object_s1_1():
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    a = _make_route_cqc(g)
    b = _make_route_cqc(g)
    assert a == b

def test_eq_identical_graphs_s1_2():
    g1 = nx.Graph()
    g1.add_edges_from([(0, 1), (1, 2), (2, 3)])
    g2 = nx.Graph()
    g2.add_edges_from([(0, 1), (1, 2), (2, 3)])
    a = _make_route_cqc(g1)
    b = _make_route_cqc(g2)
    assert a == b

def test_eq_different_topology_s1_3():
    g1 = nx.Graph()
    g1.add_edges_from([(0, 1), (1, 2)])
    g2 = nx.Graph()
    g2.add_edges_from([(0, 1), (1, 2), (2, 3)])
    a = _make_route_cqc(g1)
    b = _make_route_cqc(g2)
    assert not a == b

def test_eq_different_node_count_s1_4():
    g1 = nx.Graph()
    g1.add_edge(0, 1)
    g2 = nx.Graph()
    g2.add_edge(0, 1)
    g2.add_node(2)
    a = _make_route_cqc(g1)
    b = _make_route_cqc(g2)
    assert not a == b

def test_eq_empty_graphs_s1_5():
    g1 = nx.Graph()
    g2 = nx.Graph()
    a = _make_route_cqc(g1)
    b = _make_route_cqc(g2)
    assert a == b

def test_eq_self_s1_6():
    g = nx.Graph()
    g.add_edge(0, 1)
    a = _make_route_cqc(g)
    assert a == a

def test_eq_directed_vs_undirected_s1_7():
    g1 = nx.Graph()
    g1.add_edge(0, 1)
    g2 = nx.DiGraph()
    g2.add_edge(0, 1)
    a = _make_route_cqc(g1)
    b = _make_route_cqc(g2)
    assert not a == b

def test_eq_returns_bool_s1_8():
    g = nx.Graph()
    g.add_edge(0, 1)
    a = _make_route_cqc(g)
    b = _make_route_cqc(g)
    result = a == b
    assert isinstance(result, bool)
    assert result is True

# === Segment 2 ===
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_cqc_repr_basic_s2_1():
    graph = nx.Graph()
    graph.add_edge(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    transformer = RouteCQC(graph)
    result = repr(transformer)
    assert result.startswith('cirq.RouteCQC(nx.Graph(')
    assert result.endswith('))')
    assert 'GridQubit' in result

def test_route_cqc_repr_empty_graph_s2_2():
    graph = nx.Graph()
    transformer = RouteCQC(graph)
    result = repr(transformer)
    assert result == 'cirq.RouteCQC(nx.Graph({}))'

def test_route_cqc_repr_contains_adjacency_s2_3():
    graph = nx.Graph()
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    graph.add_edge(q0, q1)
    transformer = RouteCQC(graph)
    result = repr(transformer)
    expected_adj = dict(graph.adjacency())
    assert str(expected_adj) in result

def test_route_cqc_repr_is_string_s2_4():
    graph = nx.Graph()
    graph.add_edge(cirq.LineQubit(0), cirq.LineQubit(1))
    transformer = RouteCQC(graph)
    assert isinstance(repr(transformer), str)

def test_route_cqc_repr_multiple_edges_s2_5():
    graph = nx.Graph()
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph.add_edge(q0, q1)
    graph.add_edge(q1, q2)
    transformer = RouteCQC(graph)
    result = repr(transformer)
    assert result == f'cirq.RouteCQC(nx.Graph({dict(graph.adjacency())}))'

# === Segment 3 ===
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_get_one_and_two_qubit_ops_as_timesteps_basic_s3_1():
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q0), cirq.CNOT(q0, q1), cirq.Y(q2), cirq.CZ(q1, q2))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_two = [op for m in two_qubit_ops for op in m]
    flat_single = [op for m in single_qubit_ops for op in m]
    assert len(flat_two) == 2
    assert len(flat_single) == 2
    assert all((cirq.num_qubits(op) == 2 for op in flat_two))
    assert all((cirq.num_qubits(op) == 1 for op in flat_single))
    two_gates = {type(op.gate) for op in flat_two}
    assert cirq.CXPowGate in two_gates
    assert cirq.CZPowGate in two_gates

def test_get_one_and_two_qubit_ops_as_timesteps_empty_s3_2():
    circuit = cirq.Circuit()
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == []
    assert single_qubit_ops == []

def test_get_one_and_two_qubit_ops_as_timesteps_only_single_qubit_s3_3():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.X(q0), cirq.Y(q1), cirq.Z(q0))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_two = [op for m in two_qubit_ops for op in m]
    flat_single = [op for m in single_qubit_ops for op in m]
    assert flat_two == []
    assert len(flat_single) == 3
    assert all((cirq.num_qubits(op) == 1 for op in flat_single))

def test_get_one_and_two_qubit_ops_as_timesteps_only_two_qubit_s3_4():
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q0, q1), cirq.CZ(q1, q2))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_two = [op for m in two_qubit_ops for op in m]
    flat_single = [op for m in single_qubit_ops for op in m]
    assert len(flat_two) == 2
    assert flat_single == []

def test_get_one_and_two_qubit_ops_as_timesteps_three_qubit_measurement_default_key_s3_5():
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(q0, q1, q2), cirq.X(q0))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_single = [op for m in single_qubit_ops for op in m]
    measurement_ops = [op for op in flat_single if cirq.is_measurement(op)]
    assert len(measurement_ops) == 3
    assert all((cirq.num_qubits(op) == 1 for op in measurement_ops))

def test_get_one_and_two_qubit_ops_as_timesteps_three_qubit_measurement_last_moment_s3_6():
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q0), cirq.measure(q0, q1, q2))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    flat_single = [op for m in single_qubit_ops for op in m]
    measurement_ops = [op for op in flat_single if cirq.is_measurement(op)]
    assert len(measurement_ops) == 1
    assert cirq.num_qubits(measurement_ops[0]) == 3

# === Segment 4 ===
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

class _DummyDeviceGraph:

    def __init__(self, edges):
        self._edges = set(edges)

    def has_edge(self, a, b):
        return (a, b) in self._edges

class _DummyRouteCQC(RouteCQC):

    def __init__(self, device_graph):
        self.device_graph = device_graph

def _make_router(edges):
    return _DummyRouteCQC(_DummyDeviceGraph(edges))

def test_bidirectional_swap_left_unchanged_s4_1():
    q0, q1 = cirq.LineQubit.range(2)
    router = _make_router({(q0, q1), (q1, q0)})
    swap = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit(swap)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops = list(result.all_operations())
    assert len(ops) == 1
    assert ops[0] == swap

def test_no_edge_swap_left_unchanged_s4_2():
    q0, q1 = cirq.LineQubit.range(2)
    router = _make_router(set())
    swap = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit(swap)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops = list(result.all_operations())
    assert len(ops) == 1
    assert ops[0] == swap

def test_unidirectional_forward_decomposition_s4_3():
    q0, q1 = cirq.LineQubit.range(2)
    router = _make_router({(q0, q1)})
    swap = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit(swap)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops = list(result.all_operations())
    assert len(ops) == 7
    assert ops[0] == cirq.CNOT(q0, q1)
    assert ops[1] == cirq.H(q0)
    assert ops[2] == cirq.H(q1)
    assert ops[3] == cirq.CNOT(q0, q1)
    assert ops[4] == cirq.H(q0)
    assert ops[5] == cirq.H(q1)
    assert ops[6] == cirq.CNOT(q0, q1)

def test_unidirectional_reverse_decomposition_s4_4():
    q0, q1 = cirq.LineQubit.range(2)
    router = _make_router({(q1, q0)})
    swap = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit(swap)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops = list(result.all_operations())
    assert len(ops) == 7
    assert ops[0] == cirq.CNOT(q1, q0)
    assert ops[1] == cirq.H(q1)
    assert ops[2] == cirq.H(q0)
    assert ops[3] == cirq.CNOT(q1, q0)
    assert ops[4] == cirq.H(q1)
    assert ops[5] == cirq.H(q0)
    assert ops[6] == cirq.CNOT(q1, q0)

def test_non_routing_swap_untouched_s4_5():
    q0, q1 = cirq.LineQubit.range(2)
    router = _make_router({(q0, q1)})
    swap = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit(swap)
    result = router._replace_swaps_with_directional_decomposition(circuit, set())
    ops = list(result.all_operations())
    assert len(ops) == 1
    assert ops[0] == swap

def test_tags_preserved_on_decomposition_s4_6():
    q0, q1 = cirq.LineQubit.range(2)
    router = _make_router({(q0, q1)})
    tag = cirq.RoutingSwapTag()
    swap = cirq.SWAP(q0, q1).with_tags(tag)
    circuit = cirq.Circuit(swap)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops = list(result.all_operations())
    assert len(ops) == 7
    for op in ops:
        assert tag in op.tags

def test_mixed_circuit_only_routing_swaps_decomposed_s4_7():
    q0, q1, q2 = cirq.LineQubit.range(3)
    router = _make_router({(q0, q1)})
    routing_swap = cirq.SWAP(q0, q1)
    other_swap = cirq.SWAP(q1, q2)
    circuit = cirq.Circuit(routing_swap, other_swap)
    result = router._replace_swaps_with_directional_decomposition(circuit, {routing_swap})
    ops = list(result.all_operations())
    assert len(ops) == 8
    assert ops[-1] == other_swap

# === Segment 5 ===
import pytest
from unittest import mock
from cirq.transformers.routing import mapping_manager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def _make_mm():

    class _MM(mapping_manager.MappingManager):

        def __init__(self):
            pass

        def update(self, *args, **kwargs):
            pass

        def __getitem__(self, key):
            return key

        def __contains__(self, key):
            return True

        def __iter__(self):
            return iter(())

        def __len__(self):
            return 0
    return _MM()

def test_choose_optimal_swap_single_candidate_returns_it_s5_1():
    mm = _make_mm()
    sigma = [((0, 1),)]
    result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints=[[]], timestep=0, lookahead_radius=1, sigma=sigma)
    assert result == ((0, 1),)

def test_choose_optimal_swap_unique_min_cost_s5_2():
    mm = _make_mm()
    sigma = [((0, 1),), ((2, 3),)]

    def fake_cost(mm_, swaps, ops):
        return 1 if swaps == ((0, 1),) else 5
    with mock.patch.object(RouteCQC, '_cost', staticmethod(fake_cost)):
        result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints=[[], []], timestep=0, lookahead_radius=1, sigma=sigma)
    assert result == ((0, 1),)

def test_choose_optimal_swap_tie_returns_none_when_lookahead_exhausted_s5_3():
    mm = _make_mm()
    sigma = [((0, 1),), ((2, 3),)]

    def fake_cost(mm_, swaps, ops):
        return 1
    with mock.patch.object(RouteCQC, '_cost', staticmethod(fake_cost)):
        result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints=[[], []], timestep=0, lookahead_radius=1, sigma=sigma)
    assert result is None

def test_choose_optimal_swap_tie_broken_by_lookahead_s5_4():
    mm = _make_mm()
    sigma = [((0, 1),), ((2, 3),)]

    def fake_cost(mm_, swaps, ops):
        if ops == ['second']:
            return 1 if swaps == ((2, 3),) else 5
        return 1
    with mock.patch.object(RouteCQC, '_cost', staticmethod(fake_cost)):
        result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints=[[], ['second']], timestep=0, lookahead_radius=2, sigma=sigma)
    assert result == ((2, 3),)

def test_choose_optimal_swap_tie_returns_first_when_lookahead_beyond_ops_s5_5():
    mm = _make_mm()
    sigma = [((0, 1),), ((2, 3),)]

    def fake_cost(mm_, swaps, ops):
        return 1
    with mock.patch.object(RouteCQC, '_cost', staticmethod(fake_cost)):
        result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints=[[]], timestep=0, lookahead_radius=5, sigma=sigma)
    assert result == ((0, 1),)

def test_choose_optimal_swap_empty_sigma_raises_s5_6():
    mm = _make_mm()
    with pytest.raises(IndexError):
        RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints=[[]], timestep=0, lookahead_radius=1, sigma=[])

# === Segment 6 ===
import pytest
from unittest import mock
from cirq.transformers.routing import mapping_manager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def _make_mm_s6(dist_map, path_map):
    """Create a mock MappingManager with deterministic dist/shortest_path."""
    mm = mock.MagicMock(spec=mapping_manager.MappingManager)

    def dist_on_device(q1, q2, undirected=False):
        return dist_map[q1, q2]

    def shortest_path(q1, q2, undirected=False):
        return path_map[q1, q2]
    mm.dist_on_device.side_effect = dist_on_device
    mm.shortest_path.side_effect = shortest_path
    return mm

def test_brute_force_strategy_picks_furthest_op_s6_1():
    dist_map = {(0, 1): 5, (2, 3): 2}
    path_map = {(0, 1): [0, 4, 5, 1]}
    mm = _make_mm_s6(dist_map, path_map)
    two_qubit_ops_ints = [[(0, 1), (2, 3)]]
    result = RouteCQC._brute_force_strategy(mm, two_qubit_ops_ints, timestep=0)
    assert result == ((0, 4), (0, 5))
    mm.shortest_path.assert_called_once_with(0, 1, undirected=True)

def test_brute_force_strategy_uses_correct_timestep_s6_2():
    dist_map = {(0, 1): 1, (2, 3): 9, (4, 5): 3}
    path_map = {(2, 3): [2, 6, 3]}
    mm = _make_mm_s6(dist_map, path_map)
    two_qubit_ops_ints = [[(0, 1)], [(2, 3), (4, 5)]]
    result = RouteCQC._brute_force_strategy(mm, two_qubit_ops_ints, timestep=1)
    assert result == ((2, 6),)
    mm.shortest_path.assert_called_once_with(2, 3, undirected=True)

def test_brute_force_strategy_adjacent_qubits_returns_empty_s6_3():
    dist_map = {(0, 1): 1}
    path_map = {(0, 1): [0, 1]}
    mm = _make_mm_s6(dist_map, path_map)
    result = RouteCQC._brute_force_strategy(mm, [[(0, 1)]], timestep=0)
    assert result == ()

def test_brute_force_strategy_long_path_s6_4():
    dist_map = {(0, 1): 4}
    path_map = {(0, 1): [0, 2, 3, 4, 1]}
    mm = _make_mm_s6(dist_map, path_map)
    result = RouteCQC._brute_force_strategy(mm, [[(0, 1)]], timestep=0)
    assert result == ((0, 2), (0, 3), (0, 4))

def test_brute_force_strategy_returns_tuple_s6_5():
    dist_map = {(0, 1): 2}
    path_map = {(0, 1): [0, 7, 1]}
    mm = _make_mm_s6(dist_map, path_map)
    result = RouteCQC._brute_force_strategy(mm, [[(0, 1)]], timestep=0)
    assert isinstance(result, tuple)
    assert result == ((0, 7),)

def test_brute_force_strategy_tie_break_uses_max_s6_6():
    dist_map = {(0, 1): 3, (2, 3): 3}
    path_map = {(0, 1): [0, 8, 1]}
    mm = _make_mm_s6(dist_map, path_map)
    result = RouteCQC._brute_force_strategy(mm, [[(0, 1), (2, 3)]], timestep=0)
    assert result == ((0, 8),)
    mm.shortest_path.assert_called_once_with(0, 1, undirected=True)

# === Segment 7 ===
import pytest
from unittest import mock
from cirq.transformers.routing import mapping_manager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_choose_pair_of_swaps_returns_none_when_no_candidates_s7_1():
    mm = mock.MagicMock(spec=mapping_manager.MappingManager)
    two_qubit_ops_ints = [[(0, 1)], [(1, 2)]]
    timestep = 0
    lookahead_radius = 1
    with mock.patch.object(RouteCQC, '_initial_candidate_swaps', return_value=[]) as mock_initial, mock.patch.object(RouteCQC, '_choose_optimal_swap', return_value=None) as mock_optimal:
        result = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, timestep, lookahead_radius)
    assert result is None
    mock_initial.assert_called_once_with(mm, two_qubit_ops_ints[timestep])
    mock_optimal.assert_called_once()
    args, _ = mock_optimal.call_args
    assert args[0] is mm
    assert args[1] is two_qubit_ops_ints
    assert args[2] == timestep
    assert args[3] == lookahead_radius
    assert args[4] == []

def test_choose_pair_of_swaps_returns_pair_when_candidates_exist_s7_2():
    mm = mock.MagicMock(spec=mapping_manager.MappingManager)
    two_qubit_ops_ints = [[(0, 1), (2, 3)], [(1, 2)]]
    timestep = 0
    lookahead_radius = 2
    candidate_swaps = [(0, 1), (2, 3)]
    expected_pair = ((0, 1), (2, 3))
    with mock.patch.object(RouteCQC, '_initial_candidate_swaps', return_value=candidate_swaps) as mock_initial, mock.patch.object(RouteCQC, '_choose_optimal_swap', return_value=expected_pair) as mock_optimal:
        result = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, timestep, lookahead_radius)
    assert result == expected_pair
    mock_initial.assert_called_once_with(mm, two_qubit_ops_ints[timestep])
    mock_optimal.assert_called_once()
    args, _ = mock_optimal.call_args
    assert args[0] is mm
    assert args[1] is two_qubit_ops_ints
    assert args[2] == timestep
    assert args[3] == lookahead_radius
    assert isinstance(args[4], list)

def test_choose_pair_of_swaps_uses_correct_timestep_s7_3():
    mm = mock.MagicMock(spec=mapping_manager.MappingManager)
    two_qubit_ops_ints = [[(0, 1)], [(1, 2)], [(2, 3)]]
    timestep = 1
    lookahead_radius = 1
    with mock.patch.object(RouteCQC, '_initial_candidate_swaps', return_value=[(1, 2)]) as mock_initial, mock.patch.object(RouteCQC, '_choose_optimal_swap', return_value=((1, 2),)):
        RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, timestep, lookahead_radius)
    mock_initial.assert_called_once_with(mm, two_qubit_ops_ints[timestep])

def test_choose_pair_of_swaps_empty_timestep_ops_s7_4():
    mm = mock.MagicMock(spec=mapping_manager.MappingManager)
    two_qubit_ops_ints = [[]]
    timestep = 0
    lookahead_radius = 0
    with mock.patch.object(RouteCQC, '_initial_candidate_swaps', return_value=[]) as mock_initial, mock.patch.object(RouteCQC, '_choose_optimal_swap', return_value=None) as mock_optimal:
        result = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, timestep, lookahead_radius)
    assert result is None
    mock_initial.assert_called_once_with(mm, [])
    mock_optimal.assert_called_once()

# === Segment 8 ===
import pytest
from unittest import mock
from cirq.transformers.routing import mapping_manager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_choose_single_swap_delegates_to_choose_optimal_swap_s8_1():
    """_choose_single_swap should build single-swap candidates and delegate."""
    mm = mock.MagicMock(spec=mapping_manager.MappingManager)
    two_qubit_ops_ints = [[(0, 1), (2, 3)], [(1, 2)]]
    timestep = 0
    lookahead_radius = 2
    candidate_swaps = [(0, 1), (2, 3)]
    expected_result = ((0, 1),)
    with mock.patch.object(RouteCQC, '_initial_candidate_swaps', return_value=candidate_swaps) as mock_initial, mock.patch.object(RouteCQC, '_choose_optimal_swap', return_value=expected_result) as mock_optimal:
        result = RouteCQC._choose_single_swap(mm, two_qubit_ops_ints, timestep, lookahead_radius)
    mock_initial.assert_called_once_with(mm, two_qubit_ops_ints[timestep])
    assert mock_optimal.call_count == 1
    args = mock_optimal.call_args[0]
    assert args[0] is mm
    assert args[1] is two_qubit_ops_ints
    assert args[2] == timestep
    assert args[3] == lookahead_radius
    sigma = args[4]
    assert sigma == [((0, 1),), ((2, 3),)]
    assert result == expected_result

def test_choose_single_swap_no_candidates_s8_2():
    """When there are no candidate swaps, sigma is empty and result is None."""
    mm = mock.MagicMock(spec=mapping_manager.MappingManager)
    two_qubit_ops_ints = [[(0, 1)]]
    timestep = 0
    lookahead_radius = 1
    with mock.patch.object(RouteCQC, '_initial_candidate_swaps', return_value=[]), mock.patch.object(RouteCQC, '_choose_optimal_swap', return_value=None) as mock_optimal:
        result = RouteCQC._choose_single_swap(mm, two_qubit_ops_ints, timestep, lookahead_radius)
    assert result is None
    sigma = mock_optimal.call_args[0][4]
    assert sigma == []

def test_choose_single_swap_uses_correct_timestep_s8_3():
    """The ops passed to _initial_candidate_swaps come from the given timestep."""
    mm = mock.MagicMock(spec=mapping_manager.MappingManager)
    two_qubit_ops_ints = [[(0, 1)], [(2, 3)], [(4, 5)]]
    timestep = 2
    lookahead_radius = 0
    with mock.patch.object(RouteCQC, '_initial_candidate_swaps', return_value=[(4, 5)]) as mock_initial, mock.patch.object(RouteCQC, '_choose_optimal_swap', return_value=((4, 5),)):
        RouteCQC._choose_single_swap(mm, two_qubit_ops_ints, timestep, lookahead_radius)
    mock_initial.assert_called_once_with(mm, two_qubit_ops_ints[timestep])

def test_choose_single_swap_returns_optimal_result_s8_4():
    """The return value is exactly what _choose_optimal_swap returns."""
    mm = mock.MagicMock(spec=mapping_manager.MappingManager)
    two_qubit_ops_ints = [[(0, 1), (1, 2)]]
    timestep = 0
    lookahead_radius = 3
    sentinel = ((1, 2), (0, 1))
    with mock.patch.object(RouteCQC, '_initial_candidate_swaps', return_value=[(0, 1), (1, 2)]), mock.patch.object(RouteCQC, '_choose_optimal_swap', return_value=sentinel):
        result = RouteCQC._choose_single_swap(mm, two_qubit_ops_ints, timestep, lookahead_radius)
    assert result is sentinel

# === Segment 9 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_circuit_with_deep_context_s9_1():
    """Test that route_circuit reaches the context.deep check with deep=True."""
    device_graph = nx.Graph()
    device_graph.add_edge(cirq.LineQubit(0), cirq.LineQubit(1))
    device_graph.add_edge(cirq.LineQubit(1), cirq.LineQubit(2))
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[2]))
    context = cirq.TransformerContext(deep=True)
    router = RouteCQC(device_graph)
    routed_circuit, initial_map, final_map = router.route_circuit(circuit, context=context)
    assert isinstance(routed_circuit, cirq.AbstractCircuit)
    assert isinstance(initial_map, dict)
    assert isinstance(final_map, dict)
    assert len(routed_circuit.all_qubits()) >= 2
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in routed_circuit.all_operations()))

# === Segment 10 ===
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_circuit_raises_for_ops_with_more_than_two_qubits_s10_1():
    """Test that route_circuit raises ValueError for ops acting on >2 qubits.

    This test targets the validation check in RouteCQC.route_circuit that
    rejects circuits containing operations acting on more than two qubits
    (excluding measurements).
    """
    device_qubits = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_nodes_from(device_qubits)
    for i in range(len(device_qubits) - 1):
        device_graph.add_edge(device_qubits[i], device_qubits[i + 1])
    router = RouteCQC(device_graph)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CCX(*q))
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits.'):
        router.route_circuit(circuit)

# === Segment 11 ===
import networkx as nx
import cirq
from cirq.transformers.routing import mapping_manager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_reaches_break_line_s11_1():
    """Test that _route reaches the break statement at line 423.

    The break at line 423 is reached when:
    1. process_executable_two_qubit_ops(timestep) returns truthy (there are
       still non-executable two-qubit ops at the current timestep).
    2. One of the strategies in `strats` (i.e. _choose_single_swap or
       _choose_pair_of_swaps) returns a non-None value.

    We construct a minimal scenario: a 3-qubit line device graph, an identity
    initial mapping, and a single two-qubit op between the two endpoints
    (qubits 0 and 2) which are NOT adjacent. This forces the router to insert
    at least one swap, and _choose_single_swap should find a valid single swap
    that makes the op executable, thereby hitting the break.
    """
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    initial_mapping = {q0: q0, q1: q1, q2: q2}
    mm = mapping_manager.MappingManager(device_graph, initial_mapping)
    two_qubit_ops = [[cirq.CZ(q0, q2)]]
    single_qubit_ops = [[]]
    routed_ops, routing_swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, lookahead_radius=8)
    assert len(routing_swaps) > 0, 'Expected at least one routing swap to be inserted.'
    all_ops = [op for timestep in routed_ops for op in timestep]
    cz_ops = [op for op in all_ops if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 1, 'Expected exactly one CZ op in the routed circuit.'
    cz_op = cz_ops[0]
    assert len(cz_op.qubits) == 2
    assert device_graph.has_edge(*cz_op.qubits), f'Routed CZ op acts on non-adjacent qubits {cz_op.qubits}.'

# === Segment 12 ===
import networkx as nx
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC
from cirq.transformers.routing import mapping_manager

def test_route_tags_inserted_swaps_s12_1():
    """Test that _route tags inserted swaps when tag_inserted_swaps=True.

    This test exercises the code path at line 435:
        inserted_swap = inserted_swap.with_tags(ops.RoutingSwapTag())

    To reach that line we need:
      1. tag_inserted_swaps=True
      2. A non-empty `chosen_swaps` tuple (i.e. the router must actually
         decide to insert at least one swap).
      3. A two-qubit op that is not executable on the device graph, so the
         `while process_executable_two_qubit_ops(timestep)` loop body runs.
    """
    q = cirq.LineQubit.range(3)
    device_graph = nx.Graph([(q[0], q[1]), (q[1], q[2])])
    circuit = cirq.Circuit([cirq.CZ(q[0], q[2])])
    initial_mapping = {q[i]: q[i] for i in range(3)}
    mm = mapping_manager.MappingManager(device_graph, initial_mapping)
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_qubit_ops) == 1
    assert len(two_qubit_ops[0]) == 1
    routed_ops, routing_swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, lookahead_radius=8, tag_inserted_swaps=True)
    assert len(routing_swaps) > 0, 'Expected at least one routing swap to be inserted'
    for swap in routing_swaps:
        assert cirq.ops.RoutingSwapTag() in swap.tags, f'Swap {swap} is missing RoutingSwapTag'
    all_routed_ops = [op for timestep in routed_ops for op in timestep]
    cz_ops = [op for op in all_routed_ops if isinstance(op.gate, cirq.CZPowGate)]
    assert len(cz_ops) == 1

# === Segment 13 ===
import importlib
import typing
from unittest import mock
import cirq.transformers.routing.route_circuit_cqc as route_module

def test_type_checking_branch_imports_cirq_s13_1():
    """Line 30 (`import cirq`) is inside `if TYPE_CHECKING:`.

    At runtime TYPE_CHECKING is False, so the branch is skipped. By patching
    typing.TYPE_CHECKING to True and reloading the module, the branch executes
    and line 30 runs.
    """
    with mock.patch.object(typing, 'TYPE_CHECKING', True):
        reloaded = importlib.reload(route_module)
        assert reloaded.TYPE_CHECKING is True
        assert hasattr(reloaded, 'cirq')
    importlib.reload(route_module)
    assert route_module.TYPE_CHECKING is False

# === Segment 14 ===
import networkx as nx
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_cqc_call_executes_route_circuit_s14_1():
    """Calling RouteCQC on a circuit executes line 150 (self.route_circuit)."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    transformer = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CZ(q0, q2))
    routed_circuit = transformer(circuit)
    assert isinstance(routed_circuit, cirq.AbstractCircuit)
    assert len(routed_circuit) >= len(circuit)
    assert set(routed_circuit.all_qubits()) >= {q0, q1}

# === Segment 15 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_circuit_with_directed_device_graph_s15_1():
    """Test that route_circuit reaches line 244 with a directed device graph.

    Line 244 is guarded by:
        if routing_swaps and nx.is_directed(self.device_graph):
            final_circuit = self._replace_swaps_with_directional_decomposition(...)

    The original test used an undirected nx.Graph(), so nx.is_directed() returned
    False and the branch was skipped. Here we use a directed graph (with edges in
    both directions so routing can still move qubits) and a circuit that forces
    at least one routing swap, so both parts of the condition are satisfied.
    """
    q = cirq.LineQubit.range(3)
    device_graph = nx.DiGraph()
    device_graph.add_edge(q[0], q[1])
    device_graph.add_edge(q[1], q[0])
    device_graph.add_edge(q[1], q[2])
    device_graph.add_edge(q[2], q[1])
    assert nx.is_directed(device_graph)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[2]))
    router = RouteCQC(device_graph)
    routed_circuit, initial_map, final_map = router.route_circuit(circuit)
    assert isinstance(routed_circuit, cirq.AbstractCircuit)
    assert isinstance(initial_map, dict)
    assert isinstance(final_map, dict)
    assert len(routed_circuit.all_qubits()) >= 2
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in routed_circuit.all_operations()))

# === Segment 16 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_circuit_with_directed_device_graph_and_forced_swaps_s16_1():
    """Test that route_circuit reaches line 244.

    Line 244 is guarded by:
        if routing_swaps and nx.is_directed(self.device_graph):
            final_circuit = self._replace_swaps_with_directional_decomposition(...)

    The previous attempt used a directed graph but a circuit (single CZ(0,2))
    that the LineInitialMapper could satisfy without inserting any swaps, so
    `routing_swaps` was empty and the branch was skipped.

    Here we use a directed device graph AND a circuit that forces the router
    to insert at least one SWAP: qubit 0 interacts with qubits 1, 2, and 3 on
    a 4-qubit line. No single placement of qubit 0 can be adjacent to all
    three partners simultaneously, so routing swaps are unavoidable.
    """
    q = cirq.LineQubit.range(4)
    device_graph = nx.DiGraph()
    for i in range(3):
        device_graph.add_edge(q[i], q[i + 1])
        device_graph.add_edge(q[i + 1], q[i])
    assert nx.is_directed(device_graph)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[1]), cirq.CZ(q[0], q[2]), cirq.CZ(q[0], q[3]))
    router = RouteCQC(device_graph)
    routed_circuit, initial_map, final_map = router.route_circuit(circuit)
    assert isinstance(routed_circuit, cirq.AbstractCircuit)
    assert isinstance(initial_map, dict)
    assert isinstance(final_map, dict)
    assert len(routed_circuit.all_qubits()) >= 2
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in routed_circuit.all_operations()))

# === Segment 17 ===
import cirq
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_get_one_and_two_qubit_ops_as_timesteps_three_qubit_measurement_custom_key_intermediate_s17_1():
    """Executes line 292: raises ValueError for intermediate 3+ qubit measurement with custom key."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(q0, q1, q2, key='my_custom_key'), cirq.X(q0))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits with a custom key are not supported'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
