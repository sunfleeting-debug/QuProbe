# === Segment 0 ===
import networkx as nx
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_init_with_undirected_graph_s0_1():
    """Test initialization with a simple undirected graph."""
    graph = nx.Graph()
    graph.add_edges_from([(0, 1), (1, 2), (2, 3)])
    transformer = RouteCQC(device_graph=graph)
    assert transformer.device_graph is graph
    assert set(transformer.device_graph.edges()) == {(0, 1), (1, 2), (2, 3)}

def test_init_with_directed_graph_s0_2():
    """Test initialization with a directed graph."""
    graph = nx.DiGraph()
    graph.add_edges_from([(0, 1), (1, 2), (2, 0)])
    transformer = RouteCQC(device_graph=graph)
    assert transformer.device_graph is graph
    assert isinstance(transformer.device_graph, nx.DiGraph)
    assert set(transformer.device_graph.edges()) == {(0, 1), (1, 2), (2, 0)}

def test_init_with_empty_graph_s0_3():
    """Test initialization with an empty graph."""
    graph = nx.Graph()
    transformer = RouteCQC(device_graph=graph)
    assert transformer.device_graph is graph
    assert len(list(transformer.device_graph.nodes())) == 0
    assert len(list(transformer.device_graph.edges())) == 0

def test_init_with_disconnected_graph_s0_4():
    """Test initialization with a disconnected graph."""
    graph = nx.Graph()
    graph.add_edges_from([(0, 1), (2, 3)])
    transformer = RouteCQC(device_graph=graph)
    assert transformer.device_graph is graph
    assert set(transformer.device_graph.nodes()) == {0, 1, 2, 3}
    assert not nx.is_connected(transformer.device_graph)

def test_init_with_single_node_graph_s0_5():
    """Test initialization with a graph containing a single node."""
    graph = nx.Graph()
    graph.add_node(0)
    transformer = RouteCQC(device_graph=graph)
    assert transformer.device_graph is graph
    assert list(transformer.device_graph.nodes()) == [0]
    assert len(list(transformer.device_graph.edges())) == 0

def test_init_with_string_node_labels_s0_6():
    """Test initialization with a graph using string node labels."""
    graph = nx.Graph()
    graph.add_edges_from([('Q0', 'Q1'), ('Q1', 'Q2')])
    transformer = RouteCQC(device_graph=graph)
    assert transformer.device_graph is graph
    assert set(transformer.device_graph.nodes()) == {'Q0', 'Q1', 'Q2'}

def test_init_preserves_graph_reference_s0_7():
    """Test that the stored graph is the exact same object (not a copy)."""
    graph = nx.Graph()
    graph.add_edge(0, 1)
    transformer = RouteCQC(device_graph=graph)
    graph.add_edge(1, 2)
    assert set(transformer.device_graph.edges()) == {(0, 1), (1, 2)}

def test_init_with_weighted_graph_s0_8():
    """Test initialization with a weighted graph."""
    graph = nx.Graph()
    graph.add_edge(0, 1, weight=2.5)
    graph.add_edge(1, 2, weight=1.0)
    transformer = RouteCQC(device_graph=graph)
    assert transformer.device_graph is graph
    assert transformer.device_graph[0][1]['weight'] == 2.5
    assert transformer.device_graph[1][2]['weight'] == 1.0

def test_init_with_complete_graph_s0_9():
    """Test initialization with a complete graph (all-to-all connectivity)."""
    graph = nx.complete_graph(4)
    transformer = RouteCQC(device_graph=graph)
    assert transformer.device_graph is graph
    assert len(list(transformer.device_graph.edges())) == 6
    assert nx.is_connected(transformer.device_graph)

# === Segment 1 ===
import pytest
import networkx as nx
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def _make_concrete_route_cqc(device_graph):
    """Create a concrete subclass of RouteCQC with a dummy device_graph."""

    class _ConcreteRouteCQC(RouteCQC):

        def __init__(self, graph):
            self.device_graph = graph

        def _route_circuit(self, circuit, qubits, translator_selection_fn, translator_kwargs):
            return circuit
    return _ConcreteRouteCQC

def test_eq_same_graph_s1_1():
    """Two RouteCQC instances with the same device graph should be equal."""
    ConcreteRouteCQC = _make_concrete_route_cqc(None)
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    a = ConcreteRouteCQC(g.copy())
    b = ConcreteRouteCQC(g.copy())
    assert a == b

def test_eq_different_graph_s1_2():
    """Two RouteCQC instances with different device graphs should not be equal."""
    ConcreteRouteCQC = _make_concrete_route_cqc(None)
    g1 = nx.Graph()
    g1.add_edge(0, 1)
    g1.add_edge(1, 2)
    g2 = nx.Graph()
    g2.add_edge(0, 1)
    g2.add_edge(2, 3)
    a = ConcreteRouteCQC(g1)
    b = ConcreteRouteCQC(g2)
    assert a != b

def test_eq_empty_graphs_s1_3():
    """Two RouteCQC instances with empty graphs should be equal."""
    ConcreteRouteCQC = _make_concrete_route_cqc(None)
    a = ConcreteRouteCQC(nx.Graph())
    b = ConcreteRouteCQC(nx.Graph())
    assert a == b

def test_eq_empty_vs_nonempty_s1_4():
    """An empty graph and a non-empty graph should not be equal."""
    ConcreteRouteCQC = _make_concrete_route_cqc(None)
    g = nx.Graph()
    g.add_edge(0, 1)
    a = ConcreteRouteCQC(nx.Graph())
    b = ConcreteRouteCQC(g)
    assert a != b

def test_eq_isomorphic_graphs_s1_5():
    """Two isomorphic but structurally different graphs should not be equal,
    because nx.utils.graphs_equal compares node labels directly."""
    ConcreteRouteCQC = _make_concrete_route_cqc(None)
    g1 = nx.Graph()
    g1.add_edge(0, 1)
    g1.add_edge(1, 2)
    g2 = nx.Graph()
    g2.add_edge('a', 'b')
    g2.add_edge('b', 'c')
    a = ConcreteRouteCQC(g1)
    b = ConcreteRouteCQC(g2)
    assert a != b

def test_eq_single_node_s1_6():
    """Two RouteCQC instances with a single-node graph should be equal."""
    ConcreteRouteCQC = _make_concrete_route_cqc(None)
    g = nx.Graph()
    g.add_node(0)
    a = ConcreteRouteCQC(g.copy())
    b = ConcreteRouteCQC(g.copy())
    assert a == b

def test_eq_single_node_vs_empty_s1_7():
    """A single-node graph and an empty graph should not be equal."""
    ConcreteRouteCQC = _make_concrete_route_cqc(None)
    g1 = nx.Graph()
    g1.add_node(0)
    a = ConcreteRouteCQC(g1)
    b = ConcreteRouteCQC(nx.Graph())
    assert a != b

def test_eq_self_s1_8():
    """A RouteCQC instance should equal itself."""
    ConcreteRouteCQC = _make_concrete_route_cqc(None)
    g = nx.Graph()
    g.add_edge(0, 1)
    a = ConcreteRouteCQC(g)
    assert a == a

def test_eq_graph_with_edge_attributes_s1_9():
    """Graphs with different edge attributes should not be equal."""
    ConcreteRouteCQC = _make_concrete_route_cqc(None)
    g1 = nx.Graph()
    g1.add_edge(0, 1, weight=2)
    g2 = nx.Graph()
    g2.add_edge(0, 1, weight=5)
    a = ConcreteRouteCQC(g1)
    b = ConcreteRouteCQC(g2)
    assert a != b

# === Segment 2 ===
import pytest
import networkx as nx
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_cqc_repr_basic_s2_1():
    """Test that __repr__ returns the expected string format."""
    g = nx.Graph()
    g.add_edge('a', 'b')
    cqc = RouteCQC(device_graph=g)
    result = repr(cqc)
    assert isinstance(result, str)
    assert result.startswith('cirq.RouteCQC(nx.Graph(')
    assert result.endswith('))')

def test_route_cqc_repr_contains_device_graph_s2_2():
    """Test that __repr__ includes the device graph adjacency dict."""
    g = nx.Graph()
    g.add_edge('a', 'b')
    cqc = RouteCQC(device_graph=g)
    result = repr(cqc)
    adjacency = dict(cqc.device_graph.adjacency())
    assert str(adjacency) in result

def test_route_cqc_repr_format_s2_3():
    """Test the exact format of the repr string."""
    g = nx.Graph()
    g.add_edge('a', 'b')
    cqc = RouteCQC(device_graph=g)
    result = repr(cqc)
    expected = f'cirq.RouteCQC(nx.Graph({dict(cqc.device_graph.adjacency())}))'
    assert result == expected

def test_route_cqc_repr_with_device_s2_4():
    """Test __repr__ with a custom device graph."""
    g = nx.Graph()
    g.add_edge('a', 'b')
    g.add_edge('b', 'c')
    cqc = RouteCQC(device_graph=g)
    result = repr(cqc)
    expected = f'cirq.RouteCQC(nx.Graph({dict(g.adjacency())}))'
    assert result == expected

def test_route_cqc_repr_empty_graph_s2_5():
    """Test __repr__ with an empty device graph."""
    g = nx.Graph()
    cqc = RouteCQC(device_graph=g)
    result = repr(cqc)
    expected = f'cirq.RouteCQC(nx.Graph({dict(g.adjacency())}))'
    assert result == expected
    assert 'nx.Graph({})' in result

# === Segment 3 ===
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC
from cirq.transformers.routing import mapping_manager
from unittest.mock import patch, MagicMock

def test_choose_pair_of_swaps_calls_helpers_correctly_s3_1():
    """Test that _choose_pair_of_swaps calls _initial_candidate_swaps, _disjoint_nc2_combinations, and _choose_optimal_swap in sequence."""
    mm = MagicMock(spec=mapping_manager.MappingManager)
    q0, q1 = cirq.LineQubit.range(2)
    qid_int_pair_01 = (q0, 0)
    qid_int_pair_11 = (q1, 1)
    two_qubit_ops_ints = [[(qid_int_pair_01, qid_int_pair_11)]]
    timestep = 0
    lookahead_radius = 2
    mock_initial_swaps = [MagicMock(), MagicMock()]
    mock_pair_sigma = [MagicMock()]
    mock_result = (MagicMock(), MagicMock())
    with patch.object(RouteCQC, '_initial_candidate_swaps', return_value=mock_initial_swaps) as mock_init, patch('cirq.transformers.routing.route_circuit_cqc._disjoint_nc2_combinations', return_value=mock_pair_sigma) as mock_disjoint, patch.object(RouteCQC, '_choose_optimal_swap', return_value=mock_result) as mock_optimal:
        result = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, timestep, lookahead_radius)
        mock_init.assert_called_once_with(mm, two_qubit_ops_ints[timestep])
        mock_disjoint.assert_called_once_with(mock_initial_swaps)
        mock_optimal.assert_called_once_with(mm, two_qubit_ops_ints, timestep, lookahead_radius, mock_pair_sigma)
        assert result == mock_result

def test_choose_pair_of_swaps_empty_candidates_s3_2():
    """Test behavior when _initial_candidate_swaps returns an empty list."""
    mm = MagicMock(spec=mapping_manager.MappingManager)
    two_qubit_ops_ints = [[]]
    timestep = 0
    lookahead_radius = 1
    with patch.object(RouteCQC, '_initial_candidate_swaps', return_value=[]) as mock_init, patch('cirq.transformers.routing.route_circuit_cqc._disjoint_nc2_combinations', return_value=[]) as mock_disjoint, patch.object(RouteCQC, '_choose_optimal_swap', return_value=None) as mock_optimal:
        result = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, timestep, lookahead_radius)
        mock_init.assert_called_once_with(mm, two_qubit_ops_ints[timestep])
        mock_disjoint.assert_called_once_with([])
        mock_optimal.assert_called_once_with(mm, two_qubit_ops_ints, timestep, lookahead_radius, [])
        assert result is None

def test_choose_pair_of_swaps_single_candidate_s3_3():
    """Test behavior when only one candidate swap exists (no pairs possible)."""
    mm = MagicMock(spec=mapping_manager.MappingManager)
    q0, q1 = cirq.LineQubit.range(2)
    two_qubit_ops_ints = [[((q0, 0), (q1, 1))]]
    timestep = 0
    lookahead_radius = 3
    single_candidate = MagicMock()
    with patch.object(RouteCQC, '_initial_candidate_swaps', return_value=[single_candidate]), patch('cirq.transformers.routing.route_circuit_cqc._disjoint_nc2_combinations', return_value=[]) as mock_disjoint, patch.object(RouteCQC, '_choose_optimal_swap', return_value=None) as mock_optimal:
        result = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, timestep, lookahead_radius)
        mock_disjoint.assert_called_once_with([single_candidate])
        mock_optimal.assert_called_once_with(mm, two_qubit_ops_ints, timestep, lookahead_radius, [])
        assert result is None

def test_choose_pair_of_swaps_multiple_timesteps_s3_4():
    """Test that the correct timestep index is used to access two_qubit_ops_ints."""
    mm = MagicMock(spec=mapping_manager.MappingManager)
    q0, q1, q2 = cirq.LineQubit.range(3)
    two_qubit_ops_ints = [[((q0, 0), (q1, 1))], [((q1, 1), (q2, 2))], [((q0, 0), (q2, 2))]]
    timestep = 1
    lookahead_radius = 2
    expected_ops = two_qubit_ops_ints[timestep]
    mock_initial = [MagicMock()]
    mock_sigma = [MagicMock()]
    mock_result = (MagicMock(),)
    with patch.object(RouteCQC, '_initial_candidate_swaps', return_value=mock_initial) as mock_init, patch('cirq.transformers.routing.route_circuit_cqc._disjoint_nc2_combinations', return_value=mock_sigma), patch.object(RouteCQC, '_choose_optimal_swap', return_value=mock_result):
        result = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, timestep, lookahead_radius)
        mock_init.assert_called_once_with(mm, expected_ops)
        assert result == mock_result

def test_choose_pair_of_swaps_returns_none_from_optimal_s3_5():
    """Test that None is properly propagated from _choose_optimal_swap."""
    mm = MagicMock(spec=mapping_manager.MappingManager)
    two_qubit_ops_ints = [[((cirq.LineQubit(0), 0), (cirq.LineQubit(1), 1))]]
    with patch.object(RouteCQC, '_initial_candidate_swaps', return_value=[MagicMock()]), patch('cirq.transformers.routing.route_circuit_cqc._disjoint_nc2_combinations', return_value=[[MagicMock()]]), patch.object(RouteCQC, '_choose_optimal_swap', return_value=None):
        result = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, 0, 1)
        assert result is None

def test_choose_pair_of_swaps_returns_tuple_s3_6():
    """Test that a valid tuple result is returned when _choose_optimal_swap finds a pair."""
    mm = MagicMock(spec=mapping_manager.MappingManager)
    two_qubit_ops_ints = [[((cirq.LineQubit(0), 0), (cirq.LineQubit(1), 1))]]
    expected_result = (MagicMock(), MagicMock())
    with patch.object(RouteCQC, '_initial_candidate_swaps', return_value=[MagicMock(), MagicMock()]), patch('cirq.transformers.routing.route_circuit_cqc._disjoint_nc2_combinations', return_value=[[MagicMock(), MagicMock()]]), patch.object(RouteCQC, '_choose_optimal_swap', return_value=expected_result):
        result = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, 0, 2)
        assert result == expected_result
        assert isinstance(result, tuple)

# === Segment 4 ===
import pytest
from cirq.transformers.routing.route_circuit_cqc import _disjoint_nc2_combinations

def test_disjoint_nc2_combinations_basic_s4_1():
    """Test the example from the docstring."""
    q = [*range(5)]
    result = _disjoint_nc2_combinations([(q[0], q[1]), (q[2], q[3]), (q[1], q[4])])
    assert result == [((q[0], q[1]), (q[2], q[3])), ((q[2], q[3]), (q[1], q[4]))]

def test_disjoint_nc2_combinations_all_disjoint_s4_2():
    """All pairs are disjoint, so all combinations should be returned."""
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    assert ((0, 1), (2, 3)) in result
    assert ((0, 1), (4, 5)) in result
    assert ((2, 3), (4, 5)) in result

def test_disjoint_nc2_combinations_all_overlap_s4_3():
    """All pairs share a qubit, so no disjoint combinations exist."""
    pairs = [(0, 1), (0, 2), (0, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == []

def test_disjoint_nc2_combinations_empty_input_s4_4():
    """Empty input should return empty list."""
    result = _disjoint_nc2_combinations([])
    assert result == []

def test_disjoint_nc2_combinations_single_pair_s4_5():
    """Single pair cannot form a combination of 2."""
    result = _disjoint_nc2_combinations([(0, 1)])
    assert result == []

def test_disjoint_nc2_combinations_two_disjoint_pairs_s4_6():
    """Two disjoint pairs should produce exactly one combination."""
    pairs = [(0, 1), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3))]

def test_disjoint_nc2_combinations_two_overlapping_pairs_s4_7():
    """Two pairs sharing a qubit should produce no combinations."""
    pairs = [(0, 1), (1, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == []

def test_disjoint_nc2_combinations_mixed_overlap_s4_8():
    """Some pairs overlap, some don't."""
    pairs = [(0, 1), (1, 2), (3, 4)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (3, 4)), ((1, 2), (3, 4))]

def test_disjoint_nc2_combinations_preserves_order_s4_9():
    """Result should preserve the order from itertools.combinations."""
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    expected_order = [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5))]
    assert result == expected_order

def test_disjoint_nc2_combinations_with_cirq_qubits_s4_10():
    """Test with cirq QidLike objects (LineQid)."""
    import cirq
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    q2 = cirq.LineQubit(2)
    q3 = cirq.LineQubit(3)
    pairs = [(q0, q1), (q2, q3)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((q0, q1), (q2, q3))]
    pairs_overlap = [(q0, q1), (q1, q2)]
    result_overlap = _disjoint_nc2_combinations(pairs_overlap)
    assert result_overlap == []

# === Segment 5 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_circuit_with_deep_context_s5_1():
    """Test that route_circuit reaches line 210 with a deep context."""
    device_graph = nx.Graph()
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit([cirq.CX(q0, q1), cirq.CX(q1, q2)])
    context = cirq.TransformerContext(deep=True)
    routed_circuit, qubit_mapping, inverse_mapping = router.route_circuit(circuit, context=context)
    assert isinstance(routed_circuit, cirq.Circuit)
    assert isinstance(qubit_mapping, dict)
    assert isinstance(inverse_mapping, dict)
    assert len(routed_circuit.all_qubits()) == 3

# === Segment 6 ===
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_get_one_and_two_qubit_ops_as_timesteps_with_multi_qubit_measurement_s6_1():
    """Test that _get_one_and_two_qubit_ops_as_timesteps handles measurements on 3+ qubits."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.H(q0), cirq.CNOT(q0, q1), cirq.CNOT(q1, q2), cirq.measure(q0, q1, q2, key='result')])
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert isinstance(two_qubit_ops, list)
    assert isinstance(single_qubit_ops, list)
    total_ops = sum((len(moment) for moment in two_qubit_ops)) + sum((len(moment) for moment in single_qubit_ops))
    assert total_ops > 0, 'Should have processed some operations'

# === Segment 7 ===
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_get_one_and_two_qubit_ops_as_timesteps_multi_qubit_measurement_not_last_s7_1():
    """Test that a multi-qubit measurement (3+ qubits) not in the last moment
    is decomposed into individual single-qubit measurements (line 290)."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.measure(q0, q1, q2), cirq.Moment()])
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(single_qubit_ops) >= 1
    timestep_0_ops = single_qubit_ops[0]
    measure_ops = [op for op in timestep_0_ops if cirq.is_measurement(op)]
    assert len(measure_ops) == 3
    for op in measure_ops:
        assert cirq.num_qubits(op) == 1
        assert op.qubits[0] in [q0, q1, q2]

# === Segment 8 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_replace_swaps_with_directional_decomposition_returns_non_swap_ops_s8_1():
    """Test that _replace_swaps_with_directional_decomposition reaches line 329 (return op)
    for operations that are not in routing_swaps."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.DiGraph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q0)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q1)
    circuit = cirq.Circuit([cirq.Moment([cirq.H(q0)]), cirq.Moment([cirq.CZ(q0, q2)]), cirq.Moment([cirq.X(q1)])])
    router = RouteCQC(device_graph)
    routed_circuit, _, routing_swaps = router.route_circuit(circuit)
    assert len(routing_swaps) > 0, 'Expected routing to produce swaps'
    result = router._replace_swaps_with_directional_decomposition(routed_circuit, routing_swaps)
    assert isinstance(result, cirq.AbstractCircuit)
    assert len(result) > 0, 'Result circuit should have operations'
    assert set(result.all_qubits()) == {q0, q1, q2}

# === Segment 9 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_replace_swaps_with_directional_decomposition_bidirectional_s9_1():
    """Test that line 352 is reached when a swap has bidirectional edges (has_forward ^ has_reverse is False)."""
    device_graph = nx.DiGraph()
    device_graph.add_edge(0, 1)
    device_graph.add_edge(1, 0)
    router = RouteCQC(device_graph)
    q0, q1 = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit(swap_op)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    assert result == circuit
    assert len(list(result.all_operations())) == 1
    assert list(result.all_operations())[0] == swap_op

# === Segment 10 ===
import importlib
import sys
from unittest.mock import patch
import networkx as nx
import pytest

def test_type_checking_block_executes_import_cirq_s10_1():
    """Test that line 30 (import cirq inside TYPE_CHECKING block) is executed."""
    import cirq.transformers.routing.route_circuit_cqc as module
    with patch('typing.TYPE_CHECKING', True):
        reloaded_module = importlib.reload(module)
    graph = nx.Graph()
    graph.add_edges_from([(0, 1), (1, 2)])
    transformer = reloaded_module.RouteCQC(device_graph=graph)
    assert transformer.device_graph is graph
    assert set(transformer.device_graph.edges()) == {(0, 1), (1, 2)}

# === Segment 11 ===
import cirq
import networkx as nx
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_circuit_raises_error_for_multi_qubit_ops_s11_1():
    """Test that route_circuit raises ValueError when circuit has ops on >2 qubits."""
    device_graph = nx.Graph()
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit([cirq.CCX(q0, q1, q2)])
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits.'):
        router.route_circuit(circuit)

# === Segment 12 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_circuit_with_directed_graph_and_routing_swaps_s12_1():
    """Test that route_circuit reaches line 244 with a directed graph and routing swaps."""
    device_graph = nx.DiGraph()
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q0)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q1)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit([cirq.CX(q0, q2)])
    routed_circuit, qubit_mapping, inverse_mapping = router.route_circuit(circuit)
    assert isinstance(routed_circuit, cirq.Circuit)
    assert isinstance(qubit_mapping, dict)
    assert isinstance(inverse_mapping, dict)
    assert routed_circuit.all_qubits().issubset({q0, q1, q2})

# === Segment 13 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_circuit_with_directed_graph_and_routing_swaps_s13_1():
    """Test that route_circuit reaches line 244 with a directed graph and routing swaps."""
    device_graph = nx.DiGraph()
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q0)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q1)
    device_graph.add_edge(q2, q3)
    device_graph.add_edge(q3, q2)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit([cirq.CX(q0, q3), cirq.CX(q1, q2), cirq.CX(q0, q2)])
    routed_circuit, qubit_mapping, inverse_mapping = router.route_circuit(circuit)
    assert isinstance(routed_circuit, cirq.Circuit)
    assert isinstance(qubit_mapping, dict)
    assert isinstance(inverse_mapping, dict)
    assert routed_circuit.all_qubits().issubset({q0, q1, q2, q3})

# === Segment 14 ===
import cirq
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_get_one_and_two_qubit_ops_as_timesteps_multi_qubit_measurement_with_custom_key_not_last_s14_1():
    """Test that a multi-qubit measurement (3+ qubits) with a custom key not in the last moment
    raises a ValueError (line 292)."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.measure(q0, q1, q2, key='custom_key'), cirq.Moment()])
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits with a custom key are not supported'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

# === Segment 15 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_replace_swaps_with_directional_decomposition_unidirectional_s15_1():
    """Test that _replace_swaps_with_directional_decomposition handles a swap on a unidirectional edge."""
    device_graph = nx.DiGraph()
    device_graph.add_edge(0, 1)
    router = RouteCQC(device_graph)
    q0, q1 = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit(swap_op)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    assert isinstance(result, cirq.AbstractCircuit)
    assert len(list(result.all_operations())) >= 1

# === Segment 16 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_replace_swaps_with_directional_decomposition_unidirectional_s16_1():
    """Test that _replace_swaps_with_directional_decomposition handles a swap on a unidirectional edge."""
    q0, q1 = cirq.LineQubit.range(2)
    device_graph = nx.DiGraph()
    device_graph.add_edge(q0, q1)
    router = RouteCQC(device_graph)
    swap_op = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit(swap_op)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    assert isinstance(result, cirq.AbstractCircuit)
    assert len(list(result.all_operations())) >= 1

# === Segment 17 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_circuit_brute_force_strategy_s17_1():
    """Test that route_circuit handles non-adjacent qubit operations."""
    device_graph = nx.Graph()
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit([cirq.CX(q0, q2)])
    routed_circuit, qubit_mapping, inverse_mapping = router.route_circuit(circuit)
    assert isinstance(routed_circuit, cirq.Circuit)
    assert isinstance(qubit_mapping, dict)
    assert isinstance(inverse_mapping, dict)
    assert len(routed_circuit) > 0
    for op in routed_circuit.all_operations():
        assert cirq.num_qubits(op) <= 2

# === Segment 18 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_circuit_brute_force_strategy_s18_1():
    """Test that route_circuit executes the brute force strategy for complex routing."""
    device_graph = nx.Graph()
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit([cirq.CX(q0, q2), cirq.CX(q1, q3), cirq.CX(q0, q3)])
    routed_circuit, qubit_mapping, inverse_mapping = router.route_circuit(circuit)
    assert isinstance(routed_circuit, cirq.Circuit)
    assert isinstance(qubit_mapping, dict)
    assert isinstance(inverse_mapping, dict)
    assert len(routed_circuit) > 0
    for op in routed_circuit.all_operations():
        assert cirq.num_qubits(op) <= 2

# === Segment 19 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_circuit_with_tag_inserted_swaps_s19_1():
    """Test that route_circuit reaches line 435 with tag_inserted_swaps=True."""
    device_graph = nx.Graph()
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit([cirq.CX(q0, q2), cirq.CX(q1, q2)])
    routed_circuit, qubit_mapping, inverse_mapping = router.route_circuit(circuit, tag_inserted_swaps=True)
    assert isinstance(routed_circuit, cirq.Circuit)
    assert isinstance(qubit_mapping, dict)
    assert isinstance(inverse_mapping, dict)
    assert len(routed_circuit.all_qubits()) == 3
    has_routing_swap_tags = any((any((cirq.ops.RoutingSwapTag() in op.tags for op in moment)) for moment in routed_circuit))

# === Segment 20 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_circuit_with_minimal_device_for_optimal_swap_break_s20_1():
    """Test that _choose_optimal_swap reaches line 510 with minimal device."""
    device_graph = nx.Graph()
    q0, q1 = cirq.LineQubit.range(2)
    device_graph.add_edge(q0, q1)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit([cirq.CX(q0, q1)])
    context = cirq.TransformerContext(deep=True)
    routed_circuit, qubit_mapping, inverse_mapping = router.route_circuit(circuit, context=context)
    assert isinstance(routed_circuit, cirq.Circuit)
    assert isinstance(qubit_mapping, dict)
    assert isinstance(inverse_mapping, dict)
    assert len(routed_circuit.all_qubits()) == 2

# === Segment 21 ===
import cirq
import networkx as nx
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_route_circuit_with_single_swap_option_for_break_s21_1():
    """Test that _choose_optimal_swap reaches line 510 when sigma has length <= 1."""
    device_graph = nx.Graph()
    q0, q1 = cirq.LineQubit.range(2)
    device_graph.add_edge(q0, q1)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit([cirq.CX(q0, q1), cirq.CX(q1, q0)])
    context = cirq.TransformerContext(deep=True)
    routed_circuit, qubit_mapping, inverse_mapping = router.route_circuit(circuit, context=context)
    assert isinstance(routed_circuit, cirq.Circuit)
    assert isinstance(qubit_mapping, dict)
    assert isinstance(inverse_mapping, dict)
    assert len(routed_circuit.all_qubits()) == 2
