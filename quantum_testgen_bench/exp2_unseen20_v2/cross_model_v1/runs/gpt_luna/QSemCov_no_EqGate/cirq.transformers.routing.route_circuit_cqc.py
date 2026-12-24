# === Segment 0 ===
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
from cirq.transformers.routing.mapping_manager import MappingManager

def _identity_mapper(qubits):
    """Return a deterministic mapper with a prescribed initial placement."""
    from unittest.mock import Mock
    return Mock(initial_mapping=Mock(return_value={q: q for q in qubits}))

def _physical_state(logical_state, logical_to_physical, qubits):
    """Express a logical state in the device's qubit order."""
    logical_axis = {q: i for i, q in enumerate(qubits)}
    inverse = {physical: logical for logical, physical in logical_to_physical.items()}
    axes = [logical_axis[inverse[physical]] for physical in qubits]
    return logical_state.reshape((2,) * len(qubits)).transpose(axes).reshape(-1)

def test_disjoint_pair_combinations_excludes_overlaps_and_preserves_order_s0_1():
    pairs = [(0, 1), (1, 2), (2, 3), (0, 2)]
    assert _disjoint_nc2_combinations(pairs) == [((0, 1), (2, 3))]
    assert _disjoint_nc2_combinations([(0, 1), (1, 2)]) == []

def test_timestep_factorization_and_multiqubit_measurement_branches_s0_2():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.CZ(q[0], q[1]), cirq.X(q[2])]), cirq.Moment([cirq.CNOT(q[1], q[2])]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[cirq.CZ(q[0], q[1])], [cirq.CNOT(q[1], q[2])]]
    assert single == [[cirq.X(q[2])], []]
    terminal = cirq.Circuit(cirq.measure(*q, key='result'))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(terminal)
    assert two == [[]]
    assert single == [[cirq.measure(*q, key='result')]]
    intermediate = cirq.Circuit(cirq.Moment([cirq.measure(*q)]), cirq.Moment([cirq.X(q[0])]))
    _, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(intermediate)
    measurements = [op for step in single for op in step if cirq.is_measurement(op)]
    assert len(measurements) == 3
    assert {op.qubits[0] for op in measurements} == set(q)
    assert all((len(op.qubits) == 1 for op in measurements))
    keyed = cirq.Circuit(cirq.Moment([cirq.measure(*q, key='custom')]), cirq.Moment([cirq.X(q[0])]))
    with pytest.raises(ValueError, match='Intermediate measurements.*custom key'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(keyed)

def test_swap_cost_selection_and_brute_force_do_not_mutate_mapping_s0_3():
    q = cirq.LineQubit.range(3)
    mm = MappingManager(nx.path_graph(q), {v: v for v in q})
    a, b, c = (mm.logical_qid_to_int[v] for v in q)
    before = tuple(mm.logical_to_physical)
    assert RouteCQC._cost(mm, ((a, b),), [(a, c)]) == (1, 1)
    assert RouteCQC._cost(mm, ((b, c),), [(a, c), (a, b)]) == (2, 3)
    assert tuple(mm.logical_to_physical) == before
    candidates = [((a, b),), ((b, c),)]
    assert RouteCQC._choose_optimal_swap(mm, [[(a, c)], [(a, b)]], 0, 2, candidates) == ((a, b),)
    assert RouteCQC._choose_optimal_swap(mm, [[(a, c)]], 0, 1, candidates) is None
    assert RouteCQC._brute_force_strategy(mm, [[(a, c)]], 0) == ((a, b),)
    assert tuple(mm.logical_to_physical) == before

def test_invalid_three_qubit_gate_deep_unrolling_and_graph_equality_s0_4():
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    router = RouteCQC(graph)
    with pytest.raises(ValueError, match='only have ops that act on 1 or 2 qubits'):
        router.route_circuit(cirq.Circuit(cirq.CCZ(*q)), initial_mapper=_identity_mapper(q))
    nested = cirq.Circuit(cirq.CircuitOperation(cirq.FrozenCircuit(cirq.CZ(q[0], q[2]))))
    routed, initial, final = router.route_circuit(nested, initial_mapper=_identity_mapper(q), context=cirq.TransformerContext(deep=True))
    assert initial == {v: v for v in q}
    assert set(final.values()) == set(q)
    assert all((len(op.qubits) != 2 or graph.has_edge(*op.qubits) for op in routed.all_operations()))
    assert router == RouteCQC(nx.path_graph(q))
    assert router != RouteCQC(nx.complete_graph(q))
    assert 'RouteCQC' in repr(router)

# === Segment 1 ===
import networkx as nx
import numpy as np
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def _identity_mapper_s1(qubits):
    """Return a deterministic mapper with a prescribed initial placement."""
    from unittest.mock import Mock
    return Mock(initial_mapping=Mock(return_value={q: q for q in qubits}))

def _physical_state_s1(logical_state, logical_to_physical, qubits):
    """Express a logical state in the device's qubit order."""
    logical_axis = {q: i for i, q in enumerate(qubits)}
    inverse = {physical: logical for logical, physical in logical_to_physical.items()}
    axes = [logical_axis[inverse[physical]] for physical in qubits]
    return logical_state.reshape((2,) * len(qubits)).transpose(axes).reshape(-1)

def test_routing_preserves_complex_state_and_reports_final_permutation_s1_1():
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    circuit = cirq.Circuit(cirq.H(q[0]), cirq.ZPowGate(exponent=0.37).on(q[1]), cirq.CNOT(q[0], q[2]), cirq.SWAP(q[0], q[1]), cirq.CZ(q[1], q[2]))
    router = RouteCQC(graph)
    routed, initial, final = router.route_circuit(circuit, initial_mapper=_identity_mapper_s1(q), tag_inserted_swaps=True)
    assert initial == {v: v for v in q}
    assert set(final) == set(q)
    assert set(final.values()) == set(q)
    assert all((len(op.qubits) != 2 or graph.has_edge(*op.qubits) for op in routed.all_operations()))
    tagged = [op for op in routed.all_operations() if any((isinstance(tag, cirq.RoutingSwapTag) for tag in op.tags))]
    assert tagged
    assert all((isinstance(op.gate, cirq.SwapPowGate) for op in tagged))
    rng = np.random.default_rng(42)
    state = rng.normal(size=8) + 1j * rng.normal(size=8)
    state /= np.linalg.norm(state)
    expected = cirq.unitary(circuit) @ state
    actual = cirq.unitary(routed) @ _physical_state_s1(state, initial, q)
    np.testing.assert_allclose(actual, _physical_state_s1(expected, final, q), atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(actual), 1, atol=1e-12)
    called = router(circuit, initial_mapper=_identity_mapper_s1(q))
    assert all((len(op.qubits) != 2 or graph.has_edge(*op.qubits) for op in called.all_operations()))
    assert cirq.unitary(called).shape == (8, 8)

def test_directional_swap_decomposition_uses_only_allowed_cnot_direction_s1_2():
    q = cirq.LineQubit.range(2)
    forward = nx.DiGraph([(q[0], q[1])])
    tagged_swap = cirq.SWAP(*q).with_tags(cirq.RoutingSwapTag())
    router = RouteCQC(forward)
    decomposed = router._replace_swaps_with_directional_decomposition(cirq.Circuit(tagged_swap), {tagged_swap})
    operations = list(decomposed.all_operations())
    cnots = [op for op in operations if op.gate == cirq.CNOT]
    hadamards = [op for op in operations if op.gate == cirq.H]
    assert len(operations) == 7
    assert len(cnots) == 3
    assert all((op.qubits == (q[0], q[1]) for op in cnots))
    assert len(hadamards) == 4
    assert all((cirq.RoutingSwapTag() in op.tags for op in operations))
    np.testing.assert_allclose(cirq.unitary(decomposed), cirq.unitary(cirq.Circuit(cirq.SWAP(*q))), atol=1e-12)
    untouched = router._replace_swaps_with_directional_decomposition(cirq.Circuit(cirq.SWAP(*q)), {tagged_swap})
    assert list(untouched.all_operations()) == [cirq.SWAP(*q)]
    bidirectional = RouteCQC(nx.DiGraph([(q[0], q[1]), (q[1], q[0])]))
    unchanged = bidirectional._replace_swaps_with_directional_decomposition(cirq.Circuit(tagged_swap), {tagged_swap})
    assert list(unchanged.all_operations()) == [tagged_swap]

# === Segment 2 ===
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC
from cirq.transformers.routing.mapping_manager import MappingManager

def test_choose_pair_of_swaps_returns_valid_disjoint_candidate_s2_1():
    qubits = cirq.LineQubit.range(4)
    graph = nx.Graph([(qubits[0], qubits[1]), (qubits[1], qubits[2]), (qubits[2], qubits[3])])
    mm = MappingManager(graph, {q: q for q in qubits})
    chosen = RouteCQC._choose_pair_of_swaps(mm, [[(0, 3), (1, 2)]], 0, 1)
    assert chosen is not None
    assert len(chosen) == 2
    assert len(set(chosen[0]) | set(chosen[1])) == 4

# === Segment 3 ===
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing.mapping_manager import MappingManager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

class _IdentityMapper:

    def initial_mapping(self, circuit):
        return {q: q for q in circuit.all_qubits()}

def _line_graph(qubits, *, directed=False):
    graph = nx.DiGraph() if directed else nx.Graph()
    graph.add_nodes_from(qubits)
    graph.add_edges_from(zip(qubits, qubits[1:]))
    return graph

def _permutation_matrix(qubits, initial_mapping, final_mapping):
    """Map output bits at initial locations to their final locations."""
    n = len(qubits)
    positions = {q: i for i, q in enumerate(qubits)}
    matrix = np.zeros((1 << n, 1 << n), dtype=complex)
    for column in range(1 << n):
        input_bits = [column >> n - 1 - i & 1 for i in range(n)]
        output_bits = [0] * n
        for logical, initial_physical in initial_mapping.items():
            output_bits[positions[final_mapping[logical]]] = input_bits[positions[initial_physical]]
        row = sum((bit << n - 1 - i for i, bit in enumerate(output_bits)))
        matrix[row, column] = 1
    return matrix

def _assert_routing_unitary(circuit, routed, qubits, initial_mapping, final_mapping):
    initially_placed = circuit.transform_qubits(lambda q: initial_mapping[q])
    reference = _permutation_matrix(qubits, initial_mapping, final_mapping) @ initially_placed.unitary(qubit_order=qubits)
    actual = routed.unitary(qubit_order=qubits)
    dimension = 1 << len(qubits)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    psi = np.zeros(dimension, dtype=complex)
    psi[0] = 0.6
    psi[-1] = 0.8 * np.exp(1j * np.pi / 3)
    expected = reference @ np.outer(psi, psi.conj()) @ reference.conj().T
    observed = actual @ np.outer(psi, psi.conj()) @ actual.conj().T
    np.testing.assert_allclose(observed, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_disjoint_pair_combinations_preserve_order_and_exclude_overlap_s3_1():
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]
    assert _disjoint_nc2_combinations(pairs) == [((0, 1), (2, 3)), ((1, 2), (3, 0))]
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_qsc_r1_routing_preserves_phase_rich_asymmetric_circuit_and_mapping_s3_2():
    q = cirq.LineQubit.range(3)
    graph = _line_graph(q)
    circuit = cirq.Circuit(cirq.T(q[0]), cirq.YPowGate(exponent=0.37)(q[1]), cirq.CZPowGate(exponent=0.73)(q[0], q[2]), cirq.XPowGate(exponent=0.41)(q[2]), cirq.CNOT(q[2], q[0]), cirq.ZPowGate(exponent=0.29)(q[1]))
    router = RouteCQC(graph)
    routed, initial, final = router.route_circuit(circuit, initial_mapper=_IdentityMapper(), tag_inserted_swaps=True)
    assert initial == {qubit: qubit for qubit in q}
    assert set(final) == set(q)
    assert set(final.values()) == set(q)
    assert all((len(op.qubits) != 2 or graph.has_edge(*op.qubits) for op in routed.all_operations()))
    swaps = [op for op in routed.all_operations() if isinstance(op.gate, cirq.SwapPowGate) and op.gate.exponent == 1]
    assert swaps
    assert all((cirq.RoutingSwapTag() in op.tags for op in swaps))
    _assert_routing_unitary(circuit, routed, q, initial, final)
    called = router(circuit, initial_mapper=_IdentityMapper())
    called_with_maps, called_initial, called_final = router.route_circuit(circuit, initial_mapper=_IdentityMapper())
    assert called_initial == initial
    assert called_final == final
    _assert_routing_unitary(circuit, called, q, called_initial, called_final)
    _assert_routing_unitary(circuit, called_with_maps, q, called_initial, called_final)

@pytest.mark.parametrize('edge_reversed', [False, True])
def test_qsc_r1_directional_swap_decomposition_preserves_tags_and_action_s3_3(edge_reversed):
    a, b = cirq.LineQubit.range(2)
    graph = nx.DiGraph()
    graph.add_nodes_from((a, b))
    graph.add_edge(b, a) if edge_reversed else graph.add_edge(a, b)
    router = RouteCQC(graph)
    tagged_swap = cirq.SWAP(a, b).with_tags(cirq.RoutingSwapTag())
    untouched = cirq.T(a)
    circuit = cirq.Circuit(tagged_swap, untouched)
    result = router._replace_swaps_with_directional_decomposition(circuit, {tagged_swap})
    operations = list(result.all_operations())
    assert len(operations) == 8
    assert sum((isinstance(op.gate, cirq.CNotPowGate) for op in operations)) == 3
    assert sum((isinstance(op.gate, cirq.HPowGate) for op in operations)) == 4
    assert sum((op == untouched for op in operations)) == 1
    assert all((cirq.RoutingSwapTag() in op.tags for op in operations if op != untouched))
    assert all((graph.has_edge(*op.qubits) for op in operations if isinstance(op.gate, cirq.CNotPowGate)))
    np.testing.assert_allclose(abs(np.trace(cirq.unitary(circuit).conj().T @ cirq.unitary(result))) / 4, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_bidirectional_or_unselected_swaps_are_not_decomposed_s3_4():
    a, b = cirq.LineQubit.range(2)
    swap = cirq.SWAP(a, b)
    bidirectional = nx.DiGraph([(a, b), (b, a)])
    one_way = nx.DiGraph([(a, b)])
    assert list(RouteCQC(bidirectional)._replace_swaps_with_directional_decomposition(cirq.Circuit(swap), {swap}).all_operations()) == [swap]
    assert list(RouteCQC(one_way)._replace_swaps_with_directional_decomposition(cirq.Circuit(swap), set()).all_operations()) == [swap]

def test_qsc_r1_directed_routing_only_uses_allowed_cnot_directions_s3_5():
    q = cirq.LineQubit.range(3)
    graph = _line_graph(q, directed=True)
    circuit = cirq.Circuit(cirq.T(q[1]), cirq.CNOT(q[0], q[2]))
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, initial_mapper=_IdentityMapper(), tag_inserted_swaps=True)
    assert any((cirq.RoutingSwapTag() in op.tags for op in routed.all_operations()))
    assert all((graph.has_edge(*op.qubits) for op in routed.all_operations() if isinstance(op.gate, cirq.CNotPowGate)))
    _assert_routing_unitary(circuit, routed, q, initial, final)

def test_qsc_r1_measurement_timesteps_and_invalid_operation_contracts_s3_6():
    q = cirq.LineQubit.range(3)
    router = RouteCQC(_line_graph(q))
    final_measurement = cirq.Circuit(cirq.X(q[0]), cirq.measure(*q, key='custom'))
    two, single = router._get_one_and_two_qubit_ops_as_timesteps(final_measurement)
    assert all((not timestep for timestep in two))
    assert cirq.measure(*q, key='custom') in [op for timestep in single for op in timestep]
    intermediate = cirq.Circuit(cirq.measure(*q), cirq.X(q[0]))
    _, single = router._get_one_and_two_qubit_ops_as_timesteps(intermediate)
    measurements = [op for timestep in single for op in timestep if cirq.is_measurement(op)]
    assert len(measurements) == 3
    assert {op.qubits[0] for op in measurements} == set(q)
    assert all((len(op.qubits) == 1 for op in measurements))
    with pytest.raises(ValueError, match='Intermediate measurements'):
        router._get_one_and_two_qubit_ops_as_timesteps(cirq.Circuit(cirq.measure(*q, key='custom'), cirq.X(q[0])))
    with pytest.raises(ValueError, match='only have ops that act on 1 or 2'):
        router.route_circuit(cirq.Circuit(cirq.CCX(*q)))

def test_qsc_r1_router_equality_compares_device_graphs_s3_7():
    q = cirq.LineQubit.range(3)
    path = _line_graph(q)
    same_path = _line_graph(q)
    triangle = nx.Graph(path)
    triangle.add_edge(q[0], q[2])
    assert RouteCQC(path) == RouteCQC(same_path)
    assert RouteCQC(path) != RouteCQC(triangle)

# === Segment 4 ===
import cirq
import networkx as nx
import numpy as np
from cirq.transformers.routing.mapping_manager import MappingManager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

class _IdentityMapper_s4:

    def initial_mapping(self, circuit):
        return {q: q for q in circuit.all_qubits()}

def _line_graph_s4(qubits):
    graph = nx.Graph()
    graph.add_nodes_from(qubits)
    graph.add_edges_from(zip(qubits, qubits[1:]))
    return graph

def _undirected_swap(swap):
    return tuple(sorted(map(int, swap)))

def _permutation_matrix_s4(qubits, initial_mapping, final_mapping):
    positions = {q: i for i, q in enumerate(qubits)}
    n = len(qubits)
    matrix = np.zeros((1 << n, 1 << n), dtype=complex)
    for column in range(1 << n):
        input_bits = [column >> n - 1 - i & 1 for i in range(n)]
        output_bits = [0] * n
        for logical, initial_physical in initial_mapping.items():
            output_bits[positions[final_mapping[logical]]] = input_bits[positions[initial_physical]]
        row = sum((bit << n - 1 - i for i, bit in enumerate(output_bits)))
        matrix[row, column] = 1
    return matrix

def test_qsc_r1_deep_context_unrolls_circuit_operations_s4_1():
    q = cirq.LineQubit.range(2)
    inner = cirq.FrozenCircuit(cirq.T(q[0]), cirq.CNOT(q[0], q[1]))
    circuit = cirq.Circuit(cirq.CircuitOperation(inner))
    router = RouteCQC(_line_graph_s4(q))
    routed, initial, final = router.route_circuit(circuit, initial_mapper=_IdentityMapper_s4(), context=cirq.TransformerContext(deep=True))
    assert initial == final == {qubit: qubit for qubit in q}
    assert set(routed.all_qubits()) == set(q)
    assert all((len(op.qubits) in (1, 2) for op in routed.all_operations()))
    reference = _permutation_matrix_s4(q, initial, final) @ cirq.Circuit(inner).unitary(qubit_order=q)
    actual = routed.unitary(qubit_order=q)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 4, 1.0, rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0, 0, 0.8 * np.exp(1j * np.pi / 3)])
    rho = np.outer(psi, psi.conj())
    np.testing.assert_allclose(actual @ rho @ actual.conj().T, reference @ rho @ reference.conj().T, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing import line_initial_mapper
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def _basis_permutation(logical_qubits, physical_qubits, logical_to_physical):
    """Map computational-basis columns in logical order to physical order."""
    n = len(logical_qubits)
    assert len(physical_qubits) == n
    assert set(logical_to_physical) == set(logical_qubits)
    assert set(logical_to_physical.values()) == set(physical_qubits)
    physical_position = {q: i for i, q in enumerate(physical_qubits)}
    permutation = np.zeros((1 << n, 1 << n), dtype=complex)
    for logical_basis in range(1 << n):
        physical_basis = 0
        for i, q in enumerate(logical_qubits):
            bit = logical_basis >> n - 1 - i & 1
            physical_basis |= bit << n - 1 - physical_position[logical_to_physical[q]]
        permutation[physical_basis, logical_basis] = 1
    return permutation

def _assert_routing_unitary_and_state(circuit, routed, initial_mapping, swap_mapping):
    logical_qubits = sorted(circuit.all_qubits())
    physical_qubits = sorted(routed.all_qubits())
    assert set(swap_mapping) == set(initial_mapping.values())
    assert set(swap_mapping.values()) == set(initial_mapping.values())
    initial_permutation = _basis_permutation(logical_qubits, physical_qubits, initial_mapping)
    final_permutation = _basis_permutation(logical_qubits, physical_qubits, {q: swap_mapping[initial_mapping[q]] for q in logical_qubits})
    expected = circuit.unitary(qubit_order=logical_qubits)
    physical_unitary = routed.unitary(qubit_order=physical_qubits)
    recovered = final_permutation.conj().T @ physical_unitary @ initial_permutation
    overlap = np.trace(expected.conj().T @ recovered) / expected.shape[0]
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(recovered * np.conj(overlap) / abs(overlap), expected, rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(42)
    psi = rng.normal(size=expected.shape[0]) + 1j * rng.normal(size=expected.shape[0])
    psi /= np.linalg.norm(psi)
    expected_output = expected @ psi
    actual_output = final_permutation.conj().T @ (physical_unitary @ initial_permutation @ psi)
    np.testing.assert_allclose(np.outer(actual_output, actual_output.conj()), np.outer(expected_output, expected_output.conj()), rtol=1e-06, atol=1e-07)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    observable = np.array([[1.0]], dtype=complex)
    for i in range(len(logical_qubits)):
        observable = np.kron(observable, y if i == 1 else np.eye(2))
    np.testing.assert_allclose(np.vdot(actual_output, observable @ actual_output), np.vdot(expected_output, observable @ expected_output), rtol=1e-06, atol=1e-07)

def test_qsc_r2_default_line_mapper_preserves_complex_circuit_s5_1(monkeypatch):
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    rng = np.random.default_rng(42)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    unitary, r = np.linalg.qr(z)
    unitary *= np.diag(r) / np.abs(np.diag(r))
    circuit = cirq.Circuit(cirq.Moment([cirq.MatrixGate(unitary).on(q[0]), cirq.YPowGate(exponent=0.73).on(q[1])]), cirq.CZPowGate(exponent=0.37).on(q[0], q[2]), cirq.XPowGate(exponent=0.41).on(q[2]))
    real_mapper = line_initial_mapper.LineInitialMapper
    expected_initial = real_mapper(graph).initial_mapping(circuit)
    constructed_with = []

    def recording_mapper(device_graph):
        constructed_with.append(device_graph)
        return real_mapper(device_graph)
    monkeypatch.setattr(line_initial_mapper, 'LineInitialMapper', recording_mapper)
    routed, initial_mapping, swap_mapping = RouteCQC(graph).route_circuit(circuit)
    assert constructed_with == [graph]
    assert initial_mapping == expected_initial
    assert set(initial_mapping) == set(q)
    assert len(set(initial_mapping.values())) == 3
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            assert graph.has_edge(*op.qubits)
    _assert_routing_unitary_and_state(circuit, routed, initial_mapping, swap_mapping)

def test_qsc_r2_no_heuristic_choice_uses_brute_force_and_tracks_swap_s5_2():
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    circuit = cirq.Circuit(cirq.Moment([cirq.YPowGate(exponent=0.73).on(q[1]), cirq.CZPowGate(exponent=0.37).on(q[0], q[2])]), cirq.XPowGate(exponent=0.41).on(q[0]))

    class NoHeuristicChoice(RouteCQC):
        attempts = []
        fallback_results = []

        @classmethod
        def _choose_single_swap(cls, mm, two_qubit_ops, timestep, lookahead_radius):
            cls.attempts.append(('single', timestep))
            return None

        @classmethod
        def _choose_pair_of_swaps(cls, mm, two_qubit_ops, timestep, lookahead_radius):
            cls.attempts.append(('pair', timestep))
            return None

        @classmethod
        def _brute_force_strategy(cls, mm, two_qubit_ops, timestep):
            result = RouteCQC._brute_force_strategy(mm, two_qubit_ops, timestep)
            cls.fallback_results.append((timestep, result))
            return result
    routed, initial_mapping, swap_mapping = NoHeuristicChoice(graph).route_circuit(circuit, initial_mapper=cirq.HardCodedInitialMapper({qubit: qubit for qubit in q}), tag_inserted_swaps=True, lookahead_radius=1)
    assert NoHeuristicChoice.attempts == [('single', 0), ('pair', 0)]
    assert NoHeuristicChoice.fallback_results == [(0, ((0, 1),))]
    assert initial_mapping == {qubit: qubit for qubit in q}
    assert swap_mapping == {q[0]: q[1], q[1]: q[0], q[2]: q[2]}
    tagged_swaps = [op for op in routed.all_operations() if any((isinstance(tag, cirq.RoutingSwapTag) for tag in op.tags))]
    assert len(tagged_swaps) == 1
    assert tagged_swaps[0].qubits == (q[0], q[1])
    np.testing.assert_allclose(cirq.unitary(tagged_swaps[0]), np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex), rtol=1e-06, atol=1e-07)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            assert graph.has_edge(*op.qubits)
    _assert_routing_unitary_and_state(circuit, routed, initial_mapping, swap_mapping)

def test_qsc_r2_rejects_three_qubit_gate_before_constructing_default_mapper_s5_3(monkeypatch):
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    circuit = cirq.Circuit(cirq.CCX(*q))
    mapper_calls = []

    def recording_mapper(device_graph):
        mapper_calls.append(device_graph)
        return line_initial_mapper.LineInitialMapper(device_graph)
    monkeypatch.setattr(line_initial_mapper, 'LineInitialMapper', recording_mapper)
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        RouteCQC(graph).route_circuit(circuit)
    assert mapper_calls == []
