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

def _basis_permutation(logical_qubits, physical_qubits, logical_to_physical):
    """Map computational-basis columns in logical order to physical order."""
    n = len(logical_qubits)
    physical_positions = {q: i for i, q in enumerate(physical_qubits)}
    permutation = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for logical_index in range(2 ** n):
        logical_bits = [logical_index >> n - 1 - i & 1 for i in range(n)]
        physical_bits = [0] * n
        for qubit, bit in zip(logical_qubits, logical_bits):
            physical_bits[physical_positions[logical_to_physical[qubit]]] = bit
        physical_index = sum((bit << n - 1 - i for i, bit in enumerate(physical_bits)))
        permutation[physical_index, logical_index] = 1
    return permutation

def test_qsc_r1_disjoint_pairs_exclude_every_shared_endpoint_s3_1():
    pairs = [(0, 1), (1, 2), (2, 3), (4, 5)]
    assert _disjoint_nc2_combinations(pairs) == [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((1, 2), (4, 5)), ((2, 3), (4, 5))]
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_qsc_r1_complex_asymmetric_circuit_is_routed_with_correct_final_permutation_s3_2():
    q = cirq.LineQubit.range(3)
    graph = nx.path_graph(q)
    circuit = cirq.Circuit(cirq.T(q[0]), cirq.YPowGate(exponent=0.37).on(q[1]), cirq.CNotPowGate(exponent=0.73).on(q[0], q[1]), cirq.ISwapPowGate(exponent=0.41).on(q[0], q[2]), cirq.ZPowGate(exponent=0.29).on(q[2]), cirq.CZPowGate(exponent=0.67).on(q[1], q[2]), cirq.XPowGate(exponent=0.23).on(q[0]))
    routed, initial, final = RouteCQC(graph).route_circuit(circuit, tag_inserted_swaps=True)
    assert set(initial) == set(q)
    assert set(initial.values()) == set(q)
    assert set(final) == set(q)
    assert set(final.values()) == set(q)
    assert any((isinstance(op.gate, cirq.SwapPowGate) and cirq.RoutingSwapTag() in op.tags for op in routed.all_operations()))
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            assert graph.has_edge(*op.qubits)
    p_initial = _basis_permutation(q, q, initial)
    p_final = _basis_permutation(q, q, {logical: final[initial[logical]] for logical in q})
    u_ref = circuit.unitary(qubit_order=q)
    u_routed = routed.unitary(qubit_order=q)
    expected = p_final @ u_ref @ p_initial.conj().T
    np.testing.assert_allclose(abs(np.trace(expected.conj().T @ u_routed)) / 8, 1.0, rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(42)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    actual_state = u_routed @ (p_initial @ psi)
    reference_state = p_final @ (u_ref @ psi)
    np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(reference_state, reference_state.conj()), rtol=1e-06, atol=1e-07)
    odd_y = np.kron(np.kron(cirq.unitary(cirq.I), cirq.unitary(cirq.Y)), cirq.unitary(cirq.X))
    np.testing.assert_allclose(np.vdot(actual_state, odd_y @ actual_state), np.vdot(reference_state, odd_y @ reference_state), rtol=1e-06, atol=1e-07)

def test_qsc_r1_directional_swap_decomposition_preserves_complex_gate_action_and_tags_s3_3():
    a, b = cirq.LineQubit.range(2)
    tagged_swap = cirq.SWAP(a, b).with_tags(cirq.RoutingSwapTag())
    circuit = cirq.Circuit(cirq.Moment([cirq.T(a)]), cirq.Moment([tagged_swap]), cirq.Moment([cirq.YPowGate(exponent=0.37).on(b)]))
    for edge in [(a, b), (b, a)]:
        router = RouteCQC(nx.DiGraph([edge]))
        decomposed = router._replace_swaps_with_directional_decomposition(circuit, {tagged_swap})
        operations = list(decomposed.all_operations())
        assert sum((op.gate == cirq.CNOT for op in operations)) == 3
        assert sum((op.gate == cirq.H for op in operations)) == 4
        assert not any((isinstance(op.gate, cirq.SwapPowGate) for op in operations))
        for op in operations:
            if op.gate in (cirq.CNOT, cirq.H):
                assert cirq.RoutingSwapTag() in op.tags
            if op.gate == cirq.CNOT:
                assert op.qubits == edge
        np.testing.assert_allclose(decomposed.unitary(qubit_order=[a, b]), circuit.unitary(qubit_order=[a, b]), rtol=1e-06, atol=1e-07)
    unmarked = cirq.SWAP(a, b)
    unchanged = RouteCQC(nx.DiGraph([(a, b)]))._replace_swaps_with_directional_decomposition(cirq.Circuit(unmarked), set())
    assert list(unchanged.all_operations()) == [unmarked]
    np.testing.assert_allclose(unchanged.unitary(qubit_order=[a, b]), cirq.unitary(cirq.SWAP), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_timestep_contract_and_invalid_three_qubit_operations_s3_4():
    q = cirq.LineQubit.range(3)
    router = RouteCQC(nx.path_graph(q))
    intermediate = cirq.Circuit(cirq.Moment([cirq.measure(*q)]), cirq.Moment([cirq.T(q[0])]))
    two, single = router._get_one_and_two_qubit_ops_as_timesteps(intermediate)
    assert all((not step for step in two))
    measurements = [op for step in single for op in step if cirq.is_measurement(op)]
    assert len(measurements) == 3
    assert {op.qubits for op in measurements} == {(qubit,) for qubit in q}
    terminal = cirq.Circuit(cirq.Moment([cirq.measure(*q, key='joint')]))
    _, terminal_single = router._get_one_and_two_qubit_ops_as_timesteps(terminal)
    assert [op for step in terminal_single for op in step] == [cirq.measure(*q, key='joint')]
    custom_intermediate = cirq.Circuit(cirq.Moment([cirq.measure(*q, key='joint')]), cirq.Moment([cirq.T(q[0])]))
    with pytest.raises(ValueError, match='Intermediate measurements.*custom key'):
        router.route_circuit(custom_intermediate)
    with pytest.raises(ValueError, match='only have ops that act on 1 or 2 qubits'):
        router.route_circuit(cirq.Circuit(cirq.CCZ(*q)))

def test_qsc_r1_cost_is_quantitative_and_restores_mapping_s3_5():
    q = cirq.LineQubit.range(4)
    mm = MappingManager(nx.path_graph(q), {qubit: qubit for qubit in q})
    logical = mm.logical_qid_to_int
    pair = (logical[q[0]], logical[q[3]])
    swap = (logical[q[0]], logical[q[1]])
    before = tuple(mm.logical_to_physical)
    assert mm.dist_on_device(*pair, undirected=True) == 3
    assert RouteCQC._cost(mm, (swap,), [pair]) == (2, 2)
    assert tuple(mm.logical_to_physical) == before
    assert RouteCQC._cost(mm, (), [pair]) == (3, 3)
    assert tuple(mm.logical_to_physical) == before
    path = mm.shortest_path(*pair, undirected=True)
    assert RouteCQC._brute_force_strategy(mm, [[pair]], 0) == tuple(((path[0], path[i + 1]) for i in range(len(path) - 2)))
    assert tuple(mm.logical_to_physical) == before

# === Segment 4 ===
import cirq
import networkx as nx
import numpy as np
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_qsc_r1_directional_swap_decomposition_preserves_complex_gate_action_and_tags_s4_1():
    a, b = cirq.LineQubit.range(2)
    tagged_swap = cirq.SWAP(a, b).with_tags(cirq.RoutingSwapTag())
    circuit = cirq.Circuit(cirq.Moment([cirq.T(a)]), cirq.Moment([tagged_swap]), cirq.Moment([cirq.YPowGate(exponent=0.37).on(b)]))
    pauli_p = np.kron(np.eye(2), cirq.unitary(cirq.Y))
    pauli_q = np.kron(cirq.unitary(cirq.Y), np.eye(2))

    def pauli_transfer(unitary):
        return np.real(np.trace(unitary.conj().T @ pauli_p @ unitary @ pauli_q)) / 4
    reference = circuit.unitary(qubit_order=[a, b])
    for edge in [(a, b), (b, a)]:
        router = RouteCQC(nx.DiGraph([edge]))
        decomposed = router._replace_swaps_with_directional_decomposition(circuit, {tagged_swap})
        operations = list(decomposed.all_operations())
        assert sum((op.gate == cirq.CNOT for op in operations)) == 3
        assert sum((op.gate == cirq.H for op in operations)) == 4
        assert not any((isinstance(op.gate, cirq.SwapPowGate) for op in operations))
        for op in operations:
            if op.gate in (cirq.CNOT, cirq.H):
                assert cirq.RoutingSwapTag() in op.tags
            if op.gate == cirq.CNOT:
                assert op.qubits == edge
        actual = decomposed.unitary(qubit_order=[a, b])
        np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 4, 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(pauli_transfer(actual), pauli_transfer(reference), rtol=1e-06, atol=1e-07)
    unmarked = cirq.SWAP(a, b)
    unchanged = RouteCQC(nx.DiGraph([(a, b)]))._replace_swaps_with_directional_decomposition(cirq.Circuit(unmarked), set())
    assert list(unchanged.all_operations()) == [unmarked]
    actual = unchanged.unitary(qubit_order=[a, b])
    reference = cirq.unitary(cirq.SWAP)
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 4, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(pauli_transfer(actual), pauli_transfer(reference), rtol=1e-06, atol=1e-07)
