import itertools

import networkx as nx
import numpy as np
import pytest

import cirq
from cirq.transformers.routing import mapping_manager
from cirq.transformers.routing.route_circuit_cqc import (
    RouteCQC,
    _disjoint_nc2_combinations,
)


def line_device(n):
    return nx.Graph([(cirq.LineQubit(i), cirq.LineQubit(i + 1)) for i in range(n - 1)])


def directed_cycle(n):
    return nx.DiGraph([(cirq.LineQubit(i), cirq.LineQubit((i + 1) % n)) for i in range(n)])


def assert_all_two_qubit_ops_adjacent(circuit, device):
    for op in circuit.all_operations():
        if len(op.qubits) == 2:
            assert device.has_edge(*op.qubits)


# ---------------------------------------------------------------------------
# _disjoint_nc2_combinations
# ---------------------------------------------------------------------------
def test_disjoint_nc2_combinations_basic():
    q = [*range(5)]
    result = _disjoint_nc2_combinations([(q[0], q[1]), (q[2], q[3]), (q[1], q[4])])
    assert result == [((q[0], q[1]), (q[2], q[3])), ((q[2], q[3]), (q[1], q[4]))]


def test_disjoint_nc2_combinations_empty_and_single():
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []


def test_disjoint_nc2_combinations_all_overlapping():
    assert _disjoint_nc2_combinations([(0, 1), (1, 2), (2, 0)]) == []


def test_disjoint_nc2_combinations_all_disjoint():
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == list(itertools.combinations(pairs, 2))
    assert len(result) == 3


def test_disjoint_nc2_combinations_returns_list():
    result = _disjoint_nc2_combinations([(0, 1), (2, 3)])
    assert isinstance(result, list)
    assert result == [((0, 1), (2, 3))]


# ---------------------------------------------------------------------------
# RouteCQC construction / dunder methods
# ---------------------------------------------------------------------------
def test_init_stores_device_graph():
    device = line_device(3)
    router = RouteCQC(device)
    assert router.device_graph is device


def test_eq_same_graph():
    assert RouteCQC(line_device(3)) == RouteCQC(line_device(3))


def test_eq_different_graph():
    assert RouteCQC(line_device(3)) != RouteCQC(line_device(4))


def test_eq_directed_vs_undirected():
    assert RouteCQC(line_device(3)) != RouteCQC(directed_cycle(3))


def test_repr_contains_class_name_and_graph():
    router = RouteCQC(line_device(3))
    r = repr(router)
    assert r.startswith('cirq.RouteCQC(nx.Graph(')
    assert 'LineQubit' in r


# ---------------------------------------------------------------------------
# route_circuit / __call__ basic behavior
# ---------------------------------------------------------------------------
def test_call_returns_circuit():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    router = RouteCQC(device)
    routed = router(circuit)
    assert isinstance(routed, cirq.AbstractCircuit)


def test_call_matches_route_circuit():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2])])
    router = RouteCQC(device)
    routed_call = router(circuit)
    routed_rc, _, _ = router.route_circuit(circuit)
    assert routed_call == routed_rc


def test_route_circuit_returns_three_values():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    result = RouteCQC(device).route_circuit(circuit)
    assert len(result) == 3
    routed, initial_map, swap_map = result
    assert isinstance(routed, cirq.AbstractCircuit)
    assert isinstance(initial_map, dict)
    assert isinstance(swap_map, dict)


def test_route_circuit_empty_circuit():
    device = line_device(3)
    circuit = cirq.Circuit()
    routed, initial_map, swap_map = RouteCQC(device).route_circuit(circuit)
    assert len(routed) == 0
    assert initial_map == {}
    assert swap_map == {}


def test_route_circuit_single_qubit_only():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.Y(q[1]), cirq.Z(q[2]))
    routed, _, _ = RouteCQC(device).route_circuit(circuit)
    assert len(list(routed.all_operations())) == 3


def test_route_circuit_adjacent_ops_no_swaps():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    # Use a custom mapper that places all qubits adjacently so no swaps are needed.
    class FixedMapper(cirq.AbstractInitialMapper):
        def initial_mapping(self, circuit):
            return {q[0]: cirq.LineQubit(0), q[1]: cirq.LineQubit(1), q[2]: cirq.LineQubit(2)}

    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]), cirq.CNOT(q[1], q[2]))
    routed, _, swap_map = RouteCQC(device).route_circuit(
        circuit, initial_mapper=FixedMapper()
    )
    assert_all_two_qubit_ops_adjacent(routed, device)
    # no swaps inserted -> swap map is identity
    for k, v in swap_map.items():
        assert k == v


def test_route_circuit_inserts_swaps_and_preserves_unitary():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    circuit = cirq.Circuit(
        [cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]), cirq.CNOT(q[0], q[2])]
    )
    routed, initial_map, swap_map = RouteCQC(device).route_circuit(circuit)
    assert_all_two_qubit_ops_adjacent(routed, device)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_route_circuit_initial_map_covers_used_qubits():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]))
    routed, initial_map, _ = RouteCQC(device).route_circuit(circuit)
    # every logical qubit used in the circuit must be mapped
    for op in circuit.all_operations():
        for qubit in op.qubits:
            assert qubit in initial_map
    # physical targets must be device qubits
    for phys in initial_map.values():
        assert phys in device.nodes


def test_route_circuit_swap_map_is_permutation():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    circuit = cirq.Circuit(
        [cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]), cirq.CNOT(q[0], q[2])]
    )
    _, _, swap_map = RouteCQC(device).route_circuit(circuit)
    assert sorted(swap_map.keys()) == sorted(swap_map.values())


# ---------------------------------------------------------------------------
# tag_inserted_swaps
# ---------------------------------------------------------------------------
def test_tag_inserted_swaps_true():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    circuit = cirq.Circuit(
        [cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]), cirq.CNOT(q[0], q[2])]
    )
    routed, _, _ = RouteCQC(device).route_circuit(circuit, tag_inserted_swaps=True)
    swaps = [op for op in routed.all_operations() if isinstance(op.gate, cirq.SwapPowGate)]
    assert swaps
    for op in swaps:
        assert any(isinstance(t, cirq.RoutingSwapTag) for t in op.tags)


def test_tag_inserted_swaps_false():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    circuit = cirq.Circuit(
        [cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]), cirq.CNOT(q[0], q[2])]
    )
    routed, _, _ = RouteCQC(device).route_circuit(circuit, tag_inserted_swaps=False)
    swaps = [op for op in routed.all_operations() if isinstance(op.gate, cirq.SwapPowGate)]
    assert swaps
    for op in swaps:
        assert not any(isinstance(t, cirq.RoutingSwapTag) for t in op.tags)


# ---------------------------------------------------------------------------
# lookahead_radius
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('radius', [0, 1, 2, 8, 100])
def test_lookahead_radius_variants(radius):
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    circuit = cirq.Circuit(
        [cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]), cirq.CNOT(q[0], q[2])]
    )
    routed, initial_map, swap_map = RouteCQC(device).route_circuit(
        circuit, lookahead_radius=radius
    )
    assert_all_two_qubit_ops_adjacent(routed, device)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


# ---------------------------------------------------------------------------
# initial_mapper
# ---------------------------------------------------------------------------
def test_initial_mapper_used():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    mapper = cirq.LineInitialMapper(device)
    routed, initial_map, _ = RouteCQC(device).route_circuit(
        circuit, initial_mapper=mapper
    )
    assert set(initial_map.keys()) == {q[0], q[2]}
    assert set(initial_map.values()) <= set(device.nodes)


def test_custom_initial_mapper():
    q = cirq.LineQubit.range(3)
    device = line_device(3)

    class FixedMapper(cirq.AbstractInitialMapper):
        def initial_mapping(self, circuit):
            return {q[0]: cirq.LineQubit(0), q[2]: cirq.LineQubit(1)}

    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    routed, initial_map, _ = RouteCQC(device).route_circuit(
        circuit, initial_mapper=FixedMapper()
    )
    assert initial_map == {q[0]: cirq.LineQubit(0), q[2]: cirq.LineQubit(1)}


# ---------------------------------------------------------------------------
# error conditions
# ---------------------------------------------------------------------------
def test_raises_on_three_qubit_op():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    circuit = cirq.Circuit(cirq.CCX(*q))
    with pytest.raises(ValueError, match="1 or 2 qubits"):
        RouteCQC(device).route_circuit(circuit)


def test_raises_on_four_qubit_op():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    circuit = cirq.Circuit(cirq.CCX(*q[:3]), cirq.CNOT(q[0], q[3]))
    with pytest.raises(ValueError, match="1 or 2 qubits"):
        RouteCQC(device).route_circuit(circuit)


def test_raises_on_circuit_op_with_deep():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    sub = cirq.FrozenCircuit(cirq.CCX(*q))
    circuit = cirq.Circuit(cirq.CircuitOperation(sub))
    with pytest.raises(ValueError, match="1 or 2 qubits"):
        RouteCQC(device).route_circuit(circuit, context=cirq.TransformerContext(deep=True))


def test_raises_on_circuit_op_without_deep():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    sub = cirq.FrozenCircuit(cirq.CCX(*q))
    circuit = cirq.Circuit(cirq.CircuitOperation(sub))
    with pytest.raises(ValueError, match="1 or 2 qubits"):
        RouteCQC(device).route_circuit(circuit)


def test_intermediate_measurement_custom_key_raises():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    circuit = cirq.Circuit(
        cirq.measure(*q, key='m'), cirq.X(q[0]), cirq.measure(*q, key='m2')
    )
    with pytest.raises(ValueError, match="custom key"):
        RouteCQC(device).route_circuit(circuit)


# ---------------------------------------------------------------------------
# measurements
# ---------------------------------------------------------------------------
def test_final_three_qubit_measurement_allowed():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    circuit = cirq.Circuit(cirq.measure(*q, key='m'))
    routed, _, _ = RouteCQC(device).route_circuit(circuit)
    ops = list(routed.all_operations())
    assert len(ops) == 1
    assert cirq.is_measurement(ops[0])


def test_intermediate_measurement_default_key_split():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    circuit = cirq.Circuit(cirq.measure(*q), cirq.X(q[0]), cirq.measure(*q))
    routed, _, _ = RouteCQC(device).route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) >= 2


# ---------------------------------------------------------------------------
# directed graphs
# ---------------------------------------------------------------------------
def test_directed_graph_swap_decomposition():
    q = cirq.LineQubit.range(4)
    device = directed_cycle(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[2]), cirq.CNOT(q[1], q[3])])
    routed, initial_map, swap_map = RouteCQC(device).route_circuit(
        circuit, tag_inserted_swaps=True
    )
    # No SWAP gates should remain; they are decomposed into CNOTs.
    swaps = [op for op in routed.all_operations() if isinstance(op.gate, cirq.SwapPowGate)]
    assert not swaps
    # All two-qubit ops must respect edge direction.
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            assert device.has_edge(*op.qubits)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_directed_graph_no_swaps_needed():
    q = cirq.LineQubit.range(3)
    device = directed_cycle(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    routed, _, _ = RouteCQC(device).route_circuit(circuit)
    for op in routed.all_operations():
        if len(op.qubits) == 2:
            assert device.has_edge(*op.qubits)


# ---------------------------------------------------------------------------
# _get_one_and_two_qubit_ops_as_timesteps
# ---------------------------------------------------------------------------
def test_get_one_and_two_qubit_ops_as_timesteps():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(
        cirq.X(q[0]),
        cirq.CNOT(q[0], q[1]),
        cirq.CNOT(q[1], q[2]),
    )
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two) == len(single)
    # first timestep has the X and the first CNOT
    assert any(isinstance(op.gate, cirq.XPowGate) for op in single[0])
    assert any(isinstance(op.gate, cirq.CXPowGate) for op in two[0])


def test_get_one_and_two_qubit_ops_empty():
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(cirq.Circuit())
    assert two == []
    assert single == []


# ---------------------------------------------------------------------------
# _initial_candidate_swaps / _cost / _brute_force_strategy
# ---------------------------------------------------------------------------
def _make_mm(device, mapping):
    return mapping_manager.MappingManager(device, mapping)


def test_initial_candidate_swaps():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    mapping = {q[0]: cirq.LineQubit(0), q[1]: cirq.LineQubit(1), q[2]: cirq.LineQubit(2)}
    mm = _make_mm(device, mapping)
    # logical ints: q0->0, q1->1, q2->2
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 2)])
    # `edges(nbunch=...)` returns all edges incident to the involved physical qubits
    # {0, 2}, i.e. (0, 1) and (2, 1).
    assert set(candidates) == {(0, 1), (2, 1)}


def test_initial_candidate_swaps_returns_edges_incident_to_involved_qubits():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    mapping = {q[0]: cirq.LineQubit(0), q[1]: cirq.LineQubit(1), q[2]: cirq.LineQubit(2)}
    mm = _make_mm(device, mapping)
    # Involved physical qubits are {0, 1}; incident edges are (0,1) and (1,2).
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 1)])
    assert set(candidates) == {(0, 1), (1, 2)}


def test_initial_candidate_swaps_adjacent():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    mapping = {q[0]: cirq.LineQubit(0), q[1]: cirq.LineQubit(1), q[2]: cirq.LineQubit(2)}
    mm = _make_mm(device, mapping)
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 1)])
    assert (0, 1) in candidates or (1, 0) in candidates


def test_cost_returns_tuple():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    mapping = {q[0]: cirq.LineQubit(0), q[1]: cirq.LineQubit(1), q[2]: cirq.LineQubit(2)}
    mm = _make_mm(device, mapping)
    cost = RouteCQC._cost(mm, ((0, 1),), [(0, 2)])
    assert isinstance(cost, tuple)
    assert len(cost) == 2
    # cost should not mutate the mapping
    before = mm.logical_to_physical.copy()
    RouteCQC._cost(mm, ((0, 1),), [(0, 2)])
    assert np.array_equal(before, mm.logical_to_physical)


def test_brute_force_strategy_returns_tuple():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    mapping = {q[i]: cirq.LineQubit(i) for i in range(4)}
    mm = _make_mm(device, mapping)
    swaps = RouteCQC._brute_force_strategy(mm, [[(0, 3)]], 0)
    assert isinstance(swaps, tuple)
    # path from 0 to 3 is [0,1,2,3] -> swaps (0,1),(0,2)
    assert swaps == ((0, 1), (0, 2))


def test_choose_single_swap_returns_tuple_or_none():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    mapping = {q[i]: cirq.LineQubit(i) for i in range(4)}
    mm = _make_mm(device, mapping)
    result = RouteCQC._choose_single_swap(mm, [[(0, 3)]], 0, 8)
    assert result is None or isinstance(result, tuple)


def test_choose_pair_of_swaps_returns_tuple_or_none():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    mapping = {q[i]: cirq.LineQubit(i) for i in range(4)}
    mm = _make_mm(device, mapping)
    result = RouteCQC._choose_pair_of_swaps(mm, [[(0, 3)]], 0, 8)
    assert result is None or isinstance(result, tuple)


def test_choose_optimal_swap_empty_sigma():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    mapping = {q[i]: cirq.LineQubit(i) for i in range(3)}
    mm = _make_mm(device, mapping)
    # empty sigma -> sigma[0] would fail; but len(sigma) <= 1 breaks immediately
    # and returns sigma[0] which raises IndexError. Verify behavior.
    with pytest.raises(IndexError):
        RouteCQC._choose_optimal_swap(mm, [[(0, 1)]], 0, 8, [])


def test_choose_optimal_swap_single_candidate():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    mapping = {q[i]: cirq.LineQubit(i) for i in range(3)}
    mm = _make_mm(device, mapping)
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 2)]], 0, 8, [((0, 1),)])
    assert result == ((0, 1),)


# ---------------------------------------------------------------------------
# _replace_swaps_with_directional_decomposition
# ---------------------------------------------------------------------------
def test_replace_swaps_bidirectional_kept():
    q = cirq.LineQubit.range(2)
    device = line_device(2)
    router = RouteCQC(device)
    swap = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops = list(result.all_operations())
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.SwapPowGate)


def test_replace_swaps_unidirectional_decomposed():
    q = cirq.LineQubit.range(2)
    device = nx.DiGraph([(q[0], q[1])])
    router = RouteCQC(device)
    swap = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops = list(result.all_operations())
    # 3 CNOTs + 4 H gates
    assert len(ops) == 7
    cnots = [op for op in ops if isinstance(op.gate, cirq.CXPowGate)]
    hs = [op for op in ops if isinstance(op.gate, cirq.HPowGate)]
    assert len(cnots) == 3
    assert len(hs) == 4
    for op in cnots:
        assert device.has_edge(*op.qubits)


def test_replace_swaps_preserves_tags():
    q = cirq.LineQubit.range(2)
    device = nx.DiGraph([(q[0], q[1])])
    router = RouteCQC(device)
    swap = cirq.SWAP(q[0], q[1]).with_tags(cirq.RoutingSwapTag())
    circuit = cirq.Circuit(swap)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    for op in result.all_operations():
        assert any(isinstance(t, cirq.RoutingSwapTag) for t in op.tags)


def test_replace_swaps_non_routing_swap_untouched():
    q = cirq.LineQubit.range(2)
    device = nx.DiGraph([(q[0], q[1])])
    router = RouteCQC(device)
    swap = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap)
    # empty routing_swaps set -> nothing replaced
    result = router._replace_swaps_with_directional_decomposition(circuit, set())
    ops = list(result.all_operations())
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.SwapPowGate)


# ---------------------------------------------------------------------------
# randomized / invariant tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('seed', [0, 1, 2])
def test_random_circuit_routing_invariants(seed):
    rng = np.random.default_rng(seed)
    n = 5
    q = cirq.LineQubit.range(n)
    device = line_device(n)
    circuit = cirq.testing.random_circuit(q, n_moments=8, op_density=0.6, random_state=seed)
    routed, initial_map, swap_map = RouteCQC(device).route_circuit(circuit)
    assert_all_two_qubit_ops_adjacent(routed, device)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_routing_preserves_operation_count_of_two_qubit_gates():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    circuit = cirq.Circuit(
        [cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]), cirq.CNOT(q[0], q[2])]
    )
    routed, _, _ = RouteCQC(device).route_circuit(circuit)
    orig_cnots = sum(
        1 for op in circuit.all_operations() if isinstance(op.gate, cirq.CXPowGate)
    )
    routed_cnots = sum(
        1 for op in routed.all_operations() if isinstance(op.gate, cirq.CXPowGate)
    )
    assert routed_cnots == orig_cnots


# ---------------------------------------------------------------------------
# Additional refinement tests
# ---------------------------------------------------------------------------
def test_route_directly_returns_ops_and_swaps():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    mapping = {q[i]: cirq.LineQubit(i) for i in range(4)}
    mm = _make_mm(device, mapping)
    two = [[cirq.CNOT(q[0], q[3])]]
    single = [[cirq.X(q[0])]]
    routed_ops, swaps = RouteCQC._route(mm, two, single, 8)
    assert len(routed_ops) == 1
    # single-qubit op is placed first
    assert routed_ops[0][0] == cirq.X(cirq.LineQubit(0))
    # swaps were inserted
    assert len(swaps) == 2
    # final op is the CNOT now adjacent
    assert isinstance(routed_ops[0][-1].gate, cirq.CXPowGate)
    assert device.has_edge(*routed_ops[0][-1].qubits)


def test_route_directly_tag_inserted_swaps():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    mapping = {q[i]: cirq.LineQubit(i) for i in range(4)}
    mm = _make_mm(device, mapping)
    two = [[cirq.CNOT(q[0], q[3])]]
    single = [[]]
    _, swaps = RouteCQC._route(mm, two, single, 8, tag_inserted_swaps=True)
    assert swaps
    for swap in swaps:
        assert any(isinstance(t, cirq.RoutingSwapTag) for t in swap.tags)


def test_route_directly_no_swaps_when_adjacent():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    mapping = {q[i]: cirq.LineQubit(i) for i in range(3)}
    mm = _make_mm(device, mapping)
    two = [[cirq.CNOT(q[0], q[1])]]
    single = [[]]
    routed_ops, swaps = RouteCQC._route(mm, two, single, 8)
    assert swaps == set()
    assert len(routed_ops[0]) == 1


def test_context_tags_to_ignore_has_no_effect():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    circuit = cirq.Circuit(
        [cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]), cirq.CNOT(q[0], q[2])]
    )
    ctx = cirq.TransformerContext(tags_to_ignore=('foo',))
    routed, _, _ = RouteCQC(device).route_circuit(circuit, context=ctx)
    assert_all_two_qubit_ops_adjacent(routed, device)


def test_grid_device_routing():
    grid = nx.grid_2d_graph(3, 3)
    grid = nx.relabel_nodes(
        grid, {n: cirq.LineQubit(n[0] * 3 + n[1]) for n in grid.nodes}
    )
    q = cirq.LineQubit.range(9)
    circuit = cirq.testing.random_circuit(q, n_moments=10, op_density=0.5, random_state=3)
    routed, initial_map, swap_map = RouteCQC(grid).route_circuit(circuit)
    assert_all_two_qubit_ops_adjacent(routed, grid)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, circuit.transform_qubits(initial_map), swap_map
    )


def test_route_circuit_does_not_mutate_input():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    circuit = cirq.Circuit(
        [cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]), cirq.CNOT(q[0], q[2])]
    )
    original = circuit.copy()
    RouteCQC(device).route_circuit(circuit)
    assert circuit == original


def test_route_circuit_with_measurement_and_gates():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    circuit = cirq.Circuit(
        [cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]), cirq.measure(*q, key='m')]
    )
    routed, _, _ = RouteCQC(device).route_circuit(circuit)
    assert_all_two_qubit_ops_adjacent(routed, device)
    assert any(cirq.is_measurement(op) for op in routed.all_operations())


def test_choose_optimal_swap_returns_none_when_ambiguous():
    # Build a symmetric situation where multiple swaps have equal cost and the
    # lookahead window is exhausted -> returns None.
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    mapping = {q[i]: cirq.LineQubit(i) for i in range(3)}
    mm = _make_mm(device, mapping)
    # Two candidate swaps with identical cost over a single timestep.
    sigma = [((0, 1),), ((1, 2),)]
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 2)]], 0, 0, sigma)
    assert result is None


def test_choose_optimal_swap_breaks_tie_with_lookahead():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    mapping = {q[i]: cirq.LineQubit(i) for i in range(3)}
    mm = _make_mm(device, mapping)
    # With a lookahead that reaches the end of the ops, a unique min is chosen.
    sigma = [((0, 1),), ((1, 2),)]
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 2)]], 0, 8, sigma)
    assert result in sigma


def test_brute_force_strategy_adjacent_returns_empty():
    q = cirq.LineQubit.range(2)
    device = line_device(2)
    mapping = {q[i]: cirq.LineQubit(i) for i in range(2)}
    mm = _make_mm(device, mapping)
    # path length 2 -> range(len(path)-2) = range(0) -> empty tuple
    swaps = RouteCQC._brute_force_strategy(mm, [[(0, 1)]], 0)
    assert swaps == ()


def test_cost_uses_undirected_distance_for_directed_graph():
    q = cirq.LineQubit.range(3)
    device = directed_cycle(3)
    mapping = {q[i]: cirq.LineQubit(i) for i in range(3)}
    mm = _make_mm(device, mapping)
    # undirected distance between 0 and 2 on a 3-cycle is 1
    cost = RouteCQC._cost(mm, (), [(0, 2)])
    assert cost == (1, 1)


def test_initial_candidate_swaps_directed_graph_uses_undirected_edges():
    q = cirq.LineQubit.range(3)
    device = directed_cycle(3)
    mapping = {q[i]: cirq.LineQubit(i) for i in range(3)}
    mm = _make_mm(device, mapping)
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 1)])
    # undirected edges incident to {0, 1} in a 3-cycle: (0,1),(1,2),(0,2)
    assert set(candidates) == {(0, 1), (1, 2), (0, 2)}


def test_routing_is_deterministic():
    q = cirq.LineQubit.range(5)
    device = line_device(5)
    circuit = cirq.testing.random_circuit(q, n_moments=8, op_density=0.6, random_state=7)
    r1, im1, sm1 = RouteCQC(device).route_circuit(circuit)
    r2, im2, sm2 = RouteCQC(device).route_circuit(circuit)
    assert r1 == r2
    assert im1 == im2
    assert sm1 == sm2


def test_single_qubit_and_measurement():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.measure(q[0]))
    routed, _, _ = RouteCQC(device).route_circuit(circuit)
    ops = list(routed.all_operations())
    assert any(isinstance(op.gate, cirq.XPowGate) for op in ops)
    assert any(cirq.is_measurement(op) for op in ops)


def test_route_circuit_returns_abstract_circuit_type():
    q = cirq.LineQubit.range(3)
    device = line_device(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    routed, _, _ = RouteCQC(device).route_circuit(circuit)
    assert isinstance(routed, cirq.AbstractCircuit)


def test_swap_map_keys_are_physical_qubits():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    circuit = cirq.Circuit(
        [cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]), cirq.CNOT(q[0], q[2])]
    )
    _, initial_map, swap_map = RouteCQC(device).route_circuit(circuit)
    physical = set(initial_map.values())
    assert set(swap_map.keys()) == physical
    assert set(swap_map.values()) == physical


def test_initial_map_is_bijection():
    q = cirq.LineQubit.range(4)
    device = line_device(4)
    circuit = cirq.Circuit(
        [cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]), cirq.CNOT(q[0], q[2])]
    )
    _, initial_map, _ = RouteCQC(device).route_circuit(circuit)
    assert len(set(initial_map.values())) == len(initial_map)
