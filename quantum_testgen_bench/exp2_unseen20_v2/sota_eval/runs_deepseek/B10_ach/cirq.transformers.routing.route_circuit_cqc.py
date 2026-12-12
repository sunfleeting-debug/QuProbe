# === Segment 0 ===
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing import route_circuit_cqc

def _line_device_graph(n: int) -> nx.Graph:
    return nx.Graph([(cirq.LineQubit(i), cirq.LineQubit(i + 1)) for i in range(n - 1)])

def _is_swap(op):
    return op.gate is not None and op.gate == cirq.SWAP

def test_route_cqc_init_and_repr_s0_1():
    g = _line_device_graph(4)
    router = route_circuit_cqc.RouteCQC(g)
    assert router.device_graph is g
    r = repr(router)
    assert r.startswith('cirq.RouteCQC(')

def test_route_cqc_eq_s0_2():
    g1 = _line_device_graph(4)
    g2 = _line_device_graph(4)
    g3 = _line_device_graph(5)
    assert route_circuit_cqc.RouteCQC(g1) == route_circuit_cqc.RouteCQC(g2)
    assert route_circuit_cqc.RouteCQC(g1) != route_circuit_cqc.RouteCQC(g3)

def test_route_circuit_already_routable_s0_3():
    g = _line_device_graph(3)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]), cirq.CNOT(q[1], q[2]))
    router = route_circuit_cqc.RouteCQC(g)
    routed, initial_map, final_map = router.route_circuit(circuit)
    assert isinstance(routed, cirq.AbstractCircuit)
    assert set(initial_map.keys()) == set(q)
    assert set(final_map.keys()) == set(q)

def test_route_circuit_call_returns_circuit_s0_4():
    g = _line_device_graph(3)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    router = route_circuit_cqc.RouteCQC(g)
    routed = router(circuit)
    assert isinstance(routed, cirq.AbstractCircuit)

def test_route_circuit_rejects_multi_qubit_ops_s0_5():
    g = _line_device_graph(4)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    router = route_circuit_cqc.RouteCQC(g)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_route_circuit_single_qubit_ops_preserved_s0_6():
    g = _line_device_graph(3)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.CNOT(q[0], q[2]), cirq.Y(q[1]))
    router = route_circuit_cqc.RouteCQC(g)
    routed, _, _ = router.route_circuit(circuit)
    xs = [op for op in routed.all_operations() if op.gate == cirq.X]
    ys = [op for op in routed.all_operations() if op.gate == cirq.Y]
    assert len(xs) == 1
    assert len(ys) == 1

def test_get_one_and_two_qubit_ops_as_timesteps_s0_7():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.CNOT(q[0], q[1]), cirq.Y(q[2]), cirq.CNOT(q[1], q[2]))
    two_qubit_ops, single_qubit_ops = route_circuit_cqc.RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_qubit_ops) == len(single_qubit_ops)
    flat_two = [op for ts in two_qubit_ops for op in ts]
    flat_single = [op for ts in single_qubit_ops for op in ts]
    assert len(flat_two) == 2
    assert len(flat_single) == 2

def test_disjoint_nc2_combinations_s0_8():
    pairs = [(0, 1), (2, 3), (1, 2)]
    result = route_circuit_cqc._disjoint_nc2_combinations(pairs)
    assert ((0, 1), (2, 3)) in result
    assert ((0, 1), (1, 2)) not in result
    assert ((2, 3), (1, 2)) not in result

def test_route_circuit_empty_circuit_s0_9():
    g = _line_device_graph(3)
    router = route_circuit_cqc.RouteCQC(g)
    routed, initial_map, final_map = router.route_circuit(cirq.Circuit())
    assert len(routed) == 0
    assert initial_map == {}
    assert final_map == {}

# === Segment 1 ===
import numpy as np
import pytest
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def _line_device(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def test_disjoint_nc2_combinations_empty_s1_1():
    assert route_circuit_cqc._disjoint_nc2_combinations([]) == []

def test_disjoint_nc2_combinations_single_s1_2():
    assert route_circuit_cqc._disjoint_nc2_combinations([(0, 1)]) == []

def test_disjoint_nc2_combinations_overlapping_s1_3():
    pairs = [(0, 1), (1, 2), (2, 3)]
    result = route_circuit_cqc._disjoint_nc2_combinations(pairs)
    assert ((0, 1), (2, 3)) in result
    assert ((0, 1), (1, 2)) not in result
    assert ((1, 2), (2, 3)) not in result

def test_disjoint_nc2_combinations_all_disjoint_s1_4():
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = route_circuit_cqc._disjoint_nc2_combinations(pairs)
    assert len(result) == 3

def test_route_cqc_eq_and_repr_s1_5():
    g1 = _line_device(3)
    g2 = _line_device(3)
    r1 = route_circuit_cqc.RouteCQC(g1)
    r2 = route_circuit_cqc.RouteCQC(g2)
    assert r1 == r2
    assert 'RouteCQC' in repr(r1)

def test_route_cqc_raises_on_three_qubit_op_s1_6():
    g = _line_device(4)
    router = route_circuit_cqc.RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CCX(*q))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router(circuit)

def test_route_cqc_raises_on_intermediate_custom_key_measurement_s1_7():
    g = _line_device(4)
    router = route_circuit_cqc.RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(*q, key='custom'), cirq.X(q[0]))
    with pytest.raises(ValueError, match='custom key'):
        router(circuit)

def test_get_one_and_two_qubit_ops_final_custom_key_measurement_s1_8():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(*q, key='custom'))
    two, single = route_circuit_cqc.RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    total_single = sum((len(m) for m in single))
    assert total_single == 1

def test_get_one_and_two_qubit_ops_as_timesteps_basic_s1_9():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.CZ(q[0], q[1]), cirq.Y(q[2]))
    two, single = route_circuit_cqc.RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two) == len(single)
    total_two = sum((len(m) for m in two))
    total_single = sum((len(m) for m in single))
    assert total_two == 1
    assert total_single == 2

def test_get_one_and_two_qubit_ops_as_timesteps_final_measurement_s1_10():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(*q, key='m'))
    two, single = route_circuit_cqc.RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    total_single = sum((len(m) for m in single))
    assert total_single == 1

def test_get_one_and_two_qubit_ops_as_timesteps_default_key_measurement_split_s1_11():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(*q), cirq.X(q[0]))
    two, single = route_circuit_cqc.RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    total_single = sum((len(m) for m in single))
    assert total_single == 4

def test_initial_candidate_swaps_returns_edges_s1_12():
    g = _line_device(4)
    router = route_circuit_cqc.RouteCQC(g)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[3]))
    from cirq.transformers.routing import mapping_manager, line_initial_mapper
    initial_mapper = line_initial_mapper.LineInitialMapper(g)
    initial_mapping = initial_mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_qubit_ops = [(mm.logical_qid_to_int[q[0]], mm.logical_qid_to_int[q[3]])]
    candidates = route_circuit_cqc.RouteCQC._initial_candidate_swaps(mm, two_qubit_ops)
    assert isinstance(candidates, list)

def test_cost_function_returns_tuple_s1_13():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[3]))
    from cirq.transformers.routing import mapping_manager, line_initial_mapper
    initial_mapper = line_initial_mapper.LineInitialMapper(g)
    initial_mapping = initial_mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    lq0 = mm.logical_qid_to_int[q[0]]
    lq3 = mm.logical_qid_to_int[q[3]]
    cost = route_circuit_cqc.RouteCQC._cost(mm, (), [(lq0, lq3)])
    assert isinstance(cost, tuple)
    assert len(cost) == 2

def test_brute_force_strategy_returns_tuple_s1_14():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CZ(q[0], q[3]))
    from cirq.transformers.routing import mapping_manager, line_initial_mapper
    initial_mapper = line_initial_mapper.LineInitialMapper(g)
    initial_mapping = initial_mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    lq0 = mm.logical_qid_to_int[q[0]]
    lq3 = mm.logical_qid_to_int[q[3]]
    result = route_circuit_cqc.RouteCQC._brute_force_strategy(mm, [[(lq0, lq3)]], 0)
    assert isinstance(result, tuple)

def test_route_cqc_empty_circuit_s1_15():
    g = _line_device(3)
    router = route_circuit_cqc.RouteCQC(g)
    circuit = cirq.Circuit()
    routed = router(circuit)
    assert len(routed) == 0
