# === Segment 0 ===
import pytest
from qiskit.circuit import QuantumCircuit, Qubit
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing import Commuting2qGateRouter, SwapStrategy

def test_init_with_swap_strategy_and_edge_coloring_s0_1():
    """Test __init__ with both swap_strategy and edge_coloring provided."""
    coupling_map = CouplingMap([(0, 1), (1, 2)])
    swap_strategy = SwapStrategy(coupling_map, (((0, 1),),))
    edge_coloring = {(0, 1): 0, (1, 2): 1}
    router = Commuting2qGateRouter(swap_strategy=swap_strategy, edge_coloring=edge_coloring)
    assert router._swap_strategy is swap_strategy
    assert router._edge_coloring == edge_coloring
    assert router._bit_indices is None

def test_init_with_defaults_s0_2():
    """Test __init__ with no arguments (defaults)."""
    router = Commuting2qGateRouter()
    assert router._swap_strategy is None
    assert router._edge_coloring is None
    assert router._bit_indices is None

def test_init_with_only_edge_coloring_s0_3():
    """Test __init__ with only edge_coloring provided."""
    edge_coloring = {(0, 1): 0}
    router = Commuting2qGateRouter(edge_coloring=edge_coloring)
    assert router._swap_strategy is None
    assert router._edge_coloring == edge_coloring
    assert router._bit_indices is None

def test_init_with_only_swap_strategy_s0_4():
    """Test __init__ with only swap_strategy provided."""
    coupling_map = CouplingMap([(0, 1), (1, 2)])
    swap_strategy = SwapStrategy(coupling_map, (((0, 1),),))
    router = Commuting2qGateRouter(swap_strategy=swap_strategy)
    assert router._swap_strategy is swap_strategy
    assert router._edge_coloring is None
    assert router._bit_indices is None

def test_init_sets_bit_indices_attribute_s0_5():
    """Test that _bit_indices attribute exists and is None after init."""
    router = Commuting2qGateRouter()
    assert hasattr(router, '_bit_indices')
    assert router._bit_indices is None

def test_init_is_transformation_pass_s0_6():
    """Test that the router is a TransformationPass instance."""
    from qiskit.transpiler.basepasses import TransformationPass
    router = Commuting2qGateRouter()
    assert isinstance(router, TransformationPass)

def test_init_does_not_mutate_edge_coloring_s0_7():
    """Test that edge_coloring dict is stored by reference and not mutated."""
    edge_coloring = {(0, 1): 0, (1, 2): 1}
    original = dict(edge_coloring)
    router = Commuting2qGateRouter(edge_coloring=edge_coloring)
    assert edge_coloring == original
    assert router._edge_coloring is edge_coloring

# === Segment 1 ===
from qiskit.circuit import Gate, QuantumCircuit
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_gate_router import Commuting2qGateRouter

def test_greedy_build_sub_layers_empty_s1_1():
    """Empty input should return an empty list (covers while-loop not entered)."""
    result = Commuting2qGateRouter._greedy_build_sub_layers({})
    assert result == []

def test_greedy_build_sub_layers_single_gate_s1_2():
    """A single gate should produce one sub-layer containing that gate."""
    gate = Gate('my_gate', 2, [])
    current_layer = {(0, 1): gate}
    result = Commuting2qGateRouter._greedy_build_sub_layers(current_layer)
    assert len(result) == 1
    assert result[0] == {(0, 1): gate}

def test_greedy_build_sub_layers_disjoint_edges_s1_3():
    """Disjoint edges should all be placed in a single sub-layer."""
    gate_a = Gate('gate_a', 2, [])
    gate_b = Gate('gate_b', 2, [])
    current_layer = {(0, 1): gate_a, (2, 3): gate_b}
    result = Commuting2qGateRouter._greedy_build_sub_layers(current_layer)
    assert len(result) == 1
    assert result[0] == {(0, 1): gate_a, (2, 3): gate_b}

def test_greedy_build_sub_layers_conflicting_edges_s1_4():
    """Edges sharing a vertex must be split into separate sub-layers."""
    gate_a = Gate('gate_a', 2, [])
    gate_b = Gate('gate_b', 2, [])
    current_layer = {(0, 1): gate_a, (1, 2): gate_b}
    result = Commuting2qGateRouter._greedy_build_sub_layers(current_layer)
    assert len(result) == 2
    assert result[0] == {(0, 1): gate_a}
    assert result[1] == {(1, 2): gate_b}

def test_greedy_build_sub_layers_mixed_s1_5():
    """Mix of disjoint and conflicting edges exercises both branches."""
    gate_a = Gate('gate_a', 2, [])
    gate_b = Gate('gate_b', 2, [])
    gate_c = Gate('gate_c', 2, [])
    gate_d = Gate('gate_d', 2, [])
    current_layer = {(0, 1): gate_a, (1, 2): gate_b, (2, 3): gate_c, (4, 5): gate_d}
    result = Commuting2qGateRouter._greedy_build_sub_layers(current_layer)
    assert len(result) == 2
    assert result[0] == {(0, 1): gate_a, (2, 3): gate_c, (4, 5): gate_d}
    assert result[1] == {(1, 2): gate_b}

def test_greedy_build_sub_layers_three_layers_s1_6():
    """A star of edges all sharing vertex 0 requires one sub-layer per edge."""
    gates = [Gate(f'g{i}', 2, []) for i in range(3)]
    current_layer = {(0, 1): gates[0], (0, 2): gates[1], (0, 3): gates[2]}
    result = Commuting2qGateRouter._greedy_build_sub_layers(current_layer)
    assert len(result) == 3
    assert result[0] == {(0, 1): gates[0]}
    assert result[1] == {(0, 2): gates[1]}
    assert result[2] == {(0, 3): gates[2]}

def test_greedy_build_sub_layers_does_not_mutate_input_s1_7():
    """The input dict must not be mutated by the greedy builder."""
    gate_a = Gate('gate_a', 2, [])
    gate_b = Gate('gate_b', 2, [])
    current_layer = {(0, 1): gate_a, (1, 2): gate_b}
    snapshot = dict(current_layer)
    Commuting2qGateRouter._greedy_build_sub_layers(current_layer)
    assert current_layer == snapshot

def test_greedy_build_sub_layers_via_build_sub_layers_s1_8():
    """Exercise the greedy path through the public _build_sub_layers helper."""
    router = Commuting2qGateRouter(swap_strategy=None, edge_coloring=None)
    gate_a = Gate('gate_a', 2, [])
    gate_b = Gate('gate_b', 2, [])
    current_layer = {(0, 1): gate_a, (1, 2): gate_b}
    result = router._build_sub_layers(current_layer)
    assert len(result) == 2
    assert result[0] == {(0, 1): gate_a}
    assert result[1] == {(1, 2): gate_b}

def test_greedy_build_sub_layers_with_quantum_circuit_gates_s1_9():
    """Use real circuit gates to ensure the builder works with actual Gate objects."""
    qc = QuantumCircuit(4)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.cx(2, 3)
    ops = list(qc.data)
    current_layer = {(0, 1): ops[0].operation, (1, 2): ops[1].operation, (2, 3): ops[2].operation}
    result = Commuting2qGateRouter._greedy_build_sub_layers(current_layer)
    assert len(result) == 2
    assert set(result[0].keys()) == {(0, 1), (2, 3)}
    assert set(result[1].keys()) == {(1, 2)}

# === Segment 2 ===
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import RZZGate
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.layout import Layout
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing import Commuting2qGateRouter, SwapStrategy

def _make_router():
    swap_strategy = SwapStrategy.from_line([0, 1, 2, 3])
    return Commuting2qGateRouter(swap_strategy)

def test_compose_non_swap_nodes_basic_s2_1():
    """Directly exercise _compose_non_swap_nodes with a non-trivial layout."""
    router = _make_router()
    qreg = QuantumRegister(4, 'q')
    new_dag = DAGCircuit()
    new_dag.add_qreg(qreg)
    accumulator = new_dag.copy_empty_like()
    accumulator.global_phase = 0
    accumulator.apply_operation_back(RZZGate(0.5), [qreg[0], qreg[1]], [])
    layout = Layout.from_intlist([2, 0, 3, 1], qreg)
    result = router._compose_non_swap_nodes(accumulator, layout, new_dag)
    assert new_dag.count_ops().get('rzz', 0) == 1
    assert result is not accumulator
    assert result.count_ops() == {}
    assert result.global_phase == 0
    assert result.num_qubits() == new_dag.num_qubits()

def test_compose_non_swap_nodes_empty_accumulator_s2_2():
    """Exercise _compose_non_swap_nodes when the accumulator is empty."""
    router = _make_router()
    qreg = QuantumRegister(3, 'q')
    new_dag = DAGCircuit()
    new_dag.add_qreg(qreg)
    accumulator = new_dag.copy_empty_like()
    accumulator.global_phase = 0
    layout = Layout.from_intlist([1, 2, 0], qreg)
    result = router._compose_non_swap_nodes(accumulator, layout, new_dag)
    assert new_dag.count_ops() == {}
    assert result is not accumulator
    assert result.count_ops() == {}
    assert result.global_phase == 0

def test_compose_non_swap_nodes_identity_layout_s2_3():
    """Exercise _compose_non_swap_nodes with the trivial (identity) layout."""
    router = _make_router()
    qreg = QuantumRegister(2, 'q')
    new_dag = DAGCircuit()
    new_dag.add_qreg(qreg)
    accumulator = new_dag.copy_empty_like()
    accumulator.global_phase = 0
    accumulator.apply_operation_back(RZZGate(0.25), [qreg[0], qreg[1]], [])
    layout = Layout.generate_trivial_layout(qreg)
    result = router._compose_non_swap_nodes(accumulator, layout, new_dag)
    assert new_dag.count_ops().get('rzz', 0) == 1
    assert result.count_ops() == {}
    assert result.global_phase == 0

def test_compose_non_swap_nodes_via_run_s2_4():
    """Exercise the missing lines through the public run() entry point."""
    swap_strategy = SwapStrategy.from_line([0, 1, 2, 3])
    router = Commuting2qGateRouter(swap_strategy)
    qc = QuantumCircuit(4)
    qc.rzz(0.5, 0, 1)
    qc.rzz(0.5, 2, 3)
    from qiskit.converters import circuit_to_dag
    dag = circuit_to_dag(qc)
    out_dag = router.run(dag)
    assert out_dag.count_ops().get('rzz', 0) == 2
    assert 'virtual_permutation_layout' in router.property_set
    assert isinstance(router.property_set['virtual_permutation_layout'], Layout)

# === Segment 3 ===
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import CXGate
from qiskit.converters import circuit_to_dag
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.layout import Layout
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_block import Commuting2qBlock
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_gate_router import Commuting2qGateRouter
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.swap_strategy import SwapStrategy

def _make_swap_strategy():
    coupling_map = CouplingMap([[0, 1], [1, 2], [2, 3]])
    swap_layers = (((0, 1), (2, 3)), ((1, 2),))
    return SwapStrategy(coupling_map, swap_layers)

def test_make_op_layers_executes_all_lines_s3_1():
    """Execute lines 366-378 of _make_op_layers and verify the returned layers."""
    qr = QuantumRegister(4, 'qr')
    qc = QuantumCircuit(qr)
    qc.cx(qr[0], qr[1])
    qc.cx(qr[2], qr[3])
    qc.cx(qr[1], qr[2])
    dag = circuit_to_dag(qc)
    op_nodes = list(dag.topological_op_nodes())
    assert len(op_nodes) == 3
    block = Commuting2qBlock(op_nodes)
    layout = Layout.generate_trivial_layout(qr)
    swap_strategy = _make_swap_strategy()
    router = Commuting2qGateRouter(swap_strategy=swap_strategy)
    gate_layers = router._make_op_layers(dag, block, layout, swap_strategy)
    all_edges = {}
    for distance, layer in gate_layers.items():
        for edge, gate in layer.items():
            all_edges[edge] = (distance, gate)
    assert set(all_edges.keys()) == {(0, 1), (2, 3), (1, 2)}
    assert all_edges[0, 1][0] == 0
    assert all_edges[2, 3][0] == 0
    assert all_edges[1, 2][0] == 0
    for edge, (_, gate) in all_edges.items():
        assert isinstance(gate, CXGate)

def test_make_op_layers_with_nontrivial_layout_s3_2():
    """Execute _make_op_layers with a non-trivial layout so distances differ."""
    qr = QuantumRegister(4, 'qr')
    qc = QuantumCircuit(qr)
    qc.cx(qr[0], qr[1])
    qc.cx(qr[1], qr[2])
    dag = circuit_to_dag(qc)
    op_nodes = list(dag.topological_op_nodes())
    block = Commuting2qBlock(op_nodes)
    layout = Layout({qr[0]: 0, qr[1]: 2, qr[2]: 1, qr[3]: 3})
    swap_strategy = _make_swap_strategy()
    router = Commuting2qGateRouter(swap_strategy=swap_strategy)
    gate_layers = router._make_op_layers(dag, block, layout, swap_strategy)
    assert 0 in gate_layers
    assert 2 in gate_layers
    assert (0, 1) in gate_layers[2]
    assert (1, 2) in gate_layers[0]
    assert isinstance(gate_layers[2][0, 1], CXGate)
    assert isinstance(gate_layers[0][1, 2], CXGate)

def test_make_op_layers_empty_block_s3_3():
    """Execute _make_op_layers with an empty node block."""
    qr = QuantumRegister(2, 'qr')
    qc = QuantumCircuit(qr)
    dag = circuit_to_dag(qc)
    block = Commuting2qBlock([])
    layout = Layout.generate_trivial_layout(qr)
    swap_strategy = _make_swap_strategy()
    router = Commuting2qGateRouter(swap_strategy=swap_strategy)
    gate_layers = router._make_op_layers(dag, block, layout, swap_strategy)
    assert len(gate_layers) == 0

# === Segment 4 ===
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import RZZGate
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_block import Commuting2qBlock
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_gate_router import Commuting2qGateRouter
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.swap_strategy import SwapStrategy

def _make_block_dag(edges):
    """Build a DAG containing a single Commuting2qBlock with the given 2q edges."""
    qc = QuantumCircuit(4)
    for a, b in edges:
        qc.append(RZZGate(0.1), [a, b])
    dag = DAGCircuit()
    qreg = QuantumRegister(4, 'q')
    dag.add_qreg(qreg)
    nodes = []
    for a, b in edges:
        nodes.append(dag.apply_operation_back(RZZGate(0.1), [qreg[a], qreg[b]], []))
    block = Commuting2qBlock(nodes)
    block_dag = DAGCircuit()
    block_dag.add_qreg(qreg)
    block_dag.apply_operation_back(block, list(qreg), [])
    return block_dag

def test_check_edges_raises_when_required_edge_not_possible_s4_1():
    """Lines 392-400: required edges not subset of possible_edges -> TranspilerError."""
    cmap = CouplingMap([(0, 1), (1, 2), (2, 3)])
    strategy = SwapStrategy(cmap, swap_layers=())
    assert (0, 3) not in strategy.possible_edges
    router = Commuting2qGateRouter(strategy)
    dag = _make_block_dag([(0, 3)])
    try:
        router._check_edges(dag, next(iter(dag.topological_op_nodes())), strategy)
    except TranspilerError as exc:
        assert 'cannot implement all edges' in str(exc)
    else:
        raise AssertionError('Expected TranspilerError was not raised')

def test_check_edges_passes_when_required_edges_possible_s4_2():
    """Lines 392-400: required edges subset of possible_edges -> no exception."""
    cmap = CouplingMap([(0, 1), (1, 2), (2, 3)])
    strategy = SwapStrategy(cmap, swap_layers=())
    assert (0, 1) in strategy.possible_edges
    assert (2, 3) in strategy.possible_edges
    router = Commuting2qGateRouter(strategy)
    dag = _make_block_dag([(0, 1), (2, 3)])
    router._check_edges(dag, next(iter(dag.topological_op_nodes())), strategy)

def test_run_raises_on_impossible_edge_s4_3():
    """End-to-end: run() invokes _check_edges and raises for impossible edge."""
    cmap = CouplingMap([(0, 1), (1, 2), (2, 3)])
    strategy = SwapStrategy(cmap, swap_layers=())
    router = Commuting2qGateRouter(strategy)
    dag = _make_block_dag([(0, 3)])
    try:
        router.run(dag)
    except TranspilerError as exc:
        assert 'cannot implement all edges' in str(exc)
    else:
        raise AssertionError('Expected TranspilerError was not raised')

# === Segment 5 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import RZZGate
from qiskit.converters import circuit_to_dag
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing import Commuting2qGateRouter, SwapStrategy
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_block import Commuting2qBlock

def _make_block_dag_s5():
    """Build a DAG containing a Commuting2qBlock with two commuting RZZ gates."""
    qc = QuantumCircuit(4)
    qc.append(RZZGate(0.1), [0, 1])
    qc.append(RZZGate(0.2), [2, 3])
    dag = circuit_to_dag(qc)
    nodes = list(dag.topological_op_nodes())
    block = Commuting2qBlock(nodes)
    block_dag = circuit_to_dag(QuantumCircuit(4))
    block_dag.apply_operation_back(block, block_dag.qubits, [])
    return block_dag

def test_edge_coloring_build_sub_layers_direct_s5_1():
    """Directly exercise _edge_coloring_build_sub_layers with a non-trivial coloring."""
    edge_coloring = {(0, 1): 0, (2, 3): 1, (1, 2): 0}
    router = Commuting2qGateRouter(edge_coloring=edge_coloring)
    gate_a = RZZGate(0.1)
    gate_b = RZZGate(0.2)
    gate_c = RZZGate(0.3)
    current_layer = {(0, 1): gate_a, (2, 3): gate_b, (1, 2): gate_c}
    sub_layers = router._edge_coloring_build_sub_layers(current_layer)
    assert len(sub_layers) == 2
    assert sub_layers[0] == {(0, 1): gate_a, (1, 2): gate_c}
    assert sub_layers[1] == {(2, 3): gate_b}
    assert sub_layers[0][0, 1] is gate_a
    assert sub_layers[0][1, 2] is gate_c
    assert sub_layers[1][2, 3] is gate_b

def test_edge_coloring_build_sub_layers_empty_layer_s5_2():
    """Exercise _edge_coloring_build_sub_layers with an empty current layer."""
    edge_coloring = {(0, 1): 0, (2, 3): 1}
    router = Commuting2qGateRouter(edge_coloring=edge_coloring)
    sub_layers = router._edge_coloring_build_sub_layers({})
    assert len(sub_layers) == 2
    assert sub_layers == [{}, {}]

def test_edge_coloring_build_sub_layers_single_color_s5_3():
    """Exercise _edge_coloring_build_sub_layers when all edges share one color."""
    edge_coloring = {(0, 1): 0, (2, 3): 0}
    router = Commuting2qGateRouter(edge_coloring=edge_coloring)
    gate_a = RZZGate(0.1)
    gate_b = RZZGate(0.2)
    current_layer = {(0, 1): gate_a, (2, 3): gate_b}
    sub_layers = router._edge_coloring_build_sub_layers(current_layer)
    assert len(sub_layers) == 1
    assert sub_layers[0] == {(0, 1): gate_a, (2, 3): gate_b}

def test_router_run_with_edge_coloring_s5_4():
    """Run the full pass with an edge coloring so the missing lines execute via run()."""
    swap_strategy = SwapStrategy.from_line([0, 1, 2, 3])
    edge_coloring = {(0, 1): 0, (1, 2): 1, (2, 3): 0}
    router = Commuting2qGateRouter(swap_strategy=swap_strategy, edge_coloring=edge_coloring)
    block_dag = _make_block_dag_s5()
    routed_dag = router.run(block_dag)
    op_names = [node.op.name for node in routed_dag.topological_op_nodes()]
    assert 'commuting_2q_block' not in op_names
    assert op_names.count('rzz') == 2
    assert 'virtual_permutation_layout' in router.property_set
    assert router.property_set['virtual_permutation_layout'] is not None

# === Segment 6 ===
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import RZZGate
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing import Commuting2qGateRouter, SwapStrategy
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_block import Commuting2qBlock

def _make_commuting_block_dag():
    """Build a DAG containing a Commuting2qBlock on a 4-qubit line."""
    qc = QuantumCircuit(4)
    qc.append(RZZGate(0.1), [0, 1])
    qc.append(RZZGate(0.2), [1, 2])
    qc.append(RZZGate(0.3), [2, 3])
    dag = circuit_to_dag(qc)
    block = Commuting2qBlock(list(dag.topological_op_nodes()))
    block_dag = DAGCircuit()
    qreg = QuantumRegister(4, 'q')
    block_dag.add_qreg(qreg)
    block_dag.apply_operation_back(block, list(qreg))
    return block_dag

def test_router_raises_when_no_swap_strategy_anywhere_s6_1():
    """Lines 151-154: no swap strategy at init and none in property set."""
    dag = _make_commuting_block_dag()
    router = Commuting2qGateRouter(swap_strategy=None)
    router.property_set['swap_strategy'] = None
    with pytest.raises(TranspilerError, match='No swap strategy given'):
        router.run(dag)

def test_router_uses_swap_strategy_from_property_set_s6_2():
    """Lines 151-152: swap strategy taken from property set when not given at init."""
    dag = _make_commuting_block_dag()
    swap_strategy = SwapStrategy.from_line([0, 1, 2, 3])
    router = Commuting2qGateRouter(swap_strategy=None)
    router.property_set['swap_strategy'] = swap_strategy
    out = router.run(dag)
    assert out is not None
    assert out.num_qubits() == 4
    assert any((node.op.name == 'rzz' for node in out.topological_op_nodes()))
    assert not any((node.op.name == 'commuting_2q_block' for node in out.topological_op_nodes()))

def test_router_raises_with_multiple_quantum_registers_s6_3():
    """Line 159: more than one quantum register raises TranspilerError."""
    dag = DAGCircuit()
    qreg1 = QuantumRegister(2, 'q1')
    qreg2 = QuantumRegister(2, 'q2')
    dag.add_qreg(qreg1)
    dag.add_qreg(qreg2)
    swap_strategy = SwapStrategy.from_line([0, 1, 2, 3])
    router = Commuting2qGateRouter(swap_strategy=swap_strategy)
    with pytest.raises(TranspilerError, match='one quantum register'):
        router.run(dag)

def test_router_raises_with_qubits_not_in_register_s6_4():
    """Line 164: qubits not contained in the quantum register raise TranspilerError."""
    dag = DAGCircuit()
    qreg = QuantumRegister(2, 'q')
    dag.add_qreg(qreg)
    extra = QuantumRegister(1, 'extra')
    dag.add_qubits(extra)
    swap_strategy = SwapStrategy.from_line([0, 1, 2, 3])
    router = Commuting2qGateRouter(swap_strategy=swap_strategy)
    with pytest.raises(TranspilerError, match='qubits not contained'):
        router.run(dag)

def test_router_sets_original_qubit_indices_when_none_s6_5():
    """Branch 169->172: original_qubit_indices is None so it gets populated."""
    dag = _make_commuting_block_dag()
    swap_strategy = SwapStrategy.from_line([0, 1, 2, 3])
    router = Commuting2qGateRouter(swap_strategy=swap_strategy)
    router.property_set['original_qubit_indices'] = None
    out = router.run(dag)
    assert out is not None
    assert router.property_set['original_qubit_indices'] is not None
    assert len(router.property_set['original_qubit_indices']) == 4
    assert router.property_set['original_layout'] is not None
    assert router.property_set['virtual_permutation_layout'] is not None

def test_router_keeps_existing_original_qubit_indices_s6_6():
    """Branch 169->172 (false branch): original_qubit_indices already set is preserved."""
    dag = _make_commuting_block_dag()
    swap_strategy = SwapStrategy.from_line([0, 1, 2, 3])
    router = Commuting2qGateRouter(swap_strategy=swap_strategy)
    sentinel = {0: 0}
    router.property_set['original_qubit_indices'] = sentinel
    out = router.run(dag)
    assert out is not None
    assert router.property_set['original_qubit_indices'] is sentinel
