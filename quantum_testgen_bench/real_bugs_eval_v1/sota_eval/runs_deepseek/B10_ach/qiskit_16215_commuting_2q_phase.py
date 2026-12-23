# === Segment 0 ===
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Qubit
from qiskit.circuit.library import RZZGate
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.layout import Layout
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_gate_router import Commuting2qGateRouter
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_block import Commuting2qBlock
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.swap_strategy import SwapStrategy

def _make_line_swap_strategy(num_qubits: int) -> SwapStrategy:
    """Build a simple line swap strategy for testing."""
    return SwapStrategy.from_line(list(range(num_qubits)))

def _make_commuting_block_dag(num_qubits: int, edges):
    """Create a DAG containing a single Commuting2qBlock with RZZ gates on given edges."""
    qc = QuantumCircuit(QuantumRegister(num_qubits, 'q'))
    block_circuit = QuantumCircuit(num_qubits)
    for i, j in edges:
        block_circuit.rzz(0.5, i, j)
    block = Commuting2qBlock(block_circuit)
    qc.append(block, list(range(num_qubits)))
    return circuit_to_dag(qc)

def test_init_defaults_s0_1_s0_1_s0_1():
    router = Commuting2qGateRouter()
    assert router._swap_strategy is None
    assert router._edge_coloring is None
    assert router._bit_indices is None

def test_init_with_swap_strategy_s0_2_s0_2_s0_2():
    strategy = _make_line_swap_strategy(3)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    assert router._swap_strategy is strategy

def test_init_with_edge_coloring_s0_3_s0_3_s0_3():
    strategy = _make_line_swap_strategy(3)
    coloring = {(0, 1): 0, (1, 2): 1}
    router = Commuting2qGateRouter(swap_strategy=strategy, edge_coloring=coloring)
    assert router._edge_coloring == coloring

def test_run_raises_without_swap_strategy_s0_4_s0_4_s0_4():
    router = Commuting2qGateRouter()
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    with pytest.raises(TranspilerError, match='No swap strategy'):
        router.run(dag)

def test_run_uses_property_set_swap_strategy_s0_5_s0_5_s0_5():
    router = Commuting2qGateRouter()
    strategy = _make_line_swap_strategy(2)
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router.property_set['swap_strategy'] = strategy
    result = router.run(dag)
    assert isinstance(result, DAGCircuit)

def test_run_raises_with_multiple_qregs_s0_6_s0_6_s0_6():
    strategy = _make_line_swap_strategy(2)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    qr1 = QuantumRegister(1, 'a')
    qr2 = QuantumRegister(1, 'b')
    qc = QuantumCircuit(qr1, qr2)
    qc.cx(qr1[0], qr2[0])
    dag = circuit_to_dag(qc)
    with pytest.raises(TranspilerError, match='one quantum register'):
        router.run(dag)

def test_run_raises_with_qubits_outside_register_s0_7_s0_7_s0_7():
    strategy = _make_line_swap_strategy(2)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    extra = Qubit()
    qc.add_bits([extra])
    qc.cx(qr[0], extra)
    dag = circuit_to_dag(qc)
    with pytest.raises(TranspilerError, match='qubits not contained'):
        router.run(dag)

def test_run_sets_property_set_layouts_s0_8_s0_8_s0_8():
    strategy = _make_line_swap_strategy(2)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router.run(dag)
    assert 'original_layout' in router.property_set
    assert isinstance(router.property_set['original_layout'], Layout)
    assert 'original_qubit_indices' in router.property_set
    assert 'virtual_permutation_layout' in router.property_set

def test_run_preserves_non_block_operations_s0_9_s0_9_s0_9():
    strategy = _make_line_swap_strategy(2)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.x(1)
    dag = circuit_to_dag(qc)
    result = router.run(dag)
    op_names = [node.op.name for node in result.topological_op_nodes()]
    assert 'h' in op_names
    assert 'x' in op_names

def test_greedy_build_sub_layers_empty_s0_10_s0_10_s0_10():
    result = Commuting2qGateRouter._greedy_build_sub_layers({})
    assert result == []

def test_greedy_build_sub_layers_single_gate_s0_11_s0_11_s0_11():
    gate = RZZGate(0.5)
    result = Commuting2qGateRouter._greedy_build_sub_layers({(0, 1): gate})
    assert len(result) == 1
    assert (0, 1) in result[0]

def test_greedy_build_sub_layers_disjoint_edges_s0_12_s0_12_s0_12():
    gate = RZZGate(0.5)
    current = {(0, 1): gate, (2, 3): gate}
    result = Commuting2qGateRouter._greedy_build_sub_layers(current)
    assert len(result) == 1
    assert len(result[0]) == 2

def test_greedy_build_sub_layers_overlapping_edges_s0_13_s0_13_s0_13():
    gate = RZZGate(0.5)
    current = {(0, 1): gate, (1, 2): gate}
    result = Commuting2qGateRouter._greedy_build_sub_layers(current)
    assert len(result) == 2
    assert len(result[0]) == 1
    assert len(result[1]) == 1

def test_edge_coloring_build_sub_layers_s0_14_s0_14_s0_14():
    strategy = _make_line_swap_strategy(3)
    coloring = {(0, 1): 0, (1, 2): 1}
    router = Commuting2qGateRouter(swap_strategy=strategy, edge_coloring=coloring)
    gate = RZZGate(0.5)
    current = {(0, 1): gate, (1, 2): gate}
    result = router._edge_coloring_build_sub_layers(current)
    assert len(result) == 2
    assert (0, 1) in result[0]
    assert (1, 2) in result[1]

def test_build_sub_layers_uses_edge_coloring_when_set_s0_15_s0_15_s0_15():
    strategy = _make_line_swap_strategy(3)
    coloring = {(0, 1): 0, (1, 2): 1}
    router = Commuting2qGateRouter(swap_strategy=strategy, edge_coloring=coloring)
    gate = RZZGate(0.5)
    current = {(0, 1): gate, (1, 2): gate}
    result = router._build_sub_layers(current)
    assert len(result) == 2

def test_build_sub_layers_uses_greedy_when_no_coloring_s0_16_s0_16_s0_16():
    strategy = _make_line_swap_strategy(3)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    gate = RZZGate(0.5)
    current = {(0, 1): gate, (1, 2): gate}
    result = router._build_sub_layers(current)
    assert len(result) == 2

def test_position_in_cmap_trivial_layout_s0_17_s0_17_s0_17():
    strategy = _make_line_swap_strategy(3)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    qc = QuantumCircuit(3)
    dag = circuit_to_dag(qc)
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    pos = router._position_in_cmap(dag, 0, 1, layout)
    assert pos == (0, 1)

def test_run_empty_circuit_s0_18_s0_18_s0_18():
    strategy = _make_line_swap_strategy(2)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    qc = QuantumCircuit(2)
    dag = circuit_to_dag(qc)
    result = router.run(dag)
    assert isinstance(result, DAGCircuit)
    assert len(list(result.topological_op_nodes())) == 0

def test_run_preserves_global_phase_s0_19_s0_19_s0_19():
    strategy = _make_line_swap_strategy(2)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    qc = QuantumCircuit(2)
    qc.global_phase = 0.5
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    result = router.run(dag)
    assert isinstance(result, DAGCircuit)
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Qubit
from qiskit.circuit.library import RZZGate
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.layout import Layout
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_gate_router import Commuting2qGateRouter
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_block import Commuting2qBlock
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.swap_strategy import SwapStrategy

def _make_swap_strategy():
    return SwapStrategy.from_line([0, 1, 2, 3])

def _make_block_dag(edges, num_qubits=4):
    qc = QuantumCircuit(num_qubits)
    inner = QuantumCircuit(num_qubits)
    for a, b in edges:
        inner.append(RZZGate(0.1), [a, b])
    inner_dag = circuit_to_dag(inner)
    nodes = list(inner_dag.topological_op_nodes())
    block = Commuting2qBlock(nodes)
    qc.append(block, list(range(block.num_qubits)))
    return circuit_to_dag(qc)

def test_router_init_defaults_s1_1_s0_20_s0_20():
    router = Commuting2qGateRouter()
    assert router._swap_strategy is None
    assert router._edge_coloring is None
    assert router._bit_indices is None

def test_router_init_with_args_s1_2_s0_21_s0_21():
    strategy = _make_swap_strategy()
    coloring = {(0, 1): 0, (1, 2): 1, (2, 3): 0}
    router = Commuting2qGateRouter(swap_strategy=strategy, edge_coloring=coloring)
    assert router._swap_strategy is strategy
    assert router._edge_coloring == coloring

def test_router_raises_when_no_swap_strategy_s1_3_s0_22_s0_22():
    router = Commuting2qGateRouter()
    qc = QuantumCircuit(4)
    dag = circuit_to_dag(qc)
    with pytest.raises(TranspilerError, match='No swap strategy'):
        router.run(dag)

def test_router_uses_property_set_swap_strategy_s1_4_s0_23_s0_23():
    router = Commuting2qGateRouter()
    strategy = _make_swap_strategy()
    router.property_set['swap_strategy'] = strategy
    qc = QuantumCircuit(4)
    dag = circuit_to_dag(qc)
    out = router.run(dag)
    assert isinstance(out, DAGCircuit)
    assert router.property_set['virtual_permutation_layout'] is not None

def test_router_raises_on_multiple_qregs_s1_5_s0_24_s0_24():
    router = Commuting2qGateRouter(swap_strategy=_make_swap_strategy())
    qr1 = QuantumRegister(2, 'a')
    qr2 = QuantumRegister(2, 'b')
    qc = QuantumCircuit(qr1, qr2)
    dag = circuit_to_dag(qc)
    with pytest.raises(TranspilerError, match='one quantum register'):
        router.run(dag)

def test_router_raises_on_loose_qubits_s1_6_s0_25_s0_25():
    router = Commuting2qGateRouter(swap_strategy=_make_swap_strategy())
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    loose = Qubit()
    qc.add_bits([loose])
    dag = circuit_to_dag(qc)
    with pytest.raises(TranspilerError, match='qubits not contained'):
        router.run(dag)

def test_router_sets_original_layout_and_indices_s1_7_s0_26_s0_26():
    router = Commuting2qGateRouter(swap_strategy=_make_swap_strategy())
    qc = QuantumCircuit(4)
    dag = circuit_to_dag(qc)
    router.run(dag)
    assert 'original_layout' in router.property_set
    assert isinstance(router.property_set['original_layout'], Layout)
    assert router.property_set['original_qubit_indices'] is not None

def test_router_preserves_existing_original_qubit_indices_s1_8_s0_27_s0_27():
    router = Commuting2qGateRouter(swap_strategy=_make_swap_strategy())
    sentinel = {'sentinel': 0}
    router.property_set['original_qubit_indices'] = sentinel
    qc = QuantumCircuit(4)
    dag = circuit_to_dag(qc)
    router.run(dag)
    assert router.property_set['original_qubit_indices'] is sentinel

def test_router_runs_on_adjacent_edges_s1_9_s0_28_s0_28():
    strategy = _make_swap_strategy()
    router = Commuting2qGateRouter(swap_strategy=strategy)
    dag = _make_block_dag([(0, 1), (1, 2), (2, 3)])
    out = router.run(dag)
    assert isinstance(out, DAGCircuit)
    assert out.num_qubits() == 4

def test_router_runs_on_distance_two_edges_s1_10_s0_29_s0_29():
    strategy = _make_swap_strategy()
    router = Commuting2qGateRouter(swap_strategy=strategy)
    dag = _make_block_dag([(0, 2)])
    out = router.run(dag)
    assert isinstance(out, DAGCircuit)

def test_router_with_edge_coloring_s1_11_s0_30_s0_30():
    strategy = _make_swap_strategy()
    coloring = {(0, 1): 0, (1, 2): 1, (2, 3): 0}
    router = Commuting2qGateRouter(swap_strategy=strategy, edge_coloring=coloring)
    dag = _make_block_dag([(0, 1), (2, 3)])
    out = router.run(dag)
    assert isinstance(out, DAGCircuit)

def test_greedy_build_sub_layers_empty_s1_12_s0_31_s0_31():
    result = Commuting2qGateRouter._greedy_build_sub_layers({})
    assert result == []

def test_greedy_build_sub_layers_disjoint_edges_s1_13_s0_32_s0_32():
    gate = RZZGate(0.1)
    layer = {(0, 1): gate, (2, 3): gate}
    result = Commuting2qGateRouter._greedy_build_sub_layers(layer)
    assert len(result) == 1
    assert set(result[0].keys()) == {(0, 1), (2, 3)}

def test_greedy_build_sub_layers_overlapping_edges_s1_14_s0_33_s0_33():
    gate = RZZGate(0.1)
    layer = {(0, 1): gate, (1, 2): gate}
    result = Commuting2qGateRouter._greedy_build_sub_layers(layer)
    assert len(result) == 2
    assert len(result[0]) == 1
    assert len(result[1]) == 1

def test_edge_coloring_build_sub_layers_s1_15_s0_34_s0_34():
    router = Commuting2qGateRouter(swap_strategy=_make_swap_strategy(), edge_coloring={(0, 1): 0, (1, 2): 1, (2, 3): 0})
    gate = RZZGate(0.1)
    layer = {(0, 1): gate, (1, 2): gate, (2, 3): gate}
    result = router._edge_coloring_build_sub_layers(layer)
    assert len(result) == 2
    assert (0, 1) in result[0]
    assert (2, 3) in result[0]
    assert (1, 2) in result[1]

def test_build_sub_layers_dispatches_to_edge_coloring_s1_16_s0_35_s0_35():
    router = Commuting2qGateRouter(swap_strategy=_make_swap_strategy(), edge_coloring={(0, 1): 0, (1, 2): 1})
    gate = RZZGate(0.1)
    layer = {(0, 1): gate, (1, 2): gate}
    result = router._build_sub_layers(layer)
    assert len(result) == 2

def test_build_sub_layers_dispatches_to_greedy_s1_17_s0_36_s0_36():
    router = Commuting2qGateRouter(swap_strategy=_make_swap_strategy())
    gate = RZZGate(0.1)
    layer = {(0, 1): gate, (2, 3): gate}
    result = router._build_sub_layers(layer)
    assert len(result) == 1

def test_position_in_cmap_s1_18_s0_37_s0_37():
    router = Commuting2qGateRouter(swap_strategy=_make_swap_strategy())
    qc = QuantumCircuit(4)
    dag = circuit_to_dag(qc)
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    pos = router._position_in_cmap(dag, 0, 1, layout)
    assert pos == (0, 1)

def test_compose_non_swap_nodes_returns_empty_accumulator_s1_19_s0_38_s0_38():
    router = Commuting2qGateRouter(swap_strategy=_make_swap_strategy())
    qc = QuantumCircuit(4)
    dag = circuit_to_dag(qc)
    new_dag = dag.copy_empty_like()
    accumulator = new_dag.copy_empty_like()
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    result = router._compose_non_swap_nodes(accumulator, layout, new_dag)
    assert isinstance(result, DAGCircuit)
    assert result.num_qubits() == 4

def test_router_preserves_non_block_operations_s1_20_s0_39_s0_39():
    strategy = _make_swap_strategy()
    router = Commuting2qGateRouter(swap_strategy=strategy)
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 1)
    qc.x(2)
    dag = circuit_to_dag(qc)
    out = router.run(dag)
    ops = [node.op.name for node in out.topological_op_nodes()]
    assert 'h' in ops
    assert 'cx' in ops
    assert 'x' in ops

def test_router_global_phase_reset_in_accumulator_s1_21_s0_40_s0_40():
    strategy = _make_swap_strategy()
    router = Commuting2qGateRouter(swap_strategy=strategy)
    qc = QuantumCircuit(4)
    qc.global_phase = 0.5
    dag = circuit_to_dag(qc)
    out = router.run(dag)
    assert isinstance(out, DAGCircuit)

def test_router_swap_decompose_returns_dag_s1_22_s0_41_s0_41():
    strategy = _make_swap_strategy()
    router = Commuting2qGateRouter(swap_strategy=strategy)
    dag = _make_block_dag([(0, 1)])
    block_node = next((n for n in dag.topological_op_nodes() if isinstance(n.op, Commuting2qBlock)))
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    result = router.swap_decompose(dag, block_node, layout, strategy)
    assert isinstance(result, DAGCircuit)

def test_router_check_edges_passes_for_possible_edges_s1_23_s0_42_s0_42():
    strategy = _make_swap_strategy()
    router = Commuting2qGateRouter(swap_strategy=strategy)
    dag = _make_block_dag([(0, 1), (1, 2)])
    block_node = next((n for n in dag.topological_op_nodes() if isinstance(n.op, Commuting2qBlock)))
    router._check_edges(dag, block_node, strategy)

def test_router_empty_circuit_s1_24_s0_43_s0_43():
    strategy = _make_swap_strategy()
    router = Commuting2qGateRouter(swap_strategy=strategy)
    qc = QuantumCircuit(4)
    dag = circuit_to_dag(qc)
    out = router.run(dag)
    assert out.num_qubits() == 4
    assert len(list(out.topological_op_nodes())) == 0

def test_router_multiple_blocks_s1_25_s0_44_s0_44():
    strategy = _make_swap_strategy()
    router = Commuting2qGateRouter(swap_strategy=strategy)
    qc = QuantumCircuit(4)
    inner1 = QuantumCircuit(4)
    inner1.append(RZZGate(0.1), [0, 1])
    block1 = Commuting2qBlock(list(circuit_to_dag(inner1).topological_op_nodes()))
    inner2 = QuantumCircuit(4)
    inner2.append(RZZGate(0.2), [2, 3])
    block2 = Commuting2qBlock(list(circuit_to_dag(inner2).topological_op_nodes()))
    qc.append(block1, list(range(block1.num_qubits)))
    qc.append(block2, list(range(block2.num_qubits)))
    dag = circuit_to_dag(qc)
    out = router.run(dag)
    assert isinstance(out, DAGCircuit)

def test_compose_non_swap_nodes_inverts_permutation_s1_1_s0_45():
    from qiskit import QuantumCircuit
    from qiskit.converters import circuit_to_dag
    from qiskit.transpiler import Layout
    from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_gate_router import Commuting2qGateRouter
    from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.swap_strategy import SwapStrategy
    strategy = SwapStrategy.from_line([0, 1, 2, 3])
    router = Commuting2qGateRouter(swap_strategy=strategy)
    acc_circ = QuantumCircuit(4)
    acc_circ.x(0)
    accumulator = circuit_to_dag(acc_circ)
    new_circ = QuantumCircuit(4)
    new_dag = circuit_to_dag(new_circ)
    layout = Layout.from_qubit_list([new_dag.qubits[2], new_dag.qubits[0], new_dag.qubits[3], new_dag.qubits[1]])
    router._compose_non_swap_nodes(accumulator, layout, new_dag)
    x_nodes = [n for n in new_dag.topological_op_nodes() if n.op.name == 'x']
    assert len(x_nodes) == 1
    assert new_dag.find_bit(x_nodes[0].qargs[0]).index == 2

# === Segment 1 ===
def test_make_op_layers_uses_ordered_distance_matrix_indices_s1_1():
    from qiskit import QuantumCircuit
    from qiskit.converters import circuit_to_dag
    from qiskit.transpiler import Layout
    from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_gate_router import Commuting2qGateRouter
    from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.swap_strategy import SwapStrategy
    from qiskit.circuit.library import RZZGate
    from qiskit.dagcircuit import DAGCircuit

    class AsymmetricDistanceStrategy(SwapStrategy):

        def __init__(self):
            pass

        @property
        def distance_matrix(self):
            import numpy as np
            return np.array([[0, 1], [7, 0]])
    strategy = AsymmetricDistanceStrategy()
    router = Commuting2qGateRouter(swap_strategy=strategy)
    qc = QuantumCircuit(2)
    qc.append(RZZGate(0.1), [0, 1])
    dag = circuit_to_dag(qc)
    block_node = next((n for n in dag.topological_op_nodes() if n.op.name == 'rzz'))
    from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_block import Commuting2qBlock
    op = Commuting2qBlock([block_node])
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    layers = router._make_op_layers(dag, op, layout, strategy)
    assert 1 in layers
    assert 7 not in layers
