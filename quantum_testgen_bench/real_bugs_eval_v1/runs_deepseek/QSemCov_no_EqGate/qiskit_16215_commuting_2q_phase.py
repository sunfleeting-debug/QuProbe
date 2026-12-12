# === Segment 0 ===
"""Tests for the Commuting2qGateRouter pass."""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, CZGate, RXXGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.layout import Layout
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_gate_router import Commuting2qGateRouter
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_block import Commuting2qBlock
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.swap_strategy import SwapStrategy

def _line_swap_strategy(num_qubits: int) -> SwapStrategy:
    """A simple line coupling map swap strategy."""
    cmap = [(i, i + 1) for i in range(num_qubits - 1)]
    return SwapStrategy.from_coupling_map(cmap)

def _make_block_circuit(edges, num_qubits, gate=None):
    """Build a circuit with a single Commuting2qBlock containing the given edges."""
    if gate is None:
        gate = CXGate()
    block = QuantumCircuit(num_qubits)
    for a, b in edges:
        block.append(gate, [a, b])
    return block

def test_init_defaults_s0_1():
    router = Commuting2qGateRouter()
    assert router._swap_strategy is None
    assert router._bit_indices is None
    assert router._edge_coloring is None

def test_init_with_edge_coloring_s0_2():
    coloring = {(0, 1): 0, (1, 2): 1, (2, 3): 0}
    router = Commuting2qGateRouter(edge_coloring=coloring)
    assert router._edge_coloring == coloring

def test_run_no_swap_strategy_raises_s0_3():
    router = Commuting2qGateRouter()
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    with pytest.raises(TranspilerError, match='No swap strategy'):
        router.run(dag)

def test_greedy_build_sub_layers_disjoint_edges_s0_4():
    g = CXGate()
    layer = {(0, 1): g, (2, 3): g}
    sub_layers = Commuting2qGateRouter._greedy_build_sub_layers(layer)
    assert len(sub_layers) == 1
    assert set(sub_layers[0].keys()) == {(0, 1), (2, 3)}

def test_greedy_build_sub_layers_shared_vertex_s0_5():
    g = CXGate()
    layer = {(0, 1): g, (1, 2): g}
    sub_layers = Commuting2qGateRouter._greedy_build_sub_layers(layer)
    assert len(sub_layers) == 2
    all_edges = set()
    for sl in sub_layers:
        all_edges |= set(sl.keys())
    assert all_edges == {(0, 1), (1, 2)}

def test_greedy_build_sub_layers_empty_s0_6():
    sub_layers = Commuting2qGateRouter._greedy_build_sub_layers({})
    assert sub_layers == []

def test_greedy_build_sub_layers_three_edges_s0_7():
    g = CXGate()
    layer = {(0, 1): g, (0, 2): g, (0, 3): g}
    sub_layers = Commuting2qGateRouter._greedy_build_sub_layers(layer)
    assert len(sub_layers) == 3
    for sl in sub_layers:
        assert len(sl) == 1

def test_edge_coloring_build_sub_layers_s0_8():
    coloring = {(0, 1): 0, (1, 2): 1, (2, 3): 0}
    router = Commuting2qGateRouter(edge_coloring=coloring)
    g = CXGate()
    layer = {(0, 1): g, (1, 2): g, (2, 3): g}
    sub_layers = router._edge_coloring_build_sub_layers(layer)
    assert len(sub_layers) == 2
    assert set(sub_layers[0].keys()) == {(0, 1), (2, 3)}
    assert set(sub_layers[1].keys()) == {(1, 2)}

def test_build_sub_layers_dispatches_to_edge_coloring_s0_9():
    coloring = {(0, 1): 0, (1, 2): 1}
    router = Commuting2qGateRouter(edge_coloring=coloring)
    g = CXGate()
    layer = {(0, 1): g, (1, 2): g}
    sub_layers = router._build_sub_layers(layer)
    assert len(sub_layers) == 2

def test_build_sub_layers_dispatches_to_greedy_s0_10():
    router = Commuting2qGateRouter()
    g = CXGate()
    layer = {(0, 1): g, (2, 3): g}
    sub_layers = router._build_sub_layers(layer)
    assert len(sub_layers) == 1

def test_position_in_cmap_trivial_layout_s0_11():
    router = Commuting2qGateRouter()
    qc = QuantumCircuit(3)
    dag = circuit_to_dag(qc)
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    pos = router._position_in_cmap(dag, 0, 1, layout)
    assert pos == (0, 1)

def test_position_in_cmap_after_swap_s0_12():
    router = Commuting2qGateRouter()
    qc = QuantumCircuit(3)
    dag = circuit_to_dag(qc)
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    layout.swap(0, 1)
    pos = router._position_in_cmap(dag, 0, 1, layout)
    assert pos == (1, 0)

def test_compose_non_swap_nodes_s0_13():
    router = Commuting2qGateRouter()
    qc = QuantumCircuit(3)
    new_dag = circuit_to_dag(qc)
    accumulator = new_dag.copy_empty_like()
    accumulator.global_phase = 0
    accumulator.apply_operation_back(Gate('mygate', 1, []), [qc.qubits[0]], [])
    layout = Layout.generate_trivial_layout(*new_dag.qregs.values())
    result = router._compose_non_swap_nodes(accumulator, layout, new_dag)
    assert isinstance(result, DAGCircuit)
    assert len(list(result.topological_op_nodes())) == 0
    assert len(list(new_dag.topological_op_nodes())) == 1

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, CZGate, RXXGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.layout import Layout
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_gate_router import Commuting2qGateRouter
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_block import Commuting2qBlock
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.swap_strategy import SwapStrategy

def _line_swap_strategy_s1(n):
    """Line coupling map 0-1-2-...-(n-1)."""
    return SwapStrategy.from_line(list(range(n)))

def _make_commuting_block(edges, gate=None):
    """Build a Commuting2qBlock from a list of edges using a fixed gate."""
    if gate is None:
        gate = CXGate()
    qc = QuantumCircuit(max((max(e) for e in edges)) + 1)
    for e in edges:
        qc.append(gate, list(e))
    return Commuting2qBlock(qc.data)

def test_qsc_r1_edge_coloring_build_sub_layers_exact_partition_s1_1():
    """Edge coloring must partition edges into color-indexed sub-layers exactly."""
    coloring = {(0, 1): 0, (1, 2): 1, (2, 3): 0}
    router = Commuting2qGateRouter(edge_coloring=coloring)
    g = CXGate()
    current_layer = {(0, 1): g, (1, 2): g, (2, 3): g}
    sub_layers = router._edge_coloring_build_sub_layers(current_layer)
    assert len(sub_layers) == 2
    assert set(sub_layers[0].keys()) == {(0, 1), (2, 3)}
    assert set(sub_layers[1].keys()) == {(1, 2)}
    assert sub_layers[0][0, 1] is g
    assert sub_layers[0][2, 3] is g
    assert sub_layers[1][1, 2] is g

def test_qsc_r1_edge_coloring_build_sub_layers_three_colors_s1_2():
    """Three distinct colors produce three sub-layers with exact membership."""
    coloring = {(0, 1): 0, (1, 2): 1, (2, 3): 2, (3, 0): 0}
    router = Commuting2qGateRouter(edge_coloring=coloring)
    g = CZGate()
    current_layer = {(0, 1): g, (1, 2): g, (2, 3): g, (3, 0): g}
    sub_layers = router._edge_coloring_build_sub_layers(current_layer)
    assert len(sub_layers) == 3
    assert set(sub_layers[0].keys()) == {(0, 1), (3, 0)}
    assert set(sub_layers[1].keys()) == {(1, 2)}
    assert set(sub_layers[2].keys()) == {(2, 3)}

def test_qsc_r1_build_sub_layers_dispatches_to_edge_coloring_s1_3():
    """When edge_coloring is set, _build_sub_layers must use it."""
    coloring = {(0, 1): 0, (1, 2): 1}
    router = Commuting2qGateRouter(edge_coloring=coloring)
    g = CXGate()
    current_layer = {(0, 1): g, (1, 2): g}
    sub_layers = router._build_sub_layers(current_layer)
    assert len(sub_layers) == 2
    assert set(sub_layers[0].keys()) == {(0, 1)}
    assert set(sub_layers[1].keys()) == {(1, 2)}

def test_qsc_r1_build_sub_layers_dispatches_to_greedy_s1_4():
    """Without edge_coloring, _build_sub_layers must use greedy."""
    router = Commuting2qGateRouter()
    g = CXGate()
    current_layer = {(0, 1): g, (1, 2): g}
    sub_layers = router._build_sub_layers(current_layer)
    assert len(sub_layers) == 2
    assert all((len(sl) == 1 for sl in sub_layers))
    all_edges = set()
    for sl in sub_layers:
        all_edges |= set(sl.keys())
    assert all_edges == {(0, 1), (1, 2)}

def test_qsc_r1_greedy_build_sub_layers_disjoint_edges_one_layer_s1_5():
    """Disjoint edges must all land in a single sub-layer."""
    g = CXGate()
    current_layer = {(0, 1): g, (2, 3): g}
    sub_layers = Commuting2qGateRouter._greedy_build_sub_layers(current_layer)
    assert len(sub_layers) == 1
    assert set(sub_layers[0].keys()) == {(0, 1), (2, 3)}

def test_qsc_r1_greedy_build_sub_layers_chain_three_layers_s1_6():
    """A path 0-1-2-3-4 with all edges requires 2 sub-layers (edge coloring of path)."""
    g = CXGate()
    current_layer = {(0, 1): g, (1, 2): g, (2, 3): g, (3, 4): g}
    sub_layers = Commuting2qGateRouter._greedy_build_sub_layers(current_layer)
    assert len(sub_layers) == 2
    for sl in sub_layers:
        verts = []
        for e in sl:
            verts.extend(e)
        assert len(verts) == len(set(verts))
    covered = set()
    for sl in sub_layers:
        covered |= set(sl.keys())
    assert covered == {(0, 1), (1, 2), (2, 3), (3, 4)}

def test_qsc_r1_greedy_build_sub_layers_star_requires_three_layers_s1_7():
    """Star graph centered at 0 with leaves 1,2,3 needs 3 sub-layers."""
    g = CXGate()
    current_layer = {(0, 1): g, (0, 2): g, (0, 3): g}
    sub_layers = Commuting2qGateRouter._greedy_build_sub_layers(current_layer)
    assert len(sub_layers) == 3
    for sl in sub_layers:
        assert len(sl) == 1

def test_qsc_r1_greedy_build_sub_layers_empty_s1_8():
    """Empty input yields empty list."""
    assert Commuting2qGateRouter._greedy_build_sub_layers({}) == []

def test_qsc_r1_position_in_cmap_trivial_layout_s1_9():
    """With trivial layout, positions equal the physical indices."""
    qc = QuantumCircuit(4)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter()
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    pos = router._position_in_cmap(dag, 0, 1, layout)
    assert pos == (0, 1)
    pos = router._position_in_cmap(dag, 2, 3, layout)
    assert pos == (2, 3)

def test_qsc_r1_position_in_cmap_after_swap_s1_10():
    """After swapping physical 0 and 1, positions must reflect the swap."""
    qc = QuantumCircuit(3)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter()
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    layout.swap(0, 1)
    pos = router._position_in_cmap(dag, 0, 1, layout)
    assert pos == (1, 0)

def test_qsc_r1_compose_non_swap_nodes_preserves_ops_s1_11():
    """Accumulator ops must be composed into new_dag with correct qubit order."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter()
    new_dag = dag.copy_empty_like()
    accumulator = new_dag.copy_empty_like()
    accumulator.global_phase = 0
    for node in dag.topological_op_nodes():
        accumulator.apply_operation_back(node.op, node.qargs, node.cargs)
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    result = router._compose_non_swap_nodes(accumulator, layout, new_dag)
    assert isinstance(result, DAGCircuit)
    assert len(result.op_nodes()) == 0
    assert len(new_dag.op_nodes()) == 2
    names = sorted((n.op.name for n in new_dag.op_nodes()))
    assert names == ['cx', 'h']

def test_qsc_r1_run_no_swap_strategy_raises_s1_12():
    """run() with no swap strategy and no property set must raise TranspilerError."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter()
    with pytest.raises(TranspilerError, match='No swap strategy'):
        router.run(dag)

def test_qsc_r1_run_multiple_qregs_raises_s1_13():
    """run() with more than one quantum register must raise TranspilerError."""
    from qiskit.circuit import QuantumRegister
    qr1 = QuantumRegister(1, 'a')
    qr2 = QuantumRegister(1, 'b')
    qc = QuantumCircuit(qr1, qr2)
    qc.cx(qr1[0], qr2[0])
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(swap_strategy=_line_swap_strategy_s1(2))
    with pytest.raises(TranspilerError, match='one quantum register'):
        router.run(dag)

def test_qsc_r1_run_swap_strategy_from_property_set_s1_14():
    """run() must pick up swap_strategy from property_set when not given at init."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter()
    router.property_set['swap_strategy'] = _line_swap_strategy_s1(2)
    result = router.run(dag)
    assert isinstance(result, DAGCircuit)
    assert 'original_layout' in router.property_set
    assert 'virtual_permutation_layout' in router.property_set

def test_qsc_r1_edge_coloring_vs_greedy_same_gates_s1_15():
    """Both sub-layer builders must cover the same gate set."""
    g = CXGate()
    current_layer = {(0, 1): g, (1, 2): g, (2, 3): g}
    greedy = Commuting2qGateRouter._greedy_build_sub_layers(current_layer)
    coloring = {(0, 1): 0, (1, 2): 1, (2, 3): 0}
    router = Commuting2qGateRouter(edge_coloring=coloring)
    colored = router._edge_coloring_build_sub_layers(current_layer)

    def _covered(sls):
        s = set()
        for sl in sls:
            s |= set(sl.keys())
        return s
    assert _covered(greedy) == _covered(colored) == {(0, 1), (1, 2), (2, 3)}

def test_qsc_r1_edge_coloring_cycle_four_exact_s1_16():
    """4-cycle with 2-coloring: each color gets exactly 2 opposite edges."""
    coloring = {(0, 1): 0, (1, 2): 1, (2, 3): 0, (3, 0): 1}
    router = Commuting2qGateRouter(edge_coloring=coloring)
    g = CXGate()
    current_layer = {(0, 1): g, (1, 2): g, (2, 3): g, (3, 0): g}
    sub_layers = router._edge_coloring_build_sub_layers(current_layer)
    assert len(sub_layers) == 2
    assert set(sub_layers[0].keys()) == {(0, 1), (2, 3)}
    assert set(sub_layers[1].keys()) == {(1, 2), (3, 0)}

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, CZGate, RXXGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.layout import Layout
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_gate_router import Commuting2qGateRouter
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_block import Commuting2qBlock
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.swap_strategy import SwapStrategy

def _line_swap_strategy_s2():
    """A 4-qubit line coupling map swap strategy."""
    return SwapStrategy.from_line([0, 1, 2, 3])

def _make_block_circuit_s2(edges, gate_factory=None):
    """Build a circuit with a single Commuting2qBlock over the given edges."""
    if gate_factory is None:
        gate_factory = lambda: CXGate()
    qc = QuantumCircuit(4)
    block = QuantumCircuit(4)
    for a, b in edges:
        block.append(gate_factory(), [a, b])
    qc.append(Commuting2qBlock(block), list(range(4)))
    return qc

def test_qsc_r2_run_raises_when_qubits_not_in_register_s2_1():
    """Line 164: circuit has qubits not contained in the qubit register."""
    qc = QuantumCircuit(4)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    from qiskit.circuit import Qubit
    extra = Qubit()
    dag.add_qubits([extra])
    router = Commuting2qGateRouter(swap_strategy=_line_swap_strategy_s2())
    with pytest.raises(TranspilerError) as excinfo:
        router.run(dag)
    assert 'qubits not contained in the qubit register' in str(excinfo.value)

def test_qsc_r2_run_raises_no_swap_strategy_s2_2():
    """Line 154: no swap strategy given at init or in property set."""
    qc = QuantumCircuit(4)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter()
    with pytest.raises(TranspilerError) as excinfo:
        router.run(dag)
    assert 'No swap strategy' in str(excinfo.value)

def test_qsc_r2_run_raises_multiple_qregs_s2_3():
    """Line 159-161: circuit with more than one quantum register."""
    from qiskit.circuit import QuantumRegister
    qr1 = QuantumRegister(2, 'a')
    qr2 = QuantumRegister(2, 'b')
    qc = QuantumCircuit(qr1, qr2)
    qc.cx(qr1[0], qr1[1])
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(swap_strategy=_line_swap_strategy_s2())
    with pytest.raises(TranspilerError) as excinfo:
        router.run(dag)
    assert 'one quantum register' in str(excinfo.value)

def test_qsc_r2_build_sub_layers_edge_coloring_dispatch_s2_4():
    """Lines 266-267: edge coloring path selected when edge_coloring set."""
    router = Commuting2qGateRouter(swap_strategy=_line_swap_strategy_s2(), edge_coloring={(0, 1): 0, (1, 2): 1})
    layer = {(0, 1): CXGate(), (1, 2): CXGate()}
    sub = router._build_sub_layers(layer)
    assert len(sub) == 2
    assert (0, 1) in sub[0]
    assert (1, 2) in sub[1]

def test_qsc_r2_build_sub_layers_greedy_dispatch_s2_5():
    """Lines 268-269: greedy path selected when edge_coloring is None."""
    router = Commuting2qGateRouter(swap_strategy=_line_swap_strategy_s2())
    layer = {(0, 1): CXGate(), (1, 2): CXGate()}
    sub = router._build_sub_layers(layer)
    assert len(sub) == 2

def test_qsc_r2_greedy_build_sub_layers_disjoint_s2_6():
    """Lines 289-306: disjoint edges go in one sub-layer."""
    layer = {(0, 1): CXGate(), (2, 3): CXGate()}
    sub = Commuting2qGateRouter._greedy_build_sub_layers(layer)
    assert len(sub) == 1
    assert set(sub[0].keys()) == {(0, 1), (2, 3)}

def test_qsc_r2_edge_coloring_build_sub_layers_s2_7():
    """Lines 275-282: edge coloring groups by color."""
    router = Commuting2qGateRouter(swap_strategy=_line_swap_strategy_s2(), edge_coloring={(0, 1): 0, (1, 2): 1, (2, 3): 0})
    layer = {(0, 1): CXGate(), (1, 2): CXGate(), (2, 3): CXGate()}
    sub = router._edge_coloring_build_sub_layers(layer)
    assert len(sub) == 2
    assert set(sub[0].keys()) == {(0, 1), (2, 3)}
    assert set(sub[1].keys()) == {(1, 2)}
