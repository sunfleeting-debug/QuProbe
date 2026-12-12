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
