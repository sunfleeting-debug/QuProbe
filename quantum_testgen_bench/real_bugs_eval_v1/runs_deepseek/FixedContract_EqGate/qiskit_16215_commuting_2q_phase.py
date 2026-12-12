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
    return SwapStrategy.from_line(list(range(n)))

def _make_block(gate, edges):
    qc = QuantumCircuit(max((max(e) for e in edges)) + 1)
    for e in edges:
        qc.append(gate, list(e))
    return Commuting2qBlock(qc)

def test_fceg_r1_greedy_sub_layers_disjoint_edges_s1_1():
    """[I5] Non-commuting pairs / asymmetric edges: greedy sub-layers must be edge-disjoint."""
    router = Commuting2qGateRouter(swap_strategy=_line_swap_strategy_s1(4))
    g = CXGate()
    current_layer = {(0, 1): g, (1, 2): g, (2, 3): g, (0, 3): g}
    sub_layers = router._greedy_build_sub_layers(current_layer)
    seen = []
    for sl in sub_layers:
        for e in sl:
            seen.append(e)
    assert sorted(seen) == sorted(current_layer.keys())
    for sl in sub_layers:
        verts = []
        for e in sl:
            verts.extend(e)
        assert len(verts) == len(set(verts))
    assert (0, 1) in sub_layers[0]
    assert (2, 3) in sub_layers[0]

def test_fceg_r1_edge_coloring_sub_layers_exact_s1_2():
    """[O1] Edge coloring: exact sub-layer partition by color index."""
    coloring = {(0, 1): 0, (1, 2): 1, (2, 3): 0}
    router = Commuting2qGateRouter(swap_strategy=_line_swap_strategy_s1(4), edge_coloring=coloring)
    g = CXGate()
    current_layer = {(0, 1): g, (1, 2): g, (2, 3): g}
    sub_layers = router._edge_coloring_build_sub_layers(current_layer)
    assert len(sub_layers) == 2
    assert set(sub_layers[0].keys()) == {(0, 1), (2, 3)}
    assert set(sub_layers[1].keys()) == {(1, 2)}
    for sl in sub_layers:
        for gate in sl.values():
            assert gate is g

def test_fceg_r1_build_sub_layers_dispatch_s1_3():
    """[O4] Dispatch: _build_sub_layers uses edge coloring when provided."""
    coloring = {(0, 1): 0, (1, 2): 1}
    router = Commuting2qGateRouter(swap_strategy=_line_swap_strategy_s1(3), edge_coloring=coloring)
    g = CXGate()
    sub_layers = router._build_sub_layers({(0, 1): g, (1, 2): g})
    assert len(sub_layers) == 2
    assert set(sub_layers[0].keys()) == {(0, 1)}
    assert set(sub_layers[1].keys()) == {(1, 2)}

def test_fceg_r1_run_raises_without_swap_strategy_s1_4():
    """[O4] Contract: run raises TranspilerError when no swap strategy is available."""
    router = Commuting2qGateRouter()
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    with pytest.raises(TranspilerError, match='No swap strategy'):
        router.run(dag)

def test_fceg_r1_run_raises_multiple_qregs_s1_5():
    """[O4] Contract: run raises when circuit has more than one quantum register."""
    router = Commuting2qGateRouter(swap_strategy=_line_swap_strategy_s1(2))
    qc = QuantumCircuit(2)
    qc.add_register(qc.qregs[0].__class__(2, 'extra'))
    dag = circuit_to_dag(qc)
    with pytest.raises(TranspilerError, match='one quantum register'):
        router.run(dag)

def test_fceg_r1_position_in_cmap_identity_layout_s1_6():
    """[O1] _position_in_cmap with trivial layout returns physical indices."""
    router = Commuting2qGateRouter(swap_strategy=_line_swap_strategy_s1(4))
    qc = QuantumCircuit(4)
    dag = circuit_to_dag(qc)
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    b0, b1 = router._position_in_cmap(dag, 0, 2, layout)
    assert (b0, b1) == (0, 2)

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

def _line_swap_strategy_s2(n):
    return SwapStrategy.from_line(list(range(n)))

def _make_block_circuit_s2(edges, gate_factory, n):
    qc = QuantumCircuit(n)
    block = QuantumCircuit(n)
    for a, b in edges:
        block.append(gate_factory(), [a, b])
    qc.append(Commuting2qBlock(block), list(range(n)))
    return qc

def test_fceg_r2_greedy_vs_edge_coloring_differential_s2_1():
    """[O4] Greedy and edge-coloring sub-layer builders must produce valid
    partitions of the same edge set (differential cross-path)."""
    edges = [(0, 1), (1, 2), (2, 3), (0, 3)]
    layer = {e: CXGate() for e in edges}
    greedy = Commuting2qGateRouter._greedy_build_sub_layers(dict(layer))
    coloring = {(0, 1): 0, (1, 2): 1, (2, 3): 0, (0, 3): 1}
    router = Commuting2qGateRouter(edge_coloring=coloring)
    colored = router._edge_coloring_build_sub_layers(dict(layer))
    greedy_edges = set()
    for sub in greedy:
        greedy_edges |= set(sub.keys())
    colored_edges = set()
    for sub in colored:
        colored_edges |= set(sub.keys())
    assert greedy_edges == set(edges)
    assert colored_edges == set(edges)
    for sub in greedy + colored:
        verts = []
        for a, b in sub:
            verts.extend([a, b])
        assert len(verts) == len(set(verts))
    for color, sub in enumerate(colored):
        for e in sub:
            assert coloring[e] == color

def test_fceg_r2_greedy_sub_layers_are_maximal_matchings_s2_2():
    """[O4] Greedy builder: each produced sub-layer is a maximal matching
    of the remaining edges (no edge can be added without conflict)."""
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]
    layer = {e: CXGate() for e in edges}
    sub_layers = Commuting2qGateRouter._greedy_build_sub_layers(dict(layer))
    remaining = set(edges)
    for sub in sub_layers:
        verts = []
        for a, b in sub:
            verts.extend([a, b])
        assert len(verts) == len(set(verts))
        for e in remaining - set(sub.keys()):
            if not set(e) & set(verts):
                raise AssertionError('greedy sub-layer not maximal')
        remaining -= set(sub.keys())
    assert remaining == set()

def test_fceg_r2_run_raises_without_swap_strategy_s2_3():
    """[O4] Documented exception contract: no swap strategy -> TranspilerError."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter()
    with pytest.raises(TranspilerError):
        router.run(dag)

def test_fceg_r2_position_in_cmap_tracks_layout_swaps_s2_4():
    """[O4] _position_in_cmap must reflect the current layout mapping."""
    n = 3
    qc = QuantumCircuit(n)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(swap_strategy=_line_swap_strategy_s2(n))
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    b0, b1 = router._position_in_cmap(dag, 0, 1, layout)
    assert (b0, b1) == (0, 1)
    layout.swap(0, 1)
    b0, b1 = router._position_in_cmap(dag, 0, 1, layout)
    assert (b0, b1) == (1, 0)

def test_fceg_r2_edge_coloring_build_sub_layers_respects_colors_s2_5():
    """[O4] Edge-coloring builder must place each edge in its assigned color slot."""
    edges = [(0, 1), (1, 2), (2, 3)]
    coloring = {(0, 1): 0, (1, 2): 1, (2, 3): 0}
    router = Commuting2qGateRouter(edge_coloring=coloring)
    layer = {e: CXGate() for e in edges}
    sub_layers = router._edge_coloring_build_sub_layers(dict(layer))
    assert len(sub_layers) == 2
    assert set(sub_layers[0].keys()) == {(0, 1), (2, 3)}
    assert set(sub_layers[1].keys()) == {(1, 2)}

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate, QuantumRegister
from qiskit.circuit.library import CXGate, CZGate, RXXGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.layout import Layout
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_gate_router import Commuting2qGateRouter
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.commuting_2q_block import Commuting2qBlock
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing.swap_strategy import SwapStrategy

def _line_swap_strategy_s3(n):
    return SwapStrategy.from_line(list(range(n)))

def _make_block_circuit_s3(edges, gate_factory, n):
    qc = QuantumCircuit(n)
    block = QuantumCircuit(n)
    for a, b in edges:
        block.append(gate_factory(), [a, b])
    qc.append(Commuting2qBlock(block), list(range(n)))
    return qc

def test_fceg_r2_run_raises_multiple_qregs_s3_1():
    """[O4] Documented exception: multiple quantum registers rejected."""
    qr1 = QuantumRegister(1, 'a')
    qr2 = QuantumRegister(1, 'b')
    qc3 = QuantumCircuit(qr1, qr2)
    qc3.cx(qr1[0], qr2[0])
    dag = circuit_to_dag(qc3)
    router = Commuting2qGateRouter(swap_strategy=_line_swap_strategy_s3(2))
    with pytest.raises(TranspilerError):
        router.run(dag)
