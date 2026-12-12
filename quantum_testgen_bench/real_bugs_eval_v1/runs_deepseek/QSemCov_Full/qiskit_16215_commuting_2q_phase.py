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

def _make_block_circuit_s1(edges, gate_factory=None):
    """Build a circuit with a Commuting2qBlock containing the given edges."""
    if gate_factory is None:
        gate_factory = lambda: CXGate()
    n = max((max(e) for e in edges)) + 1
    qc = QuantumCircuit(n)
    block = QuantumCircuit(n)
    for a, b in edges:
        block.append(gate_factory(), [a, b])
    qc.append(Commuting2qBlock(block), list(range(n)))
    return qc

def test_qsc_r1_edge_coloring_build_sub_layers_exact_partition_s1_1():
    """[TDS-UNEXERCISED-KEYS] _edge_coloring_build_sub_layers must partition
    edges by their assigned color, preserving exact gate identity."""
    router = Commuting2qGateRouter(edge_coloring={(0, 1): 0, (1, 2): 1, (2, 3): 0})
    g01, g12, g23 = (CXGate(), CZGate(), RXXGate(0.37))
    current_layer = {(0, 1): g01, (1, 2): g12, (2, 3): g23}
    sub_layers = router._edge_coloring_build_sub_layers(current_layer)
    assert len(sub_layers) == 2
    assert set(sub_layers[0].keys()) == {(0, 1), (2, 3)}
    assert sub_layers[0][0, 1] is g01
    assert sub_layers[0][2, 3] is g23
    assert set(sub_layers[1].keys()) == {(1, 2)}
    assert sub_layers[1][1, 2] is g12

def test_qsc_r1_edge_coloring_build_sub_layers_three_colors_s1_2():
    """[TDS-UNEXERCISED-KEYS] Three distinct colors produce three sub-layers
    with exact edge membership."""
    router = Commuting2qGateRouter(edge_coloring={(0, 1): 0, (1, 2): 1, (2, 3): 2})
    g01, g12, g23 = (CXGate(), CZGate(), RXXGate(0.73))
    sub_layers = router._edge_coloring_build_sub_layers({(0, 1): g01, (1, 2): g12, (2, 3): g23})
    assert len(sub_layers) == 3
    assert sub_layers[0] == {(0, 1): g01}
    assert sub_layers[1] == {(1, 2): g12}
    assert sub_layers[2] == {(2, 3): g23}

def test_qsc_r1_greedy_build_sub_layers_exact_partition_s1_3():
    """[TDS-UNEXERCISED-KEYS] _greedy_build_sub_layers must produce a valid
    edge-disjoint partition covering all input edges exactly once."""
    g01, g12, g23 = (CXGate(), CZGate(), RXXGate(0.37))
    current_layer = {(0, 1): g01, (1, 2): g12, (2, 3): g23}
    sub_layers = Commuting2qGateRouter._greedy_build_sub_layers(current_layer)
    covered = {}
    for sl in sub_layers:
        for e, g in sl.items():
            assert e not in covered
            covered[e] = g
    assert set(covered.keys()) == {(0, 1), (1, 2), (2, 3)}
    assert covered[0, 1] is g01
    assert covered[1, 2] is g12
    assert covered[2, 3] is g23
    for sl in sub_layers:
        verts = []
        for a, b in sl:
            verts.extend([a, b])
        assert len(verts) == len(set(verts))

def test_qsc_r1_greedy_build_sub_layers_disjoint_edges_single_layer_s1_4():
    """[TDS-UNEXERCISED-KEYS] Fully disjoint edges collapse to one sub-layer."""
    g01, g23 = (CXGate(), CZGate())
    sub_layers = Commuting2qGateRouter._greedy_build_sub_layers({(0, 1): g01, (2, 3): g23})
    assert len(sub_layers) == 1
    assert sub_layers[0] == {(0, 1): g01, (2, 3): g23}

def test_qsc_r1_build_sub_layers_dispatches_to_edge_coloring_s1_5():
    """[TDS-UNEXERCISED-KEYS] _build_sub_layers must dispatch to edge coloring
    when _edge_coloring is set, producing the exact color partition."""
    router = Commuting2qGateRouter(edge_coloring={(0, 1): 0, (1, 2): 1})
    g01, g12 = (CXGate(), CZGate())
    sub_layers = router._build_sub_layers({(0, 1): g01, (1, 2): g12})
    assert len(sub_layers) == 2
    assert sub_layers[0] == {(0, 1): g01}
    assert sub_layers[1] == {(1, 2): g12}

def test_qsc_r1_build_sub_layers_dispatches_to_greedy_s1_6():
    """[TDS-UNEXERCISED-KEYS] _build_sub_layers must dispatch to greedy when
    _edge_coloring is None."""
    router = Commuting2qGateRouter()
    g01, g12 = (CXGate(), CZGate())
    sub_layers = router._build_sub_layers({(0, 1): g01, (1, 2): g12})
    assert len(sub_layers) == 2
    covered = {}
    for sl in sub_layers:
        covered.update(sl)
    assert covered == {(0, 1): g01, (1, 2): g12}

def test_qsc_r1_position_in_cmap_exact_indices_s1_7():
    """[TDS-UNEXERCISED-KEYS] _position_in_cmap must return the exact physical
    bit indices for the given virtual qubits under the layout."""
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter()
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    assert router._position_in_cmap(dag, 0, 1, layout) == (0, 1)
    assert router._position_in_cmap(dag, 1, 2, layout) == (1, 2)
    assert router._position_in_cmap(dag, 0, 2, layout) == (0, 2)

def test_qsc_r1_position_in_cmap_after_swap_s1_8():
    """[TDS-UNEXERCISED-KEYS] _position_in_cmap must reflect a non-trivial
    layout permutation exactly."""
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter()
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    layout.swap(0, 1)
    assert router._position_in_cmap(dag, 0, 1, layout) == (1, 0)
    assert router._position_in_cmap(dag, 0, 2, layout) == (1, 2)

def test_qsc_r1_compose_non_swap_nodes_exact_gate_preservation_s1_9():
    """[TDS-UNEXERCISED-KEYS] _compose_non_swap_nodes must transfer accumulated
    non-swap nodes into new_dag with exact gate identity and qubit mapping."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter()
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    new_dag = dag.copy_empty_like()
    accumulator = new_dag.copy_empty_like()
    accumulator.global_phase = 0
    for node in dag.topological_op_nodes():
        accumulator.apply_operation_back(node.op, node.qargs, node.cargs)
    result = router._compose_non_swap_nodes(accumulator, layout, new_dag)
    assert isinstance(result, DAGCircuit)
    assert len(result.op_nodes()) == 0
    ops = list(new_dag.topological_op_nodes())
    assert len(ops) == 2
    assert ops[0].op.name == 'h'
    assert ops[1].op.name == 'cx'

def test_qsc_r1_compose_non_swap_nodes_returns_empty_accumulator_s1_10():
    """[TDS-UNEXERCISED-KEYS] The returned accumulator must be empty with
    global_phase reset to 0."""
    qc = QuantumCircuit(2)
    qc.x(0)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter()
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    new_dag = dag.copy_empty_like()
    accumulator = new_dag.copy_empty_like()
    accumulator.global_phase = 0.5
    for node in dag.topological_op_nodes():
        accumulator.apply_operation_back(node.op, node.qargs, node.cargs)
    result = router._compose_non_swap_nodes(accumulator, layout, new_dag)
    assert len(result.op_nodes()) == 0
    assert result.global_phase == 0

def test_qsc_r1_run_raises_without_swap_strategy_s1_11():
    """[PCV-COLLAPSED] run must raise TranspilerError with the exact message
    when no swap strategy is given at init or in the property set."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter()
    with pytest.raises(TranspilerError) as excinfo:
        router.run(dag)
    assert 'No swap strategy given at init or in the property set.' in str(excinfo.value)

def test_qsc_r1_run_raises_multiple_qregs_s1_12():
    """[PCV-COLLAPSED] run must raise TranspilerError when the circuit has
    more than one quantum register."""
    from qiskit.circuit import QuantumRegister
    qr1 = QuantumRegister(1, 'a')
    qr2 = QuantumRegister(1, 'b')
    qc = QuantumCircuit(qr1, qr2)
    qc.cx(qr1[0], qr2[0])
    dag = circuit_to_dag(qc)
    strategy = _line_swap_strategy_s1(2)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    with pytest.raises(TranspilerError) as excinfo:
        router.run(dag)
    assert 'runs on circuits with one quantum register' in str(excinfo.value)

def test_qsc_r1_run_raises_qubits_not_in_register_s1_13():
    """[PCV-COLLAPSED] run must raise TranspilerError when the circuit has
    qubits not contained in the qubit register."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    from qiskit.circuit import Qubit
    extra = Qubit()
    dag.add_qubits([extra])
    strategy = _line_swap_strategy_s1(2)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    with pytest.raises(TranspilerError) as excinfo:
        router.run(dag)
    assert 'Circuit has qubits not contained in the qubit register.' in str(excinfo.value)

def test_qsc_r1_edge_coloring_with_fractional_angle_gates_s1_14():
    """[PCV-COLLAPSED] Edge coloring must preserve exact fractional-angle
    RXX gates (nonzero imaginary phase) in the correct sub-layers."""
    router = Commuting2qGateRouter(edge_coloring={(0, 1): 0, (1, 2): 1, (2, 3): 0})
    g01 = RXXGate(0.37)
    g12 = RXXGate(0.73)
    g23 = RXXGate(1.11)
    sub_layers = router._edge_coloring_build_sub_layers({(0, 1): g01, (1, 2): g12, (2, 3): g23})
    assert sub_layers[0][0, 1].params[0] == 0.37
    assert sub_layers[0][2, 3].params[0] == 1.11
    assert sub_layers[1][1, 2].params[0] == 0.73

def test_qsc_r1_greedy_with_fractional_angle_gates_s1_15():
    """[PCV-COLLAPSED] Greedy sub-layering must preserve exact fractional-angle
    RXX gate parameters."""
    g01 = RXXGate(0.37)
    g12 = RXXGate(0.73)
    sub_layers = Commuting2qGateRouter._greedy_build_sub_layers({(0, 1): g01, (1, 2): g12})
    covered = {}
    for sl in sub_layers:
        covered.update(sl)
    assert covered[0, 1].params[0] == 0.37
    assert covered[1, 2].params[0] == 0.73

def test_qsc_r1_run_empty_circuit_s1_16():
    """[TDS-UNEXERCISED-KEYS] run on an empty circuit must return an empty
    DAG and set the property set entries."""
    strategy = _line_swap_strategy_s1(2)
    qc = QuantumCircuit(2)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    result = router.run(dag)
    assert isinstance(result, DAGCircuit)
    assert len(result.op_nodes()) == 0
    assert 'original_layout' in router.property_set
    assert 'virtual_permutation_layout' in router.property_set

def test_qsc_r1_edge_coloring_empty_layer_s1_17():
    """[TDS-UNEXERCISED-KEYS] _edge_coloring_build_sub_layers on an empty
    layer must return a list of empty dicts (one per color)."""
    router = Commuting2qGateRouter(edge_coloring={(0, 1): 0, (1, 2): 1})
    sub_layers = router._edge_coloring_build_sub_layers({})
    assert len(sub_layers) == 2
    assert sub_layers[0] == {}
    assert sub_layers[1] == {}

def test_qsc_r1_greedy_empty_layer_s1_18():
    """[TDS-UNEXERCISED-KEYS] _greedy_build_sub_layers on an empty layer must
    return an empty list."""
    sub_layers = Commuting2qGateRouter._greedy_build_sub_layers({})
    assert sub_layers == []

def test_qsc_r1_position_in_cmap_identity_layout_s1_19():
    """[TDS-UNEXERCISED-KEYS] _position_in_cmap with identity layout must
    return the input indices exactly."""
    qc = QuantumCircuit(4)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter()
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    for j in range(4):
        for k in range(4):
            if j != k:
                assert router._position_in_cmap(dag, j, k, layout) == (j, k)

def test_qsc_r1_compose_non_swap_nodes_with_permuted_layout_s1_20():
    """[TDS-UNEXERCISED-KEYS] _compose_non_swap_nodes must correctly reorder
    qubits according to a non-trivial layout permutation."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.x(1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter()
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    layout.swap(0, 1)
    new_dag = dag.copy_empty_like()
    accumulator = new_dag.copy_empty_like()
    accumulator.global_phase = 0
    for node in dag.topological_op_nodes():
        accumulator.apply_operation_back(node.op, node.qargs, node.cargs)
    result = router._compose_non_swap_nodes(accumulator, layout, new_dag)
    assert len(result.op_nodes()) == 0
    ops = list(new_dag.topological_op_nodes())
    assert len(ops) == 2
    names = {op.op.name for op in ops}
    assert names == {'h', 'x'}

def test_qsc_r1_edge_coloring_build_sub_layers_preserves_gate_identity_s1_21():
    """[TDS-UNEXERCISED-KEYS] _edge_coloring_build_sub_layers must preserve
    exact gate object identity (not copies)."""
    router = Commuting2qGateRouter(edge_coloring={(0, 1): 0, (1, 2): 1})
    g01 = CXGate()
    g12 = CZGate()
    sub_layers = router._edge_coloring_build_sub_layers({(0, 1): g01, (1, 2): g12})
    assert sub_layers[0][0, 1] is g01
    assert sub_layers[1][1, 2] is g12

def test_qsc_r1_greedy_build_sub_layers_preserves_gate_identity_s1_22():
    """[TDS-UNEXERCISED-KEYS] _greedy_build_sub_layers must preserve exact
    gate object identity (not copies)."""
    g01 = CXGate()
    g12 = CZGate()
    sub_layers = Commuting2qGateRouter._greedy_build_sub_layers({(0, 1): g01, (1, 2): g12})
    covered = {}
    for sl in sub_layers:
        covered.update(sl)
    assert covered[0, 1] is g01
    assert covered[1, 2] is g12

def test_qsc_r1_run_with_swap_strategy_and_no_blocks_s1_23():
    """[TDS-UNEXERCISED-KEYS] run must handle a circuit with no
    Commuting2qBlocks, preserving all gates."""
    strategy = _line_swap_strategy_s1(2)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    result = router.run(dag)
    names = [n.op.name for n in result.topological_op_nodes()]
    assert 'h' in names
    assert 'cx' in names

def test_qsc_r1_run_with_swap_strategy_and_only_single_qubit_gates_s1_24():
    """[TDS-UNEXERCISED-KEYS] run must handle a circuit with only single-qubit
    gates, preserving all gates."""
    strategy = _line_swap_strategy_s1(2)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.x(1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    result = router.run(dag)
    names = [n.op.name for n in result.topological_op_nodes()]
    assert 'h' in names
    assert 'x' in names

def test_qsc_r1_run_with_swap_strategy_and_global_phase_only_s1_25():
    """[TDS-UNEXERCISED-KEYS] run must preserve global phase on an otherwise
    empty circuit."""
    strategy = _line_swap_strategy_s1(2)
    qc = QuantumCircuit(2)
    qc.global_phase = 0.37
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    result = router.run(dag)
    assert np.isclose(result.global_phase, 0.37)

def test_qsc_r1_run_with_swap_strategy_and_measurements_only_s1_26():
    """[TDS-UNEXERCISED-KEYS] run must preserve measurements on a circuit with
    no two-qubit gates."""
    strategy = _line_swap_strategy_s1(2)
    qc = QuantumCircuit(2, 2)
    qc.measure([0, 1], [0, 1])
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    result = router.run(dag)
    names = [n.op.name for n in result.topological_op_nodes()]
    assert 'measure' in names

def test_qsc_r1_run_with_swap_strategy_and_barriers_only_s1_27():
    """[TDS-UNEXERCISED-KEYS] run must preserve barriers on a circuit with no
    two-qubit gates."""
    strategy = _line_swap_strategy_s1(2)
    qc = QuantumCircuit(2)
    qc.barrier()
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    result = router.run(dag)
    names = [n.op.name for n in result.topological_op_nodes()]
    assert 'barrier' in names

def test_qsc_r1_run_with_swap_strategy_and_reset_s1_28():
    """[TDS-UNEXERCISED-KEYS] run must preserve reset operations."""
    strategy = _line_swap_strategy_s1(2)
    qc = QuantumCircuit(2)
    qc.reset(0)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    result = router.run(dag)
    names = [n.op.name for n in result.topological_op_nodes()]
    assert 'reset' in names

def test_qsc_r1_run_with_swap_strategy_and_initialize_s1_29():
    """[TDS-UNEXERCISED-KEYS] run must preserve initialize operations."""
    strategy = _line_swap_strategy_s1(2)
    qc = QuantumCircuit(2)
    qc.initialize([1, 0], 0)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    result = router.run(dag)
    names = [n.op.name for n in result.topological_op_nodes()]
    assert 'initialize' in names

def test_qsc_r1_run_with_swap_strategy_and_parameterized_single_qubit_s1_30():
    """[PCV-COLLAPSED] run must preserve exact fractional-angle single-qubit
    gate parameters."""
    strategy = _line_swap_strategy_s1(2)
    qc = QuantumCircuit(2)
    qc.rx(0.37, 0)
    qc.ry(0.73, 1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(swap_strategy=strategy)
    result = router.run(dag)
    rx_params = [n.op.params[0] for n in result.topological_op_nodes() if n.op.name == 'rx']
    ry_params = [n.op.params[0] for n in result.topological_op_nodes() if n.op.name == 'ry']
    assert rx_params == [0.37]
    assert ry_params == [0.73]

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
    """Build a circuit with a Commuting2qBlock over the given edges."""
    if gate_factory is None:
        gate_factory = lambda: RXXGate(0.37)
    n = max((max(e) for e in edges)) + 1
    qc = QuantumCircuit(n)
    block = QuantumCircuit(n)
    for a, b in edges:
        block.append(gate_factory(), [a, b])
    qc.append(Commuting2qBlock(block), list(range(n)))
    return qc

def test_qsc_r2_run_multiple_registers_raises_s2_1():
    """run() raises when the circuit has more than one quantum register."""
    strategy = _line_swap_strategy_s2()
    from qiskit.circuit import QuantumRegister
    qr1 = QuantumRegister(2, 'a')
    qr2 = QuantumRegister(2, 'b')
    qc = QuantumCircuit(qr1, qr2)
    qc.append(RXXGate(0.37), [qr1[0], qr1[1]])
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(strategy)
    with pytest.raises(TranspilerError, match='one quantum register'):
        router.run(dag)

def test_qsc_r2_run_qubits_not_in_register_raises_s2_2():
    """run() raises when qubits are not contained in the register."""
    strategy = _line_swap_strategy_s2()
    from qiskit.circuit import QuantumRegister, Qubit
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    extra = Qubit()
    qc.add_bits([extra])
    qc.append(RXXGate(0.37), [qr[0], qr[1]])
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(strategy)
    with pytest.raises(TranspilerError):
        router.run(dag)

def test_qsc_r2_build_sub_layers_greedy_s2_3():
    """_build_sub_layers uses greedy when no edge coloring is set."""
    router = Commuting2qGateRouter(_line_swap_strategy_s2())
    layer = {(0, 1): RXXGate(0.1), (1, 2): RXXGate(0.2), (2, 3): RXXGate(0.3)}
    sub_layers = router._build_sub_layers(layer)
    assert len(sub_layers) == 2
    assert (0, 1) in sub_layers[0]
    assert (2, 3) in sub_layers[0]
    assert (1, 2) in sub_layers[1]

def test_qsc_r2_build_sub_layers_edge_coloring_s2_4():
    """_build_sub_layers uses edge coloring when provided."""
    edge_coloring = {(0, 1): 0, (1, 2): 1, (2, 3): 0}
    router = Commuting2qGateRouter(_line_swap_strategy_s2(), edge_coloring=edge_coloring)
    layer = {(0, 1): RXXGate(0.1), (1, 2): RXXGate(0.2), (2, 3): RXXGate(0.3)}
    sub_layers = router._build_sub_layers(layer)
    assert len(sub_layers) == 2
    assert set(sub_layers[0].keys()) == {(0, 1), (2, 3)}
    assert set(sub_layers[1].keys()) == {(1, 2)}

def test_qsc_r2_edge_coloring_build_sub_layers_exact_s2_5():
    """_edge_coloring_build_sub_layers places gates by color index."""
    edge_coloring = {(0, 1): 0, (1, 2): 1, (2, 3): 0}
    router = Commuting2qGateRouter(_line_swap_strategy_s2(), edge_coloring=edge_coloring)
    layer = {(0, 1): RXXGate(0.1), (1, 2): RXXGate(0.2), (2, 3): RXXGate(0.3)}
    sub_layers = router._edge_coloring_build_sub_layers(layer)
    assert len(sub_layers) == 2
    assert set(sub_layers[0].keys()) == {(0, 1), (2, 3)}
    assert set(sub_layers[1].keys()) == {(1, 2)}
    np.testing.assert_allclose(sub_layers[0][0, 1].params[0], 0.1, rtol=1e-12, atol=1e-12)

def test_qsc_r2_greedy_build_sub_layers_static_s2_6():
    """_greedy_build_sub_layers is a static method producing correct layers."""
    layer = {(0, 1): RXXGate(0.1), (1, 2): RXXGate(0.2), (2, 3): RXXGate(0.3)}
    sub_layers = Commuting2qGateRouter._greedy_build_sub_layers(layer)
    assert len(sub_layers) == 2
    assert (0, 1) in sub_layers[0]
    assert (2, 3) in sub_layers[0]
    assert (1, 2) in sub_layers[1]

def test_qsc_r2_compose_non_swap_nodes_s2_7():
    """_compose_non_swap_nodes composes accumulated nodes into new_dag."""
    strategy = _line_swap_strategy_s2()
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    router = Commuting2qGateRouter(strategy)
    layout = Layout.generate_trivial_layout(*dag.qregs.values())
    new_dag = dag.copy_empty_like()
    accumulator = new_dag.copy_empty_like()
    accumulator.global_phase = 0
    for node in dag.topological_op_nodes():
        accumulator.apply_operation_back(node.op, node.qargs, node.cargs)
    result = router._compose_non_swap_nodes(accumulator, layout, new_dag)
    assert isinstance(result, DAGCircuit)
    names = [n.op.name for n in new_dag.topological_op_nodes()]
    assert 'h' in names
    assert 'cx' in names
    assert len(list(result.topological_op_nodes())) == 0
