import numpy as np
import pytest
from fractions import Fraction

import pennylane as qp
from pennylane.operation import Operator
from pennylane.tape import QuantumScript
from pennylane.wires import Wires

from pennylane.transforms.zx.converter import (
    VertexType,
    EdgeType,
    to_zx,
    from_zx,
    _add_one_qubit_gate,
    _add_two_qubit_gates,
    _toffoli_clifford_t_decomp,
    _ccz_clifford_t_decomp,
    _add_operations_to_graph,
)

try:
    import pyzx
    HAS_PYZX = True
except ImportError:
    HAS_PYZX = False

requires_pyzx = pytest.mark.skipif(not HAS_PYZX, reason="pyzx is not installed")


# ---------------------------------------------------------------------------
# VertexType / EdgeType constants
# ---------------------------------------------------------------------------

def test_vertex_type_constants():
    assert VertexType.BOUNDARY == 0
    assert VertexType.Z == 1
    assert VertexType.X == 2
    assert VertexType.H_BOX == 3


def test_edge_type_constants():
    assert EdgeType.SIMPLE == 1
    assert EdgeType.HADAMARD == 2


# ---------------------------------------------------------------------------
# Clifford+T decompositions
# ---------------------------------------------------------------------------

def test_toffoli_clifford_t_decomp_structure():
    wires = [0, 1, 2]
    ops = _toffoli_clifford_t_decomp(wires)
    assert isinstance(ops, list)
    assert len(ops) == 15
    for op in ops:
        assert isinstance(op, Operator)
    names = [op.name for op in ops]
    assert "PhaseShift" in names
    assert "T" in names
    assert "Hadamard" in names
    assert "CNOT" in names


def test_ccz_clifford_t_decomp_structure():
    wires = [0, 1, 2]
    ops = _ccz_clifford_t_decomp(wires)
    assert isinstance(ops, list)
    assert len(ops) == 15
    for op in ops:
        assert isinstance(op, Operator)
    names = [op.name for op in ops]
    assert "PhaseShift" in names
    assert "T" in names
    assert "Hadamard" in names
    assert "CNOT" in names


def test_toffoli_decomp_wires_used():
    wires = [3, 4, 5]
    ops = _toffoli_clifford_t_decomp(wires)
    used = set()
    for op in ops:
        used.update(op.wires.tolist())
    assert used.issubset(set(wires))


# ---------------------------------------------------------------------------
# _add_one_qubit_gate
# ---------------------------------------------------------------------------

def test_add_one_qubit_gate_zero_param_returns_empty():
    assert _add_one_qubit_gate(Fraction(0), VertexType.Z, 0, True) == []
    assert _add_one_qubit_gate(Fraction(0), VertexType.X, 0, False) == []


def test_add_one_qubit_gate_z_phase_half():
    ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == "S"

    ops = _add_one_qubit_gate(Fraction(3, 2), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == "Adjoint(S)"


def test_add_one_qubit_gate_z_phase_quarter():
    ops = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == "T"

    ops = _add_one_qubit_gate(Fraction(7, 4), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == "Adjoint(T)"

    ops = _add_one_qubit_gate(Fraction(3, 4), VertexType.Z, 0, True)
    assert len(ops) == 2
    assert ops[0].name == "PauliZ"
    assert ops[1].name == "Adjoint(T)"

    ops = _add_one_qubit_gate(Fraction(5, 4), VertexType.Z, 0, True)
    assert len(ops) == 2
    assert ops[0].name == "PauliZ"
    assert ops[1].name == "T"


def test_add_one_qubit_gate_param_one():
    ops = _add_one_qubit_gate(Fraction(1), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == "PauliZ"

    ops = _add_one_qubit_gate(Fraction(1), VertexType.X, 0, True)
    assert len(ops) == 1
    assert ops[0].name == "PauliX"


def test_add_one_qubit_gate_generic_phase():
    ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == "RZ"
    assert np.isclose(ops[0].parameters[0], np.pi / 3)

    ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.X, 0, True)
    assert len(ops) == 1
    assert ops[0].name == "RX"


def test_add_one_qubit_gate_no_decompose():
    ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 0, False)
    assert len(ops) == 1
    assert ops[0].name == "RZ"
    assert np.isclose(ops[0].parameters[0], np.pi / 2)


# ---------------------------------------------------------------------------
# _add_two_qubit_gates
# ---------------------------------------------------------------------------

def _make_graph_with_edge(edge_type):
    g = pyzx.Graph(None)
    v1 = g.add_vertex(VertexType.Z, 0, 0)
    v2 = g.add_vertex(VertexType.Z, 1, 1)
    g.add_edge(g.edge(v1, v2), edgetype=edge_type)
    return g, v1, v2


@requires_pyzx
def test_add_two_qubit_gates_same_type_z_hadamard_edge():
    g, v1, v2 = _make_graph_with_edge(EdgeType.HADAMARD)
    ops = _add_two_qubit_gates(g, v1, v2, VertexType.Z, VertexType.Z, 0, 1)
    assert len(ops) == 1
    assert ops[0].name == "CZ"


@requires_pyzx
def test_add_two_qubit_gates_same_type_x_hadamard_edge():
    g, v1, v2 = _make_graph_with_edge(EdgeType.HADAMARD)
    ops = _add_two_qubit_gates(g, v1, v2, VertexType.X, VertexType.X, 0, 1)
    assert len(ops) == 3
    assert ops[0].name == "Hadamard"
    assert ops[1].name == "CNOT"
    assert ops[2].name == "Hadamard"


@requires_pyzx
def test_add_two_qubit_gates_same_type_simple_edge_raises():
    g, v1, v2 = _make_graph_with_edge(EdgeType.SIMPLE)
    with pytest.raises(Exception):
        _add_two_qubit_gates(g, v1, v2, VertexType.Z, VertexType.Z, 0, 1)


@requires_pyzx
def test_add_two_qubit_gates_different_types_simple_edge():
    g, v1, v2 = _make_graph_with_edge(EdgeType.SIMPLE)
    ops = _add_two_qubit_gates(g, v1, v2, VertexType.Z, VertexType.X, 0, 1)
    assert len(ops) == 1
    assert ops[0].name == "CNOT"


@requires_pyzx
def test_add_two_qubit_gates_different_types_hadamard_edge_raises():
    g, v1, v2 = _make_graph_with_edge(EdgeType.HADAMARD)
    with pytest.raises(Exception):
        _add_two_qubit_gates(g, v1, v2, VertexType.Z, VertexType.X, 0, 1)


# ---------------------------------------------------------------------------
# to_zx transform
# ---------------------------------------------------------------------------

@requires_pyzx
def test_to_zx_simple_circuit():
    with qp.tape.QuantumTape() as tape:
        qp.Hadamard(wires=0)
        qp.CNOT(wires=[0, 1])

    [new_tape], fn = to_zx(tape)
    graph = fn([new_tape])
    assert isinstance(graph, pyzx.Graph)
    assert len(graph.inputs()) == 2
    assert len(graph.outputs()) == 2


@requires_pyzx
def test_to_zx_returns_tape_and_processing_fn():
    with qp.tape.QuantumTape() as tape:
        qp.PauliX(wires=0)

    result = to_zx(tape)
    assert isinstance(result, tuple)
    assert len(result) == 2
    tapes, fn = result
    assert len(tapes) == 1
    assert callable(fn)


@requires_pyzx
def test_to_zx_unsupported_gate_raises():
    with qp.tape.QuantumTape() as tape:
        qp.QubitUnitary(np.eye(2), wires=0)

    [new_tape], fn = to_zx(tape)
    with pytest.raises(Exception):
        fn([new_tape])


@requires_pyzx
def test_to_zx_operator_register():
    op = qp.Hadamard(wires=0)
    result = to_zx(op)
    assert isinstance(result, tuple)
    assert len(result) == 2


@requires_pyzx
def test_to_zx_expand_measurements():
    with qp.tape.QuantumTape() as tape:
        qp.Hadamard(wires=0)
        qp.expval(qp.PauliZ(0))

    [new_tape], fn = to_zx(tape, expand_measurements=True)
    graph = fn([new_tape])
    assert isinstance(graph, pyzx.Graph)


@requires_pyzx
def test_to_zx_toffoli_expansion():
    with qp.tape.QuantumTape() as tape:
        qp.Toffoli(wires=[0, 1, 2])

    [new_tape], fn = to_zx(tape)
    graph = fn([new_tape])
    assert isinstance(graph, pyzx.Graph)


@requires_pyzx
def test_to_zx_ccz_expansion():
    with qp.tape.QuantumTape() as tape:
        qp.CCZ(wires=[0, 1, 2])

    [new_tape], fn = to_zx(tape)
    graph = fn([new_tape])
    assert isinstance(graph, pyzx.Graph)


# ---------------------------------------------------------------------------
# from_zx
# ---------------------------------------------------------------------------

@requires_pyzx
def test_from_zx_roundtrip_simple():
    with qp.tape.QuantumTape() as tape:
        qp.Hadamard(wires=0)
        qp.CNOT(wires=[0, 1])

    [new_tape], fn = to_zx(tape)
    graph = fn([new_tape])
    result_tape = from_zx(graph)
    assert isinstance(result_tape, QuantumScript)


@requires_pyzx
def test_from_zx_returns_quantum_script():
    with qp.tape.QuantumTape() as tape:
        qp.PauliX(wires=0)

    [new_tape], fn = to_zx(tape)
    graph = fn([new_tape])
    result = from_zx(graph)
    assert isinstance(result, QuantumScript)


@requires_pyzx
def test_from_zx_decompose_phases_false():
    with qp.tape.QuantumTape() as tape:
        qp.T(wires=0)

    [new_tape], fn = to_zx(tape)
    graph = fn([new_tape])
    result = from_zx(graph, decompose_phases=False)
    assert isinstance(result, QuantumScript)


@requires_pyzx
def test_from_zx_non_circuit_like_raises():
    g = pyzx.Graph(None)
    v0 = g.add_vertex(VertexType.BOUNDARY, 0, 0)
    v1 = g.add_vertex(VertexType.Z, 0, 1)
    v2 = g.add_vertex(VertexType.Z, 0, 2)
    v3 = g.add_vertex(VertexType.BOUNDARY, 0, 3)
    g.add_edge(g.edge(v0, v1))
    g.add_edge(g.edge(v1, v2))
    g.add_edge(g.edge(v2, v3))
    v_extra = g.add_vertex(VertexType.Z, 1, 1)
    g.add_edge(g.edge(v_extra, v2))
    g.set_inputs((v0,))
    g.set_outputs((v3,))
    with pytest.raises(Exception):
        from_zx(g)


# ---------------------------------------------------------------------------
# _add_operations_to_graph
# ---------------------------------------------------------------------------

@requires_pyzx
def test_add_operations_to_graph_unsupported_gate():
    g = pyzx.Graph(None)
    q_mapper = pyzx.circuit.gates.TargetMapper()
    c_mapper = pyzx.circuit.gates.TargetMapper()
    tape = QuantumScript([qp.QubitUnitary(np.eye(2), wires=0)])
    gate_types = {}
    with pytest.raises(Exception):
        _add_operations_to_graph(tape, g, gate_types, q_mapper, c_mapper)


@requires_pyzx
def test_add_operations_to_graph_supported_gate():
    g = pyzx.Graph(None)
    q_mapper = pyzx.circuit.gates.TargetMapper()
    c_mapper = pyzx.circuit.gates.TargetMapper()
    v = g.add_vertex(VertexType.BOUNDARY, 0, 0)
    q_mapper.set_prev_vertex(0, v)
    tape = QuantumScript([qp.Hadamard(wires=0)])
    gate_types = {"Hadamard": pyzx.circuit.gates.HAD}
    _add_operations_to_graph(tape, g, gate_types, q_mapper, c_mapper)
    assert len(list(g.vertices())) > 1