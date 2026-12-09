# === Segment 0 ===
import numpy as np
import pytest
from fractions import Fraction
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.zx.converter import to_zx, from_zx, VertexType, EdgeType, _add_one_qubit_gate, _add_two_qubit_gates

def requires_pyzx(func):
    """Skip the test if pyzx is not installed."""

    def wrapper(*args, **kwargs):
        pytest.importorskip('pyzx')
        return func(*args, **kwargs)
    wrapper.__name__ = func.__name__
    return wrapper

def test_vertex_and_edge_type_constants_s0_1():
    assert VertexType.BOUNDARY == 0
    assert VertexType.Z == 1
    assert VertexType.X == 2
    assert VertexType.H_BOX == 3
    assert EdgeType.SIMPLE == 1
    assert EdgeType.HADAMARD == 2

def test_add_one_qubit_gate_z_phase_half_s0_2():
    ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'S'

def test_add_one_qubit_gate_z_phase_quarter_s0_3():
    ops = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'T'

def test_add_one_qubit_gate_z_phase_one_s0_4():
    ops = _add_one_qubit_gate(Fraction(1, 1), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'PauliZ'

def test_add_one_qubit_gate_x_phase_one_s0_5():
    ops = _add_one_qubit_gate(Fraction(1, 1), VertexType.X, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'PauliX'

def test_add_one_qubit_gate_zero_phase_returns_empty_s0_6():
    ops = _add_one_qubit_gate(Fraction(0, 1), VertexType.Z, 0, True)
    assert ops == []

def test_add_one_qubit_gate_generic_phase_s0_7():
    ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'RZ'

def test_add_one_qubit_gate_no_decompose_s0_8():
    ops = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, False)
    assert len(ops) == 1
    assert ops[0].name == 'RZ'

# === Segment 1 ===
import numpy as np
import pytest
from fractions import Fraction
import pennylane as qp
from pennylane.exceptions import QuantumFunctionError
from pennylane.tape import QuantumScript
from pennylane.transforms.zx.converter import to_zx, from_zx, _add_one_qubit_gate, _add_two_qubit_gates, VertexType, EdgeType
try:
    import pyzx
    HAS_PYZX = True
except ImportError:
    HAS_PYZX = False
needs_pyzx = pytest.mark.skipif(not HAS_PYZX, reason='pyzx is not installed')

def _make_graph():
    from pyzx.graph import Graph
    return Graph(None)

def test_add_one_qubit_gate_decompose_phases_false_s1_1():
    """With decompose_phases=False, a non-zero phase yields an RZ/RX gate."""
    ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.Z, 0, False)
    assert len(ops) == 1
    assert ops[0].name == 'RZ'
    ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.X, 0, False)
    assert len(ops) == 1
    assert ops[0].name == 'RX'

def test_add_one_qubit_gate_zero_phase_returns_empty_s1_2():
    """A zero phase should produce no operations."""
    assert _add_one_qubit_gate(Fraction(0), VertexType.Z, 0, True) == []
    assert _add_one_qubit_gate(Fraction(0), VertexType.X, 0, False) == []

def test_add_one_qubit_gate_phase_seven_quarters_s1_3():
    """A phase of 7/4 should produce an adjoint T."""
    ops = _add_one_qubit_gate(Fraction(7, 4), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'Adjoint(T)'

def test_add_one_qubit_gate_phase_half_s1_4():
    """A phase of 1/2 should produce an S gate."""
    ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'S'

def test_add_one_qubit_gate_phase_three_halves_s1_5():
    """A phase of 3/2 should produce an adjoint S gate."""
    ops = _add_one_qubit_gate(Fraction(3, 2), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'Adjoint(S)'

@needs_pyzx
def test_from_zx_multiple_parents_raises_s1_6():
    """A vertex with more than one parent should raise QuantumFunctionError."""
    graph = _make_graph()
    v0 = graph.add_vertex(VertexType.BOUNDARY, 0, 0)
    v1 = graph.add_vertex(VertexType.BOUNDARY, 1, 0)
    v2 = graph.add_vertex(VertexType.Z, 0, 1)
    v3 = graph.add_vertex(VertexType.BOUNDARY, 0, 2)
    graph.add_edge(graph.edge(v0, v2))
    graph.add_edge(graph.edge(v1, v2))
    graph.add_edge(graph.edge(v2, v3))
    graph.set_inputs((v0, v1))
    graph.set_outputs((v3,))
    with pytest.raises(QuantumFunctionError, match='multiple parents'):
        from_zx(graph)

@needs_pyzx
def test_from_zx_cross_qubit_raises_s1_7():
    """A cross-qubit connection should raise QuantumFunctionError."""
    graph = _make_graph()
    v0 = graph.add_vertex(VertexType.BOUNDARY, 0, 0)
    v1 = graph.add_vertex(VertexType.BOUNDARY, 1, 0)
    v2 = graph.add_vertex(VertexType.Z, 1, 1)
    v3 = graph.add_vertex(VertexType.BOUNDARY, 0, 2)
    graph.add_edge(graph.edge(v0, v2))
    graph.add_edge(graph.edge(v2, v3))
    graph.set_inputs((v0, v1))
    graph.set_outputs((v3,))
    with pytest.raises(QuantumFunctionError, match='Cross qubit'):
        from_zx(graph)

@needs_pyzx
def test_add_two_qubit_gates_same_type_z_hadamard_edge_s1_8():
    """Two Z vertices joined by a Hadamard edge should produce a CZ."""
    graph = _make_graph()
    v1 = graph.add_vertex(VertexType.Z, 0, 1)
    v2 = graph.add_vertex(VertexType.Z, 1, 2)
    graph.add_edge(graph.edge(v1, v2), EdgeType.HADAMARD)
    ops = _add_two_qubit_gates(graph, v1, v2, VertexType.Z, VertexType.Z, 0, 1)
    assert len(ops) == 1
    assert ops[0].name == 'CZ'

@needs_pyzx
def test_add_two_qubit_gates_same_type_x_hadamard_edge_s1_9():
    """Two X vertices joined by a Hadamard edge should produce H, CNOT, H."""
    graph = _make_graph()
    v1 = graph.add_vertex(VertexType.X, 0, 1)
    v2 = graph.add_vertex(VertexType.X, 1, 2)
    graph.add_edge(graph.edge(v1, v2), EdgeType.HADAMARD)
    ops = _add_two_qubit_gates(graph, v1, v2, VertexType.X, VertexType.X, 0, 1)
    assert [op.name for op in ops] == ['Hadamard', 'CNOT', 'Hadamard']

@needs_pyzx
def test_add_two_qubit_gates_different_type_simple_edge_s1_10():
    """A Z and X vertex joined by a simple edge should produce a CNOT."""
    graph = _make_graph()
    v1 = graph.add_vertex(VertexType.Z, 0, 1)
    v2 = graph.add_vertex(VertexType.X, 1, 2)
    graph.add_edge(graph.edge(v1, v2), EdgeType.SIMPLE)
    ops = _add_two_qubit_gates(graph, v1, v2, VertexType.Z, VertexType.X, 0, 1)
    assert len(ops) == 1
    assert ops[0].name == 'CNOT'

# === Segment 2 ===
import pytest
from fractions import Fraction
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.zx.converter import to_zx, from_zx, VertexType, EdgeType, _add_one_qubit_gate, _add_two_qubit_gates

def requires_pyzx_s2(func):
    """Skip the test if pyzx is not installed."""

    def wrapper(*args, **kwargs):
        pytest.importorskip('pyzx')
        return func(*args, **kwargs)
    wrapper.__name__ = func.__name__
    return wrapper

@requires_pyzx_s2
def test_from_zx_expands_decomposition_s2_1():
    """Exercise the branch that extends expanded_operations with a decomposition."""
    tape = QuantumScript([qp.Hadamard(0), qp.CNOT([0, 1])])
    graph = to_zx(tape)
    result = from_zx(graph)
    assert result is not None
