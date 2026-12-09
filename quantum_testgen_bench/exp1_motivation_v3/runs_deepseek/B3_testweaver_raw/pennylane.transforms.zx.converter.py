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

@requires_pyzx
def test_to_zx_simple_circuit_returns_graph_s0_9():
    tape = QuantumScript([qp.Hadamard(0), qp.CNOT([0, 1])])
    (out_tape,), fn = to_zx(tape)
    graph = fn((out_tape,))
    assert graph is not None
    assert len(graph.inputs()) == 2
    assert len(graph.outputs()) == 2

@requires_pyzx
def test_to_zx_returns_tape_and_processing_fn_s0_10():
    tape = QuantumScript([qp.PauliX(0)])
    result = to_zx(tape)
    assert isinstance(result, tuple)
    assert len(result) == 2
    tapes, fn = result
    assert isinstance(tapes, list)
    assert len(tapes) == 1
    assert callable(fn)

@requires_pyzx
def test_to_zx_on_operator_s0_11():
    op = qp.Hadamard(0)
    tapes, fn = to_zx(op)
    graph = fn(tapes)
    assert graph is not None
    assert len(graph.inputs()) == 1
    assert len(graph.outputs()) == 1

@requires_pyzx
def test_to_zx_unsupported_gate_raises_s0_12():
    tape = QuantumScript([qp.QubitUnitary(np.eye(2), wires=0)])
    tapes, fn = to_zx(tape)
    with pytest.raises(Exception):
        fn(tapes)

@requires_pyzx
def test_to_zx_expand_measurements_s0_13():
    tape = QuantumScript([qp.Hadamard(0)], [qp.measurements.ExpectationMP(qp.PauliZ(0))])
    tapes, fn = to_zx(tape, expand_measurements=True)
    graph = fn(tapes)
    assert graph is not None

@requires_pyzx
def test_from_zx_roundtrip_simple_s0_14():
    tape = QuantumScript([qp.Hadamard(0), qp.CNOT([0, 1])])
    tapes, fn = to_zx(tape)
    graph = fn(tapes)
    result_tape = from_zx(graph)
    assert isinstance(result_tape, QuantumScript)
    assert len(result_tape.operations) > 0

@requires_pyzx
def test_from_zx_roundtrip_preserves_wires_s0_15():
    tape = QuantumScript([qp.Hadamard(0), qp.CNOT([0, 1])])
    tapes, fn = to_zx(tape)
    graph = fn(tapes)
    result_tape = from_zx(graph)
    assert len(result_tape.wires) == 2

@requires_pyzx
def test_from_zx_decompose_phases_false_s0_16():
    tape = QuantumScript([qp.RZ(0.5, wires=0)])
    tapes, fn = to_zx(tape)
    graph = fn(tapes)
    result_tape = from_zx(graph, decompose_phases=False)
    assert isinstance(result_tape, QuantumScript)

@requires_pyzx
def test_from_zx_decompose_phases_true_s0_17():
    tape = QuantumScript([qp.RZ(np.pi / 2, wires=0)])
    tapes, fn = to_zx(tape)
    graph = fn(tapes)
    result_tape = from_zx(graph, decompose_phases=True)
    assert isinstance(result_tape, QuantumScript)

@requires_pyzx
def test_add_two_qubit_gates_cnot_s0_18():
    tape = QuantumScript([qp.Hadamard(0), qp.CNOT([0, 1])])
    tapes, fn = to_zx(tape)
    graph = fn(tapes)
    for v in graph.vertices():
        for w in graph.neighbors(v):
            if graph.types()[v] != graph.types()[w]:
                if graph.edge_type(graph.edge(v, w)) == EdgeType.SIMPLE:
                    ops = _add_two_qubit_gates(graph, v, w, graph.types()[v], graph.types()[w], graph.qubits()[v], graph.qubits()[w])
                    assert any((op.name == 'CNOT' for op in ops))
                    return
    pytest.skip('No suitable Z-X simple edge found')

@requires_pyzx
def test_to_zx_multiple_gates_s0_19():
    tape = QuantumScript([qp.Hadamard(0), qp.CNOT([0, 1]), qp.RZ(0.3, wires=1), qp.PauliX(0)])
    tapes, fn = to_zx(tape)
    graph = fn(tapes)
    assert graph is not None
    assert len(graph.inputs()) == 2
    assert len(graph.outputs()) == 2

@requires_pyzx
def test_to_zx_wire_mapping_s0_20():
    tape = QuantumScript([qp.Hadamard('a'), qp.CNOT(['a', 'b'])])
    tapes, fn = to_zx(tape)
    graph = fn(tapes)
    assert len(graph.inputs()) == 2
    assert len(graph.outputs()) == 2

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

def test_add_one_qubit_gate_phase_pi_s1_3():
    """A phase of 1 (i.e. pi) should produce a Z or X gate."""
    ops = _add_one_qubit_gate(Fraction(1), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'Z'
    ops = _add_one_qubit_gate(Fraction(1), VertexType.X, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'X'

def test_add_one_qubit_gate_phase_three_quarters_s1_4():
    """A phase of 3/4 should produce a Z followed by an adjoint T."""
    ops = _add_one_qubit_gate(Fraction(3, 4), VertexType.Z, 0, True)
    assert len(ops) == 2
    assert ops[0].name == 'Z'
    assert ops[1].name == 'Adjoint(T)'

def test_add_one_qubit_gate_phase_five_quarters_s1_5():
    """A phase of 5/4 should produce a Z followed by a T."""
    ops = _add_one_qubit_gate(Fraction(5, 4), VertexType.Z, 0, True)
    assert len(ops) == 2
    assert ops[0].name == 'Z'
    assert ops[1].name == 'T'

def test_add_one_qubit_gate_phase_seven_quarters_s1_6():
    """A phase of 7/4 should produce an adjoint T."""
    ops = _add_one_qubit_gate(Fraction(7, 4), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'Adjoint(T)'

def test_add_one_qubit_gate_phase_half_s1_7():
    """A phase of 1/2 should produce an S gate."""
    ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'S'

def test_add_one_qubit_gate_phase_three_halves_s1_8():
    """A phase of 3/2 should produce an adjoint S gate."""
    ops = _add_one_qubit_gate(Fraction(3, 2), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'Adjoint(S)'

@needs_pyzx
def test_to_zx_unsupported_gate_raises_s1_9():
    """An operation not in the gate_types mapping should raise QuantumFunctionError."""
    op = qp.QubitUnitary(np.eye(2), wires=0)
    tape = QuantumScript([op])
    with pytest.raises(QuantumFunctionError):
        to_zx(tape)

@needs_pyzx
def test_to_zx_expand_measurements_flag_s1_10():
    """expand_measurements=True should diagonalize measurements without error."""
    tape = QuantumScript([qp.Hadamard(0), qp.CNOT([0, 1])], [qp.expval(qp.PauliX(0)), qp.expval(qp.PauliZ(1))])
    [out_tape], _ = to_zx(tape, expand_measurements=True)
    assert isinstance(out_tape, QuantumScript)

@needs_pyzx
def test_to_zx_op_register_single_operator_s1_11():
    """The registered single-operator overload should produce a graph."""
    op = qp.Hadamard(0)
    [tape], fn = to_zx(op)
    graph = fn([tape])
    assert graph is not None
    assert len(graph.inputs()) == 1
    assert len(graph.outputs()) == 1

@needs_pyzx
def test_to_zx_wire_relabeling_nonconsecutive_s1_12():
    """Non-consecutive wires should be mapped to consecutive ones."""
    tape = QuantumScript([qp.CNOT([2, 5])])
    [out_tape], fn = to_zx(tape)
    graph = fn([out_tape])
    assert len(graph.inputs()) == 2
    assert len(graph.outputs()) == 2

@needs_pyzx
def test_from_zx_multiple_parents_raises_s1_13():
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
def test_from_zx_cross_qubit_raises_s1_14():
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
def test_from_zx_same_type_simple_edge_raises_s1_15():
    """Two same-type vertices joined by a simple edge has no circuit representation."""
    graph = _make_graph()
    v0 = graph.add_vertex(VertexType.BOUNDARY, 0, 0)
    v1 = graph.add_vertex(VertexType.Z, 0, 1)
    v2 = graph.add_vertex(VertexType.Z, 0, 2)
    v3 = graph.add_vertex(VertexType.BOUNDARY, 0, 3)
    graph.add_edge(graph.edge(v0, v1))
    graph.add_edge(graph.edge(v1, v2))
    graph.add_edge(graph.edge(v2, v3))
    graph.set_inputs((v0,))
    graph.set_outputs((v3,))
    with pytest.raises(QuantumFunctionError, match='simple edge'):
        from_zx(graph)

@needs_pyzx
def test_from_zx_different_type_hadamard_edge_raises_s1_16():
    """A green and red node joined by a Hadamard edge has no circuit representation."""
    graph = _make_graph()
    v0 = graph.add_vertex(VertexType.BOUNDARY, 0, 0)
    v1 = graph.add_vertex(VertexType.Z, 0, 1)
    v2 = graph.add_vertex(VertexType.X, 0, 2)
    v3 = graph.add_vertex(VertexType.BOUNDARY, 0, 3)
    graph.add_edge(graph.edge(v0, v1))
    graph.add_edge(graph.edge(v1, v2), EdgeType.HADAMARD)
    graph.add_edge(graph.edge(v2, v3))
    graph.set_inputs((v0,))
    graph.set_outputs((v3,))
    with pytest.raises(QuantumFunctionError, match='Hadamard edge'):
        from_zx(graph)

@needs_pyzx
def test_add_two_qubit_gates_same_type_z_hadamard_edge_s1_17():
    """Two Z vertices joined by a Hadamard edge should produce a CZ."""
    graph = _make_graph()
    v1 = graph.add_vertex(VertexType.Z, 0, 1)
    v2 = graph.add_vertex(VertexType.Z, 1, 2)
    graph.add_edge(graph.edge(v1, v2), EdgeType.HADAMARD)
    ops = _add_two_qubit_gates(graph, v1, v2, VertexType.Z, VertexType.Z, 0, 1)
    assert len(ops) == 1
    assert ops[0].name == 'CZ'

@needs_pyzx
def test_add_two_qubit_gates_same_type_x_hadamard_edge_s1_18():
    """Two X vertices joined by a Hadamard edge should produce H, CNOT, H."""
    graph = _make_graph()
    v1 = graph.add_vertex(VertexType.X, 0, 1)
    v2 = graph.add_vertex(VertexType.X, 1, 2)
    graph.add_edge(graph.edge(v1, v2), EdgeType.HADAMARD)
    ops = _add_two_qubit_gates(graph, v1, v2, VertexType.X, VertexType.X, 0, 1)
    assert [op.name for op in ops] == ['Hadamard', 'CNOT', 'Hadamard']

@needs_pyzx
def test_add_two_qubit_gates_different_type_simple_edge_s1_19():
    """A Z and X vertex joined by a simple edge should produce a CNOT."""
    graph = _make_graph()
    v1 = graph.add_vertex(VertexType.Z, 0, 1)
    v2 = graph.add_vertex(VertexType.X, 1, 2)
    graph.add_edge(graph.edge(v1, v2), EdgeType.SIMPLE)
    ops = _add_two_qubit_gates(graph, v1, v2, VertexType.Z, VertexType.X, 0, 1)
    assert len(ops) == 1
    assert ops[0].name == 'CNOT'

@needs_pyzx
def test_from_zx_roundtrip_simple_circuit_s1_20():
    """A simple circuit should round-trip through to_zx and from_zx."""
    tape = QuantumScript([qp.Hadamard(0), qp.CNOT([0, 1])])
    [out_tape], fn = to_zx(tape)
    graph = fn([out_tape])
    result_tape = from_zx(graph)
    assert isinstance(result_tape, QuantumScript)
    assert len(result_tape.operations) > 0

# === Segment 2 ===
import inspect
import pytest
from fractions import Fraction
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.zx.converter import to_zx, from_zx, VertexType, EdgeType, _add_one_qubit_gate, _add_two_qubit_gates

def test_add_two_qubit_gates_signature_s2_1():
    """Inspect the actual signature of _add_two_qubit_gates."""
    sig = inspect.signature(_add_two_qubit_gates)
    print('SIGNATURE:', sig)
    print('PARAMS:', list(sig.parameters))
    assert False, f'signature={sig}'

# === Segment 3 ===
import pytest
from fractions import Fraction
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.zx.converter import to_zx, from_zx, VertexType, EdgeType, _add_one_qubit_gate, _add_two_qubit_gates

def requires_pyzx_s3(func):
    """Skip the test if pyzx is not installed."""

    def wrapper(*args, **kwargs):
        pytest.importorskip('pyzx')
        return func(*args, **kwargs)
    wrapper.__name__ = func.__name__
    return wrapper

@requires_pyzx_s3
def test_from_zx_expands_decomposition_s3_1():
    """Exercise the branch that extends expanded_operations with a decomposition."""
    tape = QuantumScript([qp.Hadamard(0), qp.CNOT([0, 1])])
    graph = to_zx(tape)
    result = from_zx(graph)
    assert result is not None
