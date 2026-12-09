# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.exceptions import QuantumFunctionError
from pennylane.transforms.zx.converter import from_zx

class _VertexType:
    BOUNDARY = 0
    Z = 1
    X = 2

class _EdgeType:
    SIMPLE = 1
    HADAMARD = 2

class MockGraph:
    """Minimal mock of a PyZX graph for testing from_zx."""

    def __init__(self):
        self._vertices = []
        self._qubits = {}
        self._rows = {}
        self._types = {}
        self._phases = {}
        self._edges = {}
        self._inputs = ()
        self._outputs = ()

    def add_vertex(self, vtype, qubit, row, phase=0):
        v = len(self._vertices)
        self._vertices.append(v)
        self._qubits[v] = qubit
        self._rows[v] = row
        self._types[v] = vtype
        self._phases[v] = phase
        return v

    def add_edge(self, pair, etype):
        a, b = pair
        self._edges[a, b] = etype
        self._edges[b, a] = etype

    def set_inputs(self, vs):
        self._inputs = tuple(vs)

    def set_outputs(self, vs):
        self._outputs = tuple(vs)

    def qubits(self):
        return dict(self._qubits)

    def rows(self):
        return dict(self._rows)

    def types(self):
        return dict(self._types)

    def phases(self):
        return dict(self._phases)

    def inputs(self):
        return self._inputs

    def vertices(self):
        return list(self._vertices)

    def row(self, v):
        return self._rows[v]

    def neighbors(self, v):
        result = []
        for a, b in self._edges:
            if a == v:
                result.append(b)
        return result

    def edge(self, a, b):
        return (a, b)

    def edge_type(self, e):
        return self._edges.get(e, _EdgeType.SIMPLE)

def test_from_zx_empty_graph_s0_1():
    g = MockGraph()
    tape = from_zx(g)
    assert isinstance(tape, qp.tape.QuantumScript)
    assert tape.operations == []

def test_from_zx_simple_z_spider_s0_2():
    g = MockGraph()
    v_in = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=0)
    v_z = g.add_vertex(_VertexType.Z, qubit=0, row=1, phase=0)
    v_out = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=2)
    g.add_edge((v_in, v_z), _EdgeType.SIMPLE)
    g.add_edge((v_z, v_out), _EdgeType.SIMPLE)
    g.set_inputs((v_in,))
    g.set_outputs((v_out,))
    tape = from_zx(g)
    assert isinstance(tape, qp.tape.QuantumScript)

def test_from_zx_hadamard_edge_s0_3():
    g = MockGraph()
    v_in = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=0)
    v_z = g.add_vertex(_VertexType.Z, qubit=0, row=1, phase=0)
    v_out = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=2)
    g.add_edge((v_in, v_z), _EdgeType.HADAMARD)
    g.add_edge((v_z, v_out), _EdgeType.SIMPLE)
    g.set_inputs((v_in,))
    g.set_outputs((v_out,))
    tape = from_zx(g)
    assert any((isinstance(op, qp.Hadamard) for op in tape.operations))

def test_from_zx_boundary_vertex_continue_s0_4():
    g = MockGraph()
    v_in = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=0)
    v_out = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=1)
    g.add_edge((v_in, v_out), _EdgeType.SIMPLE)
    g.set_inputs((v_in,))
    g.set_outputs((v_out,))
    tape = from_zx(g)
    assert isinstance(tape, qp.tape.QuantumScript)

def test_from_zx_multiple_parents_raises_s0_5():
    g = MockGraph()
    v_in1 = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=0)
    v_in2 = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=0)
    v_z = g.add_vertex(_VertexType.Z, qubit=0, row=1, phase=0)
    v_out = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=2)
    g.add_edge((v_in1, v_z), _EdgeType.SIMPLE)
    g.add_edge((v_in2, v_z), _EdgeType.SIMPLE)
    g.add_edge((v_z, v_out), _EdgeType.SIMPLE)
    g.set_inputs((v_in1, v_in2))
    g.set_outputs((v_out,))
    with pytest.raises(QuantumFunctionError, match='multiple parents'):
        from_zx(g)

def test_from_zx_cross_qubit_raises_s0_6():
    g = MockGraph()
    v_in = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=0)
    v_z = g.add_vertex(_VertexType.Z, qubit=1, row=1, phase=0)
    v_out = g.add_vertex(_VertexType.BOUNDARY, qubit=1, row=2)
    g.add_edge((v_in, v_z), _EdgeType.SIMPLE)
    g.add_edge((v_z, v_out), _EdgeType.SIMPLE)
    g.set_inputs((v_in,))
    g.set_outputs((v_out,))
    with pytest.raises(QuantumFunctionError, match='Cross qubit connections'):
        from_zx(g)

def test_from_zx_two_qubit_gate_s0_7():
    """Z spider connected to X spider on same row -> CNOT-like two-qubit gate."""
    g = MockGraph()
    v_in0 = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=0)
    v_in1 = g.add_vertex(_VertexType.BOUNDARY, qubit=1, row=0)
    v_z0 = g.add_vertex(_VertexType.Z, qubit=0, row=1, phase=0)
    v_x1 = g.add_vertex(_VertexType.X, qubit=1, row=1, phase=0)
    v_out0 = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=2)
    v_out1 = g.add_vertex(_VertexType.BOUNDARY, qubit=1, row=2)
    g.add_edge((v_in0, v_z0), _EdgeType.SIMPLE)
    g.add_edge((v_in1, v_x1), _EdgeType.SIMPLE)
    g.add_edge((v_z0, v_x1), _EdgeType.SIMPLE)
    g.add_edge((v_z0, v_out0), _EdgeType.SIMPLE)
    g.add_edge((v_x1, v_out1), _EdgeType.SIMPLE)
    g.set_inputs((v_in0, v_in1))
    g.set_outputs((v_out0, v_out1))
    tape = from_zx(g)
    assert isinstance(tape, qp.tape.QuantumScript)

def test_from_zx_decompose_phases_false_s0_8():
    g = MockGraph()
    v_in = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=0)
    v_z = g.add_vertex(_VertexType.Z, qubit=0, row=1, phase=0.5)
    v_out = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=2)
    g.add_edge((v_in, v_z), _EdgeType.SIMPLE)
    g.add_edge((v_z, v_out), _EdgeType.SIMPLE)
    g.set_inputs((v_in,))
    g.set_outputs((v_out,))
    tape = from_zx(g, decompose_phases=False)
    assert isinstance(tape, qp.tape.QuantumScript)

def test_from_zx_multiple_vertices_same_row_s0_9():
    """Cover the branch where row_index already exists in rows dict."""
    g = MockGraph()
    v_in0 = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=0)
    v_in1 = g.add_vertex(_VertexType.BOUNDARY, qubit=1, row=0)
    v_z0 = g.add_vertex(_VertexType.Z, qubit=0, row=1, phase=0)
    v_z1 = g.add_vertex(_VertexType.Z, qubit=1, row=1, phase=0)
    v_out0 = g.add_vertex(_VertexType.BOUNDARY, qubit=0, row=2)
    v_out1 = g.add_vertex(_VertexType.BOUNDARY, qubit=1, row=2)
    g.add_edge((v_in0, v_z0), _EdgeType.SIMPLE)
    g.add_edge((v_in1, v_z1), _EdgeType.SIMPLE)
    g.add_edge((v_z0, v_out0), _EdgeType.SIMPLE)
    g.add_edge((v_z1, v_out1), _EdgeType.SIMPLE)
    g.set_inputs((v_in0, v_in1))
    g.set_outputs((v_out0, v_out1))
    tape = from_zx(g)
    assert isinstance(tape, qp.tape.QuantumScript)

# === Segment 1 ===
from fractions import Fraction
import numpy as np
import pytest
import pennylane as qp
from pennylane.transforms.zx.converter import _add_one_qubit_gate
from pennylane.transforms.zx.converter import VertexType

def test_add_one_qubit_gate_s_phase_s1_1():
    """param.denominator == 2 with type Z: S or adjoint(S)."""
    ops = _add_one_qubit_gate(Fraction(3, 2), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert isinstance(ops[0], qp.ops.op_math.Adjoint)
    assert isinstance(ops[0].base, qp.S)
    assert ops[0].wires == qp.wires.Wires(0)
    ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 1, True)
    assert len(ops) == 1
    assert isinstance(ops[0], qp.S)
    assert ops[0].wires == qp.wires.Wires(1)

def test_add_one_qubit_gate_t_phase_s1_2():
    """param.denominator == 4 with type Z: T or adjoint(T)."""
    ops = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert isinstance(ops[0], qp.T)
    assert ops[0].wires == qp.wires.Wires(0)
    ops = _add_one_qubit_gate(Fraction(7, 4), VertexType.Z, 1, True)
    assert len(ops) == 1
    assert isinstance(ops[0], qp.ops.op_math.Adjoint)
    assert isinstance(ops[0].base, qp.T)
    assert ops[0].wires == qp.wires.Wires(1)

def test_add_one_qubit_gate_z_t_phase_s1_3():
    """param.denominator == 4 with numerator 3 or 5: Z followed by T/adjoint(T)."""
    ops = _add_one_qubit_gate(Fraction(3, 4), VertexType.Z, 0, True)
    assert len(ops) == 2
    assert isinstance(ops[0], qp.Z)
    assert ops[0].wires == qp.wires.Wires(0)
    assert isinstance(ops[1], qp.ops.op_math.Adjoint)
    assert isinstance(ops[1].base, qp.T)
    assert ops[1].wires == qp.wires.Wires(0)
    ops = _add_one_qubit_gate(Fraction(5, 4), VertexType.Z, 1, True)
    assert len(ops) == 2
    assert isinstance(ops[0], qp.Z)
    assert ops[0].wires == qp.wires.Wires(1)
    assert isinstance(ops[1], qp.T)
    assert ops[1].wires == qp.wires.Wires(1)

def test_add_one_qubit_gate_param_one_s1_4():
    """param == 1: Z for type Z, X otherwise."""
    ops = _add_one_qubit_gate(Fraction(1, 1), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert isinstance(ops[0], qp.Z)
    assert ops[0].wires == qp.wires.Wires(0)
    ops = _add_one_qubit_gate(Fraction(1, 1), VertexType.X, 1, True)
    assert len(ops) == 1
    assert isinstance(ops[0], qp.X)
    assert ops[0].wires == qp.wires.Wires(1)

def test_add_one_qubit_gate_general_phase_decomposed_s1_5():
    """param != 0 and not special: RZ/RX with scaled parameter."""
    param = Fraction(1, 3)
    ops = _add_one_qubit_gate(param, VertexType.Z, 0, True)
    assert len(ops) == 1
    assert isinstance(ops[0], qp.RZ)
    assert ops[0].wires == qp.wires.Wires(0)
    assert np.isclose(ops[0].parameters[0], np.pi * float(param))
    ops = _add_one_qubit_gate(param, VertexType.X, 1, True)
    assert len(ops) == 1
    assert isinstance(ops[0], qp.RX)
    assert ops[0].wires == qp.wires.Wires(1)
    assert np.isclose(ops[0].parameters[0], np.pi * float(param))

def test_add_one_qubit_gate_zero_decomposed_s1_6():
    """param == 0 with decompose_phases True returns empty list."""
    ops = _add_one_qubit_gate(Fraction(0, 1), VertexType.Z, 0, True)
    assert ops == []

def test_add_one_qubit_gate_not_decomposed_s1_7():
    """decompose_phases False: RZ/RX for nonzero, empty for zero."""
    param = Fraction(1, 3)
    ops = _add_one_qubit_gate(param, VertexType.Z, 0, False)
    assert len(ops) == 1
    assert isinstance(ops[0], qp.RZ)
    assert ops[0].wires == qp.wires.Wires(0)
    assert np.isclose(ops[0].parameters[0], np.pi * float(param))
    ops = _add_one_qubit_gate(param, VertexType.X, 1, False)
    assert len(ops) == 1
    assert isinstance(ops[0], qp.RX)
    assert ops[0].wires == qp.wires.Wires(1)
    assert np.isclose(ops[0].parameters[0], np.pi * float(param))
    ops = _add_one_qubit_gate(Fraction(0, 1), VertexType.Z, 0, False)
    assert ops == []

# === Segment 2 ===
import pytest
import pennylane as qp
from pennylane.exceptions import QuantumFunctionError
from pennylane.transforms.zx.converter import _add_two_qubit_gates
from pennylane.transforms.zx.converter import VertexType, EdgeType

class _FakeGraph:

    def __init__(self, edge_type_value):
        self._edge_type_value = edge_type_value

    def edge(self, vertex, neighbor):
        return (vertex, neighbor)

    def edge_type(self, edge):
        return self._edge_type_value

def test_add_two_qubit_gates_same_type_z_hadamard_edge_s2_1():
    graph = _FakeGraph(EdgeType.HADAMARD)
    ops = _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.Z, qubit_1=0, qubit_2=1)
    assert len(ops) == 1
    assert isinstance(ops[0], qp.CZ)
    assert ops[0].wires == qp.wires.Wires([1, 0])

def test_add_two_qubit_gates_same_type_x_hadamard_edge_s2_2():
    graph = _FakeGraph(EdgeType.HADAMARD)
    ops = _add_two_qubit_gates(graph, 0, 1, VertexType.X, VertexType.X, qubit_1=0, qubit_2=1)
    assert len(ops) == 3
    assert isinstance(ops[0], qp.Hadamard)
    assert ops[0].wires == qp.wires.Wires([1])
    assert isinstance(ops[1], qp.CNOT)
    assert ops[1].wires == qp.wires.Wires([1, 0])
    assert isinstance(ops[2], qp.Hadamard)
    assert ops[2].wires == qp.wires.Wires([1])

def test_add_two_qubit_gates_same_type_non_hadamard_edge_raises_s2_3():
    graph = _FakeGraph(EdgeType.SIMPLE)
    with pytest.raises(QuantumFunctionError):
        _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.Z, qubit_1=0, qubit_2=1)

def test_add_two_qubit_gates_different_type_simple_edge_s2_4():
    graph = _FakeGraph(EdgeType.SIMPLE)
    ops = _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.X, qubit_1=0, qubit_2=1)
    assert len(ops) == 1
    assert isinstance(ops[0], qp.CNOT)
    assert ops[0].wires == qp.wires.Wires([0, 1])

def test_add_two_qubit_gates_different_type_hadamard_edge_raises_s2_5():
    graph = _FakeGraph(EdgeType.HADAMARD)
    with pytest.raises(QuantumFunctionError):
        _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.X, qubit_1=0, qubit_2=1)

# === Segment 3 ===
import numpy as np
import pytest
from fractions import Fraction
import pennylane as qp
from pennylane.exceptions import QuantumFunctionError
from pennylane.tape import QuantumScript
from pennylane.wires import Wires
from pennylane.transforms.zx.converter import _add_operations_to_graph

class _FakeGate:
    """Minimal stand-in for a pyzx gate object."""

    def __init__(self, *args):
        self.args = args
        self.graph_calls = []

    def to_graph(self, graph, q_mapper, c_mapper):
        self.graph_calls.append((graph, q_mapper, c_mapper))

def test_add_operations_to_graph_supported_gate_s3_1():
    """Cover lines 449, 451, 452 (false branch), 458, 459, 461, 462."""
    tape = QuantumScript(ops=[qp.RX(0.5 * np.pi, wires=0), qp.CNOT(wires=[0, 1])], measurements=[])
    created = []

    def make_gate(*args):
        g = _FakeGate(*args)
        created.append(g)
        return g
    gate_types = {'RX': make_gate, 'CNOT': make_gate}
    graph = object()
    q_mapper = object()
    c_mapper = object()
    _add_operations_to_graph(tape, graph, gate_types, q_mapper, c_mapper)
    assert len(created) == 2
    rx_gate = created[0]
    assert rx_gate.args[0] == 0
    assert rx_gate.args[1] == Fraction(0.5).limit_denominator()
    assert rx_gate.graph_calls == [(graph, q_mapper, c_mapper)]
    cnot_gate = created[1]
    assert cnot_gate.args[0] == 0
    assert cnot_gate.args[1] == 1
    assert len(cnot_gate.args) == 2
    assert cnot_gate.graph_calls == [(graph, q_mapper, c_mapper)]

def test_add_operations_to_graph_unsupported_gate_raises_s3_2():
    """Cover lines 449, 451, 452 (true branch), 453, 454, 455."""
    tape = QuantumScript(ops=[qp.Hadamard(wires=0)], measurements=[])
    gate_types = {'RX': lambda *a: _FakeGate(*a)}
    graph = object()
    q_mapper = object()
    c_mapper = object()
    with pytest.raises(QuantumFunctionError) as exc_info:
        _add_operations_to_graph(tape, graph, gate_types, q_mapper, c_mapper)
    assert 'Hadamard' in str(exc_info.value)
    assert 'PyZX does not support' in str(exc_info.value)

def test_add_operations_to_graph_empty_tape_s3_3():
    """Cover line 449 loop with no iterations (no operations)."""
    tape = QuantumScript(ops=[], measurements=[])
    gate_types = {}
    graph = object()
    q_mapper = object()
    c_mapper = object()
    _add_operations_to_graph(tape, graph, gate_types, q_mapper, c_mapper)

# === Segment 4 ===
import numpy as np
import pennylane as qp
from pennylane.transforms.zx.converter import _toffoli_clifford_t_decomp

def test_toffoli_clifford_t_decomp_returns_expected_gates_s4_1():
    wires = [0, 1, 2]
    ops = _toffoli_clifford_t_decomp(wires)
    assert isinstance(ops, list)
    assert len(ops) == 15
    expected_types = [qp.Hadamard, qp.CNOT, qp.PhaseShift, qp.CNOT, qp.T, qp.CNOT, qp.PhaseShift, qp.CNOT, qp.T, qp.T, qp.CNOT, qp.Hadamard, qp.T, qp.PhaseShift, qp.CNOT]
    assert [type(op) for op in ops] == expected_types
    expected_wires = [qp.wires.Wires([2]), qp.wires.Wires([1, 2]), qp.wires.Wires([2]), qp.wires.Wires([0, 2]), qp.wires.Wires([2]), qp.wires.Wires([1, 2]), qp.wires.Wires([2]), qp.wires.Wires([0, 2]), qp.wires.Wires([2]), qp.wires.Wires([1]), qp.wires.Wires([0, 1]), qp.wires.Wires([2]), qp.wires.Wires([0]), qp.wires.Wires([1]), qp.wires.Wires([0, 1])]
    assert [op.wires for op in ops] == expected_wires
    phase_shifts = [op for op in ops if isinstance(op, qp.PhaseShift)]
    assert len(phase_shifts) == 3
    for op in phase_shifts:
        assert np.isclose(op.data[0], -np.pi / 4)

def test_toffoli_clifford_t_decomp_uses_provided_wire_labels_s4_2():
    wires = ['a', 'b', 'c']
    ops = _toffoli_clifford_t_decomp(wires)
    assert ops[0].wires == qp.wires.Wires(['c'])
    assert ops[1].wires == qp.wires.Wires(['b', 'c'])
    assert ops[3].wires == qp.wires.Wires(['a', 'c'])
    assert ops[10].wires == qp.wires.Wires(['a', 'b'])
    assert ops[12].wires == qp.wires.Wires(['a'])
    assert ops[13].wires == qp.wires.Wires(['b'])
    assert ops[14].wires == qp.wires.Wires(['a', 'b'])

def test_toffoli_clifford_t_decomp_matches_toffoli_matrix_s4_3():
    wires = [0, 1, 2]
    ops = _toffoli_clifford_t_decomp(wires)
    dev = qp.device('default.qubit', wires=3)
    tape = qp.tape.QuantumScript(ops)
    matrix = qp.matrix(tape, wire_order=wires)
    expected = qp.matrix(qp.Toffoli(wires=wires), wire_order=wires)
    assert np.allclose(matrix, expected)

# === Segment 5 ===
import numpy as np
import pennylane as qp
from pennylane.transforms.zx.converter import _ccz_clifford_t_decomp

def test_ccz_clifford_t_decomp_structure_s5_1():
    wires = [0, 1, 2]
    ops = _ccz_clifford_t_decomp(wires)
    assert isinstance(ops, list)
    assert len(ops) == 15
    expected_types = [qp.CNOT, qp.PhaseShift, qp.CNOT, qp.T, qp.CNOT, qp.PhaseShift, qp.CNOT, qp.T, qp.T, qp.CNOT, qp.Hadamard, qp.T, qp.PhaseShift, qp.CNOT, qp.Hadamard]
    for op, expected_type in zip(ops, expected_types):
        assert isinstance(op, expected_type)

def test_ccz_clifford_t_decomp_wires_and_params_s5_2():
    wires = [0, 1, 2]
    ops = _ccz_clifford_t_decomp(wires)
    expected_wires = [[1, 2], [2], [0, 2], [2], [1, 2], [2], [0, 2], [2], [1], [0, 1], [2], [0], [1], [0, 1], [2]]
    for op, exp_wires in zip(ops, expected_wires):
        assert list(op.wires) == exp_wires
    phase_ops = [op for op in ops if isinstance(op, qp.PhaseShift)]
    assert len(phase_ops) == 3
    for op in phase_ops:
        assert np.isclose(op.data[0], -np.pi / 4)

def test_ccz_clifford_t_decomp_custom_wires_s5_3():
    wires = ['a', 'b', 'c']
    ops = _ccz_clifford_t_decomp(wires)
    assert len(ops) == 15
    assert list(ops[0].wires) == ['b', 'c']
    assert list(ops[1].wires) == ['c']
    assert list(ops[2].wires) == ['a', 'c']
    assert list(ops[3].wires) == ['c']
    assert list(ops[4].wires) == ['b', 'c']
    assert list(ops[5].wires) == ['c']
    assert list(ops[6].wires) == ['a', 'c']
    assert list(ops[7].wires) == ['c']
    assert list(ops[8].wires) == ['b']
    assert list(ops[9].wires) == ['a', 'b']
    assert list(ops[10].wires) == ['c']
    assert list(ops[11].wires) == ['a']
    assert list(ops[12].wires) == ['b']
    assert list(ops[13].wires) == ['a', 'b']
    assert list(ops[14].wires) == ['c']

# === Segment 6 ===
import sys
import types
from unittest import mock
import pytest
if 'pyzx' not in sys.modules:
    fake_pyzx = types.ModuleType('pyzx')
    fake_pyzx.Circuit = object
    fake_pyzx.Graph = object
    fake_pyzx.VertexType = object
    fake_pyzx.EdgeType = object
    sys.modules['pyzx'] = fake_pyzx
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.zx import converter

def test_op_to_zx_delegates_to_to_zx_default_s6_1():
    op = qp.RX(0.5, wires=0)
    sentinel = object()
    with mock.patch.object(converter, 'to_zx', return_value=sentinel) as mocked:
        result = converter._op_to_zx(op)
    assert result is sentinel
    mocked.assert_called_once()
    args, kwargs = mocked.call_args
    assert len(args) == 1
    assert isinstance(args[0], QuantumScript)
    assert args[0].operations == [op]
    assert kwargs == {'expand_measurements': False}

def test_op_to_zx_delegates_to_to_zx_expand_true_s6_2():
    op = qp.RY(0.25, wires=1)
    sentinel = object()
    with mock.patch.object(converter, 'to_zx', return_value=sentinel) as mocked:
        result = converter._op_to_zx(op, expand_measurements=True)
    assert result is sentinel
    mocked.assert_called_once()
    args, kwargs = mocked.call_args
    assert len(args) == 1
    assert isinstance(args[0], QuantumScript)
    assert args[0].operations == [op]
    assert kwargs == {'expand_measurements': True}

def test_op_to_zx_delegates_to_to_zx_expand_false_explicit_s6_3():
    op = qp.CNOT(wires=[0, 1])
    sentinel = object()
    with mock.patch.object(converter, 'to_zx', return_value=sentinel) as mocked:
        result = converter._op_to_zx(op, expand_measurements=False)
    assert result is sentinel
    mocked.assert_called_once()
    args, kwargs = mocked.call_args
    assert len(args) == 1
    assert isinstance(args[0], QuantumScript)
    assert args[0].operations == [op]
    assert kwargs == {'expand_measurements': False}
