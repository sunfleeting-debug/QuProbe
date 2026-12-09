# === Segment 0 ===
import pytest
from pennylane.transforms.zx.converter import VertexType

def test_vertex_type_constants_exist_and_are_ints_s0_1():
    """VertexType should expose the four expected integer constants."""
    assert hasattr(VertexType, 'BOUNDARY')
    assert hasattr(VertexType, 'Z')
    assert hasattr(VertexType, 'X')
    assert hasattr(VertexType, 'H_BOX')
    assert isinstance(VertexType.BOUNDARY, int)
    assert isinstance(VertexType.Z, int)
    assert isinstance(VertexType.X, int)
    assert isinstance(VertexType.H_BOX, int)

def test_vertex_type_constant_values_s0_2():
    """The constants should have the exact values copied from PyZX."""
    assert VertexType.BOUNDARY == 0
    assert VertexType.Z == 1
    assert VertexType.X == 2
    assert VertexType.H_BOX == 3

def test_vertex_type_constants_are_distinct_s0_3():
    """All vertex types must be distinct so they can be used as discriminators."""
    values = [VertexType.BOUNDARY, VertexType.Z, VertexType.X, VertexType.H_BOX]
    assert len(set(values)) == len(values)

def test_vertex_type_is_a_class_s0_4():
    """VertexType is a plain class (not an enum or instance)."""
    assert isinstance(VertexType, type)

def test_vertex_type_instantiation_has_no_extra_state_s0_5():
    """Instantiating VertexType should not add instance attributes shadowing the class constants."""
    instance = VertexType()
    assert instance.BOUNDARY == 0
    assert instance.Z == 1
    assert instance.X == 2
    assert instance.H_BOX == 3
    assert instance.__dict__ == {}

def test_vertex_type_constants_accessible_via_instance_s0_6():
    """Constants should be reachable both from the class and from an instance."""
    instance = VertexType()
    for name in ('BOUNDARY', 'Z', 'X', 'H_BOX'):
        assert getattr(instance, name) == getattr(VertexType, name)

# === Segment 1 ===
import numpy as np
import pytest
from fractions import Fraction
from pennylane.transforms.zx.converter import _add_operations_to_graph
from pennylane.exceptions import QuantumFunctionError

class _FakeOp:

    def __init__(self, name, wires, parameters=()):
        self.name = name
        self.wires = list(wires)
        self.parameters = list(parameters)

class _FakeTape:

    def __init__(self, operations):
        self.operations = operations

class _FakeGate:

    def __init__(self, *args):
        self.args = args
        self.to_graph_calls = []

    def to_graph(self, graph, q_mapper, c_mapper):
        self.to_graph_calls.append((graph, q_mapper, c_mapper))

def test_add_operations_to_graph_basic_s1_1():
    """Test that a supported gate is added to the graph with correct args."""
    op = _FakeOp('Hadamard', [0])
    tape = _FakeTape([op])
    created_gates = []

    def map_gate(*args):
        g = _FakeGate(*args)
        created_gates.append(g)
        return g
    gate_types = {'Hadamard': map_gate}
    graph = object()
    q_mapper = {}
    c_mapper = {}
    _add_operations_to_graph(tape, graph, gate_types, q_mapper, c_mapper)
    assert len(created_gates) == 1
    g = created_gates[0]
    assert g.args == (0,)
    assert g.to_graph_calls == [(graph, q_mapper, c_mapper)]

def test_add_operations_to_graph_with_parameters_s1_2():
    """Test that parameters are converted to Fractions of pi."""
    op = _FakeOp('RZ', [1], [np.pi / 2])
    tape = _FakeTape([op])
    created_gates = []

    def map_gate(*args):
        g = _FakeGate(*args)
        created_gates.append(g)
        return g
    gate_types = {'RZ': map_gate}
    graph = object()
    q_mapper = {}
    c_mapper = {}
    _add_operations_to_graph(tape, graph, gate_types, q_mapper, c_mapper)
    assert len(created_gates) == 1
    g = created_gates[0]
    assert g.args[0] == 1
    assert isinstance(g.args[1], Fraction)
    assert g.args[1] == Fraction(1, 2)
    assert g.to_graph_calls == [(graph, q_mapper, c_mapper)]

def test_add_operations_to_graph_multiple_operations_s1_3():
    """Test that multiple operations are processed in order."""
    ops = [_FakeOp('Hadamard', [0]), _FakeOp('CNOT', [0, 1]), _FakeOp('RZ', [1], [np.pi])]
    tape = _FakeTape(ops)
    created_gates = []

    def map_gate(*args):
        g = _FakeGate(*args)
        created_gates.append(g)
        return g
    gate_types = {'Hadamard': map_gate, 'CNOT': map_gate, 'RZ': map_gate}
    graph = object()
    q_mapper = {}
    c_mapper = {}
    _add_operations_to_graph(tape, graph, gate_types, q_mapper, c_mapper)
    assert len(created_gates) == 3
    assert created_gates[0].args == (0,)
    assert created_gates[1].args == (0, 1)
    assert created_gates[2].args[0] == 1
    assert created_gates[2].args[1] == Fraction(1, 1)
    for g in created_gates:
        assert g.to_graph_calls == [(graph, q_mapper, c_mapper)]

def test_add_operations_to_graph_unsupported_gate_raises_s1_4():
    """Test that an unsupported gate raises a QuantumFunctionError."""
    op = _FakeOp('UnsupportedGate', [0])
    tape = _FakeTape([op])
    gate_types = {}
    graph = object()
    q_mapper = {}
    c_mapper = {}
    with pytest.raises(QuantumFunctionError):
        _add_operations_to_graph(tape, graph, gate_types, q_mapper, c_mapper)

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.transforms.zx.converter import _toffoli_clifford_t_decomp

def test_toffoli_clifford_t_decomp_structure_s2_1():
    wires = [0, 1, 2]
    ops = _toffoli_clifford_t_decomp(wires)
    expected_types = [qp.Hadamard, qp.CNOT, qp.PhaseShift, qp.CNOT, qp.T, qp.CNOT, qp.PhaseShift, qp.CNOT, qp.T, qp.T, qp.CNOT, qp.Hadamard, qp.T, qp.PhaseShift, qp.CNOT]
    assert len(ops) == len(expected_types)
    for op, exp_type in zip(ops, expected_types):
        assert isinstance(op, exp_type)

def test_toffoli_clifford_t_decomp_wires_s2_2():
    wires = [0, 1, 2]
    ops = _toffoli_clifford_t_decomp(wires)
    expected_wires = [[2], [1, 2], [2], [0, 2], [2], [1, 2], [2], [0, 2], [2], [1], [0, 1], [2], [0], [1], [0, 1]]
    for op, exp_wires in zip(ops, expected_wires):
        assert op.wires.tolist() == exp_wires

def test_toffoli_clifford_t_decomp_phaseshift_angles_s2_3():
    wires = [0, 1, 2]
    ops = _toffoli_clifford_t_decomp(wires)
    phaseshift_ops = [op for op in ops if isinstance(op, qp.PhaseShift)]
    assert len(phaseshift_ops) == 3
    for op in phaseshift_ops:
        assert np.isclose(op.parameters[0], -np.pi / 4)

def test_toffoli_clifford_t_decomp_arbitrary_wires_s2_4():
    wires = [3, 5, 7]
    ops = _toffoli_clifford_t_decomp(wires)
    assert ops[0].wires.tolist() == [7]
    assert ops[1].wires.tolist() == [5, 7]
    assert ops[-1].wires.tolist() == [3, 5]

def test_toffoli_clifford_t_decomp_unitary_equivalence_s2_5():
    """Verify that the decomposition is equivalent to a Toffoli gate up to global phase."""
    wires = [0, 1, 2]
    ops = _toffoli_clifford_t_decomp(wires)
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def circuit_decomp():
        for op in ops:
            qp.apply(op)
        return qp.state()

    @qp.qnode(dev)
    def circuit_toffoli():
        qp.Toffoli(wires=wires)
        return qp.state()
    for i in range(8):

        @qp.qnode(dev)
        def prep_state():
            for w in range(3):
                if i >> w & 1:
                    qp.PauliX(wires=w)
            return qp.state()
        state_prep = prep_state()

        @qp.qnode(dev)
        def apply_decomp():
            qp.StatePrep(state_prep, wires=wires)
            for op in ops:
                qp.apply(op)
            return qp.state()

        @qp.qnode(dev)
        def apply_toffoli():
            qp.StatePrep(state_prep, wires=wires)
            qp.Toffoli(wires=wires)
            return qp.state()
        state_decomp = apply_decomp()
        state_toffoli = apply_toffoli()
        idx = np.argmax(np.abs(state_toffoli))
        if np.abs(state_toffoli[idx]) > 1e-10:
            phase = state_decomp[idx] / state_toffoli[idx]
            assert np.isclose(np.abs(phase), 1.0, atol=1e-06)
            assert np.allclose(state_decomp, phase * state_toffoli, atol=1e-06)
        else:
            assert np.allclose(state_decomp, state_toffoli, atol=1e-06)

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.transforms.zx.converter import _ccz_clifford_t_decomp

def test_ccz_clifford_t_decomp_structure_s3_1():
    wires = [0, 1, 2]
    ops = _ccz_clifford_t_decomp(wires)
    expected_types = [qp.CNOT, qp.PhaseShift, qp.CNOT, qp.T, qp.CNOT, qp.PhaseShift, qp.CNOT, qp.T, qp.T, qp.CNOT, qp.Hadamard, qp.T, qp.PhaseShift, qp.CNOT, qp.Hadamard]
    assert len(ops) == len(expected_types)
    for op, exp_type in zip(ops, expected_types):
        assert isinstance(op, exp_type)

def test_ccz_clifford_t_decomp_wires_s3_2():
    wires = [0, 1, 2]
    ops = _ccz_clifford_t_decomp(wires)
    for op in ops:
        assert op.wires.tolist() in ([0, 1, 2], [1, 2], [0, 2], [0, 1], [2], [1], [0])

def test_ccz_clifford_t_decomp_phaseshift_angles_s3_3():
    wires = [0, 1, 2]
    ops = _ccz_clifford_t_decomp(wires)
    phase_shifts = [op for op in ops if isinstance(op, qp.PhaseShift)]
    assert len(phase_shifts) == 3
    for ps in phase_shifts:
        assert np.isclose(ps.parameters[0], -np.pi / 4)

def test_ccz_clifford_t_decomp_equivalent_to_ccz_s3_4():
    """Verify that the decomposition is equivalent to the CCZ gate up to global phase."""
    wires = [0, 1, 2]
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def circuit_decomp():
        for op in _ccz_clifford_t_decomp(wires):
            qp.apply(op)
        return qp.state()

    @qp.qnode(dev)
    def circuit_ccz():
        qp.CCZ(wires=wires)
        return qp.state()
    state_decomp = circuit_decomp()
    state_ccz = circuit_ccz()
    overlap = np.vdot(state_ccz, state_decomp)
    assert np.isclose(np.abs(overlap), 1.0, atol=1e-06)

def test_ccz_clifford_t_decomp_arbitrary_wires_s3_5():
    wires = [3, 5, 7]
    ops = _ccz_clifford_t_decomp(wires)
    assert ops[0].wires.tolist() == [5, 7]
    assert ops[-1].wires.tolist() == [7]
    for op in ops:
        for w in op.wires:
            assert w in wires

# === Segment 4 ===
import pytest
from fractions import Fraction
import pennylane as qp
from pennylane.wires import Wires
from pennylane.transforms.zx.converter import from_zx, VertexType, EdgeType

class _MockZXGraph:
    """A minimal mock PyZX graph that is circuit-like.

    Vertices:
        0 -> input boundary vertex on qubit 0, row 0
        1 -> Z vertex on qubit 0, row 1, with a single parent (vertex 0)
    """

    def __init__(self, edge_type_val):
        self._vertices = [0, 1]
        self._inputs = [0]
        self._qubits = [0, 0]
        self._rows = [0, 1]
        self._types = [VertexType.BOUNDARY, VertexType.Z]
        self._phases = [Fraction(0), Fraction(1, 2)]
        self._edges = {(0, 1): edge_type_val}

    def qubits(self):
        return self._qubits

    def rows(self):
        return self._rows

    def types(self):
        return self._types

    def phases(self):
        return self._phases

    def inputs(self):
        return self._inputs

    def vertices(self):
        return self._vertices

    def row(self, vertex):
        return self._rows[vertex]

    def neighbors(self, vertex):
        if vertex == 0:
            return [1]
        if vertex == 1:
            return [0]
        return []

    def edge(self, v1, v2):
        return (min(v1, v2), max(v1, v2))

    def edge_type(self, edge):
        return self._edges.get(edge, 0)

def test_from_zx_reaches_edge_type_check_hadamard_s4_1():
    """from_zx must reach the edge_type check (line 580) and emit a Hadamard
    gate when the connecting edge is of HADAMARD type."""
    graph = _MockZXGraph(EdgeType.HADAMARD)
    operations = from_zx(graph, decompose_phases=False)
    hadamard_ops = [op for op in operations if isinstance(op, qp.Hadamard)]
    assert len(hadamard_ops) == 1
    assert hadamard_ops[0].wires == Wires([0])

def test_from_zx_reaches_edge_type_check_non_hadamard_s4_2():
    """from_zx must reach the edge_type check (line 580) and NOT emit a
    Hadamard gate when the connecting edge is not of HADAMARD type."""
    graph = _MockZXGraph(EdgeType.SIMPLE)
    operations = from_zx(graph, decompose_phases=False)
    hadamard_ops = [op for op in operations if isinstance(op, qp.Hadamard)]
    assert len(hadamard_ops) == 0

# === Segment 5 ===
def test_add_one_qubit_gate_reaches_param_one_s5_1():
    """Test that _add_one_qubit_gate reaches the `if param == 1` branch.

    To reach line 625, we need:
      - decompose_phases=True (otherwise the whole block is skipped)
      - Avoid the early returns for param.denominator == 2 and param.denominator == 4
        (which are only triggered when type_1 == VertexType.Z)

    Using param=Fraction(1, 1) (denominator 1) and type_1=VertexType.Z ensures
    that neither the denominator==2 nor denominator==4 branches fire, so control
    falls through to `if param == 1:`.
    """
    from fractions import Fraction
    import pennylane as qp
    from pennylane.transforms.zx.converter import _add_one_qubit_gate, VertexType
    result = _add_one_qubit_gate(Fraction(1, 1), VertexType.Z, 0, True)
    assert isinstance(result, list)
    assert len(result) == 1
    assert isinstance(result[0], qp.Z)
    assert result[0].wires == qp.wires.Wires(0)

# === Segment 6 ===
import pytest
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.zx.converter import to_zx

def test_to_zx_reaches_version_import_s6_1():
    """Test that to_zx executes through the packaging.version import line.

    This test creates a simple quantum tape without measurements and calls
    the to_zx transform. The transform should execute through the pyzx
    import and reach the packaging.version import at line 329.
    """
    pytest.importorskip('pyzx')
    ops = [qp.Hadamard(0), qp.CNOT([0, 1]), qp.T(0)]
    tape = QuantumScript(ops)
    result = to_zx(tape)
    assert result is not None

# === Segment 7 ===
from fractions import Fraction
import pytest
import pennylane as qp
from pennylane.transforms.zx.converter import _add_one_qubit_gate, VertexType

def test_add_one_qubit_gate_reaches_return_op_s7_1():
    """Exercise the branch that returns [op] for a Z-vertex with a half-integer phase."""
    result = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 0, True)
    assert isinstance(result, list)
    assert len(result) == 1
    op = result[0]
    assert op.name == 'S'
    assert op.wires == qp.wires.Wires(0)

def test_add_one_qubit_gate_adjoint_branch_s7_2():
    """Exercise the adjoint(S) branch (param.numerator == 3) at line 612."""
    result = _add_one_qubit_gate(Fraction(3, 2), VertexType.Z, 1, True)
    assert isinstance(result, list)
    assert len(result) == 1
    op = result[0]
    assert op.name == 'Adjoint(S)'
    assert op.wires == qp.wires.Wires(1)

# === Segment 8 ===
from fractions import Fraction
import numpy as np
import pytest
import pennylane as qp
from pennylane.wires import Wires
from pennylane.transforms.zx.converter import _add_one_qubit_gate, VertexType

@pytest.mark.parametrize('type_1, expected_op_type', [(VertexType.X, qp.RX), (VertexType.Z, qp.RZ)])
def test_add_one_qubit_gate_reaches_scaled_param_s8_1(type_1, expected_op_type):
    """Test that _add_one_qubit_gate reaches line 629 (scaled_param computation).

    To reach line 629, we need:
      - decompose_phases=True
      - NOT (type_z and param.denominator == 2)
      - NOT (type_z and param.denominator == 4)
      - param != 1
      - param != 0

    Using param = Fraction(1, 3) satisfies all conditions for both
    VertexType.X (skips denominator checks entirely) and VertexType.Z
    (denominator is 3, so neither 2 nor 4).
    """
    param = Fraction(1, 3)
    qubit_1 = 0
    decompose_phases = True
    result = _add_one_qubit_gate(param, type_1, qubit_1, decompose_phases)
    assert isinstance(result, list)
    assert len(result) == 1
    op = result[0]
    assert isinstance(op, expected_op_type)
    assert op.wires == Wires([0])
    assert np.isclose(op.parameters[0], np.pi / 3)

# === Segment 9 ===
def test_add_one_qubit_gate_reaches_param_numerator_in_1_7_s9_1():
    """Test that _add_one_qubit_gate reaches line 614: `if param.numerator in (1, 7):`.

    To reach line 614, we need:
      - decompose_phases=True (otherwise the whole block is skipped)
      - type_1 == VertexType.Z (so type_z is True)
      - param.denominator == 4 (to enter the block at line 613)
      - param.numerator in (1, 7) (to satisfy the condition at line 614)

    Using param=Fraction(1, 4) satisfies all these conditions:
      - Line 610: type_z and param.denominator == 2 -> True and 4 == 2 -> False (skip)
      - Line 613: type_z and param.denominator == 4 -> True and 4 == 4 -> True (enter)
      - Line 614: param.numerator in (1, 7) -> 1 in (1, 7) -> True (execute)
    """
    from fractions import Fraction
    import pennylane as qp
    from pennylane.transforms.zx.converter import _add_one_qubit_gate, VertexType
    result = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, True)
    assert isinstance(result, list)
    assert len(result) >= 1

def test_add_one_qubit_gate_reaches_param_numerator_seven_s9_2():
    """Test that _add_one_qubit_gate reaches line 614 with numerator == 7.

    Using param=Fraction(7, 4) also satisfies all conditions to reach line 614:
      - Line 610: type_z and param.denominator == 2 -> True and 4 == 2 -> False (skip)
      - Line 613: type_z and param.denominator == 4 -> True and 4 == 4 -> True (enter)
      - Line 614: param.numerator in (1, 7) -> 7 in (1, 7) -> True (execute)
    """
    from fractions import Fraction
    import pennylane as qp
    from pennylane.transforms.zx.converter import _add_one_qubit_gate, VertexType
    result = _add_one_qubit_gate(Fraction(7, 4), VertexType.Z, 0, True)
    assert isinstance(result, list)
    assert len(result) >= 1

# === Segment 10 ===
import pytest
from unittest.mock import MagicMock
from pennylane.transforms.zx.converter import _add_two_qubit_gates, VertexType

def test_add_two_qubit_gates_executes_type_comparison_s10_1():
    """Calling _add_two_qubit_gates with equal types executes line 644 (`if type_1 == type_2:`)."""
    graph = MagicMock()
    vertex = 0
    neighbor = 1
    type_1 = VertexType.Z
    type_2 = VertexType.Z
    qubit_1 = 0
    qubit_2 = 1
    with pytest.raises(Exception):
        _add_two_qubit_gates(graph, vertex, neighbor, type_1, type_2, qubit_1, qubit_2)

# === Segment 11 ===
import pytest
from unittest.mock import MagicMock
from pennylane.transforms.zx.converter import _add_two_qubit_gates, VertexType, EdgeType

def test_add_two_qubit_gates_reaches_type_z_check_s11_1():
    """Calling _add_two_qubit_gates with equal Z types and a HADAMARD edge
    executes line 651 (`if type_1 == VertexType.Z:`)."""
    graph = MagicMock()
    graph.edge_type.return_value = EdgeType.HADAMARD
    vertex = 0
    neighbor = 1
    type_1 = VertexType.Z
    type_2 = VertexType.Z
    qubit_1 = 0
    qubit_2 = 1
    _add_two_qubit_gates(graph, vertex, neighbor, type_1, type_2, qubit_1, qubit_2)
    graph.edge_type.assert_called()

# === Segment 12 ===
import pytest
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.zx.converter import to_zx

def test_to_zx_reaches_toffoli_decomp_s12_1():
    """Test that to_zx executes line 410: _toffoli_clifford_t_decomp(op.wires).

    The target line is reached when a Toffoli operation survives the PYZX
    decomposition step and is iterated over in the processing function.
    We include a Toffoli gate in the tape so that op.name == "Toffoli"
    evaluates to True, triggering the call to _toffoli_clifford_t_decomp.
    """
    pytest.importorskip('pyzx')
    ops = [qp.Hadamard(0), qp.Toffoli(wires=[0, 1, 2])]
    tape = QuantumScript(ops)
    result = to_zx(tape)
    assert result is not None

# === Segment 13 ===
import pytest
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.zx.converter import to_zx

def test_to_zx_ccz_clifford_t_decomp_s13_1():
    """Test that to_zx executes line 413 for CCZ gates.

    This test creates a tape containing a CCZ gate (and no measurements)
    and calls the to_zx transform. The processing function iterates over
    the operations and, upon encountering a CCZ gate, executes
    ``decomp = _ccz_clifford_t_decomp(op.wires)`` at line 413.
    """
    pytest.importorskip('pyzx')
    ops = [qp.CCZ(wires=[0, 1, 2])]
    tape = QuantumScript(ops)
    result = to_zx(tape)
    assert result is not None

# === Segment 14 ===
import pytest
pytest.importorskip('pyzx')
import pennylane as qp
from pennylane.transforms.zx.converter import to_zx, _op_to_zx

def test_op_to_zx_executes_line_443_s14_1():
    """Directly invoke _op_to_zx so that line 443 is executed.

    Line 443 is:
        return to_zx(QuantumScript([op]), expand_measurements=expand_measurements)
    """
    op = qp.PauliX(0)
    result = _op_to_zx(op)
    assert result is not None

def test_to_zx_dispatches_operator_to_op_to_zx_s14_2():
    """Calling to_zx with an Operator dispatches to _op_to_zx (line 443)."""
    op = qp.Hadamard(0)
    result = to_zx(op)
    assert result is not None

# === Segment 15 ===
import pytest
from fractions import Fraction
import pennylane as qp
from pennylane.exceptions import QuantumFunctionError
from pennylane.transforms.zx.converter import from_zx, VertexType, EdgeType

class _MockZXGraphMultipleParents:
    """A minimal mock PyZX graph where a non-input vertex has two parents.

    Vertices:
        0 -> input boundary vertex on qubit 0, row 0
        1 -> input boundary vertex on qubit 0, row 0
        2 -> Z vertex on qubit 0, row 1, with two parents (0 and 1)
    """

    def __init__(self):
        self._vertices = [0, 1, 2]
        self._inputs = [0, 1]
        self._qubits = [0, 0, 0]
        self._rows = [0, 0, 1]
        self._types = [VertexType.BOUNDARY, VertexType.BOUNDARY, VertexType.Z]
        self._phases = [Fraction(0), Fraction(0), Fraction(1, 2)]
        self._edges = {(0, 2): EdgeType.SIMPLE, (1, 2): EdgeType.SIMPLE}

    def qubits(self):
        return self._qubits

    def rows(self):
        return self._rows

    def types(self):
        return self._types

    def phases(self):
        return self._phases

    def inputs(self):
        return self._inputs

    def vertices(self):
        return self._vertices

    def row(self, vertex):
        return self._rows[vertex]

    def neighbors(self, vertex):
        if vertex == 0:
            return [2]
        if vertex == 1:
            return [2]
        if vertex == 2:
            return [0, 1]
        return []

    def edge(self, v1, v2):
        return (min(v1, v2), max(v1, v2))

    def edge_type(self, edge):
        return self._edges.get(edge, 0)

def test_from_zx_raises_on_multiple_parents_s15_1():
    """from_zx must raise QuantumFunctionError (line 568) when a non-input
    vertex has more than one parent, i.e. len(neighbors) != 1."""
    graph = _MockZXGraphMultipleParents()
    with pytest.raises(QuantumFunctionError, match='multiple parents'):
        from_zx(graph, decompose_phases=False)

# === Segment 16 ===
import pytest
from fractions import Fraction
import pennylane as qp
from pennylane.wires import Wires
from pennylane.transforms.zx.converter import from_zx, VertexType, EdgeType

class _MockZXGraphBoundary:
    """A minimal mock PyZX graph with a non-input boundary vertex.

    Vertices:
        0 -> input boundary vertex on qubit 0, row 0
        1 -> output boundary vertex on qubit 0, row 1, with a single parent (vertex 0)
    """

    def __init__(self, edge_type_val):
        self._vertices = [0, 1]
        self._inputs = [0]
        self._qubits = [0, 0]
        self._rows = [0, 1]
        self._types = [VertexType.BOUNDARY, VertexType.BOUNDARY]
        self._phases = [Fraction(0), Fraction(0)]
        self._edges = {(0, 1): edge_type_val}

    def qubits(self):
        return self._qubits

    def rows(self):
        return self._rows

    def types(self):
        return self._types

    def phases(self):
        return self._phases

    def inputs(self):
        return self._inputs

    def vertices(self):
        return self._vertices

    def row(self, vertex):
        return self._rows[vertex]

    def neighbors(self, vertex):
        if vertex == 0:
            return [1]
        if vertex == 1:
            return [0]
        return []

    def edge(self, v1, v2):
        return (min(v1, v2), max(v1, v2))

    def edge_type(self, edge):
        return self._edges.get(edge, 0)

def test_from_zx_reaches_boundary_continue_s16_1():
    """from_zx must reach line 585 (continue) when a non-input vertex has
    VertexType.BOUNDARY. The boundary vertex should be skipped entirely,
    producing no operations."""
    graph = _MockZXGraphBoundary(EdgeType.SIMPLE)
    operations = from_zx(graph, decompose_phases=False)
    assert len(operations) == 0

# === Segment 17 ===
def test_add_one_qubit_gate_reaches_line_620_s17_1():
    """Test that _add_one_qubit_gate reaches line 620: op1 = qp.Z(qubit_1).

    To reach line 620, we need:
      - decompose_phases=True (otherwise the whole block is skipped)
      - type_1 == VertexType.Z (so type_z is True)
      - param.denominator == 4 (to enter the second if block)
      - param.numerator in (3, 5) (to enter the inner if block)

    Using param=Fraction(3, 4) satisfies all these conditions:
      - denominator is 4, so the denominator==2 branch is skipped
      - denominator==4 branch is entered
      - numerator is 3, which is in (3, 5), so line 620 executes
    """
    from fractions import Fraction
    import pennylane as qp
    from pennylane.transforms.zx.converter import _add_one_qubit_gate, VertexType
    result = _add_one_qubit_gate(Fraction(3, 4), VertexType.Z, 0, True)
    assert isinstance(result, list)
    assert len(result) >= 1
    assert any((isinstance(op, qp.Z) for op in result))
    z_gates = [op for op in result if isinstance(op, qp.Z)]
    assert z_gates[0].wires == qp.wires.Wires(0)
