# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.exceptions import QuantumFunctionError
from pennylane.tape import QuantumScript
from pennylane.transforms.zx.converter import from_zx
pyzx = pytest.importorskip('pyzx')
from pyzx.graph.graph_s import GraphS
from pyzx.utils import EdgeType, VertexType

def _make_graph():
    """Helper to create a fresh PyZX graph."""
    return GraphS()

def test_from_zx_simple_circuit_roundtrip_s0_1():
    """Test from_zx on a graph produced by to_zx (covers main loop)."""
    operations = [qp.RZ(5 / 4 * np.pi, wires=1), qp.RZ(3 / 4 * np.pi, wires=1), qp.RX(0.1, wires=0), qp.Z(0), qp.RZ(0.3, wires=1), qp.X(1), qp.CNOT(wires=[0, 1]), qp.CNOT(wires=[1, 0]), qp.SWAP(wires=[0, 1])]
    tape = QuantumScript(operations)
    graph = qp.transforms.to_zx(tape)
    result = from_zx(graph)
    assert isinstance(result, QuantumScript)
    assert len(result.operations) > 0

def test_from_zx_decompose_phases_false_s0_2():
    """Test from_zx with decompose_phases=False."""
    operations = [qp.RZ(0.5, wires=0), qp.RX(0.25, wires=1), qp.CNOT(wires=[0, 1])]
    tape = QuantumScript(operations)
    graph = qp.transforms.to_zx(tape)
    result = from_zx(graph, decompose_phases=False)
    assert isinstance(result, QuantumScript)
    assert len(result.operations) > 0

def test_from_zx_multiple_parents_raises_s0_3():
    """Test that a graph with multiple parents raises QuantumFunctionError."""
    g = _make_graph()
    v_in0 = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=0)
    v_in1 = g.add_vertex(VertexType.BOUNDARY, qubit=1, row=0)
    v_mid = g.add_vertex(VertexType.Z, qubit=0, row=1)
    v_out = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=2)
    g.add_edge((v_in0, v_mid), EdgeType.SIMPLE)
    g.add_edge((v_in1, v_mid), EdgeType.SIMPLE)
    g.add_edge((v_mid, v_out), EdgeType.SIMPLE)
    g.set_inputs((v_in0, v_in1))
    g.set_outputs((v_out,))
    with pytest.raises(QuantumFunctionError, match='multiple parents'):
        from_zx(g)

def test_from_zx_cross_qubit_raises_s0_4():
    """Test that cross-qubit connections raise QuantumFunctionError."""
    g = _make_graph()
    v_in = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=0)
    v_mid = g.add_vertex(VertexType.Z, qubit=1, row=1)
    v_out = g.add_vertex(VertexType.BOUNDARY, qubit=1, row=2)
    g.add_edge((v_in, v_mid), EdgeType.SIMPLE)
    g.add_edge((v_mid, v_out), EdgeType.SIMPLE)
    g.set_inputs((v_in,))
    g.set_outputs((v_out,))
    with pytest.raises(QuantumFunctionError, match='Cross qubit connections'):
        from_zx(g)

def test_from_zx_hadamard_edge_s0_5():
    """Test that a Hadamard edge adds a Hadamard gate."""
    g = _make_graph()
    v_in = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=0)
    v_mid = g.add_vertex(VertexType.Z, qubit=0, row=1)
    v_out = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=2)
    g.add_edge((v_in, v_mid), EdgeType.HADAMARD)
    g.add_edge((v_mid, v_out), EdgeType.SIMPLE)
    g.set_inputs((v_in,))
    g.set_outputs((v_out,))
    result = from_zx(g)
    assert isinstance(result, QuantumScript)
    assert any((isinstance(op, qp.Hadamard) for op in result.operations))

def test_from_zx_boundary_vertex_continue_s0_6():
    """Test that boundary vertices are skipped (continue branch)."""
    g = _make_graph()
    v_in = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=0)
    v_out = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=1)
    g.add_edge((v_in, v_out), EdgeType.SIMPLE)
    g.set_inputs((v_in,))
    g.set_outputs((v_out,))
    result = from_zx(g)
    assert isinstance(result, QuantumScript)
    assert len(result.operations) == 0

def test_from_zx_two_qubit_gate_cnot_s0_7():
    """Test a two-qubit gate (CNOT) between a Z and X vertex."""
    g = _make_graph()
    v_in0 = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=0)
    v_in1 = g.add_vertex(VertexType.BOUNDARY, qubit=1, row=0)
    v_z = g.add_vertex(VertexType.Z, qubit=0, row=1)
    v_x = g.add_vertex(VertexType.X, qubit=1, row=1)
    v_out0 = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=2)
    v_out1 = g.add_vertex(VertexType.BOUNDARY, qubit=1, row=2)
    g.add_edge((v_in0, v_z), EdgeType.SIMPLE)
    g.add_edge((v_in1, v_x), EdgeType.SIMPLE)
    g.add_edge((v_z, v_x), EdgeType.SIMPLE)
    g.add_edge((v_z, v_out0), EdgeType.SIMPLE)
    g.add_edge((v_x, v_out1), EdgeType.SIMPLE)
    g.set_inputs((v_in0, v_in1))
    g.set_outputs((v_out0, v_out1))
    result = from_zx(g)
    assert isinstance(result, QuantumScript)
    assert any((isinstance(op, qp.CNOT) for op in result.operations))

def test_from_zx_two_qubit_gate_cz_s0_8():
    """Test a CZ gate between two Z vertices connected by a Hadamard edge."""
    g = _make_graph()
    v_in0 = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=0)
    v_in1 = g.add_vertex(VertexType.BOUNDARY, qubit=1, row=0)
    v_z0 = g.add_vertex(VertexType.Z, qubit=0, row=1)
    v_z1 = g.add_vertex(VertexType.Z, qubit=1, row=1)
    v_out0 = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=2)
    v_out1 = g.add_vertex(VertexType.BOUNDARY, qubit=1, row=2)
    g.add_edge((v_in0, v_z0), EdgeType.SIMPLE)
    g.add_edge((v_in1, v_z1), EdgeType.SIMPLE)
    g.add_edge((v_z0, v_z1), EdgeType.HADAMARD)
    g.add_edge((v_z0, v_out0), EdgeType.SIMPLE)
    g.add_edge((v_z1, v_out1), EdgeType.SIMPLE)
    g.set_inputs((v_in0, v_in1))
    g.set_outputs((v_out0, v_out1))
    result = from_zx(g)
    assert isinstance(result, QuantumScript)
    assert any((isinstance(op, qp.CZ) for op in result.operations))

def test_from_zx_two_qubit_gate_x_hadamard_s0_9():
    """Test two X vertices connected by a Hadamard edge (H, CNOT, H)."""
    g = _make_graph()
    v_in0 = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=0)
    v_in1 = g.add_vertex(VertexType.BOUNDARY, qubit=1, row=0)
    v_x0 = g.add_vertex(VertexType.X, qubit=0, row=1)
    v_x1 = g.add_vertex(VertexType.X, qubit=1, row=1)
    v_out0 = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=2)
    v_out1 = g.add_vertex(VertexType.BOUNDARY, qubit=1, row=2)
    g.add_edge((v_in0, v_x0), EdgeType.SIMPLE)
    g.add_edge((v_in1, v_x1), EdgeType.SIMPLE)
    g.add_edge((v_x0, v_x1), EdgeType.HADAMARD)
    g.add_edge((v_x0, v_out0), EdgeType.SIMPLE)
    g.add_edge((v_x1, v_out1), EdgeType.SIMPLE)
    g.set_inputs((v_in0, v_in1))
    g.set_outputs((v_out0, v_out1))
    result = from_zx(g)
    assert isinstance(result, QuantumScript)
    assert any((isinstance(op, qp.CNOT) for op in result.operations))
    assert sum((isinstance(op, qp.Hadamard) for op in result.operations)) >= 2

def test_from_zx_two_qubit_same_type_simple_edge_raises_s0_10():
    """Two same-type vertices connected by a simple edge raises."""
    g = _make_graph()
    v_in0 = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=0)
    v_in1 = g.add_vertex(VertexType.BOUNDARY, qubit=1, row=0)
    v_z0 = g.add_vertex(VertexType.Z, qubit=0, row=1)
    v_z1 = g.add_vertex(VertexType.Z, qubit=1, row=1)
    v_out0 = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=2)
    v_out1 = g.add_vertex(VertexType.BOUNDARY, qubit=1, row=2)
    g.add_edge((v_in0, v_z0), EdgeType.SIMPLE)
    g.add_edge((v_in1, v_z1), EdgeType.SIMPLE)
    g.add_edge((v_z0, v_z1), EdgeType.SIMPLE)
    g.add_edge((v_z0, v_out0), EdgeType.SIMPLE)
    g.add_edge((v_z1, v_out1), EdgeType.SIMPLE)
    g.set_inputs((v_in0, v_in1))
    g.set_outputs((v_out0, v_out1))
    with pytest.raises(QuantumFunctionError, match='does not have a circuit representation'):
        from_zx(g)

def test_from_zx_two_qubit_diff_type_hadamard_edge_raises_s0_11():
    """A Z and X vertex connected by a Hadamard edge raises."""
    g = _make_graph()
    v_in0 = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=0)
    v_in1 = g.add_vertex(VertexType.BOUNDARY, qubit=1, row=0)
    v_z = g.add_vertex(VertexType.Z, qubit=0, row=1)
    v_x = g.add_vertex(VertexType.X, qubit=1, row=1)
    v_out0 = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=2)
    v_out1 = g.add_vertex(VertexType.BOUNDARY, qubit=1, row=2)
    g.add_edge((v_in0, v_z), EdgeType.SIMPLE)
    g.add_edge((v_in1, v_x), EdgeType.SIMPLE)
    g.add_edge((v_z, v_x), EdgeType.HADAMARD)
    g.add_edge((v_z, v_out0), EdgeType.SIMPLE)
    g.add_edge((v_x, v_out1), EdgeType.SIMPLE)
    g.set_inputs((v_in0, v_in1))
    g.set_outputs((v_out0, v_out1))
    with pytest.raises(QuantumFunctionError, match='does not have a circuit representation'):
        from_zx(g)

def test_from_zx_rows_append_branch_s0_12():
    """Test the branch where multiple vertices share the same row (rows append)."""
    g = _make_graph()
    v_in0 = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=0)
    v_in1 = g.add_vertex(VertexType.BOUNDARY, qubit=1, row=0)
    v_z0 = g.add_vertex(VertexType.Z, qubit=0, row=1)
    v_z1 = g.add_vertex(VertexType.Z, qubit=1, row=1)
    v_out0 = g.add_vertex(VertexType.BOUNDARY, qubit=0, row=2)
    v_out1 = g.add_vertex(VertexType.BOUNDARY, qubit=1, row=2)
    g.add_edge((v_in0, v_z0), EdgeType.SIMPLE)
    g.add_edge((v_in1, v_z1), EdgeType.SIMPLE)
    g.add_edge((v_z0, v_z1), EdgeType.HADAMARD)
    g.add_edge((v_z0, v_out0), EdgeType.SIMPLE)
    g.add_edge((v_z1, v_out1), EdgeType.SIMPLE)
    g.set_inputs((v_in0, v_in1))
    g.set_outputs((v_out0, v_out1))
    result = from_zx(g)
    assert isinstance(result, QuantumScript)
    assert any((isinstance(op, qp.CZ) for op in result.operations))

# === Segment 1 ===
from fractions import Fraction
import numpy as np
import pytest
import pennylane as qp
from pennylane.transforms.zx.converter import _add_one_qubit_gate
from pennylane.transforms.zx.converter import VertexType

def test_add_one_qubit_gate_s_gate_numerator_three_s1_1():
    """Cover lines 611-612: Z vertex, denominator 2, numerator 3 -> adjoint(S)."""
    result = _add_one_qubit_gate(Fraction(3, 2), VertexType.Z, 0, decompose_phases=True)
    assert len(result) == 1
    op = result[0]
    assert np.allclose(qp.matrix(op), qp.matrix(qp.adjoint(qp.S(wires=0))))

def test_add_one_qubit_gate_s_gate_numerator_one_s1_2():
    """Cover lines 611-612: Z vertex, denominator 2, numerator 1 -> S."""
    result = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 0, decompose_phases=True)
    assert len(result) == 1
    op = result[0]
    assert np.allclose(qp.matrix(op), qp.matrix(qp.S(wires=0)))

def test_add_one_qubit_gate_t_gate_numerator_one_s1_3():
    """Cover lines 615-618: Z vertex, denominator 4, numerator 1 -> T."""
    result = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, decompose_phases=True)
    assert len(result) == 1
    op = result[0]
    assert np.allclose(qp.matrix(op), qp.matrix(qp.T(wires=0)))

def test_add_one_qubit_gate_t_gate_numerator_seven_s1_4():
    """Cover lines 615-618: Z vertex, denominator 4, numerator 7 -> adjoint(T)."""
    result = _add_one_qubit_gate(Fraction(7, 4), VertexType.Z, 0, decompose_phases=True)
    assert len(result) == 1
    op = result[0]
    assert np.allclose(qp.matrix(op), qp.matrix(qp.adjoint(qp.T(wires=0))))

def test_add_one_qubit_gate_falls_through_to_param_one_s1_5():
    """Cover branch 619->625: Z vertex, denominator 4, numerator not in (1,3,5,7).

    Using numerator 9 (denominator 4) skips both the (1,7) and (3,5) branches,
    falling through to the ``param == 1`` check. Since 9/4 != 1, it then goes
    to the generic RZ branch.
    """
    param = Fraction(9, 4)
    result = _add_one_qubit_gate(param, VertexType.Z, 0, decompose_phases=True)
    assert len(result) == 1
    op = result[0]
    expected = qp.RZ(np.pi * float(param), wires=0)
    assert np.allclose(qp.matrix(op), qp.matrix(expected))

def test_add_one_qubit_gate_falls_through_to_param_one_exact_s1_6():
    """Cover branch 619->625 and the ``param == 1`` line for a Z vertex."""
    result = _add_one_qubit_gate(Fraction(1, 1), VertexType.Z, 0, decompose_phases=True)
    assert len(result) == 1
    op = result[0]
    assert np.allclose(qp.matrix(op), qp.matrix(qp.Z(wires=0)))

def test_add_one_qubit_gate_falls_through_to_param_one_x_vertex_s1_7():
    """Cover the ``param == 1`` line for an X vertex (X gate)."""
    result = _add_one_qubit_gate(Fraction(1, 1), VertexType.X, 0, decompose_phases=True)
    assert len(result) == 1
    op = result[0]
    assert np.allclose(qp.matrix(op), qp.matrix(qp.X(wires=0)))

# === Segment 2 ===
from fractions import Fraction
import numpy as np
import pytest
from pennylane.exceptions import QuantumFunctionError
from pennylane.transforms.zx.converter import _add_operations_to_graph

def test_add_operations_to_graph_unsupported_gate_raises_s2_1():
    """Test that an unsupported gate raises QuantumFunctionError (line 453)."""
    import pyzx
    from pennylane.tape import QuantumTape
    from pennylane.ops import Hadamard
    with QuantumTape() as tape:
        Hadamard(wires=0)
    graph = pyzx.Graph()
    gate_types = {}
    q_mapper = {}
    c_mapper = {}
    with pytest.raises(QuantumFunctionError, match='The expansion of the quantum tape failed'):
        _add_operations_to_graph(tape, graph, gate_types, q_mapper, c_mapper)

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.transforms.zx.converter import _toffoli_clifford_t_decomp

def test_toffoli_clifford_t_decomp_returns_expected_ops_s3_1():
    """Line 40 executes: the function returns the explicit Clifford+T decomposition."""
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
        assert np.isclose(op.parameters[0], -np.pi / 4)

def test_toffoli_clifford_t_decomp_matches_toffoli_unitary_s3_2():
    """The decomposition implements the Toffoli gate up to a global phase."""
    wires = [0, 1, 2]
    ops = _toffoli_clifford_t_decomp(wires)
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def decomp_circuit():
        for op in ops:
            qp.apply(op)
        return qp.state()

    @qp.qnode(dev)
    def toffoli_circuit():
        qp.Toffoli(wires=[0, 1, 2])
        return qp.state()
    for basis in range(8):
        bits = [basis >> i & 1 for i in range(3)]

        @qp.qnode(dev)
        def prep():
            for i, b in enumerate(bits):
                if b:
                    qp.PauliX(i)
            return qp.state()
        init = prep()

        @qp.qnode(dev)
        def apply_decomp():
            qp.StatePrep(init, wires=[0, 1, 2])
            for op in ops:
                qp.apply(op)
            return qp.state()

        @qp.qnode(dev)
        def apply_toffoli():
            qp.StatePrep(init, wires=[0, 1, 2])
            qp.Toffoli(wires=[0, 1, 2])
            return qp.state()
        got = apply_decomp()
        expected = apply_toffoli()
        overlap = np.vdot(expected, got)
        assert np.isclose(np.abs(overlap), 1.0, atol=1e-06)

# === Segment 4 ===
import numpy as np
import pennylane as qp
from pennylane.transforms.zx.converter import _ccz_clifford_t_decomp

def test_ccz_clifford_t_decomp_returns_expected_ops_s4_1():
    wires = [0, 1, 2]
    ops = _ccz_clifford_t_decomp(wires)
    assert isinstance(ops, list)
    assert len(ops) == 15
    expected_types = [qp.CNOT, qp.PhaseShift, qp.CNOT, qp.T, qp.CNOT, qp.PhaseShift, qp.CNOT, qp.T, qp.T, qp.CNOT, qp.Hadamard, qp.T, qp.PhaseShift, qp.CNOT, qp.Hadamard]
    for op, expected_type in zip(ops, expected_types):
        assert isinstance(op, expected_type)
    expected_wires = [[1, 2], [2], [0, 2], [2], [1, 2], [2], [0, 2], [2], [1], [0, 1], [2], [0], [1], [0, 1], [2]]
    for op, exp_wires in zip(ops, expected_wires):
        assert list(op.wires) == exp_wires
    phase_shifts = [op for op in ops if isinstance(op, qp.PhaseShift)]
    assert len(phase_shifts) == 3
    for op in phase_shifts:
        assert np.isclose(op.parameters[0], -np.pi / 4)

def test_ccz_clifford_t_decomp_matches_ccz_matrix_s4_2():
    wires = [0, 1, 2]
    ops = _ccz_clifford_t_decomp(wires)
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def circuit():
        for op in ops:
            qp.apply(op)
        return qp.state()

    @qp.qnode(dev)
    def ccz_circuit():
        qp.CCZ(wires=wires)
        return qp.state()
    assert np.allclose(circuit(), ccz_circuit())

# === Segment 5 ===
import pytest
import pennylane as qp
from pennylane.operation import Operator
from pennylane.tape import QuantumScript
from pennylane.transforms.zx.converter import to_zx

def test_to_zx_operator_dispatch_executes_line_443_s5_1():
    """Calling to_zx with an Operator dispatches to _op_to_zx, executing line 443."""
    pytest.importorskip('pyzx')
    op = qp.RX(0.5, wires=0)
    assert isinstance(op, Operator)
    graph = to_zx(op)
    assert hasattr(graph, 'num_vertices')
    assert hasattr(graph, 'num_edges')
    expected = to_zx(QuantumScript([op]))
    assert graph.num_vertices() == expected.num_vertices()
    assert graph.num_edges() == expected.num_edges()

def test_to_zx_operator_dispatch_expand_measurements_s5_2():
    """The expand_measurements kwarg is forwarded through the Operator dispatch."""
    pytest.importorskip('pyzx')
    op = qp.RX(0.5, wires=0)
    graph = to_zx(op, expand_measurements=True)
    expected = to_zx(QuantumScript([op]), expand_measurements=True)
    assert graph.num_vertices() == expected.num_vertices()
    assert graph.num_edges() == expected.num_edges()
