# === Segment 0 ===
import numpy as np
import pytest
from fractions import Fraction
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.wires import Wires
from pennylane.exceptions import QuantumFunctionError
pyzx = pytest.importorskip('pyzx')
from pennylane.transforms.zx.converter import to_zx, from_zx, VertexType, EdgeType, _toffoli_clifford_t_decomp, _ccz_clifford_t_decomp, _add_one_qubit_gate, _add_two_qubit_gates, _add_operations_to_graph
from pyzx.graph import Graph

def _make_graph_with_edge(type1, type2, edge_type):
    g = Graph(None)
    v1 = g.add_vertex(type1, 0, 0)
    v2 = g.add_vertex(type2, 0, 1)
    e = g.edge(v1, v2)
    g.add_edge(e, edgetype=edge_type)
    return (g, v1, v2)

def _apply_to_zx(tape, expand_measurements=False):
    """Helper to apply to_zx and return the resulting graph."""
    return to_zx(tape, expand_measurements=expand_measurements)

def test_vertex_type_constants_s0_1():
    assert VertexType.BOUNDARY == 0
    assert VertexType.Z == 1
    assert VertexType.X == 2
    assert VertexType.H_BOX == 3

def test_edge_type_constants_s0_2():
    assert EdgeType.SIMPLE == 1
    assert EdgeType.HADAMARD == 2

def test_toffoli_decomp_length_and_types_s0_3():
    ops = _toffoli_clifford_t_decomp([0, 1, 2])
    assert len(ops) == 15
    for op in ops:
        assert isinstance(op, qp.operation.Operator)

def test_ccz_decomp_length_and_types_s0_4():
    ops = _ccz_clifford_t_decomp([0, 1, 2])
    assert len(ops) == 15
    for op in ops:
        assert isinstance(op, qp.operation.Operator)

def test_toffoli_decomp_wires_s0_5():
    ops = _toffoli_clifford_t_decomp([3, 4, 5])
    all_wires = set()
    for op in ops:
        all_wires.update(op.wires.tolist())
    assert all_wires.issubset({3, 4, 5})

def test_ccz_decomp_wires_s0_6():
    ops = _ccz_clifford_t_decomp([3, 4, 5])
    all_wires = set()
    for op in ops:
        all_wires.update(op.wires.tolist())
    assert all_wires.issubset({3, 4, 5})

def test_one_qubit_gate_decompose_z_denom2_num3_s0_7():
    ops = _add_one_qubit_gate(Fraction(3, 2), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'Adjoint(S)'

def test_one_qubit_gate_decompose_z_denom2_num1_s0_8():
    ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'S'

def test_one_qubit_gate_decompose_z_denom4_num1_s0_9():
    ops = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'T'

def test_one_qubit_gate_decompose_z_denom4_num7_s0_10():
    ops = _add_one_qubit_gate(Fraction(7, 4), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'Adjoint(T)'

def test_one_qubit_gate_decompose_z_denom4_num3_s0_11():
    ops = _add_one_qubit_gate(Fraction(3, 4), VertexType.Z, 0, True)
    assert len(ops) == 2
    assert ops[0].name == 'PauliZ'
    assert ops[1].name == 'Adjoint(T)'

def test_one_qubit_gate_decompose_z_denom4_num5_s0_12():
    ops = _add_one_qubit_gate(Fraction(5, 4), VertexType.Z, 0, True)
    assert len(ops) == 2
    assert ops[0].name == 'PauliZ'
    assert ops[1].name == 'T'

def test_one_qubit_gate_decompose_param_one_z_s0_13():
    ops = _add_one_qubit_gate(Fraction(1, 1), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'PauliZ'

def test_one_qubit_gate_decompose_param_one_x_s0_14():
    ops = _add_one_qubit_gate(Fraction(1, 1), VertexType.X, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'PauliX'

def test_one_qubit_gate_decompose_other_z_s0_15():
    ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'RZ'
    assert np.isclose(ops[0].parameters[0], np.pi / 3)

def test_one_qubit_gate_decompose_other_x_s0_16():
    ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.X, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'RX'
    assert np.isclose(ops[0].parameters[0], np.pi / 3)

def test_one_qubit_gate_decompose_zero_param_s0_17():
    ops = _add_one_qubit_gate(Fraction(0, 1), VertexType.Z, 0, True)
    assert ops == []

def test_one_qubit_gate_no_decompose_nonzero_s0_18():
    ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.Z, 0, False)
    assert len(ops) == 1
    assert ops[0].name == 'RZ'

def test_one_qubit_gate_no_decompose_zero_s0_19():
    ops = _add_one_qubit_gate(Fraction(0, 1), VertexType.Z, 0, False)
    assert ops == []

def test_one_qubit_gate_no_decompose_x_s0_20():
    ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.X, 0, False)
    assert len(ops) == 1
    assert ops[0].name == 'RX'

def test_two_qubit_zz_hadamard_s0_21():
    g, v1, v2 = _make_graph_with_edge(VertexType.Z, VertexType.Z, EdgeType.HADAMARD)
    ops = _add_two_qubit_gates(g, v1, v2, VertexType.Z, VertexType.Z, 0, 1)
    assert len(ops) == 1
    assert ops[0].name == 'CZ'

def test_two_qubit_xx_hadamard_s0_22():
    g, v1, v2 = _make_graph_with_edge(VertexType.X, VertexType.X, EdgeType.HADAMARD)
    ops = _add_two_qubit_gates(g, v1, v2, VertexType.X, VertexType.X, 0, 1)
    assert len(ops) == 3
    assert ops[0].name == 'Hadamard'
    assert ops[1].name == 'CNOT'
    assert ops[2].name == 'Hadamard'

def test_two_qubit_same_type_simple_edge_raises_s0_23():
    g, v1, v2 = _make_graph_with_edge(VertexType.Z, VertexType.Z, EdgeType.SIMPLE)
    with pytest.raises(QuantumFunctionError, match='Two green or respectively two red nodes'):
        _add_two_qubit_gates(g, v1, v2, VertexType.Z, VertexType.Z, 0, 1)

def test_two_qubit_different_type_simple_edge_s0_24():
    g, v1, v2 = _make_graph_with_edge(VertexType.Z, VertexType.X, EdgeType.SIMPLE)
    ops = _add_two_qubit_gates(g, v1, v2, VertexType.Z, VertexType.X, 0, 1)
    assert len(ops) == 1
    assert ops[0].name == 'CNOT'

def test_two_qubit_different_type_hadamard_edge_raises_s0_25():
    g, v1, v2 = _make_graph_with_edge(VertexType.Z, VertexType.X, EdgeType.HADAMARD)
    with pytest.raises(QuantumFunctionError, match='green and red node connected by a Hadamard edge'):
        _add_two_qubit_gates(g, v1, v2, VertexType.Z, VertexType.X, 0, 1)

def test_add_operations_unsupported_gate_raises_s0_26():
    tape = QuantumScript([qp.QubitUnitary(np.eye(2), wires=0)])
    graph = Graph(None)
    from pyzx.circuit.gates import TargetMapper
    q_mapper = TargetMapper()
    c_mapper = TargetMapper()
    gate_types = {'PauliX': pyzx.circuit.gates.NOT}
    with pytest.raises(QuantumFunctionError, match='PyZX does not support'):
        _add_operations_to_graph(tape, graph, gate_types, q_mapper, c_mapper)

def test_to_zx_measurement_counts_s0_27():
    tape = QuantumScript([qp.Hadamard(0)], [qp.expval(qp.PauliZ(0))])
    graph = to_zx(tape, expand_measurements=True)
    outputs = graph.outputs()
    assert len(outputs) >= 1

def test_from_zx_simple_roundtrip_s0_28():
    tape = QuantumScript([qp.Hadamard(0), qp.CNOT([0, 1])])
    graph = to_zx(tape)
    result = from_zx(graph)
    assert isinstance(result, QuantumScript)

def test_from_zx_decompose_phases_true_s0_29():
    tape = QuantumScript([qp.T(0)])
    graph = to_zx(tape)
    result = from_zx(graph, decompose_phases=True)
    assert isinstance(result, QuantumScript)

def test_from_zx_decompose_phases_false_s0_30():
    tape = QuantumScript([qp.T(0)])
    graph = to_zx(tape)
    result = from_zx(graph, decompose_phases=False)
    assert isinstance(result, QuantumScript)

def test_from_zx_non_circuit_multiple_parents_raises_s0_31():
    g = Graph(None)
    v_in1 = g.add_vertex(VertexType.BOUNDARY, 0, 0)
    v_in2 = g.add_vertex(VertexType.BOUNDARY, 1, 0)
    v_mid = g.add_vertex(VertexType.Z, 0, 1)
    v_out = g.add_vertex(VertexType.BOUNDARY, 0, 2)
    g.add_edge(g.edge(v_in1, v_mid))
    g.add_edge(g.edge(v_in2, v_mid))
    g.add_edge(g.edge(v_mid, v_out))
    g.set_inputs((v_in1, v_in2))
    g.set_outputs((v_out,))
    with pytest.raises(QuantumFunctionError, match='multiple parents'):
        from_zx(g)

def test_from_zx_cross_qubit_connection_raises_s0_32():
    g = Graph(None)
    v_in1 = g.add_vertex(VertexType.BOUNDARY, 0, 0)
    v_in2 = g.add_vertex(VertexType.BOUNDARY, 1, 0)
    v_mid = g.add_vertex(VertexType.Z, 0, 1)
    v_out = g.add_vertex(VertexType.BOUNDARY, 1, 2)
    g.add_edge(g.edge(v_in1, v_mid))
    g.add_edge(g.edge(v_mid, v_out))
    g.set_inputs((v_in1, v_in2))
    g.set_outputs((v_out,))
    with pytest.raises(QuantumFunctionError, match='Cross qubit connections'):
        from_zx(g)

def test_from_zx_empty_graph_s0_33():
    g = Graph(None)
    result = from_zx(g)
    assert isinstance(result, QuantumScript)
    assert len(result.operations) == 0
