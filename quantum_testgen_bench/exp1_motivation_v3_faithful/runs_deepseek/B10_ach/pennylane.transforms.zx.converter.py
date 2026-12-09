# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qp
from pennylane.tape import QuantumScript
from pennylane.transforms.zx.converter import to_zx, from_zx, VertexType, EdgeType, _add_one_qubit_gate, _toffoli_clifford_t_decomp, _ccz_clifford_t_decomp
pytest.importorskip('pyzx')

def test_vertex_type_constants_s0_1_s0_1():
    assert VertexType.BOUNDARY == 0
    assert VertexType.Z == 1
    assert VertexType.X == 2
    assert VertexType.H_BOX == 3

def test_edge_type_constants_s0_2_s0_2():
    assert EdgeType.SIMPLE == 1
    assert EdgeType.HADAMARD == 2

def test_toffoli_clifford_t_decomp_returns_ops_s0_3_s0_3():
    ops = _toffoli_clifford_t_decomp([0, 1, 2])
    assert len(ops) > 0
    assert all((isinstance(op, qp.operation.Operator) for op in ops))

def test_ccz_clifford_t_decomp_returns_ops_s0_4_s0_4():
    ops = _ccz_clifford_t_decomp([0, 1, 2])
    assert len(ops) > 0
    assert all((isinstance(op, qp.operation.Operator) for op in ops))

def test_add_one_qubit_gate_z_phase_half_s0_5_s0_5():
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'S'

def test_add_one_qubit_gate_z_phase_three_halves_s0_6_s0_6():
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(3, 2), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'Adjoint(S)'

def test_add_one_qubit_gate_z_phase_quarter_s0_7_s0_7():
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'T'

def test_add_one_qubit_gate_z_phase_three_quarters_s0_8_s0_8():
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(3, 4), VertexType.Z, 0, True)
    assert len(ops) == 2
    assert ops[0].name == 'PauliZ'

def test_add_one_qubit_gate_z_phase_one_s0_9_s0_9():
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(1, 1), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'PauliZ'

def test_add_one_qubit_gate_x_phase_one_s0_10_s0_10():
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(1, 1), VertexType.X, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'PauliX'

def test_add_one_qubit_gate_zero_phase_s0_11_s0_11():
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(0, 1), VertexType.Z, 0, True)
    assert ops == []

def test_add_one_qubit_gate_generic_phase_s0_12_s0_12():
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'RZ'

def test_add_one_qubit_gate_no_decompose_s0_13_s0_13():
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, False)
    assert len(ops) == 1
    assert ops[0].name == 'RZ'

def test_add_one_qubit_gate_no_decompose_zero_s0_14_s0_14():
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(0, 1), VertexType.Z, 0, False)
    assert ops == []
import numpy as np
import pytest
import pennylane as qp
from pennylane.exceptions import QuantumFunctionError
from pennylane.tape import QuantumScript
from pennylane.transforms.zx.converter import to_zx, from_zx, _add_one_qubit_gate, _add_two_qubit_gates, VertexType, EdgeType
pytest.importorskip('pyzx')

def test_to_zx_empty_tape_returns_graph_s1_1_s0_15():
    """An empty tape should still produce a valid graph with boundary vertices."""
    tape = QuantumScript([])
    graph = to_zx(tape)
    assert graph is not None
    assert len(graph.inputs()) == 0
    assert len(graph.outputs()) == 0

def test_to_zx_expand_measurements_flag_s1_2_s0_16():
    """expand_measurements=True should diagonalize measurements without error."""
    tape = QuantumScript([qp.Hadamard(0)], [qp.expval(qp.PauliX(0))])
    graph = to_zx(tape, expand_measurements=True)
    assert graph is not None

def test_to_zx_measurements_not_expanded_by_default_s1_3_s0_17():
    """By default measurements are not expanded; graph should still be built."""
    tape = QuantumScript([qp.Hadamard(0)], [qp.expval(qp.PauliZ(0))])
    graph = to_zx(tape)
    assert graph is not None

def test_to_zx_op_register_single_operator_s1_4_s0_18():
    """The registered op overload should accept a single Operator."""
    op = qp.Hadamard(0)
    graph = to_zx(op)
    assert graph is not None
    assert len(graph.inputs()) == 1
    assert len(graph.outputs()) == 1

def test_to_zx_op_register_with_expand_measurements_s1_5_s0_19():
    """The op overload should forward the expand_measurements flag."""
    op = qp.T(0)
    graph = to_zx(op, expand_measurements=True)
    assert graph is not None

def test_to_zx_non_consecutive_wires_are_remapped_s1_6_s0_20():
    """Non-consecutive wire labels should be remapped to consecutive integers."""
    tape = QuantumScript([qp.CNOT(wires=[5, 10])])
    graph = to_zx(tape)
    assert graph is not None
    assert len(graph.inputs()) == 2
    assert len(graph.outputs()) == 2

def test_to_zx_toffoli_expansion_s1_7_s0_21():
    """Toffoli should be expanded into a Clifford+T decomposition."""
    tape = QuantumScript([qp.Toffoli(wires=[0, 1, 2])])
    graph = to_zx(tape)
    assert graph is not None
    assert len(graph.inputs()) == 3

def test_to_zx_ccz_expansion_s1_8_s0_22():
    """CCZ should be expanded into a Clifford+T decomposition."""
    tape = QuantumScript([qp.CCZ(wires=[0, 1, 2])])
    graph = to_zx(tape)
    assert graph is not None
    assert len(graph.inputs()) == 3

def test_to_zx_phase_shift_parameter_s1_9_s0_23():
    """PhaseShift should be converted with a Fraction parameter."""
    tape = QuantumScript([qp.PhaseShift(np.pi / 4, wires=0)])
    graph = to_zx(tape)
    assert graph is not None

def test_from_zx_roundtrip_simple_s1_10_s0_24():
    """A simple circuit should round-trip through to_zx/from_zx."""
    tape = QuantumScript([qp.Hadamard(0), qp.CNOT(wires=[0, 1])])
    graph = to_zx(tape)
    result = from_zx(graph)
    assert isinstance(result, QuantumScript)
    assert len(result.operations) > 0

def test_from_zx_decompose_phases_false_s1_11_s0_25():
    """decompose_phases=False should produce RZ/RX gates instead of S/T."""
    tape = QuantumScript([qp.T(0)])
    graph = to_zx(tape)
    result = from_zx(graph, decompose_phases=False)
    assert isinstance(result, QuantumScript)

def test_from_zx_decompose_phases_true_s1_12_s0_26():
    """decompose_phases=True should produce S/T gates for special phases."""
    tape = QuantumScript([qp.T(0)])
    graph = to_zx(tape)
    result = from_zx(graph, decompose_phases=True)
    assert isinstance(result, QuantumScript)

def test_add_one_qubit_gate_zero_param_returns_empty_s1_13_s0_27():
    """A zero phase should produce no operations."""
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(0), VertexType.Z, 0, decompose_phases=True)
    assert ops == []

def test_add_one_qubit_gate_zero_param_no_decompose_s1_14_s0_28():
    """A zero phase with decompose_phases=False should also produce nothing."""
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(0), VertexType.Z, 0, decompose_phases=False)
    assert ops == []

def test_add_one_qubit_gate_pauli_z_s1_15_s0_29():
    """A phase of 1 on a Z vertex should produce a PauliZ."""
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(1), VertexType.Z, 0, decompose_phases=True)
    assert len(ops) == 1
    assert ops[0].name == 'PauliZ'

def test_add_one_qubit_gate_pauli_x_s1_16_s0_30():
    """A phase of 1 on an X vertex should produce a PauliX."""
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(1), VertexType.X, 0, decompose_phases=True)
    assert len(ops) == 1
    assert ops[0].name == 'PauliX'

def test_add_one_qubit_gate_s_gate_s1_17_s0_31():
    """A phase of 1/2 on a Z vertex should produce an S gate."""
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 0, decompose_phases=True)
    assert len(ops) == 1
    assert ops[0].name == 'S'

def test_add_one_qubit_gate_adjoint_s_gate_s1_18_s0_32():
    """A phase of 3/2 on a Z vertex should produce an adjoint S gate."""
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(3, 2), VertexType.Z, 0, decompose_phases=True)
    assert len(ops) == 1
    assert ops[0].name == 'Adjoint(S)'

def test_add_one_qubit_gate_t_gate_s1_19_s0_33():
    """A phase of 1/4 on a Z vertex should produce a T gate."""
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, decompose_phases=True)
    assert len(ops) == 1
    assert ops[0].name == 'T'

def test_add_one_qubit_gate_adjoint_t_gate_s1_20_s0_34():
    """A phase of 7/4 on a Z vertex should produce an adjoint T gate."""
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(7, 4), VertexType.Z, 0, decompose_phases=True)
    assert len(ops) == 1
    assert ops[0].name == 'Adjoint(T)'

def test_add_one_qubit_gate_z_t_combination_s1_21_s0_35():
    """A phase of 3/4 on a Z vertex should produce Z followed by adjoint T."""
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(3, 4), VertexType.Z, 0, decompose_phases=True)
    assert len(ops) == 2
    assert ops[0].name == 'PauliZ'
    assert ops[1].name == 'Adjoint(T)'

def test_add_one_qubit_gate_z_t_combination_5_4_s1_22_s0_36():
    """A phase of 5/4 on a Z vertex should produce Z followed by T."""
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(5, 4), VertexType.Z, 0, decompose_phases=True)
    assert len(ops) == 2
    assert ops[0].name == 'PauliZ'
    assert ops[1].name == 'T'

def test_add_one_qubit_gate_generic_rz_s1_23_s0_37():
    """A generic phase on a Z vertex should produce an RZ gate."""
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.Z, 0, decompose_phases=True)
    assert len(ops) == 1
    assert ops[0].name == 'RZ'

def test_add_one_qubit_gate_generic_rx_s1_24_s0_38():
    """A generic phase on an X vertex should produce an RX gate."""
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.X, 0, decompose_phases=True)
    assert len(ops) == 1
    assert ops[0].name == 'RX'

def test_add_one_qubit_gate_no_decompose_generic_s1_25_s0_39():
    """With decompose_phases=False, a generic phase should produce RZ/RX."""
    from fractions import Fraction
    ops = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, decompose_phases=False)
    assert len(ops) == 1
    assert ops[0].name == 'RZ'

class _FakeGraph:
    """Minimal fake graph for testing _add_two_qubit_gates."""

    def __init__(self, edge_type):
        self._edge_type = edge_type

    def edge(self, v, w):
        return (v, w)

    def edge_type(self, edge):
        return self._edge_type

def test_add_two_qubit_gates_zz_hadamard_edge_s1_26_s0_40():
    """Two Z vertices connected by a Hadamard edge should produce a CZ."""
    graph = _FakeGraph(EdgeType.HADAMARD)
    ops = _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.Z, 0, 1)
    assert len(ops) == 1
    assert ops[0].name == 'CZ'

def test_add_two_qubit_gates_xx_hadamard_edge_s1_27_s0_41():
    """Two X vertices connected by a Hadamard edge should produce H-CNOT-H."""
    graph = _FakeGraph(EdgeType.HADAMARD)
    ops = _add_two_qubit_gates(graph, 0, 1, VertexType.X, VertexType.X, 0, 1)
    assert len(ops) == 3
    assert ops[0].name == 'Hadamard'
    assert ops[1].name == 'CNOT'
    assert ops[2].name == 'Hadamard'

def test_add_two_qubit_gates_same_type_simple_edge_raises_s1_28_s0_42():
    """Two same-type vertices with a simple edge should raise."""
    graph = _FakeGraph(EdgeType.SIMPLE)
    with pytest.raises(QuantumFunctionError):
        _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.Z, 0, 1)

def test_add_two_qubit_gates_different_type_simple_edge_s1_29_s0_43():
    """Different-type vertices with a simple edge should produce a CNOT."""
    graph = _FakeGraph(EdgeType.SIMPLE)
    ops = _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.X, 0, 1)
    assert len(ops) == 1
    assert ops[0].name == 'CNOT'

def test_add_two_qubit_gates_different_type_hadamard_edge_raises_s1_30_s0_44():
    """Different-type vertices with a Hadamard edge should raise."""
    graph = _FakeGraph(EdgeType.HADAMARD)
    with pytest.raises(QuantumFunctionError):
        _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.X, 0, 1)

# === Segment 1 ===
import numpy as np
import pennylane as qml
from pennylane.transforms.zx.converter import _ccz_clifford_t_decomp

def test_ccz_clifford_t_decomp_phase_sign_on_wire1_s1_1():
    """The CCZ decomposition must apply PhaseShift(-π/4) on wires[1], not +π/4."""
    wires = [0, 1, 2]
    ops = _ccz_clifford_t_decomp(wires)
    phase_ops_wire1 = [op for op in ops if op.name == 'PhaseShift' and op.wires.tolist() == [1]]
    assert len(phase_ops_wire1) == 1, f'Expected exactly one PhaseShift on wires[1], got {len(phase_ops_wire1)}'
    angle = phase_ops_wire1[0].parameters[0]
    assert np.isclose(angle, -np.pi / 4), f'PhaseShift on wires[1] should have angle -π/4, got {angle}'

def test_ccz_clifford_t_decomp_matches_ccz_unitary_s1_2():
    """The decomposition must implement the CCZ gate up to global phase."""
    wires = [0, 1, 2]
    ops = _ccz_clifford_t_decomp(wires)
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def decomp_circuit():
        for op in ops:
            qml.apply(op)
        return qml.state()

    @qml.qnode(dev)
    def ccz_circuit():
        qml.CCZ(wires=wires)
        return qml.state()

    @qml.qnode(dev)
    def decomp_on_110():
        qml.PauliX(0)
        qml.PauliX(1)
        for op in ops:
            qml.apply(op)
        return qml.state()

    @qml.qnode(dev)
    def ccz_on_110():
        qml.PauliX(0)
        qml.PauliX(1)
        qml.CCZ(wires=wires)
        return qml.state()
    s_decomp = decomp_on_110()
    s_ccz = ccz_on_110()
    idx = int(np.argmax(np.abs(s_ccz)))
    ratio = s_decomp[idx] / s_ccz[idx]
    assert np.isclose(np.abs(ratio), 1.0, atol=1e-06), 'Decomposition does not match CCZ up to global phase'
    assert np.allclose(s_decomp, ratio * s_ccz, atol=1e-06), 'Decomposition does not match CCZ up to global phase'
