"""Deterministic pytest suite for ``pennylane.transforms.zx.converter``.

The suite imports every symbol from the *installed* package
(``pennylane.transforms.zx.converter``), never from ``target_source_readonly``.

PyZX is an optional dependency.  When it is missing, ``to_zx`` must raise a
``ModuleNotFoundError`` with a helpful message; the graph -> tape direction
(``from_zx``) and all helpers are pure-Python and are exercised with a small
in-memory stand-in graph.
"""

from __future__ import annotations

import importlib.util
from fractions import Fraction

import numpy as np
import pytest

import pennylane as qp
from pennylane.exceptions import QuantumFunctionError
from pennylane.tape import QuantumScript

from pennylane.transforms.zx import converter
from pennylane.transforms.zx.converter import (
    EdgeType,
    VertexType,
    _add_one_qubit_gate,
    _add_operations_to_graph,
    _add_two_qubit_gates,
    _ccz_clifford_t_decomp,
    _toffoli_clifford_t_decomp,
    from_zx,
    to_zx,
)

HAS_PYZX = importlib.util.find_spec("pyzx") is not None
requires_pyzx = pytest.mark.skipif(not HAS_PYZX, reason="pyzx is not installed")
requires_no_pyzx = pytest.mark.skipif(HAS_PYZX, reason="pyzx is installed")


# ---------------------------------------------------------------------------
# A minimal stand-in for a PyZX ``Graph`` implementing only the methods
# ``from_zx`` touches.  Keeping it local makes the tests self-contained.
# ---------------------------------------------------------------------------
class MockGraph:
    """Tiny circuit-like graph used to drive ``from_zx``."""

    def __init__(self):
        self._qubits = {}
        self._rows = {}
        self._types = {}
        self._phases = {}
        self._edges = {}
        self._inputs = set()

    def add_vertex(self, vtype, qubit, row, phase=0, is_input=False):
        vertex = len(self._qubits)
        self._qubits[vertex] = qubit
        self._rows[vertex] = row
        self._types[vertex] = vtype
        self._phases[vertex] = Fraction(phase)
        if is_input:
            self._inputs.add(vertex)
        return vertex

    def add_edge(self, a, b, edge_type=EdgeType.SIMPLE):
        self._edges[frozenset((a, b))] = edge_type

    # -- graph API used by from_zx -------------------------------------
    def qubits(self):
        return dict(self._qubits)

    def rows(self):
        return dict(self._rows)

    def types(self):
        return dict(self._types)

    def phases(self):
        return dict(self._phases)

    def inputs(self):
        return tuple(sorted(self._inputs))

    def vertices(self):
        return list(self._qubits)

    def row(self, vertex):
        return self._rows[vertex]

    def neighbors(self, vertex):
        return [next(iter(e - {vertex})) for e in self._edges if vertex in e]

    def edge(self, a, b):
        return frozenset((a, b))

    def edge_type(self, edge):
        return self._edges[edge]


def _linear_graph(z_type, phase, edge_type=EdgeType.SIMPLE, qubit=0):
    """Input boundary -> single gate vertex -> output boundary on one qubit."""
    graph = MockGraph()
    inp = graph.add_vertex(VertexType.BOUNDARY, qubit, 0, is_input=True)
    inner = graph.add_vertex(z_type, qubit, 1, phase=phase)
    out = graph.add_vertex(VertexType.BOUNDARY, qubit, 2)
    graph.add_edge(inp, inner, edge_type)
    graph.add_edge(inner, out, EdgeType.SIMPLE)
    return graph


# ---------------------------------------------------------------------------
# VertexType / EdgeType constants
# ---------------------------------------------------------------------------
class TestGraphConstants:
    def test_vertex_type_values(self):
        assert VertexType.BOUNDARY == 0
        assert VertexType.Z == 1
        assert VertexType.X == 2
        assert VertexType.H_BOX == 3

    def test_edge_type_values(self):
        assert EdgeType.SIMPLE == 1
        assert EdgeType.HADAMARD == 2

    def test_constants_are_distinct(self):
        vertex_values = [VertexType.BOUNDARY, VertexType.Z, VertexType.X, VertexType.H_BOX]
        edge_values = [EdgeType.SIMPLE, EdgeType.HADAMARD]
        assert len(set(vertex_values)) == len(vertex_values)
        assert len(set(edge_values)) == len(edge_values)


# ---------------------------------------------------------------------------
# Explicit Toffoli / CCZ Clifford+T decompositions
# ---------------------------------------------------------------------------
TOFFOLI_NAMES = [
    "Hadamard", "CNOT", "PhaseShift", "CNOT", "T", "CNOT", "PhaseShift",
    "CNOT", "T", "T", "CNOT", "Hadamard", "T", "PhaseShift", "CNOT",
]
CCZ_NAMES = [
    "CNOT", "PhaseShift", "CNOT", "T", "CNOT", "PhaseShift", "CNOT",
    "T", "T", "CNOT", "Hadamard", "T", "PhaseShift", "CNOT", "Hadamard",
]


class TestCliffordTDecompositions:
    def test_toffoli_names_and_order(self):
        ops = _toffoli_clifford_t_decomp([0, 1, 2])
        assert [op.name for op in ops] == TOFFOLI_NAMES

    def test_ccz_names_and_order(self):
        ops = _ccz_clifford_t_decomp([0, 1, 2])
        assert [op.name for op in ops] == CCZ_NAMES

    def test_toffoli_has_no_adjoint_and_uses_phaseshift(self):
        ops = _toffoli_clifford_t_decomp([0, 1, 2])
        # Adjoint(T) is replaced by PhaseShift(-pi/4)
        assert not any(op.name == "Adjoint(T)" for op in ops)
        phaseshifts = [op for op in ops if op.name == "PhaseShift"]
        assert len(phaseshifts) == 3
        for op in phaseshifts:
            assert op.parameters[0] == pytest.approx(-np.pi / 4)

    def test_ccz_has_no_adjoint_and_uses_phaseshift(self):
        ops = _ccz_clifford_t_decomp([0, 1, 2])
        assert not any(op.name == "Adjoint(T)" for op in ops)
        phaseshifts = [op for op in ops if op.name == "PhaseShift"]
        assert len(phaseshifts) == 3
        for op in phaseshifts:
            assert op.parameters[0] == pytest.approx(-np.pi / 4)

    @pytest.mark.parametrize("wires", [[0, 1, 2], [2, 0, 3], ["a", "b", "c"]])
    def test_toffoli_wires_are_respected(self, wires):
        ops = _toffoli_clifford_t_decomp(wires)
        for op in ops:
            assert all(w in wires for w in op.wires)

    @pytest.mark.parametrize("wires", [[0, 1, 2], [5, 4, 3], ["x", "y", "z"]])
    def test_ccz_wires_are_respected(self, wires):
        ops = _ccz_clifford_t_decomp(wires)
        for op in ops:
            assert all(w in wires for w in op.wires)

    def test_toffoli_matches_pennyland_toffoli(self):
        ops = _toffoli_clifford_t_decomp([0, 1, 2])
        got = qp.matrix(QuantumScript(ops), wire_order=[0, 1, 2])
        expected = qp.matrix(qp.Toffoli(wires=[0, 1, 2]))
        assert np.allclose(got, expected)

    def test_ccz_matches_pennyland_ccz(self):
        ops = _ccz_clifford_t_decomp([0, 1, 2])
        got = qp.matrix(QuantumScript(ops), wire_order=[0, 1, 2])
        expected = qp.matrix(qp.CCZ(wires=[0, 1, 2]))
        assert np.allclose(got, expected)

    def test_toffoli_matches_pennyland_toffoli_permuted_wires(self):
        wires = [2, 0, 1]
        ops = _toffoli_clifford_t_decomp(wires)
        got = qp.matrix(QuantumScript(ops), wire_order=wires)
        expected = qp.matrix(qp.Toffoli(wires=wires), wire_order=wires)
        assert np.allclose(got, expected)

    def test_ccz_matches_pennyland_ccz_permuted_wires(self):
        wires = [1, 3, 0]
        ops = _ccz_clifford_t_decomp(wires)
        got = qp.matrix(QuantumScript(ops), wire_order=wires)
        expected = qp.matrix(qp.CCZ(wires=wires), wire_order=wires)
        assert np.allclose(got, expected)

    def test_toffoli_wire_index_mapping_is_exact(self):
        wires = [10, 11, 12]
        ops = _toffoli_clifford_t_decomp(wires)
        assert ops[0].wires == qp.wires.Wires(12)  # Hadamard(wires[2])
        assert ops[1].wires == qp.wires.Wires([11, 12])  # CNOT(wires[1], wires[2])
        assert ops[2].wires == qp.wires.Wires(12)  # PhaseShift(wires[2])
        assert ops[3].wires == qp.wires.Wires([10, 12])  # CNOT(wires[0], wires[2])
        assert ops[10].wires == qp.wires.Wires([10, 11])  # CNOT(wires[0], wires[1])
        assert ops[13].wires == qp.wires.Wires(11)  # PhaseShift(wires[1])
        assert ops[14].wires == qp.wires.Wires([10, 11])  # CNOT(wires[0], wires[1])

    def test_ccz_wire_index_mapping_is_exact(self):
        wires = [10, 11, 12]
        ops = _ccz_clifford_t_decomp(wires)
        assert ops[0].wires == qp.wires.Wires([11, 12])  # CNOT(wires[1], wires[2])
        assert ops[1].wires == qp.wires.Wires(12)  # PhaseShift(wires[2])
        assert ops[2].wires == qp.wires.Wires([10, 12])  # CNOT(wires[0], wires[2])
        assert ops[9].wires == qp.wires.Wires([10, 11])  # CNOT(wires[0], wires[1])
        assert ops[10].wires == qp.wires.Wires(12)  # Hadamard(wires[2])
        assert ops[12].wires == qp.wires.Wires(11)  # PhaseShift(wires[1])
        assert ops[14].wires == qp.wires.Wires(12)  # Hadamard(wires[2])


# ---------------------------------------------------------------------------
# _add_one_qubit_gate
# ---------------------------------------------------------------------------
class TestAddOneQubitGate:
    def test_phase_zero_adds_nothing(self):
        assert _add_one_qubit_gate(Fraction(0), VertexType.Z, 0, True) == []
        assert _add_one_qubit_gate(Fraction(0), VertexType.X, 0, False) == []

    def test_z_half_phase_is_s(self):
        (op,) = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 3, True)
        assert op.name == "S"
        assert op.wires == qp.wires.Wires(3)

    def test_z_three_halves_phase_is_adjoint_s(self):
        (op,) = _add_one_qubit_gate(Fraction(3, 2), VertexType.Z, 1, True)
        assert op.name == "Adjoint(S)"

    def test_z_quarter_phase_is_t(self):
        (op,) = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, True)
        assert op.name == "T"

    def test_z_seven_quarter_phase_is_adjoint_t(self):
        (op,) = _add_one_qubit_gate(Fraction(7, 4), VertexType.Z, 0, True)
        assert op.name == "Adjoint(T)"

    def test_z_three_quarter_phase_is_z_then_adjoint_t(self):
        ops = _add_one_qubit_gate(Fraction(3, 4), VertexType.Z, 2, True)
        assert [op.name for op in ops] == ["PauliZ", "Adjoint(T)"]

    def test_z_five_quarter_phase_is_z_then_t(self):
        ops = _add_one_qubit_gate(Fraction(5, 4), VertexType.Z, 2, True)
        assert [op.name for op in ops] == ["PauliZ", "T"]

    @pytest.mark.parametrize(
        "vtype,expected", [(VertexType.Z, "PauliZ"), (VertexType.X, "PauliX"),
                           (VertexType.H_BOX, "PauliX")]
    )
    def test_unit_phase_is_pauli(self, vtype, expected):
        (op,) = _add_one_qubit_gate(Fraction(1), vtype, 0, True)
        assert op.name == expected

    def test_generic_z_phase_is_rz(self):
        (op,) = _add_one_qubit_gate(Fraction(1, 3), VertexType.Z, 4, True)
        assert op.name == "RZ"
        assert op.parameters[0] == pytest.approx(np.pi / 3)
        assert op.wires == qp.wires.Wires(4)

    def test_generic_x_phase_is_rx(self):
        (op,) = _add_one_qubit_gate(Fraction(1, 3), VertexType.X, 4, True)
        assert op.name == "RX"
        assert op.parameters[0] == pytest.approx(np.pi / 3)

    def test_x_half_phase_is_not_decomposed_to_s(self):
        (op,) = _add_one_qubit_gate(Fraction(1, 2), VertexType.X, 0, True)
        assert op.name == "RX"
        assert op.parameters[0] == pytest.approx(np.pi / 2)

    def test_unusual_quarter_phase_falls_back_to_rz(self):
        # Reduced fractions with denominator 4 and numerator outside {1,3,5,7}
        ops = _add_one_qubit_gate(Fraction(9, 4), VertexType.Z, 0, True)
        assert len(ops) == 1
        assert ops[0].name == "RZ"
        assert ops[0].parameters[0] == pytest.approx(9 * np.pi / 4)

    def test_negative_quarter_phase_falls_back_to_rz(self):
        ops = _add_one_qubit_gate(Fraction(-7, 4), VertexType.Z, 0, True)
        assert [op.name for op in ops] == ["RZ"]
        assert ops[0].parameters[0] == pytest.approx(-7 * np.pi / 4)

    def test_integer_phase_two_is_rz_2pi(self):
        (op,) = _add_one_qubit_gate(Fraction(2), VertexType.Z, 0, True)
        assert op.name == "RZ"
        assert op.parameters[0] == pytest.approx(2 * np.pi)

    @pytest.mark.parametrize("vtype,expected", [(VertexType.Z, "RZ"), (VertexType.X, "RX")])
    def test_no_decomposition_uses_raw_rotation(self, vtype, expected):
        (op,) = _add_one_qubit_gate(Fraction(1, 2), vtype, 1, False)
        assert op.name == expected
        assert op.parameters[0] == pytest.approx(np.pi / 2)

    def test_no_decomposition_zero_phase_adds_nothing(self):
        assert _add_one_qubit_gate(Fraction(0), VertexType.Z, 0, False) == []

    def test_no_decomposition_unit_phase_is_raw_rotation(self):
        # With decompose_phases=False the phase==1 special case is bypassed.
        (op,) = _add_one_qubit_gate(Fraction(1), VertexType.Z, 0, False)
        assert op.name == "RZ"
        assert op.parameters[0] == pytest.approx(np.pi)

    def test_generic_phase_uses_exact_fraction(self):
        (op,) = _add_one_qubit_gate(Fraction(1, 7), VertexType.Z, 5, True)
        assert op.parameters[0] == pytest.approx(np.pi / 7, rel=1e-12)

    def test_returned_operations_are_operator_instances(self):
        ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.X, 0, True)
        assert all(isinstance(op, qp.operation.Operator) for op in ops)


# ---------------------------------------------------------------------------
# _add_two_qubit_gates
# ---------------------------------------------------------------------------
def _pair_graph(edge_type, type_1, type_2):
    """Two vertices sharing a row (1), reusable for two-qubit gate tests."""
    graph = MockGraph()
    graph.add_vertex(type_1, 0, 1)
    graph.add_vertex(type_2, 1, 1)
    graph.add_edge(0, 1, edge_type)
    return graph, 0, 1


class TestAddTwoQubitGates:
    def test_same_z_hadamard_edge_is_cz(self):
        graph, v, n = _pair_graph(EdgeType.HADAMARD, VertexType.Z, VertexType.Z)
        ops = _add_two_qubit_gates(graph, v, n, VertexType.Z, VertexType.Z, 3, 5)
        assert len(ops) == 1
        assert ops[0].name == "CZ"
        # order is [qubit_2, qubit_1]
        assert ops[0].wires == qp.wires.Wires([5, 3])

    def test_same_x_hadamard_edge_is_h_cnot_h(self):
        graph, v, n = _pair_graph(EdgeType.HADAMARD, VertexType.X, VertexType.X)
        ops = _add_two_qubit_gates(graph, v, n, VertexType.X, VertexType.X, 0, 1)
        assert [op.name for op in ops] == ["Hadamard", "CNOT", "Hadamard"]
        assert ops[0].wires == qp.wires.Wires(1)
        assert ops[1].wires == qp.wires.Wires([1, 0])
        assert ops[2].wires == qp.wires.Wires(1)

    def test_same_h_box_hadamard_edge_behaves_like_x(self):
        graph, v, n = _pair_graph(EdgeType.HADAMARD, VertexType.H_BOX, VertexType.H_BOX)
        ops = _add_two_qubit_gates(graph, v, n, VertexType.H_BOX, VertexType.H_BOX, 0, 1)
        assert [op.name for op in ops] == ["Hadamard", "CNOT", "Hadamard"]

    def test_mixed_types_simple_edge_is_cnot(self):
        graph, v, n = _pair_graph(EdgeType.SIMPLE, VertexType.Z, VertexType.X)
        ops = _add_two_qubit_gates(graph, v, n, VertexType.Z, VertexType.X, 0, 1)
        assert len(ops) == 1
        assert ops[0].name == "CNOT"
        assert ops[0].wires == qp.wires.Wires([0, 1])

    def test_mixed_types_hadamard_edge_raises(self):
        graph, v, n = _pair_graph(EdgeType.HADAMARD, VertexType.Z, VertexType.X)
        with pytest.raises(QuantumFunctionError):
            _add_two_qubit_gates(graph, v, n, VertexType.Z, VertexType.X, 0, 1)

    def test_same_z_simple_edge_raises(self):
        graph, v, n = _pair_graph(EdgeType.SIMPLE, VertexType.Z, VertexType.Z)
        with pytest.raises(QuantumFunctionError):
            _add_two_qubit_gates(graph, v, n, VertexType.Z, VertexType.Z, 0, 1)

    def test_same_x_simple_edge_raises(self):
        graph, v, n = _pair_graph(EdgeType.SIMPLE, VertexType.X, VertexType.X)
        with pytest.raises(QuantumFunctionError):
            _add_two_qubit_gates(graph, v, n, VertexType.X, VertexType.X, 0, 1)

    def test_reversed_mixed_types_simple_edge_is_cnot(self):
        graph, v, n = _pair_graph(EdgeType.SIMPLE, VertexType.X, VertexType.Z)
        ops = _add_two_qubit_gates(graph, v, n, VertexType.X, VertexType.Z, 4, 7)
        assert [op.name for op in ops] == ["CNOT"]
        assert ops[0].wires == qp.wires.Wires([4, 7])

    def test_h_box_and_z_simple_edge_is_cnot(self):
        graph, v, n = _pair_graph(EdgeType.SIMPLE, VertexType.H_BOX, VertexType.Z)
        ops = _add_two_qubit_gates(graph, v, n, VertexType.H_BOX, VertexType.Z, 0, 2)
        assert [op.name for op in ops] == ["CNOT"]

    def test_h_box_and_z_hadamard_edge_raises(self):
        graph, v, n = _pair_graph(EdgeType.HADAMARD, VertexType.H_BOX, VertexType.Z)
        with pytest.raises(QuantumFunctionError):
            _add_two_qubit_gates(graph, v, n, VertexType.H_BOX, VertexType.Z, 0, 2)

    def test_error_messages_are_descriptive(self):
        graph, v, n = _pair_graph(EdgeType.SIMPLE, VertexType.Z, VertexType.Z)
        with pytest.raises(QuantumFunctionError, match="simple edge"):
            _add_two_qubit_gates(graph, v, n, VertexType.Z, VertexType.Z, 0, 1)

        graph, v, n = _pair_graph(EdgeType.HADAMARD, VertexType.Z, VertexType.X)
        with pytest.raises(QuantumFunctionError, match="Hadamard edge"):
            _add_two_qubit_gates(graph, v, n, VertexType.Z, VertexType.X, 0, 1)


# ---------------------------------------------------------------------------
# _add_operations_to_graph
# ---------------------------------------------------------------------------
class _RecorderGate:
    """Stand-in for a PyZX gate class recording constructor args."""

    def __init__(self, *args):
        self.args = args
        self.to_graph_calls = []

    def to_graph(self, graph, q_mapper, c_mapper):
        self.to_graph_calls.append((graph, q_mapper, c_mapper))


class TestAddOperationsToGraph:
    def test_unsupported_gate_raises(self):
        tape = QuantumScript([qp.Hadamard(0)])
        with pytest.raises(QuantumFunctionError):
            _add_operations_to_graph(tape, MockGraph(), {}, None, None)

    def test_supported_gate_receives_wires_and_fraction_parameters(self):
        recorder = {}
        gate_types = {"RZ": lambda *a: recorder.setdefault("gate", _RecorderGate(*a))}
        tape = QuantumScript([qp.RZ(np.pi / 2, wires=0)])
        graph = MockGraph()
        _add_operations_to_graph(tape, graph, gate_types, "qm", "cm")
        assert recorder["gate"].args == (0, Fraction(1, 2))
        assert recorder["gate"].to_graph_calls == [(graph, "qm", "cm")]

    def test_multiple_wires_and_parameter_conversion(self):
        seen = []
        gate_types = {"CRX": lambda *a: seen.append(a) or _RecorderGate(*a)}
        tape = QuantumScript([qp.CRX(2 * np.pi / 3, wires=[1, 0])])
        _add_operations_to_graph(tape, MockGraph(), gate_types, None, None)
        wire_args = seen[0][:2]
        assert tuple(wire_args) == (1, 0)
        assert seen[0][2] == Fraction(2, 3)

    def test_operation_without_parameters(self):
        seen = []
        gate_types = {"CNOT": lambda *a: seen.append(a) or _RecorderGate(*a)}
        tape = QuantumScript([qp.CNOT(wires=[0, 1])])
        _add_operations_to_graph(tape, MockGraph(), gate_types, None, None)
        assert seen[0] == (0, 1)

    def test_empty_tape_is_a_no_op(self):
        graph = MockGraph()
        _add_operations_to_graph(QuantumScript([]), graph, {}, None, None)


# ---------------------------------------------------------------------------
# from_zx
# ---------------------------------------------------------------------------
class TestFromZX:
    def test_returns_quantum_script(self):
        tape = from_zx(_linear_graph(VertexType.Z, Fraction(0)))
        assert isinstance(tape, QuantumScript)

    def test_empty_graph_returns_empty_tape(self):
        graph = MockGraph()
        graph.add_vertex(VertexType.BOUNDARY, 0, 0, is_input=True)
        tape = from_zx(graph)
        assert tape.operations == []
        assert tape.measurements == []

    def test_z_spider_with_half_phase_is_s(self):
        tape = from_zx(_linear_graph(VertexType.Z, Fraction(1, 2)))
        assert [op.name for op in tape.operations] == ["S"]

    def test_z_spider_quarter_phase_is_t(self):
        tape = from_zx(_linear_graph(VertexType.Z, Fraction(1, 4)))
        assert [op.name for op in tape.operations] == ["T"]

    def test_x_spider_quarter_phase_is_rx(self):
        tape = from_zx(_linear_graph(VertexType.X, Fraction(1, 4)))
        assert [op.name for op in tape.operations] == ["RX"]

    def test_decompose_phases_false_gives_rz(self):
        tape = from_zx(_linear_graph(VertexType.Z, Fraction(1, 2)), decompose_phases=False)
        (op,) = tape.operations
        assert op.name == "RZ"
        assert op.parameters[0] == pytest.approx(np.pi / 2)

    def test_decompose_phases_false_gives_rx_for_x_spider(self):
        tape = from_zx(_linear_graph(VertexType.X, Fraction(1, 4)), decompose_phases=False)
        (op,) = tape.operations
        assert op.name == "RX"
        assert op.parameters[0] == pytest.approx(np.pi / 4)

    def test_boundary_vertices_contribute_no_gates(self):
        graph = MockGraph()
        inp = graph.add_vertex(VertexType.BOUNDARY, 0, 0, is_input=True)
        out = graph.add_vertex(VertexType.BOUNDARY, 0, 1)
        graph.add_edge(inp, out, EdgeType.SIMPLE)
        assert from_zx(graph).operations == []

    def test_hadamard_edge_adds_hadamard(self):
        tape = from_zx(_linear_graph(VertexType.Z, Fraction(0), EdgeType.HADAMARD))
        assert [op.name for op in tape.operations] == ["Hadamard"]

    def test_hadamard_edge_combined_with_gate(self):
        tape = from_zx(_linear_graph(VertexType.Z, Fraction(1, 4), EdgeType.HADAMARD))
        assert [op.name for op in tape.operations] == ["Hadamard", "T"]

    def test_multiple_parents_raises(self):
        graph = MockGraph()
        p1 = graph.add_vertex(VertexType.BOUNDARY, 0, 0, is_input=True)
        p2 = graph.add_vertex(VertexType.Z, 0, 1)
        target = graph.add_vertex(VertexType.BOUNDARY, 0, 2)
        graph.add_edge(p1, p2)
        graph.add_edge(p1, target)
        graph.add_edge(p2, target)
        with pytest.raises(QuantumFunctionError, match="multiple parents"):
            from_zx(graph)

    def test_cross_qubit_connection_raises(self):
        graph = MockGraph()
        p1 = graph.add_vertex(VertexType.BOUNDARY, 0, 0, is_input=True)
        mid = graph.add_vertex(VertexType.Z, 0, 1)
        cross = graph.add_vertex(VertexType.BOUNDARY, 1, 2)
        graph.add_edge(p1, mid)
        graph.add_edge(mid, cross)
        with pytest.raises(QuantumFunctionError, match="Cross qubit"):
            from_zx(graph)

    def _two_qubit_row_graph(self, type_1, type_2, edge_type):
        graph = MockGraph()
        in0 = graph.add_vertex(VertexType.BOUNDARY, 0, 0, is_input=True)
        in1 = graph.add_vertex(VertexType.BOUNDARY, 1, 0, is_input=True)
        v1 = graph.add_vertex(type_1, 0, 1)
        v2 = graph.add_vertex(type_2, 1, 1)
        out0 = graph.add_vertex(VertexType.BOUNDARY, 0, 2)
        out1 = graph.add_vertex(VertexType.BOUNDARY, 1, 2)
        graph.add_edge(in0, v1, EdgeType.SIMPLE)
        graph.add_edge(in1, v2, EdgeType.SIMPLE)
        graph.add_edge(v1, v2, edge_type)
        graph.add_edge(v1, out0)
        graph.add_edge(v2, out1)
        return graph

    def test_same_z_row_hadamard_edge_gives_cz(self):
        graph = self._two_qubit_row_graph(VertexType.Z, VertexType.Z, EdgeType.HADAMARD)
        tape = from_zx(graph)
        # exactly one two-qubit gate, emitted from the higher-index vertex
        assert [op.name for op in tape.operations] == ["CZ"]
        assert tape.operations[0].wires == qp.wires.Wires([0, 1])

    def test_mixed_row_simple_edge_gives_cnot(self):
        graph = self._two_qubit_row_graph(VertexType.Z, VertexType.X, EdgeType.SIMPLE)
        tape = from_zx(graph)
        # exactly one CNOT for the pair, ordered [qubit_1, qubit_2] = [1, 0]
        assert [op.name for op in tape.operations] == ["CNOT"]
        assert tape.operations[0].wires == qp.wires.Wires([1, 0])

    def test_same_x_row_hadamard_edge_gives_three_gates(self):
        graph = self._two_qubit_row_graph(VertexType.X, VertexType.X, EdgeType.HADAMARD)
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["Hadamard", "CNOT", "Hadamard"]

    def test_same_z_row_simple_edge_raises(self):
        graph = self._two_qubit_row_graph(VertexType.Z, VertexType.Z, EdgeType.SIMPLE)
        with pytest.raises(QuantumFunctionError):
            from_zx(graph)

    def test_mixed_row_hadamard_edge_raises(self):
        graph = self._two_qubit_row_graph(VertexType.Z, VertexType.X, EdgeType.HADAMARD)
        with pytest.raises(QuantumFunctionError):
            from_zx(graph)

    def test_full_chain_decomposed_operations(self):
        graph = MockGraph()
        inp = graph.add_vertex(VertexType.BOUNDARY, 0, 0, is_input=True)
        t_vertex = graph.add_vertex(VertexType.Z, 0, 1, phase=Fraction(1, 4))
        s_vertex = graph.add_vertex(VertexType.Z, 0, 2, phase=Fraction(1, 2))
        out = graph.add_vertex(VertexType.BOUNDARY, 0, 3)
        graph.add_edge(inp, t_vertex)
        graph.add_edge(t_vertex, s_vertex)
        graph.add_edge(s_vertex, out)
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["T", "S"]

    def test_generic_phases_along_chain_are_scaled_by_pi(self):
        graph = MockGraph()
        inp = graph.add_vertex(VertexType.BOUNDARY, 0, 0, is_input=True)
        a = graph.add_vertex(VertexType.Z, 0, 1, phase=Fraction(1, 3))
        b = graph.add_vertex(VertexType.X, 0, 2, phase=Fraction(2, 5))
        out = graph.add_vertex(VertexType.BOUNDARY, 0, 3)
        graph.add_edge(inp, a)
        graph.add_edge(a, b)
        graph.add_edge(b, out)
        tape = from_zx(graph, decompose_phases=False)
        assert [op.name for op in tape.operations] == ["RZ", "RX"]
        assert tape.operations[0].parameters[0] == pytest.approx(np.pi / 3)
        assert tape.operations[1].parameters[0] == pytest.approx(2 * np.pi / 5)

    def test_result_has_no_measurements(self):
        tape = from_zx(_linear_graph(VertexType.Z, Fraction(1, 4)))
        assert tape.measurements == []

    def test_string_wire_labels_are_preserved(self):
        graph = MockGraph()
        inp = graph.add_vertex(VertexType.BOUNDARY, "ancilla", 0, is_input=True)
        inner = graph.add_vertex(VertexType.Z, "ancilla", 1, phase=Fraction(1, 2))
        out = graph.add_vertex(VertexType.BOUNDARY, "ancilla", 2)
        graph.add_edge(inp, inner)
        graph.add_edge(inner, out)
        tape = from_zx(graph)
        assert tape.operations[0].wires == qp.wires.Wires("ancilla")

    def test_input_vertex_is_excluded_from_gate_rows(self):
        # A non-boundary vertex sitting on the input row would be processed,
        # but the input itself must never be.
        graph = MockGraph()
        graph.add_vertex(VertexType.BOUNDARY, 0, 0, phase=Fraction(1, 2), is_input=True)
        tape = from_zx(graph)
        assert tape.operations == []

    def test_two_disjoint_qubit_chains_are_independent(self):
        graph = MockGraph()
        in0 = graph.add_vertex(VertexType.BOUNDARY, 0, 0, is_input=True)
        in1 = graph.add_vertex(VertexType.BOUNDARY, 1, 0, is_input=True)
        v0 = graph.add_vertex(VertexType.Z, 0, 1, phase=Fraction(1, 4))
        v1 = graph.add_vertex(VertexType.Z, 1, 1, phase=Fraction(1, 2))
        out0 = graph.add_vertex(VertexType.BOUNDARY, 0, 2)
        out1 = graph.add_vertex(VertexType.BOUNDARY, 1, 2)
        graph.add_edge(in0, v0)
        graph.add_edge(in1, v1)
        graph.add_edge(v0, out0)
        graph.add_edge(v1, out1)
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["T", "S"]
        assert [op.wires for op in tape.operations] == [
            qp.wires.Wires(0),
            qp.wires.Wires(1),
        ]


# ---------------------------------------------------------------------------
# _needs_pyzx wrapper metadata
# ---------------------------------------------------------------------------
class TestNeedsPyzxWrapper:
    def test_wrapper_preserves_metadata(self):
        # The wrapper is applied directly to the undecorated to_zx body; the
        # module-level ``_needs_pyzx`` symbol must be importable and callable.
        assert callable(converter._needs_pyzx)

    def test_to_zx_is_registered_for_operators(self):
        # Dispatch for a single Operator is handled by the registered
        # ``_op_to_zx`` overload, which is reachable without pyzx (it raises).
        with pytest.raises(ModuleNotFoundError):
            to_zx(qp.Hadamard(wires=0))


# ---------------------------------------------------------------------------
# to_zx / optional pyzx dependency
# ---------------------------------------------------------------------------
class TestToZXWithoutPyZX:
    @requires_no_pyzx
    def test_tape_raises_module_not_found(self):
        tape = QuantumScript([qp.RZ(0.1, wires=0)])
        with pytest.raises(ModuleNotFoundError, match="pyzx"):
            to_zx(tape)

    @requires_no_pyzx
    def test_operator_raises_module_not_found(self):
        with pytest.raises(ModuleNotFoundError, match="pyzx"):
            to_zx(qp.RZ(0.1, wires=0))

    @requires_no_pyzx
    def test_internal_op_dispatch_raises_module_not_found(self):
        with pytest.raises(ModuleNotFoundError, match="pyzx"):
            converter._op_to_zx(qp.RZ(0.1, wires=0))

    @requires_no_pyzx
    def test_qnode_raises_module_not_found(self):
        dev = qp.device("default.qubit", wires=1)

        @to_zx
        @qp.qnode(dev)
        def circuit():
            qp.RZ(0.1, wires=0)
            return qp.expval(qp.Z(0))

        with pytest.raises(ModuleNotFoundError, match="pyzx"):
            circuit()

    def test_error_message_mentions_installation(self):
        if HAS_PYZX:
            pytest.skip("pyzx installed")
        with pytest.raises(ModuleNotFoundError) as excinfo:
            to_zx(QuantumScript([qp.RZ(0.1, wires=0)]))
        assert "pip install pyzx" in str(excinfo.value)

    @requires_no_pyzx
    def test_expand_measurements_keyword_still_raises(self):
        tape = QuantumScript([qp.RZ(0.1, wires=0)], [qp.expval(qp.Z(0))])
        with pytest.raises(ModuleNotFoundError, match="pyzx"):
            to_zx(tape, expand_measurements=True)

    @requires_no_pyzx
    def test_quantum_function_raises_when_applied(self):
        def circuit():
            qp.RZ(0.1, wires=0)
            return qp.expval(qp.Z(0))

        # Decorating a plain function is lazy: the error surfaces on execution.
        transformed = to_zx(circuit)
        assert callable(transformed)
        with pytest.raises(ModuleNotFoundError, match="pyzx"):
            transformed()


class TestToZXWithPyZX:
    @requires_pyzx
    def test_simple_tape_to_graph(self):
        import pyzx

        tape = QuantumScript([qp.RZ(np.pi / 2, wires=0), qp.CNOT(wires=[0, 1])])
        graph = to_zx(tape)
        assert isinstance(graph, pyzx.Graph)
        # two input boundaries plus at least the two operation vertices
        assert graph.num_vertices() >= 4

    @requires_pyzx
    def test_toffoli_is_expanded_into_clifford_t_gates(self):
        import pyzx

        tape = QuantumScript([qp.Toffoli(wires=[0, 1, 2])])
        graph = to_zx(tape)
        assert isinstance(graph, pyzx.Graph)
        # the expansion introduces several T gates (not a single black box)
        assert pyzx.tcount(graph) >= 4

    @requires_pyzx
    def test_round_trip_returns_quantum_script(self):
        tape = QuantumScript([qp.Hadamard(wires=0), qp.CNOT(wires=[0, 1])])
        graph = to_zx(tape)
        back = from_zx(graph)
        assert isinstance(back, QuantumScript)
        assert len(back.operations) >= 2
