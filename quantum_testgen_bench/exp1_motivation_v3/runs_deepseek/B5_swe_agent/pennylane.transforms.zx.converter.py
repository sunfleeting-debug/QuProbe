"""Deterministic pytest unit tests for pennylane.transforms.zx.converter.

The ``pyzx`` external package is not installed in this environment, so the
``to_zx`` transform (which is guarded by ``_needs_pyzx``) is tested for its
error behaviour, while the pure-Python helpers and the graph->tape conversion
logic are tested directly.
"""

from fractions import Fraction

import numpy as np
import pytest

import pennylane as qp
from pennylane.exceptions import QuantumFunctionError
from pennylane.operation import Operator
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


# ---------------------------------------------------------------------------
# VertexType / EdgeType constants
# ---------------------------------------------------------------------------
class TestTypeConstants:
    def test_vertex_type_values(self):
        assert VertexType.BOUNDARY == 0
        assert VertexType.Z == 1
        assert VertexType.X == 2
        assert VertexType.H_BOX == 3

    def test_edge_type_values(self):
        assert EdgeType.SIMPLE == 1
        assert EdgeType.HADAMARD == 2

    def test_vertex_types_distinct(self):
        vals = [VertexType.BOUNDARY, VertexType.Z, VertexType.X, VertexType.H_BOX]
        assert len(set(vals)) == len(vals)

    def test_edge_types_distinct(self):
        assert EdgeType.SIMPLE != EdgeType.HADAMARD


# ---------------------------------------------------------------------------
# Clifford+T decompositions
# ---------------------------------------------------------------------------
class TestCliffordTDecompositions:
    def test_toffoli_decomp_length_and_wires(self):
        wires = [0, 1, 2]
        ops = _toffoli_clifford_t_decomp(wires)
        assert len(ops) == 15
        for op in ops:
            assert isinstance(op, Operator)
            assert all(w in wires for w in op.wires)

    def test_toffoli_decomp_gate_names(self):
        ops = _toffoli_clifford_t_decomp([0, 1, 2])
        names = [op.name for op in ops]
        assert names == [
            "Hadamard",
            "CNOT",
            "PhaseShift",
            "CNOT",
            "T",
            "CNOT",
            "PhaseShift",
            "CNOT",
            "T",
            "T",
            "CNOT",
            "Hadamard",
            "T",
            "PhaseShift",
            "CNOT",
        ]

    def test_toffoli_decomp_phaseshift_values(self):
        ops = _toffoli_clifford_t_decomp([0, 1, 2])
        phases = [op for op in ops if op.name == "PhaseShift"]
        assert len(phases) == 3
        for op in phases:
            assert np.isclose(op.parameters[0], -np.pi / 4)

    def test_toffoli_decomp_no_adjoint(self):
        # Adjoint(T) is replaced by PhaseShift(-pi/4)
        ops = _toffoli_clifford_t_decomp([0, 1, 2])
        assert all(op.name != "Adjoint" for op in ops)

    def test_ccz_decomp_length_and_wires(self):
        wires = [0, 1, 2]
        ops = _ccz_clifford_t_decomp(wires)
        assert len(ops) == 15
        for op in ops:
            assert isinstance(op, Operator)
            assert all(w in wires for w in op.wires)

    def test_ccz_decomp_gate_names(self):
        ops = _ccz_clifford_t_decomp([0, 1, 2])
        names = [op.name for op in ops]
        assert names == [
            "CNOT",
            "PhaseShift",
            "CNOT",
            "T",
            "CNOT",
            "PhaseShift",
            "CNOT",
            "T",
            "T",
            "CNOT",
            "Hadamard",
            "T",
            "PhaseShift",
            "CNOT",
            "Hadamard",
        ]

    def test_ccz_decomp_phaseshift_values(self):
        ops = _ccz_clifford_t_decomp([0, 1, 2])
        phases = [op for op in ops if op.name == "PhaseShift"]
        assert len(phases) == 3
        for op in phases:
            assert np.isclose(op.parameters[0], -np.pi / 4)

    def test_decomps_respect_custom_wire_labels(self):
        ops = _toffoli_clifford_t_decomp(["a", "b", "c"])
        assert all(w in ("a", "b", "c") for op in ops for w in op.wires)
        ops = _ccz_clifford_t_decomp(["a", "b", "c"])
        assert all(w in ("a", "b", "c") for op in ops for w in op.wires)

    def test_toffoli_and_ccz_share_core(self):
        # The CCZ decomposition is the Toffoli one with the leading Hadamard
        # removed and a trailing Hadamard added.
        tof = _toffoli_clifford_t_decomp([0, 1, 2])
        ccz = _ccz_clifford_t_decomp([0, 1, 2])
        assert [o.name for o in ccz[:-1]] == [o.name for o in tof[1:]]
        assert ccz[-1].name == "Hadamard"


# ---------------------------------------------------------------------------
# _add_one_qubit_gate
# ---------------------------------------------------------------------------
class TestAddOneQubitGate:
    def test_zero_phase_returns_empty(self):
        assert _add_one_qubit_gate(Fraction(0), VertexType.Z, 0, True) == []
        assert _add_one_qubit_gate(Fraction(0), VertexType.X, 0, True) == []
        assert _add_one_qubit_gate(Fraction(0), VertexType.Z, 0, False) == []

    @pytest.mark.parametrize(
        "param,expected",
        [
            (Fraction(1, 2), "S"),
            (Fraction(3, 2), "Adjoint(S)"),
        ],
    )
    def test_z_half_denominator(self, param, expected):
        ops = _add_one_qubit_gate(param, VertexType.Z, 0, True)
        assert len(ops) == 1
        assert ops[0].name == expected
        assert ops[0].wires == qp.wires.Wires([0])

    @pytest.mark.parametrize(
        "param,expected",
        [
            (Fraction(1, 4), "T"),
            (Fraction(7, 4), "Adjoint(T)"),
        ],
    )
    def test_z_quarter_denominator_single(self, param, expected):
        ops = _add_one_qubit_gate(param, VertexType.Z, 0, True)
        assert len(ops) == 1
        assert ops[0].name == expected

    @pytest.mark.parametrize(
        "param,second",
        [
            (Fraction(3, 4), "Adjoint(T)"),
            (Fraction(5, 4), "T"),
        ],
    )
    def test_z_quarter_denominator_double(self, param, second):
        ops = _add_one_qubit_gate(param, VertexType.Z, 0, True)
        assert len(ops) == 2
        assert ops[0].name == "PauliZ"
        assert ops[1].name == second

    def test_param_one_z_gives_pauli_z(self):
        ops = _add_one_qubit_gate(Fraction(1), VertexType.Z, 0, True)
        assert len(ops) == 1
        assert ops[0].name == "PauliZ"

    def test_param_one_x_gives_pauli_x(self):
        ops = _add_one_qubit_gate(Fraction(1), VertexType.X, 0, True)
        assert len(ops) == 1
        assert ops[0].name == "PauliX"

    def test_generic_z_phase_gives_rz(self):
        ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.Z, 0, True)
        assert len(ops) == 1
        assert ops[0].name == "RZ"
        assert np.isclose(ops[0].parameters[0], np.pi / 3)

    def test_generic_x_phase_gives_rx(self):
        ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.X, 0, True)
        assert len(ops) == 1
        assert ops[0].name == "RX"
        assert np.isclose(ops[0].parameters[0], np.pi / 3)

    def test_x_half_denominator_not_decomposed(self):
        # Only Z-type vertices get the S/T decomposition.
        ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.X, 0, True)
        assert len(ops) == 1
        assert ops[0].name == "RX"
        assert np.isclose(ops[0].parameters[0], np.pi / 2)

    def test_no_decompose_phases_z(self):
        ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 0, False)
        assert len(ops) == 1
        assert ops[0].name == "RZ"
        assert np.isclose(ops[0].parameters[0], np.pi / 2)

    def test_no_decompose_phases_x(self):
        ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.X, 0, False)
        assert len(ops) == 1
        assert ops[0].name == "RX"

    def test_wire_label_preserved(self):
        ops = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, "wire_a", True)
        assert ops[0].wires == qp.wires.Wires(["wire_a"])

    def test_negative_phase_decomposed(self):
        # -1/4 is not in the special-cased numerators, so it becomes RZ.
        ops = _add_one_qubit_gate(Fraction(-1, 4), VertexType.Z, 0, True)
        assert [op.name for op in ops] == ["RZ"]
        assert np.isclose(ops[0].parameters[0], -np.pi / 4)

    def test_negative_phase_not_decomposed(self):
        ops = _add_one_qubit_gate(Fraction(-1, 4), VertexType.Z, 0, False)
        assert [op.name for op in ops] == ["RZ"]
        assert np.isclose(ops[0].parameters[0], -np.pi / 4)

    def test_param_one_x_not_decomposed(self):
        ops = _add_one_qubit_gate(Fraction(1), VertexType.X, 0, False)
        assert [op.name for op in ops] == ["RX"]
        assert np.isclose(ops[0].parameters[0], np.pi)

    def test_h_box_type_treated_as_x(self):
        # Any non-Z type falls into the RX branch.
        ops = _add_one_qubit_gate(Fraction(1, 4), VertexType.H_BOX, 0, True)
        assert [op.name for op in ops] == ["RX"]

    def test_boundary_type_treated_as_x(self):
        ops = _add_one_qubit_gate(Fraction(1, 4), VertexType.BOUNDARY, 0, True)
        assert [op.name for op in ops] == ["RX"]


# ---------------------------------------------------------------------------
# _add_two_qubit_gates
# ---------------------------------------------------------------------------
class _FakeGraph:
    """Minimal stand-in for a PyZX graph exposing edge/edge_type."""

    def __init__(self, edge_type):
        self._edge_type = edge_type

    def edge(self, a, b):
        return (a, b)

    def edge_type(self, edge):
        return self._edge_type


class TestAddTwoQubitGates:
    def test_zz_hadamard_edge_gives_cz(self):
        graph = _FakeGraph(EdgeType.HADAMARD)
        ops = _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.Z, 0, 1)
        assert len(ops) == 1
        assert ops[0].name == "CZ"
        assert ops[0].wires == qp.wires.Wires([1, 0])

    def test_xx_hadamard_edge_gives_h_cnot_h(self):
        graph = _FakeGraph(EdgeType.HADAMARD)
        ops = _add_two_qubit_gates(graph, 0, 1, VertexType.X, VertexType.X, 0, 1)
        assert [op.name for op in ops] == ["Hadamard", "CNOT", "Hadamard"]
        assert ops[0].wires == qp.wires.Wires([1])
        assert ops[1].wires == qp.wires.Wires([1, 0])
        assert ops[2].wires == qp.wires.Wires([1])

    def test_zx_simple_edge_gives_cnot(self):
        graph = _FakeGraph(EdgeType.SIMPLE)
        ops = _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.X, 0, 1)
        assert len(ops) == 1
        assert ops[0].name == "CNOT"
        assert ops[0].wires == qp.wires.Wires([0, 1])

    def test_xz_simple_edge_gives_cnot(self):
        graph = _FakeGraph(EdgeType.SIMPLE)
        ops = _add_two_qubit_gates(graph, 0, 1, VertexType.X, VertexType.Z, 0, 1)
        assert len(ops) == 1
        assert ops[0].name == "CNOT"

    def test_same_type_simple_edge_raises(self):
        graph = _FakeGraph(EdgeType.SIMPLE)
        with pytest.raises(QuantumFunctionError, match="does not have a circuit representation"):
            _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.Z, 0, 1)

    def test_same_type_x_simple_edge_raises(self):
        graph = _FakeGraph(EdgeType.SIMPLE)
        with pytest.raises(QuantumFunctionError):
            _add_two_qubit_gates(graph, 0, 1, VertexType.X, VertexType.X, 0, 1)

    def test_diff_type_hadamard_edge_raises(self):
        graph = _FakeGraph(EdgeType.HADAMARD)
        with pytest.raises(QuantumFunctionError, match="Hadamard edge"):
            _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.X, 0, 1)


# ---------------------------------------------------------------------------
# _add_operations_to_graph
# ---------------------------------------------------------------------------
class TestAddOperationsToGraph:
    def test_unsupported_gate_raises(self):
        tape = QuantumScript([qp.CNOT([0, 1])])
        with pytest.raises(QuantumFunctionError, match="PyZX does not support"):
            _add_operations_to_graph(tape, None, {}, None, None)

    def test_supported_gate_calls_to_graph(self):
        calls = {}

        class _FakeGate:
            def __init__(self, *args):
                calls["args"] = args

            def to_graph(self, graph, q_mapper, c_mapper):
                calls["to_graph"] = (graph, q_mapper, c_mapper)

        tape = QuantumScript([qp.RZ(np.pi / 2, wires=0)])
        gate_types = {"RZ": _FakeGate}
        sentinel = object()
        _add_operations_to_graph(tape, sentinel, gate_types, "qm", "cm")
        assert calls["to_graph"] == (sentinel, "qm", "cm")
        # wire + Fraction(phase/pi)
        assert calls["args"][0] == 0
        assert calls["args"][1] == Fraction(1, 2)

    def test_phase_converted_to_fraction(self):
        captured = {}

        class _FakeGate:
            def __init__(self, *args):
                captured["args"] = args

            def to_graph(self, *a):
                pass

        tape = QuantumScript([qp.RX(np.pi / 4, wires=1)])
        _add_operations_to_graph(tape, None, {"RX": _FakeGate}, None, None)
        assert captured["args"][0] == 1
        assert captured["args"][1] == Fraction(1, 4)


# ---------------------------------------------------------------------------
# to_zx / _op_to_zx
# ---------------------------------------------------------------------------
class TestToZX:
    def test_to_zx_requires_pyzx(self):
        tape = QuantumScript([qp.CNOT([0, 1])])
        with pytest.raises(ModuleNotFoundError, match="pyzx"):
            to_zx(tape)

    def test_op_to_zx_requires_pyzx(self):
        with pytest.raises(ModuleNotFoundError, match="pyzx"):
            converter._op_to_zx(qp.CNOT([0, 1]))

    def test_to_zx_is_transform(self):
        # to_zx is a transform; the underlying function is registered for Operator.
        assert hasattr(to_zx, "register")

    def test_to_zx_is_informative(self):
        assert to_zx.is_informative is True

    def test_op_to_zx_registered_for_operator(self):
        # _op_to_zx is registered as the Operator overload of to_zx.
        assert converter._op_to_zx is not None
        assert callable(converter._op_to_zx)


# ---------------------------------------------------------------------------
# from_zx
# ---------------------------------------------------------------------------
class _FakeZXGraph:
    """A minimal circuit-like ZX graph used to exercise from_zx."""

    def __init__(self, qubits, rows, types, phases, edges, inputs, outputs):
        self._qubits = qubits
        self._rows = rows
        self._types = types
        self._phases = phases
        self._edges = edges  # dict (a,b) -> edge type
        self._inputs = inputs
        self._outputs = outputs

    def qubits(self):
        return self._qubits

    def rows(self):
        return self._rows

    def types(self):
        return self._types

    def phases(self):
        return self._phases

    def vertices(self):
        return list(self._qubits.keys())

    def inputs(self):
        return self._inputs

    def outputs(self):
        return self._outputs

    def row(self, vertex):
        return self._rows[vertex]

    def neighbors(self, vertex):
        result = []
        for a, b in self._edges:
            if a == vertex:
                result.append(b)
            elif b == vertex:
                result.append(a)
        return result

    def edge(self, a, b):
        return (a, b) if (a, b) in self._edges else (b, a)

    def edge_type(self, edge):
        return self._edges[edge]


def _make_single_qubit_graph(phase, vtype=VertexType.Z):
    """Build a graph: input boundary -> vertex -> output boundary on one qubit."""
    qubits = {0: 0, 1: 0, 2: 0}
    rows = {0: 0, 1: 1, 2: 2}
    types = {0: VertexType.BOUNDARY, 1: vtype, 2: VertexType.BOUNDARY}
    phases = {0: Fraction(0), 1: phase, 2: Fraction(0)}
    edges = {(0, 1): EdgeType.SIMPLE, (1, 2): EdgeType.SIMPLE}
    return _FakeZXGraph(qubits, rows, types, phases, edges, [0], [2])


class TestFromZX:
    def test_empty_graph_returns_empty_tape(self):
        class _Empty:
            def qubits(self):
                return {}

            def rows(self):
                return {}

            def types(self):
                return {}

            def phases(self):
                return {}

            def vertices(self):
                return []

            def inputs(self):
                return []

            def outputs(self):
                return []

        tape = from_zx(_Empty())
        assert isinstance(tape, QuantumScript)
        assert tape.operations == []

    def test_empty_phase_no_gate(self):
        graph = _make_single_qubit_graph(Fraction(0))
        tape = from_zx(graph)
        assert isinstance(tape, QuantumScript)
        assert tape.operations == []

    def test_z_phase_decomposed_to_t(self):
        graph = _make_single_qubit_graph(Fraction(1, 4))
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["T"]

    def test_z_phase_decomposed_to_s(self):
        graph = _make_single_qubit_graph(Fraction(1, 2))
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["S"]

    def test_z_phase_decomposed_to_adjoint_s(self):
        graph = _make_single_qubit_graph(Fraction(3, 2))
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["Adjoint(S)"]

    def test_z_phase_decomposed_to_adjoint_t(self):
        graph = _make_single_qubit_graph(Fraction(7, 4))
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["Adjoint(T)"]

    def test_z_phase_three_quarters(self):
        graph = _make_single_qubit_graph(Fraction(3, 4))
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["PauliZ", "Adjoint(T)"]

    def test_z_phase_five_quarters(self):
        graph = _make_single_qubit_graph(Fraction(5, 4))
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["PauliZ", "T"]

    def test_z_phase_one(self):
        graph = _make_single_qubit_graph(Fraction(1))
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["PauliZ"]

    def test_x_phase_one(self):
        graph = _make_single_qubit_graph(Fraction(1), vtype=VertexType.X)
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["PauliX"]

    def test_generic_phase_rz(self):
        graph = _make_single_qubit_graph(Fraction(1, 3))
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["RZ"]
        assert np.isclose(tape.operations[0].parameters[0], np.pi / 3)

    def test_generic_phase_rx(self):
        graph = _make_single_qubit_graph(Fraction(1, 3), vtype=VertexType.X)
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["RX"]

    def test_no_decompose_phases(self):
        graph = _make_single_qubit_graph(Fraction(1, 4))
        tape = from_zx(graph, decompose_phases=False)
        assert [op.name for op in tape.operations] == ["RZ"]
        assert np.isclose(tape.operations[0].parameters[0], np.pi / 4)

    def test_hadamard_edge_adds_hadamard(self):
        qubits = {0: 0, 1: 0, 2: 0}
        rows = {0: 0, 1: 1, 2: 2}
        types = {0: VertexType.BOUNDARY, 1: VertexType.Z, 2: VertexType.BOUNDARY}
        phases = {0: Fraction(0), 1: Fraction(0), 2: Fraction(0)}
        edges = {(0, 1): EdgeType.HADAMARD, (1, 2): EdgeType.SIMPLE}
        graph = _FakeZXGraph(qubits, rows, types, phases, edges, [0], [2])
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["Hadamard"]

    def test_multiple_parents_raises(self):
        # vertex 2 has two parents (0 and 1) -> not circuit-like
        qubits = {0: 0, 1: 1, 2: 0}
        rows = {0: 0, 1: 0, 2: 1}
        types = {
            0: VertexType.BOUNDARY,
            1: VertexType.BOUNDARY,
            2: VertexType.Z,
        }
        phases = {0: Fraction(0), 1: Fraction(0), 2: Fraction(0)}
        edges = {(0, 2): EdgeType.SIMPLE, (1, 2): EdgeType.SIMPLE}
        graph = _FakeZXGraph(qubits, rows, types, phases, edges, [0, 1], [2])
        with pytest.raises(QuantumFunctionError, match="multiple parents"):
            from_zx(graph)

    def test_cross_qubit_connection_raises(self):
        # neighbor on a different qubit
        qubits = {0: 0, 1: 1, 2: 1}
        rows = {0: 0, 1: 1, 2: 2}
        types = {0: VertexType.BOUNDARY, 1: VertexType.Z, 2: VertexType.BOUNDARY}
        phases = {0: Fraction(0), 1: Fraction(0), 2: Fraction(0)}
        edges = {(0, 1): EdgeType.SIMPLE, (1, 2): EdgeType.SIMPLE}
        graph = _FakeZXGraph(qubits, rows, types, phases, edges, [0], [2])
        with pytest.raises(QuantumFunctionError, match="Cross qubit connections"):
            from_zx(graph)

    def test_two_qubit_cnot(self):
        # Two qubits, a Z vertex on qubit 0 connected to a Z vertex on qubit 1
        # on the same row via a simple edge -> CNOT.
        qubits = {0: 0, 1: 0, 2: 1, 3: 1, 4: 0, 5: 1}
        rows = {0: 0, 1: 1, 2: 0, 3: 1, 4: 2, 5: 2}
        types = {
            0: VertexType.BOUNDARY,
            1: VertexType.Z,
            2: VertexType.BOUNDARY,
            3: VertexType.X,
            4: VertexType.BOUNDARY,
            5: VertexType.BOUNDARY,
        }
        phases = {v: Fraction(0) for v in qubits}
        edges = {
            (0, 1): EdgeType.SIMPLE,
            (2, 3): EdgeType.SIMPLE,
            (1, 3): EdgeType.SIMPLE,
            (1, 4): EdgeType.SIMPLE,
            (3, 5): EdgeType.SIMPLE,
        }
        graph = _FakeZXGraph(qubits, rows, types, phases, edges, [0, 2], [4, 5])
        tape = from_zx(graph)
        names = [op.name for op in tape.operations]
        assert "CNOT" in names


class TestFromZXTwoQubit:
    def _two_qubit_graph(self, type_a, type_b, edge_type):
        qubits = {0: 0, 1: 0, 2: 1, 3: 1, 4: 0, 5: 1}
        rows = {0: 0, 1: 1, 2: 0, 3: 1, 4: 2, 5: 2}
        types = {
            0: VertexType.BOUNDARY,
            1: type_a,
            2: VertexType.BOUNDARY,
            3: type_b,
            4: VertexType.BOUNDARY,
            5: VertexType.BOUNDARY,
        }
        phases = {v: Fraction(0) for v in qubits}
        edges = {
            (0, 1): EdgeType.SIMPLE,
            (2, 3): EdgeType.SIMPLE,
            (1, 3): edge_type,
            (1, 4): EdgeType.SIMPLE,
            (3, 5): EdgeType.SIMPLE,
        }
        return _FakeZXGraph(qubits, rows, types, phases, edges, [0, 2], [4, 5])

    def test_zz_hadamard_edge_gives_cz(self):
        graph = self._two_qubit_graph(VertexType.Z, VertexType.Z, EdgeType.HADAMARD)
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["CZ"]

    def test_xx_hadamard_edge_gives_h_cnot_h(self):
        graph = self._two_qubit_graph(VertexType.X, VertexType.X, EdgeType.HADAMARD)
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["Hadamard", "CNOT", "Hadamard"]

    def test_zx_simple_edge_gives_cnot(self):
        graph = self._two_qubit_graph(VertexType.Z, VertexType.X, EdgeType.SIMPLE)
        tape = from_zx(graph)
        assert [op.name for op in tape.operations] == ["CNOT"]

    def test_zz_simple_edge_raises(self):
        graph = self._two_qubit_graph(VertexType.Z, VertexType.Z, EdgeType.SIMPLE)
        with pytest.raises(QuantumFunctionError):
            from_zx(graph)

    def test_zx_hadamard_edge_raises(self):
        graph = self._two_qubit_graph(VertexType.Z, VertexType.X, EdgeType.HADAMARD)
        with pytest.raises(QuantumFunctionError):
            from_zx(graph)

    def test_returns_quantum_script(self):
        graph = self._two_qubit_graph(VertexType.Z, VertexType.X, EdgeType.SIMPLE)
        tape = from_zx(graph)
        assert isinstance(tape, QuantumScript)
        assert set(tape.wires) == {0, 1}
