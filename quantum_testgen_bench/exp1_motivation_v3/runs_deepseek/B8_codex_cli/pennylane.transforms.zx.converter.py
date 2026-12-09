"""Deterministic pytest suite for ``pennylane.transforms.zx.converter``.

All symbols are imported from the *installed* package, never from the local
read-only copy of the source.
"""

from fractions import Fraction
import importlib.util
import sys
import types

import numpy as np
import pytest

import pennylane as qp
from pennylane.exceptions import QuantumFunctionError
from pennylane.transforms.zx import converter as conv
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


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _sig(op):
    """A comparable signature for an Operator: (name, wires, params)."""
    return (
        op.name,
        tuple(op.wires),
        tuple(round(float(p), 9) for p in op.parameters),
    )


def _sigs(ops):
    return [_sig(op) for op in ops]


def _pyzx_installed():
    return importlib.util.find_spec("pyzx") is not None


# --------------------------------------------------------------------------- #
# VertexType / EdgeType
# --------------------------------------------------------------------------- #
class TestTypeConstants:
    def test_vertex_type_values(self):
        assert VertexType.BOUNDARY == 0
        assert VertexType.Z == 1
        assert VertexType.X == 2
        assert VertexType.H_BOX == 3

    def test_edge_type_values(self):
        assert EdgeType.SIMPLE == 1
        assert EdgeType.HADAMARD == 2

    def test_type_constants_are_distinct(self):
        assert len({VertexType.BOUNDARY, VertexType.Z, VertexType.X, VertexType.H_BOX}) == 4
        assert EdgeType.SIMPLE != EdgeType.HADAMARD


# --------------------------------------------------------------------------- #
# Toffoli / CCZ Clifford+T decompositions
# --------------------------------------------------------------------------- #
_TOFFOLI_NAMES = [
    "Hadamard", "CNOT", "PhaseShift", "CNOT", "T", "CNOT", "PhaseShift", "CNOT",
    "T", "T", "CNOT", "Hadamard", "T", "PhaseShift", "CNOT",
]
_TOFFOLI_WIRES = [
    (2,), (1, 2), (2,), (0, 2), (2,), (1, 2), (2,), (0, 2), (2,), (1,),
    (0, 1), (2,), (0,), (1,), (0, 1),
]


class TestDecompositions:
    def test_toffoli_decomp_sequence(self):
        ops = _toffoli_clifford_t_decomp([0, 1, 2])
        assert [op.name for op in ops] == _TOFFOLI_NAMES
        assert [tuple(op.wires) for op in ops] == _TOFFOLI_WIRES

    def test_toffoli_decomp_length_and_no_adjoint(self):
        ops = _toffoli_clifford_t_decomp([0, 1, 2])
        assert len(ops) == 15
        # Adjoint(T) is replaced by PhaseShift(-pi/4)
        assert all("Adjoint" not in op.name for op in ops)
        assert {op.name for op in ops} == {"Hadamard", "CNOT", "PhaseShift", "T"}

    def test_toffoli_phase_shift_parameters(self):
        ops = _toffoli_clifford_t_decomp([0, 1, 2])
        phases = [op for op in ops if op.name == "PhaseShift"]
        assert len(phases) == 2
        for op in phases:
            assert op.parameters[0] == pytest.approx(-np.pi / 4)

    def test_toffoli_t_count(self):
        ops = _toffoli_clifford_t_decomp([0, 1, 2])
        assert sum(op.name == "T" for op in ops) == 5

    def test_toffoli_preserves_wire_identity(self):
        ops = _toffoli_clifford_t_decomp(["x", "y", "z"])
        assert all(set(op.wires).issubset({"x", "y", "z"}) for op in ops)
        # Only the third wire receives the single-qubit corrections
        assert tuple(ops[0].wires) == ("z",)

    def test_ccz_decomp_sequence(self):
        ops = _ccz_clifford_t_decomp([0, 1, 2])
        assert [op.name for op in ops] == [
            "CNOT", "PhaseShift", "CNOT", "T", "CNOT", "PhaseShift", "CNOT", "T",
            "T", "CNOT", "Hadamard", "T", "PhaseShift", "CNOT", "Hadamard",
        ]

    def test_ccz_is_toffoli_rotated(self):
        toffoli = _toffoli_clifford_t_decomp([0, 1, 2])
        ccz = _ccz_clifford_t_decomp([0, 1, 2])
        expected = toffoli[1:] + [qp.Hadamard(wires=2)]
        assert _sigs(ccz) == _sigs(expected)

    def test_ccz_length_and_phases(self):
        ops = _ccz_clifford_t_decomp([0, 1, 2])
        assert len(ops) == 15
        phases = [op for op in ops if op.name == "PhaseShift"]
        assert len(phases) == 2
        assert all(op.parameters[0] == pytest.approx(-np.pi / 4) for op in phases)

    def test_decomps_do_not_share_objects(self):
        a = _toffoli_clifford_t_decomp([0, 1, 2])
        b = _toffoli_clifford_t_decomp([0, 1, 2])
        assert a[0] is not b[0]


# --------------------------------------------------------------------------- #
# _add_one_qubit_gate
# --------------------------------------------------------------------------- #
ONE_Q_CASES = [
    # param, vertex type, decompose, expected (name, wires, params)
    (Fraction(0), VertexType.Z, True, []),
    (Fraction(0), VertexType.X, True, []),
    (Fraction(0), VertexType.Z, False, []),
    (Fraction(0), VertexType.X, False, []),
    (Fraction(1), VertexType.Z, True, [("PauliZ", (0,), ())]),
    (Fraction(1), VertexType.X, True, [("PauliX", (0,), ())]),
    (Fraction(1), VertexType.Z, False, [("RZ", (0,), (np.pi,))]),
    (Fraction(1), VertexType.X, False, [("RX", (0,), (np.pi,))]),
    (Fraction(1, 2), VertexType.Z, True, [("S", (0,), ())]),
    (Fraction(1, 2), VertexType.Z, False, [("RZ", (0,), (np.pi / 2,))]),
    (Fraction(1, 2), VertexType.X, True, [("RX", (0,), (np.pi / 2,))]),
    (Fraction(3, 2), VertexType.Z, True, [("Adjoint(S)", (0,), ())]),
    (Fraction(3, 2), VertexType.X, True, [("RX", (0,), (1.5 * np.pi,))]),
    (Fraction(1, 4), VertexType.Z, True, [("T", (0,), ())]),
    (Fraction(1, 4), VertexType.X, True, [("RX", (0,), (np.pi / 4,))]),
    (Fraction(7, 4), VertexType.Z, True, [("Adjoint(T)", (0,), ())]),
    (Fraction(3, 4), VertexType.Z, True, [("PauliZ", (0,), ()), ("Adjoint(T)", (0,), ())]),
    (Fraction(5, 4), VertexType.Z, True, [("PauliZ", (0,), ()), ("T", (0,), ())]),
    (Fraction(1, 3), VertexType.Z, True, [("RZ", (0,), (np.pi / 3,))]),
    (Fraction(1, 3), VertexType.X, True, [("RX", (0,), (np.pi / 3,))]),
    (Fraction(1, 3), VertexType.Z, False, [("RZ", (0,), (np.pi / 3,))]),
    # Negative / non-canonical phases document the implemented behaviour.
    (Fraction(-1), VertexType.Z, True, [("RZ", (0,), (-np.pi,))]),
    (Fraction(-1, 2), VertexType.Z, True, [("S", (0,), ())]),
    (Fraction(5, 2), VertexType.Z, True, [("S", (0,), ())]),
    (Fraction(2), VertexType.Z, True, [("RZ", (0,), (2 * np.pi,))]),
    (Fraction(0), VertexType.H_BOX, True, []),
    (Fraction(1), VertexType.H_BOX, True, [("PauliX", (0,), ())]),
    (Fraction(1, 2), VertexType.H_BOX, True, [("RX", (0,), (np.pi / 2,))]),
]


class TestAddOneQubitGate:
    @pytest.mark.parametrize("param,type_1,decompose,expected", ONE_Q_CASES)
    def test_cases(self, param, type_1, decompose, expected):
        ops = _add_one_qubit_gate(param, type_1, 0, decompose)
        assert _sigs(ops) == expected

    def test_returns_list(self):
        assert isinstance(_add_one_qubit_gate(Fraction(0), VertexType.Z, 0, True), list)

    def test_wire_propagation(self):
        ops = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, "w", True)
        assert len(ops) == 1
        assert tuple(ops[0].wires) == ("w",)

    def test_x_type_ignores_denominator_two_decomposition(self):
        # Only type-Z vertices get the S/T special-casing.
        ops = _add_one_qubit_gate(Fraction(3, 2), VertexType.X, 0, True)
        assert _sig(ops[0]) == ("RX", (0,), (round(1.5 * np.pi, 9),))

    def test_integer_phase_one_is_pauli(self):
        assert _sig(_add_one_qubit_gate(Fraction(1), VertexType.Z, 0, True)[0])[0] == "PauliZ"
        assert _sig(_add_one_qubit_gate(Fraction(1), VertexType.X, 0, True)[0])[0] == "PauliX"

    def test_decompose_false_produces_single_rotation(self):
        for param in (Fraction(1, 2), Fraction(1, 4), Fraction(3, 4), Fraction(1, 3)):
            ops = _add_one_qubit_gate(param, VertexType.Z, 0, False)
            assert len(ops) == 1
            assert ops[0].name == "RZ"
            assert ops[0].parameters[0] == pytest.approx(np.pi * float(param))


# --------------------------------------------------------------------------- #
# _add_two_qubit_gates
# --------------------------------------------------------------------------- #
class _EdgeGraph:
    """Minimal graph exposing only ``edge`` / ``edge_type``."""

    def __init__(self, edge_type):
        self._edge_type = edge_type

    def edge(self, a, b):
        return (a, b)

    def edge_type(self, edge):
        return self._edge_type


class TestAddTwoQubitGates:
    def test_cz_for_two_z_vertices_with_hadamard_edge(self):
        g = _EdgeGraph(EdgeType.HADAMARD)
        ops = _add_two_qubit_gates(g, 1, 2, VertexType.Z, VertexType.Z, 3, 7)
        assert _sigs(ops) == [("CZ", (7, 3), ())]

    def test_hadamard_cnot_hadamard_for_two_x_vertices(self):
        g = _EdgeGraph(EdgeType.HADAMARD)
        ops = _add_two_qubit_gates(g, 1, 2, VertexType.X, VertexType.X, 3, 7)
        assert _sigs(ops) == [
            ("Hadamard", (7,), ()),
            ("CNOT", (7, 3), ()),
            ("Hadamard", (7,), ()),
        ]

    def test_boundary_pair_follows_non_z_branch(self):
        g = _EdgeGraph(EdgeType.HADAMARD)
        ops = _add_two_qubit_gates(g, 1, 2, VertexType.BOUNDARY, VertexType.BOUNDARY, 0, 1)
        assert [op.name for op in ops] == ["Hadamard", "CNOT", "Hadamard"]

    def test_same_type_simple_edge_raises(self):
        g = _EdgeGraph(EdgeType.SIMPLE)
        with pytest.raises(QuantumFunctionError, match="simple edge"):
            _add_two_qubit_gates(g, 1, 2, VertexType.Z, VertexType.Z, 0, 1)

    def test_same_type_x_simple_edge_raises(self):
        g = _EdgeGraph(EdgeType.SIMPLE)
        with pytest.raises(QuantumFunctionError, match="simple edge"):
            _add_two_qubit_gates(g, 1, 2, VertexType.X, VertexType.X, 0, 1)

    def test_different_types_simple_edge_is_cnot(self):
        g = _EdgeGraph(EdgeType.SIMPLE)
        assert _sigs(_add_two_qubit_gates(g, 1, 2, VertexType.Z, VertexType.X, 0, 1)) == [
            ("CNOT", (0, 1), ())
        ]
        assert _sigs(_add_two_qubit_gates(g, 1, 2, VertexType.X, VertexType.Z, 4, 9)) == [
            ("CNOT", (4, 9), ())
        ]

    @pytest.mark.parametrize(
        "t1,t2", [(VertexType.Z, VertexType.X), (VertexType.X, VertexType.Z)]
    )
    def test_different_types_hadamard_edge_raises(self, t1, t2):
        g = _EdgeGraph(EdgeType.HADAMARD)
        with pytest.raises(QuantumFunctionError, match="Hadamard edge"):
            _add_two_qubit_gates(g, 1, 2, t1, t2, 0, 1)


# --------------------------------------------------------------------------- #
# Fake PyZX graph for from_zx
# --------------------------------------------------------------------------- #
class FakeGraph:
    """A tiny stand-in implementing the PyZX Graph surface used by from_zx."""

    def __init__(self):
        self._types = {}
        self._qubits = {}
        self._rows = {}
        self._phases = {}
        self._edges = {}
        self._order = []
        self._inputs = set()

    def add_vertex(self, v, vtype, qubit, row, phase=Fraction(0)):
        self._types[v] = vtype
        self._qubits[v] = qubit
        self._rows[v] = row
        self._phases[v] = Fraction(phase)
        self._order.append(v)
        return v

    def add_edge(self, a, b, edge_type=EdgeType.SIMPLE):
        self._edges[frozenset((a, b))] = edge_type

    def set_inputs(self, vertices):
        self._inputs = set(vertices)

    # --- PyZX Graph interface ---
    def vertices(self):
        return list(self._order)

    def qubits(self):
        return dict(self._qubits)

    def types(self):
        return dict(self._types)

    def phases(self):
        return dict(self._phases)

    def rows(self):
        return dict(self._rows)

    def inputs(self):
        return set(self._inputs)

    def row(self, v):
        return self._rows[v]

    def edge(self, a, b):
        return frozenset((a, b))

    def edge_type(self, edge):
        return self._edges.get(edge, EdgeType.SIMPLE)

    def neighbors(self, v):
        out = []
        for edge in self._edges:
            if v in edge:
                out.extend(w for w in edge if w != v)
        return out


def make_single_qubit_graph(vtype=VertexType.Z, phase=Fraction(0), had_edge=False):
    g = FakeGraph()
    g.add_vertex("in", VertexType.BOUNDARY, 0, 0)
    g.add_vertex("mid", vtype, 0, 1, phase)
    g.add_vertex("out", VertexType.BOUNDARY, 0, 2)
    g.add_edge("in", "mid", EdgeType.HADAMARD if had_edge else EdgeType.SIMPLE)
    g.add_edge("mid", "out")
    g.set_inputs(["in"])
    return g


def make_two_qubit_graph(t1=VertexType.Z, t2=VertexType.X, mid_edge=EdgeType.SIMPLE):
    g = FakeGraph()
    g.add_vertex("i0", VertexType.BOUNDARY, 0, 0)
    g.add_vertex("i1", VertexType.BOUNDARY, 1, 0)
    g.add_vertex("v0", t1, 0, 1)
    g.add_vertex("v1", t2, 1, 1)
    g.add_vertex("o0", VertexType.BOUNDARY, 0, 2)
    g.add_vertex("o1", VertexType.BOUNDARY, 1, 2)
    g.add_edge("i0", "v0")
    g.add_edge("i1", "v1")
    g.add_edge("v0", "v1", mid_edge)
    g.add_edge("v0", "o0")
    g.add_edge("v1", "o1")
    g.set_inputs(["i0", "i1"])
    return g


class TestFromZx:
    def test_returns_quantum_script(self):
        tape = from_zx(make_single_qubit_graph())
        assert isinstance(tape, qp.tape.QuantumScript)

    def test_empty_phase_adds_nothing(self):
        tape = from_zx(make_single_qubit_graph(VertexType.Z, Fraction(0)))
        assert tape.operations == []

    def test_decomposed_half_phase_is_s_gate(self):
        tape = from_zx(make_single_qubit_graph(VertexType.Z, Fraction(1, 2)))
        assert _sigs(tape.operations) == [("S", (0,), ())]

    def test_undecomposed_phase_is_rz(self):
        tape = from_zx(make_single_qubit_graph(VertexType.Z, Fraction(1, 2)), decompose_phases=False)
        assert _sigs(tape.operations) == [("RZ", (0,), (round(np.pi / 2, 9),))]

    def test_x_vertex_half_phase_is_rx(self):
        tape = from_zx(make_single_qubit_graph(VertexType.X, Fraction(1, 2)))
        assert _sigs(tape.operations) == [("RX", (0,), (round(np.pi / 2, 9),))]

    def test_hadamard_edge_emits_hadamard(self):
        tape = from_zx(make_single_qubit_graph(VertexType.Z, Fraction(0), had_edge=True))
        assert _sigs(tape.operations) == [("Hadamard", (0,), ())]

    def test_hadamard_edge_then_phase_gate_order(self):
        tape = from_zx(make_single_qubit_graph(VertexType.Z, Fraction(1, 2), had_edge=True))
        assert [op.name for op in tape.operations] == ["Hadamard", "S"]

    def test_cnot_from_different_vertex_types(self):
        tape = from_zx(make_two_qubit_graph())
        assert _sigs(tape.operations) == [("CNOT", (1, 0), ())]

    def test_cz_from_two_z_vertices_hadamard_edge(self):
        tape = from_zx(
            make_two_qubit_graph(VertexType.Z, VertexType.Z, EdgeType.HADAMARD)
        )
        assert _sigs(tape.operations) == [("CZ", (0, 1), ())]

    def test_boundaries_produce_no_gates(self):
        tape = from_zx(make_two_qubit_graph(VertexType.BOUNDARY, VertexType.BOUNDARY))
        assert tape.operations == []

    def test_multiple_parents_raises(self):
        g = make_two_qubit_graph()
        g.add_edge("i1", "v0")  # v0 now has two ancestors
        with pytest.raises(QuantumFunctionError, match="multiple parents"):
            from_zx(g)

    def test_cross_qubit_connection_raises(self):
        g = make_two_qubit_graph()
        g._qubits["v0"] = 1  # parent i0 lives on qubit 0
        with pytest.raises(QuantumFunctionError, match="Cross qubit connections"):
            from_zx(g)

    def test_same_type_simple_edge_raises(self):
        g = make_two_qubit_graph(VertexType.Z, VertexType.Z, EdgeType.SIMPLE)
        with pytest.raises(QuantumFunctionError, match="simple edge"):
            from_zx(g)

    def test_mixed_types_hadamard_edge_raises(self):
        g = make_two_qubit_graph(VertexType.Z, VertexType.X, EdgeType.HADAMARD)
        with pytest.raises(QuantumFunctionError, match="Hadamard edge"):
            from_zx(g)


# --------------------------------------------------------------------------- #
# _add_operations_to_graph
# --------------------------------------------------------------------------- #
class _Recorder:
    def __init__(self):
        self.gate_args = []
        self.graph_args = []

    def __call__(self, *args):
        self.gate_args.append(args)
        recorder = self

        class _Gate:
            def to_graph(self, graph, q_mapper, c_mapper):
                recorder.graph_args.append((graph, q_mapper, c_mapper))

        return _Gate()


class TestAddOperationsToGraph:
    def test_unsupported_gate_raises_with_name(self):
        tape = qp.tape.QuantumScript([qp.ISWAP(wires=[0, 1])])
        with pytest.raises(QuantumFunctionError) as excinfo:
            _add_operations_to_graph(tape, None, {"X": _Recorder()}, None, None)
        assert excinfo.value.args == (
            "The expansion of the quantum tape failed, PyZX does not support",
            "ISWAP",
        )

    def test_supported_gate_wires_and_phase_conversion(self):
        rec = _Recorder()
        tape = qp.tape.QuantumScript([qp.RZ(3 * np.pi / 4, wires=[2])])
        _add_operations_to_graph(tape, "GRAPH", {"RZ": rec}, "QM", "CM")
        assert rec.gate_args == [(2, Fraction(3, 4))]
        assert rec.graph_args == [("GRAPH", "QM", "CM")]

    def test_negative_phase_and_no_parameter_gate(self):
        rec = _Recorder()
        tape = qp.tape.QuantumScript([qp.Hadamard(0), qp.PhaseShift(-np.pi / 4, wires=1)])
        _add_operations_to_graph(tape, None, {"Hadamard": rec, "PhaseShift": rec}, None, None)
        assert rec.gate_args == [(0,), (1, Fraction(-1, 4))]

    def test_two_wire_gate_args(self):
        rec = _Recorder()
        tape = qp.tape.QuantumScript([qp.CNOT(wires=[2, 5])])
        _add_operations_to_graph(tape, None, {"CNOT": rec}, None, None)
        assert rec.gate_args == [(2, 5)]

    def test_multiple_operations_in_order(self):
        rec = _Recorder()
        tape = qp.tape.QuantumScript(
            [qp.Hadamard(0), qp.CNOT(wires=[0, 1]), qp.T(wires=1)]
        )
        _add_operations_to_graph(
            tape, None, {"Hadamard": rec, "CNOT": rec, "T": rec}, None, None
        )
        assert rec.gate_args == [(0,), (0, 1), (1,)]


# --------------------------------------------------------------------------- #
# PyZX stub to exercise to_zx end-to-end without the real dependency
# --------------------------------------------------------------------------- #
class _StubGate:
    def __init__(self, name, args):
        self.name = name
        self.args = args
        self.to_graph_calls = []

    def to_graph(self, graph, q_mapper, c_mapper):
        self.to_graph_calls.append((graph, q_mapper, c_mapper))
        return None


class _StubTargetMapper:
    def __init__(self):
        self._rows = {}
        self._qubits = {}
        self._prev = {}

    def set_prev_vertex(self, label, vertex):
        self._prev[label] = vertex

    def prev_vertex(self, label):
        return self._prev[label]

    def add_label(self, label, row):
        self._rows[label] = row
        self._qubits[label] = label

    def set_next_row(self, label, row):
        self._rows[label] = row

    def set_qubit(self, label, qubit):
        self._qubits[label] = qubit

    def max_row(self):
        return max(self._rows.values()) if self._rows else 0

    def labels(self):
        return list(self._rows.keys())

    def to_qubit(self, label):
        return self._qubits[label]


class _StubGraph:
    def __init__(self, _arg=None):
        self.vertex_records = []  # (type, qubit, row)
        self.edges = []
        self.inputs = ()
        self.outputs = ()

    def add_vertex(self, vtype, qubit, row):
        vertex = len(self.vertex_records)
        self.vertex_records.append((vtype, qubit, row))
        return vertex

    def add_edge(self, edge):
        self.edges.append(edge)

    def edge(self, a, b):
        return frozenset((a, b))

    def set_inputs(self, vertices):
        self.inputs = tuple(vertices)

    def set_outputs(self, vertices):
        self.outputs = tuple(vertices)


_PYZX_GATE_ATTRS = [
    "NOT", "Y", "Z", "S", "T", "SX", "HAD", "XPhase", "YPhase", "ZPhase", "U2",
    "U3", "CPhase", "SWAP", "CNOT", "CSWAP", "CY", "CZ", "CRX", "CRY", "CRZ",
    "CHAD", "CCZ", "Tofolli",
]


@pytest.fixture
def pyzx_stub(monkeypatch):
    """Install a minimal ``pyzx`` stub and return the list of recorded gates."""
    recorder = []

    def factory_for(name):
        def factory(*args):
            gate = _StubGate(name, args)
            recorder.append((name, args))
            return gate

        return factory

    gates = types.SimpleNamespace(
        TargetMapper=_StubTargetMapper,
        **{name: factory_for(name) for name in _PYZX_GATE_ATTRS},
    )
    circuit = types.SimpleNamespace(gates=gates)
    graph_module = types.ModuleType("pyzx.graph")
    graph_module.Graph = _StubGraph

    pyzx_module = types.ModuleType("pyzx")
    pyzx_module.__version__ = "0.10.0"
    pyzx_module.circuit = circuit

    monkeypatch.setitem(sys.modules, "pyzx", pyzx_module)
    monkeypatch.setitem(sys.modules, "pyzx.circuit", circuit)
    monkeypatch.setitem(sys.modules, "pyzx.circuit.gates", gates)
    monkeypatch.setitem(sys.modules, "pyzx.graph", graph_module)
    return recorder


def _recorded_names(recorder):
    return [name for name, _ in recorder]


class TestToZxWithStub:
    def test_requires_pyzx_when_missing(self):
        if _pyzx_installed():
            pytest.skip("real pyzx installed; stub test not applicable")
        tape = qp.tape.QuantumScript([qp.Hadamard(0)])
        with pytest.raises(ModuleNotFoundError, match="pyzx"):
            to_zx(tape)

    def test_operator_registration_requires_pyzx(self):
        if _pyzx_installed():
            pytest.skip("real pyzx installed")
        with pytest.raises(ModuleNotFoundError, match="pyzx"):
            to_zx(qp.Hadamard(0))

    def test_basic_graph_structure(self, pyzx_stub):
        tape = qp.tape.QuantumScript([qp.Hadamard(0), qp.CNOT(wires=[0, 1])])
        graph = to_zx(tape)
        assert isinstance(graph, _StubGraph)
        # One input boundary and one output boundary per wire, at rows 0 and 1.
        assert len(graph.inputs) == 2
        assert len(graph.outputs) == 2
        input_records = [r for r in graph.vertex_records if r[2] == 0]
        output_records = [r for r in graph.vertex_records if r[2] == 1]
        assert sorted(r[1] for r in input_records) == [0, 1]
        assert sorted(r[1] for r in output_records) == [0, 1]
        assert all(r[0] == VertexType.BOUNDARY for r in graph.vertex_records)

    def test_gate_name_mapping_and_phase_fractions(self, pyzx_stub):
        tape = qp.tape.QuantumScript(
            [qp.Hadamard(0), qp.CNOT(wires=[0, 1]), qp.RZ(np.pi / 2, wires=1)]
        )
        to_zx(tape)
        assert pyzx_stub == [("HAD", (0,)), ("CNOT", (0, 1)), ("ZPhase", (1, Fraction(1, 2)))]

    def test_wires_are_mapped_to_consecutive_integers(self, pyzx_stub):
        tape = qp.tape.QuantumScript([qp.CNOT(wires=["b", "a"])])
        graph = to_zx(tape)
        assert pyzx_stub == [("CNOT", (0, 1))]
        assert sorted(r[1] for r in graph.vertex_records if r[2] == 0) == [0, 1]

    def test_pauli_gates_mapping(self, pyzx_stub):
        tape = qp.tape.QuantumScript([qp.PauliX(0), qp.PauliZ(1), qp.PauliY(0)])
        to_zx(tape)
        assert _recorded_names(pyzx_stub) == ["NOT", "Z", "Y"]

    def test_toffoli_is_expanded(self, pyzx_stub):
        tape = qp.tape.QuantumScript([qp.Toffoli([0, 1, 2])])
        graph = to_zx(tape)
        assert len(pyzx_stub) == 15
        assert _recorded_names(pyzx_stub) == [
            "HAD", "CNOT", "ZPhase", "CNOT", "T", "CNOT", "ZPhase", "CNOT", "T",
            "T", "CNOT", "HAD", "T", "ZPhase", "CNOT",
        ]
        phase_args = [args for name, args in pyzx_stub if name == "ZPhase"]
        assert all(args[-1] == Fraction(-1, 4) for args in phase_args)
        assert len(graph.inputs) == 3

    def test_ccz_is_expanded(self, pyzx_stub):
        tape = qp.tape.QuantumScript([qp.CCZ([0, 1, 2])])
        to_zx(tape)
        assert len(pyzx_stub) == 15
        assert _recorded_names(pyzx_stub) == [
            "CNOT", "ZPhase", "CNOT", "T", "CNOT", "ZPhase", "CNOT", "T", "T",
            "CNOT", "HAD", "T", "ZPhase", "CNOT", "HAD",
        ]

    def test_expand_measurements_adds_diagonalizing_rotation(self, pyzx_stub):
        tape = qp.tape.QuantumScript([qp.Hadamard(0)], [qp.expval(qp.PauliX(0))])
        to_zx(tape)
        assert "YPhase" not in _recorded_names(pyzx_stub)
        to_zx(tape, expand_measurements=True)
        assert "YPhase" in _recorded_names(pyzx_stub)

    def test_pyzx_09_branch(self, pyzx_stub, monkeypatch):
        import pyzx as pyzx_module

        pyzx_module.__version__ = "0.9.0"
        tape = qp.tape.QuantumScript([qp.Hadamard(0), qp.CNOT(wires=[0, 1])])
        graph = to_zx(tape)
        assert len(graph.inputs) == 2
        assert len(graph.outputs) == 2
        assert _recorded_names(pyzx_stub) == ["HAD", "CNOT"]

    def test_graph_decomposition_mode(self, pyzx_stub):
        tape = qp.tape.QuantumScript([qp.Hadamard(0), qp.CNOT(wires=[0, 1])])
        qp.decomposition.enable_graph()
        try:
            graph = to_zx(tape)
        finally:
            qp.decomposition.disable_graph()
        assert len(graph.inputs) == 2
        assert len(graph.outputs) == 2

    def test_on_qnode(self, pyzx_stub):
        dev = qp.device("default.qubit", wires=2)

        @to_zx
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(0)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        graph = circuit()
        assert isinstance(graph, _StubGraph)
        assert len(graph.inputs) == 2
        assert len(graph.outputs) == 2

    def test_on_single_operator(self, pyzx_stub):
        graph = to_zx(qp.Hadamard(0))
        assert isinstance(graph, _StubGraph)
        assert len(graph.inputs) == 1
        assert len(graph.outputs) == 1


# --------------------------------------------------------------------------- #
# Public API surface
# --------------------------------------------------------------------------- #
class TestPublicApi:
    def test_qp_transforms_exposes_to_zx(self):
        assert hasattr(qp.transforms, "to_zx")

    def test_module_exports(self):
        for name in (
            "to_zx",
            "from_zx",
            "VertexType",
            "EdgeType",
            "_add_one_qubit_gate",
            "_add_two_qubit_gates",
            "_add_operations_to_graph",
            "_toffoli_clifford_t_decomp",
            "_ccz_clifford_t_decomp",
        ):
            assert hasattr(conv, name)

    def test_from_zx_is_plain_callable(self):
        # from_zx is not a transform dispatcher; it returns a QuantumScript.
        assert callable(from_zx)
        assert isinstance(from_zx(make_single_qubit_graph()), qp.tape.QuantumScript)
