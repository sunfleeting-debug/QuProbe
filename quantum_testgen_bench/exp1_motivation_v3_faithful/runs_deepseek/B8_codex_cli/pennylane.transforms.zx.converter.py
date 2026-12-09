"""Deterministic pytest suite for the installed ``pennylane.transforms.zx.converter`` module.

All symbols are imported from the *installed* PennyLane package (never from
``target_source_readonly``).  Tests are fast, deterministic and self-contained.
"""

import sys
from collections import OrderedDict
from fractions import Fraction

import numpy as np
import pytest

import pennylane as qp
from pennylane.decomposition import gate_sets
from pennylane.exceptions import QuantumFunctionError
from pennylane.tape import QuantumScript
from pennylane.wires import Wires

import pyzx
from pyzx.graph.base import BaseGraph
from pyzx.circuit.gates import TargetMapper

from pennylane.transforms.zx import converter as zx_converter
from pennylane.transforms.zx.converter import (
    EdgeType,
    VertexType,
    _add_one_qubit_gate,
    _add_operations_to_graph,
    _add_two_qubit_gates,
    _ccz_clifford_t_decomp,
    _op_to_zx,
    _toffoli_clifford_t_decomp,
    from_zx,
    to_zx,
)

PI = np.pi
ANY_WIRES = [0, 1, 2]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _names(ops):
    return [op.name for op in ops]


def _wire_lists(ops):
    return [op.wires.tolist() for op in ops]


def _make_tape(ops, measurements=None):
    return QuantumScript(list(ops), list(measurements or []))


class _FakeGraph:
    """Minimal stand-in exposing only the two methods ``_add_two_qubit_gates`` needs."""

    def __init__(self, edge_type_value):
        self._edge_type_value = edge_type_value
        self.edge_calls = []

    def edge(self, u, v):
        self.edge_calls.append((u, v))
        return (u, v)

    def edge_type(self, edge):  # noqa: ARG002 - edge key is irrelevant for the fake
        return self._edge_type_value


def _build_diagram_graph():
    """Build a small, valid, circuit-like ZX graph: two Z spiders joined by a
    Hadamard edge, wrapped in boundary vertices (yields a ``CZ`` gate)."""
    g = pyzx.Graph(None)
    a = g.add_vertex(VertexType.BOUNDARY, 0, 0)
    b = g.add_vertex(VertexType.BOUNDARY, 1, 0)
    va = g.add_vertex(VertexType.Z, 0, 1)
    vb = g.add_vertex(VertexType.Z, 1, 1)
    c = g.add_vertex(VertexType.BOUNDARY, 0, 2)
    d = g.add_vertex(VertexType.BOUNDARY, 1, 2)

    g.add_edge(g.edge(a, va))
    g.add_edge(g.edge(b, vb))
    had = g.edge(va, vb)
    g.add_edge(had)
    g.set_edge_type(had, pyzx.utils.EdgeType.HADAMARD)
    g.add_edge(g.edge(va, c))
    g.add_edge(g.edge(vb, d))
    g.set_inputs((a, b))
    g.set_outputs((c, d))
    return g


# ---------------------------------------------------------------------------
# module structure / constants
# ---------------------------------------------------------------------------
class TestConstants:
    def test_vertex_type_values(self):
        assert VertexType.BOUNDARY == 0
        assert VertexType.Z == 1
        assert VertexType.X == 2
        assert VertexType.H_BOX == 3

    def test_vertex_type_distinct(self):
        values = {VertexType.BOUNDARY, VertexType.Z, VertexType.X, VertexType.H_BOX}
        assert len(values) == 4

    def test_edge_type_values(self):
        assert EdgeType.SIMPLE == 1
        assert EdgeType.HADAMARD == 2

    def test_edge_type_values_match_pyzx(self):
        # The copied enum must agree with the real PyZX values used by real graphs.
        assert EdgeType.SIMPLE == pyzx.utils.EdgeType.SIMPLE
        assert EdgeType.HADAMARD == pyzx.utils.EdgeType.HADAMARD

    def test_public_callables_exist(self):
        assert callable(to_zx)
        assert callable(from_zx)
        assert callable(_op_to_zx)
        assert isinstance(zx_converter.VertexType, type)
        assert isinstance(zx_converter.EdgeType, type)


# ---------------------------------------------------------------------------
# Clifford+T decompositions
# ---------------------------------------------------------------------------
class TestCliffordTDecompositions:
    TOPFOLI = [
        "Hadamard", "CNOT", "PhaseShift", "CNOT", "T", "CNOT", "PhaseShift",
        "CNOT", "T", "T", "CNOT", "Hadamard", "T", "PhaseShift", "CNOT",
    ]
    CCZ = [
        "CNOT", "PhaseShift", "CNOT", "T", "CNOT", "PhaseShift", "CNOT", "T",
        "T", "CNOT", "Hadamard", "T", "PhaseShift", "CNOT", "Hadamard",
    ]

    def test_toffoli_length_and_names(self):
        ops = _toffoli_clifford_t_decomp(list(ANY_WIRES))
        assert len(ops) == 15
        assert _names(ops) == self.TOPFOLI

    def test_ccz_length_and_names(self):
        ops = _ccz_clifford_t_decomp(list(ANY_WIRES))
        assert len(ops) == 15
        assert _names(ops) == self.CCZ

    def test_toffoli_starts_with_hadamard_on_third_wire(self):
        ops = _toffoli_clifford_t_decomp(list(ANY_WIRES))
        assert isinstance(ops[0], qp.Hadamard)
        assert ops[0].wires.tolist() == [2]

    def test_ccz_starts_with_cnot_and_ends_with_hadamard(self):
        ops = _ccz_clifford_t_decomp(list(ANY_WIRES))
        assert isinstance(ops[0], qp.CNOT)
        assert ops[0].wires.tolist() == [1, 2]
        assert isinstance(ops[-1], qp.Hadamard)
        assert ops[-1].wires.tolist() == [2]

    @pytest.mark.parametrize("decomp", [_toffoli_clifford_t_decomp, _ccz_clifford_t_decomp])
    def test_only_clifford_t_and_phaseshift_gates(self, decomp):
        ops = decomp(list(ANY_WIRES))
        assert set(_names(ops)) <= {"Hadamard", "CNOT", "T", "PhaseShift"}

    @pytest.mark.parametrize("decomp", [_toffoli_clifford_t_decomp, _ccz_clifford_t_decomp])
    def test_no_explicit_adjoint_uses_phaseshift(self, decomp):
        # Adjoint(T) must be replaced by PhaseShift(-pi/4).
        ops = decomp(list(ANY_WIRES))
        assert not any("Adjoint" in name for name in _names(ops))
        phases = [op for op in ops if op.name == "PhaseShift"]
        assert phases  # at least one phase appears
        for op in phases:
            assert op.parameters[0] == pytest.approx(-PI / 4)

    @pytest.mark.parametrize("decomp", [_toffoli_clifford_t_decomp, _ccz_clifford_t_decomp])
    def test_wires_are_respected(self, decomp):
        wires = ["a", "b", "c"]
        ops = decomp(wires)
        for op in ops:
            for wire in op.wires:
                assert wire in wires

    @pytest.mark.parametrize("decomp", [_toffoli_clifford_t_decomp, _ccz_clifford_t_decomp])
    def test_accepts_wires_object(self, decomp):
        ops = decomp(Wires(ANY_WIRES))
        assert len(ops) == 15

    def test_toffoli_and_ccz_decomps_differ(self):
        assert _names(_toffoli_clifford_t_decomp(list(ANY_WIRES))) != _names(
            _ccz_clifford_t_decomp(list(ANY_WIRES))
        )


# ---------------------------------------------------------------------------
# to_zx
# ---------------------------------------------------------------------------
class TestToZX:
    def test_returns_pyzx_graph_from_tape(self):
        g = to_zx(_make_tape([qp.CNOT(wires=[0, 1])]))
        assert isinstance(g, BaseGraph)
        assert g.num_vertices() > 0

    def test_input_output_boundaries_match_wire_count(self):
        g = to_zx(_make_tape([qp.CNOT(wires=[0, 1])]))
        assert len(g.inputs()) == 2
        assert len(g.outputs()) == 2

    def test_wires_mapped_to_consecutive_integers(self):
        tape = _make_tape([qp.CNOT(wires=["a", "b"])])
        g = to_zx(tape)
        assert set(g.qubits().values()) == {0, 1}
        assert len(g.inputs()) == 2

    def test_qnode_usage_returns_graph(self):
        dev = qp.device("default.qubit", wires=2)

        @to_zx
        @qp.qnode(device=dev)
        def circuit(p):
            qp.RZ(p[0], wires=0)
            qp.RX(p[1], wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.Z(0))

        g = circuit([0.5, 0.7])
        assert isinstance(g, BaseGraph)
        assert len(g.inputs()) == 2

    def test_operator_registration_returns_graph(self):
        g = to_zx(qp.CNOT(wires=[0, 1]))
        assert isinstance(g, BaseGraph)
        assert g.num_vertices() > 0

    def test_op_shortcut_matches_tape(self):
        g_op = _op_to_zx(qp.CNOT(wires=[0, 1]))
        g_tape = to_zx(_make_tape([qp.CNOT(wires=[0, 1])]))
        assert isinstance(g_op, BaseGraph)
        assert g_op.num_vertices() == g_tape.num_vertices()
        assert g_op.num_edges() == g_tape.num_edges()

    def test_deterministic(self):
        tape = _make_tape([qp.Hadamard(0), qp.CNOT(wires=[0, 1]), qp.T(1)])
        g1 = to_zx(tape)
        g2 = to_zx(tape)
        assert g1.num_vertices() == g2.num_vertices()
        assert g1.num_edges() == g2.num_edges()
        assert g1.qubits() == g2.qubits()

    def test_expand_measurements_adds_rotations_for_x_basis(self):
        tape = _make_tape([qp.CNOT(wires=[0, 1])], [qp.expval(qp.X(0))])
        g_plain = to_zx(tape)
        g_expand = to_zx(tape, expand_measurements=True)
        assert g_expand.num_vertices() > g_plain.num_vertices()

    def test_expand_measurements_no_change_for_z_basis(self):
        tape = _make_tape([qp.CNOT(wires=[0, 1])], [qp.expval(qp.Z(0))])
        assert to_zx(tape, expand_measurements=True).num_vertices() == to_zx(tape).num_vertices()

    @pytest.mark.parametrize(
        "op",
        [
            qp.X(0), qp.Y(0), qp.Z(0), qp.S(0), qp.T(0), qp.Hadamard(0),
            qp.RX(0.3, 0), qp.RY(0.3, 0), qp.RZ(0.3, 0), qp.PhaseShift(0.3, 0),
            qp.PauliX(0), qp.PauliY(0), qp.PauliZ(0),
            qp.CNOT(wires=[0, 1]), qp.CZ(wires=[0, 1]), qp.CY(wires=[0, 1]),
            qp.SWAP(wires=[0, 1]), qp.CH(wires=[0, 1]),
            qp.CRX(0.3, wires=[0, 1]), qp.CRY(0.3, wires=[0, 1]), qp.CRZ(0.3, wires=[0, 1]),
            qp.CCZ(wires=[0, 1, 2]), qp.Toffoli(wires=[0, 1, 2]),
        ],
    )
    def test_supported_gates_produce_graph(self, op):
        g = to_zx(op)
        assert isinstance(g, BaseGraph)
        assert g.num_vertices() > 0

    def test_toffoli_and_ccz_use_explicit_decomposition(self):
        # Toffoli/CCZ are expanded into a fixed Clifford+T decomposition.
        g_tof = to_zx(qp.Toffoli(wires=[0, 1, 2]))
        g_ccz = to_zx(qp.CCZ(wires=[0, 1, 2]))
        assert g_tof.num_vertices() == g_ccz.num_vertices()
        assert g_tof.num_vertices() > 15

    def test_requires_pyzx_when_missing(self, monkeypatch):
        monkeypatch.delitem(sys.modules, "pyzx", raising=False)

        class _Blocker:
            def find_spec(self, name, path=None, target=None):
                if name == "pyzx" or name.startswith("pyzx."):
                    raise ModuleNotFoundError("No module named 'pyzx'", name="pyzx")
                return None

        monkeypatch.setattr(sys, "meta_path", [_Blocker(), *sys.meta_path])
        with pytest.raises(ModuleNotFoundError, match="pyzx"):
            to_zx(_make_tape([qp.CNOT(wires=[0, 1])]))


# ---------------------------------------------------------------------------
# from_zx
# ---------------------------------------------------------------------------
class TestFromZX:
    def test_returns_quantum_script(self):
        g = to_zx(_make_tape([qp.CNOT(wires=[0, 1])]))
        tape = from_zx(g)
        assert isinstance(tape, QuantumScript)

    def test_round_trip_cnot(self):
        tape = from_zx(to_zx(_make_tape([qp.CNOT(wires=[0, 1])])))
        assert _names(tape.operations) == ["CNOT"]
        assert _wire_lists(tape.operations) == [[0, 1]]

    @pytest.mark.parametrize(
        "ops, expected",
        [
            ([qp.Hadamard(0)], ["Hadamard"]),
            ([qp.T(0)], ["T"]),
            ([qp.S(0)], ["S"]),
            ([qp.PauliZ(0)], ["PauliZ"]),
            ([qp.X(0)], ["PauliX"]),
            ([qp.Hadamard(0), qp.CNOT(wires=[0, 1]), qp.T(1)],
             ["Hadamard", "CNOT", "T"]),
        ],
    )
    def test_round_trip_preserves_structure(self, ops, expected):
        tape = from_zx(to_zx(_make_tape(ops)))
        assert _names(tape.operations) == expected

    def test_round_trip_quarter_phase(self):
        tape = from_zx(to_zx(_make_tape([qp.RZ(5 * PI / 4, wires=0), qp.CNOT(wires=[0, 1])])))
        assert _names(tape.operations) == ["PauliZ", "T", "CNOT"]

    def test_decompose_phases_true_gives_clifford_t(self):
        g = to_zx(_make_tape([qp.RZ(PI / 2, wires=0)]))
        tape = from_zx(g, decompose_phases=True)
        assert _names(tape.operations) == ["S"]

    def test_decompose_phases_false_gives_rotation(self):
        g = to_zx(_make_tape([qp.RZ(PI / 2, wires=0)]))
        tape = from_zx(g, decompose_phases=False)
        assert _names(tape.operations) == ["RZ"]
        assert tape.operations[0].parameters[0] == pytest.approx(PI / 2)

    def test_manual_graph_yields_cz(self):
        tape = from_zx(_build_diagram_graph())
        assert _names(tape.operations) == ["CZ"]
        assert _wire_lists(tape.operations) == [[0, 1]]

    def test_multiple_parents_raises(self):
        g = pyzx.Graph(None)
        a = g.add_vertex(VertexType.BOUNDARY, 0, 0)
        b = g.add_vertex(VertexType.Z, 0, 1)
        c = g.add_vertex(VertexType.Z, 0, 2)
        g.add_edge(g.edge(a, b))
        g.add_edge(g.edge(a, c))
        g.add_edge(g.edge(b, c))
        g.set_inputs((a,))
        g.set_outputs((c,))
        with pytest.raises(QuantumFunctionError, match="multiple parents"):
            from_zx(g)

    def test_cross_qubit_connection_raises(self):
        g = pyzx.Graph(None)
        a0 = g.add_vertex(VertexType.BOUNDARY, 0, 0)
        a1 = g.add_vertex(VertexType.BOUNDARY, 1, 0)
        v = g.add_vertex(VertexType.Z, 0, 1)
        g.add_edge(g.edge(a1, v))
        g.set_inputs((a0, a1))
        g.set_outputs((v,))
        with pytest.raises(QuantumFunctionError, match="Cross qubit"):
            from_zx(g)


# ---------------------------------------------------------------------------
# _add_one_qubit_gate
# ---------------------------------------------------------------------------
class TestAddOneQubitGate:
    @pytest.mark.parametrize(
        "param, vtype, expected",
        [
            (Fraction(1, 2), VertexType.Z, ["S"]),
            (Fraction(3, 2), VertexType.Z, ["Adjoint(S)"]),
            (Fraction(5, 2), VertexType.Z, ["S"]),
            (Fraction(1, 4), VertexType.Z, ["T"]),
            (Fraction(7, 4), VertexType.Z, ["Adjoint(T)"]),
            (Fraction(3, 4), VertexType.Z, ["PauliZ", "Adjoint(T)"]),
            (Fraction(5, 4), VertexType.Z, ["PauliZ", "T"]),
            (Fraction(1, 1), VertexType.Z, ["PauliZ"]),
            (Fraction(1, 1), VertexType.X, ["PauliX"]),
            (Fraction(1, 1), VertexType.H_BOX, ["PauliX"]),
            (Fraction(0, 1), VertexType.Z, []),
            (Fraction(0, 1), VertexType.X, []),
            (Fraction(1, 2), VertexType.X, ["RX"]),
            (Fraction(1, 4), VertexType.X, ["RX"]),
            (Fraction(1, 3), VertexType.Z, ["RZ"]),
            (Fraction(1, 3), VertexType.H_BOX, ["RX"]),
        ],
    )
    def test_decomposed_names(self, param, vtype, expected):
        result = _add_one_qubit_gate(param, vtype, 0, True)
        assert _names(result) == expected

    @pytest.mark.parametrize(
        "param, vtype, expected",
        [
            (Fraction(1, 4), VertexType.Z, ["RZ"]),
            (Fraction(1, 3), VertexType.X, ["RX"]),
            (Fraction(1, 2), VertexType.Z, ["RZ"]),
            (Fraction(0, 1), VertexType.Z, []),
            (Fraction(0, 1), VertexType.X, []),
        ],
    )
    def test_undecomposed_names(self, param, vtype, expected):
        result = _add_one_qubit_gate(param, vtype, 0, False)
        assert _names(result) == expected

    def test_rotations_use_pi_scaled_angle(self):
        result = _add_one_qubit_gate(Fraction(1, 3), VertexType.Z, 0, True)
        assert result[0].name == "RZ"
        assert result[0].parameters[0] == pytest.approx(PI / 3)

    def test_x_type_rotation_is_rx(self):
        result = _add_one_qubit_gate(Fraction(1, 4), VertexType.X, 0, True)
        assert result[0].name == "RX"
        assert result[0].parameters[0] == pytest.approx(PI / 4)

    def test_undecomposed_rotation_uses_pi_scaled_angle(self):
        result = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, False)
        assert result[0].parameters[0] == pytest.approx(PI / 4)

    @pytest.mark.parametrize("param", [Fraction(1, 2), Fraction(3, 4), Fraction(1, 1), Fraction(1, 3)])
    def test_operations_act_on_requested_wire(self, param):
        for decompose in (True, False):
            result = _add_one_qubit_gate(param, VertexType.Z, 5, decompose)
            for op in result:
                assert op.wires.tolist() == [5]

    def test_zero_phase_adds_nothing(self):
        assert _add_one_qubit_gate(Fraction(0, 1), VertexType.Z, 3, True) == []
        assert _add_one_qubit_gate(Fraction(0, 1), VertexType.Z, 3, False) == []


# ---------------------------------------------------------------------------
# _add_two_qubit_gates
# ---------------------------------------------------------------------------
class TestAddTwoQubitGates:
    def test_two_z_hadamard_yields_cz(self):
        result = _add_two_qubit_gates(_FakeGraph(EdgeType.HADAMARD), 1, 2, VertexType.Z,
                                      VertexType.Z, 0, 1)
        assert _names(result) == ["CZ"]
        assert _wire_lists(result) == [[1, 0]]

    def test_two_x_hadamard_yields_h_cnot_h(self):
        result = _add_two_qubit_gates(_FakeGraph(EdgeType.HADAMARD), 1, 2, VertexType.X,
                                      VertexType.X, 0, 1)
        assert _names(result) == ["Hadamard", "CNOT", "Hadamard"]
        assert _wire_lists(result) == [[1], [1, 0], [1]]

    @pytest.mark.parametrize("t1, t2", [(VertexType.Z, VertexType.X), (VertexType.X, VertexType.Z)])
    def test_mixed_simple_yields_cnot(self, t1, t2):
        result = _add_two_qubit_gates(_FakeGraph(EdgeType.SIMPLE), 1, 2, t1, t2, 0, 1)
        assert _names(result) == ["CNOT"]
        assert _wire_lists(result) == [[0, 1]]

    @pytest.mark.parametrize("t1, t2", [(VertexType.Z, VertexType.Z), (VertexType.X, VertexType.X)])
    def test_same_type_simple_raises(self, t1, t2):
        with pytest.raises(QuantumFunctionError, match="circuit representation"):
            _add_two_qubit_gates(_FakeGraph(EdgeType.SIMPLE), 1, 2, t1, t2, 0, 1)

    @pytest.mark.parametrize("t1, t2", [(VertexType.Z, VertexType.X), (VertexType.X, VertexType.Z)])
    def test_mixed_hadamard_raises(self, t1, t2):
        with pytest.raises(QuantumFunctionError, match="Hadamard edge"):
            _add_two_qubit_gates(_FakeGraph(EdgeType.HADAMARD), 1, 2, t1, t2, 0, 1)

    def test_queries_edge_between_vertex_and_neighbor(self):
        g = _FakeGraph(EdgeType.SIMPLE)
        _add_two_qubit_gates(g, 7, 9, VertexType.Z, VertexType.X, 0, 1)
        assert (7, 9) in g.edge_calls


# ---------------------------------------------------------------------------
# _add_operations_to_graph
# ---------------------------------------------------------------------------
class TestAddOperationsToGraph:
    @staticmethod
    def _mapper(num_wires):
        g = pyzx.Graph(None)
        q_mapper = TargetMapper()
        for i in range(num_wires):
            vertex = g.add_vertex(VertexType.BOUNDARY, i, 0)
            q_mapper.set_prev_vertex(i, vertex)
            q_mapper.add_label(i, 1)
        return g, q_mapper, TargetMapper()

    def test_unsupported_gate_raises(self):
        graph, q_mapper, c_mapper = self._mapper(1)
        tape = _make_tape([qp.RZ(0.5, wires=0)])
        with pytest.raises(QuantumFunctionError, match="PyZX does not support"):
            _add_operations_to_graph(tape, graph, {}, q_mapper, c_mapper)

    def test_supported_gate_adds_vertices(self):
        graph, q_mapper, c_mapper = self._mapper(2)
        tape = _make_tape([qp.CNOT(wires=[0, 1])])
        before = graph.num_vertices()
        _add_operations_to_graph(
            tape, graph, {"CNOT": pyzx.circuit.gates.CNOT}, q_mapper, c_mapper
        )
        assert graph.num_vertices() > before

    def test_parameters_converted_to_fractions_of_pi(self):
        graph, q_mapper, c_mapper = self._mapper(1)
        tape = _make_tape([qp.RZ(PI / 2, wires=0)])
        _add_operations_to_graph(
            tape, graph, {"RZ": pyzx.circuit.gates.ZPhase}, q_mapper, c_mapper
        )
        phases = list(graph.phases().values())
        assert Fraction(1, 2) in phases


# ---------------------------------------------------------------------------
# additional edge cases / behavioural invariants
# ---------------------------------------------------------------------------
class TestToZXExtra:
    def test_empty_tape_yields_empty_graph(self):
        g = to_zx(QuantumScript([]))
        assert isinstance(g, BaseGraph)
        assert g.num_vertices() == 0
        assert g.inputs() == ()
        assert g.outputs() == ()

    def test_three_wire_boundaries(self):
        g = to_zx(_make_tape([qp.CNOT(wires=[0, 1]), qp.Hadamard(2)]))
        assert len(g.inputs()) == 3
        assert len(g.outputs()) == 3
        assert set(g.qubits().values()) == {0, 1, 2}

    def test_reordered_wires_map_to_distinct_qubits(self):
        tape = _make_tape([qp.CNOT(wires=[2, 0]), qp.Hadamard(1)])
        g = to_zx(tape)
        assert len(g.inputs()) == 3
        assert set(g.qubits().values()) == {0, 1, 2}

    def test_transform_kwarg_expand_measurements_on_qnode(self):
        def circuit():
            qp.RX(0.3, wires=0)
            return qp.expval(qp.X(0))

        g_plain = to_zx(circuit)()
        g_expand = to_zx(circuit, expand_measurements=True)()
        assert isinstance(g_plain, BaseGraph)
        assert isinstance(g_expand, BaseGraph)
        assert g_expand.num_vertices() > g_plain.num_vertices()


class TestFromZXExtra:
    def test_mixed_simple_spiders_yield_cnot(self):
        g = pyzx.Graph(None)
        a = g.add_vertex(VertexType.BOUNDARY, 0, 0)
        b = g.add_vertex(VertexType.BOUNDARY, 1, 0)
        va = g.add_vertex(VertexType.X, 0, 1)
        vb = g.add_vertex(VertexType.Z, 1, 1)
        c = g.add_vertex(VertexType.BOUNDARY, 0, 2)
        d = g.add_vertex(VertexType.BOUNDARY, 1, 2)
        g.add_edge(g.edge(a, va))
        g.add_edge(g.edge(b, vb))
        g.add_edge(g.edge(va, vb))
        g.add_edge(g.edge(va, c))
        g.add_edge(g.edge(vb, d))
        g.set_inputs((a, b))
        g.set_outputs((c, d))

        tape = from_zx(g)
        assert _names(tape.operations) == ["CNOT"]
        assert _wire_lists(tape.operations) == [[1, 0]]

    def test_h_box_vertex_yields_rx(self):
        g = pyzx.Graph(None)
        a = g.add_vertex(VertexType.BOUNDARY, 0, 0)
        v = g.add_vertex(VertexType.H_BOX, 0, 1)
        c = g.add_vertex(VertexType.BOUNDARY, 0, 2)
        g.add_edge(g.edge(a, v))
        g.add_edge(g.edge(v, c))
        g.set_inputs((a,))
        g.set_outputs((c,))
        g.set_phase(v, Fraction(1, 2))

        tape = from_zx(g)
        assert _names(tape.operations) == ["RX"]
        assert tape.operations[0].parameters[0] == pytest.approx(PI / 2)

    def test_identity_graph_yields_no_operations(self):
        g = pyzx.Graph(None)
        a = g.add_vertex(VertexType.BOUNDARY, 0, 0)
        c = g.add_vertex(VertexType.BOUNDARY, 0, 2)
        g.add_edge(g.edge(a, c))
        g.set_inputs((a,))
        g.set_outputs((c,))
        assert from_zx(g).operations == []

    def test_multi_gate_round_trip_preserves_order(self):
        ops = [qp.Hadamard(0), qp.CNOT(wires=[0, 1]), qp.T(1), qp.S(0), qp.CZ(wires=[0, 1])]
        tape = from_zx(to_zx(_make_tape(ops)))
        assert _names(tape.operations) == ["Hadamard", "CNOT", "T", "S", "CZ"]

    def test_zero_phase_z_spider_produces_no_gate(self):
        g = pyzx.Graph(None)
        a = g.add_vertex(VertexType.BOUNDARY, 0, 0)
        b = g.add_vertex(VertexType.Z, 0, 1)
        c = g.add_vertex(VertexType.BOUNDARY, 0, 2)
        g.add_edge(g.edge(a, b))
        g.add_edge(g.edge(b, c))
        g.set_inputs((a,))
        g.set_outputs((c,))
        assert from_zx(g).operations == []


class TestAddOneQubitBoundaryType:
    @pytest.mark.parametrize(
        "param, decompose, expected, angle",
        [
            (Fraction(1, 1), True, ["PauliX"], None),
            (Fraction(1, 3), True, ["RX"], PI / 3),
            (Fraction(1, 4), True, ["RX"], PI / 4),
            (Fraction(1, 2), True, ["RX"], PI / 2),
            (Fraction(0, 1), True, [], None),
            (Fraction(1, 1), False, ["RX"], PI),
            (Fraction(1, 3), False, ["RX"], PI / 3),
            (Fraction(0, 1), False, [], None),
        ],
    )
    def test_boundary_type_branches(self, param, decompose, expected, angle):
        result = _add_one_qubit_gate(param, VertexType.BOUNDARY, 0, decompose)
        assert _names(result) == expected
        if angle is not None:
            assert result[0].parameters[0] == pytest.approx(angle)


class TestRoundTripInvariants:
    def test_rx_angle_is_preserved(self):
        tape = from_zx(to_zx(_make_tape([qp.RX(0.3, wires=0)])))
        assert _names(tape.operations) == ["RX"]
        assert tape.operations[0].parameters[0] == pytest.approx(0.3, abs=1e-6)

    def test_rz_three_quarter_phase_decomposes(self):
        tape = from_zx(to_zx(_make_tape([qp.RZ(3 * PI / 4, wires=0)])))
        assert _names(tape.operations) == ["PauliZ", "Adjoint(T)"]

    def test_rz_three_quarter_phase_undecomposed_value(self):
        tape = from_zx(to_zx(_make_tape([qp.RZ(3 * PI / 4, wires=0)])), decompose_phases=False)
        assert _names(tape.operations) == ["RZ"]
        assert tape.operations[0].parameters[0] == pytest.approx(3 * PI / 4, abs=1e-6)

    def test_phase_shift_pi_over_four_becomes_t(self):
        tape = from_zx(to_zx(_make_tape([qp.PhaseShift(PI / 4, wires=0)])))
        assert _names(tape.operations) == ["T"]

    def test_boundary_count_invariant_for_larger_circuit(self):
        ops = [
            qp.Hadamard(0), qp.CNOT(wires=[0, 1]), qp.RX(0.4, 2),
            qp.CZ(wires=[1, 2]), qp.T(0), qp.SWAP(wires=[0, 2]),
        ]
        g = to_zx(_make_tape(ops))
        assert len(g.inputs()) == len(g.outputs()) == 3


class TestOperatorShortcut:
    def test_op_to_zx_accepts_expand_measurements(self):
        g = _op_to_zx(qp.CNOT(wires=[0, 1]), expand_measurements=True)
        assert isinstance(g, BaseGraph)

    def test_op_to_zx_default_matches_tape(self):
        g = _op_to_zx(qp.Hadamard(0))
        assert g.num_vertices() == to_zx(_make_tape([qp.Hadamard(0)])).num_vertices()

    def test_shortcut_returns_graph_for_each_operator(self):
        for op in (qp.X(0), qp.CNOT(wires=[0, 1]), qp.Toffoli(wires=[0, 1, 2])):
            assert isinstance(_op_to_zx(op), BaseGraph)


class TestReturnTypes:
    def test_one_qubit_gate_returns_operators(self):
        for op in _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, True):
            assert isinstance(op, qp.operation.Operator)

    def test_two_qubit_gates_return_operators(self):
        ops = _add_two_qubit_gates(
            _FakeGraph(EdgeType.HADAMARD), 1, 2, VertexType.X, VertexType.X, 0, 1
        )
        assert all(isinstance(op, qp.operation.Operator) for op in ops)

    def test_decomposition_returns_operators(self):
        for op in _toffoli_clifford_t_decomp(list(ANY_WIRES)):
            assert isinstance(op, qp.operation.Operator)
        for op in _ccz_clifford_t_decomp(list(ANY_WIRES)):
            assert isinstance(op, qp.operation.Operator)
