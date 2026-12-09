# === Segment 0 ===
import numpy as np
import pytest
from fractions import Fraction
import pennylane as qp
from pennylane.operation import Operator
from pennylane.tape import QuantumScript
from pennylane.wires import Wires
from pennylane.exceptions import QuantumFunctionError
from pennylane.transforms.zx.converter import _toffoli_clifford_t_decomp, _ccz_clifford_t_decomp, VertexType, EdgeType, to_zx, _op_to_zx, _add_operations_to_graph, from_zx, _add_one_qubit_gate, _add_two_qubit_gates

def test_toffoli_clifford_t_decomp_returns_list_s0_1():
    ops = _toffoli_clifford_t_decomp([0, 1, 2])
    assert isinstance(ops, list)
    assert len(ops) == 15

def test_toffoli_clifford_t_decomp_uses_correct_wires_s0_2():
    ops = _toffoli_clifford_t_decomp([0, 1, 2])
    for op in ops:
        for w in op.wires:
            assert w in (0, 1, 2)

def test_toffoli_clifford_t_decomp_contains_phaseshift_neg_pi_over_4_s0_3():
    ops = _toffoli_clifford_t_decomp([0, 1, 2])
    phaseshifts = [op for op in ops if op.name == 'PhaseShift']
    assert len(phaseshifts) == 3
    for op in phaseshifts:
        assert np.isclose(op.parameters[0], -np.pi / 4)

def test_toffoli_clifford_t_decomp_contains_t_gates_s0_4():
    ops = _toffoli_clifford_t_decomp([0, 1, 2])
    t_gates = [op for op in ops if op.name == 'T']
    assert len(t_gates) == 4

def test_toffoli_clifford_t_decomp_arbitrary_wires_s0_5():
    ops = _toffoli_clifford_t_decomp(['a', 'b', 'c'])
    assert all((op.wires[0] in ('a', 'b', 'c') for op in ops))

def test_ccz_clifford_t_decomp_returns_list_s0_6():
    ops = _ccz_clifford_t_decomp([0, 1, 2])
    assert isinstance(ops, list)
    assert len(ops) == 15

def test_ccz_clifford_t_decomp_uses_correct_wires_s0_7():
    ops = _ccz_clifford_t_decomp([0, 1, 2])
    for op in ops:
        for w in op.wires:
            assert w in (0, 1, 2)

def test_ccz_clifford_t_decomp_contains_phaseshift_neg_pi_over_4_s0_8():
    ops = _ccz_clifford_t_decomp([0, 1, 2])
    phaseshifts = [op for op in ops if op.name == 'PhaseShift']
    assert len(phaseshifts) == 3
    for op in phaseshifts:
        assert np.isclose(op.parameters[0], -np.pi / 4)

def test_ccz_clifford_t_decomp_contains_hadamard_s0_9():
    ops = _ccz_clifford_t_decomp([0, 1, 2])
    hadamards = [op for op in ops if op.name == 'Hadamard']
    assert len(hadamards) == 2

def test_vertex_type_values_s0_10():
    assert VertexType.BOUNDARY == 0
    assert VertexType.Z == 1
    assert VertexType.X == 2
    assert VertexType.H_BOX == 3

def test_edge_type_values_s0_11():
    assert EdgeType.SIMPLE == 1
    assert EdgeType.HADAMARD == 2

def test_add_one_qubit_gate_zero_param_returns_empty_s0_12():
    assert _add_one_qubit_gate(Fraction(0), VertexType.Z, 0, True) == []
    assert _add_one_qubit_gate(Fraction(0), VertexType.X, 0, False) == []

def test_add_one_qubit_gate_z_param_one_returns_pauli_z_s0_13():
    ops = _add_one_qubit_gate(Fraction(1), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'PauliZ'

def test_add_one_qubit_gate_x_param_one_returns_pauli_x_s0_14():
    ops = _add_one_qubit_gate(Fraction(1), VertexType.X, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'PauliX'

def test_add_one_qubit_gate_z_half_returns_s_s0_15():
    ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'S'

def test_add_one_qubit_gate_z_three_halves_returns_adjoint_s_s0_16():
    ops = _add_one_qubit_gate(Fraction(3, 2), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'Adjoint(S)'

def test_add_one_qubit_gate_z_quarter_returns_t_s0_17():
    ops = _add_one_qubit_gate(Fraction(1, 4), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'T'

def test_add_one_qubit_gate_z_seven_quarters_returns_adjoint_t_s0_18():
    ops = _add_one_qubit_gate(Fraction(7, 4), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'Adjoint(T)'

def test_add_one_qubit_gate_z_three_quarters_returns_z_and_adjoint_t_s0_19():
    ops = _add_one_qubit_gate(Fraction(3, 4), VertexType.Z, 0, True)
    assert len(ops) == 2
    assert ops[0].name == 'PauliZ'
    assert ops[1].name == 'Adjoint(T)'

def test_add_one_qubit_gate_z_five_quarters_returns_z_and_t_s0_20():
    ops = _add_one_qubit_gate(Fraction(5, 4), VertexType.Z, 0, True)
    assert len(ops) == 2
    assert ops[0].name == 'PauliZ'
    assert ops[1].name == 'T'

def test_add_one_qubit_gate_z_arbitrary_param_returns_rz_s0_21():
    ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.Z, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'RZ'
    assert np.isclose(ops[0].parameters[0], np.pi / 3)

def test_add_one_qubit_gate_x_arbitrary_param_returns_rx_s0_22():
    ops = _add_one_qubit_gate(Fraction(1, 3), VertexType.X, 0, True)
    assert len(ops) == 1
    assert ops[0].name == 'RX'
    assert np.isclose(ops[0].parameters[0], np.pi / 3)

def test_add_one_qubit_gate_no_decompose_returns_rz_s0_23():
    ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.Z, 0, False)
    assert len(ops) == 1
    assert ops[0].name == 'RZ'

def test_add_one_qubit_gate_no_decompose_x_returns_rx_s0_24():
    ops = _add_one_qubit_gate(Fraction(1, 2), VertexType.X, 0, False)
    assert len(ops) == 1
    assert ops[0].name == 'RX'

class _FakeGraph:
    """Minimal fake graph for testing _add_two_qubit_gates."""

    def __init__(self, edge_type_value):
        self._edge_type = edge_type_value

    def edge(self, v, w):
        return (v, w)

    def edge_type(self, edge):
        return self._edge_type

def test_add_two_qubit_gates_zz_hadamard_returns_cz_s0_25():
    graph = _FakeGraph(EdgeType.HADAMARD)
    ops = _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.Z, 0, 1)
    assert len(ops) == 1
    assert ops[0].name == 'CZ'

def test_add_two_qubit_gates_xx_hadamard_returns_h_cnot_h_s0_26():
    graph = _FakeGraph(EdgeType.HADAMARD)
    ops = _add_two_qubit_gates(graph, 0, 1, VertexType.X, VertexType.X, 0, 1)
    assert len(ops) == 3
    assert ops[0].name == 'Hadamard'
    assert ops[1].name == 'CNOT'
    assert ops[2].name == 'Hadamard'

def test_add_two_qubit_gates_same_type_simple_edge_raises_s0_27():
    graph = _FakeGraph(EdgeType.SIMPLE)
    with pytest.raises(QuantumFunctionError):
        _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.Z, 0, 1)

def test_add_two_qubit_gates_different_type_simple_returns_cnot_s0_28():
    graph = _FakeGraph(EdgeType.SIMPLE)
    ops = _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.X, 0, 1)
    assert len(ops) == 1
    assert ops[0].name == 'CNOT'

def test_add_two_qubit_gates_different_type_hadamard_raises_s0_29():
    graph = _FakeGraph(EdgeType.HADAMARD)
    with pytest.raises(QuantumFunctionError):
        _add_two_qubit_gates(graph, 0, 1, VertexType.Z, VertexType.X, 0, 1)

def test_add_operations_to_graph_unsupported_gate_raises_s0_30():
    tape = QuantumScript([qp.Rot(0.1, 0.2, 0.3, wires=0)])
    graph = None
    gate_types = {'PauliX': None}
    q_mapper = None
    c_mapper = None
    with pytest.raises(QuantumFunctionError):
        _add_operations_to_graph(tape, graph, gate_types, q_mapper, c_mapper)
pyzx = pytest.importorskip('pyzx')

def _run_to_zx(tape, **kwargs):
    """Helper: run to_zx transform and return the resulting graph.

    The transform is decorated with @partial(transform, is_informative=True).
    Depending on the PennyLane version, calling it may return either:
      - a (tapes, fn) tuple, or
      - the transformed result directly (a GraphS object).
    This helper handles both cases.
    """
    result = to_zx(tape, **kwargs)
    if isinstance(result, tuple) and len(result) == 2 and callable(result[1]):
        tapes, fn = result
        return fn(tapes)
    return result

def test_to_zx_simple_circuit_returns_graph_s0_31():
    tape = QuantumScript([qp.Hadamard(0), qp.CNOT([0, 1])])
    graph = _run_to_zx(tape)
    assert graph is not None
    assert len(graph.inputs()) == 2
    assert len(graph.outputs()) == 2

def test_to_zx_empty_circuit_s0_32():
    tape = QuantumScript([])
    graph = _run_to_zx(tape)
    assert graph is not None

def test_to_zx_with_measurements_s0_33():
    tape = QuantumScript([qp.Hadamard(0)], [qp.measure(0)])
    graph = _run_to_zx(tape)
    assert graph is not None

def test_to_zx_expand_measurements_s0_34():
    tape = QuantumScript([qp.Hadamard(0)], [qp.measure(0)])
    graph = _run_to_zx(tape, expand_measurements=True)
    assert graph is not None

def test_to_zx_toffoli_expansion_s0_35():
    tape = QuantumScript([qp.Toffoli([0, 1, 2])])
    graph = _run_to_zx(tape)
    assert graph is not None

def test_to_zx_ccz_expansion_s0_36():
    tape = QuantumScript([qp.CCZ([0, 1, 2])])
    graph = _run_to_zx(tape)
    assert graph is not None

def test_op_to_zx_single_operator_s0_37():
    op = qp.Hadamard(0)
    result = _op_to_zx(op)
    if isinstance(result, tuple) and len(result) == 2 and callable(result[1]):
        tapes, fn = result
        graph = fn(tapes)
    else:
        graph = result
    assert graph is not None

def test_op_to_zx_with_expand_measurements_s0_38():
    op = qp.Hadamard(0)
    result = _op_to_zx(op, expand_measurements=True)
    if isinstance(result, tuple) and len(result) == 2 and callable(result[1]):
        tapes, fn = result
        graph = fn(tapes)
    else:
        graph = result
    assert graph is not None

def test_from_zx_roundtrip_simple_s0_39():
    tape = QuantumScript([qp.Hadamard(0), qp.CNOT([0, 1])])
    graph = _run_to_zx(tape)
    result_tape = from_zx(graph)
    assert isinstance(result_tape, QuantumScript)

def test_from_zx_roundtrip_with_phases_s0_40():
    tape = QuantumScript([qp.RZ(0.5, wires=0), qp.CNOT([0, 1])])
    graph = _run_to_zx(tape)
    result_tape = from_zx(graph)
    assert isinstance(result_tape, QuantumScript)

def test_from_zx_no_decompose_phases_s0_41():
    tape = QuantumScript([qp.RZ(0.5, wires=0)])
    graph = _run_to_zx(tape)
    result_tape = from_zx(graph, decompose_phases=False)
    assert isinstance(result_tape, QuantumScript)

def test_from_zx_empty_graph_s0_42():
    tape = QuantumScript([])
    graph = _run_to_zx(tape)
    result_tape = from_zx(graph)
    assert isinstance(result_tape, QuantumScript)

def test_from_zx_multiple_parents_raises_s0_43():
    """Construct a graph where a vertex has multiple parents to trigger error."""
    from pyzx.graph import Graph
    g = Graph(None)
    v0 = g.add_vertex(VertexType.BOUNDARY, 0, 0)
    v1 = g.add_vertex(VertexType.BOUNDARY, 1, 0)
    v2 = g.add_vertex(VertexType.Z, 0, 1)
    v3 = g.add_vertex(VertexType.BOUNDARY, 0, 2)
    g.add_edge(g.edge(v0, v2))
    g.add_edge(g.edge(v1, v2))
    g.add_edge(g.edge(v2, v3))
    g.set_inputs((v0, v1))
    g.set_outputs((v3,))
    with pytest.raises(QuantumFunctionError):
        from_zx(g)

def test_from_zx_cross_qubit_raises_s0_44():
    """Construct a graph with a cross-qubit connection to trigger error."""
    from pyzx.graph import Graph
    g = Graph(None)
    v0 = g.add_vertex(VertexType.BOUNDARY, 0, 0)
    v1 = g.add_vertex(VertexType.Z, 1, 1)
    v2 = g.add_vertex(VertexType.BOUNDARY, 1, 2)
    g.add_edge(g.edge(v0, v1))
    g.add_edge(g.edge(v1, v2))
    g.set_inputs((v0,))
    g.set_outputs((v2,))
    with pytest.raises(QuantumFunctionError):
        from_zx(g)

# === Segment 1 ===
def test_toffoli_clifford_t_decomp_wire_assignment_s1_1():
    """The Toffoli Clifford+T decomposition must apply the T gate on wire[1]
    (the middle/control wire), not wire[0].  The mutant swaps these, which
    changes the resulting ZX graph structure."""
    from pennylane.transforms.zx.converter import _toffoli_clifford_t_decomp
    import pennylane as qp
    wires = [0, 1, 2]
    decomp = _toffoli_clifford_t_decomp(wires)
    t_gates = [op for op in decomp if op.name == 'T']
    t_wires = [op.wires.tolist() for op in t_gates]
    assert t_wires == [[2], [2], [1], [0]], f'T gate wire assignment changed: {t_wires}'

# === Segment 2 ===
def test_ccz_clifford_t_decomp_final_hadamard_wire_s2_1():
    """The CCZ Clifford+T decomposition must apply the final Hadamard on
    wires[2] (the target wire), not wires[1].  The mutant swaps these,
    which changes the resulting ZX graph structure."""
    from pennylane.transforms.zx.converter import _ccz_clifford_t_decomp
    import pennylane as qp
    wires = [0, 1, 2]
    decomp = _ccz_clifford_t_decomp(wires)
    h_gates = [op for op in decomp if op.name == 'Hadamard']
    h_wires = [op.wires.tolist() for op in h_gates]
    assert h_wires == [[2], [2]], f'Hadamard gate wire assignment changed: {h_wires}'

# === Segment 3 ===
def test_to_zx_pyzx_version_boundary_0_10_s3_1():
    """The mutant changes `>= Version("0.10")` to `> Version("0.10")`.

    On pyzx 0.10.x, the original sets `_pyzx_010 = True` and uses the
    newer TargetMapper API (`add_label`), while the mutant sets it to
    False and falls into the legacy branch (`set_next_row`/`set_qubit`).
    We detect this by monkeypatching pyzx.__version__ to "0.10.0" and
    checking that the resulting ZX graph matches the one produced by
    the real (unpatched) code path.
    """
    import pyzx
    from unittest.mock import patch
    import pennylane as qp
    from pennylane.transforms.zx.converter import to_zx
    from pennylane.tape import QuantumScript
    tape = QuantumScript([qp.Hadamard(0), qp.CNOT([0, 1])])
    reference_graph = to_zx(tape)
    with patch.object(pyzx, '__version__', '0.10.0'):
        graph = to_zx(tape)
    assert graph.num_vertices() == reference_graph.num_vertices()
    assert graph.num_edges() == reference_graph.num_edges()

# === Segment 4 ===
def test_to_zx_toffoli_gate_type_mapping_s4_1():
    """The mutant maps "Toffoli" to pyzx.circuit.gates.CNOT instead of
    pyzx.circuit.gates.Tofolli.  We detect this by building a tape with a
    Toffoli gate and checking that the resulting ZX graph has the structure
    of a Toffoli (3-qubit) rather than a CNOT (2-qubit).

    The Toffoli is decomposed into Clifford+T before being added to the
    graph, so we compare the graph produced from a Toffoli tape against
    the graph produced from the equivalent explicit Clifford+T
    decomposition.  Under the mutant, the Toffoli is treated as a CNOT
    and the resulting graph differs.
    """
    import pennylane as qp
    from pennylane.transforms.zx.converter import to_zx, _toffoli_clifford_t_decomp
    from pennylane.tape import QuantumScript
    toffoli_tape = QuantumScript([qp.Toffoli(wires=[0, 1, 2])])
    toffoli_graph = to_zx(toffoli_tape)
    decomp_ops = _toffoli_clifford_t_decomp([0, 1, 2])
    decomp_tape = QuantumScript(decomp_ops)
    decomp_graph = to_zx(decomp_tape)
    assert toffoli_graph.num_vertices() == decomp_graph.num_vertices(), f'Toffoli graph has {toffoli_graph.num_vertices()} vertices, expected {decomp_graph.num_vertices()}'
    assert toffoli_graph.num_edges() == decomp_graph.num_edges(), f'Toffoli graph has {toffoli_graph.num_edges()} edges, expected {decomp_graph.num_edges()}'

# === Segment 5 ===
def test_to_zx_phase_parameter_fraction_conversion_s5_1():
    """The mutant changes `Fraction(p / np.pi)` to `Fraction(p * np.pi)`.

    For a PhaseShift gate with parameter p, the original code converts the
    parameter to a fraction of pi (p / pi), while the mutant multiplies by pi.
    We detect this by building a tape with a PhaseShift gate whose parameter
    is a rational multiple of pi, and checking that the resulting ZX graph
    matches the graph produced by the equivalent RZ gate (which uses the same
    ZPhase mapping and the same parameter conversion).

    Under the original code, PhaseShift(p) and RZ(p) produce identical graphs
    because both map to ZPhase and both convert p/pi to a fraction. Under the
    mutant, PhaseShift(p) uses p*pi while RZ(p) still uses p/pi, so the graphs
    differ.
    """
    import numpy as np
    import pennylane as qp
    from pennylane.transforms.zx.converter import to_zx
    from pennylane.tape import QuantumScript
    param = np.pi / 4
    phase_shift_tape = QuantumScript([qp.PhaseShift(param, wires=0)])
    rz_tape = QuantumScript([qp.RZ(param, wires=0)])
    phase_shift_graph = to_zx(phase_shift_tape)
    rz_graph = to_zx(rz_tape)
    assert phase_shift_graph.num_vertices() == rz_graph.num_vertices(), f'PhaseShift graph has {phase_shift_graph.num_vertices()} vertices, RZ graph has {rz_graph.num_vertices()}'
    assert phase_shift_graph.num_edges() == rz_graph.num_edges(), f'PhaseShift graph has {phase_shift_graph.num_edges()} edges, RZ graph has {rz_graph.num_edges()}'

    def _phase_values(graph):
        vals = []
        for v in graph.vertices():
            phase = graph.phase(v)
            vals.append(phase)
        return vals
    ps_phases = _phase_values(phase_shift_graph)
    rz_phases = _phase_values(rz_graph)
    assert ps_phases == rz_phases, f'PhaseShift phases {ps_phases} differ from RZ phases {rz_phases}'

# === Segment 6 ===
def test_to_zx_toffoli_gate_type_mapping_kills_mutant_s6_1():
    """Kill the mutant that maps "Toffoli" to pyzx.circuit.gates.CNOT.

    The original code maps "Toffoli" to pyzx.circuit.gates.Tofolli.  The
    Toffoli gate is normally decomposed into Clifford+T before being added
    to the graph, so the `gate_types` mapping is only consulted for the
    decomposed operations.  To exercise the mapping directly, we
    monkeypatch `_toffoli_clifford_t_decomp` to return the Toffoli
    unchanged, forcing the `gate_types` lookup to be used.

    Under the original code, the Toffoli maps to pyzx.circuit.gates.Tofolli
    (a 3-qubit gate).  Under the mutant, it maps to pyzx.circuit.gates.CNOT
    (a 2-qubit gate).  We detect the difference by comparing the resulting
    ZX graph against the graph produced by the explicit Clifford+T
    decomposition of the Toffoli, which is the correct reference.
    """
    import pennylane as qp
    from pennylane.transforms.zx import converter
    from pennylane.tape import QuantumScript
    toffoli_tape = QuantumScript([qp.Toffoli(wires=[0, 1, 2])])
    original_decomp = converter._toffoli_clifford_t_decomp

    def passthrough_decomp(wires):
        return [qp.Toffoli(wires=wires)]
    converter._toffoli_clifford_t_decomp = passthrough_decomp
    try:
        graph = converter.to_zx(toffoli_tape)
    finally:
        converter._toffoli_clifford_t_decomp = original_decomp
    decomp_ops = original_decomp([0, 1, 2])
    decomp_tape = QuantumScript(decomp_ops)
    decomp_graph = converter.to_zx(decomp_tape)
    assert graph.num_vertices() == decomp_graph.num_vertices(), f'Toffoli graph has {graph.num_vertices()} vertices, expected {decomp_graph.num_vertices()}'
    assert graph.num_edges() == decomp_graph.num_edges(), f'Toffoli graph has {graph.num_edges()} edges, expected {decomp_graph.num_edges()}'

# === Segment 7 ===
def test_to_zx_set_next_row_uses_row_one_s7_1():
    """Kill the mutant that changes `q_mapper.set_next_row(i, 1)` to `set_next_row(i, 0)`.

    The `set_next_row` call is only executed on the legacy PyZX (< 0.10) code
    path.  We monkeypatch `pyzx.__version__` to a pre-0.10 value so that the
    `else` branch runs, and we wrap the `TargetMapper` class so that we can
    record the arguments passed to `set_next_row`.

    Under the original code, `set_next_row` is called with row `1` for each
    input wire.  Under the mutant, it is called with row `0`.  We assert that
    no recorded row equals `0` (the mutant's value), which distinguishes the
    two implementations regardless of any subsequent calls made by PyZX.
    """
    import pennylane as qp
    from pennylane.transforms.zx import converter
    from pennylane.tape import QuantumScript
    import pyzx
    from pyzx.circuit.gates import TargetMapper
    recorded_rows = []
    original_set_next_row = TargetMapper.set_next_row

    def recording_set_next_row(self, qubit, row):
        recorded_rows.append((qubit, row))
        return original_set_next_row(self, qubit, row)
    original_version = pyzx.__version__
    TargetMapper.set_next_row = recording_set_next_row
    pyzx.__version__ = '0.9.0'
    try:
        tape = QuantumScript([qp.PauliX(wires=0), qp.PauliX(wires=1)])
        converter.to_zx(tape)
    finally:
        pyzx.__version__ = original_version
        TargetMapper.set_next_row = original_set_next_row
    assert recorded_rows, 'set_next_row was never called; legacy path not exercised'
    initial_rows = [row for _, row in recorded_rows]
    assert 0 not in initial_rows, f'set_next_row was called with row 0; recorded rows: {recorded_rows}'
    assert 1 in initial_rows, f'set_next_row was never called with row 1; recorded rows: {recorded_rows}'

# === Segment 8 ===
def test_to_zx_set_next_row_uses_row_one_not_two_s8_1():
    """Kill the mutant that changes `q_mapper.set_next_row(i, 1)` to `set_next_row(i, 2)`.

    The `set_next_row` call is only executed on the legacy PyZX (< 0.10) code
    path.  We monkeypatch `pyzx.__version__` to a pre-0.10 value so that the
    `else` branch runs, and we wrap the `TargetMapper` class so that we can
    record the arguments passed to `set_next_row`.

    Under the original code, the *initial* setup calls `set_next_row` with row
    `1` for each input wire.  Under the mutant, those initial calls use row `2`.
    We isolate the initial setup calls (the first call per qubit) and assert
    that they used row 1, not row 2.
    """
    import pennylane as qp
    from pennylane.transforms.zx import converter
    from pennylane.tape import QuantumScript
    import pyzx
    from pyzx.circuit.gates import TargetMapper
    recorded_rows = []
    original_set_next_row = TargetMapper.set_next_row

    def recording_set_next_row(self, qubit, row):
        recorded_rows.append((qubit, row))
        return original_set_next_row(self, qubit, row)
    original_version = pyzx.__version__
    TargetMapper.set_next_row = recording_set_next_row
    pyzx.__version__ = '0.9.0'
    try:
        tape = QuantumScript([qp.PauliX(wires=0), qp.PauliX(wires=1)])
        converter.to_zx(tape)
    finally:
        pyzx.__version__ = original_version
        TargetMapper.set_next_row = original_set_next_row
    assert recorded_rows, 'set_next_row was never called; legacy path not exercised'
    first_row_per_qubit = {}
    for qubit, row in recorded_rows:
        if qubit not in first_row_per_qubit:
            first_row_per_qubit[qubit] = row
    initial_rows = list(first_row_per_qubit.values())
    assert 2 not in initial_rows, f'initial set_next_row used row 2; first rows per qubit: {first_row_per_qubit}'
    assert all((r == 1 for r in initial_rows)), f'initial set_next_row did not use row 1; first rows per qubit: {first_row_per_qubit}'

# === Segment 9 ===
def test_to_zx_set_next_row_uses_qubit_index_not_qubit_index_plus_one_s9_1():
    """Kill the mutant that changes `q_mapper.set_next_row(i, 1)` to
    `set_next_row(i + 1, 1)`.

    The `set_next_row` call is only executed on the legacy PyZX (< 0.10) code
    path.  We monkeypatch `pyzx.__version__` to a pre-0.10 value so that the
    `else` branch runs, and we wrap `TargetMapper.set_next_row` to record the
    arguments passed to it.

    Under the original code, the *initial* setup calls `set_next_row` with the
    qubit index `i` for each input wire.  Under the mutant, those initial calls
    use `i + 1`, so the recorded qubit indices are shifted by one.  We isolate
    the initial setup calls (the first call per qubit) and assert that the
    recorded qubit indices match the actual wire indices, not wire indices + 1.
    """
    import pennylane as qp
    from pennylane.transforms.zx import converter
    from pennylane.tape import QuantumScript
    import pyzx
    from pyzx.circuit.gates import TargetMapper
    recorded_calls = []
    original_set_next_row = TargetMapper.set_next_row

    def recording_set_next_row(self, qubit, row):
        recorded_calls.append((qubit, row))
        return original_set_next_row(self, qubit, row)
    original_version = pyzx.__version__
    TargetMapper.set_next_row = recording_set_next_row
    pyzx.__version__ = '0.9.0'
    try:
        tape = QuantumScript([qp.PauliX(wires=0), qp.PauliX(wires=1), qp.PauliX(wires=2)])
        converter.to_zx(tape)
    finally:
        pyzx.__version__ = original_version
        TargetMapper.set_next_row = original_set_next_row
    assert recorded_calls, 'set_next_row was never called; legacy path not exercised'
    first_row_per_qubit = {}
    for qubit, row in recorded_calls:
        if qubit not in first_row_per_qubit:
            first_row_per_qubit[qubit] = row
    initial_qubits = sorted(first_row_per_qubit.keys())
    assert initial_qubits == [0, 1, 2], f'initial set_next_row used qubit indices {initial_qubits}; expected [0, 1, 2]. Recorded calls: {recorded_calls}'
    assert all((r == 1 for r in first_row_per_qubit.values())), f'initial set_next_row did not use row 1; first rows per qubit: {first_row_per_qubit}'

# === Segment 10 ===
def test_to_zx_phase_parameter_conversion_uses_division_by_pi_s10_1():
    """Kill the mutant that changes `Fraction(p / np.pi)` to `Fraction(p * np.pi)`
    in the ZX converter's argument construction.

    The converter maps PennyLane phase parameters (in radians) to PyZX phase
    arguments expressed as fractions of pi.  For a rotation of angle ``p`` the
    correct PyZX argument is ``p / pi``.  The mutant multiplies by pi instead,
    producing a wildly different (and generally non-rational) value.

    We monkeypatch ``Fraction`` inside the converter module to record the
    arguments it is called with, then run ``to_zx`` on a tape containing a
    rotation with a known angle.  Under the original code the recorded value
    is ``p / pi``; under the mutant it is ``p * pi``.
    """
    import numpy as np
    import pennylane as qp
    from pennylane.transforms.zx import converter
    from pennylane.tape import QuantumScript
    recorded_args = []
    original_fraction = converter.Fraction

    def recording_fraction(value):
        recorded_args.append(value)
        return original_fraction(value)
    converter.Fraction = recording_fraction
    try:
        angle = np.pi / 4
        tape = QuantumScript([qp.RZ(angle, wires=0)])
        converter.to_zx(tape)
    finally:
        converter.Fraction = original_fraction
    assert recorded_args, 'Fraction was never called; phase conversion not exercised'
    assert any((abs(float(arg) - 0.25) < 1e-09 for arg in recorded_args)), f'Expected a Fraction argument of 1/4 (angle/pi) for an RZ(pi/4) gate, but recorded arguments were {recorded_args}. The mutant multiplies by pi instead of dividing, producing pi**2/4.'
