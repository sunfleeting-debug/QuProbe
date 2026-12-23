# === Segment 0 ===
import pytest
from qiskit.visualization.circuit.text import TextDrawing

def test_merge_lines_equal_chars_s0_1():
    assert TextDrawing.merge_lines('││', '││') == '││'
    assert TextDrawing.merge_lines('──', '──') == '──'

def test_merge_lines_topc_in_cross_and_botc_space_s0_2():
    assert TextDrawing.merge_lines('┼', ' ') == '│'
    assert TextDrawing.merge_lines('╪', ' ') == '│'

def test_merge_lines_topc_space_s0_3():
    assert TextDrawing.merge_lines(' ', '│') == '│'
    assert TextDrawing.merge_lines(' ', '─') == '─'

def test_merge_lines_topc_tee_and_botc_in_set_icod_top_s0_4():
    assert TextDrawing.merge_lines('┬', ' ', icod='top') == '┬'
    assert TextDrawing.merge_lines('┬', '║', icod='top') == '┬'
    assert TextDrawing.merge_lines('┬', '│', icod='top') == '┬'
    assert TextDrawing.merge_lines('╥', ' ', icod='top') == '╥'
    assert TextDrawing.merge_lines('╥', '║', icod='top') == '╥'
    assert TextDrawing.merge_lines('╥', '│', icod='top') == '╥'

def test_merge_lines_topc_tee_botc_space_icod_bot_s0_5():
    assert TextDrawing.merge_lines('┬', ' ', icod='bot') == '│'
    assert TextDrawing.merge_lines('╥', ' ', icod='bot') == '║'

def test_merge_lines_topc_tee_or_bar_botc_double_horizontal_s0_6():
    assert TextDrawing.merge_lines('┬', '═') == '╪'
    assert TextDrawing.merge_lines('│', '═') == '╪'

def test_merge_lines_topc_tee_or_bar_botc_horizontal_s0_7():
    assert TextDrawing.merge_lines('┬', '─') == '┼'
    assert TextDrawing.merge_lines('│', '─') == '┼'

def test_merge_lines_topc_corner_or_bar_or_shade_botc_space_icod_top_s0_8():
    for topc in '└┘║│░':
        assert TextDrawing.merge_lines(topc, ' ', icod='top') == topc

def test_merge_lines_topc_horizontal_botc_space_s0_9():
    assert TextDrawing.merge_lines('─', ' ', icod='top') == '─'
    assert TextDrawing.merge_lines('═', ' ', icod='top') == '═'
    assert TextDrawing.merge_lines('─', ' ', icod='bot') == ' '
    assert TextDrawing.merge_lines('═', ' ', icod='bot') == ' '

def test_merge_lines_topc_double_vertical_or_tee_botc_double_horizontal_s0_10():
    assert TextDrawing.merge_lines('║', '═') == '╬'
    assert TextDrawing.merge_lines('╥', '═') == '╬'

def test_merge_lines_topc_double_vertical_or_tee_botc_horizontal_s0_11():
    assert TextDrawing.merge_lines('║', '─') == '╫'
    assert TextDrawing.merge_lines('╥', '─') == '╫'

def test_merge_lines_topc_double_vertical_or_cross_botc_space_s0_12():
    for topc in '║╫╬':
        assert TextDrawing.merge_lines(topc, ' ') == '║'

def test_merge_lines_topc_bar_or_cross_botc_space_s0_13():
    for topc in '│┼╪':
        assert TextDrawing.merge_lines(topc, ' ') == '│'

def test_merge_lines_corner_joins_icod_top_s0_14():
    assert TextDrawing.merge_lines('└', '┌', icod='top') == '├'
    assert TextDrawing.merge_lines('┘', '┐', icod='top') == '┤'

def test_merge_lines_botc_corner_icod_top_s0_15():
    assert TextDrawing.merge_lines('│', '┐', icod='top') == '┬'
    assert TextDrawing.merge_lines('│', '┌', icod='top') == '┬'

def test_merge_lines_topc_corner_botc_horizontal_icod_top_s0_16():
    assert TextDrawing.merge_lines('┘', '─', icod='top') == '┴'
    assert TextDrawing.merge_lines('└', '─', icod='top') == '┴'

def test_merge_lines_botc_space_icod_top_s0_17():
    assert TextDrawing.merge_lines('X', ' ', icod='top') == 'X'

def test_merge_lines_else_branch_s0_18():
    assert TextDrawing.merge_lines('X', 'Y') == 'Y'
    assert TextDrawing.merge_lines('X', 'Y', icod='bot') == 'Y'
    assert TextDrawing.merge_lines('└', '┌', icod='bot') == '┌'
    assert TextDrawing.merge_lines('┘', '┐', icod='bot') == '┐'
    assert TextDrawing.merge_lines('│', '┐', icod='bot') == '┐'
    assert TextDrawing.merge_lines('┘', '─', icod='bot') == '─'

def test_merge_lines_multiple_chars_s0_19():
    assert TextDrawing.merge_lines('┼┬│', ' ─═') == '│┼╪'
    assert TextDrawing.merge_lines('└┘║', '┌┐ ') == '├┤║'
    assert TextDrawing.merge_lines('─═║', '  ═') == '─═╬'
    assert TextDrawing.merge_lines('X Y', 'Z W') == 'Z W'

# === Segment 1 ===
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.classical import expr
from qiskit.visualization.circuit.text import TextDrawing
from qiskit.visualization.circuit._utils import _get_layered_instructions

def _make_drawing(circuit, cregbundle=False, expr_len=30):
    qubits = list(circuit.qubits)
    clbits = list(circuit.clbits)
    _, _, nodes = _get_layered_instructions(circuit)
    drawing = TextDrawing(qubits, clbits, nodes, circuit, cregbundle=cregbundle, expr_len=expr_len)
    drawing._wire_map = {bit: i for i, bit in enumerate(qubits + clbits)}
    return drawing

def test_add_control_flow_if_else_expr_condition_s1_1():
    """Exercise the expr.Expr condition branch (lines 1315-1350) and the
    IfElseOp middle box (lines 1380-1385)."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.if_test(expr.equal(cr, 1)) as else_:
        qc.x(0)
    with else_:
        qc.x(1)
    drawing = _make_drawing(qc)
    layers = []
    node = drawing.nodes[0][0]
    drawing.add_control_flow(node, layers, drawing._wire_map)
    assert drawing._expr_text != ''
    assert 'c' in drawing._expr_text
    assert len(layers) > 0

def test_add_control_flow_expr_text_truncation_s1_2():
    """Exercise the truncation branch (lines 1349-1350) with a small expr_len."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.if_test(expr.equal(cr, 1)):
        qc.x(0)
    drawing = _make_drawing(qc, expr_len=3)
    layers = []
    node = drawing.nodes[0][0]
    drawing.add_control_flow(node, layers, drawing._wire_map)
    assert drawing._expr_text.endswith('...')
    assert len(drawing._expr_text) == 6

def test_add_control_flow_while_loop_expr_condition_s1_3():
    """Exercise WhileLoopOp with an expr.Expr condition."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.while_loop(expr.equal(cr, 0)):
        qc.x(0)
    drawing = _make_drawing(qc)
    layers = []
    node = drawing.nodes[0][0]
    drawing.add_control_flow(node, layers, drawing._wire_map)
    assert drawing._expr_text != ''
    assert len(layers) > 0

def test_add_control_flow_switch_case_expr_target_s1_4():
    """Exercise SwitchCaseOp with an expr.Expr target (lines 1315, 1343, 1361-1363)."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.switch(expr.bit_and(cr, 1)) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.x(1)
    drawing = _make_drawing(qc)
    layers = []
    node = drawing.nodes[0][0]
    drawing.add_control_flow(node, layers, drawing._wire_map)
    assert drawing._expr_text != ''
    assert len(layers) > 0

def test_add_control_flow_switch_case_clbit_target_s1_5():
    """Exercise SwitchCaseOp with a Clbit target (non-expr branch, line 1352)."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.x(1)
    drawing = _make_drawing(qc)
    layers = []
    node = drawing.nodes[0][0]
    drawing.add_control_flow(node, layers, drawing._wire_map)
    assert len(layers) > 0

def test_add_control_flow_nested_control_flow_s1_6():
    """Exercise the nested ControlFlowOp recursion branch (lines 1394-1398)."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.if_test(expr.equal(cr, 1)):
        with qc.if_test(expr.equal(cr, 2)):
            qc.x(0)
    drawing = _make_drawing(qc)
    layers = []
    node = drawing.nodes[0][0]
    drawing.add_control_flow(node, layers, drawing._wire_map)
    assert len(layers) > 0

def test_add_control_flow_cregbundle_branch_s1_7():
    """Exercise the cregbundle branch (lines 1372-1376) where inner clbit
    belongs to a register."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.if_test(expr.equal(cr, 1)):
        qc.measure(0, 0)
    drawing = _make_drawing(qc, cregbundle=True)
    drawing._wire_map[cr] = len(qr)
    layers = []
    node = drawing.nodes[0][0]
    drawing.add_control_flow(node, layers, drawing._wire_map)
    assert len(layers) > 0

def test_add_control_flow_plain_if_else_no_expr_s1_8():
    """Exercise the non-expr branch (line 1352) with a plain IfElseOp."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.if_test((cr[0], 1)) as else_:
        qc.x(0)
    with else_:
        qc.x(1)
    drawing = _make_drawing(qc)
    layers = []
    node = drawing.nodes[0][0]
    drawing.add_control_flow(node, layers, drawing._wire_map)
    assert len(layers) > 0

def test_add_control_flow_for_loop_s1_9():
    """Exercise ForLoopOp through add_control_flow."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    with qc.for_loop(range(3)):
        qc.x(0)
    drawing = _make_drawing(qc)
    layers = []
    node = drawing.nodes[0][0]
    drawing.add_control_flow(node, layers, drawing._wire_map)
    assert len(layers) > 0

# === Segment 2 ===
import sys
import types
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.visualization.circuit.text import TextDrawing

def _make_drawing_s2(circuit, line_length=None, vertical_compression='high', initial_state=True, cregbundle=False):
    """Helper to build a TextDrawing from a circuit.

    The `nodes` argument must be a list of layers, where each layer is a list
    of objects exposing `.op`, `.qargs`, `.cargs` (like DAGNode).  We build
    these from the circuit's data using a lightweight wrapper.
    """
    qubits = list(circuit.qubits)
    clbits = list(circuit.clbits)

    class _Node:

        def __init__(self, instruction):
            self.op = instruction.operation
            self.qargs = tuple(instruction.qubits)
            self.cargs = tuple(instruction.clbits)
    nodes = [[_Node(instruction)] for instruction in circuit.data]
    return TextDrawing(qubits, clbits, nodes, circuit, line_length=line_length, vertical_compression=vertical_compression, initial_state=initial_state, cregbundle=cregbundle)

def test_lines_line_length_none_uses_self_line_length_s2_1():
    """Line 819-820: line_length is None -> use self.line_length."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    drawing = _make_drawing_s2(qc, line_length=100)
    lines = drawing.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0
    assert all((isinstance(line, str) for line in lines))

def test_lines_line_length_falsy_ipykernel_branch_s2_2(monkeypatch):
    """Lines 821-823: line_length falsy and ipykernel in sys.modules, spyder not."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    drawing = _make_drawing_s2(qc, line_length=0)
    fake_ipykernel = types.ModuleType('ipykernel')
    monkeypatch.setitem(sys.modules, 'ipykernel', fake_ipykernel)
    monkeypatch.delitem(sys.modules, 'spyder', raising=False)
    lines = drawing.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_lines_line_length_falsy_terminal_size_branch_s2_3(monkeypatch):
    """Lines 821-825: line_length falsy, no ipykernel -> get_terminal_size."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    drawing = _make_drawing_s2(qc, line_length=0)
    monkeypatch.delitem(sys.modules, 'ipykernel', raising=False)
    monkeypatch.delitem(sys.modules, 'spyder', raising=False)
    import qiskit.visualization.circuit.text as text_mod
    monkeypatch.setattr(text_mod, 'get_terminal_size', lambda: (120, 24))
    lines = drawing.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_lines_line_length_falsy_spyder_present_s2_4(monkeypatch):
    """Line 825 branch: ipykernel present but spyder also present -> terminal size."""
    qc = QuantumCircuit(2)
    qc.h(0)
    drawing = _make_drawing_s2(qc, line_length=0)
    fake_ipykernel = types.ModuleType('ipykernel')
    fake_spyder = types.ModuleType('spyder')
    monkeypatch.setitem(sys.modules, 'ipykernel', fake_ipykernel)
    monkeypatch.setitem(sys.modules, 'spyder', fake_spyder)
    import qiskit.visualization.circuit.text as text_mod
    monkeypatch.setattr(text_mod, 'get_terminal_size', lambda: (100, 24))
    lines = drawing.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_lines_no_pagination_line_length_minus_one_s2_5():
    """Lines 838-841: line_length == -1 -> no pagination, continue."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    drawing = _make_drawing_s2(qc, line_length=-1)
    lines = drawing.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0
    joined = '\n'.join(lines)
    assert '»' not in joined
    assert '«' not in joined

def test_lines_pagination_break_branch_s2_6():
    """Lines 850-862: layer_length >= rest_of_the_line -> break wire and new group."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.h(2)
    qc.cx(2, 0)
    drawing = _make_drawing_s2(qc, line_length=10)
    lines = drawing.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0
    joined = '\n'.join(lines)
    assert '»' in joined
    assert '«' in joined

def test_lines_global_phase_branch_s2_7():
    """Lines 866-867: global_phase is set -> prepend global phase line."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.global_phase = 0.5
    drawing = _make_drawing_s2(qc, line_length=-1)
    lines = drawing.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0
    assert lines[0].startswith('global phase:')

def test_lines_no_global_phase_branch_s2_8():
    """Lines 866-867: global_phase is zero -> no global phase line."""
    qc = QuantumCircuit(2)
    qc.h(0)
    drawing = _make_drawing_s2(qc, line_length=-1)
    lines = drawing.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0
    assert not lines[0].startswith('global phase:')

def test_lines_empty_circuit_s2_9():
    """Lines 819-873 with empty circuit (no nodes)."""
    qc = QuantumCircuit(2)
    drawing = _make_drawing_s2(qc, line_length=-1)
    lines = drawing.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_lines_with_classical_register_s2_10():
    """Lines 819-873 with classical register and cregbundle."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    drawing = _make_drawing_s2(qc, line_length=-1, cregbundle=True)
    lines = drawing.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_lines_initial_state_false_s2_11():
    """Lines 819-873 with initial_state=False."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    drawing = _make_drawing_s2(qc, line_length=-1, initial_state=False)
    lines = drawing.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_lines_vertical_compression_medium_s2_12():
    """Lines 819-873 with vertical_compression='medium'."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    drawing = _make_drawing_s2(qc, line_length=-1, vertical_compression='medium')
    lines = drawing.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_lines_vertical_compression_low_s2_13():
    """Lines 819-873 with vertical_compression='low'."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    drawing = _make_drawing_s2(qc, line_length=-1, vertical_compression='low')
    lines = drawing.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_lines_pagination_multiple_breaks_s2_14():
    """Lines 850-862: multiple pagination breaks with very small line_length."""
    qc = QuantumCircuit(4)
    for i in range(4):
        qc.h(i)
    for i in range(3):
        qc.cx(i, i + 1)
    drawing = _make_drawing_s2(qc, line_length=8)
    lines = drawing.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0
    joined = '\n'.join(lines)
    assert '»' in joined
    assert '«' in joined

# === Segment 3 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.visualization.circuit.text import TextDrawing

def _make_circuit():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc

class _FakeLayout:
    """Minimal stand-in exposing the initial_layout attribute TextDrawing reads."""

    def __init__(self, initial_layout):
        self.initial_layout = initial_layout

def test_textdrawing_with_layout_and_layout_present_s3_1():
    """Covers lines 723-724: with_layout=True and circuit._layout is truthy."""
    qc = _make_circuit()
    initial_layout = {'q0': 0, 'q1': 1}
    qc._layout = _FakeLayout(initial_layout)
    drawing = TextDrawing(qubits=qc.qubits, clbits=qc.clbits, nodes=[], circuit=qc, with_layout=True)
    assert drawing.layout is initial_layout

def test_textdrawing_with_layout_and_layout_none_s3_2():
    """Covers lines 725-726: with_layout=True and circuit._layout is falsy."""
    qc = _make_circuit()
    qc._layout = None
    drawing = TextDrawing(qubits=qc.qubits, clbits=qc.clbits, nodes=[], circuit=qc, with_layout=True)
    assert drawing.layout is None

def test_textdrawing_without_layout_s3_3():
    """Covers the else branch: with_layout=False."""
    qc = _make_circuit()
    qc._layout = _FakeLayout({'q0': 0, 'q1': 1})
    drawing = TextDrawing(qubits=qc.qubits, clbits=qc.clbits, nodes=[], circuit=qc, with_layout=False)
    assert drawing.layout is None

def test_textdrawing_invalid_vertical_compression_s3_4():
    """Covers lines 738-739: invalid vertical_compression raises ValueError."""
    qc = _make_circuit()
    with pytest.raises(ValueError, match='Vertical compression can only be'):
        TextDrawing(qubits=qc.qubits, clbits=qc.clbits, nodes=[], circuit=qc, vertical_compression='invalid')

def test_textdrawing_valid_vertical_compression_values_s3_5():
    """Covers the valid branch of the vertical_compression check."""
    qc = _make_circuit()
    for value in ('high', 'medium', 'low'):
        drawing = TextDrawing(qubits=qc.qubits, clbits=qc.clbits, nodes=[], circuit=qc, vertical_compression=value)
        assert drawing.vertical_compression == value
