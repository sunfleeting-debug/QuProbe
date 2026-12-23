# === Segment 0 ===
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Qubit, Clbit, Parameter
from qiskit.circuit.library import CXGate
from qiskit.visualization import circuit_drawer
from qiskit.visualization.circuit.text import TextDrawerEncodingError, DrawElement, BoxOnClWire, BoxOnQuWire, MeasureTo, MeasureFrom, MultiBox, BoxOnQuWireTop, BoxOnQuWireMid, BoxOnQuWireBot, FlowOnQuWire, FlowOnQuWireTop, FlowOnQuWireMid, FlowOnQuWireBot, BoxOnClWireTop, BoxOnClWireMid, BoxOnClWireBot, DirectOnQuWire, Barrier, Ex, ResetDisplay, Bullet, OpenBullet, DirectOnClWire, ClBullet, ClOpenBullet, EmptyWire, BreakWire, InputWire, TextDrawing, Layer, CF_LEFT, CF_MID, CF_RIGHT

def test_draw_element_defaults_s0_1_s0_1_s0_1():
    el = DrawElement('hello')
    assert el.label == 'hello'
    assert el.mid_content == 'hello'
    assert el.width == len('hello')
    assert el.top_format == '%s'
    assert el.mid_format == '%s'
    assert el.bot_format == '%s'
    assert el.top_connect == ' '
    assert el.bot_connect == ' '
    assert el.top_pad == ' '
    assert el.bot_pad == ' '
    assert el.mid_bck == ' '
    assert el.top_bck == ' '
    assert el.bot_bck == ' '
    assert el.right_fill == 0
    assert el.left_fill == 0
    assert el.layer_width == 0
    assert el.wire_label == ''

def test_draw_element_width_setter_s0_2_s0_2_s0_2():
    el = DrawElement('abc')
    el.width = 10
    assert el.width == 10
    el.width = 0
    assert el.width == len('abc')

def test_draw_element_top_mid_bot_properties_s0_3_s0_3_s0_3():
    el = DrawElement('X')
    el.width = 3
    el.layer_width = 5
    top = el.top
    mid = el.mid
    bot = el.bot
    assert len(top) == 5
    assert len(mid) == 5
    assert len(bot) == 5
    assert 'X' in mid

def test_draw_element_length_property_s0_4_s0_4_s0_4():
    el = DrawElement('abc')
    el.width = 5
    el.layer_width = 7
    assert el.length == max(len(el.top), len(el.mid), len(el.bot))

def test_draw_element_connect_sets_connectors_s0_5_s0_5_s0_5():
    el = DrawElement('X')
    el.top_connector = {'│': '┴'}
    el.bot_connector = {'│': '┬'}
    el.connect('│', ['top', 'bot'])
    assert el.top_connect == '┴'
    assert el.bot_connect == '┬'

def test_draw_element_connect_with_label_s0_6_s0_6_s0_6():
    el = DrawElement('X')
    el.connect('│', ['top'], label='L')
    assert el.top_format.endswith('L')

def test_box_on_cl_wire_formats_s0_7_s0_7_s0_7():
    box = BoxOnClWire('m')
    assert box.top_format == '┌─%s─┐'
    assert box.mid_format == '╡ %s ╞'
    assert box.bot_format == '└─%s─┘'
    assert box.top_pad == '─'
    assert box.bot_pad == '─'
    assert box.mid_bck == '═'
    assert box.top_connect == '─'
    assert box.bot_connect == '─'

def test_box_on_qu_wire_formats_s0_8_s0_8_s0_8():
    box = BoxOnQuWire('m')
    assert box.top_format == '┌─%s─┐'
    assert box.mid_format == '┤ %s ├'
    assert box.bot_format == '└─%s─┘'
    assert box.bot_connect == '─'
    assert box.top_connector == {'│': '┴'}
    assert box.bot_connector == {'│': '┬'}

def test_box_on_qu_wire_conditional_s0_9_s0_9_s0_9():
    box = BoxOnQuWire('m', conditional=True)
    assert box.bot_connect == '╥'

def test_measure_to_and_from_s0_10_s0_10_s0_10():
    mt = MeasureTo('c')
    assert mt.mid_content == '═╩═'
    assert mt.bot_connect == 'c'
    mf = MeasureFrom()
    assert mf.mid_content == '┤M├'
    assert mf.top_connect == '┌─┐'
    assert mf.bot_connect == '└╥┘'

def test_multibox_center_label_zero_s0_11_s0_11_s0_11():
    mb = MultiBox('L')
    mb.center_label(0, 0)
    assert mb.top_connect == 'L'

def test_multibox_center_label_places_label_s0_12_s0_12_s0_12():
    mb = MultiBox('L')
    mb.center_label(3, 1)
    assert 'L' in mb.top_connect + mb.mid_content + mb.bot_connect

def test_multibox_width_uses_label_s0_13_s0_13_s0_13():
    mb = MultiBox('label')
    assert mb.width == len('label')

def test_box_on_qu_wire_top_s0_14_s0_14_s0_14():
    top = BoxOnQuWireTop('L', wire_label='q0')
    assert top.wire_label == 'q0'
    assert top.left_fill == len('q0')
    assert top.top_connect == '─'

def test_box_on_qu_wire_mid_s0_15_s0_15_s0_15():
    mid = BoxOnQuWireMid('L', 3, 1, wire_label='q1')
    assert mid.wire_label == 'q1'
    assert mid.mid_format.startswith('┤')

def test_box_on_qu_wire_mid_with_control_label_s0_16_s0_16_s0_16():
    mid = BoxOnQuWireMid('L', 3, 1, wire_label='q1', control_label='■')
    assert mid.mid_format.startswith('■')

def test_box_on_qu_wire_bot_s0_17_s0_17_s0_17():
    bot = BoxOnQuWireBot('L', 3, wire_label='q2')
    assert bot.wire_label == 'q2'
    assert bot.bot_connect == '─'

def test_box_on_qu_wire_bot_conditional_s0_18_s0_18_s0_18():
    bot = BoxOnQuWireBot('L', 3, wire_label='q2', conditional=True)
    assert bot.bot_connect == '╥'

def test_box_on_qu_wire_bot_small_input_length_s0_19_s0_19_s0_19():
    bot = BoxOnQuWireBot('L', 2, wire_label='q2')
    assert bot.top_connect == 'L'

def test_flow_on_qu_wire_left_and_right_s0_20_s0_20_s0_20():
    left = FlowOnQuWire(CF_LEFT, label='If-0')
    assert left.top_format.startswith('┌')
    right = FlowOnQuWire(CF_RIGHT, label='End-0')
    assert right.top_format.endswith('┐')

def test_flow_on_qu_wire_conditional_s0_21_s0_21_s0_21():
    flow = FlowOnQuWire(CF_LEFT, label='If-0', conditional=True)
    assert flow.bot_connect == '╥'

def test_flow_on_qu_wire_top_mid_bot_s0_22_s0_22_s0_22():
    top = FlowOnQuWireTop(CF_LEFT, label='If-0', wire_label='q0')
    assert top.wire_label == 'q0'
    mid = FlowOnQuWireMid(CF_LEFT, 'If-0', 3, 1, wire_label='q1')
    assert mid.wire_label == 'q1'
    bot = FlowOnQuWireBot(CF_LEFT, 'If-0', 3, wire_label='q2')
    assert bot.wire_label == 'q2'

def test_flow_on_qu_wire_bot_conditional_s0_23_s0_23_s0_23():
    bot = FlowOnQuWireBot(CF_LEFT, 'If-0', 3, wire_label='q2', conditional=True)
    assert bot.bot_connect == '╥'

def test_box_on_cl_wire_top_mid_bot_s0_24_s0_24_s0_24():
    top = BoxOnClWireTop('L', wire_label='c0')
    assert top.wire_label == 'c0'
    mid = BoxOnClWireMid('L', 3, 1, wire_label='c1')
    assert mid.mid_format.startswith('╡')
    bot = BoxOnClWireBot('L', 3, wire_label='c2')
    assert bot.mid_format.startswith('╡')

def test_direct_on_qu_wire_s0_25_s0_25_s0_25():
    d = DirectOnQuWire('X')
    assert d.mid_format == '─%s─'
    assert d.top_connector == {'│': '│', '║': '║'}

def test_barrier_element_s0_26_s0_26_s0_26():
    b = Barrier()
    assert b.mid_content == '░'
    assert b.top_connect == '░'
    assert b.bot_connect == '░'
    b2 = Barrier('label')
    assert b2.top_connect == 'label'

def test_ex_element_s0_27_s0_27_s0_27():
    e = Ex()
    assert e.mid_content == 'X'
    e2 = Ex(conditional=True)
    assert e2.bot_connect == '║'

def test_reset_display_s0_28_s0_28_s0_28():
    r = ResetDisplay()
    assert r.mid_content == '|0>'
    r2 = ResetDisplay(conditional=True)
    assert r2.bot_connect == '║'

def test_bullet_and_open_bullet_s0_29_s0_29_s0_29():
    b = Bullet(top_connect='│', bot_connect='│')
    assert b.mid_content == '■'
    assert b.top_connect == '│'
    assert b.bot_connect == '│'
    b2 = Bullet(conditional=True)
    assert b2.bot_connect == '║'
    b3 = Bullet(label='L', bottom=True)
    assert b3.bot_connect == 'L'
    b4 = Bullet(label='L')
    assert b4.top_connect == 'L'
    o = OpenBullet()
    assert o.mid_content == 'o'
    o2 = OpenBullet(conditional=True)
    assert o2.bot_connect == '║'

def test_cl_bullet_and_open_bullet_s0_30_s0_30_s0_30():
    cb = ClBullet()
    assert cb.mid_content == '■'
    assert cb.mid_bck == '═'
    cb2 = ClBullet(conditional=True)
    assert cb2.bot_connect == '║'
    cob = ClOpenBullet()
    assert cob.mid_content == 'o'
    assert cob.mid_bck == '═'

def test_empty_wire_fillup_layer_s0_31_s0_31_s0_31():
    layer = [None, None, None, None]
    result = EmptyWire.fillup_layer(layer, first_clbit=2)
    assert all((isinstance(x, EmptyWire) for x in result))
    assert result[0].mid_content == '─'
    assert result[2].mid_content == '═'

def test_break_wire_fillup_layer_s0_32_s0_32_s0_32():
    layer = BreakWire.fillup_layer(3, '▶')
    assert len(layer) == 3
    assert all((isinstance(x, BreakWire) for x in layer))
    assert all((x.mid_content == '▶' for x in layer))

def test_input_wire_fillup_layer_s0_33_s0_33_s0_33():
    wires = InputWire.fillup_layer(['q0', 'q1', 'long_name'])
    assert len(wires) == 3
    assert all((isinstance(w, InputWire) for w in wires))
    assert all((len(w.mid_content) == len('long_name') for w in wires))

def test_text_drawing_empty_circuit_s0_34_s0_34_s0_34():
    qc = QuantumCircuit(2)
    drawer = TextDrawing(qubits=qc.qubits, clbits=qc.clbits, nodes=[], circuit=qc)
    out = drawer.single_string()
    assert isinstance(out, str)
    assert 'q0' in out or 'q_0' in out

def test_text_drawing_wire_names_s0_35_s0_35_s0_35():
    qc = QuantumCircuit(2)
    drawer = TextDrawing(qubits=qc.qubits, clbits=qc.clbits, nodes=[], circuit=qc)
    names = drawer.wire_names(with_initial_state=True)
    assert len(names) == 2

def test_text_drawing_wire_names_no_initial_state_s0_36_s0_36_s0_36():
    qc = QuantumCircuit(2)
    drawer = TextDrawing(qubits=qc.qubits, clbits=qc.clbits, nodes=[], circuit=qc)
    names = drawer.wire_names(with_initial_state=False)
    assert len(names) == 2

def test_layer_init_s0_37_s0_37_s0_37():
    qc = QuantumCircuit(2, 2)
    wire_map = {qc.qubits[0]: 0, qc.qubits[1]: 1, qc.clbits[0]: 2, qc.clbits[1]: 3}
    layer = Layer(qc.qubits, qc.clbits, False, qc, wire_map)
    assert len(layer.qubit_layer) == 2
    assert len(layer.clbit_layer) == 2
    assert layer.connections == []

def test_layer_full_layer_s0_38_s0_38_s0_38():
    qc = QuantumCircuit(2, 1)
    wire_map = {qc.qubits[0]: 0, qc.qubits[1]: 1, qc.clbits[0]: 2}
    layer = Layer(qc.qubits, qc.clbits, False, qc, wire_map)
    full = layer.full_layer
    assert len(full) == 3

def test_layer_set_qubit_s0_39_s0_39_s0_39():
    qc = QuantumCircuit(2)
    wire_map = {qc.qubits[0]: 0, qc.qubits[1]: 1}
    layer = Layer(qc.qubits, qc.clbits, False, qc, wire_map)
    el = BoxOnQuWire('h')
    layer.set_qubit(qc.qubits[0], el)
    assert layer.qubit_layer[0] is el

def test_layer_set_clbit_s0_40_s0_40_s0_40():
    qc = QuantumCircuit(1, 1)
    wire_map = {qc.qubits[0]: 0, qc.clbits[0]: 1}
    layer = Layer(qc.qubits, qc.clbits, False, qc, wire_map)
    el = BoxOnClWire('m')
    layer.set_clbit(qc.clbits[0], el)
    assert layer.clbit_layer[0] is el

def test_layer_set_qu_multibox_single_s0_41_s0_41_s0_41():
    qc = QuantumCircuit(2)
    wire_map = {qc.qubits[0]: 0, qc.qubits[1]: 1}
    layer = Layer(qc.qubits, qc.clbits, False, qc, wire_map)
    layer.set_qu_multibox([qc.qubits[0]], 'h')
    assert layer.qubit_layer[0] is not None

def test_layer_set_qu_multibox_multi_s0_42_s0_42_s0_42():
    qc = QuantumCircuit(3)
    wire_map = {qc.qubits[0]: 0, qc.qubits[1]: 1, qc.qubits[2]: 2}
    layer = Layer(qc.qubits, qc.clbits, False, qc, wire_map)
    layer.set_qu_multibox([qc.qubits[0], qc.qubits[2]], 'swap')
    assert layer.qubit_layer[0] is not None
    assert layer.qubit_layer[1] is not None
    assert layer.qubit_layer[2] is not None

def test_layer_set_cl_multibox_single_bit_s0_43_s0_43_s0_43():
    qc = QuantumCircuit(1, 1)
    wire_map = {qc.qubits[0]: 0, qc.clbits[0]: 1}
    layer = Layer(qc.qubits, qc.clbits, False, qc, wire_map)
    layer.set_cl_multibox((qc.clbits[0], 1), wire_map)
    assert layer.clbit_layer[0] is not None

def test_layer_set_cl_multibox_register_s0_44_s0_44_s0_44():
    qc = QuantumCircuit(1, 2)
    wire_map = {qc.qubits[0]: 0, qc.clbits[0]: 1, qc.clbits[1]: 2}
    layer = Layer(qc.qubits, qc.clbits, False, qc, wire_map)
    layer.set_cl_multibox((qc.cregs[0], 3), wire_map)
    assert layer.clbit_layer[0] is not None
    assert layer.clbit_layer[1] is not None

def test_layer_connect_with_s0_45_s0_45_s0_45():
    qc = QuantumCircuit(2)
    wire_map = {qc.qubits[0]: 0, qc.qubits[1]: 1}
    layer = Layer(qc.qubits, qc.clbits, False, qc, wire_map)
    b0 = Bullet(top_connect='│', bot_connect='│')
    b1 = Bullet(top_connect='│', bot_connect='│')
    layer.qubit_layer[0] = b0
    layer.qubit_layer[1] = b1
    layer.connections.append((None, [b0, b1]))
    layer.connect_with('│')
    assert b0.bot_connect == '│'
    assert b1.top_connect == '│'

def test_layer_connect_with_label_s0_46_s0_46_s0_46():
    qc = QuantumCircuit(2)
    wire_map = {qc.qubits[0]: 0, qc.qubits[1]: 1}
    layer = Layer(qc.qubits, qc.clbits, False, qc, wire_map)
    b0 = Bullet(top_connect='│', bot_connect='│')
    b1 = Bullet(top_connect='│', bot_connect='│')
    layer.qubit_layer[0] = b0
    layer.qubit_layer[1] = b1
    layer.connections.append(('L', [b0, b1]))
    layer.connect_with('│')
    assert b0.right_fill > 0
import io
import sys
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Qubit, Clbit, Parameter, CircuitError
from qiskit.circuit.classical import expr
from qiskit.visualization import circuit_drawer
from qiskit.visualization.exceptions import VisualizationError
from qiskit.visualization.circuit import text as text_mod
from qiskit.visualization.circuit.text import TextDrawerEncodingError, DrawElement, BoxOnClWire, BoxOnQuWire, MeasureTo, MeasureFrom, MultiBox, BoxOnQuWireTop, BoxOnWireMid, BoxOnQuWireMid, BoxOnQuWireBot, FlowOnQuWire, FlowOnQuWireTop, FlowOnQuWireMid, FlowOnQuWireBot, BoxOnClWireTop, BoxOnClWireMid, BoxOnClWireBot, DirectOnQuWire, Barrier, Ex, ResetDisplay, Bullet, OpenBullet, DirectOnClWire, ClBullet, ClOpenBullet, EmptyWire, BreakWire, InputWire, TextDrawing, Layer, CF_LEFT, CF_MID, CF_RIGHT

def _make_layer(cregbundle=False):
    qc = QuantumCircuit(QuantumRegister(2, 'q'), ClassicalRegister(2, 'c'))
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {b: i for i, b in enumerate(qubits + clbits)}
    return (Layer(qubits, clbits, cregbundle, qc, wire_map), qc, wire_map)

def test_draw_element_default_width_uses_mid_content_length_s1_1_s0_47_s0_47():
    el = DrawElement('hello')
    assert el.width == 5
    assert el.length >= 5

def test_draw_element_width_setter_overrides_s1_2_s0_48_s0_48():
    el = DrawElement('hello')
    el.width = 11
    assert el.width == 11
    assert el.length >= 11

def test_draw_element_empty_label_width_raises_type_error_s1_3_s0_49_s0_49():
    el = DrawElement()
    assert el.mid_content is None
    with pytest.raises(TypeError):
        _ = el.width

def test_draw_element_top_even_width_odd_format_uses_center_branch_s1_4_s0_50_s0_50():
    el = DrawElement('ab')
    el.width = 4
    el.top_format = '%s'
    el.top_connect = 'x'
    top = el.top
    assert len(top) == 4
    assert 'x' in top

def test_draw_element_bot_even_width_odd_format_s1_5_s0_51_s0_51():
    el = DrawElement('ab')
    el.width = 4
    el.bot_format = '%s'
    el.bot_connect = 'y'
    bot = el.bot
    assert len(bot) == 4
    assert 'y' in bot

def test_draw_element_left_and_right_fill_expand_length_s1_6_s0_52_s0_52():
    el = DrawElement('mid')
    el.width = 3
    el.left_fill = 4
    el.right_fill = 5
    assert len(el.mid) >= 5

def test_draw_element_layer_width_centers_output_s1_7_s0_53_s0_53():
    el = DrawElement('x')
    el.width = 1
    el.layer_width = 20
    assert len(el.top) == 20
    assert len(el.mid) == 20
    assert len(el.bot) == 20

def test_draw_element_connect_with_top_connector_s1_8_s0_54_s0_54():
    el = DrawElement('x')
    el.top_connector = {'│': '┴'}
    el.connect('│', ['top'])
    assert el.top_connect == '┴'

def test_draw_element_connect_with_bot_connector_s1_9_s0_55_s0_55():
    el = DrawElement('x')
    el.bot_connector = {'│': '┬'}
    el.connect('│', ['bot'])
    assert el.bot_connect == '┬'

def test_draw_element_connect_with_label_appends_to_top_format_s1_10_s0_56_s0_56():
    el = DrawElement('x')
    el.top_format = 'abc%s'
    el.connect('│', [], label='Z')
    assert el.top_format.endswith('Z')

def test_draw_element_connect_no_connector_keeps_defaults_s1_11_s0_57_s0_57():
    el = DrawElement('x')
    el.connect('│', ['top', 'bot'])
    assert el.top_connect == ' '
    assert el.bot_connect == ' '

def test_box_on_cl_wire_custom_connectors_s1_12_s0_58_s0_58():
    box = BoxOnClWire('lbl', top_connect='═', bot_connect='═')
    assert box.top_connect == '═'
    assert box.bot_connect == '═'
    assert box.mid_content == 'lbl'

def test_box_on_qu_wire_conditional_sets_bot_connect_s1_13_s0_59_s0_59():
    box = BoxOnQuWire('lbl', conditional=True)
    assert box.bot_connect == '╥'

def test_box_on_qu_wire_non_conditional_bot_connect_s1_14_s0_60_s0_60():
    box = BoxOnQuWire('lbl', conditional=False)
    assert box.bot_connect == '─'

def test_measure_to_bot_connect_is_label_s1_15_s0_61_s0_61():
    m = MeasureTo('c0')
    assert m.bot_connect == 'c0'
    assert m.mid_content == '═╩═'

def test_measure_from_formats_are_plain_s1_16_s0_62_s0_62():
    m = MeasureFrom()
    assert m.top_format == '%s'
    assert m.mid_format == '%s'
    assert m.bot_format == '%s'
    assert m.mid_content == '┤M├'

def test_multibox_center_label_zero_order_zero_s1_17_s0_63_s0_63():
    mb = MultiBox('lbl')
    mb.center_label(0, 0)
    assert mb.top_connect == 'lbl'

def test_multibox_center_label_places_label_in_mid_s1_18_s0_64_s0_64():
    mb = MultiBox('lbl')
    mb.center_label(3, 1)
    assert 'lbl' in mb.top_connect + (mb.mid_content or '') + mb.bot_connect

def test_multibox_width_uses_label_length_s1_19_s0_65_s0_65():
    mb = MultiBox('abcdef')
    assert mb.width == 6

def test_box_on_qu_wire_top_wire_label_left_fill_s1_20_s0_66_s0_66():
    top = BoxOnQuWireTop('lbl', wire_label='q0')
    assert top.left_fill == 2
    assert top.wire_label == 'q0'

def test_box_on_qu_wire_mid_with_control_label_s1_21_s0_67_s0_67():
    mid = BoxOnQuWireMid('lbl', 3, 1, wire_label='q1', control_label='■')
    assert '■' in mid.mid_format

def test_box_on_qu_wire_mid_without_control_label_s1_22_s0_68_s0_68():
    mid = BoxOnQuWireMid('lbl', 3, 1, wire_label='q1')
    assert mid.mid_format.startswith('┤')

def test_box_on_qu_wire_bot_short_input_sets_top_connect_s1_23_s0_69_s0_69():
    bot = BoxOnQuWireBot('lbl', 2, wire_label='q1')
    assert bot.top_connect == 'lbl'

def test_box_on_qu_wire_bot_long_input_no_top_connect_s1_24_s0_70_s0_70():
    bot = BoxOnQuWireBot('lbl', 4, wire_label='q1')
    assert bot.top_connect == ''

def test_box_on_qu_wire_bot_conditional_sets_bot_connect_s1_25_s0_71_s0_71():
    bot = BoxOnQuWireBot('lbl', 4, conditional=True, wire_label='q1')
    assert bot.bot_connect == '╥'

def test_flow_on_qu_wire_left_section_formats_s1_26_s0_72_s0_72():
    f = FlowOnQuWire(CF_LEFT, label='If-0')
    assert f.top_format.startswith('┌')
    assert f.mid_format.startswith('┤')

def test_flow_on_qu_wire_right_section_formats_s1_27_s0_73_s0_73():
    f = FlowOnQuWire(CF_RIGHT, label='End-0')
    assert f.top_format.endswith('┐')
    assert f.mid_format.endswith('├')

def test_flow_on_qu_wire_conditional_bot_connect_s1_28_s0_74_s0_74():
    f = FlowOnQuWire(CF_LEFT, label='x', conditional=True)
    assert f.bot_connect == '╥'

def test_flow_on_qu_wire_top_right_section_s1_29_s0_75_s0_75():
    f = FlowOnQuWireTop(CF_RIGHT, label='End-0', wire_label='q0')
    assert f.top_format.endswith('┐')

def test_flow_on_qu_wire_top_left_section_s1_30_s0_76_s0_76():
    f = FlowOnQuWireTop(CF_LEFT, label='If-0', wire_label='q0')
    assert f.top_format.startswith('┌')

def test_flow_on_qu_wire_mid_right_section_s1_31_s0_77_s0_77():
    f = FlowOnQuWireMid(CF_RIGHT, 'End-0', 3, 1, wire_label='q1')
    assert f.mid_format.endswith('├')

def test_flow_on_qu_wire_bot_short_input_sets_top_connect_s1_32_s0_78_s0_78():
    f = FlowOnQuWireBot(CF_LEFT, 'If-0', 2, wire_label='q1')
    assert f.top_connect == 'If-0'

def test_flow_on_qu_wire_bot_conditional_s1_33_s0_79_s0_79():
    f = FlowOnQuWireBot(CF_LEFT, 'If-0', 4, conditional=True, wire_label='q1')
    assert f.bot_connect == '╥'

def test_box_on_cl_wire_top_default_connect_s1_34_s0_80_s0_80():
    t = BoxOnClWireTop('lbl', wire_label='c0')
    assert t.top_connect == '─'

def test_box_on_cl_wire_top_custom_connect_s1_35_s0_81_s0_81():
    t = BoxOnClWireTop('lbl', top_connect='═', wire_label='c0')
    assert t.top_connect == '═'

def test_box_on_cl_wire_mid_accepts_extra_kwargs_s1_36_s0_82_s0_82():
    m = BoxOnClWireMid('lbl', 3, 1, wire_label='c1', extra='ignored')
    assert m.mid_format.startswith('╡')

def test_box_on_cl_wire_bot_short_input_sets_top_connect_s1_37_s0_83_s0_83():
    b = BoxOnClWireBot('lbl', 2, wire_label='c1')
    assert b.top_connect == 'lbl'

def test_box_on_cl_wire_bot_long_input_no_top_connect_s1_38_s0_84_s0_84():
    b = BoxOnClWireBot('lbl', 4, wire_label='c1')
    assert b.top_connect == ''

def test_direct_on_qu_wire_connectors_s1_39_s0_85_s0_85():
    d = DirectOnQuWire('x')
    assert d.top_connector == {'│': '│', '║': '║'}
    assert d.bot_connector == {'│': '│', '║': '║'}

def test_barrier_with_label_uses_label_as_top_connect_s1_40_s0_86_s0_86():
    b = Barrier('mybar')
    assert b.top_connect == 'mybar'
    assert b.bot_connect == '░'

def test_barrier_without_label_uses_block_char_s1_41_s0_87_s0_87():
    b = Barrier()
    assert b.top_connect == '░'

def test_ex_conditional_sets_bot_connect_s1_42_s0_88_s0_88():
    e = Ex(conditional=True)
    assert e.bot_connect == '║'

def test_ex_non_conditional_uses_given_bot_connect_s1_43_s0_89_s0_89():
    e = Ex(bot_connect='│', conditional=False)
    assert e.bot_connect == '│'

def test_reset_display_conditional_s1_44_s0_90_s0_90():
    r = ResetDisplay(conditional=True)
    assert r.bot_connect == '║'
    assert r.mid_content == '|0>'

def test_reset_display_non_conditional_s1_45_s0_91_s0_91():
    r = ResetDisplay(conditional=False)
    assert r.mid_content == '|0>'

def test_bullet_label_bottom_sets_bot_connect_s1_46_s0_92_s0_92():
    b = Bullet(label='L', bottom=True)
    assert b.bot_connect == 'L'

def test_bullet_label_top_sets_top_connect_s1_47_s0_93_s0_93():
    b = Bullet(label='L', bottom=False)
    assert b.top_connect == 'L'

def test_bullet_conditional_overrides_bot_connect_s1_48_s0_94_s0_94():
    b = Bullet(conditional=True)
    assert b.bot_connect == '║'

def test_open_bullet_label_bottom_s1_49_s0_95_s0_95():
    b = OpenBullet(label='L', bottom=True)
    assert b.bot_connect == 'L'
    assert b.mid_content == 'o'

def test_open_bullet_label_top_s1_50_s0_96_s0_96():
    b = OpenBullet(label='L', bottom=False)
    assert b.top_connect == 'L'

def test_cl_bullet_label_bottom_s1_51_s0_97_s0_97():
    b = ClBullet(label='L', bottom=True)
    assert b.bot_connect == 'L'
    assert b.mid_bck == '═'

def test_cl_bullet_label_top_s1_52_s0_98_s0_98():
    b = ClBullet(label='L', bottom=False)
    assert b.top_connect == 'L'

def test_cl_open_bullet_label_bottom_s1_53_s0_99_s0_99():
    b = ClOpenBullet(label='L', bottom=True)
    assert b.bot_connect == 'L'
    assert b.mid_content == 'o'

def test_cl_open_bullet_conditional_s1_54_s0_100_s0_100():
    b = ClOpenBullet(conditional=True)
    assert b.bot_connect == '║'

def test_empty_wire_fillup_layer_replaces_nones_s1_55_s0_101_s0_101():
    layer = [None, None, None]
    out = EmptyWire.fillup_layer(layer, first_clbit=2)
    assert all((isinstance(x, EmptyWire) for x in out))
    assert out[0].mid_content == '─'
    assert out[2].mid_content == '═'

def test_empty_wire_fillup_layer_preserves_existing_s1_56_s0_102_s0_102():
    existing = DrawElement('keep')
    layer = [existing, None]
    out = EmptyWire.fillup_layer(layer, first_clbit=1)
    assert out[0] is existing
    assert isinstance(out[1], EmptyWire)

def test_break_wire_fillup_layer_length_s1_57_s0_103_s0_103():
    out = BreakWire.fillup_layer(4, '▶')
    assert len(out) == 4
    assert all((isinstance(x, BreakWire) for x in out))
    assert all((x.mid_content == '▶' for x in out))

def test_input_wire_fillup_layer_right_justifies_s1_58_s0_104_s0_104():
    out = InputWire.fillup_layer(['a', 'longname', 'bb'])
    assert len(out) == 3
    assert all((len(x.mid_content) == len('longname') for x in out))
    assert out[0].mid_content.endswith('a')

def test_layer_full_layer_concatenates_qubit_and_clbit_layers_s1_59_s0_105_s0_105():
    layer, _, _ = _make_layer()
    assert len(layer.full_layer) == 4

def test_layer_set_qubit_places_element_s1_60_s0_106_s0_106():
    layer, qc, _ = _make_layer()
    el = DrawElement('x')
    layer.set_qubit(qc.qubits[1], el)
    assert layer.qubit_layer[1] is el

def test_layer_set_clbit_places_element_s1_61_s0_107_s0_107():
    layer, qc, _ = _make_layer()
    el = DrawElement('x')
    layer.set_clbit(qc.clbits[0], el)
    assert layer.clbit_layer[0] is el

def test_layer_cregbundle_collapses_register_bits_s1_62_s0_108_s0_108():
    layer, _, _ = _make_layer(cregbundle=True)
    assert len(layer.clbits) == 1

def test_layer_set_multibox_raises_when_both_none_s1_63_s0_109_s0_109():
    layer, _, _ = _make_layer()
    with pytest.raises(VisualizationError):
        layer._set_multibox('lbl', qargs=None, cargs=None)

def test_layer_set_multibox_single_qubit_s1_64_s0_110_s0_110():
    layer, qc, _ = _make_layer()
    layer._set_multibox('lbl', qargs=[qc.qubits[0]])
    assert layer.qubit_layer[0] is not None

def test_layer_set_multibox_single_clbit_s1_65_s0_111_s0_111():
    layer, qc, _ = _make_layer()
    layer._set_multibox('lbl', cargs=[qc.clbits[0]])
    assert layer.clbit_layer[0] is not None

def test_layer_set_multibox_multiple_qubits_s1_66_s0_112_s0_112():
    layer, qc, _ = _make_layer()
    layer._set_multibox('lbl', qargs=[qc.qubits[0], qc.qubits[1]])
    assert layer.qubit_layer[0] is not None
    assert layer.qubit_layer[1] is not None

def test_layer_set_multibox_controlled_edge_marks_control_s1_67_s0_113_s0_113():
    layer, qc, _ = _make_layer()
    layer._set_multibox('lbl', qargs=[qc.qubits[0], qc.qubits[1]], controlled_edge=[(qc.qubits[0], '1')])
    assert layer.qubit_layer[0] is not None

def test_layer_set_qu_multibox_delegates_s1_68_s0_114_s0_114():
    layer, qc, _ = _make_layer()
    layer.set_qu_multibox([qc.qubits[0]], 'lbl')
    assert layer.qubit_layer[0] is not None

def test_layer_connect_with_empty_connections_noop_s1_69_s0_115_s0_115():
    layer, _, _ = _make_layer()
    layer.connect_with('│')

def test_layer_connect_with_skips_empty_affected_bits_s1_70_s0_116_s0_116():
    layer, _, _ = _make_layer()
    layer.connections.append(('lbl', []))
    layer.connect_with('│')

def test_layer_connect_with_multiple_bullets_connects_ends_s1_71_s0_117_s0_117():
    layer, _, _ = _make_layer()
    b1 = Bullet()
    b2 = Bullet()
    layer.connections.append((None, [b1, b2]))
    layer.connect_with('│')
    assert b1.bot_connect == '│'
    assert b2.top_connect == '│'

def test_layer_connect_with_label_sets_right_fill_s1_72_s0_118_s0_118():
    layer, _, _ = _make_layer()
    b = Bullet()
    layer.connections.append(('LBL', [b]))
    layer.connect_with('│')
    assert b.right_fill > 0

def test_layer_connect_with_conditional_bullet_sets_left_fill_s1_73_s0_119_s0_119():
    layer, _, _ = _make_layer()
    b = Bullet(conditional=True)
    layer.connections.append(('LBL', [b]))
    layer.connect_with('│')
    assert b.left_fill > 0

def test_layer_connect_with_cl_bullets_use_double_wire_s1_74_s0_120_s0_120():
    layer, _, _ = _make_layer()
    b1 = ClBullet()
    b2 = ClBullet()
    layer.connections.append((None, [b1, b2]))
    layer.connect_with('│')
    assert b1.bot_connect == '║'
    assert b2.top_connect == '║'

def test_layer_set_cond_bullets_returns_connections_s1_75_s0_121_s0_121():
    layer, qc, wire_map = _make_layer()
    cons = layer.set_cond_bullets('lbl', ['1', '0'], list(qc.clbits), wire_map)
    assert len(cons) == 2
    assert isinstance(layer.clbit_layer[0], ClBullet)
    assert isinstance(layer.clbit_layer[1], ClOpenBullet)

def test_layer_set_cond_bullets_last_bit_gets_label_s1_76_s0_122_s0_122():
    layer, qc, wire_map = _make_layer()
    layer.set_cond_bullets('lbl', ['1', '1'], list(qc.clbits), wire_map)
    assert layer.clbit_layer[1].bot_connect == 'lbl'

def test_layer_set_cl_multibox_register_condition_cregbundle_false_s1_77_s0_123_s0_123():
    layer, qc, wire_map = _make_layer(cregbundle=False)
    creg = qc.cregs[0]
    out = layer.set_cl_multibox((creg, 3), wire_map)
    assert len(out) == 2

def test_layer_set_cl_multibox_single_clbit_cregbundle_false_s1_78_s0_124_s0_124():
    layer, qc, wire_map = _make_layer(cregbundle=False)
    out = layer.set_cl_multibox((qc.clbits[0], 1), wire_map)
    assert len(out) == 1

def test_lines_exact_fit_breaks_to_new_group_s1_1_s0_125():
    from qiskit import QuantumCircuit
    from qiskit.visualization.circuit.text import TextDrawing, EmptyWire
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    drawing = TextDrawing(qc.qubits, qc.clbits, [], qc)
    layers = drawing.build_layers()
    layers[0] = EmptyWire.fillup_layer(layers[0], len(drawing.qubits))
    TextDrawing.normalize_width(layers[0])
    single_layer_length = layers[0][0].length
    lines_exact = drawing.lines(line_length=single_layer_length)
    lines_larger = drawing.lines(line_length=single_layer_length + 1)
    assert lines_exact != lines_larger

# === Segment 1 ===
def test_single_string_initialized_to_empty_string_s1_1():
    from qiskit import QuantumCircuit
    from qiskit.visualization.circuit.text import TextDrawing
    qc = QuantumCircuit(1)
    qc.h(0)
    drawing = TextDrawing(qc.qubits, qc.clbits, [], qc)
    assert drawing._single_string == ''
    assert drawing._single_string is not None
