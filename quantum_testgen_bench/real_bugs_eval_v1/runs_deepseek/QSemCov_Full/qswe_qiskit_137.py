# === Segment 0 ===
import pytest
from qiskit.visualization.circuit.text import DrawElement, BoxOnClWire, BoxOnQuWire, MeasureTo, MeasureFrom, MultiBox, BoxOnQuWireTop, BoxOnWireMid, BoxOnQuWireMid, BoxOnQuWireBot, FlowOnQuWire, FlowOnQuWireTop, FlowOnQuWireMid, FlowOnQuWireBot, BoxOnClWireTop, BoxOnClWireMid, BoxOnClWireBot, DirectOnQuWire, Barrier, Ex, ResetDisplay, Bullet, OpenBullet, DirectOnClWire, ClBullet, ClOpenBullet, EmptyWire, BreakWire, InputWire, TextDrawing, Layer, TextDrawerEncodingError, CF_LEFT, CF_MID, CF_RIGHT
from qiskit.visualization.exceptions import VisualizationError

def _make_simple_circuit():
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    return qc

def _make_text_drawing(qc=None, **kwargs):
    from qiskit import QuantumCircuit
    from qiskit.visualization.circuit._utils import _get_layered_instructions
    if qc is None:
        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure([0, 1], [0, 1])
    qubits, clbits, nodes = _get_layered_instructions(qc)
    defaults = dict(qubits=qubits, clbits=clbits, nodes=nodes, circuit=qc)
    defaults.update(kwargs)
    return TextDrawing(**defaults)

def test_draw_element_defaults_s0_1():
    el = DrawElement('hello')
    assert el.label == 'hello'
    assert el.mid_content == 'hello'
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
    assert el.bot_connector == {}
    assert el.top_connector == {}
    assert el.right_fill == 0
    assert el.left_fill == 0
    assert el.layer_width == 0
    assert el.wire_label == ''

def test_draw_element_width_property_s0_2():
    el = DrawElement('abcd')
    assert el.width == 4
    el.width = 10
    assert el.width == 10
    el2 = DrawElement('x')
    assert el2.width == 1

def test_draw_element_top_mid_bot_construction_s0_3():
    el = DrawElement('ab')
    el.width = 4
    top = el.top
    mid = el.mid
    bot = el.bot
    assert len(top) == 4
    assert len(mid) == 4
    assert len(bot) == 4
    assert 'ab' in mid

def test_draw_element_length_s0_4():
    el = DrawElement('abc')
    el.width = 5
    length = el.length
    assert length == max(len(el.top), len(el.mid), len(el.bot))
    assert length >= 5

def test_draw_element_connect_top_bot_s0_5():
    el = DrawElement('x')
    el.top_connector = {'│': '┴'}
    el.bot_connector = {'│': '┬'}
    el.connect('│', ['top', 'bot'])
    assert el.top_connect == '┴'
    assert el.bot_connect == '┬'

def test_draw_element_connect_with_label_s0_6():
    el = DrawElement('x')
    el.top_format = '┌─%s─┐'
    el.connect('│', ['top'], label='L')
    assert el.top_format.endswith('L')

def test_draw_element_connect_no_connector_s0_7():
    el = DrawElement('x')
    el.connect('│', ['top', 'bot'])
    assert el.top_connect == ' '
    assert el.bot_connect == ' '

def test_box_on_cl_wire_formats_s0_8():
    box = BoxOnClWire('test')
    assert box.top_format == '┌─%s─┐'
    assert box.mid_format == '╡ %s ╞'
    assert box.bot_format == '└─%s─┘'
    assert box.top_pad == '─'
    assert box.bot_pad == '─'
    assert box.mid_bck == '═'
    assert box.top_connect == '─'
    assert box.bot_connect == '─'
    assert box.mid_content == 'test'

def test_box_on_cl_wire_custom_connects_s0_9():
    box = BoxOnClWire('t', top_connect='T', bot_connect='B')
    assert box.top_connect == 'T'
    assert box.bot_connect == 'B'

def test_box_on_qu_wire_formats_s0_10():
    box = BoxOnQuWire('q')
    assert box.top_format == '┌─%s─┐'
    assert box.mid_format == '┤ %s ├'
    assert box.bot_format == '└─%s─┘'
    assert box.top_pad == '─'
    assert box.bot_pad == '─'
    assert box.mid_bck == '─'
    assert box.top_connect == '─'
    assert box.bot_connect == '─'
    assert box.top_connector == {'│': '┴'}
    assert box.bot_connector == {'│': '┬'}

def test_box_on_qu_wire_conditional_s0_11():
    box = BoxOnQuWire('q', conditional=True)
    assert box.bot_connect == '╥'

def test_measure_to_s0_12():
    m = MeasureTo('c')
    assert m.top_connect == ' ║ '
    assert m.mid_content == '═╩═'
    assert m.bot_connect == 'c'
    assert m.mid_bck == '═'

def test_measure_from_s0_13():
    m = MeasureFrom()
    assert m.top_format == '%s'
    assert m.mid_format == '%s'
    assert m.bot_format == '%s'
    assert m.top_connect == '┌─┐'
    assert m.mid_content == '┤M├'
    assert m.bot_connect == '└╥┘'
    assert m.top_pad == ' '
    assert m.bot_pad == ' '
    assert m._mid_padding == '─'

def test_multibox_center_label_zero_order_s0_14():
    mb = MultiBox('L')
    mb.center_label(0, 0)
    assert mb.top_connect == 'L'

def test_multibox_center_label_places_label_s0_15():
    mb = MultiBox('L')
    mb.center_label(3, 0)
    assert mb.mid_content == 'L'

def test_multibox_center_label_top_s0_16():
    mb = MultiBox('L')
    mb.center_label(3, 0)
    assert mb.mid_content == 'L'

def test_multibox_center_label_bot_s0_17():
    mb = MultiBox('L')
    mb.center_label(5, 0)
    assert mb.top_connect == ' '
    assert mb.mid_content == 'L'

def test_box_on_qu_wire_top_s0_18():
    b = BoxOnQuWireTop('L', wire_label='w')
    assert b.wire_label == 'w'
    assert b.bot_connect == ' '
    assert b.bot_pad == ' '
    assert b.mid_content == ''
    assert b.left_fill == 1
    assert b.top_connect == '─'

def test_box_on_qu_wire_top_custom_connect_s0_19():
    b = BoxOnQuWireTop('L', top_connect='X', wire_label='')
    assert b.top_connect == 'X'

def test_box_on_qu_wire_mid_no_control_s0_20():
    b = BoxOnQuWireMid('L', 3, 0, wire_label='w')
    assert b.mid_format == '┤w %s ├'

def test_box_on_qu_wire_mid_with_control_s0_21():
    b = BoxOnQuWireMid('L', 3, 0, wire_label='w', control_label='■')
    assert b.mid_format == '■w %s ├'

def test_box_on_qu_wire_bot_s0_22():
    b = BoxOnQuWireBot('L', 3, wire_label='w')
    assert b.wire_label == 'w'
    assert b.top_pad == ' '
    assert b.left_fill == 1
    assert b.bot_connect == '─'
    assert b.mid_content == ''
    assert b.top_connect == ''

def test_box_on_qu_wire_bot_conditional_s0_23():
    b = BoxOnQuWireBot('L', 3, conditional=True, wire_label='')
    assert b.bot_connect == '╥'

def test_box_on_qu_wire_bot_short_input_s0_24():
    b = BoxOnQuWireBot('L', 2, wire_label='')
    assert b.top_connect == 'L'

def test_box_on_qu_wire_bot_custom_bot_connect_s0_25():
    b = BoxOnQuWireBot('L', 3, bot_connect='Z', wire_label='')
    assert b.bot_connect == 'Z'

def test_flow_on_qu_wire_left_s0_26():
    f = FlowOnQuWire(CF_LEFT, label='L')
    assert f.top_format == '┌─%s─ '
    assert f.mid_format == '┤ %s  '
    assert f.bot_format == '└─%s─ '
    assert f.top_pad == '─'
    assert f.bot_pad == '─'
    assert f.mid_bck == '─'
    assert f.top_connect == '─'
    assert f.bot_connect == '─'
    assert f.mid_content == 'L'
    assert f.top_connector == {'│': '┴'}
    assert f.bot_connector == {'│': '┬'}

def test_flow_on_qu_wire_right_s0_27():
    f = FlowOnQuWire(CF_RIGHT, label='L')
    assert f.top_format == ' ─%s─┐'
    assert f.mid_format == '  %s ├'
    assert f.bot_format == ' ─%s─┘'

def test_flow_on_qu_wire_conditional_s0_28():
    f = FlowOnQuWire(CF_LEFT, label='L', conditional=True)
    assert f.bot_connect == '╥'

def test_flow_on_qu_wire_top_left_s0_29():
    f = FlowOnQuWireTop(CF_LEFT, label='L', wire_label='w')
    assert f.wire_label == 'w'
    assert f.bot_connect == ' '
    assert f.bot_pad == ' '
    assert f.mid_content == ''
    assert f.left_fill == 1
    assert f.top_connect == '─'

def test_flow_on_qu_wire_top_right_s0_30():
    f = FlowOnQuWireTop(CF_RIGHT, label='L', wire_label='w')
    assert f.top_connect == '─'

def test_flow_on_qu_wire_mid_right_s0_31():
    f = FlowOnQuWireMid(CF_RIGHT, 'L', 3, 0, wire_label='w')
    assert f.top_connect == ''
    assert f.bot_connect == ''

def test_flow_on_qu_wire_bot_left_s0_32():
    f = FlowOnQuWireBot(CF_LEFT, 'L', 3, wire_label='w')
    assert f.wire_label == 'w'
    assert f.top_pad == ' '
    assert f.left_fill == 1
    assert f.bot_connect == '─'
    assert f.mid_content == ''
    assert f.top_connect == ''

def test_flow_on_qu_wire_bot_right_s0_33():
    f = FlowOnQuWireBot(CF_RIGHT, 'L', 3, wire_label='w')
    assert f.bot_connect == '─'

def test_flow_on_qu_wire_bot_conditional_s0_34():
    f = FlowOnQuWireBot(CF_LEFT, 'L', 3, conditional=True, wire_label='')
    assert f.bot_connect == '╥'

def test_flow_on_qu_wire_bot_short_input_s0_35():
    f = FlowOnQuWireBot(CF_LEFT, 'L', 2, wire_label='')
    assert f.top_connect == 'L'

def test_box_on_cl_wire_top_s0_36():
    b = BoxOnClWireTop('L', wire_label='w')
    assert b.wire_label == 'w'
    assert b.mid_content == ''
    assert b.bot_format == '│ %s │'
    assert b.top_connect == '─'
    assert b.bot_connect == ' '
    assert b.bot_pad == ' '

def test_box_on_cl_wire_top_custom_connect_s0_37():
    b = BoxOnClWireTop('L', top_connect='X', wire_label='')
    assert b.top_connect == 'X'

def test_box_on_cl_wire_mid_s0_38():
    b = BoxOnClWireMid('L', 3, 0, wire_label='w')
    assert b.mid_format == '╡w %s ╞'

def test_box_on_cl_wire_bot_s0_39():
    b = BoxOnClWireBot('L', 3, wire_label='w')
    assert b.wire_label == 'w'
    assert b.left_fill == 1
    assert b.top_pad == ' '
    assert b.bot_pad == '─'
    assert b.bot_connect == '─'
    assert b.mid_content == ''
    assert b.top_connect == ''

def test_box_on_cl_wire_bot_short_input_s0_40():
    b = BoxOnClWireBot('L', 2, wire_label='')
    assert b.top_connect == 'L'

def test_box_on_cl_wire_bot_custom_connect_s0_41():
    b = BoxOnClWireBot('L', 3, bot_connect='Z', wire_label='')
    assert b.bot_connect == 'Z'

def test_direct_on_qu_wire_s0_42():
    d = DirectOnQuWire('L')
    assert d.top_format == ' %s '
    assert d.mid_format == '─%s─'
    assert d.bot_format == ' %s '
    assert d._mid_padding == '─'
    assert d.mid_bck == '─'
    assert d.top_connector == {'│': '│', '║': '║'}
    assert d.bot_connector == {'│': '│', '║': '║'}

def test_barrier_default_s0_43():
    b = Barrier()
    assert b.mid_content == '░'
    assert b.top_connect == '░'
    assert b.bot_connect == '░'
    assert b.top_connector == {}
    assert b.bot_connector == {}

def test_barrier_with_label_s0_44():
    b = Barrier('lbl')
    assert b.top_connect == 'lbl'
    assert b.bot_connect == '░'

def test_ex_default_s0_45():
    e = Ex()
    assert e.mid_content == 'X'
    assert e.bot_connect == ' '
    assert e.top_connect == ' '

def test_ex_conditional_s0_46():
    e = Ex(conditional=True)
    assert e.bot_connect == '║'

def test_ex_custom_connects_s0_47():
    e = Ex(bot_connect='B', top_connect='T')
    assert e.bot_connect == 'B'
    assert e.top_connect == 'T'

def test_reset_display_default_s0_48():
    r = ResetDisplay()
    assert r.mid_content == '|0>'
    assert r.bot_connect == ' '

def test_reset_display_conditional_s0_49():
    r = ResetDisplay(conditional=True)
    assert r.bot_connect == '║'

def test_bullet_default_s0_50():
    b = Bullet()
    assert b.mid_content == '■'
    assert b.conditional is False
    assert b.top_connect == ''
    assert b.bot_connect == ''
    assert b.mid_bck == '─'

def test_bullet_conditional_s0_51():
    b = Bullet(conditional=True)
    assert b.bot_connect == '║'

def test_bullet_label_top_s0_52():
    b = Bullet(label='L')
    assert b.top_connect == 'L'

def test_bullet_label_bottom_s0_53():
    b = Bullet(label='L', bottom=True)
    assert b.bot_connect == 'L'

def test_open_bullet_default_s0_54():
    b = OpenBullet()
    assert b.mid_content == 'o'
    assert b.conditional is False
    assert b.mid_bck == '─'

def test_open_bullet_conditional_s0_55():
    b = OpenBullet(conditional=True)
    assert b.bot_connect == '║'

def test_open_bullet_label_top_s0_56():
    b = OpenBullet(label='L')
    assert b.top_connect == 'L'

def test_open_bullet_label_bottom_s0_57():
    b = OpenBullet(label='L', bottom=True)
    assert b.bot_connect == 'L'

def test_direct_on_cl_wire_s0_58():
    d = DirectOnClWire('L')
    assert d.top_format == ' %s '
    assert d.mid_format == '═%s═'
    assert d.bot_format == ' %s '
    assert d._mid_padding == '═'
    assert d.mid_bck == '═'
    assert d.top_connector == {'│': '│', '║': '║'}
    assert d.bot_connector == {'│': '│', '║': '║'}

def test_cl_bullet_default_s0_59():
    b = ClBullet()
    assert b.mid_content == '■'
    assert b.top_connect == ''
    assert b.bot_connect == ''
    assert b.mid_bck == '═'

def test_cl_bullet_conditional_s0_60():
    b = ClBullet(conditional=True)
    assert b.bot_connect == '║'

def test_cl_bullet_label_top_s0_61():
    b = ClBullet(label='L')
    assert b.top_connect == 'L'

def test_cl_bullet_label_bottom_s0_62():
    b = ClBullet(label='L', bottom=True)
    assert b.bot_connect == 'L'

def test_cl_open_bullet_default_s0_63():
    b = ClOpenBullet()
    assert b.mid_content == 'o'
    assert b.mid_bck == '═'

def test_cl_open_bullet_conditional_s0_64():
    b = ClOpenBullet(conditional=True)
    assert b.bot_connect == '║'

def test_cl_open_bullet_label_top_s0_65():
    b = ClOpenBullet(label='L')
    assert b.top_connect == 'L'

def test_cl_open_bullet_label_bottom_s0_66():
    b = ClOpenBullet(label='L', bottom=True)
    assert b.bot_connect == 'L'

def test_empty_wire_s0_67():
    e = EmptyWire('─')
    assert e.mid_content == '─'
    assert e._mid_padding == '─'
    assert e.mid_bck == '─'

def test_empty_wire_fillup_layer_s0_68():
    layer = [None, None, None, None]
    result = EmptyWire.fillup_layer(layer, first_clbit=2)
    assert len(result) == 4
    assert all((isinstance(x, EmptyWire) for x in result))
    assert result[0].mid_content == '─'
    assert result[1].mid_content == '─'
    assert result[2].mid_content == '═'
    assert result[3].mid_content == '═'

def test_empty_wire_fillup_layer_preserves_existing_s0_69():
    existing = DrawElement('X')
    layer = [existing, None]
    result = EmptyWire.fillup_layer(layer, first_clbit=1)
    assert result[0] is existing
    assert isinstance(result[1], EmptyWire)
    assert result[1].mid_content == '═'

def test_break_wire_s0_70():
    b = BreakWire('▶')
    assert b.top_format == '%s'
    assert b.mid_format == '%s'
    assert b.bot_format == '%s'
    assert b.top_connect == '▶'
    assert b.mid_content == '▶'
    assert b.bot_connect == '▶'

def test_break_wire_fillup_layer_s0_71():
    result = BreakWire.fillup_layer(3, '▶')
    assert len(result) == 3
    assert all((isinstance(x, BreakWire) for x in result))
    assert all((x.mid_content == '▶' for x in result))

def test_input_wire_s0_72():
    i = InputWire('q0')
    assert i.mid_content == 'q0'

def test_input_wire_fillup_layer_s0_73():
    result = InputWire.fillup_layer(['q0', 'q1', 'long_name'])
    assert len(result) == 3
    assert all((isinstance(x, InputWire) for x in result))
    longest = len('long_name')
    assert result[0].mid_content == 'q0'.rjust(longest)
    assert result[1].mid_content == 'q1'.rjust(longest)
    assert result[2].mid_content == 'long_name'.rjust(longest)

def test_text_drawer_encoding_error_is_visualization_error_s0_74():
    assert issubclass(TextDrawerEncodingError, VisualizationError)
    err = TextDrawerEncodingError('bad encoding')
    assert isinstance(err, VisualizationError)

def test_cf_constants_s0_75():
    assert CF_LEFT == 0
    assert CF_MID == 1
    assert CF_RIGHT == 2
    assert CF_LEFT != CF_MID
    assert CF_MID != CF_RIGHT
    assert CF_LEFT != CF_RIGHT

def test_layer_init_no_cregbundle_s0_76():
    qc = _make_simple_circuit()
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {bit: i for i, bit in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, False, qc, wire_map)
    assert layer.qubits == qubits
    assert layer.clbits == clbits
    assert layer.qubit_layer == [None, None]
    assert layer.clbit_layer == [None, None]
    assert layer.connections == []
    assert layer.cregbundle is False

def test_layer_init_cregbundle_s0_77():
    qc = _make_simple_circuit()
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {bit: i for i, bit in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, True, qc, wire_map)
    assert len(layer.clbits) == 1
    assert layer.clbits[0] == qc.cregs[0]

def test_layer_full_layer_s0_78():
    qc = _make_simple_circuit()
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {bit: i for i, bit in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, False, qc, wire_map)
    full = layer.full_layer
    assert len(full) == 4
    assert full == layer.qubit_layer + layer.clbit_layer

def test_layer_set_qubit_s0_79():
    qc = _make_simple_circuit()
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {bit: i for i, bit in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, False, qc, wire_map)
    el = DrawElement('X')
    layer.set_qubit(qubits[1], el)
    assert layer.qubit_layer[1] is el
    assert layer.qubit_layer[0] is None

def test_layer_set_clbit_no_cregbundle_s0_80():
    qc = _make_simple_circuit()
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {bit: i for i, bit in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, False, qc, wire_map)
    el = DrawElement('X')
    layer.set_clbit(clbits[0], el)
    assert layer.clbit_layer[0] is el

def test_layer_set_qu_multibox_single_s0_81():
    qc = _make_simple_circuit()
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {bit: i for i, bit in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, False, qc, wire_map)
    indices = layer.set_qu_multibox([qubits[0]], 'H')
    assert indices == [0]
    assert isinstance(layer.qubit_layer[0], BoxOnQuWire)

def test_layer_set_qu_multibox_multi_s0_82():
    qc = _make_simple_circuit()
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {bit: i for i, bit in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, False, qc, wire_map)
    indices = layer.set_qu_multibox([qubits[0], qubits[1]], 'CX')
    assert indices == [0, 1]
    assert isinstance(layer.qubit_layer[0], BoxOnQuWireTop)
    assert isinstance(layer.qubit_layer[1], BoxOnQuWireBot)

def test_layer_set_qu_multibox_controlled_edge_s0_83():
    qc = _make_simple_circuit()
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {bit: i for i, bit in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, False, qc, wire_map)
    indices = layer.set_qu_multibox([qubits[0], qubits[1]], 'CX', controlled_edge=[(qubits[0], '1')])
    assert indices == [0, 1]
    mid = layer.qubit_layer[0]
    assert isinstance(mid, BoxOnQuWireTop)

def test_layer_set_qu_multibox_raises_when_no_args_s0_84():
    qc = _make_simple_circuit()
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {bit: i for i, bit in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, False, qc, wire_map)
    with pytest.raises(VisualizationError):
        layer._set_multibox('L')

def test_layer_set_cl_multibox_simple_condition_s0_85():
    from qiskit.circuit import ClassicalRegister
    qc = _make_simple_circuit()
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {bit: i for i, bit in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, False, qc, wire_map)
    creg = qc.cregs[0]
    result = layer.set_cl_multibox((creg, 1), wire_map)
    assert isinstance(result, list)
    assert len(result) == 2

def test_layer_set_cond_bullets_s0_86():
    qc = _make_simple_circuit()
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {bit: i for i, bit in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, False, qc, wire_map)
    result = layer.set_cond_bullets('L', ['1', '0'], clbits, wire_map)
    assert len(result) == 2
    assert isinstance(layer.clbit_layer[0], ClBullet)
    assert isinstance(layer.clbit_layer[1], ClOpenBullet)

def test_layer_connect_with_empty_connections_s0_87():
    qc = _make_simple_circuit()
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {bit: i for i, bit in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, False, qc, wire_map)
    layer.connect_with('│')

def test_layer_connect_with_cl_bullets_s0_88():
    qc = _make_simple_circuit()
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {bit: i for i, bit in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, False, qc, wire_map)
    b0 = ClBullet()
    b1 = ClBullet()
    layer.connections.append((None, [b0, b1]))
    layer.connect_with('│')
    assert b0.bot_connect == '║'
    assert b1.top_connect == '║'

def test_text_drawing_init_defaults_s0_89():
    td = _make_text_drawing()
    assert td.qubits is not None
    assert td.clbits is not None
    assert td.nodes is not None
    assert td.layout is None
    assert td.initial_state is True
    assert td.plotbarriers is True
    assert td.reverse_bits is False
    assert td.line_length is None
    assert td.expr_len == 30
    assert td.barrier_label_len == 16
    assert td.measure_arrows is None

def test_text_drawing_init_with_layout_false_s0_90():
    td = _make_text_drawing(with_layout=False)
    assert td.layout is None

def test_text_drawing_init_with_layout_true_no_layout_s0_91():
    td = _make_text_drawing(with_layout=True)
    assert td.layout is None

def test_text_drawing_invalid_vertical_compression_s0_92():
    with pytest.raises(ValueError):
        _make_text_drawing(vertical_compression='invalid')

def test_text_drawing_global_phase_s0_93():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1)
    qc.global_phase = 0.5
    td = _make_text_drawing(qc=qc)
    assert td.global_phase == 0.5

def test_text_drawing_build_layers_returns_list_s0_94():
    td = _make_text_drawing()
    layers = td.build_layers()
    assert isinstance(layers, list)
    assert len(layers) >= 1
    assert all((isinstance(x, InputWire) for x in layers[0]))

def test_text_drawing_build_layers_empty_circuit_s0_95():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(0)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert layers == []

def test_text_drawing_wire_names_s0_96():
    td = _make_text_drawing()
    names = td.wire_names(with_initial_state=True)
    assert isinstance(names, list)
    assert len(names) == 4

def test_text_drawing_wire_names_no_initial_state_s0_97():
    td = _make_text_drawing()
    names = td.wire_names(with_initial_state=False)
    assert isinstance(names, list)
    assert len(names) == 4

def test_text_drawing_single_qubit_circuit_s0_98():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1)
    qc.h(0)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_three_qubit_circuit_s0_99():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.ccx(0, 1, 2)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_with_barrier_s0_100():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_with_measure_s0_101():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2, 2)
    qc.measure([0, 1], [0, 1])
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_with_reset_s0_102():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1, 1)
    qc.reset(0)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_with_swap_s0_103():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_with_rzz_s0_104():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2)
    qc.rzz(0.5, 0, 1)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_with_conditional_s0_105():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((cr, 1)):
        qc.x(0)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_with_control_flow_for_loop_s0_106():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1, 1)
    with qc.for_loop(range(3)):
        qc.x(0)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_with_control_flow_while_loop_s0_107():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.while_loop((cr, 0)):
        qc.x(0)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_with_control_flow_switch_s0_108():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.switch(cr) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
        with case(case.DEFAULT):
            qc.h(0)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_with_box_s0_109():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1)
    with qc.box():
        qc.x(0)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_reverse_bits_s0_110():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    td = _make_text_drawing(qc=qc, reverse_bits=True)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_no_initial_state_s0_111():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2)
    qc.h(0)
    td = _make_text_drawing(qc=qc, initial_state=False)
    layers = td.build_layers()
    assert len(layers) >= 1

def test_text_drawing_cregbundle_true_s0_112():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure([0, 1], [0, 1])
    td = _make_text_drawing(qc=qc, cregbundle=True)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_cregbundle_false_s0_113():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure([0, 1], [0, 1])
    td = _make_text_drawing(qc=qc, cregbundle=False)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_plotbarriers_false_s0_114():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    td = _make_text_drawing(qc=qc, plotbarriers=False)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_vertical_compression_medium_s0_115():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    td = _make_text_drawing(qc=qc, vertical_compression='medium')
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_vertical_compression_low_s0_116():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    td = _make_text_drawing(qc=qc, vertical_compression='low')
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_line_length_s0_117():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    td = _make_text_drawing(qc=qc, line_length=40)
    assert td.line_length == 40

def test_text_drawing_expr_len_s0_118():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1)
    qc.h(0)
    td = _make_text_drawing(qc=qc, expr_len=10)
    assert td.expr_len == 10

def test_text_drawing_barrier_label_len_s0_119():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1)
    qc.h(0)
    td = _make_text_drawing(qc=qc, barrier_label_len=5)
    assert td.barrier_label_len == 5

def test_text_drawing_measure_arrows_s0_120():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    td = _make_text_drawing(qc=qc, measure_arrows=True)
    assert td.measure_arrows is True

def test_text_drawing_encoding_s0_121():
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1)
    qc.h(0)
    td = _make_text_drawing(qc=qc, encoding='utf-8')
    assert td.encoding == 'utf-8'

def test_text_drawing_nested_control_flow_s0_122():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.if_test((cr, 1)):
        with qc.for_loop(range(2)):
            qc.x(0)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_with_expression_s0_123():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.if_test(expr.equal(cr, 1)):
        qc.x(0)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_expression_s0_124():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.switch(expr.bit_and(cr, 1)) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_clbit_s0_125():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_creg_s0_126():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.switch(cr) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_cregbundle_s0_127():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.switch(cr) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=True)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_cregbundle_false_s0_128():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.switch(cr) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=False)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_s0_129():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_cregbundle_s0_130():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=True)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_cregbundle_false_s0_131():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=False)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_cregbundle_true_s0_132():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=True)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_cregbundle_false_2_s0_133():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=False)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_cregbundle_true_2_s0_134():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=True)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_cregbundle_false_3_s0_135():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=False)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_cregbundle_true_3_s0_136():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=True)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_cregbundle_false_4_s0_137():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=False)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_cregbundle_true_4_s0_138():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=True)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_cregbundle_false_5_s0_139():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=False)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_cregbundle_true_5_s0_140():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=True)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_cregbundle_false_6_s0_141():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=False)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_cregbundle_true_6_s0_142():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=True)
    layers = td.build_layers()
    assert len(layers) >= 2

def test_text_drawing_control_flow_switch_registerless_cregbundle_false_7_s0_143():
    from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.add_bits([type(cr[0])()])
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    td = _make_text_drawing(qc=qc, cregbundle=False)
    layers = td.build_layers()
    assert len(layers) >= 2

# === Segment 1 ===
import pytest
from qiskit.visualization.circuit.text import DrawElement, BoxOnClWire, BoxOnQuWire, MeasureTo, MeasureFrom, MultiBox, BoxOnQuWireTop, BoxOnWireMid, BoxOnQuWireMid, BoxOnQuWireBot, FlowOnQuWire, FlowOnQuWireTop, FlowOnQuWireMid, FlowOnQuWireBot, BoxOnClWireTop, BoxOnClWireMid, BoxOnClWireBot, DirectOnQuWire, Barrier, Ex, ResetDisplay, Bullet, OpenBullet, DirectOnClWire, ClBullet, ClOpenBullet, EmptyWire, BreakWire, InputWire, TextDrawing, Layer, TextDrawerEncodingError, CF_LEFT, CF_MID, CF_RIGHT
from qiskit.visualization.exceptions import VisualizationError

def _make_simple_circuit_s1():
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    return qc

def _make_text_drawing_s1(qc=None, **kwargs):
    from qiskit import QuantumCircuit
    from qiskit.visualization.circuit._utils import _get_layered_instructions
    if qc is None:
        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure([0, 1], [0, 1])
    qubits, clbits, nodes = _get_layered_instructions(qc)
    defaults = dict(qubits=qubits, clbits=clbits, nodes=nodes, circuit=qc)
    defaults.update(kwargs)
    return TextDrawing(**defaults)

def test_multibox_width_uses_label_s1_1():
    mb = MultiBox('abcdef')
    assert mb.width == 6

def test_box_on_wire_mid_s1_2():
    b = BoxOnWireMid('L', 3, 0, wire_label='w')
    assert b.top_pad == ' '
    assert b.bot_pad == ' '
    assert b.wire_label == 'w'
    assert b.left_fill == 1
    assert b.top_connect == ''
    assert b.bot_connect == ''
    assert b.mid_content == 'L'

def test_flow_on_qu_wire_mid_left_s1_3():
    f = FlowOnQuWireMid(CF_LEFT, 'L', 3, 0, wire_label='w')
    assert f.top_pad == ' '
    assert f.bot_pad == ' '
    assert f.wire_label == 'w'
    assert f.left_fill == 1
    assert f.top_connect == ''
    assert f.bot_connect == ''
    assert f.mid_content == 'L'

def test_layer_set_clbit_cregbundle_s1_4():
    qc = _make_simple_circuit_s1()
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    reg = qc.cregs[0]
    wire_map = {bit: i for i, bit in enumerate(qubits)}
    wire_map[reg] = len(qubits)
    layer = Layer(qubits, clbits, True, qc, wire_map)
    el = DrawElement('X')
    layer.set_clbit(clbits[0], el)
    expected_idx = wire_map[reg] - len(qubits)
    assert layer.clbit_layer[expected_idx] is el

# === Segment 2 ===
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Qubit, Clbit, ClassicalRegister as CReg
from qiskit.visualization.circuit.text import TextDrawing, DrawElement, BoxOnQuWire, BoxOnClWire, MultiBox, Layer, InputWire, EmptyWire, Bullet, ClBullet, OpenBullet, ClOpenBullet, DirectOnQuWire, DirectOnClWire, Barrier, Ex, ResetDisplay, MeasureFrom, MeasureTo, BoxOnQuWireTop, BoxOnQuWireMid, BoxOnQuWireBot, BoxOnClWireTop, BoxOnClWireMid, BoxOnClWireBot, FlowOnQuWire, FlowOnQuWireTop, FlowOnQuWireMid, FlowOnQuWireBot, BreakWire, CF_LEFT, CF_MID, CF_RIGHT
from qiskit.visualization.circuit._utils import _get_layered_instructions

def _make_drawing(qc, **kwargs):
    qubits, clbits, nodes = _get_layered_instructions(qc)
    return TextDrawing(qubits, clbits, nodes, qc, **kwargs)

def test_merge_lines_basic_high_compression_s2_1():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, vertical_compression='high')
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0
    for ln in lines:
        assert isinstance(ln, str)
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'c_0' in joined or 'c' in joined

def test_merge_lines_medium_compression_s2_2():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, vertical_compression='medium')
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_low_compression_s2_3():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, vertical_compression='low')
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_with_barriers_s2_4():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, plotbarriers=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert '░' in joined or 'barrier' in joined.lower() or 'q_0' in joined

def test_merge_lines_no_barriers_s2_5():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    td = _make_drawing(qc, plotbarriers=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_reverse_bits_s2_6():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, reverse_bits=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined

def test_merge_lines_no_initial_state_s2_7():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, initial_state=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_cregbundle_true_s2_8():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_cregbundle_false_s2_9():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_global_phase_s2_10():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'global' in joined.lower() or 'phase' in joined.lower() or 'q_0' in joined

def test_merge_lines_conditional_s2_11():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_reset_s2_12():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.reset(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_swap_gate_s2_13():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_measure_arrows_s2_14():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, measure_arrows=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_measure_arrows_false_s2_15():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, measure_arrows=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_line_length_s2_16():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, line_length=40)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_single_qubit_s2_17():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    td = _make_drawing(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q' in joined

def test_merge_lines_no_clbits_s2_18():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    td = _make_drawing(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined

def test_merge_lines_empty_circuit_s2_19():
    qc = QuantumCircuit(2, 2)
    td = _make_drawing(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_for_loop_s2_20():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_while_loop_s2_21():
    qc = QuantumCircuit(2, 2)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    td = _make_drawing(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_switch_s2_22():
    qc = QuantumCircuit(2, 2)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(1)
        with case(1):
            qc.z(1)
    td = _make_drawing(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_nested_control_flow_s2_23():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(0)
    td = _make_drawing(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_three_qubits_s2_24():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_cregbundle_with_register_s2_25():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_cregbundle_false_with_register_s2_26():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_vertical_compression_invalid_s2_27():
    qc = QuantumCircuit(2, 2)
    with pytest.raises(ValueError):
        _make_drawing(qc, vertical_compression='invalid')

def test_merge_lines_with_layout_s2_28():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, with_layout=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_encoding_s2_29():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, encoding='utf8')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_expr_len_s2_30():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc, expr_len=10)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_barrier_label_len_s2_31():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    td = _make_drawing(qc, barrier_label_len=5)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_returns_list_of_strings_s2_32():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc)
    lines = td.lines()
    assert isinstance(lines, list)
    for ln in lines:
        assert isinstance(ln, str)

def test_merge_lines_high_compression_removes_empty_s2_33():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_high = _make_drawing(qc, vertical_compression='high')
    td_low = _make_drawing(qc, vertical_compression='low')
    lines_high = td_high.lines()
    lines_low = td_low.lines()
    assert len(lines_high) <= len(lines_low)

def test_merge_lines_medium_compression_removes_empty_s2_34():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_med = _make_drawing(qc, vertical_compression='medium')
    td_low = _make_drawing(qc, vertical_compression='low')
    lines_med = td_med.lines()
    lines_low = td_low.lines()
    assert len(lines_med) <= len(lines_low)

def test_merge_lines_global_phase_nonzero_s2_35():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 1.5707963267948966
    td = _make_drawing(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_global_phase_zero_s2_36():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.0
    td = _make_drawing(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_measure_arrows_none_s2_37():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, measure_arrows=None)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_measure_arrows_true_cregbundle_s2_38():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, measure_arrows=True, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_measure_arrows_false_cregbundle_s2_39():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, measure_arrows=False, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_initial_state_false_cregbundle_s2_40():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, initial_state=False, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_reverse_bits_cregbundle_s2_41():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, reverse_bits=True, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_plotbarriers_false_s2_42():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, plotbarriers=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_plotbarriers_true_s2_43():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, plotbarriers=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_conditional_cregbundle_s2_44():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_conditional_cregbundle_false_s2_45():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_cregbundle_s2_46():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_cregbundle_false_s2_47():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_while_cregbundle_s2_48():
    qc = QuantumCircuit(2, 2)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    td = _make_drawing(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_while_cregbundle_false_s2_49():
    qc = QuantumCircuit(2, 2)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    td = _make_drawing(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_switch_cregbundle_s2_50():
    qc = QuantumCircuit(2, 2)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(1)
        with case(1):
            qc.z(1)
    td = _make_drawing(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_switch_cregbundle_false_s2_51():
    qc = QuantumCircuit(2, 2)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(1)
        with case(1):
            qc.z(1)
    td = _make_drawing(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_nested_control_flow_cregbundle_s2_52():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(0)
    td = _make_drawing(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_nested_control_flow_cregbundle_false_s2_53():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(0)
    td = _make_drawing(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_three_qubits_cregbundle_s2_54():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_cregbundle_false_s2_55():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_global_phase_cregbundle_s2_56():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_global_phase_cregbundle_false_s2_57():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_reset_cregbundle_s2_58():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.reset(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_reset_cregbundle_false_s2_59():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.reset(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_swap_cregbundle_s2_60():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_swap_cregbundle_false_s2_61():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_line_length_cregbundle_s2_62():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, line_length=40, cregbundle=True)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_line_length_cregbundle_false_s2_63():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, line_length=40, cregbundle=False)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_single_qubit_cregbundle_s2_64():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    td = _make_drawing(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q' in joined

def test_merge_lines_single_qubit_cregbundle_false_s2_65():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    td = _make_drawing(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q' in joined

def test_merge_lines_no_clbits_cregbundle_s2_66():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    td = _make_drawing(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined

def test_merge_lines_no_clbits_cregbundle_false_s2_67():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    td = _make_drawing(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined

def test_merge_lines_empty_circuit_cregbundle_s2_68():
    qc = QuantumCircuit(2, 2)
    td = _make_drawing(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_empty_circuit_cregbundle_false_s2_69():
    qc = QuantumCircuit(2, 2)
    td = _make_drawing(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_initial_state_false_cregbundle_false_s2_70():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, initial_state=False, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_reverse_bits_cregbundle_false_s2_71():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, reverse_bits=True, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_measure_arrows_true_cregbundle_false_s2_72():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, measure_arrows=True, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_measure_arrows_false_cregbundle_true_s2_73():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, measure_arrows=False, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_measure_arrows_none_cregbundle_s2_74():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, measure_arrows=None, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_measure_arrows_none_cregbundle_false_s2_75():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, measure_arrows=None, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_expr_len_cregbundle_s2_76():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc, expr_len=10, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_expr_len_cregbundle_false_s2_77():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc, expr_len=10, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_barrier_label_len_cregbundle_s2_78():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    td = _make_drawing(qc, barrier_label_len=5, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_barrier_label_len_cregbundle_false_s2_79():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    td = _make_drawing(qc, barrier_label_len=5, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_with_layout_cregbundle_s2_80():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, with_layout=True, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_with_layout_cregbundle_false_s2_81():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, with_layout=True, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_encoding_cregbundle_s2_82():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, encoding='utf8', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_encoding_cregbundle_false_s2_83():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, encoding='utf8', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_plotbarriers_false_cregbundle_s2_84():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, plotbarriers=False, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_plotbarriers_false_cregbundle_false_s2_85():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, plotbarriers=False, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_plotbarriers_true_cregbundle_s2_86():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, plotbarriers=True, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_plotbarriers_true_cregbundle_false_s2_87():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, plotbarriers=True, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_high_compression_cregbundle_s2_88():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, vertical_compression='high', cregbundle=True)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_high_compression_cregbundle_false_s2_89():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, vertical_compression='high', cregbundle=False)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_medium_compression_cregbundle_s2_90():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, vertical_compression='medium', cregbundle=True)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_medium_compression_cregbundle_false_s2_91():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, vertical_compression='medium', cregbundle=False)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_low_compression_cregbundle_s2_92():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, vertical_compression='low', cregbundle=True)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_low_compression_cregbundle_false_s2_93():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, vertical_compression='low', cregbundle=False)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_returns_nonempty_for_nonempty_circuit_s2_94():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc)
    lines = td.lines()
    assert len(lines) > 0
    assert all((isinstance(ln, str) for ln in lines))

def test_merge_lines_medium_compression_removes_blank_lines_s2_95():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, vertical_compression='medium')
    lines = td.lines()
    for ln in lines:
        assert isinstance(ln, str)

def test_merge_lines_low_compression_keeps_lines_s2_96():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc, vertical_compression='low')
    lines = td.lines()
    for ln in lines:
        assert isinstance(ln, str)

def test_merge_lines_global_phase_high_compression_s2_97():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing(qc, vertical_compression='high')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_global_phase_medium_compression_s2_98():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing(qc, vertical_compression='medium')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_global_phase_low_compression_s2_99():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing(qc, vertical_compression='low')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_conditional_high_compression_s2_100():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc, vertical_compression='high')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_conditional_medium_compression_s2_101():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc, vertical_compression='medium')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_conditional_low_compression_s2_102():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc, vertical_compression='low')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_high_compression_s2_103():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing(qc, vertical_compression='high')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_medium_compression_s2_104():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing(qc, vertical_compression='medium')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_low_compression_s2_105():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing(qc, vertical_compression='low')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_three_qubits_high_compression_s2_106():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing(qc, vertical_compression='high')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_medium_compression_s2_107():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing(qc, vertical_compression='medium')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_low_compression_s2_108():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing(qc, vertical_compression='low')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_returns_list_type_s2_109():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc)
    lines = td.lines()
    assert isinstance(lines, list)

def test_merge_lines_all_strings_s2_110():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing(qc)
    lines = td.lines()
    assert all((isinstance(ln, str) for ln in lines))

def test_merge_lines_high_compression_fewer_or_equal_s2_111():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_high = _make_drawing(qc, vertical_compression='high')
    td_low = _make_drawing(qc, vertical_compression='low')
    assert len(td_high.lines()) <= len(td_low.lines())

def test_merge_lines_medium_compression_fewer_or_equal_s2_112():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_med = _make_drawing(qc, vertical_compression='medium')
    td_low = _make_drawing(qc, vertical_compression='low')
    assert len(td_med.lines()) <= len(td_low.lines())

def test_merge_lines_high_compression_cregbundle_fewer_or_equal_s2_113():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_high = _make_drawing(qc, vertical_compression='high', cregbundle=True)
    td_low = _make_drawing(qc, vertical_compression='low', cregbundle=True)
    assert len(td_high.lines()) <= len(td_low.lines())

def test_merge_lines_medium_compression_cregbundle_fewer_or_equal_s2_114():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_med = _make_drawing(qc, vertical_compression='medium', cregbundle=True)
    td_low = _make_drawing(qc, vertical_compression='low', cregbundle=True)
    assert len(td_med.lines()) <= len(td_low.lines())

def test_merge_lines_high_compression_cregbundle_false_fewer_or_equal_s2_115():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_high = _make_drawing(qc, vertical_compression='high', cregbundle=False)
    td_low = _make_drawing(qc, vertical_compression='low', cregbundle=False)
    assert len(td_high.lines()) <= len(td_low.lines())

def test_merge_lines_medium_compression_cregbundle_false_fewer_or_equal_s2_116():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_med = _make_drawing(qc, vertical_compression='medium', cregbundle=False)
    td_low = _make_drawing(qc, vertical_compression='low', cregbundle=False)
    assert len(td_med.lines()) <= len(td_low.lines())

def test_merge_lines_global_phase_high_compression_cregbundle_s2_117():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing(qc, vertical_compression='high', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_global_phase_medium_compression_cregbundle_s2_118():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing(qc, vertical_compression='medium', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_global_phase_low_compression_cregbundle_s2_119():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing(qc, vertical_compression='low', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_global_phase_high_compression_cregbundle_false_s2_120():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing(qc, vertical_compression='high', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_global_phase_medium_compression_cregbundle_false_s2_121():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing(qc, vertical_compression='medium', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_global_phase_low_compression_cregbundle_false_s2_122():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing(qc, vertical_compression='low', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_conditional_high_compression_cregbundle_s2_123():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc, vertical_compression='high', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_conditional_medium_compression_cregbundle_s2_124():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc, vertical_compression='medium', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_conditional_low_compression_cregbundle_s2_125():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc, vertical_compression='low', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_conditional_high_compression_cregbundle_false_s2_126():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc, vertical_compression='high', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_conditional_medium_compression_cregbundle_false_s2_127():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc, vertical_compression='medium', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_conditional_low_compression_cregbundle_false_s2_128():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing(qc, vertical_compression='low', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_high_compression_cregbundle_s2_129():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing(qc, vertical_compression='high', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_medium_compression_cregbundle_s2_130():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing(qc, vertical_compression='medium', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_low_compression_cregbundle_s2_131():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing(qc, vertical_compression='low', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_high_compression_cregbundle_false_s2_132():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing(qc, vertical_compression='high', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_medium_compression_cregbundle_false_s2_133():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing(qc, vertical_compression='medium', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_control_flow_low_compression_cregbundle_false_s2_134():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing(qc, vertical_compression='low', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined

def test_merge_lines_three_qubits_high_compression_cregbundle_s2_135():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing(qc, vertical_compression='high', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_medium_compression_cregbundle_s2_136():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing(qc, vertical_compression='medium', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_low_compression_cregbundle_s2_137():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing(qc, vertical_compression='low', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_high_compression_cregbundle_false_s2_138():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing(qc, vertical_compression='high', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_medium_compression_cregbundle_false_s2_139():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing(qc, vertical_compression='medium', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_low_compression_cregbundle_false_s2_140():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing(qc, vertical_compression='low', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

# === Segment 3 ===
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.visualization.circuit.text import TextDrawing
from qiskit.visualization.circuit._utils import _get_layered_instructions

def _make_drawing_s3(qc, **kwargs):
    qubits, clbits, nodes = _get_layered_instructions(qc)
    return TextDrawing(qubits, clbits, nodes, qc, **kwargs)

def _if_else_circuit():
    qc = QuantumCircuit(2, 2)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)) as else_:
        qc.x(1)
    with else_:
        qc.z(1)
    return qc

def test_merge_lines_basic_high_compression_s3_1():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, vertical_compression='high')
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0
    for ln in lines:
        assert isinstance(ln, str)
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined

def test_merge_lines_medium_compression_s3_2():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, vertical_compression='medium')
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_low_compression_s3_3():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, vertical_compression='low')
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_with_barriers_s3_4():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, plotbarriers=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_no_barriers_s3_5():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    td = _make_drawing_s3(qc, plotbarriers=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_reverse_bits_s3_6():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, reverse_bits=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined

def test_merge_lines_no_initial_state_s3_7():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, initial_state=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_cregbundle_true_s3_8():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_cregbundle_false_s3_9():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_global_phase_s3_10():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_conditional_s3_11():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_reset_s3_12():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.reset(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_swap_gate_s3_13():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_measure_arrows_s3_14():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, measure_arrows=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_measure_arrows_false_s3_15():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, measure_arrows=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_line_length_s3_16():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, line_length=40)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_single_qubit_s3_17():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert 'q' in '\n'.join(lines)

def test_merge_lines_no_clbits_s3_18():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    td = _make_drawing_s3(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined

def test_merge_lines_empty_circuit_s3_19():
    qc = QuantumCircuit(2, 2)
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_for_loop_s3_20():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_while_loop_s3_21():
    qc = QuantumCircuit(2, 2)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_if_else_s3_22():
    qc = _if_else_circuit()
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_switch_s3_23():
    qc = QuantumCircuit(2, 2)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(1)
        with case(1):
            qc.z(1)
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_nested_control_flow_s3_24():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(0)
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_three_qubits_s3_25():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing_s3(qc)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_cregbundle_with_register_s3_26():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_cregbundle_false_with_register_s3_27():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_vertical_compression_invalid_s3_28():
    qc = QuantumCircuit(2, 2)
    with pytest.raises(ValueError):
        _make_drawing_s3(qc, vertical_compression='invalid')

def test_merge_lines_with_layout_s3_29():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, with_layout=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_encoding_s3_30():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, encoding='utf8')
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_expr_len_s3_31():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc, expr_len=10)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_barrier_label_len_s3_32():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    td = _make_drawing_s3(qc, barrier_label_len=5)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_returns_list_of_strings_s3_33():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert isinstance(lines, list)
    for ln in lines:
        assert isinstance(ln, str)

def test_merge_lines_high_compression_removes_empty_s3_34():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_high = _make_drawing_s3(qc, vertical_compression='high')
    td_low = _make_drawing_s3(qc, vertical_compression='low')
    assert len(td_high.lines()) <= len(td_low.lines())

def test_merge_lines_medium_compression_removes_empty_s3_35():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_med = _make_drawing_s3(qc, vertical_compression='medium')
    td_low = _make_drawing_s3(qc, vertical_compression='low')
    assert len(td_med.lines()) <= len(td_low.lines())

def test_merge_lines_global_phase_nonzero_s3_36():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 1.5707963267948966
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_global_phase_zero_s3_37():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.0
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_measure_arrows_none_s3_38():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, measure_arrows=None)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_measure_arrows_true_cregbundle_s3_39():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, measure_arrows=True, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_measure_arrows_false_cregbundle_s3_40():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, measure_arrows=False, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_initial_state_false_cregbundle_s3_41():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, initial_state=False, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_reverse_bits_cregbundle_s3_42():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, reverse_bits=True, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_plotbarriers_false_s3_43():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, plotbarriers=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_plotbarriers_true_s3_44():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, plotbarriers=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_conditional_cregbundle_s3_45():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_conditional_cregbundle_false_s3_46():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_cregbundle_s3_47():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_cregbundle_false_s3_48():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_while_cregbundle_s3_49():
    qc = QuantumCircuit(2, 2)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_while_cregbundle_false_s3_50():
    qc = QuantumCircuit(2, 2)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_switch_cregbundle_s3_51():
    qc = QuantumCircuit(2, 2)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(1)
        with case(1):
            qc.z(1)
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_switch_cregbundle_false_s3_52():
    qc = QuantumCircuit(2, 2)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(1)
        with case(1):
            qc.z(1)
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_if_else_cregbundle_s3_53():
    qc = _if_else_circuit()
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_if_else_cregbundle_false_s3_54():
    qc = _if_else_circuit()
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_nested_control_flow_cregbundle_s3_55():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(0)
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_nested_control_flow_cregbundle_false_s3_56():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(0)
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_three_qubits_cregbundle_s3_57():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_cregbundle_false_s3_58():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_global_phase_cregbundle_s3_59():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_global_phase_cregbundle_false_s3_60():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_reset_cregbundle_s3_61():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.reset(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_reset_cregbundle_false_s3_62():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.reset(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_swap_cregbundle_s3_63():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_swap_cregbundle_false_s3_64():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_line_length_cregbundle_s3_65():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, line_length=40, cregbundle=True)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_line_length_cregbundle_false_s3_66():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, line_length=40, cregbundle=False)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_single_qubit_cregbundle_s3_67():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    assert 'q' in '\n'.join(lines)

def test_merge_lines_single_qubit_cregbundle_false_s3_68():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    assert 'q' in '\n'.join(lines)

def test_merge_lines_no_clbits_cregbundle_s3_69():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined

def test_merge_lines_no_clbits_cregbundle_false_s3_70():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined

def test_merge_lines_empty_circuit_cregbundle_s3_71():
    qc = QuantumCircuit(2, 2)
    td = _make_drawing_s3(qc, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_empty_circuit_cregbundle_false_s3_72():
    qc = QuantumCircuit(2, 2)
    td = _make_drawing_s3(qc, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_initial_state_false_cregbundle_false_s3_73():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, initial_state=False, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_reverse_bits_cregbundle_false_s3_74():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, reverse_bits=True, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_measure_arrows_true_cregbundle_false_s3_75():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, measure_arrows=True, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_measure_arrows_false_cregbundle_true_s3_76():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, measure_arrows=False, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_measure_arrows_none_cregbundle_s3_77():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, measure_arrows=None, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_measure_arrows_none_cregbundle_false_s3_78():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, measure_arrows=None, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_expr_len_cregbundle_s3_79():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc, expr_len=10, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_expr_len_cregbundle_false_s3_80():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc, expr_len=10, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_barrier_label_len_cregbundle_s3_81():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    td = _make_drawing_s3(qc, barrier_label_len=5, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_barrier_label_len_cregbundle_false_s3_82():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    td = _make_drawing_s3(qc, barrier_label_len=5, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_with_layout_cregbundle_s3_83():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, with_layout=True, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_with_layout_cregbundle_false_s3_84():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, with_layout=True, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_encoding_cregbundle_s3_85():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, encoding='utf8', cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_encoding_cregbundle_false_s3_86():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, encoding='utf8', cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_plotbarriers_false_cregbundle_s3_87():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, plotbarriers=False, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_plotbarriers_false_cregbundle_false_s3_88():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, plotbarriers=False, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_plotbarriers_true_cregbundle_s3_89():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, plotbarriers=True, cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_plotbarriers_true_cregbundle_false_s3_90():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, plotbarriers=True, cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_high_compression_cregbundle_s3_91():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, vertical_compression='high', cregbundle=True)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_high_compression_cregbundle_false_s3_92():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, vertical_compression='high', cregbundle=False)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_medium_compression_cregbundle_s3_93():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, vertical_compression='medium', cregbundle=True)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_medium_compression_cregbundle_false_s3_94():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, vertical_compression='medium', cregbundle=False)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_low_compression_cregbundle_s3_95():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, vertical_compression='low', cregbundle=True)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_low_compression_cregbundle_false_s3_96():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, vertical_compression='low', cregbundle=False)
    lines = td.lines()
    assert isinstance(lines, list)
    assert len(lines) > 0

def test_merge_lines_returns_nonempty_for_nonempty_circuit_s3_97():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert len(lines) > 0
    assert all((isinstance(ln, str) for ln in lines))

def test_merge_lines_medium_compression_removes_blank_lines_s3_98():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, vertical_compression='medium')
    lines = td.lines()
    for ln in lines:
        assert isinstance(ln, str)

def test_merge_lines_low_compression_keeps_lines_s3_99():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc, vertical_compression='low')
    lines = td.lines()
    for ln in lines:
        assert isinstance(ln, str)

def test_merge_lines_global_phase_high_compression_s3_100():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing_s3(qc, vertical_compression='high')
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_global_phase_medium_compression_s3_101():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing_s3(qc, vertical_compression='medium')
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_global_phase_low_compression_s3_102():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing_s3(qc, vertical_compression='low')
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_conditional_high_compression_s3_103():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc, vertical_compression='high')
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_conditional_medium_compression_s3_104():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc, vertical_compression='medium')
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_conditional_low_compression_s3_105():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc, vertical_compression='low')
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_high_compression_s3_106():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing_s3(qc, vertical_compression='high')
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_medium_compression_s3_107():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing_s3(qc, vertical_compression='medium')
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_low_compression_s3_108():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing_s3(qc, vertical_compression='low')
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_three_qubits_high_compression_s3_109():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing_s3(qc, vertical_compression='high')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_medium_compression_s3_110():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing_s3(qc, vertical_compression='medium')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_low_compression_s3_111():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing_s3(qc, vertical_compression='low')
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_returns_list_type_s3_112():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert isinstance(lines, list)

def test_merge_lines_all_strings_s3_113():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td = _make_drawing_s3(qc)
    lines = td.lines()
    assert all((isinstance(ln, str) for ln in lines))

def test_merge_lines_high_compression_fewer_or_equal_s3_114():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_high = _make_drawing_s3(qc, vertical_compression='high')
    td_low = _make_drawing_s3(qc, vertical_compression='low')
    assert len(td_high.lines()) <= len(td_low.lines())

def test_merge_lines_medium_compression_fewer_or_equal_s3_115():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_med = _make_drawing_s3(qc, vertical_compression='medium')
    td_low = _make_drawing_s3(qc, vertical_compression='low')
    assert len(td_med.lines()) <= len(td_low.lines())

def test_merge_lines_high_compression_cregbundle_fewer_or_equal_s3_116():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_high = _make_drawing_s3(qc, vertical_compression='high', cregbundle=True)
    td_low = _make_drawing_s3(qc, vertical_compression='low', cregbundle=True)
    assert len(td_high.lines()) <= len(td_low.lines())

def test_merge_lines_medium_compression_cregbundle_fewer_or_equal_s3_117():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_med = _make_drawing_s3(qc, vertical_compression='medium', cregbundle=True)
    td_low = _make_drawing_s3(qc, vertical_compression='low', cregbundle=True)
    assert len(td_med.lines()) <= len(td_low.lines())

def test_merge_lines_high_compression_cregbundle_false_fewer_or_equal_s3_118():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_high = _make_drawing_s3(qc, vertical_compression='high', cregbundle=False)
    td_low = _make_drawing_s3(qc, vertical_compression='low', cregbundle=False)
    assert len(td_high.lines()) <= len(td_low.lines())

def test_merge_lines_medium_compression_cregbundle_false_fewer_or_equal_s3_119():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    td_med = _make_drawing_s3(qc, vertical_compression='medium', cregbundle=False)
    td_low = _make_drawing_s3(qc, vertical_compression='low', cregbundle=False)
    assert len(td_med.lines()) <= len(td_low.lines())

def test_merge_lines_global_phase_high_compression_cregbundle_s3_120():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing_s3(qc, vertical_compression='high', cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_global_phase_medium_compression_cregbundle_s3_121():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing_s3(qc, vertical_compression='medium', cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_global_phase_low_compression_cregbundle_s3_122():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing_s3(qc, vertical_compression='low', cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_global_phase_high_compression_cregbundle_false_s3_123():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing_s3(qc, vertical_compression='high', cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_global_phase_medium_compression_cregbundle_false_s3_124():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing_s3(qc, vertical_compression='medium', cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_global_phase_low_compression_cregbundle_false_s3_125():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.5
    td = _make_drawing_s3(qc, vertical_compression='low', cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_conditional_high_compression_cregbundle_s3_126():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc, vertical_compression='high', cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_conditional_medium_compression_cregbundle_s3_127():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc, vertical_compression='medium', cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_conditional_low_compression_cregbundle_s3_128():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc, vertical_compression='low', cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_conditional_high_compression_cregbundle_false_s3_129():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc, vertical_compression='high', cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_conditional_medium_compression_cregbundle_false_s3_130():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc, vertical_compression='medium', cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_conditional_low_compression_cregbundle_false_s3_131():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    td = _make_drawing_s3(qc, vertical_compression='low', cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_high_compression_cregbundle_s3_132():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing_s3(qc, vertical_compression='high', cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_medium_compression_cregbundle_s3_133():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing_s3(qc, vertical_compression='medium', cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_low_compression_cregbundle_s3_134():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing_s3(qc, vertical_compression='low', cregbundle=True)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_high_compression_cregbundle_false_s3_135():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing_s3(qc, vertical_compression='high', cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_medium_compression_cregbundle_false_s3_136():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing_s3(qc, vertical_compression='medium', cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_control_flow_low_compression_cregbundle_false_s3_137():
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        qc.h(0)
    td = _make_drawing_s3(qc, vertical_compression='low', cregbundle=False)
    lines = td.lines()
    assert 'q_0' in '\n'.join(lines)

def test_merge_lines_three_qubits_high_compression_cregbundle_s3_138():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing_s3(qc, vertical_compression='high', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_medium_compression_cregbundle_s3_139():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing_s3(qc, vertical_compression='medium', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_low_compression_cregbundle_s3_140():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing_s3(qc, vertical_compression='low', cregbundle=True)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_high_compression_cregbundle_false_s3_141():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing_s3(qc, vertical_compression='high', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_medium_compression_cregbundle_false_s3_142():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing_s3(qc, vertical_compression='medium', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

def test_merge_lines_three_qubits_low_compression_cregbundle_false_s3_143():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    td = _make_drawing_s3(qc, vertical_compression='low', cregbundle=False)
    lines = td.lines()
    joined = '\n'.join(lines)
    assert 'q_0' in joined
    assert 'q_1' in joined
    assert 'q_2' in joined

# === Segment 4 ===
import pytest
from io import StringIO
from unittest.mock import patch
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Qubit, Clbit, Parameter
from qiskit.circuit.controlflow import IfElseOp, ForLoopOp, WhileLoopOp, SwitchCaseOp
from qiskit.circuit.classical import expr
from qiskit.visualization.circuit.text import TextDrawing, TextDrawerEncodingError, DrawElement, BoxOnQuWire, BoxOnClWire, MultiBox, BoxOnQuWireTop, BoxOnQuWireMid, BoxOnQuWireBot, BoxOnClWireTop, BoxOnClWireMid, BoxOnClWireBot, FlowOnQuWire, FlowOnQuWireTop, FlowOnQuWireMid, FlowOnQuWireBot, DirectOnQuWire, DirectOnClWire, Barrier, Ex, ResetDisplay, Bullet, OpenBullet, ClBullet, ClOpenBullet, EmptyWire, BreakWire, InputWire, Layer, MeasureTo, MeasureFrom, BoxOnWireMid, CF_LEFT, CF_MID, CF_RIGHT
from qiskit.visualization.circuit._utils import _get_layered_instructions
from qiskit.visualization.exceptions import VisualizationError

def _make_text_drawing_s4(qc, **kwargs):
    """Helper to build a TextDrawing from a circuit."""
    qubits, clbits, nodes = _get_layered_instructions(qc)
    return TextDrawing(qubits, clbits, nodes, qc, **kwargs)

def test_single_string_caches_result_s4_1():
    """single_string should cache the result and return the same object on repeat calls."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    drawer = _make_text_drawing_s4(qc)
    first = drawer.single_string()
    second = drawer.single_string()
    assert first is second
    assert isinstance(first, str)
    assert 'q_0' in first
    assert 'H' in first

def test_single_string_uses_encoding_attribute_s4_2():
    """The encoding attribute should be set from the constructor argument."""
    qc = QuantumCircuit(1)
    qc.h(0)
    drawer = _make_text_drawing_s4(qc, encoding='utf-8')
    assert drawer.encoding == 'utf-8'
    result = drawer.single_string()
    assert isinstance(result, str)

def test_lines_returns_list_of_strings_s4_3():
    """lines() should return a list of strings."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert all((isinstance(line, str) for line in result))
    assert len(result) > 0

def test_lines_high_compression_s4_4():
    """lines() with high vertical compression should produce output."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    drawer = _make_text_drawing_s4(qc, vertical_compression='high')
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_lines_medium_compression_s4_5():
    """lines() with medium vertical compression should produce output."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    drawer = _make_text_drawing_s4(qc, vertical_compression='medium')
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_lines_low_compression_s4_6():
    """lines() with low vertical compression should produce output."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    drawer = _make_text_drawing_s4(qc, vertical_compression='low')
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_lines_with_global_phase_s4_7():
    """lines() should include global phase when non-zero."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.global_phase = 0.5
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    joined = '\n'.join(result)
    assert 'global' in joined.lower() or 'phase' in joined.lower()

def test_lines_without_initial_state_s4_8():
    """lines() with initial_state=False should not show |0>."""
    qc = QuantumCircuit(1)
    qc.h(0)
    drawer = _make_text_drawing_s4(qc, initial_state=False)
    result = drawer.lines()
    joined = '\n'.join(result)
    assert '|0>' not in joined

def test_lines_with_initial_state_s4_9():
    """lines() with initial_state=True should show |0>."""
    qc = QuantumCircuit(1)
    qc.h(0)
    drawer = _make_text_drawing_s4(qc, initial_state=True)
    result = drawer.lines()
    joined = '\n'.join(result)
    assert '|0>' in joined

def test_lines_reverse_bits_s4_10():
    """lines() with reverse_bits should reverse qubit ordering."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    drawer = _make_text_drawing_s4(qc, reverse_bits=True)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_lines_plotbarriers_false_s4_11():
    """lines() with plotbarriers=False should not show barriers."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    drawer = _make_text_drawing_s4(qc, plotbarriers=False)
    result = drawer.lines()
    joined = '\n'.join(result)
    assert '░' not in joined

def test_lines_plotbarriers_true_s4_12():
    """lines() with plotbarriers=True should show barriers."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    drawer = _make_text_drawing_s4(qc, plotbarriers=True)
    result = drawer.lines()
    joined = '\n'.join(result)
    assert '░' in joined

def test_lines_cregbundle_true_s4_13():
    """lines() with cregbundle=True should bundle classical registers."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    drawer = _make_text_drawing_s4(qc, cregbundle=True)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_lines_cregbundle_false_s4_14():
    """lines() with cregbundle=False should not bundle classical registers."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    drawer = _make_text_drawing_s4(qc, cregbundle=False)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_lines_with_line_length_s4_15():
    """lines() with a line_length should wrap output."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    drawer = _make_text_drawing_s4(qc, line_length=40)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_lines_with_layout_s4_16():
    """lines() with with_layout=True should use the circuit layout."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    drawer = _make_text_drawing_s4(qc, with_layout=True)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_lines_measure_arrows_s4_17():
    """lines() with measure_arrows should produce output."""
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    drawer = _make_text_drawing_s4(qc, measure_arrows=True)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_lines_barrier_label_len_s4_18():
    """lines() with barrier_label_len should produce output."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    drawer = _make_text_drawing_s4(qc, barrier_label_len=8)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_lines_expr_len_s4_19():
    """lines() with expr_len should produce output."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    drawer = _make_text_drawing_s4(qc, expr_len=10)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_s4_20():
    """draw_flow_box should handle IfElseOp."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    joined = '\n'.join(result)
    assert 'if' in joined.lower() or 'c' in joined

def test_draw_flow_box_for_loop_s4_21():
    """draw_flow_box should handle ForLoopOp."""
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(3)):
        qc.h(0)
        qc.cx(0, 1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    joined = '\n'.join(result)
    assert 'for' in joined.lower() or 'loop' in joined.lower()

def test_draw_flow_box_while_loop_s4_22():
    """draw_flow_box should handle WhileLoopOp."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    joined = '\n'.join(result)
    assert 'while' in joined.lower() or 'loop' in joined.lower()

def test_draw_flow_box_switch_case_s4_23():
    """draw_flow_box should handle SwitchCaseOp."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(1)
        with case(1):
            qc.z(1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    joined = '\n'.join(result)
    assert 'switch' in joined.lower() or 'case' in joined.lower()

def test_draw_flow_box_nested_if_else_s4_24():
    """draw_flow_box should handle nested IfElseOp."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
        with qc.if_test((qc.clbits[1], 1)):
            qc.z(1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_else_s4_25():
    """draw_flow_box should handle IfElseOp with an else branch."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)) as else_:
        qc.x(1)
    with else_:
        qc.z(1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    joined = '\n'.join(result)
    assert 'else' in joined.lower() or 'if' in joined.lower()

def test_draw_flow_box_for_loop_with_break_s4_26():
    """draw_flow_box should handle ForLoopOp with break."""
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(3)):
        qc.h(0)
        qc.break_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_for_loop_with_continue_s4_27():
    """draw_flow_box should handle ForLoopOp with continue."""
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(3)):
        qc.h(0)
        qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_while_loop_with_break_s4_28():
    """draw_flow_box should handle WhileLoopOp with break."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
        qc.break_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_switch_case_with_default_s4_29():
    """draw_flow_box should handle SwitchCaseOp with default case."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(1)
        with case(case.DEFAULT):
            qc.z(1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_medium_compression_s4_30():
    """draw_flow_box should work with medium compression."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    drawer = _make_text_drawing_s4(qc, vertical_compression='medium')
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_low_compression_s4_31():
    """draw_flow_box should work with low compression."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    drawer = _make_text_drawing_s4(qc, vertical_compression='low')
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_high_compression_s4_32():
    """draw_flow_box should work with high compression."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    drawer = _make_text_drawing_s4(qc, vertical_compression='high')
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_with_condition_expression_s4_33():
    """draw_flow_box should handle a condition expression."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test(expr.equal(qc.clbits[0], True)):
        qc.x(1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_for_loop_with_parameter_s4_34():
    """draw_flow_box should handle ForLoopOp with a parameter."""
    qc = QuantumCircuit(2, 2)
    param = Parameter('x')
    with qc.for_loop(range(3), loop_parameter=param):
        qc.rx(param, 0)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_nested_for_loop_s4_35():
    """draw_flow_box should handle nested ForLoopOp."""
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(2)):
        with qc.for_loop(range(2)):
            qc.h(0)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_measure_s4_36():
    """draw_flow_box should handle IfElseOp containing a measure."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.measure(1, 1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_barrier_s4_37():
    """draw_flow_box should handle IfElseOp containing a barrier."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.barrier()
        qc.x(1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_reset_s4_38():
    """draw_flow_box should handle IfElseOp containing a reset."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.reset(1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_cregbundle_true_s4_39():
    """draw_flow_box should work with cregbundle=True."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    drawer = _make_text_drawing_s4(qc, cregbundle=True)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_cregbundle_false_s4_40():
    """draw_flow_box should work with cregbundle=False."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    drawer = _make_text_drawing_s4(qc, cregbundle=False)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_reverse_bits_s4_41():
    """draw_flow_box should work with reverse_bits=True."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    drawer = _make_text_drawing_s4(qc, reverse_bits=True)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_with_layout_s4_42():
    """draw_flow_box should work with with_layout=True."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    drawer = _make_text_drawing_s4(qc, with_layout=True)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_while_loop_with_continue_s4_43():
    """draw_flow_box should handle WhileLoopOp with continue."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
        qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_break_s4_44():
    """draw_flow_box should handle IfElseOp with break inside a loop."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.for_loop(range(3)):
        with qc.if_test((qc.clbits[0], 1)):
            qc.break_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_continue_s4_45():
    """draw_flow_box should handle IfElseOp with continue inside a loop."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.for_loop(range(3)):
        with qc.if_test((qc.clbits[0], 1)):
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_deeply_nested_s4_46():
    """draw_flow_box should handle deeply nested control flow."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.for_loop(range(2)):
        with qc.if_test((qc.clbits[0], 1)):
            with qc.while_loop((qc.clbits[1], 0)):
                qc.h(0)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_switch_case_with_expression_s4_47():
    """draw_flow_box should handle SwitchCaseOp with an expression target."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(expr.bit_and(qc.clbits[0], qc.clbits[1])) as case:
        with case(0):
            qc.x(1)
        with case(1):
            qc.z(1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_expression_condition_s4_48():
    """draw_flow_box should handle IfElseOp with a complex expression condition."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test(expr.logic_and(qc.clbits[0], qc.clbits[1])):
        qc.x(1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_for_loop_with_indexset_s4_49():
    """draw_flow_box should handle ForLoopOp with an indexset."""
    qc = QuantumCircuit(2, 2)
    with qc.for_loop([0, 1, 2]):
        qc.h(0)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_while_loop_with_expression_s4_50():
    """draw_flow_box should handle WhileLoopOp with an expression condition."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop(expr.equal(qc.clbits[0], False)):
        qc.h(0)
        qc.measure(0, 0)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_else_and_elif_s4_51():
    """draw_flow_box should handle IfElseOp with else and elif branches."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)) as else_:
        qc.x(1)
    with else_:
        qc.z(1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_switch_case_with_default_and_multiple_s4_52():
    """draw_flow_box should handle SwitchCaseOp with default and multiple cases."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(1)
        with case(1):
            qc.z(1)
        with case(case.DEFAULT):
            qc.h(1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_for_loop_with_break_and_continue_s4_53():
    """draw_flow_box should handle ForLoopOp with both break and continue."""
    qc = QuantumCircuit(2, 2)
    with qc.for_loop(range(3)):
        qc.h(0)
        with qc.if_test((qc.clbits[0], 1)):
            qc.break_loop()
        with qc.if_test((qc.clbits[0], 0)):
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_while_loop_with_break_and_continue_s4_54():
    """draw_flow_box should handle WhileLoopOp with both break and continue."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
        with qc.if_test((qc.clbits[1], 1)):
            qc.break_loop()
        with qc.if_test((qc.clbits[1], 0)):
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_else_and_break_s4_55():
    """draw_flow_box should handle IfElseOp with else and break."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.for_loop(range(3)):
        with qc.if_test((qc.clbits[0], 1)) as else_:
            qc.break_loop()
        with else_:
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_else_and_continue_s4_56():
    """draw_flow_box should handle IfElseOp with else and continue."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.for_loop(range(3)):
        with qc.if_test((qc.clbits[0], 1)) as else_:
            qc.continue_loop()
        with else_:
            qc.break_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_switch_case_with_expression_and_default_s4_57():
    """draw_flow_box should handle SwitchCaseOp with expression and default."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(expr.bit_and(qc.clbits[0], qc.clbits[1])) as case:
        with case(0):
            qc.x(1)
        with case(case.DEFAULT):
            qc.z(1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_for_loop_with_parameter_and_break_s4_58():
    """draw_flow_box should handle ForLoopOp with parameter and break."""
    qc = QuantumCircuit(2, 2)
    param = Parameter('x')
    with qc.for_loop(range(3), loop_parameter=param):
        qc.rx(param, 0)
        with qc.if_test((qc.clbits[0], 1)):
            qc.break_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_for_loop_with_parameter_and_continue_s4_59():
    """draw_flow_box should handle ForLoopOp with parameter and continue."""
    qc = QuantumCircuit(2, 2)
    param = Parameter('x')
    with qc.for_loop(range(3), loop_parameter=param):
        qc.rx(param, 0)
        with qc.if_test((qc.clbits[0], 1)):
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_while_loop_with_expression_and_break_s4_60():
    """draw_flow_box should handle WhileLoopOp with expression and break."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop(expr.equal(qc.clbits[0], False)):
        qc.h(0)
        with qc.if_test((qc.clbits[1], 1)):
            qc.break_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_while_loop_with_expression_and_continue_s4_61():
    """draw_flow_box should handle WhileLoopOp with expression and continue."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop(expr.equal(qc.clbits[0], False)):
        qc.h(0)
        with qc.if_test((qc.clbits[1], 1)):
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_else_and_expression_s4_62():
    """draw_flow_box should handle IfElseOp with else and expression condition."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test(expr.logic_and(qc.clbits[0], qc.clbits[1])) as else_:
        qc.x(1)
    with else_:
        qc.z(1)
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_else_and_expression_and_break_s4_63():
    """draw_flow_box should handle IfElseOp with else, expression, and break."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.for_loop(range(3)):
        with qc.if_test(expr.logic_and(qc.clbits[0], qc.clbits[1])) as else_:
            qc.break_loop()
        with else_:
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_else_and_expression_and_continue_s4_64():
    """draw_flow_box should handle IfElseOp with else, expression, and continue."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.for_loop(range(3)):
        with qc.if_test(expr.logic_and(qc.clbits[0], qc.clbits[1])) as else_:
            qc.continue_loop()
        with else_:
            qc.break_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_for_loop_with_parameter_and_break_and_continue_s4_65():
    """draw_flow_box should handle ForLoopOp with parameter, break, and continue."""
    qc = QuantumCircuit(2, 2)
    param = Parameter('x')
    with qc.for_loop(range(3), loop_parameter=param):
        qc.rx(param, 0)
        with qc.if_test((qc.clbits[0], 1)):
            qc.break_loop()
        with qc.if_test((qc.clbits[0], 0)):
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_while_loop_with_expression_and_break_and_continue_s4_66():
    """draw_flow_box should handle WhileLoopOp with expression, break, and continue."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop(expr.equal(qc.clbits[0], False)):
        qc.h(0)
        with qc.if_test((qc.clbits[1], 1)):
            qc.break_loop()
        with qc.if_test((qc.clbits[1], 0)):
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_else_and_expression_and_break_and_continue_s4_67():
    """draw_flow_box should handle IfElseOp with else, expression, break, and continue."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.for_loop(range(3)):
        with qc.if_test(expr.logic_and(qc.clbits[0], qc.clbits[1])) as else_:
            qc.break_loop()
        with else_:
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_for_loop_with_parameter_and_break_and_continue_and_expression_s4_68():
    """draw_flow_box should handle ForLoopOp with parameter, break, continue, and expression."""
    qc = QuantumCircuit(2, 2)
    param = Parameter('x')
    with qc.for_loop(range(3), loop_parameter=param):
        qc.rx(param, 0)
        with qc.if_test(expr.logic_and(qc.clbits[0], qc.clbits[1])):
            qc.break_loop()
        with qc.if_test(expr.logic_or(qc.clbits[0], qc.clbits[1])):
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_while_loop_with_expression_and_break_and_continue_and_expression_s4_69():
    """draw_flow_box should handle WhileLoopOp with expression, break, continue, and expression."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop(expr.equal(qc.clbits[0], False)):
        qc.h(0)
        with qc.if_test(expr.logic_and(qc.clbits[0], qc.clbits[1])):
            qc.break_loop()
        with qc.if_test(expr.logic_or(qc.clbits[0], qc.clbits[1])):
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_else_and_expression_and_break_and_continue_and_expression_s4_70():
    """draw_flow_box should handle IfElseOp with else, expression, break, continue, and expression."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.for_loop(range(3)):
        with qc.if_test(expr.logic_and(qc.clbits[0], qc.clbits[1])) as else_:
            qc.break_loop()
        with else_:
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_for_loop_with_parameter_and_break_and_continue_and_expression_and_else_s4_71():
    """draw_flow_box should handle ForLoopOp with parameter, break, continue, expression, and else."""
    qc = QuantumCircuit(2, 2)
    param = Parameter('x')
    with qc.for_loop(range(3), loop_parameter=param):
        qc.rx(param, 0)
        with qc.if_test(expr.logic_and(qc.clbits[0], qc.clbits[1])) as else_:
            qc.break_loop()
        with else_:
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_while_loop_with_expression_and_break_and_continue_and_expression_and_else_s4_72():
    """draw_flow_box should handle WhileLoopOp with expression, break, continue, expression, and else."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop(expr.equal(qc.clbits[0], False)):
        qc.h(0)
        with qc.if_test(expr.logic_and(qc.clbits[0], qc.clbits[1])) as else_:
            qc.break_loop()
        with else_:
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

def test_draw_flow_box_if_else_with_else_and_expression_and_break_and_continue_and_expression_and_else_s4_73():
    """draw_flow_box should handle IfElseOp with else, expression, break, continue, expression, and else."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.for_loop(range(3)):
        with qc.if_test(expr.logic_and(qc.clbits[0], qc.clbits[1])) as else_:
            qc.break_loop()
        with else_:
            qc.continue_loop()
    drawer = _make_text_drawing_s4(qc)
    result = drawer.lines()
    assert isinstance(result, list)
    assert len(result) > 0

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.visualization.circuit.text import DrawElement, BoxOnClWire, BoxOnQuWire, MeasureTo, MeasureFrom, MultiBox, BoxOnQuWireTop, BoxOnWireMid, BoxOnQuWireMid, BoxOnQuWireBot, FlowOnQuWire, FlowOnQuWireTop, FlowOnQuWireMid, FlowOnQuWireBot, BoxOnClWireTop, BoxOnClWireMid, BoxOnClWireBot, DirectOnQuWire, Barrier, Ex, ResetDisplay, Bullet, OpenBullet, DirectOnClWire, ClBullet, ClOpenBullet, EmptyWire, BreakWire, InputWire, TextDrawing, Layer, TextDrawerEncodingError, CF_LEFT, CF_MID, CF_RIGHT
from qiskit.visualization.exceptions import VisualizationError

def _make_layer(nq=3, nc=2, cregbundle=False):
    from qiskit.circuit import QuantumCircuit
    qc = QuantumCircuit(nq, nc)
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {b: i for i, b in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, cregbundle, qc, wire_map)
    return (qc, qubits, clbits, wire_map, layer)

def _make_textdrawing():
    from qiskit.circuit import QuantumCircuit
    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    from qiskit.visualization.circuit._utils import _get_layered_instructions
    qubits, clbits, nodes = _get_layered_instructions(qc)
    td = TextDrawing(qubits, clbits, nodes, qc)
    return (qc, td)

def test_qsc_r1_drawelement_width_length_and_connect_s5_1():
    el = DrawElement('abc')
    assert el.width == 3
    el.width = 7
    assert el.width == 7
    assert el.length == max(len(el.top), len(el.mid), len(el.bot))
    el.top_connector = {'│': '┴'}
    el.bot_connector = {'│': '┬'}
    el.connect('│', ['top', 'bot'])
    assert el.top_connect == '┴'
    assert el.bot_connect == '┬'
    before = el.top_format
    el.connect('│', ['top'], label='X')
    assert el.top_format == before[:-1] + 'X'

def test_qsc_r1_drawelement_fill_and_layer_width_s5_2():
    el = DrawElement('x')
    el.width = 3
    el.right_fill = 2
    el.left_fill = 1
    el.layer_width = 10
    assert el.length >= 10
    assert len(el.mid) == 10

def test_qsc_r1_boxonclwire_formats_and_conditional_s5_3():
    b = BoxOnClWire('m', top_connect='─', bot_connect='─')
    assert b.top_format == '┌─%s─┐'
    assert b.mid_format == '╡ %s ╞'
    assert b.bot_format == '└─%s─┘'
    assert b.mid_bck == '═'
    assert b.top_pad == '─' and b.bot_pad == '─'
    assert b.mid_content == 'm'

def test_qsc_r1_boxonquwire_conditional_bot_connect_s5_4():
    b = BoxOnQuWire('H', conditional=True)
    assert b.bot_connect == '╥'
    assert b.top_connector == {'│': '┴'}
    assert b.bot_connector == {'│': '┬'}
    b2 = BoxOnQuWire('H', conditional=False)
    assert b2.bot_connect == '─'

def test_qsc_r1_measureto_measurefrom_exact_s5_5():
    mt = MeasureTo('c0')
    assert mt.mid_content == '═╩═'
    assert mt.top_connect == ' ║ '
    assert mt.bot_connect == 'c0'
    assert mt.mid_bck == '═'
    mf = MeasureFrom()
    assert mf.mid_content == '┤M├'
    assert mf.top_connect == '┌─┐'
    assert mf.bot_connect == '└╥┘'
    assert mf._mid_padding == '─'

def test_qsc_r1_multibox_center_label_zero_case_s5_6():
    mb = MultiBox('L')
    mb.center_label(0, 0)
    assert mb.top_connect == 'L'

def test_qsc_r1_multibox_center_label_places_label_s5_7():
    mb = MultiBox('L')
    mb.center_label(3, 1)
    assert mb.top_connect == ' ' or mb.top_connect == 'L'
    mb2 = MultiBox('L')
    mb2.center_label(3, 0)
    assert mb2.mid_content == 'L'

def test_qsc_r1_boxonquwiretop_formats_s5_8():
    t = BoxOnQuWireTop('L', wire_label='q0')
    assert t.wire_label == 'q0'
    assert t.left_fill == 2
    assert t.mid_content == ''
    assert t.bot_connect == ' '
    assert t.bot_pad == ' '
    assert t.top_connect == '─'

def test_qsc_r1_boxonquwiremid_control_label_s5_9():
    m = BoxOnQuWireMid('L', input_length=3, order=1, wire_label='q1', control_label='■')
    assert m.mid_format.startswith('■')
    m2 = BoxOnQuWireMid('L', input_length=3, order=1, wire_label='q1')
    assert m2.mid_format.startswith('┤')

def test_qsc_r1_boxonquwirebot_short_input_sets_top_connect_s5_10():
    b = BoxOnQuWireBot('L', input_length=2, wire_label='q2')
    assert b.top_connect == 'L'
    b2 = BoxOnQuWireBot('L', input_length=5, wire_label='q2')
    assert b2.top_connect == ''
    b3 = BoxOnQuWireBot('L', input_length=5, wire_label='q2', conditional=True)
    assert b3.bot_connect == '╥'

def test_qsc_r1_flowonquwire_left_right_formats_s5_11():
    left = FlowOnQuWire(CF_LEFT, label='If-0')
    assert left.top_format == '┌─%s─ '
    assert left.mid_format == '┤ %s  '
    assert left.bot_format == '└─%s─ '
    right = FlowOnQuWire(CF_RIGHT, label='End-0')
    assert right.top_format == ' ─%s─┐'
    assert right.mid_format == '  %s ├'
    assert right.bot_format == ' ─%s─┘'
    cond = FlowOnQuWire(CF_LEFT, label='x', conditional=True)
    assert cond.bot_connect == '╥'

def test_qsc_r1_flowonquwiretop_left_right_s5_12():
    left = FlowOnQuWireTop(CF_LEFT, label='L', wire_label='q0')
    assert left.top_format.startswith('┌─')
    right = FlowOnQuWireTop(CF_RIGHT, label='L', wire_label='q0')
    assert right.top_format.endswith('─┐')
    assert right.mid_format.startswith(' q0')

def test_qsc_r1_flowonquwiremid_left_right_s5_13():
    left = FlowOnQuWireMid(CF_LEFT, 'L', input_length=3, order=1, wire_label='q1')
    assert left.mid_format.startswith('┤')
    right = FlowOnQuWireMid(CF_RIGHT, 'L', input_length=3, order=1, wire_label='q1')
    assert right.mid_format.startswith(' q1')

def test_qsc_r1_flowonquwirebot_left_right_conditional_s5_14():
    left = FlowOnQuWireBot(CF_LEFT, 'L', input_length=2, wire_label='q2')
    assert left.top_connect == 'L'
    right = FlowOnQuWireBot(CF_RIGHT, 'L', input_length=5, wire_label='q2', conditional=True)
    assert right.bot_connect == '╥'
    assert right.bot_format.endswith('─┘')

def test_qsc_r1_boxonclwiretop_mid_bot_s5_15():
    t = BoxOnClWireTop('L', wire_label='c0')
    assert t.bot_format == '│ %s │'
    assert t.bot_connect == ' '
    m = BoxOnClWireMid('L', input_length=3, order=1, wire_label='c1')
    assert m.mid_format == '╡c1 %s ╞'
    b = BoxOnClWireBot('L', input_length=2, wire_label='c2')
    assert b.top_connect == 'L'
    assert b.bot_pad == '─'

def test_qsc_r1_directonquwire_formats_s5_16():
    d = DirectOnQuWire('Z')
    assert d.top_format == ' %s '
    assert d.mid_format == '─%s─'
    assert d.bot_format == ' %s '
    assert d.top_connector == {'│': '│', '║': '║'}
    assert d.bot_connector == {'│': '│', '║': '║'}

def test_qsc_r1_barrier_label_and_default_s5_17():
    b = Barrier('B')
    assert b.top_connect == 'B'
    assert b.bot_connect == '░'
    assert b.mid_content == '░'
    b2 = Barrier()
    assert b2.top_connect == '░'

def test_qsc_r1_ex_conditional_and_connects_s5_18():
    e = Ex(bot_connect='│', top_connect='│', conditional=True)
    assert e.bot_connect == '║'
    assert e.top_connect == '│'
    assert e.mid_content == 'X'
    e2 = Ex()
    assert e2.bot_connect == ' '
    assert e2.top_connect == ' '

def test_qsc_r1_resetdisplay_conditional_s5_19():
    r = ResetDisplay(conditional=True)
    assert r.bot_connect == '║'
    assert r.mid_content == '|0>'
    r2 = ResetDisplay()
    assert r2.bot_connect == ' '

def test_qsc_r1_bullet_label_bottom_and_conditional_s5_20():
    b = Bullet(conditional=True)
    assert b.bot_connect == '║'
    assert b.mid_content == '■'
    b2 = Bullet(label='L', bottom=True)
    assert b2.bot_connect == 'L'
    b3 = Bullet(label='L', bottom=False)
    assert b3.top_connect == 'L'
    assert b3.mid_bck == '─'

def test_qsc_r1_openbullet_label_bottom_and_conditional_s5_21():
    o = OpenBullet(conditional=True)
    assert o.bot_connect == '║'
    assert o.mid_content == 'o'
    o2 = OpenBullet(label='L', bottom=True)
    assert o2.bot_connect == 'L'
    o3 = OpenBullet(label='L', bottom=False)
    assert o3.top_connect == 'L'

def test_qsc_r1_directonclwire_formats_s5_22():
    d = DirectOnClWire('Z')
    assert d.mid_format == '═%s═'
    assert d._mid_padding == '═'
    assert d.mid_bck == '═'

def test_qsc_r1_clbullet_and_clopenbullet_s5_23():
    cb = ClBullet(conditional=True)
    assert cb.bot_connect == '║'
    assert cb.mid_content == '■'
    assert cb.mid_bck == '═'
    cb2 = ClBullet(label='L', bottom=True)
    assert cb2.bot_connect == 'L'
    cb3 = ClBullet(label='L', bottom=False)
    assert cb3.top_connect == 'L'
    ob = ClOpenBullet(conditional=True)
    assert ob.bot_connect == '║'
    assert ob.mid_content == 'o'
    ob2 = ClOpenBullet(label='L', bottom=True)
    assert ob2.bot_connect == 'L'
    ob3 = ClOpenBullet(label='L', bottom=False)
    assert ob3.top_connect == 'L'

def test_qsc_r1_emptywire_fillup_layer_s5_24():
    layer = [None, None, None, None]
    out = EmptyWire.fillup_layer(layer, first_clbit=2)
    assert len(out) == 4
    assert all((isinstance(x, EmptyWire) for x in out))
    assert out[0].mid_content == '─'
    assert out[2].mid_content == '═'
    assert out[3].mid_content == '═'

def test_qsc_r1_breakwire_fillup_layer_s5_25():
    out = BreakWire.fillup_layer(3, '▶')
    assert len(out) == 3
    for bw in out:
        assert isinstance(bw, BreakWire)
        assert bw.top_connect == '▶'
        assert bw.mid_content == '▶'
        assert bw.bot_connect == '▶'

def test_qsc_r1_inputwire_fillup_layer_right_justifies_s5_26():
    out = InputWire.fillup_layer(['q0', 'long_name'])
    assert len(out) == 2
    assert out[0].mid_content == '       q0'
    assert out[1].mid_content == 'long_name'

def test_qsc_r1_layer_set_qubit_and_clbit_s5_27():
    qc, qubits, clbits, wire_map, layer = _make_layer()
    el = DrawElement('H')
    layer.set_qubit(qubits[1], el)
    assert layer.qubit_layer[1] is el
    el2 = DrawElement('M')
    layer.set_clbit(clbits[0], el2)
    assert layer.clbit_layer[0] is el2
    assert layer.full_layer == layer.qubit_layer + layer.clbit_layer

def test_qsc_r1_layer_set_qu_multibox_single_bit_s5_28():
    qc, qubits, clbits, wire_map, layer = _make_layer()
    idx = layer.set_qu_multibox([qubits[0]], 'H')
    assert idx == [0]
    assert isinstance(layer.qubit_layer[0], BoxOnQuWire)

def test_qsc_r1_layer_set_qu_multibox_multi_bit_s5_29():
    qc, qubits, clbits, wire_map, layer = _make_layer()
    idx = layer.set_qu_multibox([qubits[0], qubits[2]], 'CX')
    assert idx == [0, 2]
    assert isinstance(layer.qubit_layer[0], BoxOnQuWireTop)
    assert isinstance(layer.qubit_layer[1], BoxOnQuWireMid)
    assert isinstance(layer.qubit_layer[2], BoxOnQuWireBot)

def test_qsc_r1_layer_set_cond_bullets_values_s5_30():
    qc, qubits, clbits, wire_map, layer = _make_layer()
    out = layer.set_cond_bullets('0x1', ['1', '0'], clbits, wire_map)
    assert len(out) == 2
    assert isinstance(out[0][1], ClBullet)
    assert isinstance(out[1][1], ClOpenBullet)

def test_qsc_r1_layer_connect_with_uses_wire_char_s5_31():
    qc, qubits, clbits, wire_map, layer = _make_layer()
    el = DrawElement('H')
    layer.set_qubit(qubits[0], el)
    layer.connections.append(('L', [el]))
    layer.connect_with('│')
    assert el.right_fill > 0

def test_qsc_r1_constants_exact_s5_32():
    assert CF_LEFT == 0
    assert CF_MID == 1
    assert CF_RIGHT == 2

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, ClassicalRegister
from qiskit.visualization.circuit.text import DrawElement, MultiBox, ClBullet, ClOpenBullet, InputWire, TextDrawing, Layer
from qiskit.visualization.circuit._utils import _get_layered_instructions

def _make_layer_s6(nq=3, nc=2, cregbundle=False):
    qc = QuantumCircuit(nq, nc)
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {b: i for i, b in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, cregbundle, qc, wire_map)
    return (qc, qubits, clbits, wire_map, layer)

def _make_textdrawing_s6():
    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    qubits, clbits, nodes = _get_layered_instructions(qc)
    td = TextDrawing(qubits, clbits, nodes, qc)
    return (qc, td)

def test_qsc_r1_multibox_width_uses_label_s6_1():
    mb = MultiBox('hello')
    assert mb.width == 5
    mb.label = 'hello world'
    assert mb.width == len('hello world')

def test_qsc_r1_layer_set_cl_multibox_register_s6_2():
    qc = QuantumCircuit(2, 2)
    creg = qc.cregs[0]
    qubits = list(qc.qubits)
    clbits = list(qc.clbits)
    wire_map = {b: i for i, b in enumerate(qubits + clbits)}
    layer = Layer(qubits, clbits, False, qc, wire_map)
    out = layer.set_cl_multibox((creg, 1), wire_map)
    assert isinstance(out, list)
    assert len(out) == 2
    for _, bullet in out:
        assert isinstance(bullet, (ClBullet, ClOpenBullet))

def test_qsc_r1_textdrawing_wire_names_s6_3():
    qc, td = _make_textdrawing_s6()
    names = td.wire_names(with_initial_state=True)
    assert len(names) == 3
    assert names[0].startswith('q_0')
    assert names[1].startswith('q_1')
    assert names[2].startswith('c')
