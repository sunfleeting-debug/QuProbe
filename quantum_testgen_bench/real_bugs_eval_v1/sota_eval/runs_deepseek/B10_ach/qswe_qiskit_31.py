# === Segment 0 ===
import io
import math
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Barrier, Clbit, Delay, Gate, Measure, Parameter, Qubit, Reset, Store
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import BoxOp, BreakLoopOp, ContinueLoopOp, ForLoopOp, IfElseOp, SwitchCaseOp, WhileLoopOp
from qiskit.circuit.library import CXGate, HGate, RXGate, RZGate, SXGate, XGate, YGate, ZGate, CPhaseGate, CCXGate, SwapGate
from qiskit.qasm3.exporter import DefcalInstruction, Exporter, QASM3Builder, SymbolTable, GateInfo, _gate_canonical_form, _build_ast_type, _lift_condition, _infer_variable_declaration
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3 import ast
from qiskit.qasm3.experimental import ExperimentalFeatures

def test_exporter_defaults_s0_1_s0_1_s0_1_s0_1():
    exporter = Exporter()
    assert exporter.includes == ['stdgates.inc']
    assert exporter.basis_gates == ('U',)
    assert exporter.disable_constants is False
    assert exporter.allow_aliasing is False
    assert exporter.indent == '  '
    assert exporter.experimental == ExperimentalFeatures(0)
    assert exporter.annotation_handlers == {}
    assert exporter.implicit_defcals == {}

def test_exporter_custom_options_s0_2_s0_2_s0_2_s0_2():
    exporter = Exporter(includes=('stdgates.inc', 'custom.inc'), basis_gates=('U', 'CX'), disable_constants=True, alias_classical_registers=True, indent='    ')
    assert exporter.includes == ['stdgates.inc', 'custom.inc']
    assert exporter.basis_gates == ('U', 'CX')
    assert exporter.disable_constants is True
    assert exporter.allow_aliasing is True
    assert exporter.indent == '    '

def test_exporter_allow_aliasing_overrides_alias_classical_registers_s0_3_s0_3_s0_3_s0_3():
    exporter = Exporter(alias_classical_registers=True, allow_aliasing=False)
    assert exporter.allow_aliasing is False

def test_exporter_dumps_empty_circuit_s0_4_s0_4_s0_4_s0_4():
    qc = QuantumCircuit()
    out = Exporter().dumps(qc)
    assert 'OPENQASM 3' in out
    assert 'include "stdgates.inc"' in out

def test_exporter_dumps_simple_bell_circuit_s0_5_s0_5_s0_5_s0_5():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    out = Exporter().dumps(qc)
    assert 'OPENQASM 3' in out
    assert 'h ' in out
    assert 'cx ' in out
    assert 'measure' in out

def test_exporter_dump_to_stream_s0_6_s0_6_s0_6_s0_6():
    qc = QuantumCircuit(1)
    qc.h(0)
    stream = io.StringIO()
    Exporter().dump(qc, stream)
    out = stream.getvalue()
    assert 'OPENQASM 3' in out
    assert 'h ' in out

def test_exporter_dumps_with_parameter_s0_7_s0_7_s0_7_s0_7():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    out = Exporter().dumps(qc)
    assert 'input float[64] theta;' in out
    assert 'rx(theta)' in out

def test_exporter_dumps_with_register_s0_8_s0_8_s0_8_s0_8():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(qr[0])
    qc.measure(qr, cr)
    out = Exporter().dumps(qc)
    assert 'qubit[2] q;' in out
    assert 'bit[2] c;' in out

def test_exporter_dumps_with_loose_qubits_s0_9_s0_9_s0_9_s0_9():
    qc = QuantumCircuit(2)
    qc.h(0)
    out = Exporter().dumps(qc)
    assert 'qubit[2] q;' in out

def test_exporter_dumps_with_barrier_s0_10_s0_10_s0_10_s0_10():
    qc = QuantumCircuit(2)
    qc.barrier()
    out = Exporter().dumps(qc)
    assert 'barrier' in out

def test_exporter_dumps_with_reset_s0_11_s0_11_s0_11_s0_11():
    qc = QuantumCircuit(1)
    qc.reset(0)
    out = Exporter().dumps(qc)
    assert 'reset' in out

def test_exporter_dumps_with_delay_s0_12_s0_12_s0_12_s0_12():
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_exporter_dumps_with_custom_gate_s0_13_s0_13_s0_13_s0_13():

    class MyGate(Gate):

        def __init__(self):
            super().__init__('my_gate', 1, [])

        def _define(self):
            qc = QuantumCircuit(1)
            qc.h(0)
            self.definition = qc
    qc = QuantumCircuit(1)
    qc.append(MyGate(), [0])
    out = Exporter().dumps(qc)
    assert 'gate my_gate' in out
    assert 'my_gate ' in out

def test_exporter_dumps_with_if_statement_s0_14_s0_14_s0_14_s0_14():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(0)
    out = Exporter().dumps(qc)
    assert 'if' in out

def test_exporter_dumps_with_for_loop_s0_15_s0_15_s0_15_s0_15():
    qc = QuantumCircuit(1)
    with qc.for_loop(range(3)):
        qc.x(0)
    out = Exporter().dumps(qc)
    assert 'for' in out

def test_exporter_dumps_with_while_loop_s0_16_s0_16_s0_16_s0_16():
    qc = QuantumCircuit(1, 1)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.x(0)
    out = Exporter().dumps(qc)
    assert 'while' in out

def test_exporter_dumps_with_switch_s0_17_s0_17_s0_17_s0_17():
    qc = QuantumCircuit(1, 2)
    with qc.switch(qc.cregs[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.y(0)
    out = Exporter().dumps(qc)
    assert 'switch' in out

def test_exporter_dumps_with_box_s0_18_s0_18_s0_18_s0_18():
    qc = QuantumCircuit(1)
    with qc.box():
        qc.x(0)
    out = Exporter().dumps(qc)
    assert 'box' in out

def test_exporter_dumps_with_break_continue_s0_19_s0_19_s0_19_s0_19():
    qc = QuantumCircuit(1)
    with qc.for_loop(range(3)):
        qc.x(0)
        qc.break_loop()
    out = Exporter().dumps(qc)
    assert 'break' in out

def test_exporter_dumps_with_continue_s0_20_s0_20_s0_20_s0_20():
    qc = QuantumCircuit(1)
    with qc.for_loop(range(3)):
        qc.x(0)
        qc.continue_loop()
    out = Exporter().dumps(qc)
    assert 'continue' in out

def test_exporter_dumps_with_store_s0_21_s0_21_s0_21_s0_21():
    qc = QuantumCircuit(1, 1)
    qc.store(qc.clbits[0], True)
    out = Exporter().dumps(qc)
    assert '=' in out

def test_exporter_dumps_with_standard_gates_s0_22_s0_22_s0_22_s0_22():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.x(0)
    qc.y(0)
    qc.z(0)
    qc.s(0)
    qc.t(0)
    qc.sx(0)
    qc.cx(0, 1)
    qc.cz(0, 1)
    qc.swap(0, 1)
    out = Exporter().dumps(qc)
    for gate in ('h', 'x', 'y', 'z', 's', 't', 'sx', 'cx', 'cz', 'swap'):
        assert gate in out

def test_exporter_dumps_with_ccx_s0_23_s0_23_s0_23_s0_23():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    out = Exporter().dumps(qc)
    assert 'ccx' in out

def test_exporter_dumps_with_parameterized_gate_s0_24_s0_24_s0_24_s0_24():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    qc.rz(theta, 0)
    out = Exporter().dumps(qc)
    assert 'rx(theta)' in out
    assert 'rz(theta)' in out

def test_exporter_dumps_with_expression_parameter_s0_25_s0_25_s0_25_s0_25():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(2 * theta, 0)
    out = Exporter().dumps(qc)
    assert 'rx' in out

def test_exporter_dumps_with_constant_parameter_s0_26_s0_26_s0_26_s0_26():
    qc = QuantumCircuit(1)
    qc.rx(math.pi, 0)
    out = Exporter().dumps(qc)
    assert 'rx' in out

def test_exporter_dumps_with_disable_constants_s0_27_s0_27_s0_27_s0_27():
    qc = QuantumCircuit(1)
    qc.rx(math.pi, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'rx' in out

def test_exporter_dumps_with_implicit_defcal_invalid_return_type_s0_28_s0_28_s0_28_s0_28():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    defcal = DefcalInstruction('measure', 0, 1, types.Uint(8))
    with pytest.raises(QASM3ExporterError):
        Exporter(implicit_defcals={'measure': defcal}).dumps(qc)

def test_exporter_dumps_with_implicit_defcal_signature_mismatch_s0_29_s0_29_s0_29_s0_29():
    qc = QuantumCircuit(1)
    qc.x(0)
    defcal = DefcalInstruction('x', 0, 2, None)
    with pytest.raises(QASM3ExporterError):
        Exporter(implicit_defcals={'x': defcal}).dumps(qc)

def test_exporter_dumps_with_annotation_no_handler_s0_30_s0_30_s0_30_s0_30():
    from qiskit.circuit.annotation import Annotation
    qc = QuantumCircuit(1)
    with qc.box():
        qc.x(0)
    box_instr = qc.data[-1]
    box_instr.operation.annotations = [Annotation('unknown.namespace', None)]
    with pytest.raises(QASM3ExporterError):
        Exporter().dumps(qc)

def test_exporter_dumps_with_overlapping_registers_no_aliasing_s0_31_s0_31_s0_31_s0_31():
    qc = QuantumCircuit()
    q1 = Qubit()
    q2 = Qubit()
    qc.add_bits([q1, q2])
    r1 = QuantumRegister(bits=[q1, q2], name='r1')
    r2 = QuantumRegister(bits=[q1], name='r2')
    qc.add_register(r1)
    qc.add_register(r2)
    with pytest.raises(QASM3ExporterError):
        Exporter(allow_aliasing=False).dumps(qc)

def test_exporter_dumps_with_overlapping_classical_registers_no_aliasing_s0_32_s0_32_s0_32_s0_32():
    qc = QuantumCircuit()
    c1 = Clbit()
    c2 = Clbit()
    qc.add_bits([c1, c2])
    r1 = ClassicalRegister(bits=[c1, c2], name='r1')
    r2 = ClassicalRegister(bits=[c1], name='r2')
    qc.add_register(r1)
    qc.add_register(r2)
    with pytest.raises(QASM3ExporterError):
        Exporter(allow_aliasing=False).dumps(qc)

def test_exporter_dumps_with_switch_experimental_v1_s0_33_s0_33_s0_33_s0_33():
    qc = QuantumCircuit(1, 2)
    with qc.switch(qc.cregs[0]) as case:
        with case(0):
            qc.x(0)
    out = Exporter(experimental=ExperimentalFeatures.SWITCH_CASE_V1).dumps(qc)
    assert 'switch' in out

def test_exporter_dumps_with_unsupported_instruction_s0_34_s0_34_s0_34_s0_34():
    from qiskit.circuit import Instruction

    class Unsupported(Instruction):

        def __init__(self):
            super().__init__('unsupported', 1, 0, [])
    qc = QuantumCircuit(1)
    qc.append(Unsupported(), [0])
    with pytest.raises(QASM3ExporterError):
        Exporter().dumps(qc)

def test_symbol_table_push_pop_scope_s0_35_s0_35_s0_35_s0_35():
    st = SymbolTable()
    assert len(st.variables) == 1
    st.push_scope()
    assert len(st.variables) == 2
    st.pop_scope()
    assert len(st.variables) == 1

def test_symbol_table_new_context_s0_36_s0_36_s0_36_s0_36():
    st = SymbolTable()
    st.gates['g'] = GateInfo(None, None)
    ctx = st.new_context()
    assert ctx.gates is st.gates
    assert ctx.standard_gate_idents is st.standard_gate_idents
    assert ctx.user_gate_idents is st.user_gate_idents

def test_symbol_table_symbol_defined_reserved_s0_37_s0_37_s0_37_s0_37():
    st = SymbolTable()
    assert st.symbol_defined('OPENQASM') is True
    assert st.symbol_defined('gate') is True
    assert st.symbol_defined('not_a_keyword') is False

def test_symbol_table_symbol_defined_gate_s0_38_s0_38_s0_38_s0_38():
    st = SymbolTable()
    st.gates['my_gate'] = GateInfo(None, None)
    assert st.symbol_defined('my_gate') is True

def test_symbol_table_symbol_defined_variable_s0_39_s0_39_s0_39_s0_39():
    st = SymbolTable()
    st.variables[0]['x'] = object()
    assert st.symbol_defined('x') is True

def test_symbol_table_can_shadow_symbol_s0_40_s0_40_s0_40_s0_40():
    st = SymbolTable()
    assert st.can_shadow_symbol('x') is True
    st.variables[-1]['x'] = object()
    assert st.can_shadow_symbol('x') is False

def test_symbol_table_can_shadow_reserved_s0_41_s0_41_s0_41_s0_41():
    st = SymbolTable()
    assert st.can_shadow_symbol('gate') is False

def test_symbol_table_can_shadow_gate_s0_42_s0_42_s0_42_s0_42():
    st = SymbolTable()
    st.gates['g'] = GateInfo(None, None)
    assert st.can_shadow_symbol('g') is False

def test_symbol_table_escaped_declarable_name_valid_s0_43_s0_43_s0_43_s0_43():
    st = SymbolTable()
    assert st.escaped_declarable_name('valid_name', allow_rename=False) == 'valid_name'

def test_symbol_table_escaped_declarable_name_invalid_no_rename_s0_44_s0_44_s0_44_s0_44():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('123invalid', allow_rename=False)

def test_symbol_table_escaped_declarable_name_reserved_no_rename_s0_45_s0_45_s0_45_s0_45():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('gate', allow_rename=False)

def test_symbol_table_escaped_declarable_name_rename_s0_46_s0_46_s0_46_s0_46():
    st = SymbolTable()
    name = st.escaped_declarable_name('123invalid', allow_rename=True)
    assert name.startswith('_')
    assert name != '123invalid'

def test_symbol_table_escaped_declarable_name_unique_s0_47_s0_47_s0_47_s0_47():
    st = SymbolTable()
    st.variables[0]['x'] = object()
    name = st.escaped_declarable_name('x', allow_rename=True, unique=True)
    assert name != 'x'
    assert name.startswith('x_')

def test_symbol_table_register_variable_s0_48_s0_48_s0_48_s0_48():
    st = SymbolTable()
    obj = object()
    ident = st.register_variable('x', obj, allow_rename=False)
    assert ident.string == 'x'
    assert st.variables[0]['x'] is obj
    assert st.objects[0][obj] == ident

def test_symbol_table_register_variable_force_global_s0_49_s0_49_s0_49_s0_49():
    st = SymbolTable()
    st.push_scope()
    obj = object()
    ident = st.register_variable('x', obj, allow_rename=False, force_global=True)
    assert 'x' in st.variables[0]
    assert 'x' not in st.variables[-1]

def test_symbol_table_register_variable_hardware_qubit_s0_50_s0_50_s0_50_s0_50():
    st = SymbolTable()
    obj = object()
    ident = st.register_variable('$0', obj, allow_rename=False, allow_hardware_qubit=True)
    assert ident.string == '$0'

def test_symbol_table_get_variable_s0_51_s0_51_s0_51_s0_51():
    st = SymbolTable()
    obj = object()
    st.register_variable('x', obj, allow_rename=False)
    ident = st.get_variable(obj)
    assert ident.string == 'x'

def test_symbol_table_get_variable_missing_s0_52_s0_52_s0_52_s0_52():
    st = SymbolTable()
    with pytest.raises(KeyError):
        st.get_variable(object())

def test_symbol_table_set_object_ident_s0_53_s0_53_s0_53_s0_53():
    st = SymbolTable()
    obj = object()
    ident = ast.Identifier('x')
    st.set_object_ident(ident, obj)
    assert st.get_variable(obj) == ident

def test_symbol_table_register_gate_without_definition_s0_54_s0_54_s0_54_s0_54():
    st = SymbolTable()
    gate = XGate()
    ident = st.register_gate_without_definition('x', gate)
    assert ident.string == 'x'
    assert 'x' in st.gates
    assert st.gates['x'].node is None

def test_symbol_table_register_gate_without_definition_none_s0_55_s0_55_s0_55_s0_55():
    st = SymbolTable()
    ident = st.register_gate_without_definition('my_gate', None)
    assert ident.string == 'my_gate'
    assert st.gates['my_gate'].canonical is None

def test_symbol_table_register_gate_s0_56_s0_56_s0_56_s0_56():
    st = SymbolTable()
    gate = XGate()
    params = []
    qubits = [ast.Identifier('q')]
    body = ast.QuantumBlock([])
    ident = st.register_gate('my_x', gate, params, qubits, body)
    assert ident.string == 'my_x'
    assert st.gates['my_x'].node is not None

def test_symbol_table_register_defcal_s0_57_s0_57_s0_57_s0_57():
    st = SymbolTable()
    defcal = DefcalInstruction('my_defcal', 0, 1, None)
    st.register_defcal(defcal)
    assert 'my_defcal' in st.gates
    assert st.gates['my_defcal'].canonical is None

def test_symbol_table_get_gate_standard_s0_58_s0_58_s0_58_s0_58():
    st = SymbolTable()
    gate = XGate()
    st.register_gate_without_definition('x', gate)
    ident = st.get_gate(XGate())
    assert ident is not None
    assert ident.string == 'x'

def test_symbol_table_get_gate_missing_s0_59_s0_59_s0_59_s0_59():
    st = SymbolTable()
    assert st.get_gate(XGate()) is None

def test_symbol_table_get_gate_user_s0_60_s0_60_s0_60_s0_60():
    st = SymbolTable()

    class MyGate(Gate):

        def __init__(self):
            super().__init__('my_gate', 1, [])
    gate = MyGate()
    st.register_gate_without_definition('my_gate', gate)
    ident = st.get_gate(gate)
    assert ident is not None
    assert ident.string == 'my_gate'

def test_gate_canonical_form_standard_s0_61_s0_61_s0_61_s0_61():
    gate = XGate()
    canonical = _gate_canonical_form(gate)
    assert canonical._standard_gate is not None

def test_gate_canonical_form_controlled_s0_62_s0_62_s0_62_s0_62():
    gate = CXGate()
    canonical = _gate_canonical_form(gate)
    assert canonical._standard_gate is not None

def test_gate_canonical_form_user_s0_63_s0_63_s0_63_s0_63():

    class MyGate(Gate):

        def __init__(self):
            super().__init__('my_gate', 1, [])
    gate = MyGate()
    canonical = _gate_canonical_form(gate)
    assert canonical is gate

def test_build_ast_type_bool_s0_64_s0_64_s0_64_s0_64():
    t = _build_ast_type(types.Bool())
    assert isinstance(t, ast.BoolType)

def test_build_ast_type_float_s0_65_s0_65_s0_65_s0_65():
    t = _build_ast_type(types.Float())
    assert isinstance(t, ast.FloatType)

def test_build_ast_type_duration_s0_66_s0_66_s0_66_s0_66():
    t = _build_ast_type(types.Duration())
    assert isinstance(t, ast.DurationType)

def test_lift_condition_expr_s0_67_s0_67_s0_67_s0_67():
    var = expr.Var.new('x', types.Bool())
    lifted = _lift_condition(var)
    assert lifted is var

def test_lift_condition_legacy_s0_68_s0_68_s0_68_s0_68():
    qc = QuantumCircuit(1, 1)
    lifted = _lift_condition((qc.clbits[0], 1))
    assert isinstance(lifted, expr.Expr)

def test_infer_variable_declaration_regular_s0_69_s0_69_s0_69_s0_69():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    decl = _infer_variable_declaration(qc, theta, ast.Identifier('theta'))
    assert isinstance(decl, ast.IODeclaration)
    assert decl.modifier == ast.IOModifier.INPUT

def test_infer_variable_declaration_loop_variable_s0_70_s0_70_s0_70_s0_70():
    qc = QuantumCircuit(1)
    with qc.for_loop(range(3)) as i:
        qc.rx(i, 0)
    for param in qc.parameters:
        decl = _infer_variable_declaration(qc, param, ast.Identifier(param.name))
        assert decl is None

def test_builder_init_s0_71_s0_71_s0_71_s0_71():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    assert builder.scope.circuit is qc
    assert builder.includes == ['stdgates.inc']
    assert builder.basis_gates == ('U',)

def test_builder_build_program_s0_72_s0_72_s0_72_s0_72():
    qc = QuantumCircuit(1)
    qc.h(0)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_builder_build_integer_s0_73_s0_73_s0_73_s0_73():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    lit = builder.build_integer(42)
    assert isinstance(lit, ast.IntegerLiteral)
    assert lit.value == 42

def test_builder_build_integer_non_integer_s0_74_s0_74_s0_74_s0_74():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    with pytest.raises(QASM3ExporterError):
        builder.build_integer(3.14)

def test_builder_build_duration_none_s0_75_s0_75_s0_75_s0_75():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    assert builder.build_duration(None, None) is None

def test_builder_build_duration_ns_s0_76_s0_76_s0_76_s0_76():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    dur = builder.build_duration(100, 'ns')
    assert isinstance(dur, ast.DurationLiteral)
    assert dur.unit == ast.DurationUnit.NANOSECOND

def test_builder_build_duration_ps_s0_77_s0_77_s0_77_s0_77():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    dur = builder.build_duration(1000, 'ps')
    assert isinstance(dur, ast.DurationLiteral)
    assert dur.unit == ast.DurationUnit.NANOSECOND
    assert dur.value == 1

def test_builder_build_duration_dt_s0_78_s0_78_s0_78_s0_78():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    dur = builder.build_duration(5, 'dt')
    assert isinstance(dur, ast.DurationLiteral)
    assert dur.unit == ast.DurationUnit.SAMPLE

def test_builder_build_expression_bool_s0_79_s0_79_s0_79_s0_79():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    e = builder.build_expression(expr.lift(True))
    assert isinstance(e, ast.BooleanLiteral)

def test_builder_build_expression_int_s0_80_s0_80_s0_80_s0_80():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    e = builder.build_expression(expr.lift(42))
    assert isinstance(e, ast.IntegerLiteral)

def test_builder_build_expression_cast_s0_81_s0_81_s0_81_s0_81():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    e = builder.build_expression(expr.cast(expr.lift(1), types.Uint(8)))
    assert isinstance(e, ast.Cast)

def test_builder_build_annotation_no_handler_s0_82_s0_82_s0_82_s0_82():
    from qiskit.circuit.annotation import Annotation
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    ann = Annotation('unknown.ns', None)
    with pytest.raises(QASM3ExporterError):
        builder.build_annotation(ann)

def test_builder_build_delay_with_clbit_s0_83_s0_83_s0_83_s0_83():
    qc = QuantumCircuit(1, 1)
    from qiskit.circuit import CircuitInstruction
    delay_op = Delay(100, unit='ns')
    instr = CircuitInstruction(delay_op, [qc.qubits[0]], [qc.clbits[0]])
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    with pytest.raises(QASM3ExporterError):
        builder.build_delay(instr)

def test_builder_build_quantum_declarations_s0_84_s0_84_s0_84_s0_84():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    decls = builder.build_quantum_declarations()
    assert len(decls) == 1
    assert isinstance(decls[0], ast.QuantumDeclaration)

def test_builder_build_quantum_declarations_loose_s0_85_s0_85_s0_85_s0_85():
    qc = QuantumCircuit(2)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    decls = builder.build_quantum_declarations()
    assert len(decls) == 1

def test_builder_build_aliases_s0_86_s0_86_s0_86_s0_86():
    qc = QuantumCircuit()
    q1 = Qubit()
    q2 = Qubit()
    qc.add_bits([q1, q2])
    r1 = QuantumRegister(bits=[q1, q2], name='r1')
    qc.add_register(r1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=True)
    builder.symbols.register_variable('_qubit0', q1, allow_rename=True)
    builder.symbols.register_variable('_qubit1', q2, allow_rename=True)
    aliases = builder.build_aliases([r1])
    assert len(aliases) == 1
    assert isinstance(aliases[0], ast.AliasStatement)

def test_builder_hoist_global_parameter_declarations_s0_87_s0_87_s0_87_s0_87():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    builder.hoist_global_parameter_declarations()
    assert len(builder._global_io_declarations) == 1

def test_builder_hoist_classical_io_var_declarations_s0_88_s0_88_s0_88_s0_88():
    qc = QuantumCircuit(1)
    var = expr.Var.new('x', types.Bool())
    qc.add_input(var)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    builder.hoist_classical_io_var_declarations()
    assert len(builder._global_io_declarations) == 1

def test_builder_assert_global_scope_s0_89_s0_89_s0_89_s0_89():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    builder.assert_global_scope()
    builder.symbols.push_scope()
    with pytest.raises(RuntimeError):
        builder.assert_global_scope()

def test_builder_new_scope_s0_90_s0_90_s0_90_s0_90():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    sub = QuantumCircuit(1)
    with builder.new_scope(sub, [qc.qubits[0]], []):
        assert builder.scope.circuit is sub

def test_builder_new_scope_mismatch_qubits_s0_91_s0_91_s0_91_s0_91():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    sub = QuantumCircuit(2)
    with pytest.raises(QASM3ExporterError):
        with builder.new_scope(sub, [qc.qubits[0]], []):
            pass

def test_builder_new_scope_mismatch_clbits_s0_92_s0_92_s0_92_s0_92():
    qc = QuantumCircuit(1, 1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    sub = QuantumCircuit(1, 2)
    with pytest.raises(QASM3ExporterError):
        with builder.new_scope(sub, [qc.qubits[0]], [qc.clbits[0]]):
            pass

def test_defcal_instruction_creation_s0_93_s0_93_s0_93_s0_93():
    defcal = DefcalInstruction('my_gate', 2, 3, types.Bool())
    assert defcal.name == 'my_gate'
    assert defcal.parameters == 2
    assert defcal.qubits == 3
    assert defcal.return_type == types.Bool()

def test_defcal_instruction_frozen_s0_94_s0_94_s0_94_s0_94():
    defcal = DefcalInstruction('my_gate', 0, 1, None)
    with pytest.raises(Exception):
        defcal.name = 'other'

def test_gate_info_creation_s0_95_s0_95_s0_95_s0_95():
    info = GateInfo(None, None)
    assert info.canonical is None
    assert info.node is None

def test_exporter_dumps_parameterized_controlled_gate_s0_96_s0_96_s0_96_s0_96():
    theta = Parameter('theta')
    qc = QuantumCircuit(2)
    qc.crx(theta, 0, 1)
    out = Exporter().dumps(qc)
    assert 'crx' in out

def test_exporter_dumps_cphase_s0_97_s0_97_s0_97_s0_97():
    theta = Parameter('theta')
    qc = QuantumCircuit(2)
    qc.cp(theta, 0, 1)
    out = Exporter().dumps(qc)
    assert 'cp' in out

def test_exporter_dumps_with_measure_all_s0_98_s0_98_s0_98_s0_98():
    qc = QuantumCircuit(2, 2)
    qc.measure_all()
    out = Exporter().dumps(qc)
    assert 'measure' in out

def test_exporter_dumps_with_reset_all_s0_99_s0_99_s0_99_s0_99():
    qc = QuantumCircuit(2)
    qc.reset([0, 1])
    out = Exporter().dumps(qc)
    assert 'reset' in out

def test_exporter_dumps_with_barrier_all_s0_100_s0_100_s0_100_s0_100():
    qc = QuantumCircuit(2)
    qc.barrier()
    out = Exporter().dumps(qc)
    assert 'barrier' in out

def test_exporter_dumps_with_nested_control_flow_s0_101_s0_101_s0_101_s0_101():
    qc = QuantumCircuit(1, 1)
    with qc.if_test((qc.clbits[0], 1)):
        with qc.for_loop(range(3)):
            qc.x(0)
    out = Exporter().dumps(qc)
    assert 'if' in out
    assert 'for' in out

def test_exporter_dumps_with_parameter_in_control_flow_s0_102_s0_102_s0_102_s0_102():
    theta = Parameter('theta')
    qc = QuantumCircuit(1, 1)
    with qc.if_test((qc.clbits[0], 1)):
        qc.rx(theta, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out

def test_exporter_dumps_with_expression_in_condition_s0_103_s0_103_s0_103_s0_103():
    qc = QuantumCircuit(1, 2)
    var = expr.Var.new('x', types.Bool())
    qc.add_input(var)
    with qc.if_test(var):
        qc.x(0)
    out = Exporter().dumps(qc)
    assert 'if' in out

def test_exporter_dumps_with_float_var_s0_104_s0_104_s0_104_s0_104():
    qc = QuantumCircuit(1)
    var = expr.Var.new('f', types.Float())
    qc.add_input(var)
    out = Exporter().dumps(qc)
    assert 'float[64] f;' in out

def test_exporter_dumps_with_bool_var_s0_105_s0_105_s0_105_s0_105():
    qc = QuantumCircuit(1)
    var = expr.Var.new('b', types.Bool())
    qc.add_input(var)
    out = Exporter().dumps(qc)
    assert 'bool b;' in out

def test_exporter_dumps_with_switch_default_s0_106_s0_106_s0_106_s0_106():
    qc = QuantumCircuit(1, 2)
    with qc.switch(qc.cregs[0]) as case:
        with case(0):
            qc.x(0)
        with case(case.DEFAULT):
            qc.y(0)
    out = Exporter().dumps(qc)
    assert 'default' in out

def test_exporter_dumps_with_switch_multiple_values_s0_107_s0_107_s0_107_s0_107():
    qc = QuantumCircuit(1, 2)
    with qc.switch(qc.cregs[0]) as case:
        with case(0, 1):
            qc.x(0)
    out = Exporter().dumps(qc)
    assert 'switch' in out

def test_exporter_dumps_with_box_duration_s0_108_s0_108_s0_108_s0_108():
    qc = QuantumCircuit(1)
    with qc.box(duration=100, unit='ns'):
        qc.x(0)
    out = Exporter().dumps(qc)
    assert 'box' in out

def test_exporter_dumps_with_break_in_while_s0_109_s0_109_s0_109_s0_109():
    qc = QuantumCircuit(1, 1)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.x(0)
        qc.break_loop()
    out = Exporter().dumps(qc)
    assert 'break' in out

def test_exporter_dumps_with_continue_in_while_s0_110_s0_110_s0_110_s0_110():
    qc = QuantumCircuit(1, 1)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.x(0)
        qc.continue_loop()
    out = Exporter().dumps(qc)
    assert 'continue' in out

def test_exporter_dumps_with_parameter_expression_in_gate_s0_111_s0_111_s0_111_s0_111():
    theta = Parameter('theta')
    phi = Parameter('phi')
    qc = QuantumCircuit(1)
    qc.rx(theta + phi, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out
    assert 'phi' in out

def test_exporter_dumps_with_negative_parameter_s0_112_s0_112_s0_112_s0_112():
    qc = QuantumCircuit(1)
    qc.rx(-math.pi / 2, 0)
    out = Exporter().dumps(qc)
    assert 'rx' in out

def test_exporter_dumps_with_zero_parameter_s0_113_s0_113_s0_113_s0_113():
    qc = QuantumCircuit(1)
    qc.rx(0, 0)
    out = Exporter().dumps(qc)
    assert 'rx' in out

def test_exporter_dumps_with_multiple_registers_s0_114_s0_114_s0_114_s0_114():
    qr1 = QuantumRegister(2, 'q1')
    qr2 = QuantumRegister(2, 'q2')
    cr1 = ClassicalRegister(2, 'c1')
    cr2 = ClassicalRegister(2, 'c2')
    qc = QuantumCircuit(qr1, qr2, cr1, cr2)
    qc.h(qr1[0])
    qc.cx(qr1[0], qr2[0])
    qc.measure(qr1, cr1)
    qc.measure(qr2, cr2)
    out = Exporter().dumps(qc)
    assert 'qubit[2] q1;' in out
    assert 'qubit[2] q2;' in out
    assert 'bit[2] c1;' in out
    assert 'bit[2] c2;' in out

def test_exporter_dumps_with_custom_gate_parameters_s0_115_s0_115_s0_115_s0_115():

    class ParamGate(Gate):

        def __init__(self):
            super().__init__('param_gate', 1, [Parameter('a')])

        def _define(self):
            qc = QuantumCircuit(1)
            qc.rx(self.params[0], 0)
            self.definition = qc
    qc = QuantumCircuit(1)
    qc.append(ParamGate(), [0])
    out = Exporter().dumps(qc)
    assert 'gate param_gate' in out

def test_exporter_dumps_with_custom_gate_multiple_qubits_s0_116_s0_116_s0_116_s0_116():

    class MultiQubitGate(Gate):

        def __init__(self):
            super().__init__('multi_gate', 2, [])

        def _define(self):
            qc = QuantumCircuit(2)
            qc.cx(0, 1)
            self.definition = qc
    qc = QuantumCircuit(2)
    qc.append(MultiQubitGate(), [0, 1])
    out = Exporter().dumps(qc)
    assert 'gate multi_gate' in out

def test_exporter_dumps_with_gate_definition_body_s0_117_s0_117_s0_117_s0_117():

    class MyGate(Gate):

        def __init__(self):
            super().__init__('my_gate', 1, [])

        def _define(self):
            qc = QuantumCircuit(1)
            qc.h(0)
            qc.s(0)
            self.definition = qc
    qc = QuantumCircuit(1)
    qc.append(MyGate(), [0])
    out = Exporter().dumps(qc)
    assert 'gate my_gate' in out
    assert 'h ' in out
    assert 's ' in out

def test_exporter_dumps_with_qasm_decomposition_s0_118_s0_118_s0_118_s0_118():

    class DecompGate(Gate):

        def __init__(self):
            super().__init__('decomp_gate', 1, [])

        def _qasm_decomposition(self):
            return XGate()
    qc = QuantumCircuit(1)
    qc.append(DecompGate(), [0])
    out = Exporter().dumps(qc)
    assert 'x ' in out

def test_exporter_dumps_with_standard_gate_override_s0_119_s0_119_s0_119_s0_119():
    qc = QuantumCircuit(1)
    qc.x(0)
    out = Exporter(basis_gates=('U', 'X')).dumps(qc)
    assert 'x ' in out

def test_exporter_dumps_with_custom_includes_s0_120_s0_120_s0_120_s0_120():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = Exporter(includes=('stdgates.inc', 'custom.inc')).dumps(qc)
    assert 'include "stdgates.inc"' in out
    assert 'include "custom.inc"' in out

def test_exporter_dumps_with_no_includes_s0_121_s0_121_s0_121_s0_121():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = Exporter(includes=()).dumps(qc)
    assert 'include' not in out

def test_exporter_dumps_with_indent_s0_122_s0_122_s0_122_s0_122():
    qc = QuantumCircuit(1, 1)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(0)
    out = Exporter(indent='    ').dumps(qc)
    assert '    ' in out

def test_exporter_dumps_with_parameter_used_in_multiple_places_s0_123_s0_123_s0_123_s0_123():
    theta = Parameter('theta')
    qc = QuantumCircuit(2)
    qc.rx(theta, 0)
    qc.ry(theta, 1)
    out = Exporter().dumps(qc)
    assert out.count('theta') >= 2

def test_exporter_dumps_with_parameter_expression_complex_s0_124_s0_124_s0_124_s0_124():
    theta = Parameter('theta')
    phi = Parameter('phi')
    qc = QuantumCircuit(1)
    qc.rx(2 * theta + phi / 3, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out
    assert 'phi' in out

def test_exporter_dumps_with_measure_to_loose_clbit_s0_125_s0_125_s0_125_s0_125():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    out = Exporter().dumps(qc)
    assert 'measure' in out

def test_exporter_dumps_with_measure_to_register_s0_126_s0_126_s0_126_s0_126():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure(qr, cr)
    out = Exporter().dumps(qc)
    assert 'measure' in out

def test_exporter_dumps_with_reset_register_s0_127_s0_127_s0_127_s0_127():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.reset(qr)
    out = Exporter().dumps(qc)
    assert 'reset' in out

def test_exporter_dumps_with_barrier_register_s0_128_s0_128_s0_128_s0_128():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.barrier(qr)
    out = Exporter().dumps(qc)
    assert 'barrier' in out

def test_exporter_dumps_with_delay_register_s0_129_s0_129_s0_129_s0_129():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.delay(100, qr, unit='ns')
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_exporter_dumps_with_delay_dt_s0_130_s0_130_s0_130_s0_130():
    qc = QuantumCircuit(1)
    qc.delay(5, 0, unit='dt')
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_exporter_dumps_with_delay_us_s0_131_s0_131_s0_131_s0_131():
    qc = QuantumCircuit(1)
    qc.delay(1, 0, unit='us')
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_exporter_dumps_with_delay_ms_s0_132_s0_132_s0_132_s0_132():
    qc = QuantumCircuit(1)
    qc.delay(1, 0, unit='ms')
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_exporter_dumps_with_delay_s_s0_133_s0_133_s0_133_s0_133():
    qc = QuantumCircuit(1)
    qc.delay(1, 0, unit='s')
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_exporter_dumps_with_delay_ps_s0_134_s0_134_s0_134_s0_134():
    qc = QuantumCircuit(1)
    qc.delay(1000, 0, unit='ps')
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_exporter_dumps_with_store_bool_s0_135_s0_135_s0_135_s0_135():
    qc = QuantumCircuit(1, 1)
    qc.store(qc.clbits[0], True)
    out = Exporter().dumps(qc)
    assert '=' in out

def test_exporter_dumps_with_switch_on_var_s0_136_s0_136_s0_136_s0_136():
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('x', types.Uint(8))
    qc.add_input(var)
    with qc.switch(var) as case:
        with case(0):
            qc.x(0)
    out = Exporter().dumps(qc)
    assert 'switch' in out

def test_exporter_dumps_with_switch_on_expression_s0_137_s0_137_s0_137_s0_137():
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('x', types.Uint(8))
    qc.add_input(var)
    with qc.switch(expr.bit_and(var, 1)) as case:
        with case(0):
            qc.x(0)
    out = Exporter().dumps(qc)
    assert 'switch' in out

def test_exporter_dumps_with_for_loop_parameter_s0_138_s0_138_s0_138_s0_138():
    qc = QuantumCircuit(1)
    with qc.for_loop(range(3)) as i:
        qc.rx(i, 0)
    out = Exporter().dumps(qc)
    assert 'for' in out

def test_exporter_dumps_with_while_loop_expression_s0_139_s0_139_s0_139_s0_139():
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('x', types.Bool())
    qc.add_input(var)
    with qc.while_loop(var):
        qc.x(0)
    out = Exporter().dumps(qc)
    assert 'while' in out

def test_exporter_dumps_with_if_else_expression_s0_140_s0_140_s0_140_s0_140():
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('x', types.Bool())
    qc.add_input(var)
    with qc.if_test(var) as else_:
        qc.x(0)
    with else_:
        qc.y(0)
    out = Exporter().dumps(qc)
    assert 'if' in out
    assert 'else' in out

def test_exporter_dumps_with_nested_box_s0_141_s0_141_s0_141_s0_141():
    qc = QuantumCircuit(1)
    with qc.box():
        with qc.box():
            qc.x(0)
    out = Exporter().dumps(qc)
    assert out.count('box') >= 2

def test_exporter_dumps_with_box_and_control_flow_s0_142_s0_142_s0_142_s0_142():
    qc = QuantumCircuit(1, 1)
    with qc.box():
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(0)
    out = Exporter().dumps(qc)
    assert 'box' in out
    assert 'if' in out

def test_exporter_dumps_with_control_flow_and_box_s0_143_s0_143_s0_143_s0_143():
    qc = QuantumCircuit(1, 1)
    with qc.if_test((qc.clbits[0], 1)):
        with qc.box():
            qc.x(0)
    out = Exporter().dumps(qc)
    assert 'if' in out
    assert 'box' in out

def test_exporter_dumps_with_parameter_in_box_s0_144_s0_144_s0_144_s0_144():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    with qc.box():
        qc.rx(theta, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out

def test_exporter_dumps_with_parameter_in_loop_s0_145_s0_145_s0_145_s0_145():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    with qc.for_loop(range(3)):
        qc.rx(theta, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out

def test_exporter_dumps_with_parameter_in_while_s0_146_s0_146_s0_146_s0_146():
    theta = Parameter('theta')
    qc = QuantumCircuit(1, 1)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.rx(theta, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out

def test_exporter_dumps_with_parameter_in_switch_s0_147_s0_147_s0_147_s0_147():
    theta = Parameter('theta')
    qc = QuantumCircuit(1, 2)
    with qc.switch(qc.cregs[0]) as case:
        with case(0):
            qc.rx(theta, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out

def test_exporter_dumps_with_parameter_in_if_s0_148_s0_148_s0_148_s0_148():
    theta = Parameter('theta')
    qc = QuantumCircuit(1, 1)
    with qc.if_test((qc.clbits[0], 1)):
        qc.rx(theta, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out

def test_exporter_dumps_with_parameter_in_if_else_s0_149_s0_149_s0_149_s0_149():
    theta = Parameter('theta')
    qc = QuantumCircuit(1, 1)
    with qc.if_test((qc.clbits[0], 1)) as else_:
        qc.rx(theta, 0)
    with else_:
        qc.ry(theta, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out

def test_exporter_dumps_with_multiple_parameters_s0_150_s0_150_s0_150_s0_150():
    theta = Parameter('theta')
    phi = Parameter('phi')
    lam = Parameter('lam')
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    qc.ry(phi, 0)
    qc.rz(lam, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out
    assert 'phi' in out
    assert 'lam' in out

def test_exporter_dumps_with_parameter_name_collision_s0_151_s0_151_s0_151_s0_151():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    qr = QuantumRegister(1, 'theta')
    qc.add_register(qr)
    out = Exporter().dumps(qc)
    assert 'theta' in out

def test_exporter_dumps_with_reserved_keyword_register_s0_152_s0_152_s0_152_s0_152():
    qr = QuantumRegister(1, 'gate')
    qc = QuantumCircuit(qr)
    qc.h(qr[0])
    out = Exporter().dumps(qc)
    assert 'gate' in out
import io
import math
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Barrier, Clbit, Delay, Gate, Measure, Parameter, Qubit, Reset, Store
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import BoxOp, BreakLoopOp, ContinueLoopOp, ForLoopOp, IfElseOp, SwitchCaseOp, WhileLoopOp, CASE_DEFAULT
from qiskit.circuit.library import XGate, HGate, CXGate, RZGate, UGate
from qiskit.qasm3 import dumps
from qiskit.qasm3.exporter import DefcalInstruction, Exporter, QASM3Builder, SymbolTable, _build_ast_type, _gate_canonical_form, _infer_variable_declaration, _lift_condition
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures
from qiskit.qasm3 import ast

def test_exporter_defaults_and_aliasing_flag_s1_1_s0_153_s0_153_s0_153():
    exp = Exporter()
    assert exp.includes == ['stdgates.inc']
    assert exp.basis_gates == ('U',)
    assert exp.disable_constants is False
    assert exp.allow_aliasing is False
    assert exp.indent == '  '
    assert exp.annotation_handlers == {}
    assert exp.implicit_defcals == {}

def test_exporter_alias_classical_registers_sets_allow_aliasing_s1_2_s0_154_s0_154_s0_154():
    exp = Exporter(alias_classical_registers=True)
    assert exp.allow_aliasing is True

def test_exporter_allow_aliasing_overrides_alias_classical_registers_s1_3_s0_155_s0_155_s0_155():
    exp = Exporter(alias_classical_registers=True, allow_aliasing=False)
    assert exp.allow_aliasing is False

def test_exporter_custom_indent_and_includes_s1_4_s0_156_s0_156_s0_156():
    exp = Exporter(includes=('custom.inc',), indent='\t')
    assert exp.includes == ['custom.inc']
    assert exp.indent == '\t'

def test_exporter_dumps_returns_string_s1_5_s0_157_s0_157_s0_157():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = Exporter().dumps(qc)
    assert isinstance(out, str)
    assert 'OPENQASM 3' in out

def test_exporter_dump_writes_to_stream_s1_6_s0_158_s0_158_s0_158():
    qc = QuantumCircuit(1)
    qc.x(0)
    stream = io.StringIO()
    Exporter().dump(qc, stream)
    assert 'OPENQASM 3' in stream.getvalue()

def test_exporter_disable_constants_keeps_symbolic_expression_s1_7_s0_159_s0_159_s0_159():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rz(theta, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'theta' in out

def test_exporter_constants_enabled_pi_check_s1_8_s0_160_s0_160_s0_160():
    qc = QuantumCircuit(1)
    qc.rz(math.pi, 0)
    out = Exporter(disable_constants=False).dumps(qc)
    assert 'pi' in out

def test_symbol_table_reserved_keyword_detected_s1_9_s0_161_s0_161_s0_161():
    st = SymbolTable()
    assert st.symbol_defined('gate')
    assert st.symbol_defined('OPENQASM')
    assert not st.symbol_defined('my_var')

def test_symbol_table_can_shadow_reserved_keyword_false_s1_10_s0_162_s0_162_s0_162():
    st = SymbolTable()
    assert not st.can_shadow_symbol('gate')

def test_symbol_table_escaped_name_rename_invalid_identifier_s1_11_s0_163_s0_163_s0_163():
    st = SymbolTable()
    name = st.escaped_declarable_name('1bad-name', allow_rename=True)
    assert name.startswith('_')
    assert '1bad-name' not in name

def test_symbol_table_escaped_name_no_rename_invalid_raises_s1_12_s0_164_s0_164_s0_164():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError, match='not a valid identifier'):
        st.escaped_declarable_name('1bad', allow_rename=False)

def test_symbol_table_escaped_name_no_rename_keyword_raises_s1_13_s0_165_s0_165_s0_165():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError, match='keyword'):
        st.escaped_declarable_name('gate', allow_rename=False)

def test_symbol_table_escaped_name_no_rename_shadow_gate_raises_s1_14_s0_166_s0_166_s0_166():
    st = SymbolTable()
    st.register_gate_without_definition('mygate', None)
    with pytest.raises(QASM3ExporterError, match='already defined as a gate'):
        st.escaped_declarable_name('mygate', allow_rename=False)

def test_symbol_table_escaped_name_no_rename_shadow_variable_raises_s1_15_s0_167_s0_167_s0_167():
    st = SymbolTable()
    st.register_variable('x', object(), allow_rename=False)
    with pytest.raises(QASM3ExporterError, match='already defined as'):
        st.escaped_declarable_name('x', allow_rename=False)

def test_symbol_table_register_variable_force_global_s1_16_s0_168_s0_168_s0_168():
    st = SymbolTable()
    st.push_scope()
    ident = st.register_variable('g', object(), allow_rename=True, force_global=True)
    assert ident.string in st.variables[0]
    st.pop_scope()

def test_symbol_table_register_hardware_qubit_s1_17_s0_169_s0_169_s0_169():
    st = SymbolTable()
    ident = st.register_variable('$0', object(), allow_rename=False, allow_hardware_qubit=True)
    assert ident.string == '$0'

def test_symbol_table_get_variable_missing_raises_s1_18_s0_170_s0_170_s0_170():
    st = SymbolTable()
    with pytest.raises(KeyError):
        st.get_variable(object())

def test_symbol_table_push_pop_scope_s1_19_s0_171_s0_171_s0_171():
    st = SymbolTable()
    st.push_scope()
    assert len(st.variables) == 2
    st.pop_scope()
    assert len(st.variables) == 1

def test_symbol_table_new_context_shares_gates_s1_20_s0_172_s0_172_s0_172():
    st = SymbolTable()
    st.register_gate_without_definition('g', None)
    ctx = st.new_context()
    assert 'g' in ctx.gates
    assert ctx.gates is st.gates

def test_symbol_table_register_defcal_s1_21_s0_173_s0_173_s0_173():
    st = SymbolTable()
    st.register_defcal(DefcalInstruction('mycal', 0, 1, None))
    assert 'mycal' in st.gates
    assert st.gates['mycal'].canonical is None

def test_gate_canonical_form_standard_gate_s1_22_s0_174_s0_174_s0_174():
    g = XGate()
    canon = _gate_canonical_form(g)
    assert canon._standard_gate is not None

def test_gate_canonical_form_controlled_gate_s1_23_s0_175_s0_175_s0_175():
    g = CXGate()
    canon = _gate_canonical_form(g)
    assert canon._standard_gate is not None

def test_gate_canonical_form_user_gate_returns_self_s1_24_s0_176_s0_176_s0_176():
    g = Gate('mygate', 1, [])
    assert _gate_canonical_form(g) is g

def test_build_ast_type_bool_s1_25_s0_177_s0_177_s0_177():
    assert isinstance(_build_ast_type(types.Bool()), ast.BoolType)

def test_build_ast_type_uint_s1_26_s0_178_s0_178_s0_178():
    t = _build_ast_type(types.Uint(8))
    assert isinstance(t, ast.UintType)
    assert t.size == 8

def test_build_ast_type_float_s1_27_s0_179_s0_179_s0_179():
    assert isinstance(_build_ast_type(types.Float()), ast.FloatType)

def test_build_ast_type_duration_s1_28_s0_180_s0_180_s0_180():
    assert isinstance(_build_ast_type(types.Duration()), ast.DurationType)

def test_build_ast_type_unhandled_raises_s1_29_s0_181_s0_181_s0_181():

    class FakeType:
        kind = object()
    with pytest.raises(RuntimeError, match='unhandled expr type'):
        _build_ast_type(FakeType())

def test_lift_condition_expr_passthrough_s1_30_s0_182_s0_182_s0_182():
    e = expr.lift(True)
    assert _lift_condition(e) is e

def test_lift_condition_legacy_tuple_s1_31_s0_183_s0_183_s0_183():
    qc = QuantumCircuit(1, 1)
    creg = qc.cregs[0]
    lifted = _lift_condition((creg, 0))
    assert isinstance(lifted, expr.Expr)

def test_builder_overlapping_classical_registers_no_aliasing_raises_s1_32_s0_184_s0_184_s0_184():
    qc = QuantumCircuit(1)
    shared = Clbit()
    r1 = ClassicalRegister(bits=[shared], name='r1')
    r2 = ClassicalRegister(bits=[shared], name='r2')
    qc.add_register(r1)
    qc.add_register(r2)
    with pytest.raises(QASM3ExporterError, match='allow_aliasing'):
        Exporter(allow_aliasing=False).dumps(qc)

def test_builder_overlapping_quantum_registers_no_aliasing_raises_s1_33_s0_185_s0_185_s0_185():
    qc = QuantumCircuit()
    shared = Qubit()
    r1 = QuantumRegister(bits=[shared], name='q1')
    r2 = QuantumRegister(bits=[shared], name='q2')
    qc.add_register(r1)
    qc.add_register(r2)
    with pytest.raises(QASM3ExporterError, match='allow_aliasing'):
        Exporter(allow_aliasing=False).dumps(qc)

def test_builder_overlapping_registers_with_aliasing_succeeds_s1_34_s0_186_s0_186_s0_186():
    qc = QuantumCircuit()
    shared = Qubit()
    r1 = QuantumRegister(bits=[shared], name='q1')
    r2 = QuantumRegister(bits=[shared], name='q2')
    qc.add_register(r1)
    qc.add_register(r2)
    out = Exporter(allow_aliasing=True).dumps(qc)
    assert 'let q1' in out
    assert 'let q2' in out

def test_builder_delay_with_classical_bits_raises_s1_35_s0_187_s0_187_s0_187():
    qc = QuantumCircuit(1, 1)
    qc.delay(10, 0, unit='dt')
    from qiskit.circuit import CircuitInstruction
    instr = CircuitInstruction(Delay(10, unit='dt'), [qc.qubits[0]], [qc.clbits[0]])
    qc._data.append(instr)
    with pytest.raises(QASM3ExporterError, match='classical bits'):
        Exporter().dumps(qc)

def test_builder_duration_ps_converted_to_ns_s1_36_s0_188_s0_188_s0_188():
    qc = QuantumCircuit(1)
    qc.delay(1000, 0, unit='ps')
    out = Exporter().dumps(qc)
    assert 'ns' in out

def test_builder_duration_none_returns_none_s1_37_s0_189_s0_189_s0_189():
    builder = QASM3Builder(QuantumCircuit(1), [], ('U',), False, False)
    assert builder.build_duration(None, 'ns') is None

def test_builder_duration_expr_unit_s1_38_s0_190_s0_190_s0_190():
    from qiskit._accelerate.circuit import Duration
    qc = QuantumCircuit(1)
    d = expr.lift(Duration.dt(5), types.Duration())
    builder = QASM3Builder(qc, [], ('U',), False, False)
    result = builder.build_duration(d, 'expr')
    assert result is not None

def test_builder_build_integer_non_integral_raises_s1_39_s0_191_s0_191_s0_191():
    builder = QASM3Builder(QuantumCircuit(1), [], ('U',), False, False)
    with pytest.raises(QASM3ExporterError, match='not an integer'):
        builder.build_integer(1.5)

def test_builder_build_integer_accepts_numpy_like_s1_40_s0_192_s0_192_s0_192():
    builder = QASM3Builder(QuantumCircuit(1), [], ('U',), False, False)
    lit = builder.build_integer(42)
    assert lit.value == 42

def test_builder_defcal_unsupported_return_type_raises_s1_41_s0_193_s0_193_s0_193():
    qc = QuantumCircuit(1)
    qc.x(0)
    defcal = DefcalInstruction('x', 0, 1, types.Uint(8))
    with pytest.raises(QASM3ExporterError, match='unsupported classical type'):
        Exporter(implicit_defcals={'x': defcal}).dumps(qc)

def test_builder_annotation_no_handler_raises_s1_42_s0_194_s0_194_s0_194():
    from qiskit.circuit import Annotation
    qc = QuantumCircuit(1)
    box = BoxOp(QuantumCircuit(1), annotations=[Annotation('custom.ns', 'payload')])
    qc.append(box, [0])
    with pytest.raises(QASM3ExporterError, match='No configured annotation serializer'):
        Exporter().dumps(qc)

def test_builder_while_loop_s1_43_s0_195_s0_195_s0_195():
    qc = QuantumCircuit(1, 1)
    body = QuantumCircuit(1, 1)
    body.x(0)
    qc.while_loop((qc.clbits[0], 0), body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'while' in out

def test_builder_if_else_s1_44_s0_196_s0_196_s0_196():
    qc = QuantumCircuit(1, 1)
    true_body = QuantumCircuit(1, 1)
    true_body.x(0)
    false_body = QuantumCircuit(1, 1)
    false_body.z(0)
    qc.if_else((qc.clbits[0], 0), true_body, false_body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'if' in out
    assert 'else' in out

def test_builder_box_with_duration_s1_45_s0_197_s0_197_s0_197():
    qc = QuantumCircuit(1)
    body = QuantumCircuit(1)
    body.x(0)
    box = BoxOp(body, duration=100, unit='ns')
    qc.append(box, [0])
    out = Exporter().dumps(qc)
    assert 'box' in out

def test_builder_unsupported_operation_raises_s1_46_s0_198_s0_198_s0_198():
    from qiskit.circuit import Instruction
    qc = QuantumCircuit(1)
    instr = Instruction('custom_nonunitary', 1, 0, [])
    qc.append(instr, [0])
    with pytest.raises(QASM3ExporterError, match='non-unitary subroutine calls'):
        Exporter().dumps(qc)

def test_builder_input_var_declaration_s1_47_s0_199_s0_199_s0_199():
    qc = QuantumCircuit(1)
    var = expr.Var.new('my_input', types.Bool())
    qc.add_input(var)
    out = Exporter().dumps(qc)
    assert 'input' in out
    assert 'my_input' in out

def test_builder_declared_var_in_scope_s1_48_s0_200_s0_200_s0_200():
    qc = QuantumCircuit(1)
    var = expr.Var.new('local_var', types.Uint(8))
    qc.add_var(var, 5)
    out = Exporter().dumps(qc)
    assert 'local_var' in out

def test_builder_stretch_declaration_s1_49_s0_201_s0_201_s0_201():
    qc = QuantumCircuit(1)
    stretch = qc.add_stretch('my_stretch')
    out = Exporter().dumps(qc)
    assert 'stretch' in out
    assert 'my_stretch' in out

def test_builder_store_instruction_s1_50_s0_202_s0_202_s0_202():
    qc = QuantumCircuit(1)
    var = expr.Var.new('v', types.Uint(8))
    qc.add_var(var, 0)
    qc.store(var, 42)
    out = Exporter().dumps(qc)
    assert 'v = 42' in out or 'v=42' in out

def test_builder_measure_reset_barrier_s1_51_s0_203_s0_203_s0_203():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.measure(0, 0)
    qc.reset(1)
    out = Exporter().dumps(qc)
    assert 'measure' in out
    assert 'reset' in out
    assert 'barrier' in out

def test_infer_variable_declaration_regular_parameter_s1_52_s0_204_s0_204_s0_204():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rz(theta, 0)
    ident = ast.Identifier('theta')
    decl = _infer_variable_declaration(qc, theta, ident)
    assert isinstance(decl, ast.IODeclaration)

def test_builder_build_expression_bool_value_s1_53_s0_205_s0_205_s0_205():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    e = expr.lift(True)
    result = builder.build_expression(e)
    assert isinstance(result, ast.BooleanLiteral)

def test_builder_build_expression_uint_value_s1_54_s0_206_s0_206_s0_206():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    e = expr.lift(5, types.Uint(8))
    result = builder.build_expression(e)
    assert isinstance(result, ast.IntegerLiteral)

def test_builder_build_expression_float_value_s1_55_s0_207_s0_207_s0_207():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    e = expr.lift(1.5, types.Float())
    result = builder.build_expression(e)
    assert isinstance(result, ast.FloatLiteral)

def test_builder_gate_call_uses_qasm_decomposition_s1_56_s0_208_s0_208_s0_208():

    class DecomposableGate(Gate):

        def __init__(self):
            super().__init__('decomposable', 1, [])

        def _qasm_decomposition(self):
            return XGate()
    qc = QuantumCircuit(1)
    qc.append(DecomposableGate(), [0])
    out = Exporter().dumps(qc)
    assert 'x' in out

def test_builder_assert_global_scope_raises_in_nested_s1_57_s0_209_s0_209_s0_209():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    builder.symbols.push_scope()
    with pytest.raises(RuntimeError, match='not currently in the global scope'):
        builder.assert_global_scope()

def test_builder_loose_qubit_and_clbit_s1_58_s0_210_s0_210_s0_210():
    qc = QuantumCircuit()
    qc.add_bits([Qubit()])
    qc.add_bits([Clbit()])
    out = Exporter().dumps(qc)
    assert '_qubit0' in out
    assert '_bit0' in out

def test_builder_register_subscripted_identifiers_s1_59_s0_211_s0_211_s0_211():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    out = Exporter().dumps(qc)
    assert 'q[0]' in out or 'q[1]' in out

def test_builder_expression_duration_value_s1_60_s0_212_s0_212_s0_212():
    from qiskit.circuit.classical import types as ctypes
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    from qiskit._accelerate.circuit import Duration
    dur = Duration.dt(10)
    e = expr.lift(dur, ctypes.Duration())
    result = builder.build_expression(e)
    assert isinstance(result, ast.DurationLiteral)

def test_builder_rebind_scoped_parameters_non_expression_s1_61_s0_213_s0_213_s0_213():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    assert builder._rebind_scoped_parameters(5) == 5

def test_builder_rebind_scoped_parameters_parameter_s1_62_s0_214_s0_214_s0_214():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rz(theta, 0)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    builder.symbols.register_variable('theta', theta, allow_rename=True)
    result = builder._rebind_scoped_parameters(theta)
    assert result == 'theta'

def test_builder_quantum_call_parameters_disable_constants_s1_63_s0_215_s0_215_s0_215():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, [], ('U',), True, False)
    params = builder._build_quantum_call_parameters([math.pi])
    assert len(params) == 1

def test_builder_quantum_call_parameters_constants_enabled_s1_64_s0_216_s0_216_s0_216():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    params = builder._build_quantum_call_parameters([math.pi])
    assert len(params) == 1

def test_builder_build_quantum_declarations_s1_65_s0_217_s0_217_s0_217():
    qc = QuantumCircuit(2)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    decls = builder.build_quantum_declarations()
    assert len(decls) == 1
    assert isinstance(decls[0], ast.QuantumDeclaration)

def test_builder_hoist_classical_register_declarations_s1_66_s0_218_s0_218_s0_218():
    qc = QuantumCircuit(1, 2)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    builder.hoist_classical_register_declarations()
    assert len(builder._global_classical_forward_declarations) >= 1

def test_builder_hoist_classical_io_var_declarations_s1_67_s0_219_s0_219_s0_219():
    qc = QuantumCircuit(1)
    var = expr.Var.new('inp', types.Bool())
    qc.add_input(var)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    builder.hoist_classical_io_var_declarations()
    assert len(builder._global_io_declarations) == 1

def test_builder_hoist_global_parameter_declarations_s1_68_s0_220_s0_220_s0_220():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rz(theta, 0)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    builder.hoist_global_parameter_declarations()
    assert len(builder._global_io_declarations) == 1

def test_builder_build_current_scope_with_vars_s1_69_s0_221_s0_221_s0_221():
    qc = QuantumCircuit(1)
    var = expr.Var.new('v', types.Uint(8))
    qc.add_var(var, 0)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.ClassicalDeclaration) for s in stmts))

def test_builder_build_current_scope_with_stretch_s1_70_s0_222_s0_222_s0_222():
    qc = QuantumCircuit(1)
    qc.add_stretch('s')
    builder = QASM3Builder(qc, [], ('U',), False, False)
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.StretchDeclaration) for s in stmts))

@pytest.mark.parametrize('unit', ['ns', 'us', 'ms', 's', 'dt'])
def test_builder_duration_all_units_s1_71_s0_223_s0_223_s0_223(unit):
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    result = builder.build_duration(10, unit)
    assert isinstance(result, ast.DurationLiteral)

def test_builder_duration_ps_conversion_s1_72_s0_224_s0_224_s0_224():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, [], ('U',), False, False)
    result = builder.build_duration(1000, 'ps')
    assert isinstance(result, ast.DurationLiteral)
    assert result.value == 1.0

def test_builder_box_without_duration_s1_73_s0_225_s0_225_s0_225():
    qc = QuantumCircuit(1)
    body = QuantumCircuit(1)
    body.x(0)
    box = BoxOp(body)
    qc.append(box, [0])
    out = Exporter().dumps(qc)
    assert 'box' in out

def test_builder_if_without_else_s1_74_s0_226_s0_226_s0_226():
    qc = QuantumCircuit(1, 1)
    true_body = QuantumCircuit(1, 1)
    true_body.x(0)
    qc.if_else((qc.clbits[0], 0), true_body, None, [0], [0])
    out = Exporter().dumps(qc)
    assert 'if' in out
    assert 'else' not in out

def test_builder_while_loop_expr_condition_s1_75_s0_227_s0_227_s0_227():
    qc = QuantumCircuit(1, 1)
    body = QuantumCircuit(1, 1)
    body.x(0)
    cond = expr.lift(qc.clbits[0])
    qc.while_loop(cond, body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'while' in out

def test_builder_gate_call_standard_gate_s1_76_s0_228_s0_228_s0_228():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = Exporter().dumps(qc)
    assert 'h ' in out or 'h(' in out

def test_builder_defcal_call_unsupported_return_type_s1_77_s0_229_s0_229_s0_229():
    qc = QuantumCircuit(1)
    qc.x(0)
    defcal = DefcalInstruction('x', 0, 1, types.Uint(8))
    with pytest.raises(QASM3ExporterError, match='unsupported classical type'):
        Exporter(implicit_defcals={'x': defcal}).dumps(qc)

def test_builder_defcal_call_float_return_type_s1_78_s0_230_s0_230_s0_230():
    qc = QuantumCircuit(1)
    qc.x(0)
    defcal = DefcalInstruction('x', 0, 1, types.Float())
    with pytest.raises(QASM3ExporterError, match='unsupported classical type'):
        Exporter(implicit_defcals={'x': defcal}).dumps(qc)

def test_builder_defcal_call_duration_return_type_s1_79_s0_231_s0_231_s0_231():
    qc = QuantumCircuit(1)
    qc.x(0)
    defcal = DefcalInstruction('x', 0, 1, types.Duration())
    with pytest.raises(QASM3ExporterError, match='unsupported classical type'):
        Exporter(implicit_defcals={'x': defcal}).dumps(qc)

def test_builder_defcal_call_multiple_parameters_s1_80_s0_232_s0_232_s0_232():
    qc = QuantumCircuit(1)
    qc.u(0.1, 0.2, 0.3, 0)
    defcal = DefcalInstruction('u', 3, 1, None)
    out = Exporter(implicit_defcals={'u': defcal}).dumps(qc)
    assert 'u' in out

def test_builder_defcal_call_unsupported_return_type_uint_s1_81_s0_233_s0_233_s0_233():
    qc = QuantumCircuit(1)
    qc.x(0)
    defcal = DefcalInstruction('x', 0, 1, types.Uint(8))
    with pytest.raises(QASM3ExporterError, match='unsupported classical type'):
        Exporter(implicit_defcals={'x': defcal}).dumps(qc)

def test_builder_defcal_call_unsupported_return_type_float_s1_82_s0_234_s0_234_s0_234():
    qc = QuantumCircuit(1)
    qc.x(0)
    defcal = DefcalInstruction('x', 0, 1, types.Float())
    with pytest.raises(QASM3ExporterError, match='unsupported classical type'):
        Exporter(implicit_defcals={'x': defcal}).dumps(qc)

def test_builder_defcal_call_unsupported_return_type_duration_s1_83_s0_235_s0_235_s0_235():
    qc = QuantumCircuit(1)
    qc.x(0)
    defcal = DefcalInstruction('x', 0, 1, types.Duration())
    with pytest.raises(QASM3ExporterError, match='unsupported classical type'):
        Exporter(implicit_defcals={'x': defcal}).dumps(qc)
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import CASE_DEFAULT, SwitchCaseOp
from qiskit.qasm3 import Exporter

def test_build_switch_statement_multiple_defaults_keeps_last_s1_1_s0_236_s0_236():
    """When multiple case blocks contain CASE_DEFAULT, the last one must win."""
    qc = QuantumCircuit(1, 1)
    body_first = QuantumCircuit(1, 1)
    body_first.x(0)
    body_last = QuantumCircuit(1, 1)
    body_last.z(0)
    switch = SwitchCaseOp(qc.clbits[0], [([0], body_first)])
    switch.cases_specifier = lambda: [([CASE_DEFAULT], body_first), ([CASE_DEFAULT], body_last)]
    qc.append(switch, [0], [0])
    out = Exporter().dumps(qc)
    assert 'z ' in out or 'z(' in out
    assert 'x ' not in out and 'x(' not in out

def test_annotation_handlers_and_implicit_defcals_not_copied_s1_1_s0_237():
    """The builder must store the passed-in mapping objects directly, not shallow copies."""
    from qiskit.qasm3.exporter import QASM3Builder
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1)
    handlers = {}
    defcals = {}
    builder = QASM3Builder(qc, includeslist=[], basis_gates=[], disable_constants=False, allow_aliasing=False, annotation_handlers=handlers, implicit_defcals=defcals)
    assert builder.annotation_handlers is handlers
    assert builder.implicit_defcals is defcals

# === Segment 1 ===
def test_build_for_loop_range_end_is_inclusive_stop_minus_one_s1_1():
    """OpenQASM 3 ranges are inclusive, so a Python range(0, 5) must emit end=4, not 5."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ForLoopOp
    from qiskit.qasm3 import Exporter
    qc = QuantumCircuit(1)
    body = QuantumCircuit(1)
    body.x(0)
    qc.append(ForLoopOp(range(0, 5), None, body), [0])
    out = Exporter().dumps(qc)
    assert '[0:4]' in out
    assert '[0:5]' not in out
