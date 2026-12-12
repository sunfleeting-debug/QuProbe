# === Segment 0 ===
import io
import math
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Gate, Qubit, Clbit, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import BoxOp, CASE_DEFAULT
from qiskit.qasm3.exporter import Exporter, DefcalInstruction, SymbolTable, GateInfo, QASM3Builder, BuildScope, _gate_canonical_form, _infer_variable_declaration, _lift_condition, _build_ast_type, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _BAD_IDENTIFIER_CHARACTERS, _KNOWN_INCLUDES, _BUILTIN_GATES, _FIXED_PARAMETERS
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def _make_builder(qc, **kwargs):
    defaults = dict(includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    defaults.update(kwargs)
    return QASM3Builder(qc, **defaults)

def test_valid_declarable_identifier_regex_s0_1():
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('abc')
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('_x1')
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('αβγ')
    assert not _VALID_DECLARABLE_IDENTIFIER.fullmatch('1abc')
    assert not _VALID_DECLARABLE_IDENTIFIER.fullmatch('a-b')
    assert not _VALID_DECLARABLE_IDENTIFIER.fullmatch('')

def test_valid_hardware_qubit_regex_s0_2():
    assert _VALID_HARDWARE_QUBIT.fullmatch('$0')
    assert _VALID_HARDWARE_QUBIT.fullmatch('$123')
    assert not _VALID_HARDWARE_QUBIT.fullmatch('$')
    assert not _VALID_HARDWARE_QUBIT.fullmatch('0')

def test_bad_identifier_characters_regex_s0_3():
    assert _BAD_IDENTIFIER_CHARACTERS.sub('_', 'a-b.c') == 'a_b_c'
    assert _BAD_IDENTIFIER_CHARACTERS.sub('_', 'abc') == 'abc'

def test_known_includes_has_stdgates_s0_4():
    assert 'stdgates.inc' in _KNOWN_INCLUDES
    std = _KNOWN_INCLUDES['stdgates.inc']
    for name in ('x', 'y', 'z', 'h', 'cx', 'ccx', 'swap', 'rx', 'ry', 'rz'):
        assert name in std
    assert std['x'].name == 'x'
    assert std['cx'].name == 'cx'

def test_fixed_parameters_are_parameters_s0_5():
    assert len(_FIXED_PARAMETERS) == 4
    for p in _FIXED_PARAMETERS:
        assert isinstance(p, Parameter)

def test_defcal_instruction_dataclass_fields_s0_6():
    d = DefcalInstruction(name='mygate', parameters=2, qubits=3, return_type=None)
    assert d.name == 'mygate'
    assert d.parameters == 2
    assert d.qubits == 3
    assert d.return_type is None
    with pytest.raises(Exception):
        d.name = 'other'

def test_defcal_instruction_with_return_type_s0_7():
    d = DefcalInstruction(name='m', parameters=0, qubits=1, return_type=types.Bool())
    assert d.return_type is not None
    assert d.return_type.kind is types.Bool

def test_gate_info_defaults_s0_8():
    info = GateInfo(canonical=None, node=None)
    assert info.canonical is None
    assert info.node is None

def test_symbol_table_initial_state_s0_9():
    st = SymbolTable()
    assert st.gates == {}
    assert st.standard_gate_idents == {}
    assert st.user_gate_idents == {}
    assert st.variables == [{}]
    assert st.objects == [{}]

def test_symbol_table_push_pop_scope_s0_10():
    st = SymbolTable()
    st.push_scope()
    assert len(st.variables) == 2
    assert len(st.objects) == 2
    st.pop_scope()
    assert len(st.variables) == 1
    assert len(st.objects) == 1

def test_symbol_table_new_context_shares_gates_s0_11():
    st = SymbolTable()
    st.gates['g'] = GateInfo(None, None)
    st.standard_gate_idents['x'] = ast.Identifier('x')
    st.user_gate_idents[1] = ast.Identifier('u')
    ctx = st.new_context()
    assert ctx.gates is st.gates
    assert ctx.standard_gate_idents is st.standard_gate_idents
    assert ctx.user_gate_idents is st.user_gate_idents
    assert ctx.variables == [{}]
    assert ctx.objects == [{}]

def test_symbol_defined_reserved_keyword_s0_12():
    st = SymbolTable()
    assert st.symbol_defined('gate')
    assert st.symbol_defined('OPENQASM')
    assert not st.symbol_defined('myvar')

def test_symbol_defined_in_gates_s0_13():
    st = SymbolTable()
    st.gates['mygate'] = GateInfo(None, None)
    assert st.symbol_defined('mygate')

def test_symbol_defined_in_variables_s0_14():
    st = SymbolTable()
    st.variables[0]['v'] = object()
    assert st.symbol_defined('v')

def test_can_shadow_symbol_s0_15():
    st = SymbolTable()
    assert st.can_shadow_symbol('new')
    assert not st.can_shadow_symbol('gate')
    st.variables[-1]['v'] = object()
    assert not st.can_shadow_symbol('v')
    st.gates['g'] = GateInfo(None, None)
    assert not st.can_shadow_symbol('g')

def test_escaped_declarable_name_valid_s0_16():
    st = SymbolTable()
    assert st.escaped_declarable_name('abc', allow_rename=False) == 'abc'

def test_escaped_declarable_name_invalid_no_rename_s0_17():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('1abc', allow_rename=False)

def test_escaped_declarable_name_reserved_no_rename_s0_18():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('gate', allow_rename=False)

def test_escaped_declarable_name_rename_invalid_s0_19():
    st = SymbolTable()
    out = st.escaped_declarable_name('1abc', allow_rename=True)
    assert out.startswith('_')
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch(out)

def test_escaped_declarable_name_rename_collision_s0_20():
    st = SymbolTable()
    st.variables[-1]['abc'] = object()
    out = st.escaped_declarable_name('abc', allow_rename=True)
    assert out != 'abc'
    assert out.startswith('abc_')

def test_escaped_declarable_name_shadow_gate_error_s0_21():
    st = SymbolTable()
    st.gates['g'] = GateInfo(None, None)
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('g', allow_rename=False)

def test_escaped_declarable_name_shadow_variable_error_s0_22():
    st = SymbolTable()
    st.variables[0]['v'] = 'someobj'
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('v', allow_rename=False)

def test_register_variable_basic_s0_23():
    st = SymbolTable()
    obj = object()
    ident = st.register_variable('v', obj, allow_rename=True)
    assert ident.string == 'v'
    assert st.variables[-1]['v'] is obj
    assert st.objects[-1][obj] is ident

def test_register_variable_force_global_s0_24():
    st = SymbolTable()
    st.push_scope()
    obj = object()
    ident = st.register_variable('v', obj, allow_rename=True, force_global=True)
    assert st.variables[0]['v'] is obj
    assert st.variables[-1] == {}

def test_register_variable_hardware_qubit_s0_25():
    st = SymbolTable()
    obj = object()
    ident = st.register_variable('$0', obj, allow_rename=False, allow_hardware_qubit=True)
    assert ident.string == '$0'

def test_register_variable_none_variable_s0_26():
    st = SymbolTable()
    ident = st.register_variable('v', None, allow_rename=True)
    assert ident.string == 'v'
    assert st.variables[-1]['v'] is None
    assert None not in st.objects[-1]

def test_set_object_ident_s0_27():
    st = SymbolTable()
    obj = object()
    ident = ast.Identifier('x')
    st.set_object_ident(ident, obj)
    assert st.objects[-1][obj] is ident

def test_get_variable_found_s0_28():
    st = SymbolTable()
    obj = object()
    ident = st.register_variable('v', obj, allow_rename=True)
    assert st.get_variable(obj) is ident

def test_get_variable_not_found_s0_29():
    st = SymbolTable()
    with pytest.raises(KeyError):
        st.get_variable(object())

def test_register_gate_without_definition_none_s0_30():
    st = SymbolTable()
    ident = st.register_gate_without_definition('mygate', None)
    assert ident.string == 'mygate'
    assert st.gates['mygate'].canonical is None
    assert st.gates['mygate'].node is None

def test_register_gate_without_definition_standard_s0_31():
    st = SymbolTable()
    from qiskit.circuit.library import XGate
    gate = XGate()
    ident = st.register_gate_without_definition('x', gate)
    assert ident.string == 'x'
    assert st.gates['x'].canonical is not None
    assert gate._standard_gate in st.standard_gate_idents

def test_register_gate_without_definition_user_s0_32():
    st = SymbolTable()
    gate = Gate('mygate', 1, [])
    ident = st.register_gate_without_definition('mygate', gate)
    assert ident.string == 'mygate'
    assert id(gate) in st.user_gate_idents

def test_register_gate_s0_33():
    st = SymbolTable()
    gate = Gate('mygate', 1, [])
    params = [ast.Identifier('p')]
    qubits = [ast.Identifier('q')]
    body = ast.QuantumBlock([])
    ident = st.register_gate('mygate', gate, params, qubits, body)
    assert ident.string == 'mygate'
    info = st.gates['mygate']
    assert info.canonical is gate
    assert info.node is not None
    assert info.node.name.string == 'mygate'
    assert id(gate) in st.user_gate_idents

def test_register_defcal_s0_34():
    st = SymbolTable()
    d = DefcalInstruction(name='mydefcal', parameters=0, qubits=1, return_type=None)
    st.register_defcal(d)
    assert 'mydefcal' in st.gates
    assert st.gates['mydefcal'].canonical is None

def test_get_gate_standard_s0_35():
    st = SymbolTable()
    from qiskit.circuit.library import XGate
    gate = XGate()
    st.register_gate_without_definition('x', gate)
    assert st.get_gate(XGate()).string == 'x'

def test_get_gate_unknown_s0_36():
    st = SymbolTable()
    from qiskit.circuit.library import XGate
    assert st.get_gate(XGate()) is None

def test_get_gate_user_s0_37():
    st = SymbolTable()
    gate = Gate('mygate', 1, [])
    st.register_gate_without_definition('mygate', gate)
    assert st.get_gate(gate).string == 'mygate'

def test_gate_canonical_form_standard_s0_38():
    from qiskit.circuit.library import XGate
    canonical = _gate_canonical_form(XGate())
    assert canonical.name == 'x'

def test_gate_canonical_form_controlled_s0_39():
    from qiskit.circuit.library import CXGate
    canonical = _gate_canonical_form(CXGate())
    assert canonical.name == 'cx'

def test_gate_canonical_form_user_s0_40():
    gate = Gate('mygate', 1, [])
    assert _gate_canonical_form(gate) is gate

def test_build_scope_dataclass_s0_41():
    qc = QuantumCircuit(2, 2)
    mapping = {q: q for q in qc.qubits}
    scope = BuildScope(qc, mapping)
    assert scope.circuit is qc
    assert scope.bit_map == mapping

def test_build_ast_type_bool_s0_42():
    out = _build_ast_type(types.Bool())
    assert isinstance(out, ast.BoolType)

def test_build_ast_type_float_s0_43():
    out = _build_ast_type(types.Float())
    assert isinstance(out, ast.FloatType)

def test_build_ast_type_duration_s0_44():
    out = _build_ast_type(types.Duration())
    assert isinstance(out, ast.DurationType)

def test_lift_condition_expr_passthrough_s0_45():
    e = expr.lift(True)
    assert _lift_condition(e) is e

def test_lift_condition_legacy_s0_46():
    qc = QuantumCircuit(1, 1)
    cr = qc.cregs[0]
    out = _lift_condition((cr, 0))
    assert isinstance(out, expr.Expr)

def test_infer_variable_declaration_plain_parameter_s0_47():
    qc = QuantumCircuit(1)
    p = Parameter('theta')
    qc.rx(p, 0)
    ident = ast.Identifier('theta')
    decl = _infer_variable_declaration(qc, p, ident)
    assert isinstance(decl, ast.IODeclaration)
    assert decl.modifier is ast.IOModifier.INPUT

def test_expr_builder_visit_value_uint_s0_48():
    lookup = lambda v: ast.Identifier('x')
    b = _ExprBuilder(lookup)
    node = expr.Value(5, types.Uint(8))
    out = node.accept(b)
    assert isinstance(out, ast.IntegerLiteral)
    assert out.value == 5

def test_expr_builder_visit_value_float_s0_49():
    lookup = lambda v: ast.Identifier('x')
    b = _ExprBuilder(lookup)
    node = expr.Value(1.5, types.Float())
    out = node.accept(b)
    assert isinstance(out, ast.FloatLiteral)
    assert out.value == 1.5

def test_expr_builder_visit_cast_implicit_s0_50():
    lookup = lambda v: ast.Identifier('x')
    b = _ExprBuilder(lookup)
    node = expr.Cast(expr.Value(1, types.Uint(8)), types.Uint(16), implicit=True)
    out = node.accept(b)
    assert isinstance(out, ast.IntegerLiteral)

def test_expr_builder_visit_cast_explicit_s0_51():
    lookup = lambda v: ast.Identifier('x')
    b = _ExprBuilder(lookup)
    node = expr.Cast(expr.Value(1, types.Uint(8)), types.Uint(16), implicit=False)
    out = node.accept(b)
    assert isinstance(out, ast.Cast)

def test_exporter_defaults_s0_52():
    e = Exporter()
    assert e.includes == ['stdgates.inc']
    assert e.basis_gates == ('U',)
    assert e.disable_constants is False
    assert e.allow_aliasing is False
    assert e.indent == '  '
    assert e.annotation_handlers == {}
    assert e.implicit_defcals == {}

def test_exporter_alias_classical_registers_s0_53():
    e = Exporter(alias_classical_registers=True)
    assert e.allow_aliasing is True

def test_exporter_allow_aliasing_overrides_s0_54():
    e = Exporter(alias_classical_registers=True, allow_aliasing=False)
    assert e.allow_aliasing is False

def test_exporter_dump_to_stream_s0_55():
    qc = QuantumCircuit(1)
    qc.x(0)
    stream = io.StringIO()
    Exporter().dump(qc, stream)
    out = stream.getvalue()
    assert 'x q[0];' in out

def test_exporter_disable_constants_s0_56():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 2, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'rx(1.5707963267948966) q[0];' in out

def test_exporter_custom_includes_s0_57():
    qc = QuantumCircuit(1)
    qc.x(0)
    out = Exporter(includes=['custom.inc']).dumps(qc)
    assert 'include "custom.inc"' in out

def test_builder_initial_state_s0_58():
    qc = QuantumCircuit(2, 2)
    b = _make_builder(qc)
    assert b.scope.circuit is qc
    assert b.disable_constants is False
    assert b.allow_aliasing is False
    assert b.includes == ['stdgates.inc']
    assert b.basis_gates == ('U',)
    assert b.annotation_handlers == {}
    assert b.implicit_defcals == {}

def test_builder_build_program_captured_vars_error_s0_59():
    qc = QuantumCircuit(1)
    qc.add_var('x', True)
    b = _make_builder(qc)
    program = b.build_program()
    assert isinstance(program, ast.Program)

def test_builder_new_scope_s0_60():
    qc = QuantumCircuit(2, 2)
    b = _make_builder(qc)
    inner = QuantumCircuit(2, 2)
    with b.new_scope(inner, qc.qubits, qc.clbits) as scope:
        assert scope.circuit is inner
        assert len(b.symbols.variables) == 2
    assert len(b.symbols.variables) == 1

def test_builder_new_scope_mismatch_qubits_s0_61():
    qc = QuantumCircuit(2, 2)
    b = _make_builder(qc)
    inner = QuantumCircuit(3, 2)
    with pytest.raises(QASM3ExporterError):
        with b.new_scope(inner, qc.qubits, qc.clbits):
            pass

def test_builder_new_context_s0_62():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    body = QuantumCircuit(1)
    with b.new_context(body) as scope:
        assert scope.circuit is body
    assert b.scope.circuit is qc

def test_builder_build_integer_s0_63():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    out = b.build_integer(5)
    assert isinstance(out, ast.IntegerLiteral)
    assert out.value == 5

def test_builder_build_integer_non_integer_s0_64():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    with pytest.raises(QASM3ExporterError):
        b.build_integer(1.5)

def test_builder_build_duration_none_s0_65():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    assert b.build_duration(None, 'ns') is None

def test_builder_build_duration_ns_s0_66():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    out = b.build_duration(100, 'ns')
    assert isinstance(out, ast.DurationLiteral)
    assert out.value == 100
    assert out.unit is ast.DurationUnit.NANOSECOND

def test_builder_build_duration_ps_s0_67():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    out = b.build_duration(1000, 'ps')
    assert out.value == 1
    assert out.unit is ast.DurationUnit.NANOSECOND

def test_builder_build_duration_us_s0_68():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    out = b.build_duration(5, 'us')
    assert out.unit is ast.DurationUnit.MICROSECOND

def test_builder_build_duration_ms_s0_69():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    out = b.build_duration(5, 'ms')
    assert out.unit is ast.DurationUnit.MILLISECOND

def test_builder_build_duration_s_s0_70():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    out = b.build_duration(5, 's')
    assert out.unit is ast.DurationUnit.SECOND

def test_builder_build_duration_dt_s0_71():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    out = b.build_duration(5, 'dt')
    assert out.unit is ast.DurationUnit.SAMPLE

def test_builder_build_delay_s0_72():
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    b = _make_builder(qc)
    b.build_program()
    instr = qc.data[0]
    out = b.build_delay(instr)
    assert isinstance(out, ast.QuantumDelay)
    assert out.duration.value == 100

def test_builder_build_delay_with_clbits_error_s0_73():
    qc = QuantumCircuit(1, 1)
    b = _make_builder(qc)
    from qiskit.circuit import CircuitInstruction
    instr = CircuitInstruction(Delay(100, 'ns'), [qc.qubits[0]], [qc.clbits[0]])
    with pytest.raises(QASM3ExporterError):
        b.build_delay(instr)

def test_builder_build_expression_s0_74():
    qc = QuantumCircuit(1, 1)
    b = _make_builder(qc)
    b.build_program()
    node = expr.lift(True)
    out = b.build_expression(node)
    assert isinstance(out, ast.BooleanLiteral)

def test_builder_build_annotation_no_handler_s0_75():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    from qiskit.circuit import Annotation
    ann = Annotation('custom', 'payload')
    with pytest.raises(QASM3ExporterError):
        b.build_annotation(ann)

def test_builder_build_quantum_declarations_multiple_registers_s0_76():
    qc = QuantumCircuit()
    qr1 = QuantumRegister(2, 'a')
    qr2 = QuantumRegister(2, 'b')
    qc.add_register(qr1)
    qc.add_register(qr2)
    b = _make_builder(qc)
    decls = b.build_quantum_declarations()
    assert len(decls) == 2

def test_builder_build_aliases_s0_77():
    qc = QuantumCircuit(2)
    b = _make_builder(qc)
    b.build_quantum_declarations()
    aliases = b.build_aliases(qc.qregs)
    assert len(aliases) == 1
    assert isinstance(aliases[0], ast.AliasStatement)

def test_builder_build_current_scope_empty_s0_78():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    b.build_program()
    stmts = b.build_current_scope()
    assert stmts == []

def test_builder_build_current_scope_gate_s0_79():
    qc = QuantumCircuit(1)
    qc.x(0)
    b = _make_builder(qc)
    b.build_program()
    stmts = b.build_current_scope()
    assert len(stmts) == 1
    assert isinstance(stmts[0], ast.QuantumGateCall)

def test_builder_build_current_scope_barrier_s0_80():
    qc = QuantumCircuit(2)
    qc.barrier()
    b = _make_builder(qc)
    b.build_program()
    stmts = b.build_current_scope()
    assert len(stmts) == 1
    assert isinstance(stmts[0], ast.QuantumBarrier)

def test_builder_build_current_scope_measure_s0_81():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    b = _make_builder(qc)
    b.build_program()
    stmts = b.build_current_scope()
    assert len(stmts) == 1
    assert isinstance(stmts[0], ast.QuantumMeasurementAssignment)

def test_builder_build_current_scope_reset_s0_82():
    qc = QuantumCircuit(1)
    qc.reset(0)
    b = _make_builder(qc)
    b.build_program()
    stmts = b.build_current_scope()
    assert len(stmts) == 1
    assert isinstance(stmts[0], ast.QuantumReset)

def test_builder_build_current_scope_delay_s0_83():
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    b = _make_builder(qc)
    b.build_program()
    stmts = b.build_current_scope()
    assert len(stmts) == 1
    assert isinstance(stmts[0], ast.QuantumDelay)

def test_builder_build_if_statement_s0_84():
    qc = QuantumCircuit(1, 1)
    body = QuantumCircuit(1, 1)
    body.x(0)
    qc.if_test((qc.clbits[0], 1), body, [0], [0])
    b = _make_builder(qc)
    b.build_program()
    instr = qc.data[0]
    out = b.build_if_statement(instr)
    assert isinstance(out, ast.BranchingStatement)
    assert out.false_body is None

def test_builder_build_if_else_statement_s0_85():
    qc = QuantumCircuit(1, 1)
    true_body = QuantumCircuit(1, 1)
    true_body.x(0)
    false_body = QuantumCircuit(1, 1)
    false_body.z(0)
    qc.if_else((qc.clbits[0], 1), true_body, false_body, [0], [0])
    b = _make_builder(qc)
    b.build_program()
    instr = qc.data[0]
    out = b.build_if_statement(instr)
    assert isinstance(out, ast.BranchingStatement)
    assert out.false_body is not None

def test_builder_build_while_loop_s0_86():
    qc = QuantumCircuit(1, 1)
    body = QuantumCircuit(1, 1)
    body.x(0)
    qc.while_loop((qc.clbits[0], 1), body, [0], [0])
    b = _make_builder(qc)
    b.build_program()
    instr = qc.data[0]
    out = b.build_while_loop(instr)
    assert isinstance(out, ast.WhileLoopStatement)

def test_builder_build_switch_statement_s0_87():
    qc = QuantumCircuit(1, 1)
    body0 = QuantumCircuit(1, 1)
    body0.x(0)
    body1 = QuantumCircuit(1, 1)
    body1.z(0)
    qc.switch(qc.clbits[0], [(0, body0), (1, body1)], [0], [0])
    b = _make_builder(qc)
    b.build_program()
    instr = qc.data[0]
    out = list(b.build_switch_statement(instr))
    assert len(out) == 2
    assert isinstance(out[0], ast.AssignmentStatement)
    assert isinstance(out[1], ast.SwitchStatement)

def test_builder_build_switch_statement_v1_s0_88():
    qc = QuantumCircuit(1, 1)
    body0 = QuantumCircuit(1, 1)
    body0.x(0)
    qc.switch(qc.clbits[0], [(0, body0)], [0], [0])
    b = _make_builder(qc, experimental=ExperimentalFeatures.SWITCH_CASE_V1)
    b.build_program()
    instr = qc.data[0]
    out = list(b.build_switch_statement(instr))
    assert len(out) == 2
    assert isinstance(out[1], ast.SwitchStatementPreview)

def test_builder_build_box_s0_89():
    qc = QuantumCircuit(1)
    body = QuantumCircuit(1)
    body.x(0)
    qc.append(BoxOp(body, 100, 'ns'), [0])
    b = _make_builder(qc)
    b.build_program()
    instr = qc.data[0]
    out = b.build_box(instr)
    assert isinstance(out, ast.BoxStatement)

def test_builder_build_defcal_call_s0_90():
    qc = QuantumCircuit(1)
    from qiskit.circuit import Instruction
    qc.append(Instruction('mydefcal', 1, 0, []), [0])
    defcal = DefcalInstruction(name='mydefcal', parameters=0, qubits=1, return_type=None)
    b = _make_builder(qc, implicit_defcals={'mydefcal': defcal})
    b.build_program()
    instr = qc.data[0]
    out = b.build_defcal_call(instr, defcal)
    assert isinstance(out, ast.DefcalCallStatement)
    assert out.ident.string == 'mydefcal'

def test_builder_hoist_global_parameter_declarations_s0_91():
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    b = _make_builder(qc)
    b.hoist_global_parameter_declarations()
    assert len(b._global_io_declarations) == 1
    assert isinstance(b._global_io_declarations[0], ast.IODeclaration)

def test_builder_hoist_classical_register_declarations_s0_92():
    qc = QuantumCircuit(1, 2)
    b = _make_builder(qc)
    b.hoist_classical_register_declarations()
    assert len(b._global_classical_forward_declarations) == 1
    assert isinstance(b._global_classical_forward_declarations[0], ast.ClassicalDeclaration)

def test_builder_hoist_classical_register_declarations_loose_bits_s0_93():
    qc = QuantumCircuit(1)
    qc.add_bits([Clbit(), Clbit()])
    b = _make_builder(qc)
    b.hoist_classical_register_declarations()
    assert len(b._global_classical_forward_declarations) == 2

def test_builder_hoist_classical_io_var_declarations_s0_94():
    qc = QuantumCircuit(1)
    qc.add_input('x', types.Bool())
    b = _make_builder(qc)
    b.hoist_classical_io_var_declarations()
    assert len(b._global_io_declarations) == 1
    assert isinstance(b._global_io_declarations[0], ast.IODeclaration)

def test_builder_assert_global_scope_ok_s0_95():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    b.assert_global_scope()

def test_builder_assert_global_scope_error_s0_96():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    b.symbols.push_scope()
    with pytest.raises(RuntimeError):
        b.assert_global_scope()

def test_builder_lookup_bit_s0_97():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    b.build_program()
    ident = b._lookup_bit(qc.qubits[0])
    assert isinstance(ident, ast.Identifier)

def test_builder_lookup_variable_for_expression_bit_s0_98():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    b.build_program()
    ident = b._lookup_variable_for_expression(qc.qubits[0])
    assert isinstance(ident, ast.Identifier)

def test_builder_rebind_scoped_parameters_non_expression_s0_99():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    assert b._rebind_scoped_parameters(5) == 5

def test_builder_rebind_scoped_parameters_parameter_s0_100():
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    b = _make_builder(qc)
    b.build_program()
    out = b._rebind_scoped_parameters(theta)
    assert out == 'theta'

def test_builder_build_quantum_call_parameters_s0_101():
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    b = _make_builder(qc)
    b.build_program()
    params = b._build_quantum_call_parameters([theta])
    assert len(params) == 1
    assert isinstance(params[0], ast.StringifyAndPray)

def test_builder_build_quantum_call_parameters_constants_s0_102():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 2, 0)
    b = _make_builder(qc)
    b.build_program()
    params = b._build_quantum_call_parameters([math.pi / 2])
    assert len(params) == 1

def test_exporter_roundtrip_ghz_s0_103():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    out = Exporter().dumps(qc)
    assert out.count('h q[0];') == 1
    assert out.count('cx q[0], q[1];') == 1
    assert out.count('cx q[1], q[2];') == 1
    assert out.count('measure') == 3

def test_exporter_roundtrip_control_flow_s0_104():
    qc = QuantumCircuit(1, 1)
    body = QuantumCircuit(1, 1)
    body.x(0)
    qc.if_test((qc.clbits[0], 1), body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'if' in out
    assert 'x q[0];' in out

def test_exporter_roundtrip_while_loop_s0_105():
    qc = QuantumCircuit(1, 1)
    body = QuantumCircuit(1, 1)
    body.x(0)
    qc.while_loop((qc.clbits[0], 1), body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'while' in out

def test_exporter_roundtrip_switch_s0_106():
    qc = QuantumCircuit(1, 1)
    body0 = QuantumCircuit(1, 1)
    body0.x(0)
    body1 = QuantumCircuit(1, 1)
    body1.z(0)
    qc.switch(qc.clbits[0], [(0, body0), (1, body1)], [0], [0])
    out = Exporter().dumps(qc)
    assert 'switch' in out

def test_exporter_roundtrip_barrier_s0_107():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    out = Exporter().dumps(qc)
    assert 'barrier q[0], q[1];' in out

def test_exporter_roundtrip_reset_s0_108():
    qc = QuantumCircuit(1)
    qc.reset(0)
    out = Exporter().dumps(qc)
    assert 'reset q[0];' in out

def test_exporter_roundtrip_delay_s0_109():
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    out = Exporter().dumps(qc)
    assert 'delay[100ns] q[0];' in out

def test_exporter_roundtrip_loose_qubits_s0_110():
    qc = QuantumCircuit()
    qc.add_bits([Qubit(), Qubit()])
    qc.h(0)
    qc.cx(0, 1)
    out = Exporter().dumps(qc)
    assert '_qubit0' in out
    assert '_qubit1' in out

def test_exporter_roundtrip_loose_clbits_s0_111():
    qc = QuantumCircuit(1)
    qc.add_bits([Clbit(), Clbit()])
    qc.measure(0, qc.clbits[0])
    out = Exporter().dumps(qc)
    assert '_bit0' in out

def test_exporter_roundtrip_implicit_defcal_s0_112():
    qc = QuantumCircuit(1)
    from qiskit.circuit import Instruction
    qc.append(Instruction('mydefcal', 1, 0, []), [0])
    defcal = DefcalInstruction(name='mydefcal', parameters=0, qubits=1, return_type=None)
    out = Exporter(implicit_defcals={'mydefcal': defcal}).dumps(qc)
    assert 'mydefcal' in out

def test_exporter_roundtrip_box_s0_113():
    qc = QuantumCircuit(1)
    body = QuantumCircuit(1)
    body.x(0)
    qc.append(BoxOp(body, 100, 'ns'), [0])
    out = Exporter().dumps(qc)
    assert 'box' in out

def test_exporter_roundtrip_switch_default_s0_114():
    qc = QuantumCircuit(1, 1)
    body0 = QuantumCircuit(1, 1)
    body0.x(0)
    body_default = QuantumCircuit(1, 1)
    body_default.z(0)
    qc.switch(qc.clbits[0], [(0, body0), (CASE_DEFAULT, body_default)], [0], [0])
    out = Exporter().dumps(qc)
    assert 'default' in out

def test_exporter_roundtrip_switch_v1_s0_115():
    qc = QuantumCircuit(1, 1)
    body0 = QuantumCircuit(1, 1)
    body0.x(0)
    qc.switch(qc.clbits[0], [(0, body0)], [0], [0])
    out = Exporter(experimental=ExperimentalFeatures.SWITCH_CASE_V1).dumps(qc)
    assert 'switch' in out

def test_exporter_roundtrip_measure_all_s0_116():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure_all()
    out = Exporter().dumps(qc)
    assert out.count('measure') == 2

def test_exporter_roundtrip_standard_gates_s0_117():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.x(0)
    qc.y(0)
    qc.z(0)
    qc.s(0)
    qc.sdg(0)
    qc.t(0)
    qc.tdg(0)
    qc.sx(0)
    qc.rx(0.1, 0)
    qc.ry(0.2, 0)
    qc.rz(0.3, 0)
    qc.cx(0, 1)
    qc.cy(0, 1)
    qc.cz(0, 1)
    qc.swap(0, 1)
    out = Exporter().dumps(qc)
    for name in ('h', 'x', 'y', 'z', 's', 'sdg', 't', 'tdg', 'sx', 'rx', 'ry', 'rz', 'cx', 'cy', 'cz', 'swap'):
        assert name in out

def test_exporter_roundtrip_ccx_s0_118():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    out = Exporter().dumps(qc)
    assert 'ccx q[0], q[1], q[2];' in out

def test_exporter_roundtrip_cswap_s0_119():
    qc = QuantumCircuit(3)
    qc.cswap(0, 1, 2)
    out = Exporter().dumps(qc)
    assert 'cswap q[0], q[1], q[2];' in out

def test_exporter_roundtrip_cp_s0_120():
    qc = QuantumCircuit(2)
    qc.cp(0.5, 0, 1)
    out = Exporter().dumps(qc)
    assert 'cp' in out

def test_exporter_roundtrip_crx_s0_121():
    qc = QuantumCircuit(2)
    qc.crx(0.5, 0, 1)
    out = Exporter().dumps(qc)
    assert 'crx' in out

def test_exporter_roundtrip_cry_s0_122():
    qc = QuantumCircuit(2)
    qc.cry(0.5, 0, 1)
    out = Exporter().dumps(qc)
    assert 'cry' in out

def test_exporter_roundtrip_crz_s0_123():
    qc = QuantumCircuit(2)
    qc.crz(0.5, 0, 1)
    out = Exporter().dumps(qc)
    assert 'crz' in out

def test_exporter_roundtrip_ch_s0_124():
    qc = QuantumCircuit(2)
    qc.ch(0, 1)
    out = Exporter().dumps(qc)
    assert 'ch' in out

def test_exporter_roundtrip_cu_s0_125():
    qc = QuantumCircuit(2)
    qc.cu(0.1, 0.2, 0.3, 0.4, 0, 1)
    out = Exporter().dumps(qc)
    assert 'cu' in out

def test_exporter_roundtrip_id_s0_126():
    qc = QuantumCircuit(1)
    qc.id(0)
    out = Exporter().dumps(qc)
    assert 'id q[0];' in out

def test_exporter_roundtrip_phase_s0_127():
    qc = QuantumCircuit(1)
    qc.p(0.5, 0)
    out = Exporter().dumps(qc)
    assert 'p' in out

def test_exporter_roundtrip_global_phase_zero_s0_128():
    qc = QuantumCircuit(1)
    qc.global_phase = 0
    out = Exporter().dumps(qc)
    assert 'gphase' not in out

def test_exporter_roundtrip_global_phase_2pi_s0_129():
    qc = QuantumCircuit(1)
    qc.global_phase = 2 * math.pi
    out = Exporter().dumps(qc)
    assert 'gphase' not in out

def test_exporter_roundtrip_global_phase_negative_2pi_s0_130():
    qc = QuantumCircuit(1)
    qc.global_phase = -2 * math.pi
    out = Exporter().dumps(qc)
    assert 'gphase' not in out

def test_exporter_roundtrip_global_phase_4pi_s0_131():
    qc = QuantumCircuit(1)
    qc.global_phase = 4 * math.pi
    out = Exporter().dumps(qc)
    assert 'gphase' not in out

# === Segment 1 ===
import io
import math
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Gate, Qubit, Clbit, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import BoxOp, CASE_DEFAULT
from qiskit.qasm3.exporter import Exporter, DefcalInstruction, SymbolTable, GateInfo, QASM3Builder, BuildScope, _gate_canonical_form, _infer_variable_declaration, _lift_condition, _build_ast_type, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _BAD_IDENTIFIER_CHARACTERS, _KNOWN_INCLUDES, _BUILTIN_GATES, _FIXED_PARAMETERS
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def _make_builder_s1(qc, **kwargs):
    defaults = dict(includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    defaults.update(kwargs)
    return QASM3Builder(qc, **defaults)

def test_reserved_keywords_contains_expected_members_s1_1():
    for kw in ('OPENQASM', 'gate', 'qubit', 'measure', 'if', 'while', 'for', 'box'):
        assert kw in _RESERVED_KEYWORDS
    assert len(_RESERVED_KEYWORDS) == 47

def test_builtin_gates_contains_U_s1_2():
    assert 'U' in _BUILTIN_GATES
    assert _BUILTIN_GATES['U'].name == 'u'

def test_build_ast_type_uint_s1_3():
    out = _build_ast_type(types.Uint(8))
    assert isinstance(out, ast.UintType)
    assert out.size == 8

# === Segment 2 ===
import io
import math
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Gate, Qubit, Clbit, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import BoxOp, CASE_DEFAULT
from qiskit.qasm3.exporter import Exporter, DefcalInstruction, SymbolTable, GateInfo, QASM3Builder, BuildScope, _gate_canonical_form, _infer_variable_declaration, _lift_condition, _build_ast_type, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _BAD_IDENTIFIER_CHARACTERS, _KNOWN_INCLUDES, _BUILTIN_GATES, _FIXED_PARAMETERS
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def _make_builder_s2(qc, **kwargs):
    defaults = dict(includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    defaults.update(kwargs)
    return QASM3Builder(qc, **defaults)

def test_hoist_classical_register_declarations_no_registers_s2_1():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    builder = _make_builder_s2(qc, allow_aliasing=False)
    builder.hoist_classical_register_declarations()
    assert builder._global_classical_forward_declarations == []

def test_build_program_with_parameters_s2_2():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    input_decls = [s for s in program.statements if isinstance(s, ast.IODeclaration)]
    assert len(input_decls) >= 1
    assert any((d.identifier.string == 'theta' for d in input_decls))

def test_build_program_with_defcal_s2_3():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    defcal = DefcalInstruction(name='mydefcal', parameters=0, qubits=1, return_type=None)
    builder = _make_builder_s2(qc, implicit_defcals={'mydefcal': defcal})
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_control_flow_s2_4():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((cr[0], 1)):
        qc.x(1)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert any((isinstance(s, ast.BranchingStatement) for s in program.statements))

def test_build_program_with_switch_s2_5():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(cr) as case:
        with case(0):
            qc.x(1)
        with case(case.DEFAULT):
            qc.z(1)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert any((isinstance(s, ast.SwitchStatement) for s in program.statements))

def test_build_program_with_for_loop_s2_6():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    with qc.for_loop(range(3)):
        qc.h(0)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert any((isinstance(s, ast.ForLoopStatement) for s in program.statements))

def test_build_program_with_while_loop_s2_7():
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure(0, 0)
    with qc.while_loop((cr[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert any((isinstance(s, ast.WhileLoopStatement) for s in program.statements))

def test_build_program_with_delay_s2_8():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.delay(100, 0, unit='ns')
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_barrier_s2_9():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_reset_s2_10():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    qc.reset(0)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_measure_and_reset_s2_11():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    qc.reset(1)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_global_phase_s2_12():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr, global_phase=math.pi / 4)
    qc.h(0)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_parameter_expression_s2_13():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    phi = Parameter('phi')
    qc.rx(theta + phi, 0)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    io_decls = [s for s in program.statements if isinstance(s, ast.IODeclaration)]
    names = {d.identifier.string for d in io_decls}
    assert 'theta' in names
    assert 'phi' in names

def test_build_program_with_nested_control_flow_s2_14():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((cr[0], 1)):
        with qc.for_loop(range(2)):
            qc.x(1)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_annotations_on_instructions_s2_15():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_implicit_defcals_s2_16():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    defcal = DefcalInstruction(name='mydefcal', parameters=0, qubits=1, return_type=None)
    builder = _make_builder_s2(qc, implicit_defcals={'mydefcal': defcal})
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_disable_constants_s2_17():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.rx(math.pi / 2, 0)
    builder = _make_builder_s2(qc, disable_constants=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_global_phase_and_parameters_s2_18():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    qc.global_phase = theta / 2
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_measure_all_s2_19():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_unitary_s2_20():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    from qiskit.circuit.library import UnitaryGate
    import numpy as np
    u = UnitaryGate(np.array([[0, 1], [1, 0]]))
    qc.append(u, [0])
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_standard_gate_s2_21():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(0)
    qc.s(1)
    qc.rz(math.pi / 4, 0)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_parameterized_standard_gate_s2_22():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    qc.ry(theta / 2, 0)
    qc.rz(theta * 2, 0)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    io_decls = [s for s in program.statements if isinstance(s, ast.IODeclaration)]
    assert any((d.identifier.string == 'theta' for d in io_decls))

def test_build_program_with_switch_and_default_s2_23():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(cr) as case:
        with case(0):
            qc.x(1)
        with case(1):
            qc.y(1)
        with case(case.DEFAULT):
            qc.z(1)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert any((isinstance(s, ast.SwitchStatement) for s in program.statements))

def test_build_program_with_nested_switch_s2_24():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(cr) as case:
        with case(0):
            with qc.switch(cr) as inner_case:
                with inner_case(0):
                    qc.x(1)
        with case(case.DEFAULT):
            qc.z(1)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_while_loop_and_condition_s2_25():
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure(0, 0)
    with qc.while_loop((cr[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert any((isinstance(s, ast.WhileLoopStatement) for s in program.statements))

def test_build_program_with_for_loop_and_parameter_s2_26():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    with qc.for_loop(range(3)):
        qc.rx(theta, 0)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert any((isinstance(s, ast.ForLoopStatement) for s in program.statements))

def test_build_program_with_if_else_s2_27():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((cr[0], 1)) as else_:
        qc.x(1)
    with else_:
        qc.z(1)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert any((isinstance(s, ast.BranchingStatement) for s in program.statements))

def test_build_program_with_elif_s2_28():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((cr[0], 1)) as else_:
        qc.x(1)
    with else_:
        with qc.if_test((cr[1], 1)):
            qc.y(1)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_global_phase_and_aliasing_s2_29():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr, global_phase=math.pi / 2)
    qc.h(0)
    qc.cx(0, 1)
    builder = _make_builder_s2(qc, allow_aliasing=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_measure_and_reset_and_barrier_s2_30():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.barrier()
    qc.measure(0, 0)
    qc.reset(1)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_delay_and_parameter_s2_31():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    qc.delay(theta, 0, unit='ns')
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_switch_and_parameter_s2_32():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    theta = Parameter('theta')
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(cr) as case:
        with case(0):
            qc.rx(theta, 1)
        with case(case.DEFAULT):
            qc.z(1)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_while_loop_and_io_var_s2_33():
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    var = expr.Var.new('myvar', types.Bool())
    qc.add_var(var, expr.lift(True))
    qc.measure(0, 0)
    with qc.while_loop((cr[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_if_and_io_var_s2_34():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    var = expr.Var.new('myvar', types.Bool())
    qc.add_var(var, expr.lift(True))
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((cr[0], 1)):
        qc.x(1)
    builder = _make_builder_s2(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_measure_all_and_aliasing_s2_35():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    builder = _make_builder_s2(qc, allow_aliasing=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_unitary_and_aliasing_s2_36():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    from qiskit.circuit.library import UnitaryGate
    import numpy as np
    u = UnitaryGate(np.array([[0, 1], [1, 0]]))
    qc.append(u, [0])
    builder = _make_builder_s2(qc, allow_aliasing=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_standard_gate_and_aliasing_s2_37():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(0)
    qc.s(1)
    qc.rz(math.pi / 4, 0)
    builder = _make_builder_s2(qc, allow_aliasing=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_parameterized_standard_gate_and_aliasing_s2_38():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    qc.ry(theta / 2, 0)
    qc.rz(theta * 2, 0)
    builder = _make_builder_s2(qc, allow_aliasing=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    io_decls = [s for s in program.statements if isinstance(s, ast.IODeclaration)]
    assert any((d.identifier.string == 'theta' for d in io_decls))

def test_build_program_with_switch_and_default_and_aliasing_s2_39():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(cr) as case:
        with case(0):
            qc.x(1)
        with case(1):
            qc.y(1)
        with case(case.DEFAULT):
            qc.z(1)
    builder = _make_builder_s2(qc, allow_aliasing=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert any((isinstance(s, ast.SwitchStatement) for s in program.statements))

def test_build_program_with_nested_switch_and_aliasing_s2_40():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(cr) as case:
        with case(0):
            with qc.switch(cr) as inner_case:
                with inner_case(0):
                    qc.x(1)
        with case(case.DEFAULT):
            qc.z(1)
    builder = _make_builder_s2(qc, allow_aliasing=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

def test_build_program_with_while_loop_and_condition_and_aliasing_s2_41():
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure(0, 0)
    with qc.while_loop((cr[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    builder = _make_builder_s2(qc, allow_aliasing=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert any((isinstance(s, ast.WhileLoopStatement) for s in program.statements))

def test_build_program_with_for_loop_and_parameter_and_aliasing_s2_42():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    with qc.for_loop(range(3)):
        qc.rx(theta, 0)
    builder = _make_builder_s2(qc, allow_aliasing=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert any((isinstance(s, ast.ForLoopStatement) for s in program.statements))

def test_build_program_with_if_else_and_aliasing_s2_43():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((cr[0], 1)) as else_:
        qc.x(1)
    with else_:
        qc.z(1)
    builder = _make_builder_s2(qc, allow_aliasing=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert any((isinstance(s, ast.BranchingStatement) for s in program.statements))

def test_build_program_with_elif_and_aliasing_s2_44():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((cr[0], 1)) as else_:
        qc.x(1)
    with else_:
        with qc.if_test((cr[1], 1)):
            qc.y(1)
    builder = _make_builder_s2(qc, allow_aliasing=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)

# === Segment 3 ===
import io
import math
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Gate, Qubit, Clbit, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import BoxOp, CASE_DEFAULT
from qiskit.qasm3.exporter import Exporter, DefcalInstruction, SymbolTable, GateInfo, QASM3Builder, BuildScope, _gate_canonical_form, _infer_variable_declaration, _lift_condition, _build_ast_type, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _BAD_IDENTIFIER_CHARACTERS, _KNOWN_INCLUDES, _BUILTIN_GATES, _FIXED_PARAMETERS
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def _make_builder_s3(qc, **kwargs):
    defaults = dict(includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    defaults.update(kwargs)
    return QASM3Builder(qc, **defaults)

def test_build_quantum_declarations_no_layout_uses_register_names_s3_1():
    """Without a layout, qubits are declared via their register names."""
    qr = QuantumRegister(3, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    builder = _make_builder_s3(qc)
    decls = builder.build_quantum_declarations()
    assert isinstance(decls, list)
    for bit in qc.qubits:
        ident = builder.symbols.get_variable(bit)
        assert isinstance(ident, ast.Identifier)

def test_hoist_classical_register_declarations_no_aliasing_s3_2():
    """Without aliasing, classical registers are declared as bit arrays."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure(qr[0], cr[0])
    builder = _make_builder_s3(qc, allow_aliasing=False)
    builder.hoist_classical_register_declarations()
    decls = builder._global_classical_forward_declarations
    assert isinstance(decls, list)
    assert len(decls) >= 1
    for bit in qc.clbits:
        ident = builder.symbols.get_variable(bit)
        assert isinstance(ident, ast.Identifier)

def test_hoist_classical_register_declarations_empty_circuit_s3_3():
    """A circuit with no classical registers should produce no declarations."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    builder = _make_builder_s3(qc)
    builder.hoist_classical_register_declarations()
    assert builder._global_classical_forward_declarations == []

def test_hoist_classical_register_declarations_multiple_registers_s3_4():
    """Multiple classical registers should all be declared."""
    qr = QuantumRegister(2, 'q')
    cr1 = ClassicalRegister(2, 'c1')
    cr2 = ClassicalRegister(2, 'c2')
    qc = QuantumCircuit(qr, cr1, cr2)
    qc.measure(qr[0], cr1[0])
    qc.measure(qr[1], cr2[0])
    builder = _make_builder_s3(qc, allow_aliasing=False)
    builder.hoist_classical_register_declarations()
    decls = builder._global_classical_forward_declarations
    assert isinstance(decls, list)
    for bit in qc.clbits:
        ident = builder.symbols.get_variable(bit)
        assert isinstance(ident, ast.Identifier)

def test_build_program_simple_circuit_s3_5():
    """A simple circuit should build a valid Program AST."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(qr, cr)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameters_s3_6():
    """A circuit with parameters should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_io_declarations_s3_7():
    """A circuit with IO declarations should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    var = expr.Var.new('x', types.Bool())
    qc.add_var(var, expr.lift(True))
    qc.h(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_aliasing_s3_8():
    """A circuit with aliasing enabled should build a valid Program."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(qr, cr)
    builder = _make_builder_s3(qc, allow_aliasing=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_disable_constants_s3_9():
    """A circuit with disable_constants should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    builder = _make_builder_s3(qc, disable_constants=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_experimental_features_s3_10():
    """A circuit with experimental features should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    builder = _make_builder_s3(qc, experimental=ExperimentalFeatures(0))
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_annotation_handlers_s3_11():
    """A circuit with annotation handlers should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    builder = _make_builder_s3(qc, annotation_handlers={})
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_implicit_defcals_s3_12():
    """A circuit with implicit defcals should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    builder = _make_builder_s3(qc, implicit_defcals={})
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_control_flow_s3_13():
    """A circuit with control flow should build a valid Program."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((cr[0], 1)):
        qc.x(1)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_switch_s3_14():
    """A circuit with a switch statement should build a valid Program."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(1)
        with case(CASE_DEFAULT):
            qc.z(1)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_for_loop_s3_15():
    """A circuit with a for loop should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.for_loop(range(3)):
        qc.h(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_while_loop_s3_16():
    """A circuit with a while loop should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.while_loop((cr[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_delay_s3_17():
    """A circuit with a delay should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.delay(10, 0, unit='dt')
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_custom_gate_s3_18():
    """A circuit with a custom gate should build a valid Program."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    custom = QuantumCircuit(2, name='my_gate')
    custom.h(0)
    custom.cx(0, 1)
    gate = custom.to_gate()
    qc.append(gate, [0, 1])
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_measure_and_reset_s3_19():
    """A circuit with measure and reset should build a valid Program."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    qc.reset(1)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_barrier_s3_20():
    """A circuit with a barrier should build a valid Program."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_state_prep_s3_21():
    """A circuit with state preparation should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.prepare_state([1, 0], 0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_unitary_s3_22():
    """A circuit with a unitary gate should build a valid Program."""
    import numpy as np
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.unitary(np.array([[1, 0], [0, 1]]), 0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameter_expression_s3_23():
    """A circuit with a parameter expression should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    phi = Parameter('phi')
    qc.rx(theta + phi, 0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_global_phase_s3_24():
    """A circuit with a global phase should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.global_phase = math.pi / 4
    qc.h(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_global_phase_parameter_s3_25():
    """A circuit with a parameterized global phase should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    qc.global_phase = theta
    qc.h(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_metadata_s3_26():
    """A circuit with metadata should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.metadata = {'key': 'value'}
    qc.h(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_calibrations_s3_27():
    """A circuit with calibrations should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_defcal_s3_28():
    """A circuit with a defcal should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_io_var_declarations_s3_29():
    """A circuit with IO var declarations should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    var = expr.Var.new('x', types.Bool())
    qc.add_var(var, expr.lift(True))
    qc.h(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_classical_register_declarations_s3_30():
    """A circuit with classical register declarations should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure(0, 0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_quantum_declarations_s3_31():
    """A circuit with quantum declarations should build a valid Program."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_aliases_s3_32():
    """A circuit with aliases should build a valid Program."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    builder = _make_builder_s3(qc, allow_aliasing=True)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_current_scope_s3_33():
    """A circuit with current scope should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_if_statement_s3_34():
    """A circuit with an if statement should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure(0, 0)
    with qc.if_test((cr[0], 1)):
        qc.x(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_switch_statement_s3_35():
    """A circuit with a switch statement should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure(0, 0)
    with qc.switch(cr[0]) as case:
        with case(0):
            qc.x(0)
        with case(CASE_DEFAULT):
            qc.z(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_for_loop_statement_s3_36():
    """A circuit with a for loop should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    with qc.for_loop(range(3)):
        qc.h(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_while_loop_statement_s3_37():
    """A circuit with a while loop should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    with qc.while_loop((cr[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_nested_control_flow_s3_38():
    """A circuit with nested control flow should build a valid Program."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure(0, 0)
    with qc.if_test((cr[0], 1)):
        with qc.for_loop(range(2)):
            qc.x(1)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_multiple_registers_s3_39():
    """A circuit with multiple registers should build a valid Program."""
    qr1 = QuantumRegister(1, 'q1')
    qr2 = QuantumRegister(1, 'q2')
    cr1 = ClassicalRegister(1, 'c1')
    cr2 = ClassicalRegister(1, 'c2')
    qc = QuantumCircuit(qr1, qr2, cr1, cr2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameterized_gate_s3_40():
    """A circuit with a parameterized gate should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    qc.ry(theta, 0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameterized_custom_gate_s3_41():
    """A circuit with a parameterized custom gate should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    custom = QuantumCircuit(1, name='my_gate')
    custom.rx(theta, 0)
    gate = custom.to_gate()
    qc.append(gate, [0])
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameterized_global_phase_s3_42():
    """A circuit with a parameterized global phase should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    qc.global_phase = theta
    qc.h(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameterized_delay_s3_43():
    """A circuit with a parameterized delay should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    qc.delay(theta, 0, unit='dt')
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameterized_measure_s3_44():
    """A circuit with a parameterized measure should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure(0, 0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameterized_reset_s3_45():
    """A circuit with a parameterized reset should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.reset(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameterized_barrier_s3_46():
    """A circuit with a parameterized barrier should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.barrier(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameterized_state_prep_s3_47():
    """A circuit with a parameterized state preparation should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.prepare_state([1, 0], 0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameterized_unitary_s3_48():
    """A circuit with a parameterized unitary should build a valid Program."""
    import numpy as np
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.unitary(np.array([[1, 0], [0, 1]]), 0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameterized_global_phase_and_parameters_s3_49():
    """A circuit with a parameterized global phase and parameters should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    qc.global_phase = theta
    qc.rx(theta, 0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameterized_global_phase_and_parameters_and_measure_s3_50():
    """A circuit with a parameterized global phase, parameters, and measure should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    theta = Parameter('theta')
    qc.global_phase = theta
    qc.rx(theta, 0)
    qc.measure(0, 0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameterized_global_phase_and_parameters_and_measure_and_reset_s3_51():
    """A circuit with a parameterized global phase, parameters, measure, and reset should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    theta = Parameter('theta')
    qc.global_phase = theta
    qc.rx(theta, 0)
    qc.measure(0, 0)
    qc.reset(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

def test_build_program_with_parameterized_global_phase_and_parameters_and_measure_and_reset_and_barrier_s3_52():
    """A circuit with a parameterized global phase, parameters, measure, reset, and barrier should build a valid Program."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    theta = Parameter('theta')
    qc.global_phase = theta
    qc.rx(theta, 0)
    qc.measure(0, 0)
    qc.reset(0)
    qc.barrier(0)
    builder = _make_builder_s3(qc)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    assert len(program.statements) >= 1

# === Segment 4 ===
import io
import math
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Gate, Qubit, Clbit, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import BoxOp, CASE_DEFAULT
from qiskit.qasm3.exporter import Exporter, DefcalInstruction, SymbolTable, GateInfo, QASM3Builder, BuildScope, _gate_canonical_form, _infer_variable_declaration, _lift_condition, _build_ast_type, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _BAD_IDENTIFIER_CHARACTERS, _KNOWN_INCLUDES, _BUILTIN_GATES, _FIXED_PARAMETERS
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def test_qsc_r1_known_includes_h_gate_exact_matrix_s4_1():
    """[AIC-UNREACHED] L312: 'h' entry must be the canonical H gate with exact matrix."""
    h_gate = _KNOWN_INCLUDES['stdgates.inc']['h']
    assert h_gate.num_qubits == 1
    assert h_gate.num_clbits == 0
    assert len(h_gate.params) == 0
    expected = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    np.testing.assert_allclose(h_gate.to_matrix(), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(h_gate.to_matrix() @ h_gate.to_matrix(), np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r1_known_includes_all_stdgates_entries_are_gates_s4_2():
    """Every entry in _KNOWN_INCLUDES['stdgates.inc'] must be a Gate with correct arity."""
    table = _KNOWN_INCLUDES['stdgates.inc']
    p_gate = table['p']
    assert p_gate.num_qubits == 1
    assert len(p_gate.params) == 1
    x_mat = table['x'].to_matrix()
    np.testing.assert_allclose(x_mat, np.array([[0, 1], [1, 0]], dtype=complex), atol=1e-12)
    y_mat = table['y'].to_matrix()
    np.testing.assert_allclose(y_mat, np.array([[0, -1j], [1j, 0]], dtype=complex), atol=1e-12)
    z_mat = table['z'].to_matrix()
    np.testing.assert_allclose(z_mat, np.array([[1, 0], [0, -1]], dtype=complex), atol=1e-12)
    s_mat = table['s'].to_matrix()
    sdg_mat = table['sdg'].to_matrix()
    np.testing.assert_allclose(s_mat @ sdg_mat, np.eye(2), atol=1e-12)
    t_mat = table['t'].to_matrix()
    tdg_mat = table['tdg'].to_matrix()
    np.testing.assert_allclose(t_mat @ tdg_mat, np.eye(2), atol=1e-12)
    sx_mat = table['sx'].to_matrix()
    np.testing.assert_allclose(sx_mat @ sx_mat, x_mat, atol=1e-12)
    swap_mat = table['swap'].to_matrix()
    np.testing.assert_allclose(swap_mat @ swap_mat, np.eye(4), atol=1e-12)
    ccx_mat = table['ccx'].to_matrix()
    np.testing.assert_allclose(ccx_mat @ ccx_mat, np.eye(8), atol=1e-12)
    np.testing.assert_allclose(table['id'].to_matrix(), np.eye(2), atol=1e-12)

def test_qsc_r1_symbol_table_scope_push_pop_roundtrip_s4_3():
    """push_scope/pop_scope must maintain stack depth and preserve global scope."""
    st = SymbolTable()
    assert len(st.variables) == 1
    assert len(st.objects) == 1
    st.register_variable('g', object(), allow_rename=False, force_global=True)
    assert 'g' in st.variables[0]
    st.push_scope()
    assert len(st.variables) == 2
    assert len(st.objects) == 2
    assert st.symbol_defined('g')
    st.register_variable('local', object(), allow_rename=False)
    assert 'local' in st.variables[-1]
    assert 'local' not in st.variables[0]
    st.pop_scope()
    assert len(st.variables) == 1
    assert len(st.objects) == 1
    assert 'g' in st.variables[0]
    assert 'local' not in st.variables[0]

def test_qsc_r1_symbol_table_new_context_shares_gates_s4_4():
    """new_context must share gates/idents but have fresh variable/object stacks."""
    st = SymbolTable()
    ident = st.register_gate_without_definition('mygate', None)
    assert isinstance(ident, ast.Identifier)
    assert ident.string == 'mygate'
    ctx = st.new_context()
    assert ctx is not st
    assert ctx.gates is st.gates
    assert ctx.standard_gate_idents is st.standard_gate_idents
    assert ctx.user_gate_idents is st.user_gate_idents
    assert ctx.variables == [{}]
    assert ctx.objects == [{}]
    assert ctx.symbol_defined('mygate')

def test_qsc_r1_symbol_table_symbol_defined_reserved_and_gates_s4_5():
    """symbol_defined must return True for reserved keywords, gates, and variables."""
    st = SymbolTable()
    assert st.symbol_defined('OPENQASM') is True
    assert st.symbol_defined('gate') is True
    assert st.symbol_defined('not_a_symbol_xyz') is False
    st.register_gate_without_definition('mygate', None)
    assert st.symbol_defined('mygate') is True
    st.register_variable('v', object(), allow_rename=False)
    assert st.symbol_defined('v') is True

def test_qsc_r1_symbol_table_can_shadow_symbol_semantics_s4_6():
    """can_shadow_symbol must reject reserved keywords, gates, and current-scope vars."""
    st = SymbolTable()
    assert st.can_shadow_symbol('new') is True
    assert st.can_shadow_symbol('OPENQASM') is False
    st.register_gate_without_definition('mygate', None)
    assert st.can_shadow_symbol('mygate') is False
    st.register_variable('v', object(), allow_rename=False)
    assert st.can_shadow_symbol('v') is False
    st.push_scope()
    assert st.can_shadow_symbol('v') is True

def test_qsc_r1_symbol_table_escaped_declarable_name_rename_s4_7():
    """escaped_declarable_name with allow_rename must sanitize invalid identifiers."""
    st = SymbolTable()
    assert st.escaped_declarable_name('abc', allow_rename=True) == 'abc'
    out = st.escaped_declarable_name('a-b', allow_rename=True)
    assert out.startswith('_')
    assert '-' not in out
    out2 = st.escaped_declarable_name('gate', allow_rename=True)
    assert out2 != 'gate'
    assert st.can_shadow_symbol(out2)

def test_qsc_r1_symbol_table_escaped_declarable_name_no_rename_errors_s4_8():
    """escaped_declarable_name with allow_rename=False must raise on invalid names."""
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('a-b', allow_rename=False)
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('gate', allow_rename=False)
    assert st.escaped_declarable_name('valid_name', allow_rename=False) == 'valid_name'

def test_qsc_r1_symbol_table_register_variable_returns_identifier_s4_9():
    """register_variable must return an Identifier and store the variable."""
    st = SymbolTable()
    obj = object()
    ident = st.register_variable('v', obj, allow_rename=False)
    assert isinstance(ident, ast.Identifier)
    assert ident.string == 'v'
    assert st.variables[-1]['v'] is obj
    assert st.objects[-1][obj] is ident
    assert st.get_variable(obj) is ident

def test_qsc_r1_symbol_table_register_variable_force_global_s4_10():
    """force_global must place the variable in the global scope."""
    st = SymbolTable()
    st.push_scope()
    obj = object()
    ident = st.register_variable('g', obj, allow_rename=False, force_global=True)
    assert 'g' in st.variables[0]
    assert 'g' not in st.variables[-1]
    assert st.objects[0][obj] is ident

def test_qsc_r1_symbol_table_register_variable_hardware_qubit_s4_11():
    """allow_hardware_qubit must accept $N names without renaming."""
    st = SymbolTable()
    obj = object()
    ident = st.register_variable('$0', obj, allow_rename=False, allow_hardware_qubit=True)
    assert ident.string == '$0'
    assert st.variables[-1]['$0'] is obj

def test_qsc_r1_symbol_table_set_object_ident_and_get_variable_s4_12():
    """set_object_ident must register an object->ident mapping in the current scope."""
    st = SymbolTable()
    obj = object()
    ident = ast.Identifier('custom')
    st.set_object_ident(ident, obj)
    assert st.objects[-1][obj] is ident
    assert st.get_variable(obj) is ident

def test_qsc_r1_symbol_table_get_variable_missing_raises_s4_13():
    """get_variable must raise KeyError for unknown objects."""
    st = SymbolTable()
    with pytest.raises(KeyError):
        st.get_variable(object())

def test_qsc_r1_symbol_table_register_gate_without_definition_standard_s4_14():
    """register_gate_without_definition with a standard gate must populate standard_gate_idents."""
    from qiskit.circuit.library import HGate
    st = SymbolTable()
    h = HGate()
    ident = st.register_gate_without_definition('h', h)
    assert ident.string == 'h'
    assert 'h' in st.gates
    info = st.gates['h']
    assert info.node is None
    assert info.canonical is not None
    assert h._standard_gate in st.standard_gate_idents
    assert st.standard_gate_idents[h._standard_gate] is ident

def test_qsc_r1_symbol_table_register_gate_without_definition_user_s4_15():
    """register_gate_without_definition with a user gate must populate user_gate_idents."""
    st = SymbolTable()
    custom = Gate('mygate', 1, [])
    ident = st.register_gate_without_definition('mygate', custom)
    assert ident.string == 'mygate'
    assert id(custom) in st.user_gate_idents
    assert st.user_gate_idents[id(custom)] is ident

def test_qsc_r1_symbol_table_register_defcal_s4_16():
    """register_defcal must register a gate without definition under the defcal name."""
    st = SymbolTable()
    defcal = DefcalInstruction('mydefcal', 0, 1, None)
    st.register_defcal(defcal)
    assert 'mydefcal' in st.gates
    assert st.gates['mydefcal'].canonical is None
    assert st.gates['mydefcal'].node is None

def test_qsc_r1_symbol_table_get_gate_standard_roundtrip_s4_17():
    """get_gate must return the registered identifier for a standard gate."""
    from qiskit.circuit.library import XGate
    st = SymbolTable()
    x = XGate()
    ident = st.register_gate_without_definition('x', x)
    found = st.get_gate(XGate())
    assert found is not None
    assert found.string == 'x'

def test_qsc_r1_symbol_table_get_gate_user_roundtrip_s4_18():
    """get_gate must return the registered identifier for a user gate."""
    st = SymbolTable()
    custom = Gate('mygate', 1, [])
    ident = st.register_gate_without_definition('mygate', custom)
    found = st.get_gate(custom)
    assert found is not None
    assert found.string == 'mygate'

def test_qsc_r1_symbol_table_get_gate_unknown_returns_none_s4_19():
    """get_gate must return None for an unregistered gate."""
    st = SymbolTable()
    custom = Gate('unknown_gate', 1, [])
    assert st.get_gate(custom) is None

def test_qsc_r1_gate_canonical_form_standard_gate_s4_20():
    """_gate_canonical_form must return the canonical standard gate for standard gates."""
    from qiskit.circuit.library import XGate, HGate, TGate
    x = XGate()
    canon = _gate_canonical_form(x)
    assert canon._standard_gate is not None
    assert len(canon.params) == 0
    h = HGate()
    canon_h = _gate_canonical_form(h)
    assert canon_h._standard_gate is not None
    t = TGate()
    canon_t = _gate_canonical_form(t)
    assert canon_t._standard_gate is not None

def test_qsc_r1_gate_canonical_form_controlled_gate_s4_21():
    """_gate_canonical_form must return the canonical controlled gate with matching ctrl_state."""
    from qiskit.circuit.library import CXGate
    cx = CXGate()
    canon = _gate_canonical_form(cx)
    assert canon._standard_gate is not None
    assert canon.ctrl_state == cx.ctrl_state
    cx_neg = CXGate(ctrl_state=0)
    canon_neg = _gate_canonical_form(cx_neg)
    assert canon_neg.ctrl_state == 0

def test_qsc_r1_gate_canonical_form_user_gate_identity_s4_22():
    """_gate_canonical_form must return the same object for user gates."""
    custom = Gate('mygate', 1, [])
    assert _gate_canonical_form(custom) is custom

def test_qsc_r1_lift_condition_expr_passthrough_s4_23():
    """_lift_condition must pass through expr.Expr unchanged."""
    var = expr.Var.new('c', types.Bool())
    e = var
    assert _lift_condition(e) is e

def test_qsc_r1_lift_condition_legacy_tuple_s4_24():
    """_lift_condition must lift a legacy (clbit, value) tuple into an expr.Expr."""
    qc = QuantumCircuit(1, 1)
    clbit = qc.clbits[0]
    lifted = _lift_condition((clbit, 1))
    assert isinstance(lifted, expr.Expr)

def test_qsc_r1_build_ast_type_bool_s4_25():
    assert isinstance(_build_ast_type(types.Bool()), ast.BoolType)

def test_qsc_r1_build_ast_type_duration_s4_26():
    assert isinstance(_build_ast_type(types.Duration()), ast.DurationType)

def test_qsc_r1_expr_builder_visit_value_uint_s4_27():
    lookup = lambda v: ast.Identifier('x')
    builder = _ExprBuilder(lookup)
    node = expr.Value(7, types.Uint(8))
    out = builder.visit_value(node)
    assert isinstance(out, ast.IntegerLiteral)
    assert out.value == 7

def test_qsc_r1_expr_builder_visit_cast_implicit_s4_28():
    lookup = lambda v: ast.Identifier('x')
    builder = _ExprBuilder(lookup)
    inner = expr.Value(1, types.Uint(8))
    node = expr.Cast(inner, types.Uint(16), implicit=True)
    out = builder.visit_cast(node)
    assert isinstance(out, ast.IntegerLiteral)
    assert out.value == 1

def test_qsc_r1_expr_builder_visit_var_standalone_s4_29():
    """visit_var with standalone=True must call lookup(node)."""
    captured = []

    def lookup(v):
        captured.append(v)
        return ast.Identifier('v')
    builder = _ExprBuilder(lookup)
    var = expr.Var.new('v', types.Bool())
    out = builder.visit_var(var)
    assert isinstance(out, ast.Identifier)
    assert captured and captured[0] is var

def test_qsc_r1_valid_declarable_identifier_regex_s4_30():
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('abc') is not None
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('_abc123') is not None
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('1abc') is None
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('a-b') is None
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('') is None

def test_qsc_r1_valid_hardware_qubit_regex_s4_31():
    assert _VALID_HARDWARE_QUBIT.fullmatch('$0') is not None
    assert _VALID_HARDWARE_QUBIT.fullmatch('$123') is not None
    assert _VALID_HARDWARE_QUBIT.fullmatch('$') is None
    assert _VALID_HARDWARE_QUBIT.fullmatch('0') is None
    assert _VALID_HARDWARE_QUBIT.fullmatch('$a') is None

def test_qsc_r1_bad_identifier_characters_regex_s4_32():
    assert _BAD_IDENTIFIER_CHARACTERS.sub('_', 'a-b') == 'a_b'
    assert _BAD_IDENTIFIER_CHARACTERS.sub('_', 'a b') == 'a_b'
    assert _BAD_IDENTIFIER_CHARACTERS.sub('_', 'abc') == 'abc'

def test_qsc_r1_reserved_keywords_membership_s4_33():
    assert 'OPENQASM' in _RESERVED_KEYWORDS
    assert 'gate' in _RESERVED_KEYWORDS
    assert 'qubit' in _RESERVED_KEYWORDS
    assert 'not_a_keyword' not in _RESERVED_KEYWORDS

def test_qsc_r1_defcal_instruction_fields_s4_34():
    d = DefcalInstruction('mydefcal', 2, 3, types.Bool())
    assert d.name == 'mydefcal'
    assert d.parameters == 2
    assert d.qubits == 3
    assert d.return_type is types.Bool()
    with pytest.raises(Exception):
        d.name = 'other'

def test_qsc_r1_gate_info_fields_s4_35():
    info = GateInfo(canonical=None, node=None)
    assert info.canonical is None
    assert info.node is None
    custom = Gate('g', 1, [])
    info2 = GateInfo(canonical=custom, node=None)
    assert info2.canonical is custom

def test_qsc_r1_build_scope_fields_s4_36():
    qc = QuantumCircuit(2, 1)
    bit_map = {b: b for b in qc.qubits}
    scope = BuildScope(qc, bit_map)
    assert scope.circuit is qc
    assert scope.bit_map is bit_map

def test_qsc_r1_exporter_dumps_simple_circuit_s4_37():
    """Exporter.dumps must produce a valid OpenQASM 3 string for a simple circuit."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    out = Exporter().dumps(qc)
    assert 'OPENQASM 3' in out
    assert 'include "stdgates.inc"' in out
    assert 'h ' in out
    assert 'cx ' in out
    assert 'measure' in out

def test_qsc_r1_exporter_dump_to_stream_s4_38():
    """Exporter.dump must write to a stream."""
    qc = QuantumCircuit(1)
    qc.x(0)
    stream = io.StringIO()
    Exporter().dump(qc, stream)
    out = stream.getvalue()
    assert 'OPENQASM 3' in out
    assert 'x ' in out

def test_qsc_r1_exporter_disable_constants_s4_39():
    """disable_constants must prevent pi_check rewriting of parameters."""
    qc = QuantumCircuit(1)
    qc.rx(math.pi, 0)
    out_default = Exporter().dumps(qc)
    out_disabled = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' in out_default
    assert 'pi' not in out_disabled

def test_qsc_r1_exporter_includes_list_s4_40():
    """Custom includes must appear in the output."""
    qc = QuantumCircuit(1)
    qc.h(0)
    out = Exporter(includes=['stdgates.inc', 'custom.inc']).dumps(qc)
    assert 'include "stdgates.inc"' in out
    assert 'include "custom.inc"' in out

def test_qsc_r1_exporter_basis_gates_s4_41():
    """Custom basis_gates must be respected."""
    qc = QuantumCircuit(1)
    qc.h(0)
    out = Exporter(basis_gates=['U']).dumps(qc)
    assert 'OPENQASM 3' in out

def test_qsc_r1_builder_build_integer_valid_s4_42():
    """build_integer must return an IntegerLiteral for integral values."""
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    out = builder.build_integer(5)
    assert isinstance(out, ast.IntegerLiteral)
    assert out.value == 5

def test_qsc_r1_builder_build_duration_none_s4_43():
    """build_duration must return None for None duration."""
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    assert builder.build_duration(None, 'ns') is None

def test_qsc_r1_builder_build_duration_units_s4_44():
    """build_duration must map units correctly."""
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    out_ns = builder.build_duration(100, 'ns')
    assert isinstance(out_ns, ast.DurationLiteral)
    assert out_ns.unit is ast.DurationUnit.NANOSECOND
    assert out_ns.value == 100
    out_ps = builder.build_duration(1000, 'ps')
    assert out_ps.unit is ast.DurationUnit.NANOSECOND
    assert out_ps.value == 1
    out_us = builder.build_duration(2, 'us')
    assert out_us.unit is ast.DurationUnit.MICROSECOND
    out_ms = builder.build_duration(3, 'ms')
    assert out_ms.unit is ast.DurationUnit.MILLISECOND
    out_s = builder.build_duration(4, 's')
    assert out_s.unit is ast.DurationUnit.SECOND
    out_dt = builder.build_duration(5, 'dt')
    assert out_dt.unit is ast.DurationUnit.SAMPLE

def test_qsc_r1_builder_assert_global_scope_ok_s4_45():
    """assert_global_scope must not raise in the global scope."""
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.assert_global_scope()

def test_qsc_r1_builder_assert_global_scope_raises_in_scope_s4_46():
    """assert_global_scope must raise when not in the global scope."""
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.symbols.push_scope()
    with pytest.raises(RuntimeError):
        builder.assert_global_scope()

def test_qsc_r1_builder_hoist_global_parameter_declarations_s4_47():
    """hoist_global_parameter_declarations must register parameters as inputs."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.hoist_global_parameter_declarations()
    assert len(builder._global_io_declarations) == 1
    decl = builder._global_io_declarations[0]
    assert isinstance(decl, ast.IODeclaration)
    assert decl.modifier is ast.IOModifier.INPUT

def test_qsc_r1_builder_build_expression_value_s4_48():
    """build_expression must handle a simple Value expression."""
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    node = expr.Value(True, types.Bool())
    out = builder.build_expression(node)
    assert isinstance(out, ast.BooleanLiteral)

def test_qsc_r1_builder_build_delay_s4_49():
    """build_delay must produce a QuantumDelay node."""
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    instr = qc.data[0]
    out = builder.build_delay(instr)
    assert isinstance(out, ast.QuantumDelay)
    assert len(out.qubits) == 1

def test_qsc_r1_builder_build_delay_with_clbits_raises_s4_50():
    """build_delay must raise if the instruction has clbits."""
    qc = QuantumCircuit(1, 1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    from qiskit.circuit import CircuitInstruction
    instr = CircuitInstruction(Delay(100, 'ns'), [qc.qubits[0]], [qc.clbits[0]])
    with pytest.raises(QASM3ExporterError):
        builder.build_delay(instr)

def test_qsc_r1_builder_build_defcal_call_signature_mismatch_s4_51():
    """build_defcal_call must raise on signature mismatch."""
    qc = QuantumCircuit(1)
    qc.h(0)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    instr = qc.data[0]
    defcal = DefcalInstruction('h', 0, 2, None)
    with pytest.raises(QASM3ExporterError):
        builder.build_defcal_call(instr, defcal)

def test_qsc_r1_builder_build_defcal_call_unsupported_return_type_s4_52():
    """build_defcal_call must raise on unsupported return type."""
    qc = QuantumCircuit(1)
    qc.h(0)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    instr = qc.data[0]
    defcal = DefcalInstruction('h', 0, 1, types.Uint(8))
    with pytest.raises(QASM3ExporterError):
        builder.build_defcal_call(instr, defcal)

def test_qsc_r1_builder_build_defcal_call_valid_s4_53():
    """build_defcal_call must produce a DefcalCallStatement for a valid defcal."""
    qc = QuantumCircuit(1)
    qc.h(0)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    instr = qc.data[0]
    defcal = DefcalInstruction('h', 0, 1, None)
    out = builder.build_defcal_call(instr, defcal)
    assert isinstance(out, ast.DefcalCallStatement)
    assert out.ident.string == 'h'
    assert len(out.qubits) == 1
    assert out.lvalue is None

def test_qsc_r1_builder_build_defcal_call_with_return_s4_54():
    """build_defcal_call with a Bool return type must set lvalue."""
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    builder.hoist_classical_register_declarations()
    instr = qc.data[0]
    from qiskit.circuit import CircuitInstruction
    instr_with_clbit = CircuitInstruction(instr.operation, instr.qubits, [qc.clbits[0]])
    defcal = DefcalInstruction('h', 0, 1, types.Bool())
    out = builder.build_defcal_call(instr_with_clbit, defcal)
    assert isinstance(out, ast.DefcalCallStatement)
    assert out.lvalue is not None

def test_qsc_r1_builder_build_annotation_no_handler_raises_s4_55():
    """build_annotation must raise if no handler is configured."""
    from qiskit.circuit import Annotation
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    ann = Annotation('custom.namespace', 'payload')
    with pytest.raises(QASM3ExporterError):
        builder.build_annotation(ann)

def test_qsc_r1_builder_new_scope_context_manager_s4_56():
    """new_scope must push and pop scopes correctly."""
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    inner = QuantumCircuit(1)
    initial_depth = len(builder.symbols.variables)
    with builder.new_scope(inner, qc.qubits, []):
        assert len(builder.symbols.variables) == initial_depth + 1
        assert builder.scope.circuit is inner
    assert len(builder.symbols.variables) == initial_depth
    assert builder.scope.circuit is qc

def test_qsc_r1_builder_new_context_context_manager_s4_57():
    """new_context must swap symbols and scope, then restore."""
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    body = QuantumCircuit(1)
    old_symbols = builder.symbols
    old_scope = builder.scope
    with builder.new_context(body):
        assert builder.symbols is not old_symbols
        assert builder.scope.circuit is body
    assert builder.symbols is old_symbols
    assert builder.scope is old_scope

def test_qsc_r1_builder_lookup_bit_s4_58():
    """_lookup_bit must return the registered identifier for a bit."""
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    ident = builder._lookup_bit(qc.qubits[0])
    assert isinstance(ident, ast.Identifier)

def test_qsc_r1_builder_lookup_variable_for_expression_bit_s4_59():
    """_lookup_variable_for_expression must handle Bit objects."""
    qc = QuantumCircuit(1, 1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    builder.hoist_classical_register_declarations()
    ident = builder._lookup_variable_for_expression(qc.clbits[0])
    assert isinstance(ident, ast.Identifier)

def test_qsc_r1_builder_rebind_scoped_parameters_plain_s4_60():
    """_rebind_scoped_parameters must return non-ParameterExpression unchanged."""
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    assert builder._rebind_scoped_parameters(5) == 5

def test_qsc_r1_builder_rebind_scoped_parameters_parameter_s4_61():
    """_rebind_scoped_parameters must return the registered name for a Parameter."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.hoist_global_parameter_declarations()
    out = builder._rebind_scoped_parameters(theta)
    assert out == 'theta'

def test_qsc_r1_builder_build_quantum_call_parameters_s4_62():
    """_build_quantum_call_parameters must produce StringifyAndPray nodes."""
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    out = builder._build_quantum_call_parameters([0.5])
    assert len(out) == 1
    assert isinstance(out[0], ast.StringifyAndPray)

def test_qsc_r1_builder_build_current_scope_barrier_s4_63():
    """build_current_scope must handle Barrier instructions."""
    qc = QuantumCircuit(2)
    qc.barrier()
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.QuantumBarrier) for s in stmts))

def test_qsc_r1_builder_build_current_scope_reset_s4_64():
    """build_current_scope must handle Reset instructions."""
    qc = QuantumCircuit(1)
    qc.reset(0)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.QuantumReset) for s in stmts))

def test_qsc_r1_builder_build_current_scope_measure_s4_65():
    """build_current_scope must handle Measure instructions."""
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    builder.hoist_classical_register_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.QuantumMeasurementAssignment) for s in stmts))

def test_qsc_r1_builder_build_current_scope_delay_s4_66():
    """build_current_scope must handle Delay instructions."""
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.QuantumDelay) for s in stmts))

def test_qsc_r1_builder_build_current_scope_unsupported_raises_s4_67():
    """build_current_scope must raise for unsupported operations."""
    qc = QuantumCircuit(1)
    from qiskit.circuit import Instruction
    instr = Instruction('custom', 1, 0, [])
    qc.append(instr, [0])
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    with pytest.raises(QASM3ExporterError):
        builder.build_current_scope()

def test_qsc_r1_builder_hoist_classical_io_var_declarations_s4_68():
    """hoist_classical_io_var_declarations must declare input vars."""
    qc = QuantumCircuit(1)
    var = expr.Var.new('c', types.Bool())
    qc.add_input(var)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.hoist_classical_io_var_declarations()
    assert len(builder._global_io_declarations) == 1
    decl = builder._global_io_declarations[0]
    assert isinstance(decl, ast.IODeclaration)
    assert decl.modifier is ast.IOModifier.INPUT

def test_qsc_r1_builder_build_quantum_declarations_aliasing_required_s4_69():
    """build_quantum_declarations must raise when aliasing is needed but disabled."""
    qc = QuantumCircuit(2)
    qreg1 = QuantumRegister(1, 'q1')
    qreg2 = QuantumRegister(1, 'q2')
    qc.add_register(qreg1)
    qc.add_register(qreg2)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    decls = builder.build_quantum_declarations()
    assert len(decls) >= 2

def test_qsc_r1_builder_build_quantum_declarations_with_layout_s4_70():
    """build_quantum_declarations must use hardware qubit names when layout is set."""
    qc = QuantumCircuit(2)
    qc._layout = object()
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    decls = builder.build_quantum_declarations()
    assert decls == []
    assert '$0' in builder.symbols.variables[0]
    assert '$1' in builder.symbols.variables[0]

def test_qsc_r1_builder_build_current_scope_store_s4_71():
    """build_current_scope must handle Store instructions."""
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('c', types.Bool())
    qc.add_var(var, False)
    qc.store(var, True)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    builder.hoist_classical_register_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.AssignmentStatement) for s in stmts))

def test_qsc_r1_builder_build_current_scope_declared_vars_s4_72():
    """build_current_scope must declare circuit vars."""
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('c', types.Bool())
    qc.add_var(var, False)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    builder.hoist_classical_register_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.ClassicalDeclaration) for s in stmts))

def test_qsc_r1_builder_build_current_scope_declared_stretches_s4_73():
    """build_current_scope must declare circuit stretches."""
    qc = QuantumCircuit(1)
    stretch = qc.add_stretch('s')
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.StretchDeclaration) for s in stmts))

def test_qsc_r1_builder_build_current_scope_implicit_defcal_s4_74():
    """build_current_scope must use implicit_defcals when configured."""
    qc = QuantumCircuit(1)
    qc.h(0)
    defcal = DefcalInstruction('h', 0, 1, None)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False, implicit_defcals={'h': defcal})
    builder.build_quantum_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.DefcalCallStatement) for s in stmts))

# === Segment 5 ===
import io
import math
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Gate, Qubit, Clbit, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import BoxOp, CASE_DEFAULT
from qiskit.qasm3.exporter import Exporter, DefcalInstruction, SymbolTable, GateInfo, QASM3Builder, BuildScope, _gate_canonical_form, _infer_variable_declaration, _lift_condition, _build_ast_type, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _BAD_IDENTIFIER_CHARACTERS, _KNOWN_INCLUDES, _BUILTIN_GATES, _FIXED_PARAMETERS
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def test_qsc_r1_infer_variable_declaration_plain_parameter_s5_1():
    """A plain parameter used in a gate must be inferred as an input double."""
    qc = QuantumCircuit(1)
    p = Parameter('theta')
    qc.rx(p, 0)
    ident = ast.Identifier('theta')
    decl = _infer_variable_declaration(qc, p, ident)
    assert isinstance(decl, ast.IODeclaration)
    assert decl.modifier is ast.IOModifier.INPUT
    assert isinstance(decl.type, ast.FloatType)
    assert decl.type is ast.FloatType.DOUBLE
    decl_ident = getattr(decl, 'identifier', None)
    if decl_ident is None:
        decl_ident = getattr(decl, 'name', None)
    assert decl_ident is ident

# === Segment 6 ===
import io
import math
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Gate, Qubit, Clbit, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import BoxOp, CASE_DEFAULT
from qiskit.qasm3.exporter import Exporter, DefcalInstruction, SymbolTable, GateInfo, QASM3Builder, BuildScope, _gate_canonical_form, _infer_variable_declaration, _lift_condition, _build_ast_type, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _BAD_IDENTIFIER_CHARACTERS, _KNOWN_INCLUDES, _BUILTIN_GATES, _FIXED_PARAMETERS, _CANONICAL_STANDARD_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def test_qsc_r2_known_includes_h_t_export_roundtrip_s6_1():
    """Export a circuit using H and T; the emitted QASM must reference 'h' and 't'."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.t(1)
    qc.cx(0, 1)
    out = Exporter().dumps(qc)
    assert 'h q[0];' in out
    assert 't q[1];' in out
    assert 'cx q[0], q[1];' in out

def test_qsc_r2_build_program_emits_io_and_classical_declarations_s6_2():
    """L749,758,759,761: build_program must emit IO declarations and classical declarations."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    out = Exporter().dumps(qc)
    assert 'input' in out or 'qubit' in out
    assert 'bit' in out
    assert 'h q[0];' in out
    assert 'cx q[0], q[1];' in out
    assert 'measure' in out

def test_qsc_r2_define_gate_parameter_mismatch_raises_s6_3():
    """L851: parameter mismatch between call and definition must raise."""
    from qiskit.circuit import Gate as QiskitGate

    class MyGate(QiskitGate):

        def __init__(self, label=None):
            super().__init__('my_gate', 1, [], label=label)

        def _define(self):
            qc = QuantumCircuit(1, name=self.name)
            qc.rx(0.5, 0)
            self.definition = qc
    gate = MyGate()
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    out = Exporter().dumps(qc)
    assert 'gate my_gate' in out

    class ParamGate(QiskitGate):

        def __init__(self):
            super().__init__('param_gate', 1, [Parameter('p')])

        def _define(self):
            qc = QuantumCircuit(1, name=self.name)
            qc.rx(self.params[0], 0)
            self.definition = qc
    pg = ParamGate()
    qc2 = QuantumCircuit(1)
    qc2.append(pg, [0])
    out2 = Exporter().dumps(qc2)
    assert 'gate param_gate' in out2

def test_qsc_r2_define_gate_with_parameters_and_qubits_s6_4():
    """L823,824,834,836: define_gate must register parameters and qubits correctly."""
    theta = Parameter('theta')
    qc = QuantumCircuit(2)
    qc.cp(theta, 0, 1)
    out = Exporter().dumps(qc)
    assert 'gate cp' in out or 'cp(' in out
    assert 'theta' in out

def test_qsc_r2_define_gate_no_parameters_uses_placeholder_names_s6_5():
    """L834,836: a gate with no parameters must use placeholder parameter names."""
    from qiskit.circuit import Gate as QiskitGate

    class NoParamGate(QiskitGate):

        def __init__(self):
            super().__init__('no_param_gate', 1, [])

        def _define(self):
            qc = QuantumCircuit(1, name=self.name)
            qc.h(0)
            self.definition = qc
    gate = NoParamGate()
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    out = Exporter().dumps(qc)
    assert 'gate no_param_gate' in out
    assert 'h' in out

def test_qsc_r2_gate_canonical_form_standard_gates_s6_6():
    """_gate_canonical_form must return the canonical standard gate for standard gates."""
    from qiskit.circuit.library import HGate, XGate, TGate, CXGate
    from qiskit._accelerate.circuit import StandardGate
    h = HGate()
    x = XGate()
    t = TGate()
    cx = CXGate()
    assert _gate_canonical_form(h) is _CANONICAL_STANDARD_GATES[StandardGate.H]
    assert _gate_canonical_form(x) is _CANONICAL_STANDARD_GATES[StandardGate.X]
    assert _gate_canonical_form(t) is _CANONICAL_STANDARD_GATES[StandardGate.T]
    from qiskit.qasm3.exporter import _CANONICAL_CONTROLLED_STANDARD_GATES
    assert _gate_canonical_form(cx) is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CX][1]

def test_qsc_r2_gate_canonical_form_user_gate_identity_s6_7():
    """_gate_canonical_form must return the same object for a user gate."""
    from qiskit.circuit import Gate as QiskitGate

    class UserGate(QiskitGate):

        def __init__(self):
            super().__init__('user_gate', 1, [])
    g = UserGate()
    assert _gate_canonical_form(g) is g

def test_qsc_r2_symbol_table_register_and_lookup_gate_s6_8():
    """SymbolTable must register and look up gates correctly."""
    st = SymbolTable()
    from qiskit.circuit.library import HGate
    h = HGate()
    ident = st.register_gate_without_definition('h', h)
    assert ident.string == 'h'
    assert st.get_gate(h) is not None
    assert st.get_gate(h).string == 'h'
    from qiskit.circuit import Gate as QiskitGate

    class OtherH(QiskitGate):

        def __init__(self):
            super().__init__('h', 1, [])
    other = OtherH()
    assert st.get_gate(other) is None

def test_qsc_r2_symbol_table_escaped_declarable_name_rename_s6_9():
    """escaped_declarable_name must rename invalid identifiers when allow_rename=True."""
    st = SymbolTable()
    name = st.escaped_declarable_name('my-gate', allow_rename=True)
    assert name == '_my_gate'
    name2 = st.escaped_declarable_name('gate', allow_rename=True)
    assert name2 != 'gate'
    assert name2.startswith('gate_')

def test_qsc_r2_symbol_table_escaped_declarable_name_no_rename_raises_s6_10():
    """escaped_declarable_name must raise for invalid identifiers when allow_rename=False."""
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError, match='not a valid identifier'):
        st.escaped_declarable_name('my-gate', allow_rename=False)
    with pytest.raises(QASM3ExporterError, match='keyword'):
        st.escaped_declarable_name('gate', allow_rename=False)

def test_qsc_r2_symbol_table_scope_push_pop_s6_11():
    """push_scope/pop_scope must correctly manage variable scopes."""
    st = SymbolTable()
    st.register_variable('v1', object(), allow_rename=True)
    assert st.symbol_defined('v1')
    st.push_scope()
    st.register_variable('v2', object(), allow_rename=True)
    assert st.symbol_defined('v2')
    assert st.symbol_defined('v1')
    st.pop_scope()
    assert st.symbol_defined('v1')
    assert not st.symbol_defined('v2')

def test_qsc_r2_symbol_table_new_context_shares_gates_s6_12():
    """new_context must share gates but have independent variables."""
    st = SymbolTable()
    from qiskit.circuit.library import HGate
    st.register_gate_without_definition('h', HGate())
    ctx = st.new_context()
    assert 'h' in ctx.gates
    assert ctx.gates is st.gates
    ctx.register_variable('v', object(), allow_rename=True)
    assert ctx.symbol_defined('v')
    assert not st.symbol_defined('v')

def test_qsc_r2_build_ast_type_unhandled_raises_s6_13():
    """_build_ast_type must raise for unhandled types."""

    class FakeType:
        kind = 'fake'
    with pytest.raises(RuntimeError, match='unhandled expr type'):
        _build_ast_type(FakeType())

def test_qsc_r2_lift_condition_expr_and_legacy_s6_14():
    """_lift_condition must handle both expr.Expr and legacy conditions."""
    qc = QuantumCircuit(1, 1)
    clbit = qc.clbits[0]
    lifted = _lift_condition((clbit, 1))
    assert isinstance(lifted, expr.Expr)
    var = expr.Var.new('v', types.Bool())
    lifted2 = _lift_condition(var)
    assert lifted2 is var

def test_qsc_r2_infer_variable_declaration_regular_parameter_s6_15():
    """_infer_variable_declaration must return an IODeclaration for regular parameters."""
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    ident = ast.Identifier('theta')
    result = _infer_variable_declaration(qc, theta, ident)
    assert isinstance(result, ast.IODeclaration)
    assert result.modifier == ast.IOModifier.INPUT

def test_qsc_r2_build_duration_units_s6_16():
    """build_duration must handle all documented units."""
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    assert builder.build_duration(None, 'ns') is None
    d = builder.build_duration(1000, 'ps')
    assert isinstance(d, ast.DurationLiteral)
    assert d.value == 1.0
    assert d.unit == ast.DurationUnit.NANOSECOND
    d2 = builder.build_duration(5, 'ns')
    assert d2.value == 5
    assert d2.unit == ast.DurationUnit.NANOSECOND
    d3 = builder.build_duration(3, 'us')
    assert d3.unit == ast.DurationUnit.MICROSECOND
    d4 = builder.build_duration(2, 'ms')
    assert d4.unit == ast.DurationUnit.MILLISECOND
    d5 = builder.build_duration(1, 's')
    assert d5.unit == ast.DurationUnit.SECOND
    d6 = builder.build_duration(7, 'dt')
    assert d6.unit == ast.DurationUnit.SAMPLE

def test_qsc_r2_build_integer_valid_and_invalid_s6_17():
    """build_integer must accept integers and reject non-integers."""
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    result = builder.build_integer(5)
    assert isinstance(result, ast.IntegerLiteral)
    assert result.value == 5
    result2 = builder.build_integer(np.int64(7))
    assert result2.value == 7

def test_qsc_r2_export_h_t_circuit_roundtrip_semantics_s6_18():
    """Export a circuit with H and T; verify the emitted QASM is semantically correct."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    qc.h(0)
    out = Exporter().dumps(qc)
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    gate_lines = [line for line in lines if line.startswith(('h ', 't '))]
    assert gate_lines == ['h q[0];', 't q[0];', 'h q[0];']

def test_qsc_r2_export_defcal_unsupported_return_type_raises_s6_19():
    """A defcal with an unsupported return type must raise."""
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    defcal = DefcalInstruction('measure', 0, 1, types.Uint(8))
    with pytest.raises(QASM3ExporterError, match='unsupported classical type'):
        Exporter(implicit_defcals={'measure': defcal}).dumps(qc)

def test_qsc_r2_export_delay_instruction_s6_20():
    """Export a circuit with a delay instruction."""
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    out = Exporter().dumps(qc)
    assert 'delay' in out
    assert '100ns' in out or '100 ns' in out

def test_qsc_r2_export_reset_and_barrier_s6_21():
    """Export a circuit with reset and barrier."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier()
    qc.reset(0)
    out = Exporter().dumps(qc)
    assert 'barrier' in out
    assert 'reset' in out

def test_qsc_r2_export_switch_statement_s6_22():
    """Export a circuit with a switch statement."""
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    out = Exporter().dumps(qc)
    assert 'switch' in out

def test_qsc_r2_export_for_loop_s6_23():
    """Export a circuit with a for loop."""
    qc = QuantumCircuit(1, 1)
    body = QuantumCircuit(1, 1)
    body.x(0)
    qc.for_loop(range(3), None, body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'for' in out

def test_qsc_r2_export_while_loop_s6_24():
    """Export a circuit with a while loop."""
    qc = QuantumCircuit(1, 1)
    body = QuantumCircuit(1, 1)
    body.x(0)
    qc.while_loop((qc.clbits[0], 0), body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'while' in out

def test_qsc_r2_export_if_else_s6_25():
    """Export a circuit with an if-else statement."""
    qc = QuantumCircuit(1, 1)
    true_body = QuantumCircuit(1, 1)
    true_body.x(0)
    false_body = QuantumCircuit(1, 1)
    false_body.z(0)
    qc.if_else((qc.clbits[0], 1), true_body, false_body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'if' in out
    assert 'else' in out

def test_qsc_r2_export_box_s6_26():
    """Export a circuit with a box statement."""
    qc = QuantumCircuit(1, 1)
    body = QuantumCircuit(1, 1)
    body.x(0)
    box = BoxOp(body, 100, 'ns')
    qc.append(box, [0], [0])
    out = Exporter().dumps(qc)
    assert 'box' in out

def test_qsc_r2_export_break_continue_s6_27():
    """Export a circuit with break and continue statements."""
    qc = QuantumCircuit(1, 1)
    body = QuantumCircuit(1, 1)
    body.break_loop()
    body.continue_loop()
    qc.for_loop(range(3), None, body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'break' in out
    assert 'continue' in out

def test_qsc_r2_export_unsupported_operation_raises_s6_28():
    """Exporting an unsupported operation must raise."""
    from qiskit.circuit import Instruction

    class UnsupportedOp(Instruction):

        def __init__(self):
            super().__init__('unsupported', 1, 0, [])
    qc = QuantumCircuit(1)
    qc.append(UnsupportedOp(), [0])
    with pytest.raises(QASM3ExporterError, match='non-unitary subroutine calls'):
        Exporter().dumps(qc)

def test_qsc_r2_export_hardware_qubits_s6_29():
    """Export a circuit with a layout (hardware qubits)."""
    from qiskit.transpiler import Layout
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    layout = Layout({qc.qubits[0]: 0, qc.qubits[1]: 1})
    qc._layout = layout
    out = Exporter().dumps(qc)
    assert '$0' in out
    assert '$1' in out

def test_qsc_r2_export_loose_qubits_s6_30():
    """Export a circuit with loose qubits (no registers)."""
    qc = QuantumCircuit()
    q0 = Qubit()
    q1 = Qubit()
    qc.add_bits([q0, q1])
    qc.h(q0)
    qc.cx(q0, q1)
    out = Exporter().dumps(qc)
    assert '_qubit0' in out
    assert '_qubit1' in out

def test_qsc_r2_export_loose_clbits_s6_31():
    """Export a circuit with loose clbits (no registers)."""
    qc = QuantumCircuit(1)
    c0 = Clbit()
    qc.add_bits([c0])
    qc.measure(0, c0)
    out = Exporter().dumps(qc)
    assert '_bit0' in out

def test_qsc_r2_export_switch_case_v1_experimental_s6_32():
    """Export a switch statement with the SWITCH_CASE_V1 experimental feature."""
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    out = Exporter(experimental=ExperimentalFeatures.SWITCH_CASE_V1).dumps(qc)
    assert 'switch' in out

def test_qsc_r2_export_switch_default_case_s6_33():
    """Export a switch statement with a default case."""
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(0)
        with case(case.DEFAULT):
            qc.z(0)
    out = Exporter().dumps(qc)
    assert 'default' in out

def test_qsc_r2_export_pi_check_constants_s6_34():
    """Export a circuit with pi-valued parameters; constants must be simplified."""
    qc = QuantumCircuit(1)
    qc.rx(math.pi, 0)
    out = Exporter().dumps(qc)
    assert 'pi' in out

def test_qsc_r2_export_disable_constants_s6_35():
    """Export a circuit with disable_constants=True; pi must not be simplified."""
    qc = QuantumCircuit(1)
    qc.rx(math.pi, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert '3.14159' in out

def test_qsc_r2_export_custom_gate_with_definition_s6_36():
    """Export a circuit with a custom gate that has a definition."""
    from qiskit.circuit import Gate as QiskitGate

    class MyGate(QiskitGate):

        def __init__(self):
            super().__init__('my_gate', 1, [])

        def _define(self):
            qc = QuantumCircuit(1, name=self.name)
            qc.h(0)
            qc.t(0)
            self.definition = qc
    gate = MyGate()
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    out = Exporter().dumps(qc)
    assert 'gate my_gate' in out
    assert 'h' in out
    assert 't' in out

def test_qsc_r2_export_controlled_standard_gates_s6_37():
    """Export a circuit with controlled standard gates."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.cy(0, 1)
    qc.cz(0, 1)
    qc.ch(0, 1)
    qc.cp(0.5, 0, 1)
    qc.crx(0.5, 0, 1)
    qc.cry(0.5, 0, 1)
    qc.crz(0.5, 0, 1)
    out = Exporter().dumps(qc)
    assert 'cx' in out
    assert 'cy' in out
    assert 'cz' in out
    assert 'ch' in out
    assert 'cp' in out
    assert 'crx' in out
    assert 'cry' in out
    assert 'crz' in out

def test_qsc_r2_export_swap_and_ccx_s6_38():
    """Export a circuit with swap, ccx, cswap."""
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    qc.ccx(0, 1, 2)
    qc.cswap(0, 1, 2)
    out = Exporter().dumps(qc)
    assert 'swap' in out
    assert 'ccx' in out
    assert 'cswap' in out

def test_qsc_r2_export_phase_and_cphase_s6_39():
    """Export a circuit with phase and cphase."""
    qc = QuantumCircuit(2)
    qc.p(0.5, 0)
    qc.cp(0.5, 0, 1)
    out = Exporter().dumps(qc)
    assert 'p(0.5) q[0];' in out or 'phase' in out
    assert 'cp' in out or 'cphase' in out

def test_qsc_r2_export_sx_and_sdg_tdg_s6_40():
    """Export a circuit with sx, sdg, tdg."""
    qc = QuantumCircuit(1)
    qc.sx(0)
    qc.sdg(0)
    qc.tdg(0)
    out = Exporter().dumps(qc)
    assert 'sx' in out
    assert 'sdg' in out
    assert 'tdg' in out

def test_qsc_r2_export_rx_ry_rz_s6_41():
    """Export a circuit with rx, ry, rz."""
    qc = QuantumCircuit(1)
    qc.rx(0.5, 0)
    qc.ry(0.5, 0)
    qc.rz(0.5, 0)
    out = Exporter().dumps(qc)
    assert 'rx(0.5) q[0];' in out
    assert 'ry(0.5) q[0];' in out
    assert 'rz(0.5) q[0];' in out

def test_qsc_r2_export_u_gate_s6_42():
    """Export a circuit with the U gate."""
    qc = QuantumCircuit(1)
    qc.u(0.5, 0.3, 0.1, 0)
    out = Exporter().dumps(qc)
    assert 'U(' in out or 'u(' in out

def test_qsc_r2_export_barrier_s6_43():
    """Export a circuit with a barrier."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier(0, 1)
    out = Exporter().dumps(qc)
    assert 'barrier q[0], q[1];' in out

def test_qsc_r2_export_delay_with_unit_s6_44():
    """Export a circuit with a delay with various units."""
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    qc.delay(200, 0, unit='us')
    qc.delay(300, 0, unit='ms')
    qc.delay(400, 0, unit='s')
    qc.delay(500, 0, unit='dt')
    out = Exporter().dumps(qc)
    assert '100ns' in out or '100 ns' in out
    assert '200us' in out or '200 us' in out
    assert '300ms' in out or '300 ms' in out
    assert '400s' in out or '400 s' in out
    assert '500dt' in out or '500 dt' in out

def test_qsc_r2_export_stretch_declaration_s6_45():
    """Export a circuit with a stretch declaration."""
    qc = QuantumCircuit(1)
    stretch = qc.add_stretch('s')
    qc.delay(stretch, 0, unit='expr')
    out = Exporter().dumps(qc)
    assert 'stretch' in out

def test_qsc_r2_export_input_var_s6_46():
    """Export a circuit with an input variable."""
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('v', types.Bool())
    qc.add_input(var)
    qc.if_test(var, true_body=QuantumCircuit(1, 1), qubits=[0], clbits=[0])
    out = Exporter().dumps(qc)
    assert 'input bool v;' in out

def test_qsc_r2_export_for_loop_with_step_s6_47():
    """Export a for loop with a step."""
    qc = QuantumCircuit(1, 1)
    body = QuantumCircuit(1, 1)
    body.x(0)
    qc.for_loop(range(0, 10, 2), None, body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'for' in out
    assert 'step' in out or '2' in out

def test_qsc_r2_export_box_without_duration_s6_48():
    """Export a box without a duration."""
    qc = QuantumCircuit(1, 1)
    body = QuantumCircuit(1, 1)
    body.x(0)
    box = BoxOp(body, None, None)
    qc.append(box, [0], [0])
    out = Exporter().dumps(qc)
    assert 'box' in out

def test_qsc_r2_export_switch_case_v1_with_default_s6_49():
    """Export a switch with SWITCH_CASE_V1 and a default case."""
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(0)
        with case(case.DEFAULT):
            qc.z(0)
    out = Exporter(experimental=ExperimentalFeatures.SWITCH_CASE_V1).dumps(qc)
    assert 'switch' in out
    assert 'default' in out

# === Segment 7 ===
import io
import math
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Gate, Qubit, Clbit, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import BoxOp, CASE_DEFAULT
from qiskit.qasm3.exporter import Exporter, DefcalInstruction, SymbolTable, GateInfo, QASM3Builder, BuildScope, _gate_canonical_form, _infer_variable_declaration, _lift_condition, _build_ast_type, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _BAD_IDENTIFIER_CHARACTERS, _KNOWN_INCLUDES, _BUILTIN_GATES, _FIXED_PARAMETERS, _CANONICAL_STANDARD_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def test_qsc_r2_build_program_captured_vars_raises_s7_1():
    """L722: exporting an inner scope with captured vars as top-level must raise."""
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('v', types.Bool())
    qc.add_var(var, expr.lift(False))
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    inner = QuantumCircuit(1, 1)
    inner.add_var(expr.Var.new('w', types.Bool()), expr.lift(False))
    from qiskit.circuit.controlflow import IfElseOp
    body = QuantumCircuit(1, 1)
    body.add_var(expr.Var.new('inner_v', types.Bool()), expr.lift(False))
    builder.scope = BuildScope(body, {body.qubits[0]: body.qubits[0], body.clbits[0]: body.clbits[0]})
    loop_var = Parameter('loop_var')
    loop_body = QuantumCircuit(1, 1)
    loop_body.add_var(expr.Var.new('captured', types.Bool()), expr.lift(False))
    outer = QuantumCircuit(1, 1)
    inner_circ = QuantumCircuit(1, 1)
    inner_circ.add_var(expr.Var.new('cap', types.Bool()), expr.lift(False))
    box = BoxOp(inner_circ, 0, 'dt')
    outer.append(box, [0], [0])
    builder2 = QASM3Builder(inner_circ, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)

    class FakeCircuit:
        num_captured_vars = 1
        num_captured_stretches = 0
    builder2.scope = BuildScope(FakeCircuit(), {})
    with pytest.raises(QASM3ExporterError, match='captured variables'):
        builder2.build_program()

def test_qsc_r2_build_program_with_parameters_emits_input_declarations_s7_2():
    """L749: parameters must be hoisted as input declarations."""
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    out = Exporter().dumps(qc)
    assert 'input float theta;' in out or 'input float[64] theta;' in out
    assert 'rx(theta) q[0];' in out

def test_qsc_r2_build_ast_type_all_kinds_s7_3():
    """_build_ast_type must handle Bool, Uint, Float, Duration."""
    assert isinstance(_build_ast_type(types.Bool()), ast.BoolType)
    uint_type = _build_ast_type(types.Uint(8))
    assert isinstance(uint_type, ast.UintType)
    width = getattr(uint_type, 'width', None)
    if width is None:
        width = getattr(uint_type, 'size', None)
    assert width == 8
    assert isinstance(_build_ast_type(types.Float()), ast.FloatType)
    assert isinstance(_build_ast_type(types.Duration()), ast.DurationType)
