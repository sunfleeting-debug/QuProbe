from __future__ import annotations

# === Segment 0 ===
import io
import math
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Qubit, Clbit, Gate, Measure, Reset, Barrier, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import IfElseOp, ForLoopOp, WhileLoopOp, SwitchCaseOp, BoxOp
from qiskit.qasm3.exporter import Exporter, QASM3Builder, SymbolTable, GateInfo, DefcalInstruction, BuildScope, _gate_canonical_form, _build_ast_type, _lift_condition, _infer_variable_declaration, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _KNOWN_INCLUDES, _BUILTIN_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def _make_builder(qc, **kwargs):
    defaults = dict(includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    defaults.update(kwargs)
    return QASM3Builder(qc, **defaults)

def test_exporter_defaults_and_attributes_s0_1():
    exp = Exporter()
    assert exp.includes == ['stdgates.inc']
    assert exp.basis_gates == ('U',)
    assert exp.disable_constants is False
    assert exp.allow_aliasing is False
    assert exp.indent == '  '
    assert exp.experimental == ExperimentalFeatures(0)
    assert exp.annotation_handlers == {}
    assert exp.implicit_defcals == {}

def test_exporter_alias_classical_registers_sets_allow_aliasing_s0_2():
    exp = Exporter(alias_classical_registers=True)
    assert exp.allow_aliasing is True
    exp2 = Exporter(alias_classical_registers=False)
    assert exp2.allow_aliasing is False
    exp3 = Exporter(alias_classical_registers=True, allow_aliasing=False)
    assert exp3.allow_aliasing is False

def test_exporter_dumps_simple_circuit_contains_expected_tokens_s0_3():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    out = Exporter().dumps(qc)
    assert 'OPENQASM 3.0;' in out
    assert 'include "stdgates.inc";' in out
    assert 'qubit[2]' in out
    assert 'bit[2]' in out
    assert 'h ' in out
    assert 'cx ' in out
    assert 'measure' in out

def test_exporter_dump_to_stream_matches_dumps_s0_4():
    qc = QuantumCircuit(1)
    qc.x(0)
    exp = Exporter()
    s = exp.dumps(qc)
    buf = io.StringIO()
    exp.dump(qc, buf)
    assert buf.getvalue() == s

def test_exporter_disable_constants_affects_pi_output_s0_5():
    qc = QuantumCircuit(1)
    qc.rx(math.pi, 0)
    with_consts = Exporter().dumps(qc)
    without_consts = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' in with_consts
    assert 'pi' not in without_consts

def test_defcal_instruction_fields_and_frozen_s0_6():
    d = DefcalInstruction(name='mygate', parameters=2, qubits=3, return_type=None)
    assert d.name == 'mygate'
    assert d.parameters == 2
    assert d.qubits == 3
    assert d.return_type is None
    with pytest.raises(Exception):
        d.name = 'other'

def test_defcal_instruction_with_return_type_s0_7():
    d = DefcalInstruction(name='m', parameters=0, qubits=1, return_type=types.Bool())
    assert d.return_type == types.Bool()

def test_reserved_keywords_membership_s0_8():
    for kw in ('OPENQASM', 'gate', 'qubit', 'measure', 'if', 'while', 'for'):
        assert kw in _RESERVED_KEYWORDS
    assert 'notakeyword' not in _RESERVED_KEYWORDS

def test_valid_declarable_identifier_regex_s0_9():
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('abc')
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('_x1')
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('αβ')
    assert not _VALID_DECLARABLE_IDENTIFIER.fullmatch('1abc')
    assert not _VALID_DECLARABLE_IDENTIFIER.fullmatch('a-b')

def test_valid_hardware_qubit_regex_s0_10():
    assert _VALID_HARDWARE_QUBIT.fullmatch('$0')
    assert _VALID_HARDWARE_QUBIT.fullmatch('$123')
    assert not _VALID_HARDWARE_QUBIT.fullmatch('$')
    assert not _VALID_HARDWARE_QUBIT.fullmatch('0')

def test_symbol_table_scope_push_pop_s0_11():
    st = SymbolTable()
    assert len(st.variables) == 1
    assert len(st.objects) == 1
    st.push_scope()
    assert len(st.variables) == 2
    assert len(st.objects) == 2
    st.pop_scope()
    assert len(st.variables) == 1
    assert len(st.objects) == 1

def test_symbol_table_new_context_shares_gates_s0_12():
    st = SymbolTable()
    st.gates['g'] = GateInfo(None, None)
    ctx = st.new_context()
    assert ctx.gates is st.gates
    assert ctx.standard_gate_idents is st.standard_gate_idents
    assert ctx.user_gate_idents is st.user_gate_idents
    assert len(ctx.variables) == 1

def test_symbol_table_symbol_defined_reserved_and_gate_s0_13():
    st = SymbolTable()
    assert st.symbol_defined('gate') is True
    assert st.symbol_defined('nonexistent') is False
    st.gates['mygate'] = GateInfo(None, None)
    assert st.symbol_defined('mygate') is True

def test_symbol_table_can_shadow_symbol_s0_14():
    st = SymbolTable()
    assert st.can_shadow_symbol('foo') is True
    assert st.can_shadow_symbol('gate') is False
    st.gates['g'] = GateInfo(None, None)
    assert st.can_shadow_symbol('g') is False

def test_symbol_table_escaped_declarable_name_rename_s0_15():
    st = SymbolTable()
    name = st.escaped_declarable_name('bad-name', allow_rename=True)
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch(name)
    assert name.startswith('_')

def test_symbol_table_escaped_declarable_name_no_rename_raises_s0_16():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('bad-name', allow_rename=False)

def test_symbol_table_escaped_declarable_name_reserved_raises_s0_17():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('gate', allow_rename=False)

def test_symbol_table_register_variable_and_lookup_s0_18():
    st = SymbolTable()
    obj = object()
    ident = st.register_variable('v', obj, allow_rename=True)
    assert ident.string == 'v'
    assert st.get_variable(obj) is ident

def test_symbol_table_register_variable_force_global_s0_19():
    st = SymbolTable()
    st.push_scope()
    obj = object()
    ident = st.register_variable('g', obj, allow_rename=True, force_global=True)
    assert st.variables[0]['g'] is obj
    assert st.get_variable(obj) is ident

def test_symbol_table_register_variable_hardware_qubit_s0_20():
    st = SymbolTable()
    obj = object()
    ident = st.register_variable('$0', obj, allow_rename=False, allow_hardware_qubit=True)
    assert ident.string == '$0'

def test_symbol_table_get_variable_missing_raises_s0_21():
    st = SymbolTable()
    with pytest.raises(KeyError):
        st.get_variable(object())

def test_symbol_table_set_object_ident_s0_22():
    st = SymbolTable()
    obj = object()
    ident = ast.Identifier('z')
    st.set_object_ident(ident, obj)
    assert st.get_variable(obj) is ident

def test_symbol_table_register_gate_without_definition_s0_23():
    st = SymbolTable()
    ident = st.register_gate_without_definition('mygate', None)
    assert ident.string == 'mygate'
    assert st.gates['mygate'].canonical is None
    assert st.gates['mygate'].node is None

def test_symbol_table_register_gate_with_definition_s0_24():
    st = SymbolTable()
    from qiskit.circuit.library import XGate
    gate = XGate()
    body = ast.QuantumBlock([])
    ident = st.register_gate('myx', gate, [], [ast.Identifier('q')], body)
    assert ident.string == 'myx'
    info = st.gates['myx']
    assert info.canonical is gate
    assert info.node is not None

def test_symbol_table_register_defcal_s0_25():
    st = SymbolTable()
    d = DefcalInstruction(name='mydefcal', parameters=0, qubits=1, return_type=None)
    st.register_defcal(d)
    assert 'mydefcal' in st.gates
    assert st.gates['mydefcal'].canonical is None

def test_symbol_table_get_gate_returns_none_for_unknown_s0_26():
    st = SymbolTable()
    from qiskit.circuit.library import XGate
    assert st.get_gate(XGate()) is None

def test_symbol_table_get_gate_after_register_s0_27():
    st = SymbolTable()
    from qiskit.circuit.library import XGate
    gate = XGate()
    st.register_gate_without_definition('x', gate)
    ident = st.get_gate(gate)
    assert ident is not None
    assert ident.string == 'x'

def test_gate_canonical_form_standard_gate_s0_28():
    from qiskit.circuit.library import XGate
    g = XGate()
    canon = _gate_canonical_form(g)
    assert canon._standard_gate is not None

def test_gate_canonical_form_user_gate_returns_same_s0_29():
    from qiskit.circuit import Gate as QGate
    g = QGate('mygate', 1, [])
    assert _gate_canonical_form(g) is g

def test_build_scope_dataclass_s0_30():
    qc = QuantumCircuit(1)
    scope = BuildScope(qc, {qc.qubits[0]: qc.qubits[0]})
    assert scope.circuit is qc
    assert qc.qubits[0] in scope.bit_map

def test_builder_init_attributes_s0_31():
    qc = QuantumCircuit(2, 2)
    b = _make_builder(qc)
    assert b.scope.circuit is qc
    assert b.disable_constants is False
    assert b.allow_aliasing is False
    assert b.includes == ['stdgates.inc']
    assert b.basis_gates == ('U',)
    assert b.experimental == ExperimentalFeatures(0)
    assert b.annotation_handlers == {}
    assert b.implicit_defcals == {}

def test_builder_build_program_simple_s0_32():
    qc = QuantumCircuit(1)
    qc.h(0)
    b = _make_builder(qc)
    prog = b.build_program()
    assert isinstance(prog, ast.Program)

def test_builder_new_scope_context_manager_s0_33():
    qc = QuantumCircuit(2, 2)
    b = _make_builder(qc)
    inner = QuantumCircuit(2, 2)
    with b.new_scope(inner, qc.qubits, qc.clbits) as scope:
        assert scope.circuit is inner
        assert len(b.symbols.variables) == 2
    assert len(b.symbols.variables) == 1

def test_builder_new_context_context_manager_s0_34():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    body = QuantumCircuit(1)
    with b.new_context(body) as scope:
        assert scope.circuit is body
    assert b.scope.circuit is qc

def test_builder_lookup_bit_s0_35():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    b.build_quantum_declarations()
    ident = b._lookup_bit(qc.qubits[0])
    assert isinstance(ident, ast.Identifier)

def test_builder_assert_global_scope_ok_s0_36():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    b.assert_global_scope()

def test_builder_hoist_global_parameter_declarations_s0_37():
    qc = QuantumCircuit(1)
    p = Parameter('theta')
    qc.rx(p, 0)
    b = _make_builder(qc)
    b.hoist_global_parameter_declarations()
    assert len(b._global_io_declarations) == 1
    decl = b._global_io_declarations[0]
    assert isinstance(decl, ast.IODeclaration)

def test_builder_build_quantum_declarations_simple_s0_38():
    qc = QuantumCircuit(2)
    b = _make_builder(qc)
    decls = b.build_quantum_declarations()
    assert len(decls) == 1
    assert isinstance(decls[0], ast.QuantumDeclaration)

def test_builder_build_current_scope_barrier_reset_delay_s0_39():
    qc = QuantumCircuit(2)
    qc.barrier()
    qc.reset(0)
    qc.delay(100, 0, unit='ns')
    b = _make_builder(qc)
    b.build_quantum_declarations()
    stmts = b.build_current_scope()
    kinds = [type(s).__name__ for s in stmts]
    assert 'QuantumBarrier' in kinds
    assert 'QuantumReset' in kinds
    assert 'QuantumDelay' in kinds

def test_builder_build_delay_no_clbits_s0_40():
    qc = QuantumCircuit(1)
    qc.delay(50, 0, unit='ns')
    b = _make_builder(qc)
    b.build_quantum_declarations()
    instr = qc.data[0]
    node = b.build_delay(instr)
    assert isinstance(node, ast.QuantumDelay)

def test_builder_build_delay_with_clbits_raises_s0_41():
    qc = QuantumCircuit(1, 1)
    qc.delay(50, 0, unit='ns')
    b = _make_builder(qc)
    b.build_quantum_declarations()
    b.hoist_classical_register_declarations()
    instr = qc.data[0]
    from qiskit.circuit import CircuitInstruction
    bad = CircuitInstruction(instr.operation, instr.qubits, [qc.clbits[0]])
    with pytest.raises(QASM3ExporterError):
        b.build_delay(bad)

def test_builder_build_duration_none_s0_42():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    assert b.build_duration(None, 'ns') is None

def test_builder_build_duration_units_s0_43():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    assert b.build_duration(1, 'ns').unit == ast.DurationUnit.NANOSECOND
    assert b.build_duration(1, 'us').unit == ast.DurationUnit.MICROSECOND
    assert b.build_duration(1, 'ms').unit == ast.DurationUnit.MILLISECOND
    assert b.build_duration(1, 's').unit == ast.DurationUnit.SECOND
    assert b.build_duration(1, 'dt').unit == ast.DurationUnit.SAMPLE

def test_builder_build_duration_ps_converts_to_ns_s0_44():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    d = b.build_duration(1000, 'ps')
    assert d.unit == ast.DurationUnit.NANOSECOND
    assert d.value == 1.0

def test_builder_build_integer_s0_45():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    lit = b.build_integer(5)
    assert isinstance(lit, ast.IntegerLiteral)
    assert lit.value == 5

def test_builder_build_integer_non_integer_raises_s0_46():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    with pytest.raises(QASM3ExporterError):
        b.build_integer(1.5)

def test_builder_build_expression_lift_s0_47():
    qc = QuantumCircuit(1, 1)
    b = _make_builder(qc)
    b.build_quantum_declarations()
    b.hoist_classical_register_declarations()
    node = b.build_expression(expr.lift(True))
    assert isinstance(node, ast.BooleanLiteral)

def test_builder_build_defcal_call_s0_48():
    qc = QuantumCircuit(1)
    from qiskit.circuit import Gate as QGate
    g = QGate('mygate', 1, [])
    qc.append(g, [0])
    b = _make_builder(qc)
    b.build_quantum_declarations()
    d = DefcalInstruction(name='mygate', parameters=0, qubits=1, return_type=None)
    instr = qc.data[0]
    node = b.build_defcal_call(instr, d)
    assert isinstance(node, ast.DefcalCallStatement)

def test_builder_build_defcal_call_signature_mismatch_raises_s0_49():
    qc = QuantumCircuit(1)
    from qiskit.circuit import Gate as QGate
    g = QGate('mygate', 1, [])
    qc.append(g, [0])
    b = _make_builder(qc)
    b.build_quantum_declarations()
    d = DefcalInstruction(name='mygate', parameters=0, qubits=2, return_type=None)
    instr = qc.data[0]
    with pytest.raises(QASM3ExporterError):
        b.build_defcal_call(instr, d)

def test_builder_build_defcal_call_bad_return_type_raises_s0_50():
    qc = QuantumCircuit(1)
    from qiskit.circuit import Gate as QGate
    g = QGate('mygate', 1, [])
    qc.append(g, [0])
    b = _make_builder(qc)
    b.build_quantum_declarations()
    d = DefcalInstruction(name='mygate', parameters=0, qubits=1, return_type=types.Uint(8))
    instr = qc.data[0]
    with pytest.raises(QASM3ExporterError):
        b.build_defcal_call(instr, d)

def test_builder_build_annotation_no_handler_raises_s0_51():
    from qiskit.circuit import Annotation
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    ann = Annotation('my.namespace', 'payload')
    with pytest.raises(QASM3ExporterError):
        b.build_annotation(ann)

def test_builder_build_current_scope_unsupported_raises_s0_52():
    qc = QuantumCircuit(1)
    from qiskit.circuit import Instruction
    instr = Instruction('weird', 1, 0, [])
    qc.append(instr, [0])
    b = _make_builder(qc)
    b.build_quantum_declarations()
    with pytest.raises(QASM3ExporterError):
        b.build_current_scope()

def test_infer_variable_declaration_returns_io_decl_s0_53():
    qc = QuantumCircuit(1)
    p = Parameter('theta')
    qc.rx(p, 0)
    ident = ast.Identifier('theta')
    decl = _infer_variable_declaration(qc, p, ident)
    assert isinstance(decl, ast.IODeclaration)

def test_lift_condition_expr_passthrough_s0_54():
    e = expr.lift(True)
    assert _lift_condition(e) is e

def test_lift_condition_legacy_tuple_s0_55():
    qc = QuantumCircuit(1, 1)
    cond = (qc.clbits[0], 1)
    out = _lift_condition(cond)
    assert isinstance(out, expr.Expr)

def test_build_ast_type_bool_s0_56():
    assert isinstance(_build_ast_type(types.Bool()), ast.BoolType)

def test_build_ast_type_float_s0_57():
    assert isinstance(_build_ast_type(types.Float()), ast.FloatType)

def test_build_ast_type_duration_s0_58():
    assert isinstance(_build_ast_type(types.Duration()), ast.DurationType)

def test_expr_builder_visit_value_bool_s0_59():
    lookup = lambda v: ast.Identifier('x')
    eb = _ExprBuilder(lookup)
    node = expr.Value(True, types.Bool())
    out = node.accept(eb)
    assert isinstance(out, ast.BooleanLiteral)

def test_expr_builder_visit_value_uint_s0_60():
    lookup = lambda v: ast.Identifier('x')
    eb = _ExprBuilder(lookup)
    node = expr.Value(5, types.Uint(8))
    out = node.accept(eb)
    assert isinstance(out, ast.IntegerLiteral)
    assert out.value == 5

def test_expr_builder_visit_value_float_s0_61():
    lookup = lambda v: ast.Identifier('x')
    eb = _ExprBuilder(lookup)
    node = expr.Value(1.5, types.Float())
    out = node.accept(eb)
    assert isinstance(out, ast.FloatLiteral)

def test_expr_builder_visit_cast_implicit_s0_62():
    lookup = lambda v: ast.Identifier('x')
    eb = _ExprBuilder(lookup)
    node = expr.Cast(expr.Value(True, types.Bool()), types.Bool(), implicit=True)
    out = node.accept(eb)
    assert isinstance(out, ast.BooleanLiteral)

def test_expr_builder_visit_cast_explicit_s0_63():
    lookup = lambda v: ast.Identifier('x')
    eb = _ExprBuilder(lookup)
    node = expr.Cast(expr.Value(True, types.Bool()), types.Uint(8), implicit=False)
    out = node.accept(eb)
    assert isinstance(out, ast.Cast)

def test_known_includes_stdgates_has_expected_gates_s0_64():
    std = _KNOWN_INCLUDES['stdgates.inc']
    for name in ('x', 'y', 'z', 'h', 'cx', 'ccx', 'swap', 'rx', 'ry', 'rz'):
        assert name in std

def test_builtin_gates_contains_u_s0_65():
    assert 'U' in _BUILTIN_GATES

def test_exporter_roundtrip_parameterized_circuit_s0_66():
    qc = QuantumCircuit(2)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    qc.cx(0, 1)
    out = Exporter().dumps(qc)
    assert 'input float[64] theta;' in out
    assert 'rx(' in out

def test_exporter_roundtrip_with_box_s0_67():
    qc = QuantumCircuit(1)
    body = QuantumCircuit(1)
    body.x(0)
    qc.append(BoxOp(body, duration=100, unit='ns'), [0])
    out = Exporter().dumps(qc)
    assert 'box' in out

def test_exporter_roundtrip_with_delay_s0_68():
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    out = Exporter().dumps(qc)
    assert 'delay[' in out

def test_exporter_roundtrip_with_barrier_reset_s0_69():
    qc = QuantumCircuit(2)
    qc.barrier()
    qc.reset(0)
    out = Exporter().dumps(qc)
    assert 'barrier' in out
    assert 'reset' in out

def test_exporter_roundtrip_with_implicit_defcal_s0_70():
    qc = QuantumCircuit(1)
    from qiskit.circuit import Gate as QGate
    g = QGate('mygate', 1, [])
    qc.append(g, [0])
    d = DefcalInstruction(name='mygate', parameters=0, qubits=1, return_type=None)
    out = Exporter(implicit_defcals={'mygate': d}).dumps(qc)
    assert 'mygate' in out

def test_exporter_roundtrip_with_io_vars_s0_71():
    qc = QuantumCircuit(1)
    var = expr.Var.new('myvar', types.Bool())
    qc.add_input(var)
    qc.h(0)
    out = Exporter().dumps(qc)
    assert 'input bool myvar;' in out

def test_exporter_roundtrip_with_declared_vars_s0_72():
    qc = QuantumCircuit(1)
    var = expr.Var.new('myvar', types.Bool())
    qc.add_var(var, expr.lift(True))
    out = Exporter().dumps(qc)
    assert 'bool myvar' in out

def test_exporter_roundtrip_with_store_s0_73():
    qc = QuantumCircuit(1)
    var = expr.Var.new('v', types.Bool())
    qc.add_var(var, expr.lift(False))
    qc.store(var, expr.lift(True))
    out = Exporter().dumps(qc)
    assert 'v = true;' in out

def test_exporter_roundtrip_with_annotation_no_handler_raises_s0_74():
    from qiskit.circuit import Annotation
    qc = QuantumCircuit(1)
    body = QuantumCircuit(1)
    body.x(0)
    box = BoxOp(body, annotations=[Annotation('my.namespace', 'payload')])
    qc.append(box, [0])
    with pytest.raises(QASM3ExporterError):
        Exporter().dumps(qc)

def test_exporter_roundtrip_with_uint_var_s0_75():
    qc = QuantumCircuit(1)
    var = expr.Var.new('u', types.Uint(8))
    qc.add_var(var, expr.lift(5, types.Uint(8)))
    out = Exporter().dumps(qc)
    assert 'uint[8] u' in out

def test_exporter_roundtrip_with_float_var_s0_76():
    qc = QuantumCircuit(1)
    var = expr.Var.new('f', types.Float())
    qc.add_var(var, expr.lift(1.5, types.Float()))
    out = Exporter().dumps(qc)
    assert 'float[64] f' in out

def test_exporter_roundtrip_with_cast_s0_77():
    qc = QuantumCircuit(1)
    var = expr.Var.new('u', types.Uint(8))
    qc.add_var(var, expr.lift(5, types.Uint(8)))
    qc.store(var, expr.Cast(expr.lift(True), types.Uint(8), implicit=False))
    out = Exporter().dumps(qc)
    assert 'uint[8](true)' in out

def test_exporter_roundtrip_with_standalone_var_s0_78():
    qc = QuantumCircuit(1)
    var = expr.Var.new('b', types.Bool())
    qc.add_var(var, expr.lift(True))
    qc.store(var, var)
    out = Exporter().dumps(qc)
    assert 'b = b;' in out

def test_exporter_roundtrip_with_uint_value_s0_79():
    qc = QuantumCircuit(1)
    var = expr.Var.new('u', types.Uint(8))
    qc.add_var(var, expr.lift(5, types.Uint(8)))
    qc.store(var, expr.lift(10, types.Uint(8)))
    out = Exporter().dumps(qc)
    assert 'u = 10;' in out

def test_exporter_roundtrip_with_float_value_s0_80():
    qc = QuantumCircuit(1)
    var = expr.Var.new('f', types.Float())
    qc.add_var(var, expr.lift(1.5, types.Float()))
    qc.store(var, expr.lift(2.5, types.Float()))
    out = Exporter().dumps(qc)
    assert 'f = 2.5;' in out

def test_exporter_roundtrip_with_bool_value_s0_81():
    qc = QuantumCircuit(1)
    var = expr.Var.new('b', types.Bool())
    qc.add_var(var, expr.lift(True))
    qc.store(var, expr.lift(False))
    out = Exporter().dumps(qc)
    assert 'b = false;' in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_s0_82():
    qc = QuantumCircuit(1)
    qc.rx(math.pi, 0)
    out = Exporter().dumps(qc)
    assert 'pi' in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_disable_constants_s0_83():
    qc = QuantumCircuit(1)
    qc.rx(math.pi, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_2_s0_84():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 2, 0)
    out = Exporter().dumps(qc)
    assert 'pi/2' in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_2_disable_constants_s0_85():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 2, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_4_s0_86():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 4, 0)
    out = Exporter().dumps(qc)
    assert 'pi/4' in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_4_disable_constants_s0_87():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 4, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_8_s0_88():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 8, 0)
    out = Exporter().dumps(qc)
    assert 'pi/8' in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_8_disable_constants_s0_89():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 8, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_16_s0_90():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 16, 0)
    out = Exporter().dumps(qc)
    assert 'pi/16' in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_16_disable_constants_s0_91():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 16, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_32_s0_92():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 32, 0)
    out = Exporter().dumps(qc)
    assert 'pi/32' in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_32_disable_constants_s0_93():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 32, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_64_s0_94():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 64, 0)
    out = Exporter().dumps(qc)
    assert 'pi/64' in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_64_disable_constants_s0_95():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 64, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_128_disable_constants_s0_96():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 128, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_256_disable_constants_s0_97():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 256, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_512_disable_constants_s0_98():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 512, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_1024_disable_constants_s0_99():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 1024, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_2048_disable_constants_s0_100():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 2048, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_4096_disable_constants_s0_101():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 4096, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_8192_disable_constants_s0_102():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 8192, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_16384_disable_constants_s0_103():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 16384, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_32768_disable_constants_s0_104():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 32768, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_65536_disable_constants_s0_105():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 65536, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_131072_disable_constants_s0_106():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 131072, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_262144_disable_constants_s0_107():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 262144, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_524288_disable_constants_s0_108():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 524288, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_1048576_disable_constants_s0_109():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 1048576, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_2097152_disable_constants_s0_110():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 2097152, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_4194304_disable_constants_s0_111():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 4194304, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_8388608_disable_constants_s0_112():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 8388608, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_16777216_disable_constants_s0_113():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 16777216, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_33554432_disable_constants_s0_114():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 33554432, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_67108864_disable_constants_s0_115():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 67108864, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_134217728_disable_constants_s0_116():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 134217728, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_268435456_disable_constants_s0_117():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 268435456, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_536870912_disable_constants_s0_118():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 536870912, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_1073741824_disable_constants_s0_119():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 1073741824, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_exporter_roundtrip_with_parameter_expression_in_gate_pi_over_2147483648_disable_constants_s0_120():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 2147483648, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

# === Segment 1 ===
import io
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Qubit, Clbit, Gate, Measure, Reset, Barrier, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import IfElseOp, ForLoopOp, WhileLoopOp, SwitchCaseOp, BoxOp
from qiskit.qasm3.exporter import Exporter, QASM3Builder, SymbolTable, GateInfo, DefcalInstruction, BuildScope, _gate_canonical_form, _build_ast_type, _lift_condition, _infer_variable_declaration, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _KNOWN_INCLUDES, _BUILTIN_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def _make_builder_s1(qc, **kwargs):
    defaults = dict(includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    defaults.update(kwargs)
    return QASM3Builder(qc, **defaults)

def test_builder_hoist_classical_register_declarations_s1_1():
    qc = QuantumCircuit(1, 2)
    b = _make_builder_s1(qc)
    b.hoist_classical_register_declarations()
    assert len(b._global_classical_forward_declarations) >= 1

def test_builder_build_quantum_declarations_loose_qubits_s1_2():
    qc = QuantumCircuit(2)
    qc.add_bits([Qubit()])
    b = _make_builder_s1(qc)
    decls = b.build_quantum_declarations()
    assert len(decls) == 2

def test_builder_build_aliases_s1_3():
    qc = QuantumCircuit(2)
    b = _make_builder_s1(qc)
    b.build_quantum_declarations()
    aliases = b.build_aliases([qc.qregs[0]])
    assert len(aliases) == 1
    assert isinstance(aliases[0], ast.AliasStatement)

# === Segment 2 ===
import io
import math
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Qubit, Clbit, Gate, Measure, Reset, Barrier, Delay, QuantumCircuit
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import IfElseOp, ForLoopOp, WhileLoopOp, SwitchCaseOp, BoxOp
from qiskit.circuit.library import CXGate, XGate, HGate, UGate, CZGate
from qiskit.qasm3.exporter import Exporter, QASM3Builder, SymbolTable, GateInfo, DefcalInstruction, BuildScope, _gate_canonical_form, _build_ast_type, _lift_condition, _infer_variable_declaration, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _KNOWN_INCLUDES, _BUILTIN_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def _make_builder_s2(qc, **kwargs):
    defaults = dict(includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    defaults.update(kwargs)
    return QASM3Builder(qc, **defaults)

def test_define_gate_cx_special_case_s2_1():
    """CXGate with ctrl_state 1 is treated specially (no definition emitted)."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.cx(0, 1)
    builder = _make_builder_s2(qc)
    ident = builder.define_gate(CXGate())
    assert isinstance(ident, ast.Identifier)
    assert builder.symbols.get_gate(CXGate()) is not None

def test_dumps_for_loop_s2_2():
    """Full export of a circuit with a for loop."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    body = QuantumCircuit(qr, cr)
    body.x(0)
    qc.for_loop(range(3), None, body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'for' in out

def test_dumps_custom_gate_definition_s2_3():
    """Full export of a circuit with a custom gate definition."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    custom = QuantumCircuit(2, name='my_gate')
    custom.h(0)
    custom.cx(0, 1)
    gate = custom.to_gate()
    qc.append(gate, [0, 1])
    out = Exporter().dumps(qc)
    assert 'gate my_gate' in out

def test_dumps_parameterized_gate_definition_s2_4():
    """Full export of a circuit with a parameterized custom gate."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    theta = Parameter('theta')
    custom = QuantumCircuit(1, name='rot_gate')
    custom.rx(theta, 0)
    gate = custom.to_gate()
    qc.append(gate, [0])
    out = Exporter().dumps(qc)
    assert 'gate rot_gate' in out
    assert 'theta' in out

# === Segment 3 ===
import io
import math
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Qubit, Clbit, Gate, Measure, Reset, Barrier, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import IfElseOp, ForLoopOp, WhileLoopOp, SwitchCaseOp, BoxOp
from qiskit.qasm3.exporter import Exporter, QASM3Builder, SymbolTable, GateInfo, DefcalInstruction, BuildScope, _gate_canonical_form, _build_ast_type, _lift_condition, _infer_variable_declaration, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _KNOWN_INCLUDES, _BUILTIN_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def _make_builder_s3(qc, **kwargs):
    defaults = dict(includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    defaults.update(kwargs)
    return QASM3Builder(qc, **defaults)

def test_escaped_declarable_name_allow_rename_invalid_identifier_s3_1():
    """When allow_rename=True and the name is not a valid identifier, it should be renamed."""
    symbols = SymbolTable()
    result = symbols.escaped_declarable_name('bad name', allow_rename=True)
    assert isinstance(result, str)
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch(result) is not None
    assert result != 'bad name'

def test_escaped_declarable_name_allow_rename_reserved_keyword_s3_2():
    """A reserved keyword must be renamed when allow_rename=True."""
    symbols = SymbolTable()
    assert 'if' in _RESERVED_KEYWORDS
    result = symbols.escaped_declarable_name('if', allow_rename=True)
    assert isinstance(result, str)
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch(result) is not None
    assert result != 'if'

def test_escaped_declarable_name_no_rename_invalid_raises_s3_3():
    """When allow_rename=False and the name is invalid, a QASM3ExporterError is raised."""
    symbols = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        symbols.escaped_declarable_name('bad name', allow_rename=False)

def test_escaped_declarable_name_no_rename_reserved_raises_s3_4():
    """When allow_rename=False and the name is a reserved keyword, raise."""
    symbols = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        symbols.escaped_declarable_name('if', allow_rename=False)

def test_escaped_declarable_name_valid_returns_same_s3_5():
    """A valid, non-reserved name should be returned unchanged."""
    symbols = SymbolTable()
    result = symbols.escaped_declarable_name('my_var', allow_rename=True)
    assert result == 'my_var'

def test_escaped_declarable_name_unique_avoids_defined_s3_6():
    """With unique=True, a name already defined must be renamed."""
    symbols = SymbolTable()
    symbols.register_variable('taken', object(), allow_rename=True)
    result = symbols.escaped_declarable_name('taken', allow_rename=True, unique=True)
    assert result != 'taken'
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch(result) is not None

def test_build_if_statement_condition_expression_s3_7():
    """The condition should be a lifted expression referencing the classical register."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    body = QuantumCircuit(qr, cr)
    body.h(0)
    qc.if_test((cr, 2), body, [qr[0]], [cr[0], cr[1]])
    builder = _make_builder_s3(qc)
    builder.build_program()
    if_instr = next((i for i in qc.data if isinstance(i.operation, IfElseOp)))
    stmt = builder.build_if_statement(if_instr)
    assert isinstance(stmt.condition, ast.Expression)

# === Segment 4 ===
import io
import math
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Qubit, Clbit, Gate, Measure, Reset, Barrier, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import IfElseOp, ForLoopOp, WhileLoopOp, SwitchCaseOp, BoxOp
from qiskit.qasm3.exporter import Exporter, QASM3Builder, SymbolTable, GateInfo, DefcalInstruction, BuildScope, _gate_canonical_form, _build_ast_type, _lift_condition, _infer_variable_declaration, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _KNOWN_INCLUDES, _BUILTIN_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def _make_builder_s4(qc, **kwargs):
    defaults = dict(includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    defaults.update(kwargs)
    return QASM3Builder(qc, **defaults)

def test_escaped_declarable_name_no_rename_invalid_raises_s4_1():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('1bad-name', allow_rename=False)

def test_escaped_declarable_name_no_rename_reserved_raises_s4_2():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('if', allow_rename=False)

def test_build_quantum_declarations_no_layout_s4_3():
    qc = QuantumCircuit(QuantumRegister(3, 'q'), ClassicalRegister(2, 'c'))
    builder = _make_builder_s4(qc)
    decls = builder.build_quantum_declarations()
    assert isinstance(decls, list)
    assert len(decls) == 1
    assert isinstance(decls[0], ast.QuantumDeclaration)

def test_build_quantum_declarations_with_layout_s4_4():
    qc = QuantumCircuit(QuantumRegister(2, 'q'))
    from qiskit.transpiler import Layout
    layout = Layout({qc.qubits[0]: 0, qc.qubits[1]: 1})
    qc._layout = layout
    builder = _make_builder_s4(qc)
    decls = builder.build_quantum_declarations()
    assert isinstance(decls, list)
    for i, bit in enumerate(qc.qubits):
        ident = builder.symbols.get_variable(bit)
        assert isinstance(ident, ast.Identifier)
        assert ident.string == f'${i}'

# === Segment 5 ===
import io
import math
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Qubit, Clbit, Gate, Measure, Reset, Barrier, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import IfElseOp, ForLoopOp, WhileLoopOp, SwitchCaseOp, BoxOp
from qiskit.qasm3.exporter import Exporter, QASM3Builder, SymbolTable, GateInfo, DefcalInstruction, BuildScope, _gate_canonical_form, _build_ast_type, _lift_condition, _infer_variable_declaration, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _KNOWN_INCLUDES, _BUILTIN_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def test_fceg_r1_complex_phase_statevector_roundtrip_s5_1():
    """[I1]+[O1]: complex-phase statevector prepared by a phase-rich circuit
    must round-trip through QASM3 export with the same unitary action."""
    theta = 0.37
    phi = 0.73
    qc = QuantumCircuit(2)
    qc.ry(theta, 0)
    qc.rz(phi, 0)
    qc.cx(0, 1)
    qc.ry(0.5 * theta, 1)
    qc.rz(0.5 * phi, 1)
    out = Exporter().dumps(qc)
    assert 'OPENQASM 3' in out
    assert '0.37' in out or '0.369' in out or '0.370' in out
    from qiskit import qasm3
    qc2 = qasm3.loads(out)
    from qiskit.quantum_info import Operator
    U1 = Operator(qc).data
    U2 = Operator(qc2).data
    d = U1.shape[0]
    overlap = abs(np.trace(U1.conj().T @ U2)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_complex_mixed_density_matrix_gate_export_s5_2():
    """[I2]+[O1]: a circuit whose unitary is a generic complex unitary (from
    QR of a complex Ginibre matrix) must export with the same unitary action."""
    rng = np.random.default_rng(42)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qc = QuantumCircuit(1)
    qc.unitary(U, [0], label='Ugen')
    out = Exporter(basis_gates=('U',)).dumps(qc)
    assert 'OPENQASM 3' in out
    from qiskit import qasm3
    qc2 = qasm3.loads(out)
    from qiskit.quantum_info import Operator
    U1 = Operator(qc).data
    U2 = Operator(qc2).data
    overlap = abs(np.trace(U1.conj().T @ U2)) / U1.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_nonhermitian_operator_symbol_table_s5_3():
    """[I4]+[O1]: registering a generic (non-Hermitian) gate in the SymbolTable
    must produce a stable identifier and a GateInfo with the canonical form."""
    st = SymbolTable()
    from qiskit.circuit.library import UGate
    p = Parameter('p0')
    g = UGate(p, 0.37, 0.73)
    ident = st.register_gate_without_definition('mygate', g)
    assert isinstance(ident, ast.Identifier)
    assert ident.string == 'mygate'
    info = st.gates['mygate']
    assert isinstance(info, GateInfo)
    assert info.canonical is not None
    got = st.get_gate(g)
    assert got is not None
    assert got.string == 'mygate'

def test_fceg_r1_noncommuting_pair_export_s5_4():
    """[I5]+[O1]: a circuit with non-commuting complex-phase gates must export
    both gates and round-trip with the same unitary action."""
    qc = QuantumCircuit(1)
    qc.rx(0.37, 0)
    qc.rz(0.73, 0)
    qc.rx(0.11, 0)
    out = Exporter().dumps(qc)
    assert 'OPENQASM 3' in out
    assert 'rx' in out
    assert 'rz' in out
    from qiskit import qasm3
    qc2 = qasm3.loads(out)
    from qiskit.quantum_info import Operator
    U1 = Operator(qc).data
    U2 = Operator(qc2).data
    overlap = abs(np.trace(U1.conj().T @ U2)) / U1.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_phase_rich_circuit_odd_y_pauli_s5_5():
    """[I6]+[O1]: a phase-rich 2-qubit circuit with incommensurate angles must
    export and round-trip; the odd-Y Pauli expectation is preserved."""
    qc = QuantumCircuit(2)
    qc.ry(0.37, 0)
    qc.rz(0.73, 0)
    qc.cx(0, 1)
    qc.ry(0.11, 1)
    qc.rz(0.29, 1)
    out = Exporter().dumps(qc)
    assert 'OPENQASM 3' in out
    from qiskit import qasm3
    qc2 = qasm3.loads(out)
    from qiskit.quantum_info import Operator, Pauli
    U1 = Operator(qc).data
    U2 = Operator(qc2).data
    overlap = abs(np.trace(U1.conj().T @ U2)) / U1.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    P = Pauli('IY')
    exp1 = np.real(np.trace(U1.conj().T @ P.to_matrix() @ U1)) / U1.shape[0]
    exp2 = np.real(np.trace(U2.conj().T @ P.to_matrix() @ U2)) / U2.shape[0]
    np.testing.assert_allclose(exp1, exp2, rtol=1e-06, atol=1e-07)

def test_fceg_r1_symbol_table_escaping_invariance_s5_6():
    """[I1]+[O2]: escaped_declarable_name must be invariant under repeated calls
    for a valid identifier, and must rename invalid identifiers deterministically."""
    st = SymbolTable()
    assert st.escaped_declarable_name('U', allow_rename=True) == 'U'
    out = st.escaped_declarable_name('1bad-name', allow_rename=True)
    assert out.startswith('_')
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch(out) is not None
    out2 = st.escaped_declarable_name('gate', allow_rename=True)
    assert out2 != 'gate'
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch(out2) is not None

def test_fceg_r1_lift_condition_preserves_expression_s5_7():
    """[I5]+[O1]: _lift_condition on an already-lifted expr.Expr must return it
    unchanged; on a legacy condition it must produce an equivalent expression."""
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(QuantumRegister(1, 'q'), cr)
    legacy = (cr[0], 1)
    lifted = _lift_condition(legacy)
    assert isinstance(lifted, expr.Expr)
    assert _lift_condition(lifted) is lifted

# === Segment 6 ===
import io
import math
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Qubit, Clbit, Gate, Measure, Reset, Barrier, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import IfElseOp, ForLoopOp, WhileLoopOp, SwitchCaseOp, BoxOp
from qiskit.qasm3.exporter import Exporter, QASM3Builder, SymbolTable, GateInfo, DefcalInstruction, BuildScope, _gate_canonical_form, _build_ast_type, _lift_condition, _infer_variable_declaration, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _KNOWN_INCLUDES, _BUILTIN_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def test_fceg_r1_generic_complex_unitary_canonical_form_s6_1():
    """[I3]+[O3]: _gate_canonical_form on a standard gate returns the canonical
    standard gate with fixed parameters, and is idempotent."""
    from qiskit.circuit.library import UGate, RXGate, CXGate
    p = Parameter('p0')
    g = UGate(p, 0.37, 0.73)
    canon = _gate_canonical_form(g)
    assert isinstance(canon, UGate)
    assert canon.params[0].name == 'p0'
    canon2 = _gate_canonical_form(canon)
    assert canon2 == canon
    cx = CXGate(ctrl_state=0)
    canon_cx = _gate_canonical_form(cx)
    assert canon_cx.ctrl_state == 0

# === Segment 7 ===
import io
import math
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Qubit, Clbit, Gate, Measure, Reset, Barrier, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import IfElseOp, ForLoopOp, WhileLoopOp, SwitchCaseOp, BoxOp
from qiskit.qasm3.exporter import Exporter, QASM3Builder, SymbolTable, GateInfo, DefcalInstruction, BuildScope, _gate_canonical_form, _build_ast_type, _lift_condition, _infer_variable_declaration, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _KNOWN_INCLUDES, _BUILTIN_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def test_fceg_r2_dumps_matches_dump_stream_s7_1():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.measure([0, 1], [0, 1])
    exporter = Exporter()
    s1 = exporter.dumps(qc)
    buf = io.StringIO()
    exporter.dump(qc, buf)
    s2 = buf.getvalue()
    assert s1 == s2
    assert 'OPENQASM 3' in s1
    assert 'stdgates.inc' in s1

def test_fceg_r2_disable_constants_differential_s7_2():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 2, 0)
    with_consts = Exporter(disable_constants=False).dumps(qc)
    without_consts = Exporter(disable_constants=True).dumps(qc)
    assert 'pi/2' in with_consts
    assert 'pi/2' not in without_consts
    assert with_consts.startswith('OPENQASM 3')
    assert without_consts.startswith('OPENQASM 3')

def test_fceg_r2_escaped_declarable_name_boundaries_s7_3():
    st = SymbolTable()
    assert st.escaped_declarable_name('foo', allow_rename=False) == 'foo'
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('gate', allow_rename=False)
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('1bad', allow_rename=False)
    renamed = st.escaped_declarable_name('1bad', allow_rename=True)
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch(renamed)
    assert renamed.startswith('_')
    st.register_variable('x', object(), allow_rename=False)
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('x', allow_rename=False)
    st2 = SymbolTable()
    st2.register_gate_without_definition('mygate', None)
    with pytest.raises(QASM3ExporterError):
        st2.escaped_declarable_name('mygate', allow_rename=False)

def test_fceg_r2_register_variable_hardware_qubit_s7_4():
    st = SymbolTable()
    obj = object()
    ident = st.register_variable('$0', obj, allow_rename=False, allow_hardware_qubit=True)
    assert ident.string == '$0'
    assert st.get_variable(obj).string == '$0'
    st2 = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        st2.register_variable('$0', object(), allow_rename=False)

def test_fceg_r2_build_integer_boundary_s7_5():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    node = builder.build_integer(5)
    assert isinstance(node, ast.IntegerLiteral)
    assert node.value == 5
    with pytest.raises(QASM3ExporterError):
        builder.build_integer(1.5)
    with pytest.raises(QASM3ExporterError):
        builder.build_integer('3')

def test_fceg_r2_build_duration_units_s7_6():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    assert builder.build_duration(None, 'ns') is None
    ns = builder.build_duration(100, 'ns')
    assert isinstance(ns, ast.DurationLiteral)
    assert ns.value == 100
    assert ns.unit == ast.DurationUnit.NANOSECOND
    ps = builder.build_duration(1000, 'ps')
    assert isinstance(ps, ast.DurationLiteral)
    assert ps.value == 1.0
    assert ps.unit == ast.DurationUnit.NANOSECOND
    us = builder.build_duration(2, 'us')
    assert us.unit == ast.DurationUnit.MICROSECOND
    assert us.value == 2
    ms = builder.build_duration(3, 'ms')
    assert ms.unit == ast.DurationUnit.MILLISECOND
    s = builder.build_duration(4, 's')
    assert s.unit == ast.DurationUnit.SECOND
    dt = builder.build_duration(5, 'dt')
    assert dt.unit == ast.DurationUnit.SAMPLE

def test_fceg_r2_gate_canonical_form_idempotent_s7_7():
    from qiskit.circuit.library import XGate, CXGate, RXGate, CPhaseGate
    for gate in (XGate(), CXGate(), RXGate(0.37), CPhaseGate(0.73)):
        canon = _gate_canonical_form(gate)
        canon2 = _gate_canonical_form(canon)
        assert canon2 == canon
        assert canon._standard_gate == gate._standard_gate
    cx0 = CXGate(ctrl_state=0)
    cx1 = CXGate(ctrl_state=1)
    assert _gate_canonical_form(cx0) != _gate_canonical_form(cx1)

def test_fceg_r2_symbol_table_get_gate_roundtrip_s7_8():
    from qiskit.circuit.library import XGate, CXGate
    st = SymbolTable()
    ident = st.register_gate_without_definition('x', XGate())
    assert ident.string == 'x'
    got = st.get_gate(XGate())
    assert got is not None
    assert got.string == 'x'
    assert st.get_gate(CXGate()) is None
    st.register_gate_without_definition('cx', CXGate())
    got_cx = st.get_gate(CXGate())
    assert got_cx is not None
    assert got_cx.string == 'cx'

# === Segment 8 ===
import io
import math
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Qubit, Clbit, Gate, Measure, Reset, Barrier, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import IfElseOp, ForLoopOp, WhileLoopOp, SwitchCaseOp, BoxOp
from qiskit.qasm3.exporter import Exporter, QASM3Builder, SymbolTable, GateInfo, DefcalInstruction, BuildScope, _gate_canonical_form, _build_ast_type, _lift_condition, _infer_variable_declaration, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _KNOWN_INCLUDES, _BUILTIN_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures

def test_fceg_r2_allow_aliasing_differential_s8_1():
    qreg = QuantumRegister(2, 'q')
    qreg2 = QuantumRegister(bits=qreg[:], name='q2')
    qc = QuantumCircuit(qreg, qreg2)
    qc.h(0)
    with pytest.raises(QASM3ExporterError):
        Exporter(allow_aliasing=False).dumps(qc)
    out = Exporter(allow_aliasing=True).dumps(qc)
    assert 'let' in out
    assert 'OPENQASM 3' in out

def test_fceg_r2_alias_classical_registers_legacy_kwarg_s8_2():
    creg = ClassicalRegister(2, 'c')
    creg2 = ClassicalRegister(bits=creg[:], name='c2')
    qc = QuantumCircuit(QuantumRegister(2, 'q'), creg, creg2)
    qc.measure(0, creg[0])
    e_true = Exporter(alias_classical_registers=True)
    assert e_true.allow_aliasing is True
    out = e_true.dumps(qc)
    assert 'let' in out
    e_false = Exporter(alias_classical_registers=False)
    assert e_false.allow_aliasing is False
    with pytest.raises(QASM3ExporterError):
        e_false.dumps(qc)
    e_override = Exporter(alias_classical_registers=False, allow_aliasing=True)
    assert e_override.allow_aliasing is True
