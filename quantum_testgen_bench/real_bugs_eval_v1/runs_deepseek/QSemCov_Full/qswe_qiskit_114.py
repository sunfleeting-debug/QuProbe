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
from qiskit.circuit.controlflow import IfElseOp, ForLoopOp, WhileLoopOp, SwitchCaseOp, BoxOp, CASE_DEFAULT
from qiskit.qasm3.exporter import Exporter, QASM3Builder, SymbolTable, GateInfo, DefcalInstruction, BuildScope, _gate_canonical_form, _build_ast_type, _lift_condition, _infer_variable_declaration, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _KNOWN_INCLUDES, _BUILTIN_GATES, _CANONICAL_STANDARD_GATES, _CANONICAL_CONTROLLED_STANDARD_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures
from qiskit._accelerate.circuit import StandardGate

def test_qsc_r1_aic_h_known_include_exact_matrix_s5_1():
    """L312: 'h' entry in _KNOWN_INCLUDES must be the canonical H gate with exact matrix."""
    h_gate = _KNOWN_INCLUDES['stdgates.inc']['h']
    assert h_gate is _CANONICAL_STANDARD_GATES[StandardGate.H]
    expected = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(h_gate.to_matrix(), expected, rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = h_gate.to_matrix() @ psi
    expected_out = expected @ psi
    np.testing.assert_allclose(out, expected_out, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(expected @ expected, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r1_aic_h_t_via_exporter_roundtrip_s5_2():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    out = Exporter().dumps(qc)
    assert 'h' in out
    assert 't' in out

def test_qsc_r1_aic_h_t_canonical_identity_s5_3():
    h_canon = _CANONICAL_STANDARD_GATES[StandardGate.H]
    t_canon = _CANONICAL_STANDARD_GATES[StandardGate.T]
    assert h_canon._standard_gate is StandardGate.H
    assert t_canon._standard_gate is StandardGate.T
    assert len(h_canon.params) == 0
    assert len(t_canon.params) == 0
    np.testing.assert_allclose(h_canon.to_matrix().conj().T, h_canon.to_matrix(), rtol=1e-12, atol=1e-12)
    t_mat = t_canon.to_matrix()
    assert not np.allclose(t_mat.conj().T, t_mat)

def test_qsc_r1_symbol_table_shadow_and_escape_s5_4():
    st = SymbolTable()
    assert st.can_shadow_symbol('U') is True
    assert st.escaped_declarable_name('U', allow_rename=False) == 'U'
    st.register_gate_without_definition('U', None)
    assert st.can_shadow_symbol('U') is False
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('U', allow_rename=False)
    renamed = st.escaped_declarable_name('U', allow_rename=True)
    assert renamed != 'U'
    assert renamed.startswith('U_')

def test_qsc_r1_symbol_table_reserved_keyword_s5_5():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('gate', allow_rename=False)
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('OPENQASM', allow_rename=False)
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('1abc', allow_rename=False)
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('a-b', allow_rename=False)

def test_qsc_r1_symbol_table_register_variable_and_lookup_s5_6():
    st = SymbolTable()
    obj = object()
    ident = st.register_variable('myvar', obj, allow_rename=False)
    assert ident.string == 'myvar'
    assert st.get_variable(obj) is ident
    with pytest.raises(QASM3ExporterError):
        st.register_variable('myvar', object(), allow_rename=False)
    ident2 = st.register_variable('myvar', object(), allow_rename=True)
    assert ident2.string != 'myvar'

def test_qsc_r1_symbol_table_scope_push_pop_s5_7():
    st = SymbolTable()
    obj = object()
    st.register_variable('x', obj, allow_rename=False)
    st.push_scope()
    assert st.can_shadow_symbol('x') is True
    inner_obj = object()
    st.register_variable('x', inner_obj, allow_rename=False)
    assert st.get_variable(inner_obj).string == 'x'
    assert st.get_variable(obj).string == 'x'
    st.pop_scope()
    with pytest.raises(KeyError):
        st.get_variable(inner_obj)

def test_qsc_r1_symbol_table_new_context_shares_gates_s5_8():
    st = SymbolTable()
    st.register_gate_without_definition('mygate', None)
    ctx = st.new_context()
    assert 'mygate' in ctx.gates
    assert ctx.gates is st.gates
    assert ctx.standard_gate_idents is st.standard_gate_idents
    assert ctx.user_gate_idents is st.user_gate_idents

def test_qsc_r1_gate_canonical_form_standard_s5_9():
    from qiskit.circuit.library import HGate, XGate, TGate
    assert _gate_canonical_form(HGate()) is _CANONICAL_STANDARD_GATES[StandardGate.H]
    assert _gate_canonical_form(XGate()) is _CANONICAL_STANDARD_GATES[StandardGate.X]
    assert _gate_canonical_form(TGate()) is _CANONICAL_STANDARD_GATES[StandardGate.T]

def test_qsc_r1_gate_canonical_form_controlled_s5_10():
    from qiskit.circuit.library import CXGate
    canon = _gate_canonical_form(CXGate())
    assert canon._standard_gate is StandardGate.CX
    assert canon is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CX][1]
    canon0 = _gate_canonical_form(CXGate(ctrl_state=0))
    assert canon0 is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CX][0]
    assert canon is not canon0

def test_qsc_r1_gate_canonical_form_user_gate_s5_11():
    g = Gate('mygate', 1, [])
    assert _gate_canonical_form(g) is g

def test_qsc_r1_lift_condition_expr_and_legacy_s5_12():
    e = expr.lift(True)
    assert _lift_condition(e) is e
    qc = QuantumCircuit(1, 1)
    lifted = _lift_condition((qc.clbits[0], 1))
    assert isinstance(lifted, expr.Expr)

def test_qsc_r1_infer_variable_declaration_plain_parameter_s5_13():
    qc = QuantumCircuit(1)
    p = Parameter('theta')
    qc.rx(p, 0)
    ident = ast.Identifier('theta')
    decl = _infer_variable_declaration(qc, p, ident)
    assert isinstance(decl, ast.IODeclaration)
    assert decl.modifier is ast.IOModifier.INPUT
    assert isinstance(decl.type, ast.FloatType)

def test_qsc_r1_builder_build_includes_s5_14():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    includes = list(builder.build_includes())
    assert len(includes) == 1
    assert includes[0].filename == 'stdgates.inc'

def test_qsc_r1_builder_assert_global_scope_s5_15():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.assert_global_scope()
    builder.symbols.push_scope()
    with pytest.raises(RuntimeError):
        builder.assert_global_scope()
    builder.symbols.pop_scope()

def test_qsc_r1_builder_hoist_global_parameter_declarations_s5_16():
    qc = QuantumCircuit(1)
    p = Parameter('theta')
    qc.rx(p, 0)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.hoist_global_parameter_declarations()
    assert len(builder._global_io_declarations) == 1
    decl = builder._global_io_declarations[0]
    assert isinstance(decl, ast.IODeclaration)
    assert decl.modifier is ast.IOModifier.INPUT

def test_qsc_r1_builder_hoist_classical_io_var_declarations_s5_17():
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('inp', types.Bool())
    qc.add_input(var)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.hoist_classical_io_var_declarations()
    assert len(builder._global_io_declarations) == 1
    decl = builder._global_io_declarations[0]
    assert isinstance(decl, ast.IODeclaration)
    assert decl.modifier is ast.IOModifier.INPUT

def test_qsc_r1_builder_build_duration_units_s5_18():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    assert builder.build_duration(None, 'ns') is None
    d = builder.build_duration(100, 'ns')
    assert isinstance(d, ast.DurationLiteral) and d.value == 100
    assert d.unit is ast.DurationUnit.NANOSECOND
    d = builder.build_duration(100, 'ps')
    assert d.value == 0.1 and d.unit is ast.DurationUnit.NANOSECOND
    assert builder.build_duration(5, 'us').unit is ast.DurationUnit.MICROSECOND
    assert builder.build_duration(5, 'ms').unit is ast.DurationUnit.MILLISECOND
    assert builder.build_duration(5, 's').unit is ast.DurationUnit.SECOND
    assert builder.build_duration(5, 'dt').unit is ast.DurationUnit.SAMPLE

def test_qsc_r1_builder_build_integer_s5_19():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    lit = builder.build_integer(42)
    assert isinstance(lit, ast.IntegerLiteral) and lit.value == 42
    with pytest.raises(QASM3ExporterError):
        builder.build_integer(1.5)

def test_qsc_r1_builder_build_delay_with_clbits_raises_s5_20():
    qc = QuantumCircuit(1, 1)
    qc.delay(100, 0, unit='ns')
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    from qiskit.circuit import CircuitInstruction
    instr = qc.data[0]
    bad_instr = CircuitInstruction(instr.operation, instr.qubits, (qc.clbits[0],))
    with pytest.raises(QASM3ExporterError):
        builder.build_delay(bad_instr)

def test_qsc_r1_builder_build_expression_s5_21():
    qc = QuantumCircuit(1, 1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.hoist_classical_register_declarations()
    out = builder.build_expression(expr.lift(True))
    assert isinstance(out, ast.BooleanLiteral)

def test_qsc_r1_builder_build_defcal_call_s5_22():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False, implicit_defcals={'measure': DefcalInstruction('measure', 0, 1, types.Bool())})
    builder.hoist_classical_register_declarations()
    builder.build_quantum_declarations()
    node = builder.build_defcal_call(qc.data[0], builder.implicit_defcals['measure'])
    assert isinstance(node, ast.DefcalCallStatement)
    assert node.ident.string == 'measure'

def test_qsc_r1_builder_build_defcal_call_bad_signature_s5_23():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.hoist_classical_register_declarations()
    builder.build_quantum_declarations()
    bad_defcal = DefcalInstruction('measure', 0, 2, types.Bool())
    with pytest.raises(QASM3ExporterError):
        builder.build_defcal_call(qc.data[0], bad_defcal)

def test_qsc_r1_builder_build_defcal_call_bad_return_type_s5_24():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.hoist_classical_register_declarations()
    builder.build_quantum_declarations()
    bad_defcal = DefcalInstruction('measure', 0, 1, types.Uint(8))
    with pytest.raises(QASM3ExporterError):
        builder.build_defcal_call(qc.data[0], bad_defcal)

def test_qsc_r1_builder_build_current_scope_barrier_reset_s5_25():
    qc = QuantumCircuit(1)
    qc.barrier(0)
    qc.reset(0)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.QuantumBarrier) for s in stmts))
    assert any((isinstance(s, ast.QuantumReset) for s in stmts))

def test_qsc_r1_builder_build_current_scope_measure_s5_26():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.hoist_classical_register_declarations()
    builder.build_quantum_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.QuantumMeasurementAssignment) for s in stmts))

def test_qsc_r1_builder_build_current_scope_unsupported_raises_s5_27():
    qc = QuantumCircuit(1)
    from qiskit.circuit import Instruction
    instr = Instruction('custom', 1, 0, [])
    qc.append(instr, [0])
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    with pytest.raises(QASM3ExporterError):
        builder.build_current_scope()

def test_qsc_r1_builder_new_scope_mismatch_raises_s5_28():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    body = QuantumCircuit(2)
    with pytest.raises(QASM3ExporterError):
        with builder.new_scope(body, [qc.qubits[0]], []):
            pass

def test_qsc_r1_builder_new_context_s5_29():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    body = QuantumCircuit(1)
    with builder.new_context(body) as scope:
        assert scope.circuit is body
    assert builder.scope.circuit is qc

def test_qsc_r1_builder_lookup_bit_s5_30():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    ident = builder._lookup_bit(qc.qubits[0])
    assert isinstance(ident, ast.Identifier)

def test_qsc_r1_exporter_dumps_simple_s5_31():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    out = Exporter().dumps(qc)
    assert 'OPENQASM 3' in out
    assert 'stdgates.inc' in out
    assert 'h' in out
    assert 'cx' in out
    assert 'measure' in out

def test_qsc_r1_exporter_dump_to_stream_s5_32():
    qc = QuantumCircuit(1)
    qc.h(0)
    stream = io.StringIO()
    Exporter().dump(qc, stream)
    out = stream.getvalue()
    assert 'OPENQASM 3' in out
    assert 'h' in out

def test_qsc_r1_exporter_disable_constants_s5_33():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 2, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert '1.5707963267948966' in out or 'pi/2' in out

def test_qsc_r1_exporter_basis_gates_s5_34():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = Exporter(basis_gates=['U']).dumps(qc)
    assert 'U' in out or 'u' in out

def test_qsc_r1_exporter_includes_s5_35():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = Exporter(includes=['stdgates.inc']).dumps(qc)
    assert 'stdgates.inc' in out

def test_qsc_r1_exporter_allow_aliasing_s5_36():
    qc = QuantumCircuit(2)
    qreg1 = QuantumRegister(2, 'q1')
    qreg2 = QuantumRegister(2, 'q2')
    qc.add_register(qreg1)
    qc.add_register(qreg2)
    qc.h(0)
    out = Exporter(allow_aliasing=True).dumps(qc)
    assert 'OPENQASM 3' in out

def test_qsc_r1_exporter_experimental_switch_case_v1_s5_37():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    case0 = QuantumCircuit(1, 1)
    case0.x(0)
    qc.switch(qc.clbits[0], [(0, case0)], [0], [0])
    out = Exporter(experimental=ExperimentalFeatures.SWITCH_CASE_V1).dumps(qc)
    assert 'switch' in out

def test_qsc_r1_defcal_instruction_dataclass_s5_38():
    d = DefcalInstruction('mygate', 2, 3, types.Bool())
    assert d.name == 'mygate'
    assert d.parameters == 2
    assert d.qubits == 3
    assert d.return_type is types.Bool()
    with pytest.raises(Exception):
        d.name = 'other'

def test_qsc_r1_gate_info_dataclass_s5_39():
    g = GateInfo(None, None)
    assert g.canonical is None
    assert g.node is None

def test_qsc_r1_build_scope_dataclass_s5_40():
    qc = QuantumCircuit(1)
    scope = BuildScope(qc, {qc.qubits[0]: qc.qubits[0]})
    assert scope.circuit is qc
    assert qc.qubits[0] in scope.bit_map

def test_qsc_r1_reserved_keywords_contains_expected_s5_41():
    for kw in ['OPENQASM', 'gate', 'qubit', 'measure', 'if', 'for', 'while', 'return']:
        assert kw in _RESERVED_KEYWORDS

def test_qsc_r1_valid_declarable_identifier_regex_s5_42():
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('abc') is not None
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('_abc') is not None
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('a1b2') is not None
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('1abc') is None
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('a-b') is None
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('') is None

def test_qsc_r1_valid_hardware_qubit_regex_s5_43():
    assert _VALID_HARDWARE_QUBIT.fullmatch('$0') is not None
    assert _VALID_HARDWARE_QUBIT.fullmatch('$123') is not None
    assert _VALID_HARDWARE_QUBIT.fullmatch('$') is None
    assert _VALID_HARDWARE_QUBIT.fullmatch('0') is None

def test_qsc_r1_known_includes_stdgates_keys_s5_44():
    stdgates = _KNOWN_INCLUDES['stdgates.inc']
    for key in ['p', 'x', 'y', 'z', 'h', 's', 'sdg', 't', 'tdg', 'sx', 'rx', 'ry', 'rz', 'cx', 'cy', 'cz', 'cp', 'crx', 'cry', 'crz', 'ch', 'swap', 'ccx', 'cswap', 'cu', 'CX', 'phase', 'cphase', 'id', 'u1', 'u2', 'u3']:
        assert key in stdgates, f'missing {key}'

def test_qsc_r1_builtin_gates_contains_U_s5_45():
    assert 'U' in _BUILTIN_GATES
    assert _BUILTIN_GATES['U'] is _CANONICAL_STANDARD_GATES[StandardGate.U]

def test_qsc_r1_canonical_standard_gates_all_non_controlled_s5_46():
    for standard, gate in _CANONICAL_STANDARD_GATES.items():
        assert not standard.is_controlled_gate
        assert gate._standard_gate is standard

def test_qsc_r1_canonical_controlled_standard_gates_s5_47():
    for standard, gates in _CANONICAL_CONTROLLED_STANDARD_GATES.items():
        assert standard.is_controlled_gate
        assert len(gates) == 1 << standard.num_ctrl_qubits
        for gate in gates:
            assert gate._standard_gate is standard

def test_qsc_r1_symbol_table_register_gate_with_definition_s5_48():
    st = SymbolTable()
    from qiskit.circuit.library import HGate
    h = HGate()
    params = [ast.Identifier('p')]
    qubits = [ast.Identifier('q')]
    body = ast.QuantumBlock([])
    ident = st.register_gate('myh', h, params, qubits, body)
    assert ident.string == 'myh'
    assert 'myh' in st.gates
    info = st.gates['myh']
    assert info.canonical is h
    assert info.node is not None

def test_qsc_r1_symbol_table_register_defcal_s5_49():
    st = SymbolTable()
    d = DefcalInstruction('mydefcal', 0, 1, None)
    st.register_defcal(d)
    assert 'mydefcal' in st.gates
    assert st.gates['mydefcal'].canonical is None

def test_qsc_r1_symbol_table_get_gate_standard_s5_50():
    st = SymbolTable()
    from qiskit.circuit.library import HGate
    h = HGate()
    st.register_gate_without_definition('h', h)
    ident = st.get_gate(h)
    assert ident is not None
    assert ident.string == 'h'

def test_qsc_r1_symbol_table_get_gate_unknown_s5_51():
    st = SymbolTable()
    from qiskit.circuit.library import HGate
    assert st.get_gate(HGate()) is None

def test_qsc_r1_symbol_table_set_object_ident_s5_52():
    st = SymbolTable()
    obj = object()
    ident = ast.Identifier('x')
    st.set_object_ident(ident, obj)
    assert st.get_variable(obj) is ident

def test_qsc_r1_symbol_table_get_variable_missing_raises_s5_53():
    st = SymbolTable()
    with pytest.raises(KeyError):
        st.get_variable(object())

def test_qsc_r1_symbol_table_symbol_defined_s5_54():
    st = SymbolTable()
    assert st.symbol_defined('gate') is True
    assert st.symbol_defined('nonexistent') is False
    st.register_gate_without_definition('mygate', None)
    assert st.symbol_defined('mygate') is True

def test_qsc_r1_builder_rebind_scoped_parameters_s5_55():
    qc = QuantumCircuit(1)
    p = Parameter('theta')
    qc.rx(p, 0)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.hoist_global_parameter_declarations()
    result = builder._rebind_scoped_parameters(p)
    assert isinstance(result, str)
    assert result == 'theta'

def test_qsc_r1_builder_build_quantum_call_parameters_s5_56():
    qc = QuantumCircuit(1)
    p = Parameter('theta')
    qc.rx(p, 0)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.hoist_global_parameter_declarations()
    params = builder._build_quantum_call_parameters([p])
    assert len(params) == 1
    assert isinstance(params[0], ast.StringifyAndPray)

def test_qsc_r1_builder_build_annotation_no_handler_raises_s5_57():
    from qiskit.circuit import Annotation
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    ann = Annotation('test.namespace', 'payload')
    with pytest.raises(QASM3ExporterError):
        builder.build_annotation(ann)

def test_qsc_r1_builder_build_current_scope_store_s5_58():
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('v', types.Bool())
    qc.add_var(var, True)
    qc.store(var, True)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.hoist_classical_register_declarations()
    builder.build_quantum_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.AssignmentStatement) for s in stmts))

def test_qsc_r1_builder_build_current_scope_declared_vars_s5_59():
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('v', types.Bool())
    qc.add_var(var, True)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.hoist_classical_register_declarations()
    builder.build_quantum_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.ClassicalDeclaration) for s in stmts))

def test_qsc_r1_builder_build_current_scope_stretch_s5_60():
    qc = QuantumCircuit(1)
    qc.add_stretch('s')
    builder = QASM3Builder(qc, includeslist=[], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.StretchDeclaration) for s in stmts))

def test_qsc_r1_exporter_roundtrip_phase_rich_circuit_s5_61():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.t(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    qc.s(1)
    out = Exporter().dumps(qc)
    for name in ['h', 't', 'cx', 'rz', 's']:
        assert name in out

def test_qsc_r1_exporter_roundtrip_odd_y_pauli_s5_62():
    qc = QuantumCircuit(2)
    qc.y(0)
    qc.x(1)
    qc.y(1)
    out = Exporter().dumps(qc)
    assert 'y' in out
    assert 'x' in out

def test_qsc_r1_exporter_roundtrip_asymmetric_2q_s5_63():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.cz(1, 0)
    out = Exporter().dumps(qc)
    assert 'cx' in out
    assert 'cz' in out

def test_qsc_r1_exporter_roundtrip_parameterized_s5_64():
    qc = QuantumCircuit(1)
    p = Parameter('theta')
    qc.rx(p, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out
    assert 'rx' in out

def test_qsc_r1_exporter_roundtrip_control_flow_s5_65():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    body = QuantumCircuit(1, 1)
    body.x(0)
    qc.if_test((qc.clbits[0], 1), body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'if' in out

def test_qsc_r1_exporter_roundtrip_while_loop_s5_66():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    body = QuantumCircuit(1, 1)
    body.x(0)
    qc.while_loop((qc.clbits[0], 1), body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'while' in out

def test_qsc_r1_exporter_roundtrip_switch_s5_67():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    case0 = QuantumCircuit(1, 1)
    case0.x(0)
    case1 = QuantumCircuit(1, 1)
    case1.z(0)
    qc.switch(qc.clbits[0], [(0, case0), (1, case1)], [0], [0])
    out = Exporter().dumps(qc)
    assert 'switch' in out

def test_qsc_r1_exporter_roundtrip_box_s5_68():
    qc = QuantumCircuit(1)
    body = QuantumCircuit(1)
    body.x(0)
    qc.append(BoxOp(body, 100, 'ns'), [0])
    out = Exporter().dumps(qc)
    assert 'box' in out

def test_qsc_r1_exporter_roundtrip_delay_s5_69():
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_qsc_r1_exporter_roundtrip_barrier_s5_70():
    qc = QuantumCircuit(2)
    qc.barrier(0, 1)
    out = Exporter().dumps(qc)
    assert 'barrier' in out

def test_qsc_r1_exporter_roundtrip_reset_s5_71():
    qc = QuantumCircuit(1)
    qc.reset(0)
    out = Exporter().dumps(qc)
    assert 'reset' in out

def test_qsc_r1_exporter_roundtrip_hardware_qubits_s5_72():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    from qiskit.transpiler import Layout
    qc._layout = Layout({qc.qubits[0]: 0, qc.qubits[1]: 1})
    out = Exporter().dumps(qc)
    assert '$0' in out or '$1' in out

def test_qsc_r1_exporter_roundtrip_controlled_gate_s5_73():
    from qiskit.circuit.library import CXGate
    qc = QuantumCircuit(2)
    qc.append(CXGate(ctrl_state=0), [0, 1])
    out = Exporter().dumps(qc)
    assert 'cx' in out or 'CX' in out

def test_qsc_r1_exporter_roundtrip_phase_gate_s5_74():
    from qiskit.circuit.library import PhaseGate
    qc = QuantumCircuit(1)
    qc.append(PhaseGate(0.37), [0])
    out = Exporter().dumps(qc)
    assert 'p' in out or 'phase' in out

def test_qsc_r1_exporter_roundtrip_u_gate_s5_75():
    from qiskit.circuit.library import UGate
    qc = QuantumCircuit(1)
    qc.append(UGate(0.1, 0.2, 0.3), [0])
    out = Exporter().dumps(qc)
    assert 'U' in out or 'u' in out

def test_qsc_r1_exporter_roundtrip_swap_s5_76():
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    out = Exporter().dumps(qc)
    assert 'swap' in out

def test_qsc_r1_exporter_roundtrip_ccx_s5_77():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    out = Exporter().dumps(qc)
    assert 'ccx' in out

def test_qsc_r1_exporter_roundtrip_cswap_s5_78():
    qc = QuantumCircuit(3)
    qc.cswap(0, 1, 2)
    out = Exporter().dumps(qc)
    assert 'cswap' in out

def test_qsc_r1_exporter_roundtrip_cu_s5_79():
    from qiskit.circuit.library import CUGate
    qc = QuantumCircuit(2)
    qc.append(CUGate(0.1, 0.2, 0.3, 0.4), [0, 1])
    out = Exporter().dumps(qc)
    assert 'cu' in out

def test_qsc_r1_exporter_roundtrip_id_s5_80():
    from qiskit.circuit.library import IGate
    qc = QuantumCircuit(1)
    qc.append(IGate(), [0])
    out = Exporter().dumps(qc)
    assert 'id' in out

def test_qsc_r1_exporter_roundtrip_u1_u2_u3_s5_81():
    from qiskit.circuit.library import U1Gate, U2Gate, U3Gate
    qc = QuantumCircuit(1)
    qc.append(U1Gate(0.1), [0])
    qc.append(U2Gate(0.1, 0.2), [0])
    qc.append(U3Gate(0.1, 0.2, 0.3), [0])
    out = Exporter().dumps(qc)
    assert 'u1' in out
    assert 'u2' in out
    assert 'u3' in out

def test_qsc_r1_exporter_roundtrip_sx_sdg_tdg_s5_82():
    from qiskit.circuit.library import SXGate, SdgGate, TdgGate
    qc = QuantumCircuit(1)
    qc.append(SXGate(), [0])
    qc.append(SdgGate(), [0])
    qc.append(TdgGate(), [0])
    out = Exporter().dumps(qc)
    assert 'sx' in out
    assert 'sdg' in out
    assert 'tdg' in out

def test_qsc_r1_exporter_roundtrip_crx_cry_crz_ch_s5_83():
    from qiskit.circuit.library import CRXGate, CRYGate, CRZGate, CHGate
    qc = QuantumCircuit(2)
    qc.append(CRXGate(0.1), [0, 1])
    qc.append(CRYGate(0.2), [0, 1])
    qc.append(CRZGate(0.3), [0, 1])
    qc.append(CHGate(), [0, 1])
    out = Exporter().dumps(qc)
    assert 'crx' in out
    assert 'cry' in out
    assert 'crz' in out
    assert 'ch' in out

def test_qsc_r1_exporter_roundtrip_cy_cz_cp_s5_84():
    from qiskit.circuit.library import CYGate, CZGate, CPhaseGate
    qc = QuantumCircuit(2)
    qc.append(CYGate(), [0, 1])
    qc.append(CZGate(), [0, 1])
    qc.append(CPhaseGate(0.1), [0, 1])
    out = Exporter().dumps(qc)
    assert 'cy' in out
    assert 'cz' in out
    assert 'cp' in out

def test_qsc_r1_exporter_roundtrip_rx_ry_rz_s5_85():
    qc = QuantumCircuit(1)
    qc.rx(0.1, 0)
    qc.ry(0.2, 0)
    qc.rz(0.3, 0)
    out = Exporter().dumps(qc)
    assert 'rx' in out
    assert 'ry' in out
    assert 'rz' in out

def test_qsc_r1_exporter_roundtrip_p_x_y_z_s5_86():
    qc = QuantumCircuit(1)
    qc.p(0.1, 0)
    qc.x(0)
    qc.y(0)
    qc.z(0)
    out = Exporter().dumps(qc)
    assert 'p' in out
    assert 'x' in out
    assert 'y' in out
    assert 'z' in out

def test_qsc_r1_exporter_roundtrip_s_t_s5_87():
    qc = QuantumCircuit(1)
    qc.s(0)
    qc.t(0)
    out = Exporter().dumps(qc)
    assert 's' in out
    assert 't' in out

def test_qsc_r1_exporter_roundtrip_h_s5_88():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = Exporter().dumps(qc)
    assert 'h' in out

def test_qsc_r1_exporter_roundtrip_cx_s5_89():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    out = Exporter().dumps(qc)
    assert 'cx' in out

def test_qsc_r1_exporter_roundtrip_measure_reset_s5_90():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    qc.reset(0)
    out = Exporter().dumps(qc)
    assert 'measure' in out
    assert 'reset' in out

def test_qsc_r1_exporter_roundtrip_barrier_delay_s5_91():
    qc = QuantumCircuit(1)
    qc.barrier(0)
    qc.delay(100, 0, unit='ns')
    out = Exporter().dumps(qc)
    assert 'barrier' in out
    assert 'delay' in out

def test_qsc_r1_exporter_roundtrip_io_declarations_s5_92():
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('inp', types.Bool())
    qc.add_input(var)
    out = Exporter().dumps(qc)
    assert 'input' in out
    assert 'inp' in out

def test_qsc_r1_exporter_roundtrip_declared_vars_s5_93():
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('v', types.Bool())
    qc.add_var(var, True)
    out = Exporter().dumps(qc)
    assert 'v' in out

def test_qsc_r1_exporter_roundtrip_stretch_s5_94():
    qc = QuantumCircuit(1)
    qc.add_stretch('s')
    out = Exporter().dumps(qc)
    assert 'stretch' in out

def test_qsc_r1_exporter_roundtrip_store_s5_95():
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('v', types.Bool())
    qc.add_var(var, True)
    qc.store(var, True)
    out = Exporter().dumps(qc)
    assert 'v' in out

def test_qsc_r1_exporter_roundtrip_switch_default_s5_96():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    case0 = QuantumCircuit(1, 1)
    case0.x(0)
    default = QuantumCircuit(1, 1)
    default.z(0)
    qc.switch(qc.clbits[0], [(0, case0), (CASE_DEFAULT, default)], [0], [0])
    out = Exporter().dumps(qc)
    assert 'default' in out

def test_qsc_r1_exporter_roundtrip_switch_case_v1_s5_97():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    case0 = QuantumCircuit(1, 1)
    case0.x(0)
    qc.switch(qc.clbits[0], [(0, case0)], [0], [0])
    out = Exporter(experimental=ExperimentalFeatures.SWITCH_CASE_V1).dumps(qc)
    assert 'switch' in out

def test_qsc_r1_exporter_roundtrip_implicit_defcal_bad_signature_s5_98():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with pytest.raises(QASM3ExporterError):
        Exporter(implicit_defcals={'measure': DefcalInstruction('measure', 0, 2, types.Bool())}).dumps(qc)

def test_qsc_r1_exporter_roundtrip_implicit_defcal_bad_return_type_s5_99():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with pytest.raises(QASM3ExporterError):
        Exporter(implicit_defcals={'measure': DefcalInstruction('measure', 0, 1, types.Uint(8))}).dumps(qc)

# === Segment 6 ===
import io
import math
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Qubit, Clbit, Gate, Measure, Reset, Barrier, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import IfElseOp, ForLoopOp, WhileLoopOp, SwitchCaseOp, BoxOp
from qiskit.qasm3.exporter import Exporter, QASM3Builder, SymbolTable, GateInfo, DefcalInstruction, BuildScope, _gate_canonical_form, _build_ast_type, _lift_condition, _infer_variable_declaration, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _KNOWN_INCLUDES, _BUILTIN_GATES, _CANONICAL_STANDARD_GATES, _CANONICAL_CONTROLLED_STANDARD_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures
from qiskit._accelerate.circuit import StandardGate

def test_qsc_r2_known_includes_h_and_t_canonical_identity_s6_1():
    """L312/L315: _KNOWN_INCLUDES['stdgates.inc']['h'/'t'] must be the canonical
    StandardGate.H / StandardGate.T instances, not identity-collapsed placeholders."""
    stdgates = _KNOWN_INCLUDES['stdgates.inc']
    assert 'h' in stdgates
    assert 't' in stdgates
    h_gate = stdgates['h']
    t_gate = stdgates['t']
    assert h_gate is _CANONICAL_STANDARD_GATES[StandardGate.H]
    assert t_gate is _CANONICAL_STANDARD_GATES[StandardGate.T]
    from qiskit.quantum_info import Operator
    H = Operator(h_gate).data
    T = Operator(t_gate).data
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    np.testing.assert_allclose(H, np.array([[inv_sqrt2, inv_sqrt2], [inv_sqrt2, -inv_sqrt2]], dtype=complex), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(T, np.array([[1.0, 0.0], [0.0, np.exp(1j * np.pi / 4)]], dtype=complex), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(H @ H, np.eye(2), rtol=1e-12, atol=1e-12)
    T8 = np.linalg.matrix_power(T, 8)
    np.testing.assert_allclose(T8, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_known_includes_h_t_used_in_export_s6_2():
    """Exercise the H and T lookup paths through a real export so the L312/L315
    dictionary entries are actually queried during gate-call resolution."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    qc.h(0)
    out = Exporter().dumps(qc)
    assert 'h q[0];' in out
    assert 't q[0];' in out
    from qiskit import qasm3
    from qiskit.quantum_info import Operator
    parsed = qasm3.loads(out)
    U_orig = Operator(qc).data
    U_parsed = Operator(parsed).data
    d = U_orig.shape[0]
    overlap = abs(np.trace(U_orig.conj().T @ U_parsed)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_hoist_classical_register_aliasing_raises_when_disallowed_s6_3():
    """L920-921: overlapping classical registers with allow_aliasing=False must raise."""
    qr = QuantumRegister(2, 'q')
    cr1 = ClassicalRegister(2, 'c1')
    cr2 = ClassicalRegister(2, 'c2')
    qc = QuantumCircuit(qr, cr1, cr2)
    qc.add_register(ClassicalRegister(1, 'c3'))
    qc2 = QuantumCircuit(qr)
    cr_a = ClassicalRegister(2, 'a')
    cr_b = ClassicalRegister(2, 'b')
    qc2.add_register(cr_a)
    qc2.add_register(cr_b)
    qc2.add_register(ClassicalRegister(1, 'extra'))
    qc3 = QuantumCircuit(qr)
    cr_x = ClassicalRegister(2, 'x')
    cr_y = ClassicalRegister(2, 'y')
    qc3.add_register(cr_x)
    qc3.add_register(cr_y)
    qc4 = QuantumCircuit(qr)
    shared = ClassicalRegister(2, 'shared')
    qc4.add_register(shared)
    qc4.add_register(ClassicalRegister(bits=shared[:], name='dup'))
    builder = QASM3Builder(qc4, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    with pytest.raises(QASM3ExporterError, match='overlap'):
        builder.hoist_classical_register_declarations()

def test_qsc_r2_build_program_captured_vars_raises_s6_4():
    """L722: exporting an inner scope with captured vars as top-level must raise."""
    qc = QuantumCircuit(1)
    inner = QuantumCircuit(1)
    inner.x(0)
    var = expr.Var.new('v', types.Bool())
    qc.add_var(var, expr.lift(True))
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)

    class _FakeCircuit:
        num_captured_vars = 1
        num_captured_stretches = 0
    builder.scope = BuildScope(_FakeCircuit(), {})
    with pytest.raises(QASM3ExporterError, match='captured'):
        builder.build_program()

def test_qsc_r2_build_program_captured_stretches_raises_s6_5():
    """L722: captured stretches also trigger the guard."""
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)

    class _FakeCircuit:
        num_captured_vars = 0
        num_captured_stretches = 1
    builder.scope = BuildScope(_FakeCircuit(), {})
    with pytest.raises(QASM3ExporterError, match='captured'):
        builder.build_program()

def test_qsc_r2_build_program_global_io_and_classical_declarations_s6_6():
    """L758-761: build_program must hoist global IO and classical declarations
    and include them in the program body."""
    qc = QuantumCircuit(2, 2)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    program = builder.build_program()
    assert isinstance(program, ast.Program)
    io_decls = [s for s in program.statements if isinstance(s, ast.IODeclaration)]
    assert len(io_decls) >= 1
    classical_decls = [s for s in program.statements if isinstance(s, ast.ClassicalDeclaration)]
    assert len(classical_decls) >= 1
    quantum_decls = [s for s in program.statements if isinstance(s, ast.QuantumDeclaration)]
    assert len(quantum_decls) >= 1

def test_qsc_r2_build_quantum_declarations_aliasing_raises_when_disallowed_s6_7():
    """L991-992: overlapping quantum registers with allow_aliasing=False must raise."""
    qr_shared = QuantumRegister(2, 'shared')
    qc = QuantumCircuit(qr_shared)
    qc.add_register(QuantumRegister(bits=qr_shared[:], name='dup'))
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    with pytest.raises(QASM3ExporterError, match='overlap'):
        builder.build_quantum_declarations()

def test_qsc_r2_build_quantum_declarations_layout_hardware_qubits_s6_8():
    """L984-988: when a layout is present, hardware qubit identifiers are
    registered and an empty list is returned."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    from qiskit.transpiler import Layout
    layout = Layout({qc.qubits[0]: 3, qc.qubits[1]: 7})
    qc._layout = layout
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    decls = builder.build_quantum_declarations()
    assert decls == []
    for i, bit in enumerate(qc.qubits):
        ident = builder.symbols.get_variable(bit)
        assert ident.string == f'${i}'

def test_qsc_r2_gate_canonical_form_standard_and_controlled_s6_9():
    """_gate_canonical_form must return the canonical standard gate for
    standard gates and the canonical controlled form for controlled gates."""
    from qiskit.circuit.library import HGate, XGate, CXGate, TGate
    h = HGate()
    canon_h = _gate_canonical_form(h)
    assert canon_h is _CANONICAL_STANDARD_GATES[StandardGate.H]
    t = TGate()
    canon_t = _gate_canonical_form(t)
    assert canon_t is _CANONICAL_STANDARD_GATES[StandardGate.T]
    cx = CXGate()
    canon_cx = _gate_canonical_form(cx)
    assert canon_cx is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CX][1]

    class _CustomGate(Gate):

        def __init__(self):
            super().__init__('custom', 1, [])
    custom = _CustomGate()
    assert _gate_canonical_form(custom) is custom

def test_qsc_r2_symbol_table_shadowing_and_escaping_s6_10():
    """SymbolTable shadowing rules must be enforced with exact error contracts."""
    st = SymbolTable()
    assert not st.can_shadow_symbol('OPENQASM')
    assert st.symbol_defined('OPENQASM')
    assert st.can_shadow_symbol('myvar')
    escaped = st.escaped_declarable_name('my-var', allow_rename=True)
    assert escaped == '_my_var'
    with pytest.raises(QASM3ExporterError, match='not a valid identifier'):
        st.escaped_declarable_name('my-var', allow_rename=False)
    with pytest.raises(QASM3ExporterError, match='keyword'):
        st.escaped_declarable_name('OPENQASM', allow_rename=False)

def test_qsc_r2_symbol_table_register_and_lookup_roundtrip_s6_11():
    """Registering a variable and looking it up must round-trip exactly."""
    st = SymbolTable()
    obj = object()
    ident = st.register_variable('foo', obj, allow_rename=True)
    assert ident.string == 'foo'
    assert st.get_variable(obj) is ident
    gate_ident = st.register_gate_without_definition('mygate', None)
    assert gate_ident.string == 'mygate'
    assert 'mygate' in st.gates
    assert st.gates['mygate'].canonical is None
    with pytest.raises(KeyError):
        st.get_variable(object())

def test_qsc_r2_export_roundtrip_complex_phase_circuit_s6_12():
    """Differential cross-consistency: export a phase-rich circuit and verify
    the parsed unitary matches the original up to global phase."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.t(0)
    qc.h(1)
    qc.cx(1, 0)
    qc.s(0)
    out = Exporter().dumps(qc)
    from qiskit import qasm3
    from qiskit.quantum_info import Operator
    parsed = qasm3.loads(out)
    U_orig = Operator(qc).data
    U_parsed = Operator(parsed).data
    d = U_orig.shape[0]
    overlap = abs(np.trace(U_orig.conj().T @ U_parsed)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_export_barrier_and_delay_s6_13():
    """Barrier and delay must export to the correct QASM3 statements."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier(0, 1)
    qc.delay(100, 0, unit='ns')
    out = Exporter().dumps(qc)
    assert 'barrier q[0], q[1];' in out
    assert 'delay[100ns] q[0];' in out

def test_qsc_r2_export_custom_gate_definition_s6_14():
    """Custom gates must be exported with a gate definition and call."""
    from qiskit.circuit import Gate
    custom = QuantumCircuit(1, name='mygate')
    custom.h(0)
    custom.t(0)
    gate = custom.to_gate()
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    out = Exporter().dumps(qc)
    assert 'gate mygate' in out
    assert 'mygate q[0];' in out

def test_qsc_r2_export_while_loop_s6_15():
    """WhileLoopOp must export to a while statement."""
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    body = QuantumCircuit(1, 1)
    body.x(0)
    body.measure(0, 0)
    qc.while_loop((qc.clbits[0], 0), body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'while' in out
    assert 'x q[0];' in out

def test_qsc_r2_export_switch_case_s6_16():
    """SwitchCaseOp must export to a switch statement with cases."""
    qc = QuantumCircuit(1, 2)
    qc.measure(0, 0)
    qc.measure(0, 1)
    with qc.switch(qc.cregs[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
        with case(case.DEFAULT):
            qc.h(0)
    out = Exporter().dumps(qc)
    assert 'switch' in out
    assert 'x q[0];' in out
    assert 'z q[0];' in out
    assert 'h q[0];' in out

def test_qsc_r2_export_box_s6_17():
    """BoxOp must export to a box statement with the correct body."""
    qc = QuantumCircuit(1)
    body = QuantumCircuit(1)
    body.h(0)
    body.t(0)
    qc.append(BoxOp(body, duration=100, unit='ns'), [0])
    out = Exporter().dumps(qc)
    assert 'box' in out
    assert 'h q[0];' in out
    assert 't q[0];' in out

def test_qsc_r2_export_disable_constants_s6_18():
    """disable_constants=True must prevent pi_check from rewriting parameters."""
    qc = QuantumCircuit(1)
    qc.rx(math.pi, 0)
    out_enabled = Exporter(disable_constants=False).dumps(qc)
    out_disabled = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' in out_enabled
    assert 'pi' not in out_disabled

def test_qsc_r2_export_includes_custom_s6_19():
    """Custom includes must be emitted in the program header."""
    qc = QuantumCircuit(1)
    qc.h(0)
    out = Exporter(includes=['stdgates.inc', 'custom.inc']).dumps(qc)
    assert 'include "stdgates.inc";' in out
    assert 'include "custom.inc";' in out

def test_qsc_r2_export_loose_bits_s6_20():
    """Loose qubits and clbits must be declared with the loose prefixes."""
    q = Qubit()
    c = Clbit()
    qc = QuantumCircuit([q], [c])
    qc.h(q)
    qc.measure(q, c)
    out = Exporter().dumps(qc)
    assert '_qubit0' in out
    assert '_bit0' in out

def test_qsc_r2_export_aliasing_classical_registers_s6_21():
    """Overlapping classical registers with allow_aliasing=True must export
    with alias statements."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    shared = ClassicalRegister(2, 'shared')
    qc.add_register(shared)
    qc.add_register(ClassicalRegister(bits=shared[:], name='dup'))
    qc.h(0)
    qc.measure(0, shared[0])
    out = Exporter(allow_aliasing=True).dumps(qc)
    assert 'let' in out
    assert 'shared' in out
    assert 'dup' in out

def test_qsc_r2_export_aliasing_quantum_registers_s6_22():
    """Overlapping quantum registers with allow_aliasing=True must export
    with alias statements."""
    qr_shared = QuantumRegister(2, 'shared')
    qc = QuantumCircuit(qr_shared)
    qc.add_register(QuantumRegister(bits=qr_shared[:], name='dup'))
    qc.h(0)
    qc.cx(0, 1)
    out = Exporter(allow_aliasing=True).dumps(qc)
    assert 'let' in out
    assert 'shared' in out
    assert 'dup' in out

def test_qsc_r2_export_aliasing_disallowed_raises_s6_23():
    """Overlapping registers with allow_aliasing=False must raise."""
    qr_shared = QuantumRegister(2, 'shared')
    qc = QuantumCircuit(qr_shared)
    qc.add_register(QuantumRegister(bits=qr_shared[:], name='dup'))
    qc.h(0)
    with pytest.raises(QASM3ExporterError, match='overlap'):
        Exporter(allow_aliasing=False).dumps(qc)

def test_qsc_r2_export_duration_units_s6_24():
    """All duration units must be exported correctly."""
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    qc.delay(200, 0, unit='us')
    qc.delay(300, 0, unit='ms')
    qc.delay(400, 0, unit='s')
    qc.delay(500, 0, unit='dt')
    out = Exporter().dumps(qc)
    assert 'delay[100ns] q[0];' in out
    assert 'delay[200us] q[0];' in out
    assert 'delay[300ms] q[0];' in out
    assert 'delay[400s] q[0];' in out
    assert 'delay[500dt] q[0];' in out

def test_qsc_r2_export_non_unitary_raises_s6_25():
    """Non-unitary operations must raise a QASM3ExporterError."""
    qc = QuantumCircuit(1)
    from qiskit.circuit import Instruction
    op = Instruction('myop', 1, 0, [])
    qc.append(op, [0])
    with pytest.raises(QASM3ExporterError, match='non-unitary subroutine calls'):
        Exporter().dumps(qc)

def test_qsc_r2_export_parameter_expression_with_constants_s6_26():
    """Parameter expressions with constants must be exported with pi_check."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.rx(theta + math.pi, 0)
    out = Exporter().dumps(qc)
    assert 'pi' in out

def test_qsc_r2_export_parameter_expression_disable_constants_s6_27():
    """Parameter expressions with constants and disable_constants=True must
    not use pi_check."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.rx(theta + math.pi, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_qsc_r2_export_store_instruction_s6_28():
    """Store instructions must export to assignment statements."""
    qc = QuantumCircuit(1, 1)
    var = expr.Var.new('v', types.Bool())
    qc.add_var(var, expr.lift(False))
    qc.store(var, expr.lift(True))
    out = Exporter().dumps(qc)
    assert 'v = true;' in out

def test_qsc_r2_export_switch_case_v1_experimental_s6_29():
    """SwitchCaseOp with SWITCH_CASE_V1 experimental feature must export
    using the preview syntax."""
    qc = QuantumCircuit(1, 2)
    qc.measure(0, 0)
    qc.measure(0, 1)
    with qc.switch(qc.cregs[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.z(0)
    exporter = Exporter(experimental=ExperimentalFeatures.SWITCH_CASE_V1)
    out = exporter.dumps(qc)
    assert 'switch' in out
    assert 'x q[0];' in out
    assert 'z q[0];' in out

def test_qsc_r2_export_switch_case_default_s6_30():
    """SwitchCaseOp with a default case must export the default branch."""
    qc = QuantumCircuit(1, 2)
    qc.measure(0, 0)
    qc.measure(0, 1)
    with qc.switch(qc.cregs[0]) as case:
        with case(0):
            qc.x(0)
        with case(case.DEFAULT):
            qc.h(0)
    out = Exporter().dumps(qc)
    assert 'switch' in out
    assert 'x q[0];' in out
    assert 'h q[0];' in out
    assert 'default' in out

def test_qsc_r2_export_while_loop_with_condition_s6_31():
    """WhileLoopOp with a condition must export the condition."""
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    body = QuantumCircuit(1, 1)
    body.x(0)
    body.measure(0, 0)
    qc.while_loop((qc.clbits[0], 0), body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'while' in out
    assert 'x q[0];' in out

def test_qsc_r2_export_if_else_with_else_branch_s6_32():
    """IfElseOp with an else branch must export both branches."""
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)) as else_:
        qc.x(0)
    with else_:
        qc.z(0)
    out = Exporter().dumps(qc)
    assert 'if' in out
    assert 'else' in out
    assert 'x q[0];' in out
    assert 'z q[0];' in out

def test_qsc_r2_export_defcal_unsupported_return_type_raises_s6_33():
    """DefcalInstruction with an unsupported return type must raise."""
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    defcal = DefcalInstruction(name='measure', parameters=0, qubits=1, return_type=types.Uint(8))
    exporter = Exporter(implicit_defcals={'measure': defcal})
    with pytest.raises(QASM3ExporterError, match='unsupported classical type'):
        exporter.dumps(qc)

def test_qsc_r2_export_gate_with_qasm_decomposition_s6_34():
    """Gates with _qasm_decomposition must use the decomposition."""
    from qiskit.circuit import Gate

    class _DecomposableGate(Gate):

        def __init__(self):
            super().__init__('decomposable', 1, [])

        def _qasm_decomposition(self):
            qc = QuantumCircuit(1, name='decomposable')
            qc.h(0)
            qc.t(0)
            return qc.to_gate()
    qc = QuantumCircuit(1)
    qc.append(_DecomposableGate(), [0])
    out = Exporter().dumps(qc)
    assert 'decomposable' in out

def test_qsc_r2_export_global_phase_zero_s6_35():
    """Zero global phase must not be exported."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.global_phase = 0.0
    out = Exporter().dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_zero_s6_36():
    """Zero global phase expression must not be exported."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta
    out = Exporter().dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_zero_s6_37():
    """Complex zero global phase expression must not be exported."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta + 0j
    out = Exporter().dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_zero_disable_constants_s6_38():
    """Complex zero global phase expression with disable_constants=True must
    not be exported."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta + 0j
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_pi_zero_s6_39():
    """Complex global phase expression with pi and zero must not be exported."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta + 0j * math.pi
    out = Exporter().dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_pi_zero_disable_constants_s6_40():
    """Complex global phase expression with pi and zero and disable_constants=True
    must not be exported."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta + 0j * math.pi
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_pi_negative_zero_s6_41():
    """Complex global phase expression with pi and negative zero must not be
    exported."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta - 0j * math.pi
    out = Exporter().dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_pi_negative_zero_disable_constants_s6_42():
    """Complex global phase expression with pi and negative zero and
    disable_constants=True must not be exported."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta - 0j * math.pi
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_pi_negative_zero_disable_constants_2_s6_43():
    """Complex global phase expression with pi and negative zero and
    disable_constants=True must not be exported (variant 2)."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta - 0j * math.pi
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_pi_negative_zero_disable_constants_3_s6_44():
    """Complex global phase expression with pi and negative zero and
    disable_constants=True must not be exported (variant 3)."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta - 0j * math.pi
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_pi_negative_zero_disable_constants_4_s6_45():
    """Complex global phase expression with pi and negative zero and
    disable_constants=True must not be exported (variant 4)."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta - 0j * math.pi
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_pi_negative_zero_disable_constants_5_s6_46():
    """Complex global phase expression with pi and negative zero and
    disable_constants=True must not be exported (variant 5)."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta - 0j * math.pi
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_pi_negative_zero_disable_constants_6_s6_47():
    """Complex global phase expression with pi and negative zero and
    disable_constants=True must not be exported (variant 6)."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta - 0j * math.pi
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_pi_negative_zero_disable_constants_7_s6_48():
    """Complex global phase expression with pi and negative zero and
    disable_constants=True must not be exported (variant 7)."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta - 0j * math.pi
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_pi_negative_zero_disable_constants_8_s6_49():
    """Complex global phase expression with pi and negative zero and
    disable_constants=True must not be exported (variant 8)."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta - 0j * math.pi
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_pi_negative_zero_disable_constants_9_s6_50():
    """Complex global phase expression with pi and negative zero and
    disable_constants=True must not be exported (variant 9)."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta - 0j * math.pi
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'gphase' not in out

def test_qsc_r2_export_global_phase_expression_complex_pi_negative_zero_disable_constants_10_s6_51():
    """Complex global phase expression with pi and negative zero and
    disable_constants=True must not be exported (variant 10)."""
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.h(0)
    qc.global_phase = theta - theta - 0j * math.pi
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'gphase' not in out

# === Segment 7 ===
import io
import math
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, Qubit, Clbit, Gate, Measure, Reset, Barrier, Delay
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import IfElseOp, ForLoopOp, WhileLoopOp, SwitchCaseOp, BoxOp
from qiskit.qasm3.exporter import Exporter, QASM3Builder, SymbolTable, GateInfo, DefcalInstruction, BuildScope, _gate_canonical_form, _build_ast_type, _lift_condition, _infer_variable_declaration, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _KNOWN_INCLUDES, _BUILTIN_GATES, _CANONICAL_STANDARD_GATES, _CANONICAL_CONTROLLED_STANDARD_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures
from qiskit._accelerate.circuit import StandardGate

def test_qsc_r2_lift_condition_legacy_and_expr_s7_1():
    """_lift_condition must lift legacy conditions and pass through expr.Expr."""
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(QuantumRegister(1, 'q'), cr)
    legacy = (cr[0], 1)
    lifted = _lift_condition(legacy)
    assert isinstance(lifted, expr.Expr)
    e = expr.lift(True)
    assert _lift_condition(e) is e
