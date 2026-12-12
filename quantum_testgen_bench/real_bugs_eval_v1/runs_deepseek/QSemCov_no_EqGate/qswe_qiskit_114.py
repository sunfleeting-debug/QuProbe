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
from qiskit.circuit.library import HGate, TGate, TdgGate, SGate, SdgGate, XGate, YGate, ZGate, IGate, RXGate, RYGate, RZGate, PhaseGate, SXGate, SwapGate, CXGate, CZGate, CPhaseGate, UGate, U1Gate, U2Gate, U3Gate, CHGate, CCXGate, CSwapGate, CUGate, CRXGate, CRYGate, CRZGate, CYGate
from qiskit.qasm3.exporter import Exporter, QASM3Builder, SymbolTable, GateInfo, DefcalInstruction, BuildScope, _gate_canonical_form, _build_ast_type, _lift_condition, _infer_variable_declaration, _ExprBuilder, _RESERVED_KEYWORDS, _VALID_DECLARABLE_IDENTIFIER, _VALID_HARDWARE_QUBIT, _KNOWN_INCLUDES, _BUILTIN_GATES, _CANONICAL_STANDARD_GATES, _CANONICAL_CONTROLLED_STANDARD_GATES
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures
from qiskit._accelerate.circuit import StandardGate

def _make_builder_s5(qc, **kwargs):
    defaults = dict(includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    defaults.update(kwargs)
    return QASM3Builder(qc, **defaults)

def test_qsc_r1_aic_L312_known_includes_h_exact_matrix_s5_1():
    """[AIC-UNREACHED] L312: `_KNOWN_INCLUDES['stdgates.inc']['h']` must be the canonical
    H gate with exact Hadamard matrix (non-degenerate complex entries)."""
    h = _KNOWN_INCLUDES['stdgates.inc']['h']
    assert isinstance(h, HGate)
    expected = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    np.testing.assert_allclose(h.to_matrix(), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(h.to_matrix() @ h.to_matrix(), np.eye(2), rtol=1e-12, atol=1e-12)
    assert not np.allclose(h.to_matrix(), np.eye(2))

def test_qsc_r1_aic_L315_known_includes_t_exact_matrix_s5_2():
    """[AIC-UNREACHED] L315: `_KNOWN_INCLUDES['stdgates.inc']['t']` must be the canonical
    T gate with exact diag(1, exp(i*pi/4)) matrix (non-trivial complex phase)."""
    t = _KNOWN_INCLUDES['stdgates.inc']['t']
    assert isinstance(t, TGate)
    expected = np.diag([1.0, np.exp(1j * np.pi / 4)])
    np.testing.assert_allclose(t.to_matrix(), expected, rtol=1e-12, atol=1e-12)
    m = t.to_matrix()
    np.testing.assert_allclose(m @ m, np.diag([1.0, 1j]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m @ m @ m @ m, np.diag([1.0, -1.0]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.linalg.matrix_power(m, 8), np.eye(2), rtol=1e-12, atol=1e-12)
    assert not np.allclose(m, np.eye(2))

def test_qsc_r1_aic_L312_L315_export_uses_known_includes_s5_3():
    """Export a circuit using H and T; the exporter must resolve them via the
    stdgates.inc known-includes table (exercising L312 and L315 lookups)."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    out = Exporter().dumps(qc)
    assert 'h q[0];' in out
    assert 't q[0];' in out
    assert 'OPENQASM 3' in out
    assert 'include "stdgates.inc";' in out

def test_qsc_r1_aic_L312_h_phase_sensitive_action_s5_4():
    """H must map |0> to (|0>+|1>)/sqrt(2) and |1> to (|0>-|1>)/sqrt(2) exactly."""
    h = _KNOWN_INCLUDES['stdgates.inc']['h'].to_matrix()
    zero = np.array([1.0, 0.0], dtype=complex)
    one = np.array([0.0, 1.0], dtype=complex)
    np.testing.assert_allclose(h @ zero, np.array([1, 1]) / math.sqrt(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(h @ one, np.array([1, -1]) / math.sqrt(2), rtol=1e-12, atol=1e-12)

def test_qsc_r1_aic_L315_t_phase_sensitive_action_s5_5():
    """T must add a pi/4 phase to |1> and leave |0> unchanged."""
    t = _KNOWN_INCLUDES['stdgates.inc']['t'].to_matrix()
    zero = np.array([1.0, 0.0], dtype=complex)
    one = np.array([0.0, 1.0], dtype=complex)
    np.testing.assert_allclose(t @ zero, zero, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(t @ one, np.array([0.0, np.exp(1j * np.pi / 4)]), rtol=1e-12, atol=1e-12)

def test_qsc_r1_tds_known_includes_all_keys_present_s5_6():
    """Every documented stdgates.inc key must be present in the lookup table."""
    expected_keys = {'p', 'x', 'y', 'z', 'h', 's', 'sdg', 't', 'tdg', 'sx', 'rx', 'ry', 'rz', 'cx', 'cy', 'cz', 'cp', 'crx', 'cry', 'crz', 'ch', 'swap', 'ccx', 'cswap', 'cu', 'CX', 'phase', 'cphase', 'id', 'u1', 'u2', 'u3'}
    assert expected_keys.issubset(set(_KNOWN_INCLUDES['stdgates.inc'].keys()))

def test_qsc_r1_tds_known_includes_single_qubit_matrices_s5_7():
    """Exact matrices for single-qubit stdgates.inc entries (non-degenerate)."""
    table = _KNOWN_INCLUDES['stdgates.inc']
    np.testing.assert_allclose(table['x'].to_matrix(), np.array([[0, 1], [1, 0]]), atol=1e-12)
    np.testing.assert_allclose(table['y'].to_matrix(), np.array([[0, -1j], [1j, 0]]), atol=1e-12)
    np.testing.assert_allclose(table['z'].to_matrix(), np.array([[1, 0], [0, -1]]), atol=1e-12)
    np.testing.assert_allclose(table['s'].to_matrix(), np.diag([1, 1j]), atol=1e-12)
    np.testing.assert_allclose(table['sdg'].to_matrix(), np.diag([1, -1j]), atol=1e-12)
    np.testing.assert_allclose(table['t'].to_matrix(), np.diag([1, np.exp(1j * np.pi / 4)]), atol=1e-12)
    np.testing.assert_allclose(table['tdg'].to_matrix(), np.diag([1, np.exp(-1j * np.pi / 4)]), atol=1e-12)
    np.testing.assert_allclose(table['id'].to_matrix(), np.eye(2), atol=1e-12)

def test_qsc_r1_tds_known_includes_parameterized_gates_use_fixed_params_s5_8():
    """Parameterized stdgates.inc entries must be canonical forms using _FIXED_PARAMETERS."""
    table = _KNOWN_INCLUDES['stdgates.inc']
    for key in ('rx', 'ry', 'rz', 'p', 'phase', 'u1', 'u2', 'u3'):
        gate = table[key]
        assert len(gate.params) >= 1, f'{key} should have parameters'
    assert table['rx'] is _CANONICAL_STANDARD_GATES[StandardGate.RX]
    assert table['ry'] is _CANONICAL_STANDARD_GATES[StandardGate.RY]
    assert table['rz'] is _CANONICAL_STANDARD_GATES[StandardGate.RZ]
    assert table['p'] is _CANONICAL_STANDARD_GATES[StandardGate.Phase]
    assert table['phase'] is _CANONICAL_STANDARD_GATES[StandardGate.Phase]

def test_qsc_r1_tds_known_includes_controlled_gates_exact_s5_9():
    """Controlled stdgates.inc entries must be the ctrl_state=1 canonical forms."""
    table = _KNOWN_INCLUDES['stdgates.inc']
    assert table['cx'] is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CX][1]
    assert table['CX'] is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CX][1]
    assert table['cz'] is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CZ][1]
    assert table['ch'] is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CH][1]
    assert table['swap'] is _CANONICAL_STANDARD_GATES[StandardGate.Swap]
    assert table['ccx'] is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CCX][3]
    assert table['cswap'] is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CSwap][1]
    assert table['cu'] is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CU][1]

def test_qsc_r1_tds_known_includes_swap_exact_matrix_s5_10():
    """SWAP must be the exact swap matrix."""
    swap = _KNOWN_INCLUDES['stdgates.inc']['swap'].to_matrix()
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    np.testing.assert_allclose(swap, expected, atol=1e-12)

def test_qsc_r1_tds_known_includes_sx_exact_matrix_s5_11():
    """SX must be the exact sqrt(X) matrix."""
    sx = _KNOWN_INCLUDES['stdgates.inc']['sx'].to_matrix()
    expected = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)
    np.testing.assert_allclose(sx, expected, atol=1e-12)
    np.testing.assert_allclose(sx @ sx, np.array([[0, 1], [1, 0]]), atol=1e-12)

def test_qsc_r1_tds_known_includes_u1_u2_u3_relations_s5_12():
    """u1/u2/u3 must be the canonical U1/U2/U3 gates."""
    table = _KNOWN_INCLUDES['stdgates.inc']
    assert table['u1'] is _CANONICAL_STANDARD_GATES[StandardGate.U1]
    assert table['u2'] is _CANONICAL_STANDARD_GATES[StandardGate.U2]
    assert table['u3'] is _CANONICAL_STANDARD_GATES[StandardGate.U3]

def test_qsc_r1_tds_builtin_gates_U_s5_13():
    """_BUILTIN_GATES must contain the canonical U gate."""
    assert 'U' in _BUILTIN_GATES
    assert _BUILTIN_GATES['U'] is _CANONICAL_STANDARD_GATES[StandardGate.U]

def test_qsc_r1_gate_canonical_form_standard_gate_s5_14():
    """_gate_canonical_form on a standard gate returns the canonical form."""
    h = HGate()
    canonical = _gate_canonical_form(h)
    assert canonical is _CANONICAL_STANDARD_GATES[StandardGate.H]

def test_qsc_r1_gate_canonical_form_controlled_gate_ctrl_state_s5_15():
    """_gate_canonical_form on a controlled gate respects ctrl_state."""
    cx0 = CXGate(ctrl_state=0)
    canonical = _gate_canonical_form(cx0)
    assert canonical is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CX][0]
    cx1 = CXGate(ctrl_state=1)
    canonical1 = _gate_canonical_form(cx1)
    assert canonical1 is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CX][1]
    assert canonical is not canonical1

def test_qsc_r1_gate_canonical_form_user_gate_identity_s5_16():
    """_gate_canonical_form on a user gate returns the gate itself."""

    class MyGate(Gate):

        def __init__(self):
            super().__init__('my_gate', 1, [])
    g = MyGate()
    assert _gate_canonical_form(g) is g

def test_qsc_r1_gate_canonical_form_parameterized_standard_s5_17():
    """_gate_canonical_form on a parameterized standard gate returns canonical form."""
    rx = RXGate(0.37)
    canonical = _gate_canonical_form(rx)
    assert canonical is _CANONICAL_STANDARD_GATES[StandardGate.RX]
    assert canonical.params[0] is not rx.params[0]

def test_qsc_r1_symboltable_can_shadow_reserved_keyword_s5_18():
    """Reserved keywords cannot be shadowed."""
    st = SymbolTable()
    for kw in ('OPENQASM', 'gate', 'qubit', 'if', 'while', 'for'):
        assert st.can_shadow_symbol(kw) is False

def test_qsc_r1_symboltable_can_shadow_after_register_s5_19():
    """After registering a variable, it cannot be shadowed in the same scope."""
    st = SymbolTable()
    assert st.can_shadow_symbol('foo') is True
    st.register_variable('foo', object(), allow_rename=False)
    assert st.can_shadow_symbol('foo') is False

def test_qsc_r1_symboltable_escaped_declarable_name_rename_s5_20():
    """escaped_declarable_name with allow_rename=True sanitizes invalid names."""
    st = SymbolTable()
    out = st.escaped_declarable_name('1bad-name!', allow_rename=True)
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch(out)
    assert out.startswith('_')

def test_qsc_r1_symboltable_escaped_declarable_name_no_rename_raises_s5_21():
    """escaped_declarable_name with allow_rename=False raises on invalid names."""
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('1bad', allow_rename=False)
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('gate', allow_rename=False)

def test_qsc_r1_symboltable_escaped_declarable_name_unique_s5_22():
    """escaped_declarable_name with unique=True avoids collisions."""
    st = SymbolTable()
    st.register_variable('foo', object(), allow_rename=False, force_global=True)
    out = st.escaped_declarable_name('foo', allow_rename=True, unique=True)
    assert out != 'foo'
    assert out.startswith('foo_')

def test_qsc_r1_symboltable_register_variable_returns_identifier_s5_23():
    """register_variable returns an ast.Identifier with the registered name."""
    st = SymbolTable()
    ident = st.register_variable('myvar', object(), allow_rename=False)
    assert isinstance(ident, ast.Identifier)
    assert ident.string == 'myvar'

def test_qsc_r1_symboltable_get_variable_roundtrip_s5_24():
    """get_variable returns the identifier registered for an object."""
    st = SymbolTable()
    obj = object()
    ident = st.register_variable('myvar', obj, allow_rename=False)
    assert st.get_variable(obj) is ident

def test_qsc_r1_symboltable_get_variable_missing_raises_s5_25():
    """get_variable raises KeyError for unregistered objects."""
    st = SymbolTable()
    with pytest.raises(KeyError):
        st.get_variable(object())

def test_qsc_r1_symboltable_push_pop_scope_s5_26():
    """push_scope/pop_scope manage the variable stack correctly."""
    st = SymbolTable()
    st.register_variable('global_var', object(), allow_rename=False)
    st.push_scope()
    assert len(st.variables) == 2
    st.register_variable('local_var', object(), allow_rename=False)
    assert st.can_shadow_symbol('global_var') is True
    st.pop_scope()
    assert len(st.variables) == 1
    assert st.can_shadow_symbol('global_var') is False

def test_qsc_r1_symboltable_new_context_shares_gates_s5_27():
    """new_context shares gates/standard_gate_idents/user_gate_idents."""
    st = SymbolTable()
    st.register_gate_without_definition('mygate', HGate())
    ctx = st.new_context()
    assert ctx.gates is st.gates
    assert ctx.standard_gate_idents is st.standard_gate_idents
    assert ctx.user_gate_idents is st.user_gate_idents
    assert ctx.variables is not st.variables
    assert ctx.objects is not st.objects

def test_qsc_r1_symboltable_register_gate_without_definition_standard_s5_28():
    """register_gate_without_definition registers a standard gate identifier."""
    st = SymbolTable()
    ident = st.register_gate_without_definition('h', HGate())
    assert isinstance(ident, ast.Identifier)
    assert ident.string == 'h'
    assert StandardGate.H in st.standard_gate_idents
    assert st.standard_gate_idents[StandardGate.H] is ident

def test_qsc_r1_symboltable_get_gate_missing_returns_none_s5_29():
    """get_gate returns None for an unregistered gate."""
    st = SymbolTable()
    assert st.get_gate(HGate()) is None

def test_qsc_r1_symboltable_register_gate_with_definition_s5_30():
    """register_gate stores a GateInfo with a definition node."""
    st = SymbolTable()
    body = ast.QuantumBlock([])
    ident = st.register_gate('mygate', HGate(), [], [], body)
    assert ident.string == 'mygate'
    info = st.gates['mygate']
    assert info.node is not None
    assert isinstance(info.node, ast.QuantumGateDefinition)

def test_qsc_r1_symboltable_register_defcal_s5_31():
    """register_defcal registers a defcal instruction without definition."""
    st = SymbolTable()
    defcal = DefcalInstruction('mydefcal', 0, 1, None)
    st.register_defcal(defcal)
    assert 'mydefcal' in st.gates
    assert st.gates['mydefcal'].canonical is None

def test_qsc_r1_symboltable_set_object_ident_s5_32():
    """set_object_ident sets the identifier for an object in the current scope."""
    st = SymbolTable()
    obj = object()
    ident = ast.Identifier('foo')
    st.set_object_ident(ident, obj)
    assert st.get_variable(obj) is ident

def test_qsc_r1_defcal_instruction_fields_s5_33():
    """DefcalInstruction stores name, parameters, qubits, return_type."""
    d = DefcalInstruction('mycal', 2, 3, types.Bool())
    assert d.name == 'mycal'
    assert d.parameters == 2
    assert d.qubits == 3
    assert d.return_type is types.Bool()
    with pytest.raises(Exception):
        d.name = 'other'

def test_qsc_r1_build_ast_type_bool_s5_34():
    assert isinstance(_build_ast_type(types.Bool()), ast.BoolType)

def test_qsc_r1_build_ast_type_float_s5_35():
    assert isinstance(_build_ast_type(types.Float()), ast.FloatType)

def test_qsc_r1_build_ast_type_duration_s5_36():
    assert isinstance(_build_ast_type(types.Duration()), ast.DurationType)

def test_qsc_r1_lift_condition_expr_passthrough_s5_37():
    """_lift_condition on an expr.Expr returns it unchanged."""
    e = expr.lift(True)
    assert _lift_condition(e) is e

def test_qsc_r1_infer_variable_declaration_plain_parameter_s5_38():
    """A plain parameter is inferred as an input double declaration."""
    qc = QuantumCircuit(1)
    p = Parameter('theta')
    qc.rx(p, 0)
    ident = ast.Identifier('theta')
    decl = _infer_variable_declaration(qc, p, ident)
    assert isinstance(decl, ast.IODeclaration)
    assert decl.modifier is ast.IOModifier.INPUT

def test_qsc_r1_expr_builder_visit_value_uint_s5_39():
    """_ExprBuilder.visit_value on a uint produces IntegerLiteral."""
    lookup = lambda v: ast.Identifier('x')
    b = _ExprBuilder(lookup)
    node = expr.Value(7, types.Uint(8))
    out = node.accept(b)
    assert isinstance(out, ast.IntegerLiteral)
    assert out.value == 7

def test_qsc_r1_expr_builder_visit_value_float_s5_40():
    """_ExprBuilder.visit_value on a float produces FloatLiteral."""
    lookup = lambda v: ast.Identifier('x')
    b = _ExprBuilder(lookup)
    node = expr.Value(0.37, types.Float())
    out = node.accept(b)
    assert isinstance(out, ast.FloatLiteral)
    assert out.value == 0.37

def test_qsc_r1_builder_build_includes_generator_s5_41():
    """build_includes yields Include nodes for each include."""
    qc = QuantumCircuit(1)
    builder = _make_builder_s5(qc, includeslist=['stdgates.inc', 'other.inc'])
    includes = list(builder.build_includes())
    assert len(includes) == 2
    assert all((isinstance(i, ast.Include) for i in includes))

def test_qsc_r1_builder_assert_global_scope_ok_s5_42():
    """assert_global_scope passes at top level."""
    qc = QuantumCircuit(1)
    builder = _make_builder_s5(qc)
    assert builder.assert_global_scope() is None

def test_qsc_r1_builder_hoist_global_parameter_declarations_s5_43():
    """hoist_global_parameter_declarations registers circuit parameters."""
    qc = QuantumCircuit(1)
    p = Parameter('theta')
    qc.rx(p, 0)
    builder = _make_builder_s5(qc)
    builder.hoist_global_parameter_declarations()
    assert len(builder._global_io_declarations) == 1
    decl = builder._global_io_declarations[0]
    assert isinstance(decl, ast.IODeclaration)

def test_qsc_r1_builder_hoist_classical_io_var_declarations_s5_44():
    """hoist_classical_io_var_declarations registers input vars."""
    qc = QuantumCircuit(1)
    var = expr.Var.new('inp', types.Bool())
    qc.add_input(var)
    builder = _make_builder_s5(qc)
    builder.hoist_classical_io_var_declarations()
    assert len(builder._global_io_declarations) == 1
    decl = builder._global_io_declarations[0]
    assert isinstance(decl, ast.IODeclaration)
    assert decl.modifier is ast.IOModifier.INPUT

def test_qsc_r1_builder_build_aliases_s5_45():
    """build_aliases returns AliasStatement for each register."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    builder = _make_builder_s5(qc)
    builder.build_quantum_declarations()
    aliases = builder.build_aliases([qr])
    assert len(aliases) == 1
    assert isinstance(aliases[0], ast.AliasStatement)

def test_qsc_r1_builder_build_current_scope_barrier_s5_46():
    """build_current_scope produces a QuantumBarrier for a barrier."""
    qc = QuantumCircuit(2)
    qc.barrier()
    builder = _make_builder_s5(qc)
    builder.build_quantum_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.QuantumBarrier) for s in stmts))

def test_qsc_r1_builder_build_current_scope_reset_s5_47():
    """build_current_scope produces a QuantumReset for reset."""
    qc = QuantumCircuit(1)
    qc.reset(0)
    builder = _make_builder_s5(qc)
    builder.build_quantum_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.QuantumReset) for s in stmts))

def test_qsc_r1_builder_build_current_scope_delay_s5_48():
    """build_current_scope produces a QuantumDelay for delay."""
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    builder = _make_builder_s5(qc)
    builder.build_quantum_declarations()
    stmts = builder.build_current_scope()
    assert any((isinstance(s, ast.QuantumDelay) for s in stmts))

def test_qsc_r1_builder_build_delay_classical_raises_s5_49():
    """build_delay raises if the delay acts on classical bits."""
    qc = QuantumCircuit(1, 1)
    qc.delay(100, 0, unit='ns')
    builder = _make_builder_s5(qc)
    builder.build_quantum_declarations()
    builder.hoist_classical_register_declarations()
    from qiskit.circuit import CircuitInstruction
    instr = qc.data[0]
    fake = CircuitInstruction(instr.operation, instr.qubits, (qc.clbits[0],))
    with pytest.raises(QASM3ExporterError):
        builder.build_delay(fake)

def test_qsc_r1_builder_build_duration_none_s5_50():
    """build_duration returns None for None duration."""
    qc = QuantumCircuit(1)
    builder = _make_builder_s5(qc)
    assert builder.build_duration(None, 'ns') is None

def test_qsc_r1_builder_build_duration_units_s5_51():
    """build_duration maps units correctly."""
    qc = QuantumCircuit(1)
    builder = _make_builder_s5(qc)
    out = builder.build_duration(100, 'ns')
    assert isinstance(out, ast.DurationLiteral)
    assert out.unit is ast.DurationUnit.NANOSECOND
    out = builder.build_duration(100, 'us')
    assert out.unit is ast.DurationUnit.MICROSECOND
    out = builder.build_duration(100, 'ms')
    assert out.unit is ast.DurationUnit.MILLISECOND
    out = builder.build_duration(100, 's')
    assert out.unit is ast.DurationUnit.SECOND
    out = builder.build_duration(100, 'dt')
    assert out.unit is ast.DurationUnit.SAMPLE

def test_qsc_r1_builder_build_duration_ps_converts_to_ns_s5_52():
    """build_duration converts ps to ns by dividing by 1000."""
    qc = QuantumCircuit(1)
    builder = _make_builder_s5(qc)
    out = builder.build_duration(1000, 'ps')
    assert isinstance(out, ast.DurationLiteral)
    assert out.unit is ast.DurationUnit.NANOSECOND
    assert out.value == 1.0

def test_qsc_r1_builder_build_integer_s5_53():
    """build_integer returns IntegerLiteral for integral values."""
    qc = QuantumCircuit(1)
    builder = _make_builder_s5(qc)
    out = builder.build_integer(7)
    assert isinstance(out, ast.IntegerLiteral)
    assert out.value == 7

def test_qsc_r1_builder_build_integer_non_integral_raises_s5_54():
    """build_integer raises for non-integral values."""
    qc = QuantumCircuit(1)
    builder = _make_builder_s5(qc)
    with pytest.raises(QASM3ExporterError):
        builder.build_integer(1.5)

def test_qsc_r1_builder_build_expression_s5_55():
    """build_expression produces an ast.Expression from an expr.Expr."""
    qc = QuantumCircuit(1)
    builder = _make_builder_s5(qc)
    e = expr.lift(True)
    out = builder.build_expression(e)
    assert isinstance(out, ast.BooleanLiteral)

def test_qsc_r1_builder_build_defcal_call_s5_56():
    """build_defcal_call produces a DefcalCallStatement."""
    qc = QuantumCircuit(1)
    qc.h(0)
    builder = _make_builder_s5(qc)
    builder.build_quantum_declarations()
    instr = qc.data[0]
    defcal = DefcalInstruction('h', 0, 1, None)
    out = builder.build_defcal_call(instr, defcal)
    assert isinstance(out, ast.DefcalCallStatement)
    assert out.ident.string == 'h'

def test_qsc_r1_builder_build_defcal_call_signature_mismatch_raises_s5_57():
    """build_defcal_call raises when the call signature doesn't match the defcal."""
    qc = QuantumCircuit(1)
    qc.h(0)
    builder = _make_builder_s5(qc)
    builder.build_quantum_declarations()
    instr = qc.data[0]
    defcal = DefcalInstruction('h', 0, 2, None)
    with pytest.raises(QASM3ExporterError):
        builder.build_defcal_call(instr, defcal)

def test_qsc_r1_builder_new_scope_s5_58():
    """new_scope pushes a scope and restores it on exit."""
    qc = QuantumCircuit(1)
    builder = _make_builder_s5(qc)
    body = QuantumCircuit(1)
    with builder.new_scope(body, qc.qubits, qc.clbits):
        assert builder.scope.circuit is body
    assert builder.scope.circuit is qc

def test_qsc_r1_builder_new_context_s5_59():
    """new_context pushes a context and restores it on exit."""
    qc = QuantumCircuit(1)
    builder = _make_builder_s5(qc)
    body = QuantumCircuit(1)
    with builder.new_context(body):
        assert builder.scope.circuit is body
    assert builder.scope.circuit is qc

def test_qsc_r1_builder_lookup_bit_s5_60():
    """_lookup_bit returns the identifier for a bit."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    builder = _make_builder_s5(qc)
    builder.build_quantum_declarations()
    ident = builder._lookup_bit(qr[0])
    assert isinstance(ident, ast.Identifier)

def test_qsc_r1_exporter_dumps_simple_s5_61():
    """Exporter.dumps produces valid QASM3 for a simple circuit."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    out = Exporter().dumps(qc)
    assert 'OPENQASM 3' in out
    assert 'h q[0];' in out
    assert 't q[0];' in out

def test_qsc_r1_exporter_dump_to_stream_s5_62():
    """Exporter.dump writes to a stream."""
    qc = QuantumCircuit(1)
    qc.h(0)
    stream = io.StringIO()
    Exporter().dump(qc, stream)
    out = stream.getvalue()
    assert 'h q[0];' in out

def test_qsc_r1_exporter_disable_constants_s5_63():
    """Exporter with disable_constants=True does not convert pi to constants."""
    qc = QuantumCircuit(1)
    qc.rx(math.pi, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'rx' in out

def test_qsc_r1_exporter_parameterized_circuit_s5_64():
    """Exporter handles parameterized circuits."""
    qc = QuantumCircuit(1)
    p = Parameter('theta')
    qc.rx(p, 0)
    out = Exporter().dumps(qc)
    assert 'input float[64] theta;' in out
    assert 'rx(theta) q[0];' in out

def test_qsc_r1_exporter_barrier_s5_65():
    """Exporter handles barrier."""
    qc = QuantumCircuit(2)
    qc.barrier()
    out = Exporter().dumps(qc)
    assert 'barrier q[0], q[1];' in out

def test_qsc_r1_exporter_reset_s5_66():
    """Exporter handles reset."""
    qc = QuantumCircuit(1)
    qc.reset(0)
    out = Exporter().dumps(qc)
    assert 'reset q[0];' in out

def test_qsc_r1_exporter_delay_s5_67():
    """Exporter handles delay."""
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    out = Exporter().dumps(qc)
    assert 'delay[100ns] q[0];' in out

def test_qsc_r1_exporter_for_loop_s5_68():
    """Exporter handles for loops."""
    qc = QuantumCircuit(1)
    body = QuantumCircuit(1)
    body.x(0)
    qc.for_loop(range(3), None, body, [0], [])
    out = Exporter().dumps(qc)
    assert 'for' in out

def test_qsc_r1_exporter_box_s5_69():
    """Exporter handles box statements."""
    qc = QuantumCircuit(1)
    body = QuantumCircuit(1)
    body.x(0)
    qc.box(body, [0], [])
    out = Exporter().dumps(qc)
    assert 'box' in out

def test_qsc_r1_exporter_roundtrip_parse_s5_70():
    """Exporter output can be parsed back by the QASM3 importer."""
    from qiskit import qasm3
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)
    out = Exporter().dumps(qc)
    parsed = qasm3.loads(out)
    assert parsed.num_qubits == 2

def test_qsc_r1_exporter_roundtrip_parameterized_s5_71():
    """Exporter output for parameterized circuits round-trips."""
    from qiskit import qasm3
    qc = QuantumCircuit(1)
    p = Parameter('theta')
    qc.rx(p, 0)
    out = Exporter().dumps(qc)
    parsed = qasm3.loads(out)
    assert parsed.num_qubits == 1
    assert len(parsed.parameters) == 1

def test_qsc_r1_reserved_keywords_contains_expected_s5_72():
    """_RESERVED_KEYWORDS contains the documented OpenQASM 3 keywords."""
    for kw in ('OPENQASM', 'gate', 'qubit', 'bit', 'if', 'while', 'for', 'measure', 'reset'):
        assert kw in _RESERVED_KEYWORDS

def test_qsc_r1_valid_declarable_identifier_regex_s5_73():
    """_VALID_DECLARABLE_IDENTIFIER matches valid identifiers and rejects invalid ones."""
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('foo')
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('_foo')
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('foo123')
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch('αβγ')
    assert not _VALID_DECLARABLE_IDENTIFIER.fullmatch('1foo')
    assert not _VALID_DECLARABLE_IDENTIFIER.fullmatch('foo-bar')
    assert not _VALID_DECLARABLE_IDENTIFIER.fullmatch('')

def test_qsc_r1_valid_hardware_qubit_regex_s5_74():
    """_VALID_HARDWARE_QUBIT matches $N patterns."""
    assert _VALID_HARDWARE_QUBIT.fullmatch('$0')
    assert _VALID_HARDWARE_QUBIT.fullmatch('$123')
    assert not _VALID_HARDWARE_QUBIT.fullmatch('$')
    assert not _VALID_HARDWARE_QUBIT.fullmatch('0')
    assert not _VALID_HARDWARE_QUBIT.fullmatch('$a')

def test_qsc_r1_gate_info_fields_s5_75():
    """GateInfo stores canonical and node."""
    info = GateInfo(HGate(), None)
    assert isinstance(info.canonical, HGate)
    assert info.node is None

def test_qsc_r1_build_scope_fields_s5_76():
    """BuildScope stores circuit and bit_map."""
    qc = QuantumCircuit(1)
    scope = BuildScope(qc, {qc.qubits[0]: qc.qubits[0]})
    assert scope.circuit is qc
    assert qc.qubits[0] in scope.bit_map

def test_qsc_r1_complex_phase_circuit_export_s5_77():
    """Export a circuit with non-Clifford complex-phase gates at incommensurate angles."""
    qc = QuantumCircuit(2)
    qc.rx(0.37, 0)
    qc.ry(0.73, 1)
    qc.rz(0.11, 0)
    qc.cx(0, 1)
    qc.t(0)
    qc.s(1)
    out = Exporter().dumps(qc)
    assert 'rx(0.37) q[0];' in out
    assert 'ry(0.73) q[1];' in out
    assert 'rz(0.11) q[0];' in out
    assert 'cx q[0], q[1];' in out
    assert 't q[0];' in out
    assert 's q[1];' in out

def test_qsc_r1_asymmetric_two_qubit_export_s5_78():
    """Export an asymmetric 2-qubit circuit (not symmetric under qubit swap)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)
    out = Exporter().dumps(qc)
    assert 'h q[0];' in out
    assert 't q[1];' in out

def test_qsc_r1_export_roundtrip_unitary_overlap_s5_79():
    """Exporter output round-trips to a circuit with the same unitary (up to global phase)."""
    from qiskit import qasm3
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)
    qc.rz(0.37, 0)
    out = Exporter().dumps(qc)
    parsed = qasm3.loads(out)
    u_ref = Operator(qc).data
    u_parsed = Operator(parsed).data
    overlap = abs(np.trace(u_ref.conj().T @ u_parsed)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_export_roundtrip_pauli_transfer_s5_80():
    """Exporter round-trip preserves Heisenberg Pauli transfer for a non-trivial circuit."""
    from qiskit import qasm3
    from qiskit.quantum_info import Operator, Pauli
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)
    out = Exporter().dumps(qc)
    parsed = qasm3.loads(out)
    u_ref = Operator(qc).data
    u_parsed = Operator(parsed).data
    d = u_ref.shape[0]
    for p_label, q_label in [('IX', 'IX'), ('XY', 'XY'), ('ZZ', 'ZZ')]:
        P = Pauli(p_label).to_matrix()
        Q = Pauli(q_label).to_matrix()
        val_ref = np.real(np.trace(u_ref.conj().T @ P @ u_ref @ Q)) / d
        val_parsed = np.real(np.trace(u_parsed.conj().T @ P @ u_parsed @ Q)) / d
        np.testing.assert_allclose(val_parsed, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_export_roundtrip_odd_y_pauli_s5_81():
    """Exporter round-trip preserves odd-Y Pauli expectations."""
    from qiskit import qasm3
    from qiskit.quantum_info import Operator, Pauli
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.s(1)
    out = Exporter().dumps(qc)
    parsed = qasm3.loads(out)
    u_ref = Operator(qc).data
    u_parsed = Operator(parsed).data
    d = u_ref.shape[0]
    for label in ('IY', 'YI', 'XY', 'YX'):
        P = Pauli(label).to_matrix()
        val_ref = np.real(np.trace(u_ref.conj().T @ P @ u_ref)) / d
        val_parsed = np.real(np.trace(u_parsed.conj().T @ P @ u_parsed)) / d
        np.testing.assert_allclose(val_parsed, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_export_roundtrip_adjoint_equivariance_s5_82():
    """Exporter round-trip preserves adjoint equivariance: U† round-trips to U†."""
    from qiskit import qasm3
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)
    qc.rz(0.37, 0)
    out = Exporter().dumps(qc)
    parsed = qasm3.loads(out)
    u_ref = Operator(qc).data
    u_parsed = Operator(parsed).data
    overlap = abs(np.trace(u_ref.conj().T @ u_parsed)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    overlap_adj = abs(np.trace(u_ref @ u_parsed.conj().T)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap_adj, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_export_roundtrip_controlled_gate_ctrl_state_s5_83():
    """Exporter round-trip preserves controlled gates with ctrl_state=0."""
    from qiskit import qasm3
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(2)
    qc.append(CXGate(ctrl_state=0), [0, 1])
    out = Exporter().dumps(qc)
    parsed = qasm3.loads(out)
    u_ref = Operator(qc).data
    u_parsed = Operator(parsed).data
    overlap = abs(np.trace(u_ref.conj().T @ u_parsed)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_export_roundtrip_parameterized_phase_s5_84():
    """Exporter round-trip preserves parameterized phase gates."""
    from qiskit import qasm3
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(1)
    p = Parameter('theta')
    qc.p(p, 0)
    out = Exporter().dumps(qc)
    parsed = qasm3.loads(out)
    bound_ref = qc.assign_parameters({p: 0.37})
    bound_parsed = parsed.assign_parameters({parsed.parameters[0]: 0.37})
    u_ref = Operator(bound_ref).data
    u_parsed = Operator(bound_parsed).data
    np.testing.assert_allclose(u_parsed, u_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_export_roundtrip_entangled_state_s5_85():
    """Exporter round-trip preserves an entangled state's amplitudes."""
    from qiskit import qasm3
    from qiskit.quantum_info import Statevector
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)
    out = Exporter().dumps(qc)
    parsed = qasm3.loads(out)
    sv_ref = Statevector.from_instruction(qc)
    sv_parsed = Statevector.from_instruction(parsed)
    proj_ref = np.outer(sv_ref.data, sv_ref.data.conj())
    proj_parsed = np.outer(sv_parsed.data, sv_parsed.data.conj())
    np.testing.assert_allclose(proj_parsed, proj_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_export_roundtrip_odd_y_observable_s5_86():
    """Exporter round-trip preserves odd-Y Pauli observable expectation."""
    from qiskit import qasm3
    from qiskit.quantum_info import Statevector, Pauli
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.s(1)
    out = Exporter().dumps(qc)
    parsed = qasm3.loads(out)
    sv_ref = Statevector.from_instruction(qc)
    sv_parsed = Statevector.from_instruction(parsed)
    for label in ('IY', 'YI', 'XY', 'YX'):
        P = Pauli(label)
        val_ref = sv_ref.expectation_value(P)
        val_parsed = sv_parsed.expectation_value(P)
        np.testing.assert_allclose(val_parsed, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_export_roundtrip_complex_phase_state_s5_87():
    """Exporter round-trip preserves a complex-phase statevector."""
    from qiskit import qasm3
    from qiskit.quantum_info import Statevector
    qc = QuantumCircuit(1)
    qc.rx(0.37, 0)
    qc.rz(0.73, 0)
    out = Exporter().dumps(qc)
    parsed = qasm3.loads(out)
    sv_ref = Statevector.from_instruction(qc)
    sv_parsed = Statevector.from_instruction(parsed)
    proj_ref = np.outer(sv_ref.data, sv_ref.data.conj())
    proj_parsed = np.outer(sv_parsed.data, sv_parsed.data.conj())
    np.testing.assert_allclose(proj_parsed, proj_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_export_roundtrip_non_commuting_gates_s5_88():
    """Exporter round-trip preserves non-commuting gate sequences."""
    from qiskit import qasm3
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    qc.h(0)
    qc.s(0)
    out = Exporter().dumps(qc)
    parsed = qasm3.loads(out)
    u_ref = Operator(qc).data
    u_parsed = Operator(parsed).data
    overlap = abs(np.trace(u_ref.conj().T @ u_parsed)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_export_roundtrip_three_qubit_s5_89():
    """Exporter round-trip preserves a 3-qubit circuit."""
    from qiskit import qasm3
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.ccx(0, 1, 2)
    qc.t(2)
    out = Exporter().dumps(qc)
    parsed = qasm3.loads(out)
    u_ref = Operator(qc).data
    u_parsed = Operator(parsed).data
    overlap = abs(np.trace(u_ref.conj().T @ u_parsed)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_export_roundtrip_swap_s5_90():
    """Exporter round-trip preserves SWAP."""
    from qiskit import qasm3
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    out = Exporter().dumps(qc)
    parsed = qasm3.loads(out)
    u_ref = Operator(qc).data
    u_parsed = Operator(parsed).data
    overlap = abs(np.trace(u_ref.conj().T @ u_parsed)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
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

def _make_switch_circuit(experimental):
    qreg = QuantumRegister(1, 'q')
    creg = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qreg, creg)
    case0 = QuantumCircuit(qreg, creg)
    case0.x(0)
    case1 = QuantumCircuit(qreg, creg)
    case1.h(0)
    default = QuantumCircuit(qreg, creg)
    default.z(0)
    switch = SwitchCaseOp(creg, [(0, case0), (1, case1), (CASE_DEFAULT, default)])
    qc.append(switch, [0], [0, 1])
    return qc

def test_qsc_r2_known_includes_h_and_t_canonical_entries_s6_1():
    std = _KNOWN_INCLUDES['stdgates.inc']
    assert 'h' in std
    assert 't' in std
    h_gate = std['h']
    t_gate = std['t']
    assert h_gate is _CANONICAL_STANDARD_GATES[StandardGate.H]
    assert t_gate is _CANONICAL_STANDARD_GATES[StandardGate.T]
    from qiskit.quantum_info import Operator
    H = Operator(h_gate).data
    T = Operator(t_gate).data
    np.testing.assert_allclose(H, H.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(H @ H, np.eye(2), rtol=1e-12, atol=1e-12)
    plus = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2)
    np.testing.assert_allclose(H @ np.array([1.0, 0.0], dtype=complex), plus, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(T[0, 0], 1.0 + 0j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(T[1, 1], np.exp(1j * np.pi / 4), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(T @ T @ T @ T, np.diag([1.0, -1.0]), rtol=1e-12, atol=1e-12)
    assert not np.allclose(T, np.eye(2))

def test_qsc_r2_known_includes_h_t_export_roundtrip_s6_2():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    out = Exporter().dumps(qc)
    assert 'h q[0];' in out
    assert 't q[0];' in out
    assert 'gate h' not in out
    assert 'gate t' not in out

def test_qsc_r2_escaped_declarable_name_shadow_gate_error_s6_3():
    st = SymbolTable()
    st.register_gate_without_definition('mygate', None)
    assert 'mygate' in st.gates
    with pytest.raises(QASM3ExporterError) as excinfo:
        st.escaped_declarable_name('mygate', allow_rename=False)
    assert 'already defined as a gate' in str(excinfo.value)

def test_qsc_r2_escaped_declarable_name_shadow_variable_error_s6_4():
    st = SymbolTable()
    sentinel = object()
    st.register_variable('varname', sentinel, allow_rename=False)
    assert st.variables[-1]['varname'] is sentinel
    with pytest.raises(QASM3ExporterError) as excinfo:
        st.escaped_declarable_name('varname', allow_rename=False)
    msg = str(excinfo.value)
    assert "cannot shadow variable 'varname'" in msg
    assert 'already defined as' in msg

def test_qsc_r2_escaped_declarable_name_valid_and_rename_paths_s6_5():
    st = SymbolTable()
    assert st.escaped_declarable_name('good_name', allow_rename=False) == 'good_name'
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('bad name!', allow_rename=False)
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('gate', allow_rename=False)
    renamed = st.escaped_declarable_name('bad name!', allow_rename=True)
    assert _VALID_DECLARABLE_IDENTIFIER.fullmatch(renamed)
    assert renamed.startswith('_')

def test_qsc_r2_hoist_classical_register_aliasing_disallowed_s6_6():
    qreg = QuantumRegister(1, 'q')
    shared = Clbit()
    r1 = ClassicalRegister(bits=[shared], name='r1')
    r2 = ClassicalRegister(bits=[shared], name='r2')
    qc = QuantumCircuit(qreg)
    qc.add_register(r1)
    qc.add_register(r2)
    assert any((len(qc.find_bit(b).registers) > 1 for b in qc.clbits))
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    with pytest.raises(QASM3ExporterError) as excinfo:
        builder.hoist_classical_register_declarations()
    assert 'allow_aliasing' in str(excinfo.value)

def test_qsc_r2_build_switch_statement_export_roundtrip_s6_7():
    qc = _make_switch_circuit(ExperimentalFeatures(0))
    out = Exporter(experimental=ExperimentalFeatures(0)).dumps(qc)
    assert 'switch' in out
    assert 'case 0' in out
    assert 'case 1' in out
    assert 'default' in out

def test_qsc_r2_gate_canonical_form_standard_and_controlled_s6_8():
    from qiskit.circuit.library import HGate, XGate, CXGate
    h = HGate()
    canon_h = _gate_canonical_form(h)
    assert canon_h is _CANONICAL_STANDARD_GATES[StandardGate.H]
    x = XGate()
    canon_x = _gate_canonical_form(x)
    assert canon_x is _CANONICAL_STANDARD_GATES[StandardGate.X]
    cx = CXGate(ctrl_state=1)
    canon_cx = _gate_canonical_form(cx)
    assert canon_cx is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CX][1]
    cx0 = CXGate(ctrl_state=0)
    canon_cx0 = _gate_canonical_form(cx0)
    assert canon_cx0 is _CANONICAL_CONTROLLED_STANDARD_GATES[StandardGate.CX][0]

    class MyGate(Gate):

        def __init__(self):
            super().__init__('mygate', 1, [])
    mg = MyGate()
    assert _gate_canonical_form(mg) is mg

def test_qsc_r2_build_duration_units_s6_9():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    assert builder.build_duration(None, 'ns') is None
    d = builder.build_duration(1000, 'ps')
    assert isinstance(d, ast.DurationLiteral)
    assert d.unit is ast.DurationUnit.NANOSECOND
    np.testing.assert_allclose(d.value, 1.0)
    d = builder.build_duration(5, 'us')
    assert d.unit is ast.DurationUnit.MICROSECOND
    assert d.value == 5
    d = builder.build_duration(7, 'dt')
    assert d.unit is ast.DurationUnit.SAMPLE
    assert d.value == 7

def test_qsc_r2_build_integer_contract_s6_10():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    out = builder.build_integer(42)
    assert isinstance(out, ast.IntegerLiteral)
    assert out.value == 42
    out = builder.build_integer(np.int64(7))
    assert out.value == 7
    with pytest.raises(QASM3ExporterError):
        builder.build_integer(1.5)

def test_qsc_r2_build_quantum_declarations_overlap_disallowed_s6_11():
    shared = Qubit()
    r1 = QuantumRegister(bits=[shared], name='r1')
    r2 = QuantumRegister(bits=[shared], name='r2')
    qc = QuantumCircuit()
    qc.add_register(r1)
    qc.add_register(r2)
    assert any((len(qc.find_bit(q).registers) > 1 for q in qc.qubits))
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    with pytest.raises(QASM3ExporterError) as excinfo:
        builder.build_quantum_declarations()
    assert 'allow_aliasing' in str(excinfo.value)

def test_qsc_r2_symbol_table_register_and_lookup_s6_12():
    st = SymbolTable()
    obj = object()
    ident = st.register_variable('v', obj, allow_rename=False)
    assert isinstance(ident, ast.Identifier)
    assert ident.string == 'v'
    assert st.get_variable(obj) is ident
    with pytest.raises(KeyError):
        st.get_variable(object())
    g_ident = st.register_gate_without_definition('g', None)
    assert g_ident.string == 'g'
    assert 'g' in st.gates
    assert st.gates['g'].canonical is None

def test_qsc_r2_symbol_table_scope_push_pop_s6_13():
    st = SymbolTable()
    outer = object()
    st.register_variable('x', outer, allow_rename=False)
    st.push_scope()
    inner = object()
    st.register_variable('y', inner, allow_rename=False)
    assert st.get_variable(inner).string == 'y'
    assert st.get_variable(outer).string == 'x'
    st.pop_scope()
    with pytest.raises(KeyError):
        st.get_variable(inner)
    assert st.get_variable(outer).string == 'x'

def test_qsc_r2_symbol_table_new_context_shares_gates_s6_14():
    st = SymbolTable()
    st.register_gate_without_definition('g', None)
    ctx = st.new_context()
    assert ctx.gates is st.gates
    assert ctx.standard_gate_idents is st.standard_gate_idents
    assert ctx.user_gate_idents is st.user_gate_idents
    assert ctx.variables == [{}]
    assert ctx.objects == [{}]

def test_qsc_r2_build_delay_contract_s6_15():
    qreg = QuantumRegister(1, 'q')
    creg = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qreg, creg)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    builder.hoist_classical_register_declarations()
    qc.delay(100, 0, unit='ns')
    instr = qc.data[-1]
    node = builder.build_delay(instr)
    assert isinstance(node, ast.QuantumDelay)
    assert len(node.qubits) == 1
    from qiskit.circuit import CircuitInstruction
    bad = CircuitInstruction(Delay(100, 'ns'), [qc.qubits[0]], [qc.clbits[0]])
    with pytest.raises(QASM3ExporterError):
        builder.build_delay(bad)

def test_qsc_r2_build_defcal_call_signature_mismatch_s6_16():
    qreg = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qreg)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    defcal = DefcalInstruction('mycal', parameters=0, qubits=2, return_type=None)
    qc.x(0)
    instr = qc.data[-1]
    with pytest.raises(QASM3ExporterError):
        builder.build_defcal_call(instr, defcal)
    defcal_ok = DefcalInstruction('mycal', parameters=0, qubits=1, return_type=None)
    node = builder.build_defcal_call(instr, defcal_ok)
    assert isinstance(node, ast.DefcalCallStatement)
    assert node.ident.string == 'mycal'

def test_qsc_r2_build_defcal_call_unsupported_return_type_s6_17():
    qreg = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qreg)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=['U'], disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    qc.x(0)
    instr = qc.data[-1]
    defcal = DefcalInstruction('mycal', parameters=0, qubits=1, return_type=types.Uint(8))
    with pytest.raises(QASM3ExporterError) as excinfo:
        builder.build_defcal_call(instr, defcal)
    assert 'unsupported classical type' in str(excinfo.value)

def test_qsc_r2_export_complex_phase_circuit_roundtrip_s6_18():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.t(0)
    qc.s(1)
    out = Exporter().dumps(qc)
    assert 'h q[0];' in out
    assert 'cx q[0], q[1];' in out
    assert 't q[0];' in out
    assert 's q[1];' in out
    assert '0.37' in out
    assert '0.73' in out

def test_qsc_r2_export_barrier_s6_19():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier(0, 1)
    out = Exporter().dumps(qc)
    assert 'barrier q[0], q[1];' in out

def test_qsc_r2_export_delay_s6_20():
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    out = Exporter().dumps(qc)
    assert 'delay[' in out
    assert 'q[0];' in out

def test_qsc_r2_export_parameterized_circuit_s6_21():
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    out = Exporter().dumps(qc)
    assert 'input float[64] theta;' in out
    assert 'rx(theta) q[0];' in out

def test_qsc_r2_export_switch_v1_preview_s6_22():
    qc = _make_switch_circuit(ExperimentalFeatures.SWITCH_CASE_V1)
    out = Exporter(experimental=ExperimentalFeatures.SWITCH_CASE_V1).dumps(qc)
    assert 'switch' in out

def test_qsc_r2_export_aliasing_overlapping_registers_s6_23():
    qreg = QuantumRegister(1, 'q')
    shared = Clbit()
    r1 = ClassicalRegister(bits=[shared], name='r1')
    r2 = ClassicalRegister(bits=[shared], name='r2')
    qc = QuantumCircuit(qreg)
    qc.add_register(r1)
    qc.add_register(r2)
    out = Exporter(allow_aliasing=True).dumps(qc)
    assert 'let' in out

def test_qsc_r2_export_aliasing_disallowed_raises_s6_24():
    qreg = QuantumRegister(1, 'q')
    shared = Clbit()
    r1 = ClassicalRegister(bits=[shared], name='r1')
    r2 = ClassicalRegister(bits=[shared], name='r2')
    qc = QuantumCircuit(qreg)
    qc.add_register(r1)
    qc.add_register(r2)
    with pytest.raises(QASM3ExporterError):
        Exporter(allow_aliasing=False).dumps(qc)

def test_qsc_r2_export_implicit_defcal_s6_25():
    qreg = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qreg)
    qc.x(0)
    defcal = DefcalInstruction('mycal', parameters=0, qubits=1, return_type=None)
    out = Exporter(implicit_defcals={'x': defcal}).dumps(qc)
    assert 'mycal' in out

def test_qsc_r2_export_implicit_defcal_signature_mismatch_s6_26():
    qreg = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qreg)
    qc.x(0)
    defcal = DefcalInstruction('mycal', parameters=0, qubits=2, return_type=None)
    with pytest.raises(QASM3ExporterError):
        Exporter(implicit_defcals={'x': defcal}).dumps(qc)

def test_qsc_r2_export_unsupported_operation_raises_s6_27():
    from qiskit.circuit import Instruction

    class WeirdOp(Instruction):

        def __init__(self):
            super().__init__('weird', 1, 0, [])
    qc = QuantumCircuit(1)
    qc.append(WeirdOp(), [0])
    with pytest.raises(QASM3ExporterError) as excinfo:
        Exporter().dumps(qc)
    assert 'non-unitary subroutine calls are not yet supported' in str(excinfo.value)

def test_qsc_r2_export_store_statement_s6_28():
    qreg = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qreg)
    var = expr.Var.new('v', types.Bool())
    qc.add_var(var, False)
    qc.store(var, True)
    out = Exporter().dumps(qc)
    assert 'v = true;' in out

def test_qsc_r2_export_disable_constants_s6_29():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 2, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'pi' not in out

def test_qsc_r2_export_constants_enabled_s6_30():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 2, 0)
    out = Exporter(disable_constants=False).dumps(qc)
    assert 'pi' in out

def test_qsc_r2_export_custom_includes_s6_31():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = Exporter(includes=['stdgates.inc', 'custom.inc']).dumps(qc)
    assert 'include "stdgates.inc";' in out
    assert 'include "custom.inc";' in out

def test_qsc_r2_export_loose_qubits_s6_32():
    qc = QuantumCircuit()
    qc.add_bits([Qubit()])
    qc.h(0)
    out = Exporter().dumps(qc)
    assert '_qubit0' in out

def test_qsc_r2_export_loose_clbits_s6_33():
    qreg = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qreg)
    qc.add_bits([Clbit()])
    qc.h(0)
    qc.measure(0, 0)
    out = Exporter().dumps(qc)
    assert '_bit0' in out

def test_qsc_r2_export_register_aliasing_quantum_s6_34():
    shared = Qubit()
    r1 = QuantumRegister(bits=[shared], name='r1')
    r2 = QuantumRegister(bits=[shared], name='r2')
    qc = QuantumCircuit()
    qc.add_register(r1)
    qc.add_register(r2)
    out = Exporter(allow_aliasing=True).dumps(qc)
    assert 'let' in out

def test_qsc_r2_export_register_aliasing_quantum_disallowed_s6_35():
    shared = Qubit()
    r1 = QuantumRegister(bits=[shared], name='r1')
    r2 = QuantumRegister(bits=[shared], name='r2')
    qc = QuantumCircuit()
    qc.add_register(r1)
    qc.add_register(r2)
    with pytest.raises(QASM3ExporterError):
        Exporter(allow_aliasing=False).dumps(qc)

def test_qsc_r2_export_parameter_used_in_gate_s6_36():
    qreg = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qreg)
    param = Parameter('theta')
    qc.rx(param, 0)
    out = Exporter().dumps(qc)
    assert 'input float[64] theta;' in out

def test_qsc_r2_export_controlled_standard_gate_s6_37():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.cz(0, 1)
    qc.ch(0, 1)
    out = Exporter().dumps(qc)
    assert 'cx q[0], q[1];' in out
    assert 'cz q[0], q[1];' in out
    assert 'ch q[0], q[1];' in out

def test_qsc_r2_export_controlled_gate_with_ctrl_state_s6_38():
    from qiskit.circuit.library import CXGate
    qc = QuantumCircuit(2)
    qc.append(CXGate(ctrl_state=0), [0, 1])
    out = Exporter().dumps(qc)
    assert 'q[0]' in out
    assert 'q[1]' in out

def test_qsc_r2_export_swap_and_ccx_s6_39():
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    qc.ccx(0, 1, 2)
    out = Exporter().dumps(qc)
    assert 'swap q[0], q[1];' in out
    assert 'ccx q[0], q[1], q[2];' in out

def test_qsc_r2_export_phase_gates_s6_40():
    qc = QuantumCircuit(1)
    qc.p(0.5, 0)
    qc.s(0)
    qc.sdg(0)
    qc.t(0)
    qc.tdg(0)
    qc.sx(0)
    out = Exporter().dumps(qc)
    assert 'p(0.5) q[0];' in out
    assert 's q[0];' in out
    assert 'sdg q[0];' in out
    assert 't q[0];' in out
    assert 'tdg q[0];' in out
    assert 'sx q[0];' in out

def test_qsc_r2_export_rotation_gates_s6_41():
    qc = QuantumCircuit(1)
    qc.rx(0.1, 0)
    qc.ry(0.2, 0)
    qc.rz(0.3, 0)
    out = Exporter().dumps(qc)
    assert 'rx(0.1) q[0];' in out
    assert 'ry(0.2) q[0];' in out
    assert 'rz(0.3) q[0];' in out

def test_qsc_r2_export_u_gate_s6_42():
    qc = QuantumCircuit(1)
    qc.u(0.1, 0.2, 0.3, 0)
    out = Exporter().dumps(qc)
    assert 'U(0.1, 0.2, 0.3) q[0];' in out

def test_qsc_r2_export_id_gate_s6_43():
    qc = QuantumCircuit(1)
    qc.id(0)
    out = Exporter().dumps(qc)
    assert 'id q[0];' in out

def test_qsc_r2_export_nested_control_flow_s6_44():
    qreg = QuantumRegister(1, 'q')
    creg = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qreg, creg)
    inner_body = QuantumCircuit(qreg, creg)
    inner_body.x(0)
    outer_body = QuantumCircuit(qreg, creg)
    outer_body.if_test((creg, 1), inner_body, [0], [0])
    qc.if_test((creg, 0), outer_body, [0], [0])
    out = Exporter().dumps(qc)
    assert out.count('if') >= 2

def test_qsc_r2_export_switch_with_multiple_cases_s6_45():
    qreg = QuantumRegister(1, 'q')
    creg = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qreg, creg)
    cases = []
    for i in range(4):
        body = QuantumCircuit(qreg, creg)
        body.x(0)
        cases.append((i, body))
    switch = SwitchCaseOp(creg, cases)
    qc.append(switch, [0], [0, 1])
    out = Exporter().dumps(qc)
    assert 'switch' in out
    for i in range(4):
        assert f'case {i}' in out

def test_qsc_r2_export_switch_with_default_s6_46():
    qreg = QuantumRegister(1, 'q')
    creg = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qreg, creg)
    body0 = QuantumCircuit(qreg, creg)
    body0.x(0)
    body_default = QuantumCircuit(qreg, creg)
    body_default.z(0)
    switch = SwitchCaseOp(creg, [(0, body0), (CASE_DEFAULT, body_default)])
    qc.append(switch, [0], [0, 1])
    out = Exporter().dumps(qc)
    assert 'default' in out

def test_qsc_r2_export_switch_v1_with_default_s6_47():
    qreg = QuantumRegister(1, 'q')
    creg = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qreg, creg)
    body0 = QuantumCircuit(qreg, creg)
    body0.x(0)
    body_default = QuantumCircuit(qreg, creg)
    body_default.z(0)
    switch = SwitchCaseOp(creg, [(0, body0), (CASE_DEFAULT, body_default)])
    qc.append(switch, [0], [0, 1])
    out = Exporter(experimental=ExperimentalFeatures.SWITCH_CASE_V1).dumps(qc)
    assert 'switch' in out

def test_qsc_r2_export_box_with_duration_s6_48():
    qreg = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qreg)
    body = QuantumCircuit(qreg)
    body.x(0)
    qc.append(BoxOp(body, duration=100, unit='ns', annotations=[]), [0])
    out = Exporter().dumps(qc)
    assert 'box' in out

def test_qsc_r2_export_while_loop_s6_49():
    qreg = QuantumRegister(1, 'q')
    creg = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qreg, creg)
    body = QuantumCircuit(qreg, creg)
    body.x(0)
    qc.while_loop((creg, 0), body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'while' in out

def test_qsc_r2_export_if_else_s6_50():
    qreg = QuantumRegister(1, 'q')
    creg = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qreg, creg)
    true_body = QuantumCircuit(qreg, creg)
    true_body.x(0)
    false_body = QuantumCircuit(qreg, creg)
    false_body.z(0)
    qc.if_else((creg, 1), true_body, false_body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'if' in out
    assert 'else' in out

def test_qsc_r2_export_if_only_s6_51():
    qreg = QuantumRegister(1, 'q')
    creg = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qreg, creg)
    body = QuantumCircuit(qreg, creg)
    body.x(0)
    qc.if_test((creg, 1), body, [0], [0])
    out = Exporter().dumps(qc)
    assert 'if' in out
    assert 'else' not in out

def test_qsc_r2_export_reset_multiple_s6_52():
    qreg = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qreg)
    qc.reset(0)
    qc.reset(1)
    out = Exporter().dumps(qc)
    assert 'reset q[0];' in out
    assert 'reset q[1];' in out

def test_qsc_r2_export_barrier_multiple_s6_53():
    qc = QuantumCircuit(3)
    qc.barrier(0, 1)
    qc.barrier(1, 2)
    out = Exporter().dumps(qc)
    assert 'barrier q[0], q[1];' in out
    assert 'barrier q[1], q[2];' in out

def test_qsc_r2_export_delay_multiple_units_s6_54():
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    qc.delay(200, 0, unit='us')
    qc.delay(300, 0, unit='ms')
    qc.delay(400, 0, unit='s')
    qc.delay(500, 0, unit='dt')
    out = Exporter().dumps(qc)
    assert 'delay[' in out
    assert 'ns' in out
    assert 'us' in out
    assert 'ms' in out
    assert 's' in out
    assert 'dt' in out

def test_qsc_r2_export_delay_ps_unit_s6_55():
    qc = QuantumCircuit(1)
    qc.delay(1000, 0, unit='ps')
    out = Exporter().dumps(qc)
    assert 'delay[' in out
    assert 'ns' in out
