# === Segment 0 ===
import pytest
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.exporter import SymbolTable

def test_escaped_declarable_name_allow_rename_sanitizes_and_avoids_collisions_s0_1():
    table = SymbolTable()
    table.variables[-1]['_bad_name'] = object()
    assert table.escaped_declarable_name('bad-name', allow_rename=True) == '_bad_name_0'
    assert table.escaped_declarable_name('bad-name', allow_rename=True) == '_bad_name_1'
    assert table.escaped_declarable_name('valid_name', allow_rename=True) == 'valid_name'

def test_escaped_declarable_name_allow_rename_unique_checks_all_scopes_s0_2():
    table = SymbolTable()
    table.variables[0]['global_name'] = object()
    table.push_scope()
    assert table.escaped_declarable_name('global_name', allow_rename=True, unique=True) == 'global_name_0'
    assert table.escaped_declarable_name('global_name', allow_rename=True, unique=True) == 'global_name_1'

def test_escaped_declarable_name_rejects_invalid_identifier_without_rename_s0_3():
    table = SymbolTable()
    with pytest.raises(QASM3ExporterError, match='not a valid identifier'):
        table.escaped_declarable_name('bad-name', allow_rename=False)

def test_escaped_declarable_name_rejects_reserved_keyword_without_rename_s0_4():
    table = SymbolTable()
    with pytest.raises(QASM3ExporterError, match="keyword 'gate'"):
        table.escaped_declarable_name('gate', allow_rename=False)

def test_escaped_declarable_name_rejects_shadowing_gate_without_rename_s0_5():
    table = SymbolTable()
    table.register_gate_without_definition('my_gate', None)
    with pytest.raises(QASM3ExporterError, match='already defined as a gate'):
        table.escaped_declarable_name('my_gate', allow_rename=False)

def test_escaped_declarable_name_rejects_shadowing_variable_without_rename_s0_6():
    table = SymbolTable()
    existing = object()
    table.variables[0]['my_var'] = existing
    with pytest.raises(QASM3ExporterError, match='already defined as'):
        table.escaped_declarable_name('my_var', allow_rename=False)

def test_escaped_declarable_name_returns_valid_unshadowed_name_s0_7():
    table = SymbolTable()
    assert table.escaped_declarable_name('my_var', allow_rename=False) == 'my_var'

# === Segment 1 ===
import pytest
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.exporter import SymbolTable

def test_escaped_declarable_name_rejects_shadowing_variable_without_rename_s1_1():
    table = SymbolTable()
    existing = object()
    table.variables[0]['my_var'] = existing
    with pytest.raises(QASM3ExporterError, match='already defined as'):
        table.escaped_declarable_name('my_var', allow_rename=False)

def test_escaped_declarable_name_raises_internal_error_when_unshadowable_name_is_missing_s1_2(monkeypatch):
    table = SymbolTable()
    monkeypatch.setattr(table, 'can_shadow_symbol', lambda name: False)
    with pytest.raises(RuntimeError, match="could not locate unshadowable 'missing_var'"):
        table.escaped_declarable_name('missing_var', allow_rename=False)

# === Segment 2 ===
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Qubit
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.exporter import QASM3Builder

def _make_builder(circuit, allow_aliasing=True):
    return QASM3Builder(circuit, includeslist=[], basis_gates=[], disable_constants=False, allow_aliasing=allow_aliasing)

def test_build_quantum_declarations_layout_path_s2_1():
    """Lines 979-988: circuit with a layout registers hardware qubits and returns []."""
    qc = QuantumCircuit(2)
    qc._layout = object()
    builder = _make_builder(qc)
    result = builder.build_quantum_declarations()
    assert result == []
    for i, bit in enumerate(qc.qubits):
        ident = builder.symbols.get_variable(bit)
        assert ident.string == f'${i}'

def test_build_quantum_declarations_overlapping_registers_aliasing_allowed_s2_2():
    """Lines 979-1004: overlapping registers with allow_aliasing=True emits loose qubits + aliases."""
    qr1 = QuantumRegister(2, 'a')
    qr2 = QuantumRegister(2, 'b')
    qc = QuantumCircuit(qr1, qr2)
    qc.add_register(QuantumRegister(0, 'empty'))
    qc2 = QuantumCircuit()
    q1 = Qubit()
    q2 = Qubit()
    qc2.add_bits([q1, q2])
    r1 = QuantumRegister(bits=[q1, q2], name='r1')
    r2 = QuantumRegister(bits=[q1], name='r2')
    qc2.add_register(r1)
    qc2.add_register(r2)
    builder = _make_builder(qc2, allow_aliasing=True)
    result = builder.build_quantum_declarations()
    quantum_decls = [node for node in result if isinstance(node, ast.QuantumDeclaration)]
    alias_decls = [node for node in result if isinstance(node, ast.AliasStatement)]
    assert len(quantum_decls) == 2
    assert len(alias_decls) == 2
    for decl in quantum_decls:
        assert decl.identifier.string.startswith(builder.loose_qubit_prefix)
    alias_names = {alias.identifier.string for alias in alias_decls}
    assert alias_names == {'r1', 'r2'}

def test_build_quantum_declarations_overlapping_registers_aliasing_disallowed_s2_3():
    """Lines 991-995: overlapping registers with allow_aliasing=False raises QASM3ExporterError."""
    q1 = Qubit()
    q2 = Qubit()
    qc = QuantumCircuit()
    qc.add_bits([q1, q2])
    r1 = QuantumRegister(bits=[q1, q2], name='r1')
    r2 = QuantumRegister(bits=[q1], name='r2')
    qc.add_register(r1)
    qc.add_register(r2)
    builder = _make_builder(qc, allow_aliasing=False)
    with pytest.raises(QASM3ExporterError):
        builder.build_quantum_declarations()

def test_build_quantum_declarations_happy_path_with_loose_qubits_and_registers_s2_4():
    """Lines 1007-1026: non-overlapping registers plus loose qubits."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    loose = Qubit()
    qc.add_bits([loose])
    builder = _make_builder(qc)
    result = builder.build_quantum_declarations()
    quantum_decls = [node for node in result if isinstance(node, ast.QuantumDeclaration)]
    assert len(quantum_decls) == 2
    loose_decls = [d for d in quantum_decls if d.identifier.string.startswith(builder.loose_qubit_prefix)]
    reg_decls = [d for d in quantum_decls if d.identifier.string == 'q']
    assert len(loose_decls) == 1
    assert len(reg_decls) == 1
    reg_decl = reg_decls[0]
    assert reg_decl.designator is not None
    assert isinstance(reg_decl.designator.expression, ast.IntegerLiteral)
    assert reg_decl.designator.expression.value == 2
    for i, bit in enumerate(qr):
        ident = builder.symbols.get_variable(bit)
        assert isinstance(ident, ast.SubscriptedIdentifier)
        assert ident.string == 'q'
        assert isinstance(ident.subscript, ast.IntegerLiteral)
        assert ident.subscript.value == i
    loose_ident = builder.symbols.get_variable(loose)
    assert loose_ident.string.startswith(builder.loose_qubit_prefix)

def test_build_quantum_declarations_happy_path_registers_only_s2_5():
    """Lines 1007-1026: only registers, no loose qubits."""
    qr1 = QuantumRegister(3, 'a')
    qr2 = QuantumRegister(1, 'b')
    qc = QuantumCircuit(qr1, qr2)
    builder = _make_builder(qc)
    result = builder.build_quantum_declarations()
    quantum_decls = [node for node in result if isinstance(node, ast.QuantumDeclaration)]
    assert len(quantum_decls) == 2
    names = {d.identifier.string for d in quantum_decls}
    assert names == {'a', 'b'}
    by_name = {d.identifier.string: d for d in quantum_decls}
    assert by_name['a'].designator.expression.value == 3
    assert by_name['b'].designator.expression.value == 1
    for i, bit in enumerate(qr1):
        ident = builder.symbols.get_variable(bit)
        assert isinstance(ident, ast.SubscriptedIdentifier)
        assert ident.string == 'a'
        assert ident.subscript.value == i
    ident_b = builder.symbols.get_variable(qr2[0])
    assert isinstance(ident_b, ast.SubscriptedIdentifier)
    assert ident_b.string == 'b'
    assert ident_b.subscript.value == 0

def test_build_quantum_declarations_assert_global_scope_raises_s2_6():
    """Line 979: assert_global_scope raises when not in global scope."""
    qc = QuantumCircuit(1)
    builder = _make_builder(qc)
    builder.symbols.push_scope()
    with pytest.raises(RuntimeError):
        builder.build_quantum_declarations()

# === Segment 3 ===
import pytest
from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.exporter import QASM3Builder

def _make_builder_s3(circuit, allow_aliasing=True):
    return QASM3Builder(circuit, includeslist=[], basis_gates=[], disable_constants=False, allow_aliasing=allow_aliasing)

def test_hoist_classical_register_declarations_overlapping_aliasing_s3_1():
    """Lines 916-936: overlapping classical registers with allow_aliasing=True."""
    qr = QuantumRegister(2, 'q')
    cr1 = ClassicalRegister(2, 'c1')
    cr2 = ClassicalRegister(2, 'c2')
    circuit = QuantumCircuit(qr, cr1, cr2)
    circuit.add_register(ClassicalRegister(bits=[cr1[0], cr2[1]], name='c3'))
    builder = _make_builder_s3(circuit, allow_aliasing=True)
    builder.hoist_classical_register_declarations()
    decls = builder._global_classical_forward_declarations
    classical_decls = [d for d in decls if isinstance(d, ast.ClassicalDeclaration)]
    alias_decls = [d for d in decls if isinstance(d, ast.AliasStatement)]
    assert len(classical_decls) == len(circuit.clbits)
    assert len(alias_decls) == len(circuit.cregs)
    for decl in classical_decls:
        assert isinstance(decl.type, ast.BitType)
    for alias in alias_decls:
        assert isinstance(alias.value, ast.IndexSet)

def test_hoist_classical_register_declarations_overlapping_no_aliasing_s3_2():
    """Lines 920-923: overlapping classical registers with allow_aliasing=False raises."""
    qr = QuantumRegister(2, 'q')
    cr1 = ClassicalRegister(2, 'c1')
    cr2 = ClassicalRegister(2, 'c2')
    circuit = QuantumCircuit(qr, cr1, cr2)
    circuit.add_register(ClassicalRegister(bits=[cr1[0], cr2[1]], name='c3'))
    builder = _make_builder_s3(circuit, allow_aliasing=False)
    with pytest.raises(QASM3ExporterError):
        builder.hoist_classical_register_declarations()
    assert builder._global_classical_forward_declarations == []

def test_hoist_classical_register_declarations_happy_path_s3_3():
    """Lines 939-955: non-overlapping registers and loose bits."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    circuit = QuantumCircuit(qr, cr)
    circuit.add_bits([circuit.clbits[0].__class__()])
    builder = _make_builder_s3(circuit, allow_aliasing=True)
    builder.hoist_classical_register_declarations()
    decls = builder._global_classical_forward_declarations
    assert len(decls) == 2
    loose_decls = [d for d in decls if isinstance(d.type, ast.BitType)]
    array_decls = [d for d in decls if isinstance(d.type, ast.BitArrayType)]
    assert len(loose_decls) == 1
    assert len(array_decls) == 1
    assert array_decls[0].type.size == 2
    for i, bit in enumerate(cr):
        ident = builder.symbols.get_variable(bit)
        assert isinstance(ident, ast.SubscriptedIdentifier)
        assert ident.subscript.value == i

def test_hoist_classical_register_declarations_happy_path_no_loose_bits_s3_4():
    """Lines 939-955: only registers, no loose bits."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(3, 'c')
    circuit = QuantumCircuit(qr, cr)
    builder = _make_builder_s3(circuit, allow_aliasing=True)
    builder.hoist_classical_register_declarations()
    decls = builder._global_classical_forward_declarations
    assert len(decls) == 1
    assert isinstance(decls[0], ast.ClassicalDeclaration)
    assert isinstance(decls[0].type, ast.BitArrayType)
    assert decls[0].type.size == 3
    for i, bit in enumerate(cr):
        ident = builder.symbols.get_variable(bit)
        assert isinstance(ident, ast.SubscriptedIdentifier)
        assert ident.subscript.value == i

# === Segment 4 ===
import pytest
from qiskit.circuit import Clbit, QuantumCircuit, Qubit
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.exporter import BuildScope, QASM3Builder

def test_new_scope_maps_bits_and_restores_state_s4_1():
    outer = QuantumCircuit(2, 2)
    inner = QuantumCircuit(1, 1)
    builder = QASM3Builder(outer, includeslist=[], basis_gates=[], disable_constants=False, allow_aliasing=False)
    old_scope = builder.scope
    old_variables = builder.symbols.variables
    old_objects = builder.symbols.objects
    old_variable_depth = len(old_variables)
    old_object_depth = len(old_objects)
    with builder.new_scope(inner, [outer.qubits[1]], [outer.clbits[1]]) as scope:
        assert isinstance(scope, BuildScope)
        assert scope.circuit is inner
        assert scope.bit_map == {inner.qubits[0]: outer.qubits[1], inner.clbits[0]: outer.clbits[1]}
        assert builder.scope is scope
        assert len(builder.symbols.variables) == old_variable_depth + 1
        assert len(builder.symbols.objects) == old_object_depth + 1
    assert builder.scope is old_scope
    assert builder.symbols.variables is old_variables
    assert builder.symbols.objects is old_objects
    assert len(builder.symbols.variables) == old_variable_depth
    assert len(builder.symbols.objects) == old_object_depth

def test_new_scope_rejects_wrong_qubit_count_s4_2():
    outer = QuantumCircuit(2, 1)
    inner = QuantumCircuit(2, 1)
    builder = QASM3Builder(outer, includeslist=[], basis_gates=[], disable_constants=False, allow_aliasing=False)
    old_scope = builder.scope
    old_variables = builder.symbols.variables
    old_objects = builder.symbols.objects
    with pytest.raises(QASM3ExporterError, match='needs 2 qubits'):
        with builder.new_scope(inner, [outer.qubits[0]], [outer.clbits[0]]):
            pytest.fail('The scope body must not execute when validation fails.')
    assert builder.scope is old_scope
    assert builder.symbols.variables is old_variables
    assert builder.symbols.objects is old_objects

def test_new_scope_rejects_wrong_clbit_count_s4_3():
    outer = QuantumCircuit(1, 2)
    inner = QuantumCircuit(1, 2)
    builder = QASM3Builder(outer, includeslist=[], basis_gates=[], disable_constants=False, allow_aliasing=False)
    old_scope = builder.scope
    old_variables = builder.symbols.variables
    old_objects = builder.symbols.objects
    with pytest.raises(QASM3ExporterError, match='needs 2 clbits'):
        with builder.new_scope(inner, [outer.qubits[0]], [outer.clbits[0]]):
            pytest.fail('The scope body must not execute when validation fails.')
    assert builder.scope is old_scope
    assert builder.symbols.variables is old_variables
    assert builder.symbols.objects is old_objects

# === Segment 5 ===
import pytest
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.exporter import SymbolTable

def test_register_variable_rejects_redeclared_hardware_qubit_s5_1():
    table = SymbolTable()
    first = table.register_variable('$0', object(), allow_rename=False, allow_hardware_qubit=True)
    assert first.string == '$0'
    assert table.symbol_defined('$0')
    with pytest.raises(QASM3ExporterError, match='internal error: cannot redeclare hardware qubit \\$0'):
        table.register_variable('$0', object(), allow_rename=False, allow_hardware_qubit=True)

def test_register_variable_with_none_does_not_register_object_s5_2():
    table = SymbolTable()
    identifier = table.register_variable('reserved_name', None, allow_rename=False)
    assert identifier.string == 'reserved_name'
    assert table.variables[0]['reserved_name'] is None
    assert table.objects == [{}]
    with pytest.raises(KeyError):
        table.get_variable(None)
