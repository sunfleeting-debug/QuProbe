# === Segment 0 ===
import pytest
from qiskit.qasm3.exporter import SymbolTable
from qiskit.qasm3.exceptions import QASM3ExporterError

def test_escaped_declarable_name_allow_rename_invalid_identifier_s0_1():
    table = SymbolTable()
    name = table.escaped_declarable_name('1bad-name', allow_rename=True)
    assert name == '_1bad_name'
    assert name[0] == '_'
    assert all((c.isalnum() or c == '_' for c in name))

def test_escaped_declarable_name_allow_rename_collision_uses_counter_s0_2():
    table = SymbolTable()
    table.variables[-1]['foo'] = object()
    name = table.escaped_declarable_name('foo', allow_rename=True)
    assert name != 'foo'
    assert name.startswith('foo_')
    assert table.can_shadow_symbol(name)

def test_escaped_declarable_name_allow_rename_unique_collision_s0_3():
    table = SymbolTable()
    table.variables[0]['bar'] = object()
    table.push_scope()
    name = table.escaped_declarable_name('bar', allow_rename=True, unique=True)
    assert name != 'bar'
    assert name.startswith('bar_')
    assert not table.symbol_defined(name)

def test_escaped_declarable_name_disallow_rename_invalid_identifier_s0_4():
    table = SymbolTable()
    with pytest.raises(QASM3ExporterError, match='not a valid identifier'):
        table.escaped_declarable_name('1bad-name', allow_rename=False)

def test_escaped_declarable_name_disallow_rename_reserved_keyword_s0_5():
    table = SymbolTable()
    with pytest.raises(QASM3ExporterError, match='keyword'):
        table.escaped_declarable_name('gate', allow_rename=False)

def test_escaped_declarable_name_disallow_rename_shadow_gate_s0_6():
    table = SymbolTable()
    table.register_gate_without_definition('mygate', None)
    with pytest.raises(QASM3ExporterError, match='already defined as a gate'):
        table.escaped_declarable_name('mygate', allow_rename=False)

def test_escaped_declarable_name_disallow_rename_shadow_variable_s0_7():
    table = SymbolTable()
    sentinel = object()
    table.variables[-1]['myvar'] = sentinel
    with pytest.raises(QASM3ExporterError, match='already defined as'):
        table.escaped_declarable_name('myvar', allow_rename=False)

def test_escaped_declarable_name_disallow_rename_shadow_variable_inner_scope_s0_8():
    table = SymbolTable()
    outer = object()
    inner = object()
    table.variables[0]['myvar'] = outer
    table.push_scope()
    table.variables[-1]['myvar'] = inner
    with pytest.raises(QASM3ExporterError, match='already defined as'):
        table.escaped_declarable_name('myvar', allow_rename=False)

def test_escaped_declarable_name_disallow_rename_valid_returns_name_s0_9():
    table = SymbolTable()
    name = table.escaped_declarable_name('valid_name', allow_rename=False)
    assert name == 'valid_name'

# === Segment 1 ===
import pytest
from qiskit.qasm3.exporter import SymbolTable
from qiskit.qasm3.exceptions import QASM3ExporterError

def test_escaped_declarable_name_allow_rename_invalid_identifier_s1_1():
    table = SymbolTable()
    name = table.escaped_declarable_name('1bad-name', allow_rename=True)
    assert name == '_1bad_name'
    assert name[0] == '_'
    assert all((c.isalnum() or c == '_' for c in name))

def test_escaped_declarable_name_allow_rename_collision_uses_counter_s1_2():
    table = SymbolTable()
    table.variables[-1]['foo'] = object()
    name = table.escaped_declarable_name('foo', allow_rename=True)
    assert name != 'foo'
    assert name.startswith('foo_')
    assert table.can_shadow_symbol(name)

def test_escaped_declarable_name_allow_rename_unique_collision_s1_3():
    table = SymbolTable()
    table.variables[0]['bar'] = object()
    table.push_scope()
    name = table.escaped_declarable_name('bar', allow_rename=True, unique=True)
    assert name != 'bar'
    assert name.startswith('bar_')
    assert not table.symbol_defined(name)

def test_escaped_declarable_name_disallow_rename_invalid_identifier_s1_4():
    table = SymbolTable()
    with pytest.raises(QASM3ExporterError, match='not a valid identifier'):
        table.escaped_declarable_name('1bad-name', allow_rename=False)

def test_escaped_declarable_name_disallow_rename_reserved_keyword_s1_5():
    table = SymbolTable()
    with pytest.raises(QASM3ExporterError, match='keyword'):
        table.escaped_declarable_name('gate', allow_rename=False)

def test_escaped_declarable_name_disallow_rename_shadow_gate_s1_6():
    table = SymbolTable()
    table.register_gate_without_definition('mygate', None)
    with pytest.raises(QASM3ExporterError, match='already defined as a gate'):
        table.escaped_declarable_name('mygate', allow_rename=False)

def test_escaped_declarable_name_disallow_rename_shadow_variable_s1_7():
    table = SymbolTable()
    sentinel = object()
    table.variables[-1]['myvar'] = sentinel
    with pytest.raises(QASM3ExporterError, match='already defined as'):
        table.escaped_declarable_name('myvar', allow_rename=False)

def test_escaped_declarable_name_disallow_rename_shadow_variable_inner_scope_s1_8():
    table = SymbolTable()
    outer = object()
    inner = object()
    table.variables[0]['myvar'] = outer
    table.push_scope()
    table.variables[-1]['myvar'] = inner
    with pytest.raises(QASM3ExporterError, match='already defined as'):
        table.escaped_declarable_name('myvar', allow_rename=False)

def test_escaped_declarable_name_disallow_rename_valid_returns_name_s1_9():
    table = SymbolTable()
    name = table.escaped_declarable_name('valid_name', allow_rename=False)
    assert name == 'valid_name'

def test_escaped_declarable_name_disallow_rename_outer_scope_variable_s1_10():
    table = SymbolTable()
    outer = object()
    table.variables[0]['outer_var'] = outer
    table.push_scope()
    assert table.can_shadow_symbol('outer_var')
    name = table.escaped_declarable_name('outer_var', allow_rename=False)
    assert name == 'outer_var'

def test_escaped_declarable_name_disallow_rename_inconsistent_state_raises_runtime_error_s1_11():
    table = SymbolTable()
    table.can_shadow_symbol = lambda name: False
    with pytest.raises(RuntimeError, match='internal error'):
        table.escaped_declarable_name('ghost', allow_rename=False)

# === Segment 2 ===
import pytest
from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
from qiskit.circuit import Clbit
from qiskit.qasm3 import ast
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.exporter import QASM3Builder

def _make_builder(circuit, allow_aliasing=True):
    return QASM3Builder(circuit, includeslist=[], basis_gates=[], disable_constants=False, allow_aliasing=allow_aliasing)

def test_hoist_classical_register_declarations_overlapping_aliasing_s2_1():
    """Overlapping classical registers with allow_aliasing=True -> alias path (lines 916-936)."""
    qr = QuantumRegister(2, 'q')
    cr1 = ClassicalRegister(2, 'c1')
    cr2 = ClassicalRegister(2, 'c2')
    circuit = QuantumCircuit(qr, cr1, cr2)
    circuit.add_register(ClassicalRegister(bits=cr1[:], name='c3'))
    builder = _make_builder(circuit, allow_aliasing=True)
    builder.hoist_classical_register_declarations()
    decls = builder._global_classical_forward_declarations
    bit_decls = [d for d in decls if isinstance(d, ast.ClassicalDeclaration)]
    alias_decls = [d for d in decls if isinstance(d, ast.AliasStatement)]
    assert len(bit_decls) == len(circuit.clbits)
    assert all((isinstance(d.type, ast.BitType) for d in bit_decls))
    assert len(alias_decls) == len(circuit.cregs)
    for clbit in circuit.clbits:
        assert builder.symbols.get_variable(clbit) is not None

def test_hoist_classical_register_declarations_overlapping_no_aliasing_raises_s2_2():
    """Overlapping classical registers with allow_aliasing=False -> QASM3ExporterError (lines 920-923)."""
    qr = QuantumRegister(2, 'q')
    cr1 = ClassicalRegister(2, 'c1')
    circuit = QuantumCircuit(qr, cr1)
    circuit.add_register(ClassicalRegister(bits=cr1[:], name='c2'))
    builder = _make_builder(circuit, allow_aliasing=False)
    with pytest.raises(QASM3ExporterError):
        builder.hoist_classical_register_declarations()
    assert builder._global_classical_forward_declarations == []

def test_hoist_classical_register_declarations_happy_path_s2_3():
    """Non-overlapping registers -> natural declaration path (lines 939-955)."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    circuit = QuantumCircuit(qr, cr)
    loose = Clbit()
    circuit.add_bits([loose])
    builder = _make_builder(circuit, allow_aliasing=True)
    builder.hoist_classical_register_declarations()
    decls = builder._global_classical_forward_declarations
    bit_decls = [d for d in decls if isinstance(d, ast.ClassicalDeclaration) and isinstance(d.type, ast.BitType)]
    array_decls = [d for d in decls if isinstance(d, ast.ClassicalDeclaration) and isinstance(d.type, ast.BitArrayType)]
    assert len(bit_decls) == 1
    assert len(array_decls) == 1
    assert array_decls[0].type.size == 2
    assert builder.symbols.get_variable(loose) is not None
    for i, bit in enumerate(cr):
        ident = builder.symbols.get_variable(bit)
        assert isinstance(ident, ast.SubscriptedIdentifier)
        assert ident.subscript.value == i

def test_hoist_classical_register_declarations_happy_path_no_loose_bits_s2_4():
    """Non-overlapping registers with no loose clbits (lines 939-955, empty generator)."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(3, 'c')
    circuit = QuantumCircuit(qr, cr)
    builder = _make_builder(circuit, allow_aliasing=False)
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
