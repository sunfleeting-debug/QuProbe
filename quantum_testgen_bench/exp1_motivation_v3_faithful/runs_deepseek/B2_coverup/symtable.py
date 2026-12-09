# === Segment 0 ===
import symtable
import _symtable

def _find_class_table(table):
    """Recursively find the first TYPE_CLASS table in *table*."""
    for child in table.children:
        if child.type == _symtable.TYPE_CLASS:
            return child
        found = _find_class_table(child)
        if found is not None:
            return found
    return None

def _class_table(src):
    """Return a symtable.Class built from the first class in *src*."""
    top = _symtable.symtable(src, '<test>', 'exec')
    child = _find_class_table(top)
    if child is None:
        raise AssertionError('no class found in source')
    return symtable.Class(child, '<test>')

def test_get_methods_basic_and_caching_s0_1():
    src = 'class A:\n    def method(self):\n        return 1\n    def gen(self):\n        yield 1\n    x = (i for i in range(3))\n'
    cls = _class_table(src)
    methods = cls.get_methods()
    assert 'method' in methods
    assert 'gen' in methods
    assert 'genexpr' not in methods
    assert isinstance(methods, tuple)
    methods2 = cls.get_methods()
    assert methods2 is methods

def test_get_methods_skips_non_local_symbols_s0_2():
    src = 'class A:\n    value = 42\n    def method(self):\n        return 1\n'
    cls = _class_table(src)
    methods = cls.get_methods()
    assert 'method' in methods
    assert 'value' not in methods

def test_get_methods_type_parameters_s0_3():
    src = 'class A[T]:\n    def method[U](self, x: U) -> U:\n        return x\n'
    cls = _class_table(src)
    methods = cls.get_methods()
    assert 'method' in methods

def test_get_methods_type_parameters_genexpr_s0_4():
    src = 'class A:\n    type genexpr[genexpr] = (x for x in [])\n'
    cls = _class_table(src)
    methods = cls.get_methods()
    assert 'genexpr' not in methods

def test_get_methods_empty_class_s0_5():
    src = 'class A:\n    pass\n'
    cls = _class_table(src)
    methods = cls.get_methods()
    assert methods == ()
    assert cls.get_methods() is methods

# === Segment 1 ===
import sys
import io
import pytest
import symtable

def test_main_stdin_s1_1(monkeypatch, capsys):
    src = 'x = 1\ndef f():\n    y = 2\n'
    monkeypatch.setattr(sys, 'stdin', io.StringIO(src))
    symtable.main([])
    out = capsys.readouterr().out
    assert 'symbol table for module' in out
    assert "'x'" in out
    assert "'f'" in out
    assert "symbol table for function 'f'" in out
    assert "'y'" in out

def test_main_file_s1_2(tmp_path, capsys):
    p = tmp_path / 'sample.py'
    p.write_text('a = 1\nclass C:\n    b = 2\n')
    symtable.main([str(p)])
    out = capsys.readouterr().out
    assert 'symbol table for module' in out
    assert 'from file' in out
    assert "'a'" in out
    assert "'C'" in out
    assert "symbol table for class 'C'" in out
    assert "'b'" in out

def test_main_dash_explicit_s1_3(monkeypatch, capsys):
    src = 'z = 3\n'
    monkeypatch.setattr(sys, 'stdin', io.StringIO(src))
    symtable.main(['-'])
    out = capsys.readouterr().out
    assert 'symbol table for module' in out
    assert "'z'" in out

# === Segment 2 ===
import _symtable
import symtable
from symtable import SymbolTable, SymbolTableType

class _FakeRawTable:

    def __init__(self, type_):
        self.type = type_

def _make_table(type_):
    return SymbolTable(_FakeRawTable(type_), 'fake.py')

def test_get_type_annotation_s2_1():
    table = _make_table(_symtable.TYPE_ANNOTATION)
    assert table.get_type() == SymbolTableType.ANNOTATION

def test_get_type_type_alias_s2_2():
    table = _make_table(_symtable.TYPE_TYPE_ALIAS)
    assert table.get_type() == SymbolTableType.TYPE_ALIAS

def test_get_type_type_parameters_s2_3():
    table = _make_table(_symtable.TYPE_TYPE_PARAMETERS)
    assert table.get_type() == SymbolTableType.TYPE_PARAMETERS

def test_get_type_type_variable_s2_4():
    table = _make_table(_symtable.TYPE_TYPE_VARIABLE)
    assert table.get_type() == SymbolTableType.TYPE_VARIABLE

def test_get_type_unexpected_raises_assertion_s2_5():
    table = _make_table(-9999)
    try:
        table.get_type()
    except AssertionError as exc:
        assert 'unexpected type' in str(exc)
    else:
        raise AssertionError('expected AssertionError for unexpected type')

# === Segment 3 ===
import symtable

class _FakeRawTable_s3:
    """Minimal stand-in for a raw _symtable table object."""

    def __init__(self, name):
        self.name = name

def test_repr_top_level_module_s3_1():
    """Cover lines 61-62 and 66-67: plain SymbolTable with name 'top'."""
    st = symtable.symtable('x = 1', 'myfile.py', 'exec')
    assert st.__class__ is symtable.SymbolTable
    assert st._table.name == 'top'
    result = repr(st)
    assert result == '<SymbolTable for module myfile.py>'

def test_repr_plain_symboltable_nested_s3_2():
    """Cover line 69: plain SymbolTable whose _table.name is not 'top'."""
    st = symtable.SymbolTable(_FakeRawTable_s3('f'), 'myfile.py')
    assert st.__class__ is symtable.SymbolTable
    assert st._table.name != 'top'
    result = repr(st)
    assert result == '<SymbolTable for f in myfile.py>'

def test_repr_subclass_top_s3_3():
    """Cover line 64 and 66-67: subclass with name 'top'."""

    class MySymbolTable(symtable.SymbolTable):
        pass
    st = symtable.SymbolTable(_FakeRawTable_s3('top'), 'myfile.py')
    st.__class__ = MySymbolTable
    assert st.__class__ is not symtable.SymbolTable
    assert st._table.name == 'top'
    result = repr(st)
    assert result == '<MySymbolTable SymbolTable for module myfile.py>'

def test_repr_subclass_nested_s3_4():
    """Cover line 64 and 69: subclass with name not 'top'."""

    class MySymbolTable(symtable.SymbolTable):
        pass
    st = symtable.SymbolTable(_FakeRawTable_s3('f'), 'myfile.py')
    st.__class__ = MySymbolTable
    assert st.__class__ is not symtable.SymbolTable
    assert st._table.name != 'top'
    result = repr(st)
    assert result == '<MySymbolTable SymbolTable for f in myfile.py>'

# === Segment 4 ===
import symtable

def test_lookup_returns_cached_symbol_on_second_call_s4_1():
    """Exercise branch 142->148: sym is not None, so the if-body is skipped."""
    table = symtable.symtable('x = 1', 'test', 'exec')
    first = table.lookup('x')
    assert first is not None
    assert first.get_name() == 'x'
    second = table.lookup('x')
    assert second is first
    assert second.get_name() == 'x'

def test_lookup_cached_symbol_identity_across_multiple_calls_s4_2():
    """Repeated lookups must return the identical cached Symbol instance."""
    table = symtable.symtable('a = 1\nb = 2', 'test', 'exec')
    sym_a1 = table.lookup('a')
    sym_a2 = table.lookup('a')
    sym_b1 = table.lookup('b')
    sym_b2 = table.lookup('b')
    assert sym_a1 is sym_a2
    assert sym_b1 is sym_b2
    assert sym_a1 is not sym_b1

# === Segment 5 ===
import pytest
import symtable

def test_get_namespace_no_namespaces_s5_1():
    sym = symtable.symtable('x = 1', '<test>', 'exec')
    symbol = sym.lookup('x')
    assert symbol.get_namespaces() == ()
    with pytest.raises(ValueError) as excinfo:
        symbol.get_namespace()
    assert str(excinfo.value) == 'name is not bound to any namespaces'

def test_get_namespace_multiple_namespaces_s5_2():
    sym = symtable.symtable('def f(): pass', '<test>', 'exec')
    symbol = sym.lookup('f')
    symbol._Symbol__namespaces = (sym, sym)
    namespaces = symbol.get_namespaces()
    assert len(namespaces) > 1
    with pytest.raises(ValueError) as excinfo:
        symbol.get_namespace()
    assert str(excinfo.value) == 'name is bound to multiple namespaces'

def test_get_namespace_single_namespace_s5_3():
    sym = symtable.symtable('def f(): pass', '<test>', 'exec')
    symbol = sym.lookup('f')
    namespaces = symbol.get_namespaces()
    assert len(namespaces) == 1
    assert symbol.get_namespace() is namespaces[0]

# === Segment 6 ===
import symtable
import pytest

def test_get_locals_executes_missing_lines_s6_1(monkeypatch):
    src = 'def outer():\n    x = 1\n    def inner():\n        return x\n    return inner\n'
    table = symtable.symtable(src, '<test>', 'exec')
    outer = table.lookup('outer')
    func_table = outer.get_namespace()
    func_table._Function__locals = None
    locals_result = func_table.get_locals()
    assert isinstance(locals_result, tuple)
    assert 'x' in locals_result
    assert 'inner' in locals_result
    assert func_table._Function__locals is not None
    assert func_table._Function__locals == locals_result
    assert func_table.get_locals() is locals_result

def test_get_locals_caches_and_returns_same_object_s6_2(monkeypatch):
    src = 'def f():\n    a = 1\n    b = 2\n    return a + b\n'
    table = symtable.symtable(src, '<test>', 'exec')
    func_table = table.lookup('f').get_namespace()
    func_table._Function__locals = None
    first = func_table.get_locals()
    second = func_table.get_locals()
    assert first is second
    assert set(first) == {'a', 'b'}

# === Segment 7 ===
import symtable

def _get_function_table(code, name):
    """Helper: compile code and return the child SymbolTable for function `name`."""
    top = symtable.symtable(code, '<test>', 'exec')
    for child in top.get_children():
        if child.get_name() == name:
            return child
    raise AssertionError('function %r not found' % name)

def test_get_globals_executes_missing_lines_s7_1():
    """Exercise lines 200-204: the lazy computation of __globals."""
    code = 'x = 1\ndef f():\n    return x\n'
    func = _get_function_table(code, 'f')
    assert func.get_type() == 'function'
    assert func._Function__globals is None
    globals_result = func.get_globals()
    assert func._Function__globals is not None
    assert 'x' in globals_result
    assert globals_result is func._Function__globals

def test_get_globals_caches_and_returns_same_object_s7_2():
    """Second call must skip lines 201-203 and return the cached value."""
    code = 'y = 2\ndef g():\n    return y\n'
    func = _get_function_table(code, 'g')
    first = func.get_globals()
    assert func._Function__globals is not None
    second = func.get_globals()
    assert first is second

def test_get_globals_no_globals_returns_empty_s7_3():
    """A function with no global references yields an empty tuple."""
    code = 'def h():\n    a = 1\n    return a\n'
    func = _get_function_table(code, 'h')
    assert func._Function__globals is None
    result = func.get_globals()
    assert func._Function__globals is not None
    assert result == ()
    assert isinstance(result, tuple)

def test_get_globals_explicit_global_statement_s7_4():
    """A 'global' declaration produces a GLOBAL_EXPLICIT entry."""
    code = 'def k():\n    global z\n    z = 5\n'
    func = _get_function_table(code, 'k')
    assert func._Function__globals is None
    result = func.get_globals()
    assert func._Function__globals is not None
    assert 'z' in result

# === Segment 8 ===
import symtable

def test_get_frees_executes_missing_lines_s8_1():
    code = 'def outer():\n    x = 1\n    def inner():\n        return x\n    return inner\n'
    top = symtable.symtable(code, '<test>', 'exec')
    outer = top.get_children()[0]
    assert outer.get_name() == 'outer'
    inner = outer.get_children()[0]
    assert inner.get_name() == 'inner'
    frees = inner.get_frees()
    assert frees == ('x',)
    frees_again = inner.get_frees()
    assert frees_again == ('x',)
    assert frees_again is frees

def test_get_frees_no_free_variables_s8_2():
    code = 'def outer():\n    def inner():\n        return 42\n    return inner\n'
    top = symtable.symtable(code, '<test>', 'exec')
    outer = top.get_children()[0]
    inner = outer.get_children()[0]
    frees = inner.get_frees()
    assert frees == ()
    assert inner.get_frees() is frees

# === Segment 9 ===
import symtable

def test_function_get_parameters_caches_and_returns_params_s9_1():
    src = 'def f(a, b, *args, c=1, **kwargs):\n    pass\n'
    table = symtable.symtable(src, '<test>', 'exec')
    func = table.lookup('f').get_namespace()
    params = func.get_parameters()
    assert params == ('a', 'b', 'c', 'args', 'kwargs')
    params_again = func.get_parameters()
    assert params_again == ('a', 'b', 'c', 'args', 'kwargs')
    assert params_again is params

def test_function_get_parameters_no_params_s9_2():
    src = 'def f():\n    pass\n'
    table = symtable.symtable(src, '<test>', 'exec')
    func = table.lookup('f').get_namespace()
    params = func.get_parameters()
    assert params == ()
    assert func.get_parameters() == ()

# === Segment 10 ===
import symtable

def test_get_nonlocals_caches_and_returns_s10_1():
    src = 'def outer():\n    x = 1\n    def inner():\n        nonlocal x\n        x = 2\n    return inner\n'
    top = symtable.symtable(src, '<test>', 'exec')
    outer = top.lookup('outer').get_namespace()
    inner = outer.lookup('inner').get_namespace()
    assert inner._Function__nonlocals is None
    result = inner.get_nonlocals()
    assert result == ('x',)
    assert inner._Function__nonlocals == ('x',)
    result2 = inner.get_nonlocals()
    assert result2 == ('x',)
    assert result2 is inner._Function__nonlocals

def test_get_nonlocals_no_nonlocals_s10_2():
    src = 'def outer():\n    def inner():\n        pass\n    return inner\n'
    top = symtable.symtable(src, '<test>', 'exec')
    outer = top.lookup('outer').get_namespace()
    inner = outer.lookup('inner').get_namespace()
    assert inner._Function__nonlocals is None
    result = inner.get_nonlocals()
    assert result == ()
    assert inner._Function__nonlocals == ()

# === Segment 11 ===
import symtable

def test_symbol_repr_s11_1():
    """Exercise Symbol.__repr__ (lines 276-277) via a real symbol table."""
    source = 'x = 1\ndef f(a):\n    return a + x\n'
    table = symtable.symtable(source, '<test>', 'exec')
    symbols = table.get_symbols()
    assert symbols, 'expected at least one symbol in the top-level table'
    for sym in symbols:
        text = repr(sym)
        assert text.startswith('<symbol ')
        assert text.endswith('>')
        assert sym.get_name() in text
        assert sym._scope_str() in text
        flags_str = '|'.join(sym._flags_str())
        assert flags_str in text
    f_sym = table.lookup('f')
    f_repr = repr(f_sym)
    assert f_repr == f"<symbol {f_sym.get_name()!r}: {f_sym._scope_str()}, {'|'.join(f_sym._flags_str())}>"
    child = table.get_children()[0]
    for sym in child.get_symbols():
        text = repr(sym)
        assert text.startswith('<symbol ')
        assert text.endswith('>')
        assert sym._scope_str() in text
        assert '|'.join(sym._flags_str()) in text

# === Segment 12 ===
import symtable
import pytest

def test_get_id_returns_table_id_s12_1():
    """Execute line 98: SymbolTable.get_id returns self._table.id."""
    source = 'x = 1\n'
    table = symtable.symtable(source, '<test>', 'exec')
    assert table.get_id() == table._table.id
    assert isinstance(table.get_id(), int)

def test_get_id_nested_table_s12_2():
    """Execute line 98 for a nested (function) symbol table."""
    source = 'def f():\n    y = 2\n    return y\n'
    table = symtable.symtable(source, '<test>', 'exec')
    func_table = table.get_children()[0]
    assert func_table.get_id() == func_table._table.id
    assert isinstance(func_table.get_id(), int)

# === Segment 13 ===
import symtable

def test_get_lineno_returns_table_lineno_s13_1():

    class FakeRawTable:
        lineno = 42
    raw_table = FakeRawTable()
    table = symtable.SymbolTable(raw_table, 'fake_file.py')
    assert table.get_lineno() == 42
    assert table._table is raw_table
    assert table._filename == 'fake_file.py'

def test_get_lineno_reflects_underlying_table_value_s13_2():

    class FakeRawTable:

        def __init__(self, lineno):
            self.lineno = lineno
    raw_table = FakeRawTable(7)
    table = symtable.SymbolTable(raw_table, 'another.py')
    assert table.get_lineno() == 7
    raw_table.lineno = 99
    assert table.get_lineno() == 99

# === Segment 14 ===
import symtable

def test_is_optimized_function_returns_true_s14_1():
    """A function's symbol table is optimized -> line 119 executes."""
    st = symtable.symtable('def f():\n    x = 1\n    return x\n', 'test.py', 'exec')
    func_table = st.get_children()[0]
    assert func_table.get_type() == 'function'
    assert func_table.is_optimized() is True

def test_is_optimized_module_returns_false_s14_2():
    """A module's symbol table is not optimized."""
    st = symtable.symtable('x = 1\n', 'test.py', 'exec')
    assert st.get_type() == 'module'
    assert st.is_optimized() is False

def test_is_optimized_class_returns_false_s14_3():
    """A class's symbol table is not optimized."""
    st = symtable.symtable('class C:\n    x = 1\n', 'test.py', 'exec')
    class_table = st.get_children()[0]
    assert class_table.get_type() == 'class'
    assert class_table.is_optimized() is False

def test_is_optimized_returns_bool_type_s14_4():
    """is_optimized always returns a genuine bool."""
    st = symtable.symtable('def f():\n    pass\n', 'test.py', 'exec')
    func_table = st.get_children()[0]
    result = func_table.is_optimized()
    assert isinstance(result, bool)
    assert result is True

# === Segment 15 ===
import symtable
import pytest

def test_has_children_true_s15_1(monkeypatch):
    source = 'def outer():\n    def inner():\n        pass\n'
    table = symtable.symtable(source, '<test>', 'exec')
    outer = table.lookup('outer').get_namespace()
    assert outer.has_children() is True

def test_has_children_false_s15_2(monkeypatch):
    source = 'x = 1\n'
    table = symtable.symtable(source, '<test>', 'exec')
    assert table.has_children() is False

def test_has_children_uses_children_attribute_s15_3(monkeypatch):
    source = 'def f():\n    pass\n'
    table = symtable.symtable(source, '<test>', 'exec')
    assert table.has_children() == bool(table._table.children)
    f_ns = table.lookup('f').get_namespace()
    assert f_ns.has_children() == bool(f_ns._table.children)

# === Segment 16 ===
import symtable
import _symtable

def test_symbol_is_referenced_returns_true_when_use_flag_set_s16_1():
    source = 'x = 1\nprint(x)\n'
    table = symtable.symtable(source, '<test>', 'exec')
    symbol = table.lookup('x')
    assert symbol.is_referenced() is True

def test_symbol_is_referenced_returns_false_when_use_flag_unset_s16_2():
    source = 'x = 1\n'
    table = symtable.symtable(source, '<test>', 'exec')
    symbol = table.lookup('x')
    assert symbol.is_referenced() is False

# === Segment 17 ===
import symtable

def test_symbol_is_parameter_s17_1():
    source = 'def f(x):\n    return x\n'
    table = symtable.symtable(source, '<test>', 'exec')
    func_table = table.lookup('f').get_namespace()
    assert func_table.get_type() == symtable.SymbolTableType.FUNCTION
    param_symbol = func_table.lookup('x')
    assert param_symbol.is_parameter() is True
    source2 = 'def g():\n    y = 1\n    return y\n'
    table2 = symtable.symtable(source2, '<test>', 'exec')
    func_table2 = table2.lookup('g').get_namespace()
    local_symbol = func_table2.lookup('y')
    assert local_symbol.is_parameter() is False

# === Segment 18 ===
import symtable
from _symtable import DEF_BOUND, GLOBAL_IMPLICIT, GLOBAL_EXPLICIT, LOCAL, SCOPE_OFF, SCOPE_MASK

def _make_flags(scope, extra=0):
    """Build a flags value whose decoded scope equals `scope`."""
    return scope << SCOPE_OFF | extra

def test_is_global_scope_global_implicit_s18_1():
    flags = _make_flags(GLOBAL_IMPLICIT)
    sym = symtable.Symbol('g', flags)
    assert sym.is_global() is True

def test_is_global_scope_global_explicit_s18_2():
    flags = _make_flags(GLOBAL_EXPLICIT)
    sym = symtable.Symbol('g', flags)
    assert sym.is_global() is True

def test_is_global_module_scope_and_def_bound_s18_3():
    flags = _make_flags(LOCAL, DEF_BOUND)
    sym = symtable.Symbol('g', flags, module_scope=True)
    assert sym.is_global() is True

def test_is_global_module_scope_without_def_bound_s18_4():
    flags = _make_flags(LOCAL)
    sym = symtable.Symbol('g', flags, module_scope=True)
    assert sym.is_global() is False

def test_is_global_not_module_scope_with_def_bound_s18_5():
    flags = _make_flags(LOCAL, DEF_BOUND)
    sym = symtable.Symbol('g', flags, module_scope=False)
    assert sym.is_global() is False

def test_is_global_neither_branch_s18_6():
    flags = _make_flags(LOCAL)
    sym = symtable.Symbol('g', flags)
    assert sym.is_global() is False

# === Segment 19 ===
import symtable

def test_is_declared_global_true_for_global_statement_s19_1():
    """Line 316: a symbol declared with a `global` statement has
    GLOBAL_EXPLICIT scope, so is_declared_global() must return True."""
    source = 'x = 1\ndef f():\n    global x\n    x = 2\n'
    top = symtable.symtable(source, '<test>', 'exec')
    func_table = top.get_children()[0]
    assert func_table.get_name() == 'f'
    sym = func_table.lookup('x')
    result = sym.is_declared_global()
    assert result is True
    assert isinstance(result, bool)

def test_is_declared_global_false_for_plain_global_use_s19_2():
    """A symbol that is merely global (read/assigned at module level)
    but not declared with a `global` statement must return False."""
    source = 'x = 1\ndef f():\n    return x\n'
    top = symtable.symtable(source, '<test>', 'exec')
    func_table = top.get_children()[0]
    sym = func_table.lookup('x')
    result = sym.is_declared_global()
    assert result is False
    assert isinstance(result, bool)

def test_is_declared_global_false_for_local_symbol_s19_3():
    """A purely local symbol must not be reported as declared global."""
    source = 'def f():\n    y = 5\n    return y\n'
    top = symtable.symtable(source, '<test>', 'exec')
    func_table = top.get_children()[0]
    sym = func_table.lookup('y')
    result = sym.is_declared_global()
    assert result is False
    assert isinstance(result, bool)

# === Segment 20 ===
import symtable

def test_is_local_module_scope_def_bound_s20_1():
    """Exercise the module_scope + DEF_BOUND branch of is_local (line 321)."""
    src = 'x = 1\n'
    table = symtable.symtable(src, '<test>', 'exec')
    sym = table.lookup('x')
    assert sym.is_local() is True

def test_is_local_module_scope_not_bound_s20_2():
    """Module-scope symbol that is not bound -> second branch False."""
    src = 'def f():\n    return y\n'
    table = symtable.symtable(src, '<test>', 'exec')
    sym_f = table.lookup('f')
    assert sym_f.is_local() is True

def test_is_local_local_scope_s20_3():
    """Exercise the LOCAL/CELL branch of is_local."""
    src = 'def f():\n    a = 1\n    return a\n'
    table = symtable.symtable(src, '<test>', 'exec')
    func_table = table.get_children()[0]
    sym = func_table.lookup('a')
    assert sym.is_local() is True

def test_is_local_free_variable_s20_4():
    """A free variable is neither local nor module-bound -> False."""
    src = 'def outer():\n    x = 1\n    def inner():\n        return x\n    return inner\n'
    table = symtable.symtable(src, '<test>', 'exec')
    outer_table = table.get_children()[0]
    inner_table = outer_table.get_children()[0]
    sym = inner_table.lookup('x')
    assert sym.is_local() is False

# === Segment 21 ===
import symtable
import pytest

def test_is_annotated_true_s21_1(monkeypatch):
    code = 'x: int = 1\n'
    st = symtable.symtable(code, '<test>', 'exec')
    sym = st.lookup('x')
    assert sym.is_annotated() is True

def test_is_annotated_false_s21_2():
    code = 'x = 1\n'
    st = symtable.symtable(code, '<test>', 'exec')
    sym = st.lookup('x')
    assert sym.is_annotated() is False

def test_is_annotated_returns_bool_s21_3():
    code = 'x: int = 1\n'
    st = symtable.symtable(code, '<test>', 'exec')
    sym = st.lookup('x')
    result = sym.is_annotated()
    assert isinstance(result, bool)

# === Segment 22 ===
import symtable

def test_symbol_is_free_s22_1():
    code = 'def outer():\n    x = 1\n    def inner():\n        return x\n    return inner\n'
    st = symtable.symtable(code, '<test>', 'exec')
    outer = st.lookup('outer')
    inner = outer.get_namespace().lookup('inner')
    x_sym = inner.get_namespace().lookup('x')
    assert x_sym.is_free() is True
    local_sym = outer.get_namespace().lookup('x')
    assert local_sym.is_free() is False
    g_code = 'y = 1\ndef f():\n    return y\n'
    g_st = symtable.symtable(g_code, '<test>', 'exec')
    f = g_st.lookup('f')
    y_sym = f.get_namespace().lookup('y')
    assert y_sym.is_free() is False

# === Segment 23 ===
import symtable

def test_symbol_is_imported_true_s23_1():
    """A symbol created by an import statement should report is_imported() True."""
    src = 'import os\n'
    table = symtable.symtable(src, '<test>', 'exec')
    symbols = table.get_symbols()
    imported = [s for s in symbols if s.get_name() == 'os']
    assert len(imported) == 1
    sym = imported[0]
    assert sym.is_imported() is True

def test_symbol_is_imported_false_s23_2():
    """A symbol not created by an import should report is_imported() False."""
    src = 'x = 1\n'
    table = symtable.symtable(src, '<test>', 'exec')
    symbols = table.get_symbols()
    assigned = [s for s in symbols if s.get_name() == 'x']
    assert len(assigned) == 1
    sym = assigned[0]
    assert sym.is_imported() is False

# === Segment 24 ===
import symtable
import pytest

def test_is_namespace_true_for_function_and_class_s24_1():
    src = 'def f():\n    pass\nclass C:\n    pass\n'
    table = symtable.symtable(src, '<test>', 'exec')
    f_sym = table.lookup('f')
    c_sym = table.lookup('C')
    assert f_sym.is_namespace() is True
    assert c_sym.is_namespace() is True

def test_is_namespace_false_for_plain_binding_s24_2():
    src = 'x = 1\n'
    table = symtable.symtable(src, '<test>', 'exec')
    x_sym = table.lookup('x')
    assert x_sym.is_namespace() is False

def test_is_namespace_returns_bool_type_s24_3():
    src = 'y = 2\n'
    table = symtable.symtable(src, '<test>', 'exec')
    y_sym = table.lookup('y')
    result = y_sym.is_namespace()
    assert isinstance(result, bool)
    assert result is False
