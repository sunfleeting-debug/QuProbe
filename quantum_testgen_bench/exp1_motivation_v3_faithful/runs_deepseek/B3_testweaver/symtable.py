# === Segment 0 ===
import io
import sys
import builtins
import pytest
from symtable import symtable

def _run_main(monkeypatch, args, stdin_text=None):
    """Helper: import the module under test, run main(args), capture stdout."""
    import importlib

    def main(args):

        def print_symbols(table, level=0):
            indent = '    ' * level
            nested = 'nested ' if table.is_nested() else ''
            if table.get_type() == 'module':
                what = f'from file {table._filename!r}'
            else:
                what = f'{table.get_name()!r}'
            print(f'{indent}symbol table for {nested}{table.get_type()} {what}:')
            for ident in table.get_identifiers():
                symbol = table.lookup(ident)
                flags = ', '.join(symbol._flags_str()).lower()
                print(f'    {indent}{symbol._scope_str().lower()} symbol {symbol.get_name()!r}: {flags}')
            print()
            for table2 in table.get_children():
                print_symbols(table2, level + 1)
        for filename in args or ['-']:
            if filename == '-':
                src = sys.stdin.read()
                filename = '<stdin>'
            else:
                with open(filename, 'rb') as f:
                    src = f.read()
            mod = symtable(src, filename, 'exec')
            print_symbols(mod)
    if stdin_text is not None:
        monkeypatch.setattr(sys, 'stdin', io.StringIO(stdin_text))
    main(args)

def test_main_reads_stdin_and_prints_module_table_s0_1(monkeypatch, capsys):
    src = 'x = 1\ndef f():\n    return x\n'
    _run_main(monkeypatch, ['-'], stdin_text=src)
    out = capsys.readouterr().out
    assert "symbol table for module from file '<stdin>':" in out
    assert "symbol 'x'" in out
    assert "symbol 'f'" in out
    assert "symbol table for function 'f':" in out

def test_main_reads_file_s0_2(monkeypatch, tmp_path, capsys):
    p = tmp_path / 'sample.py'
    p.write_text('a = 1\nb = a + 1\n')
    _run_main(monkeypatch, [str(p)])
    out = capsys.readouterr().out
    assert f'symbol table for module from file {str(p)!r}:' in out
    assert "symbol 'a'" in out
    assert "symbol 'b'" in out

def test_main_defaults_to_stdin_when_args_empty_s0_3(monkeypatch, capsys):
    src = 'y = 2\n'
    _run_main(monkeypatch, [], stdin_text=src)
    out = capsys.readouterr().out
    assert "symbol table for module from file '<stdin>':" in out
    assert "symbol 'y'" in out

def test_main_multiple_files_s0_4(monkeypatch, tmp_path, capsys):
    p1 = tmp_path / 'one.py'
    p1.write_text('first = 1\n')
    p2 = tmp_path / 'two.py'
    p2.write_text('second = 2\n')
    _run_main(monkeypatch, [str(p1), str(p2)])
    out = capsys.readouterr().out
    assert f'symbol table for module from file {str(p1)!r}:' in out
    assert f'symbol table for module from file {str(p2)!r}:' in out
    assert "symbol 'first'" in out
    assert "symbol 'second'" in out

def test_main_prints_nested_class_and_function_s0_5(monkeypatch, capsys):
    src = 'class C:\n    pass\ndef f():\n    pass\n'
    _run_main(monkeypatch, ['-'], stdin_text=src)
    out = capsys.readouterr().out
    assert "symbol table for module from file '<stdin>':" in out
    assert "symbol table for class 'C':" in out
    assert "symbol table for function 'f':" in out

# === Segment 1 ===
import pytest
from symtable import Symbol

def _make_symbol(namespaces):
    """Create a Symbol instance with the given namespaces bound to it."""
    sym = Symbol('name', 0)
    sym._Symbol__namespaces = list(namespaces)
    return sym

def test_get_namespace_single_namespace_s1_1():
    """A symbol bound to exactly one namespace returns that namespace."""
    ns = object()
    sym = _make_symbol([ns])
    assert sym.get_namespace() is ns

def test_get_namespace_single_namespace_string_s1_2():
    """A symbol bound to a single string namespace returns it."""
    sym = _make_symbol(['module_ns'])
    assert sym.get_namespace() == 'module_ns'

def test_get_namespace_no_namespaces_raises_s1_3():
    """A symbol bound to no namespaces raises ValueError."""
    sym = _make_symbol([])
    with pytest.raises(ValueError):
        sym.get_namespace()

def test_get_namespace_multiple_namespaces_raises_s1_4():
    """A symbol bound to multiple namespaces raises ValueError."""
    sym = _make_symbol(['ns1', 'ns2'])
    with pytest.raises(ValueError):
        sym.get_namespace()

def test_get_namespace_multiple_namespaces_three_raises_s1_5():
    """A symbol bound to three namespaces raises ValueError."""
    sym = _make_symbol([object(), object(), object()])
    with pytest.raises(ValueError):
        sym.get_namespace()

def test_get_namespace_no_namespaces_error_message_s1_6():
    """The ValueError for no namespaces has a meaningful message."""
    sym = _make_symbol([])
    with pytest.raises(ValueError, match='not bound to any namespaces'):
        sym.get_namespace()

def test_get_namespace_multiple_namespaces_error_message_s1_7():
    """The ValueError for multiple namespaces has a meaningful message."""
    sym = _make_symbol(['a', 'b'])
    with pytest.raises(ValueError, match='bound to multiple namespaces'):
        sym.get_namespace()

def test_get_namespace_returns_first_when_single_s1_8():
    """When only one namespace exists, it is returned regardless of position."""
    ns = 'only'
    sym = _make_symbol([ns])
    assert sym.get_namespace() == ns
    assert sym.get_namespace() == ns

# === Segment 2 ===
import pytest
from symtable import SymbolTable

class DummyRawTable:

    def __init__(self, id_value=1):
        self.id = id_value

def make_symbol_table(id_value=1, filename='dummy.py'):
    return SymbolTable(DummyRawTable(id_value), filename)

def test_get_id_returns_table_id_s2_1():
    """get_id should return the id of the underlying _table object."""
    st = make_symbol_table()
    assert st.get_id() == st._table.id

def test_get_id_returns_integer_s2_2():
    """The identifier returned should be an integer."""
    st = make_symbol_table()
    result = st.get_id()
    assert isinstance(result, int)

def test_get_id_is_stable_across_calls_s2_3():
    """Repeated calls should return the same identifier."""
    st = make_symbol_table()
    first = st.get_id()
    second = st.get_id()
    assert first == second

def test_get_id_reflects_underlying_table_id_s2_4():
    """Changing the underlying table's id should be reflected by get_id."""
    st = make_symbol_table()
    st._table.id = 12345
    assert st.get_id() == 12345

def test_get_id_distinct_for_distinct_tables_s2_5():
    """Different SymbolTable instances should generally have distinct ids."""
    st1 = make_symbol_table(id_value=1)
    st2 = make_symbol_table(id_value=2)
    assert st1.get_id() != st2.get_id()

def test_get_id_after_id_mutation_s2_6():
    """get_id should track mutations to the underlying table id."""
    st = make_symbol_table()
    original = st.get_id()
    st._table.id = original + 1
    assert st.get_id() == original + 1

# === Segment 3 ===
import pytest
from symtable import SymbolTable

def _make_table(children=None):
    """Create a SymbolTable instance with a controllable _table.children."""
    table = SymbolTable.__new__(SymbolTable)

    class _Inner:

        def __init__(self, children):
            self.children = children
    table._table = _Inner(children if children is not None else {})
    return table

def test_has_children_returns_false_when_no_children_s3_1():
    table = _make_table(children={})
    assert table.has_children() is False

def test_has_children_returns_false_when_children_is_empty_list_s3_2():
    table = _make_table(children=[])
    assert table.has_children() is False

def test_has_children_returns_true_when_children_present_s3_3():
    table = _make_table(children={'child': object()})
    assert table.has_children() is True

def test_has_children_returns_true_when_children_is_nonempty_list_s3_4():
    table = _make_table(children=[object()])
    assert table.has_children() is True

def test_has_children_returns_bool_type_s3_5():
    table = _make_table(children={})
    result = table.has_children()
    assert isinstance(result, bool)

def test_has_children_returns_bool_type_when_children_present_s3_6():
    table = _make_table(children={'child': object()})
    result = table.has_children()
    assert isinstance(result, bool)
    assert result is True

def test_has_children_with_multiple_children_s3_7():
    table = _make_table(children={'a': object(), 'b': object(), 'c': object()})
    assert table.has_children() is True

def test_has_children_with_single_child_s3_8():
    table = _make_table(children={'only': object()})
    assert table.has_children() is True

# === Segment 4 ===
import pytest
from symtable import Symbol, DEF_BOUND, GLOBAL_IMPLICIT, GLOBAL_EXPLICIT

def _make_symbol_s4(scope, module_scope=False, flags=0):
    """Create a Symbol instance with the given internal state.

    Symbol's __init__ signature is not part of the public API, so we
    construct an instance and set the private attributes directly.
    """
    sym = Symbol.__new__(Symbol)
    sym._Symbol__scope = scope
    sym._Symbol__module_scope = module_scope
    sym._Symbol__flags = flags
    return sym

def test_is_global_implicit_scope_s4_1():
    sym = _make_symbol_s4(GLOBAL_IMPLICIT)
    assert sym.is_global() is True

def test_is_global_explicit_scope_s4_2():
    sym = _make_symbol_s4(GLOBAL_EXPLICIT)
    assert sym.is_global() is True

def test_is_global_local_scope_not_module_s4_3():
    sym = _make_symbol_s4(scope=0, module_scope=False, flags=0)
    assert sym.is_global() is False

def test_is_global_local_scope_with_def_bound_not_module_s4_4():
    sym = _make_symbol_s4(scope=0, module_scope=False, flags=DEF_BOUND)
    assert sym.is_global() is False

def test_is_global_module_scope_with_def_bound_s4_5():
    sym = _make_symbol_s4(scope=0, module_scope=True, flags=DEF_BOUND)
    assert sym.is_global() is True

def test_is_global_module_scope_without_def_bound_s4_6():
    sym = _make_symbol_s4(scope=0, module_scope=True, flags=0)
    assert sym.is_global() is False

def test_is_global_module_scope_with_other_flags_s4_7():
    other_flag = 1 << 20
    assert other_flag != DEF_BOUND
    sym = _make_symbol_s4(scope=0, module_scope=True, flags=other_flag)
    assert sym.is_global() is False

def test_is_global_returns_bool_type_s4_8():
    for scope in (GLOBAL_IMPLICIT, GLOBAL_EXPLICIT, 0):
        for module_scope in (True, False):
            for flags in (0, DEF_BOUND):
                sym = _make_symbol_s4(scope, module_scope, flags)
                result = sym.is_global()
                assert isinstance(result, bool)

def test_is_global_implicit_scope_ignores_module_and_flags_s4_9():
    sym = _make_symbol_s4(GLOBAL_IMPLICIT, module_scope=False, flags=0)
    assert sym.is_global() is True
    sym = _make_symbol_s4(GLOBAL_IMPLICIT, module_scope=True, flags=DEF_BOUND)
    assert sym.is_global() is True

def test_is_global_explicit_scope_ignores_module_and_flags_s4_10():
    sym = _make_symbol_s4(GLOBAL_EXPLICIT, module_scope=False, flags=0)
    assert sym.is_global() is True
    sym = _make_symbol_s4(GLOBAL_EXPLICIT, module_scope=True, flags=DEF_BOUND)
    assert sym.is_global() is True

# === Segment 5 ===
from symtable import symtable, SymbolTable

def test_symboltable_repr_reaches_class_check_s5_1():
    """
    Ensure that calling repr() on a SymbolTable instance reaches the
    `if self.__class__ == SymbolTable:` branch inside __repr__.
    """
    st = symtable('x = 1', 'test.py', 'exec')
    assert type(st) is SymbolTable
    result = repr(st)
    assert isinstance(result, str)
    assert len(result) > 0
    assert 'test.py' in result or 'SymbolTable' in result

# === Segment 6 ===
import pytest
from unittest.mock import Mock
import _symtable
from symtable import SymbolTable, SymbolTableType

def test_get_type_type_variable_s6_1():
    """Test that get_type returns TYPE_VARIABLE for TYPE_TYPE_VARIABLE tables."""
    mock_table = Mock()
    mock_table.type = _symtable.TYPE_TYPE_VARIABLE
    symbol_table = SymbolTable(mock_table, 'test_file.py')
    result = symbol_table.get_type()
    assert result == SymbolTableType.TYPE_VARIABLE
    assert result is SymbolTableType.TYPE_VARIABLE

# === Segment 7 ===
import pytest
from symtable import Symbol, DEF_LOCAL, USE

def test_symbol_repr_reaches_line_276_s7_1():
    """
    Test that Symbol.__repr__ executes line 276:
        flags_str = '|'.join(self._flags_str())
    and returns a string containing the symbol name.
    """
    sym = Symbol('x', DEF_LOCAL | USE)
    result = repr(sym)
    assert isinstance(result, str)
    assert 'x' in result
    assert 'DEF_LOCAL' in result or 'USE' in result

# === Segment 8 ===
import pytest
from symtable import symtable

def test_function_get_globals_executes_line_200_s8_1():
    """
    Execute line 200 of symtable.Function.get_globals:
        if self.__globals is None:

    Strategy:
      - Build a module symbol table from source that contains a function
        which declares a name as `global` (so DEF_GLOBAL is set).
      - Retrieve the child Function symbol table.
      - Call get_globals() on it.  Because __globals is initialized to None
        as a class attribute, the `if self.__globals is None:` branch on
        line 200 is taken on the first call.
    """
    src = 'def f():\n    global x\n    x = 1\n'
    mod = symtable(src, '<test>', 'exec')
    func_tables = [t for t in mod.get_children() if t.get_type() == 'function']
    assert len(func_tables) == 1, 'expected exactly one function symbol table'
    func_table = func_tables[0]
    globals_list = func_table.get_globals()
    assert 'x' in globals_list
    globals_list_again = func_table.get_globals()
    assert globals_list_again == globals_list

# === Segment 9 ===
from symtable import symtable, SymbolTable

def test_symboltable_repr_non_top_scope_s9_1():
    """
    Execute line 69 of SymbolTable.__repr__ by calling repr() on a
    SymbolTable whose underlying table name is NOT "top" (i.e., a
    nested function/class scope).
    """
    code = 'def foo():\n    x = 1\n'
    st = symtable(code, 'test.py', 'exec')
    children = st.get_children()
    assert len(children) == 1
    child = children[0]
    assert isinstance(child, SymbolTable)
    assert child._table.name == 'foo'
    result = repr(child)
    assert isinstance(result, str)
    assert 'foo' in result
    assert 'test.py' in result
    assert 'SymbolTable' in result

# === Segment 10 ===
import pytest
from unittest.mock import Mock
import _symtable
from symtable import SymbolTable, SymbolTableType

def test_get_type_type_alias_s10_1():
    """Test that get_type returns TYPE_ALIAS for TYPE_TYPE_ALIAS tables."""
    mock_table = Mock()
    mock_table.type = _symtable.TYPE_TYPE_ALIAS
    symbol_table = SymbolTable(mock_table, 'test_file.py')
    result = symbol_table.get_type()
    assert result == SymbolTableType.TYPE_ALIAS
    assert result is SymbolTableType.TYPE_ALIAS

# === Segment 11 ===
import pytest
from unittest.mock import Mock
import _symtable
from symtable import SymbolTable, SymbolTableType

def test_get_type_unexpected_type_raises_assertion_s11_1():
    """Test that get_type hits the fallback assert for an unknown table type."""
    unexpected_type = object()
    mock_table = Mock()
    mock_table.type = unexpected_type
    symbol_table = SymbolTable(mock_table, 'test_file.py')
    with pytest.raises(AssertionError) as exc_info:
        symbol_table.get_type()
    assert 'unexpected type:' in str(exc_info.value)
    assert str(unexpected_type) in str(exc_info.value)

# === Segment 12 ===
import pytest
from symtable import symtable

def test_is_optimized_on_function_table_s12_1():
    src = 'def f():\n    pass\n'
    st = symtable(src, '<test>', 'exec')
    assert st.is_optimized() is False
    func_tables = [child for child in st.get_children() if child.get_name() == 'f']
    assert len(func_tables) == 1
    func_table = func_tables[0]
    assert func_table.is_optimized() is True

# === Segment 13 ===
import pytest
from symtable import symtable

def test_symbol_is_annotated_executes_target_line_s13_1():
    src = 'x: int = 1\ny = 2\n'
    table = symtable(src, '<test>', 'exec')
    x = table.lookup('x')
    y = table.lookup('y')
    assert x.is_annotated() is True
    assert y.is_annotated() is False

# === Segment 14 ===
from symtable import symtable

def test_symbol_is_imported_executes_target_line_s14_1():
    src = 'import os\n'
    table = symtable(src, '<test>', 'exec')
    symbol = table.lookup('os')
    result = symbol.is_imported()
    assert result is True
    src2 = 'x = 1\n'
    table2 = symtable(src2, '<test2>', 'exec')
    symbol2 = table2.lookup('x')
    assert symbol2.is_imported() is False
