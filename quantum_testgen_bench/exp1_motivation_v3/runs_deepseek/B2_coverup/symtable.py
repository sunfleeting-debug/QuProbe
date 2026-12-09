# === Segment 0 ===
import io
import sys
import pytest
import symtable as symtable_module

def _run_main(args, stdin_text=None):
    captured = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = captured
    try:
        if stdin_text is not None:
            old_stdin = sys.stdin
            sys.stdin = io.StringIO(stdin_text)
            try:
                symtable_module.main(args)
            finally:
                sys.stdin = old_stdin
        else:
            symtable_module.main(args)
    finally:
        sys.stdout = old_stdout
    return captured.getvalue()

def test_main_with_stdin_s0_1():
    src = 'x = 1\ndef f():\n    y = 2\n    return y\n'
    out = _run_main(['-'], stdin_text=src)
    assert "symbol table for module from file '<stdin>':" in out
    assert "symbol table for function 'f':" in out
    assert "local symbol 'x'" in out
    assert "local symbol 'y'" in out

def test_main_with_file_s0_2(tmp_path):
    p = tmp_path / 'sample.py'
    p.write_text('a = 1\nclass C:\n    b = 2\n')
    out = _run_main([str(p)])
    assert 'symbol table for module from file' in out
    assert "symbol table for class 'C':" in out
    assert "local symbol 'a'" in out
    assert "local symbol 'b'" in out

def test_main_default_args_uses_stdin_s0_3():
    src = 'z = 3\n'
    out = _run_main([], stdin_text=src)
    assert "symbol table for module from file '<stdin>':" in out
    assert "local symbol 'z'" in out

def test_main_multiple_files_s0_4(tmp_path):
    p1 = tmp_path / 'one.py'
    p1.write_text('p = 1\n')
    p2 = tmp_path / 'two.py'
    p2.write_text('q = 2\n')
    out = _run_main([str(p1), str(p2)])
    assert "local symbol 'p'" in out
    assert "local symbol 'q'" in out
    assert out.count('symbol table for module from file') == 2

def test_main_nested_children_recursion_s0_5(tmp_path):
    p = tmp_path / 'nested.py'
    p.write_text('def outer():\n    def inner():\n        v = 1\n        return v\n    return inner\n')
    out = _run_main([str(p)])
    assert "symbol table for function 'outer':" in out
    assert "symbol table for nested function 'inner':" in out
    assert "local symbol 'v'" in out

# === Segment 1 ===
import pytest
from symtable import SymbolTable, Function, Class

class _RawTable:

    def __init__(self, name):
        self.name = name

def test_repr_base_class_top_s1_1():
    st = SymbolTable(_RawTable('top'), 'mod.py')
    assert repr(st) == '<SymbolTable for module mod.py>'

def test_repr_base_class_non_top_s1_2():
    st = SymbolTable(_RawTable('func'), 'mod.py')
    assert repr(st) == '<SymbolTable for func in mod.py>'

def test_repr_subclass_top_s1_3():
    fn = Function(_RawTable('top'), 'mod.py')
    assert repr(fn) == '<Function SymbolTable for module mod.py>'

def test_repr_subclass_non_top_s1_4():
    cls = Class(_RawTable('MyClass'), 'mod.py')
    assert repr(cls) == '<Class SymbolTable for MyClass in mod.py>'

# === Segment 2 ===
import symtable

def test_get_locals_covers_all_lines_s2_1():
    code = '\ndef outer():\n    x = 1\n    y = 2\n    def inner():\n        return x + y\n    return inner\n'
    st = symtable.symtable(code, '<test>', 'exec')
    outer = st.lookup('outer').get_namespace()
    assert outer.get_name() == 'outer'
    locals1 = outer.get_locals()
    assert isinstance(locals1, tuple)
    assert 'x' in locals1
    assert 'y' in locals1
    assert 'inner' in locals1
    locals2 = outer.get_locals()
    assert locals2 is locals1
    assert locals2 == locals1

def test_get_locals_with_parameters_and_cells_s2_2():
    code = '\ndef f(a, b):\n    c = a + b\n    def g():\n        return c\n    return g\n'
    st = symtable.symtable(code, '<test>', 'exec')
    f = st.lookup('f').get_namespace()
    assert f.get_name() == 'f'
    locals_ = f.get_locals()
    assert isinstance(locals_, tuple)
    assert 'a' in locals_
    assert 'b' in locals_
    assert 'c' in locals_
    assert 'g' in locals_
    assert f.get_locals() is locals_

def test_get_locals_empty_function_s2_3():
    code = '\ndef empty():\n    pass\n'
    st = symtable.symtable(code, '<test>', 'exec')
    empty = st.lookup('empty').get_namespace()
    assert empty.get_name() == 'empty'
    locals_ = empty.get_locals()
    assert isinstance(locals_, tuple)
    assert locals_ == ()
    assert empty.get_locals() is locals_

# === Segment 3 ===
import symtable

def _find_child(st, name):
    for child in st.get_children():
        if child.get_name() == name:
            return child
    return None

def test_get_globals_covers_lazy_init_and_return_s3_1():
    src = 'x = 1\ndef f():\n    return x\n'
    st = symtable.symtable(src, '<test>', 'exec')
    func = _find_child(st, 'f')
    assert func is not None
    assert func.get_type() == 'function'
    globals_first = func.get_globals()
    assert isinstance(globals_first, tuple)
    assert 'x' in globals_first
    globals_second = func.get_globals()
    assert globals_second is globals_first
    assert globals_second == globals_first

def test_get_globals_excludes_locals_and_params_s3_2():
    src = 'g = 1\ndef f(a):\n    b = 2\n    return a + b + g\n'
    st = symtable.symtable(src, '<test>', 'exec')
    func = _find_child(st, 'f')
    assert func is not None
    globals_ = func.get_globals()
    assert isinstance(globals_, tuple)
    assert 'g' in globals_
    assert 'a' not in globals_
    assert 'b' not in globals_
    assert 'f' not in globals_

def test_get_globals_empty_when_no_globals_s3_3():
    src = 'def f():\n    return 42\n'
    st = symtable.symtable(src, '<test>', 'exec')
    func = _find_child(st, 'f')
    assert func is not None
    globals_ = func.get_globals()
    assert isinstance(globals_, tuple)
    assert globals_ == ()
    assert func.get_globals() is globals_

def test_get_globals_with_explicit_global_declaration_s3_4():
    src = 'def f():\n    global y\n    y = 5\n    return y\n'
    st = symtable.symtable(src, '<test>', 'exec')
    func = _find_child(st, 'f')
    assert func is not None
    globals_ = func.get_globals()
    assert isinstance(globals_, tuple)
    assert 'y' in globals_
    assert func.get_globals() is globals_

# === Segment 4 ===
import pytest
from symtable import Symbol

def test_get_namespace_no_namespaces_raises_s4_1():
    sym = Symbol('x', 0, namespaces=None)
    with pytest.raises(ValueError) as excinfo:
        sym.get_namespace()
    assert str(excinfo.value) == 'name is not bound to any namespaces'

def test_get_namespace_multiple_namespaces_raises_s4_2():
    sym = Symbol('x', 0, namespaces=('a', 'b'))
    with pytest.raises(ValueError) as excinfo:
        sym.get_namespace()
    assert str(excinfo.value) == 'name is bound to multiple namespaces'

def test_get_namespace_single_namespace_returns_it_s4_3():
    sym = Symbol('x', 0, namespaces=('only',))
    assert sym.get_namespace() == 'only'

# === Segment 5 ===
import symtable

def _find_child_s5(table, name):
    """Find a child SymbolTable by name."""
    for child in table.get_children():
        if child.get_name() == name:
            return child
    raise AssertionError(f'child {name!r} not found')

def test_get_frees_empty_function_s5_1():
    """Function with no free variables: __frees is None initially, so lines 216-218 execute."""
    code = 'def f():\n    pass\n'
    table = symtable.symtable(code, '<test>', 'exec')
    func = _find_child_s5(table, 'f')
    frees = func.get_frees()
    assert frees == ()
    assert func.get_frees() == ()

def test_get_frees_with_free_variable_s5_2():
    """Function that closes over an outer variable: free variable detected."""
    code = 'def outer():\n    x = 1\n    def inner():\n        return x\n    return inner\n'
    table = symtable.symtable(code, '<test>', 'exec')
    outer = _find_child_s5(table, 'outer')
    inner = _find_child_s5(outer, 'inner')
    frees = inner.get_frees()
    assert frees == ('x',)
    assert inner.get_frees() == ('x',)

def test_get_frees_multiple_free_variables_s5_3():
    """Multiple free variables are all returned."""
    code = 'def outer():\n    a = 1\n    b = 2\n    def inner():\n        return a + b\n    return inner\n'
    table = symtable.symtable(code, '<test>', 'exec')
    outer = _find_child_s5(table, 'outer')
    inner = _find_child_s5(outer, 'inner')
    frees = inner.get_frees()
    assert set(frees) == {'a', 'b'}
    assert len(frees) == 2

def test_get_frees_nested_closure_s5_4():
    """Nested closures propagate free variables."""
    code = 'def outer():\n    x = 1\n    def middle():\n        def inner():\n            return x\n        return inner\n    return middle\n'
    table = symtable.symtable(code, '<test>', 'exec')
    outer = _find_child_s5(table, 'outer')
    middle = _find_child_s5(outer, 'middle')
    inner = _find_child_s5(middle, 'inner')
    assert inner.get_frees() == ('x',)
    assert middle.get_frees() == ('x',)

def test_get_frees_returns_tuple_and_is_cached_s5_5():
    """get_frees returns a tuple and caches the result."""
    code = 'def outer():\n    y = 10\n    def inner():\n        return y\n    return inner\n'
    table = symtable.symtable(code, '<test>', 'exec')
    outer = _find_child_s5(table, 'outer')
    inner = _find_child_s5(outer, 'inner')
    first = inner.get_frees()
    second = inner.get_frees()
    assert isinstance(first, tuple)
    assert first == second
    assert first == ('y',)

def test_get_frees_global_not_free_s5_6():
    """Globals are not free variables."""
    code = 'g = 1\ndef f():\n    return g\n'
    table = symtable.symtable(code, '<test>', 'exec')
    func = _find_child_s5(table, 'f')
    assert func.get_frees() == ()
    assert 'g' in func.get_globals()

# === Segment 6 ===
import symtable

def _get_function_table(code, name):
    table = symtable.symtable(code, '<test>', 'exec')
    for child in table.get_children():
        if child.get_name() == name:
            return child
    raise AssertionError('function table not found: ' + name)

def test_get_parameters_returns_parameters_and_caches_s6_1():
    code = 'def f(a, b, c=1, *args, **kwargs):\n    pass\n'
    func = _get_function_table(code, 'f')
    assert isinstance(func, symtable.Function)
    params = func.get_parameters()
    assert params == ('a', 'b', 'c', 'args', 'kwargs')
    params2 = func.get_parameters()
    assert params2 == ('a', 'b', 'c', 'args', 'kwargs')
    assert params2 is params

def test_get_parameters_no_parameters_s6_2():
    code = 'def f():\n    pass\n'
    func = _get_function_table(code, 'f')
    assert isinstance(func, symtable.Function)
    params = func.get_parameters()
    assert params == ()
    assert func.get_parameters() == ()
    assert func.get_parameters() is params

def test_get_parameters_positional_only_and_keyword_only_s6_3():
    code = 'def f(a, b, /, c, *, d, e=2):\n    pass\n'
    func = _get_function_table(code, 'f')
    assert isinstance(func, symtable.Function)
    params = func.get_parameters()
    assert params == ('a', 'b', 'c', 'd', 'e')
    assert func.get_parameters() is params

def test_get_parameters_does_not_include_locals_s6_4():
    code = 'def f(x):\n    y = x + 1\n    return y\n'
    func = _get_function_table(code, 'f')
    assert isinstance(func, symtable.Function)
    params = func.get_parameters()
    assert params == ('x',)
    assert 'y' not in params
    assert func.get_parameters() is params

# === Segment 7 ===
import symtable

def test_get_nonlocals_caches_and_returns_nonlocals_s7_1():
    code = '\ndef outer():\n    x = 1\n    def inner():\n        nonlocal x\n        x = 2\n    return inner\n'
    st = symtable.symtable(code, '<test>', 'exec')
    outer = st.get_children()[0]
    inner = outer.get_children()[0]
    first = inner.get_nonlocals()
    assert first == ('x',)
    second = inner.get_nonlocals()
    assert second == ('x',)
    assert second is first

def test_get_nonlocals_empty_when_no_nonlocals_s7_2():
    code = '\ndef outer():\n    x = 1\n    def inner():\n        return x\n    return inner\n'
    st = symtable.symtable(code, '<test>', 'exec')
    outer = st.get_children()[0]
    inner = outer.get_children()[0]
    first = inner.get_nonlocals()
    assert first == ()
    second = inner.get_nonlocals()
    assert second == ()
    assert second is first

# === Segment 8 ===
import symtable

def test_symbol_repr_contains_name_scope_and_flags_s8_1():
    source = 'x = 1\n'
    table = symtable.symtable(source, '<test>', 'exec')
    symbols = table.get_symbols()
    assert symbols, 'expected at least one symbol in the module table'
    sym = None
    for s in symbols:
        if s.get_name() == 'x':
            sym = s
            break
    assert sym is not None, "expected to find symbol 'x'"
    text = repr(sym)
    assert text.startswith('<symbol ')
    assert text.endswith('>')
    assert "'x'" in text
    inner = text[len('<symbol '):-1]
    name_part, rest = inner.split(': ', 1)
    assert name_part == "'x'"
    assert ', ' in rest
    scope_str, flags_str = rest.split(', ', 1)
    assert scope_str
    assert flags_str
    assert repr(sym) == text

def test_symbol_repr_for_parameter_symbol_s8_2():
    source = 'def f(a):\n    return a\n'
    table = symtable.symtable(source, '<test>', 'exec')
    func = None
    for child in table.get_children():
        if child.get_name() == 'f':
            func = child
            break
    assert func is not None
    param = None
    for s in func.get_symbols():
        if s.get_name() == 'a':
            param = s
            break
    assert param is not None
    text = repr(param)
    assert text.startswith('<symbol ')
    assert text.endswith('>')
    assert "'a'" in text
    inner = text[len('<symbol '):-1]
    name_part, rest = inner.split(': ', 1)
    assert name_part == "'a'"
    assert ', ' in rest
    scope_str, flags_str = rest.split(', ', 1)
    assert scope_str
    assert flags_str
    assert repr(param) == text

# === Segment 9 ===
import symtable

def test_get_lineno_returns_table_lineno_s9_1():
    code = 'x = 1\ny = 2\n'
    table = symtable.symtable(code, '<test>', 'exec')
    assert table.get_lineno() == 0

def test_get_lineno_function_s9_2():
    code = 'def f():\n    return 1\n'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.get_children()[0]
    assert func_table.get_lineno() == 1

def test_get_lineno_class_s9_3():
    code = 'class C:\n    x = 1\n'
    table = symtable.symtable(code, '<test>', 'exec')
    class_table = table.get_children()[0]
    assert class_table.get_lineno() == 1

def test_get_lineno_nested_s9_4():
    code = 'def outer():\n    def inner():\n        pass\n    return inner\n'
    table = symtable.symtable(code, '<test>', 'exec')
    outer_table = table.get_children()[0]
    inner_table = outer_table.get_children()[0]
    assert outer_table.get_lineno() == 1
    assert inner_table.get_lineno() == 2

# === Segment 10 ===
import symtable
import _symtable

def test_is_optimized_function_returns_true_s10_1():
    code = 'def f():\n    x = 1\n    return x\n'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.get_children()[0]
    assert func_table.get_type() == 'function'
    assert func_table.is_optimized() is True

def test_is_optimized_module_returns_false_s10_2():
    code = 'x = 1\n'
    table = symtable.symtable(code, '<test>', 'exec')
    assert table.get_type() == 'module'
    assert table.is_optimized() is False

def test_is_optimized_class_returns_false_s10_3():
    code = 'class C:\n    x = 1\n'
    table = symtable.symtable(code, '<test>', 'exec')
    class_table = table.get_children()[0]
    assert class_table.get_type() == 'class'
    assert class_table.is_optimized() is False

def test_is_optimized_returns_bool_type_s10_4():
    code = 'def f():\n    pass\n'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.get_children()[0]
    result = func_table.is_optimized()
    assert isinstance(result, bool)
    assert result is True

def test_is_optimized_direct_raw_table_type_function_s10_5():
    code = 'def f():\n    y = 2\n'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.get_children()[0]
    assert func_table._table.type == _symtable.TYPE_FUNCTION
    assert func_table.is_optimized() is True

def test_is_optimized_direct_raw_table_type_module_s10_6():
    code = 'z = 3\n'
    table = symtable.symtable(code, '<test>', 'exec')
    assert table._table.type == _symtable.TYPE_MODULE
    assert table.is_optimized() is False

# === Segment 11 ===
import _symtable
from symtable import Symbol

def test_is_referenced_true_when_use_flag_set_s11_1():
    symbol = Symbol('x', _symtable.USE)
    assert symbol.is_referenced() is True

def test_is_referenced_false_when_use_flag_not_set_s11_2():
    symbol = Symbol('x', 0)
    assert symbol.is_referenced() is False

def test_is_referenced_ignores_other_flags_s11_3():
    symbol = Symbol('x', _symtable.DEF_LOCAL | _symtable.DEF_PARAM)
    assert symbol.is_referenced() is False

def test_is_referenced_true_with_other_flags_s11_4():
    symbol = Symbol('x', _symtable.USE | _symtable.DEF_LOCAL)
    assert symbol.is_referenced() is True

# === Segment 12 ===
import symtable

def test_symbol_is_parameter_true_s12_1():
    code = 'def f(x): pass'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.get_children()[0]
    symbol = func_table.lookup('x')
    assert symbol.is_parameter() is True

def test_symbol_is_parameter_false_s12_2():
    code = 'def f():\n    y = 1'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.get_children()[0]
    symbol = func_table.lookup('y')
    assert symbol.is_parameter() is False

def test_symbol_is_parameter_false_global_s12_3():
    code = 'z = 1'
    table = symtable.symtable(code, '<test>', 'exec')
    symbol = table.lookup('z')
    assert symbol.is_parameter() is False

# === Segment 13 ===
import pytest
from symtable import Symbol
from _symtable import GLOBAL_IMPLICIT, GLOBAL_EXPLICIT, DEF_BOUND, SCOPE_OFF, SCOPE_MASK

def _make_symbol(scope, flags=0, module_scope=False):
    encoded = scope << SCOPE_OFF & SCOPE_MASK << SCOPE_OFF
    encoded |= flags
    return Symbol('x', encoded, module_scope=module_scope)

def test_is_global_implicit_scope_s13_1():
    sym = _make_symbol(GLOBAL_IMPLICIT)
    assert sym.is_global() is True

def test_is_global_explicit_scope_s13_2():
    sym = _make_symbol(GLOBAL_EXPLICIT)
    assert sym.is_global() is True

def test_is_global_module_scope_with_def_bound_s13_3():
    sym = _make_symbol(0, flags=DEF_BOUND, module_scope=True)
    assert sym.is_global() is True

def test_is_global_module_scope_without_def_bound_s13_4():
    sym = _make_symbol(0, flags=0, module_scope=True)
    assert sym.is_global() is False

def test_is_global_non_module_scope_with_def_bound_s13_5():
    sym = _make_symbol(0, flags=DEF_BOUND, module_scope=False)
    assert sym.is_global() is False

def test_is_global_plain_local_s13_6():
    sym = _make_symbol(0, flags=0, module_scope=False)
    assert sym.is_global() is False

# === Segment 14 ===
import _symtable
from _symtable import DEF_NONLOCAL
from symtable import Symbol

def test_is_nonlocal_true_when_flag_set_s14_1():
    sym = Symbol('x', DEF_NONLOCAL)
    assert sym.is_nonlocal() is True

def test_is_nonlocal_false_when_flag_not_set_s14_2():
    sym = Symbol('x', 0)
    assert sym.is_nonlocal() is False

def test_is_nonlocal_ignores_other_flags_s14_3():
    sym = Symbol('x', _symtable.DEF_LOCAL | _symtable.DEF_GLOBAL)
    assert sym.is_nonlocal() is False

def test_is_nonlocal_with_combined_flags_s14_4():
    sym = Symbol('x', DEF_NONLOCAL | _symtable.DEF_LOCAL)
    assert sym.is_nonlocal() is True

# === Segment 15 ===
import pytest
from symtable import Symbol, GLOBAL_EXPLICIT, GLOBAL_IMPLICIT, LOCAL, SCOPE_OFF, SCOPE_MASK

def test_is_declared_global_true_s15_1():
    flags = GLOBAL_EXPLICIT << SCOPE_OFF
    sym = Symbol('x', flags)
    assert sym.is_declared_global() is True

def test_is_declared_global_false_for_implicit_global_s15_2():
    flags = GLOBAL_IMPLICIT << SCOPE_OFF
    sym = Symbol('x', flags)
    assert sym.is_declared_global() is False

def test_is_declared_global_false_for_local_s15_3():
    flags = LOCAL << SCOPE_OFF
    sym = Symbol('x', flags)
    assert sym.is_declared_global() is False

def test_is_declared_global_false_for_zero_flags_s15_4():
    sym = Symbol('x', 0)
    assert sym.is_declared_global() is False

def test_is_declared_global_returns_bool_type_s15_5():
    flags = GLOBAL_EXPLICIT << SCOPE_OFF
    sym = Symbol('x', flags)
    result = sym.is_declared_global()
    assert type(result) is bool
    assert result is True

# === Segment 16 ===
import _symtable
from _symtable import USE, DEF_GLOBAL, DEF_NONLOCAL, DEF_LOCAL, DEF_PARAM, DEF_FREE, DEF_FREE_CLASS, DEF_IMPORT, DEF_BOUND, DEF_ANNOT, SCOPE_OFF, SCOPE_MASK, LOCAL, GLOBAL_IMPLICIT, GLOBAL_EXPLICIT, FREE, CELL
from symtable import Symbol

def test_is_local_scope_local_s16_1():
    flags = LOCAL << SCOPE_OFF
    sym = Symbol('x', flags)
    assert sym.is_local() is True

def test_is_local_scope_cell_s16_2():
    flags = CELL << SCOPE_OFF
    sym = Symbol('x', flags)
    assert sym.is_local() is True

def test_is_local_scope_global_implicit_s16_3():
    flags = GLOBAL_IMPLICIT << SCOPE_OFF
    sym = Symbol('x', flags)
    assert sym.is_local() is False

def test_is_local_scope_global_explicit_s16_4():
    flags = GLOBAL_EXPLICIT << SCOPE_OFF
    sym = Symbol('x', flags)
    assert sym.is_local() is False

def test_is_local_scope_free_s16_5():
    flags = FREE << SCOPE_OFF
    sym = Symbol('x', flags)
    assert sym.is_local() is False

def test_is_local_module_scope_with_def_bound_s16_6():
    flags = GLOBAL_IMPLICIT << SCOPE_OFF | DEF_BOUND
    sym = Symbol('x', flags, module_scope=True)
    assert sym.is_local() is True

def test_is_local_module_scope_without_def_bound_s16_7():
    flags = GLOBAL_IMPLICIT << SCOPE_OFF
    sym = Symbol('x', flags, module_scope=True)
    assert sym.is_local() is False

def test_is_local_module_scope_with_def_local_s16_8():
    flags = GLOBAL_IMPLICIT << SCOPE_OFF | DEF_LOCAL
    sym = Symbol('x', flags, module_scope=True)
    assert sym.is_local() is True

def test_is_local_module_scope_with_def_param_s16_9():
    flags = GLOBAL_IMPLICIT << SCOPE_OFF | DEF_PARAM
    sym = Symbol('x', flags, module_scope=True)
    assert sym.is_local() is True

def test_is_local_module_scope_with_def_import_s16_10():
    flags = GLOBAL_IMPLICIT << SCOPE_OFF | DEF_IMPORT
    sym = Symbol('x', flags, module_scope=True)
    assert sym.is_local() is True

def test_is_local_module_scope_with_def_annot_s16_11():
    flags = GLOBAL_IMPLICIT << SCOPE_OFF | DEF_ANNOT
    sym = Symbol('x', flags, module_scope=True)
    assert sym.is_local() is False

def test_is_local_module_scope_with_def_global_s16_12():
    flags = GLOBAL_IMPLICIT << SCOPE_OFF | DEF_GLOBAL
    sym = Symbol('x', flags, module_scope=True)
    assert sym.is_local() is False

def test_is_local_module_scope_with_def_nonlocal_s16_13():
    flags = GLOBAL_IMPLICIT << SCOPE_OFF | DEF_NONLOCAL
    sym = Symbol('x', flags, module_scope=True)
    assert sym.is_local() is False

def test_is_local_module_scope_with_def_free_s16_14():
    flags = GLOBAL_IMPLICIT << SCOPE_OFF | DEF_FREE
    sym = Symbol('x', flags, module_scope=True)
    assert sym.is_local() is False

def test_is_local_module_scope_with_def_free_class_s16_15():
    flags = GLOBAL_IMPLICIT << SCOPE_OFF | DEF_FREE_CLASS
    sym = Symbol('x', flags, module_scope=True)
    assert sym.is_local() is False

def test_is_local_module_scope_with_use_s16_16():
    flags = GLOBAL_IMPLICIT << SCOPE_OFF | USE
    sym = Symbol('x', flags, module_scope=True)
    assert sym.is_local() is False

# === Segment 17 ===
import symtable

def test_symbol_is_annotated_true_s17_1():
    code = 'x: int = 1\n'
    table = symtable.symtable(code, '<test>', 'exec')
    symbol = table.lookup('x')
    assert symbol.is_annotated() is True

def test_symbol_is_annotated_false_s17_2():
    code = 'x = 1\n'
    table = symtable.symtable(code, '<test>', 'exec')
    symbol = table.lookup('x')
    assert symbol.is_annotated() is False

def test_symbol_is_annotated_annotation_only_s17_3():
    code = 'x: int\n'
    table = symtable.symtable(code, '<test>', 'exec')
    symbol = table.lookup('x')
    assert symbol.is_annotated() is True

def test_symbol_is_annotated_function_parameter_s17_4():
    code = 'def f(x: int):\n    pass\n'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.lookup('f').get_namespace()
    symbol = func_table.lookup('x')
    assert symbol.is_annotated() is False

def test_symbol_is_annotated_function_parameter_no_annotation_s17_5():
    code = 'def f(x):\n    pass\n'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.lookup('f').get_namespace()
    symbol = func_table.lookup('x')
    assert symbol.is_annotated() is False

def test_symbol_is_annotated_class_attribute_s17_6():
    code = 'class C:\n    x: int = 1\n'
    table = symtable.symtable(code, '<test>', 'exec')
    class_table = table.lookup('C').get_namespace()
    symbol = class_table.lookup('x')
    assert symbol.is_annotated() is True

def test_symbol_is_annotated_class_attribute_no_annotation_s17_7():
    code = 'class C:\n    x = 1\n'
    table = symtable.symtable(code, '<test>', 'exec')
    class_table = table.lookup('C').get_namespace()
    symbol = class_table.lookup('x')
    assert symbol.is_annotated() is False

# === Segment 18 ===
import symtable

def test_symbol_is_free_true_s18_1():
    code = 'def outer():\n    x = 1\n    def inner():\n        return x\n    return inner\n'
    st = symtable.symtable(code, '<test>', 'exec')
    outer = st.lookup('outer').get_namespace()
    inner = outer.lookup('inner').get_namespace()
    x = inner.lookup('x')
    assert x.is_free() is True

def test_symbol_is_free_false_local_s18_2():
    code = 'def f():\n    y = 2\n    return y\n'
    st = symtable.symtable(code, '<test>', 'exec')
    f = st.lookup('f').get_namespace()
    y = f.lookup('y')
    assert y.is_free() is False

def test_symbol_is_free_false_global_s18_3():
    code = 'z = 3\ndef f():\n    return z\n'
    st = symtable.symtable(code, '<test>', 'exec')
    f = st.lookup('f').get_namespace()
    z = f.lookup('z')
    assert z.is_free() is False

def test_symbol_is_free_false_parameter_s18_4():
    code = 'def f(a):\n    return a\n'
    st = symtable.symtable(code, '<test>', 'exec')
    f = st.lookup('f').get_namespace()
    a = f.lookup('a')
    assert a.is_free() is False

# === Segment 19 ===
import symtable

def test_symbol_is_imported_true_s19_1():
    code = 'import os\n'
    table = symtable.symtable(code, '<test>', 'exec')
    symbol = table.lookup('os')
    assert symbol.is_imported() is True

def test_symbol_is_imported_false_s19_2():
    code = 'x = 1\n'
    table = symtable.symtable(code, '<test>', 'exec')
    symbol = table.lookup('x')
    assert symbol.is_imported() is False

def test_symbol_is_imported_from_import_s19_3():
    code = 'from os import path\n'
    table = symtable.symtable(code, '<test>', 'exec')
    symbol = table.lookup('path')
    assert symbol.is_imported() is True

def test_symbol_is_imported_import_as_s19_4():
    code = 'import os as operating_system\n'
    table = symtable.symtable(code, '<test>', 'exec')
    symbol = table.lookup('operating_system')
    assert symbol.is_imported() is True

def test_symbol_is_imported_inside_function_s19_5():
    code = 'def f():\n    import sys\n    return sys\n'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.get_children()[0]
    symbol = func_table.lookup('sys')
    assert symbol.is_imported() is True

def test_symbol_is_imported_inside_class_s19_6():
    code = 'class C:\n    import math\n'
    table = symtable.symtable(code, '<test>', 'exec')
    class_table = table.get_children()[0]
    symbol = class_table.lookup('math')
    assert symbol.is_imported() is True

def test_symbol_is_imported_parameter_false_s19_7():
    code = 'def f(a):\n    return a\n'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.get_children()[0]
    symbol = func_table.lookup('a')
    assert symbol.is_imported() is False

def test_symbol_is_imported_global_false_s19_8():
    code = 'def f():\n    global g\n    g = 1\n'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.get_children()[0]
    symbol = func_table.lookup('g')
    assert symbol.is_imported() is False

# === Segment 20 ===
import symtable

def test_symbol_is_assigned_true_for_local_assignment_s20_1():
    code = 'x = 1'
    table = symtable.symtable(code, '<test>', 'exec')
    symbol = table.lookup('x')
    assert symbol.is_assigned() is True

def test_symbol_is_assigned_false_for_parameter_s20_2():
    code = 'def f(a):\n    return a'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.get_children()[0]
    symbol = func_table.lookup('a')
    assert symbol.is_parameter() is True
    assert symbol.is_assigned() is False

def test_symbol_is_assigned_false_for_global_reference_s20_3():
    code = 'def f():\n    return g'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.get_children()[0]
    symbol = func_table.lookup('g')
    assert symbol.is_global() is True
    assert symbol.is_assigned() is False

def test_symbol_is_assigned_true_for_local_in_function_s20_4():
    code = 'def f():\n    y = 2\n    return y'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.get_children()[0]
    symbol = func_table.lookup('y')
    assert symbol.is_local() is True
    assert symbol.is_assigned() is True

def test_symbol_is_assigned_false_for_free_variable_s20_5():
    code = 'def outer():\n    z = 3\n    def inner():\n        return z\n    return inner\n'
    table = symtable.symtable(code, '<test>', 'exec')
    outer_table = table.get_children()[0]
    inner_table = outer_table.get_children()[0]
    symbol = inner_table.lookup('z')
    assert symbol.is_free() is True
    assert symbol.is_assigned() is False

def test_symbol_is_assigned_false_for_imported_name_s20_6():
    code = 'import os'
    table = symtable.symtable(code, '<test>', 'exec')
    symbol = table.lookup('os')
    assert symbol.is_imported() is True
    assert symbol.is_assigned() is False

def test_symbol_is_assigned_true_for_annotated_local_s20_7():
    code = 'def f():\n    x: int = 5\n    return x'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.get_children()[0]
    symbol = func_table.lookup('x')
    assert symbol.is_annotated() is True
    assert symbol.is_assigned() is True

def test_symbol_is_assigned_true_for_annotated_only_s20_8():
    code = 'def f():\n    x: int\n    return 0'
    table = symtable.symtable(code, '<test>', 'exec')
    func_table = table.get_children()[0]
    symbol = func_table.lookup('x')
    assert symbol.is_annotated() is True
    assert symbol.is_assigned() is True

# === Segment 21 ===
import pytest
from symtable import Symbol

def test_is_namespace_true_with_namespaces_s21_1():
    sym = Symbol('x', 0, namespaces=[object()])
    assert sym.is_namespace() is True

def test_is_namespace_false_without_namespaces_s21_2():
    sym = Symbol('x', 0)
    assert sym.is_namespace() is False

def test_is_namespace_false_with_empty_namespaces_s21_3():
    sym = Symbol('x', 0, namespaces=[])
    assert sym.is_namespace() is False

def test_is_namespace_true_with_multiple_namespaces_s21_4():
    sym = Symbol('x', 0, namespaces=[object(), object()])
    assert sym.is_namespace() is True

def test_is_namespace_returns_bool_not_namespaces_s21_5():
    sym = Symbol('x', 0, namespaces=[1, 2, 3])
    result = sym.is_namespace()
    assert result is True
    assert isinstance(result, bool)

# === Segment 22 ===
import symtable

def test_get_namespaces_returns_bound_namespaces_s22_1():
    code = '\ndef outer():\n    x = 1\n    def inner():\n        return x\n    return inner\n'
    table = symtable.symtable(code, '<test>', 'exec')
    outer = table.lookup('outer')
    assert outer.is_namespace()
    namespaces = outer.get_namespaces()
    assert isinstance(namespaces, (list, tuple))
    assert len(namespaces) >= 1
    for ns in namespaces:
        assert isinstance(ns, symtable.SymbolTable)
    assert any((ns.get_name() == 'outer' for ns in namespaces))

def test_get_namespaces_empty_for_plain_symbol_s22_2():
    code = 'a = 1\n'
    table = symtable.symtable(code, '<test>', 'exec')
    sym = table.lookup('a')
    assert not sym.is_namespace()
    assert sym.get_namespaces() == ()

def test_get_namespaces_returns_same_object_s22_3():
    code = 'def f():\n    pass\n'
    table = symtable.symtable(code, '<test>', 'exec')
    sym = table.lookup('f')
    first = sym.get_namespaces()
    second = sym.get_namespaces()
    assert first == second
    assert first is second

def test_get_namespaces_multiple_bindings_s22_4():
    code = '\ndef f():\n    pass\n\ndef g():\n    pass\n\nf = g\n'
    table = symtable.symtable(code, '<test>', 'exec')
    sym = table.lookup('f')
    namespaces = sym.get_namespaces()
    assert isinstance(namespaces, (list, tuple))
    assert len(namespaces) >= 1
    assert all((isinstance(ns, symtable.SymbolTable) for ns in namespaces))

# === Segment 23 ===
import symtable
import pytest

def _get_class_table(code, class_name):
    st = symtable.symtable(code, '<test>', 'exec')
    sym = st.lookup(class_name)
    return sym.get_namespace()

def test_get_methods_basic_s23_1():
    code = '\nclass A:\n    def method1(self):\n        pass\n    def method2(self):\n        pass\n    x = 1\n'
    cls = _get_class_table(code, 'A')
    methods = cls.get_methods()
    assert methods == ('method1', 'method2')
    assert cls.get_methods() is methods

def test_get_methods_genexpr_skipped_s23_2():
    code = '\nclass A:\n    def method(self):\n        pass\n    genexpr = (x for x in [1, 2, 3])\n'
    cls = _get_class_table(code, 'A')
    methods = cls.get_methods()
    assert 'method' in methods
    assert 'genexpr' not in methods

def test_get_methods_type_parameters_s23_3():
    code = '\nclass A:\n    def method[T](self, x: T) -> T:\n        return x\n'
    cls = _get_class_table(code, 'A')
    methods = cls.get_methods()
    assert 'method' in methods

def test_get_methods_empty_class_s23_4():
    code = '\nclass A:\n    pass\n'
    cls = _get_class_table(code, 'A')
    methods = cls.get_methods()
    assert methods == ()

def test_get_methods_nested_class_s23_5():
    code = '\nclass A:\n    class B:\n        def inner(self):\n            pass\n    def outer(self):\n        pass\n'
    cls = _get_class_table(code, 'A')
    methods = cls.get_methods()
    assert 'outer' in methods
    assert 'B' not in methods

def test_get_methods_nonlocal_symbols_s23_6():
    code = '\ndef f():\n    x = 1\n    class A:\n        def method(self):\n            return x\n    return A\n'
    st = symtable.symtable(code, '<test>', 'exec')
    f = st.lookup('f').get_namespace()
    cls = f.lookup('A').get_namespace()
    methods = cls.get_methods()
    assert methods == ('method',)

def test_get_methods_global_symbols_s23_7():
    code = '\nclass A:\n    def method(self):\n        global g\n        g = 1\n'
    cls = _get_class_table(code, 'A')
    methods = cls.get_methods()
    assert methods == ('method',)

def test_get_methods_async_s23_8():
    code = '\nclass A:\n    async def amethod(self):\n        pass\n    def method(self):\n        pass\n'
    cls = _get_class_table(code, 'A')
    methods = cls.get_methods()
    assert 'amethod' in methods
    assert 'method' in methods

def test_get_methods_lambda_not_included_s23_9():
    code = '\nclass A:\n    f = lambda self: None\n    def method(self):\n        pass\n'
    cls = _get_class_table(code, 'A')
    methods = cls.get_methods()
    assert 'method' in methods
    assert 'f' not in methods

def test_get_methods_type_parameters_multiple_s23_10():
    code = '\nclass A:\n    def method[T, U](self, x: T, y: U) -> T:\n        return x\n'
    cls = _get_class_table(code, 'A')
    methods = cls.get_methods()
    assert 'method' in methods

def test_get_methods_type_parameters_generic_genexpr_s23_11():
    code = '\nclass A:\n    type genexpr[genexpr] = (x for x in [])\n'
    cls = _get_class_table(code, 'A')
    methods = cls.get_methods()
    assert 'genexpr' not in methods

# === Segment 24 ===
import _symtable
import pytest
from symtable import SymbolTable, SymbolTableType

class _FakeRawTable:

    def __init__(self, type_value):
        self.type = type_value

def _make_table(type_value):
    return SymbolTable(_FakeRawTable(type_value), 'fake.py')

def test_get_type_annotation_s24_1():
    table = _make_table(_symtable.TYPE_ANNOTATION)
    assert table.get_type() == SymbolTableType.ANNOTATION

def test_get_type_type_alias_s24_2():
    table = _make_table(_symtable.TYPE_TYPE_ALIAS)
    assert table.get_type() == SymbolTableType.TYPE_ALIAS

def test_get_type_type_parameters_s24_3():
    table = _make_table(_symtable.TYPE_TYPE_PARAMETERS)
    assert table.get_type() == SymbolTableType.TYPE_PARAMETERS

def test_get_type_type_variable_s24_4():
    table = _make_table(_symtable.TYPE_TYPE_VARIABLE)
    assert table.get_type() == SymbolTableType.TYPE_VARIABLE

def test_get_type_unexpected_asserts_s24_5():
    table = _make_table(-999999)
    with pytest.raises(AssertionError) as excinfo:
        table.get_type()
    assert 'unexpected type' in str(excinfo.value)
    assert '-999999' in str(excinfo.value)
