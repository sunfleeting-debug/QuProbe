# === Segment 0 ===
import pytest
import symtable
from symtable import SymbolTableType, SymbolTable, Function, Class, Symbol

def test_symtable_accepts_bytes_source_s0_1():
    table = symtable.symtable(b'x = 1\n', '<bytes>', 'exec')
    assert table.get_type() == SymbolTableType.MODULE
    assert 'x' in table.get_identifiers()

def test_symtable_accepts_str_source_s0_2():
    table = symtable.symtable('y = 2\n', '<str>', 'exec')
    assert table.get_type() == SymbolTableType.MODULE
    assert 'y' in table.get_identifiers()

def test_symtable_eval_compile_type_s0_3():
    table = symtable.symtable('1 + 1', '<eval>', 'eval')
    assert table.get_type() == SymbolTableType.MODULE

def test_symtable_single_compile_type_s0_4():
    table = symtable.symtable('a = 1', '<single>', 'single')
    assert table.get_type() == SymbolTableType.MODULE

def test_symtable_invalid_compile_type_raises_s0_5():
    with pytest.raises(ValueError):
        symtable.symtable('x = 1', '<bad>', 'not-a-mode')

def test_symtable_syntax_error_raises_s0_6():
    with pytest.raises(SyntaxError):
        symtable.symtable('def f(:\n', '<bad>', 'exec')

def test_symtable_filename_preserved_in_repr_s0_7():
    table = symtable.symtable('x = 1', 'myfile.py', 'exec')
    assert 'myfile.py' in repr(table)

def test_symbol_table_type_is_str_enum_s0_8():
    assert isinstance(SymbolTableType.MODULE, str)
    assert SymbolTableType.MODULE == 'module'
    assert SymbolTableType.TYPE_ALIAS == 'type alias'
    assert SymbolTableType.TYPE_PARAMETERS == 'type parameters'
    assert SymbolTableType.TYPE_VARIABLE == 'type variable'

def test_symbol_table_type_membership_s0_9():
    values = {t.value for t in SymbolTableType}
    assert 'module' in values
    assert 'function' in values
    assert 'class' in values
    assert 'annotation' in values

def test_get_id_is_stable_and_int_s0_10():
    table = symtable.symtable('x = 1', '<t>', 'exec')
    assert isinstance(table.get_id(), int)
    assert table.get_id() == table.get_id()

def test_get_lineno_nonnegative_s0_11():
    table = symtable.symtable('\n\nx = 1\n', '<t>', 'exec')
    assert table.get_lineno() >= 0

def test_module_is_not_optimized_s0_12():
    table = symtable.symtable('x = 1', '<t>', 'exec')
    assert table.is_optimized() is False

def test_function_is_optimized_s0_13():
    table = symtable.symtable('def f():\n    pass\n', '<t>', 'exec')
    fn = table.lookup('f').get_namespace()
    assert fn.is_optimized() is True

def test_module_is_not_nested_s0_14():
    table = symtable.symtable('x = 1', '<t>', 'exec')
    assert table.is_nested() is False

def test_nested_function_is_nested_s0_15():
    table = symtable.symtable('def outer():\n    def inner():\n        pass\n', '<t>', 'exec')
    outer = table.lookup('outer').get_namespace()
    inner = outer.lookup('inner').get_namespace()
    assert inner.is_nested() is True

def test_has_children_true_for_module_with_function_s0_16():
    table = symtable.symtable('def f():\n    pass\n', '<t>', 'exec')
    assert table.has_children() is True

def test_has_children_false_for_empty_module_s0_17():
    table = symtable.symtable('', '<t>', 'exec')
    assert table.has_children() is False

def test_get_identifiers_returns_view_s0_18():
    table = symtable.symtable('x = 1\ny = 2\n', '<t>', 'exec')
    idents = table.get_identifiers()
    assert 'x' in idents
    assert 'y' in idents

def test_get_symbols_returns_symbol_instances_s0_19():
    table = symtable.symtable('x = 1\n', '<t>', 'exec')
    syms = table.get_symbols()
    assert all((isinstance(s, Symbol) for s in syms))
    assert {s.get_name() for s in syms} == {'x'}

def test_get_children_returns_symbol_tables_s0_20():
    table = symtable.symtable('def f():\n    pass\n', '<t>', 'exec')
    children = table.get_children()
    assert len(children) == 1
    assert isinstance(children[0], Function)

def test_lookup_missing_name_raises_keyerror_s0_21():
    table = symtable.symtable('x = 1', '<t>', 'exec')
    with pytest.raises(KeyError):
        table.lookup('does_not_exist')

def test_lookup_is_cached_s0_22():
    table = symtable.symtable('x = 1', '<t>', 'exec')
    assert table.lookup('x') is table.lookup('x')

def test_lookup_returns_symbol_with_correct_name_s0_23():
    table = symtable.symtable('x = 1', '<t>', 'exec')
    assert table.lookup('x').get_name() == 'x'

def test_factory_memoizes_same_table_s0_24():
    table = symtable.symtable('def f():\n    pass\n', '<t>', 'exec')
    a = table.get_children()[0]
    b = table.get_children()[0]
    assert a is b

def test_symbol_is_parameter_s0_25():
    table = symtable.symtable('def f(a, b):\n    pass\n', '<t>', 'exec')
    fn = table.lookup('f').get_namespace()
    assert fn.lookup('a').is_parameter() is True
    assert fn.lookup('b').is_parameter() is True

def test_symbol_is_assigned_s0_26():
    table = symtable.symtable('x = 1\n', '<t>', 'exec')
    assert table.lookup('x').is_assigned() is True

def test_symbol_is_referenced_s0_27():
    table = symtable.symtable('x = 1\nprint(x)\n', '<t>', 'exec')
    assert table.lookup('x').is_referenced() is True

def test_symbol_is_imported_s0_28():
    table = symtable.symtable('import os\n', '<t>', 'exec')
    assert table.lookup('os').is_imported() is True

def test_symbol_is_annotated_s0_29():
    table = symtable.symtable('x: int = 1\n', '<t>', 'exec')
    assert table.lookup('x').is_annotated() is True

def test_symbol_is_declared_global_s0_30():
    table = symtable.symtable('def f():\n    global g\n    g = 1\n', '<t>', 'exec')
    fn = table.lookup('f').get_namespace()
    assert fn.lookup('g').is_declared_global() is True

def test_symbol_is_nonlocal_s0_31():
    src = 'def outer():\n    x = 1\n    def inner():\n        nonlocal x\n        x = 2\n'
    table = symtable.symtable(src, '<t>', 'exec')
    outer = table.lookup('outer').get_namespace()
    inner = outer.lookup('inner').get_namespace()
    assert inner.lookup('x').is_nonlocal() is True

def test_symbol_is_free_in_nested_function_s0_32():
    src = 'def outer():\n    x = 1\n    def inner():\n        return x\n'
    table = symtable.symtable(src, '<t>', 'exec')
    outer = table.lookup('outer').get_namespace()
    inner = outer.lookup('inner').get_namespace()
    assert inner.lookup('x').is_free() is True

def test_symbol_is_local_in_function_s0_33():
    table = symtable.symtable('def f():\n    x = 1\n', '<t>', 'exec')
    fn = table.lookup('f').get_namespace()
    assert fn.lookup('x').is_local() is True

def test_symbol_is_global_in_function_s0_34():
    table = symtable.symtable('def f():\n    return undefined_global\n', '<t>', 'exec')
    fn = table.lookup('f').get_namespace()
    assert fn.lookup('undefined_global').is_global() is True

def test_module_scope_bound_symbol_is_global_and_local_s0_35():
    table = symtable.symtable('x = 1\n', '<t>', 'exec')
    sym = table.lookup('x')
    assert sym.is_global() is True
    assert sym.is_local() is True

def test_symbol_is_namespace_for_function_s0_36():
    table = symtable.symtable('def f():\n    pass\n', '<t>', 'exec')
    assert table.lookup('f').is_namespace() is True

def test_symbol_is_not_namespace_for_plain_var_s0_37():
    table = symtable.symtable('x = 1\n', '<t>', 'exec')
    assert table.lookup('x').is_namespace() is False

def test_get_namespace_raises_when_no_namespaces_s0_38():
    table = symtable.symtable('x = 1\n', '<t>', 'exec')
    with pytest.raises(ValueError):
        table.lookup('x').get_namespace()

def test_get_namespace_returns_single_namespace_s0_39():
    table = symtable.symtable('def f():\n    pass\n', '<t>', 'exec')
    ns = table.lookup('f').get_namespace()
    assert isinstance(ns, Function)
    assert ns.get_name() == 'f'

def test_get_namespaces_returns_list_s0_40():
    table = symtable.symtable('def f():\n    pass\n', '<t>', 'exec')
    nss = table.lookup('f').get_namespaces()
    assert isinstance(nss, list)
    assert len(nss) == 1

def test_function_get_parameters_s0_41():
    table = symtable.symtable('def f(a, b, c=1):\n    pass\n', '<t>', 'exec')
    fn = table.lookup('f').get_namespace()
    params = fn.get_parameters()
    assert set(params) == {'a', 'b', 'c'}

def test_function_get_locals_s0_42():
    table = symtable.symtable('def f():\n    x = 1\n    y = 2\n', '<t>', 'exec')
    fn = table.lookup('f').get_namespace()
    assert set(fn.get_locals()) == {'x', 'y'}

def test_function_get_globals_s0_43():
    table = symtable.symtable('def f():\n    return some_global\n', '<t>', 'exec')
    fn = table.lookup('f').get_namespace()
    assert 'some_global' in fn.get_globals()

def test_function_get_nonlocals_empty_when_none_s0_44():
    table = symtable.symtable('def f():\n    x = 1\n', '<t>', 'exec')
    fn = table.lookup('f').get_namespace()
    assert fn.get_nonlocals() == ()

def test_function_get_frees_empty_when_none_s0_45():
    table = symtable.symtable('def f():\n    x = 1\n', '<t>', 'exec')
    fn = table.lookup('f').get_namespace()
    assert fn.get_frees() == ()

def test_function_get_frees_nonempty_s0_46():
    src = 'def outer():\n    x = 1\n    def inner():\n        return x\n'
    table = symtable.symtable(src, '<t>', 'exec')
    outer = table.lookup('outer').get_namespace()
    inner = outer.lookup('inner').get_namespace()
    assert 'x' in inner.get_frees()

def test_function_accessors_are_cached_s0_47():
    table = symtable.symtable('def f(a):\n    x = 1\n', '<t>', 'exec')
    fn = table.lookup('f').get_namespace()
    assert fn.get_parameters() is fn.get_parameters()
    assert fn.get_locals() is fn.get_locals()
    assert fn.get_globals() is fn.get_globals()
    assert fn.get_nonlocals() is fn.get_nonlocals()
    assert fn.get_frees() is fn.get_frees()

def test_class_get_methods_s0_48():
    src = 'class C:\n    def m(self):\n        pass\n    def n(self):\n        pass\n'
    table = symtable.symtable(src, '<t>', 'exec')
    cls = table.lookup('C').get_namespace()
    assert isinstance(cls, Class)
    assert set(cls.get_methods()) == {'m', 'n'}

def test_class_get_methods_empty_s0_49():
    table = symtable.symtable('class C:\n    x = 1\n', '<t>', 'exec')
    cls = table.lookup('C').get_namespace()
    assert cls.get_methods() == ()

def test_class_get_methods_cached_s0_50():
    src = 'class C:\n    def m(self):\n        pass\n'
    table = symtable.symtable(src, '<t>', 'exec')
    cls = table.lookup('C').get_namespace()
    assert cls.get_methods() is cls.get_methods()

def test_repr_module_table_s0_51():
    table = symtable.symtable('x = 1', 'mod.py', 'exec')
    r = repr(table)
    assert 'SymbolTable' in r
    assert 'mod.py' in r

def test_repr_function_table_s0_52():
    table = symtable.symtable('def f():\n    pass\n', 'mod.py', 'exec')
    fn = table.lookup('f').get_namespace()
    r = repr(fn)
    assert 'Function' in r
    assert 'f' in r

def test_repr_class_table_s0_53():
    table = symtable.symtable('class C:\n    pass\n', 'mod.py', 'exec')
    cls = table.lookup('C').get_namespace()
    r = repr(cls)
    assert 'Class' in r
    assert 'C' in r

def test_repr_symbol_contains_name_s0_54():
    table = symtable.symtable('x = 1\n', '<t>', 'exec')
    r = repr(table.lookup('x'))
    assert 'x' in r
    assert 'symbol' in r

def test_annotation_scope_type_s0_55():
    src = 'x: int = 1\n'
    table = symtable.symtable(src, '<t>', 'exec')
    for child in table.get_children():
        assert child.get_type() in set(SymbolTableType)

def test_type_alias_scope_type_s0_56():
    src = 'type Alias = int\n'
    try:
        table = symtable.symtable(src, '<t>', 'exec')
    except SyntaxError:
        pytest.skip('type statement not supported')
    types = {child.get_type() for child in table.get_children()}
    assert types <= set(SymbolTableType)

def test_generic_function_type_parameters_s0_57():
    src = 'def f[T](x: T) -> T:\n    return x\n'
    try:
        table = symtable.symtable(src, '<t>', 'exec')
    except SyntaxError:
        pytest.skip('PEP 695 not supported')
    fn = table.lookup('f').get_namespace()
    assert fn.get_type() == SymbolTableType.TYPE_PARAMETERS

def test_factory_new_returns_function_for_function_table_s0_58():
    table = symtable.symtable('def f():\n    pass\n', '<t>', 'exec')
    child = table.get_children()[0]
    assert isinstance(child, Function)

def test_factory_new_returns_class_for_class_table_s0_59():
    table = symtable.symtable('class C:\n    pass\n', '<t>', 'exec')
    child = table.get_children()[0]
    assert isinstance(child, Class)

def test_factory_new_returns_symboltable_for_module_s0_60():
    table = symtable.symtable('x = 1\n', '<t>', 'exec')
    assert type(table) is SymbolTable

def test_symbol_default_namespaces_is_empty_tuple_s0_61():
    sym = Symbol('x', 0)
    assert sym.get_namespaces() == ()
    assert sym.is_namespace() is False

def test_symbol_module_scope_flag_affects_is_global_s0_62():
    sym = Symbol('x', symtable.DEF_BOUND, module_scope=True)
    assert sym.is_global() is True
    assert sym.is_local() is True

def test_symbol_module_scope_false_does_not_force_global_s0_63():
    sym = Symbol('x', symtable.DEF_BOUND, module_scope=False)
    assert sym.is_global() is False

def test_symbol_get_namespace_multiple_raises_s0_64():
    ns1 = object()
    ns2 = object()
    sym = Symbol('x', 0, namespaces=(ns1, ns2))
    with pytest.raises(ValueError):
        sym.get_namespace()

def test_symbol_get_namespace_single_returns_it_s0_65():
    ns = object()
    sym = Symbol('x', 0, namespaces=(ns,))
    assert sym.get_namespace() is ns

def test_symbol_namespaces_none_becomes_empty_s0_66():
    sym = Symbol('x', 0, namespaces=None)
    assert sym.get_namespaces() == ()

# === Segment 1 ===
import symtable
from symtable import SymbolTableType

def test_symbol_table_type_variable_branch_s1_1():
    src = 'def f[T](x: T) -> T:\n    return x\n'
    table = symtable.symtable(src, '<typevar>', 'exec')

    def walk(tbl):
        yield tbl
        for child in tbl.get_children():
            yield from walk(child)
    type_var_tables = [t for t in walk(table) if t.get_type() == SymbolTableType.TYPE_VARIABLE]
    if type_var_tables:
        for t in type_var_tables:
            assert isinstance(t.get_name(), str)
    else:
        for t in walk(table):
            assert isinstance(t.get_name(), str)

# === Segment 2 ===
import symtable
from symtable import symtable as symtable_func

def test_class_get_methods_with_type_parameters_scope_s2_1():
    src = 'class Bar:\n    def method(self):\n        return 1\n'
    st = symtable_func(src, 'test.py', 'exec')
    bar = st.lookup('Bar').get_namespace()
    methods = bar.get_methods()
    assert 'method' in methods

# === Segment 3 ===
import symtable
from symtable import SymbolTable, SymbolTableType
SRC = '\nx = 1\ny = x + 2\n\ndef foo(a, b=3):\n    c = a + b\n    return c\n\nclass Bar:\n    attr = 10\n    def method(self):\n        return self.attr\n'

def test_get_identifiers_iteration_covers_line_392_s3_1():
    table = symtable.symtable(SRC, 'test.py', 'exec')
    assert isinstance(table, SymbolTable)
    assert table.get_type() == SymbolTableType.MODULE
    idents = []
    for ident in table.get_identifiers():
        idents.append(ident)
    assert isinstance(idents, list)
    assert all((isinstance(i, str) for i in idents))
    assert {'x', 'y', 'foo', 'Bar'}.issubset(set(idents))

# === Segment 4 ===
import symtable
import pytest

def test_symtable_main_loop_with_args_s4_1(monkeypatch, capsys):
    """
    Execute the uncovered line in symtable's main():
        for filename in args or ['-']:
    by invoking symtable.main() with an explicit filename argument.
    """
    import symtable as symtable_module
    main = getattr(symtable_module, 'main', None)
    if main is None:
        pytest.skip('symtable.main is not available in this build')
    import tempfile
    import os
    src = 'x = 1\ny = x + 2\n'
    fd, path = tempfile.mkstemp(suffix='.py')
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(src)
        main([path])
        captured = capsys.readouterr()
        assert 'x' in captured.out
        assert 'y' in captured.out
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

def test_symtable_main_loop_without_args_s4_2(monkeypatch, capsys):
    """
    Execute the uncovered line with the fallback branch:
        for filename in args or ['-']:
    when args is empty, filename becomes '-', which reads from stdin.
    """
    import symtable as symtable_module
    main = getattr(symtable_module, 'main', None)
    if main is None:
        pytest.skip('symtable.main is not available in this build')
    import io
    monkeypatch.setattr('sys.stdin', io.StringIO('a = 1\nb = a + 1\n'))
    main([])
    captured = capsys.readouterr()
    assert 'a' in captured.out
    assert 'b' in captured.out

# === Segment 5 ===
import symtable
from symtable import SymbolTableType

def test_symbol_table_type_annotation_value_s5_1():
    assert SymbolTableType.ANNOTATION == 'annotation'
    assert SymbolTableType.ANNOTATION.value == 'annotation'
    assert isinstance(SymbolTableType.ANNOTATION, str)

def test_symbol_table_type_annotation_membership_s5_2():
    values = {t.value for t in SymbolTableType}
    assert 'annotation' in values
    assert SymbolTableType.ANNOTATION in set(SymbolTableType)

# === Segment 6 ===
import symtable
from symtable import SymbolTable, SymbolTableType

def test_unexpected_type_assertion_s6_1():
    st = symtable.symtable('x = 1', 'test.py', 'exec')
    original_type = st._table.type

    class FakeTable:
        type = 'unexpected'

    class FakeSymbolTable(SymbolTable):

        def __init__(self, table):
            self._table = table
    fake = FakeSymbolTable(FakeTable())
    try:
        fake.get_type()
    except AssertionError as exc:
        assert 'unexpected type' in str(exc)
    else:
        raise AssertionError('Expected AssertionError was not raised')

# === Segment 7 ===
import symtable
from symtable import SymbolTableType, symtable as symtable_func

def test_class_get_methods_with_type_parameters_scope_s7_1():
    src = 'class Bar:\n    def method[T](self, x: T) -> T:\n        return x\n'
    st = symtable_func(src, 'test.py', 'exec')
    bar = st.lookup('Bar').get_namespace()
    assert bar.get_type() == SymbolTableType.CLASS
    methods = bar.get_methods()
    assert 'method' in methods

# === Segment 8 ===
import importlib

def test_symtable_import_sys_line_413_s8_1():
    mod = importlib.import_module('symtable')
    assert hasattr(mod, 'symtable')
