# === Segment 0 ===
import pytest
import symtable
from symtable import SymbolTable, Function, Class, Symbol, SymbolTableType, symtable as symtable_func

def test_symtable_module_returns_symboltable_s0_1():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert isinstance(st, SymbolTable)
    assert st.get_type() == SymbolTableType.MODULE

def test_symtable_filename_recorded_s0_2():
    st = symtable_func('x = 1', 'myfile.py', 'exec')
    assert st._filename == 'myfile.py'

def test_symtable_top_name_s0_3():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.get_name() == 'top'

def test_symtable_eval_mode_s0_4():
    st = symtable_func('1 + 1', '<eval>', 'eval')
    assert st.get_type() == SymbolTableType.MODULE

def test_symtable_single_mode_s0_5():
    st = symtable_func('x = 1', '<single>', 'single')
    assert st.get_type() == SymbolTableType.MODULE

def test_symtable_syntax_error_s0_6():
    with pytest.raises(SyntaxError):
        symtable_func('def f(:', 'test.py', 'exec')

def test_factory_returns_function_for_function_table_s0_7():
    st = symtable_func('def f(): pass', 'test.py', 'exec')
    child = st.get_children()[0]
    assert isinstance(child, Function)

def test_factory_returns_class_for_class_table_s0_8():
    st = symtable_func('class C: pass', 'test.py', 'exec')
    child = st.get_children()[0]
    assert isinstance(child, Class)

def test_factory_memoizes_same_table_s0_9():
    st = symtable_func('def f(): pass', 'test.py', 'exec')
    c1 = st.get_children()[0]
    c2 = st.get_children()[0]
    assert c1 is c2

def test_symbol_table_type_values_s0_10():
    assert SymbolTableType.MODULE == 'module'
    assert SymbolTableType.FUNCTION == 'function'
    assert SymbolTableType.CLASS == 'class'
    assert SymbolTableType.ANNOTATION == 'annotation'
    assert SymbolTableType.TYPE_ALIAS == 'type alias'
    assert SymbolTableType.TYPE_PARAMETERS == 'type parameters'
    assert SymbolTableType.TYPE_VARIABLE == 'type variable'

def test_symboltable_repr_module_s0_11():
    st = symtable_func('x = 1', 'test.py', 'exec')
    r = repr(st)
    assert 'SymbolTable for module test.py' in r

def test_symboltable_repr_function_s0_12():
    st = symtable_func('def f(): pass', 'test.py', 'exec')
    child = st.get_children()[0]
    r = repr(child)
    assert 'Function SymbolTable for f in test.py' in r

def test_symboltable_repr_class_s0_13():
    st = symtable_func('class C: pass', 'test.py', 'exec')
    child = st.get_children()[0]
    r = repr(child)
    assert 'Class SymbolTable for C in test.py' in r

def test_symboltable_get_type_module_s0_14():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.get_type() == SymbolTableType.MODULE

def test_symboltable_get_type_function_s0_15():
    st = symtable_func('def f(): pass', 'test.py', 'exec')
    assert st.get_children()[0].get_type() == SymbolTableType.FUNCTION

def test_symboltable_get_type_class_s0_16():
    st = symtable_func('class C: pass', 'test.py', 'exec')
    assert st.get_children()[0].get_type() == SymbolTableType.CLASS

def test_symboltable_get_id_returns_int_s0_17():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert isinstance(st.get_id(), int)

def test_symboltable_get_name_top_s0_18():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.get_name() == 'top'

def test_symboltable_get_name_function_s0_19():
    st = symtable_func('def foo(): pass', 'test.py', 'exec')
    assert st.get_children()[0].get_name() == 'foo'

def test_symboltable_get_lineno_s0_20():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.get_lineno() == 0

def test_symboltable_get_lineno_function_s0_21():
    st = symtable_func('\n\ndef f(): pass', 'test.py', 'exec')
    assert st.get_children()[0].get_lineno() == 3

def test_symboltable_is_optimized_module_false_s0_22():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.is_optimized() is False

def test_symboltable_is_optimized_function_true_s0_23():
    st = symtable_func('def f(): pass', 'test.py', 'exec')
    assert st.get_children()[0].is_optimized() is True

def test_symboltable_is_nested_false_s0_24():
    st = symtable_func('def f(): pass', 'test.py', 'exec')
    assert st.get_children()[0].is_nested() is False

def test_symboltable_is_nested_true_s0_25():
    st = symtable_func('def f():\n    def g(): pass', 'test.py', 'exec')
    inner = st.get_children()[0].get_children()[0]
    assert inner.is_nested() is True

def test_symboltable_has_children_false_s0_26():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.has_children() is False

def test_symboltable_has_children_true_s0_27():
    st = symtable_func('def f(): pass', 'test.py', 'exec')
    assert st.has_children() is True

def test_symboltable_get_identifiers_s0_28():
    st = symtable_func('x = 1\ny = 2', 'test.py', 'exec')
    idents = set(st.get_identifiers())
    assert 'x' in idents
    assert 'y' in idents

def test_symboltable_lookup_returns_symbol_s0_29():
    st = symtable_func('x = 1', 'test.py', 'exec')
    sym = st.lookup('x')
    assert isinstance(sym, Symbol)
    assert sym.get_name() == 'x'

def test_symboltable_lookup_missing_raises_keyerror_s0_30():
    st = symtable_func('x = 1', 'test.py', 'exec')
    with pytest.raises(KeyError):
        st.lookup('nonexistent')

def test_symboltable_lookup_caches_s0_31():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.lookup('x') is st.lookup('x')

def test_symboltable_get_symbols_s0_32():
    st = symtable_func('x = 1\ny = 2', 'test.py', 'exec')
    syms = st.get_symbols()
    names = {s.get_name() for s in syms}
    assert names == {'x', 'y'}

def test_symboltable_get_children_empty_s0_33():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.get_children() == []

def test_symboltable_get_children_function_s0_34():
    st = symtable_func('def f(): pass', 'test.py', 'exec')
    children = st.get_children()
    assert len(children) == 1
    assert children[0].get_name() == 'f'

def test_symboltable_lookup_namespace_s0_35():
    st = symtable_func('def f(): pass', 'test.py', 'exec')
    sym = st.lookup('f')
    assert sym.is_namespace() is True
    assert len(sym.get_namespaces()) == 1

def test_function_get_parameters_s0_36():
    st = symtable_func('def f(a, b): pass', 'test.py', 'exec')
    fn = st.get_children()[0]
    assert set(fn.get_parameters()) == {'a', 'b'}

def test_function_get_parameters_empty_s0_37():
    st = symtable_func('def f(): pass', 'test.py', 'exec')
    fn = st.get_children()[0]
    assert fn.get_parameters() == ()

def test_function_get_locals_s0_38():
    st = symtable_func('def f():\n    x = 1\n    return x', 'test.py', 'exec')
    fn = st.get_children()[0]
    assert 'x' in fn.get_locals()

def test_function_get_globals_s0_39():
    st = symtable_func('def f():\n    return g', 'test.py', 'exec')
    fn = st.get_children()[0]
    assert 'g' in fn.get_globals()

def test_function_get_nonlocals_s0_40():
    src = 'def outer():\n    x = 1\n    def inner():\n        nonlocal x\n        x = 2\n    return inner\n'
    st = symtable_func(src, 'test.py', 'exec')
    inner = st.get_children()[0].get_children()[0]
    assert 'x' in inner.get_nonlocals()

def test_function_get_frees_s0_41():
    src = 'def outer():\n    x = 1\n    def inner():\n        return x\n    return inner\n'
    st = symtable_func(src, 'test.py', 'exec')
    inner = st.get_children()[0].get_children()[0]
    assert 'x' in inner.get_frees()

def test_function_get_frees_empty_s0_42():
    st = symtable_func('def f(): pass', 'test.py', 'exec')
    fn = st.get_children()[0]
    assert fn.get_frees() == ()

def test_class_get_methods_s0_43():
    src = 'class C:\n    def m(self): pass\n    def n(self): pass\n'
    st = symtable_func(src, 'test.py', 'exec')
    cls = st.get_children()[0]
    methods = set(cls.get_methods())
    assert methods == {'m', 'n'}

def test_class_get_methods_empty_s0_44():
    st = symtable_func('class C: pass', 'test.py', 'exec')
    cls = st.get_children()[0]
    assert cls.get_methods() == ()

def test_class_get_methods_excludes_genexpr_s0_45():
    src = 'class C:\n    x = (i for i in range(3))\n'
    st = symtable_func(src, 'test.py', 'exec')
    cls = st.get_children()[0]
    assert 'genexpr' not in cls.get_methods()

def test_symbol_get_name_s0_46():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.lookup('x').get_name() == 'x'

def test_symbol_repr_contains_name_s0_47():
    st = symtable_func('x = 1', 'test.py', 'exec')
    r = repr(st.lookup('x'))
    assert 'x' in r
    assert r.startswith('<symbol')

def test_symbol_is_referenced_s0_48():
    st = symtable_func('x = 1\ny = x', 'test.py', 'exec')
    assert st.lookup('x').is_referenced() is True

def test_symbol_is_referenced_false_s0_49():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.lookup('x').is_referenced() is False

def test_symbol_is_parameter_s0_50():
    st = symtable_func('def f(a): pass', 'test.py', 'exec')
    fn = st.get_children()[0]
    assert fn.lookup('a').is_parameter() is True

def test_symbol_is_parameter_false_s0_51():
    st = symtable_func('def f():\n    x = 1', 'test.py', 'exec')
    fn = st.get_children()[0]
    assert fn.lookup('x').is_parameter() is False

def test_symbol_is_global_implicit_s0_52():
    st = symtable_func('def f():\n    return g', 'test.py', 'exec')
    fn = st.get_children()[0]
    assert fn.lookup('g').is_global() is True

def test_symbol_is_global_declared_s0_53():
    st = symtable_func('def f():\n    global g\n    g = 1', 'test.py', 'exec')
    fn = st.get_children()[0]
    assert fn.lookup('g').is_global() is True

def test_symbol_is_global_module_scope_s0_54():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.lookup('x').is_global() is True

def test_symbol_is_nonlocal_s0_55():
    src = 'def outer():\n    x = 1\n    def inner():\n        nonlocal x\n        x = 2\n'
    st = symtable_func(src, 'test.py', 'exec')
    inner = st.get_children()[0].get_children()[0]
    assert inner.lookup('x').is_nonlocal() is True

def test_symbol_is_nonlocal_false_s0_56():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.lookup('x').is_nonlocal() is False

def test_symbol_is_declared_global_s0_57():
    st = symtable_func('def f():\n    global g\n    g = 1', 'test.py', 'exec')
    fn = st.get_children()[0]
    assert fn.lookup('g').is_declared_global() is True

def test_symbol_is_declared_global_false_s0_58():
    st = symtable_func('def f():\n    return g', 'test.py', 'exec')
    fn = st.get_children()[0]
    assert fn.lookup('g').is_declared_global() is False

def test_symbol_is_local_s0_59():
    st = symtable_func('def f():\n    x = 1', 'test.py', 'exec')
    fn = st.get_children()[0]
    assert fn.lookup('x').is_local() is True

def test_symbol_is_local_module_scope_s0_60():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.lookup('x').is_local() is True

def test_symbol_is_annotated_s0_61():
    st = symtable_func('x: int = 1', 'test.py', 'exec')
    assert st.lookup('x').is_annotated() is True

def test_symbol_is_annotated_false_s0_62():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.lookup('x').is_annotated() is False

def test_symbol_is_free_s0_63():
    src = 'def outer():\n    x = 1\n    def inner():\n        return x\n'
    st = symtable_func(src, 'test.py', 'exec')
    inner = st.get_children()[0].get_children()[0]
    assert inner.lookup('x').is_free() is True

def test_symbol_is_free_false_s0_64():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.lookup('x').is_free() is False

def test_symbol_is_imported_s0_65():
    st = symtable_func('import os', 'test.py', 'exec')
    assert st.lookup('os').is_imported() is True

def test_symbol_is_imported_false_s0_66():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.lookup('x').is_imported() is False

def test_symbol_is_assigned_s0_67():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.lookup('x').is_assigned() is True

def test_symbol_is_assigned_false_s0_68():
    st = symtable_func('def f():\n    return g', 'test.py', 'exec')
    fn = st.get_children()[0]
    assert fn.lookup('g').is_assigned() is False

def test_symbol_is_namespace_true_s0_69():
    st = symtable_func('def f(): pass', 'test.py', 'exec')
    assert st.lookup('f').is_namespace() is True

def test_symbol_is_namespace_false_s0_70():
    st = symtable_func('x = 1', 'test.py', 'exec')
    assert st.lookup('x').is_namespace() is False

def test_symbol_get_namespaces_s0_71():
    st = symtable_func('def f(): pass', 'test.py', 'exec')
    ns = st.lookup('f').get_namespaces()
    assert len(ns) == 1
    assert ns[0].get_name() == 'f'

def test_symbol_get_namespace_single_s0_72():
    st = symtable_func('def f(): pass', 'test.py', 'exec')
    ns = st.lookup('f').get_namespace()
    assert ns.get_name() == 'f'

def test_symbol_get_namespace_none_raises_s0_73():
    st = symtable_func('x = 1', 'test.py', 'exec')
    with pytest.raises(ValueError):
        st.lookup('x').get_namespace()

def test_symbol_get_namespace_multiple_raises_s0_74():
    src = 'def f(): pass\ndef f(): pass\n'
    st = symtable_func(src, 'test.py', 'exec')
    sym = st.lookup('f')
    assert len(sym.get_namespaces()) == 2
    with pytest.raises(ValueError):
        sym.get_namespace()

def test_symbol_scope_str_s0_75():
    st = symtable_func('x = 1', 'test.py', 'exec')
    sym = st.lookup('x')
    assert sym._scope_str() in ('LOCAL', 'GLOBAL_IMPLICIT', 'GLOBAL_EXPLICIT', 'FREE', 'CELL')

def test_symbol_flags_str_s0_76():
    st = symtable_func('x = 1', 'test.py', 'exec')
    sym = st.lookup('x')
    flags = list(sym._flags_str())
    assert 'DEF_LOCAL' in flags

def test_main_stdin_s0_77(monkeypatch, capsys):
    import io
    monkeypatch.setattr('sys.stdin', io.StringIO('x = 1\n'))
    symtable.main([])
    out = capsys.readouterr().out
    assert 'symbol table for module' in out
    assert "'x'" in out

def test_main_file_s0_78(tmp_path, capsys):
    p = tmp_path / 'sample.py'
    p.write_text('y = 2\n')
    symtable.main([str(p)])
    out = capsys.readouterr().out
    assert 'symbol table for module' in out
    assert "'y'" in out

def test_main_nested_function_s0_79(capsys, monkeypatch):
    import io
    monkeypatch.setattr('sys.stdin', io.StringIO('def f():\n    z = 1\n'))
    symtable.main([])
    out = capsys.readouterr().out
    assert 'function' in out
    assert "'f'" in out
    assert "'z'" in out

# === Segment 1 ===
def test_symbol_table_factory_memoizes_by_key_s1_1():
    import symtable
    import gc
    st = symtable.symtable('x = 1', 'test.py', 'exec')
    factory = symtable._newSymbolTable
    raw = st._table
    filename = st._filename
    first = factory(raw, filename)
    second = factory(raw, filename)
    assert first is second
    del first, second
    gc.collect()
    third = factory(raw, filename)
    assert third is not None
    assert third.get_name() == st.get_name()

# === Segment 2 ===
def test_get_type_annotation_s2_1():
    import symtable
    st = symtable.symtable('def f():\n    x: int\n', 'test.py', 'exec')

    def find_annotation(table):
        for child in table.get_children():
            if child.get_type() == symtable.SymbolTableType.ANNOTATION:
                return child
            found = find_annotation(child)
            if found is not None:
                return found
        return None
    annotation_table = find_annotation(st)
    assert annotation_table is not None
    assert annotation_table.get_type() == symtable.SymbolTableType.ANNOTATION
    assert st.get_type() == symtable.SymbolTableType.MODULE

# === Segment 3 ===
def test_get_type_type_alias_s3_1():
    import symtable
    st = symtable.symtable('type X = int\n', 'test.py', 'exec')

    def find_type_alias(table):
        for child in table.get_children():
            if child.get_type() == symtable.SymbolTableType.TYPE_ALIAS:
                return child
            found = find_type_alias(child)
            if found is not None:
                return found
        return None
    alias_table = find_type_alias(st)
    assert alias_table is not None
    assert alias_table.get_type() == symtable.SymbolTableType.TYPE_ALIAS
    assert st.get_type() == symtable.SymbolTableType.MODULE

# === Segment 4 ===
def test_get_type_type_parameters_s4_1():
    import symtable
    st = symtable.symtable('def f[T]():\n    pass\n', 'test.py', 'exec')

    def find_type_parameters(table):
        for child in table.get_children():
            if child.get_type() == symtable.SymbolTableType.TYPE_PARAMETERS:
                return child
            found = find_type_parameters(child)
            if found is not None:
                return found
        return None
    tp_table = find_type_parameters(st)
    assert tp_table is not None
    assert tp_table.get_type() == symtable.SymbolTableType.TYPE_PARAMETERS
    assert st.get_type() == symtable.SymbolTableType.MODULE

# === Segment 5 ===
def test_get_type_type_variable_s5_1():
    import symtable
    st = symtable.symtable('def f[T]():\n    pass\n', 'test.py', 'exec')

    def find_type_variable(table):
        for child in table.get_children():
            if child.get_type() == symtable.SymbolTableType.TYPE_VARIABLE:
                return child
            found = find_type_variable(child)
            if found is not None:
                return found
        return None
    tv_table = find_type_variable(st)
    assert tv_table is not None
    assert tv_table.get_type() == symtable.SymbolTableType.TYPE_VARIABLE
    assert st.get_type() == symtable.SymbolTableType.MODULE

# === Segment 6 ===
def test_get_parameters_uses_and_not_or_s6_1():
    import symtable
    st = symtable.symtable('def f(a, b):\n    x = 1\n    y = 2\n    return a + b + x + y\n', 'test.py', 'exec')
    func = None
    for child in st.get_children():
        if child.get_name() == 'f':
            func = child
            break
    assert func is not None
    params = func.get_parameters()
    assert set(params) == {'a', 'b'}
    assert 'x' not in params
    assert 'y' not in params

# === Segment 7 ===
def test_get_nonlocals_uses_and_not_or_s7_1():
    import symtable
    st = symtable.symtable('def outer():\n    x = 1\n    def inner():\n        nonlocal x\n        y = 2\n        return x + y\n    return inner\n', 'test.py', 'exec')
    outer = None
    for child in st.get_children():
        if child.get_name() == 'outer':
            outer = child
            break
    assert outer is not None
    inner = None
    for child in outer.get_children():
        if child.get_name() == 'inner':
            inner = child
            break
    assert inner is not None
    nonlocals = inner.get_nonlocals()
    assert set(nonlocals) == {'x'}
    assert 'y' not in nonlocals

# === Segment 8 ===
def test_symbol_table_factory_missing_key_uses_default_s8_1():
    import symtable
    factory = symtable._newSymbolTable
    st = symtable.symtable('x = 1\n', 'test.py', 'exec')
    raw = st._table
    unique_filename = 'definitely_not_seen_before_12345.py'
    key = (raw, unique_filename)
    assert key not in factory._SymbolTableFactory__memo
    result = factory(raw, unique_filename)
    assert result is not None
    assert isinstance(result, symtable.SymbolTable)

# === Segment 9 ===
def test_get_type_annotation_not_module_s9_1():
    import symtable
    st = symtable.symtable('x = 1\n', 'test.py', 'exec')
    raw = st._table

    class FakeRaw:
        pass
    fake = FakeRaw()
    fake.type = symtable._symtable.TYPE_ANNOTATION
    fake.name = 'ann'
    fake.id = 0
    fake.lineno = 1
    fake.nested = False
    fake.children = []
    fake.symbols = {}
    table = symtable.SymbolTable(fake, 'test.py')
    assert table.get_type() == symtable.SymbolTableType.ANNOTATION

# === Segment 10 ===
def test_get_type_type_variable_not_other_types_s10_1():
    import symtable
    st = symtable.symtable('x = 1\n', 'test.py', 'exec')
    raw = st._table

    class FakeRaw:
        pass
    fake = FakeRaw()
    fake.type = symtable._symtable.TYPE_TYPE_VARIABLE
    fake.name = 'tv'
    fake.id = 0
    fake.lineno = 1
    fake.nested = False
    fake.children = []
    fake.symbols = {}
    table = symtable.SymbolTable(fake, 'test.py')
    assert table.get_type() == symtable.SymbolTableType.TYPE_VARIABLE

# === Segment 11 ===
def test_get_type_type_variable_not_type_parameters_s11_1():
    import symtable
    st = symtable.symtable('x = 1\n', 'test.py', 'exec')
    raw = st._table

    class FakeRaw:
        pass
    fake = FakeRaw()
    fake.type = symtable._symtable.TYPE_TYPE_VARIABLE
    fake.name = 'tv'
    fake.id = 0
    fake.lineno = 1
    fake.nested = False
    fake.children = []
    fake.symbols = {}
    table = symtable.SymbolTable(fake, 'test.py')
    assert table.get_type() == symtable.SymbolTableType.TYPE_VARIABLE

# === Segment 12 ===
def test_get_type_annotation_not_type_variable_s12_1():
    import symtable
    st = symtable.symtable('x = 1\n', 'test.py', 'exec')
    raw = st._table

    class FakeRaw:
        pass
    fake = FakeRaw()
    fake.type = symtable._symtable.TYPE_ANNOTATION
    fake.name = 'ann'
    fake.id = 0
    fake.lineno = 1
    fake.nested = False
    fake.children = []
    fake.symbols = {}
    table = symtable.SymbolTable(fake, 'test.py')
    assert table.get_type() == symtable.SymbolTableType.ANNOTATION

# === Segment 13 ===
def test_get_type_type_variable_not_class_s13_1():
    import symtable
    st = symtable.symtable('x = 1\n', 'test.py', 'exec')
    raw = st._table

    class FakeRaw:
        pass
    fake = FakeRaw()
    fake.type = symtable._symtable.TYPE_TYPE_VARIABLE
    fake.name = 'tv'
    fake.id = 0
    fake.lineno = 1
    fake.nested = False
    fake.children = []
    fake.symbols = {}
    table = symtable.SymbolTable(fake, 'test.py')
    assert table.get_type() == symtable.SymbolTableType.TYPE_VARIABLE

# === Segment 14 ===
def test_get_type_type_variable_boundary_s14_1():
    import symtable
    st = symtable.symtable('x = 1\n', 'test.py', 'exec')

    class FakeRaw:
        pass
    fake = FakeRaw()
    fake.type = symtable._symtable.TYPE_TYPE_VARIABLE + 1
    fake.name = 'bogus'
    fake.id = 0
    fake.lineno = 1
    fake.nested = False
    fake.children = []
    fake.symbols = {}
    table = symtable.SymbolTable(fake, 'test.py')
    try:
        result = table.get_type()
    except AssertionError:
        return
    assert False, 'Expected AssertionError for unknown table type, got %r' % (result,)

# === Segment 15 ===
def test_get_type_type_parameters_not_type_variable_s15_1():
    import symtable
    st = symtable.symtable('x = 1\n', 'test.py', 'exec')

    class FakeRaw:
        pass
    fake = FakeRaw()
    fake.type = symtable._symtable.TYPE_TYPE_PARAMETERS
    fake.name = 'tp'
    fake.id = 0
    fake.lineno = 1
    fake.nested = False
    fake.children = []
    fake.symbols = {}
    table = symtable.SymbolTable(fake, 'test.py')
    assert table.get_type() == symtable.SymbolTableType.TYPE_PARAMETERS

# === Segment 16 ===
def test_get_type_type_variable_returns_type_variable_s16_1():
    import symtable
    st = symtable.symtable('x = 1\n', 'test.py', 'exec')

    class FakeRaw:
        pass
    fake = FakeRaw()
    fake.type = symtable._symtable.TYPE_TYPE_VARIABLE
    fake.name = 'tv'
    fake.id = 0
    fake.lineno = 1
    fake.nested = False
    fake.children = []
    fake.symbols = {}
    table = symtable.SymbolTable(fake, 'test.py')
    assert table.get_type() == symtable.SymbolTableType.TYPE_VARIABLE

# === Segment 17 ===
def test_get_type_type_variable_not_module_s17_1():
    import symtable
    st = symtable.symtable('x = 1\n', 'test.py', 'exec')

    class FakeRaw:
        pass
    fake = FakeRaw()
    fake.type = symtable._symtable.TYPE_TYPE_VARIABLE
    fake.name = 'tv'
    fake.id = 0
    fake.lineno = 1
    fake.nested = False
    fake.children = []
    fake.symbols = {}
    table = symtable.SymbolTable(fake, 'test.py')
    result = table.get_type()
    assert result == symtable.SymbolTableType.TYPE_VARIABLE
    assert result != symtable.SymbolTableType.MODULE

# === Segment 18 ===
def test_get_type_unknown_type_raises_assertion_error_s18_1():
    import symtable
    st = symtable.symtable('x = 1\n', 'test.py', 'exec')

    class FakeRaw:
        pass
    fake = FakeRaw()
    known = {symtable._symtable.TYPE_MODULE, symtable._symtable.TYPE_FUNCTION, symtable._symtable.TYPE_CLASS, symtable._symtable.TYPE_ANNOTATION, symtable._symtable.TYPE_TYPE_ALIAS, symtable._symtable.TYPE_TYPE_PARAMETERS, symtable._symtable.TYPE_TYPE_VARIABLE}
    candidate = max(known) + 1
    while candidate in known:
        candidate += 1
    fake.type = candidate
    fake.name = 'bogus'
    fake.id = 0
    fake.lineno = 1
    fake.nested = False
    fake.children = []
    fake.symbols = {}
    table = symtable.SymbolTable(fake, 'test.py')
    try:
        result = table.get_type()
    except AssertionError:
        return
    assert False, 'Expected AssertionError for unknown table type, got %r' % (result,)

# === Segment 19 ===
def test_get_type_unknown_type_raises_assertion_error_with_message_s19_1():
    import symtable
    import textwrap
    st = symtable.symtable('x = 1\n', 'test.py', 'exec')

    class FakeRaw:
        pass
    fake = FakeRaw()
    known = {symtable._symtable.TYPE_MODULE, symtable._symtable.TYPE_FUNCTION, symtable._symtable.TYPE_CLASS, symtable._symtable.TYPE_ANNOTATION, symtable._symtable.TYPE_TYPE_ALIAS, symtable._symtable.TYPE_TYPE_PARAMETERS, symtable._symtable.TYPE_TYPE_VARIABLE}
    candidate = max(known) + 1
    while candidate in known:
        candidate += 1
    fake.type = candidate
    fake.name = 'bogus'
    fake.id = 0
    fake.lineno = 1
    fake.nested = False
    fake.children = []
    fake.symbols = {}
    table = symtable.SymbolTable(fake, 'test.py')
    try:
        table.get_type()
    except AssertionError:
        pass
    else:
        assert False, 'Expected AssertionError for unknown table type'
    import inspect
    src = textwrap.dedent(inspect.getsource(symtable.SymbolTable.get_type))
    ns = {'_symtable': symtable._symtable, 'SymbolTableType': symtable.SymbolTableType}
    code = compile(src, '<get_type_opt>', 'exec', optimize=1)
    exec(code, ns)
    optimized_get_type = ns['get_type']
    try:
        result = optimized_get_type(table)
    except AssertionError:
        assert False, 'get_type() raised AssertionError even under -O; the final fall-through should be an `assert` statement that is stripped under optimization, not an unconditional `raise`'
    assert result is None

# === Segment 20 ===
def test_get_type_unknown_type_assertion_message_uses_type_not_name_s20_1():
    import symtable

    class FakeRaw:
        pass
    fake = FakeRaw()
    known = {symtable._symtable.TYPE_MODULE, symtable._symtable.TYPE_FUNCTION, symtable._symtable.TYPE_CLASS, symtable._symtable.TYPE_ANNOTATION, symtable._symtable.TYPE_TYPE_ALIAS, symtable._symtable.TYPE_TYPE_PARAMETERS, symtable._symtable.TYPE_TYPE_VARIABLE}
    candidate = max(known) + 1
    while candidate in known:
        candidate += 1
    fake.type = candidate
    fake.name = 'some_distinct_name'
    fake.id = 0
    fake.lineno = 1
    fake.nested = False
    fake.children = []
    fake.symbols = {}
    table = symtable.SymbolTable(fake, 'test.py')
    try:
        table.get_type()
    except AssertionError as exc:
        message = str(exc)
    else:
        assert False, 'Expected AssertionError for unknown table type'
    assert str(candidate) in message, 'AssertionError message should reference the table type %r, got %r' % (candidate, message)
    assert 'some_distinct_name' not in message, 'AssertionError message should not reference the table name, got %r' % (message,)

# === Segment 21 ===
def test_symbol_table_factory_memoizes_none_valued_entries_s21_1():
    import symtable
    factory = symtable.SymbolTableFactory()

    class RecordingDict:

        def __init__(self):
            self.store = {}
            self.get_calls = []

        def get(self, key, *args):
            self.get_calls.append((key, args))
            return self.store.get(key, *args)

        def __setitem__(self, key, value):
            self.store[key] = value

        def __getitem__(self, key):
            return self.store[key]
    recorder = RecordingDict()
    factory._SymbolTableFactory__memo = recorder

    class FakeRaw:
        pass
    fake = FakeRaw()
    fake.type = symtable._symtable.TYPE_MODULE
    fake.name = 'top'
    fake.id = 0
    fake.lineno = 1
    fake.nested = False
    fake.children = []
    fake.symbols = {}
    result = factory(fake, 'test.py')
    assert recorder.get_calls, 'factory should consult the memo'
    key, args = recorder.get_calls[0]
    assert args == (None,), 'SymbolTableFactory should call memo.get(key, None); got get(%r, %r)' % (key, args)
    assert isinstance(result, symtable.SymbolTable)
    assert recorder.store[key] is result

# === Segment 22 ===
def test_function_get_locals_skips_non_local_non_cell_symbols_s22_1():
    import symtable
    src = 'def f():\n    x = 1\n    return x\n'
    top = symtable.symtable(src, 'test.py', 'exec')
    func = top.get_children()[0]
    locals_result = func.get_locals()
    assert locals_result is not None, 'get_locals() should return a tuple, not None'
    assert 'x' in locals_result, "get_locals() should include the local 'x', got %r" % (locals_result,)

# === Segment 23 ===
def test_function_get_locals_skips_non_local_non_cell_symbols_s23_1():
    import symtable
    src = 'def f():\n    print(x)\n    y = 1\n    return y\n'
    top = symtable.symtable(src, 'test.py', 'exec')
    func = top.get_children()[0]
    locals_result = func.get_locals()
    assert locals_result is not False, 'get_locals() should return a tuple, not False'
    assert 'y' in locals_result, "get_locals() should include the local 'y', got %r" % (locals_result,)

# === Segment 24 ===
def test_function_get_locals_skips_non_local_non_cell_symbols_continue_s24_1():
    import symtable
    src = 'def f():\n    print(x)\n    y = 1\n    return y\n'
    top = symtable.symtable(src, 'test.py', 'exec')
    func = top.get_children()[0]
    locals_result = func.get_locals()
    assert locals_result != 0, 'get_locals() should return a tuple, not 0'
    assert 'y' in locals_result, "get_locals() should include the local 'y', got %r" % (locals_result,)

# === Segment 25 ===
def test_function_get_frees_returns_free_variables_s25_1():
    import symtable
    src = 'def outer():\n    x = 1\n    def inner():\n        return x\n    return inner\n'
    top = symtable.symtable(src, 'test.py', 'exec')
    outer = top.get_children()[0]
    inner = outer.get_children()[0]
    frees = inner.get_frees()
    assert 'x' in frees, "get_frees() should include the free variable 'x', got %r" % (frees,)

# === Segment 26 ===
def test_function_get_frees_excludes_globals_s26_1():
    import symtable
    src = 'def outer():\n    x = 1\n    def inner():\n        print(g)\n        return x\n    return inner\n'
    top = symtable.symtable(src, 'test.py', 'exec')
    outer = top.get_children()[0]
    inner = outer.get_children()[0]
    frees = inner.get_frees()
    assert 'x' in frees, "get_frees() should include the free variable 'x', got %r" % (frees,)
    assert 'g' not in frees, "get_frees() should not include the global 'g', got %r" % (frees,)

# === Segment 27 ===
def test_function_get_frees_excludes_non_free_symbols_s27_1():
    import symtable
    src = 'def outer():\n    x = 1\n    def inner(a):\n        y = 2\n        return x + y + a\n    return inner\n'
    top = symtable.symtable(src, 'test.py', 'exec')
    outer = top.get_children()[0]
    inner = outer.get_children()[0]
    frees = inner.get_frees()
    assert 'x' in frees, "get_frees() should include the free variable 'x', got %r" % (frees,)
    assert 'y' not in frees, "get_frees() should not include the local 'y', got %r" % (frees,)
    assert 'a' not in frees, "get_frees() should not include the parameter 'a', got %r" % (frees,)

# === Segment 28 ===
def test_function_get_locals_break_returns_locals_not_partial_s28_1():
    import symtable
    src = 'def f():\n    y = 1\n    return y\n'
    top = symtable.symtable(src, 'test.py', 'exec')
    func = top.get_children()[0]
    locals_result = func.get_locals()
    assert locals_result is not None, 'get_locals() should return a tuple, not None'
    assert isinstance(locals_result, tuple), 'get_locals() should return a tuple, got %r' % (type(locals_result),)
    assert 'y' in locals_result, "get_locals() should include the local 'y', got %r" % (locals_result,)

# === Segment 29 ===
def test_function_get_locals_with_non_local_identifier_s29_1():
    import symtable
    src = 'def f():\n    x = 1\n    y = 2\n    return g\n'
    top = symtable.symtable(src, 'test.py', 'exec')
    func = top.get_children()[0]
    locals_result = func.get_locals()
    assert locals_result is not None, 'get_locals() should return a tuple, not None'
    assert isinstance(locals_result, tuple), 'get_locals() should return a tuple, got %r' % (type(locals_result),)
    assert 'x' in locals_result, "get_locals() should include the local 'x', got %r" % (locals_result,)
    assert 'y' in locals_result, "get_locals() should include the local 'y', got %r" % (locals_result,)

# === Segment 30 ===
def test_function_get_frees_break_returns_frees_not_partial_s30_1():
    import symtable
    src = 'def outer():\n    x = 1\n    def inner():\n        return x\n    return inner\n'
    top = symtable.symtable(src, 'test.py', 'exec')
    outer = top.get_children()[0]
    inner = outer.get_children()[0]
    frees_result = inner.get_frees()
    assert frees_result is not None, 'get_frees() should return a tuple, not None'
    assert isinstance(frees_result, tuple), 'get_frees() should return a tuple, got %r' % (type(frees_result),)
    assert 'x' in frees_result, "get_frees() should include the free variable 'x', got %r" % (frees_result,)

# === Segment 31 ===
def test_symbol_repr_plain_symbol_has_no_kind_prefix_s31_1():
    import symtable
    src = 'x = 1\n'
    top = symtable.symtable(src, 'test.py', 'exec')
    sym = top.lookup('x')
    r = repr(sym)
    assert 'Symbol ' not in r, "plain Symbol repr should not contain a 'Symbol ' kind prefix: %r" % (r,)
    assert r == "<symbol 'x': LOCAL, DEF_LOCAL>", 'unexpected repr for plain Symbol: %r' % (r,)

# === Segment 32 ===
def test_symboltable_repr_plain_has_no_kind_prefix_s32_1():
    import symtable
    top = symtable.symtable('x = 1\n', 'test.py', 'exec')
    r = repr(top)
    assert r == '<SymbolTable for module test.py>', 'unexpected repr for plain SymbolTable: %r' % (r,)
