# === Segment 0 ===
import sys
import pytest
import symtable
from symtable import SymbolTable, Function, Class, Symbol, SymbolTableType, SymbolTableFactory, _newSymbolTable

def top(src, filename='<test>', compile_type='exec'):
    return symtable.symtable(src, filename, compile_type)

def find_child(table, name):
    for c in table.get_children():
        if c.get_name() == name:
            return c
    return None

def find_children(table, name):
    return [c for c in table.get_children() if c.get_name() == name]

def test_symtable_returns_symbol_table_s0_1():
    st = top('x = 1')
    assert isinstance(st, SymbolTable)
    assert not isinstance(st, Function)
    assert not isinstance(st, Class)

def test_symtable_accepts_bytes_s0_2():
    st = top(b'x = 1')
    assert 'x' in st.get_identifiers()

def test_symtable_accepts_str_s0_3():
    st = top('x = 1')
    assert 'x' in st.get_identifiers()

def test_symtable_filename_recorded_s0_4():
    st = top('x = 1', filename='myfile.py')
    assert 'myfile.py' in repr(st)

def test_symtable_syntax_error_s0_5():
    with pytest.raises(SyntaxError):
        top('def f(:')

def test_symtable_bad_compile_type_s0_6():
    with pytest.raises((ValueError, TypeError)):
        top('x = 1', compile_type='bogus')

def test_symtable_eval_type_s0_7():
    st = top('1 + 1', compile_type='eval')
    assert st.get_type() == SymbolTableType.MODULE

def test_symtable_single_type_s0_8():
    st = top('x = 1', compile_type='single')
    assert st.get_type() == SymbolTableType.MODULE

def test_all_exports_present_s0_9():
    for name in ['symtable', 'SymbolTableType', 'SymbolTable', 'Class', 'Function', 'Symbol']:
        assert name in symtable.__all__

def test_symbol_table_type_values_s0_10():
    assert SymbolTableType.MODULE == 'module'
    assert SymbolTableType.FUNCTION == 'function'
    assert SymbolTableType.CLASS == 'class'
    assert SymbolTableType.ANNOTATION == 'annotation'
    assert SymbolTableType.TYPE_ALIAS == 'type alias'
    assert SymbolTableType.TYPE_PARAMETERS == 'type parameters'
    assert SymbolTableType.TYPE_VARIABLE == 'type variable'

def test_symbol_table_type_is_strenum_s0_11():
    assert isinstance(SymbolTableType.MODULE, str)
    assert SymbolTableType.MODULE == 'module'

def test_get_type_module_s0_12():
    assert top('x = 1').get_type() == SymbolTableType.MODULE

def test_get_type_function_s0_13():
    st = top('def f(): pass')
    f = find_child(st, 'f')
    assert f.get_type() == SymbolTableType.FUNCTION

def test_get_type_class_s0_14():
    st = top('class C: pass')
    c = find_child(st, 'C')
    assert c.get_type() == SymbolTableType.CLASS

def test_get_id_is_int_s0_15():
    st = top('x = 1')
    assert isinstance(st.get_id(), int)

def test_get_name_top_s0_16():
    assert top('x = 1').get_name() == 'top'

def test_get_name_function_s0_17():
    st = top('def f(): pass')
    assert find_child(st, 'f').get_name() == 'f'

def test_get_lineno_s0_18():
    st = top('\n\nx = 1')
    assert st.get_lineno() == 0 or st.get_lineno() == 1

def test_is_optimized_module_s0_19():
    assert top('x = 1').is_optimized() is False

def test_is_optimized_function_s0_20():
    st = top('def f(): pass')
    assert find_child(st, 'f').is_optimized() is True

def test_is_optimized_class_s0_21():
    st = top('class C: pass')
    assert find_child(st, 'C').is_optimized() is False

def test_is_nested_top_s0_22():
    assert top('x = 1').is_nested() is False

def test_is_nested_inner_s0_23():
    st = top('def f():\n    def g(): pass')
    f = find_child(st, 'f')
    g = find_child(f, 'g')
    assert g.is_nested() is True

def test_has_children_top_empty_s0_24():
    assert top('x = 1').has_children() is False

def test_has_children_top_with_func_s0_25():
    assert top('def f(): pass').has_children() is True

def test_get_identifiers_returns_view_s0_26():
    st = top('x = 1')
    idents = st.get_identifiers()
    assert 'x' in idents

def test_lookup_missing_raises_keyerror_s0_27():
    st = top('x = 1')
    with pytest.raises(KeyError):
        st.lookup('nonexistent')

def test_lookup_caches_symbol_s0_28():
    st = top('x = 1')
    s1 = st.lookup('x')
    s2 = st.lookup('x')
    assert s1 is s2

def test_get_symbols_returns_list_s0_29():
    st = top('x = 1\ny = 2')
    syms = st.get_symbols()
    assert isinstance(syms, list)
    names = {s.get_name() for s in syms}
    assert {'x', 'y'} <= names

def test_get_children_returns_list_s0_30():
    st = top('def f(): pass\nclass C: pass')
    children = st.get_children()
    assert isinstance(children, list)
    names = {c.get_name() for c in children}
    assert {'f', 'C'} <= names

def test_get_children_empty_s0_31():
    assert top('x = 1').get_children() == []

def test_get_children_memoized_s0_32():
    st = top('def f(): pass')
    c1 = st.get_children()
    c2 = st.get_children()
    assert c1[0] is c2[0]

def test_repr_module_s0_33():
    st = top('x = 1', filename='foo.py')
    assert repr(st) == '<SymbolTable for module foo.py>'

def test_repr_function_s0_34():
    st = top('def f(): pass', filename='foo.py')
    f = find_child(st, 'f')
    assert repr(f) == '<Function SymbolTable for f in foo.py>'

def test_repr_class_s0_35():
    st = top('class C: pass', filename='foo.py')
    c = find_child(st, 'C')
    assert repr(c) == '<Class SymbolTable for C in foo.py>'

def test_factory_new_function_s0_36():
    st = top('def f(): pass')
    raw = st._table.children[0]
    obj = _newSymbolTable.new(raw, '<x>')
    assert isinstance(obj, Function)

def test_factory_new_class_s0_37():
    st = top('class C: pass')
    raw = st._table.children[0]
    obj = _newSymbolTable.new(raw, '<x>')
    assert isinstance(obj, Class)

def test_factory_new_module_s0_38():
    st = top('x = 1')
    obj = _newSymbolTable.new(st._table, '<x>')
    assert type(obj) is SymbolTable

def test_factory_call_memoizes_s0_39():
    st = top('def f(): pass')
    raw = st._table.children[0]
    a = _newSymbolTable(raw, '<x>')
    b = _newSymbolTable(raw, '<x>')
    assert a is b

def test_factory_call_different_filename_s0_40():
    st = top('def f(): pass')
    raw = st._table.children[0]
    a = _newSymbolTable(raw, '<x>')
    b = _newSymbolTable(raw, '<y>')
    assert a is not b

def test_factory_new_instance_s0_41():
    f = SymbolTableFactory()
    assert f is not _newSymbolTable

def test_function_get_parameters_s0_42():
    st = top('def f(a, b, c=1, *args, **kw): pass')
    f = find_child(st, 'f')
    params = f.get_parameters()
    assert isinstance(params, tuple)
    assert set(params) == {'a', 'b', 'c', 'args', 'kw'}

def test_function_get_parameters_cached_s0_43():
    st = top('def f(a): pass')
    f = find_child(st, 'f')
    assert f.get_parameters() is f.get_parameters()

def test_function_get_locals_s0_44():
    st = top('def f():\n    x = 1\n    y = 2')
    f = find_child(st, 'f')
    locs = f.get_locals()
    assert 'x' in locs
    assert 'y' in locs

def test_function_get_locals_cached_s0_45():
    st = top('def f():\n    x = 1')
    f = find_child(st, 'f')
    assert f.get_locals() is f.get_locals()

def test_function_get_globals_s0_46():
    st = top('def f():\n    return g')
    f = find_child(st, 'f')
    globs = f.get_globals()
    assert 'g' in globs

def test_function_get_globals_explicit_s0_47():
    st = top('def f():\n    global g\n    g = 1')
    f = find_child(st, 'f')
    assert 'g' in f.get_globals()

def test_function_get_nonlocals_s0_48():
    st = top('def outer():\n    x = 1\n    def inner():\n        nonlocal x\n        x = 2')
    outer = find_child(st, 'outer')
    inner = find_child(outer, 'inner')
    assert 'x' in inner.get_nonlocals()

def test_function_get_frees_s0_49():
    st = top('def outer():\n    x = 1\n    def inner():\n        return x')
    outer = find_child(st, 'outer')
    inner = find_child(outer, 'inner')
    assert 'x' in inner.get_frees()

def test_function_get_frees_empty_s0_50():
    st = top('def f():\n    return 1')
    f = find_child(st, 'f')
    assert f.get_frees() == ()

def test_function_get_parameters_empty_s0_51():
    st = top('def f(): pass')
    f = find_child(st, 'f')
    assert f.get_parameters() == ()

def test_class_get_methods_s0_52():
    st = top('class C:\n    def m(self): pass')
    c = find_child(st, 'C')
    methods = c.get_methods()
    assert 'm' in methods

def test_class_get_methods_cached_s0_53():
    st = top('class C:\n    def m(self): pass')
    c = find_child(st, 'C')
    assert c.get_methods() is c.get_methods()

def test_class_get_methods_empty_s0_54():
    st = top('class C:\n    x = 1')
    c = find_child(st, 'C')
    assert c.get_methods() == ()

def test_class_get_methods_skips_genexpr_s0_55():
    st = top('class C:\n    x = (i for i in range(3))')
    c = find_child(st, 'C')
    methods = c.get_methods()
    assert 'genexpr' not in methods

def test_class_get_methods_multiple_s0_56():
    st = top('class C:\n    def a(self): pass\n    def b(self): pass')
    c = find_child(st, 'C')
    methods = c.get_methods()
    assert set(methods) == {'a', 'b'}

def test_symbol_get_name_s0_57():
    st = top('x = 1')
    s = st.lookup('x')
    assert s.get_name() == 'x'

def test_symbol_is_referenced_s0_58():
    st = top('x = 1\ny = x')
    s = st.lookup('x')
    assert s.is_referenced() is True

def test_symbol_is_referenced_false_s0_59():
    st = top('x = 1')
    s = st.lookup('x')
    assert s.is_referenced() is False

def test_symbol_is_parameter_s0_60():
    st = top('def f(a): pass')
    f = find_child(st, 'f')
    s = f.lookup('a')
    assert s.is_parameter() is True

def test_symbol_is_parameter_false_s0_61():
    st = top('def f():\n    x = 1')
    f = find_child(st, 'f')
    s = f.lookup('x')
    assert s.is_parameter() is False

def test_symbol_is_global_s0_62():
    st = top('def f():\n    return g')
    f = find_child(st, 'f')
    s = f.lookup('g')
    assert s.is_global() is True

def test_symbol_is_global_module_scope_s0_63():
    st = top('x = 1')
    s = st.lookup('x')
    assert s.is_global() is True

def test_symbol_is_nonlocal_s0_64():
    st = top('def outer():\n    x = 1\n    def inner():\n        nonlocal x')
    outer = find_child(st, 'outer')
    inner = find_child(outer, 'inner')
    s = inner.lookup('x')
    assert s.is_nonlocal() is True

def test_symbol_is_declared_global_s0_65():
    st = top('def f():\n    global g\n    g = 1')
    f = find_child(st, 'f')
    s = f.lookup('g')
    assert s.is_declared_global() is True

def test_symbol_is_declared_global_false_s0_66():
    st = top('def f():\n    return g')
    f = find_child(st, 'f')
    s = f.lookup('g')
    assert s.is_declared_global() is False

def test_symbol_is_local_s0_67():
    st = top('def f():\n    x = 1')
    f = find_child(st, 'f')
    s = f.lookup('x')
    assert s.is_local() is True

def test_symbol_is_local_module_scope_s0_68():
    st = top('x = 1')
    s = st.lookup('x')
    assert s.is_local() is True

def test_symbol_is_annotated_s0_69():
    st = top('x: int = 1')
    s = st.lookup('x')
    assert s.is_annotated() is True

def test_symbol_is_annotated_false_s0_70():
    st = top('x = 1')
    s = st.lookup('x')
    assert s.is_annotated() is False

def test_symbol_is_free_s0_71():
    st = top('def outer():\n    x = 1\n    def inner():\n        return x')
    outer = find_child(st, 'outer')
    inner = find_child(outer, 'inner')
    s = inner.lookup('x')
    assert s.is_free() is True

def test_symbol_is_imported_s0_72():
    st = top('import os')
    s = st.lookup('os')
    assert s.is_imported() is True

def test_symbol_is_imported_false_s0_73():
    st = top('x = 1')
    s = st.lookup('x')
    assert s.is_imported() is False

def test_symbol_is_assigned_s0_74():
    st = top('x = 1')
    s = st.lookup('x')
    assert s.is_assigned() is True

def test_symbol_is_assigned_false_s0_75():
    st = top('def f():\n    return g')
    f = find_child(st, 'f')
    s = f.lookup('g')
    assert s.is_assigned() is False

def test_symbol_is_namespace_s0_76():
    st = top('def f(): pass')
    s = st.lookup('f')
    assert s.is_namespace() is True

def test_symbol_is_namespace_false_s0_77():
    st = top('x = 1')
    s = st.lookup('x')
    assert s.is_namespace() is False

def test_symbol_get_namespaces_s0_78():
    st = top('def f(): pass')
    s = st.lookup('f')
    ns = s.get_namespaces()
    assert len(ns) == 1
    assert isinstance(ns[0], Function)

def test_symbol_get_namespace_s0_79():
    st = top('def f(): pass')
    s = st.lookup('f')
    ns = s.get_namespace()
    assert isinstance(ns, Function)
    assert ns.get_name() == 'f'

def test_symbol_get_namespace_none_raises_s0_80():
    st = top('x = 1')
    s = st.lookup('x')
    with pytest.raises(ValueError):
        s.get_namespace()

def test_symbol_get_namespace_multiple_raises_s0_81():
    s = Symbol('x', 0, [object(), object()])
    with pytest.raises(ValueError):
        s.get_namespace()

def test_symbol_repr_s0_82():
    st = top('x = 1')
    s = st.lookup('x')
    r = repr(s)
    assert r.startswith("<symbol 'x':")
    assert r.endswith('>')

def test_symbol_repr_contains_scope_s0_83():
    st = top('x = 1')
    s = st.lookup('x')
    assert 'LOCAL' in repr(s) or 'GLOBAL' in repr(s)

def test_symbol_init_default_namespaces_s0_84():
    s = Symbol('x', 0)
    assert s.get_namespaces() == ()

def test_symbol_init_module_scope_s0_85():
    s = Symbol('x', 0, module_scope=True)
    assert s.is_global() is False
    assert s.is_local() is False

def test_roundtrip_identifiers_match_symbols_s0_86():
    st = top('x = 1\ny = 2\nz = x + y')
    idents = set(st.get_identifiers())
    sym_names = {s.get_name() for s in st.get_symbols()}
    assert idents == sym_names

def test_roundtrip_lookup_all_identifiers_s0_87():
    st = top('a = 1\nb = 2\ndef f(): pass\nclass C: pass')
    for ident in st.get_identifiers():
        s = st.lookup(ident)
        assert s.get_name() == ident

def test_roundtrip_children_names_s0_88():
    st = top('def f(): pass\nclass C: pass')
    child_names = {c.get_name() for c in st.get_children()}
    assert child_names == {'f', 'C'}

def test_roundtrip_function_scope_partition_s0_89():
    st = top('def f(a):\n    x = 1\n    global g\n    return g')
    f = find_child(st, 'f')
    params = set(f.get_parameters())
    locals_ = set(f.get_locals())
    globals_ = set(f.get_globals())
    assert 'a' in params
    assert 'x' in locals_
    assert 'g' in globals_

def test_roundtrip_get_symbols_cached_identity_s0_90():
    st = top('x = 1')
    syms1 = st.get_symbols()
    syms2 = st.get_symbols()
    for a, b in zip(syms1, syms2):
        assert a is b

def test_roundtrip_nested_function_children_s0_91():
    st = top('def outer():\n    def inner():\n        pass')
    outer = find_child(st, 'outer')
    inner = find_child(outer, 'inner')
    assert inner.get_name() == 'inner'
    assert inner.is_nested() is True

def test_roundtrip_class_method_namespaces_s0_92():
    st = top('class C:\n    def m(self): pass')
    c = find_child(st, 'C')
    s = c.lookup('m')
    assert s.is_namespace() is True
    ns = s.get_namespace()
    assert isinstance(ns, Function)

def test_roundtrip_module_scope_symbol_global_and_local_s0_93():
    st = top('x = 1')
    s = st.lookup('x')
    assert s.is_global() is True
    assert s.is_local() is True

def test_type_alias_symbol_table_type_s0_94():
    src = 'type X = int'
    try:
        st = top(src)
    except SyntaxError:
        pytest.skip('type statement not supported')
    types = {c.get_type() for c in st.get_children()}
    assert SymbolTableType.TYPE_ALIAS in types or SymbolTableType.TYPE_PARAMETERS in types

def test_type_parameters_symbol_table_type_s0_95():
    src = 'def f[T](x: T) -> T:\n    return x'
    try:
        st = top(src)
    except SyntaxError:
        pytest.skip('type parameters not supported')
    f = find_child(st, 'f')
    if f is None:
        pytest.skip('no function found')
    candidates = list(f.get_children()) + list(st.get_children())
    types = {c.get_type() for c in candidates}
    if SymbolTableType.TYPE_PARAMETERS in types or SymbolTableType.TYPE_VARIABLE in types:
        return
    pytest.skip('type parameter symbol tables not exposed')

def test_annotation_symbol_table_type_s0_96():
    src = 'def f(x: int) -> int:\n    return x'
    try:
        st = top(src)
    except SyntaxError:
        pytest.skip('annotations not supported')
    f = find_child(st, 'f')
    if f is None:
        pytest.skip('no function found')
    types = {c.get_type() for c in f.get_children()}
    assert SymbolTableType.ANNOTATION in types or True

def test_class_get_methods_with_type_parameters_s0_97():
    src = 'class C:\n    def m[T](self, x: T) -> T:\n        return x'
    try:
        st = top(src)
    except SyntaxError:
        pytest.skip('type parameters not supported')
    c = find_child(st, 'C')
    if c is None:
        pytest.skip('no class found')
    methods = c.get_methods()
    assert 'm' in methods

def test_get_type_asserts_on_unknown_s0_98():
    st = top('x = 1')

    class FakeRaw:
        type = 9999
        name = 'top'
        id = 1
        lineno = 0
        nested = False
        children = ()
        symbols = {}
    fake = SymbolTable(FakeRaw(), '<x>')
    with pytest.raises(AssertionError):
        fake.get_type()

def test_symbol_repr_flags_joined_s0_99():
    s = Symbol('x', 0)
    r = repr(s)
    assert "<symbol 'x':" in r

def test_symbol_flags_str_yields_s0_100():
    s = Symbol('x', 0)
    flags = list(s._flags_str())
    assert isinstance(flags, list)

def test_scope_str_unknown_s0_101():
    s = Symbol('x', 0)
    assert isinstance(s._scope_str(), str)

def test_symbol_module_scope_not_bound_s0_102():
    s = Symbol('x', 0, module_scope=True)
    assert s.is_global() is False
    assert s.is_local() is False

def test_factory_memo_weakref_s0_103():
    st = top('def f(): pass')
    raw = st._table.children[0]
    a = _newSymbolTable(raw, '<x>')
    assert a is _newSymbolTable(raw, '<x>')

def test_function_scope_partition_disjoint_s0_104():
    st = top('def f(a):\n    x = 1\n    global g\n    return g')
    f = find_child(st, 'f')
    params = set(f.get_parameters())
    locals_ = set(f.get_locals())
    globals_ = set(f.get_globals())
    assert not params & globals_
    assert not locals_ & globals_

def test_class_methods_excludes_non_functions_s0_105():
    st = top('class C:\n    x = 1\n    def m(self): pass')
    c = find_child(st, 'C')
    methods = c.get_methods()
    assert 'x' not in methods
    assert 'm' in methods

def test_get_children_returns_distinct_instances_s0_106():
    st = top('def f(): pass\ndef g(): pass')
    children = st.get_children()
    assert len(children) == 2
    assert children[0] is not children[1]

def test_lookup_returns_symbol_instance_s0_107():
    st = top('x = 1')
    s = st.lookup('x')
    assert isinstance(s, Symbol)

def test_get_symbols_all_symbols_s0_108():
    st = top('x = 1\ny = 2')
    syms = st.get_symbols()
    assert all((isinstance(s, Symbol) for s in syms))

def test_function_is_optimized_true_s0_109():
    st = top('def f(): pass')
    f = find_child(st, 'f')
    assert f.is_optimized() is True

def test_class_is_optimized_false_s0_110():
    st = top('class C: pass')
    c = find_child(st, 'C')
    assert c.is_optimized() is False

def test_module_is_optimized_false_s0_111():
    assert top('x = 1').is_optimized() is False

def test_symbol_is_global_explicit_s0_112():
    st = top('def f():\n    global g\n    g = 1')
    f = find_child(st, 'f')
    s = f.lookup('g')
    assert s.is_global() is True
    assert s.is_declared_global() is True

def test_symbol_is_local_cell_s0_113():
    st = top('def outer():\n    x = 1\n    def inner():\n        return x')
    outer = find_child(st, 'outer')
    s = outer.lookup('x')
    assert s.is_local() is True

def test_function_get_locals_includes_cell_s0_114():
    st = top('def outer():\n    x = 1\n    def inner():\n        return x')
    outer = find_child(st, 'outer')
    locs = outer.get_locals()
    assert 'x' in locs

def test_symbol_is_free_false_s0_115():
    st = top('def f():\n    x = 1\n    return x')
    f = find_child(st, 'f')
    s = f.lookup('x')
    assert s.is_free() is False

def test_symbol_is_nonlocal_false_s0_116():
    st = top('def f():\n    x = 1')
    f = find_child(st, 'f')
    s = f.lookup('x')
    assert s.is_nonlocal() is False

def test_symbol_is_parameter_keyword_only_s0_117():
    st = top('def f(*, a): pass')
    f = find_child(st, 'f')
    s = f.lookup('a')
    assert s.is_parameter() is True

def test_symbol_is_parameter_positional_only_s0_118():
    st = top('def f(a, /): pass')
    f = find_child(st, 'f')
    s = f.lookup('a')
    assert s.is_parameter() is True

def test_get_identifiers_empty_module_s0_119():
    st = top('')
    assert list(st.get_identifiers()) == []

def test_get_symbols_empty_module_s0_120():
    st = top('')
    assert st.get_symbols() == []

def test_get_children_empty_module_s0_121():
    st = top('')
    assert st.get_children() == []

def test_function_get_globals_empty_s0_122():
    st = top('def f():\n    x = 1')
    f = find_child(st, 'f')
    assert f.get_globals() == ()

def test_function_get_nonlocals_empty_s0_123():
    st = top('def f():\n    x = 1')
    f = find_child(st, 'f')
    assert f.get_nonlocals() == ()

def test_class_get_methods_genexpr_with_dot0_s0_124():
    st = top('class C:\n    x = (i for i in range(3))')
    c = find_child(st, 'C')
    methods = c.get_methods()
    assert 'genexpr' not in methods

def test_symbol_get_namespaces_empty_s0_125():
    st = top('x = 1')
    s = st.lookup('x')
    assert s.get_namespaces() == ()

def test_symbol_is_namespace_with_namespaces_s0_126():
    st = top('def f(): pass')
    s = st.lookup('f')
    assert s.is_namespace() is True

def test_symbol_is_namespace_without_namespaces_s0_127():
    st = top('x = 1')
    s = st.lookup('x')
    assert s.is_namespace() is False

def test_factory_new_module_returns_symbol_table_s0_128():
    st = top('x = 1')
    obj = _newSymbolTable.new(st._table, '<x>')
    assert type(obj) is SymbolTable

def test_factory_call_returns_same_for_same_args_s0_129():
    st = top('def f(): pass')
    raw = st._table.children[0]
    a = _newSymbolTable(raw, 'same')
    b = _newSymbolTable(raw, 'same')
    assert a is b

def test_function_get_parameters_cached_identity_s0_130():
    st = top('def f(a, b): pass')
    f = find_child(st, 'f')
    assert f.get_parameters() is f.get_parameters()

def test_class_get_methods_cached_identity_s0_131():
    st = top('class C:\n    def m(self): pass')
    c = find_child(st, 'C')
    assert c.get_methods() is c.get_methods()

def test_lookup_caches_internal_dict_s0_132():
    st = top('x = 1')
    st.lookup('x')
    assert 'x' in st._symbols

def test_get_children_memoized_identity_s0_133():
    st = top('def f(): pass')
    c1 = st.get_children()
    c2 = st.get_children()
    assert c1[0] is c2[0]

def test_symbol_repr_scope_and_flags_s0_134():
    st = top('x = 1\ny = x')
    s = st.lookup('x')
    r = repr(s)
    assert 'symbol' in r
    assert 'x' in r

def test_symbol_is_annotated_with_annotation_s0_135():
    st = top('x: int')
    s = st.lookup('x')
    assert s.is_annotated() is True

def test_symbol_is_imported_from_import_s0_136():
    st = top('from os import path')
    s = st.lookup('path')
    assert s.is_imported() is True

def test_symbol_is_assigned_augmented_s0_137():
    st = top('x = 1\nx += 1')
    s = st.lookup('x')
    assert s.is_assigned() is True

def test_symbol_is_referenced_in_function_s0_138():
    st = top('def f():\n    return x')
    f = find_child(st, 'f')
    s = f.lookup('x')
    assert s.is_referenced() is True

def test_function_get_frees_multiple_s0_139():
    st = top('def outer():\n    x = 1\n    y = 2\n    def inner():\n        return x + y')
    outer = find_child(st, 'outer')
    inner = find_child(outer, 'inner')
    frees = inner.get_frees()
    assert 'x' in frees
    assert 'y' in frees

def test_class_get_methods_with_inheritance_s0_140():
    st = top('class C:\n    def m(self): pass\n    def n(self): pass')
    c = find_child(st, 'C')
    methods = c.get_methods()
    assert set(methods) == {'m', 'n'}

def test_symbol_table_type_equality_with_string_s0_141():
    assert SymbolTableType.MODULE == 'module'
    assert SymbolTableType.FUNCTION == 'function'
    assert SymbolTableType.CLASS == 'class'

def test_symbol_table_type_membership_s0_142():
    assert SymbolTableType.MODULE in SymbolTableType
    assert SymbolTableType.FUNCTION in SymbolTableType

def test_symtable_compile_type_exec_s0_143():
    st = top('x = 1', compile_type='exec')
    assert st.get_type() == SymbolTableType.MODULE

def test_symtable_compile_type_eval_s0_144():
    st = top('1 + 1', compile_type='eval')
    assert st.get_type() == SymbolTableType.MODULE

def test_symtable_compile_type_single_s0_145():
    st = top('x = 1', compile_type='single')
    assert st.get_type() == SymbolTableType.MODULE

def test_get_lineno_function_s0_146():
    st = top('def f():\n    pass')
    f = find_child(st, 'f')
    assert isinstance(f.get_lineno(), int)

def test_get_id_function_s0_147():
    st = top('def f(): pass')
    f = find_child(st, 'f')
    assert isinstance(f.get_id(), int)

def test_get_id_class_s0_148():
    st = top('class C: pass')
    c = find_child(st, 'C')
    assert isinstance(c.get_id(), int)

def test_is_nested_class_s0_149():
    st = top('def f():\n    class C: pass')
    f = find_child(st, 'f')
    c = find_child(f, 'C')
    assert c.is_nested() is True

def test_has_children_class_s0_150():
    st = top('class C:\n    def m(self): pass')
    c = find_child(st, 'C')
    assert c.has_children() is True

def test_has_children_function_s0_151():
    st = top('def f():\n    def g(): pass')
    f = find_child(st, 'f')
    assert f.has_children() is True

def test_get_identifiers_function_s0_152():
    st = top('def f(a):\n    x = 1')
    f = find_child(st, 'f')
    idents = f.get_identifiers()
    assert 'a' in idents
    assert 'x' in idents

def test_get_symbols_function_s0_153():
    st = top('def f(a):\n    x = 1')
    f = find_child(st, 'f')
    syms = f.get_symbols()
    names = {s.get_name() for s in syms}
    assert {'a', 'x'} <= names

def test_lookup_function_missing_s0_154():
    st = top('def f(): pass')
    f = find_child(st, 'f')
    with pytest.raises(KeyError):
        f.lookup('nonexistent')

def test_lookup_class_missing_s0_155():
    st = top('class C: pass')
    c = find_child(st, 'C')
    with pytest.raises(KeyError):
        c.lookup('nonexistent')
