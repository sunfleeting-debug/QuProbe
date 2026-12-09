# === Segment 0 ===
import pytest
import symtable
SIMPLE_SRC = '\nx = 1\ny = x + 2\n\ndef foo(a, b=2):\n    c = a + b\n    return c\n\nclass Bar:\n    z = 10\n    def method(self):\n        return self.z\n'

def _top(src=SIMPLE_SRC, filename='<test>', mode='exec'):
    return symtable.symtable(src, filename, mode)

def test_symtable_returns_symbol_table_s0_1_s0_1_s0_1_s0_1():
    top = _top()
    assert isinstance(top, symtable.SymbolTable)

def test_symtable_top_name_is_top_s0_2_s0_2_s0_2_s0_2():
    top = _top()
    assert top.get_name() == 'top'

def test_symtable_top_type_is_module_s0_3_s0_3_s0_3_s0_3():
    top = _top()
    assert top.get_type() == symtable.SymbolTableType.MODULE

def test_symtable_filename_in_repr_s0_4_s0_4_s0_4_s0_4():
    top = _top(filename='myfile.py')
    assert 'myfile.py' in repr(top)

def test_symtable_accepts_bytes_source_s0_5_s0_5_s0_5_s0_5():
    top = symtable.symtable(b'x = 1\n', '<bytes>', 'exec')
    assert 'x' in top.get_identifiers()

def test_symtable_eval_mode_s0_6_s0_6_s0_6_s0_6():
    top = symtable.symtable('1 + 2', '<eval>', 'eval')
    assert top.get_type() == symtable.SymbolTableType.MODULE

def test_get_lineno_nonnegative_s0_7_s0_7_s0_7_s0_7():
    top = _top()
    assert top.get_lineno() >= 0

def test_get_id_is_int_s0_8_s0_8_s0_8_s0_8():
    top = _top()
    assert isinstance(top.get_id(), int)

def test_get_identifiers_contains_module_names_s0_9_s0_9_s0_9_s0_9():
    top = _top()
    idents = set(top.get_identifiers())
    assert {'x', 'y', 'foo', 'Bar'} <= idents

def test_get_identifiers_returns_view_s0_10_s0_10_s0_10_s0_10():
    top = _top()
    idents = top.get_identifiers()
    assert hasattr(idents, '__iter__')

def test_is_optimized_false_for_module_s0_11_s0_11_s0_11_s0_11():
    top = _top()
    assert top.is_optimized() is False

def test_is_nested_false_for_top_s0_12_s0_12_s0_12_s0_12():
    top = _top()
    assert top.is_nested() is False

def test_has_children_true_for_module_with_defs_s0_13_s0_13_s0_13_s0_13():
    top = _top()
    assert top.has_children() is True

def test_has_children_false_for_empty_module_s0_14_s0_14_s0_14_s0_14():
    top = _top('x = 1\n')
    assert top.has_children() is False

def test_lookup_returns_symbol_s0_15_s0_15_s0_15_s0_15():
    top = _top()
    sym = top.lookup('x')
    assert isinstance(sym, symtable.Symbol)
    assert sym.get_name() == 'x'

def test_lookup_caches_symbol_s0_16_s0_16_s0_16_s0_16():
    top = _top()
    assert top.lookup('x') is top.lookup('x')

def test_lookup_missing_raises_keyerror_s0_17_s0_17_s0_17_s0_17():
    top = _top()
    with pytest.raises(KeyError):
        top.lookup('does_not_exist')

def test_get_symbols_returns_list_of_symbols_s0_18_s0_18_s0_18_s0_18():
    top = _top()
    syms = top.get_symbols()
    assert isinstance(syms, list)
    assert all((isinstance(s, symtable.Symbol) for s in syms))
    names = {s.get_name() for s in syms}
    assert {'x', 'y', 'foo', 'Bar'} <= names

def test_get_children_returns_symbol_tables_s0_19_s0_19_s0_19_s0_19():
    top = _top()
    children = top.get_children()
    assert len(children) >= 2
    assert all((isinstance(c, symtable.SymbolTable) for c in children))

def test_get_children_includes_function_and_class_s0_20_s0_20_s0_20_s0_20():
    top = _top()
    types = {c.get_type() for c in top.get_children()}
    assert symtable.SymbolTableType.FUNCTION in types
    assert symtable.SymbolTableType.CLASS in types

def test_function_child_is_function_instance_s0_21_s0_21_s0_21_s0_21():
    top = _top()
    funcs = [c for c in top.get_children() if c.get_type() == symtable.SymbolTableType.FUNCTION]
    assert funcs
    assert isinstance(funcs[0], symtable.Function)

def test_class_child_is_class_instance_s0_22_s0_22_s0_22_s0_22():
    top = _top()
    classes = [c for c in top.get_children() if c.get_type() == symtable.SymbolTableType.CLASS]
    assert classes
    assert isinstance(classes[0], symtable.Class)

def test_child_repr_contains_name_s0_23_s0_23_s0_23_s0_23():
    top = _top()
    funcs = [c for c in top.get_children() if c.get_name() == 'foo']
    assert funcs
    assert 'foo' in repr(funcs[0])

def test_symbol_table_type_values_s0_24_s0_24_s0_24_s0_24():
    assert symtable.SymbolTableType.MODULE == 'module'
    assert symtable.SymbolTableType.FUNCTION == 'function'
    assert symtable.SymbolTableType.CLASS == 'class'
    assert symtable.SymbolTableType.ANNOTATION == 'annotation'

def _get_function(src=SIMPLE_SRC, name='foo'):
    top = _top(src)
    for c in top.get_children():
        if c.get_name() == name and isinstance(c, symtable.Function):
            return c
    raise AssertionError(f'function {name!r} not found')

def test_function_get_type_s0_25_s0_25_s0_25_s0_25():
    fn = _get_function()
    assert fn.get_type() == symtable.SymbolTableType.FUNCTION

def test_function_is_optimized_s0_26_s0_26_s0_26_s0_26():
    fn = _get_function()
    assert fn.is_optimized() is True

def test_function_get_parameters_s0_27_s0_27_s0_27_s0_27():
    fn = _get_function()
    params = fn.get_parameters()
    assert set(params) == {'a', 'b'}

def test_function_get_locals_s0_28_s0_28_s0_28_s0_28():
    fn = _get_function()
    locals_ = fn.get_locals()
    assert 'c' in locals_

def test_function_get_globals_s0_29_s0_29_s0_29_s0_29():
    src = '\ndef f():\n    return some_global\n'
    fn = _get_function(src, 'f')
    assert 'some_global' in fn.get_globals()

def test_function_get_frees_s0_30_s0_30_s0_30_s0_30():
    src = '\ndef outer():\n    x = 1\n    def inner():\n        return x\n    return inner\n'
    top = _top(src)
    outer = [c for c in top.get_children() if c.get_name() == 'outer'][0]
    inner = [c for c in outer.get_children() if c.get_name() == 'inner'][0]
    assert 'x' in inner.get_frees()

def test_function_get_nonlocals_s0_31_s0_31_s0_31_s0_31():
    src = '\ndef outer():\n    x = 1\n    def inner():\n        nonlocal x\n        x = 2\n    return inner\n'
    top = _top(src)
    outer = [c for c in top.get_children() if c.get_name() == 'outer'][0]
    inner = [c for c in outer.get_children() if c.get_name() == 'inner'][0]
    assert 'x' in inner.get_nonlocals()

def test_function_parameters_cached_s0_32_s0_32_s0_32_s0_32():
    fn = _get_function()
    assert fn.get_parameters() is fn.get_parameters()

def _get_class(src=SIMPLE_SRC, name='Bar'):
    top = _top(src)
    for c in top.get_children():
        if c.get_name() == name and isinstance(c, symtable.Class):
            return c
    raise AssertionError(f'class {name!r} not found')

def test_class_get_type_s0_33_s0_33_s0_33_s0_33():
    cls = _get_class()
    assert cls.get_type() == symtable.SymbolTableType.CLASS

def test_class_get_methods_s0_34_s0_34_s0_34_s0_34():
    cls = _get_class()
    methods = cls.get_methods()
    assert 'method' in methods

def test_class_methods_cached_s0_35_s0_35_s0_35_s0_35():
    cls = _get_class()
    assert cls.get_methods() is cls.get_methods()

def test_symbol_get_name_s0_36_s0_36_s0_36_s0_36():
    top = _top()
    assert top.lookup('x').get_name() == 'x'

def test_symbol_is_assigned_s0_37_s0_37_s0_37_s0_37():
    top = _top()
    assert top.lookup('x').is_assigned() is True

def test_symbol_is_referenced_s0_38_s0_38_s0_38_s0_38():
    top = _top()
    assert top.lookup('x').is_referenced() is True

def test_symbol_is_parameter_s0_39_s0_39_s0_39_s0_39():
    fn = _get_function()
    assert fn.lookup('a').is_parameter() is True
    assert fn.lookup('c').is_parameter() is False

def test_symbol_is_local_in_function_s0_40_s0_40_s0_40_s0_40():
    fn = _get_function()
    assert fn.lookup('c').is_local() is True

def test_symbol_is_global_implicit_s0_41_s0_41_s0_41_s0_41():
    src = '\ndef f():\n    return some_global\n'
    fn = _get_function(src, 'f')
    assert fn.lookup('some_global').is_global() is True

def test_symbol_is_declared_global_s0_42_s0_42_s0_42_s0_42():
    src = '\ndef f():\n    global g\n    g = 1\n'
    fn = _get_function(src, 'f')
    assert fn.lookup('g').is_declared_global() is True

def test_symbol_is_nonlocal_s0_43_s0_43_s0_43_s0_43():
    src = '\ndef outer():\n    x = 1\n    def inner():\n        nonlocal x\n        x = 2\n    return inner\n'
    top = _top(src)
    outer = [c for c in top.get_children() if c.get_name() == 'outer'][0]
    inner = [c for c in outer.get_children() if c.get_name() == 'inner'][0]
    assert inner.lookup('x').is_nonlocal() is True

def test_symbol_is_free_s0_44_s0_44_s0_44_s0_44():
    src = '\ndef outer():\n    x = 1\n    def inner():\n        return x\n    return inner\n'
    top = _top(src)
    outer = [c for c in top.get_children() if c.get_name() == 'outer'][0]
    inner = [c for c in outer.get_children() if c.get_name() == 'inner'][0]
    assert inner.lookup('x').is_free() is True

def test_symbol_is_imported_s0_45_s0_45_s0_45_s0_45():
    src = 'import os\n'
    top = _top(src)
    assert top.lookup('os').is_imported() is True

def test_symbol_is_annotated_s0_46_s0_46_s0_46_s0_46():
    src = 'x: int = 1\n'
    top = _top(src)
    assert top.lookup('x').is_annotated() is True

def test_symbol_is_namespace_for_function_s0_47_s0_47_s0_47_s0_47():
    top = _top()
    sym = top.lookup('foo')
    assert sym.is_namespace() is True
    assert len(sym.get_namespaces()) == 1

def test_symbol_get_namespace_returns_table_s0_48_s0_48_s0_48_s0_48():
    top = _top()
    sym = top.lookup('foo')
    ns = sym.get_namespace()
    assert isinstance(ns, symtable.SymbolTable)
    assert ns.get_name() == 'foo'

def test_symbol_get_namespace_raises_when_none_s0_49_s0_49_s0_49_s0_49():
    top = _top()
    with pytest.raises(ValueError):
        top.lookup('x').get_namespace()

def test_symbol_get_namespaces_empty_for_plain_var_s0_50_s0_50_s0_50_s0_50():
    top = _top()
    assert top.lookup('x').get_namespaces() == ()

def test_symbol_repr_contains_name_s0_51_s0_51_s0_51_s0_51():
    top = _top()
    assert 'x' in repr(top.lookup('x'))

def test_symbol_module_scope_is_local_s0_52_s0_52_s0_52_s0_52():
    top = _top()
    assert top.lookup('x').is_local() is True

def test_factory_memoizes_children_s0_53_s0_53_s0_53_s0_53():
    top = _top()
    children1 = top.get_children()
    children2 = top.get_children()
    for a, b in zip(children1, children2):
        assert a is b

def test_all_exports_s0_54_s0_54_s0_54_s0_54():
    for name in ('symtable', 'SymbolTableType', 'SymbolTable', 'Class', 'Function', 'Symbol'):
        assert name in symtable.__all__
        assert hasattr(symtable, name)
import pytest
import symtable

def _top_s1(code, filename='<test>', mode='exec'):
    return symtable.symtable(code, filename, mode)

def test_symtable_empty_source_s1_1_s0_55_s0_55_s0_55():
    st = _top_s1('')
    assert st.get_type() == 'module'
    assert st.get_name() == 'top'
    assert list(st.get_identifiers()) == []

def test_symtable_whitespace_only_s1_2_s0_56_s0_56_s0_56():
    st = _top_s1('   \n\t\n  ')
    assert list(st.get_identifiers()) == []

def test_symtable_comment_only_s1_3_s0_57_s0_57_s0_57():
    st = _top_s1('# just a comment\n# another\n')
    assert list(st.get_identifiers()) == []

def test_symtable_eval_mode_s1_4_s0_58_s0_58_s0_58():
    st = _top_s1('1 + 2', mode='eval')
    assert st.get_type() == 'module'

def test_symtable_single_mode_s1_5_s0_59_s0_59_s0_59():
    st = _top_s1('x = 1', mode='single')
    assert st.get_type() == 'module'

def test_symtable_invalid_mode_raises_s1_6_s0_60_s0_60_s0_60():
    with pytest.raises((ValueError, SyntaxError)):
        symtable.symtable('x = 1', '<test>', 'bogus')

def test_symtable_syntax_error_raises_s1_7_s0_61_s0_61_s0_61():
    with pytest.raises(SyntaxError):
        symtable.symtable('def f(:\n', '<test>', 'exec')

def test_symtable_filename_preserved_s1_8_s0_62_s0_62_s0_62():
    st = _top_s1('x = 1', filename='myfile.py')
    assert 'myfile.py' in repr(st)

def test_symbol_table_type_is_strenum_s1_9_s0_63_s0_63_s0_63():
    from enum import StrEnum
    assert issubclass(symtable.SymbolTableType, StrEnum)

def test_symbol_table_type_values_s1_10_s0_64_s0_64_s0_64():
    assert symtable.SymbolTableType.MODULE == 'module'
    assert symtable.SymbolTableType.FUNCTION == 'function'
    assert symtable.SymbolTableType.CLASS == 'class'
    assert symtable.SymbolTableType.ANNOTATION == 'annotation'
    assert symtable.SymbolTableType.TYPE_ALIAS == 'type alias'
    assert symtable.SymbolTableType.TYPE_PARAMETERS == 'type parameters'
    assert symtable.SymbolTableType.TYPE_VARIABLE == 'type variable'

def test_get_id_is_int_s1_11_s0_65_s0_65_s0_65():
    st = _top_s1('x = 1')
    assert isinstance(st.get_id(), int)

def test_get_lineno_nonnegative_s1_12_s0_66_s0_66_s0_66():
    st = _top_s1('\n\nx = 1')
    assert st.get_lineno() >= 0

def test_is_optimized_module_false_s1_13_s0_67_s0_67_s0_67():
    st = _top_s1('x = 1')
    assert st.is_optimized() is False

def test_is_optimized_function_true_s1_14_s0_68_s0_68_s0_68():
    st = _top_s1('def f():\n    x = 1\n')
    fn = st.lookup('f').get_namespace()
    assert fn.is_optimized() is True

def test_is_nested_top_level_false_s1_15_s0_69_s0_69_s0_69():
    st = _top_s1('x = 1')
    assert st.is_nested() is False

def test_is_nested_function_true_s1_16_s0_70_s0_70_s0_70():
    st = _top_s1('def outer():\n    def inner():\n        pass\n')
    outer = st.lookup('outer').get_namespace()
    inner = outer.lookup('inner').get_namespace()
    assert inner.is_nested() is True

def test_has_children_false_for_leaf_s1_17_s0_71_s0_71_s0_71():
    st = _top_s1('x = 1')
    assert st.has_children() is False

def test_has_children_true_for_module_with_function_s1_18_s0_72_s0_72_s0_72():
    st = _top_s1('def f():\n    pass\n')
    assert st.has_children() is True

def test_get_children_returns_list_s1_19_s0_73_s0_73_s0_73():
    st = _top_s1('def f():\n    pass\n')
    children = st.get_children()
    assert isinstance(children, list)
    assert len(children) == 1

def test_get_children_empty_s1_20_s0_74_s0_74_s0_74():
    st = _top_s1('x = 1')
    assert st.get_children() == []

def test_get_identifiers_is_view_s1_21_s0_75_s0_75_s0_75():
    st = _top_s1('x = 1\ny = 2\n')
    idents = st.get_identifiers()
    assert 'x' in idents
    assert 'y' in idents

def test_lookup_missing_name_raises_keyerror_s1_22_s0_76_s0_76_s0_76():
    st = _top_s1('x = 1')
    with pytest.raises(KeyError):
        st.lookup('nonexistent')

def test_lookup_caches_symbol_s1_23_s0_77_s0_77_s0_77():
    st = _top_s1('x = 1')
    s1 = st.lookup('x')
    s2 = st.lookup('x')
    assert s1 is s2

def test_get_symbols_returns_list_of_symbols_s1_24_s0_78_s0_78_s0_78():
    st = _top_s1('x = 1\ny = 2\n')
    syms = st.get_symbols()
    assert isinstance(syms, list)
    assert all((isinstance(s, symtable.Symbol) for s in syms))

def test_repr_module_top_s1_25_s0_79_s0_79_s0_79():
    st = _top_s1('x = 1', filename='foo.py')
    r = repr(st)
    assert 'SymbolTable for module' in r
    assert 'foo.py' in r

def test_repr_function_s1_26_s0_80_s0_80_s0_80():
    st = _top_s1('def f():\n    pass\n')
    fn = st.lookup('f').get_namespace()
    r = repr(fn)
    assert 'Function' in r
    assert 'f' in r

def test_repr_class_s1_27_s0_81_s0_81_s0_81():
    st = _top_s1('class C:\n    pass\n')
    cls = st.lookup('C').get_namespace()
    r = repr(cls)
    assert 'Class' in r
    assert 'C' in r

def test_factory_memoization_same_object_s1_28_s0_82_s0_82_s0_82():
    st = _top_s1('def f():\n    pass\n')
    a = st.lookup('f').get_namespace()
    b = st.lookup('f').get_namespace()
    assert a is b

def test_function_get_parameters_s1_29_s0_83_s0_83_s0_83():
    st = _top_s1('def f(a, b, c=1):\n    pass\n')
    fn = st.lookup('f').get_namespace()
    params = fn.get_parameters()
    assert set(params) == {'a', 'b', 'c'}

def test_function_get_parameters_empty_s1_30_s0_84_s0_84_s0_84():
    st = _top_s1('def f():\n    pass\n')
    fn = st.lookup('f').get_namespace()
    assert fn.get_parameters() == ()

def test_function_get_locals_s1_31_s0_85_s0_85_s0_85():
    st = _top_s1('def f():\n    x = 1\n    y = 2\n')
    fn = st.lookup('f').get_namespace()
    locals_ = fn.get_locals()
    assert 'x' in locals_
    assert 'y' in locals_

def test_function_get_globals_s1_32_s0_86_s0_86_s0_86():
    st = _top_s1('def f():\n    return g\n')
    fn = st.lookup('f').get_namespace()
    assert 'g' in fn.get_globals()

def test_function_get_nonlocals_s1_33_s0_87_s0_87_s0_87():
    st = _top_s1('def outer():\n    x = 1\n    def inner():\n        nonlocal x\n        x = 2\n')
    outer = st.lookup('outer').get_namespace()
    inner = outer.lookup('inner').get_namespace()
    assert 'x' in inner.get_nonlocals()

def test_function_get_frees_s1_34_s0_88_s0_88_s0_88():
    st = _top_s1('def outer():\n    x = 1\n    def inner():\n        return x\n')
    outer = st.lookup('outer').get_namespace()
    inner = outer.lookup('inner').get_namespace()
    assert 'x' in inner.get_frees()

def test_function_get_frees_empty_s1_35_s0_89_s0_89_s0_89():
    st = _top_s1('def f():\n    x = 1\n    return x\n')
    fn = st.lookup('f').get_namespace()
    assert fn.get_frees() == ()

def test_function_caches_parameters_s1_36_s0_90_s0_90_s0_90():
    st = _top_s1('def f(a):\n    pass\n')
    fn = st.lookup('f').get_namespace()
    assert fn.get_parameters() is fn.get_parameters()

def test_class_get_methods_s1_37_s0_91_s0_91_s0_91():
    st = _top_s1('class C:\n    def m(self):\n        pass\n    def n(self):\n        pass\n')
    cls = st.lookup('C').get_namespace()
    methods = cls.get_methods()
    assert set(methods) == {'m', 'n'}

def test_class_get_methods_empty_s1_38_s0_92_s0_92_s0_92():
    st = _top_s1('class C:\n    x = 1\n')
    cls = st.lookup('C').get_namespace()
    assert cls.get_methods() == ()

def test_class_get_methods_cached_s1_39_s0_93_s0_93_s0_93():
    st = _top_s1('class C:\n    def m(self):\n        pass\n')
    cls = st.lookup('C').get_namespace()
    assert cls.get_methods() is cls.get_methods()

def test_symbol_is_parameter_s1_40_s0_94_s0_94_s0_94():
    st = _top_s1('def f(a):\n    pass\n')
    fn = st.lookup('f').get_namespace()
    assert fn.lookup('a').is_parameter() is True

def test_symbol_is_not_parameter_s1_41_s0_95_s0_95_s0_95():
    st = _top_s1('def f():\n    x = 1\n')
    fn = st.lookup('f').get_namespace()
    assert fn.lookup('x').is_parameter() is False

def test_symbol_is_referenced_s1_42_s0_96_s0_96_s0_96():
    st = _top_s1('x = 1\nprint(x)\n')
    assert st.lookup('x').is_referenced() is True

def test_symbol_is_not_referenced_s1_43_s0_97_s0_97_s0_97():
    st = _top_s1('x = 1\n')
    assert st.lookup('x').is_referenced() is False

def test_symbol_is_global_implicit_s1_44_s0_98_s0_98_s0_98():
    st = _top_s1('def f():\n    return g\n')
    fn = st.lookup('f').get_namespace()
    assert fn.lookup('g').is_global() is True

def test_symbol_is_declared_global_s1_45_s0_99_s0_99_s0_99():
    st = _top_s1('def f():\n    global g\n    g = 1\n')
    fn = st.lookup('f').get_namespace()
    assert fn.lookup('g').is_declared_global() is True

def test_symbol_is_not_declared_global_s1_46_s0_100_s0_100_s0_100():
    st = _top_s1('def f():\n    return g\n')
    fn = st.lookup('f').get_namespace()
    assert fn.lookup('g').is_declared_global() is False

def test_symbol_is_local_s1_47_s0_101_s0_101_s0_101():
    st = _top_s1('def f():\n    x = 1\n')
    fn = st.lookup('f').get_namespace()
    assert fn.lookup('x').is_local() is True

def test_symbol_is_annotated_s1_48_s0_102_s0_102_s0_102():
    st = _top_s1('x: int = 1\n')
    assert st.lookup('x').is_annotated() is True

def test_symbol_is_not_annotated_s1_49_s0_103_s0_103_s0_103():
    st = _top_s1('x = 1\n')
    assert st.lookup('x').is_annotated() is False

def test_symbol_is_free_s1_50_s0_104_s0_104_s0_104():
    st = _top_s1('def outer():\n    x = 1\n    def inner():\n        return x\n')
    outer = st.lookup('outer').get_namespace()
    inner = outer.lookup('inner').get_namespace()
    assert inner.lookup('x').is_free() is True

def test_symbol_is_imported_s1_51_s0_105_s0_105_s0_105():
    st = _top_s1('import os\n')
    assert st.lookup('os').is_imported() is True

def test_symbol_is_not_imported_s1_52_s0_106_s0_106_s0_106():
    st = _top_s1('x = 1\n')
    assert st.lookup('x').is_imported() is False

def test_symbol_is_assigned_s1_53_s0_107_s0_107_s0_107():
    st = _top_s1('x = 1\n')
    assert st.lookup('x').is_assigned() is True

def test_symbol_is_nonlocal_s1_54_s0_108_s0_108_s0_108():
    st = _top_s1('def outer():\n    x = 1\n    def inner():\n        nonlocal x\n        x = 2\n')
    outer = st.lookup('outer').get_namespace()
    inner = outer.lookup('inner').get_namespace()
    assert inner.lookup('x').is_nonlocal() is True

def test_symbol_is_not_nonlocal_s1_55_s0_109_s0_109_s0_109():
    st = _top_s1('def f():\n    x = 1\n')
    fn = st.lookup('f').get_namespace()
    assert fn.lookup('x').is_nonlocal() is False

def test_symbol_is_namespace_for_function_s1_56_s0_110_s0_110_s0_110():
    st = _top_s1('def f():\n    pass\n')
    assert st.lookup('f').is_namespace() is True

def test_symbol_is_namespace_for_class_s1_57_s0_111_s0_111_s0_111():
    st = _top_s1('class C:\n    pass\n')
    assert st.lookup('C').is_namespace() is True

def test_symbol_is_not_namespace_for_variable_s1_58_s0_112_s0_112_s0_112():
    st = _top_s1('x = 1\n')
    assert st.lookup('x').is_namespace() is False

def test_symbol_get_namespaces_single_s1_59_s0_113_s0_113_s0_113():
    st = _top_s1('def f():\n    pass\n')
    ns = st.lookup('f').get_namespaces()
    assert len(ns) == 1

def test_symbol_get_namespace_single_s1_60_s0_114_s0_114_s0_114():
    st = _top_s1('def f():\n    pass\n')
    ns = st.lookup('f').get_namespace()
    assert isinstance(ns, symtable.Function)

def test_symbol_get_namespace_no_namespaces_raises_s1_61_s0_115_s0_115_s0_115():
    st = _top_s1('x = 1\n')
    with pytest.raises(ValueError):
        st.lookup('x').get_namespace()

def test_symbol_get_namespace_multiple_raises_s1_62_s0_116_s0_116_s0_116():
    st = _top_s1('def f():\n    pass\nclass f:\n    pass\n')
    sym = st.lookup('f')
    if len(sym.get_namespaces()) > 1:
        with pytest.raises(ValueError):
            sym.get_namespace()

def test_symbol_repr_contains_name_s1_63_s0_117_s0_117_s0_117():
    st = _top_s1('x = 1\n')
    r = repr(st.lookup('x'))
    assert 'x' in r
    assert 'symbol' in r

def test_symbol_get_name_s1_64_s0_118_s0_118_s0_118():
    st = _top_s1('x = 1\n')
    assert st.lookup('x').get_name() == 'x'

def test_module_scope_symbol_is_global_s1_65_s0_119_s0_119_s0_119():
    st = _top_s1('x = 1\n')
    assert st.lookup('x').is_global() is True

def test_module_scope_symbol_is_local_s1_66_s0_120_s0_120_s0_120():
    st = _top_s1('x = 1\n')
    assert st.lookup('x').is_local() is True

def test_symbol_constructor_default_namespaces_s1_67_s0_121_s0_121_s0_121():
    s = symtable.Symbol('x', 0)
    assert s.get_namespaces() == ()
    assert s.is_namespace() is False

def test_symbol_constructor_with_namespaces_s1_68_s0_122_s0_122_s0_122():
    s = symtable.Symbol('x', 0, namespaces=('ns',))
    assert s.get_namespaces() == ('ns',)
    assert s.is_namespace() is True

def test_symbol_constructor_module_scope_flag_s1_69_s0_123_s0_123_s0_123():
    s = symtable.Symbol('x', symtable.DEF_BOUND, module_scope=True)
    assert s.is_global() is True
    assert s.is_local() is True

def test_all_exports_s1_70_s0_124_s0_124_s0_124():
    expected = {'symtable', 'SymbolTableType', 'SymbolTable', 'Class', 'Function', 'Symbol'}
    assert set(symtable.__all__) == expected

def test_function_subclass_of_symboltable_s1_71_s0_125_s0_125_s0_125():
    assert issubclass(symtable.Function, symtable.SymbolTable)

def test_class_subclass_of_symboltable_s1_72_s0_126_s0_126_s0_126():
    assert issubclass(symtable.Class, symtable.SymbolTable)

def test_nested_class_methods_s1_73_s0_127_s0_127_s0_127():
    st = _top_s1('class Outer:\n    class Inner:\n        def m(self):\n            pass\n')
    outer = st.lookup('Outer').get_namespace()
    inner = outer.lookup('Inner').get_namespace()
    assert 'm' in inner.get_methods()

def test_lambda_creates_function_table_s1_74_s0_128_s0_128_s0_128():
    st = _top_s1('f = lambda x: x + 1\n')
    children = st.get_children()
    fn_children = [c for c in children if c.get_type() == 'function']
    assert len(fn_children) == 1
    fn = fn_children[0]
    assert 'x' in fn.get_parameters()

def test_list_comprehension_scope_s1_75_s0_129_s0_129_s0_129():
    st = _top_s1('result = [i for i in range(3)]\n')
    assert st.get_type() == 'module'
    assert 'result' in st.get_identifiers()

def test_generator_expression_scope_s1_76_s0_130_s0_130_s0_130():
    st = _top_s1('g = (i for i in range(3))\n')
    children = st.get_children()
    assert len(children) >= 1

def test_multiple_children_s1_77_s0_131_s0_131_s0_131():
    st = _top_s1('def a():\n    pass\ndef b():\n    pass\nclass C:\n    pass\n')
    children = st.get_children()
    assert len(children) == 3

def test_get_type_module_s1_78_s0_132_s0_132_s0_132():
    st = _top_s1('x = 1\n')
    assert st.get_type() == symtable.SymbolTableType.MODULE

def test_get_type_function_s1_79_s0_133_s0_133_s0_133():
    st = _top_s1('def f():\n    pass\n')
    fn = st.lookup('f').get_namespace()
    assert fn.get_type() == symtable.SymbolTableType.FUNCTION

def test_get_type_class_s1_80_s0_134_s0_134_s0_134():
    st = _top_s1('class C:\n    pass\n')
    cls = st.lookup('C').get_namespace()
    assert cls.get_type() == symtable.SymbolTableType.CLASS

def test_symbol_flags_str_yields_strings_s1_81_s0_135_s0_135_s0_135():
    st = _top_s1('x = 1\n')
    sym = st.lookup('x')
    flags = list(sym._flags_str())
    assert all((isinstance(f, str) for f in flags))

def test_symbol_scope_str_returns_string_s1_82_s0_136_s0_136_s0_136():
    st = _top_s1('x = 1\n')
    sym = st.lookup('x')
    assert isinstance(sym._scope_str(), str)
import io
import sys
import symtable
import pytest

def test_main_nested_indentation_increases_s1_1_s0_137_s0_137(monkeypatch, capsys):
    src = 'def f():\n    def g():\n        pass\n'
    monkeypatch.setattr(sys, 'stdin', io.StringIO(src))
    symtable.main(['-'])
    out = capsys.readouterr().out
    lines = out.splitlines()
    g_lines = [l for l in lines if 'symbol table for' in l and "'g'" in l]
    assert len(g_lines) == 1
    g_line = g_lines[0]
    assert g_line.startswith('        symbol table for'), f'Expected nested symbol table to be indented by 8 spaces, got: {g_line!r}'
import symtable

def test_get_type_type_parameters_s1_78_s0_132_s1_1_s0_138():
    st = symtable.symtable('class C[T]:\n    pass\n', '<test>', 'exec')
    cls = st.lookup('C').get_namespace()
    assert cls.get_type() == symtable.SymbolTableType.TYPE_PARAMETERS

# === Segment 1 ===
import symtable

def test_get_locals_includes_cell_variables_s1_1():
    src = 'def outer():\n    x = 1\n    def inner():\n        return x\n    return inner\n'
    st = symtable.symtable(src, '<test>', 'exec')
    outer = st.lookup('outer').get_namespace()
    locals_tuple = outer.get_locals()
    assert 'x' in locals_tuple
