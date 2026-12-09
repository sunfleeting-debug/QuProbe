# === Segment 0 ===
import os
import sys
import textwrap
import pytest
import pyclbr

@pytest.fixture(autouse=True)
def clear_module_cache():
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()

@pytest.fixture
def sample_module(tmp_path):
    """Create a sample module on disk and return (name, dir)."""
    src = textwrap.dedent('\n        """Sample module docstring."""\n        import os\n\n        CONSTANT = 42\n\n        def top_level_func(a, b=1):\n            return a + b\n\n        async def top_level_async():\n            pass\n\n        class Base:\n            def base_method(self):\n                pass\n\n        class Derived(Base):\n            attr = 1\n\n            def __init__(self):\n                pass\n\n            def method(self):\n                def nested():\n                    pass\n                return nested\n\n            class Inner:\n                def inner_method(self):\n                    pass\n        ')
    p = tmp_path / 'sample_mod.py'
    p.write_text(src)
    return ('sample_mod', str(tmp_path))

def test_readmodule_returns_only_classes_s0_1_s0_1_s0_1_s0_1_s0_1(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule(name, [path])
    assert set(result) == {'Base', 'Derived'}
    for value in result.values():
        assert isinstance(value, pyclbr.Class)

def test_readmodule_ex_returns_classes_and_functions_s0_2_s0_2_s0_2_s0_2_s0_2(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    assert 'Base' in result
    assert 'Derived' in result
    assert 'top_level_func' in result
    assert 'top_level_async' in result
    assert isinstance(result['top_level_func'], pyclbr.Function)
    assert isinstance(result['top_level_async'], pyclbr.Function)
    assert result['top_level_async'].is_async is True
    assert result['top_level_func'].is_async is False

def test_class_attributes_s0_3_s0_3_s0_3_s0_3_s0_3(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    derived = result['Derived']
    assert derived.name == 'Derived'
    assert derived.module == name
    assert derived.file.endswith('sample_mod.py')
    assert derived.lineno > 0
    assert derived.end_lineno >= derived.lineno
    assert derived.parent is None
    assert result['Base'] in derived.super
    assert 'method' in derived.methods
    assert '__init__' in derived.methods
    assert 'Inner' in derived.children

def test_function_attributes_s0_4_s0_4_s0_4_s0_4_s0_4(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    func = result['top_level_func']
    assert func.name == 'top_level_func'
    assert func.module == name
    assert func.parent is None
    assert func.lineno > 0
    assert func.end_lineno >= func.lineno

def test_nested_class_and_method_s0_5_s0_5_s0_5_s0_5_s0_5(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    derived = result['Derived']
    inner = derived.children['Inner']
    assert isinstance(inner, pyclbr.Class)
    assert inner.parent is derived
    assert 'inner_method' in inner.methods

def test_nested_function_inside_method_s0_6_s0_6_s0_6_s0_6_s0_6(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    derived = result['Derived']
    method = derived.children['method']
    assert isinstance(method, pyclbr.Function)
    assert method.parent is derived
    assert 'nested' in method.children

def test_readmodule_missing_module_raises_s0_7_s0_7_s0_7_s0_7_s0_7():
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule('definitely_not_a_real_module_xyz', [])

def test_readmodule_ex_missing_module_raises_s0_8_s0_8_s0_8_s0_8_s0_8():
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule_ex('definitely_not_a_real_module_xyz', [])

def test_readmodule_caches_results_s0_9_s0_9_s0_9_s0_9_s0_9(sample_module):
    name, path = sample_module
    first = pyclbr.readmodule_ex(name, [path])
    second = pyclbr.readmodule_ex(name, [path])
    assert first is second

def test_readmodule_builtin_module_s0_10_s0_10_s0_10_s0_10_s0_10():
    result = pyclbr.readmodule('sys')
    assert result == {}

def test_readmodule_ex_builtin_module_s0_11_s0_11_s0_11_s0_11_s0_11():
    result = pyclbr.readmodule_ex('sys')
    assert result == {}

def test_class_default_super_is_list_s0_12_s0_12_s0_12_s0_12_s0_12():
    cls = pyclbr.Class('mod', 'C', None, 'file.py', 1)
    assert cls.super == []
    assert cls.methods == {}
    assert cls.children == {}

def test_function_defaults_s0_13_s0_13_s0_13_s0_13_s0_13():
    func = pyclbr.Function('mod', 'f', 'file.py', 1)
    assert func.is_async is False
    assert func.parent is None
    assert func.children == {}

def test_function_attached_to_class_parent_s0_14_s0_14_s0_14_s0_14_s0_14():
    cls = pyclbr.Class('mod', 'C', [], 'file.py', 1)
    func = pyclbr.Function('mod', 'm', 'file.py', 2, parent=cls)
    assert cls.methods['m'] == 2
    assert cls.children['m'] is func

def test_class_attached_to_parent_s0_15_s0_15_s0_15_s0_15_s0_15():
    parent = pyclbr.Class('mod', 'Outer', [], 'file.py', 1)
    child = pyclbr.Class('mod', 'Inner', [], 'file.py', 2, parent=parent)
    assert parent.children['Inner'] is child
    assert child.parent is parent

def test_readmodule_ex_imported_names_s0_16_s0_16_s0_16_s0_16_s0_16(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    assert 'Base' in result
    assert 'Derived' in result

def test_readmodule_ex_from_import_s0_17_s0_17_s0_17_s0_17_s0_17(tmp_path):
    (tmp_path / 'helper.py').write_text('def helper_func():\n    pass\n')
    src = textwrap.dedent('\n        from helper import helper_func\n        from helper import helper_func as hf\n        ')
    p = tmp_path / 'imports_mod.py'
    p.write_text(src)
    result = pyclbr.readmodule_ex('imports_mod', [str(tmp_path)])
    assert 'helper_func' in result
    assert 'hf' in result

def test_readmodule_ex_star_import_s0_18_s0_18_s0_18_s0_18_s0_18(tmp_path):
    (tmp_path / 'helper2.py').write_text('def public_a():\n    pass\ndef public_b():\n    pass\ndef _private():\n    pass\n')
    src = textwrap.dedent('\n        from helper2 import *\n        ')
    p = tmp_path / 'star_mod.py'
    p.write_text(src)
    result = pyclbr.readmodule_ex('star_mod', [str(tmp_path)])
    assert 'public_a' in result
    assert 'public_b' in result
    assert '_private' not in result

def test_readmodule_ex_syntax_error_s0_19_s0_19_s0_19_s0_19_s0_19(tmp_path):
    p = tmp_path / 'bad_mod.py'
    p.write_text('def broken(:\n')
    with pytest.raises(SyntaxError):
        pyclbr.readmodule_ex('bad_mod', [str(tmp_path)])

def test_readmodule_ex_submodule_s0_20_s0_20_s0_20_s0_20_s0_20(tmp_path):
    pkg = tmp_path / 'pkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'sub.py').write_text('class SubClass:\n    pass\n')
    result = pyclbr.readmodule_ex('pkg.sub', [str(tmp_path)])
    assert 'SubClass' in result

def test_readmodule_ex_submodule_no_package_s0_21_s0_21_s0_21_s0_21_s0_21(tmp_path):
    (tmp_path / 'pkg.py').write_text('x = 1\n')
    with pytest.raises(ImportError):
        pyclbr.readmodule_ex('pkg.sub', [str(tmp_path)])

def test_class_super_resolved_to_class_object_s0_22_s0_22_s0_22_s0_22_s0_22(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    derived = result['Derived']
    assert result['Base'] in derived.super

def test_readmodule_ex_returns_dict_s0_23_s0_23_s0_23_s0_23_s0_23(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    assert isinstance(result, dict)

def test_readmodule_returns_dict_s0_24_s0_24_s0_24_s0_24_s0_24(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule(name, [path])
    assert isinstance(result, dict)

def test_readmodule_ex_path_default_s0_25_s0_25_s0_25_s0_25_s0_25(sample_module, monkeypatch):
    name, path = sample_module
    monkeypatch.syspath_prepend(path)
    result = pyclbr.readmodule_ex(name)
    assert 'Base' in result
import os
import sys
import textwrap
import importlib.util
import pytest
import pyclbr

@pytest.fixture(autouse=True)
def clear_module_cache_s1():
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()

def _write_module(tmp_path, name, source):
    p = tmp_path / (name + '.py')
    p.write_text(textwrap.dedent(source))
    return str(tmp_path)

def test_readmodule_returns_only_classes_s1_1_s0_26_s0_26_s0_26_s0_26(tmp_path):
    path = _write_module(tmp_path, 'mod_a', '\n        class A:\n            pass\n\n        def func():\n            pass\n\n        class B(A):\n            def method(self):\n                pass\n    ')
    res = pyclbr.readmodule('mod_a', [path])
    assert set(res) == {'A', 'B'}
    assert all((isinstance(v, pyclbr.Class) for v in res.values()))

def test_readmodule_ex_includes_functions_s1_2_s0_27_s0_27_s0_27_s0_27(tmp_path):
    path = _write_module(tmp_path, 'mod_b', '\n        def top():\n            pass\n\n        class C:\n            def m(self):\n                pass\n    ')
    res = pyclbr.readmodule_ex('mod_b', [path])
    assert 'top' in res
    assert isinstance(res['top'], pyclbr.Function)
    assert res['top'].is_async is False
    assert 'C' in res
    assert 'm' in res['C'].methods

def test_async_function_flag_s1_3_s0_28_s0_28_s0_28_s0_28(tmp_path):
    path = _write_module(tmp_path, 'mod_async', '\n        async def coro():\n            pass\n\n        class K:\n            async def amethod(self):\n                pass\n    ')
    res = pyclbr.readmodule_ex('mod_async', [path])
    assert res['coro'].is_async is True
    assert 'amethod' in res['K'].methods

def test_nested_class_and_function_children_s1_4_s0_29_s0_29_s0_29_s0_29(tmp_path):
    path = _write_module(tmp_path, 'mod_nested', '\n        class Outer:\n            class Inner:\n                def deep(self):\n                    pass\n\n            def method(self):\n                def local():\n                    pass\n                return local\n    ')
    res = pyclbr.readmodule_ex('mod_nested', [path])
    outer = res['Outer']
    assert 'Inner' in outer.children
    assert 'method' in outer.children
    inner = outer.children['Inner']
    assert 'deep' in inner.methods
    method = outer.children['method']
    assert 'local' in method.children

def test_end_lineno_populated_s1_5_s0_30_s0_30_s0_30_s0_30(tmp_path):
    path = _write_module(tmp_path, 'mod_lines', '\n        class X:\n            def m(self):\n                pass\n    ')
    res = pyclbr.readmodule_ex('mod_lines', [path])
    x = res['X']
    assert x.lineno == 2
    assert x.end_lineno == 4
    assert x.children['m'].end_lineno == 4

def test_module_not_found_raises_s1_6_s0_31_s0_31_s0_31_s0_31(tmp_path):
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule_ex('definitely_not_a_real_module_xyz', [str(tmp_path)])

def test_builtin_module_returns_empty_s1_7_s0_32_s0_32_s0_32_s0_32():
    res = pyclbr.readmodule_ex('sys')
    assert res == {}

def test_dotted_module_missing_package_raises_s1_8_s0_33_s0_33_s0_33_s0_33(tmp_path):
    with pytest.raises(ImportError):
        pyclbr.readmodule_ex('nonexistent_pkg_xyz.sub', [str(tmp_path)])

def test_dotted_module_resolves_submodule_s1_9_s0_34_s0_34_s0_34_s0_34(tmp_path):
    pkg = tmp_path / 'pkg_xyz'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'sub.py').write_text('class Sub:\n    pass\n')
    res = pyclbr.readmodule_ex('pkg_xyz.sub', [str(tmp_path)])
    assert 'Sub' in res

def test_import_statement_pulls_in_module_s1_10_s0_35_s0_35_s0_35_s0_35(tmp_path):
    _write_module(tmp_path, 'imported_mod', '\n        class Imported:\n            pass\n    ')
    path = _write_module(tmp_path, 'importer', '\n        import imported_mod\n\n        class Local:\n            pass\n    ')
    res = pyclbr.readmodule_ex('importer', [path])
    assert 'Local' in res
    assert 'imported_mod' in pyclbr._modules

def test_import_from_star_skips_private_s1_11_s0_36_s0_36_s0_36_s0_36(tmp_path):
    _write_module(tmp_path, 'star_mod', '\n        class Public:\n            pass\n\n        class _Private:\n            pass\n    ')
    path = _write_module(tmp_path, 'star_user', '\n        from star_mod import *\n    ')
    res = pyclbr.readmodule_ex('star_user', [path])
    assert 'Public' in res
    assert '_Private' not in res

def test_import_from_named_s1_12_s0_37_s0_37_s0_37_s0_37(tmp_path):
    _write_module(tmp_path, 'named_mod', '\n        class Named:\n            pass\n    ')
    path = _write_module(tmp_path, 'named_user', '\n        from named_mod import Named as Alias\n    ')
    res = pyclbr.readmodule_ex('named_user', [path])
    assert 'Alias' in res

def test_import_from_missing_module_ignored_s1_13_s0_38_s0_38_s0_38_s0_38(tmp_path):
    path = _write_module(tmp_path, 'bad_import', '\n        from totally_missing_module_xyz import thing\n\n        class StillHere:\n            pass\n    ')
    res = pyclbr.readmodule_ex('bad_import', [path])
    assert 'StillHere' in res

def test_import_inside_function_ignored_s1_14_s0_39_s0_39_s0_39_s0_39(tmp_path):
    _write_module(tmp_path, 'inner_import_mod', '\n        class Inner:\n            pass\n    ')
    path = _write_module(tmp_path, 'outer_import', '\n        def f():\n            import inner_import_mod\n    ')
    res = pyclbr.readmodule_ex('outer_import', [path])
    assert 'Inner' not in res

def test_class_bases_resolved_to_class_objects_s1_15_s0_40_s0_40_s0_40_s0_40(tmp_path):
    path = _write_module(tmp_path, 'bases_mod', '\n        class Base:\n            pass\n\n        class Derived(Base):\n            pass\n    ')
    res = pyclbr.readmodule_ex('bases_mod', [path])
    derived = res['Derived']
    assert derived.super == [res['Base']]

def test_class_bases_unresolved_string_s1_16_s0_41_s0_41_s0_41_s0_41(tmp_path):
    path = _write_module(tmp_path, 'unresolved_bases', '\n        class Derived(UnknownBase):\n            pass\n    ')
    res = pyclbr.readmodule_ex('unresolved_bases', [path])
    assert res['Derived'].super == ['UnknownBase']

def test_class_bases_dotted_resolved_s1_17_s0_42_s0_42_s0_42_s0_42(tmp_path):
    _write_module(tmp_path, 'dotted_base_mod', '\n        class Base:\n            pass\n    ')
    path = _write_module(tmp_path, 'dotted_derived', '\n        import dotted_base_mod\n\n        class Derived(dotted_base_mod.Base):\n            pass\n    ')
    res = pyclbr.readmodule_ex('dotted_derived', [path])
    derived = res['Derived']
    assert derived.super
    assert derived.super[0] is pyclbr._modules['dotted_base_mod']['Base']

def test_module_cache_returns_same_object_s1_18_s0_43_s0_43_s0_43_s0_43(tmp_path):
    path = _write_module(tmp_path, 'cached_mod', '\n        class Cached:\n            pass\n    ')
    first = pyclbr.readmodule_ex('cached_mod', [path])
    second = pyclbr.readmodule_ex('cached_mod', [path])
    assert first is second

def test_syntax_error_propagates_s1_19_s0_44_s0_44_s0_44_s0_44(tmp_path):
    path = _write_module(tmp_path, 'syntax_err', '\n        class Broken(\n    ')
    with pytest.raises(SyntaxError):
        pyclbr.readmodule_ex('syntax_err', [path])

def test_function_parent_is_class_s1_20_s0_45_s0_45_s0_45_s0_45(tmp_path):
    path = _write_module(tmp_path, 'parent_mod', '\n        class Holder:\n            def method(self):\n                pass\n    ')
    res = pyclbr.readmodule_ex('parent_mod', [path])
    method = res['Holder'].children['method']
    assert method.parent is res['Holder']
    assert method.module == 'parent_mod'

def test_top_level_function_has_no_parent_s1_21_s0_46_s0_46_s0_46_s0_46(tmp_path):
    path = _write_module(tmp_path, 'top_func', '\n        def standalone():\n            pass\n    ')
    res = pyclbr.readmodule_ex('top_func', [path])
    assert res['standalone'].parent is None

def test_readmodule_default_path_none_s1_22_s0_47_s0_47_s0_47_s0_47(tmp_path, monkeypatch):
    path = _write_module(tmp_path, 'default_path_mod', '\n        class D:\n            pass\n    ')
    monkeypatch.syspath_prepend(path)
    res = pyclbr.readmodule('default_path_mod')
    assert 'D' in res

def test_class_super_defaults_to_empty_list_s1_23_s0_48_s0_48_s0_48_s0_48():
    c = pyclbr.Class('m', 'C', None, 'f.py', 1)
    assert c.super == []
    assert c.methods == {}
    assert c.children == {}

def test_function_is_async_default_false_s1_24_s0_49_s0_49_s0_49_s0_49():
    f = pyclbr.Function('m', 'f', 'f.py', 1)
    assert f.is_async is False
    assert f.parent is None

def test_nest_function_and_class_helpers_s1_25_s0_50_s0_50_s0_50_s0_50():
    parent = pyclbr.Class('m', 'P', [], 'f.py', 1)
    fn = pyclbr._nest_function(parent, 'inner', 2, 3, is_async=True)
    assert fn.parent is parent
    assert fn.is_async is True
    assert parent.children['inner'] is fn
    cls = pyclbr._nest_class(parent, 'Nested', 4, 5, super=['X'])
    assert cls.parent is parent
    assert cls.super == ['X']
    assert parent.children['Nested'] is cls
import pyclbr
import pytest

def test_readmodule_ex_falsy_non_none_path_s1_26_s1_1_s0_51_s0_51_s0_51(tmp_path, monkeypatch):
    mod_dir = tmp_path / 'realmod'
    mod_dir.mkdir()
    (mod_dir / 'falsy_path_mod.py').write_text('class Found:\n    pass\n')
    monkeypatch.syspath_prepend(str(mod_dir))
    res = pyclbr.readmodule_ex('falsy_path_mod', [])
    assert 'Found' in res

def test_readmodule_ex_falsy_path_uses_syspath_s1_27_s1_2_s0_52_s0_52_s0_52(tmp_path, monkeypatch):
    mod_dir = tmp_path / 'syspath_only'
    mod_dir.mkdir()
    (mod_dir / 'falsy_only_mod.py').write_text('class OnlyHere:\n    pass\n')
    monkeypatch.syspath_prepend(str(mod_dir))
    res = pyclbr.readmodule_ex('falsy_only_mod', [])
    assert 'OnlyHere' in res

def test_readmodule_ex_falsy_string_path_s1_28_s1_3_s0_53_s0_53_s0_53(tmp_path, monkeypatch):
    mod_dir = tmp_path / 'syspath_only2'
    mod_dir.mkdir()
    (mod_dir / 'falsy_str_mod.py').write_text('class StrFound:\n    pass\n')
    monkeypatch.syspath_prepend(str(mod_dir))
    res = pyclbr.readmodule_ex('falsy_str_mod', '')
    assert 'StrFound' in res
import pyclbr

def test_class_super_falsy_non_none_becomes_empty_list_s1_29_s0_51_s1_1_s0_54_s0_54():
    c = pyclbr.Class('m', 'C', (), 'f.py', 1)
    assert c.super == []
    assert isinstance(c.super, list)

def test_class_super_falsy_empty_string_becomes_empty_list_s1_30_s0_52_s1_2_s0_55_s0_55():
    c = pyclbr.Class('m', 'C', '', 'f.py', 1)
    assert c.super == []
    assert isinstance(c.super, list)

def test_class_super_falsy_zero_becomes_empty_list_s1_31_s0_53_s1_3_s0_56_s0_56():
    c = pyclbr.Class('m', 'C', 0, 'f.py', 1)
    assert c.super == []
    assert isinstance(c.super, list)

def test_class_super_falsy_false_becomes_empty_list_s1_32_s0_54_s1_4_s0_57_s0_57():
    c = pyclbr.Class('m', 'C', False, 'f.py', 1)
    assert c.super == []
    assert isinstance(c.super, list)

def test_class_super_none_becomes_empty_list_s1_33_s0_55_s1_5_s0_58_s0_58():
    c = pyclbr.Class('m', 'C', None, 'f.py', 1)
    assert c.super == []
    assert isinstance(c.super, list)
import sys
import pyclbr

def test_readmodule_prefers_path_over_syspath_s1_1_s0_59(tmp_path, monkeypatch):
    path_dir = tmp_path / 'path_dir'
    path_dir.mkdir()
    (path_dir / 'order_mod.py').write_text('class FromPath:\n    pass\n')
    syspath_dir = tmp_path / 'syspath_dir'
    syspath_dir.mkdir()
    (syspath_dir / 'order_mod.py').write_text('class FromSysPath:\n    pass\n')
    monkeypatch.syspath_prepend(str(syspath_dir))
    res = pyclbr.readmodule_ex('order_mod', [str(path_dir)])
    assert 'FromPath' in res
    assert 'FromSysPath' not in res

# === Segment 1 ===
import pyclbr
import sys

def test_main_indent_nested_objects_s1_1(tmp_path, monkeypatch, capsys):
    mod_file = tmp_path / 'indent_mod.py'
    mod_file.write_text('class Outer:\n    class Inner:\n        pass\n    def method(self):\n        pass\n')
    monkeypatch.setattr(sys, 'argv', ['pyclbr', str(mod_file)])
    pyclbr._main()
    out = capsys.readouterr().out
    lines = out.splitlines()
    outer_line = next((l for l in lines if 'class Outer' in l))
    inner_line = next((l for l in lines if 'class Inner' in l))
    method_line = next((l for l in lines if 'def method' in l))
    outer_indent = len(outer_line) - len(outer_line.lstrip(' '))
    inner_indent = len(inner_line) - len(inner_line.lstrip(' '))
    method_indent = len(method_line) - len(method_line.lstrip(' '))
    assert inner_indent == outer_indent + 2
    assert method_indent == outer_indent + 2
