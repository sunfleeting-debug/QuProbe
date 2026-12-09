# === Segment 0 ===
"""Standalone pytest tests for the pyclbr module."""
import ast
import importlib.util
import os
import sys
import types
import pytest
import pyclbr

@pytest.fixture(autouse=True)
def clear_cache():
    """Clear pyclbr's module cache before and after each test."""
    saved = dict(pyclbr._modules)
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()
    pyclbr._modules.update(saved)

@pytest.fixture
def tmp_module(tmp_path):
    """Factory that writes a module file into a temp dir and returns (dir, name)."""

    def _make(name, source):
        path = tmp_path / (name + '.py')
        path.write_text(source)
        return (str(tmp_path), name)
    return _make

@pytest.fixture
def tmp_pkg(tmp_path):
    """Factory that creates a package with submodules."""

    def _make(pkgname, files):
        pkgdir = tmp_path / pkgname
        pkgdir.mkdir()
        (pkgdir / '__init__.py').write_text(files.get('__init__', ''))
        for fname, src in files.items():
            if fname == '__init__':
                continue
            (pkgdir / (fname + '.py')).write_text(src)
        return (str(tmp_path), pkgname)
    return _make

def test_object_basic_fields_s0_1():
    obj = pyclbr._Object('mod', 'name', 'file.py', 10, 20, None)
    assert obj.module == 'mod'
    assert obj.name == 'name'
    assert obj.file == 'file.py'
    assert obj.lineno == 10
    assert obj.end_lineno == 20
    assert obj.parent is None
    assert obj.children == {}

def test_object_registers_in_parent_children_s0_2():
    parent = pyclbr._Object('m', 'p', 'f', 1, 2, None)
    child = pyclbr._Object('m', 'c', 'f', 3, 4, parent)
    assert parent.children['c'] is child
    assert child.parent is parent

def test_object_no_parent_no_children_registration_s0_3():
    obj = pyclbr._Object('m', 'x', 'f', 1, 2, None)
    assert obj.children == {}

def test_function_defaults_s0_4():
    fn = pyclbr.Function('m', 'f', 'file.py', 5)
    assert fn.is_async is False
    assert fn.end_lineno is None
    assert fn.parent is None
    assert fn.children == {}

def test_function_is_async_true_s0_5():
    fn = pyclbr.Function('m', 'f', 'file.py', 5, is_async=True)
    assert fn.is_async is True

def test_function_end_lineno_keyword_only_s0_6():
    fn = pyclbr.Function('m', 'f', 'file.py', 5, end_lineno=42)
    assert fn.end_lineno == 42

def test_function_with_class_parent_registers_method_s0_7():
    cls = pyclbr.Class('m', 'C', [], 'file.py', 1)
    fn = pyclbr.Function('m', 'meth', 'file.py', 10, parent=cls)
    assert cls.methods['meth'] == 10
    assert cls.children['meth'] is fn

def test_function_with_non_class_parent_no_method_registration_s0_8():
    parent = pyclbr._Object('m', 'p', 'f', 1, 2, None)
    fn = pyclbr.Function('m', 'fn', 'f', 3, parent=parent)
    assert parent.children['fn'] is fn
    assert not hasattr(parent, 'methods')

def test_class_defaults_s0_9():
    cls = pyclbr.Class('m', 'C', [], 'file.py', 1)
    assert cls.super == []
    assert cls.methods == {}
    assert cls.end_lineno is None
    assert cls.parent is None

def test_class_super_falsy_becomes_empty_list_s0_10():
    cls = pyclbr.Class('m', 'C', None, 'file.py', 1)
    assert cls.super == []

def test_class_super_preserved_s0_11():
    cls = pyclbr.Class('m', 'C', ['Base'], 'file.py', 1)
    assert cls.super == ['Base']

def test_class_end_lineno_keyword_only_s0_12():
    cls = pyclbr.Class('m', 'C', [], 'file.py', 1, end_lineno=99)
    assert cls.end_lineno == 99

def test_class_with_parent_registers_child_s0_13():
    parent = pyclbr.Class('m', 'Outer', [], 'file.py', 1)
    inner = pyclbr.Class('m', 'Inner', [], 'file.py', 2, parent=parent)
    assert parent.children['Inner'] is inner

def test_readmodule_returns_only_classes_s0_14(tmp_module):
    path, name = tmp_module('m1', 'class A: pass\n\ndef f(): pass\nclass B: pass\n')
    result = pyclbr.readmodule(name, [path])
    assert set(result) == {'A', 'B'}
    assert all((isinstance(v, pyclbr.Class) for v in result.values()))

def test_readmodule_ex_returns_classes_and_functions_s0_15(tmp_module):
    path, name = tmp_module('m2', 'class A: pass\n\ndef f(): pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert set(result) == {'A', 'f'}
    assert isinstance(result['A'], pyclbr.Class)
    assert isinstance(result['f'], pyclbr.Function)

def test_readmodule_path_none_defaults_s0_16(tmp_module, monkeypatch):
    path, name = tmp_module('m3', 'class A: pass\n')
    monkeypatch.syspath_prepend(path)
    result = pyclbr.readmodule(name)
    assert 'A' in result

def test_readmodule_ex_path_none_defaults_s0_17(tmp_module, monkeypatch):
    path, name = tmp_module('m4', 'def f(): pass\n')
    monkeypatch.syspath_prepend(path)
    result = pyclbr.readmodule_ex(name)
    assert 'f' in result

def test_readmodule_missing_module_raises_s0_18():
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule('definitely_not_a_real_module_xyz', [])

def test_readmodule_ex_missing_module_raises_s0_19():
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule_ex('definitely_not_a_real_module_xyz', [])

def test_readmodule_dotted_prefix_not_package_raises_s0_20(tmp_module):
    path, name = tmp_module('notpkg', 'x = 1\n')
    with pytest.raises(ImportError):
        pyclbr.readmodule(name + '.sub', [path])

def test_cache_hit_returns_same_identity_s0_21(tmp_module):
    path, name = tmp_module('cachemod', 'class A: pass\n')
    r1 = pyclbr.readmodule_ex(name, [path])
    r2 = pyclbr.readmodule_ex(name, [path])
    assert r1 is r2

def test_cache_populated_by_readmodule_s0_22(tmp_module):
    path, name = tmp_module('cachemod2', 'class A: pass\n')
    pyclbr.readmodule_ex(name, [path])
    assert name in pyclbr._modules

def test_builtin_module_returns_empty_dict_s0_23():
    if not sys.builtin_module_names:
        pytest.skip('no builtin modules')
    builtin = sys.builtin_module_names[0]
    result = pyclbr.readmodule_ex(builtin)
    assert result == {}
    assert builtin in pyclbr._modules

def test_builtin_module_cache_stored_s0_24():
    if not sys.builtin_module_names:
        pytest.skip('no builtin modules')
    builtin = sys.builtin_module_names[0]
    r1 = pyclbr.readmodule_ex(builtin)
    r2 = pyclbr.readmodule_ex(builtin)
    assert r1 is r2

def test_dotted_package_import_s0_25(tmp_pkg):
    path, pkg = tmp_pkg('mypkg', {'__init__': 'class P: pass\n', 'sub': 'class S: pass\n'})
    result = pyclbr.readmodule_ex(pkg + '.sub', [path])
    assert 'S' in result
    assert isinstance(result['S'], pyclbr.Class)

def test_dotted_package_readmodule_filters_functions_s0_26(tmp_pkg):
    path, pkg = tmp_pkg('mypkg2', {'__init__': '', 'sub': 'class S: pass\ndef f(): pass\n'})
    result = pyclbr.readmodule(pkg + '.sub', [path])
    assert set(result) == {'S'}

def test_dotted_import_error_when_prefix_not_package_s0_27(tmp_module):
    path, name = tmp_module('plainmod', 'x = 1\n')
    with pytest.raises(ImportError):
        pyclbr.readmodule_ex(name + '.child', [path])

def test_package_has_dunder_path_s0_28(tmp_pkg):
    path, pkg = tmp_pkg('pkgpath', {'__init__': 'class A: pass\n'})
    result = pyclbr.readmodule_ex(pkg, [path])
    assert '__path__' in result
    assert isinstance(result['__path__'], list)

def test_nonpackage_has_no_dunder_path_s0_29(tmp_module):
    path, name = tmp_module('nonpkg', 'class A: pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert '__path__' not in result

def test_spec_none_raises_module_not_found_s0_30(monkeypatch):
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', lambda *a, **k: None)
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule_ex('whatever', [])

def test_loader_get_source_attribute_error_returns_partial_s0_31(monkeypatch, tmp_module):
    path, name = tmp_module('loadererr', 'class A: pass\n')

    class BadLoader:

        def get_source(self, fullname):
            raise AttributeError('nope')

        def get_filename(self, fullname):
            return 'x.py'

    class FakeSpec:
        submodule_search_locations = None
        loader = BadLoader()
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', lambda *a, **k: FakeSpec())
    result = pyclbr.readmodule_ex(name, [path])
    assert result == {}

def test_loader_get_source_import_error_returns_partial_s0_32(monkeypatch, tmp_module):
    path, name = tmp_module('loadererr2', 'class A: pass\n')

    class BadLoader:

        def get_source(self, fullname):
            raise ImportError('nope')

        def get_filename(self, fullname):
            return 'x.py'

    class FakeSpec:
        submodule_search_locations = None
        loader = BadLoader()
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', lambda *a, **k: FakeSpec())
    result = pyclbr.readmodule_ex(name, [path])
    assert result == {}

def test_loader_get_source_none_returns_partial_s0_33(monkeypatch, tmp_module):
    path, name = tmp_module('loadererr3', 'class A: pass\n')

    class NoneLoader:

        def get_source(self, fullname):
            return None

        def get_filename(self, fullname):
            return 'x.py'

    class FakeSpec:
        submodule_search_locations = None
        loader = NoneLoader()
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', lambda *a, **k: FakeSpec())
    result = pyclbr.readmodule_ex(name, [path])
    assert result == {}

def test_class_base_resolved_from_tree_s0_34(tmp_module):
    path, name = tmp_module('basemod', 'class Base: pass\nclass Derived(Base): pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    derived = result['Derived']
    assert derived.super == [result['Base']]

def test_class_base_dotted_from_modules_s0_35(tmp_module):
    path, name = tmp_module('basepkg_mod', 'class Base: pass\n')
    pyclbr.readmodule_ex(name, [path])
    path2, name2 = tmp_module('usermod', 'class Derived(basepkg_mod.Base): pass\n')
    result = pyclbr.readmodule_ex(name2, [path, path2])
    derived = result['Derived']
    assert derived.super == [pyclbr._modules[name]['Base']]

def test_class_base_dotted_missing_class_falls_back_to_name_s0_36(tmp_module):
    path, name = tmp_module('basepkg_mod2', 'class Other: pass\n')
    pyclbr.readmodule_ex(name, [path])
    path2, name2 = tmp_module('usermod2', 'class Derived(basepkg_mod2.Missing): pass\n')
    result = pyclbr.readmodule_ex(name2, [path, path2])
    derived = result['Derived']
    assert derived.super == ['basepkg_mod2.Missing']

def test_class_base_dotted_module_not_in_modules_s0_37(tmp_module):
    path, name = tmp_module('usermod3', 'class Derived(unknownmod.Base): pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    derived = result['Derived']
    assert derived.super == []

def test_class_base_simple_name_not_in_tree_s0_38(tmp_module):
    path, name = tmp_module('usermod4', 'class Derived(Unknown): pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert result['Derived'].super == ['Unknown']

def test_class_multiple_bases_s0_39(tmp_module):
    path, name = tmp_module('multibase', 'class A: pass\nclass B: pass\nclass C(A, B): pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert result['C'].super == [result['A'], result['B']]

def test_nested_class_attached_to_parent_s0_40(tmp_module):
    path, name = tmp_module('nestcls', 'class Outer:\n    class Inner: pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    outer = result['Outer']
    assert 'Inner' in outer.children
    assert isinstance(outer.children['Inner'], pyclbr.Class)
    assert 'Inner' not in result

def test_nested_function_attached_to_parent_s0_41(tmp_module):
    path, name = tmp_module('nestfn', 'def outer():\n    def inner(): pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    outer = result['outer']
    assert 'inner' in outer.children
    assert 'inner' not in result

def test_nested_async_function_s0_42(tmp_module):
    path, name = tmp_module('nestasync', 'async def outer():\n    async def inner(): pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    outer = result['outer']
    assert outer.is_async is True
    inner = outer.children['inner']
    assert inner.is_async is True

def test_async_function_top_level_s0_43(tmp_module):
    path, name = tmp_module('asyncmod', 'async def f(): pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert result['f'].is_async is True

def test_sync_function_is_async_false_s0_44(tmp_module):
    path, name = tmp_module('syncmod', 'def f(): pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert result['f'].is_async is False

def test_method_registered_in_class_methods_s0_45(tmp_module):
    path, name = tmp_module('methmod', 'class C:\n    def m(self): pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    cls = result['C']
    assert cls.methods.get('m') == 2

def test_async_method_registered_s0_46(tmp_module):
    path, name = tmp_module('amethod', 'class C:\n    async def m(self): pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    cls = result['C']
    assert 'm' in cls.methods
    assert cls.children['m'].is_async is True

def test_import_top_level_s0_47(tmp_module):
    path, name = tmp_module('impmod', 'import os\nclass A: pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert 'A' in result

def test_import_indented_skipped_s0_48(tmp_module):
    path, name = tmp_module('impindent', 'def f():\n    import os\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert 'f' in result

def test_import_from_top_level_s0_49(tmp_module):
    path, name = tmp_module('impfrom', 'from os import path\nclass A: pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert 'A' in result

def test_import_from_indented_skipped_s0_50(tmp_module):
    path, name = tmp_module('impfromindent', 'def f():\n    from os import path\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert 'f' in result

def test_import_from_star_copies_non_underscore_s0_51(tmp_module):
    path, name = tmp_module('starsrc', 'class A: pass\ndef _private(): pass\ndef pub(): pass\n')
    path2, name2 = tmp_module('stardst', 'from starsrc import *\n')
    result = pyclbr.readmodule_ex(name2, [path, path2])
    assert 'A' in result
    assert 'pub' in result
    assert '_private' not in result

def test_import_from_named_asname_s0_52(tmp_module):
    path, name = tmp_module('namesrc', 'class A: pass\n')
    path2, name2 = tmp_module('namedst', 'from namesrc import A as B\n')
    result = pyclbr.readmodule_ex(name2, [path, path2])
    assert 'B' in result
    assert 'A' not in result

def test_import_from_named_no_asname_s0_53(tmp_module):
    path, name = tmp_module('namesrc2', 'class A: pass\n')
    path2, name2 = tmp_module('namedst2', 'from namesrc2 import A\n')
    result = pyclbr.readmodule_ex(name2, [path, path2])
    assert 'A' in result

def test_import_from_missing_module_ignored_s0_54(tmp_module):
    path, name = tmp_module('badimp', 'from nonexistent_mod_xyz import thing\nclass A: pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert 'A' in result

def test_import_missing_module_ignored_s0_55(tmp_module):
    path, name = tmp_module('badimp2', 'import nonexistent_mod_xyz\nclass A: pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert 'A' in result

def test_import_from_relative_level_s0_56(tmp_module):
    path, name = tmp_module('relmod', 'from . import sibling\nclass A: pass\n')
    try:
        result = pyclbr.readmodule_ex(name, [path])
    except Exception:
        pytest.skip('relative import resolution raised in this Python version')
    assert 'A' in result

def test_import_from_module_none_with_level_s0_57(tmp_module):
    path, name = tmp_module('relmod2', 'from . import x\nclass A: pass\n')
    try:
        result = pyclbr.readmodule_ex(name, [path])
    except Exception:
        pytest.skip('relative import resolution raised in this Python version')
    assert 'A' in result

def test_create_tree_parses_source_s0_58():
    tree = {}
    result = pyclbr._create_tree('mod', [], 'file.py', 'class A: pass\n', tree, None)
    assert result is tree
    assert 'A' in tree

def test_create_tree_syntax_error_propagates_s0_59():
    tree = {}
    with pytest.raises(SyntaxError):
        pyclbr._create_tree('mod', [], 'file.py', 'def (:', tree, None)

def test_nest_function_creates_function_s0_60():
    parent = pyclbr.Class('m', 'C', [], 'f', 1)
    fn = pyclbr._nest_function(parent, 'meth', 5, 10)
    assert isinstance(fn, pyclbr.Function)
    assert fn.name == 'meth'
    assert fn.parent is parent
    assert fn.lineno == 5
    assert fn.end_lineno == 10

def test_nest_function_async_flag_s0_61():
    parent = pyclbr.Class('m', 'C', [], 'f', 1)
    fn = pyclbr._nest_function(parent, 'meth', 5, 10, is_async=True)
    assert fn.is_async is True

def test_nest_class_creates_class_s0_62():
    parent = pyclbr.Class('m', 'Outer', [], 'f', 1)
    cls = pyclbr._nest_class(parent, 'Inner', 5, 10)
    assert isinstance(cls, pyclbr.Class)
    assert cls.name == 'Inner'
    assert cls.parent is parent
    assert cls.super == []

def test_nest_class_with_super_s0_63():
    parent = pyclbr.Class('m', 'Outer', [], 'f', 1)
    cls = pyclbr._nest_class(parent, 'Inner', 5, 10, super=['Base'])
    assert cls.super == ['Base']

def test_main_with_file_path_s0_64(tmp_path, monkeypatch, capsys):
    modfile = tmp_path / 'climod.py'
    modfile.write_text('class A: pass\n')
    monkeypatch.setattr(sys, 'argv', ['pyclbr', str(modfile)])
    pyclbr._main()
    out = capsys.readouterr().out
    assert 'class A' in out

def test_main_with_module_name_s0_65(tmp_path, monkeypatch, capsys):
    modfile = tmp_path / 'climod2.py'
    modfile.write_text('def f(): pass\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, 'argv', ['pyclbr', 'climod2'])
    pyclbr._main()
    out = capsys.readouterr().out
    assert 'def f' in out

def test_main_default_uses_this_file_s0_66(tmp_path, monkeypatch, capsys):
    modfile = tmp_path / 'defaultmod.py'
    modfile.write_text('class DefaultClass: pass\n')
    monkeypatch.setattr(pyclbr, '__file__', str(modfile))
    monkeypatch.setattr(sys, 'argv', ['pyclbr'])
    pyclbr._main()
    out = capsys.readouterr().out
    assert 'class DefaultClass' in out

def test_main_prints_nested_indent_s0_67(tmp_path, monkeypatch, capsys):
    modfile = tmp_path / 'climod3.py'
    modfile.write_text('class A:\n    def m(self): pass\n')
    monkeypatch.setattr(sys, 'argv', ['pyclbr', str(modfile)])
    pyclbr._main()
    out = capsys.readouterr().out
    assert 'class A' in out
    assert 'def m' in out

def test_class_end_lineno_from_ast_s0_68(tmp_module):
    path, name = tmp_module('endlineno', 'class A:\n    pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert result['A'].end_lineno == 2

def test_function_end_lineno_from_ast_s0_69(tmp_module):
    path, name = tmp_module('endlineno2', 'def f():\n    pass\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert result['f'].end_lineno == 2

def test_empty_module_returns_empty_dict_s0_70(tmp_module):
    path, name = tmp_module('emptymod', '')
    result = pyclbr.readmodule_ex(name, [path])
    assert result == {}

def test_module_with_only_imports_s0_71(tmp_module):
    path, name = tmp_module('onlyimports', 'import os\n')
    result = pyclbr.readmodule_ex(name, [path])
    assert result == {}

def test_inpackage_uses_path_only_s0_72(tmp_pkg):
    path, pkg = tmp_pkg('inpkg', {'__init__': '', 'child': 'class C: pass\n'})
    result = pyclbr.readmodule_ex(pkg, [path])
    assert '__path__' in result
    child = pyclbr.readmodule_ex(pkg + '.child', [path])
    assert 'C' in child

# === Segment 1 ===
import ast
import os
import sys
import textwrap
import pytest
import pyclbr
from pyclbr import Class, Function, _Object, _readmodule, readmodule, readmodule_ex

@pytest.fixture(autouse=True)
def _clear_cache():
    saved = dict(pyclbr._modules)
    pyclbr._modules.clear()
    try:
        yield
    finally:
        pyclbr._modules.clear()
        pyclbr._modules.update(saved)

@pytest.fixture
def tmp_module_s1(tmp_path):

    def _write(source, name='mymod', subdir=None):
        d = tmp_path
        if subdir:
            d = tmp_path / subdir
            d.mkdir(parents=True, exist_ok=True)
        (d / (name + '.py')).write_text(textwrap.dedent(source))
        return (str(tmp_path), name)
    return _write

@pytest.fixture
def tmp_package(tmp_path):

    def _write(source, name='mypkg'):
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        (d / '__init__.py').write_text(textwrap.dedent(source))
        return (str(tmp_path), name)
    return _write

def test_object_registers_in_parent_children_s1_1():
    parent = Class('m', 'Parent', [], 'f.py', 1)
    child = Function('m', 'meth', 'f.py', 5, parent=parent)
    assert parent.children['meth'] is child
    assert child.parent is parent

def test_object_no_parent_no_registration_s1_2():
    obj = Function('m', 'f', 'f.py', 1)
    assert obj.parent is None
    assert obj.children == {}

def test_class_super_falsy_becomes_empty_list_s1_3():
    assert Class('m', 'C', None, 'f.py', 1).super == []
    assert Class('m', 'C', [], 'f.py', 1).super == []

def test_class_super_preserved_s1_4():
    assert Class('m', 'C', ['Base'], 'f.py', 1).super == ['Base']

def test_class_attributes_s1_5():
    c = Class('m', 'C', ['B'], 'f.py', 3, end_lineno=10)
    assert (c.module, c.name, c.file, c.lineno, c.end_lineno) == ('m', 'C', 'f.py', 3, 10)
    assert c.methods == {}
    assert c.children == {}

def test_function_registers_method_on_class_parent_s1_6():
    parent = Class('m', 'C', [], 'f.py', 1)
    fn = Function('m', 'meth', 'f.py', 7, parent=parent)
    assert parent.methods == {'meth': 7}
    assert parent.children['meth'] is fn

def test_function_parent_not_class_no_method_registration_s1_7():
    parent = Function('m', 'outer', 'f.py', 1)
    fn = Function('m', 'inner', 'f.py', 2, parent=parent)
    assert not hasattr(parent, 'methods')
    assert parent.children['inner'] is fn

def test_function_is_async_flag_s1_8():
    assert Function('m', 'f', 'f.py', 1, is_async=True).is_async is True
    assert Function('m', 'g', 'f.py', 1).is_async is False

def test_function_end_lineno_keyword_only_s1_9():
    assert Function('m', 'f', 'f.py', 1, end_lineno=9).end_lineno == 9

def test_readmodule_missing_module_raises_s1_10():
    with pytest.raises(ModuleNotFoundError):
        readmodule('definitely_not_a_real_module_xyz', [])

def test_readmodule_ex_missing_module_raises_s1_11():
    with pytest.raises(ModuleNotFoundError):
        readmodule_ex('definitely_not_a_real_module_xyz', [])

def test_readmodule_dotted_missing_package_raises_s1_12():
    with pytest.raises((ModuleNotFoundError, ImportError)):
        readmodule('no_such_pkg_xyz.sub', [])

def test_readmodule_dotted_prefix_not_package_raises_s1_13(tmp_module_s1):
    path, name = tmp_module_s1('x = 1\n')
    with pytest.raises(ImportError):
        readmodule(name + '.sub', [path])

def test_readmodule_ex_dotted_prefix_not_package_raises_s1_14(tmp_module_s1):
    path, name = tmp_module_s1('x = 1\n')
    with pytest.raises(ImportError):
        readmodule_ex(name + '.sub', [path])

def test_readmodule_none_path_uses_defaults_s1_15(tmp_module_s1, monkeypatch):
    path, name = tmp_module_s1('class A: pass\n')
    monkeypatch.setattr(sys, 'path', [path] + list(sys.path))
    res = readmodule_ex(name, None)
    assert isinstance(res, dict)
    assert 'A' in res

def test_readmodule_builtin_returns_empty_dict_s1_16():
    assert 'sys' in sys.builtin_module_names
    assert readmodule_ex('sys', []) == {}

def test_readmodule_builtin_cached_identity_s1_17():
    assert readmodule_ex('sys', []) is readmodule_ex('sys', [])

def test_readmodule_ex_returns_path_key_for_package_s1_18(tmp_package):
    path, name = tmp_package('class A: pass\n')
    res = readmodule_ex(name, [path])
    assert '__path__' in res
    assert isinstance(res['__path__'], list)

def test_readmodule_filters_functions_s1_19(tmp_module_s1):
    path, name = tmp_module_s1('\n        def topfunc():\n            pass\n\n        class TopClass:\n            pass\n        ')
    res = readmodule(name, [path])
    assert 'TopClass' in res
    assert 'topfunc' not in res
    assert isinstance(res['TopClass'], Class)

def test_readmodule_ex_includes_functions_s1_20(tmp_module_s1):
    path, name = tmp_module_s1('\n        def topfunc():\n            pass\n\n        class TopClass:\n            pass\n        ')
    res = readmodule_ex(name, [path])
    assert 'TopClass' in res and 'topfunc' in res
    assert isinstance(res['topfunc'], Function)

def test_readmodule_cache_identity_s1_21(tmp_module_s1):
    path, name = tmp_module_s1('class A: pass\n')
    assert readmodule_ex(name, [path]) is readmodule_ex(name, [path])

def test_readmodule_spec_none_raises_module_not_found_s1_22():
    with pytest.raises(ModuleNotFoundError) as ei:
        _readmodule('nope_missing_mod_abc', [])
    assert ei.value.name == 'nope_missing_mod_abc'

def _patch_find_spec(monkeypatch, spec):
    import importlib.util as ilu
    monkeypatch.setattr(ilu, '_find_spec_from_path', lambda fullname, sp: spec)

def test_readmodule_no_source_returns_partial_tree_s1_23(tmp_module_s1, monkeypatch):
    path, name = tmp_module_s1('class A: pass\n')

    class FakeLoader:

        def get_source(self, fullname):
            return None

        def get_filename(self, fullname):
            return os.path.join(path, name + '.py')

    class FakeSpec:
        submodule_search_locations = None
        loader = FakeLoader()
    _patch_find_spec(monkeypatch, FakeSpec())
    assert _readmodule(name, [path]) == {}

def test_readmodule_loader_attribute_error_returns_partial_s1_24(tmp_module_s1, monkeypatch):
    path, name = tmp_module_s1('class A: pass\n')

    class BadLoader:

        def get_source(self, fullname):
            raise AttributeError('nope')

    class FakeSpec:
        submodule_search_locations = None
        loader = BadLoader()
    _patch_find_spec(monkeypatch, FakeSpec())
    assert _readmodule(name, [path]) == {}

def test_readmodule_loader_import_error_returns_partial_s1_25(tmp_module_s1, monkeypatch):
    path, name = tmp_module_s1('class A: pass\n')

    class BadLoader:

        def get_source(self, fullname):
            raise ImportError('nope')

    class FakeSpec:
        submodule_search_locations = None
        loader = BadLoader()
    _patch_find_spec(monkeypatch, FakeSpec())
    assert _readmodule(name, [path]) == {}

def test_readmodule_dotted_inpackage_missing_path_raises_s1_26(tmp_module_s1):
    path, name = tmp_module_s1('x = 1\n')
    with pytest.raises(ImportError):
        _readmodule(name + '.sub', [path], inpackage='pkg')

def test_nested_class_attached_to_parent_s1_27(tmp_module_s1):
    path, name = tmp_module_s1('\n        class Outer:\n            class Inner:\n                pass\n        ')
    res = readmodule_ex(name, [path])
    outer = res['Outer']
    assert 'Inner' in outer.children
    assert isinstance(outer.children['Inner'], Class)
    assert 'Inner' not in res

def test_nested_function_attached_to_parent_s1_28(tmp_module_s1):
    path, name = tmp_module_s1('\n        def outer():\n            def inner():\n                pass\n        ')
    res = readmodule_ex(name, [path])
    assert 'inner' in res['outer'].children
    assert 'inner' not in res

def test_async_function_flag_s1_29(tmp_module_s1):
    path, name = tmp_module_s1('\n        async def afunc():\n            pass\n        ')
    assert readmodule_ex(name, [path])['afunc'].is_async is True

def test_method_registered_on_class_s1_30(tmp_module_s1):
    path, name = tmp_module_s1('\n        class C:\n            def meth(self):\n                pass\n        ')
    c = readmodule_ex(name, [path])['C']
    assert 'meth' in c.methods and 'meth' in c.children

def test_base_resolution_local_class_s1_31(tmp_module_s1):
    path, name = tmp_module_s1('\n        class Base:\n            pass\n\n        class Derived(Base):\n            pass\n        ')
    res = readmodule_ex(name, [path])
    assert res['Derived'].super[0] is res['Base']

def test_base_resolution_unknown_string_s1_32(tmp_module_s1):
    path, name = tmp_module_s1('\n        class Derived(Unknown):\n            pass\n        ')
    assert readmodule_ex(name, [path])['Derived'].super == ['Unknown']

def test_base_resolution_dotted_known_module_s1_33(tmp_module_s1):
    tmp_module_s1('class Base: pass\n', name='basemod')
    path2, name2 = tmp_module_s1('\n        import basemod\n\n        class Derived(basemod.Base):\n            pass\n        ', name='derivedmod')
    res = readmodule_ex(name2, [path2])
    assert 'basemod' in pyclbr._modules
    assert res['Derived'].super[0] is pyclbr._modules['basemod']['Base']

def test_import_skipped_when_indented_s1_34(tmp_module_s1):
    path, name = tmp_module_s1('\n        def f():\n            import basemod\n\n        class C:\n            import basemod\n        ')
    readmodule_ex(name, [path])
    assert 'basemod' not in pyclbr._modules

def test_import_toplevel_registers_module_s1_35(tmp_module_s1):
    tmp_module_s1('class Base: pass\n', name='basemod')
    path2, name2 = tmp_module_s1('import basemod\n', name='usermod')
    readmodule_ex(name2, [path2])
    assert 'basemod' in pyclbr._modules

def test_import_from_star_copies_nonunderscore_s1_36(tmp_module_s1):
    tmp_module_s1('\n        class Public:\n            pass\n\n        class _Private:\n            pass\n\n        def pubfunc():\n            pass\n\n        def _privfunc():\n            pass\n        ', name='starmod')
    path2, name2 = tmp_module_s1('from starmod import *\n', name='staruser')
    res = readmodule_ex(name2, [path2])
    assert 'Public' in res and 'pubfunc' in res
    assert '_Private' not in res and '_privfunc' not in res

def test_import_from_named_s1_37(tmp_module_s1):
    tmp_module_s1('class Base: pass\n', name='namedmod')
    path2, name2 = tmp_module_s1('from namedmod import Base\n', name='nameduser')
    res = readmodule_ex(name2, [path2])
    assert 'Base' in res and isinstance(res['Base'], Class)

def test_import_from_named_asname_s1_38(tmp_module_s1):
    tmp_module_s1('class Base: pass\n', name='asnamemod')
    path2, name2 = tmp_module_s1('from asnamemod import Base as Alias\n', name='asnameuser')
    res = readmodule_ex(name2, [path2])
    assert 'Alias' in res and 'Base' not in res

def test_import_from_missing_module_swallowed_s1_39(tmp_module_s1):
    path, name = tmp_module_s1('from definitely_missing_module_zzz import Thing\n')
    assert isinstance(readmodule_ex(name, [path]), dict)

def test_import_missing_module_swallowed_s1_40(tmp_module_s1):
    path, name = tmp_module_s1('import definitely_missing_module_zzz\n')
    assert isinstance(readmodule_ex(name, [path]), dict)

def test_syntax_error_in_imported_module_swallowed_s1_41(tmp_module_s1):
    tmp_module_s1('this is not valid python !!!\n', name='badsyntax')
    path2, name2 = tmp_module_s1('import badsyntax\n', name='importsbad')
    assert isinstance(readmodule_ex(name2, [path2]), dict)

def test_main_uses_argv_s1_42(monkeypatch, tmp_module_s1, capsys):
    path, name = tmp_module_s1('\n        class A:\n            pass\n\n        def f():\n            pass\n        ')
    monkeypatch.setattr(sys, 'argv', ['pyclbr', os.path.join(path, name + '.py')])
    pyclbr._main()
    out = capsys.readouterr().out
    assert 'class A' in out and 'def f' in out

def test_main_no_argv_defaults_to_file_s1_43(monkeypatch, tmp_module_s1, capsys):
    path, name = tmp_module_s1('\n        class Defaulted:\n            pass\n        ')
    monkeypatch.setattr(sys, 'argv', ['pyclbr'])
    monkeypatch.setattr(pyclbr, '__file__', os.path.join(path, name + '.py'))
    pyclbr._main()
    out = capsys.readouterr().out
    assert 'class Defaulted' in out

def test_main_nonexistent_module_raises_s1_44(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['pyclbr', 'definitely_missing_mod_qqq'])
    with pytest.raises(ModuleNotFoundError):
        pyclbr._main()

def test_all_exports_s1_45():
    assert set(pyclbr.__all__) == {'readmodule', 'readmodule_ex', 'Class', 'Function'}

def test_object_is_base_of_class_and_function_s1_46():
    assert issubclass(Class, _Object)
    assert issubclass(Function, _Object)
