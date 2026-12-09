# === Segment 0 ===
import sys
import textwrap
import pytest
import pyclbr

@pytest.fixture
def sample_module(tmp_path, monkeypatch):
    """Create a real importable module on disk with a class and a function."""
    mod_name = 'pyclbr_readmodule_sample'
    src = textwrap.dedent('\n        def top_level_function():\n            return 1\n\n        class TopLevelClass:\n            def method(self):\n                return 2\n        ')
    (tmp_path / (mod_name + '.py')).write_text(src)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    yield mod_name
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    pyclbr._modules.pop(mod_name, None)

def test_readmodule_returns_only_classes_s0_1(sample_module):
    """Lines 100-110: readmodule filters out non-Class entries."""
    result = pyclbr.readmodule(sample_module)
    assert isinstance(result, dict)
    assert 'top_level_function' not in result
    assert 'TopLevelClass' in result
    assert isinstance(result['TopLevelClass'], pyclbr.Class)
    assert result['TopLevelClass'].name == 'TopLevelClass'
    assert result['TopLevelClass'].module == sample_module
    assert all((isinstance(v, pyclbr.Class) for v in result.values()))

def test_readmodule_default_path_none_s0_2(sample_module):
    """Line 107: path=None must be handled via `path or []`."""
    result = pyclbr.readmodule(sample_module, path=None)
    assert 'TopLevelClass' in result
    assert 'top_level_function' not in result

def test_readmodule_explicit_path_s0_3(tmp_path, monkeypatch):
    """Line 107: an explicit path list is used instead of sys.path."""
    mod_name = 'pyclbr_readmodule_explicit_path_sample'
    src = textwrap.dedent('\n        class OnlyClass:\n            pass\n\n        def only_function():\n            pass\n        ')
    (tmp_path / (mod_name + '.py')).write_text(src)
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    result = pyclbr.readmodule(mod_name, path=[str(tmp_path)])
    assert set(result) == {'OnlyClass'}
    assert isinstance(result['OnlyClass'], pyclbr.Class)
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    pyclbr._modules.pop(mod_name, None)

def test_readmodule_empty_module_s0_4(tmp_path, monkeypatch):
    """Lines 106-110: empty result dict when module has no classes."""
    mod_name = 'pyclbr_readmodule_empty_sample'
    (tmp_path / (mod_name + '.py')).write_text('x = 1\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    result = pyclbr.readmodule(mod_name)
    assert result == {}
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    pyclbr._modules.pop(mod_name, None)

# === Segment 1 ===
import ast
import pyclbr

def _make_browser():
    browser = pyclbr._ModuleBrowser.__new__(pyclbr._ModuleBrowser)
    browser.tree = {}
    browser.path = []
    browser.inpackage = False
    return browser

def test_visit_importfrom_col_offset_nonzero_s1_1(monkeypatch):
    """Lines 249-250: node.col_offset != 0 returns early."""
    browser = _make_browser()
    tree = browser.tree
    node = ast.parse('if True:\n    from os import path').body[0].body[0]
    assert node.col_offset != 0
    browser.visit_ImportFrom(node)
    assert tree == {}

def test_visit_importfrom_import_error_s1_2(monkeypatch):
    """Lines 251-257: _readmodule raises ImportError -> return."""
    browser = _make_browser()
    tree = browser.tree

    def fake_readmodule(module, path, inpackage):
        raise ImportError('boom')
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    node = ast.parse('from nonexistent_module_xyz import thing').body[0]
    browser.visit_ImportFrom(node)
    assert tree == {}

def test_visit_importfrom_syntax_error_s1_3(monkeypatch):
    """Lines 251-257: _readmodule raises SyntaxError -> return."""
    browser = _make_browser()
    tree = browser.tree

    def fake_readmodule(module, path, inpackage):
        raise SyntaxError('bad')
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    node = ast.parse('from badsyntax import thing').body[0]
    browser.visit_ImportFrom(node)
    assert tree == {}

def test_visit_importfrom_named_import_s1_4(monkeypatch):
    """Lines 259-261: named import present in module."""
    browser = _make_browser()
    tree = browser.tree
    sentinel = object()
    fake_module = {'thing': sentinel}

    def fake_readmodule(module, path, inpackage):
        return fake_module
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    node = ast.parse('from somemod import thing').body[0]
    browser.visit_ImportFrom(node)
    assert tree == {'thing': sentinel}

def test_visit_importfrom_named_import_asname_s1_5(monkeypatch):
    """Line 261: asname used as key."""
    browser = _make_browser()
    tree = browser.tree
    sentinel = object()
    fake_module = {'thing': sentinel}

    def fake_readmodule(module, path, inpackage):
        return fake_module
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    node = ast.parse('from somemod import thing as alias').body[0]
    browser.visit_ImportFrom(node)
    assert tree == {'alias': sentinel}

def test_visit_importfrom_star_import_s1_6(monkeypatch):
    """Lines 262-266: star import, skipping underscore-prefixed names."""
    browser = _make_browser()
    tree = browser.tree
    fake_module = {'public1': 1, '_private': 2, 'public2': 3, '__dunder__': 4}

    def fake_readmodule(module, path, inpackage):
        return fake_module
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    node = ast.parse('from somemod import *').body[0]
    browser.visit_ImportFrom(node)
    assert tree == {'public1': 1, 'public2': 3}
    assert '_private' not in tree
    assert '__dunder__' not in tree

def test_visit_importfrom_relative_module_s1_7(monkeypatch):
    """Lines 252-254: relative import builds module name with dots."""
    browser = _make_browser()
    tree = browser.tree
    captured = {}

    def fake_readmodule(module, path, inpackage):
        captured['module'] = module
        return {'thing': 1}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    node = ast.parse('from .sub import thing').body[0]
    browser.visit_ImportFrom(node)
    assert captured['module'] == '.sub'
    assert tree == {'thing': 1}

def test_visit_importfrom_relative_no_module_s1_8(monkeypatch):
    """Lines 252-254: relative import with no module name."""
    browser = _make_browser()
    tree = browser.tree
    captured = {}

    def fake_readmodule(module, path, inpackage):
        captured['module'] = module
        return {'thing': 1}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    node = ast.parse('from . import thing').body[0]
    browser.visit_ImportFrom(node)
    assert captured['module'] == '.'
    assert tree == {'thing': 1}

# === Segment 2 ===
import textwrap
import pyclbr

def test_visit_classdef_bases_and_nested_s2_1(tmp_path, monkeypatch):
    saved_modules = dict(pyclbr._modules)
    monkeypatch.setattr(pyclbr, '_modules', dict(saved_modules))
    pyclbr._modules['fakemod'] = {'SomeClass': 'fakemod.SomeClass'}
    source = textwrap.dedent('\n        class Base:\n            pass\n\n        class Known(Base):\n            pass\n\n        class ModClass(fakemod.SomeClass):\n            pass\n\n        class Unknown(unknownbase):\n            pass\n\n        class Outer:\n            class Inner:\n                pass\n        ')
    mod_file = tmp_path / 'covmod.py'
    mod_file.write_text(source)
    tree = pyclbr.readmodule_ex('covmod', path=[str(tmp_path)])
    assert 'Base' in tree
    assert 'Known' in tree
    assert tree['Known'].super == [tree['Base']]
    assert 'ModClass' in tree
    assert tree['ModClass'].super == ['fakemod.SomeClass']
    assert 'Unknown' in tree
    assert tree['Unknown'].super == ['unknownbase']
    assert 'Outer' in tree
    outer = tree['Outer']
    assert 'Inner' in outer.children
    inner = outer.children['Inner']
    assert inner.parent is outer
    assert 'Inner' not in tree
    pyclbr._modules.pop('covmod', None)

# === Segment 3 ===
import ast
import pyclbr

def test_visit_import_col_offset_nonzero_s3_1(monkeypatch):
    """Line 234-235: node.col_offset != 0 -> return early."""
    calls = []

    def fake_readmodule(name, path, inpackage=None):
        calls.append((name, path, inpackage))
        return {}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    browser = pyclbr._ModuleBrowser.__new__(pyclbr._ModuleBrowser)
    browser.path = ['/some/path']
    browser.inpackage = None
    node = ast.parse('if True:\n    import os\n').body[0].body[0]
    assert node.col_offset != 0
    browser.visit_Import(node)
    assert calls == []

def test_visit_import_success_s3_2(monkeypatch):
    """Lines 237-240: successful _readmodule call."""
    calls = []

    def fake_readmodule(name, path, inpackage=None):
        calls.append((name, path, inpackage))
        return {}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    browser = pyclbr._ModuleBrowser.__new__(pyclbr._ModuleBrowser)
    browser.path = ['/some/path']
    browser.inpackage = 'pkg'
    node = ast.parse('import os\n').body[0]
    assert node.col_offset == 0
    browser.visit_Import(node)
    assert calls == [('os', ['/some/path'], 'pkg')]

def test_visit_import_import_error_then_success_s3_3(monkeypatch):
    """Lines 241-242: first _readmodule raises ImportError, retry with []."""
    calls = []

    def fake_readmodule(name, path, inpackage=None):
        calls.append((name, path, inpackage))
        if path == ['/some/path']:
            raise ImportError('nope')
        return {}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    browser = pyclbr._ModuleBrowser.__new__(pyclbr._ModuleBrowser)
    browser.path = ['/some/path']
    browser.inpackage = 'pkg'
    node = ast.parse('import os\n').body[0]
    browser.visit_Import(node)
    assert calls == [('os', ['/some/path'], 'pkg'), ('os', [], None)]

def test_visit_import_both_fail_continue_s3_4(monkeypatch):
    """Lines 243-246: both attempts fail -> continue (no raise)."""
    calls = []

    def fake_readmodule(name, path, inpackage=None):
        calls.append((name, path, inpackage))
        raise ImportError('nope')
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    browser = pyclbr._ModuleBrowser.__new__(pyclbr._ModuleBrowser)
    browser.path = ['/some/path']
    browser.inpackage = None
    node = ast.parse('import os\n').body[0]
    browser.visit_Import(node)
    assert calls == [('os', ['/some/path'], None), ('os', [], None)]

def test_visit_import_syntax_error_continue_s3_5(monkeypatch):
    """Lines 243-246: SyntaxError on retry -> continue (no raise)."""
    calls = []

    def fake_readmodule(name, path, inpackage=None):
        calls.append((name, path, inpackage))
        if path == ['/some/path']:
            raise ImportError('nope')
        raise SyntaxError('bad')
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    browser = pyclbr._ModuleBrowser.__new__(pyclbr._ModuleBrowser)
    browser.path = ['/some/path']
    browser.inpackage = None
    node = ast.parse('import os\n').body[0]
    browser.visit_Import(node)
    assert calls == [('os', ['/some/path'], None), ('os', [], None)]

def test_visit_import_multiple_names_s3_6(monkeypatch):
    """Lines 237-246: multiple names, mixed outcomes."""
    calls = []

    def fake_readmodule(name, path, inpackage=None):
        calls.append((name, path, inpackage))
        if name == 'bad':
            raise ImportError('nope')
        return {}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    browser = pyclbr._ModuleBrowser.__new__(pyclbr._ModuleBrowser)
    browser.path = ['/some/path']
    browser.inpackage = None
    node = ast.parse('import os, bad\n').body[0]
    browser.visit_Import(node)
    assert calls == [('os', ['/some/path'], None), ('bad', ['/some/path'], None), ('bad', [], None)]

# === Segment 4 ===
import pyclbr

def test_nest_function_creates_function_with_parent_s4_1():
    parent = pyclbr.Class(module='mymod', name='MyClass', super_=None, file='mymod.py', lineno=1, end_lineno=10)
    func = pyclbr._nest_function(parent, 'my_func', 5, 8)
    assert isinstance(func, pyclbr.Function)
    assert func.module == 'mymod'
    assert func.name == 'my_func'
    assert func.file == 'mymod.py'
    assert func.lineno == 5
    assert func.end_lineno == 8
    assert func.parent is parent
    assert func.is_async is False
    assert parent.children['my_func'] is func
    assert parent.methods['my_func'] == 5

def test_nest_function_is_async_true_s4_2():
    parent = pyclbr.Class(module='mymod', name='MyClass', super_=None, file='mymod.py', lineno=1, end_lineno=10)
    func = pyclbr._nest_function(parent, 'my_async', 3, 6, is_async=True)
    assert isinstance(func, pyclbr.Function)
    assert func.is_async is True
    assert func.parent is parent
    assert parent.children['my_async'] is func
    assert parent.methods['my_async'] == 3

def test_nest_function_with_function_parent_s4_3():
    parent = pyclbr.Function(module='mymod', name='outer', file='mymod.py', lineno=1, end_lineno=10)
    func = pyclbr._nest_function(parent, 'inner', 4, 7)
    assert isinstance(func, pyclbr.Function)
    assert func.parent is parent
    assert parent.children['inner'] is func
    assert not hasattr(parent, 'methods')

# === Segment 5 ===
import ast
import pyclbr

def test_visit_async_function_def_executes_line_231_s5_1():
    """Exercise _ModuleBrowser.visit_AsyncFunctionDef (line 231)."""
    source = 'async def my_async_func():\n    return 42\n'
    tree = {}
    result = pyclbr._create_tree('mymodule', None, 'mymodule.py', source, tree, False)
    assert 'my_async_func' in result
    func = result['my_async_func']
    assert isinstance(func, pyclbr.Function)
    assert func.is_async is True
    assert func.name == 'my_async_func'
    assert func.module == 'mymodule'
    assert func.file == 'mymodule.py'
    assert func.lineno == 1

def test_visit_async_function_def_nested_in_class_s5_2():
    """Async method inside a class also routes through line 231."""
    source = 'class MyClass:\n    async def my_method(self):\n        return 1\n'
    tree = {}
    result = pyclbr._create_tree('mymodule2', None, 'mymodule2.py', source, tree, False)
    assert 'MyClass' in result
    cls = result['MyClass']
    assert isinstance(cls, pyclbr.Class)
    assert 'my_method' in cls.methods
    assert cls.methods['my_method'] == 2

def test_visit_async_function_def_direct_visitor_s5_3():
    """Directly drive the visitor to guarantee line 231 executes."""
    source = 'async def foo():\n    pass\n'
    parsed = ast.parse(source)
    tree = {}
    browser = pyclbr._ModuleBrowser('directmod', None, 'directmod.py', tree, False)
    browser.visit(parsed)
    assert 'foo' in tree
    assert tree['foo'].is_async is True
    assert browser.stack == []

# === Segment 6 ===
import ast
import pyclbr
from pyclbr import _ModuleBrowser, Class, Function, _nest_class

def test_nest_class_direct_call_s6_1():
    """Directly call the module-level _nest_class to execute line 96."""
    parent = Class('mymod', 'Outer', [], 'mymod.py', 1, parent=None, end_lineno=10)
    child = _nest_class(parent, 'Inner', 2, 5, super=None)
    assert isinstance(child, Class)
    assert child.name == 'Inner'
    assert child.module == 'mymod'
    assert child.file == 'mymod.py'
    assert child.lineno == 2
    assert child.end_lineno == 5
    assert child.parent is parent
    assert child.super == []
    assert parent.children['Inner'] is child

def test_nest_class_direct_call_with_super_s6_2():
    """Directly call _nest_class with an explicit super list."""
    parent = Class('mymod', 'Outer', [], 'mymod.py', 1, parent=None, end_lineno=10)
    base = Class('mymod', 'Base', [], 'mymod.py', 1, parent=None, end_lineno=2)
    child = _nest_class(parent, 'Inner', 3, 6, super=[base])
    assert child.parent is parent
    assert child.super == [base]
    assert child.lineno == 3
    assert child.end_lineno == 6
    assert parent.children['Inner'] is child

def test_nest_class_via_nested_classdef_s6_3():
    """Drive _ModuleBrowser so visit_ClassDef calls _nest_class."""
    source = 'class Outer:\n    class Inner:\n        pass\n'
    tree = {}
    browser = _ModuleBrowser('mymod', [], 'mymod.py', tree, None)
    browser.visit(ast.parse(source))
    outer = tree['Outer']
    assert isinstance(outer, Class)
    assert 'Inner' in outer.children
    inner = outer.children['Inner']
    assert isinstance(inner, Class)
    assert inner.parent is outer
    assert inner.module == outer.module
    assert inner.file == outer.file
    assert inner.lineno == 2
    assert inner.end_lineno == 3
    assert inner.super == []

def test_nest_class_via_nested_classdef_with_super_s6_4():
    """Nested class with a base resolved from the module tree."""
    source = 'class Base:\n    pass\nclass Outer:\n    class Inner(Base):\n        pass\n'
    tree = {}
    browser = _ModuleBrowser('mymod', [], 'mymod.py', tree, None)
    browser.visit(ast.parse(source))
    outer = tree['Outer']
    inner = outer.children['Inner']
    assert inner.parent is outer
    assert inner.super == [tree['Base']]
    assert inner.end_lineno == 5

# === Segment 7 ===
import pyclbr

def test_visit_classdef_dotted_base_module_not_in_modules_s7_1(monkeypatch):
    """Exercise branch 206->197: a dotted base whose module is not in _modules.

    When a class inherits from 'module.Class' (a dotted name) but 'module'
    is not present in the global _modules registry, the `if module in _modules`
    check at line 206 is False, so control falls back to the loop (197) and
    nothing is appended for that base.
    """
    monkeypatch.setattr(pyclbr, '_modules', {}, raising=True)
    source = 'class Base:\n    pass\n\nclass Child(unknown_module.Base):\n    pass\n'
    tree = {}
    result = pyclbr._create_tree('testmod', [], 'testmod.py', source, tree, None)
    assert 'Child' in result
    child = result['Child']
    assert isinstance(child, pyclbr.Class)
    assert child.super == []
    assert 'Base' in result
    assert result['Base'] is not child
    assert isinstance(result['Base'], pyclbr.Class)

def test_visit_classdef_dotted_base_module_in_modules_s7_2(monkeypatch):
    """Contrast case: dotted base whose module IS in _modules resolves to a Class.

    This confirms the True branch of line 206 works and that our setup for the
    False branch is meaningful (i.e. the difference is the _modules membership).
    """
    fake_module_tree = {}
    monkeypatch.setattr(pyclbr, '_modules', {'known_module': fake_module_tree}, raising=True)
    known_base = pyclbr.Class('known_module', 'Base', [], 'known_module.py', 1)
    fake_module_tree['Base'] = known_base
    source = 'class Child(known_module.Base):\n    pass\n'
    tree = {}
    result = pyclbr._create_tree('testmod2', [], 'testmod2.py', source, tree, None)
    assert 'Child' in result
    child = result['Child']
    assert child.super == [known_base]
    assert child.super[0] is known_base
