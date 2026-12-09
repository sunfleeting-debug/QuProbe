# === Segment 0 ===
import sys
import types
import pytest
import pyclbr

def test_readmodule_filters_only_classes_s0_1(monkeypatch):
    """Cover lines 100, 106-110: readmodule returns only Class objects."""

    class FakeClass:
        pass

    class FakeFunction:
        pass
    fake_module = types.ModuleType('fake_mod_for_readmodule')
    fake_module.FakeClass = FakeClass
    fake_module.FakeFunction = FakeFunction
    sys.modules['fake_mod_for_readmodule'] = fake_module
    try:

        def fake_readmodule(module, path):
            assert module == 'fake_mod_for_readmodule'
            assert path == []
            return {'FakeClass': pyclbr.Class('fake_mod_for_readmodule', 'FakeClass', (), 'fake.py', 1), 'FakeFunction': pyclbr.Function('fake_mod_for_readmodule', 'FakeFunction', 'fake.py', 2), 'plain': 42}
        monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
        result = pyclbr.readmodule('fake_mod_for_readmodule')
        assert set(result.keys()) == {'FakeClass'}
        assert isinstance(result['FakeClass'], pyclbr.Class)
        assert not isinstance(result['FakeClass'], pyclbr.Function)
    finally:
        sys.modules.pop('fake_mod_for_readmodule', None)

def test_readmodule_passes_path_through_s0_2(monkeypatch):
    """Cover line 107: path argument is forwarded to _readmodule."""
    captured = {}

    def fake_readmodule(module, path):
        captured['module'] = module
        captured['path'] = path
        return {}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    result = pyclbr.readmodule('some_module', path=['/tmp/a', '/tmp/b'])
    assert result == {}
    assert captured['module'] == 'some_module'
    assert captured['path'] == ['/tmp/a', '/tmp/b']

def test_readmodule_default_path_is_empty_list_s0_3(monkeypatch):
    """Cover line 107: path=None becomes []."""
    captured = {}

    def fake_readmodule(module, path):
        captured['path'] = path
        return {}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    result = pyclbr.readmodule('some_module')
    assert result == {}
    assert captured['path'] == []

def test_readmodule_empty_result_s0_4(monkeypatch):
    """Cover lines 106-110 with an empty _readmodule result."""
    monkeypatch.setattr(pyclbr, '_readmodule', lambda module, path: {})
    assert pyclbr.readmodule('empty_module') == {}

def test_readmodule_all_non_classes_s0_5(monkeypatch):
    """Cover lines 108-109 branch where value is not a Class."""

    def fake_readmodule(module, path):
        return {'f': pyclbr.Function(module, 'f', 'm.py', 1), 'n': 123, 's': 'str'}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    assert pyclbr.readmodule('m') == {}

# === Segment 1 ===
import pyclbr

def test_function_init_registers_method_on_class_parent_s1_1():
    parent = pyclbr.Class(module='m', name='C', super_=None, file='f.py', lineno=1)
    fn = pyclbr.Function(module='m', name='meth', file='f.py', lineno=42, parent=parent, is_async=True, end_lineno=50)
    assert parent.methods['meth'] == 42
    assert fn.is_async is True
    assert fn.name == 'meth'
    assert fn.lineno == 42
    assert fn.end_lineno == 50
    assert fn.parent is parent

def test_function_init_with_non_class_parent_does_not_register_s1_2():
    parent = pyclbr.Function(module='m', name='outer', file='f.py', lineno=1)
    fn = pyclbr.Function(module='m', name='inner', file='f.py', lineno=10, parent=parent)
    assert fn.is_async is False
    assert not hasattr(parent, 'methods') or 'inner' not in getattr(parent, 'methods', {})

def test_function_init_without_parent_s1_3():
    fn = pyclbr.Function(module='m', name='top', file='f.py', lineno=3)
    assert fn.name == 'top'
    assert fn.lineno == 3
    assert fn.parent is None
    assert fn.is_async is False

# === Segment 2 ===
import sys
import types
import pytest
import pyclbr

def test_readmodule_ex_returns_dict_and_uses_empty_path_s2_1(monkeypatch):
    calls = []

    def fake_readmodule(module, path):
        calls.append((module, path))
        return {'sentinel': object()}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    result = pyclbr.readmodule_ex('some_module')
    assert isinstance(result, dict)
    assert 'sentinel' in result
    assert calls == [('some_module', [])]

def test_readmodule_ex_passes_provided_path_s2_2(monkeypatch):
    calls = []

    def fake_readmodule(module, path):
        calls.append((module, path))
        return {}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    path = ['/tmp/one', '/tmp/two']
    result = pyclbr.readmodule_ex('mod', path)
    assert result == {}
    assert calls == [('mod', path)]

def test_readmodule_ex_with_real_module_s2_3(tmp_path, monkeypatch):
    pkg = tmp_path / 'covup_mod.py'
    pkg.write_text('class A:\n    pass\ndef f():\n    return 1\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop('covup_mod', None)
    try:
        result = pyclbr.readmodule_ex('covup_mod')
        assert isinstance(result, dict)
        assert 'A' in result
        assert 'f' in result
        assert isinstance(result['A'], pyclbr.Class)
        assert isinstance(result['f'], pyclbr.Function)
    finally:
        sys.modules.pop('covup_mod', None)

# === Segment 3 ===
import sys
import importlib.util
import pytest
import pyclbr

def _clear_cache():
    pyclbr._modules.clear()

class _FakeLoader:

    def __init__(self, source, filename):
        self._source = source
        self._filename = filename

    def get_source(self, fullmodule):
        return self._source

    def get_filename(self, fullmodule):
        return self._filename

class _FakeSpec:

    def __init__(self, source, filename, submodule_search_locations=None):
        self.loader = _FakeLoader(source, filename)
        self.submodule_search_locations = submodule_search_locations

def test_readmodule_inpackage_prepends_name_s3_1(monkeypatch):
    """Cover line 132: inpackage is not None -> fullmodule = inpackage.module."""
    _clear_cache()
    captured = {}

    def fake_find_spec(fullmodule, search_path):
        captured['fullmodule'] = fullmodule
        captured['search_path'] = search_path
        return None
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', fake_find_spec)
    with pytest.raises(ModuleNotFoundError):
        pyclbr._readmodule('sub', ['/some/path'], inpackage='pkg')
    assert captured['fullmodule'] == 'pkg.sub'
    assert captured['search_path'] == ['/some/path']
    _clear_cache()

def test_readmodule_cache_hit_s3_2(monkeypatch):
    """Cover line 138: fullmodule already in _modules -> return cached tree."""
    _clear_cache()
    sentinel = {'cached': True}
    pyclbr._modules['cachedmod'] = sentinel

    def boom(*args, **kwargs):
        raise AssertionError('should not search path on cache hit')
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', boom)
    result = pyclbr._readmodule('cachedmod', [])
    assert result is sentinel
    _clear_cache()

def test_readmodule_builtin_s3_3(monkeypatch):
    """Cover lines 145-146: builtin module with inpackage None."""
    _clear_cache()
    builtin_name = next(iter(sys.builtin_module_names))

    def boom(*args, **kwargs):
        raise AssertionError('should not search path for builtin')
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', boom)
    result = pyclbr._readmodule(builtin_name, [])
    assert result == {}
    assert pyclbr._modules[builtin_name] == {}
    _clear_cache()

def test_readmodule_dotted_name_s3_4(monkeypatch):
    """Cover lines 151-158: dotted module name handling."""
    _clear_cache()

    def fake_find_spec(fullmodule, search_path):
        if fullmodule == 'pkg':
            return _FakeSpec('', '/fake/pkg/__init__.py', submodule_search_locations=['/fake/pkg'])
        if fullmodule == 'pkg.sub':
            return _FakeSpec('x = 1\n', '/fake/pkg/sub.py')
        return None
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', fake_find_spec)
    result = pyclbr._readmodule('pkg.sub', ['/base'])
    assert isinstance(result, dict)
    assert 'pkg.sub' in pyclbr._modules
    _clear_cache()

def test_readmodule_dotted_name_with_inpackage_s3_5(monkeypatch):
    """Cover lines 154-155: inpackage is not None in dotted-name branch."""
    _clear_cache()
    seen = []

    def fake_find_spec(fullmodule, search_path):
        seen.append(fullmodule)
        if fullmodule == 'outer.pkg':
            return _FakeSpec('', '/fake/pkg/__init__.py', submodule_search_locations=['/fake/pkg'])
        if fullmodule == 'outer.pkg.sub':
            return _FakeSpec('x = 1\n', '/fake/pkg/sub.py')
        return None
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', fake_find_spec)
    result = pyclbr._readmodule('pkg.sub', ['/base'], inpackage='outer')
    assert isinstance(result, dict)
    assert 'outer.pkg' in seen
    assert 'outer.pkg.sub' in seen
    _clear_cache()

def test_readmodule_dotted_name_no_package_s3_6(monkeypatch):
    """Cover line 157: parent has no __path__ -> ImportError."""
    _clear_cache()

    def fake_find_spec(fullmodule, search_path):
        if fullmodule == 'pkg':
            return _FakeSpec('x = 1\n', '/fake/pkg.py')
        return None
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', fake_find_spec)
    with pytest.raises(ImportError) as excinfo:
        pyclbr._readmodule('pkg.sub', ['/base'])
    assert 'No package named pkg' in str(excinfo.value)
    _clear_cache()

def test_readmodule_spec_none_s3_7(monkeypatch):
    """Cover line 168: spec is None -> ModuleNotFoundError."""
    _clear_cache()
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', lambda fullmodule, search_path: None)
    with pytest.raises(ModuleNotFoundError) as excinfo:
        pyclbr._readmodule('nonexistent_mod_xyz', [])
    assert excinfo.value.name == 'nonexistent_mod_xyz'
    _clear_cache()

def test_readmodule_package_path_s3_8(monkeypatch):
    """Cover line 172: spec.submodule_search_locations is not None."""
    _clear_cache()

    def fake_find_spec(fullmodule, search_path):
        return _FakeSpec('x = 1\n', '/fake/pkg/__init__.py', submodule_search_locations=['/fake/pkg'])
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', fake_find_spec)
    result = pyclbr._readmodule('fakepkg', [])
    assert result['__path__'] == ['/fake/pkg']
    _clear_cache()

def test_readmodule_source_none_s3_9(monkeypatch):
    """Cover line 180: source is None -> return tree."""
    _clear_cache()

    def fake_find_spec(fullmodule, search_path):
        return _FakeSpec(None, '/fake/mod.py')
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', fake_find_spec)
    result = pyclbr._readmodule('fakemod', [])
    assert result == {}
    _clear_cache()

def test_readmodule_loader_no_source_s3_10(monkeypatch):
    """Cover line 177: loader raises AttributeError/ImportError -> return tree."""
    _clear_cache()

    class _RaisingLoader:

        def get_source(self, fullmodule):
            raise ImportError('no source')

        def get_filename(self, fullmodule):
            return '/fake/mod.py'

    class _RaisingSpec:
        submodule_search_locations = None
        loader = _RaisingLoader()
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', lambda fullmodule, search_path: _RaisingSpec())
    result = pyclbr._readmodule('fakemod2', [])
    assert result == {}
    _clear_cache()

# === Segment 4 ===
import os
import sys
import types
import builtins
import importlib.util
import pytest
import pyclbr

def _make_fake_readmodule_ex(module_name, path, tree):

    def fake_readmodule_ex(mod, p=None):
        return tree
    return fake_readmodule_ex

def test_main_with_existing_py_file_s4_1(monkeypatch, tmp_path, capsys):
    py_file = tmp_path / 'sample_mod.py'
    py_file.write_text('class A:\n    pass\n\ndef f():\n    pass\n')
    class_obj = pyclbr.Class('sample_mod', 'A', None, str(py_file), 1)
    func_obj = pyclbr.Function('sample_mod', 'f', str(py_file), 4)
    class_obj.children = {'f': func_obj}
    func_obj.parent = class_obj
    tree = {'A': class_obj, 'f': func_obj, '__path__': ['some', 'path']}
    monkeypatch.setattr(pyclbr, 'readmodule_ex', _make_fake_readmodule_ex('sample_mod', [str(tmp_path)], tree))
    monkeypatch.setattr(sys, 'argv', ['pyclbr', str(py_file)])
    pyclbr._main()
    out = capsys.readouterr().out
    assert 'class A' in out
    assert 'def f' in out
    assert '__path__' not in out

def test_main_with_existing_non_py_file_s4_2(monkeypatch, tmp_path, capsys):
    non_py = tmp_path / 'data.txt'
    non_py.write_text('hello')
    tree = {}
    monkeypatch.setattr(pyclbr, 'readmodule_ex', _make_fake_readmodule_ex('data.txt', [str(tmp_path)], tree))
    monkeypatch.setattr(sys, 'argv', ['pyclbr', str(non_py)])
    pyclbr._main()
    out = capsys.readouterr().out
    assert out == ''

def test_main_with_missing_file_s4_3(monkeypatch, capsys):
    tree = {}
    monkeypatch.setattr(pyclbr, 'readmodule_ex', _make_fake_readmodule_ex('nonexistent', [], tree))
    monkeypatch.setattr(sys, 'argv', ['pyclbr', 'nonexistent_module_xyz'])
    pyclbr._main()
    out = capsys.readouterr().out
    assert out == ''

def test_main_without_argv_s4_4(monkeypatch, capsys):
    tree = {}
    monkeypatch.setattr(pyclbr, 'readmodule_ex', _make_fake_readmodule_ex('pyclbr', [], tree))
    monkeypatch.setattr(sys, 'argv', ['pyclbr'])
    pyclbr._main()
    out = capsys.readouterr().out
    assert out == ''

def test_main_object_without_indent_attribute_s4_5(monkeypatch, capsys):

    class Plain:

        def __init__(self):
            self.lineno = 1
    plain = Plain()
    tree = {'plain': plain}
    monkeypatch.setattr(pyclbr, 'readmodule_ex', _make_fake_readmodule_ex('plain', [], tree))
    monkeypatch.setattr(sys, 'argv', ['pyclbr', 'plain'])
    pyclbr._main()
    out = capsys.readouterr().out
    assert out == ''
    assert plain.indent == 0

def test_main_class_and_function_output_s4_6(monkeypatch, capsys):
    class_obj = pyclbr.Class('m', 'C', 'Base', 'm.py', 10)
    func_obj = pyclbr.Function('m', 'g', 'm.py', 20)
    class_obj.children = {'g': func_obj}
    func_obj.parent = class_obj
    tree = {'C': class_obj, 'g': func_obj}
    monkeypatch.setattr(pyclbr, 'readmodule_ex', _make_fake_readmodule_ex('m', [], tree))
    monkeypatch.setattr(sys, 'argv', ['pyclbr', 'm'])
    pyclbr._main()
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert any(('class C Base 10' in line for line in lines))
    assert any(('def g 20' in line for line in lines))
    class_line = next((l for l in lines if 'class C' in l))
    func_line = next((l for l in lines if 'def g' in l))
    assert len(func_line) - len(func_line.lstrip()) > len(class_line) - len(class_line.lstrip())

# === Segment 5 ===
import ast
import sys
import types
import pytest
import pyclbr

def _make_browser(module='mymod', path=None, file='mymod.py', tree=None, inpackage=False):
    if tree is None:
        tree = {}
    return pyclbr._ModuleBrowser(module, path, file, tree, inpackage)

def _classdef(src):
    return ast.parse(src).body[0]

def test_visit_classdef_known_base_in_tree_s5_1():
    browser = _make_browser()
    known = pyclbr.Class('mymod', 'Base', [], 'mymod.py', 1)
    browser.tree['Base'] = known
    node = _classdef('class Derived(Base):\n    pass\n')
    browser.visit_ClassDef(node)
    derived = browser.tree['Derived']
    assert derived.super == [known]
    assert derived.name == 'Derived'
    assert derived.module == 'mymod'
    assert derived.file == 'mymod.py'
    assert derived.lineno == 1
    assert derived.end_lineno == 2
    assert browser.stack == []

def test_visit_classdef_dotted_base_module_in_modules_s5_2(monkeypatch):
    fake_mod = types.SimpleNamespace()
    fake_mod.get = lambda cls, default: ('FOUND', cls, default)
    monkeypatch.setitem(pyclbr._modules, 'pkg', fake_mod)
    browser = _make_browser()
    node = _classdef('class Derived(pkg.Base):\n    pass\n')
    browser.visit_ClassDef(node)
    derived = browser.tree['Derived']
    assert derived.super == [('FOUND', 'Base', 'pkg.Base')]

def test_visit_classdef_dotted_base_module_missing_s5_3(monkeypatch):
    monkeypatch.delitem(pyclbr._modules, 'missingpkg', raising=False)
    browser = _make_browser()
    node = _classdef('class Derived(missingpkg.Base):\n    pass\n')
    browser.visit_ClassDef(node)
    derived = browser.tree['Derived']
    assert derived.super == []

def test_visit_classdef_plain_unknown_base_s5_4():
    browser = _make_browser()
    node = _classdef('class Derived(Unknown):\n    pass\n')
    browser.visit_ClassDef(node)
    derived = browser.tree['Derived']
    assert derived.super == ['Unknown']

def test_visit_classdef_nested_parent_stack_s5_5():
    browser = _make_browser()
    node = _classdef('class Outer(Unknown):\n    class Inner(Unknown2):\n        pass\n')
    browser.visit_ClassDef(node)
    outer = browser.tree['Outer']
    assert outer.super == ['Unknown']
    assert outer.parent is None
    inner = outer.children['Inner']
    assert inner.super == ['Unknown2']
    assert inner.parent is outer
    assert browser.stack == []

# === Segment 6 ===
import ast
import sys
import types
import pytest
import pyclbr

def _make_browser_s6(module='m', path=None, file='f.py', tree=None, inpackage=False):
    if tree is None:
        tree = {}
    return pyclbr._ModuleBrowser(module, path, file, tree, inpackage)

def _importfrom_node(source):
    tree = ast.parse(source)
    return tree.body[0]

def test_visit_importfrom_indented_returns_early_s6_1():
    browser = _make_browser_s6()
    node = _importfrom_node('if True:\n    from x import y\n')
    inner = node.body[0]
    assert inner.col_offset != 0
    browser.visit_ImportFrom(inner)
    assert browser.tree == {}

def test_visit_importfrom_import_error_returns_s6_2(monkeypatch):
    browser = _make_browser_s6()
    node = _importfrom_node('from nonexistent_mod_xyz import a\n')

    def fake_readmodule(module, path, inpackage):
        raise ImportError('boom')
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    browser.visit_ImportFrom(node)
    assert browser.tree == {}

def test_visit_importfrom_syntax_error_returns_s6_3(monkeypatch):
    browser = _make_browser_s6()
    node = _importfrom_node('from badmod import a\n')

    def fake_readmodule(module, path, inpackage):
        raise SyntaxError('bad')
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    browser.visit_ImportFrom(node)
    assert browser.tree == {}

def test_visit_importfrom_relative_module_name_s6_4(monkeypatch):
    browser = _make_browser_s6(inpackage=True)
    node = _importfrom_node('from .sub import a\n')
    captured = {}

    def fake_readmodule(module, path, inpackage):
        captured['module'] = module
        captured['path'] = path
        captured['inpackage'] = inpackage
        return {'a': 'A'}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    browser.visit_ImportFrom(node)
    assert captured['module'] == '.sub'
    assert browser.tree == {'a': 'A'}

def test_visit_importfrom_relative_no_module_s6_5(monkeypatch):
    browser = _make_browser_s6(inpackage=True)
    node = _importfrom_node('from . import a\n')
    captured = {}

    def fake_readmodule(module, path, inpackage):
        captured['module'] = module
        return {'a': 'A'}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    browser.visit_ImportFrom(node)
    assert captured['module'] == '.'
    assert browser.tree == {'a': 'A'}

def test_visit_importfrom_named_import_and_asname_s6_6(monkeypatch):
    browser = _make_browser_s6()
    node = _importfrom_node('from mod import a, b as c\n')

    def fake_readmodule(module, path, inpackage):
        return {'a': 'A', 'b': 'B'}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    browser.visit_ImportFrom(node)
    assert browser.tree == {'a': 'A', 'c': 'B'}

def test_visit_importfrom_star_import_skips_underscore_s6_7(monkeypatch):
    browser = _make_browser_s6()
    node = _importfrom_node('from mod import *\n')

    def fake_readmodule(module, path, inpackage):
        return {'_private': 1, 'public': 2, '__dunder__': 3, 'x': 4}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    browser.visit_ImportFrom(node)
    assert browser.tree == {'public': 2, 'x': 4}

def test_visit_importfrom_name_not_in_module_s6_8(monkeypatch):
    browser = _make_browser_s6()
    node = _importfrom_node('from mod import missing\n')

    def fake_readmodule(module, path, inpackage):
        return {'other': 1}
    monkeypatch.setattr(pyclbr, '_readmodule', fake_readmodule)
    browser.visit_ImportFrom(node)
    assert browser.tree == {}

# === Segment 7 ===
import ast
import sys
import importlib.util
import pytest
from pyclbr import _nest_function, Function, Class

def test_nest_function_creates_function_with_parent_and_async_s7_1():
    parent = Class(module='mymod', name='MyClass', super_=[], file='mymod.py', lineno=10, end_lineno=20)
    func = _nest_function(parent, 'my_method', 12, 15, is_async=True)
    assert isinstance(func, Function)
    assert func.module == 'mymod'
    assert func.name == 'my_method'
    assert func.file == 'mymod.py'
    assert func.lineno == 12
    assert func.end_lineno == 15
    assert func.parent is parent
    assert func.is_async is True

def test_nest_function_defaults_to_sync_s7_2():
    parent = Class(module='pkg.mod', name='Outer', super_=[], file='pkg/mod.py', lineno=1, end_lineno=100)
    func = _nest_function(parent, 'inner', 5, 7)
    assert isinstance(func, Function)
    assert func.module == 'pkg.mod'
    assert func.name == 'inner'
    assert func.file == 'pkg/mod.py'
    assert func.lineno == 5
    assert func.end_lineno == 7
    assert func.parent is parent
    assert func.is_async is False

# === Segment 8 ===
import ast
import sys
import importlib.util
import pytest
from pyclbr import _nest_class, Class, _Object

def test_nest_class_returns_class_with_parent_and_end_lineno_s8_1():
    parent = _Object('mymod', 'Parent', 'parent.py', 10, 20, None)
    result = _nest_class(parent, 'Child', 30, 40)
    assert isinstance(result, Class)
    assert result.module == 'mymod'
    assert result.name == 'Child'
    assert result.super == []
    assert result.file == 'parent.py'
    assert result.lineno == 30
    assert result.end_lineno == 40
    assert result.parent is parent

def test_nest_class_with_super_argument_s8_2():
    parent = _Object('mymod', 'Parent', 'parent.py', 1, 2, None)
    result = _nest_class(parent, 'Child', 5, 6, super=['Base'])
    assert isinstance(result, Class)
    assert result.super == ['Base']
    assert result.parent is parent
    assert result.end_lineno == 6
