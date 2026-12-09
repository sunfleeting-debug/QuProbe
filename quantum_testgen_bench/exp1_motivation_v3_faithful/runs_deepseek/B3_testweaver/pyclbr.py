# === Segment 0 ===
import pytest
from pyclbr import Function, Class

def test_function_basic_attributes_s0_1():
    func = Function('mymod', 'myfunc', 'mymod.py', 10)
    assert func.module == 'mymod'
    assert func.name == 'myfunc'
    assert func.file == 'mymod.py'
    assert func.lineno == 10
    assert func.parent is None
    assert func.is_async is False
    assert func.end_lineno is None

def test_function_is_async_true_s0_2():
    func = Function('mymod', 'myfunc', 'mymod.py', 5, is_async=True)
    assert func.is_async is True

def test_function_end_lineno_s0_3():
    func = Function('mymod', 'myfunc', 'mymod.py', 5, end_lineno=20)
    assert func.end_lineno == 20

def test_function_with_class_parent_registers_method_s0_4():
    cls = Class('mymod', 'MyClass', 'mymod.py', 1, 10)
    func = Function('mymod', 'method', 'mymod.py', 3, parent=cls)
    assert func.parent is cls
    assert 'method' in cls.methods
    assert cls.methods['method'] == 3

def test_function_with_non_class_parent_does_not_register_s0_5():
    parent_func = Function('mymod', 'outer', 'mymod.py', 1)
    func = Function('mymod', 'inner', 'mymod.py', 2, parent=parent_func)
    assert func.parent is parent_func
    assert not hasattr(parent_func, 'methods')

def test_function_multiple_methods_same_class_s0_6():
    cls = Class('mymod', 'MyClass', 'mymod.py', 1, 10)
    f1 = Function('mymod', 'a', 'mymod.py', 2, parent=cls)
    f2 = Function('mymod', 'b', 'mymod.py', 5, parent=cls)
    assert cls.methods == {'a': 2, 'b': 5}

def test_function_async_method_in_class_s0_7():
    cls = Class('mymod', 'MyClass', 'mymod.py', 1, 10)
    func = Function('mymod', 'amethod', 'mymod.py', 4, parent=cls, is_async=True)
    assert func.is_async is True
    assert cls.methods['amethod'] == 4

def test_function_lineno_zero_and_negative_s0_8():
    func = Function('mymod', 'f', 'mymod.py', 0)
    assert func.lineno == 0
    func2 = Function('mymod', 'g', 'mymod.py', -1)
    assert func2.lineno == -1

def test_function_name_empty_string_s0_9():
    func = Function('mymod', '', 'mymod.py', 1)
    assert func.name == ''

def test_function_end_lineno_less_than_lineno_s0_10():
    func = Function('mymod', 'f', 'mymod.py', 10, end_lineno=5)
    assert func.end_lineno == 5
    assert func.lineno == 10

# === Segment 1 ===
import os
import sys
import tempfile
import textwrap
import pytest
import pyclbr
from pyclbr import readmodule, Class, Function

def _write_module(tmp_path, name, source):
    path = tmp_path / (name + '.py')
    path.write_text(textwrap.dedent(source))
    return str(tmp_path)

def test_readmodule_returns_only_classes_s1_1(tmp_path):
    pkg_dir = _write_module(tmp_path, 'sample_mod', '\n        class Alpha:\n            pass\n\n        class Beta(Alpha):\n            def method(self):\n                pass\n\n        def top_level_function():\n            pass\n\n        CONSTANT = 42\n        ')
    result = readmodule('sample_mod', [pkg_dir])
    assert isinstance(result, dict)
    assert set(result.keys()) == {'Alpha', 'Beta'}
    for value in result.values():
        assert isinstance(value, Class)
        assert not isinstance(value, Function)

def test_readmodule_class_attributes_s1_2(tmp_path):
    pkg_dir = _write_module(tmp_path, 'attrs_mod', '\n        class Base:\n            pass\n\n        class Derived(Base):\n            pass\n        ')
    result = readmodule('attrs_mod', [pkg_dir])
    assert 'Base' in result
    assert 'Derived' in result
    assert result['Base'].name == 'Base'
    assert result['Derived'].name == 'Derived'
    assert result['Derived'].super[0].name == 'Base'

def test_readmodule_default_path_none_s1_3(tmp_path, monkeypatch):
    pkg_dir = _write_module(tmp_path, 'default_path_mod', '\n        class OnlyClass:\n            pass\n        ')
    monkeypatch.syspath_prepend(pkg_dir)
    result = readmodule('default_path_mod')
    assert set(result.keys()) == {'OnlyClass'}
    assert isinstance(result['OnlyClass'], Class)

def test_readmodule_empty_module_s1_4(tmp_path):
    pkg_dir = _write_module(tmp_path, 'empty_mod', '')
    result = readmodule('empty_mod', [pkg_dir])
    assert result == {}

def test_readmodule_only_functions_s1_5(tmp_path):
    pkg_dir = _write_module(tmp_path, 'funcs_only_mod', '\n        def f():\n            pass\n\n        def g():\n            pass\n        ')
    result = readmodule('funcs_only_mod', [pkg_dir])
    assert result == {}

def test_readmodule_nonexistent_module_raises_s1_6(tmp_path):
    with pytest.raises(ImportError):
        readmodule('this_module_does_not_exist_xyz', [str(tmp_path)])

def test_readmodule_returns_plain_dict_s1_7(tmp_path):
    pkg_dir = _write_module(tmp_path, 'dict_mod', '\n        class C:\n            pass\n        ')
    result = readmodule('dict_mod', [pkg_dir])
    assert type(result) is dict

# === Segment 2 ===
import os
import sys
import textwrap
import pytest
from pyclbr import readmodule_ex

@pytest.fixture
def sample_module(tmp_path):
    """Create a sample module file and return (module_name, directory)."""
    mod_dir = tmp_path / 'pkg'
    mod_dir.mkdir()
    mod_file = mod_dir / 'sample_mod.py'
    mod_file.write_text(textwrap.dedent('\n            """Sample module for testing."""\n\n            CONSTANT = 42\n\n            class Base:\n                """A base class."""\n                def base_method(self):\n                    return 1\n\n            class Derived(Base):\n                """A derived class."""\n                def derived_method(self):\n                    return 2\n\n            def top_level_function(a, b=1):\n                return a + b\n\n            def another_function():\n                pass\n            '))
    return ('sample_mod', str(mod_dir))

def test_readmodule_ex_returns_dict_s2_1(sample_module):
    name, path = sample_module
    result = readmodule_ex(name, [path])
    assert isinstance(result, dict)

def test_readmodule_ex_finds_classes_and_functions_s2_2(sample_module):
    name, path = sample_module
    result = readmodule_ex(name, [path])
    assert 'Base' in result
    assert 'Derived' in result
    assert 'top_level_function' in result
    assert 'another_function' in result

def test_readmodule_ex_class_attributes_s2_3(sample_module):
    name, path = sample_module
    result = readmodule_ex(name, [path])
    base = result['Base']
    assert base.name == 'Base'
    assert base.module == name
    assert 'base_method' in base.methods
    derived = result['Derived']
    assert derived.name == 'Derived'
    assert 'derived_method' in derived.methods
    assert any((getattr(s, 'name', s) == 'Base' for s in derived.super))

def test_readmodule_ex_function_attributes_s2_4(sample_module):
    name, path = sample_module
    result = readmodule_ex(name, [path])
    func = result['top_level_function']
    assert func.name == 'top_level_function'
    assert func.module == name
    assert func.file is not None
    assert func.lineno > 0

def test_readmodule_ex_default_path_uses_sys_path_s2_5(tmp_path, monkeypatch):
    mod_file = tmp_path / 'default_path_mod.py'
    mod_file.write_text('def foo():\n    pass\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    result = readmodule_ex('default_path_mod')
    assert 'foo' in result

def test_readmodule_ex_missing_module_returns_empty_dict_s2_6(tmp_path):
    try:
        result = readmodule_ex('this_module_does_not_exist_xyz', [str(tmp_path)])
    except ImportError:
        return
    assert result == {}

def test_readmodule_ex_empty_path_returns_empty_dict_s2_7():
    try:
        result = readmodule_ex('this_module_does_not_exist_xyz', [])
    except ImportError:
        return
    assert result == {}

def test_readmodule_ex_none_path_uses_sys_path_s2_8(tmp_path, monkeypatch):
    mod_file = tmp_path / 'none_path_mod.py'
    mod_file.write_text('class C:\n    pass\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    result = readmodule_ex('none_path_mod', None)
    assert 'C' in result

# === Segment 3 ===
import ast
import pytest
from pyclbr import _ModuleBrowser, Class, Function

def _make_browser(module='mymod', path=None, file='mymod.py', tree=None, inpackage=False):
    if path is None:
        path = []
    if tree is None:
        tree = {}
    return _ModuleBrowser(module, path, file, tree, inpackage)

def _parse(source):
    return ast.parse(source)

def test_init_sets_attributes_s3_1():
    tree = {}
    browser = _ModuleBrowser('mod', ['/tmp'], 'mod.py', tree, True)
    assert browser.module == 'mod'
    assert browser.path == ['/tmp']
    assert browser.file == 'mod.py'
    assert browser.tree is tree
    assert browser.inpackage is True
    assert browser.stack == []

def test_visit_classdef_top_level_s3_2():
    tree = {}
    browser = _make_browser(tree=tree)
    node = _parse('class Foo:\n    pass\n').body[0]
    browser.visit(node)
    assert 'Foo' in tree
    cls = tree['Foo']
    assert isinstance(cls, Class)
    assert cls.name == 'Foo'
    assert cls.module == 'mymod'
    assert cls.file == 'mymod.py'
    assert cls.lineno == 1
    assert cls.parent is None
    assert browser.stack == []

def test_visit_classdef_with_known_base_s3_3():
    tree = {}
    browser = _make_browser(tree=tree)
    source = 'class Base:\n    pass\nclass Derived(Base):\n    pass\n'
    module_node = _parse(source)
    for node in module_node.body:
        browser.visit(node)
    assert 'Base' in tree
    assert 'Derived' in tree
    derived = tree['Derived']
    assert derived.super == [tree['Base']]

def test_visit_classdef_with_unknown_base_s3_4():
    tree = {}
    browser = _make_browser(tree=tree)
    node = _parse('class Foo(Unknown):\n    pass\n').body[0]
    browser.visit(node)
    assert tree['Foo'].super == ['Unknown']

def test_visit_classdef_nested_s3_5():
    tree = {}
    browser = _make_browser(tree=tree)
    source = 'class Outer:\n    class Inner:\n        pass\n'
    node = _parse(source).body[0]
    browser.visit(node)
    assert 'Outer' in tree
    outer = tree['Outer']
    assert outer.parent is None
    assert 'Inner' not in tree
    assert len(outer.children) == 1
    inner = outer.children['Inner']
    assert inner.parent is outer

def test_visit_functiondef_top_level_s3_6():
    tree = {}
    browser = _make_browser(tree=tree)
    node = _parse('def foo():\n    pass\n').body[0]
    browser.visit(node)
    assert 'foo' in tree
    func = tree['foo']
    assert isinstance(func, Function)
    assert func.name == 'foo'
    assert func.module == 'mymod'
    assert func.file == 'mymod.py'
    assert func.lineno == 1
    assert func.parent is None
    assert func.is_async is False
    assert browser.stack == []

def test_visit_async_functiondef_s3_7():
    tree = {}
    browser = _make_browser(tree=tree)
    node = _parse('async def foo():\n    pass\n').body[0]
    browser.visit(node)
    assert 'foo' in tree
    func = tree['foo']
    assert isinstance(func, Function)
    assert func.is_async is True

# === Segment 4 ===
import sys
import types
import importlib.util
import pytest
import pyclbr
from pyclbr import _readmodule

@pytest.fixture(autouse=True)
def clear_module_cache():
    """Clear pyclbr's module cache before and after each test."""
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()

def test_readmodule_builtin_module_s4_1():
    name = 'sys'
    assert name in sys.builtin_module_names
    tree = _readmodule(name, [])
    assert tree == {}
    assert pyclbr._modules[name] is tree

def test_readmodule_cache_hit_s4_2():
    sentinel = {'cached': True}
    pyclbr._modules['some_cached_module'] = sentinel
    result = _readmodule('some_cached_module', [])
    assert result is sentinel

def test_readmodule_missing_module_raises_s4_3():
    with pytest.raises(ModuleNotFoundError):
        _readmodule('this_module_does_not_exist_xyz', [])

def test_readmodule_dotted_missing_parent_raises_s4_4():
    with pytest.raises(ModuleNotFoundError):
        _readmodule('nonexistent_pkg_xyz.submodule', [])

def test_readmodule_dotted_no_package_raises_s4_5():
    pyclbr._modules['fakepkg'] = {}
    with pytest.raises(ImportError):
        _readmodule('fakepkg.sub', [])

def test_readmodule_dotted_with_package_s4_6(tmp_path, monkeypatch):
    pkg_dir = tmp_path / 'mypkg_xyz'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    tree = _readmodule('mypkg_xyz.sub', [])
    assert isinstance(tree, dict)
    assert 'mypkg_xyz.sub' in pyclbr._modules

def test_readmodule_inpackage_s4_7(tmp_path, monkeypatch):
    pkg_dir = tmp_path / 'outerpkg_xyz'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'inner.py').write_text('y = 2\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    tree = _readmodule('inner', [str(pkg_dir)], inpackage='outerpkg_xyz')
    assert isinstance(tree, dict)
    assert 'outerpkg_xyz.inner' in pyclbr._modules

def test_readmodule_non_python_source_s4_8(tmp_path, monkeypatch):
    mod_dir = tmp_path / 'nonpy_xyz'
    mod_dir.mkdir()
    (mod_dir / '__init__.py').write_text('')

    class FakeLoader:

        def get_source(self, name):
            raise AttributeError('no source')

        def get_filename(self, name):
            return 'fake'
    fake_spec = types.SimpleNamespace(submodule_search_locations=None, loader=FakeLoader())

    def fake_find_spec(fullname, path):
        return fake_spec
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', fake_find_spec)
    tree = _readmodule('nonpy_xyz', [])
    assert tree == {}
    assert pyclbr._modules['nonpy_xyz'] is tree

def test_readmodule_source_none_s4_9(tmp_path, monkeypatch):

    class NoneLoader:

        def get_source(self, name):
            return None

        def get_filename(self, name):
            return 'fake'
    fake_spec = types.SimpleNamespace(submodule_search_locations=None, loader=NoneLoader())
    monkeypatch.setattr(importlib.util, '_find_spec_from_path', lambda fullname, path: fake_spec)
    tree = _readmodule('none_source_xyz', [])
    assert tree == {}
    assert pyclbr._modules['none_source_xyz'] is tree

def test_readmodule_package_sets_path_s4_10(tmp_path, monkeypatch):
    pkg_dir = tmp_path / 'pkgpath_xyz'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    monkeypatch.syspath_prepend(str(tmp_path))
    tree = _readmodule('pkgpath_xyz', [])
    assert '__path__' in tree
    assert tree['__path__'] is not None

# === Segment 5 ===
import pyclbr
from pyclbr import Class

def test_nest_class_returns_class_with_expected_attributes_s5_1():
    module = 'test_module'
    file = 'test_file.py'
    parent = Class(module, 'Parent', None, file, 1, end_lineno=10)
    result = pyclbr._nest_class(parent, 'Child', 5, 8)
    assert isinstance(result, Class)
    assert result.name == 'Child'
    assert result.module == module
    assert result.file == file
    assert result.lineno == 5
    assert result.end_lineno == 8
    assert result.parent is parent
    assert result.super == []

def test_nest_class_with_super_argument_s5_2():
    module = 'test_module'
    file = 'test_file.py'
    parent = Class(module, 'Parent', None, file, 1, end_lineno=10)
    super_class = Class(module, 'Base', None, file, 1, end_lineno=10)
    result = pyclbr._nest_class(parent, 'Child', 5, 8, super=[super_class])
    assert result.super == [super_class]
    assert result.parent is parent
    assert result.name == 'Child'

def test_nest_class_uses_parent_module_and_file_s5_3():
    module = 'some.module'
    file = 'some/file.py'
    parent = Class(module, 'Outer', None, file, 1, end_lineno=20)
    result = pyclbr._nest_class(parent, 'Inner', 3, 7)
    assert result.module == parent.module
    assert result.file == parent.file
    assert result.parent is parent

def test_nest_class_lineno_and_end_lineno_s5_4():
    module = 'm'
    file = 'f.py'
    parent = Class(module, 'P', None, file, 1, end_lineno=100)
    result = pyclbr._nest_class(parent, 'C', 42, 99)
    assert result.lineno == 42
    assert result.end_lineno == 99

def test_nest_class_super_defaults_to_empty_list_s5_5():
    module = 'm'
    file = 'f.py'
    parent = Class(module, 'P', None, file, 1, end_lineno=10)
    result = pyclbr._nest_class(parent, 'C', 2, 3)
    assert result.super == []

# === Segment 6 ===
import pyclbr
import pytest

def test_visit_classdef_dotted_base_in_modules_s6_1(tmp_path):
    """
    Test that _ModuleBrowser.visit_ClassDef reaches line 206
    (`if module in _modules:`) and correctly resolves a dotted base class
    from the _modules cache.
    """
    mymod_file = tmp_path / 'mymod.py'
    mymod_file.write_text('class Base:\n    pass\n')
    mainmod_file = tmp_path / 'mainmod.py'
    mainmod_file.write_text('class Derived(mymod.Base):\n    pass\n')
    pyclbr._modules.clear()
    fake_base = pyclbr.Class('Base', 'mymod', 1, str(mymod_file), 1)
    pyclbr._modules['mymod'] = {'Base': fake_base}
    try:
        result = pyclbr.readmodule_ex('mainmod', path=[str(tmp_path)])
        assert 'Derived' in result, 'Derived class should be parsed'
        derived = result['Derived']
        assert derived.super == [fake_base], 'Derived.super should contain the pre-populated fake_base resolved from _modules'
    finally:
        pyclbr._modules.clear()

# === Segment 7 ===
import ast
from unittest.mock import patch
import pyclbr
from pyclbr import _ModuleBrowser

def test_visit_import_reaches_try_block_s7_1():
    """
    Test that _ModuleBrowser.visit_Import reaches the try block at line 238.

    To reach line 238, we need:
    1. An _ModuleBrowser instance
    2. An ast.Import node with col_offset == 0 (top-level import)
    3. The node must have at least one name in node.names
    """
    tree = ast.parse('import os')
    browser = _ModuleBrowser(module='test_module', path=[], file='test_file.py', tree=tree, inpackage=None)
    import_node = tree.body[0]
    assert isinstance(import_node, ast.Import)
    assert import_node.col_offset == 0, 'Import must be at top level (col_offset == 0)'
    assert len(import_node.names) > 0, 'Import must have at least one name'
    with patch('pyclbr._readmodule') as mock_readmodule:
        browser.visit_Import(import_node)
        mock_readmodule.assert_called_once_with('os', [], None)

def test_visit_import_indented_returns_early_s7_2():
    """
    Complementary test: an indented import (col_offset != 0) should return
    early and never reach line 238.
    """
    tree = ast.parse('if True:\n    import os')
    browser = _ModuleBrowser(module='test_module', path=[], file='test_file.py', tree=tree, inpackage=None)
    import_node = tree.body[0].body[0]
    assert isinstance(import_node, ast.Import)
    assert import_node.col_offset != 0
    with patch('pyclbr._readmodule') as mock_readmodule:
        browser.visit_Import(import_node)
        mock_readmodule.assert_not_called()

# === Segment 8 ===
import ast
import sys
import inspect
import pyclbr
from pyclbr import _ModuleBrowser

def test_visit_ImportFrom_reaches_try_s8_1():
    source = 'from os import path\n'
    tree = ast.parse(source)
    node = tree.body[0]
    assert isinstance(node, ast.ImportFrom)
    assert node.col_offset == 0
    browser = _ModuleBrowser(module='test', path=[], file='test.py', tree=tree, inpackage=None)
    source_lines, start_line = inspect.getsourcelines(_ModuleBrowser.visit_ImportFrom)
    target_line = None
    for i, line in enumerate(source_lines):
        if line.strip() == 'try:':
            target_line = start_line + i
            break
    assert target_line is not None, "Could not find 'try:' in visit_ImportFrom"
    executed_lines = set()

    def trace(frame, event, arg):
        if event == 'line' and frame.f_code.co_filename == pyclbr.__file__:
            executed_lines.add(frame.f_lineno)
        return trace
    old_trace = sys.gettrace()
    sys.settrace(trace)
    try:
        browser.visit_ImportFrom(node)
    finally:
        sys.settrace(old_trace)
    assert target_line in executed_lines, f'Line {target_line} (try:) was not executed; executed lines: {sorted(executed_lines)}'

# === Segment 9 ===
import sys
from unittest import mock
import pyclbr

def test_main_reaches_py_extension_check_s9_1():
    """Test that _main() reaches the .py extension check (line 285).

    Strategy to satisfy the controlling conditions:
    1. `_main` reads `sys.argv[1]` (or falls back to `__file__`). We set
       `sys.argv[1]` to pyclbr's own source file, which is guaranteed to
       exist on disk.
    2. `os.path.exists(mod)` must be True -> satisfied because the source
       file exists.
    3. `mod = os.path.basename(mod)` then `mod.lower().endswith(".py")`
       must be evaluated -> satisfied because the source file ends in
       ".py", so line 285 is reached and its condition is True.
    4. The `.py` suffix is stripped, so `readmodule_ex` is called with
       "pyclbr" (not "pyclbr.py"). We mock `readmodule_ex` to verify this
       behavior and to avoid side effects from actually reading modules.
    """
    target = pyclbr.__file__
    assert target is not None, 'pyclbr.__file__ must not be None'
    assert target.lower().endswith('.py'), f'pyclbr source file must end with .py, got {target!r}'
    executed_lines = []

    def tracer(frame, event, arg):
        if event == 'line' and frame.f_code.co_name == '_main':
            executed_lines.append(frame.f_lineno)
        return tracer
    original_argv = sys.argv
    sys.argv = ['pyclbr', target]
    old_tracer = sys.gettrace()
    sys.settrace(tracer)
    try:
        with mock.patch.object(pyclbr, 'readmodule_ex') as mock_read:
            mock_read.return_value = {}
            pyclbr._main()
    finally:
        sys.settrace(old_tracer)
        sys.argv = original_argv
    assert 285 in executed_lines, f'Line 285 was not executed. Lines executed in _main: {sorted(set(executed_lines))}'
    assert mock_read.called, 'readmodule_ex was not called'
    called_module = mock_read.call_args[0][0]
    assert called_module == 'pyclbr', f"Expected readmodule_ex to be called with 'pyclbr', got {called_module!r}"

# === Segment 10 ===
import sys
import os
import tempfile
from io import StringIO
from contextlib import redirect_stdout
import pyclbr

def test_main_reaches_line_298_s10_1():
    """
    Test that _main() reaches line 298 (the `if not hasattr(obj, 'indent')` check)
    and produces correctly indented output for classes and functions.
    """
    source = 'class TestClass:\n    def test_method(self):\n        pass\n\ndef test_function():\n    pass\n'
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(source)
        temp_path = f.name
    original_argv = sys.argv
    try:
        sys.argv = ['pyclbr', temp_path]
        captured_output = StringIO()
        with redirect_stdout(captured_output):
            pyclbr._main()
        output = captured_output.getvalue()
        lines = [line for line in output.strip().split('\n') if line]
        assert lines, 'Expected _main() to produce output, but got nothing'
        class_lines = [l for l in lines if 'class TestClass' in l]
        method_lines = [l for l in lines if 'def test_method' in l]
        func_lines = [l for l in lines if 'def test_function' in l]
        assert class_lines, "Expected 'class TestClass' in output"
        assert method_lines, "Expected 'def test_method' in output"
        assert func_lines, "Expected 'def test_function' in output"
        assert class_lines[0].startswith('class TestClass'), f'Top-level class should have no indent, got: {class_lines[0]!r}'
        assert func_lines[0].startswith('def test_function'), f'Top-level function should have no indent, got: {func_lines[0]!r}'
        assert method_lines[0].startswith('  def test_method'), f'Nested method should be indented by 2 spaces, got: {method_lines[0]!r}'
    finally:
        sys.argv = original_argv
        os.unlink(temp_path)

# === Segment 11 ===
import ast
import uuid
import pyclbr
from pyclbr import _ModuleBrowser

def test_visit_import_continue_on_import_error_s11_1():
    """
    Test that visit_Import hits the 'continue' statement (line 246)
    when both _readmodule calls raise ImportError.
    """
    bogus_module = f'nonexistent_module_{uuid.uuid4().hex}'
    browser = _ModuleBrowser(module='dummy_module', path=[], file='dummy_file.py', tree=None, inpackage=None)
    tree = ast.parse(f'import {bogus_module}')
    import_node = tree.body[0]
    assert isinstance(import_node, ast.Import)
    assert import_node.col_offset == 0
    assert bogus_module not in pyclbr._modules
    browser.visit_Import(import_node)
    assert bogus_module not in pyclbr._modules

# === Segment 12 ===
import ast
import sys
import inspect
import pyclbr
from pyclbr import _ModuleBrowser

def test_visit_ImportFrom_star_import_executes_line_263_s12_1():
    """
    Test that a top-level `from X import *` statement causes
    visit_ImportFrom to execute the inner loop over module.items()
    (line 263 in pyclbr).
    """
    source = 'from os import *\n'
    tree = ast.parse(source)
    node = tree.body[0]
    assert isinstance(node, ast.ImportFrom)
    assert node.col_offset == 0
    assert node.names[0].name == '*'
    browser = _ModuleBrowser(module='test', path=[], file='test.py', tree=tree, inpackage=None)
    source_lines, start_line = inspect.getsourcelines(_ModuleBrowser.visit_ImportFrom)
    target_line = None
    for i, line in enumerate(source_lines):
        if 'for import_name, import_value in module.items():' in line:
            target_line = start_line + i
            break
    assert target_line is not None, 'Could not find target line in visit_ImportFrom'
    executed_lines = set()

    def trace(frame, event, arg):
        if event == 'line' and frame.f_code.co_filename == pyclbr.__file__:
            executed_lines.add(frame.f_lineno)
        return trace
    old_trace = sys.gettrace()
    sys.settrace(trace)
    try:
        browser.visit_ImportFrom(node)
    finally:
        sys.settrace(old_trace)
    assert target_line in executed_lines, f'Line {target_line} (for import_name, import_value in module.items()) was not executed; executed lines: {sorted(executed_lines)}'

# === Segment 13 ===
import ast
import sys
import os
import tempfile
import inspect
import pyclbr
from pyclbr import _ModuleBrowser

def test_visit_ImportFrom_star_import_executes_line_264_s13_1():
    """
    Test that a top-level `from X import *` statement, where X is a
    readable module containing at least one public name, causes
    visit_ImportFrom to execute the body of the inner loop over
    module.items() — specifically line 264:

        if import_name.startswith("_"):

    The provided "closest" test case uses `from os import *` with an
    empty search path.  In that scenario `_readmodule("os", [], None)`
    returns an *empty* dict (os is a frozen module with no .py source
    that pyclbr can parse), so the `for import_name, import_value in
    module.items():` header on line 263 executes but its body never
    does.  To reach line 264 we must supply a module that pyclbr can
    actually read and that yields at least one item.

    Note: `self.tree` must be a mutable mapping (e.g. a dict) so that
    the assignment on line 266 succeeds.  We therefore pass a dict as
    the `tree` argument rather than the ast.Module returned by
    ast.parse.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        mod_path = os.path.join(tmpdir, 'mymod.py')
        with open(mod_path, 'w') as f:
            f.write('def public_func():\n    pass\n')
            f.write('def _private_func():\n    pass\n')
        pyclbr._modules.pop('mymod', None)
        source = 'from mymod import *\n'
        tree = ast.parse(source)
        node = tree.body[0]
        assert isinstance(node, ast.ImportFrom)
        assert node.col_offset == 0
        assert node.names[0].name == '*'
        tree_dict = {}
        browser = _ModuleBrowser(module='test', path=[tmpdir], file='test.py', tree=tree_dict, inpackage=None)
        source_lines, start_line = inspect.getsourcelines(_ModuleBrowser.visit_ImportFrom)
        target_line = None
        for i, line in enumerate(source_lines):
            if 'if import_name.startswith("_"):' in line:
                target_line = start_line + i
                break
        assert target_line is not None, 'Could not find target line in visit_ImportFrom'
        executed_lines = set()

        def trace(frame, event, arg):
            if event == 'line' and frame.f_code.co_filename == pyclbr.__file__:
                executed_lines.add(frame.f_lineno)
            return trace
        old_trace = sys.gettrace()
        sys.settrace(trace)
        try:
            browser.visit_ImportFrom(node)
        finally:
            sys.settrace(old_trace)
        assert target_line in executed_lines, f"Line {target_line} (if import_name.startswith('_')) was not executed"

# === Segment 14 ===
import pytest
from pyclbr import Class, Function, _nest_function

def test_nest_function_executes_target_line_s14_1():
    ob = Class('mymod', 'MyClass', 'mymod.py', 1, 10)
    result = _nest_function(ob, 'myfunc', 10, 20)
    assert isinstance(result, Function)
    assert result.module == 'mymod'
    assert result.name == 'myfunc'
    assert result.file == 1
    assert result.lineno == 10
    assert result.end_lineno == 20
    assert result.parent is ob
    assert result.is_async is False
    assert ob.methods['myfunc'] == 10

def test_nest_function_async_executes_target_line_s14_2():
    ob = Class('mymod', 'MyClass', 'mymod.py', 1, 10)
    result = _nest_function(ob, 'amethod', 5, 8, is_async=True)
    assert isinstance(result, Function)
    assert result.is_async is True
    assert result.end_lineno == 8
    assert result.parent is ob
    assert ob.methods['amethod'] == 5

# === Segment 15 ===
import sys
import pytest
import pyclbr
from pyclbr import _readmodule

@pytest.fixture(autouse=True)
def clear_module_cache_s15():
    """Clear pyclbr's module cache before and after each test."""
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()

def test_readmodule_dotted_inpackage_s15_1(tmp_path, monkeypatch):
    """
    Execute line 155: package = "%s.%s" % (inpackage, package)

    To reach line 155 we need:
      * `module` to contain a dot (so `i = module.rfind('.') >= 0`),
      * `inpackage` to be non-None,
      * the recursive `_readmodule(package, path, inpackage)` call to
        succeed and return a package tree (so we don't raise before
        reaching line 154).

    We build a real package layout on disk:

        outerpkg_xyz/
            __init__.py
            sub/
                __init__.py
                inner.py

    and call `_readmodule("sub.inner", [str(pkg_dir)], inpackage="outerpkg_xyz")`.
    """
    pkg_dir = tmp_path / 'outerpkg_xyz'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    sub_dir = pkg_dir / 'sub'
    sub_dir.mkdir()
    (sub_dir / '__init__.py').write_text('')
    (sub_dir / 'inner.py').write_text('y = 2\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    tree = _readmodule('sub.inner', [str(pkg_dir)], inpackage='outerpkg_xyz')
    assert isinstance(tree, dict)
    assert 'outerpkg_xyz.sub.inner' in pyclbr._modules
    assert 'outerpkg_xyz.sub' in pyclbr._modules

# === Segment 16 ===
import ast
import sys
import inspect
import pyclbr
from pyclbr import _ModuleBrowser

def test_visit_ImportFrom_returns_for_indented_node_s16_1():
    source = 'if True:\n    from os import path\n'
    tree = ast.parse(source)
    node = tree.body[0].body[0]
    assert isinstance(node, ast.ImportFrom)
    assert node.col_offset != 0
    browser = _ModuleBrowser(module='test', path=[], file='test.py', tree=tree, inpackage=None)
    source_lines, start_line = inspect.getsourcelines(_ModuleBrowser.visit_ImportFrom)
    target_line = None
    for i, line in enumerate(source_lines):
        if line.strip() == 'return':
            target_line = start_line + i
            break
    assert target_line is not None, "Could not find 'return' in visit_ImportFrom"
    executed_lines = set()

    def trace(frame, event, arg):
        if event == 'line' and frame.f_code.co_filename == pyclbr.__file__:
            executed_lines.add(frame.f_lineno)
        return trace
    old_trace = sys.gettrace()
    sys.settrace(trace)
    try:
        browser.visit_ImportFrom(node)
    finally:
        sys.settrace(old_trace)
    assert target_line in executed_lines, f'Line {target_line} (return) was not executed; executed lines: {sorted(executed_lines)}'

# === Segment 17 ===
import ast
import sys
import inspect
import pyclbr
from pyclbr import _ModuleBrowser

def test_visit_ImportFrom_reaches_except_return_s17_1():
    """
    Execute line 257 (`return` inside the `except (ImportError, SyntaxError)`
    block of `_ModuleBrowser.visit_ImportFrom`).

    Strategy: force `_readmodule` to raise an ImportError by referencing a
    module that does not exist on the current path.
    """
    source = 'from nonexistent_module_xyz_12345 import something\n'
    tree = ast.parse(source)
    node = tree.body[0]
    assert isinstance(node, ast.ImportFrom)
    assert node.col_offset == 0
    assert node.module == 'nonexistent_module_xyz_12345'
    browser = _ModuleBrowser(module='test', path=[], file='test.py', tree=tree, inpackage=None)
    source_lines, start_line = inspect.getsourcelines(_ModuleBrowser.visit_ImportFrom)
    target_line = None
    in_except = False
    for i, line in enumerate(source_lines):
        stripped = line.strip()
        if stripped.startswith('except'):
            in_except = True
            continue
        if in_except and stripped == 'return':
            target_line = start_line + i
            break
    assert target_line is not None, "Could not find 'return' in except block"
    executed_lines = set()

    def trace(frame, event, arg):
        if event == 'line' and frame.f_code.co_filename == pyclbr.__file__:
            executed_lines.add(frame.f_lineno)
        return trace
    old_trace = sys.gettrace()
    sys.settrace(trace)
    try:
        browser.visit_ImportFrom(node)
    finally:
        sys.settrace(old_trace)
    assert target_line in executed_lines, f'Line {target_line} (return in except) was not executed; executed lines: {sorted(executed_lines)}'

# === Segment 18 ===
import ast
import os
import sys
import tempfile
import pyclbr
from pyclbr import _ModuleBrowser

def test_visit_ImportFrom_line_261_s18_1():
    """
    Execute line 261 of pyclbr._ModuleBrowser.visit_ImportFrom:
        self.tree[name.asname or name.name] = module[name.name]

    To reach line 261 we need:
      * node.col_offset == 0
      * _readmodule(...) to succeed
      * name.name to be a key in the returned module dict

    We create a temporary module that defines a class, add its directory
    to sys.path (and pass it as `path`), then import that class via an
    ImportFrom node.

    Note: `self.tree` must be a mutable mapping (dict), not an AST Module
    object, otherwise the assignment on line 261 raises TypeError.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        mod_path = os.path.join(tmpdir, 'mymod.py')
        with open(mod_path, 'w') as f:
            f.write('class MyClass:\n    pass\n')
        sys.path.insert(0, tmpdir)
        try:
            source = 'from mymod import MyClass\n'
            tree = ast.parse(source)
            node = tree.body[0]
            assert isinstance(node, ast.ImportFrom)
            assert node.col_offset == 0
            assert node.module == 'mymod'
            assert node.names[0].name == 'MyClass'
            browser = _ModuleBrowser(module='test', path=[tmpdir], file='test.py', tree={}, inpackage=None)
            executed_lines = set()

            def trace(frame, event, arg):
                if event == 'line' and frame.f_code.co_filename == pyclbr.__file__:
                    executed_lines.add(frame.f_lineno)
                return trace
            old_trace = sys.gettrace()
            sys.settrace(trace)
            try:
                browser.visit_ImportFrom(node)
            finally:
                sys.settrace(old_trace)
            assert 261 in executed_lines, f'Line 261 was not executed; executed lines: {sorted(executed_lines)}'
            assert 'MyClass' in browser.tree
        finally:
            sys.path.remove(tmpdir)
            pyclbr._modules.pop('mymod', None)

# === Segment 19 ===
import sys
from unittest import mock
import pyclbr

def test_main_fallback_to_dunder_file_s19_1():
    """Test that _main() executes line 281 (`mod = __file__`).

    Line 281 lives inside the bare `except:` block that guards the read of
    `sys.argv[1]`:

        try:
            mod = sys.argv[1]
        except:
            mod = __file__          # <-- line 281

    To enter the `except` branch we make `sys.argv[1]` raise an exception by
    giving `sys.argv` only one element, so indexing at position 1 raises
    `IndexError`.  The bare `except` catches it and the fallback
    `mod = __file__` on line 281 runs.

    After line 281, `mod` becomes `pyclbr.__file__` (a real path ending in
    ".py"), so `os.path.exists(mod)` is True and the `.py` suffix is
    stripped before `readmodule_ex` is called.  We mock `readmodule_ex`
    to avoid side effects and to confirm the call happened.
    """
    assert pyclbr.__file__ is not None, 'pyclbr.__file__ must not be None'
    assert pyclbr.__file__.lower().endswith('.py'), f'pyclbr source file must end with .py, got {pyclbr.__file__!r}'
    executed_lines = []

    def tracer(frame, event, arg):
        if event == 'line' and frame.f_code.co_name == '_main':
            executed_lines.append(frame.f_lineno)
        return tracer
    original_argv = sys.argv
    sys.argv = ['pyclbr']
    old_tracer = sys.gettrace()
    sys.settrace(tracer)
    try:
        with mock.patch.object(pyclbr, 'readmodule_ex') as mock_read:
            mock_read.return_value = {}
            pyclbr._main()
    finally:
        sys.settrace(old_tracer)
        sys.argv = original_argv
    assert 281 in executed_lines, f'Line 281 was not executed. Lines executed in _main: {sorted(set(executed_lines))}'
    assert mock_read.called, 'readmodule_ex was not called'
    called_module = mock_read.call_args[0][0]
    expected_full = pyclbr.__file__[:-3] if pyclbr.__file__.lower().endswith('.py') else pyclbr.__file__
    expected_base = expected_full.replace('\\', '/').rsplit('/', 1)[-1]
    assert called_module in (expected_full, expected_base), f'Expected readmodule_ex to be called with {expected_full!r} or {expected_base!r}, got {called_module!r}'

# === Segment 20 ===
import os
import sys
from unittest import mock
import pyclbr

def test_main_reaches_else_branch_path_empty_s20_1():
    """Test that _main() executes line 288 (`path = []`).

    Line 288 lives in the `else` branch of `if os.path.exists(mod):`.
    The provided test case sets `sys.argv[1]` to `pyclbr.__file__`, which
    exists on disk, so the `if` branch (line 285) is taken and line 288 is
    never reached.

    Strategy to flip the diverging condition:
    1. Set `sys.argv[1]` to a path that does NOT exist on disk.
    2. `os.path.exists(mod)` evaluates to False, so the `else` branch runs.
    3. Line 288 (`path = []`) is executed.
    4. Mock `readmodule_ex` to avoid side effects from the subsequent call
       `readmodule_ex(mod, path)`.
    """
    nonexistent = '/this/path/definitely/does/not/exist_xyz123.py'
    assert not os.path.exists(nonexistent), f'Precondition failed: {nonexistent!r} unexpectedly exists'
    executed_lines = []

    def tracer(frame, event, arg):
        if event == 'line' and frame.f_code.co_name == '_main':
            executed_lines.append(frame.f_lineno)
        return tracer
    original_argv = sys.argv
    sys.argv = ['pyclbr', nonexistent]
    old_tracer = sys.gettrace()
    sys.settrace(tracer)
    try:
        with mock.patch.object(pyclbr, 'readmodule_ex') as mock_read:
            mock_read.return_value = {}
            pyclbr._main()
    finally:
        sys.settrace(old_tracer)
        sys.argv = original_argv
    assert 288 in executed_lines, f'Line 288 was not executed. Lines executed in _main: {sorted(set(executed_lines))}'
    assert mock_read.called, 'readmodule_ex was not called'
    called_module, called_path = mock_read.call_args[0][:2]
    assert called_module == nonexistent, f'Expected readmodule_ex to be called with {nonexistent!r}, got {called_module!r}'
    assert called_path == [], f'Expected path argument to be [], got {called_path!r}'

# === Segment 21 ===
import sys
import os
import tempfile
from io import StringIO
from contextlib import redirect_stdout
import pyclbr

def test_main_reaches_line_297_s21_1():
    """
    Test that _main() reaches line 297 (the `continue` for __path__ keys)
    by making it read a package, which stores a list value in the tree.

    When pyclbr reads a package (a directory containing __init__.py), the
    returned dict contains a special entry whose value is a list (the
    package's __path__).  In _main(), the loop over `objs` will encounter
    this list value, hit `if isinstance(obj, list):`, and execute the
    `continue` on line 297.

    If line 297 were NOT executed, the code would fall through to
    `if not hasattr(obj, 'indent'): obj.indent = 0`, which would raise
    AttributeError because you cannot set attributes on a list.  Thus a
    passing test (no exception) proves line 297 was executed.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_dir = os.path.join(tmpdir, 'mypackage')
        os.makedirs(pkg_dir)
        init_file = os.path.join(pkg_dir, '__init__.py')
        with open(init_file, 'w') as f:
            f.write('class PkgClass:\n    def pkg_method(self):\n        pass\n\ndef pkg_function():\n    pass\n')
        original_argv = sys.argv
        try:
            sys.argv = ['pyclbr', pkg_dir]
            captured_output = StringIO()
            with redirect_stdout(captured_output):
                pyclbr._main()
            output = captured_output.getvalue()
            lines = [line for line in output.strip().split('\n') if line]
            assert lines, 'Expected _main() to produce output, but got nothing'
            class_lines = [l for l in lines if 'class PkgClass' in l]
            method_lines = [l for l in lines if 'def pkg_method' in l]
            func_lines = [l for l in lines if 'def pkg_function' in l]
            assert class_lines, "Expected 'class PkgClass' in output"
            assert method_lines, "Expected 'def pkg_method' in output"
            assert func_lines, "Expected 'def pkg_function' in output"
            assert class_lines[0].startswith('class PkgClass'), f'Top-level class should have no indent, got: {class_lines[0]!r}'
            assert func_lines[0].startswith('def pkg_function'), f'Top-level function should have no indent, got: {func_lines[0]!r}'
            assert method_lines[0].startswith('  def pkg_method'), f'Nested method should be indented by 2 spaces, got: {method_lines[0]!r}'
        finally:
            sys.argv = original_argv
