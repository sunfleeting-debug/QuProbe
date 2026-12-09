# === Segment 0 ===
import ast
import os
import sys
import textwrap
import pytest
import pyclbr

@pytest.fixture(autouse=True)
def clear_module_cache():
    """Clear pyclbr's module cache before and after each test."""
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()

def _write_module(tmp_path, name, source):
    """Write a Python source file to tmp_path and return the directory."""
    path = tmp_path / (name + '.py')
    path.write_text(textwrap.dedent(source))
    return str(tmp_path)

def test_object_init_basic_s0_1():
    ob = pyclbr._Object('mod', 'name', 'file.py', 1, 5, None)
    assert ob.module == 'mod'
    assert ob.name == 'name'
    assert ob.file == 'file.py'
    assert ob.lineno == 1
    assert ob.end_lineno == 5
    assert ob.parent is None
    assert ob.children == {}

def test_object_init_with_parent_registers_child_s0_2():
    parent = pyclbr._Object('mod', 'parent', 'file.py', 1, 10, None)
    child = pyclbr._Object('mod', 'child', 'file.py', 2, 3, parent)
    assert child.parent is parent
    assert parent.children['child'] is child

def test_function_init_defaults_s0_3():
    fn = pyclbr.Function('mod', 'f', 'file.py', 1)
    assert fn.name == 'f'
    assert fn.is_async is False
    assert fn.end_lineno is None
    assert fn.parent is None

def test_function_init_async_and_end_lineno_s0_4():
    fn = pyclbr.Function('mod', 'f', 'file.py', 1, is_async=True, end_lineno=4)
    assert fn.is_async is True
    assert fn.end_lineno == 4

def test_function_init_with_class_parent_registers_method_s0_5():
    cls = pyclbr.Class('mod', 'C', [], 'file.py', 1)
    fn = pyclbr.Function('mod', 'm', 'file.py', 2, parent=cls)
    assert cls.methods['m'] == 2
    assert cls.children['m'] is fn

def test_function_init_with_function_parent_does_not_register_method_s0_6():
    parent_fn = pyclbr.Function('mod', 'outer', 'file.py', 1)
    inner = pyclbr.Function('mod', 'inner', 'file.py', 2, parent=parent_fn)
    assert inner.parent is parent_fn
    assert parent_fn.children['inner'] is inner

def test_class_init_defaults_s0_7():
    cls = pyclbr.Class('mod', 'C', None, 'file.py', 1)
    assert cls.super == []
    assert cls.methods == {}
    assert cls.end_lineno is None

def test_class_init_with_super_s0_8():
    cls = pyclbr.Class('mod', 'C', ['Base'], 'file.py', 1, end_lineno=10)
    assert cls.super == ['Base']
    assert cls.end_lineno == 10

def test_class_init_with_parent_s0_9():
    parent = pyclbr.Class('mod', 'Outer', [], 'file.py', 1)
    child = pyclbr.Class('mod', 'Inner', [], 'file.py', 2, parent=parent)
    assert child.parent is parent
    assert parent.children['Inner'] is child

def test_nest_function_creates_function_with_parent_s0_10():
    parent = pyclbr.Class('mod', 'C', [], 'file.py', 1)
    fn = pyclbr._nest_function(parent, 'm', 2, 3)
    assert isinstance(fn, pyclbr.Function)
    assert fn.parent is parent
    assert fn.module == 'mod'
    assert fn.file == 'file.py'
    assert fn.lineno == 2
    assert fn.end_lineno == 3
    assert fn.is_async is False

def test_nest_function_async_s0_11():
    parent = pyclbr.Class('mod', 'C', [], 'file.py', 1)
    fn = pyclbr._nest_function(parent, 'm', 2, 3, is_async=True)
    assert fn.is_async is True

def test_nest_class_creates_class_with_parent_s0_12():
    parent = pyclbr.Class('mod', 'Outer', [], 'file.py', 1)
    cls = pyclbr._nest_class(parent, 'Inner', 2, 3, super=['Base'])
    assert isinstance(cls, pyclbr.Class)
    assert cls.parent is parent
    assert cls.super == ['Base']
    assert cls.lineno == 2
    assert cls.end_lineno == 3

def test_nest_class_no_super_s0_13():
    parent = pyclbr.Class('mod', 'Outer', [], 'file.py', 1)
    cls = pyclbr._nest_class(parent, 'Inner', 2, 3)
    assert cls.super == []

def test_readmodule_returns_only_classes_s0_14(tmp_path):
    d = _write_module(tmp_path, 'mymod', '\n        def top_func():\n            pass\n\n        class TopClass:\n            def method(self):\n                pass\n    ')
    res = pyclbr.readmodule('mymod', [d])
    assert 'TopClass' in res
    assert 'top_func' not in res
    assert isinstance(res['TopClass'], pyclbr.Class)

def test_readmodule_ex_returns_classes_and_functions_s0_15(tmp_path):
    d = _write_module(tmp_path, 'mymod2', '\n        def top_func():\n            pass\n\n        class TopClass:\n            pass\n    ')
    res = pyclbr.readmodule_ex('mymod2', [d])
    assert 'TopClass' in res
    assert 'top_func' in res
    assert isinstance(res['top_func'], pyclbr.Function)

def test_readmodule_ex_default_path_none_s0_16(tmp_path):
    d = _write_module(tmp_path, 'mymod3', 'class C: pass\n')
    res = pyclbr.readmodule_ex('mymod3', [d])
    assert 'C' in res

def test_readmodule_missing_module_raises_s0_17():
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule('this_module_does_not_exist_xyz', [])

def test_readmodule_ex_missing_module_raises_s0_18():
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule_ex('this_module_does_not_exist_xyz', [])

def test_readmodule_builtin_module_returns_empty_s0_19():
    res = pyclbr.readmodule('sys')
    assert res == {}

def test_readmodule_ex_builtin_module_returns_empty_s0_20():
    res = pyclbr.readmodule_ex('sys')
    assert res == {}

def test_readmodule_caches_result_s0_21(tmp_path):
    d = _write_module(tmp_path, 'cachemod', 'class C: pass\n')
    res1 = pyclbr.readmodule_ex('cachemod', [d])
    res2 = pyclbr.readmodule_ex('cachemod', [d])
    assert res1 is res2

def test_readmodule_dotted_package_s0_22(tmp_path):
    pkg = tmp_path / 'pkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'sub.py').write_text('class Sub: pass\n')
    res = pyclbr.readmodule_ex('pkg.sub', [str(tmp_path)])
    assert 'Sub' in res

def test_readmodule_dotted_missing_package_raises_s0_23(tmp_path):
    with pytest.raises(ImportError):
        pyclbr._readmodule('nonexistent_pkg_xyz.sub', [str(tmp_path)])

def test_readmodule_inpackage_s0_24(tmp_path):
    pkg = tmp_path / 'pkg2'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'sub.py').write_text('class Sub: pass\n')
    res = pyclbr._readmodule('sub', [str(pkg)], inpackage='pkg2')
    assert 'Sub' in res

def test_module_browser_visit_classdef_s0_25():
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [], 'file.py', tree, None)
    node = ast.parse('class C: pass').body[0]
    browser.visit(node)
    assert 'C' in tree
    assert isinstance(tree['C'], pyclbr.Class)

def test_module_browser_visit_classdef_with_base_in_tree_s0_26():
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [], 'file.py', tree, None)
    src = 'class Base: pass\nclass Derived(Base): pass\n'
    browser.visit(ast.parse(src))
    assert tree['Derived'].super == [tree['Base']]

def test_module_browser_visit_classdef_with_dotted_base_not_in_modules_s0_27():
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [], 'file.py', tree, None)
    node = ast.parse('class C(foo.Bar): pass').body[0]
    browser.visit(node)
    assert tree['C'].super == []

def test_module_browser_visit_classdef_with_dotted_base_in_modules_s0_28():
    pyclbr._modules['foo'] = {'Bar': 'resolved.Bar'}
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [], 'file.py', tree, None)
    node = ast.parse('class C(foo.Bar): pass').body[0]
    browser.visit(node)
    assert tree['C'].super == ['resolved.Bar']

def test_module_browser_visit_functiondef_s0_29():
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [], 'file.py', tree, None)
    node = ast.parse('def f(): pass').body[0]
    browser.visit(node)
    assert 'f' in tree
    assert isinstance(tree['f'], pyclbr.Function)
    assert tree['f'].is_async is False

def test_module_browser_visit_async_functiondef_s0_30():
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [], 'file.py', tree, None)
    node = ast.parse('async def f(): pass').body[0]
    browser.visit(node)
    assert tree['f'].is_async is True

def test_module_browser_nested_class_and_function_s0_31():
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [], 'file.py', tree, None)
    src = 'class C:\n    def m(self): pass\n'
    browser.visit(ast.parse(src))
    assert 'm' in tree['C'].methods
    assert tree['C'].children['m'].parent is tree['C']

def test_module_browser_visit_import_ignores_indented_s0_32():
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [], 'file.py', tree, None)
    src = 'def f():\n    import os\n'
    browser.visit(ast.parse(src))
    assert 'f' in tree

def test_module_browser_visit_importfrom_ignores_indented_s0_33():
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [], 'file.py', tree, None)
    src = 'def f():\n    from os import path\n'
    browser.visit(ast.parse(src))
    assert 'f' in tree

def test_module_browser_visit_importfrom_star_s0_34(tmp_path):
    d = _write_module(tmp_path, 'starmod', '\n        def public_func(): pass\n        def _private_func(): pass\n    ')
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [d], 'file.py', tree, None)
    node = ast.parse('from starmod import *').body[0]
    browser.visit(node)
    assert 'public_func' in tree
    assert '_private_func' not in tree

def test_module_browser_visit_importfrom_named_s0_35(tmp_path):
    d = _write_module(tmp_path, 'namedmod', 'def foo(): pass\n')
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [d], 'file.py', tree, None)
    node = ast.parse('from namedmod import foo').body[0]
    browser.visit(node)
    assert 'foo' in tree

def test_module_browser_visit_importfrom_asname_s0_36(tmp_path):
    d = _write_module(tmp_path, 'asmod', 'def foo(): pass\n')
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [d], 'file.py', tree, None)
    node = ast.parse('from asmod import foo as bar').body[0]
    browser.visit(node)
    assert 'bar' in tree
    assert 'foo' not in tree

def test_module_browser_visit_importfrom_missing_module_s0_37():
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [], 'file.py', tree, None)
    node = ast.parse('from nonexistent_module_xyz import foo').body[0]
    browser.visit(node)
    assert tree == {}

def test_create_tree_basic_s0_38():
    tree = {}
    result = pyclbr._create_tree('mod', [], 'file.py', 'class C: pass\n', tree, None)
    assert result is tree
    assert 'C' in tree

def test_create_tree_syntax_error_s0_39():
    tree = {}
    with pytest.raises(SyntaxError):
        pyclbr._create_tree('mod', [], 'file.py', 'def f(:\n', tree, None)

def test_main_with_file_path_s0_40(tmp_path, capsys, monkeypatch):
    d = _write_module(tmp_path, 'mainmod', 'class C: pass\n')
    filepath = os.path.join(d, 'mainmod.py')
    monkeypatch.setattr(sys, 'argv', ['pyclbr', filepath])
    pyclbr._main()
    out = capsys.readouterr().out
    assert 'class C' in out

def test_main_with_module_name_s0_41(tmp_path, capsys, monkeypatch):
    d = _write_module(tmp_path, 'mainmod2', 'def f(): pass\n')
    monkeypatch.setattr(sys, 'argv', ['pyclbr', 'mainmod2'])
    monkeypatch.syspath_prepend(d)
    pyclbr._main()
    out = capsys.readouterr().out
    assert 'def f' in out

def test_main_with_file_path_prints_nested_s0_42(tmp_path, capsys, monkeypatch):
    d = _write_module(tmp_path, 'mainmod3', '\n        class C:\n            def m(self):\n                pass\n    ')
    filepath = os.path.join(d, 'mainmod3.py')
    monkeypatch.setattr(sys, 'argv', ['pyclbr', filepath])
    pyclbr._main()
    out = capsys.readouterr().out
    assert 'class C' in out
    assert 'def m' in out

# === Segment 1 ===
def test_readmodule_inpackage_does_not_use_sys_path_s1_1(tmp_path):
    import sys
    import pytest
    import pyclbr
    sys_path_dir = tmp_path / 'syspathdir'
    sys_path_dir.mkdir()
    pkg_dir = sys_path_dir / 'uniquepkg_xyz'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('class C: pass\n')
    other_dir = tmp_path / 'otherdir'
    other_dir.mkdir()
    sys.path.insert(0, str(sys_path_dir))
    try:
        with pytest.raises(ModuleNotFoundError):
            pyclbr._readmodule('sub', [str(other_dir)], inpackage='uniquepkg_xyz')
    finally:
        sys.path.remove(str(sys_path_dir))

# === Segment 2 ===
def test_visit_classdef_single_name_base_not_in_tree_s2_1():
    import ast
    import pyclbr
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [], 'file.py', tree, None)
    node = ast.parse('class C(SomeBase): pass\n').body[0]
    browser.visit(node)
    assert 'C' in tree
    assert tree['C'].super == ['SomeBase']

# === Segment 3 ===
def test_visit_import_indented_is_ignored_s3_1():
    import ast
    import pyclbr
    tree = {}
    browser = pyclbr._ModuleBrowser('mod', [], 'file.py', tree, None)
    node = ast.parse('def f():\n    import os\n').body[0].body[0]
    assert node.col_offset != 0
    browser.visit(node)
    assert tree == {}

# === Segment 4 ===
def test_readmodule_inpackage_uses_path_not_sys_path_s1_2_s4_1(tmp_path):
    import sys
    import pytest
    import pyclbr
    path_dir = tmp_path / 'pathdir'
    path_dir.mkdir()
    sys_path_dir = tmp_path / 'syspathdir'
    sys_path_dir.mkdir()
    pkg_dir = sys_path_dir / 'uniquepkg_abc'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('class C: pass\n')
    sys.path.insert(0, str(sys_path_dir))
    try:
        with pytest.raises(ModuleNotFoundError):
            pyclbr._readmodule('sub', [str(path_dir)], inpackage='uniquepkg_abc')
    finally:
        sys.path.remove(str(sys_path_dir))

# === Segment 5 ===
def test_readmodule_inpackage_uses_path_not_sys_path_s1_3_s5_1(tmp_path):
    import sys
    import pytest
    import pyclbr
    path_dir = tmp_path / 'pathdir'
    path_dir.mkdir()
    sys_path_dir = tmp_path / 'syspathdir'
    sys_path_dir.mkdir()
    (sys_path_dir / 'uniquemod_xyz.py').write_text('class C: pass\n')
    sys.path.insert(0, str(sys_path_dir))
    try:
        result = pyclbr._readmodule('uniquemod_xyz', [str(path_dir)], inpackage=None)
        assert 'C' in result
    finally:
        sys.path.remove(str(sys_path_dir))

# === Segment 6 ===
def test_readmodule_missing_package_error_message_uses_package_name_s6_1(tmp_path):
    import sys
    import pytest
    import pyclbr
    sys_path_dir = tmp_path / 'syspathdir'
    sys_path_dir.mkdir()
    (sys_path_dir / 'uniquepkg_xyz.py').write_text('x = 1\n')
    sys.path.insert(0, str(sys_path_dir))
    try:
        with pytest.raises(ImportError) as exc_info:
            pyclbr._readmodule('uniquepkg_xyz.sub', [])
        assert 'uniquepkg_xyz' in str(exc_info.value)
        assert 'uniquepkg_xyz.sub' not in str(exc_info.value)
    finally:
        sys.path.remove(str(sys_path_dir))
        pyclbr._modules.pop('uniquepkg_xyz', None)

# === Segment 7 ===
def test_readmodule_missing_package_error_message_uses_package_name_not_fullmodule_s7_1(tmp_path):
    import sys
    import pytest
    import pyclbr
    sys_path_dir = tmp_path / 'syspathdir'
    sys_path_dir.mkdir()
    (sys_path_dir / 'uniquepkg_abc.py').write_text('x = 1\n')
    sys.path.insert(0, str(sys_path_dir))
    try:
        with pytest.raises(ImportError) as exc_info:
            pyclbr._readmodule('uniquepkg_abc.sub', [])
        assert 'uniquepkg_abc' in str(exc_info.value)
        assert 'uniquepkg_abc.sub' not in str(exc_info.value)
    finally:
        sys.path.remove(str(sys_path_dir))
        pyclbr._modules.pop('uniquepkg_abc', None)

# === Segment 8 ===
def test_readmodule_missing_package_error_message_uses_package_not_inpackage_s8_1(tmp_path):
    import sys
    import pytest
    import pyclbr
    sys_path_dir = tmp_path / 'syspathdir'
    sys_path_dir.mkdir()
    (sys_path_dir / 'uniquepkg_mut.py').write_text('x = 1\n')
    sys.path.insert(0, str(sys_path_dir))
    try:
        with pytest.raises(ImportError) as exc_info:
            pyclbr._readmodule('uniquepkg_mut.sub', [], inpackage='outerpkg')
        msg = str(exc_info.value)
        assert 'No package named uniquepkg_mut' in msg
        assert 'No package named outerpkg' not in msg
    finally:
        sys.path.remove(str(sys_path_dir))
        pyclbr._modules.pop('uniquepkg_mut', None)
        pyclbr._modules.pop('outerpkg.uniquepkg_mut', None)

# === Segment 9 ===
def test_readmodule_ex_returns_tree_when_source_unavailable_s9_1(tmp_path):
    import sys
    import pyclbr
    pkg_dir = tmp_path / 'uniquepkg_src'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')
    import importlib.machinery
    import importlib.util

    class _FailingLoader(importlib.machinery.SourceFileLoader):

        def get_source(self, fullname):
            raise ImportError('source unavailable')
    original_find = importlib.util._find_spec_from_path

    def fake_find(fullname, path):
        if fullname == 'uniquepkg_src.sub':
            loader = _FailingLoader('uniquepkg_src.sub', str(pkg_dir / 'sub.py'))
            return importlib.util.spec_from_loader('uniquepkg_src.sub', loader)
        return original_find(fullname, path)
    importlib.util._find_spec_from_path = fake_find
    sys.path.insert(0, str(tmp_path))
    try:
        result = pyclbr._readmodule('uniquepkg_src.sub', [])
        cached = pyclbr._modules.get('uniquepkg_src.sub')
        assert cached is not None
        assert result is cached
    finally:
        importlib.util._find_spec_from_path = original_find
        sys.path.remove(str(tmp_path))
        pyclbr._modules.pop('uniquepkg_src', None)
        pyclbr._modules.pop('uniquepkg_src.sub', None)

# === Segment 10 ===
def test_readmodule_ex_returns_tree_when_source_is_none_s10_1(tmp_path):
    import sys
    import pyclbr
    import importlib.machinery
    import importlib.util
    pkg_dir = tmp_path / 'uniquepkg_src_none'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')

    class _FailingLoader(importlib.machinery.SourceFileLoader):

        def get_source(self, fullname):
            raise ImportError('source unavailable')
    original_find = importlib.util._find_spec_from_path

    def fake_find(fullname, path):
        if fullname == 'uniquepkg_src_none.sub':
            loader = _FailingLoader('uniquepkg_src_none.sub', str(pkg_dir / 'sub.py'))
            return importlib.util.spec_from_loader('uniquepkg_src_none.sub', loader)
        return original_find(fullname, path)
    importlib.util._find_spec_from_path = fake_find
    sys.path.insert(0, str(tmp_path))
    try:
        result = pyclbr._readmodule('uniquepkg_src_none.sub', [])
        assert result is not None
        assert isinstance(result, dict)
        cached = pyclbr._modules.get('uniquepkg_src_none.sub')
        assert cached is not None
        assert result is cached
    finally:
        importlib.util._find_spec_from_path = original_find
        sys.path.remove(str(tmp_path))
        pyclbr._modules.pop('uniquepkg_src_none', None)
        pyclbr._modules.pop('uniquepkg_src_none.sub', None)

# === Segment 11 ===
def test_readmodule_returns_tree_not_modules_cache_on_get_source_failure_s11_1(tmp_path):
    import sys
    import pyclbr
    import importlib.machinery
    import importlib.util
    pkg_dir = tmp_path / 'uniquepkg_src_mut'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')

    class _FailingLoader(importlib.machinery.SourceFileLoader):

        def get_source(self, fullname):
            raise ImportError('source unavailable')
    original_find = importlib.util._find_spec_from_path

    def fake_find(fullname, path):
        if fullname == 'uniquepkg_src_mut.sub':
            loader = _FailingLoader('uniquepkg_src_mut.sub', str(pkg_dir / 'sub.py'))
            return importlib.util.spec_from_loader('uniquepkg_src_mut.sub', loader)
        return original_find(fullname, path)
    importlib.util._find_spec_from_path = fake_find
    sys.path.insert(0, str(tmp_path))
    try:
        sentinel = {'sentinel_key': 'sentinel_value'}
        pyclbr._modules['__mut_sentinel__'] = sentinel
        result = pyclbr._readmodule('uniquepkg_src_mut.sub', [])
        assert result is not sentinel
        assert result is not pyclbr._modules
        assert '__mut_sentinel__' not in result
        assert isinstance(result, dict)
        cached = pyclbr._modules.get('uniquepkg_src_mut.sub')
        assert cached is not None
        assert result is cached
    finally:
        importlib.util._find_spec_from_path = original_find
        sys.path.remove(str(tmp_path))
        pyclbr._modules.pop('__mut_sentinel__', None)
        pyclbr._modules.pop('uniquepkg_src_mut', None)
        pyclbr._modules.pop('uniquepkg_src_mut.sub', None)

# === Segment 12 ===
def test_readmodule_returns_tree_when_source_is_none_s12_1(tmp_path):
    import sys
    import pyclbr
    import importlib.machinery
    import importlib.util
    pkg_dir = tmp_path / 'uniquepkg_src_none2'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')

    class _NoneSourceLoader(importlib.machinery.SourceFileLoader):

        def get_source(self, fullname):
            return None
    original_find = importlib.util._find_spec_from_path

    def fake_find(fullname, path):
        if fullname == 'uniquepkg_src_none2.sub':
            loader = _NoneSourceLoader('uniquepkg_src_none2.sub', str(pkg_dir / 'sub.py'))
            return importlib.util.spec_from_loader('uniquepkg_src_none2.sub', loader)
        return original_find(fullname, path)
    importlib.util._find_spec_from_path = fake_find
    sys.path.insert(0, str(tmp_path))
    try:
        result = pyclbr._readmodule('uniquepkg_src_none2.sub', [])
        assert result is not None
        assert isinstance(result, dict)
        cached = pyclbr._modules.get('uniquepkg_src_none2.sub')
        assert cached is not None
        assert result is cached
    finally:
        importlib.util._find_spec_from_path = original_find
        sys.path.remove(str(tmp_path))
        pyclbr._modules.pop('uniquepkg_src_none2', None)
        pyclbr._modules.pop('uniquepkg_src_none2.sub', None)

# === Segment 13 ===
def test_readmodule_returns_tree_when_source_is_none_mutant_kill_s13_1(tmp_path):
    import sys
    import pyclbr
    import importlib.machinery
    import importlib.util
    pkg_dir = tmp_path / 'uniquepkg_src_none_mutkill'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')

    class _NoneSourceLoader(importlib.machinery.SourceFileLoader):

        def get_source(self, fullname):
            return None
    original_find = importlib.util._find_spec_from_path

    def fake_find(fullname, path):
        if fullname == 'uniquepkg_src_none_mutkill.sub':
            loader = _NoneSourceLoader('uniquepkg_src_none_mutkill.sub', str(pkg_dir / 'sub.py'))
            return importlib.util.spec_from_loader('uniquepkg_src_none_mutkill.sub', loader)
        return original_find(fullname, path)
    importlib.util._find_spec_from_path = fake_find
    sys.path.insert(0, str(tmp_path))
    try:
        result = pyclbr._readmodule('uniquepkg_src_none_mutkill.sub', [])
        cached = pyclbr._modules.get('uniquepkg_src_none_mutkill.sub')
        assert cached is not None
        assert result is cached, 'Expected _readmodule to return the cached per-module tree object, but got a different object (mutant returns {}).'
    finally:
        importlib.util._find_spec_from_path = original_find
        sys.path.remove(str(tmp_path))
        pyclbr._modules.pop('uniquepkg_src_none_mutkill', None)
        pyclbr._modules.pop('uniquepkg_src_none_mutkill.sub', None)

# === Segment 14 ===
def test_readmodule_returns_tree_not_modules_cache_when_source_is_none_s14_1(tmp_path):
    import sys
    import pyclbr
    import importlib.machinery
    import importlib.util
    pkg_dir = tmp_path / 'uniquepkg_src_none_retmod'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')

    class _NoneSourceLoader(importlib.machinery.SourceFileLoader):

        def get_source(self, fullname):
            return None
    original_find = importlib.util._find_spec_from_path

    def fake_find(fullname, path):
        if fullname == 'uniquepkg_src_none_retmod.sub':
            loader = _NoneSourceLoader('uniquepkg_src_none_retmod.sub', str(pkg_dir / 'sub.py'))
            return importlib.util.spec_from_loader('uniquepkg_src_none_retmod.sub', loader)
        return original_find(fullname, path)
    importlib.util._find_spec_from_path = fake_find
    sys.path.insert(0, str(tmp_path))
    try:
        pyclbr._modules['uniquepkg_src_none_retmod_sentinel'] = {'sentinel': 1}
        result = pyclbr._readmodule('uniquepkg_src_none_retmod.sub', [])
        assert 'uniquepkg_src_none_retmod_sentinel' not in result, 'Mutant returned the global _modules cache instead of the per-module tree.'
        assert result is pyclbr._modules.get('uniquepkg_src_none_retmod.sub')
    finally:
        importlib.util._find_spec_from_path = original_find
        sys.path.remove(str(tmp_path))
        pyclbr._modules.pop('uniquepkg_src_none_retmod', None)
        pyclbr._modules.pop('uniquepkg_src_none_retmod.sub', None)
        pyclbr._modules.pop('uniquepkg_src_none_retmod_sentinel', None)

# === Segment 15 ===
def test_visit_import_skips_indented_imports_s15_1(tmp_path):
    import sys
    import pyclbr
    pkg_dir = tmp_path / 'uniquepkg_indent_import_mutkill'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')
    (pkg_dir / 'main.py').write_text('def f():\n    import uniquepkg_indent_import_mutkill.sub\n')
    sys.path.insert(0, str(tmp_path))
    try:
        pyclbr._modules.pop('uniquepkg_indent_import_mutkill', None)
        pyclbr._modules.pop('uniquepkg_indent_import_mutkill.sub', None)
        pyclbr._modules.pop('uniquepkg_indent_import_mutkill.main', None)
        pyclbr._readmodule('uniquepkg_indent_import_mutkill.main', [])
        assert 'uniquepkg_indent_import_mutkill.sub' not in pyclbr._modules, 'Indented import should have been skipped by visit_Import, but the submodule was registered in _modules.'
    finally:
        sys.path.remove(str(tmp_path))
        pyclbr._modules.pop('uniquepkg_indent_import_mutkill', None)
        pyclbr._modules.pop('uniquepkg_indent_import_mutkill.sub', None)
        pyclbr._modules.pop('uniquepkg_indent_import_mutkill.main', None)

# === Segment 16 ===
def test_visit_import_skips_negative_col_offset_s16_1(tmp_path):
    import sys
    import pyclbr
    pkg_dir = tmp_path / 'uniquepkg_neg_col_mutkill'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')
    sys.path.insert(0, str(tmp_path))
    try:
        pyclbr._modules.pop('uniquepkg_neg_col_mutkill', None)
        pyclbr._modules.pop('uniquepkg_neg_col_mutkill.sub', None)
        import ast
        node = ast.Import(names=[ast.alias(name='uniquepkg_neg_col_mutkill.sub', asname=None)])
        node.col_offset = -1
        browser = pyclbr._ModuleBrowser(module='uniquepkg_neg_col_mutkill.main', path=[], file=str(pkg_dir / 'main.py'), tree={}, inpackage=None)
        browser.visit_Import(node)
        assert 'uniquepkg_neg_col_mutkill.sub' not in pyclbr._modules, 'Import with negative col_offset should have been skipped by visit_Import, but the submodule was registered in _modules.'
    finally:
        sys.path.remove(str(tmp_path))
        pyclbr._modules.pop('uniquepkg_neg_col_mutkill', None)
        pyclbr._modules.pop('uniquepkg_neg_col_mutkill.sub', None)

# === Segment 17 ===
def test_visit_import_skips_indented_import_s17_1(tmp_path):
    import sys
    import pyclbr
    pkg_dir = tmp_path / 'uniquepkg_indent_mutkill2'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')
    (pkg_dir / 'main.py').write_text('def f():\n    import uniquepkg_indent_mutkill2.sub\n')
    sys.path.insert(0, str(tmp_path))
    try:
        pyclbr._modules.pop('uniquepkg_indent_mutkill2', None)
        pyclbr._modules.pop('uniquepkg_indent_mutkill2.sub', None)
        pyclbr._modules.pop('uniquepkg_indent_mutkill2.main', None)
        pyclbr._readmodule('uniquepkg_indent_mutkill2.main', [])
        assert 'uniquepkg_indent_mutkill2.sub' not in pyclbr._modules, 'Indented import should have been skipped by visit_Import, but the submodule was registered in _modules.'
    finally:
        sys.path.remove(str(tmp_path))
        pyclbr._modules.pop('uniquepkg_indent_mutkill2', None)
        pyclbr._modules.pop('uniquepkg_indent_mutkill2.sub', None)
        pyclbr._modules.pop('uniquepkg_indent_mutkill2.main', None)

# === Segment 18 ===
def test_visit_import_processes_top_level_import_s18_1(tmp_path):
    import sys
    import pyclbr
    pkg_dir = tmp_path / 'uniquepkg_toplevel_mutkill'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')
    (pkg_dir / 'main.py').write_text('import uniquepkg_toplevel_mutkill.sub\n')
    sys.path.insert(0, str(tmp_path))
    try:
        pyclbr._modules.pop('uniquepkg_toplevel_mutkill', None)
        pyclbr._modules.pop('uniquepkg_toplevel_mutkill.sub', None)
        pyclbr._modules.pop('uniquepkg_toplevel_mutkill.main', None)
        pyclbr._readmodule('uniquepkg_toplevel_mutkill.main', [])
        assert 'uniquepkg_toplevel_mutkill.sub' in pyclbr._modules, 'Top-level import should have been processed by visit_Import, but the submodule was not registered in _modules.'
    finally:
        sys.path.remove(str(tmp_path))
        pyclbr._modules.pop('uniquepkg_toplevel_mutkill', None)
        pyclbr._modules.pop('uniquepkg_toplevel_mutkill.sub', None)
        pyclbr._modules.pop('uniquepkg_toplevel_mutkill.main', None)

# === Segment 19 ===
def test_visit_import_order_matters_s19_1(tmp_path):
    import sys
    import pyclbr
    pkg_dir = tmp_path / 'uniquepkg_order_mutkill'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'a.py').write_text('x = 1\n')
    (pkg_dir / 'b.py').write_text('y = 2\n')
    (pkg_dir / 'main.py').write_text('import uniquepkg_order_mutkill.b\nimport uniquepkg_order_mutkill.a\n')
    sys.path.insert(0, str(tmp_path))
    try:
        pyclbr._modules.pop('uniquepkg_order_mutkill', None)
        pyclbr._modules.pop('uniquepkg_order_mutkill.a', None)
        pyclbr._modules.pop('uniquepkg_order_mutkill.b', None)
        pyclbr._modules.pop('uniquepkg_order_mutkill.main', None)
        pyclbr._readmodule('uniquepkg_order_mutkill.main', [])
        keys = list(pyclbr._modules.keys())
        idx_b = keys.index('uniquepkg_order_mutkill.b')
        idx_a = keys.index('uniquepkg_order_mutkill.a')
        assert idx_b < idx_a, f'Imports should be processed in source order (b before a), but got order: {keys}'
    finally:
        sys.path.remove(str(tmp_path))
        pyclbr._modules.pop('uniquepkg_order_mutkill', None)
        pyclbr._modules.pop('uniquepkg_order_mutkill.a', None)
        pyclbr._modules.pop('uniquepkg_order_mutkill.b', None)
        pyclbr._modules.pop('uniquepkg_order_mutkill.main', None)

# === Segment 20 ===
def test_visit_import_inpackage_propagated_s20_1(tmp_path):
    import sys
    import pyclbr
    pkg_dir = tmp_path / 'uniquepkg_inpkg_mutkill'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')
    (pkg_dir / 'main.py').write_text('import sub\n')
    sys.path.insert(0, str(tmp_path))
    try:
        for key in list(pyclbr._modules):
            if key.startswith('uniquepkg_inpkg_mutkill') or key == 'sub':
                pyclbr._modules.pop(key, None)
        pyclbr._readmodule('main', [str(pkg_dir)], inpackage='uniquepkg_inpkg_mutkill')
        assert 'uniquepkg_inpkg_mutkill.sub' in pyclbr._modules, f'Top-level import inside a package submodule should be resolved with inpackage propagated, registering the qualified name. Got keys: {list(pyclbr._modules.keys())}'
        assert 'sub' not in pyclbr._modules, "Submodule should not be registered under the bare name 'sub' when read as part of a package."
    finally:
        sys.path.remove(str(tmp_path))
        for key in list(pyclbr._modules):
            if key.startswith('uniquepkg_inpkg_mutkill') or key == 'sub':
                pyclbr._modules.pop(key, None)

# === Segment 21 ===
def test_visit_import_inpackage_propagated_mutkill_s21_1(tmp_path):
    import sys
    import pyclbr
    pkg_dir = tmp_path / 'uniquepkg_inpkg_mutkill2'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')
    (pkg_dir / 'main.py').write_text('import sub\n')
    sys.path.insert(0, str(tmp_path))
    try:
        for key in list(pyclbr._modules):
            if key.startswith('uniquepkg_inpkg_mutkill2') or key == 'sub':
                pyclbr._modules.pop(key, None)
        pyclbr._readmodule('main', [str(pkg_dir)], inpackage='uniquepkg_inpkg_mutkill2')
        assert 'uniquepkg_inpkg_mutkill2.sub' in pyclbr._modules, f'Top-level import inside a package submodule should be resolved with inpackage propagated, registering the qualified name. Got keys: {list(pyclbr._modules.keys())}'
        assert 'sub.sub' not in pyclbr._modules, "Submodule should not be registered under the wrong qualified name 'sub.sub'."
    finally:
        sys.path.remove(str(tmp_path))
        for key in list(pyclbr._modules):
            if key.startswith('uniquepkg_inpkg_mutkill2') or key == 'sub':
                pyclbr._modules.pop(key, None)

# === Segment 22 ===
def test_visit_import_uses_path_not_empty_mutkill_s22_1(tmp_path):
    import sys
    import pyclbr
    pkg_dir = tmp_path / 'uniquepkg_import_path_mutkill'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')
    (pkg_dir / 'main.py').write_text('import sub\n')
    for key in list(pyclbr._modules):
        if key.startswith('uniquepkg_import_path_mutkill') or key == 'sub':
            pyclbr._modules.pop(key, None)
    try:
        pyclbr._readmodule('main', [str(pkg_dir)], inpackage='uniquepkg_import_path_mutkill')
    finally:
        for key in list(pyclbr._modules):
            if key.startswith('uniquepkg_import_path_mutkill') or key == 'sub':
                pyclbr._modules.pop(key, None)

# === Segment 23 ===
def test_visit_import_continue_skips_failed_import_s23_1(tmp_path):
    import sys
    import pyclbr
    pkg_dir = tmp_path / 'uniquepkg_continue_mutkill'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub2.py').write_text('y = 2\n')
    (pkg_dir / 'main.py').write_text('import sub1, sub2\n')
    for key in list(pyclbr._modules):
        if key.startswith('uniquepkg_continue_mutkill') or key in ('sub1', 'sub2'):
            pyclbr._modules.pop(key, None)
    try:
        pyclbr._readmodule('main', [str(pkg_dir)], inpackage='uniquepkg_continue_mutkill')
        assert 'uniquepkg_continue_mutkill.sub2' in pyclbr._modules, f"After sub1 fails to import, `continue` should let sub2 be processed.  Mutant's `return` aborts early.  Got keys: {list(pyclbr._modules.keys())}"
    finally:
        for key in list(pyclbr._modules):
            if key.startswith('uniquepkg_continue_mutkill') or key in ('sub1', 'sub2'):
                pyclbr._modules.pop(key, None)

# === Segment 24 ===
def test_readmodule_inpackage_uses_path_not_sys_path_s24_1(tmp_path):
    import sys
    import pyclbr
    pkg_dir = tmp_path / 'uniquepkg_inpkg_path_mutkill'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text('x = 1\n')
    other_dir = tmp_path / 'other'
    other_dir.mkdir()
    (other_dir / 'sub.py').write_text('y = 2\n')
    for key in list(pyclbr._modules):
        if key.startswith('uniquepkg_inpkg_path_mutkill') or key == 'sub':
            pyclbr._modules.pop(key, None)
    sys.path.insert(0, str(other_dir))
    try:
        pyclbr._readmodule('sub', [str(pkg_dir)], inpackage=None)
        assert 'sub' in pyclbr._modules, 'With inpackage=None, _readmodule must search path + sys.path; the mutant incorrectly restricts the search to path only.'
    finally:
        sys.path.remove(str(other_dir))
        for key in list(pyclbr._modules):
            if key.startswith('uniquepkg_inpkg_path_mutkill') or key == 'sub':
                pyclbr._modules.pop(key, None)

# === Segment 25 ===
def test_readmodule_inpackage_empty_string_uses_sys_path_s25_1(tmp_path):
    import sys
    import pyclbr
    pkg_dir = tmp_path / 'uniquepkg_empty_inpkg_mutkill'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    other_dir = tmp_path / 'other_empty_inpkg'
    other_dir.mkdir()
    (other_dir / 'onlyonsyspath.py').write_text('z = 3\n')
    for key in list(pyclbr._modules):
        if key.startswith('uniquepkg_empty_inpkg_mutkill') or key == 'onlyonsyspath':
            pyclbr._modules.pop(key, None)
    sys.path.insert(0, str(other_dir))
    try:
        raised = False
        try:
            pyclbr._readmodule('onlyonsyspath', [str(pkg_dir)], inpackage='')
        except ModuleNotFoundError:
            raised = True
        assert raised, "With inpackage='' (not None), _readmodule must use search_path = path only, so a module present only on sys.path must NOT be found. The mutant treats '' as falsy and incorrectly appends sys.path."
    finally:
        sys.path.remove(str(other_dir))
        for key in list(pyclbr._modules):
            if key.startswith('uniquepkg_empty_inpkg_mutkill') or key == 'onlyonsyspath':
                pyclbr._modules.pop(key, None)

# === Segment 26 ===
def test_readmodule_dotted_submodule_inpackage_s26_1(tmp_path):
    import sys
    import pyclbr
    base = tmp_path / 'outerpkg'
    base.mkdir()
    (base / '__init__.py').write_text('')
    inner = base / 'innerpkg'
    inner.mkdir()
    (inner / '__init__.py').write_text('')
    (inner / 'leaf.py').write_text('class Leaf:\n    pass\n')
    for key in list(pyclbr._modules):
        if key.startswith('outerpkg') or key.startswith('innerpkg'):
            pyclbr._modules.pop(key, None)
    try:
        result = pyclbr._readmodule('innerpkg.leaf', [str(base)], inpackage='outerpkg')
        assert 'outerpkg.innerpkg.leaf' in pyclbr._modules, "Expected fullmodule 'outerpkg.innerpkg.leaf' to be registered; the mutant swaps inpackage/package producing the wrong name."
        assert 'innerpkg.outerpkg.leaf' not in pyclbr._modules, "Mutant registered the swapped fullmodule 'innerpkg.outerpkg.leaf'."
        assert 'Leaf' in result, "Expected 'Leaf' class in the parsed tree of the submodule."
    finally:
        for key in list(pyclbr._modules):
            if key.startswith('outerpkg') or key.startswith('innerpkg'):
                pyclbr._modules.pop(key, None)

# === Segment 27 ===
def test_readmodule_dotted_submodule_inpackage_mutkill_s27_1(tmp_path):
    import sys
    import pyclbr
    base = tmp_path / 'outerpkg'
    base.mkdir()
    (base / '__init__.py').write_text('')
    inner = base / 'innerpkg'
    inner.mkdir()
    (inner / '__init__.py').write_text('')
    (inner / 'leaf.py').write_text('class Leaf:\n    pass\n')
    for key in list(pyclbr._modules):
        if key.startswith('outerpkg') or key.startswith('innerpkg'):
            pyclbr._modules.pop(key, None)
    try:
        result = pyclbr._readmodule('innerpkg.leaf', [str(base)], inpackage='outerpkg')
        assert 'outerpkg.innerpkg.leaf' in pyclbr._modules, "Expected fullmodule 'outerpkg.innerpkg.leaf' to be registered; the mutant uses `module` instead of `package` producing a wrong name."
        assert 'outerpkg.innerpkg.leaf.leaf' not in pyclbr._modules, "Mutant registered the wrong fullmodule 'outerpkg.innerpkg.leaf.leaf'."
        assert 'Leaf' in result, "Expected 'Leaf' class in the parsed tree of the submodule."
    finally:
        for key in list(pyclbr._modules):
            if key.startswith('outerpkg') or key.startswith('innerpkg'):
                pyclbr._modules.pop(key, None)

# === Segment 28 ===
def test_readmodule_dotted_submodule_inpackage_mutkill_s28_1(tmp_path):
    import sys
    import pyclbr
    base = tmp_path / 'outerpkg'
    base.mkdir()
    (base / '__init__.py').write_text('')
    inner = base / 'innerpkg'
    inner.mkdir()
    (inner / '__init__.py').write_text('')
    (inner / 'leaf.py').write_text('class Leaf:\n    pass\n')
    for key in list(pyclbr._modules):
        if key.startswith('outerpkg') or key.startswith('innerpkg'):
            pyclbr._modules.pop(key, None)
    try:
        result = pyclbr._readmodule('innerpkg.leaf', [str(base)], inpackage='outerpkg')
        assert 'outerpkg.innerpkg.leaf' in pyclbr._modules, "Expected fullmodule 'outerpkg.innerpkg.leaf' to be registered; the mutant uses `inpackage` instead of `package` producing a wrong name."
        assert 'outerpkg.outerpkg.leaf' not in pyclbr._modules, "Mutant registered the wrong fullmodule 'outerpkg.outerpkg.leaf'."
        assert 'Leaf' in result, "Expected 'Leaf' class in the parsed tree of the submodule."
    finally:
        for key in list(pyclbr._modules):
            if key.startswith('outerpkg') or key.startswith('innerpkg'):
                pyclbr._modules.pop(key, None)

# === Segment 29 ===
def test_visit_import_multiple_names_order_s29_1(tmp_path):
    import sys
    import pyclbr
    base = tmp_path / 'pkg'
    base.mkdir()
    (base / '__init__.py').write_text('')
    (base / 'alpha.py').write_text('class Alpha:\n    pass\n')
    (base / 'beta.py').write_text('class Beta:\n    pass\n')
    (base / 'importer.py').write_text('import pkg.alpha, pkg.beta\n')
    for key in list(pyclbr._modules):
        if key.startswith('pkg'):
            pyclbr._modules.pop(key, None)
    try:
        pyclbr._readmodule('pkg.importer', [str(tmp_path)])
        keys = [k for k in pyclbr._modules if k.startswith('pkg.')]
        assert 'pkg.alpha' in keys, "Expected 'pkg.alpha' to be registered."
        assert 'pkg.beta' in keys, "Expected 'pkg.beta' to be registered."
        assert keys.index('pkg.alpha') < keys.index('pkg.beta'), "Expected 'pkg.alpha' to be registered before 'pkg.beta' (import order in source); the mutant reverses the iteration order."
    finally:
        for key in list(pyclbr._modules):
            if key.startswith('pkg'):
                pyclbr._modules.pop(key, None)
