# === Segment 0 ===
import os
import sys
import textwrap
import pytest
import pyclbr

@pytest.fixture
def sample_module(tmp_path):
    """Create a sample module on disk and return (module_name, dir_path)."""
    src = textwrap.dedent('\n        """Sample module for pyclbr tests."""\n\n        CONSTANT = 42\n\n        def top_level_func(a, b=1):\n            return a + b\n\n        async def top_level_async():\n            return 1\n\n        class Base:\n            def base_method(self):\n                pass\n\n        class Derived(Base):\n            attr = 1\n\n            def __init__(self):\n                pass\n\n            def method(self):\n                def nested():\n                    return 1\n                return nested\n\n            class Inner:\n                def inner_method(self):\n                    pass\n        ')
    mod_file = tmp_path / 'sample_mod.py'
    mod_file.write_text(src)
    return ('sample_mod', str(tmp_path))

@pytest.fixture(autouse=True)
def clear_module_cache():
    """Ensure the internal module cache does not leak between tests."""
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()

def test_readmodule_returns_only_classes_s0_1(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule(name, [path])
    assert set(result) == {'Base', 'Derived'}
    for value in result.values():
        assert isinstance(value, pyclbr.Class)

def test_readmodule_ex_returns_classes_and_functions_s0_2(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    assert 'Base' in result
    assert 'Derived' in result
    assert 'top_level_func' in result
    assert 'top_level_async' in result
    assert isinstance(result['top_level_func'], pyclbr.Function)
    assert isinstance(result['top_level_async'], pyclbr.Function)
    assert isinstance(result['Base'], pyclbr.Class)

def test_class_attributes_s0_3(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    derived = result['Derived']
    assert derived.name == 'Derived'
    assert derived.module == name
    assert derived.file.endswith('sample_mod.py')
    assert derived.lineno > 0
    assert derived.end_lineno >= derived.lineno
    assert derived.super == [result['Base']]
    assert 'method' in derived.methods
    assert '__init__' in derived.methods
    assert 'Inner' in derived.children
    assert isinstance(derived.children['Inner'], pyclbr.Class)

def test_function_attributes_s0_4(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    func = result['top_level_func']
    assert func.name == 'top_level_func'
    assert func.module == name
    assert func.lineno > 0
    assert func.end_lineno >= func.lineno
    assert func.is_async is False
    assert func.parent is None
    async_func = result['top_level_async']
    assert async_func.is_async is True

def test_nested_function_parent_and_children_s0_5(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    derived = result['Derived']
    method = derived.children['method']
    assert isinstance(method, pyclbr.Function)
    assert method.parent is derived
    assert 'nested' in method.children
    nested = method.children['nested']
    assert nested.parent is method

def test_class_methods_registered_s0_6(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    base = result['Base']
    assert 'base_method' in base.methods
    assert isinstance(base.methods['base_method'], int)

def test_readmodule_missing_module_raises_s0_7():
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule('this_module_does_not_exist_xyz', [])

def test_readmodule_ex_missing_module_raises_s0_8():
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule_ex('this_module_does_not_exist_xyz', [])

def test_readmodule_caches_result_s0_9(sample_module):
    name, path = sample_module
    first = pyclbr.readmodule_ex(name, [path])
    second = pyclbr.readmodule_ex(name, [path])
    assert first is second

def test_readmodule_builtin_module_s0_10():
    result = pyclbr.readmodule_ex('sys')
    assert result == {}

def test_readmodule_ex_imports_s0_11(tmp_path):
    helper = tmp_path / 'helper_mod.py'
    helper.write_text('def helper_func():\n    return 1\n\nclass HelperClass:\n    pass\n')
    main = tmp_path / 'main_mod.py'
    main.write_text('from helper_mod import helper_func, HelperClass\nimport helper_mod\n')
    result = pyclbr.readmodule_ex('main_mod', [str(tmp_path)])
    assert 'helper_func' in result
    assert 'HelperClass' in result
    assert isinstance(result['helper_func'], pyclbr.Function)
    assert isinstance(result['HelperClass'], pyclbr.Class)

def test_readmodule_ex_star_import_s0_12(tmp_path):
    helper = tmp_path / 'star_helper.py'
    helper.write_text('def public_func():\n    pass\n\ndef _private_func():\n    pass\n\nclass PublicClass:\n    pass\n')
    main = tmp_path / 'star_main.py'
    main.write_text('from star_helper import *\n')
    result = pyclbr.readmodule_ex('star_main', [str(tmp_path)])
    assert 'public_func' in result
    assert 'PublicClass' in result
    assert '_private_func' not in result

def test_readmodule_ex_submodule_s0_13(tmp_path):
    pkg = tmp_path / 'mypkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'sub.py').write_text('class SubClass:\n    pass\n')
    result = pyclbr.readmodule_ex('mypkg.sub', [str(tmp_path)])
    assert 'SubClass' in result
    assert isinstance(result['SubClass'], pyclbr.Class)

def test_readmodule_ex_no_package_raises_s0_14(tmp_path):
    (tmp_path / 'notpkg.py').write_text('x = 1\n')
    with pytest.raises(ImportError):
        pyclbr.readmodule_ex('notpkg.sub', [str(tmp_path)])

def test_class_super_resolution_s0_15(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    derived = result['Derived']
    assert derived.super[0] is result['Base']

def test_function_is_async_flag_s0_16(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    assert result['top_level_func'].is_async is False
    assert result['top_level_async'].is_async is True

def test_readmodule_ex_returns_dict_s0_17(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule_ex(name, [path])
    assert isinstance(result, dict)

def test_readmodule_returns_dict_s0_18(sample_module):
    name, path = sample_module
    result = pyclbr.readmodule(name, [path])
    assert isinstance(result, dict)
    assert all((isinstance(v, pyclbr.Class) for v in result.values()))

# === Segment 1 ===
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
    return (str(tmp_path), name)

def test_readmodule_returns_only_classes_s1_1(tmp_path):
    path, name = _write_module(tmp_path, 'mod_only_classes', '\n        class A:\n            pass\n\n        def func():\n            pass\n\n        class B(A):\n            def method(self):\n                pass\n    ')
    res = pyclbr.readmodule(name, [path])
    assert set(res) == {'A', 'B'}
    assert all((isinstance(v, pyclbr.Class) for v in res.values()))
    assert 'func' not in res

def test_readmodule_ex_includes_functions_and_classes_s1_2(tmp_path):
    path, name = _write_module(tmp_path, 'mod_ex_all', '\n        class A:\n            pass\n\n        def func():\n            pass\n\n        async def afunc():\n            pass\n    ')
    res = pyclbr.readmodule_ex(name, [path])
    assert set(res) == {'A', 'func', 'afunc'}
    assert isinstance(res['A'], pyclbr.Class)
    assert isinstance(res['func'], pyclbr.Function)
    assert res['func'].is_async is False
    assert res['afunc'].is_async is True

def test_readmodule_default_path_none_s1_3(tmp_path, monkeypatch):
    path, name = _write_module(tmp_path, 'mod_default_path', '\n        class C:\n            pass\n    ')
    monkeypatch.syspath_prepend(path)
    res = pyclbr.readmodule(name)
    assert 'C' in res

def test_readmodule_ex_default_path_none_s1_4(tmp_path, monkeypatch):
    path, name = _write_module(tmp_path, 'mod_ex_default_path', '\n        def f():\n            pass\n    ')
    monkeypatch.syspath_prepend(path)
    res = pyclbr.readmodule_ex(name)
    assert 'f' in res

def test_readmodule_missing_module_raises_s1_5():
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule('this_module_does_not_exist_xyz_123')

def test_readmodule_ex_missing_module_raises_s1_6():
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule_ex('this_module_does_not_exist_xyz_123')

def test_readmodule_builtin_module_returns_empty_s1_7():
    res = pyclbr.readmodule_ex('sys')
    assert res == {}

def test_readmodule_dotted_missing_package_raises_s1_8():
    with pytest.raises(ImportError):
        pyclbr.readmodule_ex('nonexistent_pkg_xyz.submodule')

def test_readmodule_dotted_submodule_s1_9(tmp_path, monkeypatch):
    pkg = tmp_path / 'pkg_xyz'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'sub.py').write_text(textwrap.dedent('\n        class SubClass:\n            pass\n    '))
    monkeypatch.syspath_prepend(str(tmp_path))
    res = pyclbr.readmodule_ex('pkg_xyz.sub')
    assert 'SubClass' in res

def test_class_super_resolution_local_s1_10(tmp_path):
    path, name = _write_module(tmp_path, 'mod_super_local', '\n        class Base:\n            pass\n\n        class Derived(Base):\n            pass\n    ')
    res = pyclbr.readmodule(name, [path])
    derived = res['Derived']
    assert derived.super
    assert derived.super[0] is res['Base']

def test_class_super_unresolved_name_s1_11(tmp_path):
    path, name = _write_module(tmp_path, 'mod_super_unresolved', '\n        class Derived(UnknownBase):\n            pass\n    ')
    res = pyclbr.readmodule(name, [path])
    assert res['Derived'].super == ['UnknownBase']

def test_class_super_dotted_unknown_s1_12(tmp_path):
    path, name = _write_module(tmp_path, 'mod_super_dotted', '\n        class Derived(some.module.Base):\n            pass\n    ')
    res = pyclbr.readmodule(name, [path])
    assert res['Derived'].super == []

def test_nested_class_and_methods_s1_13(tmp_path):
    path, name = _write_module(tmp_path, 'mod_nested', '\n        class Outer:\n            class Inner:\n                def inner_method(self):\n                    pass\n\n            def outer_method(self):\n                pass\n    ')
    res = pyclbr.readmodule_ex(name, [path])
    outer = res['Outer']
    assert 'outer_method' in outer.methods
    assert 'Inner' in outer.children
    inner = outer.children['Inner']
    assert isinstance(inner, pyclbr.Class)
    assert 'inner_method' in inner.methods

def test_nested_function_inside_function_s1_14(tmp_path):
    path, name = _write_module(tmp_path, 'mod_nested_func', '\n        def outer():\n            def inner():\n                pass\n            return inner\n    ')
    res = pyclbr.readmodule_ex(name, [path])
    outer = res['outer']
    assert 'inner' in outer.children
    assert isinstance(outer.children['inner'], pyclbr.Function)

def test_import_star_skips_private_s1_15(tmp_path, monkeypatch):
    pkg = tmp_path / 'pkg_star'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'source.py').write_text(textwrap.dedent('\n        class Public:\n            pass\n\n        class _Private:\n            pass\n\n        def public_func():\n            pass\n\n        def _private_func():\n            pass\n    '))
    (pkg / 'consumer.py').write_text('from pkg_star.source import *\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    res = pyclbr.readmodule_ex('pkg_star.consumer', [str(tmp_path)])
    assert 'Public' in res
    assert 'public_func' in res
    assert '_Private' not in res
    assert '_private_func' not in res

def test_import_from_specific_name_s1_16(tmp_path, monkeypatch):
    pkg = tmp_path / 'pkg_from'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'source.py').write_text(textwrap.dedent('\n        class Thing:\n            pass\n    '))
    (pkg / 'consumer.py').write_text('from pkg_from.source import Thing\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    res = pyclbr.readmodule_ex('pkg_from.consumer', [str(tmp_path)])
    assert 'Thing' in res

def test_import_from_asname_s1_17(tmp_path, monkeypatch):
    pkg = tmp_path / 'pkg_asname'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'source.py').write_text(textwrap.dedent('\n        class Thing:\n            pass\n    '))
    (pkg / 'consumer.py').write_text('from pkg_asname.source import Thing as Alias\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    res = pyclbr.readmodule_ex('pkg_asname.consumer', [str(tmp_path)])
    assert 'Alias' in res
    assert 'Thing' not in res

def test_import_from_missing_module_ignored_s1_18(tmp_path):
    path, name = _write_module(tmp_path, 'mod_bad_import', '\n        from definitely_missing_module_xyz import thing\n\n        class StillHere:\n            pass\n    ')
    res = pyclbr.readmodule_ex(name, [path])
    assert 'StillHere' in res

def test_import_inside_function_ignored_s1_19(tmp_path, monkeypatch):
    pkg = tmp_path / 'pkg_indent'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'source.py').write_text('class Hidden:\n    pass\n')
    (pkg / 'consumer.py').write_text(textwrap.dedent('\n        def f():\n            from pkg_indent.source import Hidden\n            return Hidden\n    '))
    monkeypatch.syspath_prepend(str(tmp_path))
    res = pyclbr.readmodule_ex('pkg_indent.consumer', [str(tmp_path)])
    assert 'Hidden' not in res

def test_function_constructor_with_class_parent_s1_20():
    cls = pyclbr.Class('m', 'C', [], 'f.py', 1)
    fn = pyclbr.Function('m', 'meth', 'f.py', 2, parent=cls)
    assert cls.methods['meth'] == 2
    assert cls.children['meth'] is fn

def test_function_constructor_with_non_class_parent_s1_21():
    fn_parent = pyclbr.Function('m', 'outer', 'f.py', 1)
    fn = pyclbr.Function('m', 'inner', 'f.py', 2, parent=fn_parent)
    assert fn_parent.children['inner'] is fn
    assert not hasattr(fn_parent, 'methods')

def test_class_super_none_becomes_empty_list_s1_22():
    cls = pyclbr.Class('m', 'C', None, 'f.py', 1)
    assert cls.super == []

def test_class_super_empty_list_preserved_s1_23():
    cls = pyclbr.Class('m', 'C', [], 'f.py', 1)
    assert cls.super == []

def test_object_end_lineno_default_none_s1_24():
    fn = pyclbr.Function('m', 'f', 'f.py', 1)
    assert fn.end_lineno is None
    cls = pyclbr.Class('m', 'C', [], 'f.py', 1)
    assert cls.end_lineno is None

def test_object_end_lineno_keyword_only_s1_25():
    fn = pyclbr.Function('m', 'f', 'f.py', 1, end_lineno=10)
    assert fn.end_lineno == 10
    cls = pyclbr.Class('m', 'C', [], 'f.py', 1, end_lineno=20)
    assert cls.end_lineno == 20

def test_module_cache_reused_s1_26(tmp_path):
    path, name = _write_module(tmp_path, 'mod_cache', '\n        class Cached:\n            pass\n    ')
    res1 = pyclbr.readmodule_ex(name, [path])
    res2 = pyclbr.readmodule_ex(name, [path])
    assert res1 is res2

def test_readmodule_ex_returns_path_key_for_package_s1_27(tmp_path, monkeypatch):
    pkg = tmp_path / 'pkg_pathkey'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    monkeypatch.syspath_prepend(str(tmp_path))
    res = pyclbr.readmodule_ex('pkg_pathkey')
    assert '__path__' in res

def test_syntax_error_propagates_s1_28(tmp_path):
    path, name = _write_module(tmp_path, 'mod_syntax_err', '\n        class Broken(\n    ')
    with pytest.raises(SyntaxError):
        pyclbr.readmodule_ex(name, [path])

def test_async_method_inside_class_s1_29(tmp_path):
    path, name = _write_module(tmp_path, 'mod_async_method', '\n        class C:\n            async def amethod(self):\n                pass\n    ')
    res = pyclbr.readmodule_ex(name, [path])
    cls = res['C']
    assert 'amethod' in cls.methods
    method = cls.children['amethod']
    assert method.is_async is True

def test_readmodule_ex_relative_import_s1_30(tmp_path, monkeypatch):
    pkg = tmp_path / 'pkg_rel'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'sibling.py').write_text('class Sib:\n    pass\n')
    (pkg / 'consumer.py').write_text('from .sibling import Sib\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    res = pyclbr.readmodule_ex('pkg_rel.consumer', [str(tmp_path)])
    assert 'Sib' in res

# === Segment 2 ===
import os
import sys
import textwrap
import pytest
import pyclbr

@pytest.fixture
def sample_module_s2(tmp_path):
    """Create a sample module on disk and return (module_name, dir_path)."""
    src = textwrap.dedent('\n        """Sample module for pyclbr tests."""\n\n        CONSTANT = 42\n\n        def top_level_func(a, b=1):\n            return a + b\n\n        async def top_level_async():\n            return 1\n\n        class Base:\n            def base_method(self):\n                pass\n\n        class Derived(Base):\n            attr = 1\n\n            def __init__(self):\n                pass\n\n            def method(self):\n                def nested():\n                    return 1\n                return nested\n\n            class Inner:\n                def inner_method(self):\n                    pass\n        ')
    mod_file = tmp_path / 'sample_mod.py'
    mod_file.write_text(src)
    return ('sample_mod', str(tmp_path))

@pytest.fixture(autouse=True)
def clear_module_cache_s2():
    """Ensure the internal module cache does not leak between tests."""
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()

def test_readmodule_returns_only_classes_s2_1(sample_module_s2):
    name, path = sample_module_s2
    result = pyclbr.readmodule(name, [path])
    assert set(result) == {'Base', 'Derived'}
    for value in result.values():
        assert isinstance(value, pyclbr.Class)

def test_readmodule_ex_returns_classes_and_functions_s2_2(sample_module_s2):
    name, path = sample_module_s2
    result = pyclbr.readmodule_ex(name, [path])
    assert 'Base' in result
    assert 'Derived' in result
    assert 'top_level_func' in result
    assert 'top_level_async' in result
    assert isinstance(result['top_level_func'], pyclbr.Function)
    assert isinstance(result['top_level_async'], pyclbr.Function)
    assert isinstance(result['Base'], pyclbr.Class)

def test_class_attributes_s2_3(sample_module_s2):
    name, path = sample_module_s2
    result = pyclbr.readmodule_ex(name, [path])
    derived = result['Derived']
    assert derived.name == 'Derived'
    assert derived.module == name
    assert derived.file.endswith('sample_mod.py')
    assert derived.lineno > 0
    assert derived.end_lineno

def test_readmodule_ex_handles_syntax_error_s2_4(tmp_path):
    """Exercise the try/except path around compile() in readmodule_ex.

    Line 278 in pyclbr is the ``try:`` guarding the ``compile()`` call
    inside ``_readmodule``.  To execute it we must call ``readmodule_ex``
    on a module whose source cannot be compiled, forcing the ``except``
    branch to run.
    """
    bad_src = 'def broken(:\n    pass\n'
    mod_file = tmp_path / 'broken_mod.py'
    mod_file.write_text(bad_src)
    pyclbr._modules.clear()
    try:
        with pytest.raises(SyntaxError):
            pyclbr.readmodule_ex('broken_mod', [str(tmp_path)])
    finally:
        pyclbr._modules.clear()

# === Segment 3 ===
import os
import sys
import subprocess
import textwrap
import pytest
import pyclbr

@pytest.fixture(autouse=True)
def clear_module_cache_s3():
    """Ensure the internal module cache does not leak between tests."""
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()

def test_main_with_py_file_argument_s3_1(tmp_path):
    """Execute pyclbr._main() with a .py file argument to cover the
    `if mod.lower().endswith(".py"):` branch (line 285)."""
    src = textwrap.dedent('\n        """Sample module for pyclbr _main test."""\n\n        class Sample:\n            def method(self):\n                pass\n        ')
    mod_file = tmp_path / 'sample_main_mod.py'
    mod_file.write_text(src)
    result = subprocess.run([sys.executable, '-m', 'pyclbr', str(mod_file)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'Sample' in result.stdout

def test_main_with_py_file_argument_direct_s3_2(tmp_path, monkeypatch, capsys):
    """Directly invoke pyclbr._main() with a .py file to cover line 285."""
    src = textwrap.dedent('\n        """Sample module for direct _main test."""\n\n        class DirectSample:\n            def method(self):\n                pass\n        ')
    mod_file = tmp_path / 'direct_sample_mod.py'
    mod_file.write_text(src)
    monkeypatch.setattr(sys, 'argv', ['pyclbr', str(mod_file)])
    pyclbr._main()
    captured = capsys.readouterr()
    assert 'DirectSample' in captured.out

# === Segment 4 ===
import os
import sys
import textwrap
import pytest
import pyclbr

@pytest.fixture
def sample_module_s4(tmp_path):
    """Create a sample module on disk and return (module_name, dir_path)."""
    src = textwrap.dedent('\n        """Sample module for pyclbr tests."""\n\n        CONSTANT = 42\n\n        def top_level_func(a, b=1):\n            return a + b\n\n        async def top_level_async():\n            return 1\n\n        class Base:\n            def base_method(self):\n                pass\n\n        class Derived(Base):\n            attr = 1\n\n            def __init__(self):\n                pass\n\n            def method(self):\n                def nested():\n                    return 1\n                return nested\n\n            class Inner:\n                def inner_method(self):\n                    pass\n        ')
    mod_file = tmp_path / 'sample_mod.py'
    mod_file.write_text(src)
    return ('sample_mod', str(tmp_path))

@pytest.fixture(autouse=True)
def clear_module_cache_s4():
    """Ensure the internal module cache does not leak between tests."""
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()

def test_readmodule_ex_returns_classes_and_functions_s4_1(sample_module_s4):
    name, path = sample_module_s4
    result = pyclbr.readmodule_ex(name, [path])
    assert 'Base' in result
    assert 'Derived' in result
    assert 'top_level_func' in result
    assert 'top_level_async' in result
    assert isinstance(result['top_level_func'], pyclbr.Function)
    assert isinstance(result['top_level_async'], pyclbr.Function)
    assert isinstance(result['Base'], pyclbr.Class)

def test_function_creation_from_ob_s4_2(sample_module_s4):
    """Exercise the code path that constructs a Function from an _Object.

    This targets the line in pyclbr that does:
        return Function(ob.module, func_name, ob.file, lineno, ...)
    """
    name, path = sample_module_s4
    result = pyclbr.readmodule_ex(name, [path])
    func = result['top_level_func']
    assert isinstance(func, pyclbr.Function)
    assert func.name == 'top_level_func'
    assert func.module == name
    assert func.file.endswith('sample_mod.py')
    assert func.lineno > 0
    async_func = result['top_level_async']
    assert isinstance(async_func, pyclbr.Function)
    assert async_func.name == 'top_level_async'
    assert async_func.module == name
    assert async_func.file.endswith('sample_mod.py')
    assert async_func.lineno > 0

# === Segment 5 ===
import os
import sys
import textwrap
import pytest
import pyclbr

@pytest.fixture(autouse=True)
def clear_module_cache_s5():
    """Ensure the internal module cache does not leak between tests."""
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()

def test_readmodule_package_prefix_s5_1(tmp_path):
    """Execute the branch that prefixes the package with inpackage.

    Line 155 in pyclbr is:
        package = "%s.%s" % (inpackage, package)

    This branch is taken when a module is found inside a package
    directory (i.e. the module's file lives in a subdirectory of one
    of the search paths) and the module itself declares a package
    via a relative import or the directory structure implies one.
    """
    pkg_dir = tmp_path / 'pkg'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'sub.py').write_text(textwrap.dedent('\n            """Submodule inside a package."""\n\n            class SubClass:\n                def method(self):\n                    pass\n            '))
    sys.path.insert(0, str(tmp_path))
    try:
        result = pyclbr.readmodule_ex('pkg.sub', [str(tmp_path)])
    finally:
        sys.path.remove(str(tmp_path))
    assert 'SubClass' in result
    cls = result['SubClass']
    assert isinstance(cls, pyclbr.Class)
    assert cls.module == 'pkg.sub'

# === Segment 6 ===
import sys
import pyclbr

def test_readmodule_ex_builtin_returns_tree_s6_1():
    pyclbr._modules.clear()
    try:
        result = pyclbr.readmodule_ex('sys')
        assert result == {}
        assert isinstance(result, dict)
    finally:
        pyclbr._modules.clear()

# === Segment 7 ===
import sys
import textwrap
import pytest
import pyclbr

@pytest.fixture(autouse=True)
def clear_module_cache_s7():
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()

def test_visit_import_indented_returns_early_s7_1(tmp_path):
    """Cover the early `return` in _ModuleBrowser.visit_Import when
    node.col_offset != 0 (i.e. an import statement that is indented)."""
    src = textwrap.dedent('\n        """Module with an indented import statement."""\n\n        def outer():\n            import os\n            return os\n        ')
    mod_file = tmp_path / 'indented_import_mod.py'
    mod_file.write_text(src)
    result = pyclbr.readmodule_ex('indented_import_mod', [str(tmp_path)])
    assert 'outer' in result
    assert isinstance(result['outer'], pyclbr.Function)
    assert 'os' not in result

# === Segment 8 ===
import sys
import textwrap
import pytest
import pyclbr

@pytest.fixture(autouse=True)
def clear_module_cache_s8():
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()

def test_visit_import_continue_on_import_error_s8_1(tmp_path, monkeypatch):
    """Execute the `continue` in _ModuleBrowser.visit_Import.

    The `continue` is reached when a top-level `import X` statement names a
    module that cannot be imported even with an empty path (i.e. both
    `_readmodule(name, self.path, self.inpackage)` and
    `_readmodule(name, [])` raise ImportError/SyntaxError).
    """
    src = textwrap.dedent('\n        import this_module_does_not_exist_xyz_12345\n\n        class Foo:\n            pass\n        ')
    mod_file = tmp_path / 'importer_mod.py'
    mod_file.write_text(src)
    assert 'this_module_does_not_exist_xyz_12345' not in sys.modules
    result = pyclbr.readmodule_ex('importer_mod', [str(tmp_path)])
    assert 'Foo' in result
    assert isinstance(result['Foo'], pyclbr.Class)

def test_visit_import_continue_on_syntax_error_s8_2(tmp_path):
    """Also exercise the `continue` via a SyntaxError from the imported module."""
    bad_file = tmp_path / 'bad_syntax_mod.py'
    bad_file.write_text('def broken(:\n    pass\n')
    src = textwrap.dedent('\n        import bad_syntax_mod\n\n        class Bar:\n            pass\n        ')
    mod_file = tmp_path / 'importer_mod2.py'
    mod_file.write_text(src)
    result = pyclbr.readmodule_ex('importer_mod2', [str(tmp_path)])
    assert 'Bar' in result
    assert isinstance(result['Bar'], pyclbr.Class)
