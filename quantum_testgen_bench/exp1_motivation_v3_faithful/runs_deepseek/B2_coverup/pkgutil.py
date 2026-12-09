# === Segment 0 ===
import os
import sys
import types
import pytest
import pkgutil

def test_extend_path_non_list_returns_unchanged_s0_1():
    path = ('a', 'b')
    result = pkgutil.extend_path(path, 'somepkg')
    assert result is path

def test_extend_path_parent_package_missing_s0_2(monkeypatch):
    monkeypatch.delitem(sys.modules, 'nonexistent_parent_xyz', raising=False)
    path = ['orig']
    result = pkgutil.extend_path(path, 'nonexistent_parent_xyz.child')
    assert result == ['orig']
    assert result is not path

def test_extend_path_parent_package_no_path_attr_s0_3(monkeypatch):
    mod = types.ModuleType('parent_no_path_xyz')
    monkeypatch.setitem(sys.modules, 'parent_no_path_xyz', mod)
    path = ['orig']
    result = pkgutil.extend_path(path, 'parent_no_path_xyz.child')
    assert result == ['orig']

def test_extend_path_with_find_spec_s0_4(monkeypatch, tmp_path):
    pkgdir = tmp_path / 'mypkg'
    pkgdir.mkdir()
    (pkgdir / '__init__.py').write_text('')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    path = []
    result = pkgutil.extend_path(path, 'mypkg')
    assert str(pkgdir) in result
    assert path == []

def test_extend_path_find_spec_none_s0_5(monkeypatch, tmp_path):

    class FakeFinder:

        def find_spec(self, name):
            return None
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: FakeFinder())
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    path = []
    result = pkgutil.extend_path(path, 'mypkg')
    assert result == []

def test_extend_path_find_loader_s0_6(monkeypatch, tmp_path):

    class FakeFinder:

        def find_loader(self, name):
            return (None, ['/some/portion'])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: FakeFinder())
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    path = []
    result = pkgutil.extend_path(path, 'mypkg')
    assert '/some/portion' in result

def test_extend_path_portion_duplicate_s0_7(monkeypatch, tmp_path):

    class FakeFinder:

        def find_loader(self, name):
            return (None, ['/dup/portion'])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: FakeFinder())
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    path = ['/dup/portion']
    result = pkgutil.extend_path(path, 'mypkg')
    assert result.count('/dup/portion') == 1

def test_extend_path_non_str_dir_s0_8(monkeypatch):
    monkeypatch.setattr(sys, 'path', [123, None])
    path = []
    result = pkgutil.extend_path(path, 'mypkg')
    assert result == []

def test_extend_path_pkgfile_s0_9(monkeypatch, tmp_path):
    pkgfile = tmp_path / 'mypkg.pkg'
    pkgfile.write_text('# comment\n\n/entry/one\n/entry/two\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    path = []
    result = pkgutil.extend_path(path, 'mypkg')
    assert '/entry/one' in result
    assert '/entry/two' in result
    assert '# comment' not in result

def test_extend_path_pkgfile_open_error_s0_10(monkeypatch, tmp_path):
    pkgfile = tmp_path / 'mypkg.pkg'
    pkgfile.write_text('/entry/one\n')
    real_open = open

    def fake_open(f, *args, **kwargs):
        if str(f) == str(pkgfile):
            raise OSError('boom')
        return real_open(f, *args, **kwargs)
    monkeypatch.setattr('builtins.open', fake_open)
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    captured = []

    class FakeStderr:

        def write(self, s):
            captured.append(s)
    monkeypatch.setattr(sys, 'stderr', FakeStderr())
    path = []
    result = pkgutil.extend_path(path, 'mypkg')
    assert result == []
    assert any(("Can't open" in s for s in captured))

# === Segment 1 ===
import os
import sys
import types
import pytest
import pkgutil

def test_extend_path_parent_package_missing_s1_1(monkeypatch):
    monkeypatch.delitem(sys.modules, 'nonexistent_parent_xyz', raising=False)
    path = ['orig']
    result = pkgutil.extend_path(path, 'nonexistent_parent_xyz.child')
    assert result == ['orig']
    assert result is not path

def test_extend_path_parent_package_no_path_attr_s1_2(monkeypatch):
    mod = types.ModuleType('parent_no_path_xyz')
    monkeypatch.setitem(sys.modules, 'parent_no_path_xyz', mod)
    path = ['orig']
    result = pkgutil.extend_path(path, 'parent_no_path_xyz.child')
    assert result == ['orig']

def test_extend_path_finder_none_s1_3(monkeypatch, tmp_path):
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: None)
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    path = []
    result = pkgutil.extend_path(path, 'mypkg')
    assert result == []

def test_extend_path_find_loader_s1_4(monkeypatch, tmp_path):

    class FakeFinder:

        def find_loader(self, name):
            return (None, ['/some/portion'])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: FakeFinder())
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    path = []
    result = pkgutil.extend_path(path, 'mypkg')
    assert '/some/portion' in result

def test_extend_path_pkgfile_open_error_s1_5(monkeypatch, tmp_path):
    pkgfile = tmp_path / 'mypkg.pkg'
    pkgfile.write_text('/entry/one\n')
    real_open = open

    def fake_open(f, *args, **kwargs):
        if str(f) == str(pkgfile):
            raise OSError('boom')
        return real_open(f, *args, **kwargs)
    monkeypatch.setattr('builtins.open', fake_open)
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    captured = []

    class FakeStderr:

        def write(self, s):
            captured.append(s)
    monkeypatch.setattr(sys, 'stderr', FakeStderr())
    path = []
    result = pkgutil.extend_path(path, 'mypkg')
    assert result == []
    assert any(("Can't open" in s for s in captured))

def test_extend_path_pkgfile_multiple_dirs_s1_6(monkeypatch, tmp_path):
    dir1 = tmp_path / 'd1'
    dir2 = tmp_path / 'd2'
    dir1.mkdir()
    dir2.mkdir()
    (dir1 / 'mypkg.pkg').write_text('/entry/one\n/entry/two\n')
    (dir2 / 'mypkg.pkg').write_text('/entry/three\n')
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: None)
    monkeypatch.setattr(sys, 'path', [str(dir1), str(dir2)])
    path = []
    result = pkgutil.extend_path(path, 'mypkg')
    assert '/entry/one' in result
    assert '/entry/two' in result
    assert '/entry/three' in result

# === Segment 2 ===
import sys
import types
import pytest
import pkgutil

def test_resolve_name_lazy_pattern_initialization_s2_1(monkeypatch):
    monkeypatch.setattr(pkgutil, '_NAME_PATTERN', None)
    result = pkgutil.resolve_name('os.path')
    assert result is sys.modules['os.path']
    assert pkgutil._NAME_PATTERN is not None

def test_resolve_name_invalid_format_s2_2(monkeypatch):
    monkeypatch.setattr(pkgutil, '_NAME_PATTERN', None)
    with pytest.raises(ValueError):
        pkgutil.resolve_name('1234')
    with pytest.raises(ValueError):
        pkgutil.resolve_name('')

def test_resolve_name_colon_module_only_s2_3(monkeypatch):
    monkeypatch.setattr(pkgutil, '_NAME_PATTERN', None)
    result = pkgutil.resolve_name('os.path:')
    assert result is sys.modules['os.path']

def test_resolve_name_colon_with_object_s2_4(monkeypatch):
    monkeypatch.setattr(pkgutil, '_NAME_PATTERN', None)
    result = pkgutil.resolve_name('os.path:join')
    assert result is __import__('os.path', fromlist=['join']).join

def test_resolve_name_no_colon_iteration_s2_5(monkeypatch):
    monkeypatch.setattr(pkgutil, '_NAME_PATTERN', None)
    result = pkgutil.resolve_name('os.path.join')
    assert result is __import__('os.path', fromlist=['join']).join

def test_resolve_name_no_colon_import_error_break_s2_6(monkeypatch):
    monkeypatch.setattr(pkgutil, '_NAME_PATTERN', None)
    fake_pkg = types.ModuleType('_fake_pkg_for_test')
    fake_pkg.attr = 'sentinel'
    monkeypatch.setitem(sys.modules, '_fake_pkg_for_test', fake_pkg)
    result = pkgutil.resolve_name('_fake_pkg_for_test.attr')
    assert result == 'sentinel'
    assert '_fake_pkg_for_test' in sys.modules

# === Segment 3 ===
import sys
import types
import pytest
import pkgutil

def test_walk_packages_seen_and_recursion_s3_1(monkeypatch):
    """Exercise lines 68-93: seen(), recursion, and the ispkg branch."""
    calls = []

    def fake_iter_modules(path=None, prefix=''):
        calls.append((path, prefix))
        if prefix == '':
            yield pkgutil.ModuleInfo(None, 'fakepkg', True)
        else:
            yield pkgutil.ModuleInfo(None, 'fakepkg.sub', False)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    fake_pkg = types.ModuleType('fakepkg')
    fake_pkg.__path__ = ['/some/path']
    monkeypatch.setitem(sys.modules, 'fakepkg', fake_pkg)
    result = list(pkgutil.walk_packages())
    names = [info.name for info in result]
    assert 'fakepkg' in names
    assert 'fakepkg.sub' in names
    assert calls[0] == (None, '')
    assert calls[1] == (['/some/path'], 'fakepkg.')

def test_walk_packages_seen_dedup_s3_2(monkeypatch):
    """Exercise the seen() dedup path (lines 68-71, 91)."""

    def fake_iter_modules(path=None, prefix=''):
        if prefix == '':
            yield pkgutil.ModuleInfo(None, 'fakepkg2', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    fake_pkg = types.ModuleType('fakepkg2')
    fake_pkg.__path__ = ['/dup/path', '/dup/path']
    monkeypatch.setitem(sys.modules, 'fakepkg2', fake_pkg)
    result = list(pkgutil.walk_packages())
    assert [info.name for info in result] == ['fakepkg2']

def test_walk_packages_import_error_onerror_s3_3(monkeypatch):
    """Exercise lines 79-81: ImportError with onerror."""

    def fake_iter_modules(path=None, prefix=''):
        if prefix == '':
            yield pkgutil.ModuleInfo(None, 'badpkg_import', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    errors = []

    def onerror(name):
        errors.append(name)

    def fake_import(name, *args, **kwargs):
        raise ImportError('nope')
    monkeypatch.setattr('builtins.__import__', fake_import)
    result = list(pkgutil.walk_packages(onerror=onerror))
    assert [info.name for info in result] == ['badpkg_import']
    assert errors == ['badpkg_import']

def test_walk_packages_import_error_no_onerror_s3_4(monkeypatch):
    """Exercise lines 79-80: ImportError without onerror (ignored)."""

    def fake_iter_modules(path=None, prefix=''):
        if prefix == '':
            yield pkgutil.ModuleInfo(None, 'badpkg_import2', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)

    def fake_import(name, *args, **kwargs):
        raise ImportError('nope')
    monkeypatch.setattr('builtins.__import__', fake_import)
    result = list(pkgutil.walk_packages())
    assert [info.name for info in result] == ['badpkg_import2']

def test_walk_packages_generic_exception_onerror_s3_5(monkeypatch):
    """Exercise lines 82-84: generic Exception with onerror."""

    def fake_iter_modules(path=None, prefix=''):
        if prefix == '':
            yield pkgutil.ModuleInfo(None, 'badpkg_exc', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    errors = []

    def onerror(name):
        errors.append(name)

    def fake_import(name, *args, **kwargs):
        raise ValueError('boom')
    monkeypatch.setattr('builtins.__import__', fake_import)
    result = list(pkgutil.walk_packages(onerror=onerror))
    assert [info.name for info in result] == ['badpkg_exc']
    assert errors == ['badpkg_exc']

def test_walk_packages_generic_exception_no_onerror_s3_6(monkeypatch):
    """Exercise lines 82-86: generic Exception without onerror re-raises."""

    def fake_iter_modules(path=None, prefix=''):
        if prefix == '':
            yield pkgutil.ModuleInfo(None, 'badpkg_exc2', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)

    def fake_import(name, *args, **kwargs):
        raise ValueError('boom')
    monkeypatch.setattr('builtins.__import__', fake_import)
    with pytest.raises(ValueError, match='boom'):
        list(pkgutil.walk_packages())

def test_walk_packages_no_path_attr_s3_7(monkeypatch):
    """Exercise line 88: module without __path__ falls back to []."""

    def fake_iter_modules(path=None, prefix=''):
        if prefix == '':
            yield pkgutil.ModuleInfo(None, 'nopathpkg', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    fake_pkg = types.ModuleType('nopathpkg')
    monkeypatch.setitem(sys.modules, 'nopathpkg', fake_pkg)
    result = list(pkgutil.walk_packages())
    assert [info.name for info in result] == ['nopathpkg']

# === Segment 4 ===
import sys
import warnings
from types import ModuleType
import pytest
import pkgutil

def test_get_loader_deprecated_warning_s4_1(monkeypatch):
    monkeypatch.setattr(pkgutil, 'find_loader', lambda name: 'sentinel-loader')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = pkgutil.get_loader('some_nonexistent_module_xyz')
    assert result == 'sentinel-loader'
    assert any((issubclass(w.category, DeprecationWarning) for w in caught))

def test_get_loader_none_in_sys_modules_s4_2(monkeypatch):
    monkeypatch.setitem(sys.modules, 'fake_none_module', None)
    monkeypatch.setattr(pkgutil, 'find_loader', lambda name: 'should-not-be-used')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader('fake_none_module')
    assert result is None

def test_get_loader_module_with_loader_s4_3(monkeypatch):
    module = ModuleType('fake_module_with_loader')
    module.__loader__ = 'the-loader'
    monkeypatch.setitem(sys.modules, 'fake_module_with_loader', module)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader('fake_module_with_loader')
    assert result == 'the-loader'

def test_get_loader_module_without_loader_no_spec_s4_4(monkeypatch):
    module = ModuleType('fake_module_no_spec')
    module.__loader__ = None
    module.__spec__ = None
    monkeypatch.setitem(sys.modules, 'fake_module_no_spec', module)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader('fake_module_no_spec')
    assert result is None

def test_get_loader_module_without_loader_with_spec_s4_5(monkeypatch):
    module = ModuleType('fake_module_with_spec')
    module.__loader__ = None
    module.__spec__ = object()
    monkeypatch.setitem(sys.modules, 'fake_module_with_spec', module)
    monkeypatch.setattr(pkgutil, 'find_loader', lambda name: f'loader-for-{name}')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader('fake_module_with_spec')
    assert result == 'loader-for-fake_module_with_spec'

def test_get_loader_string_name_s4_6(monkeypatch):
    monkeypatch.setattr(pkgutil, 'find_loader', lambda name: f'loader-for-{name}')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader('plain_string_module')
    assert result == 'loader-for-plain_string_module'

# === Segment 5 ===
import pkgutil
import sys
import types
import pytest

def test_iter_modules_path_none_s5_1(monkeypatch):
    """Cover line 106-107: path is None -> iter_importers()."""
    fake_importer = object()

    def fake_iter_importers(fullname=''):
        yield fake_importer

    def fake_iter_importer_modules(importer, prefix=''):
        assert importer is fake_importer
        yield ('mod_a', False)
        yield ('mod_b', True)
    monkeypatch.setattr(pkgutil, 'iter_importers', fake_iter_importers)
    monkeypatch.setattr(pkgutil, 'iter_importer_modules', fake_iter_importer_modules)
    result = list(pkgutil.iter_modules(None, prefix='pfx.'))
    assert len(result) == 2
    assert result[0] == pkgutil.ModuleInfo(fake_importer, 'mod_a', False)
    assert result[1] == pkgutil.ModuleInfo(fake_importer, 'mod_b', True)

def test_iter_modules_path_is_str_raises_s5_2():
    """Cover line 108-109: path is a str -> ValueError."""
    with pytest.raises(ValueError) as excinfo:
        list(pkgutil.iter_modules('some/path'))
    assert 'path must be None or list of paths' in str(excinfo.value)

def test_iter_modules_path_list_s5_3(monkeypatch):
    """Cover line 112 (else branch) and lines 114-119."""
    importer_one = object()
    importer_two = object()

    def fake_get_importer(path_item):
        return {'p1': importer_one, 'p2': importer_two}[path_item]

    def fake_iter_importer_modules(importer, prefix=''):
        if importer is importer_one:
            yield ('dup', False)
            yield ('only_one', True)
        else:
            yield ('dup', True)
            yield ('only_two', False)
    monkeypatch.setattr(pkgutil, 'get_importer', fake_get_importer)
    monkeypatch.setattr(pkgutil, 'iter_importer_modules', fake_iter_importer_modules)
    result = list(pkgutil.iter_modules(['p1', 'p2']))
    assert len(result) == 3
    assert result[0] == pkgutil.ModuleInfo(importer_one, 'dup', False)
    assert result[1] == pkgutil.ModuleInfo(importer_one, 'only_one', True)
    assert result[2] == pkgutil.ModuleInfo(importer_two, 'only_two', False)
    names = [mi.name for mi in result]
    assert names.count('dup') == 1

def test_iter_modules_real_path_s5_4(tmp_path, monkeypatch):
    """Exercise the real code path with an actual directory on disk."""
    (tmp_path / 'realtestmod.py').write_text('x = 1\n')
    pkg_dir = tmp_path / 'realtestpkg'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    path_str = str(tmp_path)
    monkeypatch.setattr(sys, 'path_importer_cache', {k: v for k, v in sys.path_importer_cache.items() if k != path_str})
    result = list(pkgutil.iter_modules([path_str]))
    names = {mi.name: mi.ispkg for mi in result}
    assert names.get('realtestmod') is False
    assert names.get('realtestpkg') is True
    for mi in result:
        assert isinstance(mi, pkgutil.ModuleInfo)
        assert mi.module_finder is not None

# === Segment 6 ===
import sys
import types
import pytest
import pkgutil

def test_iter_importers_relative_name_raises_s6_1():
    with pytest.raises(ImportError) as excinfo:
        list(pkgutil.iter_importers('.relative'))
    assert 'Relative module name' in str(excinfo.value)

def test_iter_importers_dotted_package_without_path_s6_2(monkeypatch):
    fake_mod = types.ModuleType('fake_pkg_no_path')
    assert not hasattr(fake_mod, '__path__')
    real_import_module = pkgutil.importlib.import_module

    def fake_import_module(name):
        if name == 'fake_pkg_no_path':
            return fake_mod
        return real_import_module(name)
    monkeypatch.setattr(pkgutil.importlib, 'import_module', fake_import_module)
    result = list(pkgutil.iter_importers('fake_pkg_no_path.sub'))
    assert result == []

def test_iter_importers_dotted_package_with_path_s6_3(monkeypatch):
    fake_mod = types.ModuleType('fake_pkg_with_path')
    fake_mod.__path__ = ['/some/fake/path']
    real_import_module = pkgutil.importlib.import_module

    def fake_import_module(name):
        if name == 'fake_pkg_with_path':
            return fake_mod
        return real_import_module(name)
    monkeypatch.setattr(pkgutil.importlib, 'import_module', fake_import_module)
    sentinel = object()
    calls = []

    def fake_get_importer(item):
        calls.append(item)
        return sentinel
    monkeypatch.setattr(pkgutil, 'get_importer', fake_get_importer)
    result = list(pkgutil.iter_importers('fake_pkg_with_path.sub'))
    assert result == [sentinel]
    assert calls == ['/some/fake/path']

def test_iter_importers_top_level_s6_4(monkeypatch):
    meta_sentinel = object()
    path_sentinel = object()
    monkeypatch.setattr(sys, 'meta_path', [meta_sentinel])
    monkeypatch.setattr(sys, 'path', ['/fake/sys/path'])
    calls = []

    def fake_get_importer(item):
        calls.append(item)
        return path_sentinel
    monkeypatch.setattr(pkgutil, 'get_importer', fake_get_importer)
    result = list(pkgutil.iter_importers(''))
    assert result == [meta_sentinel, path_sentinel]
    assert calls == ['/fake/sys/path']

# === Segment 7 ===
import importlib
import os
import sys
import types
import pytest
import pkgutil

def test_get_data_spec_none_s7_1(monkeypatch):
    monkeypatch.setattr(importlib.util, 'find_spec', lambda package: None)
    assert pkgutil.get_data('nonexistent_pkg_xyz', 'res.txt') is None

def test_get_data_loader_none_s7_2(monkeypatch):
    spec = types.SimpleNamespace(loader=None)
    monkeypatch.setattr(importlib.util, 'find_spec', lambda package: spec)
    assert pkgutil.get_data('somepkg', 'res.txt') is None

def test_get_data_loader_no_get_data_s7_3(monkeypatch):
    loader = types.SimpleNamespace()
    spec = types.SimpleNamespace(loader=loader)
    monkeypatch.setattr(importlib.util, 'find_spec', lambda package: spec)
    assert pkgutil.get_data('somepkg', 'res.txt') is None

def test_get_data_mod_none_s7_4(monkeypatch):

    class Loader:

        def get_data(self, path):
            return b'data'
    loader = Loader()
    spec = types.SimpleNamespace(loader=loader)
    monkeypatch.setattr(importlib.util, 'find_spec', lambda package: spec)
    monkeypatch.delitem(sys.modules, 'somepkg', raising=False)
    monkeypatch.setattr(importlib._bootstrap, '_load', lambda spec: None)
    assert pkgutil.get_data('somepkg', 'res.txt') is None

def test_get_data_mod_no_file_s7_5(monkeypatch):

    class Loader:

        def get_data(self, path):
            return b'data'
    loader = Loader()
    spec = types.SimpleNamespace(loader=loader)
    mod = types.SimpleNamespace()
    monkeypatch.setattr(importlib.util, 'find_spec', lambda package: spec)
    monkeypatch.setitem(sys.modules, 'somepkg', mod)
    assert pkgutil.get_data('somepkg', 'res.txt') is None

def test_get_data_success_s7_6(monkeypatch):
    captured = {}

    class Loader:

        def get_data(self, path):
            captured['path'] = path
            return b'hello'
    loader = Loader()
    spec = types.SimpleNamespace(loader=loader)
    mod = types.SimpleNamespace(__file__=os.path.join('base', 'dir', 'mod.py'))
    monkeypatch.setattr(importlib.util, 'find_spec', lambda package: spec)
    monkeypatch.setitem(sys.modules, 'somepkg', mod)
    result = pkgutil.get_data('somepkg', 'sub/res.txt')
    assert result == b'hello'
    assert captured['path'] == os.path.join('base', 'dir', 'sub', 'res.txt')

# === Segment 8 ===
import sys
import pkgutil

def test_get_importer_all_hooks_fail_s8_1(monkeypatch):
    path_item = '/nonexistent/path/for/pkgutil/test'
    monkeypatch.delitem(sys.path_importer_cache, path_item, raising=False)

    def failing_hook(path):
        raise ImportError('nope')
    monkeypatch.setattr(sys, 'path_hooks', [failing_hook])
    result = pkgutil.get_importer(path_item)
    assert result is None
    assert path_item not in sys.path_importer_cache

def test_get_importer_first_hook_fails_second_succeeds_s8_2(monkeypatch):
    path_item = '/nonexistent/path/for/pkgutil/test2'
    monkeypatch.delitem(sys.path_importer_cache, path_item, raising=False)
    sentinel = object()

    def failing_hook(path):
        raise ImportError('nope')

    def succeeding_hook(path):
        return sentinel
    monkeypatch.setattr(sys, 'path_hooks', [failing_hook, succeeding_hook])
    result = pkgutil.get_importer(path_item)
    assert result is sentinel
    assert sys.path_importer_cache[path_item] is sentinel

# === Segment 9 ===
import sys
import warnings
import pytest
import pkgutil

def test_find_loader_relative_name_raises_importerror_s9_1(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ImportError) as excinfo:
            pkgutil.find_loader('.relative')
    assert 'Relative module name' in str(excinfo.value)

def test_find_loader_returns_loader_s9_2(monkeypatch):
    fake_loader = object()
    fake_spec = type('FakeSpec', (), {'loader': fake_loader})()

    def fake_find_spec(fullname):
        return fake_spec
    monkeypatch.setattr(pkgutil.importlib.util, 'find_spec', fake_find_spec)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.find_loader('some.module')
    assert result is fake_loader

def test_find_loader_returns_none_when_spec_is_none_s9_3(monkeypatch):

    def fake_find_spec(fullname):
        return None
    monkeypatch.setattr(pkgutil.importlib.util, 'find_spec', fake_find_spec)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.find_loader('some.module')
    assert result is None

def test_find_loader_wraps_exceptions_in_importerror_s9_4(monkeypatch):

    def fake_find_spec(fullname):
        raise ValueError('boom')
    monkeypatch.setattr(pkgutil.importlib.util, 'find_spec', fake_find_spec)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ImportError) as excinfo:
            pkgutil.find_loader('some.module')
    assert 'Error while finding loader' in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, ValueError)

# === Segment 10 ===
import importlib.util
import marshal
import pkgutil

class _FakeStream:

    def __init__(self, data):
        self._data = data
        self._pos = 0

    def read(self, n=-1):
        if n < 0:
            chunk = self._data[self._pos:]
            self._pos = len(self._data)
            return chunk
        chunk = self._data[self._pos:self._pos + n]
        self._pos += len(chunk)
        return chunk

    def readinto(self, b):
        n = len(b)
        chunk = self._data[self._pos:self._pos + n]
        self._pos += len(chunk)
        b[:len(chunk)] = chunk
        return len(chunk)

def test_read_code_returns_none_on_bad_magic_s10_1():
    read_code = pkgutil.read_code
    bad_magic = b'\x00\x00\x00\x00'
    stream = _FakeStream(bad_magic + b'\x00' * 20)
    result = read_code(stream)
    assert result is None

def test_read_code_loads_marshalled_code_s10_2():
    read_code = pkgutil.read_code
    code_obj = compile('x = 1', '<test>', 'exec')
    payload = importlib.util.MAGIC_NUMBER + b'\x00' * 12 + marshal.dumps(code_obj)
    stream = _FakeStream(payload)
    result = read_code(stream)
    assert result is not None
    assert result.co_consts == code_obj.co_consts
    assert result.co_code == code_obj.co_code

# === Segment 11 ===
import sys
import types
import pytest
import pkgutil

def test_iter_importer_modules_without_iter_modules_s11_1(monkeypatch):
    assert hasattr(pkgutil, 'iter_importer_modules')

    class FakeImporter:
        pass
    fake = FakeImporter()
    assert not hasattr(fake, 'iter_modules')
    result = pkgutil.iter_importer_modules(fake, prefix='someprefix')
    assert result == []

def test_iter_importer_modules_with_iter_modules_s11_2(monkeypatch):
    calls = []

    class FakeImporter:

        def iter_modules(self, prefix=''):
            calls.append(prefix)
            return ['a', 'b']
    fake = FakeImporter()
    assert hasattr(fake, 'iter_modules')
    result = pkgutil.iter_importer_modules(fake, prefix='pfx')
    assert result == ['a', 'b']
    assert calls == ['pfx']

# === Segment 12 ===
import os
import pkgutil
import pytest

class _FakeImporter:

    def __init__(self, path):
        self.path = path

def test_iter_file_finder_modules_path_none_s12_1():
    """Line 132: importer.path is None -> return immediately."""
    importer = _FakeImporter(None)
    result = list(pkgutil._iter_file_finder_modules(importer))
    assert result == []

def test_iter_file_finder_modules_path_not_dir_s12_2(monkeypatch):
    """Line 132: importer.path is not a directory -> return immediately."""
    importer = _FakeImporter('/some/nonexistent/path')
    monkeypatch.setattr(os.path, 'isdir', lambda p: False)
    result = list(pkgutil._iter_file_finder_modules(importer))
    assert result == []

def test_iter_file_finder_modules_listdir_oserror_s12_3(monkeypatch):
    """Line 140: os.listdir(importer.path) raises OSError -> filenames = []."""
    importer = _FakeImporter('/fake/dir')
    monkeypatch.setattr(os.path, 'isdir', lambda p: True)

    def fake_listdir(path):
        raise OSError('unreadable')
    monkeypatch.setattr(os, 'listdir', fake_listdir)
    result = list(pkgutil._iter_file_finder_modules(importer))
    assert result == []

def test_iter_file_finder_modules_skip_init_and_dupes_s12_4(monkeypatch):
    """Line 146: skip __init__ and already-yielded modnames."""
    importer = _FakeImporter('/fake/dir')
    monkeypatch.setattr(os.path, 'isdir', lambda p: True)
    monkeypatch.setattr(os, 'listdir', lambda p: ['__init__.py', 'mod.py', 'mod.py'])
    result = list(pkgutil._iter_file_finder_modules(importer))
    assert result == [('mod', False)]

def test_iter_file_finder_modules_nested_listdir_oserror_s12_5(monkeypatch):
    """Line 157: nested os.listdir(path) raises OSError -> dircontents = []."""
    importer = _FakeImporter('/fake/dir')
    monkeypatch.setattr(os.path, 'isdir', lambda p: True)

    def fake_listdir(path):
        if path == '/fake/dir':
            return ['subpkg']
        raise OSError('unreadable subdir')
    monkeypatch.setattr(os, 'listdir', fake_listdir)
    result = list(pkgutil._iter_file_finder_modules(importer))
    assert result == []

def test_iter_file_finder_modules_not_a_package_s12_6(monkeypatch):
    """Line 164: directory without __init__ -> continue (not a package)."""
    importer = _FakeImporter('/fake/dir')
    monkeypatch.setattr(os.path, 'isdir', lambda p: True)

    def fake_listdir(path):
        if path == '/fake/dir':
            return ['notpkg']
        return ['other.py']
    monkeypatch.setattr(os, 'listdir', fake_listdir)
    result = list(pkgutil._iter_file_finder_modules(importer))
    assert result == []

def test_iter_file_finder_modules_is_package_s12_7(monkeypatch):
    """Branch 160->158 and 166->143: subname != __init__ then __init__ found."""
    importer = _FakeImporter('/fake/dir')
    monkeypatch.setattr(os.path, 'isdir', lambda p: True)

    def fake_listdir(path):
        if path == '/fake/dir':
            return ['realpkg']
        return ['other.py', '__init__.py']
    monkeypatch.setattr(os, 'listdir', fake_listdir)
    result = list(pkgutil._iter_file_finder_modules(importer))
    assert result == [('realpkg', True)]

def test_iter_file_finder_modules_skip_dotted_and_empty_s12_8(monkeypatch):
    """Branch 166->143: modname falsy or contains '.' -> skip yield, continue."""
    importer = _FakeImporter('/fake/dir')
    monkeypatch.setattr(os.path, 'isdir', lambda p: True)

    def fake_listdir(path):
        if path == '/fake/dir':
            return ['data.txt', 'a.b.py', 'good.py']
        return []
    monkeypatch.setattr(os, 'listdir', fake_listdir)
    result = list(pkgutil._iter_file_finder_modules(importer))
    assert result == [('good', False)]

def test_iter_file_finder_modules_prefix_s12_9(monkeypatch):
    """Verify prefix is applied to yielded names."""
    importer = _FakeImporter('/fake/dir')
    monkeypatch.setattr(os.path, 'isdir', lambda p: True)
    monkeypatch.setattr(os, 'listdir', lambda p: ['mod.py'])
    result = list(pkgutil._iter_file_finder_modules(importer, prefix='pre.'))
    assert result == [('pre.mod', False)]
