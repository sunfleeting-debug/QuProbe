# === Segment 0 ===
import os
import sys
import types
import tempfile
import shutil
import builtins
import pytest
import pkgutil
from pkgutil import extend_path

def test_extend_path_non_list_returns_unchanged_s0_1():
    sentinel = ('not', 'a', 'list')
    assert extend_path(sentinel, 'pkg') is sentinel

def test_extend_path_parent_package_missing_returns_copy_s0_2():
    path = ['/some/dir']
    result = extend_path(path, 'nonexistent_parent_xyz.child')
    assert result == path
    assert result is not path

def test_extend_path_parent_package_without_path_attr_s0_3():
    mod = types.ModuleType('pkg_no_path_attr_xyz')
    sys.modules['pkg_no_path_attr_xyz'] = mod
    try:
        path = ['/a']
        result = extend_path(path, 'pkg_no_path_attr_xyz.child')
        assert result == path
        assert result is not path
    finally:
        del sys.modules['pkg_no_path_attr_xyz']

def test_extend_path_parent_package_with_path_s0_4():
    parent = types.ModuleType('pkg_with_path_xyz')
    parent.__path__ = []
    sys.modules['pkg_with_path_xyz'] = parent
    try:
        path = ['/a']
        result = extend_path(path, 'pkg_with_path_xyz.child')
        assert result == ['/a']
    finally:
        del sys.modules['pkg_with_path_xyz']

def test_extend_path_skips_non_str_and_uses_finder_s0_5():

    class FakeSpec:
        submodule_search_locations = ['/extra/portion']

    class FakeFinder:

        def find_spec(self, name):
            return FakeSpec()
    orig_get_importer = pkgutil.get_importer
    orig_sys_path = sys.path
    pkgutil.get_importer = lambda d: FakeFinder() if d == '/fake' else None
    sys.path = [123, '/fake']
    try:
        path = ['/base']
        result = extend_path(path, 'somepkg')
        assert '/extra/portion' in result
        assert result[0] == '/base'
    finally:
        sys.path = orig_sys_path
        pkgutil.get_importer = orig_get_importer

def test_extend_path_finder_find_spec_none_s0_6():

    class FakeFinder:

        def find_spec(self, name):
            return None
    orig_get_importer = pkgutil.get_importer
    orig_sys_path = sys.path
    pkgutil.get_importer = lambda d: FakeFinder() if d == '/fake2' else None
    sys.path = ['/fake2']
    try:
        path = ['/base2']
        result = extend_path(path, 'somepkg2')
        assert result == ['/base2']
    finally:
        sys.path = orig_sys_path
        pkgutil.get_importer = orig_get_importer

def test_extend_path_finder_find_loader_s0_7():

    class FakeFinder:

        def find_loader(self, name):
            return (None, ['/loader/portion'])
    orig_get_importer = pkgutil.get_importer
    orig_sys_path = sys.path
    pkgutil.get_importer = lambda d: FakeFinder() if d == '/fake3' else None
    sys.path = ['/fake3']
    try:
        path = ['/base3']
        result = extend_path(path, 'somepkg3')
        assert '/loader/portion' in result
    finally:
        sys.path = orig_sys_path
        pkgutil.get_importer = orig_get_importer

def test_extend_path_duplicate_portion_not_added_s0_8():

    class FakeSpec:
        submodule_search_locations = ['/dup']

    class FakeFinder:

        def find_spec(self, name):
            return FakeSpec()
    orig_get_importer = pkgutil.get_importer
    orig_sys_path = sys.path
    pkgutil.get_importer = lambda d: FakeFinder() if d == '/fake4' else None
    sys.path = ['/fake4']
    try:
        path = ['/dup']
        result = extend_path(path, 'somepkg4')
        assert result.count('/dup') == 1
    finally:
        sys.path = orig_sys_path
        pkgutil.get_importer = orig_get_importer

def test_extend_path_pkgfile_reading_s0_9():
    tmpdir = tempfile.mkdtemp()
    try:
        pkgfile = os.path.join(tmpdir, 'mypkg.pkg')
        with open(pkgfile, 'w') as f:
            f.write('# comment\n')
            f.write('\n')
            f.write('/from/pkgfile\n')
            f.write('/another\n')
        orig_get_importer = pkgutil.get_importer
        orig_sys_path = sys.path
        pkgutil.get_importer = lambda d: None
        sys.path = [tmpdir]
        try:
            path = ['/base5']
            result = extend_path(path, 'mypkg')
            assert '/from/pkgfile' in result
            assert '/another' in result
            assert result[0] == '/base5'
        finally:
            sys.path = orig_sys_path
            pkgutil.get_importer = orig_get_importer
    finally:
        shutil.rmtree(tmpdir)

def test_extend_path_pkgfile_open_error_s0_10():
    tmpdir = tempfile.mkdtemp()
    try:
        pkgfile = os.path.join(tmpdir, 'errpkg.pkg')
        with open(pkgfile, 'w') as f:
            f.write('/x\n')
        orig_get_importer = pkgutil.get_importer
        orig_sys_path = sys.path
        orig_open = builtins.open

        def failing_open(p, *args, **kwargs):
            if p == pkgfile:
                raise OSError('boom')
            return orig_open(p, *args, **kwargs)
        pkgutil.get_importer = lambda d: None
        sys.path = [tmpdir]
        builtins.open = failing_open
        try:
            path = ['/base6']
            result = extend_path(path, 'errpkg')
            assert result == ['/base6']
        finally:
            builtins.open = orig_open
            sys.path = orig_sys_path
            pkgutil.get_importer = orig_get_importer
    finally:
        shutil.rmtree(tmpdir)

def test_extend_path_uses_sys_path_when_no_parent_s0_11():

    class FakeSpec:
        submodule_search_locations = ['/syspath/portion']

    class FakeFinder:

        def find_spec(self, name):
            return FakeSpec()
    orig_get_importer = pkgutil.get_importer
    orig_sys_path = sys.path
    pkgutil.get_importer = lambda d: FakeFinder() if d == '/syspathdir' else None
    sys.path = ['/syspathdir']
    try:
        path = ['/base7']
        result = extend_path(path, 'toppkg')
        assert '/syspath/portion' in result
    finally:
        sys.path = orig_sys_path
        pkgutil.get_importer = orig_get_importer

# === Segment 1 ===
import sys
import types
import pytest
import pkgutil

def test_resolve_name_colon_with_object_s1_1(monkeypatch):
    monkeypatch.setattr(pkgutil, '_NAME_PATTERN', None)
    mod = types.ModuleType('_cu_mod_a')
    mod.attr = types.SimpleNamespace(inner=42)
    monkeypatch.setitem(sys.modules, '_cu_mod_a', mod)
    assert pkgutil.resolve_name('_cu_mod_a:attr.inner') == 42
    assert pkgutil._NAME_PATTERN is not None

def test_resolve_name_colon_module_only_s1_2(monkeypatch):
    monkeypatch.setattr(pkgutil, '_NAME_PATTERN', None)
    mod = types.ModuleType('_cu_mod_b')
    monkeypatch.setitem(sys.modules, '_cu_mod_b', mod)
    assert pkgutil.resolve_name('_cu_mod_b:') is mod

def test_resolve_name_invalid_format_s1_3(monkeypatch):
    monkeypatch.setattr(pkgutil, '_NAME_PATTERN', None)
    with pytest.raises(ValueError):
        pkgutil.resolve_name('123bad')

def test_resolve_name_no_colon_walk_s1_4(monkeypatch):
    monkeypatch.setattr(pkgutil, '_NAME_PATTERN', None)
    pkg = types.ModuleType('_cu_pkg')
    pkg.__path__ = []
    sub = types.ModuleType('_cu_pkg.sub')
    sub.leaf = 'leafval'
    monkeypatch.setitem(sys.modules, '_cu_pkg', pkg)
    monkeypatch.setitem(sys.modules, '_cu_pkg.sub', sub)
    assert pkgutil.resolve_name('_cu_pkg.sub.leaf') == 'leafval'

def test_resolve_name_no_colon_import_error_break_s1_5(monkeypatch):
    monkeypatch.setattr(pkgutil, '_NAME_PATTERN', None)
    pkg = types.ModuleType('_cu_pkg2')
    pkg.__path__ = []
    pkg.obj = 'objval'
    monkeypatch.setitem(sys.modules, '_cu_pkg2', pkg)
    assert pkgutil.resolve_name('_cu_pkg2.obj') == 'objval'

def test_resolve_name_no_colon_module_only_s1_6(monkeypatch):
    monkeypatch.setattr(pkgutil, '_NAME_PATTERN', None)
    mod = types.ModuleType('_cu_mod_c')
    monkeypatch.setitem(sys.modules, '_cu_mod_c', mod)
    assert pkgutil.resolve_name('_cu_mod_c') is mod

def test_resolve_name_attribute_error_s1_7(monkeypatch):
    monkeypatch.setattr(pkgutil, '_NAME_PATTERN', None)
    mod = types.ModuleType('_cu_mod_d')
    monkeypatch.setitem(sys.modules, '_cu_mod_d', mod)
    with pytest.raises(AttributeError):
        pkgutil.resolve_name('_cu_mod_d:missing')

# === Segment 2 ===
import sys
import types
import pytest
import pkgutil

def test_walk_packages_import_error_with_onerror_s2_1(monkeypatch):
    """Cover lines 68-71, 73-74, 76-81: seen() and ImportError with onerror."""
    calls = []

    def fake_iter_modules(path=None, prefix=''):
        yield pkgutil.ModuleInfo(None, 'nonexistent_pkg_xyz', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)

    def onerror(name):
        calls.append(name)
    results = list(pkgutil.walk_packages(onerror=onerror))
    assert len(results) == 1
    assert results[0].name == 'nonexistent_pkg_xyz'
    assert calls == ['nonexistent_pkg_xyz']

def test_walk_packages_import_error_no_onerror_s2_2(monkeypatch):
    """Cover lines 68-71, 73-74, 76-81: ImportError without onerror is ignored."""

    def fake_iter_modules(path=None, prefix=''):
        yield pkgutil.ModuleInfo(None, 'nonexistent_pkg_abc', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    results = list(pkgutil.walk_packages())
    assert len(results) == 1
    assert results[0].name == 'nonexistent_pkg_abc'

def test_walk_packages_generic_exception_with_onerror_s2_3(monkeypatch):
    """Cover lines 82-84: generic Exception with onerror."""
    calls = []

    def fake_iter_modules(path=None, prefix=''):
        yield pkgutil.ModuleInfo(None, 'bad_pkg_xyz', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    real_import = __builtins__['__import__'] if isinstance(__builtins__, dict) else __builtins__.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'bad_pkg_xyz':
            raise RuntimeError('boom')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr('builtins.__import__', fake_import)

    def onerror(name):
        calls.append(name)
    results = list(pkgutil.walk_packages(onerror=onerror))
    assert len(results) == 1
    assert calls == ['bad_pkg_xyz']

def test_walk_packages_generic_exception_no_onerror_s2_4(monkeypatch):
    """Cover lines 82-86: generic Exception without onerror re-raises."""

    def fake_iter_modules(path=None, prefix=''):
        yield pkgutil.ModuleInfo(None, 'bad_pkg_abc', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    real_import = __builtins__['__import__'] if isinstance(__builtins__, dict) else __builtins__.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'bad_pkg_abc':
            raise RuntimeError('boom')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr('builtins.__import__', fake_import)
    with pytest.raises(RuntimeError, match='boom'):
        list(pkgutil.walk_packages())

def test_walk_packages_recursion_and_seen_s2_5(monkeypatch):
    """Cover lines 87-93: successful import, __path__ traversal, seen() dedup, recursion."""
    pkg_name = 'fake_pkg_for_walk'
    sub_name = 'fake_pkg_for_walk.sub'
    fake_pkg = types.ModuleType(pkg_name)
    fake_pkg.__path__ = ['/fake/path/one', '/fake/path/one', '/fake/path/two']
    sys.modules[pkg_name] = fake_pkg
    iter_calls = []

    def fake_iter_modules(path=None, prefix=''):
        iter_calls.append((path, prefix))
        if prefix == '':
            yield pkgutil.ModuleInfo(None, pkg_name, True)
        elif prefix == pkg_name + '.':
            yield pkgutil.ModuleInfo(None, sub_name, False)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    try:
        results = list(pkgutil.walk_packages())
    finally:
        sys.modules.pop(pkg_name, None)
    names = [r.name for r in results]
    assert pkg_name in names
    assert sub_name in names
    assert len(iter_calls) == 2
    assert iter_calls[0] == (None, '')
    assert iter_calls[1][0] == ['/fake/path/one', '/fake/path/two']
    assert iter_calls[1][1] == pkg_name + '.'

def test_walk_packages_seen_dedup_direct_s2_6(monkeypatch):
    """Directly exercise seen() dedup logic via repeated path entries."""
    pkg_name = 'fake_pkg_seen_test'
    fake_pkg = types.ModuleType(pkg_name)
    fake_pkg.__path__ = ['/a', '/a', '/b', '/b', '/c']
    sys.modules[pkg_name] = fake_pkg
    iter_calls = []

    def fake_iter_modules(path=None, prefix=''):
        iter_calls.append((path, prefix))
        if prefix == '':
            yield pkgutil.ModuleInfo(None, pkg_name, True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    try:
        list(pkgutil.walk_packages())
    finally:
        sys.modules.pop(pkg_name, None)
    assert len(iter_calls) == 2
    assert iter_calls[1][0] == ['/a', '/b', '/c']

# === Segment 3 ===
import sys
import types
import warnings
import pytest
import pkgutil

def test_get_loader_deprecated_warning_s3_1():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        pkgutil.get_loader('sys')
        assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_get_loader_none_in_sys_modules_s3_2():
    name = 'pkgutil_test_none_module'
    sys.modules[name] = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert pkgutil.get_loader(name) is None
    finally:
        del sys.modules[name]

def test_get_loader_module_with_loader_s3_3():
    mod = types.ModuleType('pkgutil_test_mod_with_loader')
    sentinel = object()
    mod.__loader__ = sentinel
    sys.modules[mod.__name__] = mod
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert pkgutil.get_loader(mod.__name__) is sentinel
    finally:
        del sys.modules[mod.__name__]

def test_get_loader_module_without_loader_or_spec_s3_4():
    mod = types.ModuleType('pkgutil_test_mod_no_loader_no_spec')
    mod.__loader__ = None
    mod.__spec__ = None
    sys.modules[mod.__name__] = mod
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert pkgutil.get_loader(mod.__name__) is None
    finally:
        del sys.modules[mod.__name__]

def test_get_loader_module_with_spec_no_loader_s3_5():
    mod = types.ModuleType('pkgutil_test_mod_spec_no_loader')
    mod.__loader__ = None
    mod.__spec__ = types.SimpleNamespace(loader=None)
    sys.modules[mod.__name__] = mod
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = pkgutil.get_loader(mod.__name__)
        assert result is None
    finally:
        del sys.modules[mod.__name__]

def test_get_loader_string_name_s3_6():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.get_loader('sys')
    assert loader is not None

# === Segment 4 ===
import sys
import types
import importlib
import pytest
import pkgutil

def test_iter_importers_relative_name_raises_s4_1():
    with pytest.raises(ImportError) as excinfo:
        list(pkgutil.iter_importers('.relative'))
    assert 'Relative module name' in str(excinfo.value)
    assert '.relative' in str(excinfo.value)

def test_iter_importers_dotted_package_with_path_s4_2(monkeypatch):
    import tempfile
    import os
    tmpdir = tempfile.mkdtemp()
    try:
        fake_pkg = types.ModuleType('fake_pkg_with_path')
        fake_pkg.__path__ = [tmpdir]
        sys.modules['fake_pkg_with_path'] = fake_pkg
        try:
            importers = list(pkgutil.iter_importers('fake_pkg_with_path.submodule'))
            assert len(importers) == 1
            assert importers[0] is not None
        finally:
            del sys.modules['fake_pkg_with_path']
    finally:
        os.rmdir(tmpdir)

def test_iter_importers_dotted_package_without_path_s4_3(monkeypatch):
    fake_pkg = types.ModuleType('fake_pkg_no_path')
    if hasattr(fake_pkg, '__path__'):
        del fake_pkg.__path__
    sys.modules['fake_pkg_no_path'] = fake_pkg
    try:
        result = list(pkgutil.iter_importers('fake_pkg_no_path.submodule'))
        assert result == []
    finally:
        del sys.modules['fake_pkg_no_path']

def test_iter_importers_top_level_s4_4():
    importers = list(pkgutil.iter_importers(''))
    assert len(importers) >= len(sys.meta_path)
    for i, finder in enumerate(sys.meta_path):
        assert importers[i] is finder
    for item in sys.path:
        imp = pkgutil.get_importer(item)
        assert imp in importers

def test_iter_importers_no_fullname_s4_5():
    importers = list(pkgutil.iter_importers())
    assert len(importers) >= len(sys.meta_path)
    for i, finder in enumerate(sys.meta_path):
        assert importers[i] is finder

# === Segment 5 ===
import os
import sys
import types
import importlib.util
import importlib.machinery
import pkgutil
import pytest

class _FakeLoader:

    def __init__(self, data=b'payload'):
        self.data = data
        self.calls = []

    def get_data(self, path):
        self.calls.append(path)
        return self.data

def _make_package(tmp_path, name, resource_name='res.txt', content=b'hello'):
    pkg_dir = tmp_path / name
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / resource_name).write_bytes(content)
    return pkg_dir

def test_get_data_missing_package_returns_none_s5_1():
    assert pkgutil.get_data('definitely_not_a_real_package_xyz', 'res.txt') is None

def test_get_data_loader_without_get_data_returns_none_s5_2(monkeypatch):

    class _NoGetDataLoader:
        pass

    class _Spec:
        loader = _NoGetDataLoader()
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: _Spec())
    assert pkgutil.get_data('somepkg', 'res.txt') is None

    class _SpecNoneLoader:
        loader = None
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: _SpecNoneLoader())
    assert pkgutil.get_data('somepkg', 'res.txt') is None

def test_get_data_mod_none_returns_none_s5_3(monkeypatch):
    loader = _FakeLoader()

    class _Spec:
        pass
    spec = _Spec()
    spec.loader = loader
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: spec)
    monkeypatch.setattr(importlib._bootstrap, '_load', lambda s: None)
    monkeypatch.delitem(sys.modules, 'somepkg', raising=False)
    assert pkgutil.get_data('somepkg', 'res.txt') is None

def test_get_data_mod_without_file_returns_none_s5_4(monkeypatch):
    loader = _FakeLoader()

    class _Spec:
        pass
    spec = _Spec()
    spec.loader = loader
    mod = types.ModuleType('somepkg')
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: spec)
    monkeypatch.setitem(sys.modules, 'somepkg', mod)
    assert pkgutil.get_data('somepkg', 'res.txt') is None

def test_get_data_success_with_loaded_module_s5_5(monkeypatch, tmp_path):
    pkg_dir = _make_package(tmp_path, 'fakepkg', 'res.txt', b'hello')
    loader = _FakeLoader(b'hello')

    class _Spec:
        pass
    spec = _Spec()
    spec.loader = loader
    mod = types.ModuleType('fakepkg')
    mod.__file__ = str(pkg_dir / '__init__.py')
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: spec)
    monkeypatch.setitem(sys.modules, 'fakepkg', mod)
    result = pkgutil.get_data('fakepkg', 'res.txt')
    assert result == b'hello'
    assert loader.calls == [os.path.join(str(pkg_dir), 'res.txt')]

def test_get_data_success_with_loaded_module_nested_resource_s5_6(monkeypatch, tmp_path):
    pkg_dir = _make_package(tmp_path, 'fakepkg2', 'res.txt', b'nested')
    sub = pkg_dir / 'sub'
    sub.mkdir()
    (sub / 'inner.txt').write_bytes(b'nested')
    loader = _FakeLoader(b'nested')

    class _Spec:
        pass
    spec = _Spec()
    spec.loader = loader
    mod = types.ModuleType('fakepkg2')
    mod.__file__ = str(pkg_dir / '__init__.py')
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: spec)
    monkeypatch.setitem(sys.modules, 'fakepkg2', mod)
    result = pkgutil.get_data('fakepkg2', 'sub/inner.txt')
    assert result == b'nested'
    assert loader.calls == [os.path.join(str(pkg_dir), 'sub', 'inner.txt')]

def test_get_data_success_with_unloaded_module_s5_7(monkeypatch, tmp_path):
    pkg_dir = _make_package(tmp_path, 'fakepkg3', 'res.txt', b'loaded')
    loader = _FakeLoader(b'loaded')

    class _Spec:
        pass
    spec = _Spec()
    spec.loader = loader
    mod = types.ModuleType('fakepkg3')
    mod.__file__ = str(pkg_dir / '__init__.py')
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: spec)
    monkeypatch.delitem(sys.modules, 'fakepkg3', raising=False)
    monkeypatch.setattr(importlib._bootstrap, '_load', lambda s: mod)
    result = pkgutil.get_data('fakepkg3', 'res.txt')
    assert result == b'loaded'
    assert loader.calls == [os.path.join(str(pkg_dir), 'res.txt')]

# === Segment 6 ===
import os
import sys
import types
import importlib.machinery
import pkgutil
import pytest

def test_iter_modules_path_none_s6_1(monkeypatch):
    calls = []

    def fake_iter_importers(fullname=''):
        calls.append(fullname)
        return iter([object()])

    def fake_iter_importer_modules(importer, prefix=''):
        return iter([(prefix + 'mod_a', False), (prefix + 'pkg_b', True)])
    monkeypatch.setattr(pkgutil, 'iter_importers', fake_iter_importers)
    monkeypatch.setattr(pkgutil, 'iter_importer_modules', fake_iter_importer_modules)
    result = list(pkgutil.iter_modules(None, prefix='pre.'))
    assert calls == ['']
    assert len(result) == 2
    assert result[0].name == 'pre.mod_a'
    assert result[0].ispkg is False
    assert result[1].name == 'pre.pkg_b'
    assert result[1].ispkg is True

def test_iter_modules_path_is_str_raises_s6_2():
    with pytest.raises(ValueError) as excinfo:
        list(pkgutil.iter_modules('some/path'))
    assert 'path must be None or list of paths' in str(excinfo.value)

def test_iter_modules_path_list_s6_3(monkeypatch):
    seen_paths = []

    def fake_get_importer(path_item):
        seen_paths.append(path_item)
        return ('importer', path_item)

    def fake_iter_importer_modules(importer, prefix=''):
        return iter([(prefix + importer[1] + '_mod', False)])
    monkeypatch.setattr(pkgutil, 'get_importer', fake_get_importer)
    monkeypatch.setattr(pkgutil, 'iter_importer_modules', fake_iter_importer_modules)
    result = list(pkgutil.iter_modules(['p1', 'p2']))
    assert seen_paths == ['p1', 'p2']
    assert [m.name for m in result] == ['p1_mod', 'p2_mod']

def test_iter_modules_dedup_and_yield_s6_4(monkeypatch):
    importers = [object(), object()]

    def fake_iter_importers(fullname=''):
        return iter(importers)

    def fake_iter_importer_modules(importer, prefix=''):
        if importer is importers[0]:
            return iter([('dup', False), ('only1', True)])
        else:
            return iter([('dup', True), ('only2', False)])
    monkeypatch.setattr(pkgutil, 'iter_importers', fake_iter_importers)
    monkeypatch.setattr(pkgutil, 'iter_importer_modules', fake_iter_importer_modules)
    result = list(pkgutil.iter_modules(None))
    names = [m.name for m in result]
    assert names == ['dup', 'only1', 'only2']
    assert result[0].ispkg is False
    assert result[1].ispkg is True
    assert result[2].ispkg is False
    assert result[0].module_finder is importers[0]
    assert result[1].module_finder is importers[0]
    assert result[2].module_finder is importers[1]

def test_iter_modules_real_filesystem_s6_5(tmp_path):
    pkg_dir = tmp_path / 'mypkg'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'submod.py').write_text('')
    subpkg = pkg_dir / 'subpkg'
    subpkg.mkdir()
    (subpkg / '__init__.py').write_text('')
    result = list(pkgutil.iter_modules([str(tmp_path)]))
    names = sorted((m.name for m in result))
    assert names == ['mypkg']
    assert result[0].ispkg is True
    result2 = list(pkgutil.iter_modules([str(pkg_dir)]))
    names2 = sorted((m.name for m in result2))
    assert names2 == ['submod', 'subpkg']
    by_name = {m.name: m for m in result2}
    assert by_name['submod'].ispkg is False
    assert by_name['subpkg'].ispkg is True

# === Segment 7 ===
import os
import sys
import pkgutil

def test_get_importer_returns_none_when_all_hooks_fail_s7_1():
    original_hooks = sys.path_hooks
    original_cache = sys.path_importer_cache
    path_item = os.path.join(os.getcwd(), 'nonexistent_pkgutil_test_dir_xyz')
    sys.path_importer_cache.pop(path_item, None)

    def failing_hook(path):
        raise ImportError('nope')
    try:
        sys.path_hooks = [failing_hook, failing_hook]
        result = pkgutil.get_importer(path_item)
        assert result is None
        assert path_item not in sys.path_importer_cache
    finally:
        sys.path_hooks = original_hooks
        sys.path_importer_cache.pop(path_item, None)
        sys.path_importer_cache = original_cache

def test_get_importer_uses_cache_and_hooks_s7_2():
    original_hooks = sys.path_hooks
    original_cache = sys.path_importer_cache
    path_item = os.path.join(os.getcwd(), 'nonexistent_pkgutil_test_dir_abc')
    sys.path_importer_cache.pop(path_item, None)
    sentinel = object()

    def good_hook(path):
        if path == path_item:
            return sentinel
        raise ImportError('not for me')
    try:
        sys.path_hooks = [good_hook]
        result = pkgutil.get_importer(path_item)
        assert result is sentinel
        assert sys.path_importer_cache[path_item] is sentinel
        result2 = pkgutil.get_importer(path_item)
        assert result2 is sentinel
    finally:
        sys.path_hooks = original_hooks
        sys.path_importer_cache.pop(path_item, None)
        sys.path_importer_cache = original_cache

# === Segment 8 ===
import sys
import warnings
import pytest
import pkgutil

def test_find_loader_relative_name_raises_importerror_s8_1():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ImportError) as excinfo:
            pkgutil.find_loader('.relative')
    assert 'Relative module name' in str(excinfo.value)
    assert '.relative' in str(excinfo.value)

def test_find_loader_relative_name_single_dot_s8_2():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ImportError) as excinfo:
            pkgutil.find_loader('.')
    assert 'Relative module name' in str(excinfo.value)

def test_find_loader_relative_name_double_dot_s8_3():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ImportError) as excinfo:
            pkgutil.find_loader('..foo')
    assert 'Relative module name' in str(excinfo.value)
    assert '..foo' in str(excinfo.value)

def test_find_loader_import_error_wrapped_s8_4(monkeypatch):

    def boom(name):
        raise ImportError('boom')
    monkeypatch.setattr(pkgutil.importlib.util, 'find_spec', boom)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ImportError) as excinfo:
            pkgutil.find_loader('some_nonexistent_module_xyz')
    msg = str(excinfo.value)
    assert 'Error while finding loader for' in msg
    assert 'some_nonexistent_module_xyz' in msg
    assert 'ImportError' in msg
    assert 'boom' in msg
    assert isinstance(excinfo.value.__cause__, ImportError)

def test_find_loader_attribute_error_wrapped_s8_5(monkeypatch):

    def boom(name):
        raise AttributeError('attr boom')
    monkeypatch.setattr(pkgutil.importlib.util, 'find_spec', boom)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ImportError) as excinfo:
            pkgutil.find_loader('some_nonexistent_module_xyz')
    msg = str(excinfo.value)
    assert 'Error while finding loader for' in msg
    assert 'AttributeError' in msg
    assert 'attr boom' in msg
    assert isinstance(excinfo.value.__cause__, AttributeError)

def test_find_loader_type_error_wrapped_s8_6(monkeypatch):

    def boom(name):
        raise TypeError('type boom')
    monkeypatch.setattr(pkgutil.importlib.util, 'find_spec', boom)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ImportError) as excinfo:
            pkgutil.find_loader('some_nonexistent_module_xyz')
    msg = str(excinfo.value)
    assert 'Error while finding loader for' in msg
    assert 'TypeError' in msg
    assert 'type boom' in msg
    assert isinstance(excinfo.value.__cause__, TypeError)

def test_find_loader_value_error_wrapped_s8_7(monkeypatch):

    def boom(name):
        raise ValueError('value boom')
    monkeypatch.setattr(pkgutil.importlib.util, 'find_spec', boom)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ImportError) as excinfo:
            pkgutil.find_loader('some_nonexistent_module_xyz')
    msg = str(excinfo.value)
    assert 'Error while finding loader for' in msg
    assert 'ValueError' in msg
    assert 'value boom' in msg
    assert isinstance(excinfo.value.__cause__, ValueError)

def test_find_loader_returns_loader_for_existing_module_s8_8():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        loader = pkgutil.find_loader('sys')
    assert loader is not None

def test_find_loader_returns_none_for_missing_module_s8_9():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        loader = pkgutil.find_loader('definitely_not_a_real_module_xyz_123')
    assert loader is None

# === Segment 9 ===
import io
import marshal
import importlib.util
import pkgutil

def test_read_code_valid_magic_returns_marshalled_object_s9_1():
    payload = marshal.dumps({'answer': 42})
    stream = io.BytesIO(importlib.util.MAGIC_NUMBER + b'\x00' * 12 + payload)
    result = pkgutil.read_code(stream)
    assert result == {'answer': 42}

def test_read_code_invalid_magic_returns_none_s9_2():
    stream = io.BytesIO(b'\x00\x00\x00\x00' + b'\x00' * 12 + b'ignored')
    result = pkgutil.read_code(stream)
    assert result is None

# === Segment 10 ===
import pkgutil

def test_iter_importer_modules_without_iter_modules_s10_1():

    class ImporterWithoutIterModules:
        pass
    importer = ImporterWithoutIterModules()
    result = pkgutil.iter_importer_modules(importer, prefix='pkg.')
    assert result == []

def test_iter_importer_modules_with_iter_modules_s10_2():
    calls = []

    class ImporterWithIterModules:

        def iter_modules(self, prefix=''):
            calls.append(prefix)
            return [('mod', True)]
    importer = ImporterWithIterModules()
    result = pkgutil.iter_importer_modules(importer, prefix='pkg.')
    assert result == [('mod', True)]
    assert calls == ['pkg.']

def test_iter_importer_modules_default_prefix_s10_3():
    calls = []

    class ImporterWithIterModules:

        def iter_modules(self, prefix=''):
            calls.append(prefix)
            return []
    importer = ImporterWithIterModules()
    result = pkgutil.iter_importer_modules(importer)
    assert result == []
    assert calls == ['']

# === Segment 11 ===
import os
import sys
import types
import pytest
import pkgutil

def test_iter_file_finder_modules_path_none_s11_1():
    """Line 132: importer.path is None -> return immediately."""
    importer = types.SimpleNamespace(path=None)
    result = list(pkgutil._iter_file_finder_modules(importer))
    assert result == []

def test_iter_file_finder_modules_path_not_dir_s11_2(tmp_path):
    """Line 132: importer.path is not a directory -> return immediately."""
    not_a_dir = tmp_path / 'file.txt'
    not_a_dir.write_text('hello')
    importer = types.SimpleNamespace(path=str(not_a_dir))
    result = list(pkgutil._iter_file_finder_modules(importer))
    assert result == []

def test_iter_file_finder_modules_listdir_oserror_s11_3(monkeypatch, tmp_path):
    """Line 140: os.listdir raises OSError -> filenames = []."""
    d = tmp_path / 'pkgdir'
    d.mkdir()
    importer = types.SimpleNamespace(path=str(d))
    real_listdir = os.listdir

    def fake_listdir(path):
        if path == str(d):
            raise OSError('unreadable')
        return real_listdir(path)
    monkeypatch.setattr(os, 'listdir', fake_listdir)
    result = list(pkgutil._iter_file_finder_modules(importer))
    assert result == []

def test_iter_file_finder_modules_unreadable_subdir_s11_4(monkeypatch, tmp_path):
    """Line 157: os.listdir on a subdirectory raises OSError -> dircontents = []."""
    root = tmp_path / 'root'
    root.mkdir()
    sub = root / 'subpkg'
    sub.mkdir()
    importer = types.SimpleNamespace(path=str(root))
    real_listdir = os.listdir

    def fake_listdir(path):
        if path == str(sub):
            raise OSError('unreadable subdir')
        return real_listdir(path)
    monkeypatch.setattr(os, 'listdir', fake_listdir)
    result = list(pkgutil._iter_file_finder_modules(importer))
    assert result == []

def test_iter_file_finder_modules_not_a_package_s11_5(tmp_path):
    """Line 164: directory without __init__ -> continue (not a package)."""
    root = tmp_path / 'root'
    root.mkdir()
    sub = root / 'notapkg'
    sub.mkdir()
    (sub / 'somefile.py').write_text('x = 1\n')
    importer = types.SimpleNamespace(path=str(root))
    result = list(pkgutil._iter_file_finder_modules(importer))
    assert result == []

def test_iter_file_finder_modules_package_and_module_s11_6(tmp_path):
    """Sanity: package with __init__ is yielded with ispkg=True; plain module too."""
    root = tmp_path / 'root'
    root.mkdir()
    pkg = root / 'mypkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (root / 'mymod.py').write_text('x = 1\n')
    importer = types.SimpleNamespace(path=str(root))
    result = list(pkgutil._iter_file_finder_modules(importer))
    assert ('mypkg', True) in result
    assert ('mymod', False) in result

# === Segment 12 ===
import sys
import types
import warnings
import pytest
import pkgutil

def test_get_loader_string_name_covers_line_290_s12_1(monkeypatch):
    """Cover line 290: fullname = module_or_name when arg is a string."""
    name = 'some_nonexistent_module_for_pkgutil_test'
    assert name not in sys.modules
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader(name)
    assert result is None

def test_get_loader_string_name_uses_find_loader_s12_2(monkeypatch):
    """Line 290 then delegates to find_loader with the string name."""
    name = 'another_nonexistent_module_for_pkgutil_test'
    assert name not in sys.modules
    sentinel = object()
    calls = []

    def fake_find_loader(fullname):
        calls.append(fullname)
        return sentinel
    monkeypatch.setattr(pkgutil, 'find_loader', fake_find_loader)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader(name)
    assert result is sentinel
    assert calls == [name]

def test_get_loader_module_object_with_loader_s12_3():
    """Module object with a __loader__ returns it directly (lines 281-285)."""
    mod = types.ModuleType('pkgutil_test_mod_with_loader')
    loader = object()
    mod.__loader__ = loader
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader(mod)
    assert result is loader

def test_get_loader_module_object_without_loader_no_spec_s12_4():
    """Module object without loader and without spec returns None (lines 286-287)."""
    mod = types.ModuleType('pkgutil_test_mod_no_loader_no_spec')
    assert getattr(mod, '__spec__', None) is None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader(mod)
    assert result is None

def test_get_loader_module_object_without_loader_with_spec_s12_5(monkeypatch):
    """Module object without loader but with spec uses module.__name__ (line 288)."""
    mod = types.ModuleType('pkgutil_test_mod_with_spec')
    mod.__spec__ = object()
    sentinel = object()
    calls = []

    def fake_find_loader(fullname):
        calls.append(fullname)
        return sentinel
    monkeypatch.setattr(pkgutil, 'find_loader', fake_find_loader)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader(mod)
    assert result is sentinel
    assert calls == [mod.__name__]

def test_get_loader_name_in_sys_modules_is_none_s12_6():
    """Name in sys.modules mapped to None returns None (lines 277-280)."""
    name = 'pkgutil_test_none_in_sys_modules'
    sys.modules[name] = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = pkgutil.get_loader(name)
        assert result is None
    finally:
        del sys.modules[name]

def test_get_loader_name_in_sys_modules_is_module_s12_7(monkeypatch):
    """Name in sys.modules mapped to a module uses that module (lines 277-278)."""
    name = 'pkgutil_test_module_in_sys_modules'
    mod = types.ModuleType(name)
    loader = object()
    mod.__loader__ = loader
    sys.modules[name] = mod
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = pkgutil.get_loader(name)
        assert result is loader
    finally:
        del sys.modules[name]
