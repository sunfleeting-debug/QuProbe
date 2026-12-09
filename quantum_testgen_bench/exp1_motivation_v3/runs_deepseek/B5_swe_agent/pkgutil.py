"""Deterministic pytest unit tests for the installed ``pkgutil`` module."""

import importlib
import importlib.machinery
import importlib.util
import io
import marshal
import os
import sys
import types
import warnings

import pytest

import pkgutil


# ---------------------------------------------------------------------------
# ModuleInfo namedtuple
# ---------------------------------------------------------------------------

def test_moduleinfo_fields():
    assert pkgutil.ModuleInfo._fields == ('module_finder', 'name', 'ispkg')


def test_moduleinfo_construction_and_access():
    mi = pkgutil.ModuleInfo('finder', 'name', True)
    assert mi.module_finder == 'finder'
    assert mi.name == 'name'
    assert mi.ispkg is True
    assert tuple(mi) == ('finder', 'name', True)


def test_moduleinfo_doc():
    assert 'namedtuple' in pkgutil.ModuleInfo.__doc__


def test_moduleinfo_is_tuple_subclass():
    assert issubclass(pkgutil.ModuleInfo, tuple)


def test_all_exports_present():
    for name in pkgutil.__all__:
        assert hasattr(pkgutil, name), name


# ---------------------------------------------------------------------------
# read_code
# ---------------------------------------------------------------------------

def test_read_code_bad_magic_returns_none():
    stream = io.BytesIO(b'\x00\x00\x00\x00' + b'\x00' * 20)
    assert pkgutil.read_code(stream) is None


def test_read_code_short_stream_returns_none():
    stream = io.BytesIO(b'\x00\x00')
    assert pkgutil.read_code(stream) is None


def test_read_code_valid_magic_roundtrip():
    code = compile("x = 1", "<test>", "exec")
    data = marshal.dumps(code)
    stream = io.BytesIO(importlib.util.MAGIC_NUMBER + b'\x00' * 12 + data)
    result = pkgutil.read_code(stream)
    assert isinstance(result, types.CodeType)
    assert result.co_filename == "<test>"


# ---------------------------------------------------------------------------
# get_importer
# ---------------------------------------------------------------------------

def test_get_importer_returns_finder_for_cwd():
    finder = pkgutil.get_importer(os.getcwd())
    assert finder is not None
    assert hasattr(finder, 'find_spec')


def test_get_importer_caches_in_path_importer_cache():
    path = os.getcwd()
    sys.path_importer_cache.pop(path, None)
    finder = pkgutil.get_importer(path)
    assert sys.path_importer_cache[path] is finder


def test_get_importer_uses_existing_cache():
    path = os.getcwd()
    sentinel = object()
    old = sys.path_importer_cache.get(path, None)
    sys.path_importer_cache[path] = sentinel
    try:
        assert pkgutil.get_importer(path) is sentinel
    finally:
        if old is None:
            sys.path_importer_cache.pop(path, None)
        else:
            sys.path_importer_cache[path] = old


def test_get_importer_nonexistent_path_returns_none():
    assert pkgutil.get_importer('/nonexistent/path/xyzzy12345') is None


def test_get_importer_accepts_bytes_path():
    finder = pkgutil.get_importer(os.fsencode(os.getcwd()))
    assert finder is not None


def test_get_importer_uses_path_hook(monkeypatch):
    sentinel = object()

    def hook(path):
        if path == '/custom/path/xyzzy':
            return sentinel
        raise ImportError

    monkeypatch.setattr(sys, 'path_hooks', [hook])
    sys.path_importer_cache.pop('/custom/path/xyzzy', None)
    try:
        assert pkgutil.get_importer('/custom/path/xyzzy') is sentinel
    finally:
        sys.path_importer_cache.pop('/custom/path/xyzzy', None)


def test_get_importer_all_hooks_fail_returns_none(monkeypatch):
    def hook(path):
        raise ImportError

    monkeypatch.setattr(sys, 'path_hooks', [hook])
    sys.path_importer_cache.pop('/no/hook/path/xyzzy', None)
    try:
        assert pkgutil.get_importer('/no/hook/path/xyzzy') is None
    finally:
        sys.path_importer_cache.pop('/no/hook/path/xyzzy', None)


# ---------------------------------------------------------------------------
# iter_importers
# ---------------------------------------------------------------------------

def test_iter_importers_relative_name_raises():
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers('.foo'))


def test_iter_importers_top_level_includes_meta_path():
    importers = list(pkgutil.iter_importers())
    for finder in sys.meta_path:
        assert finder in importers


def test_iter_importers_dotted_name():
    importers = list(pkgutil.iter_importers('pkgutil.sub'))
    # pkgutil is a module, not a package -> no __path__ -> empty
    assert importers == []


def test_iter_importers_dotted_package():
    importers = list(pkgutil.iter_importers('xml.etree'))
    assert importers  # xml.etree has a __path__


# ---------------------------------------------------------------------------
# iter_modules
# ---------------------------------------------------------------------------

def test_iter_modules_string_path_raises():
    with pytest.raises(ValueError):
        list(pkgutil.iter_modules('some/path'))


def test_iter_modules_on_directory(tmp_path):
    (tmp_path / 'mod_a.py').write_text('x = 1\n')
    (tmp_path / 'mod_b.py').write_text('y = 2\n')
    pkg = tmp_path / 'pkg_c'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    results = {mi.name: mi.ispkg for mi in pkgutil.iter_modules([str(tmp_path)])}
    assert results['mod_a'] is False
    assert results['mod_b'] is False
    assert results['pkg_c'] is True


def test_iter_modules_prefix(tmp_path):
    (tmp_path / 'mod_a.py').write_text('x = 1\n')
    names = [mi.name for mi in pkgutil.iter_modules([str(tmp_path)], 'pre.')]
    assert 'pre.mod_a' in names


def test_iter_modules_deduplicates(tmp_path):
    (tmp_path / 'mod_a.py').write_text('x = 1\n')
    infos = list(pkgutil.iter_modules([str(tmp_path), str(tmp_path)]))
    names = [mi.name for mi in infos]
    assert names.count('mod_a') == 1


def test_iter_modules_ignores_init(tmp_path):
    pkg = tmp_path / 'pkg_c'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    names = [mi.name for mi in pkgutil.iter_modules([str(tmp_path)])]
    assert '__init__' not in names


def test_iter_modules_skips_non_package_dirs(tmp_path):
    d = tmp_path / 'notapkg'
    d.mkdir()
    (d / 'file.txt').write_text('hi')
    names = [mi.name for mi in pkgutil.iter_modules([str(tmp_path)])]
    assert 'notapkg' not in names


def test_iter_modules_module_finder_is_importer(tmp_path):
    (tmp_path / 'mod_a.py').write_text('x = 1\n')
    for mi in pkgutil.iter_modules([str(tmp_path)]):
        assert mi.module_finder is not None


def test_iter_modules_none_path_uses_sys_path():
    infos = list(pkgutil.iter_modules())
    assert infos  # there is always something importable
    for mi in infos:
        assert isinstance(mi, pkgutil.ModuleInfo)


def test_iter_modules_handles_unreadable_dir(tmp_path, monkeypatch):
    d = tmp_path / 'sub'
    d.mkdir()
    (d / 'mod.py').write_text('x = 1\n')
    real_listdir = os.listdir

    def fake_listdir(path):
        if os.path.abspath(path) == os.path.abspath(str(d)):
            raise OSError('nope')
        return real_listdir(path)

    monkeypatch.setattr(os, 'listdir', fake_listdir)
    # Should not raise; the unreadable dir is skipped
    list(pkgutil.iter_modules([str(d)]))


# ---------------------------------------------------------------------------
# iter_importer_modules
# ---------------------------------------------------------------------------

def test_iter_importer_modules_default_no_iter_modules():
    class NoIter:
        pass
    assert list(pkgutil.iter_importer_modules(NoIter())) == []


def test_iter_importer_modules_uses_iter_modules():
    class WithIter:
        def iter_modules(self, prefix=''):
            return [('a', False), ('b', True)]
    assert list(pkgutil.iter_importer_modules(WithIter(), 'p.')) == [
        ('a', False), ('b', True)]


def test_iter_importer_modules_file_finder(tmp_path):
    (tmp_path / 'mod_a.py').write_text('x = 1\n')
    finder = importlib.machinery.FileFinder(str(tmp_path))
    result = list(pkgutil.iter_importer_modules(finder))
    assert ('mod_a', False) in result


def test_iter_importer_modules_file_finder_none_path():
    finder = importlib.machinery.FileFinder.__new__(importlib.machinery.FileFinder)
    finder.path = None
    assert list(pkgutil.iter_importer_modules(finder)) == []


def test_iter_importer_modules_file_finder_non_dir(tmp_path):
    f = tmp_path / 'afile.txt'
    f.write_text('hi')
    finder = importlib.machinery.FileFinder(str(f))
    assert list(pkgutil.iter_importer_modules(finder)) == []


def test_iter_importer_modules_file_finder_package(tmp_path):
    pkg = tmp_path / 'mypkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    finder = importlib.machinery.FileFinder(str(tmp_path))
    result = dict(pkgutil.iter_importer_modules(finder))
    assert result.get('mypkg') is True


def test_iter_importer_modules_file_finder_skips_dotted(tmp_path):
    (tmp_path / 'a.b.py').write_text('x = 1\n')
    finder = importlib.machinery.FileFinder(str(tmp_path))
    names = [n for n, _ in pkgutil.iter_importer_modules(finder)]
    assert 'a.b' not in names


# ---------------------------------------------------------------------------
# walk_packages
# ---------------------------------------------------------------------------

def test_walk_packages_on_directory(tmp_path):
    (tmp_path / 'mod_a.py').write_text('x = 1\n')
    pkg = tmp_path / 'pkg_c'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'sub.py').write_text('z = 3\n')
    names = {mi.name for mi in pkgutil.walk_packages([str(tmp_path)])}
    assert 'mod_a' in names
    assert 'pkg_c' in names


def test_walk_packages_prefix(tmp_path):
    (tmp_path / 'mod_a.py').write_text('x = 1\n')
    names = {mi.name for mi in pkgutil.walk_packages([str(tmp_path)], 'p.')}
    assert 'p.mod_a' in names


def test_walk_packages_onerror_called(tmp_path, monkeypatch):
    pkg = tmp_path / 'badpkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('raise ImportError("boom")\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)] + list(sys.path))
    sys.path_importer_cache.pop(str(tmp_path), None)
    errors = []
    list(pkgutil.walk_packages([str(tmp_path)], onerror=errors.append))
    assert 'badpkg' in errors


def test_walk_packages_import_error_ignored_without_onerror(tmp_path):
    pkg = tmp_path / 'badpkg2'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('raise ImportError("boom")\n')
    # Should not raise
    list(pkgutil.walk_packages([str(tmp_path)]))


def test_walk_packages_non_importerror_propagates_without_onerror(tmp_path, monkeypatch):
    pkg = tmp_path / 'errpkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('raise ValueError("boom")\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)] + list(sys.path))
    sys.path_importer_cache.pop(str(tmp_path), None)
    with pytest.raises(ValueError):
        list(pkgutil.walk_packages([str(tmp_path)]))


def test_walk_packages_non_importerror_calls_onerror(tmp_path, monkeypatch):
    pkg = tmp_path / 'errpkg2'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('raise ValueError("boom")\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)] + list(sys.path))
    sys.path_importer_cache.pop(str(tmp_path), None)
    errors = []
    list(pkgutil.walk_packages([str(tmp_path)], onerror=errors.append))
    assert 'errpkg2' in errors


def test_walk_packages_recurses_into_subpackage(tmp_path, monkeypatch):
    pkg = tmp_path / 'outerpkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    sub = pkg / 'innerpkg'
    sub.mkdir()
    (sub / '__init__.py').write_text('')
    (sub / 'leaf.py').write_text('x = 1\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)] + list(sys.path))
    sys.path_importer_cache.pop(str(tmp_path), None)
    names = {mi.name for mi in pkgutil.walk_packages([str(tmp_path)])}
    assert 'outerpkg' in names
    assert 'outerpkg.innerpkg' in names
    assert 'outerpkg.innerpkg.leaf' in names


# ---------------------------------------------------------------------------
# get_loader / find_loader
# ---------------------------------------------------------------------------

def test_find_loader_relative_raises():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ImportError):
            pkgutil.find_loader('.foo')


def test_find_loader_existing_module():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.find_loader('pkgutil')
    assert loader is not None


def test_find_loader_missing_module_returns_none():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.find_loader('nonexistent_module_xyzzy123') is None


def test_find_loader_emits_deprecation_warning():
    with pytest.warns(DeprecationWarning):
        pkgutil.find_loader('pkgutil')


def test_find_loader_wraps_find_spec_errors(monkeypatch):
    # pkgutil.find_loader converts errors from importlib.util.find_spec
    # (other than ImportError) into ImportError.
    def boom(name):
        raise TypeError('bad name')

    monkeypatch.setattr(importlib.util, 'find_spec', boom)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ImportError):
            pkgutil.find_loader('some.module')


def test_get_loader_by_name():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.get_loader('pkgutil')
    assert loader is not None


def test_get_loader_by_module_object():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.get_loader(pkgutil)
    assert loader is not None


def test_get_loader_none_in_sys_modules():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sys.modules['__pkgutil_none_test__'] = None
        try:
            assert pkgutil.get_loader('__pkgutil_none_test__') is None
        finally:
            del sys.modules['__pkgutil_none_test__']


def test_get_loader_module_without_spec():
    mod = types.ModuleType('__pkgutil_nospec__')
    mod.__loader__ = None
    mod.__spec__ = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader(mod) is None


def test_get_loader_module_with_loader():
    mod = types.ModuleType('__pkgutil_loader__')
    sentinel = object()
    mod.__loader__ = sentinel
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader(mod) is sentinel


def test_get_loader_returns_none_for_missing():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader('nonexistent_module_xyzzy123') is None


# ---------------------------------------------------------------------------
# extend_path
# ---------------------------------------------------------------------------

def test_extend_path_non_list_returned_unchanged():
    tup = ('a', 'b')
    assert pkgutil.extend_path(tup, 'foo') is tup


def test_extend_path_returns_copy():
    path = []
    result = pkgutil.extend_path(path, 'nonexistent_pkg_xyzzy')
    assert result is not path
    assert result == []


def test_extend_path_finds_package_dirs(tmp_path, monkeypatch):
    pkgdir = tmp_path / 'mypkg'
    pkgdir.mkdir()
    (pkgdir / '__init__.py').write_text('')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    sys.path_importer_cache.pop(str(tmp_path), None)
    result = pkgutil.extend_path([], 'mypkg')
    assert str(pkgdir) in result


def test_extend_path_pkg_file(tmp_path, monkeypatch):
    (tmp_path / 'mypkg.pkg').write_text('/some/extra/path\n# comment\n\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    sys.path_importer_cache.pop(str(tmp_path), None)
    result = pkgutil.extend_path([], 'mypkg')
    assert '/some/extra/path' in result


def test_extend_path_dotted_name_missing_parent():
    result = pkgutil.extend_path([], 'no_such_parent_pkg.child')
    assert result == []


def test_extend_path_dotted_name_with_parent(tmp_path, monkeypatch):
    parent = tmp_path / 'parentpkg'
    parent.mkdir()
    (parent / '__init__.py').write_text('')
    child = parent / 'childpkg'
    child.mkdir()
    (child / '__init__.py').write_text('')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    sys.path_importer_cache.pop(str(tmp_path), None)
    mod = importlib.import_module('parentpkg')
    try:
        result = pkgutil.extend_path([], 'parentpkg.childpkg')
        assert str(child) in result
    finally:
        sys.modules.pop('parentpkg', None)
        sys.modules.pop('parentpkg.childpkg', None)


def test_extend_path_skips_non_str_entries(monkeypatch):
    monkeypatch.setattr(sys, 'path', [123, None])
    result = pkgutil.extend_path([], 'whatever')
    assert result == []


def test_extend_path_duplicate_not_added(tmp_path, monkeypatch):
    pkgdir = tmp_path / 'duppkg'
    pkgdir.mkdir()
    (pkgdir / '__init__.py').write_text('')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    sys.path_importer_cache.pop(str(tmp_path), None)
    result = pkgutil.extend_path([str(pkgdir)], 'duppkg')
    assert result.count(str(pkgdir)) == 1


def test_extend_path_pkg_file_skips_comments_and_blanks(tmp_path, monkeypatch):
    (tmp_path / 'cmtpkg.pkg').write_text('# comment\n\n/real/path\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    sys.path_importer_cache.pop(str(tmp_path), None)
    result = pkgutil.extend_path([], 'cmtpkg')
    assert '/real/path' in result
    assert '# comment' not in result
    assert '' not in result


def test_extend_path_does_not_modify_input(tmp_path, monkeypatch):
    pkgdir = tmp_path / 'immutpkg'
    pkgdir.mkdir()
    (pkgdir / '__init__.py').write_text('')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    sys.path_importer_cache.pop(str(tmp_path), None)
    original = []
    result = pkgutil.extend_path(original, 'immutpkg')
    assert original == []
    assert str(pkgdir) in result


# ---------------------------------------------------------------------------
# get_data
# ---------------------------------------------------------------------------

def test_get_data_missing_package_returns_none():
    assert pkgutil.get_data('nonexistent_pkg_xyzzy123', 'x.txt') is None


def test_get_data_existing_resource():
    data = pkgutil.get_data('pkgutil', 'pkgutil.py')
    assert data is not None
    assert b'def get_data' in data


def test_get_data_missing_resource_raises():
    with pytest.raises(OSError):
        pkgutil.get_data('pkgutil', 'no_such_resource_xyzzy.txt')


# ---------------------------------------------------------------------------
# resolve_name
# ---------------------------------------------------------------------------

def test_resolve_name_module():
    assert pkgutil.resolve_name('pkgutil') is pkgutil


def test_resolve_name_colon_module():
    assert pkgutil.resolve_name('pkgutil:') is pkgutil


def test_resolve_name_object():
    assert pkgutil.resolve_name('pkgutil:get_data') is pkgutil.get_data


def test_resolve_name_nested_object():
    assert pkgutil.resolve_name('os.path:join') is os.path.join


def test_resolve_name_dotted_no_colon():
    assert pkgutil.resolve_name('os.path.join') is os.path.join


def test_resolve_name_colon_with_dotted_object():
    assert pkgutil.resolve_name('os:path.join') is os.path.join


def test_resolve_name_returns_module_for_colon_only():
    assert pkgutil.resolve_name('os:') is os


def test_resolve_name_invalid_format():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('123invalid')


def test_resolve_name_invalid_format_empty():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('')


def test_resolve_name_leading_digit_invalid():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('1abc')


def test_resolve_name_digit_after_dot_invalid():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('os.1abc')


def test_resolve_name_missing_attribute():
    with pytest.raises(AttributeError):
        pkgutil.resolve_name('pkgutil:no_such_attr_xyzzy')


def test_resolve_name_import_error():
    with pytest.raises(ImportError):
        pkgutil.resolve_name('no_such_module_xyzzy:thing')


def test_resolve_name_pattern_cached():
    pkgutil.resolve_name('pkgutil')
    assert pkgutil._NAME_PATTERN is not None


# ---------------------------------------------------------------------------
# Final refinement: extra invariants and branch coverage
# ---------------------------------------------------------------------------

def test_iter_modules_yields_moduleinfo_instances(tmp_path):
    (tmp_path / 'm.py').write_text('x = 1\n')
    for mi in pkgutil.iter_modules([str(tmp_path)]):
        assert isinstance(mi, pkgutil.ModuleInfo)
        assert isinstance(mi.name, str)
        assert isinstance(mi.ispkg, bool)


def test_iter_modules_empty_dir(tmp_path):
    assert list(pkgutil.iter_modules([str(tmp_path)])) == []


def test_walk_packages_yields_moduleinfo(tmp_path):
    (tmp_path / 'm.py').write_text('x = 1\n')
    for mi in pkgutil.walk_packages([str(tmp_path)]):
        assert isinstance(mi, pkgutil.ModuleInfo)


def test_walk_packages_empty_dir(tmp_path):
    assert list(pkgutil.walk_packages([str(tmp_path)])) == []


def test_get_data_returns_bytes():
    data = pkgutil.get_data('pkgutil', 'pkgutil.py')
    assert isinstance(data, bytes)


def test_get_data_package_without_get_data_loader(monkeypatch):
    class FakeSpec:
        loader = object()  # no get_data attribute

    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: FakeSpec())
    assert pkgutil.get_data('whatever', 'res') is None


def test_get_data_spec_none(monkeypatch):
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: None)
    assert pkgutil.get_data('whatever', 'res') is None


def test_resolve_name_returns_class():
    assert pkgutil.resolve_name('collections:OrderedDict') is __import__('collections').OrderedDict


def test_resolve_name_whitespace_invalid():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('os path')


def test_extend_path_returns_list_type():
    result = pkgutil.extend_path([], 'nope_xyzzy')
    assert isinstance(result, list)


def test_moduleinfo_repr_contains_fields():
    mi = pkgutil.ModuleInfo('f', 'n', False)
    r = repr(mi)
    assert 'f' in r and 'n' in r and 'False' in r


def test_iter_importer_modules_registered_for_filefinder():
    # singledispatch registration should map FileFinder to the file walker
    assert pkgutil.iter_importer_modules.dispatch(
        importlib.machinery.FileFinder) is pkgutil._iter_file_finder_modules
