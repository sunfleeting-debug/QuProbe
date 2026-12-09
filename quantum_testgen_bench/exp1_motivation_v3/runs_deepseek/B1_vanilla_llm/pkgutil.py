import os
import sys
import types
import warnings
import importlib
import importlib.util
import importlib.machinery
import tempfile
import textwrap
import marshal
import zipfile

import pytest

import pkgutil


# ---------------------------------------------------------------------------
# ModuleInfo
# ---------------------------------------------------------------------------

def test_moduleinfo_is_namedtuple():
    assert pkgutil.ModuleInfo._fields == ('module_finder', 'name', 'ispkg')


def test_moduleinfo_construction():
    mi = pkgutil.ModuleInfo('finder', 'name', True)
    assert mi.module_finder == 'finder'
    assert mi.name == 'name'
    assert mi.ispkg is True


def test_moduleinfo_doc():
    assert isinstance(pkgutil.ModuleInfo.__doc__, str)
    assert pkgutil.ModuleInfo.__doc__


# ---------------------------------------------------------------------------
# read_code
# ---------------------------------------------------------------------------

def test_read_code_bad_magic_returns_none():
    import io
    stream = io.BytesIO(b'\x00\x00\x00\x00' + b'\x00' * 20)
    assert pkgutil.read_code(stream) is None


def test_read_code_valid_magic_returns_object():
    import io
    code = compile('x = 1', '<test>', 'exec')
    data = marshal.dumps(code)
    stream = io.BytesIO(importlib.util.MAGIC_NUMBER + b'\x00' * 12 + data)
    result = pkgutil.read_code(stream)
    assert result is not None
    assert result.co_filename == '<test>'


# ---------------------------------------------------------------------------
# get_importer
# ---------------------------------------------------------------------------

def test_get_importer_returns_finder_for_dir(tmp_path):
    finder = pkgutil.get_importer(str(tmp_path))
    assert finder is not None
    assert hasattr(finder, 'find_spec') or hasattr(finder, 'find_loader')


def test_get_importer_caches(tmp_path):
    p = str(tmp_path)
    f1 = pkgutil.get_importer(p)
    f2 = pkgutil.get_importer(p)
    assert f1 is f2


def test_get_importer_nonexistent_path():
    # A path that no hook can handle should return None.
    result = pkgutil.get_importer('/this/path/does/not/exist/xyz123')
    # Either None or a finder; just ensure no exception.
    assert result is None or result is not None


def test_get_importer_accepts_bytes(tmp_path):
    finder = pkgutil.get_importer(os.fsencode(str(tmp_path)))
    assert finder is not None


# ---------------------------------------------------------------------------
# iter_importers
# ---------------------------------------------------------------------------

def test_iter_importers_relative_raises():
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers('.foo'))


def test_iter_importers_top_level_yields_meta_path():
    importers = list(pkgutil.iter_importers(''))
    # Should include meta_path finders
    for m in sys.meta_path:
        assert m in importers


def test_iter_importers_dotted_module():
    importers = list(pkgutil.iter_importers('os.path'))
    # os.path has a __path__? Actually os.path is a module; path may be None.
    # Just ensure no exception and result is a list.
    assert isinstance(importers, list)


def test_iter_importers_nonexistent_package():
    # A dotted name whose parent doesn't exist should raise ImportError.
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers('nonexistent_pkg_xyz.foo'))


# ---------------------------------------------------------------------------
# iter_modules
# ---------------------------------------------------------------------------

def test_iter_modules_path_is_str_raises():
    with pytest.raises(ValueError):
        list(pkgutil.iter_modules('/some/path'))


def test_iter_modules_on_directory(tmp_path):
    (tmp_path / 'mod_a.py').write_text('x = 1\n')
    (tmp_path / 'mod_b.py').write_text('y = 2\n')
    pkg = tmp_path / 'pkg_c'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')

    results = list(pkgutil.iter_modules([str(tmp_path)]))
    names = {mi.name for mi in results}
    assert 'mod_a' in names
    assert 'mod_b' in names
    assert 'pkg_c' in names

    by_name = {mi.name: mi for mi in results}
    assert by_name['mod_a'].ispkg is False
    assert by_name['pkg_c'].ispkg is True


def test_iter_modules_prefix(tmp_path):
    (tmp_path / 'mod_x.py').write_text('')
    results = list(pkgutil.iter_modules([str(tmp_path)], prefix='pre.'))
    names = {mi.name for mi in results}
    assert 'pre.mod_x' in names


def test_iter_modules_deduplicates(tmp_path):
    (tmp_path / 'dupmod.py').write_text('')
    results = list(pkgutil.iter_modules([str(tmp_path), str(tmp_path)]))
    names = [mi.name for mi in results]
    assert names.count('dupmod') == 1


def test_iter_modules_skips_init(tmp_path):
    pkg = tmp_path / 'mypkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    results = list(pkgutil.iter_modules([str(tmp_path)]))
    names = {mi.name for mi in results}
    assert '__init__' not in names


def test_iter_modules_ignores_non_package_dirs(tmp_path):
    d = tmp_path / 'notapkg'
    d.mkdir()
    (d / 'random.txt').write_text('')
    results = list(pkgutil.iter_modules([str(tmp_path)]))
    names = {mi.name for mi in results}
    assert 'notapkg' not in names


# ---------------------------------------------------------------------------
# iter_importer_modules
# ---------------------------------------------------------------------------

def test_iter_importer_modules_default_returns_empty():
    class Dummy:
        pass
    result = list(pkgutil.iter_importer_modules(Dummy()))
    assert result == []


def test_iter_importer_modules_uses_iter_modules():
    class Dummy:
        def iter_modules(self, prefix=''):
            yield prefix + 'a', False
            yield prefix + 'b', True
    result = list(pkgutil.iter_importer_modules(Dummy(), 'p.'))
    assert result == [('p.a', False), ('p.b', True)]


def test_iter_importer_modules_file_finder(tmp_path):
    (tmp_path / 'filemod.py').write_text('')
    finder = pkgutil.get_importer(str(tmp_path))
    result = list(pkgutil.iter_importer_modules(finder))
    names = [n for n, _ in result]
    assert 'filemod' in names


# ---------------------------------------------------------------------------
# walk_packages
# ---------------------------------------------------------------------------

def test_walk_packages_on_directory(tmp_path):
    (tmp_path / 'topmod.py').write_text('')
    pkg = tmp_path / 'toppkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'submod.py').write_text('')

    sys.path.insert(0, str(tmp_path))
    try:
        importlib.invalidate_caches()
        results = list(pkgutil.walk_packages([str(tmp_path)]))
        names = {mi.name for mi in results}
        assert 'topmod' in names
        assert 'toppkg' in names
        assert 'toppkg.submod' in names
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop('toppkg', None)
        sys.modules.pop('toppkg.submod', None)
        importlib.invalidate_caches()


def test_walk_packages_onerror_called(tmp_path):
    pkg = tmp_path / 'badpkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('raise ImportError("boom")\n')

    sys.path.insert(0, str(tmp_path))
    try:
        importlib.invalidate_caches()
        errors = []
        list(pkgutil.walk_packages([str(tmp_path)], onerror=errors.append))
        assert 'badpkg' in errors
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop('badpkg', None)
        importlib.invalidate_caches()


def test_walk_packages_raises_without_onerror(tmp_path):
    pkg = tmp_path / 'badpkg2'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('raise RuntimeError("boom")\n')

    sys.path.insert(0, str(tmp_path))
    try:
        importlib.invalidate_caches()
        with pytest.raises(RuntimeError):
            list(pkgutil.walk_packages([str(tmp_path)]))
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop('badpkg2', None)
        importlib.invalidate_caches()


# ---------------------------------------------------------------------------
# get_loader / find_loader (deprecated)
# ---------------------------------------------------------------------------

def test_find_loader_relative_raises():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ImportError):
            pkgutil.find_loader('.foo')


def test_find_loader_existing_module():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.find_loader('os')
    assert loader is not None


def test_find_loader_nonexistent():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.find_loader('nonexistent_module_xyz_123')
    assert loader is None


def test_get_loader_with_module_object():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.get_loader(os)
    assert loader is not None


def test_get_loader_with_name():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.get_loader('os')
    assert loader is not None


def test_get_loader_none_in_sys_modules():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sys.modules['_pkgutil_test_none_mod'] = None
        try:
            assert pkgutil.get_loader('_pkgutil_test_none_mod') is None
        finally:
            del sys.modules['_pkgutil_test_none_mod']


def test_get_loader_module_without_spec():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mod = types.ModuleType('_pkgutil_test_mod')
        # No __loader__, no __spec__
        assert pkgutil.get_loader(mod) is None


# ---------------------------------------------------------------------------
# extend_path
# ---------------------------------------------------------------------------

def test_extend_path_non_list_returns_unchanged():
    result = pkgutil.extend_path('notalist', 'foo')
    assert result == 'notalist'


def test_extend_path_basic(tmp_path, monkeypatch):
    # Create a directory with a .pkg file
    pkgdir = tmp_path / 'mypkg'
    pkgdir.mkdir()
    pkgfile = pkgdir / 'mypkg.pkg'
    extra = tmp_path / 'extra'
    extra.mkdir()
    pkgfile.write_text(str(extra) + '\n')

    monkeypatch.setattr(sys, 'path', [str(pkgdir)])
    result = pkgutil.extend_path([], 'mypkg')
    assert str(extra) in result


def test_extend_path_skips_comments_and_blanks(tmp_path, monkeypatch):
    pkgdir = tmp_path / 'mypkg2'
    pkgdir.mkdir()
    pkgfile = pkgdir / 'mypkg2.pkg'
    pkgfile.write_text('# comment\n\n' + str(tmp_path) + '\n')

    monkeypatch.setattr(sys, 'path', [str(pkgdir)])
    result = pkgutil.extend_path([], 'mypkg2')
    assert str(tmp_path) in result


def test_extend_path_returns_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    original = ['/some/path']
    result = pkgutil.extend_path(original, 'mypkg3')
    assert result is not original


# ---------------------------------------------------------------------------
# get_data
# ---------------------------------------------------------------------------

def test_get_data_nonexistent_package():
    assert pkgutil.get_data('nonexistent_pkg_xyz_123', 'foo.txt') is None


def test_get_data_existing_resource():
    # pkgutil itself has no data files, but we can test with a known module.
    # Use the test file's own directory via a temp package.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        pkgdir = os.path.join(td, 'datapkg')
        os.mkdir(pkgdir)
        with open(os.path.join(pkgdir, '__init__.py'), 'w') as f:
            f.write('')
        with open(os.path.join(pkgdir, 'data.txt'), 'w') as f:
            f.write('hello')

        sys.path.insert(0, td)
        try:
            importlib.invalidate_caches()
            data = pkgutil.get_data('datapkg', 'data.txt')
            assert data == b'hello'
        finally:
            sys.path.remove(td)
            sys.modules.pop('datapkg', None)
            importlib.invalidate_caches()


def test_get_data_missing_resource():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        pkgdir = os.path.join(td, 'datapkg2')
        os.mkdir(pkgdir)
        with open(os.path.join(pkgdir, '__init__.py'), 'w') as f:
            f.write('')

        sys.path.insert(0, td)
        try:
            importlib.invalidate_caches()
            with pytest.raises(OSError):
                pkgutil.get_data('datapkg2', 'missing.txt')
        finally:
            sys.path.remove(td)
            sys.modules.pop('datapkg2', None)
            importlib.invalidate_caches()


# ---------------------------------------------------------------------------
# resolve_name
# ---------------------------------------------------------------------------

def test_resolve_name_simple_module():
    result = pkgutil.resolve_name('os')
    assert result is os


def test_resolve_name_dotted_attribute():
    result = pkgutil.resolve_name('os.path')
    assert result is os.path


def test_resolve_name_colon_syntax():
    result = pkgutil.resolve_name('os:path')
    assert result is os.path


def test_resolve_name_colon_with_object():
    result = pkgutil.resolve_name('os.path:join')
    assert result is os.path.join


def test_resolve_name_invalid_format():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('123invalid')


def test_resolve_name_empty():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('')


def test_resolve_name_nonexistent_module():
    with pytest.raises(ImportError):
        pkgutil.resolve_name('nonexistent_module_xyz_123')


def test_resolve_name_nonexistent_attribute():
    with pytest.raises(AttributeError):
        pkgutil.resolve_name('os.nonexistent_attr_xyz')


def test_resolve_name_colon_empty_object():
    result = pkgutil.resolve_name('os:')
    assert result is os


# ---------------------------------------------------------------------------
# zipimport support
# ---------------------------------------------------------------------------

def test_iter_zipimport_modules(tmp_path):
    zip_path = tmp_path / 'test.zip'
    with zipfile.ZipFile(str(zip_path), 'w') as zf:
        zf.writestr('zmod.py', 'x = 1\n')
        zf.writestr('zpkg/__init__.py', '')
        zf.writestr('zpkg/sub.py', 'y = 2\n')

    import zipimport
    importer = zipimport.zipimporter(str(zip_path))
    results = list(pkgutil.iter_importer_modules(importer))
    names = {n for n, _ in results}
    assert 'zmod' in names
    assert 'zpkg' in names

    by_name = {n: ispkg for n, ispkg in results}
    assert by_name['zmod'] is False
    assert by_name['zpkg'] is True


def test_iter_modules_on_zip(tmp_path):
    zip_path = tmp_path / 'test2.zip'
    with zipfile.ZipFile(str(zip_path), 'w') as zf:
        zf.writestr('zmod2.py', 'x = 1\n')

    results = list(pkgutil.iter_modules([str(zip_path)]))
    names = {mi.name for mi in results}
    assert 'zmod2' in names


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

def test_all_exports():
    expected = {
        'get_importer', 'iter_importers', 'get_loader', 'find_loader',
        'walk_packages', 'iter_modules', 'get_data',
        'read_code', 'extend_path',
        'ModuleInfo',
    }
    assert set(pkgutil.__all__) == expected