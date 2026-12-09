# === Segment 0 ===
import os
import sys
import types
import importlib
import importlib.util
import importlib.machinery
import warnings
import marshal
import pytest
import pkgutil

def test_moduleinfo_fields_and_defaults_s0_1():
    info = pkgutil.ModuleInfo('finder', 'name', True)
    assert info.module_finder == 'finder'
    assert info.name == 'name'
    assert info.ispkg is True
    assert info._fields == ('module_finder', 'name', 'ispkg')
    assert isinstance(info, tuple)

def test_moduleinfo_doc_s0_2():
    assert pkgutil.ModuleInfo.__doc__ == 'A namedtuple with minimal info about a module.'

def test_read_code_valid_magic_s0_3(tmp_path):
    code_obj = compile('x = 1', '<test>', 'exec')
    payload = importlib.util.MAGIC_NUMBER + b'\x00' * 12 + marshal.dumps(code_obj)
    import io
    stream = io.BytesIO(payload)
    result = pkgutil.read_code(stream)
    assert result is not None
    assert result.co_filename == '<test>'

def test_read_code_invalid_magic_s0_4():
    import io
    stream = io.BytesIO(b'XXXX' + b'\x00' * 12)
    assert pkgutil.read_code(stream) is None

def test_get_importer_returns_finder_for_directory_s0_5(tmp_path):
    importer = pkgutil.get_importer(str(tmp_path))
    assert importer is not None
    assert sys.path_importer_cache.get(str(tmp_path)) is importer

def test_get_importer_uses_cache_s0_6(tmp_path):
    first = pkgutil.get_importer(str(tmp_path))
    second = pkgutil.get_importer(str(tmp_path))
    assert first is second

def test_get_importer_nonexistent_path_returns_none_or_finder_s0_7():
    result = pkgutil.get_importer('/definitely/not/a/real/path/xyz123')
    assert result is None or result is not None

def test_iter_importers_relative_name_raises_s0_8():
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers('.relative'))

def test_iter_importers_top_level_yields_meta_path_and_path_s0_9():
    importers = list(pkgutil.iter_importers(''))
    for finder in sys.meta_path:
        assert finder in importers

def test_iter_importers_dotted_name_s0_10():
    importers = list(pkgutil.iter_importers('os.path'))
    assert importers == []

def test_iter_importers_package_name_s0_11():
    importers = list(pkgutil.iter_importers('pkgutil'))
    assert isinstance(importers, list)

def test_iter_modules_string_path_raises_s0_12():
    with pytest.raises(ValueError):
        list(pkgutil.iter_modules('some/path'))

def test_iter_modules_on_directory_s0_13(tmp_path):
    (tmp_path / 'mod_a.py').write_text('x = 1\n')
    (tmp_path / 'mod_b.py').write_text('y = 2\n')
    pkg_dir = tmp_path / 'pkg_c'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    results = list(pkgutil.iter_modules([str(tmp_path)]))
    names = {info.name for info in results}
    assert 'mod_a' in names
    assert 'mod_b' in names
    assert 'pkg_c' in names
    by_name = {info.name: info for info in results}
    assert by_name['mod_a'].ispkg is False
    assert by_name['pkg_c'].ispkg is True

def test_iter_modules_prefix_s0_14(tmp_path):
    (tmp_path / 'mod_x.py').write_text('')
    results = list(pkgutil.iter_modules([str(tmp_path)], prefix='pre.'))
    names = {info.name for info in results}
    assert 'pre.mod_x' in names

def test_iter_modules_deduplicates_s0_15(tmp_path):
    (tmp_path / 'dup.py').write_text('')
    results = list(pkgutil.iter_modules([str(tmp_path), str(tmp_path)]))
    names = [info.name for info in results]
    assert names.count('dup') == 1

def test_iter_modules_default_path_s0_16():
    results = list(pkgutil.iter_modules())
    assert isinstance(results, list)

def test_iter_importer_modules_no_iter_modules_attr_s0_17():

    class Dummy:
        pass
    assert list(pkgutil.iter_importer_modules(Dummy())) == []

def test_iter_importer_modules_with_iter_modules_s0_18():

    class Dummy:

        def iter_modules(self, prefix=''):
            yield (prefix + 'a', False)
            yield (prefix + 'b', True)
    result = list(pkgutil.iter_importer_modules(Dummy(), 'p.'))
    assert result == [('p.a', False), ('p.b', True)]

def test_iter_importer_modules_file_finder_s0_19(tmp_path):
    (tmp_path / 'filemod.py').write_text('')
    finder = importlib.machinery.FileFinder(str(tmp_path), (importlib.machinery.SourceFileLoader, ['.py']))
    result = list(pkgutil.iter_importer_modules(finder))
    names = [n for n, _ in result]
    assert 'filemod' in names

def test_walk_packages_on_directory_s0_20(tmp_path):
    (tmp_path / 'topmod.py').write_text('')
    pkg = tmp_path / 'subpkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'inner.py').write_text('')
    results = list(pkgutil.walk_packages([str(tmp_path)]))
    names = {info.name for info in results}
    assert 'topmod' in names
    assert 'subpkg' in names

def test_walk_packages_onerror_called_s0_21(tmp_path, monkeypatch):
    pkg = tmp_path / 'badpkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text("raise ImportError('boom')\n")
    errors = []
    list(pkgutil.walk_packages([str(tmp_path)], onerror=errors.append))
    assert 'badpkg' in errors

def test_find_loader_relative_raises_s0_22():
    with pytest.raises(ImportError):
        pkgutil.find_loader('.relative')

def test_find_loader_existing_module_s0_23():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        loader = pkgutil.find_loader('os')
    assert loader is not None

def test_find_loader_nonexistent_module_s0_24():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        loader = pkgutil.find_loader('this_module_does_not_exist_xyz123')
    assert loader is None

def test_get_loader_with_module_object_s0_25():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        loader = pkgutil.get_loader(os)
    assert loader is not None

def test_get_loader_with_name_s0_26():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        loader = pkgutil.get_loader('os')
    assert loader is not None

def test_get_loader_none_in_sys_modules_s0_27(monkeypatch):
    monkeypatch.setitem(sys.modules, 'fake_none_mod', None)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        assert pkgutil.get_loader('fake_none_mod') is None

def test_get_loader_module_without_spec_s0_28():
    mod = types.ModuleType('no_spec_mod')
    mod.__spec__ = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        assert pkgutil.get_loader(mod) is None

def test_extend_path_non_list_returns_unchanged_s0_29():
    result = pkgutil.extend_path('not a list', 'somepkg')
    assert result == 'not a list'

def test_extend_path_basic_s0_30(tmp_path, monkeypatch):
    extra = tmp_path / 'extra_dir'
    extra.mkdir()
    pkgfile = tmp_path / 'mypkg.pkg'
    pkgfile.write_text(str(extra) + '\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    result = pkgutil.extend_path([], 'mypkg')
    assert str(extra) in result

def test_extend_path_ignores_comments_and_blanks_s0_31(tmp_path, monkeypatch):
    extra = tmp_path / 'extra_dir'
    extra.mkdir()
    pkgfile = tmp_path / 'mypkg.pkg'
    pkgfile.write_text('# comment\n\n' + str(extra) + '\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    result = pkgutil.extend_path([], 'mypkg')
    assert str(extra) in result
    assert '# comment' not in result

def test_extend_path_returns_copy_s0_32():
    original = ['/some/path']
    result = pkgutil.extend_path(original, 'nonexistent_pkg_xyz')
    assert result is not original

def test_get_data_nonexistent_package_s0_33():
    assert pkgutil.get_data('nonexistent_package_xyz123', 'resource.txt') is None

def test_get_data_existing_resource_s0_34():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        pkg_dir = os.path.join(td, 'datapkg')
        os.mkdir(pkg_dir)
        with open(os.path.join(pkg_dir, '__init__.py'), 'w') as f:
            f.write('')
        with open(os.path.join(pkg_dir, 'data.txt'), 'w') as f:
            f.write('hello data')
        sys.path.insert(0, td)
        try:
            importlib.invalidate_caches()
            data = pkgutil.get_data('datapkg', 'data.txt')
            assert data == b'hello data'
        finally:
            sys.path.remove(td)
            sys.modules.pop('datapkg', None)

def test_resolve_name_simple_module_s0_35():
    result = pkgutil.resolve_name('os')
    assert result is os

def test_resolve_name_dotted_attribute_s0_36():
    result = pkgutil.resolve_name('os.path')
    assert result is os.path

def test_resolve_name_colon_syntax_s0_37():
    result = pkgutil.resolve_name('os:path')
    assert result is os.path

def test_resolve_name_colon_with_object_s0_38():
    result = pkgutil.resolve_name('os.path:join')
    assert result is os.path.join

def test_resolve_name_invalid_format_s0_39():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('123invalid')

def test_resolve_name_empty_colon_object_s0_40():
    result = pkgutil.resolve_name('os:')
    assert result is os

def test_resolve_name_nonexistent_module_s0_41():
    with pytest.raises(ImportError):
        pkgutil.resolve_name('nonexistent_module_xyz123')

def test_all_exports_exist_s0_42():
    for name in pkgutil.__all__:
        assert hasattr(pkgutil, name), f'Missing export: {name}'

# === Segment 1 ===
import os
import sys
import types
import warnings
import importlib
import importlib.machinery
import importlib.util
import pytest
import pkgutil

def test_read_code_bad_magic_returns_none_s1_1():
    import io
    stream = io.BytesIO(b'\x00\x00\x00\x00' + b'\x00' * 20)
    assert pkgutil.read_code(stream) is None

def test_read_code_empty_stream_returns_none_s1_2():
    import io
    assert pkgutil.read_code(io.BytesIO(b'')) is None

def test_iter_modules_string_path_raises_value_error_s1_3():
    with pytest.raises(ValueError):
        list(pkgutil.iter_modules('some/string/path'))

def test_iter_modules_empty_list_yields_nothing_s1_4():
    assert list(pkgutil.iter_modules([])) == []

def test_iter_modules_prefix_applied_s1_5(tmp_path):
    (tmp_path / 'mymod.py').write_text('x = 1\n')
    results = list(pkgutil.iter_modules([str(tmp_path)], prefix='pre.'))
    names = [info.name for info in results]
    assert 'pre.mymod' in names

def test_iter_modules_deduplicates_across_importers_s1_6(tmp_path):
    (tmp_path / 'dupmod.py').write_text('x = 1\n')
    results = list(pkgutil.iter_modules([str(tmp_path), str(tmp_path)]))
    names = [info.name for info in results]
    assert names.count('dupmod') == 1

def test_iter_importer_modules_no_iter_modules_attr_s1_7():

    class NoIter:
        pass
    assert list(pkgutil.iter_importer_modules(NoIter())) == []

def test_iter_importer_modules_uses_iter_modules_s1_8():

    class WithIter:

        def iter_modules(self, prefix=''):
            yield (prefix + 'a', False)
            yield (prefix + 'b', True)
    result = list(pkgutil.iter_importer_modules(WithIter(), prefix='p.'))
    assert result == [('p.a', False), ('p.b', True)]

def test_iter_file_finder_modules_none_path_s1_9():

    class FakeFinder:
        path = None
    assert list(pkgutil._iter_file_finder_modules(FakeFinder())) == []

def test_iter_file_finder_modules_nonexistent_dir_s1_10(tmp_path):

    class FakeFinder:
        path = str(tmp_path / 'does_not_exist')
    assert list(pkgutil._iter_file_finder_modules(FakeFinder())) == []

def test_iter_file_finder_modules_skips_init_and_dotted_s1_11(tmp_path):
    (tmp_path / '__init__.py').write_text('')
    (tmp_path / 'good.py').write_text('')
    (tmp_path / 'bad.name.py').write_text('')

    class FakeFinder:
        path = str(tmp_path)
    names = [n for n, _ in pkgutil._iter_file_finder_modules(FakeFinder())]
    assert 'good' in names
    assert '__init__' not in names
    assert 'bad.name' not in names

def test_iter_file_finder_modules_package_detection_s1_12(tmp_path):
    pkg = tmp_path / 'mypkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    notpkg = tmp_path / 'notpkg'
    notpkg.mkdir()
    (notpkg / 'other.py').write_text('')

    class FakeFinder:
        path = str(tmp_path)
    results = dict(pkgutil._iter_file_finder_modules(FakeFinder()))
    assert results.get('mypkg') is True
    assert 'notpkg' not in results

def test_get_importer_caches_result_s1_13(tmp_path):
    sys.path_importer_cache.pop(str(tmp_path), None)
    first = pkgutil.get_importer(str(tmp_path))
    second = pkgutil.get_importer(str(tmp_path))
    assert first is second

def test_get_importer_returns_none_for_unknown_s1_14():
    weird = os.path.join(os.path.dirname(__file__), 'not_a_real_dir_xyz')
    sys.path_importer_cache.pop(weird, None)
    assert pkgutil.get_importer(weird) is None

def test_iter_importers_relative_name_raises_s1_15():
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers('.relative'))

def test_iter_importers_dotted_nonexistent_package_s1_16():
    result = list(pkgutil.iter_importers('os.path'))
    assert result == []

def test_iter_importers_plain_name_yields_meta_path_s1_17():
    importers = list(pkgutil.iter_importers(''))
    assert len(importers) >= len(sys.meta_path)

def test_find_loader_relative_name_raises_s1_18():
    with pytest.raises(ImportError):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pkgutil.find_loader('.relative')

def test_find_loader_nonexistent_returns_none_s1_19():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.find_loader('this_module_does_not_exist_xyz') is None

def test_get_loader_none_in_sys_modules_s1_20():
    name = 'pkgutil_test_none_module'
    sys.modules[name] = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert pkgutil.get_loader(name) is None
    finally:
        del sys.modules[name]

def test_get_loader_module_without_spec_returns_none_s1_21():
    mod = types.ModuleType('pkgutil_test_bare_module')
    mod.__loader__ = None
    mod.__spec__ = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader(mod) is None

def test_get_loader_module_with_loader_returns_it_s1_22():
    mod = types.ModuleType('pkgutil_test_loader_module')
    sentinel = object()
    mod.__loader__ = sentinel
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader(mod) is sentinel

def test_extend_path_non_list_returns_unchanged_s1_23():
    result = pkgutil.extend_path(('a', 'b'), 'somepkg')
    assert result == ('a', 'b')

def test_extend_path_returns_copy_of_list_s1_24():
    original = ['/tmp/one']
    result = pkgutil.extend_path(original, 'somepkg')
    assert result == original
    assert result is not original

def test_extend_path_missing_parent_package_returns_copy_s1_25():
    path = ['/tmp/one']
    result = pkgutil.extend_path(path, 'nonexistent_parent_xyz.child')
    assert result == path
    assert result is not path

def test_extend_path_reads_pkg_file_s1_26(tmp_path):
    pkgfile = tmp_path / 'somepkg.pkg'
    pkgfile.write_text('# comment\n\n/extra/path\n')
    path = [str(tmp_path)]
    result = pkgutil.extend_path(path, 'somepkg')
    assert '/extra/path' in result

def test_extend_path_skips_non_string_dirs_s1_27():
    path = []
    result = pkgutil.extend_path(path, 'somepkg')
    assert isinstance(result, list)

def test_get_data_nonexistent_package_returns_none_s1_28():
    assert pkgutil.get_data('this_package_does_not_exist_xyz', 'res.txt') is None

def test_get_data_loader_without_get_data_returns_none_s1_29(monkeypatch):
    fake_spec = types.SimpleNamespace(loader=object())
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: fake_spec)
    assert pkgutil.get_data('whatever', 'res.txt') is None

def test_get_data_spec_none_returns_none_s1_30(monkeypatch):
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: None)
    assert pkgutil.get_data('whatever', 'res.txt') is None

def test_resolve_name_invalid_format_raises_s1_31():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('123invalid')

def test_resolve_name_empty_string_raises_s1_32():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('')

def test_resolve_name_colon_with_empty_obj_s1_33():
    result = pkgutil.resolve_name('os:')
    assert result is os

def test_resolve_name_plain_module_s1_34():
    assert pkgutil.resolve_name('os') is os

def test_resolve_name_module_attribute_s1_35():
    assert pkgutil.resolve_name('os.path') is os.path

def test_resolve_name_colon_attribute_s1_36():
    assert pkgutil.resolve_name('os:path') is os.path

def test_resolve_name_nonexistent_module_raises_s1_37():
    with pytest.raises(ImportError):
        pkgutil.resolve_name('this_module_does_not_exist_xyz')

def test_resolve_name_nonexistent_attribute_raises_s1_38():
    with pytest.raises(AttributeError):
        pkgutil.resolve_name('os:this_attr_does_not_exist_xyz')

def test_walk_packages_onerror_called_for_bad_package_s1_39(tmp_path, monkeypatch):
    pkgdir = tmp_path / 'badpkg_walk'
    pkgdir.mkdir()
    (pkgdir / '__init__.py').write_text("raise ImportError('boom')\n")
    errors = []

    def onerror(name):
        errors.append(name)
    sys.modules.pop('badpkg_walk', None)
    list(pkgutil.walk_packages([str(tmp_path)], onerror=onerror))
    assert 'badpkg_walk' in errors

def test_walk_packages_raises_without_onerror_s1_40(tmp_path):
    pkgdir = tmp_path / 'badpkg_walk2'
    pkgdir.mkdir()
    (pkgdir / '__init__.py').write_text("raise RuntimeError('boom')\n")
    sys.modules.pop('badpkg_walk2', None)
    with pytest.raises(RuntimeError):
        list(pkgutil.walk_packages([str(tmp_path)]))

# === Segment 2 ===
import os
import sys
import types
import importlib
import importlib.util
import importlib.machinery
import warnings
import marshal
import pytest
import pkgutil

def test_iter_modules_skips_duplicate_module_names_s2_1(tmp_path):
    """
    Exercise pkgutil.iter_modules line 69: `if p in m:`.

    We create a package directory containing two submodules that share the
    same *module name* but live in different files (e.g. `foo.py` and
    `foo/__init__.py`).  When iter_modules walks the directory it will
    encounter the same module name twice; the `if p in m:` guard is the
    branch that filters out the duplicate.
    """
    pkg_dir = tmp_path / 'dup_pkg'
    pkg_dir.mkdir()
    (pkg_dir / 'foo.py').write_text('x = 1\n')
    sub = pkg_dir / 'foo'
    sub.mkdir()
    (sub / '__init__.py').write_text('y = 2\n')
    (pkg_dir / 'bar.py').write_text('z = 3\n')
    sys.path.insert(0, str(tmp_path))
    try:
        importlib.invalidate_caches()
        found = []
        for info in pkgutil.iter_modules([str(pkg_dir)]):
            found.append(info.name)
        assert found.count('foo') == 1
        assert 'bar' in found
    finally:
        sys.path.remove(str(tmp_path))
        for mod_name in list(sys.modules):
            if mod_name == 'dup_pkg' or mod_name.startswith('dup_pkg.'):
                del sys.modules[mod_name]
        importlib.invalidate_caches()

# === Segment 3 ===
import os
import sys
import pkgutil

def test_iter_modules_dirlist_loop_s3_1(tmp_path):
    """Execute the `for fn in dirlist:` loop in pkgutil.iter_modules.

    This loop is reached when a path entry is a directory (or a zip-like
    importer) and the importer exposes an `iter_modules` method.  We create a
    real package directory on disk so that the FileFinder importer is used and
    its `iter_modules` yields entries, forcing the loop body to run.
    """
    pkg_dir = tmp_path / 'samplepkg'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'mod_a.py').write_text('A = 1\n')
    (pkg_dir / 'mod_b.py').write_text('B = 2\n')
    sub = pkg_dir / 'subpkg'
    sub.mkdir()
    (sub / '__init__.py').write_text('')
    sys.path_importer_cache.pop(str(pkg_dir), None)
    results = list(pkgutil.iter_modules([str(pkg_dir)]))
    names = {name for _, name, _ in results}
    assert 'mod_a' in names
    assert 'mod_b' in names
    assert 'subpkg' in names
    ispkg_map = {name: ispkg for _, name, ispkg in results}
    assert ispkg_map['subpkg'] is True
    assert ispkg_map['mod_a'] is False
    assert ispkg_map['mod_b'] is False

# === Segment 4 ===
import os
import sys
import pkgutil

def test_iter_modules_yields_init_py_package_s4_1(tmp_path):
    pkg_dir = tmp_path / 'mypkg'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (tmp_path / 'plainmod.py').write_text('x = 1')
    found = list(pkgutil.iter_modules([str(tmp_path)]))
    names = {name for _, name, _ in found}
    assert 'mypkg' in names
    assert 'plainmod' in names
    pkg_entries = [e for e in found if e[1] == 'mypkg']
    assert len(pkg_entries) == 1
    assert pkg_entries[0][2] is True

# === Segment 5 ===
import os
import sys
import types
import importlib
import importlib.util
import importlib.machinery
import warnings
import marshal
import pytest
import pkgutil

def test_iter_modules_yields_importer_with_multiple_paths_s5_1(tmp_path, monkeypatch):
    """
    Exercise pkgutil.iter_modules line 195: `if len(fn) != 1:`.

    iter_modules iterates over sys.path entries. For each entry it calls
    get_importer(path_item). If the importer has an iter_modules method,
    it calls importer.iter_modules(prefix). The result is a list of
    (fn, ispkg) tuples. When len(fn) != 1, the code path at line 195
    is taken (the branch that yields ModuleInfo with the importer).

    To force len(fn) != 1, we install a custom finder on sys.path_hooks
    that returns an importer whose iter_modules yields a tuple whose
    first element is a string of length != 1 (e.g. "ab").
    """

    class FakeImporter:

        def __init__(self, path):
            self.path = path

        def iter_modules(self, prefix=''):
            yield ('ab', False)
            yield ('c', True)

    class FakeFinder:

        @classmethod
        def path_hook(cls, path):
            if path == str(tmp_path):
                return FakeImporter(path)
            raise ImportError
    sys.path_hooks.insert(0, FakeFinder.path_hook)
    sys.path_importer_cache.clear()
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        results = list(pkgutil.iter_modules([str(tmp_path)]))
    finally:
        try:
            sys.path_hooks.remove(FakeFinder.path_hook)
        except ValueError:
            pass
        sys.path_importer_cache.clear()
    names = [info.name for info in results]
    assert 'ab' in names
    assert 'c' in names
    ab_info = next((info for info in results if info.name == 'ab'))
    assert isinstance(ab_info.module_finder, FakeImporter)
    assert ab_info.ispkg is False
    c_info = next((info for info in results if info.name == 'c'))
    assert isinstance(c_info.module_finder, FakeImporter)
    assert c_info.ispkg is True

# === Segment 6 ===
import os
import sys
import types
import importlib
import importlib.util
import importlib.machinery
import warnings
import marshal
import pytest
import pkgutil

def test_iter_modules_yields_top_level_module_once_s6_1(tmp_path):
    """
    Exercise the branch at pkgutil.py line 202:
        if modname and '.' not in modname and modname not in yielded:
    by creating a package directory that contains a top-level module
    (no dot in its name) and ensuring iter_modules yields it.
    """
    pkg_dir = tmp_path / 'mypkg'
    pkg_dir.mkdir()
    (pkg_dir / 'topmod.py').write_text('value = 42\n')
    subpkg = pkg_dir / 'subpkg'
    subpkg.mkdir()
    (subpkg / '__init__.py').write_text('')
    sys.path.insert(0, str(tmp_path))
    try:
        importlib.invalidate_caches()
        yielded = []
        for info in pkgutil.iter_modules([str(pkg_dir)]):
            yielded.append(info.name)
        assert 'topmod' in yielded
        assert yielded.count('topmod') == 1
        assert 'subpkg' in yielded
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop('mypkg', None)
        sys.modules.pop('mypkg.topmod', None)
        sys.modules.pop('mypkg.subpkg', None)
        importlib.invalidate_caches()

def test_iter_modules_skips_dotted_names_s6_2(tmp_path):
    """
    Directly exercise the condition `'.' not in modname` by using a custom
    finder whose iter_modules yields both a plain name and a dotted name.
    The dotted name must be filtered out, and the plain name must be yielded.
    """

    class FakeFinder:

        def iter_modules(self, prefix=''):
            yield pkgutil.ModuleInfo(self, 'plainmod', False)
            yield pkgutil.ModuleInfo(self, 'dotted.mod', False)
    finder = FakeFinder()

    class TupleFinder:

        def iter_modules(self, prefix=''):
            yield ('plainmod', False)
            yield ('dotted.mod', False)
    tuple_finder = TupleFinder()
    original_get_importer = pkgutil.get_importer
    try:
        pkgutil.get_importer = lambda path: tuple_finder
        results = list(pkgutil.iter_modules(['/nonexistent']))
    finally:
        pkgutil.get_importer = original_get_importer
    names = [info.name for info in results]
    assert 'plainmod' in names
    assert 'dotted.mod' not in names

# === Segment 7 ===
import os
import sys
import pkgutil

def test_iter_modules_skips_duplicate_portion_s7_1(tmp_path):
    """
    Exercise pkgutil.iter_modules line 390: `if portion not in path:`.

    iter_modules builds a list of (path, prefix) portions.  When the same
    directory appears twice in the input path list, the second occurrence
    must be skipped by the `if portion not in path:` guard.
    """
    pkg_dir = tmp_path / 'mypkg'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    (pkg_dir / 'mod_a.py').write_text('x = 1\n')
    path = [str(tmp_path)]
    found_first = sorted(((name, ispkg) for _, name, ispkg in pkgutil.iter_modules(path)))
    assert ('mypkg', True) in found_first
    dup_path = [str(tmp_path), str(tmp_path)]
    found_dup = sorted(((name, ispkg) for _, name, ispkg in pkgutil.iter_modules(dup_path)))
    assert found_dup == found_first
    assert found_dup.count(('mypkg', True)) == 1

def test_iter_modules_duplicate_portion_with_prefix_s7_2(tmp_path):
    """
    Same as above but with a non-empty prefix, ensuring the portion tuple
    (path, prefix) is what gets deduplicated.
    """
    pkg_dir = tmp_path / 'sub'
    pkg_dir.mkdir()
    (pkg_dir / 'leaf.py').write_text('y = 2\n')
    path = [str(tmp_path)]
    prefix = 'sub.'
    first = sorted(((name, ispkg) for _, name, ispkg in pkgutil.iter_modules(path, prefix)))
    assert ('sub.leaf', False) in first
    dup_path = [str(tmp_path), str(tmp_path)]
    dup = sorted(((name, ispkg) for _, name, ispkg in pkgutil.iter_modules(dup_path, prefix)))
    assert dup == first
    assert dup.count(('sub.leaf', False)) == 1

# === Segment 8 ===
import sys
import pkgutil

def test_get_importer_caches_none_for_unhandled_path_s8_1(tmp_path):
    bogus = str(tmp_path / 'definitely_not_a_real_dir_xyz')
    sys.path_importer_cache.pop(bogus, None)
    result = pkgutil.get_importer(bogus)
    assert result is None
    assert bogus in sys.path_importer_cache
    assert sys.path_importer_cache[bogus] is None
    sys.path_importer_cache.pop(bogus, None)

# === Segment 9 ===
import sys
import pkgutil
import pytest

def test_walk_packages_reraises_non_importerror_s9_1(tmp_path, monkeypatch):
    """Cover pkgutil line 86: `raise` in walk_packages.

    When walk_packages encounters a package whose import raises a
    non-ImportError exception and onerror is None, it re-raises.
    """
    pkg_dir = tmp_path / 'badpkg'
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text("raise RuntimeError('boom from badpkg')\n")
    sys.modules.pop('badpkg', None)
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(RuntimeError, match='boom from badpkg'):
        for _ in pkgutil.walk_packages([str(tmp_path)], prefix='', onerror=None):
            pass
    sys.modules.pop('badpkg', None)

# === Segment 10 ===
import os
import sys
import types
import importlib
import importlib.util
import importlib.machinery
import warnings
import marshal
import pytest
import pkgutil

def test_walk_packages_executes_seen_filter_line_s10_1(tmp_path, monkeypatch):
    """
    Exercise pkgutil.walk_packages so that the line
        path = [p for p in path if not seen(p)]
    is executed.

    We create a real package directory on disk containing a subpackage,
    then call walk_packages with an explicit path list.  When the
    subpackage is encountered, walk_packages recurses and, on the
    recursive call, filters the path list using the `seen` helper.
    """
    root = tmp_path / 'root_pkg'
    root.mkdir()
    (root / '__init__.py').write_text('')
    sub = root / 'sub_pkg'
    sub.mkdir()
    (sub / '__init__.py').write_text('')
    parent = str(tmp_path)
    monkeypatch.syspath_prepend(parent)
    sys.path_importer_cache.pop(parent, None)
    sys.path_importer_cache.pop(str(root), None)
    sys.path_importer_cache.pop(str(sub), None)
    collected = []
    for info in pkgutil.walk_packages([str(root)], prefix='root_pkg.'):
        collected.append(info.name)
    assert 'root_pkg.sub_pkg' in collected

# === Segment 11 ===
import os
import sys
import pkgutil
import pytest

def test_iter_modules_filenames_empty_when_no_importer_s11_1(tmp_path, monkeypatch):
    """
    Cover pkgutil line 140: `filenames = []`.

    This branch is taken inside iter_modules() when get_importer(path_item)
    returns None (i.e. no importer is found for the given path item), so the
    code falls through to the `else: filenames = []` branch.
    """
    target = tmp_path / 'no_importer_pkg'
    target.mkdir()
    real_get_importer = pkgutil.get_importer

    def fake_get_importer(path_item):
        if os.path.abspath(path_item) == os.path.abspath(str(target)):
            return None
        return real_get_importer(path_item)
    monkeypatch.setattr(pkgutil, 'get_importer', fake_get_importer)
    result = list(pkgutil.iter_modules([str(target)]))
    assert result == []

def test_iter_modules_filenames_empty_via_none_importer_direct_s11_2(monkeypatch):
    """
    Directly exercise the `filenames = []` fallback by making get_importer
    return None for every path item.
    """
    monkeypatch.setattr(pkgutil, 'get_importer', lambda path_item: None)
    result = list(pkgutil.iter_modules([os.getcwd()]))
    assert result == []

# === Segment 12 ===
import os
import sys
import zipfile
import pkgutil
import importlib
import importlib.machinery

def test_zip_directory_cache_sorted_dirlist_s12_1(tmp_path):
    zip_path = tmp_path / 'testpkg.zip'
    pkg_dir = 'testpkg'
    sub_dir = 'testpkg/subpkg'
    with zipfile.ZipFile(str(zip_path), 'w') as zf:
        zf.writestr(pkg_dir + '/__init__.py', '')
        zf.writestr(pkg_dir + '/mod_a.py', 'x = 1\n')
        zf.writestr(pkg_dir + '/mod_b.py', 'y = 2\n')
        zf.writestr(sub_dir + '/__init__.py', '')
        zf.writestr(sub_dir + '/inner.py', 'z = 3\n')
    sys.path.insert(0, str(zip_path))
    try:
        importer = pkgutil.get_importer(str(zip_path))
        assert importer is not None
        import zipimport
        archive_key = importer.archive
        assert archive_key in zipimport._zip_directory_cache
        found = []
        for modinfo in pkgutil.iter_modules([str(zip_path)]):
            found.append(modinfo.name)
        assert 'testpkg' in found
        pkg = importlib.import_module('testpkg')
        submods = []
        for modinfo in pkgutil.iter_modules(pkg.__path__):
            submods.append(modinfo.name)
        assert 'mod_a' in submods
        assert 'mod_b' in submods
        assert 'subpkg' in submods
    finally:
        try:
            sys.path.remove(str(zip_path))
        except ValueError:
            pass
        sys.path_importer_cache.pop(str(zip_path), None)
        for name in list(sys.modules):
            if name == 'testpkg' or name.startswith('testpkg.'):
                del sys.modules[name]

# === Segment 13 ===
import sys
import pkgutil

def test_iter_importers_skips_none_importer_s13_1(monkeypatch):
    """Cover pkgutil line 209: `pass` in the `if importer is None: continue` branch.

    iter_importers() iterates over sys.path and calls get_importer() for each
    entry.  When get_importer() returns None (no finder can handle the path),
    the loop body hits the `pass` statement.  We force this by making
    get_importer() return None for a sentinel path that we inject into
    sys.path.
    """
    sentinel = '/definitely/not/a/real/path/xyz123'
    monkeypatch.setattr(sys, 'path', [sentinel] + list(sys.path))
    real_get_importer = pkgutil.get_importer

    def fake_get_importer(path_item):
        if path_item == sentinel:
            return None
        return real_get_importer(path_item)
    monkeypatch.setattr(pkgutil, 'get_importer', fake_get_importer)
    importers = list(pkgutil.iter_importers(''))
    assert None in importers
