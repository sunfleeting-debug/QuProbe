# === Segment 0 ===
import importlib
import importlib.machinery
import importlib.util
import os
import sys
import types
import warnings
import pytest
import pkgutil

def test_moduleinfo_fields_s0_1():
    info = pkgutil.ModuleInfo('finder', 'name', True)
    assert info.module_finder == 'finder'
    assert info.name == 'name'
    assert info.ispkg is True

def test_moduleinfo_is_namedtuple_s0_2():
    info = pkgutil.ModuleInfo('f', 'n', False)
    assert isinstance(info, tuple)
    assert len(info) == 3

def test_read_code_bad_magic_returns_none_s0_3():
    import io
    stream = io.BytesIO(b'\x00\x00\x00\x00' + b'\x00' * 12)
    assert pkgutil.read_code(stream) is None

def test_read_code_valid_magic_returns_object_s0_4():
    import io
    import marshal
    payload = marshal.dumps(42)
    stream = io.BytesIO(importlib.util.MAGIC_NUMBER + b'\x00' * 12 + payload)
    assert pkgutil.read_code(stream) == 42

def test_iter_modules_path_is_str_raises_s0_5():
    with pytest.raises(ValueError):
        list(pkgutil.iter_modules(path='some/path'))

def test_iter_modules_none_path_yields_something_s0_6():
    result = list(pkgutil.iter_modules())
    assert isinstance(result, list)
    for info in result:
        assert isinstance(info, pkgutil.ModuleInfo)

def test_iter_modules_with_prefix_s0_7(tmp_path):
    (tmp_path / 'mymod.py').write_text('x = 1\n')
    result = list(pkgutil.iter_modules([str(tmp_path)], prefix='pre.'))
    names = [info.name for info in result]
    assert 'pre.mymod' in names

def test_iter_modules_dedupes_across_importers_s0_8(tmp_path):
    (tmp_path / 'dupmod.py').write_text('x = 1\n')
    result = list(pkgutil.iter_modules([str(tmp_path), str(tmp_path)]))
    names = [info.name for info in result]
    assert names.count('dupmod') == 1

def test_iter_modules_skips_dunder_init_s0_9(tmp_path):
    pkg = tmp_path / 'apkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    result = list(pkgutil.iter_modules([str(tmp_path)]))
    names = [info.name for info in result]
    assert '__init__' not in names
    assert 'apkg' in names

def test_iter_file_finder_modules_none_path_s0_10():

    class FakeFinder:
        path = None
    assert list(pkgutil._iter_file_finder_modules(FakeFinder())) == []

def test_iter_file_finder_modules_non_dir_s0_11(tmp_path):

    class FakeFinder:
        path = str(tmp_path / 'does_not_exist')
    assert list(pkgutil._iter_file_finder_modules(FakeFinder())) == []

def test_iter_file_finder_modules_finds_module_and_package_s0_12(tmp_path):
    (tmp_path / 'plainmod.py').write_text('')
    pkg = tmp_path / 'pkgdir'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')

    class FakeFinder:
        path = str(tmp_path)
    result = dict(pkgutil._iter_file_finder_modules(FakeFinder()))
    assert result.get('plainmod') is False
    assert result.get('pkgdir') is True

def test_iter_file_finder_modules_ignores_non_package_dir_s0_13(tmp_path):
    d = tmp_path / 'notapkg'
    d.mkdir()
    (d / 'something.txt').write_text('')

    class FakeFinder:
        path = str(tmp_path)
    result = dict(pkgutil._iter_file_finder_modules(FakeFinder()))
    assert 'notapkg' not in result

def test_iter_file_finder_modules_prefix_s0_14(tmp_path):
    (tmp_path / 'prefmod.py').write_text('')

    class FakeFinder:
        path = str(tmp_path)
    result = dict(pkgutil._iter_file_finder_modules(FakeFinder(), prefix='p.'))
    assert 'p.prefmod' in result

def test_iter_importer_modules_no_iter_modules_returns_empty_s0_15():

    class NoIter:
        pass
    assert list(pkgutil.iter_importer_modules(NoIter())) == []

def test_iter_importer_modules_uses_iter_modules_s0_16():

    class WithIter:

        def iter_modules(self, prefix=''):
            yield (prefix + 'a', False)
            yield (prefix + 'b', True)
    result = list(pkgutil.iter_importer_modules(WithIter(), prefix='x.'))
    assert result == [('x.a', False), ('x.b', True)]

def test_get_importer_returns_none_for_bogus_path_s0_17():
    bogus = os.path.join(os.sep, 'definitely', 'not', 'a', 'real', 'path', 'xyz')
    importer = pkgutil.get_importer(bogus)
    assert importer is None

def test_get_importer_caches_result_s0_18(tmp_path):
    p = str(tmp_path)
    imp1 = pkgutil.get_importer(p)
    imp2 = pkgutil.get_importer(p)
    assert imp1 is imp2

def test_get_importer_accepts_bytes_s0_19(tmp_path):
    p = str(tmp_path)
    imp = pkgutil.get_importer(os.fsencode(p))
    assert imp is not None

def test_iter_importers_relative_name_raises_s0_20():
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers('.relative'))

def test_iter_importers_empty_yields_meta_path_and_path_s0_21():
    result = list(pkgutil.iter_importers(''))
    assert len(result) > 0

def test_iter_importers_dotted_name_uses_package_path_s0_22():
    result = list(pkgutil.iter_importers('os.path'))
    assert isinstance(result, list)

def test_iter_importers_dotted_name_no_path_returns_empty_s0_23():
    result = list(pkgutil.iter_importers('sys.something'))
    assert result == []

def test_find_loader_relative_raises_s0_24():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ImportError):
            pkgutil.find_loader('.relative')

def test_find_loader_returns_loader_for_os_s0_25():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.find_loader('os')
    assert loader is not None

def test_find_loader_returns_none_for_missing_s0_26():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.find_loader('this_module_does_not_exist_xyz')
    assert loader is None

def test_get_loader_with_module_object_s0_27():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.get_loader(os)
    assert loader is not None

def test_get_loader_with_none_in_sys_modules_s0_28():
    name = 'pkgutil_test_none_module'
    sys.modules[name] = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert pkgutil.get_loader(name) is None
    finally:
        del sys.modules[name]

def test_get_loader_module_without_spec_returns_none_s0_29():
    mod = types.ModuleType('pkgutil_test_nospec')
    mod.__spec__ = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader(mod) is None

def test_get_loader_with_string_name_s0_30():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.get_loader('os')
    assert loader is not None

def test_extend_path_non_list_returns_unchanged_s0_31():
    result = pkgutil.extend_path(('a', 'b'), 'pkg')
    assert result == ('a', 'b')

def test_extend_path_returns_copy_s0_32(tmp_path):
    original = [str(tmp_path)]
    result = pkgutil.extend_path(original, 'somepkg')
    assert result is not original

def test_extend_path_reads_pkg_file_s0_33(tmp_path):
    pkgfile = tmp_path / 'mypkg.pkg'
    extra = str(tmp_path / 'extra')
    pkgfile.write_text(extra + '\n')
    sys.path.insert(0, str(tmp_path))
    try:
        result = pkgutil.extend_path([str(tmp_path)], 'mypkg')
    finally:
        sys.path.remove(str(tmp_path))
    assert extra in result

def test_extend_path_pkg_file_skips_comments_and_blanks_s0_34(tmp_path):
    pkgfile = tmp_path / 'mypkg.pkg'
    extra = str(tmp_path / 'extra')
    pkgfile.write_text('# comment\n\n' + extra + '\n')
    sys.path.insert(0, str(tmp_path))
    try:
        result = pkgutil.extend_path([str(tmp_path)], 'mypkg')
    finally:
        sys.path.remove(str(tmp_path))
    assert extra in result
    assert '# comment' not in result

def test_extend_path_parent_package_missing_returns_copy_s0_35():
    result = pkgutil.extend_path(['/some/path'], 'nonexistent_parent_xyz.child')
    assert result == ['/some/path']

def test_get_data_missing_package_returns_none_s0_36():
    assert pkgutil.get_data('this_package_does_not_exist_xyz', 'res') is None

def test_get_data_existing_resource_s0_37():
    data = pkgutil.get_data('pkgutil', 'pkgutil.py')
    assert data is not None
    assert b'def' in data

def test_get_data_missing_resource_raises_or_returns_s0_38():
    try:
        result = pkgutil.get_data('pkgutil', 'no_such_resource_xyz.txt')
    except OSError:
        pass
    else:
        assert result is None or isinstance(result, bytes)

def test_resolve_name_invalid_format_raises_s0_39():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('123invalid')

def test_resolve_name_simple_module_s0_40():
    result = pkgutil.resolve_name('os')
    assert result is os

def test_resolve_name_module_attribute_s0_41():
    result = pkgutil.resolve_name('os.path')
    assert result is os.path

def test_resolve_name_colon_syntax_s0_42():
    result = pkgutil.resolve_name('os:path')
    assert result is os.path

def test_resolve_name_colon_with_object_s0_43():
    result = pkgutil.resolve_name('os.path:join')
    assert result is os.path.join

def test_resolve_name_colon_empty_object_s0_44():
    result = pkgutil.resolve_name('os:')
    assert result is os

def test_resolve_name_nested_attribute_s0_45():
    result = pkgutil.resolve_name('os.path.join')
    assert result is os.path.join

def test_resolve_name_invalid_colon_format_s0_46():
    with pytest.raises(ValueError):
        pkgutil.resolve_name(':bad')

def test_walk_packages_yields_moduleinfo_s0_47(tmp_path):
    (tmp_path / 'walkmod.py').write_text('x = 1\n')
    result = list(pkgutil.walk_packages([str(tmp_path)]))
    names = [info.name for info in result]
    assert 'walkmod' in names
    for info in result:
        assert isinstance(info, pkgutil.ModuleInfo)

def test_walk_packages_recurses_into_packages_s0_48(tmp_path):
    pkgname = 'walkpkg_unique_xyz'
    pkg = tmp_path / pkgname
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'sub.py').write_text('y = 2\n')
    sys.path.insert(0, str(tmp_path))
    try:
        result = list(pkgutil.walk_packages([str(tmp_path)]))
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop(pkgname, None)
        sys.modules.pop(pkgname + '.sub', None)
    names = [info.name for info in result]
    assert pkgname in names
    assert pkgname + '.sub' in names

def test_walk_packages_onerror_called_for_bad_package_s0_49(tmp_path):
    pkgname = 'badpkg_unique_xyz'
    pkg = tmp_path / pkgname
    pkg.mkdir()
    (pkg / '__init__.py').write_text('raise ImportError("boom")\n')
    sys.path.insert(0, str(tmp_path))
    try:
        errors = []
        list(pkgutil.walk_packages([str(tmp_path)], onerror=errors.append))
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop(pkgname, None)
    assert pkgname in errors

def test_walk_packages_prefix_s0_50(tmp_path):
    (tmp_path / 'prefwalk.py').write_text('')
    result = list(pkgutil.walk_packages([str(tmp_path)], prefix='p.'))
    names = [info.name for info in result]
    assert 'p.prefwalk' in names
