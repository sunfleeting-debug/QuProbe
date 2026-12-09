# === Segment 0 ===
import os
import sys
import types
import importlib
import importlib.util
import importlib.machinery
import warnings
import pytest
import pkgutil

def test_moduleinfo_is_namedtuple_s0_1_s0_1_s0_1_s0_1_s0_1():
    assert pkgutil.ModuleInfo._fields == ('module_finder', 'name', 'ispkg')

def test_moduleinfo_construction_s0_2_s0_2_s0_2_s0_2_s0_2():
    info = pkgutil.ModuleInfo('finder', 'name', True)
    assert info.module_finder == 'finder'
    assert info.name == 'name'
    assert info.ispkg is True

def test_read_code_returns_none_for_bad_magic_s0_3_s0_3_s0_3_s0_3_s0_3(tmp_path):
    p = tmp_path / 'bad.pyc'
    p.write_bytes(b'\x00\x00\x00\x00' + b'\x00' * 20)
    with open(p, 'rb') as f:
        assert pkgutil.read_code(f) is None

def test_read_code_roundtrip_s0_4_s0_4_s0_4_s0_4_s0_4(tmp_path):
    import marshal
    code = compile('x = 1', '<test>', 'exec')
    data = importlib.util.MAGIC_NUMBER + b'\x00' * 12 + marshal.dumps(code)
    p = tmp_path / 'good.pyc'
    p.write_bytes(data)
    with open(p, 'rb') as f:
        result = pkgutil.read_code(f)
    assert result is not None
    assert result.co_filename == '<test>'

def test_get_importer_returns_finder_for_directory_s0_5_s0_5_s0_5_s0_5_s0_5(tmp_path):
    finder = pkgutil.get_importer(str(tmp_path))
    assert finder is not None
    assert hasattr(finder, 'find_spec') or hasattr(finder, 'find_loader')

def test_get_importer_caches_result_s0_6_s0_6_s0_6_s0_6_s0_6(tmp_path):
    d = str(tmp_path)
    f1 = pkgutil.get_importer(d)
    f2 = pkgutil.get_importer(d)
    assert f1 is f2

def test_get_importer_returns_none_for_nonexistent_s0_7_s0_7_s0_7_s0_7_s0_7():
    result = pkgutil.get_importer('/nonexistent/path/xyz123')
    assert result is None

def test_iter_importers_relative_name_raises_s0_8_s0_8_s0_8_s0_8_s0_8():
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers('.relative'))

def test_iter_importers_top_level_yields_meta_path_and_path_s0_9_s0_9_s0_9_s0_9_s0_9():
    importers = list(pkgutil.iter_importers(''))
    assert len(importers) >= len(sys.meta_path)

def test_iter_importers_dotted_name_s0_10_s0_10_s0_10_s0_10_s0_10():
    importers = list(pkgutil.iter_importers('os.path'))
    assert importers == []

def test_iter_modules_string_path_raises_s0_11_s0_11_s0_11_s0_11_s0_11():
    with pytest.raises(ValueError):
        list(pkgutil.iter_modules('/some/path'))

def test_iter_modules_finds_modules_in_directory_s0_12_s0_12_s0_12_s0_12_s0_12(tmp_path):
    (tmp_path / 'mod_a.py').write_text('x = 1\n')
    (tmp_path / 'mod_b.py').write_text('y = 2\n')
    pkg = tmp_path / 'pkg_c'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    results = list(pkgutil.iter_modules([str(tmp_path)]))
    names = {info.name: info.ispkg for info in results}
    assert names.get('mod_a') is False
    assert names.get('mod_b') is False
    assert names.get('pkg_c') is True

def test_iter_modules_prefix_s0_13_s0_13_s0_13_s0_13_s0_13(tmp_path):
    (tmp_path / 'mod_x.py').write_text('')
    results = list(pkgutil.iter_modules([str(tmp_path)], prefix='pre.'))
    names = [info.name for info in results]
    assert 'pre.mod_x' in names

def test_iter_modules_deduplicates_s0_14_s0_14_s0_14_s0_14_s0_14(tmp_path):
    (tmp_path / 'dup.py').write_text('')
    results = list(pkgutil.iter_modules([str(tmp_path), str(tmp_path)]))
    names = [info.name for info in results]
    assert names.count('dup') == 1

def test_walk_packages_finds_nested_s0_15_s0_15_s0_15_s0_15_s0_15(tmp_path, monkeypatch):
    pkg = tmp_path / 'walkpkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'sub.py').write_text('')
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        results = list(pkgutil.walk_packages([str(tmp_path)]))
        names = [info.name for info in results]
        assert 'walkpkg' in names
        assert 'walkpkg.sub' in names
    finally:
        sys.modules.pop('walkpkg', None)
        sys.modules.pop('walkpkg.sub', None)

def test_walk_packages_onerror_called_s0_16_s0_16_s0_16_s0_16_s0_16(tmp_path, monkeypatch):
    pkg = tmp_path / 'badpkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text("raise ImportError('boom')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    errors = []
    try:
        list(pkgutil.walk_packages([str(tmp_path)], onerror=errors.append))
        assert 'badpkg' in errors
    finally:
        sys.modules.pop('badpkg', None)

def test_find_loader_relative_raises_s0_17_s0_17_s0_17_s0_17_s0_17():
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ImportError):
            pkgutil.find_loader('.relative')

def test_find_loader_returns_loader_for_os_s0_18_s0_18_s0_18_s0_18_s0_18():
    with pytest.warns(DeprecationWarning):
        loader = pkgutil.find_loader('os')
    assert loader is not None

def test_find_loader_returns_none_for_missing_s0_19_s0_19_s0_19_s0_19_s0_19():
    with pytest.warns(DeprecationWarning):
        loader = pkgutil.find_loader('this_module_does_not_exist_xyz')
    assert loader is None

def test_get_loader_with_module_object_s0_20_s0_20_s0_20_s0_20_s0_20():
    with pytest.warns(DeprecationWarning):
        loader = pkgutil.get_loader(os)
    assert loader is not None

def test_get_loader_with_name_s0_21_s0_21_s0_21_s0_21_s0_21():
    with pytest.warns(DeprecationWarning):
        loader = pkgutil.get_loader('os')
    assert loader is not None

def test_get_loader_none_in_sys_modules_s0_22_s0_22_s0_22_s0_22_s0_22(monkeypatch):
    monkeypatch.setitem(sys.modules, 'fake_none_mod', None)
    with pytest.warns(DeprecationWarning):
        assert pkgutil.get_loader('fake_none_mod') is None

def test_get_data_returns_none_for_missing_package_s0_23_s0_23_s0_23_s0_23_s0_23():
    assert pkgutil.get_data('nonexistent_pkg_xyz', 'file.txt') is None

def test_get_data_reads_resource_s0_24_s0_24_s0_24_s0_24_s0_24(tmp_path, monkeypatch):
    pkg = tmp_path / 'datapkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'resource.txt').write_text('hello')
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        data = pkgutil.get_data('datapkg', 'resource.txt')
        assert data == b'hello'
    finally:
        sys.modules.pop('datapkg', None)

def test_get_data_nested_resource_s0_25_s0_25_s0_25_s0_25_s0_25(tmp_path, monkeypatch):
    pkg = tmp_path / 'datapkg2'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    sub = pkg / 'sub'
    sub.mkdir()
    (sub / 'file.txt').write_text('nested')
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        data = pkgutil.get_data('datapkg2', 'sub/file.txt')
        assert data == b'nested'
    finally:
        sys.modules.pop('datapkg2', None)

def test_extend_path_non_list_returns_unchanged_s0_26_s0_26_s0_26_s0_26_s0_26():
    result = pkgutil.extend_path(('a', 'b'), 'name')
    assert result == ('a', 'b')

def test_extend_path_returns_copy_s0_27_s0_27_s0_27_s0_27_s0_27(tmp_path):
    original = [str(tmp_path)]
    result = pkgutil.extend_path(original, 'somepkg')
    assert result is not original
    assert str(tmp_path) in result

def test_extend_path_reads_pkg_file_s0_28_s0_28_s0_28_s0_28_s0_28(tmp_path, monkeypatch):
    extra = tmp_path / 'extra'
    extra.mkdir()
    (tmp_path / 'somepkg.pkg').write_text(str(extra) + '\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    result = pkgutil.extend_path([], 'somepkg')
    assert str(extra) in result

def test_extend_path_skips_comments_and_blanks_s0_29_s0_29_s0_29_s0_29_s0_29(tmp_path, monkeypatch):
    extra = tmp_path / 'extra'
    extra.mkdir()
    (tmp_path / 'somepkg.pkg').write_text('# comment\n\n' + str(extra) + '\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    result = pkgutil.extend_path([], 'somepkg')
    assert str(extra) in result
    assert '# comment' not in result

def test_resolve_name_simple_module_s0_30_s0_30_s0_30_s0_30_s0_30():
    assert pkgutil.resolve_name('os') is os

def test_resolve_name_attribute_s0_31_s0_31_s0_31_s0_31_s0_31():
    assert pkgutil.resolve_name('os.path') is os.path

def test_resolve_name_colon_syntax_s0_32_s0_32_s0_32_s0_32_s0_32():
    assert pkgutil.resolve_name('os:path') is os.path

def test_resolve_name_colon_with_object_s0_33_s0_33_s0_33_s0_33_s0_33():
    assert pkgutil.resolve_name('os.path:join') is os.path.join

def test_resolve_name_invalid_format_s0_34_s0_34_s0_34_s0_34_s0_34():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('123invalid')

def test_resolve_name_empty_colon_object_s0_35_s0_35_s0_35_s0_35_s0_35():
    assert pkgutil.resolve_name('os:') is os

def test_resolve_name_missing_attribute_s0_36_s0_36_s0_36_s0_36_s0_36():
    with pytest.raises(AttributeError):
        pkgutil.resolve_name('os:does_not_exist_xyz')

def test_iter_importer_modules_default_returns_empty_s0_37_s0_37_s0_37_s0_37_s0_37():

    class Dummy:
        pass
    result = list(pkgutil.iter_importer_modules(Dummy()))
    assert result == []

def test_iter_importer_modules_uses_iter_modules_s0_38_s0_38_s0_38_s0_38_s0_38():

    class Dummy:

        def iter_modules(self, prefix=''):
            yield (prefix + 'a', False)
            yield (prefix + 'b', True)
    result = list(pkgutil.iter_importer_modules(Dummy(), prefix='p.'))
    assert result == [('p.a', False), ('p.b', True)]

def test_iter_importer_modules_file_finder_s0_39_s0_39_s0_39_s0_39_s0_39(tmp_path):
    (tmp_path / 'm1.py').write_text('')
    finder = pkgutil.get_importer(str(tmp_path))
    result = list(pkgutil.iter_importer_modules(finder))
    names = [n for n, _ in result]
    assert 'm1' in names
import importlib
import importlib.machinery
import importlib.util
import os
import sys
import types
import warnings
import pytest
import pkgutil

def test_read_code_bad_magic_returns_none_s1_1_s0_40_s0_40_s0_40_s0_40():
    import io
    stream = io.BytesIO(b'\x00\x00\x00\x00' + b'\x00' * 20)
    assert pkgutil.read_code(stream) is None

def test_read_code_empty_stream_returns_none_s1_2_s0_41_s0_41_s0_41_s0_41():
    import io
    assert pkgutil.read_code(io.BytesIO(b'')) is None

def test_iter_modules_string_path_raises_value_error_s1_3_s0_42_s0_42_s0_42_s0_42():
    with pytest.raises(ValueError):
        list(pkgutil.iter_modules('some/path'))

def test_iter_modules_empty_list_yields_nothing_s1_4_s0_43_s0_43_s0_43_s0_43():
    assert list(pkgutil.iter_modules([])) == []

def test_iter_modules_prefix_applied_s1_5_s0_44_s0_44_s0_44_s0_44(tmp_path):
    (tmp_path / 'mymod.py').write_text('x = 1\n')
    results = list(pkgutil.iter_modules([str(tmp_path)], prefix='pre.'))
    names = [r.name for r in results]
    assert 'pre.mymod' in names

def test_iter_modules_deduplicates_across_importers_s1_6_s0_45_s0_45_s0_45_s0_45(tmp_path):
    (tmp_path / 'dupmod.py').write_text('x = 1\n')
    results = list(pkgutil.iter_modules([str(tmp_path), str(tmp_path)]))
    names = [r.name for r in results]
    assert names.count('dupmod') == 1

def test_iter_modules_skips_init_and_dotted_s1_7_s0_46_s0_46_s0_46_s0_46(tmp_path):
    (tmp_path / '__init__.py').write_text('')
    (tmp_path / 'a.b.py').write_text('')
    (tmp_path / 'good.py').write_text('')
    names = [r.name for r in pkgutil.iter_modules([str(tmp_path)])]
    assert 'good' in names
    assert '__init__' not in names
    assert 'a.b' not in names

def test_iter_modules_package_detection_s1_8_s0_47_s0_47_s0_47_s0_47(tmp_path):
    pkg = tmp_path / 'mypkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    results = {r.name: r.ispkg for r in pkgutil.iter_modules([str(tmp_path)])}
    assert results.get('mypkg') is True

def test_iter_modules_dir_without_init_not_package_s1_9_s0_48_s0_48_s0_48_s0_48(tmp_path):
    d = tmp_path / 'notapkg'
    d.mkdir()
    (d / 'file.txt').write_text('hi')
    names = [r.name for r in pkgutil.iter_modules([str(tmp_path)])]
    assert 'notapkg' not in names

def test_iter_file_finder_modules_none_path_s1_10_s0_49_s0_49_s0_49_s0_49():

    class FakeFinder:
        path = None
    assert list(pkgutil._iter_file_finder_modules(FakeFinder())) == []

def test_iter_file_finder_modules_nonexistent_dir_s1_11_s0_50_s0_50_s0_50_s0_50():

    class FakeFinder:
        path = '/definitely/does/not/exist/xyz123'
    assert list(pkgutil._iter_file_finder_modules(FakeFinder())) == []

def test_iter_file_finder_modules_oserror_on_listdir_s1_12_s0_51_s0_51_s0_51_s0_51(monkeypatch, tmp_path):

    class FakeFinder:
        path = str(tmp_path)

    def boom(_):
        raise OSError('nope')
    monkeypatch.setattr(os, 'listdir', boom)
    assert list(pkgutil._iter_file_finder_modules(FakeFinder())) == []

def test_get_importer_returns_none_for_unknown_s1_13_s0_52_s0_52_s0_52_s0_52(monkeypatch):
    monkeypatch.setattr(sys, 'path_hooks', [])
    monkeypatch.setattr(sys, 'path_importer_cache', {})
    assert pkgutil.get_importer('/some/weird/path') is None

def test_get_importer_caches_result_s1_14_s0_53_s0_53_s0_53_s0_53(monkeypatch):
    sentinel = object()
    calls = []

    def hook(path):
        calls.append(path)
        return sentinel
    monkeypatch.setattr(sys, 'path_hooks', [hook])
    monkeypatch.setattr(sys, 'path_importer_cache', {})
    a = pkgutil.get_importer('/cache/test')
    b = pkgutil.get_importer('/cache/test')
    assert a is sentinel
    assert b is sentinel
    assert calls == ['/cache/test']

def test_get_importer_skips_importerror_hooks_s1_15_s0_54_s0_54_s0_54_s0_54(monkeypatch):
    sentinel = object()

    def bad_hook(path):
        raise ImportError('nope')

    def good_hook(path):
        return sentinel
    monkeypatch.setattr(sys, 'path_hooks', [bad_hook, good_hook])
    monkeypatch.setattr(sys, 'path_importer_cache', {})
    assert pkgutil.get_importer('/x/y') is sentinel

def test_iter_importers_relative_name_raises_s1_16_s0_55_s0_55_s0_55_s0_55():
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers('.relative'))

def test_iter_importers_dotted_no_path_returns_empty_s1_17_s0_56_s0_56_s0_56_s0_56(monkeypatch):
    fake_mod = types.ModuleType('fakepkg')
    monkeypatch.setitem(sys.modules, 'fakepkg', fake_mod)
    assert list(pkgutil.iter_importers('fakepkg.sub')) == []

def test_iter_importers_plain_name_yields_meta_path_s1_18_s0_57_s0_57_s0_57_s0_57(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(sys, 'meta_path', [sentinel])
    monkeypatch.setattr(sys, 'path', [])
    result = list(pkgutil.iter_importers(''))
    assert sentinel in result

def test_find_loader_relative_raises_s1_19_s0_58_s0_58_s0_58_s0_58():
    with pytest.raises(ImportError):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pkgutil.find_loader('.rel')

def test_find_loader_nonexistent_returns_none_s1_20_s0_59_s0_59_s0_59_s0_59():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.find_loader('this_module_does_not_exist_xyz') is None

def test_find_loader_wraps_exception_s1_21_s0_60_s0_60_s0_60_s0_60(monkeypatch):

    def boom(name):
        raise ValueError('bad')
    monkeypatch.setattr(importlib.util, 'find_spec', boom)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ImportError):
            pkgutil.find_loader('anything')

def test_get_loader_none_in_sys_modules_s1_22_s0_61_s0_61_s0_61_s0_61():
    sys.modules['_pkgutil_none_mod'] = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert pkgutil.get_loader('_pkgutil_none_mod') is None
    finally:
        del sys.modules['_pkgutil_none_mod']

def test_get_loader_module_without_spec_returns_none_s1_23_s0_62_s0_62_s0_62_s0_62():
    mod = types.ModuleType('_pkgutil_nospec')
    mod.__spec__ = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader(mod) is None

def test_get_loader_module_with_loader_s1_24_s0_63_s0_63_s0_63_s0_63():
    mod = types.ModuleType('_pkgutil_withloader')
    sentinel = object()
    mod.__loader__ = sentinel
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader(mod) is sentinel

def test_extend_path_non_list_returns_unchanged_s1_25_s0_64_s0_64_s0_64_s0_64():
    tup = ('a', 'b')
    assert pkgutil.extend_path(tup, 'pkg') is tup

def test_extend_path_missing_parent_returns_copy_s1_26_s0_65_s0_65_s0_65_s0_65(monkeypatch):
    monkeypatch.delitem(sys.modules, 'no_such_parent_xyz', raising=False)
    path = ['/a']
    result = pkgutil.extend_path(path, 'no_such_parent_xyz.child')
    assert result == ['/a']
    assert result is not path

def test_extend_path_pkg_file_s1_27_s0_66_s0_66_s0_66_s0_66(monkeypatch, tmp_path):
    pkgfile = tmp_path / 'mypkg.pkg'
    pkgfile.write_text('# comment\n\n/extra/path\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    monkeypatch.setattr(sys, 'path_importer_cache', {})
    result = pkgutil.extend_path([], 'mypkg')
    assert '/extra/path' in result

def test_extend_path_pkg_file_unreadable_s1_28_s0_67_s0_67_s0_67_s0_67(monkeypatch, tmp_path):
    pkgfile = tmp_path / 'mypkg.pkg'
    pkgfile.write_text('/x\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    monkeypatch.setattr(sys, 'path_importer_cache', {})
    real_open = open

    def fake_open(path, *a, **kw):
        if str(path).endswith('mypkg.pkg'):
            raise OSError('denied')
        return real_open(path, *a, **kw)
    monkeypatch.setattr('builtins.open', fake_open)
    result = pkgutil.extend_path([], 'mypkg')
    assert '/x' not in result

def test_extend_path_skips_non_str_dirs_s1_29_s0_68_s0_68_s0_68_s0_68(monkeypatch):
    monkeypatch.setattr(sys, 'path', [123, None])
    monkeypatch.setattr(sys, 'path_importer_cache', {})
    result = pkgutil.extend_path([], 'mypkg')
    assert result == []

def test_get_data_missing_package_returns_none_s1_30_s0_69_s0_69_s0_69_s0_69():
    assert pkgutil.get_data('no_such_package_xyz', 'res.txt') is None

def test_get_data_loader_without_get_data_s1_31_s0_70_s0_70_s0_70_s0_70(monkeypatch):

    class FakeSpec:
        loader = object()
    monkeypatch.setattr(importlib.util, 'find_spec', lambda n: FakeSpec())
    assert pkgutil.get_data('whatever', 'res.txt') is None

def test_get_data_loader_none_s1_32_s0_71_s0_71_s0_71_s0_71(monkeypatch):

    class FakeSpec:
        loader = None
    monkeypatch.setattr(importlib.util, 'find_spec', lambda n: FakeSpec())
    assert pkgutil.get_data('whatever', 'res.txt') is None

def test_resolve_name_invalid_format_raises_s1_33_s0_72_s0_72_s0_72_s0_72():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('123bad')

def test_resolve_name_empty_raises_s1_34_s0_73_s0_73_s0_73_s0_73():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('')

def test_resolve_name_colon_only_module_s1_35_s0_74_s0_74_s0_74_s0_74():
    result = pkgutil.resolve_name('os:')
    assert result is os

def test_resolve_name_colon_with_object_s1_36_s0_75_s0_75_s0_75_s0_75():
    result = pkgutil.resolve_name('os:path')
    assert result is os.path

def test_resolve_name_dotted_module_s1_37_s0_76_s0_76_s0_76_s0_76():
    result = pkgutil.resolve_name('os.path')
    assert result is os.path

def test_resolve_name_attribute_after_module_s1_38_s0_77_s0_77_s0_77_s0_77():
    result = pkgutil.resolve_name('os.path.join')
    assert result is os.path.join

def test_resolve_name_missing_attribute_raises_s1_39_s0_78_s0_78_s0_78_s0_78():
    with pytest.raises(AttributeError):
        pkgutil.resolve_name('os:definitely_not_here_xyz')

def test_resolve_name_missing_module_raises_s1_40_s0_79_s0_79_s0_79_s0_79():
    with pytest.raises(ImportError):
        pkgutil.resolve_name('no_such_module_xyz123')

def test_walk_packages_onerror_called_s1_41_s0_80_s0_80_s0_80_s0_80(monkeypatch, tmp_path):
    pkg = tmp_path / 'badpkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text("raise ImportError('boom')\n")
    errors = []

    def onerror(name):
        errors.append(name)
    monkeypatch.delitem(sys.modules, 'badpkg', raising=False)
    monkeypatch.setattr(sys, 'path', [str(tmp_path)] + list(sys.path))
    list(pkgutil.walk_packages([str(tmp_path)], onerror=onerror))
    assert 'badpkg' in errors

def test_walk_packages_reraises_without_onerror_s1_42_s0_81_s0_81_s0_81_s0_81(monkeypatch, tmp_path):
    pkg = tmp_path / 'raisepkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text("raise RuntimeError('kaboom')\n")
    monkeypatch.delitem(sys.modules, 'raisepkg', raising=False)
    monkeypatch.setattr(sys, 'path', [str(tmp_path)] + list(sys.path))
    with pytest.raises(RuntimeError):
        list(pkgutil.walk_packages([str(tmp_path)]))

def test_walk_packages_empty_path_s1_43_s0_82_s0_82_s0_82_s0_82():
    assert list(pkgutil.walk_packages([])) == []

def test_iter_importer_modules_default_no_iter_modules_s1_44_s0_83_s0_83_s0_83_s0_83():

    class NoIter:
        pass
    assert list(pkgutil.iter_importer_modules(NoIter())) == []

def test_iter_importer_modules_uses_iter_modules_s1_45_s0_84_s0_84_s0_84_s0_84():

    class WithIter:

        def iter_modules(self, prefix=''):
            yield (prefix + 'x', False)
    assert list(pkgutil.iter_importer_modules(WithIter(), 'p.')) == [('p.x', False)]
import pkgutil
import os

def test_resolve_name_nested_attribute_order_s1_1_s0_85_s0_85_s0_85():
    result = pkgutil.resolve_name('os:path.join')
    assert result is os.path.join
import sys
import pkgutil

def test_iter_importers_skips_none_path_item_s1_1_s0_86_s0_86(monkeypatch):
    monkeypatch.setattr(sys, 'path', [None] + list(sys.path))
    calls = []
    sentinel = object()

    def fake_get_importer(item):
        calls.append(item)
        return sentinel
    monkeypatch.setattr(pkgutil, 'get_importer', fake_get_importer)
    results = list(pkgutil.iter_importers(''))
    assert None in calls
    assert sentinel in results
import sys
import types
import pkgutil

def test_get_loader_module_with_spec_but_no_loader_s1_1_s0_87(monkeypatch):
    module = types.ModuleType('fake_mod_with_spec')
    module.__loader__ = None
    module.__spec__ = object()
    monkeypatch.delitem(sys.modules, 'fake_mod_with_spec', raising=False)
    called = []

    def fake_find_loader(fullname):
        called.append(fullname)
        return 'sentinel_loader'
    monkeypatch.setattr(pkgutil, 'find_loader', fake_find_loader)
    result = pkgutil.get_loader(module)
    assert result == 'sentinel_loader'
    assert called == ['fake_mod_with_spec']

# === Segment 1 ===
import sys
import pkgutil

def test_get_importer_uses_setdefault_not_overwrite_s1_1(monkeypatch):
    path_item = '/some/fake/path/for/setdefault/test'
    path_item = pkgutil.os.fsdecode(path_item)
    monkeypatch.delitem(sys.path_importer_cache, path_item, raising=False)
    sentinel_existing = object()
    sentinel_new = object()

    def hook(item):
        sys.path_importer_cache[item] = sentinel_existing
        return sentinel_new
    monkeypatch.setattr(sys, 'path_hooks', [hook])
    result = pkgutil.get_importer(path_item)
    assert result is sentinel_new
    assert sys.path_importer_cache[path_item] is sentinel_existing
    sys.path_importer_cache.pop(path_item, None)
