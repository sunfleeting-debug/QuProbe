# === Segment 0 ===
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

def _make_code_bytes(code_obj):
    """Build a valid .pyc-style header + marshalled code object."""
    header = importlib.util.MAGIC_NUMBER + b'\x00' * 12
    return header + marshal.dumps(code_obj)

class FakeImporter:
    """Importer with an iter_modules method."""

    def __init__(self, modules):
        self._modules = modules
        self.calls = []

    def iter_modules(self, prefix=''):
        self.calls.append(prefix)
        for name, ispkg in self._modules:
            yield (prefix + name, ispkg)

class DummyFinder:
    """A finder exposing find_spec returning a spec with portions."""

    def __init__(self, portions):
        self._portions = portions

    def find_spec(self, name, path=None, target=None):

        class Spec:
            submodule_search_locations = self._portions
        return Spec()

def test_module_info_fields_and_defaults_s0_1():
    mi = pkgutil.ModuleInfo('finder', 'name', True)
    assert mi.module_finder == 'finder'
    assert mi.name == 'name'
    assert mi.ispkg is True
    assert mi._fields == ('module_finder', 'name', 'ispkg')
    assert tuple(mi) == ('finder', 'name', True)
    assert mi[1] == 'name'

def test_module_info_docstring_present_s0_2():
    assert isinstance(pkgutil.ModuleInfo.__doc__, str)
    assert pkgutil.ModuleInfo.__doc__

def test_read_code_magic_mismatch_returns_none_s0_3():
    f = io.BytesIO(b'XXXX' + b'\x00' * 100)
    assert pkgutil.read_code(f) is None
    assert f.tell() == 4

def test_read_code_valid_magic_roundtrip_s0_4():
    code = compile('x = 1', '<test>', 'exec')
    f = io.BytesIO(_make_code_bytes(code))
    result = pkgutil.read_code(f)
    assert isinstance(result, types.CodeType)
    assert result.co_name == code.co_name
    assert f.tell() >= 16

def test_read_code_short_stream_returns_none_s0_5():
    f = io.BytesIO(b'\x00\x01')
    assert pkgutil.read_code(f) is None

def test_iter_modules_str_path_raises_value_error_s0_6():
    with pytest.raises(ValueError):
        list(pkgutil.iter_modules('/some/path'))

def test_iter_modules_none_path_uses_iter_importers_s0_7(monkeypatch):
    fake = FakeImporter([('alpha', False), ('beta', True)])

    def fake_iter_importers(fullname=''):
        yield fake
    monkeypatch.setattr(pkgutil, 'iter_importers', fake_iter_importers)
    result = list(pkgutil.iter_modules(None))
    assert [(m.name, m.ispkg) for m in result] == [('alpha', False), ('beta', True)]
    assert all((isinstance(m, pkgutil.ModuleInfo) for m in result))

def test_iter_modules_dedup_first_wins_s0_8(monkeypatch):
    imp1 = FakeImporter([('dup', False), ('only1', False)])
    imp2 = FakeImporter([('dup', True), ('only2', True)])

    def fake_get_importer(path):
        return {'p1': imp1, 'p2': imp2}[path]
    monkeypatch.setattr(pkgutil, 'get_importer', fake_get_importer)
    result = list(pkgutil.iter_modules(['p1', 'p2']))
    names = [(m.name, m.ispkg) for m in result]
    assert names == [('dup', False), ('only1', False), ('only2', True)]

def test_iter_modules_prefix_passed_through_s0_9(monkeypatch):
    imp = FakeImporter([('mod', False)])

    def fake_get_importer(path):
        return imp
    monkeypatch.setattr(pkgutil, 'get_importer', fake_get_importer)
    result = list(pkgutil.iter_modules(['p'], prefix='pre.'))
    assert result[0].name == 'pre.mod'
    assert imp.calls == ['pre.']

def test_iter_importer_modules_default_no_attr_s0_10():

    class NoIter:
        pass
    assert list(pkgutil.iter_importer_modules(NoIter())) == []

def test_iter_importer_modules_default_with_attr_s0_11():
    imp = FakeImporter([('a', False)])
    result = list(pkgutil.iter_importer_modules(imp, 'p.'))
    assert result == [('p.a', False)]

def test_iter_file_finder_modules_none_path_s0_12():

    class Imp:
        path = None
    assert list(pkgutil._iter_file_finder_modules(Imp())) == []

def test_iter_file_finder_modules_not_a_dir_s0_13(tmp_path):

    class Imp:
        path = str(tmp_path / 'does_not_exist')
    assert list(pkgutil._iter_file_finder_modules(Imp())) == []

def test_iter_file_finder_modules_listdir_oserror_s0_14(monkeypatch, tmp_path):

    class Imp:
        path = str(tmp_path)

    def boom(path):
        raise OSError('nope')
    monkeypatch.setattr(os, 'listdir', boom)
    assert list(pkgutil._iter_file_finder_modules(Imp())) == []

def test_iter_file_finder_modules_basic_s0_15(tmp_path):
    (tmp_path / 'plainmod.py').write_text('x = 1\n')
    pkgdir = tmp_path / 'mypkg'
    pkgdir.mkdir()
    (pkgdir / '__init__.py').write_text('')
    (tmp_path / 'notpkg').mkdir()
    (tmp_path / 'notpkg' / 'file.py').write_text('')
    (tmp_path / 'weird.name.py').write_text('')

    class Imp:
        path = str(tmp_path)
    result = dict(pkgutil._iter_file_finder_modules(Imp()))
    assert result.get('plainmod') is False
    assert result.get('mypkg') is True
    assert 'notpkg' not in result
    assert 'weird.name' not in result
    assert '__init__' not in result

def test_iter_file_finder_modules_prefix_s0_16(tmp_path):
    (tmp_path / 'mod.py').write_text('')

    class Imp:
        path = str(tmp_path)
    result = list(pkgutil._iter_file_finder_modules(Imp(), 'pre.'))
    assert ('pre.mod', False) in result

def test_iter_file_finder_modules_pkg_sorted_before_module_s0_17(tmp_path):
    (tmp_path / 'foo.py').write_text('')
    pkgdir = tmp_path / 'foo'
    pkgdir.mkdir()
    (pkgdir / '__init__.py').write_text('')

    class Imp:
        path = str(tmp_path)
    result = list(pkgutil._iter_file_finder_modules(Imp()))
    foo_entries = [r for r in result if r[0] == 'foo']
    assert foo_entries == [('foo', True)]
zipimport = pytest.importorskip('zipimport')

def test_iter_zipimport_modules_s0_18(monkeypatch):

    class FakeZipImporter:
        archive = 'fake.zip'
        prefix = ''
    sep = os.sep
    fake_cache = ['pkg' + sep + '__init__.py', 'pkg' + sep + 'sub.py', 'topmod.py', 'other' + sep + '__init__.py', 'other' + sep + 'deep' + sep + 'nested.py']
    monkeypatch.setitem(zipimport._zip_directory_cache, 'fake.zip', fake_cache)
    result = list(pkgutil.iter_zipimport_modules(FakeZipImporter()))
    names = {n: p for n, p in result}
    assert names.get('pkg') is True
    assert names.get('topmod') is False
    assert names.get('other') is True
    assert 'sub' not in names

def test_iter_zipimport_modules_prefix_filter_s0_19(monkeypatch):

    class FakeZipImporter:
        archive = 'fake.zip'
        prefix = 'sub' + os.sep
    sep = os.sep
    fake_cache = ['sub' + sep + '__init__.py', 'sub' + sep + 'mod.py', 'other' + sep + 'mod.py']
    monkeypatch.setitem(zipimport._zip_directory_cache, 'fake.zip', fake_cache)
    result = list(pkgutil.iter_zipimport_modules(FakeZipImporter()))
    names = {n for n, _ in result}
    assert 'mod' in names
    assert 'other' not in names

def test_iter_zipimport_modules_dedup_s0_20(monkeypatch):

    class FakeZipImporter:
        archive = 'fake.zip'
        prefix = ''
    sep = os.sep
    fake_cache = ['pkg' + sep + '__init__.py', 'pkg' + sep + '__init__.py', 'mod.py', 'mod.py']
    monkeypatch.setitem(zipimport._zip_directory_cache, 'fake.zip', fake_cache)
    result = list(pkgutil.iter_zipimport_modules(FakeZipImporter()))
    assert len(result) == len(set(result))

def test_get_importer_cache_hit_s0_21(monkeypatch):
    sentinel = object()
    monkeypatch.setitem(sys.path_importer_cache, 'mykey', sentinel)
    assert pkgutil.get_importer('mykey') is sentinel

def test_get_importer_cache_miss_hook_success_s0_22(monkeypatch):
    sys.path_importer_cache.pop('hookpath', None)
    created = object()

    def hook(path):
        assert path == 'hookpath'
        return created
    monkeypatch.setattr(sys, 'path_hooks', [hook])
    result = pkgutil.get_importer('hookpath')
    assert result is created
    assert sys.path_importer_cache['hookpath'] is created

def test_get_importer_all_hooks_fail_s0_23(monkeypatch):
    sys.path_importer_cache.pop('failpath', None)

    def hook1(path):
        raise ImportError('no')

    def hook2(path):
        raise ImportError('no')
    monkeypatch.setattr(sys, 'path_hooks', [hook1, hook2])
    result = pkgutil.get_importer('failpath')
    assert result is None

def test_get_importer_skips_import_error_then_succeeds_s0_24(monkeypatch):
    sys.path_importer_cache.pop('mixedpath', None)
    created = object()

    def hook1(path):
        raise ImportError('skip me')

    def hook2(path):
        return created
    monkeypatch.setattr(sys, 'path_hooks', [hook1, hook2])
    assert pkgutil.get_importer('mixedpath') is created

def test_get_importer_fsdecode_pathlike_s0_25(monkeypatch, tmp_path):
    sys.path_importer_cache.pop(str(tmp_path), None)
    result = pkgutil.get_importer(tmp_path)
    assert str(tmp_path) in sys.path_importer_cache or result is None

def test_iter_importers_relative_name_raises_s0_26():
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers('.relative'))

def test_iter_importers_plain_name_yields_meta_path_and_path_s0_27(monkeypatch):
    monkeypatch.setattr(sys, 'meta_path', ['meta1', 'meta2'])
    monkeypatch.setattr(sys, 'path', ['p1', 'p2'])

    def fake_get_importer(item):
        return 'imp:' + item
    monkeypatch.setattr(pkgutil, 'get_importer', fake_get_importer)
    result = list(pkgutil.iter_importers(''))
    assert result[:2] == ['meta1', 'meta2']
    assert 'imp:p1' in result
    assert 'imp:p2' in result

def test_iter_importers_dotted_uses_parent_path_s0_28(monkeypatch):
    fake_pkg = types.ModuleType('fakepkg')
    fake_pkg.__path__ = ['pp1']
    monkeypatch.setitem(sys.modules, 'fakepkg', fake_pkg)

    def fake_import_module(name):
        assert name == 'fakepkg'
        return fake_pkg
    monkeypatch.setattr(importlib, 'import_module', fake_import_module)

    def fake_get_importer(item):
        return 'imp:' + item
    monkeypatch.setattr(pkgutil, 'get_importer', fake_get_importer)
    result = list(pkgutil.iter_importers('fakepkg.sub'))
    assert result == ['imp:pp1']

def test_iter_importers_dotted_no_path_returns_empty_s0_29(monkeypatch):
    fake_pkg = types.ModuleType('nopathpkg')
    monkeypatch.setitem(sys.modules, 'nopathpkg', fake_pkg)

    def fake_import_module(name):
        return fake_pkg
    monkeypatch.setattr(importlib, 'import_module', fake_import_module)
    result = list(pkgutil.iter_importers('nopathpkg.sub'))
    assert result == []

def test_find_loader_relative_raises_s0_30():
    with pytest.raises(ImportError):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pkgutil.find_loader('.relative')

def test_find_loader_existing_module_s0_31():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.find_loader('pkgutil')
    assert loader is not None

def test_find_loader_nonexistent_returns_none_s0_32():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.find_loader('this_module_definitely_does_not_exist_xyz')
    assert loader is None

def test_get_loader_from_module_object_s0_33():
    mod = sys.modules['pkgutil']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.get_loader(mod)
    assert loader is not None

def test_get_loader_none_module_in_sys_modules_s0_34(monkeypatch):
    monkeypatch.setitem(sys.modules, 'none_mod', None)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader('none_mod') is None

def test_get_loader_module_without_spec_or_loader_s0_35(monkeypatch):
    mod = types.ModuleType('bare_mod')
    if hasattr(mod, '__loader__'):
        del mod.__loader__
    mod.__spec__ = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader(mod) is None

def test_extend_path_non_list_returned_unchanged_s0_36():
    result = pkgutil.extend_path('not a list', 'pkg')
    assert result == 'not a list'

def test_extend_path_basic_list_copy_s0_37(monkeypatch):
    monkeypatch.setattr(sys, 'path', [])
    original = ['a', 'b']
    result = pkgutil.extend_path(original, 'mypkg')
    assert result == ['a', 'b']
    assert result is not original

def test_extend_path_with_parent_package_s0_38(monkeypatch):
    parent = types.ModuleType('parent')
    parent.__path__ = []
    monkeypatch.setitem(sys.modules, 'parent', parent)

    def fake_get_importer(d):
        return None
    monkeypatch.setattr(pkgutil, 'get_importer', fake_get_importer)
    result = pkgutil.extend_path(['orig'], 'parent.child')
    assert result == ['orig']

def test_extend_path_parent_missing_returns_copy_s0_39(monkeypatch):
    sys.modules.pop('missingparent', None)
    result = pkgutil.extend_path(['orig'], 'missingparent.child')
    assert result == ['orig']

def test_extend_path_finder_with_find_spec_s0_40(monkeypatch, tmp_path):
    finder = DummyFinder(['/extra/portion'])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: finder)
    monkeypatch.setattr(sys, 'path', ['/some/dir'])
    result = pkgutil.extend_path(['orig'], 'mypkg')
    assert '/extra/portion' in result

def test_extend_path_finder_with_find_loader_s0_41(monkeypatch):

    class LoaderFinder:

        def find_loader(self, name):
            return (None, ['/from/loader'])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: LoaderFinder())
    monkeypatch.setattr(sys, 'path', ['/dir'])
    result = pkgutil.extend_path(['orig'], 'mypkg')
    assert '/from/loader' in result

def test_extend_path_pkg_file_s0_42(monkeypatch, tmp_path):
    pkgfile = tmp_path / 'mypkg.pkg'
    pkgfile.write_text('# comment\n/added/path\n\n/another\n')
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: None)
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    result = pkgutil.extend_path(['orig'], 'mypkg')
    assert '/added/path' in result
    assert '/another' in result
    assert '# comment' not in result

def test_extend_path_pkg_file_open_error_s0_43(monkeypatch, tmp_path):
    pkgfile = tmp_path / 'mypkg.pkg'
    pkgfile.write_text('/added\n')
    real_open = open

    def fake_open(path, *args, **kwargs):
        if str(path) == str(pkgfile):
            raise OSError('cannot open')
        return real_open(path, *args, **kwargs)
    monkeypatch.setattr('builtins.open', fake_open)
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: None)
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    result = pkgutil.extend_path(['orig'], 'mypkg')
    assert '/added' not in result

def test_extend_path_skips_non_str_dirs_s0_44(monkeypatch):
    monkeypatch.setattr(sys, 'path', [b'/bytes', '/strdir'])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: None)
    result = pkgutil.extend_path([], 'mypkg')
    assert result == []

def test_get_data_nonexistent_package_s0_45():
    assert pkgutil.get_data('nonexistent_pkg_xyz', 'res.txt') is None

def test_get_data_no_loader_s0_46(monkeypatch):
    spec = types.SimpleNamespace(loader=None)
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: spec)
    assert pkgutil.get_data('somepkg', 'res.txt') is None

def test_get_data_loader_without_get_data_s0_47(monkeypatch):

    class Loader:
        pass
    spec = types.SimpleNamespace(loader=Loader())
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: spec)
    assert pkgutil.get_data('somepkg', 'res.txt') is None

def test_get_data_module_without_file_s0_48(monkeypatch):

    class Loader:

        def get_data(self, path):
            return b'data'
    spec = types.SimpleNamespace(loader=Loader())
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: spec)
    mod = types.ModuleType('nofilemod')
    monkeypatch.setitem(sys.modules, 'nofilemod', mod)
    assert pkgutil.get_data('nofilemod', 'res.txt') is None

def test_get_data_success_s0_49(monkeypatch):
    captured = {}

    class Loader:

        def get_data(self, path):
            captured['path'] = path
            return b'hello'
    spec = types.SimpleNamespace(loader=Loader())
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: spec)
    mod = types.ModuleType('withfilemod')
    mod.__file__ = os.path.join(os.sep, 'base', 'withfilemod.py')
    monkeypatch.setitem(sys.modules, 'withfilemod', mod)
    result = pkgutil.get_data('withfilemod', 'sub/res.txt')
    assert result == b'hello'
    assert captured['path'] == os.path.join(os.sep, 'base', 'sub', 'res.txt')

def test_resolve_name_invalid_format_s0_50():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('123bad')

def test_resolve_name_empty_s0_51():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('')

def test_resolve_name_plain_module_s0_52():
    result = pkgutil.resolve_name('pkgutil')
    assert result is pkgutil

def test_resolve_name_attr_access_s0_53():
    result = pkgutil.resolve_name('pkgutil.ModuleInfo')
    assert result is pkgutil.ModuleInfo

def test_resolve_name_colon_syntax_s0_54():
    result = pkgutil.resolve_name('pkgutil:ModuleInfo')
    assert result is pkgutil.ModuleInfo

def test_resolve_name_colon_module_only_s0_55():
    result = pkgutil.resolve_name('pkgutil:')
    assert result is pkgutil

def test_resolve_name_colon_nested_attr_s0_56():
    result = pkgutil.resolve_name('pkgutil:ModuleInfo._fields')
    assert result == pkgutil.ModuleInfo._fields

def test_resolve_name_dotted_attr_fallback_s0_57():
    result = pkgutil.resolve_name('pkgutil.ModuleInfo._fields')
    assert result == pkgutil.ModuleInfo._fields

def test_resolve_name_regex_cached_s0_58():
    pkgutil.resolve_name('pkgutil')
    first = pkgutil._NAME_PATTERN
    pkgutil.resolve_name('pkgutil')
    assert pkgutil._NAME_PATTERN is first

def test_walk_packages_basic_s0_59(monkeypatch):
    imp = FakeImporter([('mod_a', False), ('mod_b', False)])

    def fake_iter_modules(path=None, prefix=''):
        yield pkgutil.ModuleInfo(imp, prefix + 'mod_a', False)
        yield pkgutil.ModuleInfo(imp, prefix + 'mod_b', False)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    result = list(pkgutil.walk_packages())
    assert [m.name for m in result] == ['mod_a', 'mod_b']

def test_walk_packages_recursion_s0_60(monkeypatch):
    pkg = types.ModuleType('walkpkg')
    pkg.__path__ = ['/fake/walkpkg']
    monkeypatch.setitem(sys.modules, 'walkpkg', pkg)
    sub = types.ModuleType('walkpkg.sub')
    sub.__path__ = []
    monkeypatch.setitem(sys.modules, 'walkpkg.sub', sub)
    calls = []

    def fake_iter_modules(path=None, prefix=''):
        calls.append((path, prefix))
        if prefix == '':
            yield pkgutil.ModuleInfo('finder', 'walkpkg', True)
        elif prefix == 'walkpkg.':
            yield pkgutil.ModuleInfo('finder', 'walkpkg.sub', False)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    result = list(pkgutil.walk_packages())
    names = [m.name for m in result]
    assert 'walkpkg' in names
    assert 'walkpkg.sub' in names

def test_walk_packages_import_error_calls_onerror_s0_61(monkeypatch):
    errors = []

    def fake_iter_modules(path=None, prefix=''):
        yield pkgutil.ModuleInfo('finder', 'badpkg', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    real_import = __builtins__['__import__'] if isinstance(__builtins__, dict) else __builtins__.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'badpkg':
            raise ImportError('nope')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr('builtins.__import__', fake_import)
    result = list(pkgutil.walk_packages(onerror=errors.append))
    assert 'badpkg' in [m.name for m in result]
    assert errors == ['badpkg']

def test_walk_packages_import_error_no_onerror_swallowed_s0_62(monkeypatch):

    def fake_iter_modules(path=None, prefix=''):
        yield pkgutil.ModuleInfo('finder', 'badpkg2', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    real_import = __builtins__['__import__'] if isinstance(__builtins__, dict) else __builtins__.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'badpkg2':
            raise ImportError('nope')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr('builtins.__import__', fake_import)
    result = list(pkgutil.walk_packages())
    assert [m.name for m in result] == ['badpkg2']

def test_walk_packages_other_exception_with_onerror_s0_63(monkeypatch):
    errors = []

    def fake_iter_modules(path=None, prefix=''):
        yield pkgutil.ModuleInfo('finder', 'weirdpkg', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    real_import = __builtins__['__import__'] if isinstance(__builtins__, dict) else __builtins__.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'weirdpkg':
            raise RuntimeError('boom')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr('builtins.__import__', fake_import)
    result = list(pkgutil.walk_packages(onerror=errors.append))
    assert errors == ['weirdpkg']

def test_walk_packages_other_exception_no_onerror_raises_s0_64(monkeypatch):

    def fake_iter_modules(path=None, prefix=''):
        yield pkgutil.ModuleInfo('finder', 'weirdpkg2', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    real_import = __builtins__['__import__'] if isinstance(__builtins__, dict) else __builtins__.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'weirdpkg2':
            raise RuntimeError('boom')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr('builtins.__import__', fake_import)
    with pytest.raises(RuntimeError):
        list(pkgutil.walk_packages())

def test_walk_packages_missing_path_fallback_s0_65(monkeypatch):
    pkg = types.ModuleType('nopathwalk')
    monkeypatch.setitem(sys.modules, 'nopathwalk', pkg)
    calls = []

    def fake_iter_modules(path=None, prefix=''):
        calls.append((path, prefix))
        if prefix == '':
            yield pkgutil.ModuleInfo('finder', 'nopathwalk', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    list(pkgutil.walk_packages())
    assert any((p == [] for p, _ in calls))

def test_walk_packages_seen_dedup_s0_66(monkeypatch):
    pkg1 = types.ModuleType('seenpkg1')
    pkg1.__path__ = ['/shared/path']
    pkg2 = types.ModuleType('seenpkg2')
    pkg2.__path__ = ['/shared/path']
    monkeypatch.setitem(sys.modules, 'seenpkg1', pkg1)
    monkeypatch.setitem(sys.modules, 'seenpkg2', pkg2)
    calls = []

    def fake_iter_modules(path=None, prefix=''):
        calls.append((tuple(path) if path else None, prefix))
        if prefix == '':
            yield pkgutil.ModuleInfo('finder', 'seenpkg1', True)
            yield pkgutil.ModuleInfo('finder', 'seenpkg2', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    list(pkgutil.walk_packages())
    recursions = [c for c in calls if c[0] == ('/shared/path',)]
    assert len(recursions) == 1

def test_end_to_end_iter_modules_on_real_path_s0_67(tmp_path, monkeypatch):
    (tmp_path / 'realmod.py').write_text('x = 1\n')
    pkgdir = tmp_path / 'realpkg'
    pkgdir.mkdir()
    (pkgdir / '__init__.py').write_text('')
    result = list(pkgutil.iter_modules([str(tmp_path)]))
    names = {m.name: m.ispkg for m in result}
    assert names.get('realmod') is False
    assert names.get('realpkg') is True

def test_end_to_end_walk_packages_on_real_path_s0_68(tmp_path, monkeypatch):
    (tmp_path / 'walkmod.py').write_text('x = 1\n')
    pkgdir = tmp_path / 'walkrealpkg'
    pkgdir.mkdir()
    (pkgdir / '__init__.py').write_text('')
    (pkgdir / 'child.py').write_text('y = 2\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    for key in list(sys.modules):
        if key.startswith('walkrealpkg'):
            del sys.modules[key]
    result = list(pkgutil.walk_packages([str(tmp_path)]))
    names = {m.name for m in result}
    assert 'walkmod' in names
    assert 'walkrealpkg' in names
    assert 'walkrealpkg.child' in names

def test_end_to_end_get_data_on_real_package_s0_69(tmp_path, monkeypatch):
    pkgdir = tmp_path / 'datapkg'
    pkgdir.mkdir()
    (pkgdir / '__init__.py').write_text('')
    (pkgdir / 'resource.txt').write_text('hello world')
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop('datapkg', None)
    result = pkgutil.get_data('datapkg', 'resource.txt')
    assert result == b'hello world'

# === Segment 1 ===
import os
import sys
import types
import marshal
import importlib
import importlib.util
import importlib.machinery
import warnings
import zipimport
import pytest
import pkgutil

def test_module_info_fields_s1_1():
    finder = object()
    info = pkgutil.ModuleInfo(finder, 'mymod', True)
    assert info.module_finder is finder
    assert info.name == 'mymod'
    assert info.ispkg is True
    assert info[0] is finder
    assert tuple(info) == (finder, 'mymod', True)

def test_module_info_doc_s1_2():
    assert isinstance(pkgutil.ModuleInfo.__doc__, str)

def test_read_code_magic_mismatch_returns_none_s1_3():
    import io
    stream = io.BytesIO(b'\x00\x00\x00\x00' + b'x' * 100)
    assert pkgutil.read_code(stream) is None

def test_read_code_valid_magic_returns_code_s1_4():
    import io
    code = compile('x = 1', '<test>', 'exec')
    payload = importlib.util.MAGIC_NUMBER + b'\x00' * 12 + marshal.dumps(code)
    stream = io.BytesIO(payload)
    result = pkgutil.read_code(stream)
    assert result is not None
    assert result.co_filename == '<test>'

def test_read_code_short_read_returns_none_s1_5():
    import io
    stream = io.BytesIO(b'\x00\x00')
    assert pkgutil.read_code(stream) is None

def test_iter_modules_path_is_str_raises_value_error_s1_6():
    with pytest.raises(ValueError):
        list(pkgutil.iter_modules('/some/path'))

def test_iter_modules_path_none_uses_iter_importers_s1_7(monkeypatch):
    sentinel = object()

    def fake_iter_importers(*a, **k):
        yield sentinel
    monkeypatch.setattr(pkgutil, 'iter_importers', fake_iter_importers)
    monkeypatch.setattr(pkgutil, 'iter_importer_modules', lambda imp, prefix='': [('x', False)])
    result = list(pkgutil.iter_modules(None))
    assert len(result) == 1
    assert result[0].name == 'x'
    assert result[0].module_finder is sentinel

def test_iter_modules_dedup_first_wins_s1_8(monkeypatch):
    imp1 = object()
    imp2 = object()

    def fake_get_importer(p):
        return imp1 if p == 'a' else imp2

    def fake_iter_importer_modules(imp, prefix=''):
        if imp is imp1:
            return [('dup', False), ('only1', False)]
        return [('dup', True), ('only2', True)]
    monkeypatch.setattr(pkgutil, 'get_importer', fake_get_importer)
    monkeypatch.setattr(pkgutil, 'iter_importer_modules', fake_iter_importer_modules)
    result = list(pkgutil.iter_modules(['a', 'b']))
    names = [r.name for r in result]
    assert names == ['dup', 'only1', 'only2']
    dup = [r for r in result if r.name == 'dup'][0]
    assert dup.module_finder is imp1
    assert dup.ispkg is False

def test_iter_modules_empty_path_list_s1_9():
    assert list(pkgutil.iter_modules([])) == []

def test_iter_importer_modules_default_no_attr_s1_10():

    class NoIter:
        pass
    assert list(pkgutil.iter_importer_modules(NoIter())) == []

def test_iter_importer_modules_uses_iter_modules_s1_11():

    class WithIter:

        def iter_modules(self, prefix=''):
            return [('a', False), ('b', True)]
    result = list(pkgutil.iter_importer_modules(WithIter(), prefix='p.'))
    assert result == [('a', False), ('b', True)]

def test_iter_file_finder_modules_path_none_s1_12():

    class Imp:
        path = None
    assert list(pkgutil._iter_file_finder_modules(Imp())) == []

def test_iter_file_finder_modules_not_a_dir_s1_13(tmp_path):

    class Imp:
        path = str(tmp_path / 'nope')
    assert list(pkgutil._iter_file_finder_modules(Imp())) == []

def test_iter_file_finder_modules_listdir_oserror_s1_14(monkeypatch, tmp_path):

    class Imp:
        path = str(tmp_path)

    def boom(p):
        raise OSError('nope')
    monkeypatch.setattr(os, 'listdir', boom)
    assert list(pkgutil._iter_file_finder_modules(Imp())) == []

def test_iter_file_finder_modules_basic_s1_15(tmp_path):
    (tmp_path / 'mod.py').write_text('')
    (tmp_path / '__init__.py').write_text('')
    pkg = tmp_path / 'mypkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    plain = tmp_path / 'notpkg'
    plain.mkdir()
    (plain / 'something.py').write_text('')
    (tmp_path / 'with.dot.py').write_text('')

    class Imp:
        path = str(tmp_path)
    result = list(pkgutil._iter_file_finder_modules(Imp()))
    names = dict(result)
    assert 'mod' in names and names['mod'] is False
    assert 'mypkg' in names and names['mypkg'] is True
    assert 'notpkg' not in names
    assert '__init__' not in names
    assert 'with' not in names

def test_iter_file_finder_modules_prefix_s1_16(tmp_path):
    (tmp_path / 'mod.py').write_text('')

    class Imp:
        path = str(tmp_path)
    result = list(pkgutil._iter_file_finder_modules(Imp(), prefix='pre.'))
    assert result == [('pre.mod', False)]

def test_iter_file_finder_modules_dir_listdir_oserror_s1_17(monkeypatch, tmp_path):
    pkg = tmp_path / 'mypkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    real_listdir = os.listdir

    class Imp:
        path = str(tmp_path)

    def fake_listdir(p):
        if p == str(pkg):
            raise OSError('nope')
        return real_listdir(p)
    monkeypatch.setattr(os, 'listdir', fake_listdir)
    result = list(pkgutil._iter_file_finder_modules(Imp()))
    names = dict(result)
    assert 'mypkg' not in names

def test_iter_file_finder_modules_packages_before_modules_s1_18(tmp_path):
    pkg = tmp_path / 'same'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (tmp_path / 'same.py').write_text('')

    class Imp:
        path = str(tmp_path)
    result = list(pkgutil._iter_file_finder_modules(Imp()))
    assert [n for n, _ in result].count('same') == 1

def test_iter_zipimport_modules_dedup_s1_19(monkeypatch):

    class FakeZipImporter:
        archive = 'fake3.zip'
        prefix = ''
    monkeypatch.setitem(zipimport._zip_directory_cache, 'fake3.zip', {'pkg/__init__.py': None, 'pkg/mod.py': None, 'mod.py': None})
    imp = FakeZipImporter()
    result = list(pkgutil.iter_zipimport_modules(imp))
    names = [n for n, _ in result]
    assert names.count('mod') == 1

def test_get_importer_cache_hit_s1_20(monkeypatch):
    sentinel = object()
    monkeypatch.setitem(sys.path_importer_cache, '/cached', sentinel)
    assert pkgutil.get_importer('/cached') is sentinel

def test_get_importer_cache_miss_hook_success_s1_21(monkeypatch):
    sentinel = object()
    monkeypatch.setitem(sys.path_importer_cache, '/miss', None)
    del sys.path_importer_cache['/miss']

    def hook(p):
        return sentinel
    monkeypatch.setattr(sys, 'path_hooks', [hook])
    assert pkgutil.get_importer('/miss') is sentinel
    assert sys.path_importer_cache['/miss'] is sentinel

def test_get_importer_all_hooks_fail_s1_22(monkeypatch):
    sys.path_importer_cache.pop('/allfail', None)

    def hook(p):
        raise ImportError('nope')
    monkeypatch.setattr(sys, 'path_hooks', [hook])
    assert pkgutil.get_importer('/allfail') is None

def test_get_importer_second_hook_succeeds_s1_23(monkeypatch):
    sentinel = object()
    sys.path_importer_cache.pop('/second', None)

    def hook1(p):
        raise ImportError('nope')

    def hook2(p):
        return sentinel
    monkeypatch.setattr(sys, 'path_hooks', [hook1, hook2])
    assert pkgutil.get_importer('/second') is sentinel

def test_get_importer_fsdecode_s1_24(monkeypatch):
    sentinel = object()
    sys.path_importer_cache.pop('/decoded', None)

    def hook(p):
        assert isinstance(p, str)
        return sentinel
    monkeypatch.setattr(sys, 'path_hooks', [hook])
    assert pkgutil.get_importer(b'/decoded') is sentinel

def test_iter_importers_relative_raises_s1_25():
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers('.foo'))

def test_iter_importers_relative_single_dot_s1_26():
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers('.'))

def test_iter_importers_plain_yields_meta_path_s1_27(monkeypatch):
    monkeypatch.setattr(sys, 'meta_path', ['M1', 'M2'])
    monkeypatch.setattr(sys, 'path', [])
    result = list(pkgutil.iter_importers(''))
    assert result == ['M1', 'M2']

def test_iter_importers_dotted_no_path_s1_28(monkeypatch):
    mod = types.ModuleType('fakepkg')
    monkeypatch.setitem(sys.modules, 'fakepkg', mod)
    result = list(pkgutil.iter_importers('fakepkg.sub'))
    assert result == []

def test_iter_importers_dotted_with_path_s1_29(monkeypatch):
    mod = types.ModuleType('fakepkg2')
    mod.__path__ = ['/p1', '/p2']
    monkeypatch.setitem(sys.modules, 'fakepkg2', mod)
    monkeypatch.setattr(pkgutil, 'get_importer', lambda p: ('imp', p))
    result = list(pkgutil.iter_importers('fakepkg2.sub'))
    assert result == [('imp', '/p1'), ('imp', '/p2')]

def test_find_loader_relative_raises_s1_30():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ImportError):
            pkgutil.find_loader('.relative')

def test_find_loader_nonexistent_returns_none_s1_31():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.find_loader('no_such_module_xyzzy') is None

def test_find_loader_existing_module_s1_32():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.find_loader('pkgutil')
    assert loader is not None

def test_get_loader_none_in_sys_modules_s1_33(monkeypatch):
    monkeypatch.setitem(sys.modules, 'none_mod', None)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader('none_mod') is None

def test_get_loader_module_type_with_loader_s1_34():
    mod = types.ModuleType('mymod')
    loader = object()
    mod.__loader__ = loader
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader(mod) is loader

def test_get_loader_module_type_no_spec_s1_35():
    mod = types.ModuleType('mymod2')
    mod.__loader__ = None
    mod.__spec__ = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader(mod) is None

def test_get_loader_module_type_with_spec_s1_36(monkeypatch):
    mod = types.ModuleType('mymod3')
    mod.__loader__ = None
    mod.__spec__ = object()
    mod.__name__ = 'mymod3'
    called = {}

    def fake_find_loader(name):
        called['name'] = name
        return 'LOADER'
    monkeypatch.setattr(pkgutil, 'find_loader', fake_find_loader)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader(mod)
    assert result == 'LOADER'
    assert called['name'] == 'mymod3'

def test_get_loader_string_s1_37(monkeypatch):
    called = {}

    def fake_find_loader(name):
        called['name'] = name
        return 'L'
    monkeypatch.setattr(pkgutil, 'find_loader', fake_find_loader)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader('somename') == 'L'
    assert called['name'] == 'somename'

def test_extend_path_non_list_returned_unchanged_s1_38():
    assert pkgutil.extend_path('notalist', 'name') == 'notalist'
    assert pkgutil.extend_path(None, 'name') is None
    tup = ('a', 'b')
    assert pkgutil.extend_path(tup, 'name') is tup

def test_extend_path_simple_no_parent_s1_39(monkeypatch):
    monkeypatch.setattr(sys, 'path', [])
    result = pkgutil.extend_path(['orig'], 'mypkg')
    assert result == ['orig']
    assert result is not ['orig']

def test_extend_path_parent_missing_s1_40(monkeypatch):
    monkeypatch.delitem(sys.modules, 'noparent', raising=False)
    result = pkgutil.extend_path(['orig'], 'noparent.child')
    assert result == ['orig']

def test_extend_path_parent_no_path_attr_s1_41(monkeypatch):
    mod = types.ModuleType('parentmod')
    monkeypatch.setitem(sys.modules, 'parentmod', mod)
    result = pkgutil.extend_path(['orig'], 'parentmod.child')
    assert result == ['orig']

def test_extend_path_with_finder_find_spec_s1_42(monkeypatch):

    class Finder:

        def find_spec(self, name):

            class Spec:
                submodule_search_locations = ['/extra1', '/extra2']
            return Spec()
    monkeypatch.setattr(sys, 'path', ['/dir'])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: Finder())
    result = pkgutil.extend_path(['orig'], 'mypkg')
    assert '/extra1' in result
    assert '/extra2' in result

def test_extend_path_with_finder_find_spec_none_s1_43(monkeypatch):

    class Finder:

        def find_spec(self, name):
            return None
    monkeypatch.setattr(sys, 'path', ['/dir'])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: Finder())
    result = pkgutil.extend_path(['orig'], 'mypkg')
    assert result == ['orig']

def test_extend_path_with_finder_find_loader_s1_44(monkeypatch):

    class Finder:

        def find_loader(self, name):
            return (None, ['/l1', '/l2'])
    monkeypatch.setattr(sys, 'path', ['/dir'])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: Finder())
    result = pkgutil.extend_path(['orig'], 'mypkg')
    assert '/l1' in result
    assert '/l2' in result

def test_extend_path_duplicates_not_added_s1_45(monkeypatch):

    class Finder:

        def find_spec(self, name):

            class Spec:
                submodule_search_locations = ['orig']
            return Spec()
    monkeypatch.setattr(sys, 'path', ['/dir'])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: Finder())
    result = pkgutil.extend_path(['orig'], 'mypkg')
    assert result.count('orig') == 1

def test_extend_path_pkgfile_s1_46(monkeypatch, tmp_path):
    pkgfile = tmp_path / 'mypkg.pkg'
    pkgfile.write_text('# comment\n\n/added/path\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: None)
    result = pkgutil.extend_path(['orig'], 'mypkg')
    assert '/added/path' in result

def test_extend_path_pkgfile_open_error_s1_47(monkeypatch, tmp_path):
    pkgfile = tmp_path / 'mypkg.pkg'
    pkgfile.write_text('/added\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: None)
    real_open = open

    def fake_open(p, *a, **k):
        if str(p).endswith('.pkg'):
            raise OSError('cannot open')
        return real_open(p, *a, **k)
    monkeypatch.setattr('builtins.open', fake_open)
    result = pkgutil.extend_path(['orig'], 'mypkg')
    assert result == ['orig']

def test_extend_path_non_str_dirs_skipped_s1_48(monkeypatch):
    monkeypatch.setattr(sys, 'path', [123, None])
    result = pkgutil.extend_path(['orig'], 'mypkg')
    assert result == ['orig']

def test_get_data_spec_none_s1_49(monkeypatch):
    monkeypatch.setattr(importlib.util, 'find_spec', lambda p: None)
    assert pkgutil.get_data('nopkg', 'res.txt') is None

def test_get_data_loader_none_s1_50(monkeypatch):

    class Spec:
        loader = None
    monkeypatch.setattr(importlib.util, 'find_spec', lambda p: Spec())
    assert pkgutil.get_data('pkg', 'res.txt') is None

def test_get_data_loader_no_get_data_s1_51(monkeypatch):

    class Loader:
        pass

    class Spec:
        loader = Loader()
    monkeypatch.setattr(importlib.util, 'find_spec', lambda p: Spec())
    assert pkgutil.get_data('pkg', 'res.txt') is None

def test_get_data_no_file_attr_s1_52(monkeypatch):

    class Loader:

        def get_data(self, name):
            return b'data'

    class Spec:
        loader = Loader()
    mod = types.ModuleType('pkg')
    monkeypatch.setattr(importlib.util, 'find_spec', lambda p: Spec())
    monkeypatch.setitem(sys.modules, 'pkg', mod)
    assert pkgutil.get_data('pkg', 'res.txt') is None

def test_get_data_success_s1_53(monkeypatch):
    captured = {}

    class Loader:

        def get_data(self, name):
            captured['name'] = name
            return b'content'

    class Spec:
        loader = Loader()
    mod = types.ModuleType('pkg')
    mod.__file__ = '/some/dir/__init__.py'
    monkeypatch.setattr(importlib.util, 'find_spec', lambda p: Spec())
    monkeypatch.setitem(sys.modules, 'pkg', mod)
    result = pkgutil.get_data('pkg', 'sub/res.txt')
    assert result == b'content'
    assert captured['name'] == os.path.join('/some/dir', 'sub', 'res.txt')

def test_resolve_name_invalid_format_s1_54():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('123bad')

def test_resolve_name_invalid_empty_s1_55():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('')

def test_resolve_name_invalid_colon_s1_56():
    with pytest.raises(ValueError):
        pkgutil.resolve_name(':')

def test_resolve_name_simple_module_s1_57():
    result = pkgutil.resolve_name('os')
    assert result is os

def test_resolve_name_dotted_attribute_s1_58():
    result = pkgutil.resolve_name('os.path.join')
    assert result is os.path.join

def test_resolve_name_colon_syntax_s1_59():
    result = pkgutil.resolve_name('os:path.join')
    assert result is os.path.join

def test_resolve_name_colon_module_only_s1_60():
    result = pkgutil.resolve_name('os:')
    assert result is os

def test_resolve_name_colon_empty_obj_s1_61():
    result = pkgutil.resolve_name('os:')
    assert result is os

def test_resolve_name_import_error_propagates_s1_62():
    with pytest.raises(ImportError):
        pkgutil.resolve_name('no_such_module_xyzzy_123')

def test_resolve_name_attribute_error_s1_63():
    with pytest.raises(AttributeError):
        pkgutil.resolve_name('os:no_such_attr_xyzzy')

def test_resolve_name_pattern_cached_s1_64():
    pkgutil.resolve_name('os')
    first = pkgutil._NAME_PATTERN
    pkgutil.resolve_name('os')
    assert pkgutil._NAME_PATTERN is first

def test_walk_packages_basic_s1_65(monkeypatch):
    infos = [pkgutil.ModuleInfo('f', 'mod1', False), pkgutil.ModuleInfo('f', 'pkg1', True)]

    def fake_iter_modules_recursive(path=None, prefix=''):
        if prefix == '':
            for i in infos:
                yield i
        else:
            yield pkgutil.ModuleInfo('f', prefix + 'sub', False)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules_recursive)
    mod = types.ModuleType('pkg1')
    mod.__path__ = []
    monkeypatch.setitem(sys.modules, 'pkg1', mod)
    result = list(pkgutil.walk_packages())
    names = [r.name for r in result]
    assert 'mod1' in names
    assert 'pkg1' in names
    assert 'pkg1.sub' in names

def test_walk_packages_import_error_onerror_s1_66(monkeypatch):
    info = pkgutil.ModuleInfo('f', 'badpkg', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', lambda path=None, prefix='': iter([info]))
    errors = []
    monkeypatch.setattr('builtins.__import__', lambda name, *a, **k: (_ for _ in ()).throw(ImportError('x')))
    result = list(pkgutil.walk_packages(onerror=errors.append))
    assert result == [info]
    assert errors == ['badpkg']

def test_walk_packages_import_error_no_onerror_s1_67(monkeypatch):
    info = pkgutil.ModuleInfo('f', 'badpkg2', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', lambda path=None, prefix='': iter([info]))
    monkeypatch.setattr('builtins.__import__', lambda name, *a, **k: (_ for _ in ()).throw(ImportError('x')))
    result = list(pkgutil.walk_packages())
    assert result == [info]

def test_walk_packages_other_exception_onerror_s1_68(monkeypatch):
    info = pkgutil.ModuleInfo('f', 'errpkg', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', lambda path=None, prefix='': iter([info]))
    monkeypatch.setattr('builtins.__import__', lambda name, *a, **k: (_ for _ in ()).throw(RuntimeError('boom')))
    errors = []
    result = list(pkgutil.walk_packages(onerror=errors.append))
    assert result == [info]
    assert errors == ['errpkg']

def test_walk_packages_other_exception_no_onerror_raises_s1_69(monkeypatch):
    info = pkgutil.ModuleInfo('f', 'errpkg2', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', lambda path=None, prefix='': iter([info]))
    monkeypatch.setattr('builtins.__import__', lambda name, *a, **k: (_ for _ in ()).throw(RuntimeError('boom')))
    with pytest.raises(RuntimeError):
        list(pkgutil.walk_packages())

def test_walk_packages_no_path_attr_s1_70(monkeypatch):
    info = pkgutil.ModuleInfo('f', 'nopath', True)
    calls = []

    def fake_iter_modules(path=None, prefix=''):
        calls.append((path, prefix))
        if prefix == '':
            yield info
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    mod = types.ModuleType('nopath')
    monkeypatch.setitem(sys.modules, 'nopath', mod)
    result = list(pkgutil.walk_packages())
    assert result == [info]

def test_walk_packages_prefix_passed_s1_71(monkeypatch):
    calls = []

    def fake_iter_modules(path=None, prefix=''):
        calls.append(prefix)
        return iter([])
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    list(pkgutil.walk_packages(prefix='pre.'))
    assert calls[0] == 'pre.'

# === Segment 2 ===
import os
import sys
import types
import marshal
import importlib
import importlib.util
import importlib.machinery
import warnings
import pytest
import pkgutil

def test_module_info_fields_s2_1():
    mi = pkgutil.ModuleInfo('finder', 'name', True)
    assert mi.module_finder == 'finder'
    assert mi.name == 'name'
    assert mi.ispkg is True
    assert tuple(mi) == ('finder', 'name', True)

def test_module_info_is_namedtuple_s2_2():
    assert issubclass(pkgutil.ModuleInfo, tuple)
    assert pkgutil.ModuleInfo._fields == ('module_finder', 'name', 'ispkg')

class _Stream:
    """Minimal binary stream supporting read() and readinto()."""

    def __init__(self, data):
        self._data = data
        self._pos = 0

    def read(self, n=-1):
        if n < 0:
            n = len(self._data) - self._pos
        chunk = self._data[self._pos:self._pos + n]
        self._pos += len(chunk)
        return chunk

    def readinto(self, b):
        n = len(b)
        chunk = self._data[self._pos:self._pos + n]
        b[:len(chunk)] = chunk
        self._pos += len(chunk)
        return len(chunk)

def test_read_code_bad_magic_returns_none_s2_3():
    stream = _Stream(b'\x00\x00\x00\x00' + b'x' * 100)
    assert pkgutil.read_code(stream) is None

def test_read_code_short_magic_returns_none_s2_4():
    stream = _Stream(b'\x01')
    assert pkgutil.read_code(stream) is None

def test_read_code_empty_stream_returns_none_s2_5():
    stream = _Stream(b'')
    assert pkgutil.read_code(stream) is None

def test_read_code_valid_magic_returns_code_object_s2_6():
    code = compile('x = 1', '<test>', 'exec')
    payload = importlib.util.MAGIC_NUMBER + b'\x00' * 12 + marshal.dumps(code)
    stream = _Stream(payload)
    result = pkgutil.read_code(stream)
    assert result is not None
    assert result.co_filename == '<test>'

def test_read_code_magic_exactly_four_bytes_s2_7():
    stream = _Stream(importlib.util.MAGIC_NUMBER)
    with pytest.raises(Exception):
        pkgutil.read_code(stream)

def test_iter_modules_path_is_str_raises_value_error_s2_8():
    with pytest.raises(ValueError):
        list(pkgutil.iter_modules('some/path'))

def test_iter_modules_empty_path_list_s2_9():
    result = list(pkgutil.iter_modules([]))
    assert result == []

def test_iter_modules_dedup_first_wins_s2_10(monkeypatch):

    class FakeImporter:

        def __init__(self, items):
            self._items = items

        def iter_modules(self, prefix=''):
            for n, p in self._items:
                yield (prefix + n, p)
    imp1 = FakeImporter([('a', False), ('b', True)])
    imp2 = FakeImporter([('a', True), ('c', False)])

    def fake_get_importer(item):
        return item
    monkeypatch.setattr(pkgutil, 'get_importer', fake_get_importer)
    result = list(pkgutil.iter_modules([imp1, imp2]))
    names = [mi.name for mi in result]
    assert names == ['a', 'b', 'c']
    a_info = [mi for mi in result if mi.name == 'a'][0]
    assert a_info.ispkg is False

def test_iter_modules_none_path_uses_iter_importers_s2_11(monkeypatch):
    called = {}

    def fake_iter_importers():
        called['yes'] = True
        return iter([])
    monkeypatch.setattr(pkgutil, 'iter_importers', fake_iter_importers)
    result = list(pkgutil.iter_modules(None))
    assert result == []
    assert called.get('yes') is True

def test_iter_importer_modules_default_no_attr_s2_12():

    class NoIter:
        pass
    result = list(pkgutil.iter_importer_modules(NoIter()))
    assert result == []

def test_iter_importer_modules_with_attr_s2_13():

    class WithIter:

        def iter_modules(self, prefix=''):
            yield (prefix + 'mod', False)
    result = list(pkgutil.iter_importer_modules(WithIter(), 'pre.'))
    assert result == [('pre.mod', False)]

def test_iter_file_finder_modules_path_none_s2_14():

    class Imp:
        path = None
    result = list(pkgutil._iter_file_finder_modules(Imp()))
    assert result == []

def test_iter_file_finder_modules_not_a_dir_s2_15(tmp_path):

    class Imp:
        path = str(tmp_path / 'does_not_exist')
    result = list(pkgutil._iter_file_finder_modules(Imp()))
    assert result == []

def test_iter_file_finder_modules_listdir_oserror_s2_16(monkeypatch, tmp_path):

    class Imp:
        path = str(tmp_path)

    def fake_listdir(p):
        raise OSError('boom')
    monkeypatch.setattr(os, 'listdir', fake_listdir)
    result = list(pkgutil._iter_file_finder_modules(Imp()))
    assert result == []

def test_iter_file_finder_modules_skips_init_s2_17(tmp_path):
    (tmp_path / '__init__.py').write_text('')
    (tmp_path / 'mod.py').write_text('')

    class Imp:
        path = str(tmp_path)
    result = list(pkgutil._iter_file_finder_modules(Imp()))
    names = [n for n, _ in result]
    assert '__init__' not in names
    assert 'mod' in names

def test_iter_file_finder_modules_dir_without_init_not_package_s2_18(tmp_path):
    d = tmp_path / 'notpkg'
    d.mkdir()
    (d / 'something.py').write_text('')

    class Imp:
        path = str(tmp_path)
    result = list(pkgutil._iter_file_finder_modules(Imp()))
    names = [n for n, _ in result]
    assert 'notpkg' not in names

def test_iter_file_finder_modules_dir_with_init_is_package_s2_19(tmp_path):
    d = tmp_path / 'pkg'
    d.mkdir()
    (d / '__init__.py').write_text('')

    class Imp:
        path = str(tmp_path)
    result = list(pkgutil._iter_file_finder_modules(Imp()))
    info = dict(result)
    assert info.get('pkg') is True

def test_iter_file_finder_modules_dot_in_name_filtered_s2_20(tmp_path):
    (tmp_path / 'a.b.py').write_text('')

    class Imp:
        path = str(tmp_path)
    result = list(pkgutil._iter_file_finder_modules(Imp()))
    names = [n for n, _ in result]
    assert 'a.b' not in names

def test_iter_file_finder_modules_prefix_s2_21(tmp_path):
    (tmp_path / 'mod.py').write_text('')

    class Imp:
        path = str(tmp_path)
    result = list(pkgutil._iter_file_finder_modules(Imp(), 'pre.'))
    names = [n for n, _ in result]
    assert 'pre.mod' in names

def test_get_importer_cache_hit_s2_22(monkeypatch):
    sentinel = object()
    sys.path_importer_cache['/some/path'] = sentinel
    try:
        assert pkgutil.get_importer('/some/path') is sentinel
    finally:
        sys.path_importer_cache.pop('/some/path', None)

def test_get_importer_cache_miss_all_hooks_fail_s2_23(monkeypatch):

    def bad_hook(p):
        raise ImportError('nope')
    monkeypatch.setattr(sys, 'path_hooks', [bad_hook])
    sys.path_importer_cache.pop('/no/such/path/xyz', None)
    result = pkgutil.get_importer('/no/such/path/xyz')
    assert result is None

def test_get_importer_hook_success_s2_24(monkeypatch):
    sentinel = object()

    def hook(p):
        return sentinel
    monkeypatch.setattr(sys, 'path_hooks', [hook])
    sys.path_importer_cache.pop('/hook/path', None)
    try:
        result = pkgutil.get_importer('/hook/path')
        assert result is sentinel
        assert sys.path_importer_cache['/hook/path'] is sentinel
    finally:
        sys.path_importer_cache.pop('/hook/path', None)

def test_get_importer_skips_import_error_s2_25(monkeypatch):
    sentinel = object()

    def bad_hook(p):
        raise ImportError('nope')

    def good_hook(p):
        return sentinel
    monkeypatch.setattr(sys, 'path_hooks', [bad_hook, good_hook])
    sys.path_importer_cache.pop('/skip/path', None)
    try:
        result = pkgutil.get_importer('/skip/path')
        assert result is sentinel
    finally:
        sys.path_importer_cache.pop('/skip/path', None)

def test_get_importer_fsdecode_pathlike_s2_26(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(sys, 'path_hooks', [lambda p: sentinel])
    import pathlib
    p = pathlib.Path('/pathlike/test')
    key = os.fsdecode(p)
    sys.path_importer_cache.pop(key, None)
    try:
        result = pkgutil.get_importer(p)
        assert result is sentinel
    finally:
        sys.path_importer_cache.pop(key, None)

def test_iter_importers_relative_name_raises_s2_27():
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers('.relative'))

def test_iter_importers_empty_name_yields_meta_path_s2_28(monkeypatch):
    monkeypatch.setattr(sys, 'meta_path', ['meta1', 'meta2'])
    monkeypatch.setattr(sys, 'path', [])
    result = list(pkgutil.iter_importers(''))
    assert result == ['meta1', 'meta2']

def test_iter_importers_dotted_no_path_returns_s2_29(monkeypatch):
    fake_mod = types.ModuleType('fakepkg')
    fake_mod.__path__ = None

    def fake_import(name):
        return fake_mod
    monkeypatch.setattr(importlib, 'import_module', fake_import)
    result = list(pkgutil.iter_importers('fakepkg.sub'))
    assert result == []

def test_iter_importers_dotted_with_path_s2_30(monkeypatch):
    fake_mod = types.ModuleType('fakepkg')
    fake_mod.__path__ = ['/p1']

    def fake_import(name):
        return fake_mod
    monkeypatch.setattr(importlib, 'import_module', fake_import)
    monkeypatch.setattr(pkgutil, 'get_importer', lambda p: 'imp:' + p)
    result = list(pkgutil.iter_importers('fakepkg.sub'))
    assert result == ['imp:/p1']

def test_find_loader_relative_raises_s2_31():
    with pytest.raises(ImportError):
        pkgutil.find_loader('.relative')

def test_find_loader_returns_none_for_missing_s2_32(monkeypatch):

    def fake_find_spec(name):
        return None
    monkeypatch.setattr(importlib.util, 'find_spec', fake_find_spec)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.find_loader('no_such_module_xyz') is None

def test_find_loader_wraps_exception_s2_33(monkeypatch):

    def fake_find_spec(name):
        raise ImportError('inner')
    monkeypatch.setattr(importlib.util, 'find_spec', fake_find_spec)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ImportError):
            pkgutil.find_loader('some_module')

def test_find_loader_returns_loader_s2_34(monkeypatch):

    class Spec:
        loader = 'the_loader'
    monkeypatch.setattr(importlib.util, 'find_spec', lambda n: Spec())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.find_loader('mod') == 'the_loader'

def test_get_loader_module_none_in_sys_modules_s2_35(monkeypatch):
    sys.modules['none_mod_xyz'] = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert pkgutil.get_loader('none_mod_xyz') is None
    finally:
        sys.modules.pop('none_mod_xyz', None)

def test_get_loader_module_type_with_loader_s2_36():
    mod = types.ModuleType('m1')
    mod.__loader__ = 'loader1'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader(mod) == 'loader1'

def test_get_loader_module_type_no_spec_returns_none_s2_37():
    mod = types.ModuleType('m2')
    mod.__loader__ = None
    mod.__spec__ = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader(mod) is None

def test_get_loader_string_delegates_to_find_loader_s2_38(monkeypatch):
    name = 'definitely_not_a_real_module_xyz_12345'
    sys.modules.pop(name, None)
    monkeypatch.setattr(pkgutil, 'find_loader', lambda n: 'found:' + n)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert pkgutil.get_loader(name) == 'found:' + name

def test_extend_path_non_list_returned_unchanged_s2_39():
    result = pkgutil.extend_path(('a', 'b'), 'pkg')
    assert result == ('a', 'b')

def test_extend_path_returns_copy_s2_40():
    original = ['/a']
    result = pkgutil.extend_path(original, 'pkg')
    assert result is not original
    assert result == ['/a']

def test_extend_path_parent_package_missing_s2_41(monkeypatch):
    sys.modules.pop('parentpkg', None)
    result = pkgutil.extend_path(['/a'], 'parentpkg.sub')
    assert result == ['/a']

def test_extend_path_with_pkg_file_s2_42(tmp_path, monkeypatch):
    pkgfile = tmp_path / 'mypkg.pkg'
    pkgfile.write_text('/extra/path\n# comment\n\n/another\n')
    monkeypatch.setattr(sys, 'path', [str(tmp_path)])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: None)
    result = pkgutil.extend_path(['/a'], 'mypkg')
    assert '/extra/path' in result
    assert '/another' in result

def test_extend_path_skips_non_str_dirs_s2_43(monkeypatch):
    monkeypatch.setattr(sys, 'path', [123, None])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda d: None)
    result = pkgutil.extend_path(['/a'], 'mypkg')
    assert result == ['/a']

def test_get_data_spec_none_s2_44(monkeypatch):
    monkeypatch.setattr(importlib.util, 'find_spec', lambda p: None)
    assert pkgutil.get_data('nopkg', 'res') is None

def test_get_data_loader_no_get_data_s2_45(monkeypatch):

    class Spec:
        loader = object()
    monkeypatch.setattr(importlib.util, 'find_spec', lambda p: Spec())
    assert pkgutil.get_data('nopkg', 'res') is None

def test_get_data_loader_none_s2_46(monkeypatch):

    class Spec:
        loader = None
    monkeypatch.setattr(importlib.util, 'find_spec', lambda p: Spec())
    assert pkgutil.get_data('nopkg', 'res') is None

def test_get_data_no_file_attr_s2_47(monkeypatch):

    class Loader:

        def get_data(self, name):
            return b'data'

    class Spec:
        loader = Loader()
    monkeypatch.setattr(importlib.util, 'find_spec', lambda p: Spec())
    mod = types.ModuleType('nofile_mod')
    sys.modules['nofile_mod'] = mod
    try:
        assert pkgutil.get_data('nofile_mod', 'res') is None
    finally:
        sys.modules.pop('nofile_mod', None)

def test_get_data_success_s2_48(monkeypatch):
    captured = {}

    class Loader:

        def get_data(self, name):
            captured['name'] = name
            return b'payload'

    class Spec:
        loader = Loader()
    monkeypatch.setattr(importlib.util, 'find_spec', lambda p: Spec())
    mod = types.ModuleType('file_mod')
    mod.__file__ = os.path.join('/base', 'file_mod.py')
    sys.modules['file_mod'] = mod
    try:
        result = pkgutil.get_data('file_mod', 'sub/res.txt')
        assert result == b'payload'
        assert captured['name'] == os.path.join('/base', 'sub', 'res.txt')
    finally:
        sys.modules.pop('file_mod', None)

def test_resolve_name_invalid_format_raises_s2_49():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('123abc')

def test_resolve_name_empty_raises_s2_50():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('')

def test_resolve_name_leading_digit_segment_raises_s2_51():
    with pytest.raises(ValueError):
        pkgutil.resolve_name('pkg.1bad')

def test_resolve_name_plain_module_s2_52(monkeypatch):
    fake = types.ModuleType('fakemod')
    monkeypatch.setattr(importlib, 'import_module', lambda n: fake)
    assert pkgutil.resolve_name('fakemod') is fake

def test_resolve_name_with_object_s2_53(monkeypatch):
    fake = types.ModuleType('fakemod')
    fake.attr = 'value'
    monkeypatch.setattr(importlib, 'import_module', lambda n: fake)
    assert pkgutil.resolve_name('fakemod:attr') == 'value'

def test_resolve_name_colon_no_object_s2_54(monkeypatch):
    fake = types.ModuleType('fakemod')
    monkeypatch.setattr(importlib, 'import_module', lambda n: fake)
    assert pkgutil.resolve_name('fakemod:') is fake

def test_resolve_name_attribute_walk_s2_55(monkeypatch):
    fake = types.ModuleType('fakemod')
    fake.sub = types.SimpleNamespace(deep='deepval')
    monkeypatch.setattr(importlib, 'import_module', lambda n: fake)
    assert pkgutil.resolve_name('fakemod:sub.deep') == 'deepval'

def test_resolve_name_dotted_module_fallback_s2_56(monkeypatch):
    fake = types.ModuleType('fakemod')
    fake.attr = 'attrval'

    def fake_import(name):
        if name == 'fakemod':
            return fake
        raise ImportError('no submodule')
    monkeypatch.setattr(importlib, 'import_module', fake_import)
    assert pkgutil.resolve_name('fakemod.attr') == 'attrval'

def test_walk_packages_yields_modules_s2_57(monkeypatch):

    def fake_iter_modules(path=None, prefix=''):
        yield pkgutil.ModuleInfo('finder', prefix + 'mod', False)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    result = list(pkgutil.walk_packages())
    assert len(result) == 1
    assert result[0].name == 'mod'

def test_walk_packages_import_error_calls_onerror_s2_58(monkeypatch):

    def fake_iter_modules(path=None, prefix=''):
        yield pkgutil.ModuleInfo('finder', prefix + 'badpkg', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)

    def fake_import(name):
        raise ImportError('cannot import')
    monkeypatch.setattr('builtins.__import__', fake_import)
    errors = []
    list(pkgutil.walk_packages(onerror=errors.append))
    assert errors == ['badpkg']

def test_walk_packages_import_error_swallowed_without_onerror_s2_59(monkeypatch):

    def fake_iter_modules(path=None, prefix=''):
        yield pkgutil.ModuleInfo('finder', prefix + 'badpkg', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)

    def fake_import(name):
        raise ImportError('cannot import')
    monkeypatch.setattr('builtins.__import__', fake_import)
    result = list(pkgutil.walk_packages())
    assert len(result) == 1

def test_walk_packages_other_exception_with_onerror_s2_60(monkeypatch):

    def fake_iter_modules(path=None, prefix=''):
        yield pkgutil.ModuleInfo('finder', prefix + 'badpkg', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)

    def fake_import(name):
        raise RuntimeError('boom')
    monkeypatch.setattr('builtins.__import__', fake_import)
    errors = []
    list(pkgutil.walk_packages(onerror=errors.append))
    assert errors == ['badpkg']

def test_walk_packages_other_exception_without_onerror_propagates_s2_61(monkeypatch):

    def fake_iter_modules(path=None, prefix=''):
        yield pkgutil.ModuleInfo('finder', prefix + 'badpkg', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)

    def fake_import(name):
        raise RuntimeError('boom')
    monkeypatch.setattr('builtins.__import__', fake_import)
    with pytest.raises(RuntimeError):
        list(pkgutil.walk_packages())

def test_walk_packages_no_path_attr_s2_62(monkeypatch):
    state = {'yielded': False}

    def fake_iter_modules(path=None, prefix=''):
        if not state['yielded']:
            state['yielded'] = True
            yield pkgutil.ModuleInfo('finder', prefix + 'pkg', True)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    fake_mod = types.ModuleType('pkg')
    monkeypatch.setitem(sys.modules, 'pkg', fake_mod)
    monkeypatch.setattr('builtins.__import__', lambda name: fake_mod)
    result = list(pkgutil.walk_packages())
    assert len(result) == 1
    assert result[0].name == 'pkg'

def test_walk_packages_recursion_s2_63(monkeypatch):

    def fake_iter_modules(path=None, prefix=''):
        if not path:
            yield pkgutil.ModuleInfo('finder', prefix + 'pkg', True)
        else:
            yield pkgutil.ModuleInfo('finder', prefix + 'sub', False)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    fake_mod = types.ModuleType('pkg')
    fake_mod.__path__ = ['/pkg/path']
    monkeypatch.setitem(sys.modules, 'pkg', fake_mod)
    monkeypatch.setattr('builtins.__import__', lambda name: fake_mod)
    result = list(pkgutil.walk_packages())
    names = [mi.name for mi in result]
    assert 'pkg' in names
    assert 'pkg.sub' in names

def test_walk_packages_seen_dedup_s2_64(monkeypatch):

    def fake_iter_modules(path=None, prefix=''):
        if not path:
            yield pkgutil.ModuleInfo('finder', prefix + 'pkg', True)
        else:
            yield pkgutil.ModuleInfo('finder', prefix + 'sub', False)
    monkeypatch.setattr(pkgutil, 'iter_modules', fake_iter_modules)
    fake_mod = types.ModuleType('pkg')
    fake_mod.__path__ = ['/same/path', '/same/path']
    monkeypatch.setitem(sys.modules, 'pkg', fake_mod)
    monkeypatch.setattr('builtins.__import__', lambda name: fake_mod)
    result = list(pkgutil.walk_packages())
    names = [mi.name for mi in result]
    assert names.count('pkg.sub') == 1
