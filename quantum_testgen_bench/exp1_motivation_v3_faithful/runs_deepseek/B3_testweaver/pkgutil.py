# === Segment 0 ===
import sys
import types
import pytest
from pkgutil import resolve_name

def test_resolve_name_module_only_s0_1():
    result = resolve_name('os')
    assert result is sys.modules['os']

def test_resolve_name_dotted_module_s0_2():
    result = resolve_name('os.path')
    assert result is sys.modules['os.path']

def test_resolve_name_attribute_s0_3():
    result = resolve_name('os.path.join')
    import os.path
    assert result is os.path.join

def test_resolve_name_colon_module_s0_4():
    result = resolve_name('os.path:')
    assert result is sys.modules['os.path']

def test_resolve_name_colon_attribute_s0_5():
    result = resolve_name('os.path:join')
    import os.path
    assert result is os.path.join

def test_resolve_name_colon_nested_attribute_s0_6():
    result = resolve_name('os.path:join')
    import os.path
    assert result is os.path.join

def test_resolve_name_invalid_format_s0_7():
    with pytest.raises(ValueError):
        resolve_name('1invalid')
    with pytest.raises(ValueError):
        resolve_name('')
    with pytest.raises(ValueError):
        resolve_name('os..path')
    with pytest.raises(ValueError):
        resolve_name('os.path::join')

def test_resolve_name_import_error_s0_8():
    with pytest.raises(ImportError):
        resolve_name('nonexistent_module_xyz')
    with pytest.raises(ImportError):
        resolve_name('nonexistent_module_xyz:attr')

def test_resolve_name_attribute_error_s0_9():
    with pytest.raises(AttributeError):
        resolve_name('os.path:nonexistent_attr_xyz')
    with pytest.raises(AttributeError):
        resolve_name('os.nonexistent_attr_xyz')

def test_resolve_name_backward_compat_package_boundary_s0_10():
    result = resolve_name('os.path.join')
    import os.path
    assert result is os.path.join

def test_resolve_name_colon_empty_object_s0_11():
    result = resolve_name('os:')
    assert result is sys.modules['os']

def test_resolve_name_unicode_identifier_s0_12():
    mod_name = 'test_unicode_mod_xyz'
    mod = types.ModuleType(mod_name)
    setattr(mod, 'café', 42)
    sys.modules[mod_name] = mod
    try:
        result = resolve_name(f'{mod_name}:café')
        assert result == 42
    finally:
        del sys.modules[mod_name]

# === Segment 1 ===
import sys
import types
import warnings
import pytest
import pkgutil

def test_get_loader_returns_loader_for_imported_module_s1_1():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.get_loader('sys')
    assert loader is not None

def test_get_loader_returns_loader_for_module_object_s1_2():
    module = sys.modules['sys']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.get_loader(module)
    assert loader is not None

def test_get_loader_returns_none_for_none_in_sys_modules_s1_3():
    name = 'pkgutil_test_none_module'
    sys.modules[name] = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = pkgutil.get_loader(name)
        assert result is None
    finally:
        del sys.modules[name]

def test_get_loader_returns_none_for_module_without_loader_or_spec_s1_4():
    module = types.ModuleType('pkgutil_test_fake_module')
    module.__loader__ = None
    module.__spec__ = None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader(module)
    assert result is None

def test_get_loader_returns_loader_attribute_from_module_s1_5():
    module = types.ModuleType('pkgutil_test_module_with_loader')
    sentinel = object()
    module.__loader__ = sentinel
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader(module)
    assert result is sentinel

def test_get_loader_returns_none_for_nonexistent_module_s1_6():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader('this_module_does_not_exist_xyz_123')
    assert result is None

def test_get_loader_emits_deprecation_warning_s1_7():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        pkgutil.get_loader('sys')
    assert any((issubclass(w.category, DeprecationWarning) for w in caught))

# === Segment 2 ===
import sys
import types
import importlib
import pytest
from pkgutil import iter_importers, get_importer

def test_iter_importers_no_fullname_yields_meta_path_finders_s2_1():
    """With no fullname, all sys.meta_path finders should be yielded."""
    importers = list(iter_importers())
    for finder in sys.meta_path:
        assert finder in importers

def test_iter_importers_empty_string_yields_meta_path_finders_s2_2():
    """Empty string behaves like no fullname (top-level finders)."""
    importers = list(iter_importers(''))
    for finder in sys.meta_path:
        assert finder in importers

def test_iter_importers_top_level_name_yields_meta_path_and_path_importers_s2_3():
    """A top-level name yields meta_path finders plus path importers."""
    importers = list(iter_importers('os'))
    for finder in sys.meta_path:
        assert finder in importers
    assert len(importers) >= len(sys.meta_path)

def test_iter_importers_relative_name_raises_import_error_s2_4():
    """Relative module names are not supported."""
    with pytest.raises(ImportError):
        list(iter_importers('.relative'))

def test_iter_importers_dotted_name_uses_package_path_s2_5():
    """A dotted name should yield importers for the containing package's path."""
    importers = list(iter_importers('email.mime'))
    import email
    expected = [get_importer(item) for item in email.__path__]
    for imp in expected:
        assert imp in importers

def test_iter_importers_dotted_name_imports_package_s2_6():
    """The containing package is imported as a side effect."""
    name = 'xml.etree'
    sys.modules.pop('xml', None)
    sys.modules.pop('xml.etree', None)
    list(iter_importers('xml.etree.ElementTree'))
    assert 'xml' in sys.modules
    assert 'xml.etree' in sys.modules

def test_iter_importers_dotted_name_non_package_returns_nothing_s2_7():
    """If the containing 'package' has no __path__, nothing is yielded."""
    fake_name = '_fake_non_package_for_test'
    fake_mod = types.ModuleType(fake_name)
    sys.modules[fake_name] = fake_mod
    try:
        result = list(iter_importers(fake_name + '.submodule'))
        assert result == []
    finally:
        del sys.modules[fake_name]

def test_iter_importers_returns_generator_s2_8():
    """iter_importers should return a generator."""
    gen = iter_importers()
    assert hasattr(gen, '__iter__')
    assert hasattr(gen, '__next__')
    list(gen)

def test_iter_importers_dotted_name_yields_path_importers_s2_9():
    """For a dotted name, importers come from the package's __path__."""
    importers = list(iter_importers('email.mime'))
    import email
    expected = [get_importer(item) for item in email.__path__]
    for imp in expected:
        assert imp in importers

# === Segment 3 ===
import os
import sys
import types
import importlib
import importlib.util
import pytest
from pkgutil import get_data

def _make_package(tmp_path, name, files):
    """Create a real package on disk and import it, returning the module."""
    pkg_dir = tmp_path / name
    pkg_dir.mkdir()
    (pkg_dir / '__init__.py').write_text('')
    for fname, content in files.items():
        fpath = pkg_dir / fname
        fpath.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            fpath.write_bytes(content)
        else:
            fpath.write_text(content)
    sys.path.insert(0, str(tmp_path))
    try:
        mod = importlib.import_module(name)
    finally:
        sys.path.remove(str(tmp_path))
    return mod

def test_get_data_returns_file_contents_s3_1(tmp_path):
    name = 'pkgutil_test_pkg_a'
    mod = _make_package(tmp_path, name, {'data.txt': b'hello world'})
    try:
        result = get_data(name, 'data.txt')
        assert result == b'hello world'
    finally:
        sys.modules.pop(name, None)

def test_get_data_nested_resource_s3_2(tmp_path):
    name = 'pkgutil_test_pkg_b'
    mod = _make_package(tmp_path, name, {'sub/dir/data.bin': b'\x00\x01\x02\x03'})
    try:
        result = get_data(name, 'sub/dir/data.bin')
        assert result == b'\x00\x01\x02\x03'
    finally:
        sys.modules.pop(name, None)

def test_get_data_missing_package_returns_none_s3_3():
    assert get_data('this_package_does_not_exist_xyz', 'whatever.txt') is None

def test_get_data_missing_resource_raises_or_none_s3_4(tmp_path):
    name = 'pkgutil_test_pkg_c'
    mod = _make_package(tmp_path, name, {'present.txt': b'x'})
    try:
        try:
            result = get_data(name, 'absent.txt')
        except (FileNotFoundError, OSError):
            return
        assert result is None
    finally:
        sys.modules.pop(name, None)

def test_get_data_loader_without_get_data_returns_none_s3_5(monkeypatch):

    class NoGetDataLoader:
        pass
    fake_spec = types.SimpleNamespace(loader=NoGetDataLoader())

    def fake_find_spec(package):
        return fake_spec
    monkeypatch.setattr(importlib.util, 'find_spec', fake_find_spec)
    assert get_data('some_pkg', 'res.txt') is None

def test_get_data_none_loader_returns_none_s3_6(monkeypatch):
    fake_spec = types.SimpleNamespace(loader=None)
    monkeypatch.setattr(importlib.util, 'find_spec', lambda p: fake_spec)
    assert get_data('some_pkg', 'res.txt') is None

def test_get_data_module_without_file_returns_none_s3_7(monkeypatch):

    class LoaderWithGetData:

        def get_data(self, path):
            return b'should not be called'
    fake_spec = types.SimpleNamespace(loader=LoaderWithGetData())
    monkeypatch.setattr(importlib.util, 'find_spec', lambda p: fake_spec)
    fake_mod = types.ModuleType('pkgutil_fake_mod')
    monkeypatch.setitem(sys.modules, 'pkgutil_fake_mod', fake_mod)
    assert get_data('pkgutil_fake_mod', 'res.txt') is None

def test_get_data_uses_loader_get_data_s3_8(monkeypatch, tmp_path):
    captured = {}

    class LoaderWithGetData:

        def get_data(self, path):
            captured['path'] = path
            return b'loaded'
    fake_spec = types.SimpleNamespace(loader=LoaderWithGetData())
    monkeypatch.setattr(importlib.util, 'find_spec', lambda p: fake_spec)
    fake_mod = types.ModuleType('pkgutil_fake_mod2')
    fake_mod.__file__ = os.path.join(str(tmp_path), 'pkg', '__init__.py')
    monkeypatch.setitem(sys.modules, 'pkgutil_fake_mod2', fake_mod)
    result = get_data('pkgutil_fake_mod2', 'sub/res.txt')
    assert result == b'loaded'
    expected = os.path.join(str(tmp_path), 'pkg', 'sub', 'res.txt')
    assert captured['path'] == expected

# === Segment 4 ===
import os
import sys
import types
import tempfile
import shutil
import pytest
import pkgutil
from pkgutil import iter_modules, ModuleInfo

def _make_pkg(tmpdir, name, submodules=(), subpackages=()):
    """Create a package directory with optional submodules/subpackages."""
    pkgdir = os.path.join(tmpdir, name)
    os.makedirs(pkgdir)
    with open(os.path.join(pkgdir, '__init__.py'), 'w') as f:
        f.write('')
    for sub in submodules:
        with open(os.path.join(pkgdir, sub + '.py'), 'w') as f:
            f.write('')
    for sub in subpackages:
        subdir = os.path.join(pkgdir, sub)
        os.makedirs(subdir)
        with open(os.path.join(subdir, '__init__.py'), 'w') as f:
            f.write('')
    return pkgdir

def test_iter_modules_returns_moduleinfo_objects_s4_1():
    tmpdir = tempfile.mkdtemp()
    try:
        _make_pkg(tmpdir, 'mypkg', submodules=['a', 'b'], subpackages=['sub'])
        results = list(iter_modules([tmpdir]))
        assert len(results) == 1
        info = results[0]
        assert isinstance(info, ModuleInfo)
        assert info.name == 'mypkg'
        assert info.ispkg is True
    finally:
        shutil.rmtree(tmpdir)

def test_iter_modules_prefix_s4_2():
    tmpdir = tempfile.mkdtemp()
    try:
        _make_pkg(tmpdir, 'mypkg', submodules=['a'])
        results = list(iter_modules([tmpdir], prefix='pre.'))
        names = [r.name for r in results]
        assert 'pre.mypkg' in names
    finally:
        shutil.rmtree(tmpdir)

def test_iter_modules_ispkg_flag_s4_3():
    tmpdir = tempfile.mkdtemp()
    try:
        _make_pkg(tmpdir, 'pkg1', submodules=['mod1'])
        with open(os.path.join(tmpdir, 'plainmod.py'), 'w') as f:
            f.write('')
        results = list(iter_modules([tmpdir]))
        by_name = {r.name: r for r in results}
        assert by_name['pkg1'].ispkg is True
        assert by_name['plainmod'].ispkg is False
    finally:
        shutil.rmtree(tmpdir)

def test_iter_modules_deduplicates_names_s4_4():
    tmpdir1 = tempfile.mkdtemp()
    tmpdir2 = tempfile.mkdtemp()
    try:
        _make_pkg(tmpdir1, 'duppkg')
        _make_pkg(tmpdir2, 'duppkg')
        results = list(iter_modules([tmpdir1, tmpdir2]))
        names = [r.name for r in results]
        assert names.count('duppkg') == 1
    finally:
        shutil.rmtree(tmpdir1)
        shutil.rmtree(tmpdir2)

def test_iter_modules_path_none_uses_sys_path_s4_5():
    results = list(iter_modules(None))
    for info in results:
        assert isinstance(info, ModuleInfo)
        assert isinstance(info.name, str)
        assert isinstance(info.ispkg, bool)

def test_iter_modules_string_path_raises_valueerror_s4_6():
    with pytest.raises(ValueError):
        list(iter_modules('some/path'))

def test_iter_modules_empty_path_list_s4_7():
    results = list(iter_modules([]))
    assert results == []

def test_iter_modules_nonexistent_path_s4_8():
    results = list(iter_modules(['/nonexistent/path/xyz123']))
    assert results == []

def test_iter_modules_is_generator_s4_9():
    gen = iter_modules([])
    assert isinstance(gen, types.GeneratorType)
    assert list(gen) == []

def test_iter_modules_moduleinfo_fields_s4_10():
    tmpdir = tempfile.mkdtemp()
    try:
        _make_pkg(tmpdir, 'fieldpkg')
        results = list(iter_modules([tmpdir]))
        assert len(results) == 1
        info = results[0]
        assert info.name == 'fieldpkg'
        assert info.ispkg is True
        assert info.module_finder is not None
    finally:
        shutil.rmtree(tmpdir)

# === Segment 5 ===
import importlib
import importlib.util
import sys
import types
import warnings
import pytest
import pkgutil

def test_find_loader_returns_loader_for_existing_module_s5_1():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.find_loader('sys')
    assert loader is not None
    assert hasattr(loader, 'load_module') or hasattr(loader, 'exec_module')

def test_find_loader_returns_none_for_nonexistent_module_s5_2():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.find_loader('this_module_does_not_exist_xyz_123')
    assert result is None

def test_find_loader_raises_import_error_for_relative_name_s5_3():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ImportError):
            pkgutil.find_loader('.relative')

def test_find_loader_raises_import_error_for_relative_name_double_dot_s5_4():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ImportError):
            pkgutil.find_loader('..parent')

def test_find_loader_emits_deprecation_warning_s5_5():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        pkgutil.find_loader('sys')
    assert any((issubclass(w.category, DeprecationWarning) for w in caught)), 'Expected a DeprecationWarning'

def test_find_loader_returns_loader_for_pkgutil_itself_s5_6():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loader = pkgutil.find_loader('pkgutil')
    assert loader is not None

def test_find_loader_raises_import_error_for_empty_string_s5_7():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ImportError):
            pkgutil.find_loader('')

def test_find_loader_raises_import_error_on_internal_failure_s5_8(monkeypatch):

    def boom(name):
        raise ValueError('simulated failure')
    monkeypatch.setattr(importlib.util, 'find_spec', boom)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ImportError):
            pkgutil.find_loader('some.module')

def test_find_loader_raises_import_error_on_type_error_s5_9(monkeypatch):

    def boom(name):
        raise TypeError('bad type')
    monkeypatch.setattr(importlib.util, 'find_spec', boom)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ImportError):
            pkgutil.find_loader('some.module')

def test_find_loader_returns_none_when_spec_is_none_s5_10(monkeypatch):
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: None)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.find_loader('anything')
    assert result is None

def test_find_loader_returns_spec_loader_s5_11(monkeypatch):
    sentinel_loader = object()

    class FakeSpec:
        loader = sentinel_loader
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: FakeSpec())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.find_loader('anything')
    assert result is sentinel_loader

# === Segment 6 ===
import importlib
import marshal
import io
import pytest
from pkgutil import read_code

def _make_pyc_bytes(code_obj):
    """Build a valid .pyc-like byte stream for the given code object."""
    header = importlib.util.MAGIC_NUMBER + b'\x00' * 12
    return header + marshal.dumps(code_obj)

def test_read_code_valid_stream_s6_1():
    code_obj = compile('x = 1', '<test>', 'exec')
    stream = io.BytesIO(_make_pyc_bytes(code_obj))
    result = read_code(stream)
    assert result is not None
    assert isinstance(result, type(code_obj))
    ns = {}
    exec(result, ns)
    assert ns['x'] == 1

def test_read_code_bad_magic_returns_none_s6_2():
    stream = io.BytesIO(b'\x00\x00\x00\x00' + b'\x00' * 12 + b'garbage')
    assert read_code(stream) is None

def test_read_code_empty_stream_returns_none_s6_3():
    stream = io.BytesIO(b'')
    assert read_code(stream) is None

def test_read_code_short_magic_returns_none_s6_4():
    stream = io.BytesIO(b'\x00\x00')
    assert read_code(stream) is None

def test_read_code_truncated_header_raises_s6_5():
    stream = io.BytesIO(importlib.util.MAGIC_NUMBER + b'\x00' * 4)
    with pytest.raises((EOFError, ValueError)):
        read_code(stream)

def test_read_code_consumes_stream_position_s6_6():
    code_obj = compile('y = 2', '<test>', 'exec')
    data = _make_pyc_bytes(code_obj)
    stream = io.BytesIO(data)
    read_code(stream)
    assert stream.read() == b''

def test_read_code_returns_code_object_type_s6_7():
    code_obj = compile('pass', '<test>', 'exec')
    stream = io.BytesIO(_make_pyc_bytes(code_obj))
    result = read_code(stream)
    assert isinstance(result, type(code_obj))
    assert result.co_filename == '<test>'

# === Segment 7 ===
import os
import sys
import types
import pytest
from pkgutil import _iter_file_finder_modules

class FakeImporter:

    def __init__(self, path):
        self.path = path

def _make_tree(tmp_path, files=(), dirs=()):
    for d in dirs:
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    for f in files:
        p = tmp_path / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('')
    return str(tmp_path)

def test_none_path_returns_empty_s7_1():
    importer = FakeImporter(None)
    assert list(_iter_file_finder_modules(importer)) == []

def test_nonexistent_path_returns_empty_s7_2(tmp_path):
    importer = FakeImporter(str(tmp_path / 'does_not_exist'))
    assert list(_iter_file_finder_modules(importer)) == []

def test_file_path_not_dir_returns_empty_s7_3(tmp_path):
    f = tmp_path / 'afile'
    f.write_text('')
    importer = FakeImporter(str(f))
    assert list(_iter_file_finder_modules(importer)) == []

def test_simple_modules_s7_4(tmp_path):
    path = _make_tree(tmp_path, files=['a.py', 'b.py'])
    importer = FakeImporter(path)
    result = sorted(_iter_file_finder_modules(importer))
    assert result == [('a', False), ('b', False)]

def test_prefix_applied_s7_5(tmp_path):
    path = _make_tree(tmp_path, files=['a.py'])
    importer = FakeImporter(path)
    result = list(_iter_file_finder_modules(importer, prefix='pkg.'))
    assert result == [('pkg.a', False)]

def test_package_detected_s7_6(tmp_path):
    path = _make_tree(tmp_path, files=['pkg/__init__.py'])
    importer = FakeImporter(path)
    result = list(_iter_file_finder_modules(importer))
    assert result == [('pkg', True)]

def test_directory_without_init_skipped_s7_7(tmp_path):
    path = _make_tree(tmp_path, files=['notpkg/somefile.py'])
    importer = FakeImporter(path)
    result = list(_iter_file_finder_modules(importer))
    assert result == []

def test_init_file_skipped_s7_8(tmp_path):
    path = _make_tree(tmp_path, files=['__init__.py', 'a.py'])
    importer = FakeImporter(path)
    result = sorted(_iter_file_finder_modules(importer))
    assert result == [('a', False)]

def test_package_before_same_named_module_s7_9(tmp_path):
    path = _make_tree(tmp_path, files=['foo/__init__.py', 'foo.py'])
    importer = FakeImporter(path)
    result = list(_iter_file_finder_modules(importer))
    assert result == [('foo', True)]

def test_dotted_filenames_skipped_s7_10(tmp_path):
    path = _make_tree(tmp_path, files=['a.b.py', 'c.py'])
    importer = FakeImporter(path)
    result = sorted(_iter_file_finder_modules(importer))
    assert result == [('c', False)]

def test_dotted_directory_skipped_s7_11(tmp_path):
    path = _make_tree(tmp_path, files=['a.b/__init__.py'])
    importer = FakeImporter(path)
    result = list(_iter_file_finder_modules(importer))
    assert result == []

def test_non_module_files_ignored_s7_12(tmp_path):
    path = _make_tree(tmp_path, files=['a.py', 'README.txt', 'data.json'])
    importer = FakeImporter(path)
    result = sorted(_iter_file_finder_modules(importer))
    assert result == [('a', False)]

def test_unreadable_directory_ignored_s7_13(tmp_path, monkeypatch):
    path = _make_tree(tmp_path, files=['a.py'])
    importer = FakeImporter(path)
    real_listdir = os.listdir

    def fake_listdir(p):
        if p == path:
            raise OSError('unreadable')
        return real_listdir(p)
    monkeypatch.setattr(os, 'listdir', fake_listdir)
    assert list(_iter_file_finder_modules(importer)) == []

def test_unreadable_top_directory_returns_empty_s7_14(tmp_path, monkeypatch):
    path = _make_tree(tmp_path, files=['a.py'])
    importer = FakeImporter(path)

    def fake_listdir(p):
        raise OSError('unreadable')
    monkeypatch.setattr(os, 'listdir', fake_listdir)
    assert list(_iter_file_finder_modules(importer)) == []

# === Segment 8 ===
import pytest
import pkgutil
import os
import sys
import tempfile
import uuid

def test_walk_packages_reaches_seen_s8_1():
    """
    Test that walk_packages reaches the nested 'seen' function (line 69:
    'if p in m:') by walking a directory that contains a package.

    The 'seen' function is only invoked when walk_packages encounters a
    package (ispkg=True) and inspects its __path__ attribute.  By creating
    a real package on disk and adding its parent directory to sys.path,
    we force walk_packages to import the package and call seen() for each
    entry in the package's __path__.
    """
    pkg_name = 'testpkg_' + uuid.uuid4().hex[:8]
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_dir = os.path.join(tmpdir, pkg_name)
        os.makedirs(pkg_dir)
        with open(os.path.join(pkg_dir, '__init__.py'), 'w') as f:
            f.write('')
        sys.path.insert(0, tmpdir)
        try:
            modules = list(pkgutil.walk_packages([tmpdir]))
            found = [m for m in modules if m.name == pkg_name]
            assert found, f'Expected walk_packages to discover {pkg_name!r}; got {[m.name for m in modules]!r}'
            assert found[0].ispkg is True, f'Expected {pkg_name!r} to be reported as a package'
        finally:
            try:
                sys.path.remove(tmpdir)
            except ValueError:
                pass
            sys.modules.pop(pkg_name, None)

# === Segment 9 ===
import os
import tempfile
import zipfile
import pytest
import pkgutil
zipimport = pytest.importorskip('zipimport')

def test_iter_zipimport_modules_reaches_len_check_s9_1():
    """Test that iter_zipimport_modules reaches the len(fn)!=1 check at line 195.

    Strategy:
    1. Create a temporary zip archive containing a top-level module, a package
       (with __init__.py), and a nested module inside the package.
    2. Instantiate a zipimporter for that archive.  This populates
       zipimport._zip_directory_cache[importer.archive] with the archive's
       directory listing.
    3. Call pkgutil.iter_zipimport_modules(importer, prefix='').  Because
       importer.prefix is '' for a top-level zipimporter, every entry in the
       directory listing passes the `fn.startswith(_prefix)` guard, so the
       loop body (including line 195: `if len(fn)!=1:`) is executed for each
       entry.
    4. Assert that the top-level module is yielded as a module and that the
       package is yielded as a package, confirming the generator ran through
       the target line.
    """
    if not hasattr(pkgutil, 'iter_zipimport_modules'):
        pytest.skip('pkgutil.iter_zipimport_modules not available')
    with tempfile.TemporaryDirectory() as tmpdir:
        zip_path = os.path.join(tmpdir, 'test_modules.zip')
        with zipfile.ZipFile(zip_path, 'w') as zf:
            zf.writestr('topmodule.py', 'value = 42\n')
            zf.writestr('pkg/__init__.py', '')
            zf.writestr('pkg/nested.py', 'nested = True\n')
        importer = zipimport.zipimporter(zip_path)
        assert importer.archive in zipimport._zip_directory_cache
        assert len(zipimport._zip_directory_cache[importer.archive]) >= 3
        results = list(pkgutil.iter_zipimport_modules(importer, prefix=''))
        assert len(results) > 0
        assert ('topmodule', False) in results
        assert ('pkg', True) in results
        if os.sep == '/':
            assert ('nested', False) not in results
            assert ('pkg/nested', False) not in results

# === Segment 10 ===
import pkgutil
import sys

def test_extend_path_reaches_try_block_with_dotted_name_s10_1():
    """
    Test that pkgutil.extend_path reaches the `try:` block at line 363.

    To reach line 363, two conditions must hold:
      1. `path` must be a list, otherwise the function returns early at line 355.
      2. `name` must contain a dot, so that `name.rpartition('.')` yields a
         non-empty `parent_package`, causing the `if parent_package:` branch
         to be entered and the `try:` statement to execute.
    """
    path = ['/tmp/some_pkg_dir']
    name = 'nonexistent_parent_pkg.nonexistent_child_pkg'
    assert 'nonexistent_parent_pkg' not in sys.modules
    result = pkgutil.extend_path(path, name)
    assert isinstance(result, list)
    assert result == path
    assert result is not path

# === Segment 11 ===
import os
import sys
import tempfile
import pkgutil

def test_extend_path_reaches_find_spec_s11_1():
    """
    Test that pkgutil.extend_path reaches the line:
        if spec is not None:
    by providing a search path containing a directory that yields a
    FileFinder with a find_spec method, and a package name that exists
    as a subdirectory.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_name = 'mypkg'
        pkg_dir = os.path.join(tmpdir, pkg_name)
        os.mkdir(pkg_dir)
        sys.path.insert(0, tmpdir)
        try:
            original_path = []
            result = pkgutil.extend_path(original_path, pkg_name)
            assert isinstance(result, list)
            assert original_path == []
            assert pkg_dir in result
        finally:
            sys.path.remove(tmpdir)

# === Segment 12 ===
import os
import sys
import tempfile
import pkgutil

def test_extend_path_reaches_pkg_file_s12_1():
    """
    Test that extend_path reaches the `try:` block at line 397 by
    creating a `<name>.pkg` file in a directory on sys.path.
    """
    pkg_name = 'test_extend_path_pkg'
    with tempfile.TemporaryDirectory() as tmpdir:
        extra_dir = os.path.join(tmpdir, 'extra_dir')
        os.makedirs(extra_dir)
        pkg_file = os.path.join(tmpdir, pkg_name + '.pkg')
        with open(pkg_file, 'w') as f:
            f.write(extra_dir + '\n')
        sys.path.insert(0, tmpdir)
        try:
            result = pkgutil.extend_path([], pkg_name)
        finally:
            sys.path.remove(tmpdir)
        assert extra_dir in result, 'extend_path should have read %s and appended %s to the path; got %r' % (pkg_file, extra_dir, result)

# === Segment 13 ===
import sys
import pkgutil

def test_pkgutil_zipimport_import_error_path_s13_1():
    """
    Test that pkgutil executes the 'pass' statement at line 209 in the
    except ImportError block when zipimport cannot be imported.

    Strategy:
    1. Remove 'zipimport' from sys.modules so the cached module is not used.
    2. Install a meta path finder at the front of sys.meta_path that raises
       ImportError whenever 'zipimport' is requested.
    3. Remove 'pkgutil' from sys.modules and re-import it. During re-import,
       the try block at line 174 attempts 'from zipimport import zipimporter',
       which raises ImportError. The except clause at line 208 catches it and
       executes 'pass' at line 209.
    4. Verify that pkgutil imported successfully (proving the except branch
       was taken) and that its public API is intact.
    5. Restore the original sys.modules state in a finally block.
    """
    saved_zipimport = sys.modules.pop('zipimport', None)
    saved_pkgutil = sys.modules.pop('pkgutil', None)

    class ZipimportBlocker:
        """Meta path finder that blocks the zipimport module."""

        def find_spec(self, fullname, path=None, target=None):
            if fullname == 'zipimport':
                raise ImportError('zipimport blocked for testing')
            return None
    blocker = ZipimportBlocker()
    sys.meta_path.insert(0, blocker)
    try:
        import pkgutil as fresh_pkgutil
        assert fresh_pkgutil is not None
        assert hasattr(fresh_pkgutil, 'get_importer')
        assert hasattr(fresh_pkgutil, 'iter_importer_modules')
        assert hasattr(fresh_pkgutil, 'iter_modules')
        assert hasattr(fresh_pkgutil, 'walk_packages')
    finally:
        if blocker in sys.meta_path:
            sys.meta_path.remove(blocker)
        if 'pkgutil' in sys.modules:
            del sys.modules['pkgutil']
        if saved_zipimport is not None:
            sys.modules['zipimport'] = saved_zipimport
        if saved_pkgutil is not None:
            sys.modules['pkgutil'] = saved_pkgutil

# === Segment 14 ===
import pytest
import pkgutil
import os
import sys
import tempfile
import uuid

def test_walk_packages_import_error_calls_onerror_s14_1():
    """
    Execute line 80 of pkgutil.walk_packages:

        except ImportError:
            if onerror is not None:   # <-- line 80
                onerror(info.name)

    To reach line 80 we need BOTH:
      (a) iter_modules to report a module with ispkg=True, and
      (b) __import__(info.name) to raise ImportError.

    We create a real package directory (containing __init__.py) so that
    iter_modules reports ispkg=True, but we deliberately do NOT add its
    parent directory to sys.path.  As a result, __import__ raises
    ModuleNotFoundError (a subclass of ImportError), which enters the
    `except ImportError:` block and executes line 80.
    """
    pkg_name = 'testpkg_' + uuid.uuid4().hex[:8]
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_dir = os.path.join(tmpdir, pkg_name)
        os.makedirs(pkg_dir)
        with open(os.path.join(pkg_dir, '__init__.py'), 'w') as f:
            f.write('')
        sys.modules.pop(pkg_name, None)
        assert tmpdir not in sys.path
        errors = []

        def onerror(name):
            errors.append(name)
        modules = list(pkgutil.walk_packages([tmpdir], onerror=onerror))
        found = [m for m in modules if m.name == pkg_name]
        assert found, f'Expected walk_packages to discover {pkg_name!r}; got {[m.name for m in modules]!r}'
        assert found[0].ispkg is True, f'Expected {pkg_name!r} to be reported as a package'
        assert pkg_name in errors, f'Expected onerror to be called with {pkg_name!r}; got {errors!r}'
        sys.modules.pop(pkg_name, None)

# === Segment 15 ===
import sys
import tempfile
import pkgutil

class FakeFinder:
    """A finder that has find_loader but NOT find_spec.

    This forces pkgutil.extend_path to take the `elif hasattr(finder,
    'find_loader')` branch (line 384) instead of the `if hasattr(finder,
    'find_spec')` branch.
    """

    def __init__(self, path):
        self.path = path

    def find_loader(self, fullname):
        return (None, [self.path + '/portion'])

def test_extend_path_reaches_find_loader_s15_1():
    """
    Execute pkgutil.extend_path line 384:
        elif hasattr(finder, 'find_loader'):

    We register a custom path hook that returns a finder object which
    lacks `find_spec` but provides `find_loader`.  This flips the
    diverging condition at line 379 so the `elif` at line 384 is taken.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_name = 'mypkg'

        def fake_path_hook(path_item):
            if path_item == tmpdir:
                return FakeFinder(tmpdir)
            raise ImportError
        sys.path_hooks.insert(0, fake_path_hook)
        sys.path_importer_cache.pop(tmpdir, None)
        sys.path.insert(0, tmpdir)
        try:
            result = pkgutil.extend_path([], pkg_name)
            assert isinstance(result, list)
            assert tmpdir + '/portion' in result
        finally:
            sys.path.remove(tmpdir)
            sys.path_hooks.remove(fake_path_hook)
            sys.path_importer_cache.pop(tmpdir, None)

# === Segment 16 ===
import pytest
import pkgutil
import os
import sys
import tempfile
import uuid

def test_walk_packages_seen_returns_true_s16_1():
    """
    Execute line 70 of pkgutil.walk_packages: `return True` inside the
    nested `seen` function.

    The `seen` helper is called for each entry in a package's __path__.
    It returns True only when the same path `p` is passed to it twice
    (i.e. `p in m`).  To force this, we create a real package whose
    __init__.py duplicates the first entry of its own __path__:

        __path__.append(__path__[0])

    When walk_packages imports the package, the modified __path__ now
    contains the same directory twice.  The list comprehension
    `[p for p in path if not seen(p)]` therefore calls seen() twice with
    the identical path, and the second call hits `if p in m:` -> True,
    executing line 70.
    """
    pkg_name = 'testpkg_' + uuid.uuid4().hex[:8]
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_dir = os.path.join(tmpdir, pkg_name)
        os.makedirs(pkg_dir)
        with open(os.path.join(pkg_dir, '__init__.py'), 'w') as f:
            f.write('__path__.append(__path__[0])\n')
        sys.path.insert(0, tmpdir)
        try:
            modules = list(pkgutil.walk_packages([tmpdir]))
            found = [m for m in modules if m.name == pkg_name]
            assert found, f'Expected walk_packages to discover {pkg_name!r}; got {[m.name for m in modules]!r}'
            assert found[0].ispkg is True, f'Expected {pkg_name!r} to be reported as a package'
            imported = sys.modules[pkg_name]
            assert len(imported.__path__) == 2
            assert imported.__path__[0] == imported.__path__[1]
        finally:
            try:
                sys.path.remove(tmpdir)
            except ValueError:
                pass
            sys.modules.pop(pkg_name, None)

# === Segment 17 ===
import os
import sys
import tempfile
import uuid
import pkgutil

def test_walk_packages_onerror_non_import_error_s17_1():
    """
    Execute line 84 of pkgutil.walk_packages: `onerror(info.name)` inside
    the `except Exception:` branch.

    To reach this line we need:
      1. iter_modules to yield a ModuleInfo with ispkg=True.
      2. __import__(info.name) to raise a non-ImportError exception.
      3. onerror to be a callable (not None).

    We create a package whose __init__.py raises a RuntimeError at import
    time, then walk the parent directory with an onerror callback that
    records the offending module name.
    """
    pkg_name = 'testpkg_err_' + uuid.uuid4().hex[:8]
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_dir = os.path.join(tmpdir, pkg_name)
        os.makedirs(pkg_dir)
        with open(os.path.join(pkg_dir, '__init__.py'), 'w') as f:
            f.write('raise RuntimeError("boom from __init__")\n')
        sys.path.insert(0, tmpdir)
        errors = []
        try:
            modules = list(pkgutil.walk_packages([tmpdir], onerror=errors.append))
            found = [m for m in modules if m.name == pkg_name]
            assert found, f'Expected walk_packages to discover {pkg_name!r}; got {[m.name for m in modules]!r}'
            assert found[0].ispkg is True
            assert pkg_name in errors, f'Expected onerror to be called with {pkg_name!r}; got {errors!r}'
        finally:
            try:
                sys.path.remove(tmpdir)
            except ValueError:
                pass
            sys.modules.pop(pkg_name, None)

# === Segment 18 ===
import os
import sys
import tempfile
import uuid
import pytest
import pkgutil

def test_walk_packages_raises_non_import_error_without_onerror_s18_1():
    """
    Execute line 86 of pkgutil.walk_packages: the bare `raise` inside the
    `else:` branch of the `except Exception:` handler.

    To reach this line we need:
      1. iter_modules to yield a ModuleInfo with ispkg=True.
      2. __import__(info.name) to raise a non-ImportError exception.
      3. onerror to be None (the default), so the `else: raise` branch runs.

    We create a package whose __init__.py raises a RuntimeError at import
    time, then walk the parent directory WITHOUT an onerror callback.  The
    RuntimeError must propagate out of the generator.
    """
    pkg_name = 'testpkg_raise_' + uuid.uuid4().hex[:8]
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_dir = os.path.join(tmpdir, pkg_name)
        os.makedirs(pkg_dir)
        with open(os.path.join(pkg_dir, '__init__.py'), 'w') as f:
            f.write('raise RuntimeError("boom from __init__")\n')
        sys.path.insert(0, tmpdir)
        try:
            with pytest.raises(RuntimeError, match='boom from __init__'):
                list(pkgutil.walk_packages([tmpdir]))
        finally:
            try:
                sys.path.remove(tmpdir)
            except ValueError:
                pass
            sys.modules.pop(pkg_name, None)

# === Segment 19 ===
import pkgutil
from pkgutil import iter_importer_modules, ModuleInfo

class FakeImporter_s19:
    """A minimal importer that exposes an ``iter_modules`` method.

    Because this class is not registered with the ``iter_importer_modules``
    singledispatch registry (unlike ``FileFinder``), calling
    ``iter_importer_modules`` on it falls through to the base implementation,
    which then reaches ``return importer.iter_modules(prefix)`` (line 126).
    """

    def __init__(self, modules):
        self._modules = list(modules)

    def iter_modules(self, prefix=''):
        for name, ispkg in self._modules:
            yield (prefix + name, ispkg)

def test_iter_importer_modules_calls_importer_iter_modules_s19_1():
    fake = FakeImporter_s19([('alpha', False), ('beta', True)])
    results = list(iter_importer_modules(fake, prefix='pre.'))
    assert results == [('pre.alpha', False), ('pre.beta', True)]

def test_iter_importer_modules_via_public_iter_modules_s19_2(monkeypatch):
    """Also drive line 126 through the public ``pkgutil.iter_modules`` API."""
    fake = FakeImporter_s19([('gamma', False), ('delta', True)])
    monkeypatch.setattr(pkgutil, 'get_importer', lambda path: fake)
    results = list(pkgutil.iter_modules(['/some/fake/path'], prefix='p.'))
    assert [r.name for r in results] == ['p.gamma', 'p.delta']
    assert all((isinstance(r, ModuleInfo) for r in results))
    assert results[0].ispkg is False
    assert results[1].ispkg is True

# === Segment 20 ===
import os
import sys
import zipfile
import tempfile
import shutil
import pytest
from importlib.machinery import FileFinder
import zipimport

def test_iter_zipimport_modules_yields_packages_and_modules_s20_1():
    """Regression test for iter_zipimport_modules handling of zip archives.

    Creates a zip file containing a package (pkg/__init__.py), a nested
    module (pkg/nested.py), and a top-level module (topmodule.py), then
    verifies that iter_zipimport_modules yields the expected (name, ispkg)
    tuples.
    """
    tmpdir = tempfile.mkdtemp()
    try:
        zip_path = os.path.join(tmpdir, 'test_archive.zip')
        with zipfile.ZipFile(zip_path, 'w') as zf:
            zf.writestr('pkg/__init__.py', '')
            zf.writestr('pkg/nested.py', '')
            zf.writestr('topmodule.py', '')
        importer = zipimport.zipimporter(zip_path)
        import importlib
        mod = None
        for name in ('pkgutil',):
            try:
                mod = importlib.import_module(name)
                break
            except ImportError:
                continue
        assert mod is not None, 'Could not import module under test'
        results = list(mod.iter_zipimport_modules(importer, ''))
        assert ('pkg', True) in results
        assert ('topmodule', False) in results
        assert ('nested', False) not in results
        assert ('pkg.nested', False) not in results
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

def test_iter_zipimport_modules_with_prefix_s20_2():
    """Verify iter_zipimport_modules respects the importer prefix."""
    tmpdir = tempfile.mkdtemp()
    try:
        zip_path = os.path.join(tmpdir, 'test_archive2.zip')
        with zipfile.ZipFile(zip_path, 'w') as zf:
            zf.writestr('pkg/__init__.py', '')
            zf.writestr('pkg/nested.py', '')
            zf.writestr('topmodule.py', '')
        importer = zipimport.zipimporter(zip_path)
        import importlib
        mod = importlib.import_module('pkgutil')
        results = list(mod.iter_zipimport_modules(importer, 'prefix.'))
        assert ('prefix.pkg', True) in results
        assert ('prefix.topmodule', False) in results
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

# === Segment 21 ===
import os
import tempfile
import zipfile
import shutil
import pytest
import pkgutil
zipimport = pytest.importorskip('zipimport')

def test_iter_zipimport_modules_executes_continue_on_prefix_mismatch_s21_1():
    """Execute line 186: continue when fn does not start with importer.prefix.

    Strategy:
    1. Create a zip archive containing a subdirectory 'subpkg/' with
       __init__.py and mod.py, plus a top-level module 'topmodule.py'.
    2. Create a zipimporter pointing into 'subpkg' so that
       importer.prefix == 'subpkg/'.
    3. The zip directory cache contains ALL entries, including
       'topmodule.py', which does NOT start with 'subpkg/'.
    4. Calling iter_zipimport_modules iterates over all entries; for
       'topmodule.py' the startswith check fails and line 186 executes.
    """
    if not hasattr(pkgutil, 'iter_zipimport_modules'):
        pytest.skip('pkgutil.iter_zipimport_modules not available')
    with tempfile.TemporaryDirectory() as tmpdir:
        zip_path = os.path.join(tmpdir, 'test_modules.zip')
        with zipfile.ZipFile(zip_path, 'w') as zf:
            zf.writestr('subpkg/__init__.py', '')
            zf.writestr('subpkg/mod.py', 'x = 1\n')
            zf.writestr('topmodule.py', 'value = 42\n')
        importer = zipimport.zipimporter(zip_path + os.sep + 'subpkg')
        assert importer.prefix, 'importer.prefix should be non-empty'
        dirlist = zipimport._zip_directory_cache[importer.archive]
        assert any((not fn.startswith(importer.prefix) for fn in dirlist)), 'Need at least one entry that does not start with the prefix'
        results = list(pkgutil.iter_zipimport_modules(importer, prefix=''))
        assert ('mod', False) in results
        assert ('topmodule', False) not in results

# === Segment 22 ===
import importlib.util
import sys
import types
import warnings
import pkgutil

def test_get_loader_reaches_fullname_line_s22_1(monkeypatch):
    """Test that get_loader reaches line 288 (fullname = module.__name__)."""
    module = types.ModuleType('pkgutil_test_module_with_spec')
    module.__loader__ = None
    module.__spec__ = object()
    mock_loader = object()

    class MockSpec:
        loader = mock_loader
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: MockSpec())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = pkgutil.get_loader(module)
    assert result is mock_loader

# === Segment 23 ===
import pkgutil

def test_extend_path_returns_path_unchanged_when_not_a_list_s23_1():
    """
    Execute line 355: `return path`.

    Line 355 is inside the branch:

        if not isinstance(path, list):
            # This could happen e.g. when this is called from inside a
            # frozen package.  Return the path unchanged in that case.
            return path

    To reach it, `path` must NOT be a list.  We pass a string, which makes
    `not isinstance(path, list)` evaluate to True, so the function returns
    the path unchanged at line 355.
    """
    path = '/tmp/some_pkg_dir'
    name = 'some_pkg'
    result = pkgutil.extend_path(path, name)
    assert result is path
    assert result == '/tmp/some_pkg_dir'

def test_extend_path_returns_none_unchanged_when_not_a_list_s23_2():
    """
    A second variant that also executes line 355, using `None` as the path.
    """
    path = None
    name = 'some_pkg'
    result = pkgutil.extend_path(path, name)
    assert result is None

# === Segment 24 ===
import sys
import pkgutil

def test_extend_path_skips_non_string_entries_s24_1():
    """
    Test that pkgutil.extend_path executes the `continue` statement on
    line 374 when sys.path contains a non-string entry.

    The target line is:

        for dir in search_path:
            if not isinstance(dir, str):
                continue   # <-- line 374

    In the original test case, sys.path only contains strings, so the
    `continue` is never reached.  Here we insert a non-string sentinel
    into sys.path so that the very first iteration of the loop hits the
    `continue`.
    """
    sentinel = object()
    sys.path.insert(0, sentinel)
    try:
        result = pkgutil.extend_path([], 'mypkg')
        assert isinstance(result, list)
        assert result == []
        assert sentinel not in result
    finally:
        sys.path.remove(sentinel)
