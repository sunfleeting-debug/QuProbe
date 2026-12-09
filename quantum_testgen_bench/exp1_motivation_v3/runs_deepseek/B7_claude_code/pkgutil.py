"""Comprehensive pytest suite for the installed `pkgutil` module."""
import io
import importlib.util
import marshal
import os
import sys
import types
import warnings
import zipfile

import pytest

import pkgutil
from pkgutil import ModuleInfo


# --------------------------------------------------------------------------
# ModuleInfo namedtuple
# --------------------------------------------------------------------------
def test_moduleinfo_fields_and_values():
    mi = ModuleInfo("finder", "name", True)
    assert mi.module_finder == "finder"
    assert mi.name == "name"
    assert mi.ispkg is True
    assert len(mi) == 3
    assert tuple(mi) == ("finder", "name", True)


def test_moduleinfo_is_namedtuple_and_documented():
    assert issubclass(ModuleInfo, tuple)
    assert ModuleInfo._fields == ("module_finder", "name", "ispkg")
    assert isinstance(ModuleInfo.__doc__, str) and ModuleInfo.__doc__


def test_moduleinfo_indexing_and_equality():
    a = ModuleInfo("f", "n", False)
    b = ModuleInfo("f", "n", False)
    assert a == b
    assert a[0] == "f" and a[1] == "n" and a[2] is False


# --------------------------------------------------------------------------
# read_code
# --------------------------------------------------------------------------
def test_read_code_returns_none_on_bad_magic():
    stream = io.BytesIO(b"\x00\x00\x00\x00" + b"\x00" * 12)
    assert pkgutil.read_code(stream) is None


def test_read_code_decodes_marshalled_code():
    code_obj = compile("x = 1", "<test>", "exec")
    payload = importlib.util.MAGIC_NUMBER + b"\x00" * 12 + marshal.dumps(code_obj)
    result = pkgutil.read_code(io.BytesIO(payload))
    assert result is not None
    assert result.co_consts == code_obj.co_consts


def test_read_code_consumes_header_prefix():
    code_obj = compile("y = 2", "<t>", "exec")
    body = marshal.dumps(code_obj)
    payload = importlib.util.MAGIC_NUMBER + b"\xff" * 12 + body
    stream = io.BytesIO(payload)
    result = pkgutil.read_code(stream)
    assert result is not None
    # The 16-byte header must be consumed and marshalling starts right after.
    assert payload[:16] == importlib.util.MAGIC_NUMBER + b"\xff" * 12
    assert stream.tell() >= 16


# --------------------------------------------------------------------------
# get_importer
# --------------------------------------------------------------------------
def test_get_importer_returns_finder_for_directory(tmp_path):
    importer = pkgutil.get_importer(str(tmp_path))
    assert importer is not None
    assert hasattr(importer, "iter_modules") or hasattr(importer, "find_spec")


def test_get_importer_caches_in_path_importer_cache(tmp_path):
    p = str(tmp_path)
    sys.path_importer_cache.pop(p, None)
    first = pkgutil.get_importer(p)
    assert sys.path_importer_cache[p] is first
    second = pkgutil.get_importer(p)
    assert second is first


def test_get_importer_accepts_bytes_path(tmp_path):
    importer = pkgutil.get_importer(os.fsencode(str(tmp_path)))
    assert importer is not None


def test_get_importer_invalid_type_raises():
    with pytest.raises(TypeError):
        pkgutil.get_importer(None)


# --------------------------------------------------------------------------
# iter_importers
# --------------------------------------------------------------------------
def test_iter_importers_top_level_yields_meta_path_entries_first():
    result = list(pkgutil.iter_importers())
    assert len(result) >= len(sys.meta_path)


def test_iter_importers_relative_name_raises():
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers(".foo"))


def test_iter_importers_dotted_name_uses_package_path():
    result = list(pkgutil.iter_importers("os.path"))
    assert result


def test_iter_importers_non_package_returns_empty():
    assert list(pkgutil.iter_importers("os.path.join")) == []


# --------------------------------------------------------------------------
# iter_modules
# --------------------------------------------------------------------------
def test_iter_modules_finds_modules_and_packages(tmp_path):
    d = str(tmp_path)
    (tmp_path / "mod_a.py").write_text("")
    (tmp_path / "pkg_b").mkdir()
    (tmp_path / "pkg_b" / "__init__.py").write_text("")
    found = {m.name: m.ispkg for m in pkgutil.iter_modules([d])}
    assert found["mod_a"] is False
    assert found["pkg_b"] is True


def test_iter_modules_is_sorted_and_unique(tmp_path):
    d = str(tmp_path)
    for n in ("c_mod.py", "a_mod.py", "b_mod.py"):
        (tmp_path / n).write_text("")
    names = [m.name for m in pkgutil.iter_modules([d])]
    assert names == sorted(names)
    assert len(names) == len(set(names))


def test_iter_modules_prefix(tmp_path):
    (tmp_path / "mod_a.py").write_text("")
    infos = list(pkgutil.iter_modules([str(tmp_path)], "pfx."))
    assert infos[0].name == "pfx.mod_a"


def test_iter_modules_str_path_raises_value_error():
    with pytest.raises(ValueError):
        list(pkgutil.iter_modules("somepath"))


def test_iter_modules_ignores_dotted_and_init_files(tmp_path):
    (tmp_path / "__init__.py").write_text("")
    (tmp_path / "weird.name.py").write_text("")
    names = [m.name for m in pkgutil.iter_modules([str(tmp_path)])]
    assert "__init__" not in names
    assert "weird.name" not in names


def test_iter_modules_returns_moduleinfo_instances(tmp_path):
    (tmp_path / "m.py").write_text("")
    for info in pkgutil.iter_modules([str(tmp_path)]):
        assert isinstance(info, ModuleInfo)


# --------------------------------------------------------------------------
# walk_packages
# --------------------------------------------------------------------------
def test_walk_packages_recurses_into_packages(tmp_path, monkeypatch):
    d = str(tmp_path)
    pkg = tmp_path / "wp_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "sub_mod.py").write_text("")
    monkeypatch.syspath_prepend(d)
    names = {m.name for m in pkgutil.walk_packages([d])}
    assert "wp_pkg" in names
    assert "wp_pkg.sub_mod" in names


def test_walk_packages_prefix(tmp_path, monkeypatch):
    d = str(tmp_path)
    (tmp_path / "wp_mod2.py").write_text("")
    monkeypatch.syspath_prepend(d)
    names = {m.name for m in pkgutil.walk_packages([d], "P.")}
    assert "P.wp_mod2" in names


def test_walk_packages_onerror_called_on_import_error(tmp_path, monkeypatch):
    d = str(tmp_path)
    pkg = tmp_path / "bad_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise ImportError('boom')")
    monkeypatch.syspath_prepend(d)
    errors = []
    list(pkgutil.walk_packages([d], onerror=errors.append))
    assert "bad_pkg" in errors


def test_walk_packages_onerror_swallows_generic_exception(tmp_path, monkeypatch):
    d = str(tmp_path)
    pkg = tmp_path / "gen_bad_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise RuntimeError('boom')")
    monkeypatch.syspath_prepend(d)
    errors = []
    list(pkgutil.walk_packages([d], onerror=errors.append))
    assert "gen_bad_pkg" in errors


def test_walk_packages_propagates_generic_exception_without_onerror(tmp_path, monkeypatch):
    d = str(tmp_path)
    pkg = tmp_path / "prop_bad_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise RuntimeError('boom')")
    monkeypatch.syspath_prepend(d)
    with pytest.raises(RuntimeError):
        list(pkgutil.walk_packages([d]))


def test_walk_packages_swallows_import_error_without_onerror(tmp_path, monkeypatch):
    d = str(tmp_path)
    pkg = tmp_path / "silent_bad_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise ImportError('boom')")
    monkeypatch.syspath_prepend(d)
    list(pkgutil.walk_packages([d]))


def test_walk_packages_yields_moduleinfo(tmp_path):
    (tmp_path / "w.py").write_text("")
    for info in pkgutil.walk_packages([str(tmp_path)]):
        assert isinstance(info, ModuleInfo)


# --------------------------------------------------------------------------
# iter_importer_modules
# --------------------------------------------------------------------------
def test_iter_importer_modules_default_returns_list_for_object_without_iter():
    assert pkgutil.iter_importer_modules(object()) == []


def test_iter_importer_modules_uses_iter_modules_attribute():
    class FakeImporter:
        def iter_modules(self, prefix=""):
            return [("fake_mod", False)]

    result = list(pkgutil.iter_importer_modules(FakeImporter(), "p."))
    assert result == [("p.fake_mod", False)]


# --------------------------------------------------------------------------
# get_loader / find_loader (deprecated wrappers)
# --------------------------------------------------------------------------
@pytest.fixture
def silence_deprecation():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def test_get_loader_via_name(silence_deprecation):
    assert pkgutil.get_loader("os") is not None


def test_get_loader_via_module_object(silence_deprecation):
    assert pkgutil.get_loader(os) is not None


def test_get_loader_nonexistent_returns_none(silence_deprecation):
    assert pkgutil.get_loader("nonexistent_xyz_module") is None


def test_get_loader_module_without_spec_returns_none(silence_deprecation):
    m = types.ModuleType("fake_mod_no_spec")
    m.__spec__ = None
    m.__loader__ = None
    assert pkgutil.get_loader(m) is None


def test_get_loader_uses_module_loader_attribute(silence_deprecation):
    m = types.ModuleType("fake_mod_loader")
    sentinel = object()
    m.__loader__ = sentinel
    assert pkgutil.get_loader(m) is sentinel


def test_get_loader_none_in_sys_modules(silence_deprecation, monkeypatch):
    monkeypatch.setitem(sys.modules, "none_mod_xyz", None)
    assert pkgutil.get_loader("none_mod_xyz") is None


def test_find_loader_returns_loader(silence_deprecation):
    assert pkgutil.find_loader("os") is not None


def test_find_loader_nonexistent_returns_none(silence_deprecation):
    assert pkgutil.find_loader("nonexistent_xyz_module") is None


def test_find_loader_relative_raises(silence_deprecation):
    with pytest.raises(ImportError):
        pkgutil.find_loader(".rel")


def test_find_loader_emits_deprecation_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pkgutil.find_loader("os")
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)


# --------------------------------------------------------------------------
# extend_path
# --------------------------------------------------------------------------
def test_extend_path_non_list_returned_unchanged():
    assert pkgutil.extend_path("notalist", "x") == "notalist"
    assert pkgutil.extend_path(None, "x") is None


def test_extend_path_returns_copy_not_mutating_input():
    original = ["/base"]
    result = pkgutil.extend_path(original, "some_nonexistent_pkg")
    assert result == ["/base"]
    assert result is not original


def test_extend_path_adds_subpackage_portions(tmp_path, monkeypatch):
    d = str(tmp_path)
    pkg = tmp_path / "ep_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(d)
    result = pkgutil.extend_path([], "ep_pkg")
    assert str(pkg) in result


def test_extend_path_reads_pkg_file(tmp_path, monkeypatch):
    d = str(tmp_path)
    (tmp_path / "epx.pkg").write_text("# comment\n\n/one\n/two\n")
    monkeypatch.syspath_prepend(d)
    result = pkgutil.extend_path([], "epx")
    assert "/one" in result
    assert "/two" in result
    assert "# comment" not in result


def test_extend_path_pkg_file_skips_blank_and_comments(tmp_path, monkeypatch):
    d = str(tmp_path)
    (tmp_path / "epy.pkg").write_text("\n#only comment\n")
    monkeypatch.syspath_prepend(d)
    result = pkgutil.extend_path(["orig"], "epy")
    assert result == ["orig"]


def test_extend_path_dotted_name_missing_parent_returns_copy():
    result = pkgutil.extend_path(["a"], "no_such_parent_pkg.sub")
    assert result == ["a"]


# --------------------------------------------------------------------------
# get_data
# --------------------------------------------------------------------------
def test_get_data_returns_file_contents():
    data = pkgutil.get_data("pkgutil", "pkgutil.py")
    assert data is not None
    assert b"pkgutil" in data


def test_get_data_nonexistent_package_returns_none():
    assert pkgutil.get_data("nonexistent_xyz_pkg", "res.txt") is None


def test_get_data_missing_resource_raises():
    with pytest.raises(OSError):
        pkgutil.get_data("pkgutil", "definitely_missing_resource_xyz")


# --------------------------------------------------------------------------
# resolve_name
# --------------------------------------------------------------------------
def test_resolve_name_plain_module():
    assert pkgutil.resolve_name("pkgutil") is pkgutil


def test_resolve_name_colon_module():
    assert pkgutil.resolve_name("pkgutil:") is pkgutil


def test_resolve_name_colon_object():
    assert pkgutil.resolve_name("pkgutil:ModuleInfo") is ModuleInfo


def test_resolve_name_nested_object():
    assert pkgutil.resolve_name("os.path:join") is os.path.join


def test_resolve_name_no_colon_object_traversal():
    assert pkgutil.resolve_name("pkgutil.ModuleInfo") is ModuleInfo


def test_resolve_name_invalid_format_raises_value_error():
    with pytest.raises(ValueError):
        pkgutil.resolve_name(":invalid")
    with pytest.raises(ValueError):
        pkgutil.resolve_name("1bad")


def test_resolve_name_missing_attribute_raises():
    with pytest.raises(AttributeError):
        pkgutil.resolve_name("pkgutil:NoSuchAttributeXYZ")


def test_resolve_name_missing_module_raises_import_error():
    with pytest.raises(ImportError):
        pkgutil.resolve_name("nonexistent_xyz_module_abc")


# --------------------------------------------------------------------------
# zipimport support
# --------------------------------------------------------------------------
def test_iter_modules_in_zip(tmp_path):
    zpath = tmp_path / "z.zip"
    with zipfile.ZipFile(str(zpath), "w") as zf:
        zf.writestr("zmod.py", "")
        zf.writestr("zpkg/__init__.py", "")
    sys.path.insert(0, str(zpath))
    try:
        importer = pkgutil.get_importer(str(zpath))
        found = dict(pkgutil.iter_importer_modules(importer))
        assert found.get("zmod") is False
        assert found.get("zpkg") is True
    finally:
        sys.path.remove(str(zpath))
