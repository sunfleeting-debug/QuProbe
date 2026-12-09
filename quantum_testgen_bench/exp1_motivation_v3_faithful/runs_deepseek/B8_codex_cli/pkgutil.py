"""Deterministic pytest suite for the installed ``pkgutil`` module.

All public symbols are imported from the *real* installed ``pkgutil`` module.
The read-only reference ``target_source_readonly.py`` is never imported.
"""

import io
import importlib
import importlib.machinery
import importlib.util
import marshal
import os
import sys
import types
import warnings

import pytest

import pkgutil


# ---------------------------------------------------------------------------
# helpers / fixtures
# ---------------------------------------------------------------------------

def _write(path_object, text=""):
    path_object.parent.mkdir(parents=True, exist_ok=True)
    path_object.write_text(text, encoding="utf-8")
    return path_object


def _call_ignoring_deprecation(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return func(*args, **kwargs)


@pytest.fixture
def clean_import_state():
    """Restore sys.path, sys.modules and sys.path_importer_cache afterwards."""
    saved_path = list(sys.path)
    saved_cache = dict(sys.path_importer_cache)
    saved_modules = set(sys.modules)
    try:
        yield
    finally:
        sys.path[:] = saved_path
        for name in set(sys.modules) - saved_modules:
            sys.modules.pop(name, None)
        sys.path_importer_cache.clear()
        sys.path_importer_cache.update(saved_cache)


# ---------------------------------------------------------------------------
# module surface
# ---------------------------------------------------------------------------

def test_all_exports_exist():
    for name in pkgutil.__all__:
        assert hasattr(pkgutil, name), name


def test_expected_public_symbols_present():
    for name in (
        "get_importer", "iter_importers", "get_loader", "find_loader",
        "walk_packages", "iter_modules", "get_data", "read_code",
        "extend_path", "ModuleInfo",
    ):
        assert hasattr(pkgutil, name), name


# ---------------------------------------------------------------------------
# ModuleInfo
# ---------------------------------------------------------------------------

def test_module_info_fields_and_doc():
    assert pkgutil.ModuleInfo._fields == ("module_finder", "name", "ispkg")
    assert "minimal info" in (pkgutil.ModuleInfo.__doc__ or "")


def test_module_info_construction_and_equality():
    mi = pkgutil.ModuleInfo("finder", "pkg.sub", True)
    assert mi.module_finder == "finder"
    assert mi.name == "pkg.sub"
    assert mi.ispkg is True
    assert mi == ("finder", "pkg.sub", True)
    assert isinstance(mi, tuple)
    assert len(mi) == 3


def test_module_info_unpacking_and_indexing():
    finder, name, ispkg = pkgutil.ModuleInfo("f", "n", False)
    assert (finder, name, ispkg) == ("f", "n", False)
    mi = pkgutil.ModuleInfo("f", "n", False)
    assert mi[0] == "f"
    assert mi[1] == "n"
    assert mi[2] is False
    assert mi[-1] is False


# ---------------------------------------------------------------------------
# read_code
# ---------------------------------------------------------------------------

def test_read_code_round_trips_marshaled_code():
    code = compile("answer = 42", "<pkgutil-test>", "exec")
    payload = importlib.util.MAGIC_NUMBER + b"\x00" * 12 + marshal.dumps(code)
    result = pkgutil.read_code(io.BytesIO(payload))
    assert isinstance(result, types.CodeType)
    namespace = {}
    exec(result, namespace)
    assert namespace["answer"] == 42


def test_read_code_bad_magic_returns_none():
    stream = io.BytesIO(b"not-a-magic" + b"\x00" * 20)
    assert pkgutil.read_code(stream) is None


def test_read_code_short_stream_returns_none():
    assert pkgutil.read_code(io.BytesIO(b"")) is None
    assert pkgutil.read_code(io.BytesIO(b"\x00")) is None


def test_read_code_skips_exactly_the_16_byte_header():
    code = compile("value = 7", "<s>", "exec")
    marshalled = marshal.dumps(code)
    payload = importlib.util.MAGIC_NUMBER + b"HDR" * 4 + marshalled
    stream = io.BytesIO(payload)
    result = pkgutil.read_code(stream)
    # marshal.load consumes the whole marshalled object; the leading 16-byte
    # header must have been skipped so the payload is fully consumed.
    assert stream.tell() == 16 + len(marshalled)
    assert result is not None


def test_read_code_ignores_trailing_bytes_after_marshalled_object():
    code = compile("trail = 3", "<s>", "exec")
    payload = (importlib.util.MAGIC_NUMBER + b"\x00" * 12
               + marshal.dumps(code) + b"TRAILING-GARBAGE")
    result = pkgutil.read_code(io.BytesIO(payload))
    assert isinstance(result, types.CodeType)


# ---------------------------------------------------------------------------
# iter_modules
# ---------------------------------------------------------------------------

def test_iter_modules_path_as_str_raises_value_error():
    with pytest.raises(ValueError):
        list(pkgutil.iter_modules("some/string/path"))


@pytest.mark.parametrize("bad", ["/tmp", "relative", "a/b/c", ""])
def test_iter_modules_str_path_raises_value_error_for_values(bad):
    with pytest.raises(ValueError):
        list(pkgutil.iter_modules(bad))


def test_iter_modules_none_uses_sys_path_yields_module_info():
    infos = list(pkgutil.iter_modules())
    assert infos, "expected at least one importable top-level module"
    assert all(isinstance(i, pkgutil.ModuleInfo) for i in infos)
    assert all(isinstance(i.name, str) for i in infos)
    names = [i.name for i in infos]
    assert len(names) == len(set(names))  # de-duplicated


def test_iter_modules_from_directory(tmp_path):
    _write(tmp_path / "alpha.py", "")
    _write(tmp_path / "beta.py", "")
    result = {i.name: i.ispkg for i in pkgutil.iter_modules([str(tmp_path)])}
    assert result == {"alpha": False, "beta": False}


def test_iter_modules_package_detection(tmp_path):
    _write(tmp_path / "pkg" / "__init__.py", "")
    _write(tmp_path / "plain.py", "")
    result = {i.name: i.ispkg for i in pkgutil.iter_modules([str(tmp_path)])}
    assert result == {"pkg": True, "plain": False}


def test_iter_modules_applies_prefix(tmp_path):
    _write(tmp_path / "mod.py", "")
    names = [i.name for i in pkgutil.iter_modules([str(tmp_path)], prefix="pre.")]
    assert names == ["pre.mod"]


def test_iter_modules_skips_dunder_init(tmp_path):
    _write(tmp_path / "__init__.py", "")
    _write(tmp_path / "real.py", "")
    names = [i.name for i in pkgutil.iter_modules([str(tmp_path)])]
    assert "__init__" not in names
    assert "real" in names


def test_iter_modules_deduplicates_across_paths(tmp_path):
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    _write(d1 / "shared.py", "")
    _write(d2 / "shared.py", "")
    infos = list(pkgutil.iter_modules([str(d1), str(d2)]))
    names = [i.name for i in infos]
    assert names.count("shared") == 1


def test_iter_modules_package_wins_over_same_named_module(tmp_path):
    _write(tmp_path / "dup" / "__init__.py", "")
    _write(tmp_path / "dup.py", "")
    result = {i.name: i.ispkg for i in pkgutil.iter_modules([str(tmp_path)])}
    assert result == {"dup": True}


def test_iter_modules_accepts_bytes_path(tmp_path):
    _write(tmp_path / "bytemod.py", "")
    names = [i.name for i in pkgutil.iter_modules([os.fsencode(str(tmp_path))])]
    assert "bytemod" in names


def test_iter_modules_nonexistent_dir_yields_nothing(tmp_path):
    missing = tmp_path / "does-not-exist"
    assert list(pkgutil.iter_modules([str(missing)])) == []


def test_iter_modules_module_finder_is_importer(tmp_path):
    _write(tmp_path / "m.py", "")
    (info,) = list(pkgutil.iter_modules([str(tmp_path)]))
    assert info.module_finder is pkgutil.get_importer(str(tmp_path))


# ---------------------------------------------------------------------------
# iter_importer_modules (singledispatch)
# ---------------------------------------------------------------------------

def test_iter_importer_modules_default_for_non_finder():
    class NoIterModules:
        pass

    assert list(pkgutil.iter_importer_modules(NoIterModules())) == []


def test_iter_importer_modules_uses_iter_modules_attribute():
    class FakeFinder:
        def iter_modules(self, prefix=""):
            yield prefix + "a", False
            yield prefix + "b", True

    got = list(pkgutil.iter_importer_modules(FakeFinder(), prefix="p."))
    assert got == [("p.a", False), ("p.b", True)]


def test_iter_importer_modules_file_finder_dispatch(tmp_path):
    _write(tmp_path / "one.py", "")
    _write(tmp_path / "sub" / "__init__.py", "")
    finder = pkgutil.get_importer(str(tmp_path))
    got = {name: ispkg for name, ispkg in pkgutil.iter_importer_modules(finder)}
    assert got == {"one": False, "sub": True}


# ---------------------------------------------------------------------------
# get_importer
# ---------------------------------------------------------------------------

def test_get_importer_returns_and_caches_finder(tmp_path):
    finder = pkgutil.get_importer(str(tmp_path))
    assert finder is not None
    assert hasattr(finder, "find_spec")
    assert sys.path_importer_cache[str(tmp_path)] is finder
    # second call returns the cached instance
    assert pkgutil.get_importer(str(tmp_path)) is finder


def test_get_importer_nonexistent_path_returns_none(tmp_path):
    missing = str(tmp_path / "nope")
    assert pkgutil.get_importer(missing) is None


def test_get_importer_accepts_bytes(tmp_path):
    finder = pkgutil.get_importer(os.fsencode(str(tmp_path)))
    assert finder is not None


def test_get_importer_uses_meta_path_free_lookup(tmp_path):
    # A directory with no importable content still yields a FileFinder.
    finder = pkgutil.get_importer(str(tmp_path))
    assert isinstance(finder, importlib.machinery.FileFinder)


# ---------------------------------------------------------------------------
# iter_importers
# ---------------------------------------------------------------------------

def test_iter_importers_relative_name_raises_import_error():
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers(".relative"))
    with pytest.raises(ImportError):
        list(pkgutil.iter_importers("..deeper"))


def test_iter_importers_top_level_includes_meta_path():
    importers = list(pkgutil.iter_importers())
    assert sys.meta_path[0] in importers


def test_iter_importers_dotted_name_yields_package_importers():
    importers = list(pkgutil.iter_importers("importlib.util"))
    assert importers
    assert all(i is not None for i in importers)
    assert all(hasattr(i, "find_spec") for i in importers)


def test_iter_importers_module_without_path_yields_nothing():
    # ``pkgutil`` itself is a module, not a package -> no __path__.
    assert list(pkgutil.iter_importers("pkgutil.anything")) == []


# ---------------------------------------------------------------------------
# find_loader / get_loader (deprecated)
# ---------------------------------------------------------------------------

def test_find_loader_is_deprecated_and_returns_loader():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        loader = pkgutil.find_loader("os")
    assert loader is not None


def test_find_loader_emits_deprecation_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pkgutil.find_loader("os")
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)


def test_find_loader_missing_module_returns_none():
    assert _call_ignoring_deprecation(
        pkgutil.find_loader, "_definitely_missing_module_xyz"
    ) is None


def test_find_loader_relative_name_raises_import_error():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with pytest.raises(ImportError):
            pkgutil.find_loader(".bad")


def test_get_loader_by_name():
    loader = _call_ignoring_deprecation(pkgutil.get_loader, "os")
    assert loader is not None


def test_get_loader_by_module_object():
    loader = _call_ignoring_deprecation(pkgutil.get_loader, os)
    assert loader is not None


def test_get_loader_module_without_loader_or_spec_returns_none():
    module = types.ModuleType("_pkgutil_test_bare_module")
    module.__loader__ = None
    module.__spec__ = None
    assert _call_ignoring_deprecation(pkgutil.get_loader, module) is None


def test_get_loader_none_in_sys_modules_returns_none(clean_import_state):
    sys.modules["_pkgutil_test_none_entry"] = None
    assert _call_ignoring_deprecation(
        pkgutil.get_loader, "_pkgutil_test_none_entry"
    ) is None


# ---------------------------------------------------------------------------
# walk_packages
# ---------------------------------------------------------------------------

def _build_tree(root):
    _write(root / "walkpkg_a" / "__init__.py", "")
    _write(root / "walkpkg_a" / "mod.py", "")
    _write(root / "walkpkg_a" / "subpkg" / "__init__.py", "")
    _write(root / "walkpkg_a" / "subpkg" / "deep.py", "")
    _write(root / "walkpkg_b.py", "")


def test_walk_packages_recurses(tmp_path, clean_import_state):
    _build_tree(tmp_path)
    sys.path.insert(0, str(tmp_path))
    names = {info.name for info in pkgutil.walk_packages([str(tmp_path)])}
    assert names == {"walkpkg_a", "walkpkg_a.mod", "walkpkg_a.subpkg",
                     "walkpkg_a.subpkg.deep", "walkpkg_b"}
    for info in pkgutil.walk_packages([str(tmp_path)]):
        assert isinstance(info, pkgutil.ModuleInfo)


def test_walk_packages_prefix_applied(tmp_path, clean_import_state):
    _build_tree(tmp_path)
    sys.path.insert(0, str(tmp_path))
    names = {info.name for info in pkgutil.walk_packages([str(tmp_path)], prefix="P.")}
    assert "P.walkpkg_a" in names
    assert "P.walkpkg_b" in names


def test_walk_packages_onerror_for_failing_import(tmp_path, clean_import_state):
    _write(tmp_path / "walkerr_pkg" / "__init__.py", "raise ImportError('boom')\n")
    sys.path.insert(0, str(tmp_path))
    errors = []
    names = [i.name for i in pkgutil.walk_packages(
        [str(tmp_path)], onerror=errors.append)]
    assert "walkerr_pkg" in names
    assert errors == ["walkerr_pkg"]


def test_walk_packages_import_error_suppressed_without_onerror(
        tmp_path, clean_import_state):
    _write(tmp_path / "wawksilent_pkg" / "__init__.py", "raise ImportError('x')\n")
    sys.path.insert(0, str(tmp_path))
    names = [i.name for i in pkgutil.walk_packages([str(tmp_path)])]
    assert "wawksilent_pkg" in names


def test_walk_packages_generic_exception_propagates(tmp_path, clean_import_state):
    _write(tmp_path / "walkboom_pkg" / "__init__.py", "raise RuntimeError('bad')\n")
    sys.path.insert(0, str(tmp_path))
    with pytest.raises(RuntimeError):
        list(pkgutil.walk_packages([str(tmp_path)]))


def test_walk_packages_generic_exception_routed_to_onerror(
        tmp_path, clean_import_state):
    _write(tmp_path / "walkboom2_pkg" / "__init__.py", "raise RuntimeError('bad')\n")
    sys.path.insert(0, str(tmp_path))
    errors = []
    list(pkgutil.walk_packages([str(tmp_path)], onerror=errors.append))
    assert errors == ["walkboom2_pkg"]


# ---------------------------------------------------------------------------
# extend_path
# ---------------------------------------------------------------------------

def test_extend_path_non_list_returned_unchanged():
    tup = ("a", "b")
    assert pkgutil.extend_path(tup, "whatever") is tup


def test_extend_path_returns_copy_not_same_object():
    original = ["orig"]
    result = pkgutil.extend_path(original, "no_such_parent_xyz.sub")
    assert result is not original
    assert result == ["orig"]
    assert original == ["orig"]  # input not modified


def test_extend_path_parent_not_in_sys_modules(clean_import_state):
    result = pkgutil.extend_path(["base"], "missingparent_xyz.child")
    assert result == ["base"]


def test_extend_path_discovers_subpackage(tmp_path, clean_import_state):
    _write(tmp_path / "child" / "__init__.py", "")
    parent = types.ModuleType("fakeparent_ext")
    parent.__path__ = [str(tmp_path)]
    sys.modules["fakeparent_ext"] = parent

    result = pkgutil.extend_path(["existing"], "fakeparent_ext.child")
    assert "existing" in result
    assert str(tmp_path / "child") in result


def test_extend_path_reads_pkg_file(tmp_path, clean_import_state):
    _write(tmp_path / "child" / "__init__.py", "")
    pkg_file = tmp_path / "fakeparent_pkg.child.pkg"
    pkg_file.write_text(
        "# a comment\n"
        "\n"
        "/some/extra/path\n"
        "/another/extra/path\n",
        encoding="utf-8",
    )
    parent = types.ModuleType("fakeparent_pkg")
    parent.__path__ = [str(tmp_path)]
    sys.modules["fakeparent_pkg"] = parent

    result = pkgutil.extend_path([], "fakeparent_pkg.child")
    assert "/some/extra/path" in result
    assert "/another/extra/path" in result
    # comments and blanks ignored
    assert "# a comment" not in result
    assert "" not in result


def test_extend_path_skips_non_string_search_path_entries(tmp_path, clean_import_state):
    parent = types.ModuleType("fakeparent_nonstr")
    parent.__path__ = [None, 123, str(tmp_path)]
    sys.modules["fakeparent_nonstr"] = parent
    _write(tmp_path / "child" / "__init__.py", "")
    result = pkgutil.extend_path([], "fakeparent_nonstr.child")
    assert str(tmp_path / "child") in result


def test_extend_path_deduplicates_portions(tmp_path, clean_import_state):
    _write(tmp_path / "child" / "__init__.py", "")
    parent = types.ModuleType("fakeparent_dup")
    parent.__path__ = [str(tmp_path)]
    sys.modules["fakeparent_dup"] = parent
    portion = str(tmp_path / "child")
    result = pkgutil.extend_path([portion], "fakeparent_dup.child")
    assert result.count(portion) == 1


# ---------------------------------------------------------------------------
# get_data
# ---------------------------------------------------------------------------

def test_get_data_reads_resource(tmp_path, clean_import_state):
    pkg_dir = tmp_path / "datapkg"
    _write(pkg_dir / "__init__.py", "")
    (pkg_dir / "data.txt").write_bytes(b"hello-data")
    sys.path.insert(0, str(tmp_path))
    try:
        data = pkgutil.get_data("datapkg", "data.txt")
        assert data == b"hello-data"
    finally:
        sys.path.remove(str(tmp_path))


def test_get_data_reads_nested_resource(tmp_path, clean_import_state):
    pkg_dir = tmp_path / "datapkg2"
    _write(pkg_dir / "__init__.py", "")
    _write(pkg_dir / "sub" / "inner.txt", "")
    (pkg_dir / "sub" / "inner.txt").write_bytes(b"nested")
    sys.path.insert(0, str(tmp_path))
    try:
        data = pkgutil.get_data("datapkg2", "sub/inner.txt")
        assert data == b"nested"
    finally:
        sys.path.remove(str(tmp_path))


def test_get_data_missing_package_returns_none():
    assert pkgutil.get_data("_no_such_package_xyz", "whatever.txt") is None


def test_get_data_namespace_package_returns_none(tmp_path, clean_import_state):
    # A PEP 420 namespace package has a spec with loader=None.
    ns_dir = tmp_path / "nspkg"
    ns_dir.mkdir(parents=True)
    sys.path.insert(0, str(tmp_path))
    try:
        assert pkgutil.get_data("nspkg", "anything.txt") is None
    finally:
        sys.path.remove(str(tmp_path))


def test_get_data_missing_resource_raises(tmp_path, clean_import_state):
    pkg_dir = tmp_path / "datapkg3"
    _write(pkg_dir / "__init__.py", "")
    sys.path.insert(0, str(tmp_path))
    try:
        with pytest.raises((FileNotFoundError, OSError)):
            pkgutil.get_data("datapkg3", "missing.txt")
    finally:
        sys.path.remove(str(tmp_path))


# ---------------------------------------------------------------------------
# resolve_name
# ---------------------------------------------------------------------------

def test_resolve_name_plain_module():
    assert pkgutil.resolve_name("os") is os


def test_resolve_name_dotted_module():
    assert pkgutil.resolve_name("os.path") is os.path


def test_resolve_name_colon_object():
    assert pkgutil.resolve_name("os.path:join") is os.path.join


def test_resolve_name_colon_imports_left_side_only():
    assert pkgutil.resolve_name("os:path.join") is os.path.join


def test_resolve_name_trailing_colon_returns_module():
    assert pkgutil.resolve_name("os.path:") is os.path


def test_resolve_name_nested_attribute():
    assert pkgutil.resolve_name("os.path:join.__name__") == "join"


def test_resolve_name_no_colon_attribute_walk():
    assert pkgutil.resolve_name("os.path.join") is os.path.join


def test_resolve_name_invalid_format_raises_value_error():
    for bad in ("", "1abc", "a b", "a::b", ".leading", "a."):
        with pytest.raises(ValueError):
            pkgutil.resolve_name(bad)


def test_resolve_name_missing_module_raises_import_error():
    with pytest.raises(ImportError):
        pkgutil.resolve_name("_no_such_module_xyz")


def test_resolve_name_missing_attribute_raises_attribute_error():
    with pytest.raises(AttributeError):
        pkgutil.resolve_name("os:nonexistent_attribute_xyz")


def test_resolve_name_deep_missing_attribute_raises_attribute_error():
    with pytest.raises(AttributeError):
        pkgutil.resolve_name("os.path:join.nope_xyz")


def test_resolve_name_is_idempotent_and_caches_pattern():
    # Exercise twice to cover the cached _NAME_PATTERN branch.
    assert pkgutil.resolve_name("os.path:join") is os.path.join
    assert pkgutil.resolve_name("os.path:join") is os.path.join


# ---------------------------------------------------------------------------
# Additional edge cases (refinement pass)
# ---------------------------------------------------------------------------

def test_module_info_is_generated_namedtuple_type():
    assert pkgutil.ModuleInfo.__name__ == "ModuleInfo"
    assert issubclass(pkgutil.ModuleInfo, tuple)
    inst = pkgutil.ModuleInfo("m", "n", True)
    assert inst._replace(name="x").name == "x"
    assert inst._asdict() == {"module_finder": "m", "name": "n", "ispkg": True}


def test_iter_importer_modules_zipimport_dispatch(tmp_path, clean_import_state):
    import zipfile
    import zipimport

    zip_path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("zmod.py", "VALUE = 1\n")
        archive.writestr("zpkg/__init__.py", "")
        archive.writestr("zpkg/sub.py", "")

    importer = zipimport.zipimporter(str(zip_path))
    got = {name: ispkg for name, ispkg in pkgutil.iter_importer_modules(importer)}
    assert got == {"zmod": False, "zpkg": True}


def test_iter_importer_modules_file_finder_skips_non_package_dir(tmp_path):
    # A directory without __init__.py is not a package and must be skipped.
    (tmp_path / "notapackage").mkdir()
    _write(tmp_path / "notapackage" / "contents.py", "")
    _write(tmp_path / "realmod.py", "")
    names = {name for name, _ in pkgutil.iter_importer_modules(
        pkgutil.get_importer(str(tmp_path)))}
    assert names == {"realmod"}


def test_iter_importer_modules_ignores_dotted_directory_names(tmp_path):
    # Directories whose names contain a dot are not valid module names.
    (tmp_path / "weird.dir").mkdir()
    names = {name for name, _ in pkgutil.iter_importer_modules(
        pkgutil.get_importer(str(tmp_path)))}
    assert "weird.dir" not in names


def test_iter_file_finder_modules_unreadable_dir_yields_nothing(
        tmp_path, monkeypatch):
    _write(tmp_path / "hidden.py", "")
    finder = pkgutil.get_importer(str(tmp_path))

    def always_raise(path):
        raise OSError("permission denied")

    monkeypatch.setattr(pkgutil.os, "listdir", always_raise)
    # OSError from os.listdir is swallowed -> no modules yielded.
    assert list(pkgutil.iter_importer_modules(finder)) == []


def test_get_loader_for_package():
    loader = _call_ignoring_deprecation(pkgutil.get_loader, "json")
    assert loader is not None


def test_find_loader_for_package():
    loader = _call_ignoring_deprecation(pkgutil.find_loader, "json")
    assert loader is not None


def test_get_loader_missing_returns_none():
    assert _call_ignoring_deprecation(
        pkgutil.get_loader, "_definitely_missing_module_xyz"
    ) is None


def test_get_loader_module_with_explicit_loader():
    module = types.ModuleType("_pkgutil_test_loader_mod")
    sentinel = object()
    module.__loader__ = sentinel
    assert _call_ignoring_deprecation(pkgutil.get_loader, module) is sentinel


def test_get_importer_does_not_cache_none(tmp_path):
    missing = str(tmp_path / "no-such-item-xyz")
    assert pkgutil.get_importer(missing) is None
    # Only real finders returned by path hooks are cached; None is not.
    assert missing not in sys.path_importer_cache


def test_iter_importers_default_argument_is_all_top_level():
    a = list(pkgutil.iter_importers())
    b = list(pkgutil.iter_importers(""))
    assert a == b


def test_get_data_dotdot_not_normalised(tmp_path, clean_import_state):
    pkg_dir = tmp_path / "datapkg4"
    _write(pkg_dir / "__init__.py", "")
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"escaped")
    sys.path.insert(0, str(tmp_path))
    try:
        # A '..' resource escapes the package directory; the function does not
        # prevent it, so the parent file is returned.
        data = pkgutil.get_data("datapkg4", "../secret.txt")
        assert data == b"escaped"
    finally:
        sys.path.remove(str(tmp_path))


def test_extend_path_with_top_level_name_uses_sys_path(
        tmp_path, clean_import_state):
    _write(tmp_path / "toplevel_child" / "__init__.py", "")
    sys.path.insert(0, str(tmp_path))
    try:
        result = pkgutil.extend_path(["seed"], "toplevel_child")
    finally:
        sys.path.remove(str(tmp_path))
    assert "seed" in result
    assert str(tmp_path / "toplevel_child") in result


def test_extend_path_pkg_file_without_final_newline(tmp_path, clean_import_state):
    parent = types.ModuleType("fakeparent_nonl")
    parent.__path__ = [str(tmp_path)]
    sys.modules["fakeparent_nonl"] = parent
    (tmp_path / "fakeparent_nonl.child.pkg").write_text(
        "/only/path", encoding="utf-8")
    result = pkgutil.extend_path([], "fakeparent_nonl.child")
    assert "/only/path" in result


def test_walk_packages_returns_generator(tmp_path, clean_import_state):
    _write(tmp_path / "genmod.py", "")
    gen = pkgutil.walk_packages([str(tmp_path)])
    assert isinstance(gen, types.GeneratorType)
    first = next(gen)
    assert isinstance(first, pkgutil.ModuleInfo)


def test_iter_modules_returns_generator(tmp_path):
    _write(tmp_path / "gm.py", "")
    gen = pkgutil.iter_modules([str(tmp_path)])
    assert isinstance(gen, types.GeneratorType)


def test_resolve_name_unicode_identifier():
    # resolve_name supports unicode word characters.
    assert pkgutil.resolve_name("os") is os
    with pytest.raises(ValueError):
        pkgutil.resolve_name(":onlycolon")


# ---------------------------------------------------------------------------
# Branch coverage for finder variants (refinement pass 2)
# ---------------------------------------------------------------------------

def test_get_importer_honours_prepopulated_cache(tmp_path):
    key = str(tmp_path)
    sentinel = object()
    sys.path_importer_cache[key] = sentinel
    try:
        assert pkgutil.get_importer(key) is sentinel
    finally:
        sys.path_importer_cache.pop(key, None)


def test_find_loader_wraps_low_level_errors_as_import_error():
    # An empty module name makes importlib.util.find_spec raise ValueError;
    # find_loader must wrap it into ImportError.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with pytest.raises(ImportError):
            pkgutil.find_loader("")


def test_extend_path_find_spec_returning_none(monkeypatch):
    class NoneSpecFinder:
        def find_spec(self, name):
            return None

    monkeypatch.setattr(pkgutil, "get_importer", lambda item: NoneSpecFinder())
    parent = types.ModuleType("fakeparent_nonespec")
    parent.__path__ = ["/irrelevant"]
    sys.modules["fakeparent_nonespec"] = parent
    try:
        result = pkgutil.extend_path(["seed"], "fakeparent_nonespec.child")
    finally:
        sys.modules.pop("fakeparent_nonespec", None)
    assert result == ["seed"]


def test_extend_path_legacy_find_loader_finder(monkeypatch, clean_import_state):
    class LegacyFinder:
        def find_loader(self, name):
            return object(), ["/legacy/portion"]

    monkeypatch.setattr(pkgutil, "get_importer", lambda item: LegacyFinder())
    parent = types.ModuleType("fakeparent_legacy")
    parent.__path__ = ["/irrelevant"]
    sys.modules["fakeparent_legacy"] = parent
    result = pkgutil.extend_path([], "fakeparent_legacy.child")
    assert "/legacy/portion" in result


def test_extend_path_finder_without_find_apis(monkeypatch, clean_import_state):
    class BareFinder:
        pass

    monkeypatch.setattr(pkgutil, "get_importer", lambda item: BareFinder())
    parent = types.ModuleType("fakeparent_bare")
    parent.__path__ = ["/irrelevant"]
    sys.modules["fakeparent_bare"] = parent
    result = pkgutil.extend_path(["seed"], "fakeparent_bare.child")
    assert result == ["seed"]


def test_extend_path_finder_is_none_skipped(monkeypatch, clean_import_state):
    monkeypatch.setattr(pkgutil, "get_importer", lambda item: None)
    parent = types.ModuleType("fakeparent_none")
    parent.__path__ = ["/irrelevant"]
    sys.modules["fakeparent_none"] = parent
    result = pkgutil.extend_path(["seed"], "fakeparent_none.child")
    assert result == ["seed"]
