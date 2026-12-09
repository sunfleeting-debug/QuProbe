"""Deterministic pytest suite for the installed ``pkgutil`` module.

All symbols are imported from the real installed ``pkgutil`` package; the
read-only reference source in ``target_source_readonly.py`` is never imported.
"""

import importlib
import importlib.machinery
import importlib.util
import marshal
import os
import sys
import types
import warnings
from collections import namedtuple
from contextlib import contextmanager
from io import BytesIO

import pytest

import pkgutil


# --------------------------------------------------------------------------
# helpers / fixtures
# --------------------------------------------------------------------------

@contextmanager
def ignore_deprecation():
    """Silence the DeprecationWarning emitted by the deprecated helpers."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        yield


@pytest.fixture
def isolated_importer_cache(monkeypatch):
    """Give each test a private, empty sys.path_importer_cache."""
    monkeypatch.setattr(sys, "path_importer_cache", {})
    return sys.path_importer_cache


def write(path, text=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def make_package(root, name, init="", files=None):
    """Create ``root/name/__init__.py`` plus optional sibling files."""
    pkg_dir = os.path.join(root, name)
    write(os.path.join(pkg_dir, "__init__.py"), init)
    for rel, content in (files or {}).items():
        write(os.path.join(pkg_dir, rel), content)
    return pkg_dir


def make_module(root, name, content=""):
    path = os.path.join(root, name + ".py")
    write(path, content)
    return path


def forget_modules(*names):
    for n in names:
        sys.modules.pop(n, None)


# --------------------------------------------------------------------------
# module surface
# --------------------------------------------------------------------------

class TestModuleSurface:
    def test_all_is_list_of_strings(self):
        assert isinstance(pkgutil.__all__, list)
        assert all(isinstance(n, str) for n in pkgutil.__all__)
        assert set(pkgutil.__all__) >= {
            "get_importer", "iter_importers", "get_loader", "find_loader",
            "walk_packages", "iter_modules", "get_data", "read_code",
            "extend_path", "ModuleInfo",
        }

    @pytest.mark.parametrize("name", sorted(pkgutil.__all__))
    def test_exported_names_exist(self, name):
        assert hasattr(pkgutil, name)

    def test_exported_names_are_callable_or_namedtuple(self):
        for name in pkgutil.__all__:
            obj = getattr(pkgutil, name)
            if name == "ModuleInfo":
                assert isinstance(obj, type) and issubclass(obj, tuple)
            else:
                assert callable(obj)

    def test_is_real_module_not_readonly_copy(self):
        assert pkgutil.__name__ == "pkgutil"
        assert "target_source_readonly" not in repr(pkgutil.__file__)


# --------------------------------------------------------------------------
# ModuleInfo
# --------------------------------------------------------------------------

class TestModuleInfo:
    def test_is_namedtuple_with_expected_fields(self):
        assert issubclass(pkgutil.ModuleInfo, tuple)
        assert pkgutil.ModuleInfo._fields == ("module_finder", "name", "ispkg")
        assert pkgutil.ModuleInfo.__name__ == "ModuleInfo"

    def test_matches_fresh_namedtuple_definition(self):
        expected = namedtuple("ModuleInfo", "module_finder name ispkg")
        assert pkgutil.ModuleInfo.__bases__ == expected.__bases__
        assert pkgutil.ModuleInfo._fields == expected._fields

    def test_positional_and_keyword_construction(self):
        finder = object()
        pos = pkgutil.ModuleInfo(finder, "m", True)
        kw = pkgutil.ModuleInfo(module_finder=finder, name="m", ispkg=True)
        assert pos == kw
        assert pos.module_finder is finder
        assert pos.name == "m"
        assert pos.ispkg is True
        assert pos[0] is finder and pos[1] == "m" and pos[2] is True

    def test_unpacking_and_iteration(self):
        a, b, c = pkgutil.ModuleInfo(None, "x", False)
        assert (a, b, c) == (None, "x", False)
        assert list(pkgutil.ModuleInfo(None, "x", False)) == [None, "x", False]

    def test_equality_and_hash(self):
        m1 = pkgutil.ModuleInfo(None, "n", False)
        m2 = pkgutil.ModuleInfo(None, "n", False)
        assert m1 == m2 and hash(m1) == hash(m2)
        assert m1 != pkgutil.ModuleInfo(None, "n", True)

    def test_repr_contains_values(self):
        info = pkgutil.ModuleInfo(None, "abc", True)
        assert repr(info) == "ModuleInfo(module_finder=None, name='abc', ispkg=True)"

    def test_docstring_is_custom(self):
        assert pkgutil.ModuleInfo.__doc__ == (
            "A namedtuple with minimal info about a module."
        )


# --------------------------------------------------------------------------
# read_code
# --------------------------------------------------------------------------

class TestReadCode:
    @staticmethod
    def _stream(payload, magic=importlib.util.MAGIC_NUMBER):
        return BytesIO(magic + b"\x00" * 12 + payload)

    def test_reads_marshalled_object(self):
        obj = {"key": [1, 2, 3], "nested": ("a", None)}
        stream = self._stream(marshal.dumps(obj))
        assert pkgutil.read_code(stream) == obj

    @pytest.mark.parametrize(
        "obj", [None, 0, -17, 3.5, "text", b"bytes", [1, "two"], (4, 5), {"a": 1}]
    )
    def test_roundtrips_various_objects(self, obj):
        assert pkgutil.read_code(self._stream(marshal.dumps(obj))) == obj

    def test_stream_is_consumed_past_header_and_payload(self):
        stream = self._stream(marshal.dumps(42))
        assert pkgutil.read_code(stream) == 42
        assert stream.read() == b""

    def test_returns_none_on_bad_magic(self):
        obj = {"a": 1}
        stream = BytesIO(b"\xde\xad\xbe\xef" + b"\x00" * 12 + marshal.dumps(obj))
        assert pkgutil.read_code(stream) is None

    def test_returns_none_on_truncated_magic(self):
        assert pkgutil.read_code(BytesIO(b"\x00")) is None
        assert pkgutil.read_code(BytesIO(b"")) is None

    def test_magic_constant_is_used(self):
        # Header followed by garbage but correct magic -> marshal error, not None.
        stream = BytesIO(importlib.util.MAGIC_NUMBER + b"\x00" * 12 + b"not-marshal")
        with pytest.raises(Exception):
            pkgutil.read_code(stream)

    def test_write_then_read_code_matches_source_marshalling(self):
        import py_compile

        tmp = pytest.importorskip("tempfile").mkdtemp()
        src = os.path.join(tmp, "tiny_mod.py")
        write(src, "VALUE = 7\n")
        pyc_bytes = py_compile.compile(src, doraise=True)
        with open(pyc_bytes, "rb") as fh:
            data = fh.read()
        assert pkgutil.read_code(BytesIO(data)) is not None


# --------------------------------------------------------------------------
# iter_importer_modules (singledispatch generic)
# --------------------------------------------------------------------------

class TestIterImporterModules:
    def test_plain_object_without_iter_modules_yields_nothing(self):
        assert list(pkgutil.iter_importer_modules(object())) == []
        assert list(pkgutil.iter_importer_modules("not an importer")) == []

    def test_duck_typed_importer_is_used(self):
        class Duck:
            def __init__(self):
                self.seen_prefix = None

            def iter_modules(self, prefix=""):
                self.seen_prefix = prefix
                yield ("one", False)
                yield ("two", True)

        duck = Duck()
        assert list(pkgutil.iter_importer_modules(duck, "pfx.")) == [
            ("one", False),
            ("two", True),
        ]
        assert duck.seen_prefix == "pfx."

    def test_file_finder_is_registered_dispatch(self):
        registry = pkgutil.iter_importer_modules.registry
        assert importlib.machinery.FileFinder in registry
        assert registry[importlib.machinery.FileFinder] is not (
            pkgutil.iter_importer_modules.dispatch(object)
        )

    def test_direct_file_finder_walk(self, tmp_path):
        d = str(tmp_path)
        make_module(d, "alpha")
        make_package(d, "beta")
        write(os.path.join(d, "notes.txt"), "x")
        finder = pkgutil.get_importer(d)
        result = dict(
            (name, ispkg)
            for name, ispkg in pkgutil.iter_importer_modules(finder)
        )
        assert result == {"alpha": False, "beta": True}

    def test_file_finder_with_none_path_returns_nothing(self):
        finder = importlib.machinery.FileFinder.__new__(
            importlib.machinery.FileFinder
        )
        finder.path = None
        assert list(pkgutil.iter_importer_modules(finder)) == []


# --------------------------------------------------------------------------
# iter_modules
# --------------------------------------------------------------------------

class TestIterModules:
    def test_string_path_raises_value_error(self):
        with pytest.raises(ValueError, match="path must be None or list of paths"):
            list(pkgutil.iter_modules("/some/path"))

    def test_empty_string_path_raises(self):
        with pytest.raises(ValueError):
            list(pkgutil.iter_modules(""))

    def test_yields_modules_and_packages_from_directory(self, tmp_path,
                                                       isolated_importer_cache):
        d = str(tmp_path)
        make_module(d, "plain_mod")
        make_package(d, "pkg_mod", files={"sub.py": ""})
        make_module(d, "__init__")
        write(os.path.join(d, "data.json"), "{}")
        os.makedirs(os.path.join(d, "not_a_pkg"), exist_ok=True)

        infos = list(pkgutil.iter_modules([d]))
        mapping = {i.name: i.ispkg for i in infos}
        assert mapping == {"plain_mod": False, "pkg_mod": True}
        for info in infos:
            assert isinstance(info, pkgutil.ModuleInfo)
            assert info.module_finder is not None
            assert info.name == info.name

    def test_prefix_is_applied(self, tmp_path, isolated_importer_cache):
        d = str(tmp_path)
        make_module(d, "leaf")
        make_package(d, "branch")
        names = {i.name for i in pkgutil.iter_modules([d], "top.")}
        assert names == {"top.leaf", "top.branch"}

    def test_results_are_sorted_by_filename(self, tmp_path, isolated_importer_cache):
        d = str(tmp_path)
        for n in ["zeta", "alpha", "middle"]:
            make_module(d, n)
        names = [i.name for i in pkgutil.iter_modules([d])]
        assert names == sorted(names)

    def test_duplicate_names_across_paths_yielded_once(self, tmp_path,
                                                       isolated_importer_cache):
        d1 = tmp_path / "one"
        d2 = tmp_path / "two"
        d1.mkdir()
        d2.mkdir()
        make_module(str(d1), "shared")
        make_module(str(d1), "only_one")
        make_module(str(d2), "shared")
        make_module(str(d2), "only_two")

        infos = list(pkgutil.iter_modules([str(d1), str(d2)]))
        names = [i.name for i in infos]
        assert names.count("shared") == 1
        assert names == ["only_one", "shared", "only_two"]

        # The first path's finder wins for the shared module.
        shared = next(i for i in infos if i.name == "shared")
        assert shared.module_finder.path == str(d1)

    def test_nonexistent_path_yields_nothing(self, tmp_path, isolated_importer_cache):
        missing = str(tmp_path / "does-not-exist")
        assert list(pkgutil.iter_modules([missing])) == []

    def test_none_path_uses_sys_path(self, monkeypatch, isolated_importer_cache):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            make_module(tmp, "unique_top_level_zzz")
            monkeypatch.setattr(sys, "path", [tmp])
            monkeypatch.setattr(sys, "meta_path", [])
            names = [i.name for i in pkgutil.iter_modules(None)]
        assert "unique_top_level_zzz" in names

    def test_yields_module_info_instances(self, tmp_path, isolated_importer_cache):
        make_module(str(tmp_path), "solo")
        (info,) = list(pkgutil.iter_modules([str(tmp_path)]))
        assert type(info) is pkgutil.ModuleInfo
        assert info.ispkg is False


# --------------------------------------------------------------------------
# walk_packages
# --------------------------------------------------------------------------

class TestWalkPackages:
    def test_walks_packages_recursively(self, tmp_path, monkeypatch):
        root = str(tmp_path)
        make_package(root, "wp_pkg", files={
            "sub.py": "",
            "inner/__init__.py": "",
            "inner/deep.py": "",
        })
        make_module(root, "wp_top")
        forget_modules("wp_pkg", "wp_pkg.sub", "wp_pkg.inner",
                       "wp_pkg.inner.deep", "wp_top")
        monkeypatch.syspath_prepend(root)
        try:
            infos = list(pkgutil.walk_packages([root]))
            got = {i.name: i.ispkg for i in infos}
        finally:
            forget_modules("wp_pkg", "wp_pkg.sub", "wp_pkg.inner",
                           "wp_pkg.inner.deep", "wp_top")

        assert got["wp_top"] is False
        assert got["wp_pkg"] is True
        assert got["wp_pkg.sub"] is False
        assert got["wp_pkg.inner"] is True
        assert got["wp_pkg.inner.deep"] is False

    def test_synthetic_prefix_applies_to_top_level_names(self, tmp_path,
                                                         monkeypatch):
        # walk_packages() emits prefixed names, and the import it performs for
        # recursion uses that prefixed name as well, so a prefix that does not
        # match the real module name prevents descending into the package.
        root = str(tmp_path)
        make_package(root, "wp2_pkg", files={"sub.py": ""})
        make_module(root, "wp2_top")
        forget_modules("wp2_pkg", "wp2_pkg.sub", "wp2_top")
        monkeypatch.syspath_prepend(root)
        try:
            names = {i.name for i in pkgutil.walk_packages([root], "root.")}
        finally:
            forget_modules("wp2_pkg", "wp2_pkg.sub", "wp2_top")
        assert names == {"root.wp2_pkg", "root.wp2_top"}

    def test_prefix_matching_real_name_propagates_to_submodules(self):
        import json

        names = {
            i.name for i in pkgutil.walk_packages(json.__path__, "json.")
        }
        assert "json" + "." + "decoder" in names
        assert all(n.startswith("json.") for n in names)

    def test_default_path_scans_sys_path(self, tmp_path, monkeypatch):
        root = str(tmp_path)
        make_package(root, "wp_default_pkg", files={"sub.py": ""})
        forget_modules("wp_default_pkg", "wp_default_pkg.sub")
        monkeypatch.setattr(sys, "path", [root])
        try:
            names = {i.name for i in pkgutil.walk_packages()}
        finally:
            forget_modules("wp_default_pkg", "wp_default_pkg.sub")
        assert {"wp_default_pkg", "wp_default_pkg.sub"} <= names

    def test_import_error_in_package_init_is_ignored_without_onerror(
            self, tmp_path, monkeypatch):
        root = str(tmp_path)
        make_package(root, "wp3_bad", init="raise ImportError('boom')\n")
        make_package(root, "wp3_ok", files={"m.py": ""})
        forget_modules("wp3_bad", "wp3_ok", "wp3_ok.m")
        monkeypatch.syspath_prepend(root)
        try:
            names = [i.name for i in pkgutil.walk_packages([root])]
        finally:
            forget_modules("wp3_bad", "wp3_ok", "wp3_ok.m")
        assert "wp3_bad" in names
        assert "wp3_ok" in names
        assert "wp3_ok.m" in names

    def test_onerror_called_for_import_error(self, tmp_path, monkeypatch):
        root = str(tmp_path)
        make_package(root, "wp4_bad", init="raise ImportError('nope')\n")
        forget_modules("wp4_bad")
        monkeypatch.syspath_prepend(root)
        errors = []
        try:
            list(pkgutil.walk_packages([root], onerror=errors.append))
        finally:
            forget_modules("wp4_bad")
        assert errors == ["wp4_bad"]

    def test_non_import_error_propagates_without_onerror(self, tmp_path,
                                                         monkeypatch):
        root = str(tmp_path)
        make_package(root, "wp5_bad", init="raise RuntimeError('kaboom')\n")
        forget_modules("wp5_bad")
        monkeypatch.syspath_prepend(root)
        try:
            with pytest.raises(RuntimeError, match="kaboom"):
                list(pkgutil.walk_packages([root]))
        finally:
            forget_modules("wp5_bad")

    def test_onerror_called_for_non_import_error_and_search_continues(
            self, tmp_path, monkeypatch):
        root = str(tmp_path)
        make_package(root, "wp6_bad", init="raise RuntimeError('kaboom')\n")
        make_package(root, "wp6_ok", files={"m.py": ""})
        forget_modules("wp6_bad", "wp6_ok", "wp6_ok.m")
        monkeypatch.syspath_prepend(root)
        errors = []
        try:
            names = [i.name
                     for i in pkgutil.walk_packages([root], onerror=errors.append)]
        finally:
            forget_modules("wp6_bad", "wp6_ok", "wp6_ok.m")
        assert errors == ["wp6_bad"]
        assert "wp6_ok" in names
        assert "wp6_ok.m" in names

    def test_duplicate_package_paths_are_not_traversed_twice(self, tmp_path,
                                                            monkeypatch):
        root = str(tmp_path)
        make_package(root, "wp7_pkg", files={"sub.py": ""})
        forget_modules("wp7_pkg", "wp7_pkg.sub")
        monkeypatch.syspath_prepend(root)
        try:
            # Passing the same path twice must not duplicate submodule entries.
            names = [i.name for i in pkgutil.walk_packages([root, root])]
        finally:
            forget_modules("wp7_pkg", "wp7_pkg.sub")
        assert names.count("wp7_pkg.sub") == 1

    def test_smoke_walk_real_stdlib_package_path(self):
        import json

        found = list(pkgutil.walk_packages(json.__path__, "json."))
        names = {i.name for i in found}
        assert "json.decoder" in names
        assert "json.scanner" in names
        assert all(n.startswith("json.") for n in names)
        assert all(isinstance(i, pkgutil.ModuleInfo) for i in found)


# --------------------------------------------------------------------------
# get_importer
# --------------------------------------------------------------------------

class TestGetImporter:
    def test_directory_returns_file_finder(self, tmp_path, isolated_importer_cache):
        finder = pkgutil.get_importer(str(tmp_path))
        assert isinstance(finder, importlib.machinery.FileFinder)

    def test_result_is_cached_in_path_importer_cache(self, tmp_path,
                                                     isolated_importer_cache):
        d = str(tmp_path)
        first = pkgutil.get_importer(d)
        assert sys.path_importer_cache[d] is first
        assert pkgutil.get_importer(d) is first

    def test_missing_directory_returns_none(self, tmp_path, isolated_importer_cache):
        missing = str(tmp_path / "nope")
        assert pkgutil.get_importer(missing) is None
        assert missing not in sys.path_importer_cache

    def test_bytes_path_is_fsdecoded(self, tmp_path, isolated_importer_cache,
                                     monkeypatch):
        d = str(tmp_path)
        # Ensure a plain dashboard-free hook path; use the real hooks.
        finder = pkgutil.get_importer(os.fsencode(d))
        assert finder is pkgutil.get_importer(d)
        assert d in sys.path_importer_cache

    def test_first_successful_hook_wins(self, isolated_importer_cache, monkeypatch):
        calls = []

        class Hook:
            def __init__(self, tag, fail=False):
                self.tag = tag
                self.fail = fail

            def __call__(self, path):
                calls.append(self.tag)
                if self.fail:
                    raise ImportError("nope")
                return ("importer", self.tag)

        monkeypatch.setattr(sys, "path_hooks", [Hook("a"), Hook("b"), Hook("c")])
        assert pkgutil.get_importer("xyz") == ("importer", "a")
        assert calls == ["a"]
        assert sys.path_importer_cache["xyz"] == ("importer", "a")

    def test_import_error_hooks_are_skipped(self, isolated_importer_cache,
                                            monkeypatch):
        class Fail:
            def __call__(self, path):
                raise ImportError(path)

        monkeypatch.setattr(sys, "path_hooks", [Fail(), lambda p: "second"])
        assert pkgutil.get_importer("target") == "second"

    def test_all_hooks_failing_returns_none(self, isolated_importer_cache,
                                            monkeypatch):
        def fail(path):
            raise ImportError(path)

        monkeypatch.setattr(sys, "path_hooks", [fail, fail])
        assert pkgutil.get_importer("nothing") is None
        assert "nothing" not in sys.path_importer_cache

    def test_none_returning_hook_is_still_a_success(self, isolated_importer_cache,
                                                    monkeypatch):
        monkeypatch.setattr(sys, "path_hooks", [lambda p: None])
        assert pkgutil.get_importer("any") is None
        # setdefault() records the None result, so the hook is not retried.
        assert "any" in sys.path_importer_cache
        assert sys.path_importer_cache["any"] is None

    def test_no_hooks_at_all_returns_none(self, isolated_importer_cache,
                                          monkeypatch):
        monkeypatch.setattr(sys, "path_hooks", [])
        assert pkgutil.get_importer("anything") is None
        assert "anything" not in sys.path_importer_cache

    def test_cache_hit_short_circuits_hooks(self, isolated_importer_cache,
                                            monkeypatch):
        sentinel = object()
        sys.path_importer_cache["cached"] = sentinel

        def boom(path):
            raise AssertionError("hook should not be called")

        monkeypatch.setattr(sys, "path_hooks", [boom])
        assert pkgutil.get_importer("cached") is sentinel

    def test_non_import_error_from_hook_propagates(self, isolated_importer_cache,
                                                   monkeypatch):
        def boom(path):
            raise ValueError("bad hook")

        monkeypatch.setattr(sys, "path_hooks", [boom])
        with pytest.raises(ValueError, match="bad hook"):
            pkgutil.get_importer("x")

    def test_cached_none_is_respected(self, isolated_importer_cache, monkeypatch):
        sys.path_importer_cache["none-key"] = None
        monkeypatch.setattr(sys, "path_hooks",
                            [lambda p: pytest.fail("should not run")])
        assert pkgutil.get_importer("none-key") is None


# --------------------------------------------------------------------------
# iter_importers
# --------------------------------------------------------------------------

class TestIterImporters:
    def test_default_yields_meta_path_then_sys_path_finders(
            self, isolated_importer_cache, monkeypatch):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            meta = [object(), object()]
            monkeypatch.setattr(sys, "meta_path", meta)
            monkeypatch.setattr(sys, "path", [tmp, "/definitely/missing/path"])
            result = list(pkgutil.iter_importers())
        assert result[0] is meta[0]
        assert result[1] is meta[1]
        assert isinstance(result[2], importlib.machinery.FileFinder)
        assert result[3] is None

    def test_empty_fullname_behaves_like_default(self, isolated_importer_cache,
                                                 monkeypatch):
        monkeypatch.setattr(sys, "meta_path", [])
        monkeypatch.setattr(sys, "path", [])
        assert list(pkgutil.iter_importers("")) == []
        assert list(pkgutil.iter_importers()) == []

    def test_relative_name_raises_import_error(self):
        with pytest.raises(ImportError, match="Relative module name"):
            list(pkgutil.iter_importers(".relative"))
        with pytest.raises(ImportError, match="not supported"):
            list(pkgutil.iter_importers(".a.b"))

    def test_dotted_name_yields_importers_for_package_path(
            self, isolated_importer_cache):
        finders = list(pkgutil.iter_importers("json.decoder"))
        assert finders
        assert all(f is not None for f in finders)
        assert all(
            isinstance(f, importlib.machinery.FileFinder) for f in finders
        )
        import json
        assert any(os.path.abspath(f.path) == os.path.abspath(json.__path__[0])
                   for f in finders)

    def test_dotted_name_without_dunder_path_yields_nothing(
            self, isolated_importer_cache):
        # ``os.path`` is a module (not a package) with no __path__.
        assert list(pkgutil.iter_importers("os.path.anything")) == []

    def test_nonexistent_dotted_package_raises(self, isolated_importer_cache):
        with pytest.raises(ImportError):
            list(pkgutil.iter_importers("no_such_pkg_zzz.sub"))

    def test_importers_for_custom_package_path(self, tmp_path, monkeypatch,
                                               isolated_importer_cache):
        root = str(tmp_path)
        make_package(root, "ii_pkg", files={"sub.py": ""})
        forget_modules("ii_pkg")
        monkeypatch.syspath_prepend(root)
        try:
            finders = [f for f in pkgutil.iter_importers("ii_pkg.sub")
                       if f is not None]
        finally:
            forget_modules("ii_pkg", "ii_pkg.sub")
        assert finders
        assert any(f.path == os.path.join(root, "ii_pkg") for f in finders)


# --------------------------------------------------------------------------
# find_loader / get_loader  (deprecated wrappers)
# --------------------------------------------------------------------------

class TestFindLoaderAndGetLoader:
    def test_find_loader_emits_deprecation_warning(self):
        with pytest.warns(DeprecationWarning):
            loader = pkgutil.find_loader("os")
        assert loader is not None

    def test_get_loader_emits_deprecation_warning(self):
        with pytest.warns(DeprecationWarning):
            loader = pkgutil.get_loader("os")
        assert loader is not None

    def test_find_loader_returns_none_for_missing_module(self):
        with ignore_deprecation():
            assert pkgutil.find_loader("no_such_module_zzz_123") is None

    def test_find_loader_relative_name_raises_import_error(self):
        with pytest.raises(ImportError, match="Relative module name"):
            with ignore_deprecation():
                pkgutil.find_loader(".sibling")

    def test_find_loader_matches_importlib_spec_loader(self):
        with ignore_deprecation():
            loader = pkgutil.find_loader("pkgutil")
        spec = importlib.util.find_spec("pkgutil")
        assert loader is spec.loader

    def test_find_loader_wraps_importlib_errors_as_import_error(self):
        # ``importlib.util.find_spec`` raises ModuleNotFoundError for a name
        # whose parent path is bogus; find_loader converts that to a plain
        # ImportError with an explanatory message.
        with pytest.raises(ImportError, match="Error while finding loader"):
            with ignore_deprecation():
                pkgutil.find_loader("os.path:anything")
        with pytest.raises(ImportError, match="Error while finding loader"):
            with ignore_deprecation():
                pkgutil.find_loader("sys.not_a_submodule")

    def test_find_loader_chained_cause_is_preserved(self):
        with ignore_deprecation():
            with pytest.raises(ImportError) as excinfo:
                pkgutil.find_loader("os.path:anything")
        assert isinstance(excinfo.value.__cause__, ImportError)

    def test_get_loader_accepts_module_object(self):
        module = sys.modules["os"]
        with ignore_deprecation():
            loader = pkgutil.get_loader(module)
        assert loader is getattr(module, "__loader__")

    def test_get_loader_uses_module_custom_loader(self):
        module = types.ModuleType("fake_mod_for_loader")
        sentinel = object()
        module.__loader__ = sentinel
        with ignore_deprecation():
            assert pkgutil.get_loader(module) is sentinel

    def test_get_loader_module_without_loader_or_spec_returns_none(self):
        module = types.ModuleType("fake_mod_no_loader")
        assert module.__loader__ is None
        assert module.__spec__ is None
        with ignore_deprecation():
            assert pkgutil.get_loader(module) is None

    def test_get_loader_module_with_spec_but_no_loader_falls_back(self):
        module = types.ModuleType("json")
        module.__loader__ = None
        module.__spec__ = importlib.util.find_spec("json")
        with ignore_deprecation():
            loader = pkgutil.get_loader(module)
        assert loader is importlib.util.find_spec("json").loader

    def test_get_loader_none_in_sys_modules_returns_none(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "synthetic_none_module", None)
        with ignore_deprecation():
            assert pkgutil.get_loader("synthetic_none_module") is None

    def test_get_loader_name_in_sys_modules_resolves_module(self):
        with ignore_deprecation():
            assert pkgutil.get_loader("json") is pkgutil.get_loader(
                sys.modules["json"]
            )

    def test_get_loader_missing_name_returns_none(self):
        with ignore_deprecation():
            assert pkgutil.get_loader("no_such_module_zzz_456") is None

    def test_get_loader_non_module_object_raises_attribute_error(self):
        with ignore_deprecation():
            with pytest.raises(AttributeError):
                pkgutil.get_loader(None)


# --------------------------------------------------------------------------
# extend_path
# --------------------------------------------------------------------------

class TestExtendPath:
    def test_non_list_path_returned_unchanged(self):
        tup = ("a", "b")
        assert pkgutil.extend_path(tup, "name") is tup
        assert pkgutil.extend_path(None, "name") is None

    def test_input_list_is_not_mutated(self, tmp_path, isolated_importer_cache,
                                       monkeypatch):
        root = str(tmp_path)
        make_package(root, "ep_pkg")
        monkeypatch.setattr(sys, "path", [root])
        original = ["/initial"]
        result = pkgutil.extend_path(original, "ep_pkg")
        assert original == ["/initial"]
        assert result == ["/initial", os.path.join(root, "ep_pkg")]

    def test_finds_portion_via_file_finder(self, tmp_path, isolated_importer_cache,
                                          monkeypatch):
        root = str(tmp_path)
        pkg_dir = make_package(root, "ep2_pkg")
        monkeypatch.setattr(sys, "path", [root])
        result = pkgutil.extend_path([], "ep2_pkg")
        assert result == [pkg_dir]

    def test_existing_portions_are_not_duplicated(self, tmp_path,
                                                  isolated_importer_cache,
                                                  monkeypatch):
        root = str(tmp_path)
        pkg_dir = make_package(root, "ep3_pkg")
        monkeypatch.setattr(sys, "path", [root])
        result = pkgutil.extend_path([pkg_dir], "ep3_pkg")
        assert result == [pkg_dir]

    def test_non_string_sys_path_entries_are_ignored(self, tmp_path,
                                                     isolated_importer_cache,
                                                     monkeypatch):
        root = str(tmp_path)
        pkg_dir = make_package(root, "ep4_pkg")
        monkeypatch.setattr(sys, "path", [None, 123, b"/bytes", root])
        result = pkgutil.extend_path([], "ep4_pkg")
        assert result == [pkg_dir]

    def test_pkg_file_entries_are_appended(self, tmp_path, isolated_importer_cache,
                                           monkeypatch):
        root = str(tmp_path)
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, "ep5_pkg.pkg"), "w", encoding="utf-8") as fh:
            fh.write("/extra/one\n")
            fh.write("\n")
            fh.write("# a comment\n")
            fh.write("/extra/two\n")
            fh.write("  leading spaces kept\n")
        monkeypatch.setattr(sys, "path", [root])
        result = pkgutil.extend_path([], "ep5_pkg")
        assert result == ["/extra/one", "/extra/two", "  leading spaces kept"]

    def test_pkg_file_is_found_even_without_matching_directory(
            self, tmp_path, isolated_importer_cache, monkeypatch):
        root = str(tmp_path)
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, "ep6_pkg.pkg"), "w", encoding="utf-8") as fh:
            fh.write("appended\n")
        monkeypatch.setattr(sys, "path", [root])
        assert pkgutil.extend_path([], "ep6_pkg") == ["appended"]

    def test_missing_pkg_file_is_ignored(self, tmp_path, isolated_importer_cache,
                                         monkeypatch):
        monkeypatch.setattr(sys, "path", [str(tmp_path)])
        assert pkgutil.extend_path([], "ep7_pkg") == []

    def test_dotted_name_uses_parent_package_path(self, tmp_path,
                                                  isolated_importer_cache,
                                                  monkeypatch):
        root = str(tmp_path)
        parent_dir = make_package(root, "ep_parent")
        make_package(os.path.join(parent_dir), "child")
        parent = types.ModuleType("ep_parent")
        parent.__path__ = [parent_dir]
        monkeypatch.setitem(sys.modules, "ep_parent", parent)
        result = pkgutil.extend_path([], "ep_parent.child")
        assert result == [os.path.join(parent_dir, "child")]

    def test_dotted_name_with_unimported_parent_returns_copy(self, monkeypatch):
        monkeypatch.delitem(sys.modules, "not_imported_parent_zzz", raising=False)
        original = ["keep"]
        result = pkgutil.extend_path(original, "not_imported_parent_zzz.child")
        assert result == original and result is not original

    def test_dotted_name_parent_without_path_returns_copy(self, monkeypatch):
        parent = types.ModuleType("ep_parent_nopath")
        monkeypatch.setitem(sys.modules, "ep_parent_nopath", parent)
        result = pkgutil.extend_path([], "ep_parent_nopath.child")
        assert result == []

    def test_multiple_portions_from_multiple_search_paths(self, tmp_path,
                                                         isolated_importer_cache,
                                                         monkeypatch):
        root1 = tmp_path / "r1"
        root2 = tmp_path / "r2"
        root1.mkdir()
        root2.mkdir()
        make_package(str(root1), "ep8_pkg")
        make_package(str(root2), "ep8_pkg")
        monkeypatch.setattr(sys, "path", [str(root1), str(root2)])
        result = pkgutil.extend_path([], "ep8_pkg")
        assert result == [
            os.path.join(str(root1), "ep8_pkg"),
            os.path.join(str(root2), "ep8_pkg"),
        ]

    def test_empty_sys_path_returns_same_contents(self, monkeypatch,
                                                  isolated_importer_cache):
        monkeypatch.setattr(sys, "path", [])
        assert pkgutil.extend_path(["a"], "ep9_pkg") == ["a"]


# --------------------------------------------------------------------------
# get_data
# --------------------------------------------------------------------------

class TestGetData:
    def test_missing_package_returns_none(self):
        assert pkgutil.get_data("no_such_package_zzz_789", "res.txt") is None

    def test_reads_resource_from_temp_package(self, tmp_path, monkeypatch):
        root = str(tmp_path)
        make_package(root, "gd_pkg", files={"data.txt": "hello world"})
        forget_modules("gd_pkg")
        monkeypatch.syspath_prepend(root)
        try:
            assert pkgutil.get_data("gd_pkg", "data.txt") == b"hello world"
        finally:
            forget_modules("gd_pkg")

    def test_reads_resource_in_subdirectory(self, tmp_path, monkeypatch):
        root = str(tmp_path)
        make_package(root, "gd_sub_pkg", files={"sub/inner.bin": "abc"})
        forget_modules("gd_sub_pkg")
        monkeypatch.syspath_prepend(root)
        try:
            assert pkgutil.get_data("gd_sub_pkg", "sub/inner.bin") == b"abc"
        finally:
            forget_modules("gd_sub_pkg")

    def test_missing_resource_raises(self, tmp_path, monkeypatch):
        root = str(tmp_path)
        make_package(root, "gd_missing_pkg")
        forget_modules("gd_missing_pkg")
        monkeypatch.syspath_prepend(root)
        try:
            with pytest.raises(OSError):
                pkgutil.get_data("gd_missing_pkg", "nope.txt")
        finally:
            forget_modules("gd_missing_pkg")

    def test_parent_relative_resource_resolves_against_package_dir(
            self, tmp_path, monkeypatch):
        # The implementation does not validate '..': it simply joins the
        # resource onto the package directory.
        root = str(tmp_path)
        make_package(root, "gd_par_pkg")
        write(os.path.join(root, "sibling.txt"), "sibling-data")
        forget_modules("gd_par_pkg")
        monkeypatch.syspath_prepend(root)
        try:
            data = pkgutil.get_data("gd_par_pkg", "../sibling.txt")
        finally:
            forget_modules("gd_par_pkg")
        assert data == b"sibling-data"

    def test_returns_bytes(self, tmp_path, monkeypatch):
        root = str(tmp_path)
        make_package(root, "gd_bytes_pkg", files={"blob.dat": "xyz"})
        forget_modules("gd_bytes_pkg")
        monkeypatch.syspath_prepend(root)
        try:
            result = pkgutil.get_data("gd_bytes_pkg", "blob.dat")
        finally:
            forget_modules("gd_bytes_pkg")
        assert isinstance(result, bytes) and result == b"xyz"

    def test_package_without_get_data_loader_returns_none(self, monkeypatch):
        spec = importlib.util.spec_from_loader("gd_fake_pkg", loader=None)
        spec.loader = types.SimpleNamespace()  # no get_data attribute
        module = types.ModuleType("gd_fake_pkg")
        module.__file__ = __file__
        monkeypatch.setitem(sys.modules, "gd_fake_pkg", module)

        def fake_find_spec(name, *a, **k):
            return spec if name == "gd_fake_pkg" else None

        monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
        assert pkgutil.get_data("gd_fake_pkg", "x.txt") is None


# --------------------------------------------------------------------------
# resolve_name
# --------------------------------------------------------------------------

class TestResolveName:
    def test_module_without_colon(self):
        result = pkgutil.resolve_name("os.path")
        assert result is importlib.import_module("os.path")

    def test_object_with_colon(self):
        assert pkgutil.resolve_name("os.path:join") is os.path.join

    def test_colon_at_end_returns_module(self):
        import os.path as osp
        assert pkgutil.resolve_name("os.path:") is osp

    def test_plain_top_level_module(self):
        assert pkgutil.resolve_name("sys") is sys

    def test_object_on_top_level_module(self):
        assert pkgutil.resolve_name("pkgutil:ModuleInfo") is pkgutil.ModuleInfo

    def test_nested_object_hierarchy(self):
        assert pkgutil.resolve_name("os.path:join.__call__") is not None

    def test_backward_compatible_dotted_object(self):
        assert pkgutil.resolve_name("pkgutil.ModuleInfo") is pkgutil.ModuleInfo

    def test_deep_attribute_chain(self):
        result = pkgutil.resolve_name("pkgutil:ModuleInfo._fields")
        assert result == ("module_finder", "name", "ispkg")

    def test_name_pattern_is_cached_globally(self, monkeypatch):
        monkeypatch.setattr(pkgutil, "_NAME_PATTERN", None)
        pkgutil.resolve_name("os")
        assert pkgutil._NAME_PATTERN is not None
        cached = pkgutil._NAME_PATTERN
        pkgutil.resolve_name("sys")
        assert pkgutil._NAME_PATTERN is cached

    @pytest.mark.parametrize("bad", [
        "", ".", "..", "1abc", "os..path", "os::x", "os path",
        "os.path:1bad", ":", "os.1path", "os.path.join()", "-module",
    ])
    def test_invalid_formats_raise_value_error(self, bad):
        with pytest.raises(ValueError):
            pkgutil.resolve_name(bad)

    def test_trailing_colon_with_empty_object_is_valid(self):
        assert pkgutil.resolve_name("os:") is sys.modules["os"]
        assert pkgutil.resolve_name("pkgutil:") is pkgutil

    def test_invalid_message_contains_name(self):
        with pytest.raises(ValueError, match="invalid format"):
            pkgutil.resolve_name("1abc")

    def test_missing_module_raises_import_error(self):
        with pytest.raises(ImportError):
            pkgutil.resolve_name("no_such_module_zzz_999")

    def test_missing_module_after_colon_raises_import_error(self):
        with pytest.raises(ImportError):
            pkgutil.resolve_name("no_such_module_zzz_999:attr")

    def test_missing_object_raises_attribute_error(self):
        with pytest.raises(AttributeError):
            pkgutil.resolve_name("os.path:no_such_attribute_zzz")

    def test_missing_nested_object_raises_attribute_error(self):
        with pytest.raises(AttributeError):
            pkgutil.resolve_name("os.path:join.no_such_attr_zzz")

    def test_object_path_that_is_a_module_not_attribute(self):
        # Without a colon, import attempts win over attribute traversal.
        assert pkgutil.resolve_name("os.path") is sys.modules["os.path"]

    def test_resolves_classes_and_functions(self):
        assert pkgutil.resolve_name("collections:OrderedDict") is not None
        assert callable(pkgutil.resolve_name("json:dumps"))


# ==========================================================================
# Additional edge cases / branch coverage (refinement pass)
# ==========================================================================

class TestModuleInfoNamedtupleAPI:
    def test_asdict_roundtrip(self):
        finder = object()
        info = pkgutil.ModuleInfo(finder, "pkg", True)
        assert info._asdict() == {
            "module_finder": finder, "name": "pkg", "ispkg": True,
        }

    def test_replace_returns_new_instance(self):
        info = pkgutil.ModuleInfo(None, "a", False)
        updated = info._replace(ispkg=True, name="b")
        assert updated == pkgutil.ModuleInfo(None, "b", True)
        assert info == pkgutil.ModuleInfo(None, "a", False)

    def test_make_constructs_from_iterable(self):
        info = pkgutil.ModuleInfo._make([None, "made", False])
        assert info.name == "made" and info.ispkg is False


class TestReadCodeMore:
    def test_empty_payload_raises_eof(self):
        stream = BytesIO(importlib.util.MAGIC_NUMBER + b"\x00" * 12)
        with pytest.raises(EOFError):
            pkgutil.read_code(stream)

    def test_short_header_then_empty_body_raises_eof(self):
        # Exactly the magic plus a short header: the 4-byte magic check passes,
        # then marshal sees an exhausted stream.
        truncated = BytesIO(importlib.util.MAGIC_NUMBER + b"\x00" * 11)
        with pytest.raises(EOFError):
            pkgutil.read_code(truncated)


class TestFileFinderIterationEdgeCases:
    def test_unreadable_directory_yields_nothing(self, tmp_path, monkeypatch):
        d = str(tmp_path)
        make_module(d, "present")
        finder = pkgutil.get_importer(d)

        real_listdir = os.listdir

        def flaky_listdir(path, *args, **kwargs):
            if os.path.abspath(path) == os.path.abspath(d):
                raise OSError("permission denied")
            return real_listdir(path, *args, **kwargs)

        monkeypatch.setattr(pkgutil.os, "listdir", flaky_listdir)
        assert list(pkgutil.iter_importer_modules(finder)) == []

    def test_plain_directory_without_init_is_not_a_package(self, tmp_path,
                                                           isolated_importer_cache):
        d = str(tmp_path)
        os.makedirs(os.path.join(d, "plaindir"))
        make_module(d, "mod1")
        result = dict(pkgutil.iter_importer_modules(pkgutil.get_importer(d)))
        assert result == {"mod1": False}

    def test_directory_name_containing_dot_is_skipped(self, tmp_path,
                                                      isolated_importer_cache):
        d = str(tmp_path)
        make_package(d, "a.b")
        make_module(d, "ok_mod")
        result = dict(pkgutil.iter_importer_modules(pkgutil.get_importer(d)))
        assert result == {"ok_mod": False}

    def test_unreadable_candidate_package_dircontents_is_skipped(
            self, tmp_path, monkeypatch, isolated_importer_cache):
        d = str(tmp_path)
        pkgdir = os.path.join(d, "candidate")
        os.makedirs(pkgdir)
        make_module(d, "real_mod")
        finder = pkgutil.get_importer(d)

        real_listdir = os.listdir

        def flaky_listdir(path, *args, **kwargs):
            if os.path.abspath(path) == os.path.abspath(pkgdir):
                raise OSError("permission denied")
            return real_listdir(path, *args, **kwargs)

        monkeypatch.setattr(pkgutil.os, "listdir", flaky_listdir)
        result = dict(pkgutil.iter_importer_modules(finder))
        assert result == {"real_mod": False}

    def test_package_preferred_over_same_named_module(self, tmp_path,
                                                      isolated_importer_cache):
        d = str(tmp_path)
        make_module(d, "dup")
        make_package(d, "dup")
        infos = list(pkgutil.iter_modules([d]))
        assert [(i.name, i.ispkg) for i in infos] == [("dup", True)]

    def test_dunder_init_file_is_never_yielded(self, tmp_path,
                                               isolated_importer_cache):
        d = str(tmp_path)
        make_module(d, "__init__")
        make_module(d, "kept")
        names = [i.name for i in pkgutil.iter_modules([d])]
        assert names == ["kept"]


class TestIterModulesMore:
    def test_bytes_path_element_is_decoded(self, tmp_path, isolated_importer_cache):
        d = str(tmp_path)
        make_module(d, "bmod")
        infos = list(pkgutil.iter_modules([os.fsencode(d)]))
        assert [i.name for i in infos] == ["bmod"]

    def test_returns_lazy_generator(self, tmp_path, isolated_importer_cache):
        gen = pkgutil.iter_modules([str(tmp_path)])
        assert hasattr(gen, "__iter__") and hasattr(gen, "__next__")
        list(gen)  # exhaust without error

    def test_walk_packages_returns_lazy_generator(self):
        gen = pkgutil.walk_packages([])
        assert hasattr(gen, "__iter__") and hasattr(gen, "__next__")
        assert list(gen) == []

    def test_get_importer_accepts_pathlike(self, tmp_path, isolated_importer_cache):
        finder = pkgutil.get_importer(tmp_path)
        assert isinstance(finder, importlib.machinery.FileFinder)
        assert os.fsdecode(tmp_path) in sys.path_importer_cache


class TestZipImportModules:
    @pytest.fixture
    def bundle(self, tmp_path, monkeypatch, isolated_importer_cache):
        import zipfile

        zip_path = str(tmp_path / "bundle.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("__init__.py", "")
            zf.writestr("zp_mod.py", "VALUE = 1\n")
            zf.writestr("zp_pkg/__init__.py", "")
            zf.writestr("zp_pkg/sub.py", "")
            zf.writestr("zp_pkg/data.txt", "payload")
            zf.writestr("zp_pkg/deep/__init__.py", "")
        monkeypatch.syspath_prepend(zip_path)
        return zip_path

    def test_zipimporter_finder(self, bundle):
        import zipimport

        finder = pkgutil.get_importer(bundle)
        assert isinstance(finder, zipimport.zipimporter)

    def test_iter_modules_from_zip(self, bundle):
        infos = list(pkgutil.iter_modules([bundle]))
        mapping = {i.name: i.ispkg for i in infos}
        assert mapping == {"zp_mod": False, "zp_pkg": True}

    def test_iter_modules_from_zip_with_prefix(self, bundle):
        names = {i.name for i in pkgutil.iter_modules([bundle], "z.")}
        assert names == {"z.zp_mod", "z.zp_pkg"}

    def test_top_level_only_submodules_not_listed(self, bundle):
        names = {i.name for i in pkgutil.iter_modules([bundle])}
        assert "zp_pkg.sub" not in names
        assert "sub" not in names

    def test_registered_dispatch_for_zipimporter(self):
        zipimport = pytest.importorskip("zipimport")
        assert zipimport.zipimporter in pkgutil.iter_importer_modules.registry


class TestExtendPathFinderBranches:
    def test_pep302_find_loader_fallback(self, monkeypatch):
        calls = []

        class LegacyFinder:
            def find_loader(self, name):
                calls.append(name)
                return (None, ["/legacy/portion"])

        monkeypatch.setattr(pkgutil, "get_importer", lambda p: LegacyFinder())
        monkeypatch.setattr(sys, "path", ["/fake-search"])
        assert pkgutil.extend_path([], "legacy_pkg") == ["/legacy/portion"]
        assert calls == ["legacy_pkg"]

    def test_find_spec_with_none_search_locations(self, monkeypatch):
        class Finder:
            def find_spec(self, name):
                return types.SimpleNamespace(submodule_search_locations=None)

        monkeypatch.setattr(pkgutil, "get_importer", lambda p: Finder())
        monkeypatch.setattr(sys, "path", ["/fake-search"])
        assert pkgutil.extend_path([], "ns_pkg") == []

    def test_find_spec_returning_none(self, monkeypatch):
        class Finder:
            def find_spec(self, name):
                return None

        monkeypatch.setattr(pkgutil, "get_importer", lambda p: Finder())
        monkeypatch.setattr(sys, "path", ["/fake-search"])
        assert pkgutil.extend_path([], "absent_pkg") == []

    def test_finder_without_spec_or_loader_contributes_nothing(self, monkeypatch):
        monkeypatch.setattr(pkgutil, "get_importer", lambda p: object())
        monkeypatch.setattr(sys, "path", ["/fake-search"])
        assert pkgutil.extend_path([], "odd_pkg") == []

    def test_none_finder_is_skipped(self, monkeypatch):
        monkeypatch.setattr(pkgutil, "get_importer", lambda p: None)
        monkeypatch.setattr(sys, "path", ["/fake-search"])
        assert pkgutil.extend_path([], "skipped_pkg") == []

    def test_find_spec_takes_precedence_over_find_loader(self, monkeypatch):
        class Both:
            def find_spec(self, name):
                return types.SimpleNamespace(
                    submodule_search_locations=["/from-spec"]
                )

            def find_loader(self, name):
                raise AssertionError("find_loader must not be consulted")

        monkeypatch.setattr(pkgutil, "get_importer", lambda p: Both())
        monkeypatch.setattr(sys, "path", ["/fake-search"])
        assert pkgutil.extend_path([], "both_pkg") == ["/from-spec"]

    def test_unreadable_pkg_file_reports_to_stderr(self, tmp_path, monkeypatch,
                                                   capsys,
                                                   isolated_importer_cache):
        root = str(tmp_path)
        with open(os.path.join(root, "ep_denied.pkg"), "w", encoding="utf-8") as fh:
            fh.write("/should/not/be/read\n")
        monkeypatch.setattr(sys, "path", [root])

        real_open = open

        def denying_open(path, *args, **kwargs):
            if str(path).endswith("ep_denied.pkg"):
                raise OSError("permission denied")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr("builtins.open", denying_open)
        assert pkgutil.extend_path([], "ep_denied") == []
        assert "Can't open" in capsys.readouterr().err

    def test_pkg_file_lines_keep_inner_content(self, tmp_path, monkeypatch,
                                               isolated_importer_cache):
        root = str(tmp_path)
        with open(os.path.join(root, "ep_lines.pkg"), "w", encoding="utf-8") as fh:
            fh.write("no-trailing-newline")
        monkeypatch.setattr(sys, "path", [root])
        assert pkgutil.extend_path([], "ep_lines") == ["no-trailing-newline"]


class TestGetDataBranches:
    def test_spec_none_returns_none(self, monkeypatch):
        monkeypatch.setattr(importlib.util, "find_spec",
                            lambda name, *a, **k: None)
        assert pkgutil.get_data("ghost_pkg", "r.txt") is None

    def test_spec_with_none_loader_returns_none(self, monkeypatch):
        spec = types.SimpleNamespace(loader=None)
        monkeypatch.setattr(importlib.util, "find_spec",
                            lambda name, *a, **k: spec)
        assert pkgutil.get_data("ghost_pkg", "r.txt") is None

    def test_module_without_dunder_file_returns_none(self, monkeypatch):
        loader = types.SimpleNamespace(get_data=lambda p: b"data")
        spec = types.SimpleNamespace(loader=loader)
        module = types.ModuleType("gd_nofile_pkg")
        monkeypatch.setitem(sys.modules, "gd_nofile_pkg", module)
        monkeypatch.setattr(importlib.util, "find_spec",
                            lambda name, *a, **k: spec)
        assert pkgutil.get_data("gd_nofile_pkg", "r.txt") is None

    def test_get_data_receives_joined_os_path(self, monkeypatch):
        seen = {}

        def get_data(path):
            seen["path"] = path
            return b"ok"

        loader = types.SimpleNamespace(get_data=get_data)
        spec = types.SimpleNamespace(loader=loader)
        module = types.ModuleType("gd_path_pkg")
        module.__file__ = os.path.join("base", "gd_path_pkg", "__init__.py")
        monkeypatch.setitem(sys.modules, "gd_path_pkg", module)
        monkeypatch.setattr(importlib.util, "find_spec",
                            lambda name, *a, **k: spec)

        assert pkgutil.get_data("gd_path_pkg", "sub/r.txt") == b"ok"
        assert seen["path"] == os.path.join(
            "base", "gd_path_pkg", "sub", "r.txt"
        )


class TestWalkPackagesMore:
    def test_onerror_receives_prefixed_name(self, tmp_path, monkeypatch):
        root = str(tmp_path)
        make_package(root, "wp8_bad", init="raise ImportError('nope')\n")
        forget_modules("wp8_bad")
        monkeypatch.syspath_prepend(root)
        errors = []
        try:
            list(pkgutil.walk_packages([root], "pfx.", onerror=errors.append))
        finally:
            forget_modules("wp8_bad")
        assert errors == ["pfx.wp8_bad"]

    def test_yielded_items_are_module_info(self, tmp_path, monkeypatch):
        root = str(tmp_path)
        make_module(root, "wp9_mod")
        forget_modules("wp9_mod")
        monkeypatch.syspath_prepend(root)
        try:
            infos = list(pkgutil.walk_packages([root]))
        finally:
            forget_modules("wp9_mod")
        assert infos
        assert all(type(i) is pkgutil.ModuleInfo for i in infos)
        assert {i.name for i in infos} == {"wp9_mod"}


class TestGetLoaderMore:
    def test_named_module_without_loader_or_spec_returns_none(self, monkeypatch):
        module = types.ModuleType("gd_no_loader_named")
        monkeypatch.setitem(sys.modules, "gd_no_loader_named", module)
        with ignore_deprecation():
            assert pkgutil.get_loader("gd_no_loader_named") is None

    def test_find_loader_for_builtin_module(self):
        with ignore_deprecation():
            loader = pkgutil.find_loader("sys")
        assert loader is not None
        assert loader is importlib.util.find_spec("sys").loader

    def test_get_loader_for_package_returns_loader_with_get_data(self):
        with ignore_deprecation():
            loader = pkgutil.get_loader("json")
        assert loader is not None
        assert hasattr(loader, "get_data")
