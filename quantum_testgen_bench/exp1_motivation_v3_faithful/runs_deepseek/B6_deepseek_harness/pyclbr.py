"""Deterministic pytest unit tests for the installed :mod:`pyclbr` module.

The fixture modules live in ``_pyclbr_fixtures`` next to this file and are
always loaded through ``pyclbr`` with an explicit search path, so the suite
never depends on the ambient ``sys.path`` (except for the intentionally
local, monkeypatched cases).
"""

import importlib.util
import os
import sys
import types

import pytest

import pyclbr

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE_DIR = os.path.join(HERE, "_pyclbr_fixtures")
SHADOW_DIR = os.path.join(HERE, "_pyclbr_shadow")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _isolated_module_cache():
    """pyclbr keeps a global module cache; isolate every test from it."""
    pyclbr._modules.clear()
    try:
        yield
    finally:
        pyclbr._modules.clear()


def _fixture(name):
    return os.path.join(FIXTURE_DIR, name)


def _read_ex(name, path=None):
    return pyclbr.readmodule_ex(name, [FIXTURE_DIR] if path is None else path)


def _linenos(relpath, needle):
    """Return 1-based line numbers of all lines containing *needle*."""
    with open(_fixture(relpath), encoding="utf-8") as fh:
        return [number for number, line in enumerate(fh, 1) if needle in line]


def _lineno(relpath, needle):
    """Return the 1-based line number of the first line containing *needle*."""
    matches = _linenos(relpath, needle)
    if not matches:
        raise AssertionError("{!r} not found in {}".format(needle, relpath))
    return matches[0]


class _FakeLoader:
    """Loader whose ``get_source`` behaviour is configurable."""

    def __init__(self, source=None, exc=None):
        self._source = source
        self._exc = exc

    def get_source(self, name):
        if self._exc is not None:
            raise self._exc
        return self._source

    def get_filename(self, name):
        return os.path.join(FIXTURE_DIR, "fake_module.py")


def _fake_spec(loader, search_locations=None):
    return types.SimpleNamespace(
        loader=loader, submodule_search_locations=search_locations
    )


# ---------------------------------------------------------------------------
# module level API surface
# ---------------------------------------------------------------------------

def test_all_exports_expected_names():
    assert set(pyclbr.__all__) == {"readmodule", "readmodule_ex", "Class", "Function"}


def test_class_and_function_share_object_base():
    assert issubclass(pyclbr.Class, pyclbr._Object)
    assert issubclass(pyclbr.Function, pyclbr._Object)
    assert not issubclass(pyclbr.Function, pyclbr.Class)
    assert not issubclass(pyclbr.Class, pyclbr.Function)


def test_readmodule_ex_top_level_keys_and_types():
    tree = _read_ex("pfix_simple")
    assert set(tree) == {
        "Base",
        "base_func",
        "aliased_func",
        "Plain",
        "Derived",
        "ModDerived",
        "Unknown",
        "top_level",
        "async_top",
        "WithAsync",
    }
    assert all(isinstance(v, (pyclbr.Class, pyclbr.Function)) for v in tree.values())
    assert tree["Plain"].module == "pfix_simple"
    assert tree["Base"].module == "pfix_base"
    assert isinstance(tree["Plain"], pyclbr.Class)
    assert isinstance(tree["base_func"], pyclbr.Function)


def test_readmodule_filters_to_classes_only():
    classes = pyclbr.readmodule("pfix_simple", [FIXTURE_DIR])
    assert set(classes) == {
        "Base",
        "Plain",
        "Derived",
        "ModDerived",
        "Unknown",
        "WithAsync",
    }
    assert all(isinstance(v, pyclbr.Class) for v in classes.values())
    assert "__path__" not in classes


def test_explicit_search_path_is_required_for_fixtures():
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule_ex("pfix_simple")


def test_explicit_path_order_is_respected():
    first = pyclbr.readmodule_ex("pfix_shadow", [SHADOW_DIR, FIXTURE_DIR])
    assert set(first) == {"Shadowed"}
    pyclbr._modules.clear()
    second = pyclbr.readmodule_ex("pfix_shadow", [FIXTURE_DIR, SHADOW_DIR])
    assert set(second) == {"Original"}


def test_empty_module_produces_empty_trees():
    assert _read_ex("pfix_empty") == {}
    assert pyclbr.readmodule("pfix_empty", [FIXTURE_DIR]) == {}


# ---------------------------------------------------------------------------
# imports: aliases, star imports, failure tolerance
# ---------------------------------------------------------------------------

def test_importfrom_alias_is_recorded():
    tree = _read_ex("pfix_simple")
    assert tree["aliased_func"] is tree["base_func"]
    assert tree["aliased_func"].name == "base_func"
    assert tree["aliased_func"].module == "pfix_base"


def test_star_import_copies_public_names_only():
    tree = _read_ex("pfix_simple")
    base = _read_ex("pfix_base")
    assert "_Hidden" not in tree
    assert "_Hidden" in base
    assert tree["Base"] is base["Base"]
    assert tree["base_func"] is base["base_func"]
    assert "GLOBAL" not in tree  # plain assignments are not collected


def test_star_import_from_package_skips_path_key():
    tree = _read_ex("pfix_star_pkg")
    assert set(tree) == {"PkgClass", "pkg_func", "UsesStar"}
    assert "__path__" not in tree
    assert isinstance(tree["PkgClass"], pyclbr.Class)
    assert isinstance(tree["pkg_func"], pyclbr.Function)


def test_importfrom_unknown_name_is_ignored():
    tree = _read_ex("pfix_star_pkg")
    assert "does_not_exist" not in tree


def test_top_level_dotted_import_populates_cache():
    tree = _read_ex("pfix_dottedimport")
    assert set(tree) == {"AfterDottedImport"}
    assert "pfix_subpkg.pfix_child" in pyclbr._modules
    assert "Child" in pyclbr._modules["pfix_subpkg.pfix_child"]


def test_missing_import_is_swallowed():
    tree = _read_ex("pfix_missingimport")
    assert set(tree) == {"Kept"}


def test_unparsable_import_is_swallowed():
    tree = _read_ex("pfix_badimport")
    assert set(tree) == {"StillFine"}


def test_indented_imports_are_ignored():
    tree = _read_ex("pfix_localimport")
    assert set(tree) == {"f"}
    assert "Base" not in tree
    assert "pfix_badsyntax" not in pyclbr._modules


# ---------------------------------------------------------------------------
# class metadata: lineno, end_lineno, file, methods, children
# ---------------------------------------------------------------------------

def test_class_lineno_and_end_lineno():
    tree = _read_ex("pfix_simple")
    plain = tree["Plain"]
    assert plain.lineno == _lineno("pfix_simple.py", "class Plain")
    assert plain.end_lineno == _lineno("pfix_simple.py", "return 2")

    derived = tree["Derived"]
    derived_line = _lineno("pfix_simple.py", "class Derived")
    assert (derived.lineno, derived.end_lineno) == (derived_line, derived_line + 1)


def test_function_lineno_and_end_lineno():
    tree = _read_ex("pfix_simple")
    tl = tree["top_level"]
    assert tl.lineno == _lineno("pfix_simple.py", "def top_level")
    assert tl.end_lineno == _lineno("pfix_simple.py", "return nested\n")

    async_top = tree["async_top"]
    async_line = _lineno("pfix_simple.py", "async def async_top")
    assert (async_top.lineno, async_top.end_lineno) == (async_line, async_line + 1)


def test_file_attribute_points_at_defining_file():
    tree = _read_ex("pfix_simple")
    assert os.path.samefile(tree["Plain"].file, _fixture("pfix_simple.py"))
    assert os.path.samefile(tree["Base"].file, _fixture("pfix_base.py"))


def test_top_level_parents_and_children():
    tree = _read_ex("pfix_simple")
    plain = tree["Plain"]
    assert plain.parent is None
    assert set(plain.children) == {"Inner", "method", "prop"}
    assert plain.children["Inner"].parent is plain
    assert plain.children["method"].parent is plain


def test_methods_mapping_matches_lines():
    tree = _read_ex("pfix_simple")
    plain = tree["Plain"]
    assert plain.methods == {
        "method": _lineno("pfix_simple.py", "def method"),
        "prop": _lineno("pfix_simple.py", "def prop"),
    }
    assert all(isinstance(v, int) for v in plain.methods.values())


def test_nested_class_is_not_a_method_but_is_a_child():
    tree = _read_ex("pfix_simple")
    plain = tree["Plain"]
    inner = plain.children["Inner"]
    assert isinstance(inner, pyclbr.Class)
    assert inner.parent is plain
    assert "Inner" not in plain.methods
    assert inner.methods == {"inner_method": _lineno("pfix_simple.py", "def inner_method")}
    assert inner.module == "pfix_simple"
    assert "Inner" not in tree


def test_nested_functions_and_classes_under_function():
    tree = _read_ex("pfix_simple")
    tl = tree["top_level"]
    assert set(tl.children) == {"nested", "NestedClass"}
    assert "nested" not in tree
    assert "NestedClass" not in tree

    nested = tl.children["nested"]
    assert isinstance(nested, pyclbr.Function)
    assert nested.parent is tl
    assert set(nested.children) == {"nested_async"}
    assert nested.children["nested_async"].is_async is True
    assert not hasattr(nested, "methods")  # only Class instances own methods

    nested_class = tl.children["NestedClass"]
    assert isinstance(nested_class, pyclbr.Class)
    assert nested_class.parent is tl
    assert nested_class.methods == {
        "nested_method": _lineno("pfix_simple.py", "def nested_method")
    }


def test_async_detection():
    tree = _read_ex("pfix_simple")
    assert tree["async_top"].is_async is True
    assert tree["top_level"].is_async is False

    with_async = tree["WithAsync"]
    assert with_async.methods == {"amethod": _lineno("pfix_simple.py", "async def amethod")}
    amethod = with_async.children["amethod"]
    assert amethod.is_async is True
    assert amethod.parent is with_async


# ---------------------------------------------------------------------------
# superclass resolution
# ---------------------------------------------------------------------------

def test_known_super_resolves_to_class_instance():
    tree = _read_ex("pfix_simple")
    assert tree["Derived"].super == [tree["Base"]]
    assert tree["Derived"].super[0] is tree["Base"]


def test_module_qualified_super_resolves_from_cache():
    tree = _read_ex("pfix_simple")
    sup = tree["ModDerived"].super
    assert len(sup) == 1
    assert isinstance(sup[0], pyclbr.Class)
    assert sup[0].name == "Base"
    assert sup[0].module == "pfix_modbase"
    assert sup[0] is pyclbr._modules["pfix_modbase"]["Base"]


def test_mixed_known_and_unknown_supers():
    tree = _read_ex("pfix_simple")
    sup = tree["Unknown"].super
    assert len(sup) == 2
    assert sup[0] == "MissingBase"
    assert isinstance(sup[1], pyclbr.Class)
    assert sup[1].module == "pfix_modbase"


def test_super_resolved_through_import_statement():
    tree = _read_ex("pfix_imports")
    sup = tree["Imported"].super
    assert len(sup) == 1
    assert isinstance(sup[0], pyclbr.Class)
    assert sup[0].name == "Base"
    assert sup[0].module == "pfix_base"
    assert tree["Imported"].methods == {"extra": _lineno("pfix_imports.py", "def extra")}


def test_base_that_resolves_to_imported_function_is_kept():
    # The visitor does not check that a known base name is actually a class.
    tree = _read_ex("pfix_funcbase")
    assert set(tree) == {"UsesFunc", "base_func"}
    assert isinstance(tree["base_func"], pyclbr.Function)
    assert tree["UsesFunc"].super == [tree["base_func"]]


def test_unusual_base_expressions_become_strings():
    tree = _read_ex("pfix_weird")
    assert tree["Subscripted"].super == ["list[int]"]
    assert tree["Starred"].super == ["*bases"]
    assert tree["Early"].super == ["Late"]  # forward reference, not known yet
    assert isinstance(tree["Late"], pyclbr.Class)

    multiple = tree["Multiple"].super
    assert isinstance(multiple[0], pyclbr.Class)
    assert multiple[0].name == "Base"
    assert multiple[1] == "Missing"


def test_multi_dotted_base_is_dropped_when_module_unknown():
    # ``a.b.C`` is split as module "b", class "C"; "b" is not in the module
    # cache, so nothing is appended for this base.
    tree = _read_ex("pfix_weird")
    assert tree["Deep"].super == []


def test_duplicate_definition_last_one_wins():
    tree = _read_ex("pfix_weird")
    first_line, second_line = _linenos("pfix_weird.py", "def dup")
    assert first_line < second_line
    assert tree["dup"].lineno == second_line
    assert tree["dup"].end_lineno == second_line + 1


def test_decorated_method_line_number_is_def_line():
    tree = _read_ex("pfix_simple")
    plain = tree["Plain"]
    assert plain.methods["prop"] == _lineno("pfix_simple.py", "def prop")
    assert plain.methods["prop"] == _lineno("pfix_simple.py", "@property") + 1


def test_decorated_definitions_use_definition_line():
    tree = _read_ex("pfix_decorated")
    decorated = tree["Decorated"]
    assert decorated.lineno == _lineno("pfix_decorated.py", "class Decorated")
    assert decorated.lineno == _lineno("pfix_decorated.py", "@deco") + 1
    assert decorated.methods == {"m": _lineno("pfix_decorated.py", "def m")}
    assert decorated.children["m"].lineno == _lineno("pfix_decorated.py", "def m")

    decorated_async = tree["decorated_async"]
    assert decorated_async.is_async is True
    assert decorated_async.lineno == _lineno(
        "pfix_decorated.py", "async def decorated_async"
    )


def test_definitions_inside_module_level_if_are_collected():
    tree = _read_ex("pfix_conditional")
    assert set(tree) == {"Conditional", "conditional_func"}
    assert isinstance(tree["Conditional"], pyclbr.Class)
    assert isinstance(tree["conditional_func"], pyclbr.Function)
    assert tree["Conditional"].parent is None
    assert tree["conditional_func"].parent is None


# ---------------------------------------------------------------------------
# packages and dotted modules
# ---------------------------------------------------------------------------

def test_package_tree_exposes_path_and_members():
    tree = _read_ex("pfix_subpkg")
    assert "__path__" in tree
    assert any(
        os.path.samefile(entry, _fixture("pfix_subpkg"))
        for entry in tree["__path__"]
    )
    assert isinstance(tree["PkgClass"], pyclbr.Class)
    assert isinstance(tree["pkg_func"], pyclbr.Function)
    assert tree["PkgClass"].module == "pfix_subpkg"


def test_readmodule_on_package_returns_only_classes():
    classes = pyclbr.readmodule("pfix_subpkg", [FIXTURE_DIR])
    assert set(classes) == {"PkgClass"}
    assert "__path__" not in classes


def test_dotted_submodule_read_in_package_context():
    tree = _read_ex("pfix_subpkg.pfix_child")
    assert set(tree) == {"Child"}
    child = tree["Child"]
    assert child.module == "pfix_subpkg.pfix_child"
    assert child.name == "Child"
    assert child.parent is None
    assert child.methods == {
        "child_method": _lineno("pfix_subpkg/pfix_child.py", "def child_method")
    }
    assert "pfix_subpkg" in pyclbr._modules
    assert "pfix_subpkg.pfix_child" in pyclbr._modules
    assert "Child" in pyclbr._modules["pfix_subpkg.pfix_child"]


def test_dotted_submodule_under_non_package_raises():
    with pytest.raises(ImportError) as excinfo:
        _read_ex("pfix_simple.pfix_child")
    assert str(excinfo.value) == "No package named pfix_simple"
    # ModuleNotFoundError is a subclass of ImportError, so make sure this is
    # the plain ImportError branch, not a lookup failure.
    assert not isinstance(excinfo.value, ModuleNotFoundError)


def test_deeply_dotted_submodule_resolves_recursively():
    tree = _read_ex("pfix_subpkg.pfix_inner.pfix_deep")
    assert set(tree) == {"Deep"}
    deep = tree["Deep"]
    assert deep.module == "pfix_subpkg.pfix_inner.pfix_deep"
    assert deep.methods == {
        "deep_method": _lineno("pfix_subpkg/pfix_inner/pfix_deep.py", "def deep_method")
    }
    assert set(pyclbr._modules) >= {
        "pfix_subpkg",
        "pfix_subpkg.pfix_inner",
        "pfix_subpkg.pfix_inner.pfix_deep",
    }
    assert "Deep" in pyclbr._modules["pfix_subpkg.pfix_inner.pfix_deep"]


def test_readmodule_of_inner_package_returns_no_classes():
    assert pyclbr.readmodule("pfix_subpkg.pfix_inner", [FIXTURE_DIR]) == {}


def test_relative_imports_do_not_break_submodule_reading():
    tree = _read_ex("pfix_subpkg.pfix_relative")
    assert set(tree) == {"Relative"}
    assert tree["Relative"].module == "pfix_subpkg.pfix_relative"


def test_dotted_module_read_twice_returns_cached_tree():
    first = _read_ex("pfix_subpkg.pfix_child")
    second = _read_ex("pfix_subpkg.pfix_child")
    assert first is second
    assert pyclbr._modules["pfix_subpkg.pfix_child"] is first


def test_package_import_falls_back_to_sys_path(monkeypatch):
    # While browsing a package, ``import pfix_extra`` first looks for
    # ``pfix_subpkg.pfix_extra``; only the fallback lookup with an empty path
    # (i.e. plain ``sys.path``) can find the top-level module.
    monkeypatch.syspath_prepend(FIXTURE_DIR)
    tree = _read_ex("pfix_subpkg.pfix_syspathimport")
    assert set(tree) == {"SysPathImport"}
    assert "pfix_extra" in pyclbr._modules
    assert "Extra" in pyclbr._modules["pfix_extra"]


def test_dotted_import_inside_package_keeps_inpackage_prefix():
    tree = _read_ex("pfix_subpkg.pfix_dottedlocal")
    assert set(tree) == {"DottedLocal"}
    assert "pfix_subpkg.pfix_inner" in pyclbr._modules
    assert "pfix_subpkg.pfix_inner.pfix_deep" in pyclbr._modules
    assert "Deep" in pyclbr._modules["pfix_subpkg.pfix_inner.pfix_deep"]


def test_dotted_module_with_missing_root_raises():
    with pytest.raises(ModuleNotFoundError):
        _read_ex("pfix_absent_pkg.pfix_child")


# ---------------------------------------------------------------------------
# error conditions and loader edge cases
# ---------------------------------------------------------------------------

def test_missing_module_raises_with_module_name(monkeypatch):
    monkeypatch.setattr(importlib.util, "_find_spec_from_path", lambda name, path: None)
    with pytest.raises(ModuleNotFoundError) as excinfo:
        _read_ex("pfix_absent_module", [])
    assert excinfo.value.name == "pfix_absent_module"


def test_real_missing_module_raises():
    with pytest.raises(ModuleNotFoundError):
        _read_ex("pfix_totally_absent_module_xyz", [])


def test_syntax_error_in_requested_module_propagates():
    with pytest.raises(SyntaxError):
        _read_ex("pfix_badsyntax")


def test_builtin_module_yields_empty_tree():
    assert "sys" in sys.builtin_module_names
    assert _read_ex("sys", []) == {}
    assert pyclbr.readmodule("sys", []) == {}
    # A builtin is cached as an empty tree.
    assert pyclbr._modules["sys"] == {}


def test_default_path_argument_accepts_builtin_module():
    pyclbr._modules.clear()
    assert pyclbr.readmodule_ex("sys") == {}
    assert pyclbr.readmodule("sys") == {}


def test_loader_without_get_source_returns_empty_tree(monkeypatch):
    spec = _fake_spec(types.SimpleNamespace())
    monkeypatch.setattr(importlib.util, "_find_spec_from_path", lambda name, path: spec)
    assert _read_ex("pfix_nosource", []) == {}


def test_loader_raising_import_error_returns_empty_tree(monkeypatch):
    loader = _FakeLoader(exc=ImportError("not python source"))
    spec = _fake_spec(loader)
    monkeypatch.setattr(importlib.util, "_find_spec_from_path", lambda name, path: spec)
    assert _read_ex("pfix_compiled", []) == {}


def test_loader_returning_no_source_returns_empty_tree(monkeypatch):
    loader = _FakeLoader(source=None)
    spec = _fake_spec(loader)
    monkeypatch.setattr(importlib.util, "_find_spec_from_path", lambda name, path: spec)
    assert _read_ex("pfix_none_source", []) == {}


def test_fake_spec_source_is_parsed(monkeypatch):
    loader = _FakeLoader(source="class FromFake:\n    def m(self):\n        pass\n")
    spec = _fake_spec(loader)
    monkeypatch.setattr(importlib.util, "_find_spec_from_path", lambda name, path: spec)
    tree = _read_ex("pfix_fake", [])
    assert set(tree) == {"FromFake"}
    assert tree["FromFake"].module == "pfix_fake"
    assert tree["FromFake"].methods == {"m": 2}
    assert tree["FromFake"].end_lineno == 3


def test_fake_package_records_path(monkeypatch):
    loader = _FakeLoader(source="class FromFakePkg:\n    pass\n")
    spec = _fake_spec(loader, search_locations=["/fake/pkg"])
    monkeypatch.setattr(importlib.util, "_find_spec_from_path", lambda name, path: spec)
    tree = _read_ex("pfix_fake_pkg", [])
    assert tree["__path__"] == ["/fake/pkg"]
    assert isinstance(tree["FromFakePkg"], pyclbr.Class)


def test_fake_package_path_rejects_submodule_of_module(monkeypatch):
    loader = _FakeLoader(source="")
    spec = _fake_spec(loader, search_locations=None)
    monkeypatch.setattr(importlib.util, "_find_spec_from_path", lambda name, path: spec)
    with pytest.raises(ImportError, match="No package named"):
        _read_ex("pfix_fake_mod.child", [])


# ---------------------------------------------------------------------------
# module cache
# ---------------------------------------------------------------------------

def test_reading_same_module_twice_returns_cached_object():
    first = _read_ex("pfix_simple")
    second = _read_ex("pfix_simple")
    assert first is second
    assert pyclbr._modules["pfix_simple"] is first


def test_cache_prefill_short_circuits_reading():
    sentinel = {"Sentinel": object()}
    pyclbr._modules["pfix_prefilled"] = sentinel
    assert _read_ex("pfix_prefilled") is sentinel


# ---------------------------------------------------------------------------
# direct construction of the public data classes
# ---------------------------------------------------------------------------

def test_object_attributes_direct_construction():
    obj = pyclbr._Object("mod", "name", "file.py", 4, 9, None)
    assert (obj.module, obj.name, obj.file) == ("mod", "name", "file.py")
    assert (obj.lineno, obj.end_lineno) == (4, 9)
    assert obj.parent is None
    assert obj.children == {}


def test_function_defaults_and_parent_linking():
    fn = pyclbr.Function("m", "f", "f.py", 3)
    assert fn.end_lineno is None
    assert fn.parent is None
    assert fn.children == {}
    assert fn.is_async is False

    parent = pyclbr.Class("m", "P", None, "f.py", 1)
    child = pyclbr.Function("m", "g", "f.py", 5, parent=parent)
    assert child.parent is parent
    assert parent.children["g"] is child


def test_function_registers_as_method_of_class_parent():
    cls = pyclbr.Class("m", "C", None, "f.py", 1)
    method = pyclbr.Function("m", "meth", "f.py", 7, parent=cls)
    assert cls.methods == {"meth": 7}
    assert cls.children["meth"] is method


def test_function_under_function_does_not_register_method():
    outer = pyclbr.Function("m", "outer", "f.py", 1)
    inner = pyclbr.Function("m", "inner", "f.py", 2, parent=outer)
    assert outer.children["inner"] is inner
    assert not hasattr(outer, "methods")


def test_async_function_flag_direct():
    fn = pyclbr.Function("m", "f", "f.py", 1, is_async=True, end_lineno=2)
    assert fn.is_async is True
    assert fn.end_lineno == 2


def test_class_defaults_and_super_normalization():
    cls = pyclbr.Class("m", "C", None, "f.py", 2)
    assert cls.super == []
    assert cls.methods == {}
    assert cls.children == {}
    assert cls.end_lineno is None

    base = pyclbr.Class("m", "B", None, "f.py", 1)
    derived = pyclbr.Class("m", "D", [base], "f.py", 2, end_lineno=3)
    assert derived.super == [base]


def test_class_state_is_per_instance():
    first = pyclbr.Class("m", "A", None, "f.py", 1)
    second = pyclbr.Class("m", "B", None, "f.py", 1)
    pyclbr.Function("m", "x", "f.py", 2, parent=first)
    assert first.methods == {"x": 2}
    assert second.methods == {}
    assert first.children != second.children
    assert first.super is not second.super


def test_child_registration_overwrites_same_name():
    parent = pyclbr.Class("m", "P", None, "f.py", 1)
    pyclbr.Function("m", "dup", "f.py", 2, parent=parent)
    second = pyclbr.Function("m", "dup", "f.py", 5, parent=parent)
    assert parent.children["dup"] is second
    assert parent.methods["dup"] == 5


def test_nest_function_helper():
    outer = pyclbr.Class("m", "Outer", None, "f.py", 1)
    fn = pyclbr._nest_function(outer, "inner_fn", 10, 20, is_async=True)
    assert isinstance(fn, pyclbr.Function)
    assert (fn.module, fn.name, fn.file) == ("m", "inner_fn", "f.py")
    assert (fn.lineno, fn.end_lineno) == (10, 20)
    assert fn.parent is outer
    assert fn.is_async is True
    assert outer.children["inner_fn"] is fn


def test_nest_class_helper():
    outer = pyclbr.Class("m", "Outer", None, "f.py", 1)
    inner = pyclbr._nest_class(outer, "Inner", 30, 40)
    assert isinstance(inner, pyclbr.Class)
    assert inner.parent is outer
    assert (inner.lineno, inner.end_lineno) == (30, 40)
    assert inner.super == []
    assert outer.children["Inner"] is inner

    base = pyclbr.Class("m", "Base", None, "f.py", 1)
    derived = pyclbr._nest_class(outer, "Derived", 50, 60, super=[base])
    assert derived.super == [base]


def test_create_tree_direct():
    source = "class A:\n    def m(self):\n        pass\n"
    tree = {}
    result = pyclbr._create_tree("some.mod", [], "some/mod.py", source, tree, None)
    assert result is tree
    assert set(tree) == {"A"}
    a = tree["A"]
    assert a.module == "some.mod"
    assert a.file == "some/mod.py"
    assert (a.lineno, a.end_lineno) == (1, 3)
    assert a.methods == {"m": 2}


def test_create_tree_nested_structures_direct():
    source = (
        "def outer():\n"
        "    class Inner:\n"
        "        def im(self):\n"
        "            pass\n"
        "    def inner_fn():\n"
        "        pass\n"
    )
    tree = pyclbr._create_tree("m", [], "m.py", source, {}, None)
    outer = tree["outer"]
    assert set(outer.children) == {"Inner", "inner_fn"}
    assert outer.children["Inner"].methods == {"im": 3}
    assert outer.children["inner_fn"].parent is outer


# ---------------------------------------------------------------------------
# _main visual check helper
# ---------------------------------------------------------------------------

def test_main_prints_module_tree(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["pyclbr", _fixture("pfix_simple.py")])
    pyclbr._main()
    out = capsys.readouterr().out
    assert "class Plain" in out
    assert "class Inner" in out
    assert "def top_level" in out
    assert "def async_top" in out


def test_main_handles_package_path_entry(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["pyclbr", _fixture("pfix_subpkg")])
    pyclbr._main()
    out = capsys.readouterr().out
    assert "class PkgClass" in out
    assert "def pkg_func" in out


def test_main_propagates_missing_module(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pyclbr", "pfix_absent_zzz_module"])
    with pytest.raises(ModuleNotFoundError):
        pyclbr._main()


def test_main_defaults_to_module_file_when_no_argument(monkeypatch, capsys):
    # With no argv[1], _main falls back to the module's own __file__; point
    # that at a local fixture so no file outside this directory is read.
    monkeypatch.setattr(pyclbr, "__file__", _fixture("pfix_simple.py"))
    monkeypatch.setattr(sys, "argv", ["pyclbr"])
    pyclbr._main()
    out = capsys.readouterr().out
    assert "class Plain" in out
    assert "def async_top" in out
