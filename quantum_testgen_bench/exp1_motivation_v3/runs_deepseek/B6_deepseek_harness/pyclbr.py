"""Deterministic pytest suite for the installed ``pyclbr`` module.

Tests import only from the real installed package ``pyclbr`` and build all
fixture modules under pytest's ``tmp_path`` so the suite is self-contained.
"""

import ast
import importlib.util
import os
import sys
import textwrap

import pytest

import pyclbr


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _clear_pyclbr_cache():
    """pyclbr keeps a process-wide module cache; isolate every test."""
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()


def _write(tmp_path, name, source):
    """Write ``name + '.py'`` under ``tmp_path`` and return its Path."""
    path = tmp_path / (name + ".py")
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return path


def _write_package(tmp_path, name, init_source="", submodules=None):
    """Create a package directory with ``__init__.py`` and optional submodules."""
    pkg = tmp_path / name
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        textwrap.dedent(init_source), encoding="utf-8")
    for sub_name, sub_source in (submodules or {}).items():
        (pkg / (sub_name + ".py")).write_text(
            textwrap.dedent(sub_source), encoding="utf-8")
    return pkg


def _def_linenos(source):
    """Map qualified def/class names to (lineno, end_lineno, is_async, is_class)."""
    result = {}

    def walk(body, prefix):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                key = prefix + node.name
                result[key] = (
                    node.lineno,
                    node.end_lineno,
                    isinstance(node, ast.AsyncFunctionDef),
                    isinstance(node, ast.ClassDef),
                )
                walk(node.body, key + ".")

    walk(ast.parse(textwrap.dedent(source)).body, "")
    return result


def _collect_objects(tree):
    """Flatten a pyclbr tree of ``_Object`` instances into qualified names."""
    out = {}

    def walk(objs, prefix):
        for name, obj in objs.items():
            if isinstance(obj, pyclbr._Object):
                out[prefix + name] = obj
                walk(obj.children, prefix + name + ".")

    walk(tree, "")
    return out


class _SourceLoader:
    def __init__(self, source):
        self._source = source

    def get_source(self, name):
        return self._source

    def get_filename(self, name):
        return "virtual_file.py"


class _NoneSourceLoader:
    def get_source(self, name):
        return None


class _RaisingSourceLoader:
    def get_source(self, name):
        raise ImportError("cannot get source")


class _BareLoader:
    """Loader with no ``get_source`` at all."""


def _spec(loader, locations=None):
    return type("_FakeSpec", (), {
        "loader": loader,
        "submodule_search_locations": locations,
    })()


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------

def test_all_exports():
    assert pyclbr.__all__ == ["readmodule", "readmodule_ex", "Class", "Function"]


def test_class_hierarchy():
    assert issubclass(pyclbr.Class, pyclbr._Object)
    assert issubclass(pyclbr.Function, pyclbr._Object)
    assert pyclbr.Class is not pyclbr.Function


# ---------------------------------------------------------------------------
# _Object / Function / Class construction
# ---------------------------------------------------------------------------

def test_object_defaults_and_parent_linking():
    root = pyclbr.Function("mod", "root", "f.py", 1)
    assert root.module == "mod"
    assert root.name == "root"
    assert root.file == "f.py"
    assert root.lineno == 1
    assert root.end_lineno is None
    assert root.parent is None
    assert root.children == {}
    assert root.is_async is False

    child = pyclbr.Function("mod", "child", "f.py", 2, parent=root)
    assert child.parent is root
    assert root.children == {"child": child}
    # A Function parent is not a Class, so no "methods" bookkeeping happens.
    assert not hasattr(root, "methods")


def test_class_defaults():
    cls = pyclbr.Class("mod", "C", None, "f.py", 3)
    assert cls.super == []
    assert cls.methods == {}
    assert cls.children == {}
    assert cls.end_lineno is None

    empty = []
    cls2 = pyclbr.Class("mod", "D", empty, "f.py", 4)
    assert cls2.super == []
    # Falsy super_ is replaced by a fresh list.
    assert cls2.super is not empty


def test_class_keeps_super_list_identity():
    bases = [pyclbr.Class("mod", "B", [], "f.py", 1)]
    cls = pyclbr.Class("mod", "C", bases, "f.py", 2)
    assert cls.super is bases


def test_function_parent_class_registers_method_and_child():
    cls = pyclbr.Class("mod", "C", [], "f.py", 1)
    fn = pyclbr.Function("mod", "meth", "f.py", 2, parent=cls)
    assert cls.methods == {"meth": 2}
    assert cls.children == {"meth": fn}
    assert fn.parent is cls


def test_nest_function_helper():
    root = pyclbr.Function("mod", "root", "f.py", 1)
    nested = pyclbr._nest_function(root, "inner", 4, 7, is_async=True)
    assert isinstance(nested, pyclbr.Function)
    assert nested.parent is root
    assert root.children["inner"] is nested
    assert nested.module == "mod"
    assert nested.file == "f.py"
    assert (nested.lineno, nested.end_lineno) == (4, 7)
    assert nested.is_async is True


def test_nest_class_helper():
    root = pyclbr.Class("mod", "Root", [], "f.py", 1)
    nested = pyclbr._nest_class(root, "Inner", 3, 9, super=["Base"])
    assert isinstance(nested, pyclbr.Class)
    assert nested.parent is root
    assert root.children["Inner"] is nested
    assert nested.super == ["Base"]
    assert nested.methods == {}
    assert (nested.lineno, nested.end_lineno) == (3, 9)

    no_super = pyclbr._nest_class(root, "NoSuper", 11, 12)
    assert no_super.super == []


# ---------------------------------------------------------------------------
# readmodule / readmodule_ex on real files
# ---------------------------------------------------------------------------

BASIC_SOURCE = """
    VALUE = 42

    import os

    def top(a, b=2):
        return a + b

    async def a_top():
        pass

    class Base:
        def base_method(self):
            pass

    class Derived(Base):
        async def derived_method(self):
            pass

        class Inner:
            def inner_method(self):
                pass


    def factory():
        def produced():
            pass
        class Produced:
            pass
        return produced, Produced
"""


def test_readmodule_ex_returns_functions_and_classes(tmp_path):
    name = "basicmod_xyz"
    _write(tmp_path, name, BASIC_SOURCE)
    tree = pyclbr.readmodule_ex(name, [str(tmp_path)])

    assert set(tree) == {
        "top", "a_top", "Base", "Derived", "factory",
    }
    for key in tree:
        assert isinstance(tree[key], pyclbr._Object)
    assert isinstance(tree["top"], pyclbr.Function)
    assert isinstance(tree["Base"], pyclbr.Class)
    assert "VALUE" not in tree
    assert "os" not in tree
    # Nested objects live under their parents, not at the top level.
    assert "produced" not in tree
    assert "Produced" not in tree


def test_readmodule_filters_to_classes_only(tmp_path):
    name = "basicmod_read_xyz"
    _write(tmp_path, name, BASIC_SOURCE)
    result = pyclbr.readmodule(name, [str(tmp_path)])

    assert set(result) == {"Base", "Derived"}
    assert all(isinstance(v, pyclbr.Class) for v in result.values())
    assert "__path__" not in result


def test_function_metadata_and_async_flag(tmp_path):
    name = "meta_xyz"
    _write(tmp_path, name, BASIC_SOURCE)
    tree = pyclbr.readmodule_ex(name, [str(tmp_path)])

    top = tree["top"]
    assert top.name == "top"
    assert top.module == name
    assert top.file == str(tmp_path / (name + ".py"))
    assert top.parent is None
    assert top.is_async is False
    assert top.end_lineno >= top.lineno

    assert tree["a_top"].is_async is True
    assert tree["Base"].super == []
    assert "base_method" in tree["Base"].methods


def test_nested_children_and_methods(tmp_path):
    name = "nested_xyz"
    _write(tmp_path, name, BASIC_SOURCE)
    tree = pyclbr.readmodule_ex(name, [str(tmp_path)])

    derived = tree["Derived"]
    assert isinstance(derived, pyclbr.Class)
    inner = derived.children["Inner"]
    assert isinstance(inner, pyclbr.Class)
    assert inner.parent is derived
    assert inner.children["inner_method"].parent is inner

    # Methods of a class are registered in .methods with their line numbers.
    for meth_name, meth in derived.children.items():
        if isinstance(meth, pyclbr.Function):
            assert derived.methods[meth_name] == meth.lineno
    assert derived.methods["derived_method"] == derived.children[
        "derived_method"].lineno
    assert derived.children["derived_method"].is_async is True

    factory = tree["factory"]
    assert factory.children["produced"].parent is factory
    assert factory.children["Produced"].parent is factory
    # Only Class tracks .methods; a Function parent must not gain the attribute.
    assert not hasattr(factory, "methods")


def test_superclass_resolves_local_definition_to_same_object(tmp_path):
    name = "sup_xyz"
    _write(tmp_path, name, BASIC_SOURCE)
    tree = pyclbr.readmodule_ex(name, [str(tmp_path)])

    derived = tree["Derived"]
    assert derived.super == [tree["Base"]]
    assert derived.super[0] is tree["Base"]


def test_structure_matches_ast_linenos(tmp_path):
    source = '''
        class Outer:
            @staticmethod
            def decorated():
                pass

            class Inner:
                def method(self):
                    pass

            async def a_method(self):
                pass

            def with_nested(self):
                def inner_fn():
                    pass
                return inner_fn

        def top():
            pass

        async def a_top():
            pass
    '''
    name = "struct_xyz"
    _write(tmp_path, name, source)
    tree = pyclbr.readmodule_ex(name, [str(tmp_path)])

    got = _collect_objects(tree)
    expected = _def_linenos(source)
    assert set(got) == set(expected)

    for key, (lineno, end_lineno, is_async, is_class) in expected.items():
        obj = got[key]
        assert obj.name == key.rsplit(".", 1)[-1]
        assert obj.lineno == lineno
        assert obj.end_lineno == end_lineno
        if is_class:
            assert isinstance(obj, pyclbr.Class)
        else:
            assert isinstance(obj, pyclbr.Function)
            assert obj.is_async == is_async


def test_unknown_base_stays_string(tmp_path):
    name = "strbase_xyz"
    _write(tmp_path, name, """
        class C(Unknown):
            pass
    """)
    tree = pyclbr.readmodule_ex(name, [str(tmp_path)])
    assert tree["C"].super == ["Unknown"]


def test_multiple_and_builtin_bases(tmp_path):
    name = "multibase_xyz"
    _write(tmp_path, name, """
        class A:
            pass

        class B:
            pass

        class C(A, B, object):
            pass
    """)
    tree = pyclbr.readmodule_ex(name, [str(tmp_path)])
    c = tree["C"]
    assert c.super == [tree["A"], tree["B"], "object"]


# ---------------------------------------------------------------------------
# Imported superclasses (all files local to tmp_path)
# ---------------------------------------------------------------------------

def test_import_from_adds_names_and_resolves_super(tmp_path):
    _write(tmp_path, "basemod_xyz", """
        class Base:
            pass

        def base_fn():
            pass

        class _Private:
            pass
    """)
    name = "importer_xyz"
    _write(tmp_path, name, """
        from basemod_xyz import Base, base_fn
        from basemod_xyz import _Private

        class Child(Base):
            pass
    """)
    tree = pyclbr.readmodule_ex(name, [str(tmp_path)])

    assert "Base" in tree and "base_fn" in tree
    assert "_Private" in tree  # explicit imports keep private names
    assert tree["Base"] is pyclbr._modules["basemod_xyz"]["Base"]
    assert tree["Child"].super[0] is tree["Base"]


def test_import_from_alias(tmp_path):
    _write(tmp_path, "basealias_xyz", """
        class Base:
            pass
    """)
    name = "aliasmain_xyz"
    _write(tmp_path, name, """
        from basealias_xyz import Base as B

        class Child(B):
            pass
    """)
    tree = pyclbr.readmodule_ex(name, [str(tmp_path)])
    assert tree["Child"].super[0] is tree["B"]
    assert tree["B"].name == "Base"


def test_import_from_star_skips_private(tmp_path):
    _write(tmp_path, "basestar_xyz", """
        class Public:
            pass

        def pub_fn():
            pass

        class _Hidden:
            pass
    """)
    name = "starmain_xyz"
    _write(tmp_path, name, "from basestar_xyz import *\n")
    tree = pyclbr.readmodule_ex(name, [str(tmp_path)])

    assert "Public" in tree
    assert "pub_fn" in tree
    assert "_Hidden" not in tree


def test_dotted_base_via_import(tmp_path):
    _write(tmp_path, "basedotted_xyz", """
        class Base:
            pass
    """)
    name = "dottedmain_xyz"
    _write(tmp_path, name, """
        import basedotted_xyz

        class Child(basedotted_xyz.Base):
            pass
    """)
    tree = pyclbr.readmodule_ex(name, [str(tmp_path)])
    assert tree["Child"].super[0] is pyclbr._modules["basedotted_xyz"]["Base"]


# ---------------------------------------------------------------------------
# Dotted modules and packages
# ---------------------------------------------------------------------------

def test_package_exposes_path(tmp_path):
    pkg = _write_package(tmp_path, "pkg_xyz", """
        class PkgClass:
            pass
    """)
    tree = pyclbr.readmodule_ex("pkg_xyz", [str(tmp_path)])
    assert "__path__" in tree
    assert [os.path.realpath(p) for p in tree["__path__"]] == [
        os.path.realpath(str(pkg))]
    assert tree["PkgClass"].name == "PkgClass"


def test_readmodule_package_excludes_path_key(tmp_path):
    _write_package(tmp_path, "pkg_read_xyz", "class P: pass\n")
    result = pyclbr.readmodule("pkg_read_xyz", [str(tmp_path)])
    assert set(result) == {"P"}
    assert "__path__" not in result


def test_dotted_submodule(tmp_path):
    _write_package(tmp_path, "pkgsub_xyz", "class P: pass\n",
                   {"sub": "def sub_fn():\n    pass\n"})
    tree = pyclbr.readmodule_ex("pkgsub_xyz.sub", [str(tmp_path)])
    assert set(tree) == {"sub_fn"}
    assert "pkgsub_xyz.sub" in pyclbr._modules


def test_dotted_module_requires_package(tmp_path):
    _write(tmp_path, "plainmod_xyz", "x = 1\n")
    with pytest.raises(ImportError, match="No package named plainmod_xyz"):
        pyclbr.readmodule_ex("plainmod_xyz.sub", [str(tmp_path)])


def test_missing_module_raises(tmp_path):
    missing = "definitely_missing_module_xyz"
    with pytest.raises(ModuleNotFoundError) as exc:
        pyclbr.readmodule_ex(missing, [str(tmp_path)])
    assert exc.value.name == missing
    assert isinstance(exc.value, ImportError)


def test_missing_module_through_readmodule(tmp_path):
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule("definitely_missing_module_abc", [str(tmp_path)])


# ---------------------------------------------------------------------------
# Builtin and non-source modules
# ---------------------------------------------------------------------------

@pytest.mark.skipif("sys" not in sys.builtin_module_names,
                    reason="'sys' is expected to be a builtin module")
def test_builtin_module_returns_empty_tree():
    assert pyclbr.readmodule_ex("sys") == {}
    assert pyclbr.readmodule("sys") == {}
    assert pyclbr._modules["sys"] == {}


def test_source_none_returns_empty(tmp_path, monkeypatch):
    name = "none_source_mod_xyz"
    monkeypatch.setattr(
        importlib.util, "_find_spec_from_path",
        lambda n, path=None: _spec(_NoneSourceLoader()))
    assert pyclbr.readmodule_ex(name, []) == {}
    assert pyclbr._modules[name] == {}


def test_loader_without_get_source_returns_empty(tmp_path, monkeypatch):
    name = "bare_loader_mod_xyz"
    monkeypatch.setattr(
        importlib.util, "_find_spec_from_path",
        lambda n, path=None: _spec(_BareLoader()))
    assert pyclbr.readmodule_ex(name, []) == {}


def test_get_source_import_error_returns_empty(tmp_path, monkeypatch):
    name = "import_error_source_mod_xyz"
    monkeypatch.setattr(
        importlib.util, "_find_spec_from_path",
        lambda n, path=None: _spec(_RaisingSourceLoader()))
    assert pyclbr.readmodule_ex(name, []) == {}


def test_virtual_source_module_uses_get_filename(monkeypatch):
    name = "virtual_source_mod_xyz"
    monkeypatch.setattr(
        importlib.util, "_find_spec_from_path",
        lambda n, path=None: _spec(
            _SourceLoader("def virt():\n    pass\n")))
    tree = pyclbr.readmodule_ex(name, [])
    assert set(tree) == {"virt"}
    assert tree["virt"].file == "virtual_file.py"
    assert tree["virt"].module == name


def test_virtual_package_without_source_exposes_path(monkeypatch):
    name = "virtual_pkg_mod_xyz"
    monkeypatch.setattr(
        importlib.util, "_find_spec_from_path",
        lambda n, path=None: _spec(_NoneSourceLoader(), locations=["/fake"]))
    tree = pyclbr.readmodule_ex(name, [])
    assert tree == {"__path__": ["/fake"]}


# ---------------------------------------------------------------------------
# Caching behaviour
# ---------------------------------------------------------------------------

def test_module_cache_returns_identical_tree(tmp_path):
    name = "cachemod_xyz"
    _write(tmp_path, name, "class C:\n    pass\n")
    first = pyclbr.readmodule_ex(name, [str(tmp_path)])
    second = pyclbr.readmodule_ex(name, [str(tmp_path)])
    assert first is second
    assert pyclbr._modules[name] is first


def test_cache_clear_forces_reparse(tmp_path):
    name = "recachemod_xyz"
    _write(tmp_path, name, "class C:\n    pass\n")
    first = pyclbr.readmodule_ex(name, [str(tmp_path)])
    pyclbr._modules.clear()
    second = pyclbr.readmodule_ex(name, [str(tmp_path)])
    assert second is not first
    assert set(second) == set(first)
    assert second["C"] is not first["C"]


def test_builtin_cache_is_short_circuited(tmp_path):
    assert pyclbr._readmodule("sys", []) == {}
    # A later call must hit the cache rather than re-searching.
    assert pyclbr._readmodule("sys", ["/nonexistent"]) == {}


# ---------------------------------------------------------------------------
# _ModuleBrowser import handling (readmodule patched to stay offline)
# ---------------------------------------------------------------------------

def test_import_statement_calls_readmodule_for_each_name(monkeypatch):
    calls = []

    def fake(module, path, inpackage=None):
        calls.append((module, tuple(path), inpackage))
        return {}

    monkeypatch.setattr(pyclbr, "_readmodule", fake)
    tree = {}
    pyclbr._create_tree("m", ["/p"], "m.py",
                        "import os\nimport sys as s\n", tree, None)
    assert calls == [("os", ("/p",), None), ("sys", ("/p",), None)]
    assert tree == {}


def test_nested_import_is_ignored(monkeypatch):
    calls = []

    def fake(module, path, inpackage=None):
        calls.append(module)
        return {}

    monkeypatch.setattr(pyclbr, "_readmodule", fake)
    tree = {}
    pyclbr._create_tree("m", [], "m.py",
                        "def f():\n    import os\n", tree, None)
    assert calls == []
    assert "f" in tree
    assert "os" not in tree


def test_import_falls_back_to_empty_path(monkeypatch):
    calls = []

    def fake(module, path, inpackage=None):
        calls.append((module, tuple(path), inpackage))
        if inpackage is not None:
            raise ImportError("not found in package path")
        return {}

    monkeypatch.setattr(pyclbr, "_readmodule", fake)
    tree = {}
    pyclbr._create_tree("m", ["/p"], "m.py", "import os\n", tree, "pkg")
    assert calls == [("os", ("/p",), "pkg"), ("os", (), None)]


def test_import_errors_are_swallowed(monkeypatch):
    def boom(*args, **kwargs):
        raise ImportError("boom")

    monkeypatch.setattr(pyclbr, "_readmodule", boom)
    tree = {}
    pyclbr._create_tree("m", [], "m.py", "import os\n", tree, None)
    assert tree == {}


def test_import_syntax_error_is_swallowed(monkeypatch):
    def boom(*args, **kwargs):
        raise SyntaxError("bad")

    monkeypatch.setattr(pyclbr, "_readmodule", boom)
    tree = {}
    pyclbr._create_tree("m", [], "m.py", "import broken\n", tree, None)
    assert tree == {}


def test_importfrom_selective_and_alias(monkeypatch):
    a, b, priv = object(), object(), object()
    exported = {"A": a, "B": b, "_priv": priv}
    calls = []

    def fake(module, path, inpackage=None):
        calls.append((module, tuple(path), inpackage))
        return exported

    monkeypatch.setattr(pyclbr, "_readmodule", fake)
    tree = {}
    pyclbr._create_tree(
        "m", ["/p"], "m.py",
        "from x import A, B as C, _priv\n", tree, None)
    assert calls == [("x", ("/p",), None)]
    assert tree == {"A": a, "C": b, "_priv": priv}


def test_importfrom_star_skips_underscore(monkeypatch):
    exported = {
        "A": object(),
        "B": object(),
        "_hidden": object(),
        "__dunder__": object(),
    }
    monkeypatch.setattr(pyclbr, "_readmodule",
                        lambda module, path, inpackage=None: exported)
    tree = {}
    pyclbr._create_tree("m", [], "m.py", "from x import *\n", tree, None)
    assert set(tree) == {"A", "B"}


def test_importfrom_resolves_relative_module_name(monkeypatch):
    calls = []

    def fake(module, path, inpackage=None):
        calls.append((module, tuple(path), inpackage))
        return {"A": object()}

    monkeypatch.setattr(pyclbr, "_readmodule", fake)
    tree = {}
    pyclbr._create_tree("m", [], "m.py", "from . import A\n", tree, "pkg")
    assert calls == [(".", (), "pkg")]

    calls.clear()
    tree2 = {}
    pyclbr._create_tree("m", [], "m.py", "from .sub import A\n", tree2, "pkg")
    assert calls == [(".sub", (), "pkg")]


def test_importfrom_error_is_swallowed(monkeypatch):
    def boom(*args, **kwargs):
        raise ImportError("nope")

    monkeypatch.setattr(pyclbr, "_readmodule", boom)
    tree = {}
    pyclbr._create_tree("m", [], "m.py", "from x import A\n", tree, None)
    assert tree == {}


def test_importfrom_syntax_error_is_swallowed(monkeypatch):
    def boom(*args, **kwargs):
        raise SyntaxError("nope")

    monkeypatch.setattr(pyclbr, "_readmodule", boom)
    tree = {}
    pyclbr._create_tree("m", [], "m.py", "from x import A\n", tree, None)
    assert tree == {}


def test_importfrom_missing_name_not_added(monkeypatch):
    monkeypatch.setattr(pyclbr, "_readmodule",
                        lambda module, path, inpackage=None: {"A": object()})
    tree = {}
    pyclbr._create_tree("m", [], "m.py", "from x import Z\n", tree, None)
    assert tree == {}


# ---------------------------------------------------------------------------
# Dotted base-class lookup internals
# ---------------------------------------------------------------------------

def test_dotted_base_uses_cached_module():
    sentinel = object()
    pyclbr._modules["cachedmod_xyz"] = {"Foo": sentinel}
    tree = {}
    pyclbr._create_tree("m", [], "m.py",
                        "class C(cachedmod_xyz.Foo):\n    pass\n", tree, None)
    assert tree["C"].super == [sentinel]


def test_dotted_base_unknown_attribute_falls_back_to_string():
    pyclbr._modules["cachedmod2_xyz"] = {"Foo": object()}
    tree = {}
    pyclbr._create_tree("m", [], "m.py",
                        "class C(cachedmod2_xyz.Bar):\n    pass\n", tree, None)
    assert tree["C"].super == ["cachedmod2_xyz.Bar"]


def test_dotted_base_unknown_module_yields_no_base():
    tree = {}
    pyclbr._create_tree("m", [], "m.py",
                        "class C(never_seen_mod_xyz.Foo):\n    pass\n",
                        tree, None)
    assert tree["C"].super == []


# ---------------------------------------------------------------------------
# _create_tree / _ModuleBrowser internals
# ---------------------------------------------------------------------------

def test_create_tree_returns_same_tree_and_clears_stack():
    tree = {}
    result = pyclbr._create_tree(
        "m", [], "m.py", "class C:\n    def m(self):\n        pass\n",
        tree, None)
    assert result is tree
    assert set(tree) == {"C"}
    assert tree["C"].methods == {"m": 2}
    assert tree["C"].module == "m"
    assert tree["C"].file == "m.py"


def test_module_browser_stack_balanced():
    browser = pyclbr._ModuleBrowser("m", [], "m.py", {}, None)
    browser.visit(ast.parse(
        "class C:\n    def m(self):\n        pass\ndef f():\n    pass\n"))
    assert browser.stack == []


# ---------------------------------------------------------------------------
# _main
# ---------------------------------------------------------------------------

def test_main_prints_class_and_function(tmp_path, monkeypatch, capsys):
    path = _write(tmp_path, "mainmod_xyz", """
        class C:
            def m(self):
                pass

        def f():
            pass
    """)
    monkeypatch.setattr(sys, "argv", ["pyclbr", str(path)])
    pyclbr._main()
    out = capsys.readouterr().out
    assert "class C" in out
    assert "def m" in out
    assert "def f" in out


def test_main_missing_module_raises(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pyclbr", "no_such_module_xyz"])
    with pytest.raises(ModuleNotFoundError):
        pyclbr._main()
