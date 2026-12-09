"""Deterministic pytest unit tests for the installed ``pyclbr`` module."""

import os
import sys
import textwrap

import pytest

import pyclbr
from pyclbr import Class, Function, _Object, readmodule, readmodule_ex


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def write_module(tmp_path, name, source):
    """Write *source* to ``<tmp_path>/<name>.py`` and return the directory."""
    path = tmp_path / (name + ".py")
    path.write_text(textwrap.dedent(source))
    return str(tmp_path)


@pytest.fixture(autouse=True)
def clear_cache():
    """pyclbr caches parsed modules globally; isolate every test."""
    saved = dict(pyclbr._modules)
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()
    pyclbr._modules.update(saved)


# ---------------------------------------------------------------------------
# _Object / Function / Class construction
# ---------------------------------------------------------------------------

class TestObjectConstruction:
    def test_object_attributes(self):
        ob = _Object("mod", "name", "file.py", 3, 9, None)
        assert ob.module == "mod"
        assert ob.name == "name"
        assert ob.file == "file.py"
        assert ob.lineno == 3
        assert ob.end_lineno == 9
        assert ob.parent is None
        assert ob.children == {}

    def test_object_registers_in_parent_children(self):
        parent = _Object("m", "p", "f", 1, 5, None)
        child = _Object("m", "c", "f", 2, 3, parent)
        assert parent.children == {"c": child}
        assert child.parent is parent

    def test_function_defaults(self):
        fn = Function("m", "f", "f.py", 10)
        assert fn.name == "f"
        assert fn.lineno == 10
        assert fn.end_lineno is None
        assert fn.parent is None
        assert fn.is_async is False
        assert fn.children == {}

    def test_function_is_async_flag(self):
        fn = Function("m", "f", "f.py", 1, is_async=True)
        assert fn.is_async is True

    def test_function_nested_in_class_registers_method(self):
        cls = Class("m", "C", [], "f.py", 1)
        fn = Function("m", "meth", "f.py", 5, parent=cls)
        assert cls.methods == {"meth": 5}
        assert cls.children == {"meth": fn}

    def test_function_nested_in_function_not_a_method(self):
        outer = Function("m", "outer", "f.py", 1)
        inner = Function("m", "inner", "f.py", 2, parent=outer)
        assert outer.children == {"inner": inner}
        assert not hasattr(outer, "methods")

    def test_class_defaults(self):
        cls = Class("m", "C", None, "f.py", 1)
        assert cls.super == []
        assert cls.methods == {}
        assert cls.children == {}
        assert cls.end_lineno is None

    def test_class_super_preserved(self):
        cls = Class("m", "C", ["A", "B"], "f.py", 1)
        assert cls.super == ["A", "B"]

    def test_class_nested_in_class(self):
        outer = Class("m", "Outer", [], "f.py", 1)
        inner = Class("m", "Inner", [], "f.py", 2, parent=outer)
        assert outer.children == {"Inner": inner}
        assert inner.parent is outer

    def test_isinstance_relationships(self):
        assert issubclass(Function, _Object)
        assert issubclass(Class, _Object)
        assert isinstance(Function("m", "f", "f", 1), _Object)
        assert isinstance(Class("m", "C", [], "f", 1), _Object)


# ---------------------------------------------------------------------------
# _nest_function / _nest_class helpers
# ---------------------------------------------------------------------------

class TestNestHelpers:
    def test_nest_function(self):
        ob = _Object("m", "p", "f.py", 1, 10, None)
        fn = pyclbr._nest_function(ob, "inner", 2, 4, is_async=True)
        assert isinstance(fn, Function)
        assert fn.name == "inner"
        assert fn.lineno == 2
        assert fn.end_lineno == 4
        assert fn.is_async is True
        assert fn.parent is ob
        assert ob.children["inner"] is fn

    def test_nest_class(self):
        ob = _Object("m", "p", "f.py", 1, 10, None)
        cls = pyclbr._nest_class(ob, "Inner", 2, 4, super=["Base"])
        assert isinstance(cls, Class)
        assert cls.name == "Inner"
        assert cls.super == ["Base"]
        assert cls.parent is ob
        assert ob.children["Inner"] is cls


# ---------------------------------------------------------------------------
# readmodule / readmodule_ex on real files
# ---------------------------------------------------------------------------

class TestReadModule:
    def test_readmodule_ex_simple(self, tmp_path):
        d = write_module(tmp_path, "simple", """
            def top():
                pass

            class A:
                def method(self):
                    pass

            class B(A):
                pass
        """)
        tree = readmodule_ex("simple", [d])
        assert set(tree) == {"top", "A", "B"}
        assert isinstance(tree["top"], Function)
        assert isinstance(tree["A"], Class)
        assert tree["A"].methods == {"method": 6}
        assert tree["B"].super == [tree["A"]]

    def test_readmodule_filters_functions(self, tmp_path):
        d = write_module(tmp_path, "mixed", """
            def f():
                pass

            class C:
                pass
        """)
        tree = readmodule("mixed", [d])
        assert set(tree) == {"C"}
        assert isinstance(tree["C"], Class)

    def test_readmodule_ex_includes_functions(self, tmp_path):
        d = write_module(tmp_path, "mixed2", """
            def f():
                pass

            class C:
                pass
        """)
        tree = readmodule_ex("mixed2", [d])
        assert set(tree) == {"f", "C"}

    def test_lineno_and_end_lineno(self, tmp_path):
        d = write_module(tmp_path, "lines", """
            def f():
                x = 1
                return x

            class C:
                pass
        """)
        tree = readmodule_ex("lines", [d])
        assert tree["f"].lineno == 2
        assert tree["f"].end_lineno == 4
        assert tree["C"].lineno == 6
        assert tree["C"].end_lineno == 7

    def test_async_function(self, tmp_path):
        d = write_module(tmp_path, "asyncmod", """
            async def af():
                pass

            def sf():
                pass
        """)
        tree = readmodule_ex("asyncmod", [d])
        assert tree["af"].is_async is True
        assert tree["sf"].is_async is False

    def test_nested_functions_and_classes(self, tmp_path):
        d = write_module(tmp_path, "nested", """
            class Outer:
                class Inner:
                    def m(self):
                        pass

                def method(self):
                    def local():
                        pass
                    return local
        """)
        tree = readmodule_ex("nested", [d])
        outer = tree["Outer"]
        assert set(outer.children) == {"Inner", "method"}
        inner = outer.children["Inner"]
        assert inner.parent is outer
        assert inner.methods == {"m": 4}
        method = outer.children["method"]
        assert "local" in method.children
        assert method.children["local"].parent is method

    def test_module_attribute_is_full_name(self, tmp_path):
        d = write_module(tmp_path, "modname", "class C:\n    pass\n")
        tree = readmodule_ex("modname", [d])
        assert tree["C"].module == "modname"
        assert tree["C"].file.endswith("modname.py")

    def test_unknown_superclass_is_string(self, tmp_path):
        d = write_module(tmp_path, "unknownbase", """
            class C(DoesNotExist):
                pass
        """)
        tree = readmodule_ex("unknownbase", [d])
        assert tree["C"].super == ["DoesNotExist"]

    def test_dotted_superclass_unknown_module(self, tmp_path):
        # A dotted base whose module is not in the cache contributes nothing.
        d = write_module(tmp_path, "dotsuper", """
            class C(somemod.Base):
                pass
        """)
        tree = readmodule_ex("dotsuper", [d])
        assert tree["C"].super == []

    def test_dotted_superclass_known_module(self, tmp_path):
        write_module(tmp_path, "basemod", "class Base:\n    pass\n")
        d = write_module(tmp_path, "dotsuper2", """
            import basemod

            class C(basemod.Base):
                pass
        """)
        tree = readmodule_ex("dotsuper2", [d])
        assert tree["C"].super == [pyclbr._modules["basemod"]["Base"]]

    def test_multiple_bases(self, tmp_path):
        d = write_module(tmp_path, "multibase", """
            class A:
                pass

            class B:
                pass

            class C(A, B):
                pass
        """)
        tree = readmodule_ex("multibase", [d])
        assert tree["C"].super == [tree["A"], tree["B"]]

    def test_import_from_reexports(self, tmp_path):
        write_module(tmp_path, "base_mod", """
            class Base:
                pass

            def helper():
                pass
        """)
        d = write_module(tmp_path, "importer", """
            from base_mod import Base, helper
        """)
        tree = readmodule_ex("importer", [d])
        assert "Base" in tree
        assert "helper" in tree
        assert isinstance(tree["Base"], Class)
        assert isinstance(tree["helper"], Function)

    def test_import_from_asname(self, tmp_path):
        write_module(tmp_path, "base_mod2", "class Base:\n    pass\n")
        d = write_module(tmp_path, "importer2", """
            from base_mod2 import Base as Renamed
        """)
        tree = readmodule_ex("importer2", [d])
        assert "Renamed" in tree
        assert "Base" not in tree

    def test_import_star(self, tmp_path):
        write_module(tmp_path, "starmod", """
            class Public:
                pass

            class _Private:
                pass

            def pubfunc():
                pass
        """)
        d = write_module(tmp_path, "starimporter", """
            from starmod import *
        """)
        tree = readmodule_ex("starimporter", [d])
        assert "Public" in tree
        assert "pubfunc" in tree
        assert "_Private" not in tree

    def test_import_statement_is_parsed(self, tmp_path):
        write_module(tmp_path, "plainimport", "class Imported:\n    pass\n")
        d = write_module(tmp_path, "usesimport", """
            import plainimport

            class C(plainimport.Imported):
                pass
        """)
        tree = readmodule_ex("usesimport", [d])
        assert tree["C"].super == [pyclbr._modules["plainimport"]["Imported"]]

    def test_indented_import_ignored(self, tmp_path):
        d = write_module(tmp_path, "indented", """
            def f():
                import os
                from os import path
        """)
        # Should not raise and should not pull in os symbols.
        tree = readmodule_ex("indented", [d])
        assert set(tree) == {"f"}

    def test_missing_module_raises(self, tmp_path):
        with pytest.raises(ModuleNotFoundError):
            readmodule_ex("definitely_not_a_real_module_xyz", [str(tmp_path)])

    def test_missing_module_error_name(self, tmp_path):
        with pytest.raises(ModuleNotFoundError) as exc:
            readmodule_ex("no_such_mod_abc", [str(tmp_path)])
        assert exc.value.name == "no_such_mod_abc"

    def test_builtin_module_returns_empty(self):
        tree = readmodule_ex("sys")
        assert tree == {}

    def test_cache_returns_same_object(self, tmp_path):
        d = write_module(tmp_path, "cached", "class C:\n    pass\n")
        first = readmodule_ex("cached", [d])
        second = readmodule_ex("cached", [d])
        assert first is second

    def test_package_has_path_key(self, tmp_path):
        pkg = tmp_path / "mypkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("class PkgClass:\n    pass\n")
        tree = readmodule_ex("mypkg", [str(tmp_path)])
        assert "__path__" in tree
        assert isinstance(tree["__path__"], list)
        assert "PkgClass" in tree

    def test_dotted_submodule(self, tmp_path):
        pkg = tmp_path / "pkg2"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "sub.py").write_text("class Sub:\n    pass\n")
        tree = readmodule_ex("pkg2.sub", [str(tmp_path)])
        assert "Sub" in tree

    def test_dotted_module_no_package_raises(self, tmp_path):
        with pytest.raises(ImportError):
            readmodule_ex("notapkg.sub", [str(tmp_path)])

    def test_syntax_error_propagates(self, tmp_path):
        d = write_module(tmp_path, "broken", "def f(:\n    pass\n")
        with pytest.raises(SyntaxError):
            readmodule_ex("broken", [d])

    def test_empty_module(self, tmp_path):
        d = write_module(tmp_path, "emptymod", "")
        tree = readmodule_ex("emptymod", [d])
        assert tree == {}

    def test_path_default_none_uses_sys_path(self, tmp_path):
        # A module placed on sys.path (via monkeypatch) is found with path=None.
        d = write_module(tmp_path, "onpath", "class OnPath:\n    pass\n")
        import sys as _sys
        _sys.path.insert(0, d)
        try:
            tree = readmodule_ex("onpath")
        finally:
            _sys.path.remove(d)
        assert "OnPath" in tree
        assert isinstance(tree["OnPath"], Class)

    def test_relative_import_not_resolved(self, tmp_path):
        # pyclbr does not resolve relative imports; the base stays a string
        # and the imported name is not re-exported into the tree.
        pkg = tmp_path / "relpkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "sibling.py").write_text("class Sib:\n    pass\n")
        (pkg / "user.py").write_text(
            "from .sibling import Sib\n\nclass Uses(Sib):\n    pass\n"
        )
        tree = readmodule_ex("relpkg.user", [str(tmp_path)])
        assert "Sib" not in tree
        assert tree["Uses"].super == ["Sib"]


# ---------------------------------------------------------------------------
# Additional edge cases and behavioral invariants
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_builtin_module_returns_empty_dict(self):
        assert readmodule_ex("sys") == {}
        assert readmodule("sys") == {}

    def test_builtin_module_cached(self):
        first = readmodule_ex("sys")
        second = readmodule_ex("sys")
        assert first is second

    def test_bad_imports_are_ignored(self, tmp_path):
        d = write_module(tmp_path, "badimports", """
            import nonexistent_xyz_abc
            from nonexistent_xyz_abc import Foo

            class C:
                pass
        """)
        tree = readmodule_ex("badimports", [d])
        assert set(tree) == {"C"}

    def test_decorated_functions_and_methods(self, tmp_path):
        d = write_module(tmp_path, "decorated", """
            import functools

            @functools.wraps
            def decorated():
                pass

            class C:
                @staticmethod
                def sm():
                    pass

                @classmethod
                def cm(cls):
                    pass

                @property
                def prop(self):
                    return 1
        """)
        tree = readmodule_ex("decorated", [d])
        assert "decorated" in tree
        assert isinstance(tree["decorated"], Function)
        assert set(tree["C"].methods) == {"sm", "cm", "prop"}

    def test_async_method_and_nested_async(self, tmp_path):
        d = write_module(tmp_path, "asyncnest", """
            class C:
                async def am(self):
                    pass

            async def top_async():
                async def inner():
                    pass
        """)
        tree = readmodule_ex("asyncnest", [d])
        assert tree["C"].children["am"].is_async is True
        assert tree["C"].methods == {"am": 3}
        assert tree["top_async"].is_async is True
        assert tree["top_async"].children["inner"].is_async is True

    def test_children_are_consistent_with_parents(self, tmp_path):
        d = write_module(tmp_path, "consistency", """
            class Outer:
                class Inner:
                    def deep(self):
                        pass

                def method(self):
                    pass
        """)
        tree = readmodule_ex("consistency", [d])
        outer = tree["Outer"]
        for name, child in outer.children.items():
            assert child.name == name
            assert child.parent is outer
        inner = outer.children["Inner"]
        assert inner.children["deep"].parent is inner

    def test_end_lineno_ge_lineno(self, tmp_path):
        d = write_module(tmp_path, "linenos", """
            def f():
                pass

            class C:
                def m(self):
                    pass
        """)
        tree = readmodule_ex("linenos", [d])
        for obj in tree.values():
            assert obj.end_lineno >= obj.lineno
        assert tree["C"].children["m"].end_lineno >= tree["C"].children["m"].lineno

    def test_readmodule_returns_only_classes(self, tmp_path):
        d = write_module(tmp_path, "onlyclasses", """
            def f():
                pass

            class A:
                pass

            class B(A):
                pass
        """)
        tree = readmodule("onlyclasses", [d])
        assert set(tree) == {"A", "B"}
        assert all(isinstance(v, Class) for v in tree.values())

    def test_package_readmodule_excludes_path_key_from_readmodule(self, tmp_path):
        pkg = tmp_path / "pkg3"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("class P:\n    pass\n")
        ex = readmodule_ex("pkg3", [str(tmp_path)])
        assert "__path__" in ex
        plain = readmodule("pkg3", [str(tmp_path)])
        assert "__path__" not in plain
        assert "P" in plain

    def test_module_browser_direct(self, tmp_path):
        import ast
        source = "class C:\n    def m(self):\n        pass\n"
        tree = {}
        browser = pyclbr._ModuleBrowser("mod", [], "mod.py", tree, None)
        browser.visit(ast.parse(source))
        assert "C" in tree
        assert tree["C"].methods == {"m": 2}

    def test_create_tree_direct(self):
        source = "def f():\n    pass\n"
        tree = pyclbr._create_tree("mod", [], "mod.py", source, {}, None)
        assert "f" in tree
        assert isinstance(tree["f"], Function)

    def test_main_runs_without_error(self, tmp_path, capsys):
        d = write_module(tmp_path, "mainmod", """
            class C:
                def m(self):
                    pass

            def f():
                pass
        """)
        import sys as _sys
        old_argv = _sys.argv
        _sys.argv = ["pyclbr", str(tmp_path / "mainmod.py")]
        try:
            pyclbr._main()
        finally:
            _sys.argv = old_argv
        out = capsys.readouterr().out
        assert "class C" in out
        assert "def f" in out
        assert "def m" in out

    def test_import_from_missing_name_not_added(self, tmp_path):
        write_module(tmp_path, "srcmod", "class Present:\n    pass\n")
        d = write_module(tmp_path, "dstmod", """
            from srcmod import Present, Absent
        """)
        tree = readmodule_ex("dstmod", [d])
        assert "Present" in tree
        assert "Absent" not in tree

    def test_dunder_names_are_kept(self, tmp_path):
        d = write_module(tmp_path, "dunder", """
            def __init__():
                pass

            class C:
                def __init__(self):
                    pass
        """)
        tree = readmodule_ex("dunder", [d])
        assert "__init__" in tree
        assert "__init__" in tree["C"].methods

    def test_class_with_keyword_arguments_base(self, tmp_path):
        d = write_module(tmp_path, "kwbase", """
            class Meta(type):
                pass

            class C(metaclass=Meta):
                pass
        """)
        tree = readmodule_ex("kwbase", [d])
        # metaclass keyword is not a positional base, so super is empty.
        assert tree["C"].super == []

    def test_subscripted_base(self, tmp_path):
        d = write_module(tmp_path, "subbase", """
            class C(list[int]):
                pass
        """)
        tree = readmodule_ex("subbase", [d])
        assert tree["C"].super == ["list[int]"]
