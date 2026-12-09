"""Generated, deterministic pytest suite for the installed ``pyclbr`` module.

Every test imports the *real* installed ``pyclbr`` package (never the local
``target_source_readonly`` copy) and exercises it against the small fixture
modules stored in ``_fixtures`` next to this file.
"""

import ast
import os
import sys
import textwrap

import pytest

import pyclbr
from pyclbr import Class, Function, readmodule, readmodule_ex


HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "_fixtures")

DERIVED = "pytest_fix_derived_mod"
BASES = "pytest_fix_bases_mod"
STAR = "pytest_fix_star_mod"
PKG = "pytest_fix_pkg"
BASE = "pytest_fix_base_mod"


@pytest.fixture(autouse=True)
def fresh_cache():
    """Give every test a pristine module cache, restoring it afterwards."""
    saved = dict(pyclbr._modules)
    pyclbr._modules.clear()
    try:
        yield
    finally:
        pyclbr._modules.clear()
        pyclbr._modules.update(saved)


def parse(source, module="mod", inpackage=None, path=None):
    """Parse *source* into a fresh tree using the real _create_tree."""
    tree = {}
    return pyclbr._create_tree(
        module, path if path is not None else [], module + ".py",
        textwrap.dedent(source), tree, inpackage,
    )


# --------------------------------------------------------------------------
# Module level surface
# --------------------------------------------------------------------------

def test_public_all_exports():
    assert set(pyclbr.__all__) == {"readmodule", "readmodule_ex", "Class", "Function"}


def test_public_symbols_exist():
    for name in pyclbr.__all__:
        assert hasattr(pyclbr, name)
    assert callable(readmodule) and callable(readmodule_ex)
    assert isinstance(Class, type) and isinstance(Function, type)


def test_class_hierarchy():
    assert issubclass(Class, pyclbr._Object)
    assert issubclass(Function, pyclbr._Object)
    assert not issubclass(Class, Function)
    assert pyclbr._Object.__name__ == "_Object"


# --------------------------------------------------------------------------
# _Object / Class / Function constructors
# --------------------------------------------------------------------------

def test_object_attributes_and_children():
    parent = pyclbr._Object("mod", "parent", "f.py", 1, 9, None)
    assert (parent.module, parent.name, parent.file) == ("mod", "parent", "f.py")
    assert (parent.lineno, parent.end_lineno) == (1, 9)
    assert parent.parent is None
    assert parent.children == {}

    child = pyclbr._Object("mod", "child", "f.py", 3, 4, parent)
    assert child.parent is parent
    assert parent.children == {"child": child}


def test_function_defaults_and_flags():
    f = Function("mod", "fn", "f.py", 2)
    assert isinstance(f, pyclbr._Object)
    assert f.is_async is False
    assert f.end_lineno is None
    assert f.children == {}
    assert f.parent is None

    g = Function("mod", "gen", "f.py", 5, is_async=True)
    assert g.is_async is True


def test_function_end_lineno_is_keyword_only():
    f = Function("mod", "fn", "f.py", 2, end_lineno=8)
    assert f.end_lineno == 8
    with pytest.raises(TypeError):
        Function("mod", "fn", "f.py", 2, None, False, 8)


def test_function_registers_method_on_class_parent():
    cls = Class("mod", "C", [], "f.py", 1)
    meth = Function("mod", "run", "f.py", 3, parent=cls)
    assert cls.children["run"] is meth
    assert cls.methods == {"run": 3}
    assert meth.parent is cls


def test_function_nested_in_function_is_not_a_method():
    outer = Function("mod", "outer", "f.py", 1)
    inner = Function("mod", "inner", "f.py", 2, parent=outer)
    assert outer.children == {"inner": inner}
    assert not hasattr(outer, "methods")


def test_class_defaults():
    c = Class("mod", "C", None, "f.py", 4)
    assert c.super == []          # falsy super_ becomes a fresh empty list
    assert c.methods == {}
    assert c.children == {}
    assert c.end_lineno is None
    assert c.parent is None


def test_class_super_kept_verbatim():
    inst = Class("mod", "Base", [], "f.py", 1)
    derived = Class("mod", "D", [inst, "Mixin"], "f.py", 7)
    assert derived.super[0] is inst
    assert derived.super[1] == "Mixin"


def test_class_end_lineno_keyword_only():
    with pytest.raises(TypeError):
        Class("mod", "C", [], "f.py", 1, None, 9)


def test_class_instances_have_independent_state():
    a = Class("mod", "A", [], "f.py", 1)
    b = Class("mod", "B", [], "f.py", 2)
    a.super.append("x")
    a.methods["m"] = 3
    assert b.super == []
    assert b.methods == {}
    assert a.methods is not b.methods


# --------------------------------------------------------------------------
# _nest_function / _nest_class helpers
# --------------------------------------------------------------------------

def test_nest_function_helper():
    owner = Class("mod", "C", [], "f.py", 1)
    f = pyclbr._nest_function(owner, "meth", 4, 6)
    assert isinstance(f, Function)
    assert (f.name, f.lineno, f.end_lineno) == ("meth", 4, 6)
    assert f.module == "mod" and f.file == "f.py"
    assert f.parent is owner
    assert owner.methods["meth"] == 4


def test_nest_function_helper_async():
    owner = Function("mod", "outer", "f.py", 1)
    f = pyclbr._nest_function(owner, "gen", 2, 4, is_async=True)
    assert f.is_async is True
    assert owner.children["gen"] is f


def test_nest_class_helper():
    owner = Function("mod", "outer", "f.py", 1)
    c = pyclbr._nest_class(owner, "Inner", 3, 9)
    assert isinstance(c, Class)
    assert (c.name, c.lineno, c.end_lineno) == ("Inner", 3, 9)
    assert c.parent is owner
    assert c.super == []
    assert owner.children["Inner"] is c


def test_nest_class_helper_with_super():
    owner = Function("mod", "outer", "f.py", 1)
    c = pyclbr._nest_class(owner, "Inner", 3, 9, super=["Base"])
    assert c.super == ["Base"]


# --------------------------------------------------------------------------
# readmodule_ex on the "derived" fixture
# --------------------------------------------------------------------------

def test_derived_keys():
    tree = readmodule_ex(DERIVED, [FIXTURES])
    assert isinstance(tree, dict)
    assert set(tree) == {
        "LocalBase", "Derived", "ImportedBase", "module_func", "module_async",
    }


def test_derived_module_and_file_metadata():
    tree = readmodule_ex(DERIVED, [FIXTURES])
    for name, obj in tree.items():
        assert isinstance(obj, pyclbr._Object)
        assert obj.module in (DERIVED, BASE)
        if name != "ImportedBase":
            assert obj.module == DERIVED
            assert os.path.basename(obj.file) == DERIVED + ".py"


def test_imported_name_is_class_instance():
    tree = readmodule_ex(DERIVED, [FIXTURES])
    assert isinstance(tree["ImportedBase"], Class)
    assert tree["ImportedBase"].name == "Base"


def test_imported_class_identity_matches_source_module():
    base_tree = readmodule_ex(BASE, [FIXTURES])
    derived_tree = readmodule_ex(DERIVED, [FIXTURES])
    assert derived_tree["ImportedBase"] is base_tree["Base"]


def test_super_resolution_branches():
    tree = readmodule_ex(DERIVED, [FIXTURES])
    supers = tree["Derived"].super
    assert len(supers) == 3
    # same-module base resolved to the very Class object in the tree
    assert supers[0] is tree["LocalBase"]
    # dotted base from an already-scanned module resolved across modules
    assert isinstance(supers[1], Class) and supers[1].name == "Base"
    # unknown bare name kept as a plain string
    assert supers[2] == "UnknownBase"


def test_methods_children_and_lines():
    tree = readmodule_ex(DERIVED, [FIXTURES])
    derived = tree["Derived"]
    assert derived.methods == {"method": 16, "amethod": 19}
    assert set(derived.children) == {"method", "amethod", "Inner"}
    assert derived.lineno == 13
    assert derived.end_lineno == 24


def test_async_method_flag():
    tree = readmodule_ex(DERIVED, [FIXTURES])
    assert tree["Derived"].children["amethod"].is_async is True
    assert tree["Derived"].children["method"].is_async is False


def test_nested_class_and_its_method():
    tree = readmodule_ex(DERIVED, [FIXTURES])
    inner = tree["Derived"].children["Inner"]
    assert isinstance(inner, Class)
    assert inner.lineno == 22
    assert inner.methods == {"inner_method": 23}
    assert inner.parent is tree["Derived"]


def test_top_level_functions():
    tree = readmodule_ex(DERIVED, [FIXTURES])
    assert isinstance(tree["module_func"], Function)
    assert tree["module_func"].is_async is False
    assert tree["module_func"].lineno == 27
    assert tree["module_async"].is_async is True
    assert tree["module_async"].lineno == 33


def test_nested_function_child():
    tree = readmodule_ex(DERIVED, [FIXTURES])
    nested = tree["module_func"].children["nested_func"]
    assert isinstance(nested, Function)
    assert nested.parent is tree["module_func"]
    assert nested.lineno == 28


def test_derived_invariants():
    tree = readmodule_ex(DERIVED, [FIXTURES])
    for obj in tree.values():
        assert isinstance(obj.lineno, int) and obj.lineno >= 1
        assert obj.end_lineno is None or obj.end_lineno >= obj.lineno
    derived = tree["Derived"]
    assert set(derived.methods) <= set(derived.children)
    for name, lineno in derived.methods.items():
        assert derived.children[name].lineno == lineno


# --------------------------------------------------------------------------
# Base-expression handling (bases fixture)
# --------------------------------------------------------------------------

def test_base_expression_variants():
    tree = readmodule_ex(BASES, [FIXTURES])
    assert tree["Plain"].super[0] is tree["Generic"]        # known same-module
    assert tree["Subscripted"].super == ["Generic[object]"]  # unparsed name string
    assert isinstance(tree["Qualified"].super[0], Class)     # module.Class known
    assert tree["Qualified"].super[0].name == "Base"
    assert tree["UnknownDotted"].super == []                 # unknown dotted dropped


def test_call_base_expression_is_a_string():
    tree = parse(
        """
        def factory():
            return object

        class FromCall(factory()):
            pass
        """
    )
    assert tree["FromCall"].super == ["factory()"]


# --------------------------------------------------------------------------
# Imports: star import, unparsable imports, indented imports
# --------------------------------------------------------------------------

def test_star_import_merges_public_names():
    tree = readmodule_ex(STAR, [FIXTURES])
    assert set(tree) == {"Base"}
    assert isinstance(tree["Base"], Class)


def test_plain_import_populates_cache():
    assert BASE not in pyclbr._modules
    readmodule_ex(DERIVED, [FIXTURES])
    assert BASE in pyclbr._modules


def test_unresolvable_imports_are_tolerated():
    tree = parse(
        """
        import definitely_missing_pkg_xyz_123
        from another_missing_pkg_xyz_123 import Nope

        class Ok:
            pass
        """,
        module="tolerant",
    )
    assert set(tree) == {"Ok"}


def test_indented_import_is_ignored():
    parse(
        """
        def f():
            import os
            return os
        """,
        module="indented",
    )
    assert "os" not in pyclbr._modules


def test_import_from_missing_name_ignored():
    tree = parse("from pytest_fix_base_mod import NotThere\n",
                 module="x", path=[FIXTURES])
    assert tree == {}


# --------------------------------------------------------------------------
# Packages, dotted module names and builtins
# --------------------------------------------------------------------------

def test_package_exposes_path_key():
    tree = readmodule_ex(PKG, [FIXTURES])
    assert "__path__" in tree
    assert isinstance(tree["__path__"], list)
    assert all(os.path.isdir(p) for p in tree["__path__"])
    assert set(tree) == {"__path__", "PkgClass"}
    assert isinstance(tree["PkgClass"], Class)


def test_package_path_is_not_an_object():
    tree = readmodule_ex(PKG, [FIXTURES])
    assert not isinstance(tree["__path__"], pyclbr._Object)


def test_dotted_submodule_lookup():
    tree = readmodule_ex(PKG + ".sub", [FIXTURES])
    assert set(tree) == {"SubThing"}
    assert tree["SubThing"].module == PKG + ".sub"
    assert tree["SubThing"].methods == {"sub_method": 5}


def test_readmodule_on_package_returns_classes_only():
    res = readmodule(PKG, [FIXTURES])
    assert "__path__" not in res
    assert set(res) == {"PkgClass"}


def test_builtin_module_returns_empty_tree():
    if "sys" not in sys.builtin_module_names:
        pytest.skip("no builtin module available")
    assert readmodule_ex("sys") == {}
    assert pyclbr._modules["sys"] == {}
    assert readmodule("sys") == {}


# --------------------------------------------------------------------------
# readmodule (classes-only legacy API)
# --------------------------------------------------------------------------

def test_readmodule_filters_to_classes():
    res = readmodule(DERIVED, [FIXTURES])
    assert set(res) == {"LocalBase", "Derived", "ImportedBase"}
    assert all(isinstance(v, Class) for v in res.values())
    assert "module_func" not in res
    assert "module_async" not in res


def test_readmodule_shares_cache_with_readmodule_ex():
    via_ex = readmodule_ex(DERIVED, [FIXTURES])
    via_old = readmodule(DERIVED, [FIXTURES])
    assert via_old["Derived"] is via_ex["Derived"]


def test_path_argument_defaults_to_sys_path(monkeypatch):
    monkeypatch.syspath_prepend(FIXTURES)
    assert "Base" in readmodule_ex(BASE)
    assert "Base" in readmodule(BASE)


# --------------------------------------------------------------------------
# Caching semantics
# --------------------------------------------------------------------------

def test_cache_returns_identical_object():
    first = readmodule_ex(DERIVED, [FIXTURES])
    second = readmodule_ex(DERIVED, [FIXTURES])
    assert first is second
    assert DERIVED in pyclbr._modules


# --------------------------------------------------------------------------
# Error conditions
# --------------------------------------------------------------------------

def test_missing_module_raises_module_not_found():
    with pytest.raises(ModuleNotFoundError) as exc:
        readmodule_ex("definitely_not_a_real_module_xyz_123", [FIXTURES])
    assert exc.value.name == "definitely_not_a_real_module_xyz_123"


def test_dotted_name_with_non_package_parent_raises_import_error():
    with pytest.raises(ImportError) as exc:
        readmodule_ex(BASE + ".sub", [FIXTURES])
    assert "No package named" in str(exc.value)


# --------------------------------------------------------------------------
# _ModuleBrowser / _create_tree direct use
# --------------------------------------------------------------------------

def test_create_tree_returns_same_mapping():
    tree = {}
    result = pyclbr._create_tree("m", [], "m.py", "class C:\n    pass\n", tree, None)
    assert result is tree
    assert set(tree) == {"C"}


def test_module_browser_visits_definitions():
    tree = {}
    browser = pyclbr._ModuleBrowser("m", [], "m.py", tree, None)
    browser.visit(ast.parse("class C:\n    def meth(self):\n        pass\n"))
    assert isinstance(tree["C"], Class)
    assert tree["C"].methods == {"meth": 2}


def test_module_browser_stack_pops_correctly():
    tree = parse(
        """
        class A:
            def m(self):
                pass
        def f():
            pass
        class B:
            pass
        """
    )
    assert set(tree) == {"A", "f", "B"}
    assert set(tree["A"].methods) == {"m"}
    assert not hasattr(tree["f"], "methods")
    assert tree["B"].methods == {}


def test_decorated_methods_and_async():
    tree = parse(
        """
        class C:
            @property
            def value(self):
                return 1

            @staticmethod
            def s():
                pass

            @classmethod
            async def cm(cls):
                pass
        """
    )
    c = tree["C"]
    assert set(c.methods) == {"value", "s", "cm"}
    assert c.children["cm"].is_async is True
    assert c.children["value"].is_async is False


def test_deeply_nested_definitions():
    tree = parse(
        """
        class Outer:
            class Middle:
                class Inner:
                    def deep(self):
                        pass
        """
    )
    inner = tree["Outer"].children["Middle"].children["Inner"]
    assert isinstance(inner, Class)
    assert inner.methods == {"deep": 5}
    assert inner.parent is tree["Outer"].children["Middle"]


def test_definitions_inside_compound_blocks_are_visited():
    tree = parse(
        """
        if True:
            class Cond:
                def m(self):
                    pass

        for _ in range(0):
            def loop_func():
                pass
        """
    )
    assert "Cond" in tree
    assert "loop_func" in tree
    assert tree["Cond"].methods == {"m": 4}


def test_class_without_bases():
    tree = parse(
        """
        class Bare:
            pass
        """
    )
    assert tree["Bare"].super == []


# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Additional edge cases and invariants
# --------------------------------------------------------------------------

def test_children_overwrite_same_name():
    parent = pyclbr._Object("m", "p", "f", 1, 5, None)
    first = pyclbr._Object("m", "x", "f", 2, 3, parent)
    second = pyclbr._Object("m", "x", "f", 4, 5, parent)
    assert parent.children == {"x": second}
    assert first.parent is parent and second.parent is parent


def test_method_redefinition_last_wins():
    tree = parse(
        """
        class C:
            def m(self):
                pass

            def m(self):
                pass
        """
    )
    c = tree["C"]
    assert c.methods == {"m": 6}
    assert c.children["m"].lineno == 6


def test_duplicate_top_level_name_last_wins():
    tree = parse(
        """
        class Dup:
            pass

        def Dup():
            pass
        """
    )
    assert isinstance(tree["Dup"], Function)
    assert tree["Dup"].is_async is False


def test_async_function_nested_in_async_function():
    tree = parse(
        """
        async def outer():
            async def inner():
                pass
            return inner
        """
    )
    assert tree["outer"].is_async is True
    assert tree["outer"].children["inner"].is_async is True


def test_non_package_module_has_no_path_key():
    tree = readmodule_ex(BASE, [FIXTURES])
    assert "__path__" not in tree
    assert set(tree) == {"Base"}


def test_star_import_skips_private_names():
    tree = readmodule_ex("pytest_fix_star2_mod", [FIXTURES])
    assert set(tree) == {"Shown", "visible"}
    assert isinstance(tree["Shown"], Class)
    assert isinstance(tree["visible"], Function)


def test_direct_read_keeps_private_names():
    tree = readmodule_ex("pytest_fix_mixed_mod", [FIXTURES])
    assert set(tree) == {"Shown", "_Hidden", "visible", "_secret"}


def test_readmodule_inpackage_prefixes_fullmodule():
    pkg_tree = readmodule_ex(PKG, [FIXTURES])
    sub = pyclbr._readmodule("sub", pkg_tree["__path__"], PKG)
    assert "SubThing" in sub
    assert pyclbr._modules[PKG + ".sub"] is sub


def test_dotted_import_statement_is_tolerated():
    tree = parse(
        """
        import definitely_missing_pkg_xyz_123.sub

        class Ok:
            pass
        """
    )
    assert set(tree) == {"Ok"}
    assert "definitely_missing_pkg_xyz_123" not in pyclbr._modules


def test_line_numbers_are_ints():
    tree = readmodule_ex(DERIVED, [FIXTURES])
    func = tree["module_func"]
    assert type(func.lineno) is int
    assert type(func.end_lineno) is int
    assert func.end_lineno == 30

# _main() quick visual check
# --------------------------------------------------------------------------

def test_main_prints_definitions(monkeypatch, capsys):
    target = os.path.join(FIXTURES, BASE + ".py")
    monkeypatch.setattr(sys, "argv", ["pyclbr", target])
    pyclbr._main()
    out = capsys.readouterr().out
    assert "class Base" in out
    assert "def base_method" in out


def test_main_defaults_to_own_module(monkeypatch):
    captured = {}

    def fake_readmodule_ex(module, path=None):
        captured["module"] = module
        captured["path"] = path
        return {}

    monkeypatch.setattr(pyclbr, "readmodule_ex", fake_readmodule_ex)
    monkeypatch.setattr(sys, "argv", ["pyclbr"])
    pyclbr._main()
    assert captured["module"] == "pyclbr"
    assert captured["path"] == [os.path.dirname(pyclbr.__file__)]
