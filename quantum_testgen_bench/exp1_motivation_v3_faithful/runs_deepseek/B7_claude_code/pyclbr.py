"""Deterministic pytest test-suite for the installed pyclbr module."""

import os
import sys
import textwrap

import pytest

import pyclbr
from pyclbr import Class, Function, readmodule, readmodule_ex
from pyclbr import _nest_class, _nest_function, _Object


@pytest.fixture(autouse=True)
def isolate_module_cache():
    saved = dict(pyclbr._modules)
    pyclbr._modules.clear()
    try:
        yield
    finally:
        pyclbr._modules.clear()
        pyclbr._modules.update(saved)


def write(tmp_path, name, source):
    source = textwrap.dedent(source).lstrip("\n")
    (tmp_path / (name + ".py")).write_text(source, encoding="utf-8")
    return str(tmp_path)


SRC_A = """
X = 1

class Base:
    def base_method(self):
        pass

class Derived(Base):
    def method_a(self):
        return 1

    def method_b(self):
        return 2

    class Inner:
        def inner_method(self):
            pass

def top(a, b=2):
    def nested():
        pass
    return nested

async def async_func():
    return 1
"""


# ---------------------------------------------------------------------------
# API surface
# ---------------------------------------------------------------------------

def test_module_all():
    assert set(pyclbr.__all__) == {"readmodule", "readmodule_ex",
                                   "Class", "Function"}


def test_public_callables_exist():
    for name in pyclbr.__all__:
        assert hasattr(pyclbr, name)


def test_class_and_function_are_object_subclasses():
    assert issubclass(Class, _Object)
    assert issubclass(Function, _Object)


# ---------------------------------------------------------------------------
# readmodule / readmodule_ex basics
# ---------------------------------------------------------------------------

def test_readmodule_only_returns_classes(tmp_path):
    path = write(tmp_path, "srca", SRC_A)
    res = readmodule("srca", [path])
    assert set(res) == {"Base", "Derived"}
    assert all(isinstance(v, Class) for v in res.values())
    assert "top" not in res
    assert "async_func" not in res


def test_readmodule_ex_returns_functions_and_classes(tmp_path):
    path = write(tmp_path, "srca", SRC_A)
    tree = readmodule_ex("srca", [path])
    assert set(tree) == {"Base", "Derived", "top", "async_func"}
    assert isinstance(tree["Base"], Class)
    assert isinstance(tree["top"], Function)


def test_readmodule_ex_path_none_uses_sys_path(tmp_path, monkeypatch):
    write(tmp_path, "onpathmod", SRC_A)
    monkeypatch.syspath_prepend(str(tmp_path))
    tree = readmodule_ex("onpathmod")
    assert "Base" in tree


def test_readmodule_equals_class_subset_wrapper(tmp_path):
    path = write(tmp_path, "srca", SRC_A)
    ex = readmodule_ex("srca", [path])
    plain = readmodule("srca", [path])
    assert plain == {k: v for k, v in ex.items() if isinstance(v, Class)}


# ---------------------------------------------------------------------------
# _Object / Class / Function attributes
# ---------------------------------------------------------------------------

def test_object_attributes(tmp_path):
    path = write(tmp_path, "srca", SRC_A)
    tree = readmodule_ex("srca", [path])
    base = tree["Base"]
    assert base.module == "srca"
    assert base.name == "Base"
    assert base.file.endswith("srca.py")
    assert isinstance(base.lineno, int) and base.lineno > 0
    assert isinstance(base.end_lineno, int)
    assert base.end_lineno >= base.lineno
    assert base.parent is None
    assert set(base.children) == {"base_method"}


def test_lineno_and_end_lineno_bounds(tmp_path):
    path = write(tmp_path, "srca", SRC_A)
    tree = readmodule_ex("srca", [path])
    for ob in tree.values():
        assert ob.end_lineno >= ob.lineno


def test_function_is_async_flag(tmp_path):
    path = write(tmp_path, "srca", SRC_A)
    tree = readmodule_ex("srca", [path])
    assert tree["async_func"].is_async is True
    assert tree["top"].is_async is False


def test_function_with_defaults_parsed(tmp_path):
    src = '''
def with_defaults(a=1, b="two", *args, **kwargs):
    return a
'''
    path = write(tmp_path, "defaultsmod", src)
    tree = readmodule_ex("defaultsmod", [path])
    assert "with_defaults" in tree
    assert tree["with_defaults"].is_async is False


# ---------------------------------------------------------------------------
# superclass resolution
# ---------------------------------------------------------------------------

def test_class_super_resolved_to_class(tmp_path):
    path = write(tmp_path, "srca", SRC_A)
    tree = readmodule_ex("srca", [path])
    derived = tree["Derived"]
    assert len(derived.super) == 1
    assert derived.super[0] is tree["Base"]
    assert isinstance(derived.super[0], Class)


def test_class_super_unresolved_is_string(tmp_path):
    src = '''
class Foo(UnknownThing):
    pass
'''
    path = write(tmp_path, "unkmod", src)
    tree = readmodule_ex("unkmod", [path])
    assert tree["Foo"].super == ["UnknownThing"]


def test_class_no_base_has_empty_super(tmp_path):
    path = write(tmp_path, "srca", SRC_A)
    tree = readmodule_ex("srca", [path])
    assert tree["Base"].super == []


def test_module_dot_class_super_resolved(tmp_path):
    write(tmp_path, "modx", SRC_A)
    src = '''
import modx

class Sub(modx.Base):
    pass
'''
    write(tmp_path, "submod", src)
    tree = readmodule_ex("submod", [str(tmp_path)])
    sub = tree["Sub"]
    assert isinstance(sub.super[0], Class)
    assert sub.super[0].name == "Base"


# ---------------------------------------------------------------------------
# methods / children nesting
# ---------------------------------------------------------------------------

def test_methods_mapping(tmp_path):
    path = write(tmp_path, "srca", SRC_A)
    tree = readmodule_ex("srca", [path])
    derived = tree["Derived"]
    assert set(derived.methods) == {"method_a", "method_b"}
    assert all(isinstance(v, int) for v in derived.methods.values())
    assert derived.methods["method_a"] < derived.methods["method_b"]
    assert set(tree["Base"].methods) == {"base_method"}


def test_nested_class_in_children(tmp_path):
    path = write(tmp_path, "srca", SRC_A)
    tree = readmodule_ex("srca", [path])
    derived = tree["Derived"]
    outer = derived.children["Inner"]
    assert isinstance(outer, Class)
    assert outer.parent is derived
    assert set(outer.methods) == {"inner_method"}


def test_nested_function_in_children(tmp_path):
    path = write(tmp_path, "srca", SRC_A)
    tree = readmodule_ex("srca", [path])
    top = tree["top"]
    nested = top.children["nested"]
    assert isinstance(nested, Function)
    assert nested.parent is top


def test_methods_are_children_too(tmp_path):
    path = write(tmp_path, "srca", SRC_A)
    tree = readmodule_ex("srca", [path])
    derived = tree["Derived"]
    assert derived.children["method_a"] is not None
    assert derived.children["method_a"].parent is derived


# ---------------------------------------------------------------------------
# imports
# ---------------------------------------------------------------------------

def test_import_from_adds_names(tmp_path):
    write(tmp_path, "moda", SRC_A)
    src = "from moda import Base, Derived as D"
    write(tmp_path, "impmod", src)
    tree = readmodule_ex("impmod", [str(tmp_path)])
    assert tree["Base"] is pyclbr._modules["moda"]["Base"]
    assert tree["D"] is pyclbr._modules["moda"]["Derived"]
    assert tree["D"].name == "Derived"


def test_plain_import_does_not_add_name(tmp_path):
    write(tmp_path, "moda", SRC_A)
    src = "import moda"
    write(tmp_path, "impmod2", src)
    tree = readmodule_ex("impmod2", [str(tmp_path)])
    assert "moda" not in tree
    assert "moda" in pyclbr._modules


def test_star_import_adds_public_names(tmp_path):
    write(tmp_path, "moda", SRC_A)
    src = "from moda import *"
    write(tmp_path, "starmod", src)
    tree = readmodule_ex("starmod", [str(tmp_path)])
    assert {"Base", "Derived", "top", "async_func"} <= set(tree)
    assert not any(k.startswith("_") for k in tree)


def test_missing_import_is_ignored(tmp_path):
    src = "import definitely_missing_module_xyz\n\n\ndef f():\n    pass"
    write(tmp_path, "ignmod", src)
    tree = readmodule_ex("ignmod", [str(tmp_path)])
    assert "f" in tree
    assert "definitely_missing_module_xyz" not in tree


def test_indented_import_not_followed(tmp_path):
    write(tmp_path, "moda", SRC_A)
    src = '''
def wrapper():
    import moda
'''
    write(tmp_path, "indentmod", src)
    readmodule_ex("indentmod", [str(tmp_path)])
    assert "moda" not in pyclbr._modules


def test_indented_import_from_not_followed(tmp_path):
    write(tmp_path, "moda", SRC_A)
    src = '''
def wrapper():
    from moda import Base
'''
    write(tmp_path, "indentmod2", src)
    tree = readmodule_ex("indentmod2", [str(tmp_path)])
    assert "moda" not in pyclbr._modules
    assert "Base" not in tree


# ---------------------------------------------------------------------------
# errors and edge cases
# ---------------------------------------------------------------------------

def test_missing_module_raises(tmp_path):
    with pytest.raises(ModuleNotFoundError) as ei:
        readmodule_ex("no_such_module_qqq", [str(tmp_path)])
    assert ei.value.name == "no_such_module_qqq"


def test_builtin_module_returns_empty(tmp_path):
    tree = readmodule_ex("sys", [str(tmp_path)])
    assert tree == {}


def test_dotted_module_over_non_package_raises(tmp_path):
    write(tmp_path, "moda", SRC_A)
    with pytest.raises(ImportError) as ei:
        readmodule_ex("moda.sub", [str(tmp_path)])
    assert "No package named" in str(ei.value)


def test_package_exposes_path_key(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("class P:\n    pass\n", encoding="utf-8")
    tree = readmodule_ex("pkg", [str(tmp_path)])
    assert "__path__" in tree
    assert isinstance(tree["__path__"], list)
    assert "P" in tree


def test_package_submodule(tmp_path):
    pkg = tmp_path / "pkg2"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "sub.py").write_text("class S:\n    pass\n", encoding="utf-8")
    tree = readmodule_ex("pkg2.sub", [str(tmp_path)])
    assert "S" in tree
    assert tree["S"].module == "pkg2.sub"


def test_cache_returns_identical_object(tmp_path):
    path = write(tmp_path, "cachemod", SRC_A)
    first = readmodule_ex("cachemod", [path])
    second = readmodule_ex("cachemod", [path])
    assert first is second


# ---------------------------------------------------------------------------
# direct constructor / helper behaviour
# ---------------------------------------------------------------------------

def test_class_default_super_is_empty_list():
    c = Class("m", "C", None, "f", 1)
    assert c.super == []
    assert c.methods == {}
    assert c.children == {}
    assert c.parent is None
    assert c.end_lineno is None


def test_class_keeps_given_super_list():
    c = Class("m", "C", ["B"], "f", 3, end_lineno=9)
    assert c.super == ["B"]
    assert c.end_lineno == 9


def test_function_defaults():
    f = Function("m", "fn", "file", 5)
    assert f.is_async is False
    assert f.parent is None
    assert f.end_lineno is None


def test_function_positional_backcompat_with_parent():
    parent = Class("m", "P", None, "file", 1)
    f = Function("m", "fn", "file", 5, parent, True)
    assert f.parent is parent
    assert f.is_async is True
    assert parent.children["fn"] is f


def test_function_parent_class_registers_method():
    parent = Class("m", "P", None, "file", 1)
    Function("m", "meth", "file", 7, parent)
    assert parent.methods["meth"] == 7


def test_object_parent_links_child():
    parent = Class("m", "P", None, "file", 1)
    child = _Object("m", "c", "file", 2, 3, parent)
    assert parent.children["c"] is child
    assert child.parent is parent


def test_nest_function_helper():
    parent = Class("m", "P", None, "file", 1)
    fn = _nest_function(parent, "nested", 10, 12, is_async=True)
    assert fn.name == "nested"
    assert fn.lineno == 10
    assert fn.end_lineno == 12
    assert fn.is_async is True
    assert fn.parent is parent
    assert parent.children["nested"] is fn
    assert parent.methods["nested"] == 10


def test_nest_class_helper():
    parent = Function("m", "f", "file", 1)
    cls = _nest_class(parent, "Inner", 4, 8, super=["B"])
    assert cls.name == "Inner"
    assert cls.super == ["B"]
    assert cls.lineno == 4
    assert cls.end_lineno == 8
    assert cls.parent is parent
    assert parent.children["Inner"] is cls


# ---------------------------------------------------------------------------
# _main smoke test
# ---------------------------------------------------------------------------

def test_main_prints_tree(tmp_path, capsys, monkeypatch):
    path = write(tmp_path, "mainmod", SRC_A)
    fname = os.path.join(path, "mainmod.py")
    monkeypatch.setattr(sys, "argv", ["pyclbr", fname])
    pyclbr._main()
    out = capsys.readouterr().out
    assert "class Derived" in out
    assert "class Base" in out
    assert "def top" in out
    assert "def nested" in out


# ---------------------------------------------------------------------------
# additional refinement cases
# ---------------------------------------------------------------------------

def test_syntax_error_propagates(tmp_path):
    (tmp_path / "bad.py").write_text("def f(:\n    pass\n", encoding="utf-8")
    with pytest.raises(SyntaxError):
        readmodule_ex("bad", [str(tmp_path)])


def test_prepopulated_cache_short_circuits(tmp_path):
    sentinel = {"answer": 42}
    pyclbr._modules["cachedguy"] = sentinel
    assert readmodule_ex("cachedguy", []) is sentinel
    assert readmodule("cachedguy", []) == {}


def test_module_with_only_functions_readmodule_empty(tmp_path):
    src = "def f():\n    pass\n\nasync def g():\n    pass\n"
    write(tmp_path, "fonly", src)
    assert readmodule("fonly", [str(tmp_path)]) == {}
    assert set(readmodule_ex("fonly", [str(tmp_path)])) == {"f", "g"}


def test_empty_module(tmp_path):
    (tmp_path / "emptymod.py").write_text("", encoding="utf-8")
    assert readmodule_ex("emptymod", [str(tmp_path)]) == {}


def test_async_method_flag_and_registration(tmp_path):
    src = '''
class C:
    async def amethod(self):
        pass
'''
    write(tmp_path, "asyncmeth", src)
    tree = readmodule_ex("asyncmeth", [str(tmp_path)])
    c = tree["C"]
    meth = c.children["amethod"]
    assert isinstance(meth, Function)
    assert meth.is_async is True
    assert c.methods["amethod"] == meth.lineno


def test_multiple_bases_mixed_resolution(tmp_path):
    src = '''
class Known:
    pass

class Sub(Known, Missing):
    pass
'''
    write(tmp_path, "multibase", src)
    tree = readmodule_ex("multibase", [str(tmp_path)])
    sub = tree["Sub"]
    assert sub.super[0] is tree["Known"]
    assert sub.super[1] == "Missing"


def test_subclass_of_imported_class(tmp_path):
    src_base = "class Base:\n    pass\n"
    write(tmp_path, "basepkg", src_base)
    src = "from basepkg import Base\n\nclass Sub(Base):\n    pass\n"
    write(tmp_path, "usesimp", src)
    tree = readmodule_ex("usesimp", [str(tmp_path)])
    assert tree["Sub"].super[0] is tree["Base"]


def test_star_import_skips_private_names(tmp_path):
    src = "class _Priv:\n    pass\n\nclass Pub:\n    pass\n"
    write(tmp_path, "privmod", src)
    src2 = "from privmod import *"
    write(tmp_path, "star2", src2)
    tree = readmodule_ex("star2", [str(tmp_path)])
    assert "Pub" in tree
    assert "_Priv" not in tree


def test_deeply_nested_class_chain(tmp_path):
    src = '''
class A:
    class B:
        class C:
            def deep(self):
                pass
'''
    write(tmp_path, "deepmod", src)
    tree = readmodule_ex("deepmod", [str(tmp_path)])
    a = tree["A"]
    b = a.children["B"]
    c = b.children["C"]
    assert c.parent is b
    assert b.parent is a
    assert "deep" in c.methods


def test_readmodule_package_excludes_path_key(tmp_path):
    pkg = tmp_path / "pkg3"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("class C:\n    pass\n", encoding="utf-8")
    res = readmodule("pkg3", [str(tmp_path)])
    assert "__path__" not in res
    assert set(res) == {"C"}


def test_function_kwonly_parent_and_end_lineno():
    f = Function("m", "fn", "file", 2, end_lineno=4)
    assert f.end_lineno == 4
    assert f.parent is None
    assert f.is_async is False


def test_object_child_overwrite_keeps_parent_link():
    parent = Class("m", "P", None, "file", 1)
    first = _Object("m", "dup", "file", 2, 2, parent)
    second = _Object("m", "dup", "file", 5, 5, parent)
    assert parent.children["dup"] is second
    assert second.parent is parent
    assert first.parent is parent


def test_builtin_module_name_with_package_is_scanned(tmp_path):
    # Dotted lookup where parent package exists exercises submodule path.
    pkg = tmp_path / "pkg4"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "leaf.py").write_text("def fn():\n    pass\n", encoding="utf-8")
    tree = readmodule_ex("pkg4.leaf", [str(tmp_path)])
    assert "fn" in tree


def test_unicode_identifiers_parsed(tmp_path):
    src = "def caf\u00e9():\n    pass\n"
    (tmp_path / "unimod.py").write_text(src, encoding="utf-8")
    tree = readmodule_ex("unimod", [str(tmp_path)])
    assert "caf\u00e9" in tree
