import os
import sys
import textwrap
import pytest

import pyclbr


@pytest.fixture(autouse=True)
def clear_module_cache():
    pyclbr._modules.clear()
    yield
    pyclbr._modules.clear()


@pytest.fixture
def sample_dir(tmp_path):
    """Create a directory with sample modules for testing."""
    pkg = tmp_path / "mypkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text(textwrap.dedent("""
        import os
        from simple import A, f

        CONST = 1

        class Base:
            def base_method(self):
                pass

        class Child(Base):
            attr = 1
            def method(self):
                def inner():
                    pass
                return inner

        def top_func():
            def nested():
                pass
            return nested

        async def async_func():
            pass
    """))
    (tmp_path / "simple.py").write_text(textwrap.dedent("""
        class A:
            pass

        class B(A):
            def m(self):
                pass

        def f():
            pass
    """))
    return tmp_path


def test_readmodule_returns_only_classes(sample_dir):
    res = pyclbr.readmodule("simple", [str(sample_dir)])
    assert set(res.keys()) == {"A", "B"}
    assert all(isinstance(v, pyclbr.Class) for v in res.values())


def test_readmodule_ex_returns_classes_and_functions(sample_dir):
    res = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    assert set(res.keys()) == {"A", "B", "f"}
    assert isinstance(res["A"], pyclbr.Class)
    assert isinstance(res["B"], pyclbr.Class)
    assert isinstance(res["f"], pyclbr.Function)


def test_class_attributes(sample_dir):
    res = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    a = res["A"]
    assert a.name == "A"
    assert a.module == "simple"
    assert a.super == []
    assert a.methods == {}
    assert a.lineno > 0
    assert a.end_lineno >= a.lineno
    assert a.parent is None
    assert a.children == {}


def test_class_inheritance(sample_dir):
    res = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    b = res["B"]
    # Base "A" is defined in the same module, so it resolves to the Class object
    assert b.super == [res["A"]]


def test_methods_recorded(sample_dir):
    res = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    b = res["B"]
    assert "m" in b.methods
    assert isinstance(b.methods["m"], int)
    assert "m" in b.children
    assert isinstance(b.children["m"], pyclbr.Function)


def test_function_attributes(sample_dir):
    res = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    f = res["f"]
    assert f.name == "f"
    assert f.module == "simple"
    assert f.is_async is False
    assert f.parent is None
    assert f.lineno > 0


def test_async_function(sample_dir):
    res = pyclbr.readmodule_ex("mypkg.mod", [str(sample_dir)])
    af = res["async_func"]
    assert isinstance(af, pyclbr.Function)
    assert af.is_async is True


def test_nested_function(sample_dir):
    res = pyclbr.readmodule_ex("mypkg.mod", [str(sample_dir)])
    tf = res["top_func"]
    assert "nested" in tf.children
    nested = tf.children["nested"]
    assert isinstance(nested, pyclbr.Function)
    assert nested.parent is tf


def test_nested_method_function(sample_dir):
    res = pyclbr.readmodule_ex("mypkg.mod", [str(sample_dir)])
    child = res["Child"]
    method = child.children["method"]
    assert "inner" in method.children
    inner = method.children["inner"]
    assert inner.parent is method


def test_imported_names(sample_dir):
    res = pyclbr.readmodule_ex("mypkg.mod", [str(sample_dir)])
    # A and f are imported from the local 'simple' module, so they should
    # be present in the tree as the corresponding Class/Function objects.
    assert "A" in res
    assert "f" in res
    assert isinstance(res["A"], pyclbr.Class)
    assert isinstance(res["f"], pyclbr.Function)


def test_module_not_found():
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule_ex("nonexistent_module_xyz_12345", [])


def test_builtin_module():
    res = pyclbr.readmodule_ex("sys")
    assert res == {}


def test_cache_returns_same_object(sample_dir):
    res1 = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    res2 = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    assert res1 is res2


def test_submodule_import(sample_dir):
    res = pyclbr.readmodule_ex("mypkg.mod", [str(sample_dir)])
    assert "Base" in res
    assert "Child" in res
    assert "top_func" in res


def test_package_path_in_tree(sample_dir):
    res = pyclbr.readmodule_ex("mypkg", [str(sample_dir)])
    assert "__path__" in res


def test_class_super_resolution(sample_dir):
    res = pyclbr.readmodule_ex("mypkg.mod", [str(sample_dir)])
    child = res["Child"]
    # Base is defined in same module, so should resolve to the Class object
    assert child.super == [res["Base"]]


def test_function_is_async_default_false(sample_dir):
    res = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    assert res["f"].is_async is False


def test_class_methods_dict(sample_dir):
    res = pyclbr.readmodule_ex("mypkg.mod", [str(sample_dir)])
    base = res["Base"]
    assert "base_method" in base.methods
    assert base.methods["base_method"] == base.children["base_method"].lineno


def test_readmodule_ex_default_path():
    # Should be able to find a stdlib module using sys.path
    res = pyclbr.readmodule_ex("json", list(sys.path))
    assert "JSONDecoder" in res
    assert isinstance(res["JSONDecoder"], pyclbr.Class)


def test_readmodule_default_path():
    res = pyclbr.readmodule("json", list(sys.path))
    assert "JSONDecoder" in res
    assert all(isinstance(v, pyclbr.Class) for v in res.values())


def test_object_repr_attributes(sample_dir):
    res = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    a = res["A"]
    assert hasattr(a, "module")
    assert hasattr(a, "name")
    assert hasattr(a, "file")
    assert hasattr(a, "lineno")
    assert hasattr(a, "end_lineno")
    assert hasattr(a, "parent")
    assert hasattr(a, "children")


def test_file_attribute(sample_dir):
    res = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    a = res["A"]
    assert a.file.endswith("simple.py")


def test_import_from_star(sample_dir):
    (sample_dir / "star_mod.py").write_text(textwrap.dedent("""
        from simple import *
    """))
    res = pyclbr.readmodule_ex("star_mod", [str(sample_dir)])
    assert "A" in res
    assert "B" in res
    assert "f" in res


def test_import_from_specific(sample_dir):
    (sample_dir / "imp_mod.py").write_text(textwrap.dedent("""
        from simple import A, f
    """))
    res = pyclbr.readmodule_ex("imp_mod", [str(sample_dir)])
    assert "A" in res
    assert "f" in res
    assert "B" not in res


def test_import_from_asname(sample_dir):
    (sample_dir / "imp_as.py").write_text(textwrap.dedent("""
        from simple import A as AliasA
    """))
    res = pyclbr.readmodule_ex("imp_as", [str(sample_dir)])
    assert "AliasA" in res
    assert res["AliasA"] is res.get("AliasA")


def test_import_statement(sample_dir):
    (sample_dir / "imp_stmt.py").write_text(textwrap.dedent("""
        import simple
    """))
    # Should not raise
    res = pyclbr.readmodule_ex("imp_stmt", [str(sample_dir)])
    assert isinstance(res, dict)


def test_nested_class(sample_dir):
    (sample_dir / "nested_cls.py").write_text(textwrap.dedent("""
        class Outer:
            class Inner:
                pass
    """))
    res = pyclbr.readmodule_ex("nested_cls", [str(sample_dir)])
    outer = res["Outer"]
    assert "Inner" in outer.children
    inner = outer.children["Inner"]
    assert isinstance(inner, pyclbr.Class)
    assert inner.parent is outer


def test_class_with_dotted_base(sample_dir):
    (sample_dir / "dotted_base.py").write_text(textwrap.dedent("""
        import simple
        class MyClass(simple.A):
            pass
    """))
    res = pyclbr.readmodule_ex("dotted_base", [str(sample_dir)])
    mc = res["MyClass"]
    # The base should be resolved to the imported A class
    assert len(mc.super) == 1


def test_function_lineno_ordering(sample_dir):
    res = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    a = res["A"]
    b = res["B"]
    f = res["f"]
    assert a.lineno < b.lineno < f.lineno


def test_end_lineno_set(sample_dir):
    res = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    for obj in res.values():
        assert obj.end_lineno is not None
        assert obj.end_lineno >= obj.lineno


def test_readmodule_ex_returns_dict(sample_dir):
    res = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    assert isinstance(res, dict)


def test_readmodule_returns_dict(sample_dir):
    res = pyclbr.readmodule("simple", [str(sample_dir)])
    assert isinstance(res, dict)


def test_module_with_syntax_error(sample_dir):
    (sample_dir / "bad_syntax.py").write_text("def f(:\n    pass\n")
    with pytest.raises(SyntaxError):
        pyclbr.readmodule_ex("bad_syntax", [str(sample_dir)])


def test_class_methods_are_functions(sample_dir):
    res = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    b = res["B"]
    m = b.children["m"]
    assert isinstance(m, pyclbr.Function)
    assert m.parent is b
    assert m.name == "m"


def test_async_method(sample_dir):
    (sample_dir / "async_cls.py").write_text(textwrap.dedent("""
        class C:
            async def amethod(self):
                pass
    """))
    res = pyclbr.readmodule_ex("async_cls", [str(sample_dir)])
    c = res["C"]
    am = c.children["amethod"]
    assert am.is_async is True


def test_import_error_in_import_statement(sample_dir):
    (sample_dir / "bad_import.py").write_text(textwrap.dedent("""
        import nonexistent_module_xyz_abc
        class X:
            pass
    """))
    # Should not raise, just skip the bad import
    res = pyclbr.readmodule_ex("bad_import", [str(sample_dir)])
    assert "X" in res


def test_import_from_error(sample_dir):
    (sample_dir / "bad_from.py").write_text(textwrap.dedent("""
        from nonexistent_module_xyz_abc import something
        class Y:
            pass
    """))
    res = pyclbr.readmodule_ex("bad_from", [str(sample_dir)])
    assert "Y" in res


def test_private_names_not_star_imported(sample_dir):
    (sample_dir / "priv_mod.py").write_text(textwrap.dedent("""
        _private = 1
        public = 2
        class _PrivClass:
            pass
        class PubClass:
            pass
    """))
    (sample_dir / "star_priv.py").write_text("from priv_mod import *\n")
    res = pyclbr.readmodule_ex("star_priv", [str(sample_dir)])
    assert "PubClass" in res
    assert "_PrivClass" not in res


def test_class_object_creation_directly():
    c = pyclbr.Class("mod", "MyClass", ["Base"], "file.py", 10, end_lineno=20)
    assert c.module == "mod"
    assert c.name == "MyClass"
    assert c.super == ["Base"]
    assert c.file == "file.py"
    assert c.lineno == 10
    assert c.end_lineno == 20
    assert c.parent is None
    assert c.methods == {}
    assert c.children == {}


def test_function_object_creation_directly():
    f = pyclbr.Function("mod", "myfunc", "file.py", 5, end_lineno=10)
    assert f.module == "mod"
    assert f.name == "myfunc"
    assert f.file == "file.py"
    assert f.lineno == 5
    assert f.end_lineno == 10
    assert f.is_async is False
    assert f.parent is None


def test_function_with_parent_class():
    c = pyclbr.Class("mod", "C", [], "file.py", 1)
    f = pyclbr.Function("mod", "m", "file.py", 2, parent=c)
    assert f.parent is c
    assert "m" in c.methods
    assert c.methods["m"] == 2
    assert "m" in c.children


def test_class_with_parent():
    outer = pyclbr.Class("mod", "Outer", [], "file.py", 1)
    inner = pyclbr.Class("mod", "Inner", [], "file.py", 2, parent=outer)
    assert inner.parent is outer
    assert "Inner" in outer.children


def test_class_super_none_becomes_empty_list():
    c = pyclbr.Class("mod", "C", None, "file.py", 1)
    assert c.super == []


def test_nest_function_helper():
    c = pyclbr.Class("mod", "C", [], "file.py", 1)
    f = pyclbr._nest_function(c, "nested", 5, 10, is_async=True)
    assert f.name == "nested"
    assert f.parent is c
    assert f.is_async is True
    assert f.lineno == 5
    assert f.end_lineno == 10


def test_nest_class_helper():
    outer = pyclbr.Class("mod", "Outer", [], "file.py", 1)
    inner = pyclbr._nest_class(outer, "Inner", 5, 10, super=["Base"])
    assert inner.name == "Inner"
    assert inner.parent is outer
    assert inner.super == ["Base"]
    assert inner.lineno == 5
    assert inner.end_lineno == 10


def test_all_exports():
    assert "readmodule" in pyclbr.__all__
    assert "readmodule_ex" in pyclbr.__all__
    assert "Class" in pyclbr.__all__
    assert "Function" in pyclbr.__all__


def test_readmodule_ex_with_none_path(sample_dir, monkeypatch):
    monkeypatch.syspath_prepend(str(sample_dir))
    res = pyclbr.readmodule_ex("simple", None)
    assert "A" in res


def test_readmodule_with_none_path(sample_dir, monkeypatch):
    monkeypatch.syspath_prepend(str(sample_dir))
    res = pyclbr.readmodule("simple", None)
    assert "A" in res


def test_submodule_without_package_raises():
    with pytest.raises(ImportError):
        pyclbr.readmodule_ex("nonexistent_pkg_xyz.sub", [])


def test_class_children_ordering(sample_dir):
    res = pyclbr.readmodule_ex("mypkg.mod", [str(sample_dir)])
    child = res["Child"]
    # method should be in children
    assert "method" in child.children
    assert "attr" not in child.children  # attr is not a function/class


def test_multiple_classes_same_module(sample_dir):
    res = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    classes = [v for v in res.values() if isinstance(v, pyclbr.Class)]
    assert len(classes) == 2


def test_function_in_class_not_top_level(sample_dir):
    res = pyclbr.readmodule_ex("simple", [str(sample_dir)])
    # method 'm' should not be a top-level key
    assert "m" not in res


def test_nested_function_not_top_level(sample_dir):
    res = pyclbr.readmodule_ex("mypkg.mod", [str(sample_dir)])
    assert "nested" not in res
    assert "inner" not in res