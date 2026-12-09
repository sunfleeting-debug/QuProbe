"""Comprehensive, deterministic pytest suite for the installed ``pyclbr`` module."""

import os
import sys

import pytest

import pyclbr
from pyclbr import Class, Function, _Object


HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "pcb_fixtures")
FIXTURE_PATH = [FIXTURES]


def lineno_of(filename, needle):
    with open(os.path.join(FIXTURES, filename), encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if needle in line:
                return i
    raise AssertionError("needle %r not found in %s" % (needle, filename))


# --------------------------------------------------------------------------
# helpers / fixtures
# --------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _clean_state():
    """pyclbr keeps a global module cache; keep every test independent."""
    saved = dict(pyclbr._modules)
    pyclbr._modules.clear()
    try:
        yield
    finally:
        pyclbr._modules.clear()
        pyclbr._modules.update(saved)


@pytest.fixture
def sample():
    return pyclbr.readmodule_ex("sample", FIXTURE_PATH)


# --------------------------------------------------------------------------
# module-level API surface
# --------------------------------------------------------------------------

def test_public_api_exists():
    assert set(pyclbr.__all__) == {"readmodule", "readmodule_ex", "Class", "Function"}
    for name in pyclbr.__all__:
        assert hasattr(pyclbr, name)


def test_class_hierarchy():
    assert issubclass(Function, _Object)
    assert issubclass(Class, _Object)
    assert not issubclass(Class, Function)
    assert not issubclass(Function, Class)


# --------------------------------------------------------------------------
# readmodule vs readmodule_ex
# --------------------------------------------------------------------------

def test_readmodule_returns_only_classes(sample):
    classes = pyclbr.readmodule("sample", FIXTURE_PATH)
    assert set(classes) == {"Base", "Derived", "Outer", "Multi"}
    for name, obj in classes.items():
        assert isinstance(obj, Class)
        assert obj.name == name


def test_readmodule_ex_includes_functions(sample):
    assert set(sample) == {
        "Base", "Derived", "Outer", "Multi", "top_level", "async_top",
    }
    assert isinstance(sample["top_level"], Function)
    assert isinstance(sample["Base"], Class)


def test_readmodule_ex_matches_readmodule_classes(sample):
    classes = pyclbr.readmodule("sample", FIXTURE_PATH)
    for name, obj in classes.items():
        assert name in sample
        assert sample[name] is obj


def test_default_path_argument_is_optional():
    assert pyclbr.readmodule_ex("json") == pyclbr.readmodule_ex("json", None)


def test_function_attributes(sample):
    top = sample["top_level"]
    assert isinstance(top, Function)
    assert top.module == "sample"
    assert top.name == "top_level"
    assert top.file.endswith("sample.py")
    assert os.path.isabs(top.file)
    assert top.lineno == lineno_of("sample.py", "def top_level(")
    assert top.end_lineno >= top.lineno
    assert top.parent is None
    assert top.is_async is False


def test_async_function_flag(sample):
    assert sample["async_top"].is_async is True
    assert sample["top_level"].is_async is False


def test_function_end_lineno_spans_body(sample):
    top = sample["top_level"]
    end = lineno_of("sample.py", "return inner")
    assert top.end_lineno == end


def test_nested_function_is_child_not_toplevel(sample):
    assert "inner" not in sample
    inner = sample["top_level"].children["inner"]
    assert isinstance(inner, Function)
    assert inner.parent is sample["top_level"]
    assert inner.name == "inner"
    assert inner.module == "sample"


def test_children_mapping_consistency(sample):
    for obj in sample.values():
        for name, child in obj.children.items():
            assert child.name == name
            assert child.parent is obj


def test_class_attributes(sample):
    base = sample["Base"]
    assert isinstance(base, Class)
    assert base.module == "sample"
    assert base.name == "Base"
    assert base.file.endswith("sample.py")
    assert base.lineno == lineno_of("sample.py", "class Base")
    assert base.end_lineno >= base.lineno
    assert base.parent is None
    assert base.super == []
    assert isinstance(base.methods, dict)


def test_methods_mapping(sample):
    base = sample["Base"]
    assert set(base.methods) == {"method", "async_method"}
    assert base.methods["method"] == lineno_of("sample.py", "def method(self):")
    assert base.methods["async_method"] == lineno_of("sample.py", "async def async_method")
    assert all(isinstance(v, int) for v in base.methods.values())


def test_methods_are_children_and_functions(sample):
    base = sample["Base"]
    method = base.children["method"]
    assert isinstance(method, Function)
    assert method.parent is base
    assert "method" not in sample


def test_async_method_flag(sample):
    assert sample["Base"].children["async_method"].is_async is True
    assert sample["Base"].children["method"].is_async is False


def test_nested_class_is_child(sample):
    nested = sample["Base"].children["NestedBase"]
    assert isinstance(nested, Class)
    assert nested.parent is sample["Base"]
    assert "NestedBase" not in sample


def test_function_nested_in_method_is_child_of_method(sample):
    method = sample["Base"].children["method"]
    nested = method.children["nested_func"]
    assert nested.parent is method
    assert "nested_func" not in sample["Base"].methods


def test_resolved_superclasses_are_class_instances(sample):
    derived = sample["Derived"]
    assert len(derived.super) == 1
    assert derived.super[0] is sample["Base"]


def test_multiple_and_unresolved_superclasses(sample):
    multi = sample["Multi"]
    assert [s.name if isinstance(s, Class) else s for s in multi.super] == [
        "Derived", "Outer", "Unknown",
    ]
    assert multi.super[0] is sample["Derived"]
    assert multi.super[1] is sample["Outer"]
    assert multi.super[2] == "Unknown" and isinstance(multi.super[2], str)


def test_subclass_has_no_methods_of_its_own(sample):
    assert sample["Derived"].methods == {}
    assert sample["Outer"].methods == {}
    assert sample["Multi"].methods == {}


def test_from_import_exposes_imported_names():
    tree = pyclbr.readmodule_ex("importer", FIXTURE_PATH)
    assert "Base" in tree and isinstance(tree["Base"], Class)
    assert "Derived" in tree
    assert tree["Base"] is pyclbr._modules["sample"]["Base"]


def test_from_import_of_missing_name_is_ignored():
    tree = pyclbr.readmodule_ex("importer", FIXTURE_PATH)
    assert "NotThere" not in tree


def test_star_import_pulls_public_names():
    tree = pyclbr.readmodule_ex("star", FIXTURE_PATH)
    assert set(tree) == {"Base", "Derived", "Outer", "Multi", "top_level", "async_top"}
    assert all(not name.startswith("_") for name in tree)


def test_plain_import_does_not_merge_names():
    tree = pyclbr.readmodule_ex("sample", FIXTURE_PATH)
    assert "path" not in tree
    assert "abspath" not in tree


def test_unresolvable_imports_do_not_raise():
    tree = pyclbr.readmodule_ex("badimports", FIXTURE_PATH)
    assert set(tree) == {"keep_me"}
    assert isinstance(tree["keep_me"], Function)


def test_indented_import_is_skipped():
    tree = pyclbr.readmodule_ex("nested_import", FIXTURE_PATH)
    assert set(tree) == {"f"}
    assert tree["f"].children == {}


def test_qualified_base_class_resolution():
    tree = pyclbr.readmodule_ex("usequalified", FIXTURE_PATH)
    q = tree["Q"]
    assert len(q.super) == 1
    assert isinstance(q.super[0], Class)
    assert q.super[0].name == "Base"


def test_package_has_path_key():
    tree = pyclbr.readmodule_ex("pkg", FIXTURE_PATH)
    assert "__path__" in tree
    assert isinstance(tree["__path__"], list)
    assert os.path.join(FIXTURES, "pkg") in tree["__path__"]


def test_readmodule_on_package_returns_no_classes():
    assert pyclbr.readmodule("pkg", FIXTURE_PATH) == {}


def test_dotted_submodule_reading():
    tree = pyclbr.readmodule_ex("pkg.sub", FIXTURE_PATH)
    assert "SubThing" in tree
    assert isinstance(tree["SubThing"], Class)
    assert tree["SubThing"].methods == {"run": lineno_of("pkg/sub.py", "def run(self):")}


def test_missing_module_raises_module_not_found():
    with pytest.raises(ModuleNotFoundError):
        pyclbr.readmodule_ex("no_such_module_xyz_123", FIXTURE_PATH)


def test_missing_package_in_dotted_name_raises_import_error():
    with pytest.raises(ImportError):
        pyclbr.readmodule_ex("no_such_pkg_xyz_123.sub", FIXTURE_PATH)


def test_builtin_module_returns_empty_dict():
    assert pyclbr.readmodule_ex("sys") == {}
    assert pyclbr.readmodule("sys") == {}


def test_syntax_error_module_is_skipped_on_import(tmp_path):
    (tmp_path / "broken_valid_syntax.py").write_text("def ok():\n    pass\n")
    (tmp_path / "really_broken_mod.py").write_text("def bad(:\n    pass\n")
    (tmp_path / "usebroken.py").write_text("from really_broken_mod import ok\n")
    path = [str(tmp_path)]
    tree = pyclbr.readmodule_ex("usebroken", path)
    assert tree == {}


def test_module_cache_returns_identical_object():
    p = FIXTURE_PATH
    first = pyclbr.readmodule_ex("sample", p)
    second = pyclbr.readmodule_ex("sample", p)
    assert first is second
    assert "sample" in pyclbr._modules


def test_cache_is_split_by_fullmodule_name():
    tree = pyclbr.readmodule_ex("pkg.sub", FIXTURE_PATH)
    assert "pkg.sub" in pyclbr._modules
    assert "pkg" in pyclbr._modules
    assert tree is pyclbr._modules["pkg.sub"]


# --------------------------------------------------------------------------
# _Object / Class / Function direct construction
# --------------------------------------------------------------------------

def test_object_direct_construction():
    obj = _Object("m", "name", "f.py", 10, 20, None)
    assert (obj.module, obj.name, obj.file) == ("m", "name", "f.py")
    assert (obj.lineno, obj.end_lineno) == (10, 20)
    assert obj.parent is None
    assert obj.children == {}


def test_object_parent_child_linkage():
    parent = _Object("m", "p", "f.py", 1, 5, None)
    child = _Object("m", "c", "f.py", 2, 3, parent)
    assert parent.children["c"] is child
    assert child.parent is parent


def test_function_backcompat_positional_signature():
    cls = Class("m", "C", [], "f.py", 1)
    fn = Function("m", "meth", "f.py", 5, cls, False, end_lineno=9)
    assert cls.methods["meth"] == 5
    assert cls.children["meth"] is fn
    assert fn.is_async is False
    assert fn.end_lineno == 9


def test_function_default_is_async_false():
    fn = Function("m", "f", "f.py", 1)
    assert fn.is_async is False
    assert fn.parent is None
    assert fn.children == {}
    assert fn.end_lineno is None


def test_class_super_defaults_to_empty_list():
    c1 = Class("m", "C", None, "f.py", 1)
    assert c1.super == []
    c2 = Class("m", "C", [], "f.py", 1)
    assert c2.super == []
    c3 = Class("m", "C", ["Base"], "f.py", 1)
    assert c3.super == ["Base"]


def test_class_methods_do_not_leak_between_instances():
    a = Class("m", "A", [], "f.py", 1)
    b = Class("m", "B", [], "f.py", 10)
    Function("m", "m1", "f.py", 2, a)
    assert a.methods == {"m1": 2}
    assert b.methods == {}


def test_nest_helpers():
    cls = Class("m", "C", [], "f.py", 1, end_lineno=30)
    fn = pyclbr._nest_function(cls, "meth", 3, 7, is_async=True)
    assert isinstance(fn, Function)
    assert fn.parent is cls
    assert fn.is_async is True
    assert fn.end_lineno == 7
    assert cls.methods["meth"] == 3

    nested = pyclbr._nest_class(cls, "Inner", 9, 12, super=["C"])
    assert isinstance(nested, Class)
    assert nested.parent is cls
    assert nested.super == ["C"]
    assert nested.end_lineno == 12
    assert cls.children["Inner"] is nested


def test_nest_helper_inherits_module_and_file():
    cls = Class("mymod", "C", [], "mod.py", 1)
    fn = pyclbr._nest_function(cls, "meth", 2, 3)
    assert fn.module == "mymod"
    assert fn.file == "mod.py"


# --------------------------------------------------------------------------
# end-to-end invariants over the whole fixture module
# --------------------------------------------------------------------------

def test_all_objects_have_consistent_types(sample):
    for name, obj in sample.items():
        assert isinstance(obj, _Object)
        assert obj.name == name
        assert obj.module == "sample"
        assert isinstance(obj.lineno, int) and obj.lineno >= 1
        assert isinstance(obj.end_lineno, int)
        assert obj.end_lineno >= obj.lineno


def test_readmodule_is_subset_of_readmodule_ex(sample):
    classes = pyclbr.readmodule("sample", FIXTURE_PATH)
    subset = {k: v for k, v in sample.items() if isinstance(v, Class)}
    assert set(classes) == set(subset)


def test_main_runs_without_error(capsys):
    old = sys.argv
    sys.argv = ["pyclbr", os.path.join(FIXTURES, "sample.py")]
    try:
        pyclbr._main()
    finally:
        sys.argv = old
    out = capsys.readouterr().out
    assert "class Base" in out
    assert "def top_level" in out
    assert "class Derived" in out
