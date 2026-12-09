import pytest
from symtable import (
    symtable, SymbolTable, Function, Class, Symbol, SymbolTableType,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_module(src):
    return symtable(src, "<test>", "exec")


def find_child(table, name):
    for child in table.get_children():
        if child.get_name() == name:
            return child
    raise AssertionError(f"child {name!r} not found")


# ---------------------------------------------------------------------------
# symtable() top-level function
# ---------------------------------------------------------------------------

def test_symtable_returns_symbol_table():
    top = make_module("x = 1\n")
    assert isinstance(top, SymbolTable)


def test_symtable_top_name_is_top():
    top = make_module("x = 1\n")
    assert top.get_name() == "top"


def test_symtable_type_is_module():
    top = make_module("x = 1\n")
    assert top.get_type() == SymbolTableType.MODULE


def test_symtable_accepts_bytes():
    top = symtable(b"x = 1\n", "<test>", "exec")
    assert top.get_type() == SymbolTableType.MODULE


def test_symtable_accepts_str():
    top = symtable("x = 1\n", "<test>", "exec")
    assert top.get_type() == SymbolTableType.MODULE


def test_symtable_eval_mode():
    top = symtable("1 + 1", "<test>", "eval")
    assert top.get_type() == SymbolTableType.MODULE


def test_symtable_single_mode():
    top = symtable("x = 1", "<test>", "single")
    assert top.get_type() == SymbolTableType.MODULE


# ---------------------------------------------------------------------------
# SymbolTable basics
# ---------------------------------------------------------------------------

def test_get_id_is_int():
    top = make_module("x = 1\n")
    assert isinstance(top.get_id(), int)


def test_get_lineno():
    top = make_module("\n\nx = 1\n")
    assert top.get_lineno() == 0


def test_get_identifiers_contains_name():
    top = make_module("x = 1\n")
    assert "x" in top.get_identifiers()


def test_get_identifiers_is_view():
    top = make_module("x = 1\n")
    idents = top.get_identifiers()
    assert hasattr(idents, "__iter__")


def test_is_optimized_module_false():
    top = make_module("x = 1\n")
    assert top.is_optimized() is False


def test_is_optimized_function_true():
    top = make_module("def f():\n    pass\n")
    f = find_child(top, "f")
    assert f.is_optimized() is True


def test_is_nested_module_false():
    top = make_module("x = 1\n")
    assert top.is_nested() is False


def test_is_nested_function_true():
    top = make_module("def f():\n    def g():\n        pass\n")
    f = find_child(top, "f")
    g = find_child(f, "g")
    assert g.is_nested() is True


def test_has_children_true():
    top = make_module("def f():\n    pass\n")
    assert top.has_children() is True


def test_has_children_false():
    top = make_module("x = 1\n")
    assert top.has_children() is False


def test_get_children_returns_list():
    top = make_module("def f():\n    pass\n")
    children = top.get_children()
    assert isinstance(children, list)
    assert len(children) == 1


def test_get_children_empty():
    top = make_module("x = 1\n")
    assert top.get_children() == []


def test_lookup_returns_symbol():
    top = make_module("x = 1\n")
    sym = top.lookup("x")
    assert isinstance(sym, Symbol)
    assert sym.get_name() == "x"


def test_lookup_caches_symbol():
    top = make_module("x = 1\n")
    assert top.lookup("x") is top.lookup("x")


def test_lookup_missing_raises_keyerror():
    top = make_module("x = 1\n")
    with pytest.raises(KeyError):
        top.lookup("nonexistent")


def test_get_symbols_returns_list():
    top = make_module("x = 1\ny = 2\n")
    syms = top.get_symbols()
    assert isinstance(syms, list)
    names = {s.get_name() for s in syms}
    assert {"x", "y"} <= names


def test_repr_module():
    top = make_module("x = 1\n")
    r = repr(top)
    assert "SymbolTable for module" in r
    assert "<test>" in r


def test_repr_function():
    top = make_module("def f():\n    pass\n")
    f = find_child(top, "f")
    r = repr(f)
    assert "Function" in r
    assert "f" in r


def test_repr_class():
    top = make_module("class C:\n    pass\n")
    c = find_child(top, "C")
    r = repr(c)
    assert "Class" in r
    assert "C" in r


# ---------------------------------------------------------------------------
# SymbolTableFactory / caching
# ---------------------------------------------------------------------------

def test_factory_caches_children():
    top = make_module("def f():\n    pass\n")
    c1 = top.get_children()[0]
    c2 = top.get_children()[0]
    assert c1 is c2


def test_factory_returns_function_instance():
    top = make_module("def f():\n    pass\n")
    f = find_child(top, "f")
    assert isinstance(f, Function)


def test_factory_returns_class_instance():
    top = make_module("class C:\n    pass\n")
    c = find_child(top, "C")
    assert isinstance(c, Class)


# ---------------------------------------------------------------------------
# SymbolTableType
# ---------------------------------------------------------------------------

def test_symbol_table_type_values():
    assert SymbolTableType.MODULE == "module"
    assert SymbolTableType.FUNCTION == "function"
    assert SymbolTableType.CLASS == "class"
    assert SymbolTableType.ANNOTATION == "annotation"
    assert SymbolTableType.TYPE_ALIAS == "type alias"
    assert SymbolTableType.TYPE_PARAMETERS == "type parameters"
    assert SymbolTableType.TYPE_VARIABLE == "type variable"


def test_symbol_table_type_is_str():
    assert isinstance(SymbolTableType.MODULE, str)


# ---------------------------------------------------------------------------
# Function
# ---------------------------------------------------------------------------

def test_function_get_parameters():
    top = make_module("def f(a, b, c=1):\n    pass\n")
    f = find_child(top, "f")
    params = f.get_parameters()
    assert isinstance(params, tuple)
    assert set(params) == {"a", "b", "c"}


def test_function_get_parameters_cached():
    top = make_module("def f(a):\n    pass\n")
    f = find_child(top, "f")
    assert f.get_parameters() is f.get_parameters()


def test_function_get_locals():
    top = make_module("def f():\n    x = 1\n    y = 2\n")
    f = find_child(top, "f")
    locals_ = f.get_locals()
    assert isinstance(locals_, tuple)
    assert "x" in locals_
    assert "y" in locals_


def test_function_get_globals():
    top = make_module("def f():\n    return g\n")
    f = find_child(top, "f")
    globs = f.get_globals()
    assert isinstance(globs, tuple)
    assert "g" in globs


def test_function_get_nonlocals():
    top = make_module(
        "def outer():\n"
        "    x = 1\n"
        "    def inner():\n"
        "        nonlocal x\n"
        "        x = 2\n"
    )
    outer = find_child(top, "outer")
    inner = find_child(outer, "inner")
    assert "x" in inner.get_nonlocals()


def test_function_get_frees():
    top = make_module(
        "def outer():\n"
        "    x = 1\n"
        "    def inner():\n"
        "        return x\n"
    )
    outer = find_child(top, "outer")
    inner = find_child(outer, "inner")
    assert "x" in inner.get_frees()


def test_function_get_frees_empty():
    top = make_module("def f():\n    x = 1\n    return x\n")
    f = find_child(top, "f")
    assert f.get_frees() == ()


# ---------------------------------------------------------------------------
# Class
# ---------------------------------------------------------------------------

def test_class_get_methods():
    top = make_module(
        "class C:\n"
        "    def m(self):\n"
        "        pass\n"
        "    def n(self):\n"
        "        pass\n"
    )
    c = find_child(top, "C")
    methods = c.get_methods()
    assert isinstance(methods, tuple)
    assert set(methods) == {"m", "n"}


def test_class_get_methods_cached():
    top = make_module("class C:\n    def m(self):\n        pass\n")
    c = find_child(top, "C")
    assert c.get_methods() is c.get_methods()


def test_class_get_methods_empty():
    top = make_module("class C:\n    x = 1\n")
    c = find_child(top, "C")
    assert c.get_methods() == ()


# ---------------------------------------------------------------------------
# Symbol
# ---------------------------------------------------------------------------

def test_symbol_get_name():
    top = make_module("x = 1\n")
    assert top.lookup("x").get_name() == "x"


def test_symbol_is_referenced():
    top = make_module("x = 1\ny = x\n")
    assert top.lookup("x").is_referenced() is True


def test_symbol_is_referenced_false():
    top = make_module("x = 1\n")
    assert top.lookup("x").is_referenced() is False


def test_symbol_is_parameter():
    top = make_module("def f(a):\n    pass\n")
    f = find_child(top, "f")
    assert f.lookup("a").is_parameter() is True


def test_symbol_is_parameter_false():
    top = make_module("def f():\n    x = 1\n")
    f = find_child(top, "f")
    assert f.lookup("x").is_parameter() is False


def test_symbol_is_global_implicit():
    top = make_module("def f():\n    return g\n")
    f = find_child(top, "f")
    assert f.lookup("g").is_global() is True


def test_symbol_is_global_declared():
    top = make_module("def f():\n    global g\n    g = 1\n")
    f = find_child(top, "f")
    assert f.lookup("g").is_global() is True


def test_symbol_is_declared_global():
    top = make_module("def f():\n    global g\n    g = 1\n")
    f = find_child(top, "f")
    assert f.lookup("g").is_declared_global() is True


def test_symbol_is_declared_global_false():
    top = make_module("def f():\n    return g\n")
    f = find_child(top, "f")
    assert f.lookup("g").is_declared_global() is False


def test_symbol_is_nonlocal():
    top = make_module(
        "def outer():\n"
        "    x = 1\n"
        "    def inner():\n"
        "        nonlocal x\n"
        "        x = 2\n"
    )
    outer = find_child(top, "outer")
    inner = find_child(outer, "inner")
    assert inner.lookup("x").is_nonlocal() is True


def test_symbol_is_local():
    top = make_module("def f():\n    x = 1\n")
    f = find_child(top, "f")
    assert f.lookup("x").is_local() is True


def test_symbol_is_local_module_scope():
    top = make_module("x = 1\n")
    assert top.lookup("x").is_local() is True


def test_symbol_is_annotated():
    top = make_module("x: int = 1\n")
    assert top.lookup("x").is_annotated() is True


def test_symbol_is_annotated_false():
    top = make_module("x = 1\n")
    assert top.lookup("x").is_annotated() is False


def test_symbol_is_free():
    top = make_module(
        "def outer():\n"
        "    x = 1\n"
        "    def inner():\n"
        "        return x\n"
    )
    outer = find_child(top, "outer")
    inner = find_child(outer, "inner")
    assert inner.lookup("x").is_free() is True


def test_symbol_is_free_false():
    top = make_module("def f():\n    x = 1\n    return x\n")
    f = find_child(top, "f")
    assert f.lookup("x").is_free() is False


def test_symbol_is_imported():
    top = make_module("import os\n")
    assert top.lookup("os").is_imported() is True


def test_symbol_is_imported_false():
    top = make_module("x = 1\n")
    assert top.lookup("x").is_imported() is False


def test_symbol_is_assigned():
    top = make_module("x = 1\n")
    assert top.lookup("x").is_assigned() is True


def test_symbol_is_assigned_false():
    top = make_module("def f():\n    return g\n")
    f = find_child(top, "f")
    assert f.lookup("g").is_assigned() is False


def test_symbol_is_namespace_function():
    top = make_module("def f():\n    pass\n")
    assert top.lookup("f").is_namespace() is True


def test_symbol_is_namespace_class():
    top = make_module("class C:\n    pass\n")
    assert top.lookup("C").is_namespace() is True


def test_symbol_is_namespace_false():
    top = make_module("x = 1\n")
    assert top.lookup("x").is_namespace() is False


def test_symbol_get_namespaces():
    top = make_module("def f():\n    pass\n")
    sym = top.lookup("f")
    namespaces = sym.get_namespaces()
    assert len(namespaces) == 1
    assert isinstance(namespaces[0], Function)


def test_symbol_get_namespace_single():
    top = make_module("def f():\n    pass\n")
    sym = top.lookup("f")
    ns = sym.get_namespace()
    assert isinstance(ns, Function)
    assert ns.get_name() == "f"


def test_symbol_get_namespace_none_raises():
    top = make_module("x = 1\n")
    sym = top.lookup("x")
    with pytest.raises(ValueError):
        sym.get_namespace()


def test_symbol_repr():
    top = make_module("x = 1\n")
    r = repr(top.lookup("x"))
    assert "symbol" in r
    assert "'x'" in r


def test_symbol_repr_contains_scope():
    top = make_module("x = 1\n")
    r = repr(top.lookup("x"))
    assert "LOCAL" in r


def test_symbol_scope_str():
    top = make_module("x = 1\n")
    sym = top.lookup("x")
    assert sym._scope_str() == "LOCAL"


def test_symbol_flags_str():
    top = make_module("x = 1\n")
    sym = top.lookup("x")
    flags = list(sym._flags_str())
    assert "DEF_LOCAL" in flags


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------

def test_nested_function_children():
    top = make_module(
        "def outer():\n"
        "    def inner():\n"
        "        pass\n"
    )
    outer = find_child(top, "outer")
    inner = find_child(outer, "inner")
    assert inner.get_name() == "inner"
    assert inner.get_type() == SymbolTableType.FUNCTION


def test_class_with_method_children():
    top = make_module(
        "class C:\n"
        "    def m(self):\n"
        "        pass\n"
    )
    c = find_child(top, "C")
    assert c.get_type() == SymbolTableType.CLASS
    m = find_child(c, "m")
    assert m.get_type() == SymbolTableType.FUNCTION


def test_lookup_namespace_links_to_child():
    top = make_module("def f():\n    pass\n")
    sym = top.lookup("f")
    ns = sym.get_namespace()
    assert ns is find_child(top, "f")


def test_module_scope_global_symbol():
    top = make_module("x = 1\n")
    sym = top.lookup("x")
    assert sym.is_global() is True
    assert sym.is_local() is True


def test_function_scope_local_not_global():
    top = make_module("def f():\n    x = 1\n")
    f = find_child(top, "f")
    sym = f.lookup("x")
    assert sym.is_local() is True
    assert sym.is_global() is False


def test_comprehension_creates_child():
    top = make_module("xs = [i for i in range(3)]\n")
    assert top.has_children() is True


def test_lambda_creates_function_child():
    top = make_module("f = lambda x: x\n")
    children = top.get_children()
    assert any(isinstance(c, Function) for c in children)


def test_get_symbols_returns_symbol_instances():
    top = make_module("x = 1\ny = 2\n")
    for sym in top.get_symbols():
        assert isinstance(sym, Symbol)


def test_multiple_children_order():
    top = make_module(
        "def a():\n    pass\n"
        "def b():\n    pass\n"
    )
    names = [c.get_name() for c in top.get_children()]
    assert names == ["a", "b"]


def test_symbol_table_type_enum_membership():
    top = make_module("x = 1\n")
    assert top.get_type() in SymbolTableType


def test_function_type():
    top = make_module("def f():\n    pass\n")
    f = find_child(top, "f")
    assert f.get_type() == SymbolTableType.FUNCTION


def test_class_type():
    top = make_module("class C:\n    pass\n")
    c = find_child(top, "C")
    assert c.get_type() == SymbolTableType.CLASS