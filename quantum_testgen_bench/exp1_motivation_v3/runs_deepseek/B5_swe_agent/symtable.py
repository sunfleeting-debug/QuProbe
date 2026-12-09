"""Deterministic pytest suite for the installed ``symtable`` module."""

import pytest

import symtable
from symtable import (
    SymbolTable,
    Function,
    Class,
    Symbol,
    SymbolTableType,
    symtable as make_symtable,
)


SRC = """\
import os
from sys import path as syspath

GLOBAL_CONST = 42
annotated: int = 5

def outer(a, b=1, *args, **kwargs):
    local_var = a + b
    def inner():
        return local_var + GLOBAL_CONST
    return inner

class Base:
    class_attr = 1

    def method(self, x):
        return x

    @staticmethod
    def static_m():
        return 0

    @classmethod
    def class_m(cls):
        return cls

def gen():
    yield 1

lam = lambda q: q
"""


@pytest.fixture(scope="module")
def top():
    return make_symtable(SRC, "sample.py", "exec")


# --------------------------------------------------------------------------
# symtable() entry point
# --------------------------------------------------------------------------

def test_symtable_returns_symbol_table(top):
    assert isinstance(top, SymbolTable)
    assert type(top) is SymbolTable


def test_symtable_accepts_bytes():
    st = make_symtable(b"x = 1\n", "b.py", "exec")
    assert st.get_type() == SymbolTableType.MODULE
    assert "x" in st.get_identifiers()


def test_symtable_eval_mode():
    st = make_symtable("1 + 1", "e.py", "eval")
    assert st.get_type() == SymbolTableType.MODULE


def test_symtable_single_mode():
    st = make_symtable("x = 1", "s.py", "single")
    assert st.get_type() == SymbolTableType.MODULE


def test_symtable_syntax_error():
    with pytest.raises(SyntaxError):
        make_symtable("def (:", "bad.py", "exec")


def test_symtable_invalid_mode():
    with pytest.raises(ValueError):
        make_symtable("x = 1", "bad.py", "not-a-mode")


# --------------------------------------------------------------------------
# SymbolTableType enum
# --------------------------------------------------------------------------

def test_symbol_table_type_is_strenum():
    assert issubclass(SymbolTableType, str)
    assert SymbolTableType.MODULE == "module"
    assert SymbolTableType.FUNCTION == "function"
    assert SymbolTableType.CLASS == "class"
    assert SymbolTableType.ANNOTATION == "annotation"
    assert SymbolTableType.TYPE_ALIAS == "type alias"
    assert SymbolTableType.TYPE_PARAMETERS == "type parameters"
    assert SymbolTableType.TYPE_VARIABLE == "type variable"


def test_symbol_table_type_members():
    assert set(SymbolTableType.__members__) == {
        "MODULE", "FUNCTION", "CLASS", "ANNOTATION",
        "TYPE_ALIAS", "TYPE_PARAMETERS", "TYPE_VARIABLE",
    }


# --------------------------------------------------------------------------
# SymbolTable basics
# --------------------------------------------------------------------------

def test_get_type_module(top):
    assert top.get_type() == SymbolTableType.MODULE


def test_get_name(top):
    assert top.get_name() == "top"


def test_get_lineno(top):
    assert top.get_lineno() == 0


def test_get_id_is_int(top):
    assert isinstance(top.get_id(), int)


def test_is_optimized_module(top):
    assert top.is_optimized() is False


def test_is_nested_module(top):
    assert top.is_nested() is False


def test_has_children(top):
    assert top.has_children() is True


def test_get_identifiers_is_view(top):
    idents = top.get_identifiers()
    assert "GLOBAL_CONST" in idents
    assert "outer" in idents
    assert "Base" in idents
    assert "os" in idents


def test_get_symbols_returns_symbols(top):
    syms = top.get_symbols()
    assert all(isinstance(s, Symbol) for s in syms)
    names = {s.get_name() for s in syms}
    assert names == set(top.get_identifiers())


def test_lookup_returns_symbol(top):
    sym = top.lookup("GLOBAL_CONST")
    assert isinstance(sym, Symbol)
    assert sym.get_name() == "GLOBAL_CONST"


def test_lookup_missing_raises_keyerror(top):
    with pytest.raises(KeyError):
        top.lookup("does_not_exist")


def test_lookup_caches(top):
    assert top.lookup("outer") is top.lookup("outer")


def test_get_children_types(top):
    children = top.get_children()
    kinds = {type(c) for c in children}
    assert Function in kinds
    assert Class in kinds


def test_get_children_cached_identity(top):
    a = top.get_children()
    b = top.get_children()
    assert all(x is y for x, y in zip(a, b))


# --------------------------------------------------------------------------
# repr
# --------------------------------------------------------------------------

def test_repr_module(top):
    assert repr(top) == "<SymbolTable for module sample.py>"


def test_repr_function(top):
    f = top.lookup("outer").get_namespace()
    assert repr(f) == "<Function SymbolTable for outer in sample.py>"


def test_repr_class(top):
    c = top.lookup("Base").get_namespace()
    assert repr(c) == "<Class SymbolTable for Base in sample.py>"


# --------------------------------------------------------------------------
# Function tables
# --------------------------------------------------------------------------

def test_function_type(top):
    f = top.lookup("outer").get_namespace()
    assert isinstance(f, Function)
    assert f.get_type() == SymbolTableType.FUNCTION
    assert f.is_optimized() is True


def test_function_parameters(top):
    f = top.lookup("outer").get_namespace()
    assert set(f.get_parameters()) == {"a", "b", "args", "kwargs"}


def test_function_locals(top):
    f = top.lookup("outer").get_namespace()
    assert "local_var" in f.get_locals()
    assert "inner" in f.get_locals()


def test_function_globals(top):
    inner = top.lookup("outer").get_namespace().lookup("inner").get_namespace()
    assert "GLOBAL_CONST" in inner.get_globals()


def test_function_frees(top):
    inner = top.lookup("outer").get_namespace().lookup("inner").get_namespace()
    assert "local_var" in inner.get_frees()


def test_function_nonlocals_empty(top):
    f = top.lookup("outer").get_namespace()
    assert f.get_nonlocals() == ()


def test_function_caching(top):
    f = top.lookup("outer").get_namespace()
    assert f.get_parameters() is f.get_parameters()
    assert f.get_locals() is f.get_locals()
    assert f.get_globals() is f.get_globals()
    assert f.get_frees() is f.get_frees()
    assert f.get_nonlocals() is f.get_nonlocals()


def test_function_nonlocal_statement():
    src = "def outer():\n    x = 1\n    def inner():\n        nonlocal x\n        x = 2\n"
    st = make_symtable(src, "nl.py", "exec")
    inner = st.lookup("outer").get_namespace().lookup("inner").get_namespace()
    assert "x" in inner.get_nonlocals()


# --------------------------------------------------------------------------
# Class tables
# --------------------------------------------------------------------------

def test_class_type(top):
    c = top.lookup("Base").get_namespace()
    assert isinstance(c, Class)
    assert c.get_type() == SymbolTableType.CLASS
    assert c.is_optimized() is False


def test_class_methods(top):
    c = top.lookup("Base").get_namespace()
    methods = c.get_methods()
    assert set(methods) == {"method", "static_m", "class_m"}


def test_class_methods_cached(top):
    c = top.lookup("Base").get_namespace()
    assert c.get_methods() is c.get_methods()


def test_class_methods_excludes_genexpr():
    src = "class C:\n    x = (i for i in range(3))\n    def m(self): pass\n"
    st = make_symtable(src, "g.py", "exec")
    c = st.lookup("C").get_namespace()
    assert set(c.get_methods()) == {"m"}


# --------------------------------------------------------------------------
# Symbol flags
# --------------------------------------------------------------------------

def test_symbol_imported(top):
    assert top.lookup("os").is_imported() is True
    assert top.lookup("GLOBAL_CONST").is_imported() is False


def test_symbol_assigned(top):
    assert top.lookup("GLOBAL_CONST").is_assigned() is True


def test_symbol_annotated(top):
    assert top.lookup("annotated").is_annotated() is True
    assert top.lookup("GLOBAL_CONST").is_annotated() is False


def test_symbol_parameter(top):
    f = top.lookup("outer").get_namespace()
    assert f.lookup("a").is_parameter() is True
    assert f.lookup("local_var").is_parameter() is False


def test_symbol_referenced(top):
    f = top.lookup("outer").get_namespace()
    assert f.lookup("a").is_referenced() is True


def test_symbol_global(top):
    inner = top.lookup("outer").get_namespace().lookup("inner").get_namespace()
    assert inner.lookup("GLOBAL_CONST").is_global() is True


def test_symbol_declared_global():
    src = "def f():\n    global g\n    g = 1\n"
    st = make_symtable(src, "dg.py", "exec")
    f = st.lookup("f").get_namespace()
    assert f.lookup("g").is_declared_global() is True


def test_symbol_local(top):
    f = top.lookup("outer").get_namespace()
    assert f.lookup("local_var").is_local() is True


def test_symbol_free(top):
    inner = top.lookup("outer").get_namespace().lookup("inner").get_namespace()
    assert inner.lookup("local_var").is_free() is True


def test_symbol_module_scope_local_and_global(top):
    sym = top.lookup("GLOBAL_CONST")
    assert sym.is_local() is True
    assert sym.is_global() is True


def test_symbol_namespace(top):
    sym = top.lookup("outer")
    assert sym.is_namespace() is True
    assert top.lookup("GLOBAL_CONST").is_namespace() is False


def test_symbol_get_namespace(top):
    sym = top.lookup("outer")
    ns = sym.get_namespace()
    assert isinstance(ns, Function)
    assert ns.get_name() == "outer"


def test_symbol_get_namespaces(top):
    sym = top.lookup("outer")
    nss = sym.get_namespaces()
    assert len(nss) == 1
    assert nss[0] is sym.get_namespace()


def test_symbol_get_namespace_no_namespace(top):
    with pytest.raises(ValueError):
        top.lookup("GLOBAL_CONST").get_namespace()


def test_symbol_get_namespace_multiple():
    src = "def f():\n    pass\nf = 1\n"
    st = make_symtable(src, "m.py", "exec")
    sym = st.lookup("f")
    assert len(sym.get_namespaces()) == 1


def test_symbol_repr(top):
    r = repr(top.lookup("GLOBAL_CONST"))
    assert r.startswith("<symbol 'GLOBAL_CONST':")
    assert "DEF_LOCAL" in r


def test_symbol_scope_str(top):
    assert top.lookup("GLOBAL_CONST")._scope_str() == "LOCAL"


def test_symbol_flags_str(top):
    flags = list(top.lookup("GLOBAL_CONST")._flags_str())
    assert "DEF_LOCAL" in flags
