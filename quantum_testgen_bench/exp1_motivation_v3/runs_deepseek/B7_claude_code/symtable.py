"""Comprehensive pytest suite for the stdlib symtable module."""

import sys

import _symtable
import pytest

import symtable
from symtable import (
    SymbolTable,
    SymbolTableType,
    Symbol,
    Class,
    Function,
)


def make_table(code, filename="test.py", mode="exec"):
    return symtable.symtable(code, filename, mode)


def find_child(table, name):
    for child in table.get_children():
        if child.get_name() == name:
            return child
    raise AssertionError(f"child {name!r} not found")


class TestModuleSurface:
    def test_all(self):
        assert set(symtable.__all__) == {
            "symtable",
            "SymbolTableType",
            "SymbolTable",
            "Class",
            "Function",
            "Symbol",
        }

    def test_classes_exported(self):
        assert symtable.SymbolTable is SymbolTable
        assert symtable.Class is Class
        assert symtable.Function is Function
        assert symtable.Symbol is Symbol
        assert symtable.SymbolTableType is SymbolTableType

    def test_class_hierarchy(self):
        assert issubclass(Function, SymbolTable)
        assert issubclass(Class, SymbolTable)
        assert not issubclass(Symbol, SymbolTable)

    def test_symbol_table_type_is_strenum(self):
        assert issubclass(SymbolTableType, str)
        assert SymbolTableType.MODULE == "module"
        assert SymbolTableType.FUNCTION == "function"
        assert SymbolTableType.CLASS == "class"
        assert SymbolTableType.ANNOTATION == "annotation"
        assert SymbolTableType.TYPE_ALIAS == "type alias"
        assert SymbolTableType.TYPE_PARAMETERS == "type parameters"
        assert SymbolTableType.TYPE_VARIABLE == "type variable"

    def test_symbol_table_type_members(self):
        assert {m.name for m in SymbolTableType} == {
            "MODULE",
            "FUNCTION",
            "CLASS",
            "ANNOTATION",
            "TYPE_ALIAS",
            "TYPE_PARAMETERS",
            "TYPE_VARIABLE",
        }


class TestSymtableFunction:
    def test_returns_symbol_table(self):
        st = make_table("x = 1")
        assert isinstance(st, SymbolTable)

    def test_mode_exec(self):
        st = make_table("x = 1", mode="exec")
        assert st.get_type() == SymbolTableType.MODULE

    def test_mode_eval(self):
        st = make_table("1 + 2", mode="eval")
        assert st.get_type() == SymbolTableType.MODULE

    def test_mode_single(self):
        st = make_table("x = 1", mode="single")
        assert st.get_type() == SymbolTableType.MODULE

    def test_filename_preserved(self):
        st = make_table("x = 1", filename="myfile.py")
        assert st._filename == "myfile.py"
        assert "myfile.py" in repr(st)

    def test_syntax_error_propagates(self):
        with pytest.raises(SyntaxError):
            make_table("def (")

    def test_bad_mode_raises(self):
        with pytest.raises(ValueError):
            make_table("x = 1", mode="bogus")

    def test_bytes_source(self):
        st = make_table(b"x = 1")
        assert "x" in st.get_identifiers()


class TestSymbolTableFactory:
    def test_factory_instance(self):
        assert isinstance(symtable._newSymbolTable, symtable.SymbolTableFactory)

    def test_new_dispatches_function(self):
        st = make_table("def f(): pass")
        child = st.get_children()[0]
        assert isinstance(child, Function)
        assert type(child) is Function

    def test_new_dispatches_class(self):
        st = make_table("class C: pass")
        child = st.get_children()[0]
        assert isinstance(child, Class)
        assert type(child) is Class

    def test_new_dispatches_module_ish(self):
        st = make_table("type X = int")
        child = st.get_children()[0]
        assert type(child) is SymbolTable

    def test_factory_call_memoizes_same_table(self):
        factory = symtable.SymbolTableFactory()
        raw = _symtable.symtable("def f(): pass", "f.py", "exec")
        first = factory(raw, "f.py")
        second = factory(raw, "f.py")
        assert first is second

    def test_factory_different_filename_not_same_key(self):
        factory = symtable.SymbolTableFactory()
        raw = _symtable.symtable("def f(): pass", "f.py", "exec")
        a = factory(raw, "f.py")
        b = factory(raw, "g.py")
        assert a is not b

    def test_global_factory_memoizes_children(self):
        st = make_table("def f(): pass")
        first = st.get_children()[0]
        second = st.get_children()[0]
        assert first is second

    def test_global_factory_memoizes_lookup_namespace(self):
        st = make_table("def f(): pass")
        sym = st.lookup("f")
        assert sym.get_namespace() is st.get_children()[0]


class TestSymbolTableMetadata:
    def test_get_id_is_int(self):
        st = make_table("x = 1")
        assert isinstance(st.get_id(), int)

    def test_get_id_stable(self):
        st = make_table("x = 1")
        assert st.get_id() == st.get_id()

    def test_get_name_top(self):
        st = make_table("x = 1")
        assert st.get_name() == "top"

    def test_get_lineno_module(self):
        st = make_table("\n\nx = 1")
        assert st.get_lineno() == 0

    def test_get_type_module(self):
        st = make_table("x = 1")
        assert st.get_type() == SymbolTableType.MODULE

    def test_is_optimized_module_false(self):
        assert make_table("x = 1").is_optimized() is False

    def test_is_optimized_function_true(self):
        st = make_table("def f(): pass")
        assert st.get_children()[0].is_optimized() is True

    def test_is_optimized_class_false(self):
        st = make_table("class C: pass")
        assert st.get_children()[0].is_optimized() is False

    def test_is_nested_module_false(self):
        assert make_table("x = 1").is_nested() is False

    def test_is_nested_function_false_at_top(self):
        st = make_table("def f(): pass")
        assert st.get_children()[0].is_nested() is False

    def test_is_nested_true_for_inner(self):
        st = make_table("def f():\n    def g(): pass\n")
        inner = find_child(st.get_children()[0], "g")
        assert inner.is_nested() is True

    def test_has_children_false(self):
        assert make_table("x = 1").has_children() is False

    def test_has_children_true(self):
        assert make_table("def f(): pass").has_children() is True


class TestGetTypeAllVariants:
    class FakeTable:
        def __init__(self, type_, name="top", children=(), symbols=None,
                     varnames=(), nested=False, lineno=0, ident=1):
            self.type = type_
            self.name = name
            self.children = list(children)
            self.symbols = symbols if symbols is not None else {}
            self.varnames = list(varnames)
            self.nested = nested
            self.lineno = lineno
            self.id = ident

    @pytest.mark.parametrize("raw_type,expected", [
        (_symtable.TYPE_MODULE, SymbolTableType.MODULE),
        (_symtable.TYPE_FUNCTION, SymbolTableType.FUNCTION),
        (_symtable.TYPE_CLASS, SymbolTableType.CLASS),
        (_symtable.TYPE_ANNOTATION, SymbolTableType.ANNOTATION),
        (_symtable.TYPE_TYPE_ALIAS, SymbolTableType.TYPE_ALIAS),
        (_symtable.TYPE_TYPE_PARAMETERS, SymbolTableType.TYPE_PARAMETERS),
        (_symtable.TYPE_TYPE_VARIABLE, SymbolTableType.TYPE_VARIABLE),
    ])
    def test_get_type(self, raw_type, expected):
        st = SymbolTable(self.FakeTable(raw_type), "f.py")
        assert st.get_type() == expected

    def test_get_type_unexpected_asserts(self):
        st = SymbolTable(self.FakeTable(9999), "f.py")
        with pytest.raises(AssertionError):
            st.get_type()

    def test_fake_lineno(self):
        st = SymbolTable(self.FakeTable(_symtable.TYPE_MODULE, lineno=42), "f.py")
        assert st.get_lineno() == 42

    def test_fake_nested_and_optimized(self):
        ft = self.FakeTable(_symtable.TYPE_FUNCTION, nested=True)
        st = SymbolTable(ft, "f.py")
        assert st.is_nested() is True
        assert st.is_optimized() is True


class TestSymbolTableRepr:
    def test_module_repr(self):
        st = make_table("x = 1", filename="mod.py")
        assert repr(st) == "<SymbolTable for module mod.py>"

    def test_function_repr(self):
        st = make_table("def f(): pass", filename="mod.py")
        assert repr(st.get_children()[0]) == "<Function SymbolTable for f in mod.py>"

    def test_class_repr(self):
        st = make_table("class C: pass", filename="mod.py")
        assert repr(st.get_children()[0]) == "<Class SymbolTable for C in mod.py>"

    def test_named_non_top_repr(self):
        st = make_table("class C: pass", filename="mod.py")
        assert "for C in mod.py" in repr(st.get_children()[0])

    def test_repr_uses_subclass_kind(self):
        st = make_table("def f(): pass", filename="mod.py")
        assert "Function " in repr(st.get_children()[0])


class TestLookupAndIdentifiers:
    def test_get_identifiers_returns_keys(self):
        st = make_table("x = 1\ny = 2")
        assert set(st.get_identifiers()) == {"x", "y"}

    def test_get_identifiers_is_view(self):
        st = make_table("x = 1")
        idents = st.get_identifiers()
        assert hasattr(idents, "keys")
        assert hasattr(idents, "__iter__")

    def test_lookup_returns_symbol(self):
        st = make_table("x = 1")
        assert isinstance(st.lookup("x"), Symbol)

    def test_lookup_missing_raises_keyerror(self):
        st = make_table("x = 1")
        with pytest.raises(KeyError):
            st.lookup("nope")

    def test_lookup_is_memoized(self):
        st = make_table("x = 1")
        assert st.lookup("x") is st.lookup("x")

    def test_get_symbols_matches_identifiers(self):
        st = make_table("x = 1\ny = 2")
        names = {s.get_name() for s in st.get_symbols()}
        assert names == {"x", "y"}

    def test_get_symbols_returns_list(self):
        st = make_table("x = 1")
        syms = st.get_symbols()
        assert isinstance(syms, list)
        assert all(isinstance(s, Symbol) for s in syms)

    def test_get_children_empty(self):
        assert make_table("x = 1").get_children() == []

    def test_get_children_types(self):
        st = make_table("def f(): pass\nclass C: pass")
        assert {type(c) for c in st.get_children()} == {Function, Class}

    def test_get_children_order(self):
        st = make_table("def a(): pass\ndef b(): pass")
        assert [c.get_name() for c in st.get_children()] == ["a", "b"]


class TestNamespaces:
    def test_function_is_namespace(self):
        st = make_table("def f(): pass")
        assert st.lookup("f").is_namespace() is True

    def test_namespace_len_one(self):
        st = make_table("def f(): pass")
        assert len(st.lookup("f").get_namespaces()) == 1

    def test_get_namespace_single(self):
        st = make_table("def f(): pass")
        sym = st.lookup("f")
        ns = sym.get_namespace()
        assert isinstance(ns, Function)
        assert ns.get_name() == "f"

    def test_get_namespace_none_raises(self):
        st = make_table("x = 1")
        sym = st.lookup("x")
        assert sym.get_namespaces() == ()
        assert sym.is_namespace() is False
        with pytest.raises(ValueError):
            sym.get_namespace()

    def test_get_namespace_multiple_raises(self):
        st = make_table("def f(): pass\ndef f(): pass")
        sym = st.lookup("f")
        assert len(sym.get_namespaces()) == 2
        with pytest.raises(ValueError):
            sym.get_namespace()

    def test_class_namespace(self):
        st = make_table("class C: pass")
        sym = st.lookup("C")
        assert sym.is_namespace() is True
        assert isinstance(sym.get_namespace(), Class)

    def test_non_namespace_assignment(self):
        assert make_table("x = 5").lookup("x").is_namespace() is False

    def test_namespaces_are_symbol_tables(self):
        st = make_table("def f(): pass")
        ns = st.lookup("f").get_namespace()
        assert isinstance(ns, SymbolTable)


class TestSymbolFlags:
    def test_get_name(self):
        assert make_table("foo = 1").lookup("foo").get_name() == "foo"

    def test_local_assigned(self):
        sym = make_table("x = 1").lookup("x")
        assert sym.is_local() is True
        assert sym.is_assigned() is True

    def test_unreferenced_local(self):
        assert make_table("x = 1").lookup("x").is_referenced() is False

    def test_referenced_local(self):
        assert make_table("x = 1\nprint(x)").lookup("x").is_referenced() is True

    def test_parameter(self):
        f = make_table("def f(a, b): pass").get_children()[0]
        assert f.lookup("a").is_parameter() is True
        assert f.lookup("b").is_parameter() is True

    def test_non_parameter(self):
        f = make_table("def f():\n    x = 1").get_children()[0]
        assert f.lookup("x").is_parameter() is False

    def test_imported(self):
        assert make_table("import os").lookup("os").is_imported() is True

    def test_from_import(self):
        assert make_table("from os import path").lookup("path").is_imported() is True

    def test_not_imported(self):
        assert make_table("x = 1").lookup("x").is_imported() is False

    def test_declared_global(self):
        f = make_table("def f():\n    global g\n    g = 1").get_children()[0]
        sym = f.lookup("g")
        assert sym.is_declared_global() is True
        assert sym.is_global() is True

    def test_implicit_global(self):
        f = make_table("def f():\n    return undefined_name").get_children()[0]
        sym = f.lookup("undefined_name")
        assert sym.is_global() is True
        assert sym.is_declared_global() is False

    def test_nonlocal(self):
        st = make_table(
            "def outer():\n"
            "    x = 1\n"
            "    def inner():\n"
            "        nonlocal x\n"
            "        return x\n"
            "    return inner\n"
        )
        inner = find_child(st.get_children()[0], "inner")
        assert inner.lookup("x").is_nonlocal() is True

    def test_free(self):
        st = make_table(
            "def outer():\n"
            "    x = 1\n"
            "    def inner():\n"
            "        return x\n"
            "    return inner\n"
        )
        inner = find_child(st.get_children()[0], "inner")
        assert inner.lookup("x").is_free() is True

    def test_annotated(self):
        sym = make_table("x: int = 1").lookup("x")
        assert sym.is_annotated() is True
        assert sym.is_local() is True

    def test_not_annotated(self):
        assert make_table("x = 1").lookup("x").is_annotated() is False

    def test_module_scope_symbol_is_global_and_local(self):
        sym = make_table("x = 1").lookup("x")
        assert sym.is_global() is True
        assert sym.is_local() is True

    def test_module_scope_flags(self):
        sym = make_table("x = 1").lookup("x")
        assert "DEF_LOCAL" in set(sym._flags_str())

    def test_repr_contains_name_and_flags(self):
        r = repr(make_table("x = 1").lookup("x"))
        assert r.startswith("<symbol 'x':")
        assert "DEF_LOCAL" in r
        assert "LOCAL" in r


class TestSymbolDirectConstruction:
    def _sym(self, flags, module_scope=False):
        return Symbol("s", flags, module_scope=module_scope)

    def test_use_flag(self):
        assert self._sym(_symtable.USE).is_referenced() is True

    def test_param_flag(self):
        assert self._sym(_symtable.DEF_PARAM).is_parameter() is True

    def test_import_flag(self):
        assert self._sym(_symtable.DEF_IMPORT).is_imported() is True

    def test_annot_flag(self):
        assert self._sym(_symtable.DEF_ANNOT).is_annotated() is True

    def test_nonlocal_flag(self):
        assert self._sym(_symtable.DEF_NONLOCAL).is_nonlocal() is True

    def test_assigned_flag(self):
        assert self._sym(_symtable.DEF_LOCAL).is_assigned() is True

    def test_scope_free(self):
        flags = _symtable.FREE << _symtable.SCOPE_OFF
        assert self._sym(flags).is_free() is True

    def test_scope_global_explicit(self):
        flags = _symtable.GLOBAL_EXPLICIT << _symtable.SCOPE_OFF
        s = self._sym(flags)
        assert s.is_declared_global() is True
        assert s.is_global() is True

    def test_scope_global_implicit(self):
        flags = _symtable.GLOBAL_IMPLICIT << _symtable.SCOPE_OFF
        s = self._sym(flags)
        assert s.is_global() is True
        assert s.is_declared_global() is False

    def test_scope_cell_is_local(self):
        flags = _symtable.CELL << _symtable.SCOPE_OFF
        assert self._sym(flags).is_local() is True

    def test_scope_local_is_local(self):
        flags = _symtable.LOCAL << _symtable.SCOPE_OFF
        assert self._sym(flags).is_local() is True

    def test_module_scope_bound(self):
        s = self._sym(_symtable.DEF_BOUND, module_scope=True)
        assert s.is_local() is True
        assert s.is_global() is True

    def test_module_scope_unbound(self):
        s = self._sym(0, module_scope=True)
        assert s.is_local() is False
        assert s.is_global() is False

    def test_zero_flags_all_false(self):
        s = self._sym(0)
        assert s.is_referenced() is False
        assert s.is_parameter() is False
        assert s.is_global() is False
        assert s.is_nonlocal() is False
        assert s.is_local() is False
        assert s.is_annotated() is False
        assert s.is_free() is False
        assert s.is_imported() is False
        assert s.is_assigned() is False

    def test_namespaces_default_empty(self):
        s = self._sym(0)
        assert s.get_namespaces() == ()
        assert s.is_namespace() is False

    def test_namespaces_explicit_single(self):
        s = Symbol("s", 0, namespaces=["ns"])
        assert s.get_namespaces() == ["ns"]
        assert s.is_namespace() is True
        assert s.get_namespace() == "ns"

    def test_scope_str_named(self):
        flags = _symtable.LOCAL << _symtable.SCOPE_OFF
        assert self._sym(flags)._scope_str() == "LOCAL"

    def test_scope_str_unknown(self):
        assert self._sym(0)._scope_str() == "0"

    def test_scope_str_free(self):
        flags = _symtable.FREE << _symtable.SCOPE_OFF
        assert self._sym(flags)._scope_str() == "FREE"

    def test_flags_str_yields_names(self):
        flags = _symtable.USE | _symtable.DEF_PARAM
        got = set(Symbol("s", flags)._flags_str())
        assert "USE" in got
        assert "DEF_PARAM" in got

    def test_repr_of_constructed_symbol(self):
        flags = _symtable.LOCAL << _symtable.SCOPE_OFF
        assert repr(self._sym(flags)) == "<symbol 's': LOCAL, >"


class TestFunction:
    def test_get_parameters(self):
        f = make_table("def f(a, b, c=1, *args, **kw): pass").get_children()[0]
        assert set(f.get_parameters()) == {"a", "b", "c", "args", "kw"}

    def test_get_parameters_cached(self):
        f = make_table("def f(a): pass").get_children()[0]
        assert f.get_parameters() is f.get_parameters()

    def test_get_parameters_empty(self):
        f = make_table("def f(): pass").get_children()[0]
        assert f.get_parameters() == ()

    def test_get_locals(self):
        f = make_table("def f():\n    x = 1\n    y = x + 1\n").get_children()[0]
        assert set(f.get_locals()) == {"x", "y"}

    def test_get_locals_cached(self):
        f = make_table("def f():\n    x = 1").get_children()[0]
        assert f.get_locals() is f.get_locals()

    def test_get_globals(self):
        f = make_table("def f():\n    global g\n    g = 1\n    return other").get_children()[0]
        assert set(f.get_globals()) == {"g", "other"}

    def test_get_globals_cached(self):
        f = make_table("def f():\n    return other").get_children()[0]
        assert f.get_globals() is f.get_globals()

    def test_get_globals_empty(self):
        f = make_table("def f():\n    x = 1").get_children()[0]
        assert f.get_globals() == ()

    def test_get_nonlocals(self):
        st = make_table(
            "def o():\n"
            "    x = 1\n"
            "    def i():\n"
            "        nonlocal x\n"
            "        x = 2\n"
        )
        inner = find_child(st.get_children()[0], "i")
        assert inner.get_nonlocals() == ("x",)

    def test_get_nonlocals_empty(self):
        f = make_table("def f(): pass").get_children()[0]
        assert f.get_nonlocals() == ()

    def test_get_frees(self):
        st = make_table(
            "def o():\n"
            "    x = 1\n"
            "    def i():\n"
            "        return x\n"
        )
        inner = find_child(st.get_children()[0], "i")
        assert inner.get_frees() == ("x",)

    def test_get_frees_empty(self):
        f = make_table("def f(): pass").get_children()[0]
        assert f.get_frees() == ()

    def test_all_getters_return_tuples(self):
        f = make_table("def f(a):\n    x = a\n").get_children()[0]
        for value in (f.get_parameters(), f.get_locals(),
                      f.get_globals(), f.get_nonlocals(), f.get_frees()):
            assert isinstance(value, tuple)

    def test_is_optimized_true(self):
        f = make_table("def f(): pass").get_children()[0]
        assert f.is_optimized() is True

    def test_function_type(self):
        f = make_table("def f(): pass").get_children()[0]
        assert f.get_type() == SymbolTableType.FUNCTION

    def test_parameter_scope_and_flags(self):
        f = make_table("def f(a): pass").get_children()[0]
        sym = f.lookup("a")
        assert sym.is_parameter() is True
        assert sym.is_local() is True


class TestClass:
    def test_get_methods(self):
        c = make_table("class C:\n    def m(self): pass\n    def n(self): pass\n").get_children()[0]
        assert set(c.get_methods()) == {"m", "n"}

    def test_get_methods_empty(self):
        c = make_table("class C:\n    x = 1\n").get_children()[0]
        assert c.get_methods() == ()

    def test_get_methods_cached(self):
        c = make_table("class C:\n    def m(self): pass\n").get_children()[0]
        assert c.get_methods() is c.get_methods()

    def test_attributes_not_methods(self):
        c = make_table("class C:\n    x = 1\n    def m(self): pass\n").get_children()[0]
        assert set(c.get_methods()) == {"m"}

    def test_nested_class_not_method(self):
        c = make_table("class C:\n    class Inner: pass\n    def m(self): pass\n").get_children()[0]
        assert set(c.get_methods()) == {"m"}

    def test_method_named_genexpr(self):
        c = make_table("class C:\n    def genexpr(self): pass\n").get_children()[0]
        assert "genexpr" in c.get_methods()

    def test_generator_function_is_method(self):
        c = make_table("class C:\n    def gen(self):\n        yield 1\n").get_children()[0]
        assert "gen" in c.get_methods()

    def test_class_body_genexpr_excluded(self):
        outer = make_table("class C:\n    type genexpr[genexpr] = (x for x in [])\n").get_children()[0]
        c = outer if isinstance(outer, Class) else find_child(outer, "C")
        assert "genexpr" not in c.get_methods()

    def test_get_methods_returns_tuple(self):
        c = make_table("class C:\n    def m(self): pass\n").get_children()[0]
        assert isinstance(c.get_methods(), tuple)

    def test_class_type(self):
        c = make_table("class C: pass").get_children()[0]
        assert c.get_type() == SymbolTableType.CLASS

    def test_class_is_not_optimized(self):
        c = make_table("class C: pass").get_children()[0]
        assert c.is_optimized() is False

    def test_dunder_method(self):
        c = make_table("class C:\n    def __init__(self): pass\n").get_children()[0]
        assert "__init__" in c.get_methods()

    def test_staticmethod_and_classmethod(self):
        c = make_table(
            "class C:\n"
            "    @staticmethod\n"
            "    def s(): pass\n"
            "    @classmethod\n"
            "    def c(cls): pass\n"
        ).get_children()[0]
        assert {"s", "c"}.issubset(set(c.get_methods()))
