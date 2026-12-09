"""Comprehensive, deterministic pytest suite for the installed `symtable` module.

Rules honoured:
* Imports come from the real installed package `symtable` (never from
  ``target_source_readonly``).
* No third-party packages beyond pytest are used.
* No randomness: every source snippet is fixed.
"""

import contextlib
import io
import os
import sys

import pytest

import symtable
from symtable import (
    Symbol,
    SymbolTable,
    SymbolTableType,
    Class,
    Function,
)

# Constants re-exported by the module itself (imported from _symtable there).
USE = symtable.USE
DEF_GLOBAL = symtable.DEF_GLOBAL
DEF_NONLOCAL = symtable.DEF_NONLOCAL
DEF_LOCAL = symtable.DEF_LOCAL
DEF_PARAM = symtable.DEF_PARAM
DEF_IMPORT = symtable.DEF_IMPORT
DEF_BOUND = symtable.DEF_BOUND
DEF_ANNOT = symtable.DEF_ANNOT
SCOPE_OFF = symtable.SCOPE_OFF
SCOPE_MASK = symtable.SCOPE_MASK
FREE = symtable.FREE
LOCAL = symtable.LOCAL
GLOBAL_IMPLICIT = symtable.GLOBAL_IMPLICIT
GLOBAL_EXPLICIT = symtable.GLOBAL_EXPLICIT
CELL = symtable.CELL


def scope(flags):
    """Extract the scope field from a raw flag int (same as the module does)."""
    return (flags >> SCOPE_OFF) & SCOPE_MASK


# --------------------------------------------------------------------------- #
# Shared source snippets (module level, compiled once).
# --------------------------------------------------------------------------- #

MODULE_SRC = (
    "\n"
    "import os as _os\n"
    "from sys import path as _p\n"
    "\n"
    "x = 1\n"
    "y: int = 2\n"
    "\n"
    "def outer(a, b=3, *args, c, **kw):\n"
    "    local_var = a + b\n"
    "    global gg\n"
    "    def inner():\n"
    "        return local_var + a\n"
    "    return inner\n"
    "\n"
    "def uses_nonlocal():\n"
    "    n = 1\n"
    "    def mid():\n"
    "        nonlocal n\n"
    "        n += 1\n"
    "        return n\n"
    "    return mid\n"
    "\n"
    "class Base:\n"
    "    pass\n"
    "\n"
    "class C(Base):\n"
    "    attr = 1\n"
    "    def method(self):\n"
    "        return self.attr\n"
    "    @classmethod\n"
    "    def cm(cls): pass\n"
    "    @staticmethod\n"
    "    def sm(): pass\n"
    "\n"
    "class Gen:\n"
    "    def gen(self):\n"
    "        yield 1\n"
    "    xs = [i for i in range(3)]\n"
    "\n"
    "lambda_free = lambda z: z + outer\n"
)

TYPE_SRC = (
    "type Alias = int\n"
    "class Box[T]:\n"
    "    def get(self) -> T: ...\n"
    "def gen[T](x: T) -> T:\n"
    "    return x\n"
)


def make_table(src=MODULE_SRC, filename="probe.py", mode="exec"):
    return symtable.symtable(src, filename, mode)


def find_child(table, name, cls=None):
    """Return the single child table with ``name`` (optionally of type ``cls``)."""
    matches = [c for c in table.get_children() if c.get_name() == name]
    if cls is not None:
        matches = [c for c in matches if isinstance(c, cls)]
    assert len(matches) == 1, f"expected one child named {name!r}, got {matches!r}"
    return matches[0]


# --------------------------------------------------------------------------- #
# Module surface / exports
# --------------------------------------------------------------------------- #

class TestModuleSurface:
    def test_all_exports(self):
        assert symtable.__all__ == [
            "symtable",
            "SymbolTableType",
            "SymbolTable",
            "Class",
            "Function",
            "Symbol",
        ]

    def test_all_names_exist(self):
        for name in symtable.__all__:
            assert hasattr(symtable, name), name

    def test_docstring_present(self):
        assert isinstance(symtable.__doc__, str)
        assert "symbol table" in symtable.__doc__.lower()

    def test_class_hierarchy(self):
        assert issubclass(Class, SymbolTable)
        assert issubclass(Function, SymbolTable)
        assert issubclass(SymbolTable, object)
        assert not issubclass(Symbol, SymbolTable)

    def test_symtable_returns_symboltable(self):
        st = make_table()
        assert isinstance(st, SymbolTable)
        assert type(st) is SymbolTable  # module tables use the base class

    @pytest.mark.parametrize("mode", ["exec", "eval", "single"])
    def test_compile_modes(self, mode):
        code = "a = 1\n" if mode != "eval" else "a + 1"
        st = symtable.symtable(code, "m.py", mode)
        assert st.get_type() is SymbolTableType.MODULE
        assert "a" in set(st.get_identifiers())

    def test_filename_recorded_in_repr(self):
        st = make_table(filename="unique_name_xyz.py")
        assert "unique_name_xyz.py" in repr(st)

    def test_syntax_error_propagates(self):
        with pytest.raises(SyntaxError) as excinfo:
            symtable.symtable("def (", "bad.py", "exec")
        assert excinfo.value.filename == "bad.py"

    def test_invalid_compile_type(self):
        with pytest.raises(ValueError):
            symtable.symtable("a = 1", "m.py", "not-a-real-mode")

    def test_source_can_be_bytes(self):
        st = symtable.symtable(b"q = 5\n", "m.py", "exec")
        assert "q" in set(st.get_identifiers())


# --------------------------------------------------------------------------- #
# SymbolTableType enumeration
# --------------------------------------------------------------------------- #

class TestSymbolTableType:
    def test_member_values(self):
        assert SymbolTableType.MODULE.value == "module"
        assert SymbolTableType.FUNCTION.value == "function"
        assert SymbolTableType.CLASS.value == "class"
        assert SymbolTableType.ANNOTATION.value == "annotation"
        assert SymbolTableType.TYPE_ALIAS.value == "type alias"
        assert SymbolTableType.TYPE_PARAMETERS.value == "type parameters"
        assert SymbolTableType.TYPE_VARIABLE.value == "type variable"

    def test_is_str_enum(self):
        assert isinstance(SymbolTableType.MODULE, str)
        assert SymbolTableType.MODULE == "module"
        assert str(SymbolTableType.MODULE) == "module"

    def test_complete_membership(self):
        assert {m.value for m in SymbolTableType} == {
            "module",
            "function",
            "class",
            "annotation",
            "type alias",
            "type parameters",
            "type variable",
        }

    def test_lookup_by_value(self):
        assert SymbolTableType("class") is SymbolTableType.CLASS


# --------------------------------------------------------------------------- #
# SymbolTableFactory
# --------------------------------------------------------------------------- #

class TestSymbolTableFactory:
    def test_new_dispatches_by_type(self):
        st = make_table()
        factory = symtable.SymbolTableFactory()
        # module table -> SymbolTable
        assert type(factory.new(st._table, "x")) is SymbolTable
        fn = find_child(st, "outer")
        assert type(factory.new(fn._table, "x")) is Function
        cls = find_child(st, "C")
        assert type(factory.new(cls._table, "x")) is Class

    def test_call_memoizes_same_key(self):
        st = make_table()
        factory = symtable.SymbolTableFactory()
        a = factory(st._table, "f.py")
        b = factory(st._table, "f.py")
        assert a is b

    def test_call_keyed_on_filename(self):
        st = make_table()
        factory = symtable.SymbolTableFactory()
        a = factory(st._table, "f.py")
        b = factory(st._table, "g.py")
        assert a is not b
        assert a.get_name() == b.get_name()

    def test_module_level_singleton_is_factory(self):
        assert isinstance(symtable._newSymbolTable, symtable.SymbolTableFactory)

    def test_symtable_reuses_children_identity(self):
        st = make_table()
        first = st.get_children()
        second = st.get_children()
        assert len(first) == len(second)
        for a, b in zip(first, second):
            assert a is b


# --------------------------------------------------------------------------- #
# SymbolTable
# --------------------------------------------------------------------------- #

class TestSymbolTableBasics:
    def test_module_repr(self):
        st = make_table(filename="m.py")
        assert repr(st) == "<SymbolTable for module m.py>"

    def test_function_repr(self):
        fn = find_child(make_table(), "outer")
        assert repr(fn) == "<Function SymbolTable for outer in probe.py>"

    def test_class_repr(self):
        cls = find_child(make_table(), "C")
        assert repr(cls) == "<Class SymbolTable for C in probe.py>"

    def test_get_name_module_is_top(self):
        assert make_table().get_name() == "top"

    def test_get_type_module(self):
        assert make_table().get_type() is SymbolTableType.MODULE

    def test_get_type_function_and_class(self):
        st = make_table()
        assert find_child(st, "outer").get_type() is SymbolTableType.FUNCTION
        assert find_child(st, "C").get_type() is SymbolTableType.CLASS

    def test_get_id_is_int(self):
        assert isinstance(make_table().get_id(), int)

    def test_get_id_unique_across_tables(self):
        st = make_table()
        ids = [st.get_id()] + [c.get_id() for c in st.get_children()]
        assert len(ids) == len(set(ids))

    def test_get_lineno_module_is_zero(self):
        assert make_table().get_lineno() == 0

    def test_get_lineno_matches_def_line(self):
        st = make_table()
        lines = MODULE_SRC.splitlines()
        expected = lines.index("def outer(a, b=3, *args, c, **kw):") + 1
        assert find_child(st, "outer").get_lineno() == expected

    def test_class_lineno(self):
        st = make_table()
        lines = MODULE_SRC.splitlines()
        expected = lines.index("class C(Base):") + 1
        assert find_child(st, "C").get_lineno() == expected


class TestSymbolTableOptimizedNestedChildren:
    def test_is_optimized(self):
        st = make_table()
        assert st.is_optimized() is False
        assert find_child(st, "outer").is_optimized() is True
        assert find_child(st, "C").is_optimized() is False

    def test_returns_plain_bool(self):
        assert type(make_table().is_optimized()) is bool
        assert type(make_table().is_nested()) is bool
        assert type(make_table().has_children()) is bool

    def test_module_not_nested(self):
        assert make_table().is_nested() is False

    def test_nested_function(self):
        st = make_table()
        outer = find_child(st, "outer")
        inner = find_child(outer, "inner")
        assert inner.is_nested() is True

    def test_has_children(self):
        st = make_table()
        assert st.has_children() is True
        assert find_child(st, "outer").has_children() is True
        assert find_child(st, "Base").has_children() is False

    def test_empty_module_has_no_children(self):
        st = symtable.symtable("", "empty.py", "exec")
        assert st.has_children() is False
        assert st.get_children() == []


class TestSymbolTableIdentifiersAndLookup:
    def test_get_identifiers_returns_keys_view(self):
        st = make_table()
        idents = st.get_identifiers()
        assert not isinstance(idents, list)
        # It is a live view over the underlying table's symbol dict.
        assert set(idents) == set(st._table.symbols.keys())
        assert "outer" in idents
        assert "does_not_exist" not in idents

    def test_get_identifiers_matches_symbols(self):
        st = make_table()
        expected = {
            "_os", "_p", "x", "y", "int", "outer", "gg", "uses_nonlocal",
            "Base", "C", "Gen", "lambda_free",
        }
        assert set(st.get_identifiers()) == expected

    def test_lookup_returns_symbol(self):
        st = make_table()
        sym = st.lookup("x")
        assert isinstance(sym, Symbol)
        assert sym.get_name() == "x"

    def test_lookup_missing_raises_keyerror(self):
        st = make_table()
        with pytest.raises(KeyError):
            st.lookup("__definitely_not_here__")

    def test_lookup_is_cached(self):
        st = make_table()
        assert st.lookup("x") is st.lookup("x")

    def test_get_symbols_matches_identifiers(self):
        st = make_table()
        symbols = st.get_symbols()
        assert isinstance(symbols, list)
        assert all(isinstance(s, Symbol) for s in symbols)
        assert [s.get_name() for s in symbols] == list(st.get_identifiers())

    def test_get_children_types(self):
        st = make_table()
        children = st.get_children()
        assert isinstance(children, list)
        by_name = {c.get_name(): c for c in children}
        assert isinstance(by_name["outer"], Function)
        assert isinstance(by_name["C"], Class)
        assert isinstance(by_name["lambda"], Function)


# --------------------------------------------------------------------------- #
# Function table specifics
# --------------------------------------------------------------------------- #

class TestFunctionTable:
    def test_get_parameters(self):
        outer = find_child(make_table(), "outer")
        params = outer.get_parameters()
        assert isinstance(params, tuple)
        assert set(params) == {"a", "b", "args", "c", "kw"}

    def test_get_locals(self):
        outer = find_child(make_table(), "outer")
        locals_ = outer.get_locals()
        assert isinstance(locals_, tuple)
        assert {"a", "b", "args", "c", "kw", "local_var", "inner"} <= set(locals_)

    def test_get_globals_includes_declared_global(self):
        outer = find_child(make_table(), "outer")
        assert "gg" in outer.get_globals()

    def test_get_globals_empty_when_none(self):
        fn = symtable.symtable("def f():\n    return 1\n", "m.py", "exec")
        table = find_child(fn, "f")
        assert table.get_globals() == ()

    def test_get_nonlocals(self):
        st = make_table()
        mid = find_child(find_child(st, "uses_nonlocal"), "mid")
        assert mid.get_nonlocals() == ("n",)

    def test_get_frees(self):
        st = make_table()
        inner = find_child(find_child(st, "outer"), "inner")
        frees = inner.get_frees()
        assert isinstance(frees, tuple)
        assert {"local_var", "a"} <= set(frees)

    def test_function_results_are_cached(self):
        outer = find_child(make_table(), "outer")
        assert outer.get_parameters() is outer.get_parameters()
        assert outer.get_locals() is outer.get_locals()
        assert outer.get_globals() is outer.get_globals()

    def test_lambda_is_function_table(self):
        st = make_table()
        lam = find_child(st, "lambda")
        assert isinstance(lam, Function)
        assert lam.get_parameters() == ("z",)
        assert "outer" in lam.get_frees() or "outer" in lam.get_globals()


# --------------------------------------------------------------------------- #
# Class table specifics
# --------------------------------------------------------------------------- #

class TestClassTable:
    def test_get_methods(self):
        cls = find_child(make_table(), "C")
        methods = cls.get_methods()
        assert isinstance(methods, tuple)
        assert set(methods) == {"method", "cm", "sm"}

    def test_get_methods_cached(self):
        cls = find_child(make_table(), "C")
        assert cls.get_methods() is cls.get_methods()

    def test_class_without_methods(self):
        cls = find_child(make_table(), "Base")
        assert cls.get_methods() == ()

    def test_generator_expression_not_counted_as_method(self):
        # `xs = [i for i in range(3)]` introduces a hidden `genexpr` block that
        # must not be reported as a method; only `gen` (a real method) remains.
        cls = find_child(make_table(), "Gen")
        assert cls.get_methods() == ("gen",)


# --------------------------------------------------------------------------- #
# Symbol
# --------------------------------------------------------------------------- #

class TestSymbolFromTables:
    def test_get_name(self):
        st = make_table()
        assert st.lookup("x").get_name() == "x"

    def test_is_referenced(self):
        st = make_table()
        # `int` is used in an annotation, `outer` is referenced by the lambda.
        assert st.lookup("int").is_referenced() is True
        assert st.lookup("lambda_free").is_referenced() is False

    def test_is_imported(self):
        st = make_table()
        assert st.lookup("_os").is_imported() is True
        assert st.lookup("_p").is_imported() is True
        assert st.lookup("x").is_imported() is False

    def test_is_assigned(self):
        st = make_table()
        assert st.lookup("x").is_assigned() is True
        # Pure import symbol: DEF_IMPORT without DEF_LOCAL.
        assert st.lookup("_os").is_assigned() is False

    def test_is_annotated(self):
        st = make_table()
        assert st.lookup("y").is_annotated() is True
        assert st.lookup("x").is_annotated() is False

    def test_is_parameter(self):
        st = make_table()
        a = find_child(st, "outer").lookup("a")
        assert a.is_parameter() is True
        assert find_child(st, "outer").lookup("local_var").is_parameter() is False

    def test_is_global_implicit(self):
        st = make_table()
        # `int` is a builtin referenced in the module scope -> implicit global.
        assert st.lookup("int").is_global() is True
        assert st.lookup("int").is_declared_global() is False

    def test_is_declared_global(self):
        outer = find_child(make_table(), "outer")
        gg = outer.lookup("gg")
        assert gg.is_declared_global() is True
        assert gg.is_global() is True

    def test_is_local(self):
        st = make_table()
        assert st.lookup("x").is_local() is True

    def test_is_nonlocal(self):
        st = make_table()
        mid = find_child(find_child(st, "uses_nonlocal"), "mid")
        assert mid.lookup("n").is_nonlocal() is True
        assert mid.lookup("n").is_local() is False

    def test_is_free(self):
        st = make_table()
        inner = find_child(find_child(st, "outer"), "inner")
        sym = inner.lookup("local_var")
        assert sym.is_free() is True
        assert sym.is_global() is False

    def test_is_namespace_and_get_namespaces(self):
        st = make_table()
        outer = st.lookup("outer")
        assert outer.is_namespace() is True
        ns = outer.get_namespaces()
        assert isinstance(ns, (list, tuple)) and len(ns) == 1
        assert isinstance(ns[0], SymbolTable)
        assert ns[0].get_name() == "outer"
        assert st.lookup("x").is_namespace() is False
        assert st.lookup("x").get_namespaces() == ()

    def test_get_namespace_single(self):
        st = make_table()
        ns = st.lookup("C").get_namespace()
        assert isinstance(ns, Class)
        assert ns.get_name() == "C"

    def test_get_namespace_multiple_raises(self):
        src = "def dupfn():\n    pass\ndupfn = 1\nclass dupfn:\n    pass\n"
        st = symtable.symtable(src, "m.py", "exec")
        sym = st.lookup("dupfn")
        assert len(sym.get_namespaces()) == 2
        with pytest.raises(ValueError, match="multiple namespaces"):
            sym.get_namespace()

    def test_get_namespace_none_raises(self):
        st = make_table()
        with pytest.raises(ValueError, match="not bound to any namespaces"):
            st.lookup("x").get_namespace()

    def test_repr_format(self):
        st = make_table()
        assert repr(st.lookup("x")) == "<symbol 'x': LOCAL, DEF_LOCAL>"
        # Declared global
        gg = find_child(st, "outer").lookup("gg")
        assert repr(gg) == "<symbol 'gg': GLOBAL_EXPLICIT, DEF_GLOBAL>"

    def test_repr_import_symbol(self):
        st = make_table()
        assert repr(st.lookup("_os")) == "<symbol '_os': LOCAL, DEF_IMPORT>"


class TestSymbolDirectConstruction:
    def test_basic_construction(self):
        sym = Symbol("nm", USE)
        assert sym.get_name() == "nm"
        assert sym.is_referenced() is True
        assert sym.get_namespaces() == ()
        assert sym.is_namespace() is False

    def test_namespaces_default_none_becomes_tuple(self):
        sym = Symbol("nm", 0, namespaces=None)
        assert sym.get_namespaces() == ()
        assert isinstance(sym.get_namespaces(), tuple)

    def test_namespaces_provided(self):
        marker = object()
        sym = Symbol("nm", USE, namespaces=[marker])
        assert sym.get_namespace() is marker

    def test_namespaces_accepts_tuple(self):
        sym = Symbol("nm", USE, namespaces=("a",))
        assert sym.get_namespaces() == ("a",)

    def test_get_namespace_zero_raises(self):
        with pytest.raises(ValueError, match="not bound to any namespaces"):
            Symbol("nm", 0).get_namespace()

    def test_get_namespace_two_raises(self):
        with pytest.raises(ValueError, match="multiple namespaces"):
            Symbol("nm", 0, namespaces=["a", "b"]).get_namespace()

    def test_is_parameter_flag(self):
        assert Symbol("p", DEF_PARAM).is_parameter() is True
        assert Symbol("p", 0).is_parameter() is False

    def test_is_nonlocal_flag(self):
        assert Symbol("p", DEF_NONLOCAL).is_nonlocal() is True
        assert Symbol("p", DEF_LOCAL).is_nonlocal() is False

    def test_is_annotated_flag(self):
        assert Symbol("p", DEF_ANNOT).is_annotated() is True
        assert Symbol("p", 0).is_annotated() is False

    def test_is_imported_flag(self):
        assert Symbol("p", DEF_IMPORT).is_imported() is True
        assert Symbol("p", 0).is_imported() is False

    def test_is_referenced_flag(self):
        assert Symbol("p", USE).is_referenced() is True
        assert Symbol("p", 0).is_referenced() is False

    def test_is_declared_global_scope(self):
        flags = (GLOBAL_EXPLICIT << SCOPE_OFF) | DEF_GLOBAL
        sym = Symbol("g", flags)
        assert sym.is_declared_global() is True
        assert sym.is_global() is True

    @pytest.mark.parametrize("sc", [GLOBAL_IMPLICIT, GLOBAL_EXPLICIT])
    def test_is_global_for_global_scopes(self, sc):
        assert Symbol("g", sc << SCOPE_OFF).is_global() is True

    @pytest.mark.parametrize("sc", [LOCAL, CELL])
    def test_is_local_for_local_scopes(self, sc):
        assert Symbol("l", sc << SCOPE_OFF).is_local() is True

    def test_is_free_scope(self):
        assert Symbol("f", FREE << SCOPE_OFF).is_free() is True
        assert Symbol("f", LOCAL << SCOPE_OFF).is_free() is False

    def test_module_scope_local_and_global(self):
        flags = DEF_BOUND | (LOCAL << SCOPE_OFF)
        sym = Symbol("m", flags, module_scope=True)
        assert sym.is_local() is True
        assert sym.is_global() is True

    def test_non_module_scope_bound_is_local_only(self):
        flags = DEF_BOUND | (LOCAL << SCOPE_OFF)
        sym = Symbol("m", flags, module_scope=False)
        assert sym.is_local() is True
        assert sym.is_global() is False

    def test_module_scope_requires_bound_flag(self):
        # module_scope alone (without DEF_BOUND) must not make it local/global.
        sym = Symbol("m", LOCAL << SCOPE_OFF, module_scope=True)
        assert sym.is_local() is True  # via LOCAL scope
        sym2 = Symbol("m", GLOBAL_IMPLICIT << SCOPE_OFF, module_scope=True)
        assert sym2.is_global() is True

    def test_is_assigned_flag(self):
        assert Symbol("a", DEF_LOCAL).is_assigned() is True
        assert Symbol("a", 0).is_assigned() is False

    def test_scope_str_known(self):
        assert Symbol("s", LOCAL << SCOPE_OFF)._scope_str() == "LOCAL"
        assert Symbol("s", GLOBAL_IMPLICIT << SCOPE_OFF)._scope_str() == "GLOBAL_IMPLICIT"
        assert Symbol("s", CELL << SCOPE_OFF)._scope_str() == "CELL"

    def test_scope_str_unknown(self):
        # A scope value outside the known table stringifies numerically.
        unknown = 9
        sym = Symbol("s", unknown << SCOPE_OFF)
        assert sym._scope_str() == str(unknown)

    def test_flags_str(self):
        sym = Symbol("s", USE | DEF_LOCAL)
        got = set(sym._flags_str())
        assert "USE" in got and "DEF_LOCAL" in got

    def test_repr_and_flags_consistency(self):
        sym = Symbol("q", (LOCAL << SCOPE_OFF) | USE | DEF_ANNOT)
        assert repr(sym) == "<symbol 'q': LOCAL, USE|DEF_ANNOT>"


# --------------------------------------------------------------------------- #
# ANNOTATION / TYPE_* tables (3.12+)
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(sys.version_info < (3, 12), reason="requires PEP 695 support")
class TestAdvancedScopes:
    def test_type_alias_table(self):
        st = symtable.symtable(TYPE_SRC, "t.py", "exec")
        alias = find_child(st, "Alias")
        assert alias.get_type() is SymbolTableType.TYPE_ALIAS

    def test_type_parameters_table(self):
        st = symtable.symtable(TYPE_SRC, "t.py", "exec")
        box = find_child(st, "Box")
        assert box.get_type() is SymbolTableType.TYPE_PARAMETERS
        # The annotation scope contains a nested class of the same name.
        inner = box.get_children()
        assert len(inner) == 1
        assert inner[0].get_type() is SymbolTableType.CLASS
        assert inner[0].get_name() == "Box"

    def test_generic_function_type_parameters(self):
        st = symtable.symtable(TYPE_SRC, "t.py", "exec")
        gen = find_child(st, "gen")
        assert gen.get_type() is SymbolTableType.TYPE_PARAMETERS
        sub = gen.get_children()
        assert len(sub) == 1
        assert sub[0].get_type() is SymbolTableType.FUNCTION
        assert sub[0].get_name() == "gen"

    def test_annotation_scope_roundtrip(self):
        src = "def f(x: int) -> int:\n    return x\n"
        st = symtable.symtable(src, "t.py", "exec")
        # No annotation scope for simple (non-generic) annotations.
        assert find_child(st, "f").get_type() is SymbolTableType.FUNCTION


# --------------------------------------------------------------------------- #
# main()
# --------------------------------------------------------------------------- #

class TestMain:
    def test_main_with_file(self, tmp_path):
        path = tmp_path / "sample_for_main.py"
        path.write_text("def f():\n    return 1\n", encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            symtable.main([str(path)])
        text = out.getvalue()
        assert "symbol table for module from file" in text
        assert "symbol table for function 'f':" in text
        assert "local symbol 'f': def_local" in text

    def test_main_from_stdin_dash(self):
        out = io.StringIO()
        saved = sys.stdin
        sys.stdin = io.StringIO("z = 1\n")
        try:
            with contextlib.redirect_stdout(out):
                symtable.main(["-"])
        finally:
            sys.stdin = saved
        text = out.getvalue()
        assert "from file '<stdin>'" in text
        assert "symbol 'z'" in text

    def test_main_defaults_to_stdin(self):
        out = io.StringIO()
        saved = sys.stdin
        sys.stdin = io.StringIO("w = 1\n")
        try:
            with contextlib.redirect_stdout(out):
                symtable.main([])
        finally:
            sys.stdin = saved
        assert "symbol 'w'" in out.getvalue()

    def test_main_multiple_files(self, tmp_path):
        p1 = tmp_path / "a.py"
        p2 = tmp_path / "b.py"
        p1.write_text("alpha = 1\n", encoding="utf-8")
        p2.write_text("beta = 2\n", encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            symtable.main([str(p1), str(p2)])
        text = out.getvalue()
        assert "symbol 'alpha'" in text
        assert "symbol 'beta'" in text


# --------------------------------------------------------------------------- #
# End-to-end invariants
# --------------------------------------------------------------------------- #

class TestInvariants:
    def test_symbols_flag_are_ints(self):
        st = make_table()
        for ident in st.get_identifiers():
            assert isinstance(st._table.symbols[ident], int)

    def test_every_identifier_resolves_to_symbol(self):
        st = make_table()
        for ident in st.get_identifiers():
            assert isinstance(st.lookup(ident), Symbol)

    def test_get_symbols_order_is_identifier_order(self):
        st = make_table()
        assert [s.get_name() for s in st.get_symbols()] == list(st.get_identifiers())

    def test_local_symbols_consistent_with_scope(self):
        outer = find_child(make_table(), "outer")
        for name in outer.get_locals():
            assert scope(outer._table.symbols[name]) in (LOCAL, CELL)

    def test_parameters_are_local(self):
        outer = find_child(make_table(), "outer")
        locals_names = set(outer.get_locals())
        for p in outer.get_parameters():
            assert p in locals_names

    def test_deep_nesting_ids_distinct(self):
        src = (
            "def a():\n"
            "    def b():\n"
            "        def c():\n"
            "            return 1\n"
            "        return c\n"
            "    return b\n"
        )
        st = symtable.symtable(src, "n.py", "exec")
        seen = set()

        def walk(t):
            seen.add(t.get_id())
            for ch in t.get_children():
                walk(ch)

        walk(st)
        assert len(seen) == 4  # module + a + b + c


# --------------------------------------------------------------------------- #
# get_type() branch coverage via a lightweight raw-table stub
# --------------------------------------------------------------------------- #

class _StubRawTable:
    """Minimal stand-in for a ``_symtable`` table used to hit get_type() branches."""

    def __init__(self, type_, name="stub"):
        self.type = type_
        self.name = name


class TestGetTypeMapping:
    @pytest.mark.parametrize("raw_type, expected", [
        (symtable._symtable.TYPE_MODULE, SymbolTableType.MODULE),
        (symtable._symtable.TYPE_FUNCTION, SymbolTableType.FUNCTION),
        (symtable._symtable.TYPE_CLASS, SymbolTableType.CLASS),
        (symtable._symtable.TYPE_ANNOTATION, SymbolTableType.ANNOTATION),
        (symtable._symtable.TYPE_TYPE_ALIAS, SymbolTableType.TYPE_ALIAS),
        (symtable._symtable.TYPE_TYPE_PARAMETERS, SymbolTableType.TYPE_PARAMETERS),
        (symtable._symtable.TYPE_TYPE_VARIABLE, SymbolTableType.TYPE_VARIABLE),
    ])
    def test_get_type_branch(self, raw_type, expected):
        table = SymbolTable(_StubRawTable(raw_type), "stub.py")
        assert table.get_type() is expected

    def test_get_type_unknown_raises_assertion(self):
        table = SymbolTable(_StubRawTable(9999), "stub.py")
        with pytest.raises(AssertionError):
            table.get_type()

    @pytest.mark.parametrize("raw_type", [
        symtable._symtable.TYPE_MODULE,
        symtable._symtable.TYPE_CLASS,
        symtable._symtable.TYPE_ANNOTATION,
        symtable._symtable.TYPE_TYPE_ALIAS,
        symtable._symtable.TYPE_TYPE_PARAMETERS,
        symtable._symtable.TYPE_TYPE_VARIABLE,
    ])
    def test_is_optimized_false_for_non_functions(self, raw_type):
        table = SymbolTable(_StubRawTable(raw_type), "stub.py")
        assert table.is_optimized() is False

    def test_is_optimized_true_only_for_function(self):
        table = SymbolTable(_StubRawTable(symtable._symtable.TYPE_FUNCTION), "s.py")
        assert table.is_optimized() is True


# --------------------------------------------------------------------------- #
# get_methods() branch coverage (generics / nested namespaces)
# --------------------------------------------------------------------------- #

class TestClassMethodsBranches:
    def test_nested_class_is_not_a_method(self):
        src = "class Outer:\n    class Inner:\n        pass\n    def m(self): pass\n"
        st = symtable.symtable(src, "m.py", "exec")
        assert st.lookup("Outer").get_namespace().get_methods() == ("m",)

    def test_generic_method_in_generic_class(self):
        # Exercises the TYPE_TYPE_PARAMETERS branch of Class.get_methods().
        src = (
            "class C[T]:\n"
            "    def m[U](self, x: U) -> T: ...\n"
            "    def plain(self): ...\n"
        )
        st = symtable.symtable(src, "m.py", "exec")
        type_params = st.lookup("C").get_namespace()
        assert type_params.get_type() is SymbolTableType.TYPE_PARAMETERS
        cls = type_params.get_children()[0]
        assert cls.get_type() is SymbolTableType.CLASS
        assert set(cls.get_methods()) == {"m", "plain"}

    def test_real_generator_method_is_counted(self):
        src = "class G:\n    def gen(self):\n        yield 1\n"
        st = symtable.symtable(src, "m.py", "exec")
        assert st.lookup("G").get_namespace().get_methods() == ("gen",)


# --------------------------------------------------------------------------- #
# TYPE_VARIABLE / nested generic scopes (3.12+)
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(sys.version_info < (3, 12), reason="requires PEP 695 support")
class TestTypeVariableScopes:
    def test_bounded_type_variable_table(self):
        src = "class C[T: int]:\n    pass\n"
        st = symtable.symtable(src, "t.py", "exec")
        type_params = st.lookup("C").get_namespace()
        assert type_params.get_type() is SymbolTableType.TYPE_PARAMETERS
        children = {c.get_type(): c for c in type_params.get_children()}
        assert SymbolTableType.TYPE_VARIABLE in children
        assert children[SymbolTableType.TYPE_VARIABLE].get_name() == "T"
        assert children[SymbolTableType.CLASS].get_name() == "C"

    def test_type_alias_nested_in_type_parameters(self):
        # A *parameterised* type alias introduces a type-parameters scope
        # whose child is the alias itself.
        src = "type Alias[X] = list[X]\n"
        st = symtable.symtable(src, "t.py", "exec")
        type_params = st.lookup("Alias").get_namespace()
        assert type_params.get_type() is SymbolTableType.TYPE_PARAMETERS
        alias_tables = [c for c in type_params.get_children()
                        if c.get_type() is SymbolTableType.TYPE_ALIAS]
        assert len(alias_tables) == 1
        assert alias_tables[0].get_name() == "Alias"
        # A plain (unparameterised) alias is a direct TYPE_ALIAS table.
        st2 = symtable.symtable(TYPE_SRC, "t.py", "exec")
        assert find_child(st2, "Alias").get_type() is SymbolTableType.TYPE_ALIAS

    def test_lookup_prefers_type_parameters_scope(self):
        st = symtable.symtable(TYPE_SRC, "t.py", "exec")
        # The name bound at module level is the type-parameters scope, whose
        # child carries the actual class.
        ns = st.lookup("Box").get_namespace()
        assert ns.get_type() is SymbolTableType.TYPE_PARAMETERS
        assert ns.get_children()[0].get_type() is SymbolTableType.CLASS


# --------------------------------------------------------------------------- #
# Nested namespaces and repr
# --------------------------------------------------------------------------- #

class TestNestedNamespaces:
    def test_nested_class_in_function(self):
        src = "def f():\n    class Inner:\n        pass\n    return Inner\n"
        st = symtable.symtable(src, "n.py", "exec")
        inner = st.lookup("f").get_namespace().lookup("Inner").get_namespace()
        assert isinstance(inner, Class)
        assert inner.is_nested() is True
        assert repr(inner) == "<Class SymbolTable for Inner in n.py>"

    def test_nested_function_repr(self):
        st = make_table()
        inner = find_child(find_child(st, "outer"), "inner")
        assert isinstance(inner, Function)
        assert repr(inner) == "<Function SymbolTable for inner in probe.py>"

    def test_child_lookup_missing_raises_keyerror(self):
        st = make_table()
        outer = find_child(st, "outer")
        with pytest.raises(KeyError):
            outer.lookup("Base")  # Base is a module-level name

    def test_get_symbols_empty_module(self):
        st = symtable.symtable("", "e.py", "exec")
        assert st.get_symbols() == []
        assert list(st.get_identifiers()) == []

    def test_simple_function_has_no_frees(self):
        st = symtable.symtable("def f(a):\n    return a + 1\n", "s.py", "exec")
        assert find_child(st, "f").get_frees() == ()


# --------------------------------------------------------------------------- #
# Additional edge cases
# --------------------------------------------------------------------------- #

class TestExtraEdgeCases:
    def test_symbol_zero_flags(self):
        sym = Symbol("x", 0)
        assert repr(sym) == "<symbol 'x': 0, >"
        assert list(sym._flags_str()) == []
        assert sym._scope_str() == "0"
        assert sym.is_referenced() is False
        assert sym.is_assigned() is False

    def test_symtabletype_is_str_enum(self):
        import enum
        assert issubclass(SymbolTableType, enum.StrEnum)
        assert issubclass(SymbolTableType, str)

    def test_spurious_flags_do_not_leak_between_symbols(self):
        a = Symbol("a", USE)
        b = Symbol("b", 0)
        assert a.is_referenced() is True
        assert b.is_referenced() is False
        assert a.get_namespaces() == ()

    def test_no_arg_function_parameters_empty(self):
        st = symtable.symtable("def f():\n    return 1\n", "m.py", "exec")
        fn = find_child(st, "f")
        assert fn.get_parameters() == ()
        assert fn.get_locals() == ()

    def test_locals_exclude_globals_and_frees(self):
        st = make_table()
        outer = find_child(st, "outer")
        locals_names = set(outer.get_locals())
        assert set(outer.get_globals()).isdisjoint(locals_names)
        assert set(outer.get_frees()).isdisjoint(locals_names)

    def test_main_marks_nested_functions(self, tmp_path):
        p = tmp_path / "nested_for_main.py"
        p.write_text("def f():\n    def g():\n        pass\n", encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            symtable.main([str(p)])
        text = out.getvalue()
        assert "nested function 'g'" in text

    def test_symbol_get_name_roundtrip_for_all(self):
        st = make_table()
        for ident in st.get_identifiers():
            assert st.lookup(ident).get_name() == ident
