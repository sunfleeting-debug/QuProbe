"""Comprehensive, deterministic pytest suite for the stdlib ``symtable`` module.

The suite imports exclusively from the installed ``symtable`` package and never
from ``target_source_readonly``.  It exercises the public helpers, the
``SymbolTable``/``Function``/``Class``/``Symbol`` classes, their branches and
error paths, plus a few behavioural invariants.
"""

import io
import sys

import pytest

import _symtable
import symtable
from symtable import (
    Class,
    Function,
    Symbol,
    SymbolTable,
    SymbolTableType,
)
from symtable import symtable as symtable_func


# ---------------------------------------------------------------------------
# Sample sources
# ---------------------------------------------------------------------------

MODULE_SRC = '''\
import os
from sys import path as sys_path

GLOBAL_VAR = 1
annotated_var: int = 2


def outer(a, b=10, *args, **kwargs):
    local_var = a
    cell_var = b

    def inner():
        nonlocal cell_var
        cell_var += 1
        return local_var + cell_var + a

    return inner


def uses_globals():
    global GLOBAL_VAR
    GLOBAL_VAR = 2
    return implicit_global_name + GLOBAL_VAR


class MyClass:
    class_attr = 1

    def method(self, x):
        return x + self.class_attr

    @staticmethod
    def static_method():
        return 1

    @classmethod
    def class_method(cls):
        return 2

    def generator(self):
        yield self.class_attr

    attr_list = [i for i in range(3)]
    attr_gen = (i for i in range(3))

    class Nested:
        pass


def generic_func[T](value: T) -> T:
    return value


class GenericClass[T]:
    def identity(self, value):
        return value


class Bounded[T: int]:
    value: T


type TypeAlias = int
type GenericAlias[T] = list[T]
'''

EMPTY_CLASS_SRC = "class Empty:\n    x = 1\n"

DUP_NAMESPACE_SRC = """\
if True:
    def dup(): pass
else:
    def dup(): pass
"""


def _lineno(src, needle):
    """1-based line number of the first line containing *needle*."""
    for i, line in enumerate(src.splitlines(), start=1):
        if needle in line:
            return i
    raise AssertionError(f"needle not found: {needle!r}")


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mod():
    return symtable_func(MODULE_SRC, "<rich>", "exec")


def child(table, name):
    matching = [c for c in table.get_children() if c.get_name() == name]
    assert matching, f"no child named {name!r} in {table!r}"
    return matching[0]


class FakeRawTable:
    """Duck-typed stand-in for the object returned by ``_symtable.symtable``.

    ``SymbolTable`` only relies on these attributes, which lets us drive the
    ``get_type`` dispatch table directly (including the otherwise unreachable
    ``TYPE_ANNOTATION`` branch).
    """

    def __init__(self, type_, name="top", lineno=0, nested=False, children=(),
                 symbols=None, id_=1):
        self.type = type_
        self.name = name
        self.lineno = lineno
        self.nested = nested
        self.children = children
        self.symbols = {} if symbols is None else symbols
        self.id = id_


# ---------------------------------------------------------------------------
# Module API surface
# ---------------------------------------------------------------------------

def test_all_exports_are_present():
    assert symtable.__all__ == [
        "symtable",
        "SymbolTableType",
        "SymbolTable",
        "Class",
        "Function",
        "Symbol",
    ]
    for name in symtable.__all__:
        assert hasattr(symtable, name), name


def test_public_classes_are_exported_and_related():
    assert issubclass(Function, SymbolTable)
    assert issubclass(Class, SymbolTable)
    assert SymbolTable.__subclasses__()  # at least the two above exist
    # ``symtable`` is a plain function reached through the factory singleton.
    assert symtable_func.__name__ == "symtable"
    assert type(symtable._newSymbolTable).__name__ == "SymbolTableFactory"


def test_symbol_table_type_is_str_enum():
    assert issubclass(SymbolTableType, str)
    assert SymbolTableType.MODULE == "module"
    assert SymbolTableType.FUNCTION == "function"
    assert SymbolTableType.CLASS == "class"
    assert SymbolTableType.ANNOTATION == "annotation"
    assert SymbolTableType.TYPE_ALIAS == "type alias"
    assert SymbolTableType.TYPE_PARAMETERS == "type parameters"
    assert SymbolTableType.TYPE_VARIABLE == "type variable"


def test_symbol_table_type_lookup_and_value():
    assert SymbolTableType("module") is SymbolTableType.MODULE
    assert SymbolTableType("type alias") is SymbolTableType.TYPE_ALIAS
    assert str(SymbolTableType.CLASS) == "class"
    with pytest.raises(ValueError):
        SymbolTableType("not a real type")


@pytest.mark.parametrize(
    "type_const, expected",
    [
        (_symtable.TYPE_MODULE, SymbolTableType.MODULE),
        (_symtable.TYPE_FUNCTION, SymbolTableType.FUNCTION),
        (_symtable.TYPE_CLASS, SymbolTableType.CLASS),
        (_symtable.TYPE_ANNOTATION, SymbolTableType.ANNOTATION),
        (_symtable.TYPE_TYPE_ALIAS, SymbolTableType.TYPE_ALIAS),
        (_symtable.TYPE_TYPE_PARAMETERS, SymbolTableType.TYPE_PARAMETERS),
        (_symtable.TYPE_TYPE_VARIABLE, SymbolTableType.TYPE_VARIABLE),
    ],
)
def test_get_type_dispatch(type_const, expected):
    table = SymbolTable(FakeRawTable(type_const), "fake.py")
    assert table.get_type() is expected


def test_get_type_rejects_unknown_raw_type():
    table = SymbolTable(FakeRawTable(9999), "fake.py")
    with pytest.raises(AssertionError, match="unexpected type: 9999"):
        table.get_type()


# ---------------------------------------------------------------------------
# The symtable() entry point
# ---------------------------------------------------------------------------

def test_symtable_returns_module_table():
    table = symtable_func("x = 1\n", "example.py", "exec")
    assert isinstance(table, SymbolTable)
    assert not isinstance(table, (Function, Class))
    assert table.get_type() is SymbolTableType.MODULE
    assert table.get_name() == "top"
    assert table.get_lineno() == 0
    assert not table.is_optimized()
    assert not table.is_nested()
    assert not table.has_children()
    assert list(table.get_identifiers()) == ["x"]


def test_symtable_accepts_bytes_source():
    table = symtable_func(b"y = 2\n", "bytes.py", "exec")
    assert list(table.get_identifiers()) == ["y"]
    assert table.lookup("y").is_assigned()


@pytest.mark.parametrize("compile_type", ["exec", "single"])
def test_symtable_accepts_exec_and_single(compile_type):
    table = symtable_func("z = 3\n", "modes.py", compile_type)
    assert table.get_type() is SymbolTableType.MODULE
    assert "z" in table.get_identifiers()


def test_symtable_eval_mode():
    table = symtable_func("1 + 2\n", "eval.py", "eval")
    assert table.get_type() is SymbolTableType.MODULE
    # A bare expression binds no names.
    assert list(table.get_identifiers()) == []


def test_symtable_rejects_bad_compile_type():
    with pytest.raises(ValueError):
        symtable_func("x = 1\n", "bad.py", "not-a-mode")


def test_symtable_raises_syntax_error():
    with pytest.raises(SyntaxError):
        symtable_func("def broken(:\n", "broken.py", "exec")


def test_symtable_records_filename_in_repr():
    table = symtable_func("pass\n", "some/where/file.py", "exec")
    assert "some/where/file.py" in repr(table)
    assert repr(table) == "<SymbolTable for module some/where/file.py>"


# ---------------------------------------------------------------------------
# Factory memoisation and child/lookup identity
# ---------------------------------------------------------------------------

def test_get_children_are_memoised(mod):
    first = mod.get_children()
    second = mod.get_children()
    assert first and len(first) == len(second)
    assert all(a is b for a, b in zip(first, second))


def test_lookup_is_memoised(mod):
    assert mod.lookup("outer") is mod.lookup("outer")


def test_namespace_lookup_matches_get_children_identity(mod):
    ns = mod.lookup("outer").get_namespaces()
    assert len(ns) == 1
    assert ns[0] is child(mod, "outer")


def test_get_symbols_matches_identifiers_order(mod):
    idents = list(mod.get_identifiers())
    symbols = mod.get_symbols()
    assert isinstance(symbols, list)
    assert all(isinstance(s, Symbol) for s in symbols)
    assert [s.get_name() for s in symbols] == idents
    # Same memoised instances as lookup().
    assert all(s is mod.lookup(s.get_name()) for s in symbols)


def test_lookup_missing_name_raises_keyerror(mod):
    with pytest.raises(KeyError):
        mod.lookup("definitely_not_defined")


def test_factory_new_dispatches_on_raw_type():
    factory = type(symtable._newSymbolTable)()
    func_raw = FakeRawTable(_symtable.TYPE_FUNCTION, name="fn")
    class_raw = FakeRawTable(_symtable.TYPE_CLASS, name="Klass")
    module_raw = FakeRawTable(_symtable.TYPE_MODULE, name="top")
    assert isinstance(factory.new(func_raw, "f.py"), Function)
    assert isinstance(factory.new(class_raw, "f.py"), Class)
    cls = factory.new(module_raw, "f.py")
    assert type(cls) is SymbolTable


def test_factory_memoises_by_raw_table_and_filename():
    factory = type(symtable._newSymbolTable)()
    raw = FakeRawTable(_symtable.TYPE_FUNCTION, name="fn")
    first = factory(raw, "f.py")
    assert factory(raw, "f.py") is first
    # A different filename is a different cache key.
    assert factory(raw, "g.py") is not first


def test_function_get_symbols(mod):
    outer = child(mod, "outer")
    names = [s.get_name() for s in outer.get_symbols()]
    assert names == list(outer.get_identifiers())
    assert "a" in names and "inner" in names


# ---------------------------------------------------------------------------
# SymbolTable attributes
# ---------------------------------------------------------------------------

def test_module_table_basics(mod):
    assert mod.get_type() is SymbolTableType.MODULE
    assert mod.get_name() == "top"
    assert mod.get_lineno() == 0
    assert mod.get_id() > 0
    assert mod.is_nested() is False
    assert mod.is_optimized() is False
    assert mod.has_children() is True


def test_table_ids_are_unique(mod):
    ids = [mod.get_id()] + [c.get_id() for c in mod.get_children()]
    assert len(ids) == len(set(ids))


def test_identifiers_view_supports_membership(mod):
    idents = mod.get_identifiers()
    assert "outer" in idents
    assert "missing" not in idents
    assert set(idents) == {s.get_name() for s in mod.get_symbols()}


def test_function_table_lineno_and_nesting(mod):
    outer = child(mod, "outer")
    assert isinstance(outer, Function)
    assert outer.get_type() is SymbolTableType.FUNCTION
    assert outer.get_name() == "outer"
    assert outer.get_lineno() == _lineno(MODULE_SRC, "def outer(")
    assert outer.is_nested() is False
    assert outer.is_optimized() is True
    assert outer.has_children() is True

    inner = child(outer, "inner")
    assert inner.get_name() == "inner"
    assert inner.get_lineno() == _lineno(MODULE_SRC, "def inner(")
    assert inner.is_nested() is True
    assert inner.has_children() is False


def test_class_table_is_not_optimized(mod):
    cls = child(mod, "MyClass")
    assert isinstance(cls, Class)
    assert cls.get_type() is SymbolTableType.CLASS
    assert cls.is_optimized() is False
    assert cls.is_nested() is False
    assert cls.has_children() is True


def test_repr_of_plain_symbol_table():
    raw = FakeRawTable(_symtable.TYPE_MODULE, name="top")
    assert repr(SymbolTable(raw, "f.py")) == "<SymbolTable for module f.py>"
    raw2 = FakeRawTable(_symtable.TYPE_MODULE, name="block")
    assert repr(SymbolTable(raw2, "f.py")) == "<SymbolTable for block in f.py>"


def test_repr_of_subclasses(mod):
    outer = child(mod, "outer")
    assert repr(outer) == "<Function SymbolTable for outer in <rich>>"
    cls = child(mod, "MyClass")
    assert repr(cls) == "<Class SymbolTable for MyClass in <rich>>"


def test_repr_of_nested_subclass():
    cls = child(symtable_func(EMPTY_CLASS_SRC, "<e>", "exec"), "Empty")
    assert repr(cls) == "<Class SymbolTable for Empty in <e>>"


# ---------------------------------------------------------------------------
# Function tables
# ---------------------------------------------------------------------------

def test_function_parameters(mod):
    outer = child(mod, "outer")
    assert outer.get_parameters() == ("a", "b", "args", "kwargs")
    assert all(outer.lookup(p).is_parameter() for p in outer.get_parameters())
    # Parameters are also locals.
    assert set(outer.get_parameters()) <= set(outer.get_locals())


def test_function_locals(mod):
    outer = child(mod, "outer")
    locals_ = outer.get_locals()
    assert isinstance(locals_, tuple)
    assert set(locals_) == {
        "a", "b", "args", "kwargs", "local_var", "cell_var", "inner",
    }
    assert all(outer.lookup(n).is_local() for n in locals_)


def test_function_accessors_are_cached(mod):
    outer = child(mod, "outer")
    assert outer.get_parameters() is outer.get_parameters()
    assert outer.get_locals() is outer.get_locals()
    assert outer.get_globals() is outer.get_globals()
    assert outer.get_nonlocals() is outer.get_nonlocals()
    assert outer.get_frees() is outer.get_frees()


def test_function_frees_and_nonlocals(mod):
    outer = child(mod, "outer")
    inner = child(outer, "inner")
    assert set(inner.get_frees()) == {"cell_var", "local_var", "a"}
    assert all(inner.lookup(n).is_free() for n in inner.get_frees())
    assert inner.get_nonlocals() == ("cell_var",)
    assert inner.lookup("cell_var").is_nonlocal()
    # A free variable is referenced but not assigned in the inner block.
    assert inner.lookup("local_var").is_referenced()
    assert not inner.lookup("local_var").is_assigned()
    # outer itself has no free variables.
    assert outer.get_frees() == ()


def test_function_globals(mod):
    uses_globals = child(mod, "uses_globals")
    assert set(uses_globals.get_globals()) == {
        "GLOBAL_VAR",
        "implicit_global_name",
    }
    assert uses_globals.lookup("GLOBAL_VAR").is_declared_global()
    assert not uses_globals.lookup("implicit_global_name").is_declared_global()
    assert uses_globals.lookup("implicit_global_name").is_global()
    # Explicit globals are declared in the function but not local to it.
    assert uses_globals.lookup("GLOBAL_VAR").is_global()
    assert not uses_globals.lookup("GLOBAL_VAR").is_local()


def test_function_without_parameters():
    table = symtable_func("def f():\n    return 1\n", "<p>", "exec")
    func = child(table, "f")
    assert func.get_parameters() == ()
    assert func.get_locals() == ()


def test_locals_exclude_globals_and_frees(mod):
    uses_globals = child(mod, "uses_globals")
    assert uses_globals.get_locals() == ()
    assert uses_globals.get_frees() == ()
    assert uses_globals.get_nonlocals() == ()
    inner = child(child(mod, "outer"), "inner")
    # Free variables are not locals of the referencing block.
    assert set(inner.get_locals()) == set()
    assert inner.lookup("cell_var").is_free()
    # A parameter is a local but never free.
    assert not child(mod, "outer").lookup("a").is_free()


def test_generator_function_is_function_table(mod):
    cls = child(mod, "MyClass")
    gen = child(cls, "generator")
    assert isinstance(gen, Function)
    assert gen.is_optimized()
    assert gen.get_parameters() == ("self",)


# ---------------------------------------------------------------------------
# Class tables
# ---------------------------------------------------------------------------

def test_class_methods(mod):
    cls = child(mod, "MyClass")
    assert cls.get_methods() == (
        "method",
        "static_method",
        "class_method",
        "generator",
    )


def test_class_methods_exclude_genexpr_and_nested_class(mod):
    cls = child(mod, "MyClass")
    methods = cls.get_methods()
    assert "genexpr" not in methods
    assert "Nested" not in methods
    # The generator expression table really exists as a child.
    assert any(c.get_name() == "genexpr" for c in cls.get_children())
    assert any(c.get_name() == "Nested" for c in cls.get_children())


def test_class_methods_are_cached(mod):
    cls = child(mod, "MyClass")
    assert cls.get_methods() is cls.get_methods()


def test_class_without_methods():
    table = symtable_func(EMPTY_CLASS_SRC, "<e>", "exec")
    cls = child(table, "Empty")
    assert cls.get_methods() == ()


def test_generic_class_methods(mod):
    type_params = child(mod, "GenericClass")
    assert type_params.get_type() is SymbolTableType.TYPE_PARAMETERS
    cls = child(type_params, "GenericClass")
    assert cls.get_type() is SymbolTableType.CLASS
    assert cls.get_methods() == ("identity",)


def test_generic_function_wrapped_in_type_parameters(mod):
    type_params = child(mod, "generic_func")
    assert type_params.get_type() is SymbolTableType.TYPE_PARAMETERS
    func = child(type_params, "generic_func")
    assert func.get_type() is SymbolTableType.FUNCTION
    assert func.get_parameters() == ("value",)
    assert func.is_nested() is True


GENERIC_METHOD_SRC = '''\
class Container:
    def generic[T](self, value: T) -> T:
        return value

    def plain(self):
        return 1
'''


def test_class_with_generic_method():
    table = symtable_func(GENERIC_METHOD_SRC, "<gm>", "exec")
    cls = child(table, "Container")
    # The generic method is hidden behind a type-parameters table but must
    # still be reported as a method of the class.
    assert cls.get_methods() == ("generic", "plain")
    type_params = child(cls, "generic")
    assert type_params.get_type() is SymbolTableType.TYPE_PARAMETERS
    func = child(type_params, "generic")
    assert isinstance(func, Function)
    assert func.get_parameters() == ("self", "value")


def test_non_function_tables_are_not_optimized(mod):
    for name in ("GenericClass", "Bounded", "GenericAlias"):
        assert child(mod, name).is_optimized() is False
    assert child(mod, "TypeAlias").is_optimized() is False


def test_class_table_symbols(mod):
    cls = child(mod, "MyClass")
    names = [s.get_name() for s in cls.get_symbols()]
    assert names == list(cls.get_identifiers())
    assert "class_attr" in names
    assert cls.lookup("class_attr").is_assigned()
    # The class body itself is not an optimized scope, but its methods are.
    assert cls.lookup("method").is_namespace()


# ---------------------------------------------------------------------------
# PEP 695 tables: type parameters / aliases / variables
# ---------------------------------------------------------------------------

def test_type_alias_table(mod):
    alias = child(mod, "TypeAlias")
    assert alias.get_type() is SymbolTableType.TYPE_ALIAS
    assert alias.get_name() == "TypeAlias"
    assert alias.get_lineno() == _lineno(MODULE_SRC, "type TypeAlias")
    assert alias.is_nested() is False


def test_generic_type_alias_table(mod):
    outer = child(mod, "GenericAlias")
    assert outer.get_type() is SymbolTableType.TYPE_PARAMETERS
    inner = child(outer, "GenericAlias")
    assert inner.get_type() is SymbolTableType.TYPE_ALIAS
    assert inner.is_nested() is True


def test_type_variable_table(mod):
    bounded = child(mod, "Bounded")
    assert bounded.get_type() is SymbolTableType.TYPE_PARAMETERS
    type_var = child(bounded, "T")
    assert type_var.get_type() is SymbolTableType.TYPE_VARIABLE
    assert type_var.is_nested() is True


# ---------------------------------------------------------------------------
# Symbol objects
# ---------------------------------------------------------------------------

def test_symbol_basics(mod):
    outer = mod.lookup("outer")
    assert isinstance(outer, Symbol)
    assert outer.get_name() == "outer"
    assert outer.is_assigned()
    assert outer.is_local()
    assert not outer.is_parameter()
    assert not outer.is_imported()
    assert not outer.is_annotated()
    assert outer.is_namespace()
    assert outer.get_namespaces() == [child(mod, "outer")]
    assert outer.get_namespace() is child(mod, "outer")


def test_symbol_repr(mod):
    annotated = mod.lookup("annotated_var")
    assert repr(annotated) == (
        "<symbol 'annotated_var': LOCAL, DEF_LOCAL|DEF_ANNOT>"
    )
    assert annotated.is_annotated()


def test_imported_symbol(mod):
    os_sym = mod.lookup("os")
    assert os_sym.is_imported()
    assert os_sym.is_local()
    # DEF_IMPORT is part of DEF_BOUND, so module-scope imports count as global.
    assert os_sym.is_global()
    assert not os_sym.is_referenced()
    assert not os_sym.is_assigned()
    assert not os_sym.is_namespace()


def test_module_level_global_symbol(mod):
    gvar = mod.lookup("GLOBAL_VAR")
    assert gvar.is_global()
    assert gvar.is_local()  # module scope + DEF_BOUND
    assert gvar.is_assigned()
    assert gvar.is_declared_global()


def test_module_level_referenced_global(mod):
    builtin = mod.lookup("int")
    assert builtin.is_referenced()
    assert builtin.is_global()
    assert not builtin.is_local()
    assert not builtin.is_assigned()
    assert not builtin.is_namespace()


def test_module_scope_symbols_can_be_both_local_and_global(mod):
    both = mod.lookup("MyClass")
    assert both.is_local() and both.is_global()


def test_namespace_getters_for_non_namespace(mod):
    plain = mod.lookup("annotated_var")
    assert not plain.is_namespace()
    assert plain.get_namespaces() == ()
    with pytest.raises(ValueError, match="not bound to any namespaces"):
        plain.get_namespace()


def test_symbol_with_multiple_namespaces():
    table = symtable_func(DUP_NAMESPACE_SRC, "<dup>", "exec")
    dup = table.lookup("dup")
    assert dup.is_namespace()
    assert len(dup.get_namespaces()) == 2
    with pytest.raises(ValueError, match="bound to multiple namespaces"):
        dup.get_namespace()


def test_symbol_direct_construction_scope_and_namespaces():
    local = Symbol("l", _symtable.DEF_LOCAL | (_symtable.LOCAL << _symtable.SCOPE_OFF))
    assert local.is_local() and not local.is_global()
    assert local._scope_str() == "LOCAL"

    cell = Symbol("c", _symtable.CELL << _symtable.SCOPE_OFF)
    assert cell.is_local()

    free = Symbol("f", _symtable.DEF_FREE | (_symtable.FREE << _symtable.SCOPE_OFF))
    assert free.is_free()

    explicit = Symbol("g", _symtable.GLOBAL_EXPLICIT << _symtable.SCOPE_OFF)
    assert explicit.is_global()
    assert explicit.is_declared_global()
    assert not explicit.is_local()

    implicit = Symbol("i", _symtable.GLOBAL_IMPLICIT << _symtable.SCOPE_OFF)
    assert implicit.is_global()
    assert not implicit.is_declared_global()


def test_symbol_default_namespaces_and_unknown_scope():
    symbol = Symbol("n", 0)
    assert symbol.get_namespaces() == ()
    assert symbol._scope_str() == "0"
    assert repr(symbol) == "<symbol 'n': 0, >"
    assert not symbol.is_namespace()


def test_symbol_module_scope_bound_flag():
    # module_scope + DEF_BOUND makes an otherwise unscoped name global *and*
    # local, mirroring how module-level bindings are reported.
    symbol = Symbol("m", _symtable.DEF_LOCAL, module_scope=True)
    assert symbol.is_global()
    assert symbol.is_local()
    unscoped = Symbol("m", _symtable.DEF_LOCAL, module_scope=False)
    assert not unscoped.is_global()
    assert not unscoped.is_local()


def test_symbol_flags_str_order():
    symbol = Symbol(
        "s",
        _symtable.DEF_LOCAL | _symtable.DEF_PARAM | _symtable.USE,
    )
    assert list(symbol._flags_str()) == ["USE", "DEF_LOCAL", "DEF_PARAM"]


def test_symbol_repr_uses_scope_and_flags(mod):
    inner = child(child(mod, "outer"), "inner")
    free = inner.lookup("local_var")
    assert free.is_free()
    assert repr(free) == "<symbol 'local_var': FREE, USE>"


def test_symbol_accepts_positional_namespaces():
    table = symtable_func("x = 1\n", "<n>", "exec")
    symbol = Symbol("x", _symtable.DEF_LOCAL, [table])
    assert symbol.is_namespace()
    assert symbol.get_namespaces() == [table]
    assert symbol.get_namespace() is table


def test_symbol_module_scope_is_keyword_only():
    with pytest.raises(TypeError):
        Symbol("x", 0, (), True)


def test_symbol_is_referenced(mod):
    assert mod.lookup("int").is_referenced()
    assert not mod.lookup("annotated_var").is_referenced()
    outer = child(mod, "outer")
    # ``a`` is both a parameter and read inside the nested function.
    assert outer.lookup("a").is_parameter()
    # ``cell_var`` is written in ``inner`` and read by it too.
    assert outer.lookup("local_var").is_assigned()


def test_scope_name_table_matches_flags():
    assert symtable._scopes_value_to_name[_symtable.FREE] == "FREE"
    assert symtable._scopes_value_to_name[_symtable.LOCAL] == "LOCAL"
    assert symtable._scopes_value_to_name[_symtable.CELL] == "CELL"
    assert symtable._scopes_value_to_name[_symtable.GLOBAL_IMPLICIT] == "GLOBAL_IMPLICIT"
    assert symtable._scopes_value_to_name[_symtable.GLOBAL_EXPLICIT] == "GLOBAL_EXPLICIT"
    assert symtable._flags[0] == ("USE", _symtable.USE)


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------

def test_main_reads_file(tmp_path, capsys):
    path = tmp_path / "sample.py"
    path.write_text("def f(x):\n    return x\n", encoding="utf-8")
    symtable.main([str(path)])
    out = capsys.readouterr().out
    assert "symbol table for module" in out
    assert str(path) in out
    assert "function" in out
    assert "'f'" in out
    assert "def_param" in out


def test_main_reads_stdin(capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("a = 1\n"))
    symtable.main(["-"])
    out = capsys.readouterr().out
    assert "symbol table for module from file '<stdin>'" in out
    assert "'a'" in out


def test_main_defaults_to_stdin(capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("b = 2\n"))
    symtable.main([])
    out = capsys.readouterr().out
    assert "symbol table for module from file '<stdin>'" in out
    assert "'b'" in out


def test_main_handles_multiple_files(tmp_path, capsys):
    first = tmp_path / "one.py"
    second = tmp_path / "two.py"
    first.write_text("one = 1\n", encoding="utf-8")
    second.write_text("two = 2\n", encoding="utf-8")
    symtable.main([str(first), str(second)])
    out = capsys.readouterr().out
    assert out.count("symbol table for module from file") == 2
    assert "'one'" in out and "'two'" in out
    assert out.index("'one'") < out.index("'two'")


def test_main_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        symtable.main([str(tmp_path / "does_not_exist.py")])


# ---------------------------------------------------------------------------
# Cross-cutting invariants
# ---------------------------------------------------------------------------

def test_every_child_table_is_symbol_table_instance(mod):
    def walk(table):
        assert isinstance(table, SymbolTable)
        assert isinstance(table.get_type(), SymbolTableType)
        for nested in table.get_children():
            walk(nested)

    walk(mod)


def test_symbol_flags_are_grouped_by_scope(mod):
    """A symbol's scope resolves to one of the known scope classes."""
    valid = {"FREE", "LOCAL", "GLOBAL_IMPLICIT", "GLOBAL_EXPLICIT", "CELL"}
    observed = set()

    def walk(table):
        for symbol in table.get_symbols():
            scope = symbol._scope_str()
            assert scope in valid, scope
            observed.add(scope)
        for nested in table.get_children():
            walk(nested)

    walk(mod)
    # The rich source exercises several distinct scope classes.
    assert {"LOCAL", "GLOBAL_IMPLICIT", "GLOBAL_EXPLICIT", "CELL", "FREE"} <= observed


def test_identifiers_and_children_names_agree_for_module(mod):
    child_names = {c.get_name() for c in mod.get_children()}
    assert child_names <= set(mod.get_identifiers())
