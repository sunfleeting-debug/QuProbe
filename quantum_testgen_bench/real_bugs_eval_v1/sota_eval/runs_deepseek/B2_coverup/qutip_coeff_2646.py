# === Segment 0 ===
import importlib
import pytest

def _get_parse():
    mod = importlib.import_module('qutip.core.coefficient')
    return mod.parse

def test_parse_basic_constant_and_variable_s0_1():
    parse = _get_parse()
    code = '2.*cos(a*t)'
    args = {'a': 5 + 1j}
    compile_opt = {'accept_int': None, 'accept_float': None}
    new_code, variables, ordered_constants = parse(code, args, compile_opt)
    assert 'self._cte_cpl0' in new_code
    assert 'self._arg_cpl0' in new_code
    assert variables == [('self._arg_cpl0', 'a', 'complex')]
    assert ordered_constants == [('self._cte_cpl0', '2.', 'complex')]

def test_parse_reuses_variable_s0_2():
    parse = _get_parse()
    code = 'a + a'
    args = {'a': 1.5}
    compile_opt = {'accept_int': True, 'accept_float': True}
    new_code, variables, ordered_constants = parse(code, args, compile_opt)
    assert new_code.count('self._arg_dbl0') == 2
    assert variables == [('self._arg_dbl0', 'a', 'double')]
    assert ordered_constants == []

def test_parse_accept_int_none_subscript_s0_3():
    parse = _get_parse()
    code = 'a[b]'
    args = {'a': [1, 2, 3], 'b': 1}
    compile_opt = {'accept_int': None, 'accept_float': None}
    new_code, variables, ordered_constants = parse(code, args, compile_opt)
    assert any((v[2] == 'int' for v in variables))
    assert 'self._arg_int0' in new_code

def test_parse_accept_float_none_compare_s0_4():
    parse = _get_parse()
    code = 'a > 1.5'
    args = {'a': 2.0}
    compile_opt = {'accept_int': None, 'accept_float': None}
    new_code, variables, ordered_constants = parse(code, args, compile_opt)
    assert any((v[2] == 'double' for v in variables))
    assert any((c[2] == 'double' for c in ordered_constants))

def test_parse_accept_int_false_converts_to_double_s0_5():
    parse = _get_parse()
    code = 'a + 1'
    args = {'a': 1}
    compile_opt = {'accept_int': False, 'accept_float': True}
    new_code, variables, ordered_constants = parse(code, args, compile_opt)
    assert variables == [('self._arg_dbl0', 'a', 'double')]
    assert ordered_constants == [('self._cte_dbl0', '1', 'double')]

def test_parse_accept_float_false_converts_to_complex_s0_6():
    parse = _get_parse()
    code = 'a + 1.5'
    args = {'a': 1.5}
    compile_opt = {'accept_int': True, 'accept_float': False}
    new_code, variables, ordered_constants = parse(code, args, compile_opt)
    assert variables == [('self._arg_cpl0', 'a', 'complex')]
    assert ordered_constants == [('self._cte_cpl0', '1.5', 'complex')]

def test_parse_unknown_word_passthrough_s0_7():
    parse = _get_parse()
    code = 'sin(a)'
    args = {'a': 1.0}
    compile_opt = {'accept_int': True, 'accept_float': True}
    new_code, variables, ordered_constants = parse(code, args, compile_opt)
    assert 'sin' in new_code
    assert variables == [('self._arg_dbl0', 'a', 'double')]
    assert ordered_constants == []

def test_parse_multiple_constants_and_variables_s0_8():
    parse = _get_parse()
    code = '2.0 * a + 3.0 * b'
    args = {'a': 1.0, 'b': 2.0}
    compile_opt = {'accept_int': True, 'accept_float': True}
    new_code, variables, ordered_constants = parse(code, args, compile_opt)
    assert len(variables) == 2
    assert len(ordered_constants) == 2
    assert variables[0][1] == 'a'
    assert variables[1][1] == 'b'
    assert ordered_constants[0][1] == '2.0'
    assert ordered_constants[1][1] == '3.0'

# === Segment 1 ===
import importlib
import sys
import pytest

def _get_make_cy_code():
    """Locate make_cy_code whether it lives on the module or is the module."""
    mod = importlib.import_module('qutip.core.coefficient')
    if hasattr(mod, 'make_cy_code'):
        return mod.make_cy_code
    if callable(mod) and getattr(mod, '__name__', '') == 'make_cy_code':
        return mod
    for attr in dir(mod):
        obj = getattr(mod, attr)
        if callable(obj) and getattr(obj, '__name__', '') == 'make_cy_code':
            return obj
    raise AttributeError('make_cy_code not found in qutip.core.coefficient')

def _make_compile_opt():
    return {'extra_import': 'import math'}

def test_make_cy_code_with_constants_and_variables_s1_1():
    """Exercise the constant and variable loops with raw=False."""
    make_cy_code = _get_make_cy_code()
    code = 'a * b + c'
    variables = [('_var_a', 1.0, 'double'), ('_var_b', 2.0, 'double')]
    constants = [('_cte_c', 3.0, 'double')]
    result = make_cy_code(code, variables, constants, raw=False, compile_opt=_make_compile_opt())
    assert isinstance(result, str)
    assert 'double c\n' in result
    assert 'out.c = _cte_c\n' in result
    assert '_cte_c = cte[0]\n' in result
    assert 'str key0\n' in result
    assert 'str key1\n' in result
    assert 'double a\n' in result
    assert 'double b\n' in result
    assert 'out.key0 = self.key0\n' in result
    assert 'out.key1 = self.key1\n' in result
    assert 'out.a = _var_a\n' in result
    assert 'out.b = _var_b\n' in result
    assert 'self.key0 = var[0]\n' in result
    assert 'self.key1 = var[1]\n' in result
    assert '_var_a = args[self.key0]\n' in result
    assert '_var_b = args[self.key1]\n' in result
    assert 'if self.key0 in kwargs:\n' in result
    assert 'if self.key1 in kwargs:\n' in result
    assert 'out.a = kwargs[self.key0]\n' in result
    assert 'out.b = kwargs[self.key1]\n' in result
    assert 'cdef double 1.0 = _var_a' not in result
    assert 'parsed_code = "a * b + c"' in result
    assert 'return a * b + c' in result
    assert 'import math' in result

def test_make_cy_code_with_raw_variables_s1_2():
    """Exercise the raw=True branch of the variable loop."""
    make_cy_code = _get_make_cy_code()
    code = 'a + b'
    variables = [('_var_a', '1.0', 'double'), ('_var_b', '2.0', 'double')]
    constants = []
    result = make_cy_code(code, variables, constants, raw=True, compile_opt=_make_compile_opt())
    assert isinstance(result, str)
    assert "self.key0 = '1.0'\n" in result
    assert "self.key1 = '2.0'\n" in result
    assert 'self.key0 = var[0]' not in result
    assert 'self.key1 = var[1]' not in result
    assert 'cdef double 1.0 = _var_a\n' in result
    assert 'cdef double 2.0 = _var_b\n' in result
    assert 'str key0\n' in result
    assert 'out.key0 = self.key0\n' in result
    assert 'out.a = _var_a\n' in result
    assert '_var_a = args[self.key0]\n' in result
    assert 'if self.key0 in kwargs:\n' in result
    assert 'out.a = kwargs[self.key0]\n' in result
    assert 'return a + b' in result

def test_make_cy_code_empty_variables_and_constants_s1_3():
    """Exercise the loops with no iterations (empty lists)."""
    make_cy_code = _get_make_cy_code()
    code = '1.0'
    result = make_cy_code(code, [], [], raw=False, compile_opt=_make_compile_opt())
    assert isinstance(result, str)
    assert 'parsed_code = "1.0"' in result
    assert 'return 1.0' in result
    assert 'str key0' not in result
    assert 'out.key0' not in result
    assert 'cte[0]' not in result

def test_make_cy_code_mixed_raw_and_constants_s1_4():
    """Exercise raw=True together with constants present."""
    make_cy_code = _get_make_cy_code()
    code = 'a * c'
    variables = [('_var_a', '2.5', 'double')]
    constants = [('_cte_c', 4.0, 'double')]
    result = make_cy_code(code, variables, constants, raw=True, compile_opt=_make_compile_opt())
    assert isinstance(result, str)
    assert 'double c\n' in result
    assert 'out.c = _cte_c\n' in result
    assert '_cte_c = cte[0]\n' in result
    assert "self.key0 = '2.5'\n" in result
    assert 'cdef double 2.5 = _var_a\n' in result
    assert 'return a * c' in result

# === Segment 2 ===
import importlib
import warnings
import pytest

def _get_coeff_module():
    """Return the module that actually defines try_parse.

    ``qutip.core.coefficient`` may be shadowed by the ``coefficient``
    function exported from the package, so resolve the real module.
    """
    mod = importlib.import_module('qutip.core.coefficient')
    if hasattr(mod, 'try_parse'):
        return mod
    from qutip.core import coefficient as maybe_fn
    if hasattr(maybe_fn, 'try_parse'):
        return maybe_fn
    for name in ('qutip.core.coefficient', 'qutip.core._coefficient'):
        try:
            m = importlib.import_module(name)
        except ImportError:
            continue
        if hasattr(m, 'try_parse'):
            return m
    raise ImportError('Could not locate module defining try_parse')
coeff = _get_coeff_module()

def _base_compile_opt(**overrides):
    opt = {'try_parse': True, 'static_types': True, 'extra_import': '', 'accept_int': True, 'accept_float': True}
    opt.update(overrides)
    return opt

def test_try_parse_extra_import_whitespace_falls_through_to_test_parsed_s2_1():
    code = 'a * t'
    args = {'a': 1.0}
    opt = _base_compile_opt(extra_import='   ')
    ncode, variables, constants, fallback = coeff.try_parse(code, args, {}, opt)
    assert fallback is False
    assert ncode != code
    assert len(variables) == 1
    assert variables[0][1] == 'a'

def test_try_parse_extra_import_non_whitespace_short_circuits_s2_2():
    code = 'a * t'
    args = {'a': 1.0}
    opt = _base_compile_opt(extra_import='import numpy')
    ncode, variables, constants, fallback = coeff.try_parse(code, args, {}, opt)
    assert fallback is False
    assert ncode != code
    assert len(variables) == 1

def test_try_parse_failure_warns_and_remaps_variables_s2_3(monkeypatch):
    monkeypatch.setattr(coeff, 'test_parsed', lambda *a, **k: False)
    code = 'a * t'
    args = {'a': 1.0}
    opt = _base_compile_opt(extra_import='')
    with pytest.warns(coeff.StringParsingWarning):
        ncode, variables, constants, fallback = coeff.try_parse(code, args, {}, opt)
    assert fallback is True
    assert constants == []
    assert ncode == code
    assert len(variables) == 1
    name, key, ctype = variables[0]
    assert name.startswith('self.')
    assert key == 'a'
    assert ctype == 'object'

def test_try_parse_failure_multiple_variables_remapped_s2_4(monkeypatch):
    monkeypatch.setattr(coeff, 'test_parsed', lambda *a, **k: False)
    code = 'a * b * t'
    args = {'a': 1.0, 'b': 2.0}
    opt = _base_compile_opt(extra_import='')
    with pytest.warns(coeff.StringParsingWarning):
        ncode, variables, constants, fallback = coeff.try_parse(code, args, {}, opt)
    assert fallback is True
    assert constants == []
    assert ncode == code
    assert len(variables) == 2
    for name, key, ctype in variables:
        assert name.startswith('self.')
        assert ctype == 'object'
    assert {v[1] for v in variables} == {'a', 'b'}

def test_try_parse_static_types_false_branch_s2_5():
    code = 'a * t'
    args = {'a': 1.0}
    opt = _base_compile_opt(static_types=False, extra_import='import numpy')
    ncode, variables, constants, fallback = coeff.try_parse(code, args, {}, opt)
    assert fallback is False
    assert len(variables) == 1
    assert variables[0][2] == 'object'

def test_try_parse_disabled_returns_early_s2_6():
    code = 'a * t'
    args = {'a': 1.0}
    opt = _base_compile_opt(try_parse=False)
    ncode, variables, constants, fallback = coeff.try_parse(code, args, {}, opt)
    assert fallback is True
    assert constants == []
    assert len(variables) == 1
    assert variables[0][1] == 'a'

# === Segment 3 ===
import importlib
import numbers
import numpy as np
import pytest
from qutip.core.coefficient import coefficient

def _coefficient_module():
    return importlib.import_module('qutip.core.coefficient')

def test_coefficient_callable_returns_number_s3_1():

    def f(t, args):
        return 1.0 + 0.0 * t
    op = coefficient(f, args={'a': 1})
    assert isinstance(op(0), numbers.Number)
    assert op(0) == 1.0

def test_coefficient_callable_pythonic_style_s3_2():

    def f(t, w):
        return w * t
    op = coefficient(f, args={'w': 2.0}, function_style='pythonic')
    assert isinstance(op(0.5), numbers.Number)
    assert op(0.5) == pytest.approx(1.0)

def test_coefficient_callable_non_number_raises_s3_3():

    def f(t, args):
        return [1.0, 2.0]
    with pytest.raises(TypeError, match='must return a number'):
        coefficient(f, args={})

def test_coefficient_callable_non_number_raises_no_args_s3_4():

    def f(t, args):
        return 'not a number'
    with pytest.raises(TypeError, match='must return a number'):
        coefficient(f)

def test_coefficient_invalid_base_raises_s3_5():
    with pytest.raises(ValueError, match='coefficient format not understood'):
        coefficient(object())

def test_coefficient_invalid_base_string_raises_s3_6():
    with pytest.raises(Exception, match='Invalid string coefficient'):
        coefficient('not a valid coefficient')

def test_coefficient_invalid_base_list_raises_s3_7():
    with pytest.raises(ValueError, match='coefficient format not understood'):
        coefficient([1.0, 2.0, 3.0])

def test_coefficient_builder_dispatch_uses_kwargs_s3_8(monkeypatch):
    module = _coefficient_module()
    sentinel = object()
    captured = {}

    def fake_builder(base, **kwargs):
        captured['base'] = base
        captured['kwargs'] = kwargs
        return sentinel

    class DummyType:
        pass
    dummy = DummyType()
    monkeypatch.setitem(module.coefficient_builders, DummyType, fake_builder)
    result = coefficient(dummy, tlist=[0.0, 1.0], args={'a': 1}, args_ctypes={'a': 'double'}, order=2, compile_opt={'foo': 'bar'}, function_style='pythonic', boundary_conditions='natural')
    assert result is sentinel
    assert captured['base'] is dummy
    assert captured['kwargs']['tlist'] == [0.0, 1.0]
    assert captured['kwargs']['args'] == {'a': 1}
    assert captured['kwargs']['args_ctypes'] == {'a': 'double'}
    assert captured['kwargs']['order'] == 2
    assert captured['kwargs']['compile_opt'] == {'foo': 'bar'}
    assert captured['kwargs']['function_style'] == 'pythonic'
    assert captured['kwargs']['boundary_conditions'] == 'natural'

def test_coefficient_builder_dispatch_defaults_s3_9(monkeypatch):
    module = _coefficient_module()
    sentinel = object()
    captured = {}

    def fake_builder(base, **kwargs):
        captured['kwargs'] = kwargs
        return sentinel

    class DummyType:
        pass
    dummy = DummyType()
    monkeypatch.setitem(module.coefficient_builders, DummyType, fake_builder)
    result = coefficient(dummy)
    assert result is sentinel
    assert captured['kwargs']['tlist'] is None
    assert captured['kwargs']['args'] == {}
    assert captured['kwargs']['args_ctypes'] == {}
    assert captured['kwargs']['order'] == 3
    assert captured['kwargs']['compile_opt'] is None
    assert captured['kwargs']['function_style'] is None
    assert captured['kwargs']['boundary_conditions'] is None
