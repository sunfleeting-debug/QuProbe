# === Segment 0 ===
import numpy as np
import pytest
import scipy.interpolate
import numbers
from qutip.core.coefficient import coefficient, norm, conj, const, Coefficient, InterCoefficient, FunctionCoefficient, StrFunctionCoefficient, ConjCoefficient, NormCoefficient, ConstantCoefficient, CompilationOptions, StringParsingWarning, coefficient_builders, _return, proj, str_env, fromstr, typeCodes, compileType, find_type_from_str, fix_type, extract_constant, extract_cte_pattern, space_parts, parse, use_hinted_type, try_parse, clean_compiled_coefficient
from qutip.core.coefficient import test_parsed as _test_parsed

def _make_compile_opt(**overrides):
    """Build a plain dict-like compile options object for parse tests."""
    opt = {'use_cython': False, 'try_parse': True, 'static_types': True, 'accept_int': None, 'accept_float': None, 'recompile': False, 'compiler_flags': '', 'link_flags': '', 'extra_import': '', 'clean_on_error': True, 'build_dir': None}
    opt.update(overrides)
    return opt

def test_coefficient_from_number_returns_constant_s0_1():
    c = coefficient(3.5)
    assert isinstance(c, ConstantCoefficient)
    assert c(0.0) == pytest.approx(3.5)
    assert c(10.0) == pytest.approx(3.5)

def test_coefficient_from_complex_number_s0_2():
    c = coefficient(2 + 3j)
    assert isinstance(c, ConstantCoefficient)
    assert c(0.0) == pytest.approx(2 + 3j)

def test_coefficient_from_int_s0_3():
    c = coefficient(7)
    assert isinstance(c, ConstantCoefficient)
    assert c(0.0) == pytest.approx(7.0)

def test_coefficient_from_ndarray_interpolates_s0_4():
    tlist = np.linspace(0, 1, 6)
    values = np.array([0.0, 1.0, 4.0, 9.0, 16.0, 25.0])
    c = coefficient(values, tlist=tlist)
    assert isinstance(c, InterCoefficient)
    for t, v in zip(tlist, values):
        assert c(t) == pytest.approx(v, abs=1e-09)

def test_coefficient_from_ndarray_complex_values_s0_5():
    tlist = np.linspace(0, 1, 5)
    values = np.exp(1j * tlist)
    c = coefficient(values, tlist=tlist)
    assert isinstance(c, InterCoefficient)
    for t, v in zip(tlist, values):
        assert c(t) == pytest.approx(v, abs=1e-09)

def test_coefficient_from_ppoly_s0_6():
    tlist = np.linspace(0, 1, 5)
    values = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    ppoly = scipy.interpolate.PPoly.from_spline(scipy.interpolate.splrep(tlist, values, k=3))
    c = coefficient(ppoly)
    assert isinstance(c, InterCoefficient)
    for t, v in zip(tlist, values):
        assert c(t) == pytest.approx(v, abs=1e-06)

def test_coefficient_from_bspline_s0_7():
    tlist = np.linspace(0, 1, 6)
    values = np.sin(tlist)
    bspl = scipy.interpolate.make_interp_spline(tlist, values, k=3)
    c = coefficient(bspl)
    assert isinstance(c, InterCoefficient)
    for t, v in zip(tlist, values):
        assert c(t) == pytest.approx(v, abs=1e-06)

def test_coefficient_from_callable_s0_8():

    def f(t, a):
        return a * t
    c = coefficient(f, args={'a': 2.0})
    assert isinstance(c, FunctionCoefficient)
    assert c(3.0) == pytest.approx(6.0)

def test_coefficient_from_callable_without_args_s0_9():

    def f(t):
        return t ** 2
    c = coefficient(f)
    assert isinstance(c, FunctionCoefficient)
    assert c(4.0) == pytest.approx(16.0)

def test_coefficient_from_callable_bad_return_raises_s0_10():

    def f(t):
        return np.array([1.0, 2.0])
    with pytest.raises(TypeError):
        coefficient(f)

def test_coefficient_from_existing_coefficient_returns_same_s0_11():
    base = const(5.0)
    c = coefficient(base)
    assert c is base

def test_coefficient_from_existing_coefficient_replace_args_s0_12():

    def f(t, a):
        return a * t
    base = coefficient(f, args={'a': 1.0})
    c = coefficient(base, args={'a': 3.0})
    assert c(2.0) == pytest.approx(6.0)

def test_coefficient_invalid_type_raises_s0_13():
    with pytest.raises(ValueError):
        coefficient(object())

def test_coefficient_from_string_s0_14():
    c = coefficient('2 * t + 1')
    assert isinstance(c, (StrFunctionCoefficient, Coefficient))
    assert c(0.0) == pytest.approx(1.0)
    assert c(2.0) == pytest.approx(5.0)

def test_coefficient_from_string_with_args_s0_15():
    c = coefficient('a * t', args={'a': 4.0})
    assert c(3.0) == pytest.approx(12.0)

def test_norm_returns_norm_coefficient_s0_16():
    c = const(3 + 4j)
    n = norm(c)
    assert isinstance(n, NormCoefficient)
    assert n(0.0) == pytest.approx(25.0)

def test_norm_of_function_s0_17():

    def f(t):
        return 2 * t
    c = coefficient(f)
    n = norm(c)
    assert n(3.0) == pytest.approx(36.0)

def test_conj_returns_conj_coefficient_s0_18():
    c = const(1 + 2j)
    cc = conj(c)
    assert isinstance(cc, ConjCoefficient)
    assert cc(0.0) == pytest.approx(1 - 2j)

def test_conj_of_function_s0_19():

    def f(t):
        return np.exp(1j * t)
    c = coefficient(f)
    cc = conj(c)
    assert cc(0.5) == pytest.approx(np.exp(-1j * 0.5))

def test_const_returns_constant_coefficient_s0_20():
    c = const(7.5)
    assert isinstance(c, ConstantCoefficient)
    assert c(0.0) == pytest.approx(7.5)
    assert c(100.0) == pytest.approx(7.5)

def test_const_complex_s0_21():
    c = const(1 - 1j)
    assert c(0.0) == pytest.approx(1 - 1j)

def test_function_coefficient_replace_arguments_s0_22():

    def f(t, a, b):
        return a * t + b
    c = coefficient(f, args={'a': 1.0, 'b': 0.0})
    c2 = c.replace_arguments({'a': 2.0, 'b': 1.0})
    assert c2(3.0) == pytest.approx(7.0)
    assert c(3.0) == pytest.approx(3.0)

def test_function_coefficient_replace_arguments_kwargs_s0_23():

    def f(t, a):
        return a * t
    c = coefficient(f, args={'a': 1.0})
    c2 = c.replace_arguments(a=5.0)
    assert c2(2.0) == pytest.approx(10.0)

def test_inter_coefficient_copy_s0_24():
    tlist = np.linspace(0, 1, 5)
    values = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    c = coefficient(values, tlist=tlist)
    c2 = c.copy()
    assert c2 is not c
    for t in tlist:
        assert c2(t) == pytest.approx(c(t))

def test_norm_coefficient_copy_s0_25():
    c = norm(const(2 + 1j))
    c2 = c.copy()
    assert c2(0.0) == pytest.approx(5.0)

def test_conj_coefficient_copy_s0_26():
    c = conj(const(3 - 4j))
    c2 = c.copy()
    assert c2(0.0) == pytest.approx(3 + 4j)

def test_proj_finite_s0_27():
    assert proj(3.5) == pytest.approx(3.5)
    assert proj(-2.0) == pytest.approx(-2.0)

def test_proj_infinite_s0_28():
    out = proj(np.inf)
    assert np.isinf(out.real)
    assert out.imag == 0.0

def test_proj_nan_s0_29():
    out = proj(np.nan)
    assert np.isinf(out.real)

def test_str_env_contains_expected_functions_s0_30():
    for key in ['sin', 'cos', 'exp', 'sqrt', 'pi', 'np', 'spe', 'norm']:
        assert key in str_env

def test_str_env_norm_is_abs_squared_s0_31():
    assert str_env['norm'](3 + 4j) == pytest.approx(25.0)

def test_str_env_trig_values_s0_32():
    assert str_env['sin'](0.0) == pytest.approx(0.0)
    assert str_env['cos'](0.0) == pytest.approx(1.0)
    assert str_env['exp'](0.0) == pytest.approx(1.0)

def test_fromstr_int_s0_33():
    assert fromstr('3') == 3

def test_fromstr_float_s0_34():
    assert fromstr('3.5') == pytest.approx(3.5)

def test_fromstr_complex_s0_35():
    assert fromstr('1j') == pytest.approx(1j)

def test_fromstr_expression_s0_36():
    assert fromstr('2 + 3') == 5

def test_compileType_int_s0_37():
    assert compileType(3) == 'int'

def test_compileType_float_s0_38():
    assert compileType(3.5) == 'double'

def test_compileType_complex_s0_39():
    assert compileType(1 + 2j) == 'complex'

def test_compileType_str_s0_40():
    assert compileType('hello') == 'str'

def test_compileType_object_s0_41():
    assert compileType([1, 2, 3]) == 'object'

def test_find_type_from_str_int_s0_42():
    assert find_type_from_str('3') == 'int'

def test_find_type_from_str_float_s0_43():
    assert find_type_from_str('3.5') == 'double'

def test_find_type_from_str_complex_s0_44():
    assert find_type_from_str('1j') == 'complex'

def test_find_type_from_str_invalid_s0_45():
    assert find_type_from_str('not valid !!!') is None

def test_fix_type_int_to_double_s0_46():
    assert fix_type('int', accept_int=False, accept_float=True) == 'double'

def test_fix_type_double_to_complex_s0_47():
    assert fix_type('double', accept_int=True, accept_float=False) == 'complex'

def test_fix_type_unchanged_s0_48():
    assert fix_type('int', accept_int=True, accept_float=True) == 'int'
    assert fix_type('double', accept_int=True, accept_float=True) == 'double'
    assert fix_type('complex', accept_int=False, accept_float=False) == 'complex'

def test_extract_constant_float_s0_49():
    code, constants = extract_constant('3.5 * t')
    assert len(constants) == 1
    name, val, ctype = constants[0]
    assert val == '3.5'
    assert ctype == 'double'
    assert name in code

def test_extract_constant_complex_s0_50():
    code, constants = extract_constant('1j * t')
    assert len(constants) == 1
    _, val, ctype = constants[0]
    assert val == '1j'
    assert ctype == 'complex'

def test_extract_constant_multiple_s0_51():
    code, constants = extract_constant('2.0 * t + 3.0')
    assert len(constants) == 2
    vals = sorted((c[1] for c in constants))
    assert vals == ['2.0', '3.0']

def test_extract_constant_scientific_s0_52():
    code, constants = extract_constant('1.5e-3 * t')
    assert len(constants) == 1
    _, val, ctype = constants[0]
    assert val == '1.5e-3'
    assert ctype == 'double'

def test_extract_cte_pattern_replaces_s0_53():
    constants = []
    code = extract_cte_pattern(' 3.5 ', constants, '[^0-9a-zA-Z_][0-9]+[.]?[0-9]*[j]?')
    assert len(constants) == 1
    assert '_cte_temp0_' in code

def test_space_parts_basic_s0_54():
    out = space_parts('a+b', ['a', 'b'])
    assert out == 'a+b'

def test_space_parts_collapses_whitespace_s0_55():
    out = space_parts('a   +   b', ['a', 'b'])
    assert out == 'a + b'

def test_parse_simple_variable_s0_56():
    opt = _make_compile_opt()
    code, variables, constants = parse('a * t', {'a': 2.0}, opt)
    assert len(variables) == 1
    assert variables[0][1] == 'a'
    assert variables[0][2] in ('double', 'complex')
    assert 'self._arg' in code

def test_parse_constant_extraction_s0_57():
    opt = _make_compile_opt()
    code, variables, constants = parse('2.5 * t', {}, opt)
    assert len(constants) == 1
    assert constants[0][1] == '2.5'

def test_parse_int_variable_s0_58():
    opt = _make_compile_opt(accept_int=True)
    code, variables, constants = parse('n * t', {'n': 3}, opt)
    assert len(variables) == 1
    assert variables[0][2] == 'int'

def test_parse_complex_variable_s0_59():
    opt = _make_compile_opt()
    code, variables, constants = parse('z * t', {'z': 1 + 2j}, opt)
    assert len(variables) == 1
    assert variables[0][2] == 'complex'

def test_use_hinted_type_applies_hint_s0_60():
    variables = [('self._arg_dbl0', 'a', 'double')]
    code, new_vars = use_hinted_type(variables, 'self._arg_dbl0 * t', {'a': 'complex'})
    assert new_vars[0][2] == 'complex'
    assert 'self._custom_complex0' in code

def test_use_hinted_type_no_hint_s0_61():
    variables = [('self._arg_dbl0', 'a', 'double')]
    code, new_vars = use_hinted_type(variables, 'self._arg_dbl0 * t', {})
    assert new_vars[0][2] == 'double'
    assert code == 'self._arg_dbl0 * t'

def test_test_parsed_invalid_s0_62():
    variables = [('self._arg_dbl0', 'a', 'double')]
    assert not _test_parsed('self._arg_dbl0 * undefined_name', variables, [], {'a': 3.0})

def test_try_parse_success_s0_63():
    opt = _make_compile_opt()
    code, variables, constants, raw = try_parse('a * t', {'a': 2.0}, {}, opt)
    assert raw is False
    assert len(variables) == 1

def test_try_parse_disabled_s0_64():
    opt = _make_compile_opt(try_parse=False)
    code, variables, constants, raw = try_parse('a * t', {'a': 2.0}, {}, opt)
    assert raw is True
    assert constants == []
    assert len(variables) == 1

def test_try_parse_static_types_disabled_s0_65():
    opt = _make_compile_opt(static_types=False)
    code, variables, constants, raw = try_parse('a * t', {'a': 2.0}, {}, opt)
    assert raw is False
    assert all((v[2] == 'object' for v in variables))

def test_compilation_options_defaults_s0_66():
    opt = CompilationOptions()
    assert opt['try_parse'] is True
    assert opt['static_types'] is True
    assert opt['recompile'] is False
    assert opt['clean_on_error'] is True
    assert opt['build_dir'] is None
    assert opt['extra_import'] == ''

def test_compilation_options_set_get_s0_67():
    opt = CompilationOptions()
    opt['recompile'] = True
    assert opt['recompile'] is True
    opt['recompile'] = False
    assert opt['recompile'] is False

def test_coefficient_builders_registry_s0_68():
    assert Coefficient in coefficient_builders
    assert np.ndarray in coefficient_builders
    assert scipy.interpolate.PPoly in coefficient_builders
    assert scipy.interpolate.BSpline in coefficient_builders
    assert numbers.Number in coefficient_builders
    assert str in coefficient_builders

def test_return_helper_no_args_s0_69():
    c = const(1.0)
    assert _return(c) is c

def test_return_helper_with_args_s0_70():

    def f(t, a):
        return a * t
    c = coefficient(f, args={'a': 1.0})
    c2 = _return(c, {'a': 4.0})
    assert c2(2.0) == pytest.approx(8.0)

def test_clean_compiled_coefficient_runs_s0_71():
    clean_compiled_coefficient(all=False)

def test_string_parsing_warning_is_warning_s0_72():
    assert issubclass(StringParsingWarning, Warning)

def test_type_codes_mapping_s0_73():
    assert typeCodes['Data'] == '_datalayer'
    assert typeCodes['complex'] == '_cpl'
    assert typeCodes['double'] == '_dbl'
    assert typeCodes['int'] == '_int'
    assert typeCodes['str'] == '_str'
    assert typeCodes['object'] == '_obj'

# === Segment 1 ===
import numpy as np
import pytest
import os
import sys
import warnings
from unittest import mock
from qutip.core.coefficient import coefficient, const, StrFunctionCoefficient, CompilationOptions, StringParsingWarning, make_cy_code, compile_code, coeff_from_str, try_parse, parse, fromstr, clean_compiled_coefficient
from qutip.core import coefficient as coeff_mod

def _make_compile_opt_s1(**overrides):
    opt = {'use_cython': False, 'try_parse': True, 'static_types': True, 'accept_int': None, 'accept_float': None, 'recompile': False, 'compiler_flags': '', 'link_flags': '', 'extra_import': '', 'clean_on_error': True, 'build_dir': None}
    opt.update(overrides)
    return opt

def test_make_cy_code_no_vars_no_consts_s1_1():
    """make_cy_code with empty variables/constants produces valid skeleton."""
    code = make_cy_code('t', [], [], raw=False, compile_opt=_make_compile_opt_s1())
    assert isinstance(code, str)
    assert 'parsed_code = "t"' in code
    assert 'cdef_cte' not in code
    assert 'cdef class StrCoefficient(Coefficient):' in code
    assert 'str key0' not in code

def test_make_cy_code_with_constants_s1_2():
    """Constants generate cdef/copy/init lines with name[5:] stripping."""
    constants = [('_cte_temp0_', '3.5', 'double'), ('_cte_temp1_', '2', 'int')]
    code = make_cy_code('t', [], constants, raw=False, compile_opt=_make_compile_opt_s1())
    assert 'double temp0_' in code
    assert 'int temp1_' in code
    assert 'out.temp0_ = _cte_temp0_' in code
    assert 'out.temp1_ = _cte_temp1_' in code
    assert '_cte_temp0_ = cte[0]' in code
    assert '_cte_temp1_ = cte[1]' in code

def test_make_cy_code_extra_import_s1_3():
    """extra_import is inserted into generated code."""
    opt = _make_compile_opt_s1(extra_import='import mymodule')
    code = make_cy_code('t', [], [], raw=False, compile_opt=opt)
    assert 'import mymodule' in code

def test_make_cy_code_parsed_code_embedded_s1_4():
    """The parsed code string is embedded verbatim."""
    code = make_cy_code('self._arg_cpl0 * t', [], [], raw=False, compile_opt=_make_compile_opt_s1())
    assert 'parsed_code = "self._arg_cpl0 * t"' in code

def test_coeff_from_str_invalid_string_raises_s1_5():
    """Invalid string coefficient raises Exception with cause."""
    opt = _make_compile_opt_s1(use_cython=False, extra_import='')
    with pytest.raises(Exception, match='Invalid string coefficient'):
        coeff_from_str('this is not valid python !!!', {}, {}, opt)

def test_coeff_from_str_invalid_string_has_cause_s1_6():
    """The raised exception chains the original error."""
    opt = _make_compile_opt_s1(use_cython=False, extra_import='')
    try:
        coeff_from_str('1 +', {}, {}, opt)
    except Exception as err:
        assert err.__cause__ is not None
    else:
        pytest.fail('Expected exception')

# === Segment 2 ===
import numpy as np
import pytest
import os
import sys
import glob
import hashlib
import warnings
from qutip.core.coefficient import coefficient, const, norm, conj, Coefficient, ConstantCoefficient, StrFunctionCoefficient, ConjCoefficient, NormCoefficient, CompilationOptions, StringParsingWarning, coefficient_builders, proj, fromstr, compileType, find_type_from_str, fix_type, extract_constant, extract_cte_pattern, space_parts, parse, use_hinted_type, try_parse, clean_compiled_coefficient, coeff_from_str, make_cy_code, compile_code, try_import, test_parsed as _test_parsed

def _make_compile_opt_s2(**overrides):
    opt = {'use_cython': False, 'try_parse': True, 'static_types': True, 'accept_int': None, 'accept_float': None, 'recompile': False, 'compiler_flags': '', 'link_flags': '', 'extra_import': '', 'clean_on_error': True, 'build_dir': None}
    opt.update(overrides)
    return opt

def test_coeff_from_str_invalid_raises_s2_1():
    with pytest.raises(Exception, match='Invalid string coefficient'):
        coeff_from_str('this is not valid python !!!', {}, {})

def test_coeff_from_str_no_cython_returns_str_function_s2_2():
    opt = _make_compile_opt_s2(use_cython=False)
    res = coeff_from_str('a * t', {'a': 2.0}, {'a': 'double'}, opt)
    assert isinstance(res, StrFunctionCoefficient)
    assert res(3.0, **{'a': 2.0}) == pytest.approx(6.0)

def test_coeff_from_str_extra_import_skips_sanity_check_s2_3():
    opt = _make_compile_opt_s2(use_cython=False, extra_import='import math')
    res = coeff_from_str('a * t', {'a': 1.5}, {'a': 'double'}, opt)
    assert isinstance(res, StrFunctionCoefficient)
    assert res(2.0, **{'a': 1.5}) == pytest.approx(3.0)

def test_make_cy_code_raw_true_contains_expected_fragments_s2_4():
    parsed = 'self._arg_dbl0 * t'
    variables = [('self._arg_dbl0', 'a', 'double')]
    constants = []
    opt = _make_compile_opt_s2(extra_import='import math')
    code = make_cy_code(parsed, variables, constants, True, opt)
    assert isinstance(code, str)
    assert "self.key0 = 'a'" in code
    assert 'cdef double a = self._arg_dbl0' in code
    assert 'import math' in code
    assert 'cte_temp0_' not in code

# === Segment 3 ===
import os
import sys
import glob
import types
import hashlib
import importlib
import warnings
import numpy as np
import pytest
from qutip.core import coefficient as coeff_mod
from qutip.core.coefficient import coefficient, const, norm, conj, proj, fromstr, compileType, find_type_from_str, fix_type, extract_constant, extract_cte_pattern, space_parts, parse, use_hinted_type, try_parse, clean_compiled_coefficient, coeff_from_str, try_import, compile_code, make_cy_code, StrFunctionCoefficient, ConstantCoefficient, NormCoefficient, ConjCoefficient, StringParsingWarning, test_parsed as _test_parsed

def _make_compile_opt_s3(**overrides):
    opt = {'use_cython': False, 'try_parse': True, 'static_types': True, 'accept_int': None, 'accept_float': None, 'recompile': False, 'compiler_flags': '', 'link_flags': '', 'extra_import': '', 'clean_on_error': True, 'build_dir': None}
    opt.update(overrides)
    return opt

def test_coeff_from_str_invalid_raises_s3_1():
    with pytest.raises(Exception, match='Invalid string coefficient'):
        coeff_from_str('this is not valid python !!!', {}, {})

def test_coeff_from_str_extra_import_skips_sanity_check_s3_2():
    opt = _make_compile_opt_s3(extra_import='import numpy as np')
    res = coeff_from_str('a * t', {'a': 2.0}, {'a': 'double'}, opt)
    assert isinstance(res, StrFunctionCoefficient)
    assert res(3.0) == pytest.approx(6.0)

def test_coeff_from_str_no_cython_returns_str_function_s3_3():
    opt = _make_compile_opt_s3(use_cython=False)
    res = coeff_from_str('a * t', {'a': 2.0}, {'a': 'double'}, opt)
    assert isinstance(res, StrFunctionCoefficient)
    assert res(4.0) == pytest.approx(8.0)

def test_try_import_missing_module_returns_none_s3_4():
    res = try_import('qtcoeff_definitely_not_a_real_module_xyz', 'code')
    assert res is None

def test_try_import_matching_parsed_code_s3_5(monkeypatch):
    fake_mod = types.ModuleType('qtcoeff_fake_match')
    fake_mod.parsed_code = 'the_code'
    fake_mod.StrCoefficient = 'SENTINEL'

    def fake_import(name):
        return fake_mod
    monkeypatch.setattr(importlib, 'import_module', fake_import)
    res = try_import('qtcoeff_fake_match', 'the_code')
    assert res == 'SENTINEL'

def test_try_import_hash_collision_raises_s3_6(monkeypatch):
    fake_mod = types.ModuleType('qtcoeff_fake_collide')
    fake_mod.parsed_code = 'different_code'
    fake_mod.StrCoefficient = 'SENTINEL'
    monkeypatch.setattr(importlib, 'import_module', lambda name: fake_mod)
    with pytest.raises(ValueError, match='string hash collision'):
        try_import('qtcoeff_fake_collide', 'the_code')

def test_extract_constant_multiple_constants_s3_7():
    code, constants = extract_constant('3.5 * t + 2.0 * t')
    assert len(constants) == 2
    for name, val, ctype in constants:
        assert name.startswith('_cte_temp')
        assert ctype == 'double'
        assert float(val) in (3.5, 2.0)

def test_space_parts_roundtrip_s3_8():
    names = ['a', 'b']
    out = space_parts('a+b', names)
    assert out == 'a+b'

def test_find_type_from_str_int_s3_9():
    assert find_type_from_str('3') == 'int'

def test_compileType_int_s3_10():
    assert compileType(3) == 'int'

def test_proj_identity_s3_11():
    assert proj(3.5) == 3.5

def test_fromstr_numeric_s3_12():
    assert fromstr('3') == 3

def test_coefficient_constant_roundtrip_s3_13():
    c = coefficient(3.5)
    assert isinstance(c, ConstantCoefficient)
    assert c(0.0) == pytest.approx(3.5)
    assert c(10.0) == pytest.approx(3.5)

def test_const_roundtrip_s3_14():
    c = const(5)
    assert isinstance(c, ConstantCoefficient)
    assert c(0.0) == pytest.approx(5.0)

def test_coefficient_bad_callable_return_raises_s3_15():

    def f(t, args):
        return 'not a number'
    with pytest.raises(TypeError, match='must return a number'):
        coefficient(f)

# === Segment 4 ===
import numpy as np
import pytest
import numbers
from qutip.core.coefficient import coefficient, norm, conj, const, Coefficient, InterCoefficient, FunctionCoefficient, StrFunctionCoefficient, ConjCoefficient, NormCoefficient, ConstantCoefficient, CompilationOptions, StringParsingWarning, coefficient_builders, _return, proj, str_env, fromstr, typeCodes, compileType, find_type_from_str, fix_type, extract_constant, extract_cte_pattern, space_parts, parse, use_hinted_type, try_parse, clean_compiled_coefficient
from qutip.core.coefficient import test_parsed as _test_parsed

def test_fceg_r1_complex_phase_callable_coefficient_s4_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)

    def f(t, args):
        return psi[0] * np.exp(1j * args['w'] * t) + psi[1]
    c = coefficient(f, args={'w': 0.37})
    assert isinstance(c, FunctionCoefficient)
    for t in (0.0, 0.5, 1.3):
        ref = psi[0] * np.exp(1j * 0.37 * t) + psi[1]
        np.testing.assert_allclose(complex(c(t)), ref, rtol=1e-09, atol=1e-12)
    cc = conj(c)
    for t in (0.0, 0.5, 1.3):
        np.testing.assert_allclose(complex(cc(t)), np.conj(complex(c(t))), rtol=1e-09, atol=1e-12)

def test_fceg_r1_intercoefficient_complex_ndarray_s4_2():
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    np.testing.assert_allclose(rho, rho.conj().T, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(np.trace(rho), 1.0, rtol=1e-09, atol=1e-12)
    tlist = np.linspace(0.0, 1.0, 6)
    vals = np.array([rho[0, 0] * np.exp(1j * 0.73 * t) for t in tlist], dtype=complex)
    c = coefficient(vals, tlist=tlist)
    assert isinstance(c, InterCoefficient)
    for t, v in zip(tlist, vals):
        np.testing.assert_allclose(complex(c(t)), v, rtol=1e-09, atol=1e-12)
    cc = conj(c)
    for t, v in zip(tlist, vals):
        np.testing.assert_allclose(complex(cc(t)), np.conj(v), rtol=1e-09, atol=1e-12)

def test_fceg_r1_norm_of_complex_callable_s4_3():
    rng = np.random.default_rng(7)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-09, atol=1e-12)

    def f(t, args):
        return U[0, 0] * np.exp(1j * args['w'] * t)
    c = coefficient(f, args={'w': 0.73})
    nc = norm(c)
    assert isinstance(nc, NormCoefficient)
    for t in (0.0, 0.4, 1.1):
        ref = np.abs(U[0, 0] * np.exp(1j * 0.73 * t)) ** 2
        np.testing.assert_allclose(complex(nc(t)), ref, rtol=1e-09, atol=1e-12)

    def f2(t, args):
        return np.exp(1j * 0.31) * U[0, 0] * np.exp(1j * args['w'] * t)
    c2 = coefficient(f2, args={'w': 0.73})
    nc2 = norm(c2)
    for t in (0.0, 0.4, 1.1):
        np.testing.assert_allclose(complex(nc(t)), complex(nc2(t)), rtol=1e-09, atol=1e-12)

def test_fceg_r1_constant_complex_value_s4_4():
    rng = np.random.default_rng(11)
    z = complex(rng.normal() + 1j * rng.normal())
    c = const(z)
    assert isinstance(c, ConstantCoefficient)
    for t in (0.0, 0.5, 2.0):
        np.testing.assert_allclose(complex(c(t)), z, rtol=1e-12, atol=1e-12)
    cc = conj(c)
    for t in (0.0, 0.5, 2.0):
        np.testing.assert_allclose(complex(cc(t)), np.conj(z), rtol=1e-12, atol=1e-12)
    nc = norm(c)
    for t in (0.0, 0.5, 2.0):
        np.testing.assert_allclose(complex(nc(t)), abs(z) ** 2, rtol=1e-12, atol=1e-12)

def test_fceg_r1_replace_arguments_roundtrip_s4_5():

    def f(t, args):
        return args['a'] * np.exp(1j * args['b'] * t)
    c = coefficient(f, args={'a': 1.0 + 0.5j, 'b': 0.37})
    c2 = c.replace_arguments({'a': 2.0 - 0.25j, 'b': 0.73})
    for t in (0.0, 0.3, 0.9):
        ref = (2.0 - 0.25j) * np.exp(1j * 0.73 * t)
        np.testing.assert_allclose(complex(c2(t)), ref, rtol=1e-09, atol=1e-12)
    for t in (0.0, 0.3, 0.9):
        ref = (1.0 + 0.5j) * np.exp(1j * 0.37 * t)
        np.testing.assert_allclose(complex(c(t)), ref, rtol=1e-09, atol=1e-12)

def test_fceg_r1_parse_complex_string_s4_6():
    code = 'a * exp(1j * b * t)'
    args = {'a': 1.0 + 0.5j, 'b': 0.37}
    opt = CompilationOptions()
    parsed, variables, constants = parse(code, args, opt)
    keys = {v[1] for v in variables}
    assert 'a' in keys and 'b' in keys
    assert _test_parsed(parsed, variables, constants, args) is True
    ncode, nvars, nconsts, raw = try_parse(code, args, {}, opt)
    assert _test_parsed(ncode, nvars, nconsts, args) is True

def test_fceg_r1_extract_constant_complex_s4_7():
    code = ' 3.5 * t + 2.0e-3j * t '
    new_code, constants = extract_constant(code)
    vals = {c[1] for c in constants}
    assert '3.5' in vals
    assert '2.0e-3j' in vals
    for name, val, ctype in constants:
        recovered = fromstr(val)
        if 'j' in val:
            assert isinstance(recovered, complex)
        else:
            assert isinstance(recovered, numbers.Number)
    env = {'t': 1.0}
    for name, val, ctype in constants:
        env[name] = fromstr(val)
    out = eval(new_code, {}, env)
    np.testing.assert_allclose(complex(out), complex(3.5 + 0.002j), rtol=1e-09, atol=1e-12)

def test_fceg_r1_callable_bad_return_raises_s4_8():

    def f(t, args):
        return 'not a number'
    with pytest.raises(TypeError):
        coefficient(f)

# === Segment 5 ===
import numpy as np
import pytest
import numbers
import warnings
from qutip.core.coefficient import coefficient, norm, conj, const, Coefficient, InterCoefficient, FunctionCoefficient, StrFunctionCoefficient, ConjCoefficient, NormCoefficient, ConstantCoefficient, CompilationOptions, StringParsingWarning, coefficient_builders, _return, proj, str_env, fromstr, typeCodes, compileType, find_type_from_str, fix_type, extract_constant, extract_cte_pattern, space_parts, parse, use_hinted_type, try_parse, clean_compiled_coefficient
from qutip.core.coefficient import test_parsed as _test_parsed

def test_fceg_r2_const_vs_function_differential_s5_1():
    c_const = coefficient(2.5 + 1.5j)
    c_func = coefficient(lambda t, a=2.5 + 1.5j: a)
    ts = np.linspace(0.0, 1.0, 7)
    for t in ts:
        v_const = complex(c_const(t))
        v_func = complex(c_func(t))
        np.testing.assert_allclose(v_const, 2.5 + 1.5j, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(v_func, v_const, rtol=1e-12, atol=1e-12)

def test_fceg_r2_interp_ndarray_vs_ppoly_s5_2():
    import scipy.interpolate
    tlist = np.linspace(0.0, 1.0, 6)
    vals = np.array([0.3 + 0.4j, 0.5 - 0.2j, 0.1 + 0.7j, 0.6 + 0.1j, 0.2 - 0.5j, 0.4 + 0.3j])
    c_arr = coefficient(vals, tlist=tlist)
    ppoly = scipy.interpolate.PPoly.from_spline(scipy.interpolate.splrep(tlist, vals.real, k=3))
    spline = scipy.interpolate.CubicSpline(tlist, vals)
    ts = np.linspace(0.0, 1.0, 11)
    for t in ts:
        np.testing.assert_allclose(complex(c_arr(t)), complex(spline(t)), rtol=1e-06, atol=1e-07)

def test_fceg_r2_conj_norm_composition_s5_3():
    base = coefficient(lambda t: 0.7 * np.exp(1j * (0.37 * t + 0.73)))
    c_conj = conj(base)
    c_norm = norm(base)
    ts = np.linspace(0.0, 2.0, 9)
    for t in ts:
        b = complex(base(t))
        np.testing.assert_allclose(complex(c_conj(t)), np.conj(b), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(complex(c_norm(t)), abs(b) ** 2, rtol=1e-10, atol=1e-12)

def test_fceg_r2_proj_boundaries_s5_4():
    np.testing.assert_allclose(proj(3.5), 3.5, rtol=0, atol=0)
    np.testing.assert_allclose(proj(-2.0), -2.0, rtol=0, atol=0)
    r = proj(np.inf)
    assert np.isinf(r)
    assert np.imag(r) == 0
    r2 = proj(-np.inf)
    assert np.isinf(r2)
    r3 = proj(np.nan)
    assert np.isinf(r3)
    assert np.imag(r3) == 0
    r4 = proj(complex(np.inf, 5.0))
    assert np.isinf(r4)
    assert np.imag(r4) == 0

def test_fceg_r2_type_boundaries_s5_5():
    assert compileType(3) == 'int'
    assert compileType(3.0) == 'double'
    assert compileType(3.0 + 0j) == 'complex'
    assert compileType(3 + 4j) == 'complex'
    assert compileType('abc') == 'str'
    assert compileType(object()) == 'object'
    assert find_type_from_str('3') == 'int'
    assert find_type_from_str('3.0') == 'double'
    assert find_type_from_str('3j') == 'complex'
    assert find_type_from_str('1+2j') == 'complex'
    assert find_type_from_str('not valid python !!!') is None
    assert fix_type('int', False, True) == 'double'
    assert fix_type('int', True, True) == 'int'
    assert fix_type('double', True, False) == 'complex'
    assert fix_type('double', True, True) == 'double'
    assert fix_type('complex', False, False) == 'complex'

def test_fceg_r2_extract_constant_contract_s5_6():
    code, consts = extract_constant('3.5 * t')
    assert '_cte_temp0_' in code
    assert len(consts) == 1
    name, val, ctype = consts[0]
    assert name == '_cte_temp0_'
    assert val == '3.5'
    assert ctype == 'double'
    code2, consts2 = extract_constant('2j * t')
    assert len(consts2) == 1
    assert consts2[0][1] == '2j'
    assert consts2[0][2] == 'complex'
    code3, consts3 = extract_constant('1.0 * t + 2.0')
    assert len(consts3) == 2
    vals = sorted((c[1] for c in consts3))
    assert vals == ['1.0', '2.0']
    with pytest.raises(TypeError):
        extract_cte_pattern('a * t', [])

def test_fceg_r2_parse_and_hinted_type_s5_7():
    opt = CompilationOptions()
    code, variables, constants = parse('a * t', {'a': 1.0 + 2j}, opt)
    assert 'self._arg' in code
    assert len(variables) == 1
    var_name, key, ctype = variables[0]
    assert key == 'a'
    assert ctype in ('complex', 'double')
    new_code, new_vars = use_hinted_type([('self._arg_dbl0', 'a', 'double')], 'self._arg_dbl0 * t', {'a': 'complex'})
    assert 'self._custom_complex0' in new_code
    assert new_vars[0][2] == 'complex'
    with pytest.raises(TypeError):
        parse('a * t', {'a': 1.0})

def test_fceg_r2_try_parse_roundtrip_s5_8():
    opt = CompilationOptions()
    args = {'a': 0.5 + 0.25j, 'b': 2.0}
    code = 'a * t + b'
    ncode, variables, constants, raw = try_parse(code, args, {}, opt)

    class DummySelf:
        pass
    for name, key, _ in variables:
        setattr(DummySelf, name[5:], args[key])
    for name, val, _ in constants:
        setattr(DummySelf, name[5:], fromstr(val))
    for t in (0.0, 0.5, 1.0):
        loc = {'t': t, 'self': DummySelf}
        exec(ncode, str_env, loc)
    assert _test_parsed(ncode, variables, constants, args) is True

def test_fceg_r2_exception_contracts_s5_9():
    with pytest.raises(TypeError):
        coefficient(lambda t: 'not a number')
    with pytest.raises(Exception):
        coefficient('this is not valid python !!!')
    with pytest.raises(ValueError):
        coefficient(object())
    assert fromstr('3') == 3
    assert fromstr('3.5') == 3.5
    assert fromstr('1+2j') == 1 + 2j
