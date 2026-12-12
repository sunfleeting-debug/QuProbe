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
import scipy.interpolate
import numbers
import warnings
import os
import sys
from qutip.core.coefficient import coefficient, norm, conj, const, Coefficient, InterCoefficient, FunctionCoefficient, StrFunctionCoefficient, ConjCoefficient, NormCoefficient, ConstantCoefficient, CompilationOptions, StringParsingWarning, coefficient_builders, _return, proj, str_env, fromstr, typeCodes, compileType, find_type_from_str, fix_type, extract_constant, extract_cte_pattern, space_parts, parse, use_hinted_type, try_parse, clean_compiled_coefficient
from qutip.core.coefficient import test_parsed as _test_parsed

def qset_coeffroot():
    from qutip.settings import settings as qset
    return qset.coeffroot

def test_qsc_r2_coefficient_l180_all_kwargs_ndarray_s4_1():
    """Exercise every L180 kwarg via ndarray -> InterCoefficient path."""
    tlist = np.linspace(0, 1, 6)
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    args = {'a': 1.5}
    args_ctypes = {'a': 'double'}
    compile_opt = {'use_cython': False, 'try_parse': True, 'static_types': True, 'accept_int': None, 'accept_float': None, 'recompile': False, 'compiler_flags': '', 'link_flags': '', 'extra_import': '', 'clean_on_error': True, 'build_dir': None}
    c = coefficient(vals, tlist=tlist, args=args, args_ctypes=args_ctypes, order=3, compile_opt=compile_opt, function_style=None, boundary_conditions=None)
    assert isinstance(c, InterCoefficient)
    for t, v in zip(tlist, vals):
        np.testing.assert_allclose(c(t), v, rtol=1e-09, atol=1e-12)

def test_qsc_r2_coefficient_l180_all_kwargs_ppoly_s4_2():
    """Exercise L180 kwargs via PPoly -> InterCoefficient.from_PPoly."""
    tlist = np.linspace(0, 1, 5)
    vals = np.array([0.5, 1.5, 2.5, 3.5, 4.5])
    pp = scipy.interpolate.PPoly.from_spline(scipy.interpolate.splrep(tlist, vals, k=3))
    c = coefficient(pp, tlist=tlist, args={}, args_ctypes={}, order=3, compile_opt=None, function_style=None, boundary_conditions=None)
    assert isinstance(c, InterCoefficient)
    for t, v in zip(tlist, vals):
        np.testing.assert_allclose(c(t), v, rtol=1e-06, atol=1e-08)

def test_qsc_r2_coefficient_l180_all_kwargs_bspline_s4_3():
    """Exercise L180 kwargs via BSpline -> InterCoefficient.from_Bspline."""
    tlist = np.linspace(0, 1, 6)
    vals = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    tck = scipy.interpolate.splrep(tlist, vals, k=3)
    bs = scipy.interpolate.BSpline(*tck)
    c = coefficient(bs, tlist=tlist, args={}, args_ctypes={}, order=3, compile_opt=None, function_style=None, boundary_conditions=None)
    assert isinstance(c, InterCoefficient)
    for t, v in zip(tlist, vals):
        np.testing.assert_allclose(c(t), v, rtol=1e-06, atol=1e-08)

def test_qsc_r2_coefficient_l180_all_kwargs_number_s4_4():
    """Exercise L180 kwargs via numbers.Number -> ConstantCoefficient."""
    c = coefficient(3.5, tlist=None, args={'x': 2}, args_ctypes={'x': 'int'}, order=3, compile_opt=None, function_style=None, boundary_conditions=None)
    assert isinstance(c, ConstantCoefficient)
    np.testing.assert_allclose(c(0.0), 3.5, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(c(1000000.0), 3.5, rtol=1e-12, atol=1e-12)

def test_qsc_r2_coefficient_l180_all_kwargs_coefficient_passthrough_s4_5():
    """Exercise L180 kwargs via Coefficient -> _return (replace_arguments)."""
    base = ConstantCoefficient(7.0)
    c = coefficient(base, tlist=None, args={'a': 1}, args_ctypes={}, order=3, compile_opt=None, function_style=None, boundary_conditions=None)
    assert isinstance(c, Coefficient)
    np.testing.assert_allclose(c(0.0), 7.0, rtol=1e-12, atol=1e-12)

def test_qsc_r2_coefficient_l180_all_kwargs_str_s4_6():
    """Exercise L180 kwargs via str -> coeff_from_str (fallback path)."""
    compile_opt = {'use_cython': False, 'try_parse': True, 'static_types': True, 'accept_int': None, 'accept_float': None, 'recompile': False, 'compiler_flags': '', 'link_flags': '', 'extra_import': '', 'clean_on_error': True, 'build_dir': None}
    c = coefficient('a * t + 1.0', tlist=None, args={'a': 2.0}, args_ctypes={'a': 'double'}, order=3, compile_opt=compile_opt, function_style=None, boundary_conditions=None)
    assert isinstance(c, StrFunctionCoefficient)
    np.testing.assert_allclose(c(0.0), 1.0, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(c(2.0), 5.0, rtol=1e-09, atol=1e-09)

def test_qsc_r2_compilation_options_all_keys_readable_s4_7():
    """Read every L310 key from the live CompilationOptions instance."""
    opts = CompilationOptions()
    assert opts['use_cython'] in (True, False)
    assert opts['try_parse'] is True
    assert opts['static_types'] is True
    assert opts['accept_int'] is None
    assert opts['accept_float'] is None
    assert opts['recompile'] is False
    assert isinstance(opts['compiler_flags'], str)
    assert isinstance(opts['link_flags'], str)
    assert opts['extra_import'] == ''
    assert opts['clean_on_error'] is True
    assert opts['build_dir'] is None

def test_qsc_r2_compilation_options_mutation_roundtrip_s4_8():
    """Mutate every L310 key and verify the value is stored/retrieved."""
    opts = CompilationOptions()
    mutations = {'use_cython': False, 'try_parse': False, 'static_types': False, 'accept_int': True, 'accept_float': True, 'recompile': True, 'compiler_flags': '-O2', 'link_flags': '-lm', 'extra_import': 'import math', 'clean_on_error': False, 'build_dir': '/tmp/qutip_build'}
    for k, v in mutations.items():
        opts[k] = v
        assert opts[k] == v, f'key {k} did not round-trip'
    defaults = {'use_cython': True, 'try_parse': True, 'static_types': True, 'accept_int': None, 'accept_float': None, 'recompile': False, 'compiler_flags': '', 'link_flags': '', 'extra_import': '', 'clean_on_error': True, 'build_dir': None}
    for k, v in defaults.items():
        opts[k] = v

def test_qsc_r2_compilation_options_affects_parse_accept_float_s4_9():
    """accept_float=False forces double -> complex in parse()."""
    opts = CompilationOptions()
    opts['accept_int'] = True
    opts['accept_float'] = False
    code, variables, constants = parse('a * t', {'a': 3.5}, opts)
    assert len(variables) == 1
    assert variables[0][2] == 'complex'
    opts['accept_int'] = None
    opts['accept_float'] = None

def test_qsc_r2_str_env_all_math_keys_exact_values_s4_10():
    """Every L370 key must be present and produce exact math values."""
    np.testing.assert_allclose(str_env['sin'](np.pi / 6), 0.5, rtol=1e-12)
    np.testing.assert_allclose(str_env['cos'](np.pi / 3), 0.5, rtol=1e-12)
    np.testing.assert_allclose(str_env['tan'](np.pi / 4), 1.0, rtol=1e-12)
    np.testing.assert_allclose(str_env['asin'](0.5), np.pi / 6, rtol=1e-12)
    np.testing.assert_allclose(str_env['acos'](0.5), np.pi / 3, rtol=1e-12)
    np.testing.assert_allclose(str_env['atan'](1.0), np.pi / 4, rtol=1e-12)
    np.testing.assert_allclose(str_env['pi'], np.pi, rtol=1e-15)
    np.testing.assert_allclose(str_env['sinh'](0.0), 0.0, atol=1e-15)
    np.testing.assert_allclose(str_env['cosh'](0.0), 1.0, rtol=1e-12)
    np.testing.assert_allclose(str_env['tanh'](0.0), 0.0, atol=1e-15)
    np.testing.assert_allclose(str_env['asinh'](0.0), 0.0, atol=1e-15)
    np.testing.assert_allclose(str_env['acosh'](1.0), 0.0, atol=1e-15)
    np.testing.assert_allclose(str_env['atanh'](0.0), 0.0, atol=1e-15)
    np.testing.assert_allclose(str_env['exp'](0.0), 1.0, rtol=1e-12)
    np.testing.assert_allclose(str_env['log'](np.e), 1.0, rtol=1e-12)
    np.testing.assert_allclose(str_env['log10'](100.0), 2.0, rtol=1e-12)
    np.testing.assert_allclose(str_env['erf'](0.0), 0.0, atol=1e-15)
    np.testing.assert_allclose(str_env['zerf'](0.0), 0.0, atol=1e-15)
    np.testing.assert_allclose(str_env['sqrt'](4.0), 2.0, rtol=1e-12)
    np.testing.assert_allclose(str_env['real'](3 + 4j), 3.0, rtol=1e-12)
    np.testing.assert_allclose(str_env['imag'](3 + 4j), 4.0, rtol=1e-12)
    np.testing.assert_allclose(str_env['conj'](3 + 4j), 3 - 4j, rtol=1e-12)
    np.testing.assert_allclose(str_env['abs'](3 + 4j), 5.0, rtol=1e-12)
    np.testing.assert_allclose(str_env['norm'](3 + 4j), 25.0, rtol=1e-12)
    np.testing.assert_allclose(str_env['arg'](1j), np.pi / 2, rtol=1e-12)
    np.testing.assert_allclose(str_env['proj'](3.5), 3.5, rtol=1e-12)
    assert np.isinf(str_env['proj'](np.inf))
    assert str_env['np'] is np
    import scipy.special
    assert str_env['spe'] is scipy.special

def test_qsc_r2_str_env_used_in_string_coefficient_s4_11():
    """str_env functions must be usable inside a string coefficient."""
    compile_opt = {'use_cython': False, 'try_parse': True, 'static_types': True, 'accept_int': None, 'accept_float': None, 'recompile': False, 'compiler_flags': '', 'link_flags': '', 'extra_import': '', 'clean_on_error': True, 'build_dir': None}
    c = coefficient('sin(pi * t) + cos(pi * t)', args={}, args_ctypes={}, compile_opt=compile_opt)
    np.testing.assert_allclose(c(0.0), 1.0, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(c(0.5), 1.0, rtol=1e-09, atol=1e-09)

def test_qsc_r2_typecodes_all_keys_exact_s4_12():
    """Every L645 key must map to its exact suffix."""
    assert typeCodes['Data'] == '_datalayer'
    assert typeCodes['complex'] == '_cpl'
    assert typeCodes['double'] == '_dbl'
    assert typeCodes['int'] == '_int'
    assert typeCodes['str'] == '_str'
    assert typeCodes['object'] == '_obj'

def test_qsc_r2_typecodes_used_in_parse_for_each_type_s4_13():
    """parse() must use typeCodes for int/double/complex/str/object args."""
    opts = CompilationOptions()
    opts['accept_int'] = True
    opts['accept_float'] = True
    code, variables, constants = parse('a * t + b + c + d + e', {'a': 1, 'b': 2.5, 'c': 3 + 4j, 'd': 'x', 'e': [1, 2]}, opts)
    types = {name: ctype for _, name, ctype in variables}
    assert types['a'] == 'int'
    assert types['b'] == 'double'
    assert types['c'] == 'complex'
    assert types['d'] == 'str'
    assert types['e'] == 'object'
    names = [n for n, _, _ in variables]
    assert any(('_int' in n for n in names))
    assert any(('_dbl' in n for n in names))
    assert any(('_cpl' in n for n in names))
    assert any(('_str' in n for n in names))
    assert any(('_obj' in n for n in names))
    opts['accept_int'] = None
    opts['accept_float'] = None

def test_qsc_r2_coeff_from_str_use_cython_false_fallback_s4_14():
    """use_cython=False must return StrFunctionCoefficient (lines 421-428)."""
    compile_opt = {'use_cython': False, 'try_parse': True, 'static_types': True, 'accept_int': None, 'accept_float': None, 'recompile': False, 'compiler_flags': '', 'link_flags': '', 'extra_import': '', 'clean_on_error': True, 'build_dir': None}
    c = coefficient('2 * t + 1', args={}, args_ctypes={}, compile_opt=compile_opt)
    assert isinstance(c, StrFunctionCoefficient)
    np.testing.assert_allclose(c(0.0), 1.0, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(c(3.0), 7.0, rtol=1e-09, atol=1e-09)

def test_qsc_r2_coeff_from_str_invalid_raises_s4_15():
    """Invalid string must raise Exception('Invalid string coefficient')."""
    compile_opt = {'use_cython': False, 'try_parse': True, 'static_types': True, 'accept_int': None, 'accept_float': None, 'recompile': False, 'compiler_flags': '', 'link_flags': '', 'extra_import': '', 'clean_on_error': True, 'build_dir': None}
    with pytest.raises(Exception, match='Invalid string coefficient'):
        coefficient('this is not valid python !!!', args={}, args_ctypes={}, compile_opt=compile_opt)

def test_qsc_r2_coeff_from_str_extra_import_skips_exec_check_s4_16():
    """extra_import non-empty skips the exec validation (line 412)."""
    compile_opt = {'use_cython': False, 'try_parse': True, 'static_types': True, 'accept_int': None, 'accept_float': None, 'recompile': False, 'compiler_flags': '', 'link_flags': '', 'extra_import': 'import math', 'clean_on_error': True, 'build_dir': None}
    c = coefficient('2 * t + 1', args={}, args_ctypes={}, compile_opt=compile_opt)
    assert isinstance(c, StrFunctionCoefficient)
    np.testing.assert_allclose(c(1.0), 3.0, rtol=1e-09, atol=1e-09)

def test_qsc_r2_try_parse_extra_import_returns_parsed_s4_17():
    """extra_import non-whitespace short-circuits to parsed result (815-820)."""
    opts = CompilationOptions()
    opts['extra_import'] = 'import math'
    code, variables, constants, raw = try_parse('a * t', {'a': 1.5}, {}, opts)
    assert raw is False
    assert len(variables) == 1
    assert variables[0][1] == 'a'
    opts['extra_import'] = ''

def test_qsc_r2_try_parse_failure_warns_and_remaps_s4_18():
    """When test_parsed fails, warn and remap to object types (822-826)."""
    opts = CompilationOptions()
    opts['extra_import'] = ''
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        code, variables, constants, raw = try_parse('undefined_func(a) * t', {'a': 1.5}, {}, opts)
        assert any((issubclass(x.category, StringParsingWarning) for x in w))
    assert raw is True
    for _, _, ctype in variables:
        assert ctype == 'object'

def test_qsc_r2_try_parse_try_parse_false_returns_object_s4_19():
    """try_parse=False returns object-typed variables (804-808)."""
    opts = CompilationOptions()
    opts['try_parse'] = False
    code, variables, constants, raw = try_parse('a * t', {'a': 1.5}, {}, opts)
    assert raw is True
    assert constants == []
    for _, _, ctype in variables:
        assert ctype == 'object'
    opts['try_parse'] = True

def test_qsc_r2_try_parse_static_types_false_s4_20():
    """static_types=False forces all types to object (811-813)."""
    opts = CompilationOptions()
    opts['static_types'] = False
    code, variables, constants, raw = try_parse('a * t + 1.5', {'a': 1.5}, {}, opts)
    for _, _, ctype in variables:
        assert ctype == 'object'
    for _, _, ctype in constants:
        assert ctype == 'object'
    opts['static_types'] = True

def test_qsc_r2_parse_roundtrip_semantics_s4_21():
    """parse() output must evaluate to the same value as the original code."""
    opts = CompilationOptions()
    opts['accept_int'] = True
    opts['accept_float'] = True
    args = {'a': 2.0, 'b': 3.0}
    code, variables, constants = parse('a * t + b', args, opts)

    class DummySelf:
        pass
    for name, key, _ in variables:
        setattr(DummySelf, name[5:], args[key])
    for name, val, _ in constants:
        setattr(DummySelf, name[5:], fromstr(val))
    loc = {'t': 1.5, 'self': DummySelf}
    exec(code, str_env, loc)
    np.testing.assert_allclose(loc['out'] if 'out' in loc else eval(code, str_env, loc), 6.0, rtol=1e-12)
    opts['accept_int'] = None
    opts['accept_float'] = None

def test_qsc_r2_extract_constant_exact_values_s4_22():
    """extract_constant must extract exact numeric values."""
    code, consts = extract_constant('3.5 * t + 2.0')
    assert len(consts) == 2
    vals = sorted([c[1] for c in consts])
    assert vals == ['2.0', '3.5']
    for _, _, ctype in consts:
        assert ctype == 'double'

def test_qsc_r2_extract_constant_complex_s4_23():
    """extract_constant must handle complex literals."""
    code, consts = extract_constant('1j * t + 2.5')
    vals = [c[1] for c in consts]
    assert '1j' in vals
    assert '2.5' in vals
    types = {c[1]: c[2] for c in consts}
    assert types['1j'] == 'complex'
    assert types['2.5'] == 'double'

def test_qsc_r2_fix_type_exact_s4_24():
    """fix_type must apply the documented coercion rules."""
    assert fix_type('int', False, True) == 'double'
    assert fix_type('int', True, True) == 'int'
    assert fix_type('double', True, False) == 'complex'
    assert fix_type('double', True, True) == 'double'
    assert fix_type('complex', False, False) == 'complex'
    assert fix_type('str', False, False) == 'str'

def test_qsc_r2_find_type_from_str_exact_s4_25():
    """find_type_from_str must classify literals exactly."""
    assert find_type_from_str('3') == 'int'
    assert find_type_from_str('3.5') == 'double'
    assert find_type_from_str('1j') == 'complex'
    assert find_type_from_str("'hello'") == 'str'
    assert find_type_from_str('not valid !!!') is None

def test_qsc_r2_proj_boundary_s4_26():
    """proj must be identity on finite, inf+0j on inf."""
    np.testing.assert_allclose(proj(3.5), 3.5, rtol=1e-12)
    np.testing.assert_allclose(proj(-2.0), -2.0, rtol=1e-12)
    r = proj(np.inf)
    assert np.isinf(r)
    assert np.imag(r) == 0.0

def test_qsc_r2_fromstr_exact_s4_27():
    """fromstr must evaluate literals exactly."""
    assert fromstr('3') == 3
    assert fromstr('3.5') == 3.5
    assert fromstr('1j') == 1j
    assert fromstr('2 + 3j') == 2 + 3j

def test_qsc_r2_use_hinted_type_exact_s4_28():
    """use_hinted_type must rename variables with custom types."""
    variables = [('self._arg_dbl0', 'a', 'double')]
    code, new_vars = use_hinted_type(variables, 'self._arg_dbl0 * t', {'a': 'complex'})
    assert new_vars[0][0] == 'self._custom_complex0'
    assert new_vars[0][1] == 'a'
    assert new_vars[0][2] == 'complex'
    assert 'self._custom_complex0' in code

def test_qsc_r2_test_parsed_success_and_failure_s4_29():
    """test_parsed must return True on valid, False on invalid code."""
    ok = _test_parsed('self._arg_dbl0 * t', [('self._arg_dbl0', 'a', 'double')], [], {'a': 2.0})
    assert ok is True
    bad = _test_parsed('undefined_name * t', [], [], {})
    assert bad is False

def test_qsc_r2_coefficient_builders_keys_s4_30():
    """coefficient_builders must contain the documented dispatch keys."""
    assert Coefficient in coefficient_builders
    assert np.ndarray in coefficient_builders
    assert scipy.interpolate.PPoly in coefficient_builders
    assert scipy.interpolate.BSpline in coefficient_builders
    assert numbers.Number in coefficient_builders
    assert str in coefficient_builders

def test_qsc_r2_return_replaces_arguments_s4_31():
    """_return must call replace_arguments when args is provided."""
    base = ConstantCoefficient(5.0)
    out = _return(base, args={'a': 1})
    assert isinstance(out, Coefficient)
    np.testing.assert_allclose(out(0.0), 5.0, rtol=1e-12)
    out2 = _return(base)
    assert out2 is base

def test_qsc_r2_norm_conj_const_semantics_s4_32():
    """norm/conj/const must produce exact coefficient semantics."""
    c = const(3.0)
    np.testing.assert_allclose(c(0.0), 3.0, rtol=1e-12)
    n = norm(c)
    assert isinstance(n, NormCoefficient)
    np.testing.assert_allclose(n(0.0), 9.0, rtol=1e-12)
    cj = conj(c)
    assert isinstance(cj, ConjCoefficient)
    np.testing.assert_allclose(cj(0.0), 3.0, rtol=1e-12)
    c2 = const(3 + 4j)
    np.testing.assert_allclose(norm(c2)(0.0), 25.0, rtol=1e-12)
    np.testing.assert_allclose(conj(c2)(0.0), 3 - 4j, rtol=1e-12)

def test_qsc_r2_coefficient_bad_callable_raises_s4_33():
    """Callable returning non-number must raise TypeError."""

    def bad(t):
        return 'not a number'
    with pytest.raises(TypeError, match='must return a number'):
        coefficient(bad)

def test_qsc_r2_coefficient_bad_format_raises_s4_34():
    """Unsupported base type must raise ValueError."""
    with pytest.raises(ValueError, match='coefficient format not understood'):
        coefficient(object())

def test_qsc_r2_clean_compiled_coefficient_noop_s4_35():
    """clean_compiled_coefficient(all=False) must not raise."""
    clean_compiled_coefficient(all=False)
    from qutip.settings import settings as qset
    assert qset.coeffroot is not None

# === Segment 5 ===
import numpy as np
import pytest
import scipy.interpolate
import scipy.sparse
import numbers
import warnings
import os
import sys
from qutip.core.coefficient import coefficient, norm, conj, const, Coefficient, InterCoefficient, FunctionCoefficient, StrFunctionCoefficient, ConjCoefficient, NormCoefficient, ConstantCoefficient, CompilationOptions, StringParsingWarning, coefficient_builders, _return, proj, str_env, fromstr, typeCodes, compileType, find_type_from_str, fix_type, extract_constant, extract_cte_pattern, space_parts, parse, use_hinted_type, try_parse, clean_compiled_coefficient
from qutip.core.coefficient import test_parsed as _test_parsed

def test_qsc_r2_coefficient_l180_all_kwargs_callable_s5_1():
    """Exercise L180 kwargs via callable -> FunctionCoefficient.

    With function_style='dict', the callable receives (t, args_dict).
    """

    def f(t, args):
        return args['a'] * t + 1.0
    c = coefficient(f, tlist=None, args={'a': 2.0}, args_ctypes={'a': 'double'}, order=3, compile_opt=None, function_style='dict', boundary_conditions=None)
    assert isinstance(c, FunctionCoefficient)
    np.testing.assert_allclose(c(0.0), 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(c(2.0), 5.0, rtol=1e-12, atol=1e-12)

def test_qsc_r2_compilation_options_affects_parse_accept_int_s5_2():
    """accept_int=False: ints are not accepted as ints; observed coercion is complex."""
    opts = CompilationOptions()
    opts['accept_int'] = False
    opts['accept_float'] = False
    code, variables, constants = parse('a * t', {'a': 3}, opts)
    assert len(variables) == 1
    assert variables[0][2] == 'complex'
    opts['accept_int'] = None
    opts['accept_float'] = None

def test_qsc_r2_compiletype_covers_all_typecodes_s5_3():
    """compileType must return each typeCodes key for representative values."""
    from qutip.core.data import CSR
    d = CSR(scipy.sparse.csr_matrix(np.eye(2, dtype=complex)))
    assert compileType(d) == 'Data'
    assert compileType(3) == 'int'
    assert compileType(3.5) == 'double'
    assert compileType(3 + 4j) == 'complex'
    assert compileType('hello') == 'str'
    assert compileType([1, 2, 3]) == 'object'
    assert compileType({'a': 1}) == 'object'

def test_qsc_r2_l310_compilation_options_all_keys_s5_4():
    """Exercise every CompilationOptions key and assert exact stored values."""
    opts = CompilationOptions()
    for key in ('use_cython', 'try_parse', 'static_types', 'accept_int', 'accept_float', 'recompile', 'compiler_flags', 'link_flags', 'extra_import', 'clean_on_error', 'build_dir'):
        assert key in opts
    opts['use_cython'] = False
    assert opts['use_cython'] is False
    opts['try_parse'] = False
    assert opts['try_parse'] is False
    opts['static_types'] = True
    assert opts['static_types'] is True
    opts['accept_int'] = False
    assert opts['accept_int'] is False
    opts['accept_float'] = False
    assert opts['accept_float'] is False
    opts['recompile'] = True
    assert opts['recompile'] is True
    opts['compiler_flags'] = ['-O2']
    assert opts['compiler_flags'] == ['-O2']
    opts['link_flags'] = ['-lm']
    assert opts['link_flags'] == ['-lm']
    opts['extra_import'] = 'import numpy'
    assert opts['extra_import'] == 'import numpy'
    opts['clean_on_error'] = False
    assert opts['clean_on_error'] is False
    opts['build_dir'] = '/tmp/qutip_build'
    assert opts['build_dir'] == '/tmp/qutip_build'
    opts['use_cython'] = None
    opts['try_parse'] = None
    opts['static_types'] = None
    opts['accept_int'] = None
    opts['accept_float'] = None
    opts['recompile'] = None
    opts['compiler_flags'] = None
    opts['link_flags'] = None
    opts['extra_import'] = None
    opts['clean_on_error'] = None
    opts['build_dir'] = None

def test_qsc_r2_l645_data_key_semantics_s5_5():
    """Exercise the 'Data' key in typeCodes and compileType."""
    from qutip.core.data import CSR, Dense
    assert 'Data' in typeCodes
    d = CSR(scipy.sparse.csr_matrix(np.eye(2, dtype=complex)))
    assert compileType(d) == 'Data'
    dd = Dense(np.eye(2, dtype=complex))
    assert compileType(dd) == 'Data'
    assert typeCodes['Data'] is not None
