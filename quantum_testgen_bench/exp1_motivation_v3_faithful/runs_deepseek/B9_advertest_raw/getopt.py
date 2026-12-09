# === Segment 0 ===
import os
import pytest
import getopt

def test_getopterror_init_defaults_s0_1():
    e = getopt.GetoptError('some message')
    assert e.msg == 'some message'
    assert e.opt == ''
    assert str(e) == 'some message'

def test_getopterror_init_with_opt_s0_2():
    e = getopt.GetoptError('bad option', 'x')
    assert e.msg == 'bad option'
    assert e.opt == 'x'
    assert str(e) == 'bad option'

def test_getopterror_is_exception_s0_3():
    assert issubclass(getopt.GetoptError, Exception)

def test_error_alias_is_getopterror_s0_4():
    assert getopt.error is getopt.GetoptError

def test_getopterror_args_s0_5():
    e = getopt.GetoptError('msg', 'o')
    assert e.args == ('msg', 'o')

def test_getopt_empty_args_s0_6():
    opts, args = getopt.getopt([], 'ab')
    assert opts == []
    assert args == []

def test_getopt_no_options_s0_7():
    opts, args = getopt.getopt(['foo', 'bar'], 'ab')
    assert opts == []
    assert args == ['foo', 'bar']

def test_getopt_single_short_flag_s0_8():
    opts, args = getopt.getopt(['-a'], 'ab')
    assert opts == [('-a', '')]
    assert args == []

def test_getopt_multiple_short_flags_s0_9():
    opts, args = getopt.getopt(['-a', '-b'], 'ab')
    assert opts == [('-a', ''), ('-b', '')]
    assert args == []

def test_getopt_combined_short_flags_s0_10():
    opts, args = getopt.getopt(['-ab'], 'ab')
    assert opts == [('-a', ''), ('-b', '')]
    assert args == []

def test_getopt_short_with_arg_attached_s0_11():
    opts, args = getopt.getopt(['-afile'], 'a:')
    assert opts == [('-a', 'file')]
    assert args == []

def test_getopt_short_with_arg_separate_s0_12():
    opts, args = getopt.getopt(['-a', 'file'], 'a:')
    assert opts == [('-a', 'file')]
    assert args == []

def test_getopt_short_with_arg_missing_s0_13():
    with pytest.raises(getopt.GetoptError) as excinfo:
        getopt.getopt(['-a'], 'a:')
    assert 'requires argument' in str(excinfo.value)
    assert excinfo.value.opt == 'a'

def test_getopt_short_unknown_s0_14():
    with pytest.raises(getopt.GetoptError) as excinfo:
        getopt.getopt(['-x'], 'ab')
    assert 'not recognized' in str(excinfo.value)
    assert excinfo.value.opt == 'x'

def test_getopt_double_dash_terminates_s0_15():
    opts, args = getopt.getopt(['--', '-a', 'foo'], 'a')
    assert opts == []
    assert args == ['-a', 'foo']

def test_getopt_single_dash_is_argument_s0_16():
    opts, args = getopt.getopt(['-', 'foo'], 'a')
    assert opts == []
    assert args == ['-', 'foo']

def test_getopt_stops_at_first_non_option_s0_17():
    opts, args = getopt.getopt(['-a', 'foo', '-b'], 'ab')
    assert opts == [('-a', '')]
    assert args == ['foo', '-b']

def test_getopt_long_flag_s0_18():
    opts, args = getopt.getopt(['--alpha'], '', ['alpha'])
    assert opts == [('--alpha', '')]
    assert args == []

def test_getopt_long_flag_with_arg_equals_s0_19():
    opts, args = getopt.getopt(['--alpha=value'], '', ['alpha='])
    assert opts == [('--alpha', 'value')]
    assert args == []

def test_getopt_long_flag_with_arg_separate_s0_20():
    opts, args = getopt.getopt(['--alpha', 'value'], '', ['alpha='])
    assert opts == [('--alpha', 'value')]
    assert args == []

def test_getopt_long_flag_missing_arg_s0_21():
    with pytest.raises(getopt.GetoptError) as excinfo:
        getopt.getopt(['--alpha'], '', ['alpha='])
    assert 'requires argument' in str(excinfo.value)
    assert excinfo.value.opt == 'alpha'

def test_getopt_long_flag_unexpected_arg_s0_22():
    with pytest.raises(getopt.GetoptError) as excinfo:
        getopt.getopt(['--alpha=value'], '', ['alpha'])
    assert 'must not have an argument' in str(excinfo.value)
    assert excinfo.value.opt == 'alpha'

def test_getopt_long_flag_unknown_s0_23():
    with pytest.raises(getopt.GetoptError) as excinfo:
        getopt.getopt(['--unknown'], '', ['alpha'])
    assert 'not recognized' in str(excinfo.value)
    assert excinfo.value.opt == 'unknown'

def test_getopt_long_flag_unique_prefix_s0_24():
    opts, args = getopt.getopt(['--al'], '', ['alpha'])
    assert opts == [('--alpha', '')]
    assert args == []

def test_getopt_long_flag_unique_prefix_with_arg_s0_25():
    opts, args = getopt.getopt(['--al', 'value'], '', ['alpha='])
    assert opts == [('--alpha', 'value')]
    assert args == []

def test_getopt_long_flag_ambiguous_prefix_s0_26():
    with pytest.raises(getopt.GetoptError) as excinfo:
        getopt.getopt(['--a'], '', ['alpha', 'alpine'])
    assert 'not a unique prefix' in str(excinfo.value)
    assert excinfo.value.opt == 'a'

def test_getopt_longopts_as_string_s0_27():
    opts, args = getopt.getopt(['--alpha'], '', 'alpha')
    assert opts == [('--alpha', '')]
    assert args == []

def test_getopt_longopts_as_tuple_s0_28():
    opts, args = getopt.getopt(['--alpha'], '', ('alpha',))
    assert opts == [('--alpha', '')]
    assert args == []

def test_getopt_longopts_as_generator_s0_29():
    opts, args = getopt.getopt(['--alpha'], '', (x for x in ['alpha']))
    assert opts == [('--alpha', '')]
    assert args == []

def test_getopt_mixed_short_long_s0_30():
    opts, args = getopt.getopt(['-a', '--beta', 'rest'], 'a', ['beta'])
    assert opts == [('-a', ''), ('--beta', '')]
    assert args == ['rest']

def test_getopt_long_exact_match_preferred_over_prefix_s0_31():
    opts, args = getopt.getopt(['--alpha'], '', ['alpha', 'alpha='])
    assert opts == [('--alpha', '')]
    assert args == []

def test_getopt_long_exact_with_equals_preferred_s0_32():
    opts, args = getopt.getopt(['--alpha', 'v'], '', ['alpha', 'alpha='])
    assert opts == [('--alpha', '')]
    assert args == ['v']

def test_getopt_long_empty_optarg_s0_33():
    opts, args = getopt.getopt(['--alpha='], '', ['alpha='])
    assert opts == [('--alpha', '')]
    assert args == []

def test_getopt_short_empty_optarg_s0_34():
    opts, args = getopt.getopt(['-a', ''], 'a:')
    assert opts == [('-a', '')]
    assert args == []

def test_gnu_getopt_empty_args_s0_35():
    opts, args = getopt.gnu_getopt([], 'ab')
    assert opts == []
    assert args == []

def test_gnu_getopt_permutes_args_s0_36():
    opts, args = getopt.gnu_getopt(['foo', '-a', 'bar'], 'a')
    assert opts == [('-a', '')]
    assert args == ['foo', 'bar']

def test_gnu_getopt_double_dash_terminates_s0_37():
    opts, args = getopt.gnu_getopt(['-a', '--', '-b'], 'ab')
    assert opts == [('-a', '')]
    assert args == ['-b']

def test_gnu_getopt_plus_prefix_all_options_first_s0_38():
    opts, args = getopt.gnu_getopt(['foo', '-a'], '+a')
    assert opts == []
    assert args == ['foo', '-a']

def test_gnu_getopt_plus_prefix_with_options_s0_39():
    opts, args = getopt.gnu_getopt(['-a', 'foo', '-b'], '+ab')
    assert opts == [('-a', '')]
    assert args == ['foo', '-b']

def test_gnu_getopt_posixly_correct_s0_40(monkeypatch):
    monkeypatch.setenv('POSIXLY_CORRECT', '1')
    opts, args = getopt.gnu_getopt(['foo', '-a'], 'a')
    assert opts == []
    assert args == ['foo', '-a']

def test_gnu_getopt_posixly_correct_with_leading_options_s0_41(monkeypatch):
    monkeypatch.setenv('POSIXLY_CORRECT', '1')
    opts, args = getopt.gnu_getopt(['-a', 'foo', '-b'], 'ab')
    assert opts == [('-a', '')]
    assert args == ['foo', '-b']

def test_gnu_getopt_no_posixly_correct_s0_42(monkeypatch):
    monkeypatch.delenv('POSIXLY_CORRECT', raising=False)
    opts, args = getopt.gnu_getopt(['foo', '-a'], 'a')
    assert opts == [('-a', '')]
    assert args == ['foo']

def test_gnu_getopt_long_options_s0_43():
    opts, args = getopt.gnu_getopt(['foo', '--alpha', 'bar'], '', ['alpha'])
    assert opts == [('--alpha', '')]
    assert args == ['foo', 'bar']

def test_gnu_getopt_long_with_arg_s0_44():
    opts, args = getopt.gnu_getopt(['foo', '--alpha=v', 'bar'], '', ['alpha='])
    assert opts == [('--alpha', 'v')]
    assert args == ['foo', 'bar']

def test_gnu_getopt_single_dash_is_argument_s0_45():
    opts, args = getopt.gnu_getopt(['-', 'foo'], 'a')
    assert opts == []
    assert args == ['-', 'foo']

def test_gnu_getopt_unknown_short_s0_46():
    with pytest.raises(getopt.GetoptError):
        getopt.gnu_getopt(['-x'], 'ab')

def test_gnu_getopt_unknown_long_s0_47():
    with pytest.raises(getopt.GetoptError):
        getopt.gnu_getopt(['--unknown'], '', ['alpha'])

def test_gnu_getopt_longopts_as_string_s0_48():
    opts, args = getopt.gnu_getopt(['--alpha'], '', 'alpha')
    assert opts == [('--alpha', '')]
    assert args == []

def test_gnu_getopt_short_with_arg_s0_49():
    opts, args = getopt.gnu_getopt(['-a', 'value'], 'a:')
    assert opts == [('-a', 'value')]
    assert args == []

def test_gnu_getopt_short_missing_arg_s0_50():
    with pytest.raises(getopt.GetoptError):
        getopt.gnu_getopt(['-a'], 'a:')

def test_do_longs_simple_s0_51():
    opts, args = getopt.do_longs([], 'alpha', ['alpha'], [])
    assert opts == [('--alpha', '')]
    assert args == []

def test_do_longs_with_equals_s0_52():
    opts, args = getopt.do_longs([], 'alpha=value', ['alpha='], [])
    assert opts == [('--alpha', 'value')]
    assert args == []

def test_do_longs_with_separate_arg_s0_53():
    opts, args = getopt.do_longs([], 'alpha', ['alpha='], ['value'])
    assert opts == [('--alpha', 'value')]
    assert args == []

def test_do_longs_missing_arg_s0_54():
    with pytest.raises(getopt.GetoptError):
        getopt.do_longs([], 'alpha', ['alpha='], [])

def test_do_longs_unexpected_arg_s0_55():
    with pytest.raises(getopt.GetoptError):
        getopt.do_longs([], 'alpha=value', ['alpha'], [])

def test_do_longs_unknown_s0_56():
    with pytest.raises(getopt.GetoptError):
        getopt.do_longs([], 'unknown', ['alpha'], [])

def test_do_longs_appends_to_existing_opts_s0_57():
    opts, args = getopt.do_longs([('-x', '')], 'alpha', ['alpha'], [])
    assert opts == [('-x', ''), ('--alpha', '')]
    assert args == []

def test_do_longs_empty_optarg_s0_58():
    opts, args = getopt.do_longs([], 'alpha=', ['alpha='], [])
    assert opts == [('--alpha', '')]
    assert args == []

def test_long_has_args_exact_no_arg_s0_59():
    has_arg, opt = getopt.long_has_args('alpha', ['alpha'])
    assert has_arg is False
    assert opt == 'alpha'

def test_long_has_args_exact_with_arg_s0_60():
    has_arg, opt = getopt.long_has_args('alpha', ['alpha='])
    assert has_arg is True
    assert opt == 'alpha'

def test_long_has_args_unique_prefix_no_arg_s0_61():
    has_arg, opt = getopt.long_has_args('al', ['alpha'])
    assert has_arg is False
    assert opt == 'alpha'

def test_long_has_args_unique_prefix_with_arg_s0_62():
    has_arg, opt = getopt.long_has_args('al', ['alpha='])
    assert has_arg is True
    assert opt == 'alpha'

def test_long_has_args_unknown_s0_63():
    with pytest.raises(getopt.GetoptError) as excinfo:
        getopt.long_has_args('unknown', ['alpha'])
    assert 'not recognized' in str(excinfo.value)
    assert excinfo.value.opt == 'unknown'

def test_long_has_args_ambiguous_s0_64():
    with pytest.raises(getopt.GetoptError) as excinfo:
        getopt.long_has_args('a', ['alpha', 'alpine'])
    assert 'not a unique prefix' in str(excinfo.value)
    assert excinfo.value.opt == 'a'

def test_long_has_args_exact_match_wins_over_prefix_s0_65():
    has_arg, opt = getopt.long_has_args('alpha', ['alpha', 'alpha='])
    assert has_arg is False
    assert opt == 'alpha'

def test_long_has_args_exact_with_equals_wins_s0_66():
    has_arg, opt = getopt.long_has_args('alpha', ['alpha', 'alpha='])
    assert has_arg is False
    assert opt == 'alpha'

def test_long_has_args_empty_longopts_s0_67():
    with pytest.raises(getopt.GetoptError):
        getopt.long_has_args('alpha', [])

def test_do_shorts_single_flag_s0_68():
    opts, args = getopt.do_shorts([], 'a', 'ab', [])
    assert opts == [('-a', '')]
    assert args == []

def test_do_shorts_multiple_flags_s0_69():
    opts, args = getopt.do_shorts([], 'ab', 'ab', [])
    assert opts == [('-a', ''), ('-b', '')]
    assert args == []

def test_do_shorts_with_arg_attached_s0_70():
    opts, args = getopt.do_shorts([], 'afile', 'a:', [])
    assert opts == [('-a', 'file')]
    assert args == []

def test_do_shorts_with_arg_separate_s0_71():
    opts, args = getopt.do_shorts([], 'a', 'a:', ['file'])
    assert opts == [('-a', 'file')]
    assert args == []

def test_do_shorts_missing_arg_s0_72():
    with pytest.raises(getopt.GetoptError) as excinfo:
        getopt.do_shorts([], 'a', 'a:', [])
    assert 'requires argument' in str(excinfo.value)
    assert excinfo.value.opt == 'a'

def test_do_shorts_unknown_s0_73():
    with pytest.raises(getopt.GetoptError) as excinfo:
        getopt.do_shorts([], 'x', 'ab', [])
    assert 'not recognized' in str(excinfo.value)
    assert excinfo.value.opt == 'x'

def test_do_shorts_appends_to_existing_s0_74():
    opts, args = getopt.do_shorts([('-x', '')], 'a', 'a', [])
    assert opts == [('-x', ''), ('-a', '')]
    assert args == []

def test_do_shorts_empty_optstring_s0_75():
    opts, args = getopt.do_shorts([], '', 'ab', [])
    assert opts == []
    assert args == []

def test_do_shorts_arg_consumes_rest_s0_76():
    opts, args = getopt.do_shorts([], 'afile', 'a:', [])
    assert opts == [('-a', 'file')]
    assert args == []

def test_short_has_arg_no_arg_s0_77():
    assert getopt.short_has_arg('a', 'ab') is False

def test_short_has_arg_with_arg_s0_78():
    assert getopt.short_has_arg('a', 'a:') is True

def test_short_has_arg_middle_s0_79():
    assert getopt.short_has_arg('b', 'ab:') is True

def test_short_has_arg_unknown_s0_80():
    with pytest.raises(getopt.GetoptError) as excinfo:
        getopt.short_has_arg('x', 'ab')
    assert 'not recognized' in str(excinfo.value)
    assert excinfo.value.opt == 'x'

def test_short_has_arg_colon_not_matched_s0_81():
    with pytest.raises(getopt.GetoptError):
        getopt.short_has_arg(':', 'a:')

def test_short_has_arg_empty_shortopts_s0_82():
    with pytest.raises(getopt.GetoptError):
        getopt.short_has_arg('a', '')

def test_short_has_arg_first_char_s0_83():
    assert getopt.short_has_arg('a', 'a') is False

def test_short_has_arg_last_char_s0_84():
    assert getopt.short_has_arg('b', 'ab') is False

# === Segment 1 ===
import getopt

def test_do_longs_multiple_equals_in_opt_s1_1():
    opts, args = getopt.do_longs([], 'alpha=a=b', ['alpha='], [])
    assert opts == [('--alpha', 'a=b')]
    assert args == []

# === Segment 2 ===
import getopt

def test_gettext_fallback_identity_s0_41_s2_1():

    class MyStr(str):
        pass
    original = MyStr('hello')
    result = getopt._(original)
    assert result is original
    assert type(result) is MyStr

# === Segment 3 ===
import getopt

def test_gettext_fallback_identity_preserves_object_s0_41_s3_1():

    class MyStr(str):
        pass
    original = MyStr('hello')
    result = getopt._(original)
    assert result is original
    assert type(result) is MyStr

# === Segment 4 ===
import getopt

def test_gettext_fallback_returns_input_s0_41_s4_1():
    result = getopt._('hello')
    assert result == 'hello'
    assert result is not None

# === Segment 5 ===
import getopt

def test_gettext_fallback_returns_lowercase_unchanged_s5_1():
    result = getopt._('hello')
    assert result == 'hello'

# === Segment 6 ===
import getopt

def test_gettext_fallback_returns_input_unchanged_not_reversed_s6_1():
    result = getopt._('hello')
    assert result == 'hello'

# === Segment 7 ===
import getopt
import subprocess
import sys

def test_main_block_uses_sys_argv_s7_1():
    result = subprocess.run([sys.executable, getopt.__file__, '-a', 'value'], capture_output=True, text=True)
    assert result.returncode == 0, f'Running getopt as __main__ failed: {result.stderr!r}'
    assert 'AttributeError' not in result.stderr
    assert 'argv' not in result.stderr

# === Segment 8 ===
import getopt
import subprocess
import sys

def test_main_block_imports_sys_not_os_s8_1():
    import inspect
    source = inspect.getsource(getopt)
    assert 'import sys, os' not in source
    assert 'import sys' in source

# === Segment 9 ===
import getopt
import subprocess
import sys

def test_main_block_uses_sys_argv_not_aliased_s9_1():
    result = subprocess.run([sys.executable, getopt.__file__, '-a', 'value'], capture_output=True, text=True)
    assert result.returncode == 0, f'Running getopt as __main__ failed: {result.stderr!r}'
    assert 'NameError' not in result.stderr
    assert 'sys' not in result.stderr

# === Segment 10 ===
import getopt
import subprocess
import sys

def test_main_block_sys_is_sys_module_not_argv_list_s10_1():
    result = subprocess.run([sys.executable, getopt.__file__, '-a', 'value'], capture_output=True, text=True)
    assert result.returncode == 0, f'Running getopt as __main__ failed: {result.stderr!r}'
    assert 'AttributeError' not in result.stderr
    assert 'value' in result.stdout

# === Segment 11 ===
import getopt
import subprocess
import sys

def test_main_block_prints_trailing_newline_s11_1():
    result = subprocess.run([sys.executable, getopt.__file__, '-a', 'value'], capture_output=True, text=True)
    assert result.returncode == 0, f'Running getopt as __main__ failed: {result.stderr!r}'
    assert result.stdout.endswith('\n'), f'Expected trailing newline in stdout, got {result.stdout!r}'

# === Segment 12 ===
import getopt
import subprocess
import sys

def test_main_block_uses_getopt_not_gnu_getopt_s12_1():
    result = subprocess.run([sys.executable, getopt.__file__, 'file', '-a', 'value'], capture_output=True, text=True)
    assert result.returncode == 0, f'Running getopt as __main__ failed: {result.stderr!r}'
    assert "'-a'" in result.stdout, f"Expected getopt to leave '-a' unparsed, got {result.stdout!r}"
    assert "('--alpha', 'value')" not in result.stdout

# === Segment 13 ===
import ast
import getopt
import inspect

def test_main_block_print_is_not_wrapped_in_or_none_s13_1():
    source = inspect.getsource(getopt)
    tree = ast.parse(source)
    main_block = None
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test = node.test
            if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and (test.left.id == '__name__') and (len(test.comparators) == 1) and isinstance(test.comparators[0], ast.Constant) and (test.comparators[0].value == '__main__'):
                main_block = node
                break
    assert main_block is not None, 'Could not find __main__ block'
    last_stmt = main_block.body[-1]
    assert isinstance(last_stmt, ast.Expr), f'Expected last statement of __main__ to be an Expr, got {type(last_stmt).__name__}'
    assert not isinstance(last_stmt.value, ast.BoolOp), "The __main__ block's print call is wrapped in a boolean operation (e.g. `or None`), which is the mutation."
    assert isinstance(last_stmt.value, ast.Call), f'Expected a Call expression, got {type(last_stmt.value).__name__}'
    assert isinstance(last_stmt.value.func, ast.Name), f'Expected a Name call, got {type(last_stmt.value.func).__name__}'
    assert last_stmt.value.func.id == 'print', f'Expected call to print, got {last_stmt.value.func.id}'

# === Segment 14 ===
import ast
import getopt
import inspect

def test_main_block_print_is_not_conditional_expression_s14_1():
    source = inspect.getsource(getopt)
    tree = ast.parse(source)
    main_block = None
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test = node.test
            if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and (test.left.id == '__name__') and (len(test.comparators) == 1) and isinstance(test.comparators[0], ast.Constant) and (test.comparators[0].value == '__main__'):
                main_block = node
                break
    assert main_block is not None, 'Could not find __main__ block'
    last_stmt = main_block.body[-1]
    assert isinstance(last_stmt, ast.Expr), f'Expected last statement of __main__ to be an Expr, got {type(last_stmt).__name__}'
    assert not isinstance(last_stmt.value, ast.IfExp), "The __main__ block's print call is wrapped in a conditional expression (e.g. `... if True else None`), which is the mutation."
    assert isinstance(last_stmt.value, ast.Call), f'Expected a Call expression, got {type(last_stmt.value).__name__}'
    assert isinstance(last_stmt.value.func, ast.Name), f'Expected a Name call, got {type(last_stmt.value.func).__name__}'
    assert last_stmt.value.func.id == 'print', f'Expected call to print, got {last_stmt.value.func.id}'

# === Segment 15 ===
import ast
import inspect
import getopt

def test_main_block_print_returns_full_getopt_result_s15_1():
    source = inspect.getsource(getopt)
    tree = ast.parse(source)
    main_block = None
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test = node.test
            if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and (test.left.id == '__name__') and (len(test.comparators) == 1) and isinstance(test.comparators[0], ast.Constant) and (test.comparators[0].value == '__main__'):
                main_block = node
                break
    assert main_block is not None, 'Could not find __main__ block'
    last_stmt = main_block.body[-1]
    assert isinstance(last_stmt, ast.Expr), f'Expected last statement of __main__ to be an Expr, got {type(last_stmt).__name__}'
    call = last_stmt.value
    assert isinstance(call, ast.Call), f'Expected a Call expression, got {type(call).__name__}'
    assert isinstance(call.func, ast.Name) and call.func.id == 'print', 'Expected call to print'
    assert len(call.args) == 1, f'Expected print to have exactly one argument, got {len(call.args)}'
    arg = call.args[0]
    assert not isinstance(arg, ast.Subscript), "The __main__ block's print call indexes the getopt result (e.g. `getopt(...)[0]`), which is the mutation."
    assert isinstance(arg, ast.Call), f'Expected print argument to be a Call, got {type(arg).__name__}'
    assert isinstance(arg.func, ast.Name) and arg.func.id == 'getopt', 'Expected print argument to be a direct call to getopt'

# === Segment 16 ===
import ast
import inspect
import getopt

def test_main_block_print_does_not_index_getopt_result_s16_1():
    source = inspect.getsource(getopt)
    tree = ast.parse(source)
    main_block = None
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test = node.test
            if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and (test.left.id == '__name__') and (len(test.comparators) == 1) and isinstance(test.comparators[0], ast.Constant) and (test.comparators[0].value == '__main__'):
                main_block = node
                break
    assert main_block is not None, 'Could not find __main__ block'
    last_stmt = main_block.body[-1]
    assert isinstance(last_stmt, ast.Expr), f'Expected last statement of __main__ to be an Expr, got {type(last_stmt).__name__}'
    call = last_stmt.value
    assert isinstance(call, ast.Call), f'Expected a Call expression, got {type(call).__name__}'
    assert isinstance(call.func, ast.Name) and call.func.id == 'print', 'Expected call to print'
    assert len(call.args) == 1, f'Expected print to have exactly one argument, got {len(call.args)}'
    arg = call.args[0]
    assert not isinstance(arg, ast.Subscript), "The __main__ block's print call indexes the getopt result (e.g. `getopt(...)[1]`), which is the mutation."
    assert isinstance(arg, ast.Call), f'Expected print argument to be a Call, got {type(arg).__name__}'
    assert isinstance(arg.func, ast.Name) and arg.func.id == 'getopt', 'Expected print argument to be a direct call to getopt'

# === Segment 17 ===
import getopt

def test_gettext_fallback_identity_returns_same_object_s17_1():

    class MyStr(str):
        pass
    original = MyStr('option --%s requires argument')
    result = getopt._(original)
    assert result is original, "gettext fallback should return the input object unchanged; mutation `s + ''` creates a new plain str instead"
    assert type(result) is MyStr

# === Segment 18 ===
import getopt

def test_gettext_fallback_returns_same_object_identity_s18_1():

    class MyStr(str):
        pass
    original = MyStr('option --%s requires argument')
    result = getopt._(original)
    assert result is original, 'gettext fallback should return the input object unchanged; mutation `str(s)` creates a new plain str instead'
    assert type(result) is MyStr

# === Segment 19 ===
import getopt

def test_gettext_fallback_returns_input_not_none_s19_1():
    result = getopt._('option --%s requires argument')
    assert result == 'option --%s requires argument', 'gettext fallback should return the input string unchanged; mutation `return None` returns None instead'
    assert result is not None

# === Segment 20 ===
import getopt

def test_gettext_fallback_returns_input_unchanged_not_uppercased_s20_1():
    result = getopt._('option --%s requires argument')
    assert result == 'option --%s requires argument', 'gettext fallback should return the input string unchanged; mutation `return s.upper()` uppercases it instead'

# === Segment 21 ===
import getopt

def test_gettext_fallback_returns_input_unchanged_not_reversed_s21_1():
    result = getopt._('option --%s requires argument')
    assert result == 'option --%s requires argument', 'gettext fallback should return the input string unchanged; mutation `return s[::-1]` reverses it instead'

# === Segment 22 ===
import getopt

def test_gettext_fallback_returns_input_unchanged_not_empty_string_s22_1():
    result = getopt._('option --%s requires argument')
    assert result == 'option --%s requires argument', "gettext fallback should return the input string unchanged; mutation `return ''` returns an empty string instead"
    assert result != '', 'gettext fallback must not return an empty string'

# === Segment 23 ===
import getopt

def test_gettext_fallback_does_not_double_string_s23_1():
    result = getopt._('option --%s requires argument')
    assert result == 'option --%s requires argument', 'gettext fallback should return the input string unchanged; mutation `return s + s` duplicates it instead'
    assert result != 'option --%s requires argumentoption --%s requires argument'

# === Segment 24 ===
import getopt

def test_gettext_fallback_returns_input_unchanged_not_lowercased_s24_1():
    result = getopt._('Option --%s Requires Argument')
    assert result == 'Option --%s Requires Argument', 'gettext fallback should return the input string unchanged; mutation `s.lower()` lowercases it instead'
    assert result != 'option --%s requires argument'

# === Segment 25 ===
import getopt

def test_gettext_fallback_preserves_leading_and_trailing_whitespace_s25_1():
    original = '  option --%s requires argument  '
    result = getopt._(original)
    assert result == original, 'gettext fallback should return the input string unchanged; mutation `s.strip()` removes surrounding whitespace instead'
    assert result != original.strip()

# === Segment 26 ===
import getopt

def test_gettext_fallback_preserves_internal_spaces_s26_1():
    original = 'option --%s requires argument'
    result = getopt._(original)
    assert result == original, "gettext fallback should return the input string unchanged; mutation `s.replace(' ', '')` removes internal spaces instead"
    assert result != original.replace(' ', '')
