# === Segment 0 ===
import os
import pytest
import getopt as getopt_module
from getopt import GetoptError, error, getopt, gnu_getopt, do_longs, long_has_args, do_shorts, short_has_arg

def test_getopt_error_attributes_s0_1():
    e = GetoptError('some message', 'x')
    assert e.msg == 'some message'
    assert e.opt == 'x'

def test_getopt_error_default_opt_s0_2():
    e = GetoptError('msg')
    assert e.msg == 'msg'
    assert e.opt == ''

def test_getopt_error_str_s0_3():
    e = GetoptError('boom', 'z')
    assert str(e) == 'boom'

def test_getopt_error_args_s0_4():
    e = GetoptError('boom', 'z')
    assert e.args == ('boom', 'z')

def test_getopt_error_args_default_s0_5():
    e = GetoptError('boom')
    assert e.args == ('boom', '')

def test_error_is_getopt_error_s0_6():
    assert error is GetoptError

def test_getopt_error_is_exception_s0_7():
    assert issubclass(GetoptError, Exception)

def test_getopt_empty_args_s0_8():
    assert getopt([], 'a') == ([], [])

def test_getopt_short_option_no_arg_s0_9():
    assert getopt(['-a'], 'a') == ([('-a', '')], [])

def test_getopt_short_option_with_arg_s0_10():
    assert getopt(['-a', 'value'], 'a:') == ([('-a', 'value')], [])

def test_getopt_short_option_attached_arg_s0_11():
    assert getopt(['-avalue'], 'a:') == ([('-a', 'value')], [])

def test_getopt_short_cluster_s0_12():
    assert getopt(['-abc'], 'abc') == ([('-a', ''), ('-b', ''), ('-c', '')], [])

def test_getopt_short_cluster_with_arg_s0_13():
    assert getopt(['-ab', 'val'], 'ab:') == ([('-a', ''), ('-b', 'val')], [])

def test_getopt_short_cluster_arg_attached_s0_14():
    assert getopt(['-abval'], 'ab:') == ([('-a', ''), ('-b', 'val')], [])

def test_getopt_long_option_no_arg_s0_15():
    assert getopt(['--alpha'], '', ['alpha']) == ([('--alpha', '')], [])

def test_getopt_long_option_with_eq_s0_16():
    assert getopt(['--alpha=1'], '', ['alpha=']) == ([('--alpha', '1')], [])

def test_getopt_long_option_with_separate_arg_s0_17():
    assert getopt(['--alpha', '1'], '', ['alpha=']) == ([('--alpha', '1')], [])

def test_getopt_long_option_empty_value_s0_18():
    assert getopt(['--alpha='], '', ['alpha=']) == ([('--alpha', '')], [])

def test_getopt_longopts_as_str_s0_19():
    assert getopt(['--alpha=1'], '', 'alpha=') == ([('--alpha', '1')], [])

def test_getopt_longopts_as_tuple_s0_20():
    assert getopt(['--alpha=1'], '', ('alpha=',)) == ([('--alpha', '1')], [])

def test_getopt_longopts_as_generator_s0_21():
    gen = (x for x in ['alpha='])
    assert getopt(['--alpha=1'], '', gen) == ([('--alpha', '1')], [])

def test_getopt_double_dash_terminator_s0_22():
    assert getopt(['--', '-x'], 'x') == ([], ['-x'])

def test_getopt_double_dash_terminator_empty_rest_s0_23():
    assert getopt(['--'], 'x') == ([], [])

def test_getopt_lone_dash_s0_24():
    assert getopt(['-'], 'a') == ([], ['-'])

def test_getopt_lone_dash_with_rest_s0_25():
    assert getopt(['-', '-a'], 'a') == ([], ['-', '-a'])

def test_getopt_non_option_first_s0_26():
    assert getopt(['file', '-a'], 'a') == ([], ['file', '-a'])

def test_getopt_stops_at_first_non_option_s0_27():
    assert getopt(['-a', 'file', '-b'], 'ab') == ([('-a', '')], ['file', '-b'])

def test_getopt_multiple_options_s0_28():
    assert getopt(['-a', '-b'], 'ab') == ([('-a', ''), ('-b', '')], [])

def test_getopt_mixed_short_long_s0_29():
    result = getopt(['-a', '--beta=2'], 'a', ['beta='])
    assert result == ([('-a', ''), ('--beta', '2')], [])

def test_getopt_returns_lists_s0_30():
    opts, args = getopt(['-a'], 'a')
    assert isinstance(opts, list)
    assert isinstance(args, list)

def test_getopt_unknown_short_option_s0_31():
    with pytest.raises(GetoptError) as exc:
        getopt(['-x'], 'a')
    assert exc.value.opt == 'x'

def test_getopt_unknown_long_option_s0_32():
    with pytest.raises(GetoptError) as exc:
        getopt(['--nope'], '', ['alpha'])
    assert exc.value.opt == 'nope'

def test_getopt_missing_short_arg_s0_33():
    with pytest.raises(GetoptError) as exc:
        getopt(['-a'], 'a:')
    assert exc.value.opt == 'a'

def test_getopt_missing_long_arg_s0_34():
    with pytest.raises(GetoptError) as exc:
        getopt(['--alpha'], '', ['alpha='])
    assert exc.value.opt == 'alpha'

def test_getopt_long_unexpected_arg_s0_35():
    with pytest.raises(GetoptError) as exc:
        getopt(['--alpha=1'], '', ['alpha'])
    assert exc.value.opt == 'alpha'

def test_getopt_ambiguous_long_prefix_s0_36():
    with pytest.raises(GetoptError) as exc:
        getopt(['--al'], '', ['alpha', 'alpine'])
    assert exc.value.opt == 'al'

def test_long_has_args_exact_no_arg_s0_37():
    assert long_has_args('alpha', ['alpha']) == (False, 'alpha')

def test_long_has_args_exact_with_arg_s0_38():
    assert long_has_args('alpha', ['alpha=']) == (True, 'alpha')

def test_long_has_args_unique_prefix_no_arg_s0_39():
    assert long_has_args('al', ['alpha']) == (False, 'alpha')

def test_long_has_args_unique_prefix_with_arg_s0_40():
    assert long_has_args('al', ['alpha=']) == (True, 'alpha')

def test_long_has_args_not_found_s0_41():
    with pytest.raises(GetoptError) as exc:
        long_has_args('zzz', ['alpha'])
    assert exc.value.opt == 'zzz'

def test_long_has_args_ambiguous_s0_42():
    with pytest.raises(GetoptError) as exc:
        long_has_args('al', ['alpha', 'alpine'])
    assert exc.value.opt == 'al'

def test_long_has_args_exact_match_wins_over_prefix_s0_43():
    assert long_has_args('alpha', ['alpha', 'alpha=']) == (False, 'alpha')

def test_long_has_args_exact_with_eq_wins_s0_44():
    assert long_has_args('alpha', ['alpha=', 'alphabet']) == (True, 'alpha')

def test_do_longs_with_eq_s0_45():
    opts, args = do_longs([], 'alpha=1', ['alpha='], [])
    assert opts == [('--alpha', '1')]
    assert args == []

def test_do_longs_without_eq_uses_next_arg_s0_46():
    opts, args = do_longs([], 'alpha', ['alpha='], ['1'])
    assert opts == [('--alpha', '1')]
    assert args == []

def test_do_longs_no_arg_option_s0_47():
    opts, args = do_longs([], 'alpha', ['alpha'], [])
    assert opts == [('--alpha', '')]
    assert args == []

def test_do_longs_mutates_opts_s0_48():
    opts = [('-x', '')]
    result_opts, _ = do_longs(opts, 'alpha', ['alpha'], [])
    assert result_opts is opts
    assert opts == [('-x', ''), ('--alpha', '')]

def test_do_longs_missing_arg_s0_49():
    with pytest.raises(GetoptError) as exc:
        do_longs([], 'alpha', ['alpha='], [])
    assert exc.value.opt == 'alpha'

def test_do_longs_unexpected_arg_s0_50():
    with pytest.raises(GetoptError) as exc:
        do_longs([], 'alpha=1', ['alpha'], [])
    assert exc.value.opt == 'alpha'

def test_do_longs_returns_args_remainder_s0_51():
    opts, args = do_longs([], 'alpha', ['alpha='], ['1', '2', '3'])
    assert opts == [('--alpha', '1')]
    assert args == ['2', '3']

def test_do_longs_prefix_match_s0_52():
    opts, args = do_longs([], 'al=1', ['alpha='], [])
    assert opts == [('--alpha', '1')]

def test_do_shorts_single_no_arg_s0_53():
    opts, args = do_shorts([], 'a', 'a', [])
    assert opts == [('-a', '')]
    assert args == []

def test_do_shorts_single_with_arg_separate_s0_54():
    opts, args = do_shorts([], 'a', 'a:', ['val'])
    assert opts == [('-a', 'val')]
    assert args == []

def test_do_shorts_single_with_arg_attached_s0_55():
    opts, args = do_shorts([], 'aval', 'a:', [])
    assert opts == [('-a', 'val')]
    assert args == []

def test_do_shorts_cluster_s0_56():
    opts, args = do_shorts([], 'abc', 'abc', [])
    assert opts == [('-a', ''), ('-b', ''), ('-c', '')]

def test_do_shorts_cluster_with_arg_s0_57():
    opts, args = do_shorts([], 'ab', 'ab:', ['val'])
    assert opts == [('-a', ''), ('-b', 'val')]

def test_do_shorts_mutates_opts_s0_58():
    opts = [('-x', '')]
    result_opts, _ = do_shorts(opts, 'a', 'a', [])
    assert result_opts is opts
    assert opts == [('-x', ''), ('-a', '')]

def test_do_shorts_missing_arg_s0_59():
    with pytest.raises(GetoptError) as exc:
        do_shorts([], 'a', 'a:', [])
    assert exc.value.opt == 'a'

def test_do_shorts_unknown_option_s0_60():
    with pytest.raises(GetoptError) as exc:
        do_shorts([], 'x', 'a', [])
    assert exc.value.opt == 'x'

def test_do_shorts_returns_args_remainder_s0_61():
    opts, args = do_shorts([], 'a', 'a:', ['val', 'extra'])
    assert opts == [('-a', 'val')]
    assert args == ['extra']

def test_short_has_arg_true_s0_62():
    assert short_has_arg('a', 'a:') is True

def test_short_has_arg_false_s0_63():
    assert short_has_arg('a', 'a') is False

def test_short_has_arg_false_when_followed_by_other_s0_64():
    assert short_has_arg('a', 'ab') is False

def test_short_has_arg_true_in_middle_s0_65():
    assert short_has_arg('b', 'ab:') is True

def test_short_has_arg_not_found_s0_66():
    with pytest.raises(GetoptError) as exc:
        short_has_arg('x', 'a')
    assert exc.value.opt == 'x'

def test_short_has_arg_colon_not_option_s0_67():
    with pytest.raises(GetoptError):
        short_has_arg(':', 'a:')

def test_gnu_getopt_empty_args_s0_68():
    assert gnu_getopt([], 'a') == ([], [])

def test_gnu_getopt_simple_short_s0_69():
    assert gnu_getopt(['-a'], 'a') == ([('-a', '')], [])

def test_gnu_getopt_interleaved_s0_70():
    opts, args = gnu_getopt(['file', '-a', 'x'], 'a')
    assert opts == [('-a', '')]
    assert args == ['file', 'x']

def test_gnu_getopt_interleaved_multiple_s0_71():
    opts, args = gnu_getopt(['f1', '-a', 'f2', '-b', 'f3'], 'ab')
    assert opts == [('-a', ''), ('-b', '')]
    assert args == ['f1', 'f2', 'f3']

def test_gnu_getopt_double_dash_terminator_s0_72():
    opts, args = gnu_getopt(['-a', '--', '-b'], 'ab')
    assert opts == [('-a', '')]
    assert args == ['-b']

def test_gnu_getopt_double_dash_keeps_rest_s0_73():
    opts, args = gnu_getopt(['--', 'x', '-b'], 'ab')
    assert opts == []
    assert args == ['x', '-b']

def test_gnu_getopt_lone_dash_is_non_option_s0_74():
    opts, args = gnu_getopt(['-'], 'a')
    assert opts == []
    assert args == ['-']

def test_gnu_getopt_lone_dash_interleaved_s0_75():
    opts, args = gnu_getopt(['-a', '-', '-b'], 'ab')
    assert opts == [('-a', ''), ('-b', '')]
    assert args == ['-']

def test_gnu_getopt_long_option_s0_76():
    opts, args = gnu_getopt(['--alpha=1'], '', ['alpha='])
    assert opts == [('--alpha', '1')]
    assert args == []

def test_gnu_getopt_longopts_as_str_s0_77():
    assert gnu_getopt(['--alpha=1'], 'a', 'alpha=') == ([('--alpha', '1')], [])

def test_gnu_getopt_longopts_as_tuple_s0_78():
    assert gnu_getopt(['--alpha=1'], 'a', ('alpha=',)) == ([('--alpha', '1')], [])

def test_gnu_getopt_returns_lists_s0_79():
    opts, args = gnu_getopt(['-a'], 'a')
    assert isinstance(opts, list)
    assert isinstance(args, list)

def test_gnu_getopt_plus_prefix_stripped_s0_80():
    opts, args = gnu_getopt(['file', '-a'], '+a')
    assert opts == []
    assert args == ['file', '-a']

def test_gnu_getopt_plus_prefix_options_first_s0_81():
    opts, args = gnu_getopt(['-a', 'file', '-b'], '+ab')
    assert opts == [('-a', '')]
    assert args == ['file', '-b']

def test_gnu_getopt_plus_prefix_parses_options_s0_82():
    opts, args = gnu_getopt(['-a'], '+a')
    assert opts == [('-a', '')]
    assert args == []

def test_gnu_getopt_posixly_correct_s0_83(monkeypatch):
    monkeypatch.setenv('POSIXLY_CORRECT', '1')
    opts, args = gnu_getopt(['file', '-a'], 'a')
    assert opts == []
    assert args == ['file', '-a']

def test_gnu_getopt_posixly_correct_options_first_s0_84(monkeypatch):
    monkeypatch.setenv('POSIXLY_CORRECT', '1')
    opts, args = gnu_getopt(['-a', 'file', '-b'], 'ab')
    assert opts == [('-a', '')]
    assert args == ['file', '-b']

def test_gnu_getopt_posixly_correct_empty_s0_85(monkeypatch):
    monkeypatch.delenv('POSIXLY_CORRECT', raising=False)
    opts, args = gnu_getopt(['file', '-a'], 'a')
    assert opts == [('-a', '')]
    assert args == ['file']

def test_gnu_getopt_plus_overrides_posixly_correct_s0_86(monkeypatch):
    monkeypatch.setenv('POSIXLY_CORRECT', '1')
    opts, args = gnu_getopt(['file', '-a'], '+a')
    assert opts == []
    assert args == ['file', '-a']

def test_gnu_getopt_unknown_short_s0_87():
    with pytest.raises(GetoptError) as exc:
        gnu_getopt(['-x'], 'a')
    assert exc.value.opt == 'x'

def test_gnu_getopt_unknown_long_s0_88():
    with pytest.raises(GetoptError) as exc:
        gnu_getopt(['--nope'], '', ['alpha'])
    assert exc.value.opt == 'nope'

def test_gnu_getopt_missing_short_arg_s0_89():
    with pytest.raises(GetoptError) as exc:
        gnu_getopt(['-a'], 'a:')
    assert exc.value.opt == 'a'

def test_gnu_getopt_missing_long_arg_s0_90():
    with pytest.raises(GetoptError) as exc:
        gnu_getopt(['--alpha'], '', ['alpha='])
    assert exc.value.opt == 'alpha'

def test_gnu_getopt_ambiguous_prefix_s0_91():
    with pytest.raises(GetoptError) as exc:
        gnu_getopt(['--al'], '', ['alpha', 'alpine'])
    assert exc.value.opt == 'al'

def test_all_exports_s0_92():
    assert set(getopt_module.__all__) == {'GetoptError', 'error', 'getopt', 'gnu_getopt'}

def test_getopt_does_not_mutate_input_args_s0_93():
    args = ['-a', 'file']
    original = list(args)
    getopt(args, 'a')
    assert args == original

def test_gnu_getopt_does_not_mutate_input_args_s0_94():
    args = ['file', '-a']
    original = list(args)
    gnu_getopt(args, 'a')
    assert args == original

def test_getopt_does_not_mutate_longopts_s0_95():
    longopts = ['alpha=']
    original = list(longopts)
    getopt(['--alpha=1'], 'a', longopts)
    assert longopts == original

def test_gnu_getopt_does_not_mutate_longopts_s0_96():
    longopts = ['alpha=']
    original = list(longopts)
    gnu_getopt(['--alpha=1'], 'a', longopts)
    assert longopts == original

def test_getopt_default_longopts_s0_97():
    assert getopt(['-a'], 'a') == ([('-a', '')], [])
    assert getopt(['-a'], 'a') == ([('-a', '')], [])

def test_getopt_long_option_requires_double_dash_s0_98():
    with pytest.raises(GetoptError):
        getopt(['-alpha'], 'a')
