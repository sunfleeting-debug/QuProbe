# === Segment 0 ===
import os
import pytest
from getopt import gnu_getopt, GetoptError

def test_gnu_getopt_longopts_str_s0_1():
    opts, args = gnu_getopt(['--foo', 'bar'], '', 'foo')
    assert opts == [('--foo', '')]
    assert args == ['bar']

def test_gnu_getopt_longopts_iterable_s0_2():
    opts, args = gnu_getopt(['--foo', 'bar'], '', ('foo',))
    assert opts == [('--foo', '')]
    assert args == ['bar']

def test_gnu_getopt_plus_prefix_s0_3():
    opts, args = gnu_getopt(['-a', 'foo', '-b'], '+ab')
    assert opts == [('-a', '')]
    assert args == ['foo', '-b']

def test_gnu_getopt_posixly_correct_s0_4(monkeypatch):
    monkeypatch.setenv('POSIXLY_CORRECT', '1')
    opts, args = gnu_getopt(['-a', 'foo', '-b'], 'ab')
    assert opts == [('-a', '')]
    assert args == ['foo', '-b']

def test_gnu_getopt_default_intermixed_s0_5():
    opts, args = gnu_getopt(['-a', 'foo', '-b'], 'ab')
    assert opts == [('-a', ''), ('-b', '')]
    assert args == ['foo']

def test_gnu_getopt_double_dash_s0_6():
    opts, args = gnu_getopt(['-a', '--', '-b', 'foo'], 'ab')
    assert opts == [('-a', '')]
    assert args == ['-b', 'foo']

def test_gnu_getopt_long_option_s0_7():
    opts, args = gnu_getopt(['--foo=bar', 'baz'], '', ['foo='])
    assert opts == [('--foo', 'bar')]
    assert args == ['baz']

def test_gnu_getopt_short_option_s0_8():
    opts, args = gnu_getopt(['-a', 'baz'], 'a')
    assert opts == [('-a', '')]
    assert args == ['baz']

def test_gnu_getopt_non_option_all_options_first_s0_9():
    opts, args = gnu_getopt(['-a', 'foo', '-b'], '+ab')
    assert opts == [('-a', '')]
    assert args == ['foo', '-b']

def test_gnu_getopt_non_option_intermixed_s0_10():
    opts, args = gnu_getopt(['foo', '-a', 'bar'], 'a')
    assert opts == [('-a', '')]
    assert args == ['foo', 'bar']

def test_gnu_getopt_empty_args_s0_11():
    opts, args = gnu_getopt([], 'a')
    assert opts == []
    assert args == []

# === Segment 1 ===
import pytest
from getopt import GetoptError, long_has_args

def test_long_has_args_unrecognized_option_s1_1():
    with pytest.raises(GetoptError) as excinfo:
        long_has_args('nonexistent', ['foo', 'bar'])
    assert 'option --nonexistent not recognized' in str(excinfo.value)
    assert excinfo.value.opt == 'nonexistent'

def test_long_has_args_exact_match_no_arg_s1_2():
    has_arg, match = long_has_args('foo', ['foo', 'bar'])
    assert has_arg is False
    assert match == 'foo'

def test_long_has_args_exact_match_with_arg_s1_3():
    has_arg, match = long_has_args('foo', ['foo=', 'bar'])
    assert has_arg is True
    assert match == 'foo'

def test_long_has_args_ambiguous_prefix_s1_4():
    with pytest.raises(GetoptError) as excinfo:
        long_has_args('fo', ['foo', 'foobar'])
    assert 'option --fo not a unique prefix' in str(excinfo.value)
    assert excinfo.value.opt == 'fo'

def test_long_has_args_unique_prefix_no_arg_s1_5():
    has_arg, match = long_has_args('fo', ['foo', 'bar'])
    assert has_arg is False
    assert match == 'foo'

def test_long_has_args_unique_prefix_with_arg_s1_6():
    has_arg, match = long_has_args('fo', ['foo=', 'bar'])
    assert has_arg is True
    assert match == 'foo'

# === Segment 2 ===
import pytest
from getopt import GetoptError, do_longs

def test_do_longs_requires_argument_but_no_args_s2_1():
    with pytest.raises(GetoptError) as excinfo:
        do_longs([], 'foo', ['foo='], [])
    assert 'requires argument' in str(excinfo.value)
    assert excinfo.value.opt == 'foo'

def test_do_longs_requires_argument_consumes_next_arg_s2_2():
    opts, args = do_longs([], 'foo', ['foo='], ['bar', 'baz'])
    assert opts == [('--foo', 'bar')]
    assert args == ['baz']

def test_do_longs_must_not_have_argument_s2_3():
    with pytest.raises(GetoptError) as excinfo:
        do_longs([], 'foo=bar', ['foo'], [])
    assert 'must not have an argument' in str(excinfo.value)
    assert excinfo.value.opt == 'foo'

# === Segment 3 ===
import pytest
from getopt import getopt, GetoptError

def test_getopt_longopts_as_string_s3_1():
    opts, args = getopt(['--foo'], '', 'foo')
    assert opts == [('--foo', '')]
    assert args == []

def test_getopt_longopts_iterable_converted_to_list_s3_2():
    opts, args = getopt(['--foo'], '', ('foo',))
    assert opts == [('--foo', '')]
    assert args == []

def test_getopt_empty_args_returns_empty_s3_3():
    opts, args = getopt([], 'a')
    assert opts == []
    assert args == []

def test_getopt_dash_only_stops_parsing_s3_4():
    opts, args = getopt(['-', 'x'], 'a')
    assert opts == []
    assert args == ['-', 'x']

def test_getopt_double_dash_terminator_s3_5():
    opts, args = getopt(['--', '-a', 'b'], 'a')
    assert opts == []
    assert args == ['-a', 'b']

def test_getopt_long_option_dispatch_s3_6():
    opts, args = getopt(['--foo', 'bar'], '', ['foo'])
    assert opts == [('--foo', '')]
    assert args == ['bar']

def test_getopt_short_option_dispatch_s3_7():
    opts, args = getopt(['-a', 'b'], 'a')
    assert opts == [('-a', '')]
    assert args == ['b']

def test_getopt_returns_after_loop_s3_8():
    opts, args = getopt(['-a', 'file'], 'a')
    assert opts == [('-a', '')]
    assert args == ['file']

def test_getopt_mixed_long_and_short_s3_9():
    opts, args = getopt(['-a', '--foo', 'x'], 'a', ['foo'])
    assert opts == [('-a', ''), ('--foo', '')]
    assert args == ['x']

def test_getopt_long_option_with_argument_s3_10():
    opts, args = getopt(['--foo=bar'], '', ['foo='])
    assert opts == [('--foo', 'bar')]
    assert args == []

def test_getopt_short_option_with_argument_s3_11():
    opts, args = getopt(['-a', 'val'], 'a:')
    assert opts == [('-a', 'val')]
    assert args == []

def test_getopt_unknown_long_option_raises_s3_12():
    with pytest.raises(GetoptError):
        getopt(['--unknown'], '', ['foo'])

def test_getopt_unknown_short_option_raises_s3_13():
    with pytest.raises(GetoptError):
        getopt(['-z'], 'a')

def test_getopt_longopts_default_empty_list_s3_14():
    opts, args = getopt(['-a'], 'a')
    assert opts == [('-a', '')]
    assert args == []

# === Segment 4 ===
import pytest
from getopt import GetoptError, do_shorts

def test_do_shorts_raises_when_argument_missing_s4_1():
    with pytest.raises(GetoptError) as excinfo:
        do_shorts([], 'a', 'a:', [])
    assert 'option -a requires argument' in str(excinfo.value)
    assert excinfo.value.opt == 'a'

def test_do_shorts_consumes_next_arg_when_required_s4_2():
    opts, args = do_shorts([], 'a', 'a:', ['value'])
    assert opts == [('-a', 'value')]
    assert args == []

def test_do_shorts_no_argument_option_s4_3():
    opts, args = do_shorts([], 'b', 'b', [])
    assert opts == [('-b', '')]
    assert args == []

def test_do_shorts_multiple_options_with_argument_s4_4():
    opts, args = do_shorts([], 'ab', 'a:b', [])
    assert opts == [('-a', 'b')]
    assert args == []
