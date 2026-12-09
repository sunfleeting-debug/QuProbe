# === Segment 0 ===
import pytest
import getopt
from getopt import GetoptError, long_has_args

def test_long_has_args_exact_match_s0_1():
    assert long_has_args('help', ['help', 'help=']) == (False, 'help')

def test_long_has_args_exact_match_with_equals_s0_2():
    assert long_has_args('help', ['help=', 'helpful']) == (True, 'help')

def test_long_has_args_unique_prefix_without_arg_s0_3():
    assert long_has_args('he', ['help', 'world']) == (False, 'help')

def test_long_has_args_unique_prefix_with_arg_s0_4():
    assert long_has_args('he', ['help=', 'world']) == (True, 'help')

def test_long_has_args_not_recognized_s0_5():
    with pytest.raises(GetoptError) as excinfo:
        long_has_args('zzz', ['help', 'world'])
    assert excinfo.value.opt == 'zzz'
    assert 'not recognized' in excinfo.value.msg

def test_long_has_args_not_unique_prefix_s0_6():
    with pytest.raises(GetoptError) as excinfo:
        long_has_args('he', ['help', 'hello'])
    assert excinfo.value.opt == 'he'
    assert 'not a unique prefix' in excinfo.value.msg

# === Segment 1 ===
import pytest
from getopt import do_longs, long_has_args, GetoptError

def test_do_longs_with_equals_and_arg_s1_1():
    longopts = ['foo=']
    opts, args = do_longs([], 'foo=bar', longopts, [])
    assert opts == [('--foo', 'bar')]
    assert args == []

def test_do_longs_without_equals_requires_arg_from_args_s1_2():
    longopts = ['foo=']
    opts, args = do_longs([], 'foo', longopts, ['bar', 'baz'])
    assert opts == [('--foo', 'bar')]
    assert args == ['baz']

def test_do_longs_without_equals_missing_arg_raises_s1_3():
    longopts = ['foo=']
    with pytest.raises(GetoptError):
        do_longs([], 'foo', longopts, [])

def test_do_longs_no_arg_with_equals_raises_s1_4():
    longopts = ['foo']
    with pytest.raises(GetoptError):
        do_longs([], 'foo=bar', longopts, [])

def test_do_longs_no_arg_no_equals_s1_5():
    longopts = ['foo']
    opts, args = do_longs([], 'foo', longopts, ['bar'])
    assert opts == [('--foo', '')]
    assert args == ['bar']

# === Segment 2 ===
import getopt as getopt_module
import pytest

def test_getopt_longopts_as_string_s2_1(monkeypatch):
    calls = []

    def fake_do_longs(opts, opt, longopts, args):
        calls.append((opts, opt, longopts, args))
        return (opts + [('--' + opt, '')], args)
    monkeypatch.setattr(getopt_module, 'do_longs', fake_do_longs)
    opts, args = getopt_module.getopt(['--foo', 'bar'], '', 'foo')
    assert opts == [('--foo', '')]
    assert args == ['bar']
    assert calls == [([], 'foo', ['foo'], ['bar'])]

def test_getopt_longopts_iterable_s2_2(monkeypatch):
    calls = []

    def fake_do_longs(opts, opt, longopts, args):
        calls.append((opts, opt, longopts, args))
        return (opts + [('--' + opt, '')], args)
    monkeypatch.setattr(getopt_module, 'do_longs', fake_do_longs)
    opts, args = getopt_module.getopt(['--foo', 'bar'], '', ('foo',))
    assert opts == [('--foo', '')]
    assert args == ['bar']
    assert calls == [([], 'foo', ['foo'], ['bar'])]

def test_getopt_double_dash_terminator_s2_3(monkeypatch):

    def fail_do_longs(*a, **k):
        raise AssertionError('do_longs should not be called')

    def fail_do_shorts(*a, **k):
        raise AssertionError('do_shorts should not be called')
    monkeypatch.setattr(getopt_module, 'do_longs', fail_do_longs)
    monkeypatch.setattr(getopt_module, 'do_shorts', fail_do_shorts)
    opts, args = getopt_module.getopt(['--', '-x', 'foo'], 'x', [])
    assert opts == []
    assert args == ['-x', 'foo']

def test_getopt_short_option_s2_4(monkeypatch):
    calls = []

    def fake_do_shorts(opts, opt, shortopts, args):
        calls.append((opts, opt, shortopts, args))
        return (opts + [('-' + opt, '')], args)
    monkeypatch.setattr(getopt_module, 'do_shorts', fake_do_shorts)
    opts, args = getopt_module.getopt(['-x', 'foo'], 'x', [])
    assert opts == [('-x', '')]
    assert args == ['foo']
    assert calls == [([], 'x', 'x', ['foo'])]

def test_getopt_no_options_s2_5():
    opts, args = getopt_module.getopt(['foo', 'bar'], 'x', [])
    assert opts == []
    assert args == ['foo', 'bar']

def test_getopt_single_dash_stops_parsing_s2_6():
    opts, args = getopt_module.getopt(['-', 'foo'], 'x', [])
    assert opts == []
    assert args == ['-', 'foo']

# === Segment 3 ===
import pytest
from getopt import GetoptError, getopt

def test_do_shorts_requires_argument_no_args_s3_1():
    with pytest.raises(GetoptError):
        getopt(['-a'], 'a:')

def test_do_shorts_requires_argument_from_args_s3_2():
    opts, args = getopt(['-a', 'value'], 'a:')
    assert opts == [('-a', 'value')]
    assert args == []

def test_do_shorts_requires_argument_inline_s3_3():
    opts, args = getopt(['-avalue'], 'a:')
    assert opts == [('-a', 'value')]
    assert args == []

def test_do_shorts_no_argument_s3_4():
    opts, args = getopt(['-a'], 'a')
    assert opts == [('-a', '')]
    assert args == []

def test_do_shorts_multiple_options_s3_5():
    opts, args = getopt(['-ab'], 'ab')
    assert opts == [('-a', ''), ('-b', '')]
    assert args == []
