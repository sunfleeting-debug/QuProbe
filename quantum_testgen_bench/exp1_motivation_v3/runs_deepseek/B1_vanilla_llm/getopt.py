import os
import pytest
from getopt import getopt, gnu_getopt, GetoptError, error, do_longs, do_shorts, long_has_args, short_has_arg


# ---------------------------------------------------------------------------
# GetoptError / error
# ---------------------------------------------------------------------------

def test_getopt_error_is_exception():
    assert issubclass(GetoptError, Exception)


def test_error_is_getopt_error():
    assert error is GetoptError


def test_getopt_error_str():
    e = GetoptError("some message", "x")
    assert str(e) == "some message"


def test_getopt_error_attributes():
    e = GetoptError("msg", "opt")
    assert e.msg == "msg"
    assert e.opt == "opt"


def test_getopt_error_default_opt():
    e = GetoptError("msg")
    assert e.opt == ""


def test_getopt_error_args():
    e = GetoptError("msg", "opt")
    assert e.args == ("msg", "opt")


# ---------------------------------------------------------------------------
# getopt - basic short options
# ---------------------------------------------------------------------------

def test_getopt_empty():
    assert getopt([], "a") == ([], [])


def test_getopt_simple_short_flag():
    assert getopt(["-a"], "a") == ([("-a", "")], [])


def test_getopt_multiple_short_flags():
    assert getopt(["-a", "-b"], "ab") == ([("-a", ""), ("-b", "")], [])


def test_getopt_combined_short_flags():
    assert getopt(["-ab"], "ab") == ([("-a", ""), ("-b", "")], [])


def test_getopt_short_with_arg():
    assert getopt(["-a", "value"], "a:") == ([("-a", "value")], [])


def test_getopt_short_with_attached_arg():
    assert getopt(["-avalue"], "a:") == ([("-a", "value")], [])


def test_getopt_short_with_arg_combined():
    assert getopt(["-abvalue"], "ab:") == ([("-a", ""), ("-b", "value")], [])


def test_getopt_stops_at_non_option():
    assert getopt(["-a", "foo", "-b"], "ab") == ([("-a", "")], ["foo", "-b"])


def test_getopt_double_dash_terminator():
    assert getopt(["-a", "--", "-b"], "ab") == ([("-a", "")], ["-b"])


def test_getopt_single_dash_is_arg():
    assert getopt(["-"], "a") == ([], ["-"])


def test_getopt_single_dash_then_options():
    assert getopt(["-", "-a"], "a") == ([], ["-", "-a"])


def test_getopt_unknown_short_raises():
    with pytest.raises(GetoptError):
        getopt(["-x"], "a")


def test_getopt_short_missing_arg_raises():
    with pytest.raises(GetoptError):
        getopt(["-a"], "a:")


def test_getopt_short_missing_arg_error_opt():
    try:
        getopt(["-a"], "a:")
    except GetoptError as e:
        assert e.opt == "a"
    else:
        pytest.fail("expected GetoptError")


# ---------------------------------------------------------------------------
# getopt - long options
# ---------------------------------------------------------------------------

def test_getopt_long_flag():
    assert getopt(["--alpha"], "", ["alpha"]) == ([("--alpha", "")], [])


def test_getopt_long_with_arg_separate():
    assert getopt(["--alpha", "value"], "", ["alpha="]) == ([("--alpha", "value")], [])


def test_getopt_long_with_arg_equals():
    assert getopt(["--alpha=value"], "", ["alpha="]) == ([("--alpha", "value")], [])


def test_getopt_long_with_empty_arg_equals():
    assert getopt(["--alpha="], "", ["alpha="]) == ([("--alpha", "")], [])


def test_getopt_long_unknown_raises():
    with pytest.raises(GetoptError):
        getopt(["--unknown"], "", ["alpha"])


def test_getopt_long_missing_arg_raises():
    with pytest.raises(GetoptError):
        getopt(["--alpha"], "", ["alpha="])


def test_getopt_long_unexpected_arg_raises():
    with pytest.raises(GetoptError):
        getopt(["--alpha=value"], "", ["alpha"])


def test_getopt_long_prefix_match():
    assert getopt(["--al"], "", ["alpha"]) == ([("--alpha", "")], [])


def test_getopt_long_prefix_match_with_arg():
    assert getopt(["--al", "v"], "", ["alpha="]) == ([("--alpha", "v")], [])


def test_getopt_long_ambiguous_prefix_raises():
    with pytest.raises(GetoptError):
        getopt(["--al"], "", ["alpha", "alpine"])


def test_getopt_long_exact_match_wins_over_prefix():
    # "alpha" is exact match even though "alpine" also starts with "al"
    assert getopt(["--alpha"], "", ["alpha", "alpine"]) == ([("--alpha", "")], [])


def test_getopt_longopts_as_string():
    assert getopt(["--alpha"], "", "alpha") == ([("--alpha", "")], [])


def test_getopt_longopts_as_tuple():
    assert getopt(["--alpha"], "", ("alpha",)) == ([("--alpha", "")], [])


def test_getopt_longopts_as_generator():
    assert getopt(["--alpha"], "", (x for x in ["alpha"])) == ([("--alpha", "")], [])


def test_getopt_mixed_short_long():
    result = getopt(["-a", "--beta", "x"], "a", ["beta="])
    assert result == ([("-a", ""), ("--beta", "x")], [])


def test_getopt_long_double_dash_terminator():
    assert getopt(["--", "--alpha"], "", ["alpha"]) == ([], ["--alpha"])


# ---------------------------------------------------------------------------
# gnu_getopt
# ---------------------------------------------------------------------------

def test_gnu_getopt_empty():
    assert gnu_getopt([], "a") == ([], [])


def test_gnu_getopt_simple():
    assert gnu_getopt(["-a"], "a") == ([("-a", "")], [])


def test_gnu_getopt_permutes_args():
    assert gnu_getopt(["foo", "-a"], "a") == ([("-a", "")], ["foo"])


def test_gnu_getopt_permutes_multiple():
    result = gnu_getopt(["foo", "-a", "bar", "-b"], "ab")
    assert result == ([("-a", ""), ("-b", "")], ["foo", "bar"])


def test_gnu_getopt_double_dash_terminator():
    assert gnu_getopt(["-a", "--", "-b"], "ab") == ([("-a", "")], ["-b"])


def test_gnu_getopt_double_dash_keeps_rest():
    assert gnu_getopt(["--", "-a", "foo"], "a") == ([], ["-a", "foo"])


def test_gnu_getopt_plus_prefix_stops_at_first_non_option():
    assert gnu_getopt(["-a", "foo", "-b"], "+ab") == ([("-a", "")], ["foo", "-b"])


def test_gnu_getopt_posixly_correct(monkeypatch):
    monkeypatch.setenv("POSIXLY_CORRECT", "1")
    assert gnu_getopt(["-a", "foo", "-b"], "ab") == ([("-a", "")], ["foo", "-b"])


def test_gnu_getopt_posixly_correct_unset(monkeypatch):
    monkeypatch.delenv("POSIXLY_CORRECT", raising=False)
    assert gnu_getopt(["foo", "-a"], "a") == ([("-a", "")], ["foo"])


def test_gnu_getopt_long_options():
    assert gnu_getopt(["--alpha", "x"], "", ["alpha="]) == ([("--alpha", "x")], [])


def test_gnu_getopt_longopts_as_string():
    assert gnu_getopt(["--alpha"], "", "alpha") == ([("--alpha", "")], [])


def test_gnu_getopt_unknown_short_raises():
    with pytest.raises(GetoptError):
        gnu_getopt(["-x"], "a")


def test_gnu_getopt_unknown_long_raises():
    with pytest.raises(GetoptError):
        gnu_getopt(["--unknown"], "", ["alpha"])


def test_gnu_getopt_single_dash_is_arg():
    assert gnu_getopt(["-"], "a") == ([], ["-"])


# ---------------------------------------------------------------------------
# do_longs
# ---------------------------------------------------------------------------

def test_do_longs_flag():
    assert do_longs([], "alpha", ["alpha"], []) == ([("--alpha", "")], [])


def test_do_longs_with_equals():
    assert do_longs([], "alpha=value", ["alpha="], []) == ([("--alpha", "value")], [])


def test_do_longs_with_separate_arg():
    assert do_longs([], "alpha", ["alpha="], ["value"]) == ([("--alpha", "value")], [])


def test_do_longs_missing_arg_raises():
    with pytest.raises(GetoptError):
        do_longs([], "alpha", ["alpha="], [])


def test_do_longs_unexpected_arg_raises():
    with pytest.raises(GetoptError):
        do_longs([], "alpha=value", ["alpha"], [])


def test_do_longs_unknown_raises():
    with pytest.raises(GetoptError):
        do_longs([], "unknown", ["alpha"], [])


def test_do_longs_appends_to_existing():
    result = do_longs([("-a", "")], "alpha", ["alpha"], [])
    assert result == ([("-a", ""), ("--alpha", "")], [])


# ---------------------------------------------------------------------------
# long_has_args
# ---------------------------------------------------------------------------

def test_long_has_args_exact_flag():
    assert long_has_args("alpha", ["alpha"]) == (False, "alpha")


def test_long_has_args_exact_with_arg():
    assert long_has_args("alpha", ["alpha="]) == (True, "alpha")


def test_long_has_args_prefix_flag():
    assert long_has_args("al", ["alpha"]) == (False, "alpha")


def test_long_has_args_prefix_with_arg():
    assert long_has_args("al", ["alpha="]) == (True, "alpha")


def test_long_has_args_unknown_raises():
    with pytest.raises(GetoptError):
        long_has_args("unknown", ["alpha"])


def test_long_has_args_ambiguous_raises():
    with pytest.raises(GetoptError):
        long_has_args("al", ["alpha", "alpine"])


def test_long_has_args_exact_match_among_prefixes():
    assert long_has_args("alpha", ["alpha", "alpine"]) == (False, "alpha")


# ---------------------------------------------------------------------------
# do_shorts
# ---------------------------------------------------------------------------

def test_do_shorts_single_flag():
    assert do_shorts([], "a", "a", []) == ([("-a", "")], [])


def test_do_shorts_multiple_flags():
    assert do_shorts([], "ab", "ab", []) == ([("-a", ""), ("-b", "")], [])


def test_do_shorts_with_arg_attached():
    assert do_shorts([], "avalue", "a:", []) == ([("-a", "value")], [])


def test_do_shorts_with_arg_separate():
    assert do_shorts([], "a", "a:", ["value"]) == ([("-a", "value")], [])


def test_do_shorts_missing_arg_raises():
    with pytest.raises(GetoptError):
        do_shorts([], "a", "a:", [])


def test_do_shorts_unknown_raises():
    with pytest.raises(GetoptError):
        do_shorts([], "x", "a", [])


def test_do_shorts_appends_to_existing():
    result = do_shorts([("-a", "")], "b", "ab", [])
    assert result == ([("-a", ""), ("-b", "")], [])


# ---------------------------------------------------------------------------
# short_has_arg
# ---------------------------------------------------------------------------

def test_short_has_arg_flag():
    assert short_has_arg("a", "a") is False


def test_short_has_arg_with_arg():
    assert short_has_arg("a", "a:") is True


def test_short_has_arg_in_middle():
    assert short_has_arg("b", "ab:") is True


def test_short_has_arg_flag_in_middle():
    assert short_has_arg("b", "abc") is False


def test_short_has_arg_unknown_raises():
    with pytest.raises(GetoptError):
        short_has_arg("x", "a")


def test_short_has_arg_colon_not_matched():
    # ':' itself should not be treated as an option
    with pytest.raises(GetoptError):
        short_has_arg(":", "a:")


# ---------------------------------------------------------------------------
# Integration / edge cases
# ---------------------------------------------------------------------------

def test_getopt_complex_scenario():
    args = ["-a", "-b", "value", "--long", "--other=x", "rest1", "rest2"]
    opts, rest = getopt(args, "ab:", ["long", "other="])
    assert opts == [
        ("-a", ""),
        ("-b", "value"),
        ("--long", ""),
        ("--other", "x"),
    ]
    assert rest == ["rest1", "rest2"]


def test_gnu_getopt_complex_scenario():
    args = ["rest1", "-a", "rest2", "--long", "rest3"]
    opts, rest = gnu_getopt(args, "a", ["long"])
    assert opts == [("-a", ""), ("--long", "")]
    assert rest == ["rest1", "rest2", "rest3"]


def test_getopt_returns_lists():
    opts, args = getopt(["-a"], "a")
    assert isinstance(opts, list)
    assert isinstance(args, list)


def test_gnu_getopt_returns_lists():
    opts, args = gnu_getopt(["-a"], "a")
    assert isinstance(opts, list)
    assert isinstance(args, list)


def test_getopt_does_not_mutate_input():
    args = ["-a", "foo"]
    original = list(args)
    getopt(args, "a")
    assert args == original


def test_gnu_getopt_does_not_mutate_input():
    args = ["-a", "foo"]
    original = list(args)
    gnu_getopt(args, "a")
    assert args == original


def test_getopt_longopts_not_mutated():
    longopts = ["alpha="]
    original = list(longopts)
    getopt(["--alpha", "v"], "", longopts)
    assert longopts == original


def test_getopt_short_arg_with_dash_value():
    # value starting with dash should still be consumed as argument
    assert getopt(["-a", "-b"], "a:") == ([("-a", "-b")], [])


def test_getopt_long_arg_with_dash_value():
    assert getopt(["--alpha", "-b"], "", ["alpha="]) == ([("--alpha", "-b")], [])


def test_getopt_empty_shortopts():
    assert getopt([], "") == ([], [])


def test_getopt_empty_longopts():
    assert getopt([], "a", []) == ([], [])


def test_getopt_only_non_options():
    assert getopt(["foo", "bar"], "a") == ([], ["foo", "bar"])


def test_gnu_getopt_only_non_options():
    assert gnu_getopt(["foo", "bar"], "a") == ([], ["foo", "bar"])


def test_getopt_long_equals_in_value():
    assert getopt(["--alpha=a=b"], "", ["alpha="]) == ([("--alpha", "a=b")], [])


def test_getopt_short_arg_empty_string():
    assert getopt(["-a", ""], "a:") == ([("-a", "")], [])


def test_getopt_long_arg_empty_string():
    assert getopt(["--alpha", ""], "", ["alpha="]) == ([("--alpha", "")], [])