"""Deterministic pytest unit tests for the stdlib `getopt` module."""

import os
import pytest

import getopt
from getopt import getopt as getopt_fn, gnu_getopt, GetoptError, error


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------

def test_all_exports():
    assert set(getopt.__all__) == {"GetoptError", "error", "getopt", "gnu_getopt"}


def test_error_is_getopt_error_alias():
    assert error is GetoptError


def test_getopt_error_is_exception_subclass():
    assert issubclass(GetoptError, Exception)


# ---------------------------------------------------------------------------
# GetoptError behaviour
# ---------------------------------------------------------------------------

def test_getopt_error_defaults():
    e = GetoptError("boom")
    assert e.msg == "boom"
    assert e.opt == ""
    assert str(e) == "boom"


def test_getopt_error_with_opt():
    e = GetoptError("bad", "x")
    assert e.msg == "bad"
    assert e.opt == "x"
    assert str(e) == "bad"
    assert e.args == ("bad", "x")


def test_getopt_error_class_attributes():
    assert GetoptError.opt == ""
    assert GetoptError.msg == ""


def test_getopt_error_raisable_and_catchable():
    with pytest.raises(GetoptError) as exc:
        raise GetoptError("nope", "z")
    assert exc.value.opt == "z"
    assert exc.value.msg == "nope"


# ---------------------------------------------------------------------------
# getopt: basic short options
# ---------------------------------------------------------------------------

def test_getopt_empty_args():
    assert getopt_fn([], "ab") == ([], [])


def test_getopt_simple_flags():
    opts, args = getopt_fn(["-a", "-b"], "ab")
    assert opts == [("-a", ""), ("-b", "")]
    assert args == []


def test_getopt_combined_short_flags():
    opts, args = getopt_fn(["-ab"], "ab")
    assert opts == [("-a", ""), ("-b", "")]
    assert args == []


def test_getopt_short_with_argument_separate():
    opts, args = getopt_fn(["-a", "value"], "a:")
    assert opts == [("-a", "value")]
    assert args == []


def test_getopt_short_with_argument_attached():
    opts, args = getopt_fn(["-avalue"], "a:")
    assert opts == [("-a", "value")]
    assert args == []


def test_getopt_short_combined_with_arg():
    opts, args = getopt_fn(["-abvalue"], "ab:")
    assert opts == [("-a", ""), ("-b", "value")]
    assert args == []


def test_getopt_stops_at_first_non_option():
    opts, args = getopt_fn(["-a", "foo", "-b"], "ab")
    assert opts == [("-a", "")]
    assert args == ["foo", "-b"]


def test_getopt_trailing_args_preserved():
    opts, args = getopt_fn(["-a", "x", "y", "z"], "a")
    assert opts == [("-a", "")]
    assert args == ["x", "y", "z"]


def test_getopt_single_dash_is_argument():
    opts, args = getopt_fn(["-", "-a"], "a")
    assert opts == []
    assert args == ["-", "-a"]


def test_getopt_double_dash_terminator():
    opts, args = getopt_fn(["-a", "--", "-b"], "ab")
    assert opts == [("-a", "")]
    assert args == ["-b"]


def test_getopt_double_dash_only():
    opts, args = getopt_fn(["--"], "a")
    assert opts == []
    assert args == []


def test_getopt_repeated_options():
    opts, args = getopt_fn(["-a", "-a", "-a"], "a")
    assert opts == [("-a", ""), ("-a", ""), ("-a", "")]


def test_getopt_empty_shortopts():
    opts, args = getopt_fn([], "")
    assert opts == []
    assert args == []


# ---------------------------------------------------------------------------
# getopt: long options
# ---------------------------------------------------------------------------

def test_getopt_long_flag():
    opts, args = getopt_fn(["--alpha"], "", ["alpha"])
    assert opts == [("--alpha", "")]
    assert args == []


def test_getopt_long_with_equals():
    opts, args = getopt_fn(["--alpha=val"], "", ["alpha="])
    assert opts == [("--alpha", "val")]
    assert args == []


def test_getopt_long_with_separate_arg():
    opts, args = getopt_fn(["--alpha", "val"], "", ["alpha="])
    assert opts == [("--alpha", "val")]
    assert args == []


def test_getopt_long_empty_value():
    opts, args = getopt_fn(["--alpha="], "", ["alpha="])
    assert opts == [("--alpha", "")]
    assert args == []


def test_getopt_long_unique_prefix():
    opts, args = getopt_fn(["--al"], "", ["alpha"])
    assert opts == [("--alpha", "")]
    assert args == []


def test_getopt_long_unique_prefix_with_arg():
    opts, args = getopt_fn(["--al", "v"], "", ["alpha="])
    assert opts == [("--alpha", "v")]
    assert args == []


def test_getopt_longopts_as_string():
    opts, args = getopt_fn(["--alpha"], "", "alpha")
    assert opts == [("--alpha", "")]
    assert args == []


def test_getopt_mixed_short_and_long():
    opts, args = getopt_fn(["-a", "--beta", "-c"], "ac", ["beta"])
    assert opts == [("-a", ""), ("--beta", ""), ("-c", "")]


def test_getopt_long_terminator():
    opts, args = getopt_fn(["--", "--alpha"], "", ["alpha"])
    assert opts == []
    assert args == ["--alpha"]


# ---------------------------------------------------------------------------
# getopt: error conditions
# ---------------------------------------------------------------------------

def test_getopt_unknown_short():
    with pytest.raises(GetoptError) as exc:
        getopt_fn(["-x"], "ab")
    assert exc.value.opt == "x"
    assert "not recognized" in exc.value.msg


def test_getopt_unknown_long():
    with pytest.raises(GetoptError) as exc:
        getopt_fn(["--nope"], "", ["alpha"])
    assert exc.value.opt == "nope"
    assert "not recognized" in exc.value.msg


def test_getopt_short_missing_argument():
    with pytest.raises(GetoptError) as exc:
        getopt_fn(["-a"], "a:")
    assert exc.value.opt == "a"
    assert "requires argument" in exc.value.msg


def test_getopt_long_missing_argument():
    with pytest.raises(GetoptError) as exc:
        getopt_fn(["--alpha"], "", ["alpha="])
    assert exc.value.opt == "alpha"
    assert "requires argument" in exc.value.msg


def test_getopt_long_unexpected_argument():
    with pytest.raises(GetoptError) as exc:
        getopt_fn(["--alpha=val"], "", ["alpha"])
    assert exc.value.opt == "alpha"
    assert "must not have an argument" in exc.value.msg


def test_getopt_long_ambiguous_prefix():
    with pytest.raises(GetoptError) as exc:
        getopt_fn(["--a"], "", ["alpha", "alpine"])
    assert exc.value.opt == "a"
    assert "not a unique prefix" in exc.value.msg


def test_getopt_long_exact_match_beats_prefix():
    opts, args = getopt_fn(["--alpha"], "", ["alpha", "alphabet"])
    assert opts == [("--alpha", "")]


def test_getopt_long_exact_with_equals_beats_prefix():
    opts, args = getopt_fn(["--alpha", "v"], "", ["alpha=", "alphabet"])
    assert opts == [("--alpha", "v")]


# ---------------------------------------------------------------------------
# gnu_getopt
# ---------------------------------------------------------------------------

def test_gnu_getopt_intermixed():
    opts, args = gnu_getopt(["-a", "foo", "-b", "bar"], "ab")
    assert opts == [("-a", ""), ("-b", "")]
    assert args == ["foo", "bar"]


def test_gnu_getopt_terminator():
    opts, args = gnu_getopt(["-a", "--", "-b"], "ab")
    assert opts == [("-a", "")]
    assert args == ["-b"]


def test_gnu_getopt_plus_prefix_stops():
    opts, args = gnu_getopt(["-a", "foo", "-b"], "+ab")
    assert opts == [("-a", "")]
    assert args == ["foo", "-b"]


def test_gnu_getopt_posixly_correct(monkeypatch):
    monkeypatch.setenv("POSIXLY_CORRECT", "1")
    opts, args = gnu_getopt(["-a", "foo", "-b"], "ab")
    assert opts == [("-a", "")]
    assert args == ["foo", "-b"]


def test_gnu_getopt_no_posixly_correct(monkeypatch):
    monkeypatch.delenv("POSIXLY_CORRECT", raising=False)
    opts, args = gnu_getopt(["-a", "foo", "-b"], "ab")
    assert opts == [("-a", ""), ("-b", "")]
    assert args == ["foo"]


def test_gnu_getopt_long_options():
    opts, args = gnu_getopt(["--alpha", "x", "--beta"], "", ["alpha=", "beta"])
    assert opts == [("--alpha", "x"), ("--beta", "")]
    assert args == []


def test_gnu_getopt_longopts_string():
    opts, args = gnu_getopt(["--alpha"], "", "alpha")
    assert opts == [("--alpha", "")]


def test_gnu_getopt_empty():
    assert gnu_getopt([], "ab") == ([], [])


def test_gnu_getopt_single_dash():
    opts, args = gnu_getopt(["-", "-a"], "a")
    assert opts == [("-a", "")]
    assert args == ["-"]


def test_gnu_getopt_unknown_short():
    with pytest.raises(GetoptError):
        gnu_getopt(["-x"], "ab")


def test_gnu_getopt_unknown_long():
    with pytest.raises(GetoptError):
        gnu_getopt(["--nope"], "", ["alpha"])


def test_gnu_getopt_missing_arg():
    with pytest.raises(GetoptError):
        gnu_getopt(["-a"], "a:")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def test_short_has_arg_true():
    assert getopt.short_has_arg("a", "a:") is True


def test_short_has_arg_false():
    assert getopt.short_has_arg("a", "ab") is False


def test_short_has_arg_unknown():
    with pytest.raises(GetoptError):
        getopt.short_has_arg("z", "ab")


def test_short_has_arg_colon_not_option():
    with pytest.raises(GetoptError):
        getopt.short_has_arg(":", "a:")


def test_long_has_args_exact():
    assert getopt.long_has_args("alpha", ["alpha"]) == (False, "alpha")


def test_long_has_args_exact_with_equals():
    assert getopt.long_has_args("alpha", ["alpha="]) == (True, "alpha")


def test_long_has_args_unique_prefix():
    assert getopt.long_has_args("al", ["alpha"]) == (False, "alpha")


def test_long_has_args_unique_prefix_with_arg():
    assert getopt.long_has_args("al", ["alpha="]) == (True, "alpha")


def test_long_has_args_unknown():
    with pytest.raises(GetoptError):
        getopt.long_has_args("zzz", ["alpha"])


def test_long_has_args_ambiguous():
    with pytest.raises(GetoptError):
        getopt.long_has_args("a", ["alpha", "alpine"])


def test_do_shorts_basic():
    opts, args = getopt.do_shorts([], "ab", "ab", [])
    assert opts == [("-a", ""), ("-b", "")]


def test_do_longs_basic():
    opts, args = getopt.do_longs([], "alpha", ["alpha"], [])
    assert opts == [("--alpha", "")]


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------

def test_getopt_does_not_mutate_input_list():
    args = ["-a", "x", "y"]
    original = list(args)
    getopt_fn(args, "a")
    assert args == original


def test_getopt_does_not_mutate_longopts():
    longopts = ["alpha=", "beta"]
    original = list(longopts)
    getopt_fn(["--alpha", "v"], "", longopts)
    assert longopts == original


def test_getopt_returns_lists():
    opts, args = getopt_fn(["-a"], "a")
    assert isinstance(opts, list)
    assert isinstance(args, list)


def test_getopt_option_values_are_strings():
    opts, _ = getopt_fn(["-a", "x", "--beta=y"], "a", ["beta="])
    for name, value in opts:
        assert isinstance(name, str)
        assert isinstance(value, str)


# ---------------------------------------------------------------------------
# Additional edge cases and refinements
# ---------------------------------------------------------------------------

def test_getopt_longopts_default_is_empty():
    # default longopts=[] means no long options recognized
    with pytest.raises(GetoptError):
        getopt_fn(["--alpha"], "")


def test_getopt_longopts_tuple_accepted():
    opts, args = getopt_fn(["--alpha"], "", ("alpha",))
    assert opts == [("--alpha", "")]


def test_getopt_longopts_generator_accepted():
    opts, args = getopt_fn(["--alpha"], "", (o for o in ["alpha"]))
    assert opts == [("--alpha", "")]


def test_getopt_longopts_not_mutated_when_string():
    # passing a string should be wrapped, not iterated char-by-char
    opts, args = getopt_fn(["--alpha"], "", "alpha")
    assert opts == [("--alpha", "")]


def test_getopt_short_arg_consumes_next_even_if_dash():
    opts, args = getopt_fn(["-a", "-b"], "a:")
    assert opts == [("-a", "-b")]
    assert args == []


def test_getopt_long_arg_consumes_next_even_if_dash():
    opts, args = getopt_fn(["--alpha", "--beta"], "", ["alpha=", "beta"])
    assert opts == [("--alpha", "--beta")]
    assert args == []


def test_getopt_long_arg_with_equals_containing_equals():
    opts, args = getopt_fn(["--alpha=a=b=c"], "", ["alpha="])
    assert opts == [("--alpha", "a=b=c")]


def test_getopt_short_arg_with_equals_kept_literal():
    opts, args = getopt_fn(["-a=b"], "a:")
    assert opts == [("-a", "=b")]


def test_getopt_multiple_short_args_attached():
    opts, args = getopt_fn(["-a1", "-b2"], "a:b:")
    assert opts == [("-a", "1"), ("-b", "2")]


def test_getopt_combined_flags_then_arg():
    opts, args = getopt_fn(["-abc", "val"], "abc:")
    assert opts == [("-a", ""), ("-b", ""), ("-c", "val")]


def test_getopt_empty_string_arg_is_consumed():
    opts, args = getopt_fn(["-a", ""], "a:")
    assert opts == [("-a", "")]
    assert args == []


def test_getopt_long_empty_string_arg_consumed():
    opts, args = getopt_fn(["--alpha", ""], "", ["alpha="])
    assert opts == [("--alpha", "")]


def test_getopt_double_dash_after_long():
    opts, args = getopt_fn(["--alpha", "--", "x"], "", ["alpha"])
    assert opts == [("--alpha", "")]
    assert args == ["x"]


def test_getopt_only_non_options():
    opts, args = getopt_fn(["foo", "bar"], "ab")
    assert opts == []
    assert args == ["foo", "bar"]


def test_getopt_leading_dash_dash_dash():
    # '---' starts with '--' so treated as long option named '-'
    with pytest.raises(GetoptError):
        getopt_fn(["---"], "", ["alpha"])


def test_getopt_long_prefix_of_longer_only():
    opts, args = getopt_fn(["--alphabet"], "", ["alpha", "alphabet"])
    assert opts == [("--alphabet", "")]


def test_getopt_long_prefix_ambiguous_with_equals():
    with pytest.raises(GetoptError) as exc:
        getopt_fn(["--a"], "", ["alpha=", "alpine="])
    assert "not a unique prefix" in exc.value.msg


def test_getopt_long_exact_no_arg_with_equals_variant():
    # exact match 'alpha' (no arg) wins over 'alpha=' prefix
    opts, args = getopt_fn(["--alpha"], "", ["alpha", "alpha="])
    assert opts == [("--alpha", "")]


def test_gnu_getopt_plus_only_shortopts():
    opts, args = gnu_getopt(["-a"], "+a")
    assert opts == [("-a", "")]


def test_gnu_getopt_plus_with_longopts():
    opts, args = gnu_getopt(["--alpha", "x", "-b"], "+b", ["alpha="])
    assert opts == [("--alpha", "x"), ("-b", "")]
    assert args == []


def test_gnu_getopt_posixly_correct_empty_value(monkeypatch):
    monkeypatch.setenv("POSIXLY_CORRECT", "")
    # empty string is falsy -> not all_options_first
    opts, args = gnu_getopt(["-a", "foo", "-b"], "ab")
    assert opts == [("-a", ""), ("-b", "")]
    assert args == ["foo"]


def test_gnu_getopt_plus_overrides_posixly_correct(monkeypatch):
    monkeypatch.setenv("POSIXLY_CORRECT", "1")
    opts, args = gnu_getopt(["-a", "foo", "-b"], "+ab")
    assert opts == [("-a", "")]
    assert args == ["foo", "-b"]


def test_gnu_getopt_all_non_options():
    opts, args = gnu_getopt(["foo", "bar"], "ab")
    assert opts == []
    assert args == ["foo", "bar"]


def test_gnu_getopt_double_dash_keeps_rest():
    opts, args = gnu_getopt(["foo", "--", "-a"], "a")
    assert opts == []
    assert args == ["foo", "-a"]


def test_gnu_getopt_does_not_mutate_input():
    args = ["-a", "foo", "-b"]
    original = list(args)
    gnu_getopt(args, "ab")
    assert args == original


def test_gnu_getopt_returns_lists():
    opts, args = gnu_getopt(["-a", "x"], "a")
    assert isinstance(opts, list)
    assert isinstance(args, list)


def test_gnu_getopt_short_missing_arg():
    with pytest.raises(GetoptError) as exc:
        gnu_getopt(["-a"], "a:")
    assert exc.value.opt == "a"


def test_gnu_getopt_long_missing_arg():
    with pytest.raises(GetoptError) as exc:
        gnu_getopt(["--alpha"], "", ["alpha="])
    assert exc.value.opt == "alpha"


def test_gnu_getopt_long_unexpected_arg():
    with pytest.raises(GetoptError) as exc:
        gnu_getopt(["--alpha=v"], "", ["alpha"])
    assert "must not have an argument" in exc.value.msg


def test_do_shorts_with_arg_attached():
    opts, args = getopt.do_shorts([], "aVALUE", "a:", [])
    assert opts == [("-a", "VALUE")]
    assert args == []


def test_do_shorts_consumes_from_args():
    opts, args = getopt.do_shorts([], "a", "a:", ["VALUE", "rest"])
    assert opts == [("-a", "VALUE")]
    assert args == ["rest"]


def test_do_shorts_missing_arg_raises():
    with pytest.raises(GetoptError):
        getopt.do_shorts([], "a", "a:", [])


def test_do_shorts_unknown_raises():
    with pytest.raises(GetoptError):
        getopt.do_shorts([], "z", "a", [])


def test_do_longs_with_equals():
    opts, args = getopt.do_longs([], "alpha=v", ["alpha="], [])
    assert opts == [("--alpha", "v")]


def test_do_longs_consumes_from_args():
    opts, args = getopt.do_longs([], "alpha", ["alpha="], ["v", "rest"])
    assert opts == [("--alpha", "v")]
    assert args == ["rest"]


def test_do_longs_missing_arg_raises():
    with pytest.raises(GetoptError):
        getopt.do_longs([], "alpha", ["alpha="], [])


def test_do_longs_unexpected_arg_raises():
    with pytest.raises(GetoptError):
        getopt.do_longs([], "alpha=v", ["alpha"], [])


def test_do_longs_appends_to_existing_opts():
    opts, args = getopt.do_longs([("-x", "")], "alpha", ["alpha"], [])
    assert opts == [("-x", ""), ("--alpha", "")]


def test_do_shorts_appends_to_existing_opts():
    opts, args = getopt.do_shorts([("-x", "")], "a", "a", [])
    assert opts == [("-x", ""), ("-a", "")]


def test_short_has_arg_multiple_colons():
    assert getopt.short_has_arg("a", "a::") is True


def test_short_has_arg_first_occurrence():
    # 'a' appears without colon first
    assert getopt.short_has_arg("a", "ab:") is False


def test_long_has_args_empty_opt_matches_all():
    # empty prefix matches everything -> ambiguous if >1
    with pytest.raises(GetoptError):
        getopt.long_has_args("", ["alpha", "beta"])


def test_long_has_args_empty_opt_single():
    assert getopt.long_has_args("", ["alpha"]) == (False, "alpha")


def test_getopt_error_str_returns_msg_only():
    e = GetoptError("message here", "opt")
    assert str(e) == "message here"
    assert repr(e)  # repr should not raise


def test_getopt_error_no_args():
    e = GetoptError("m")
    assert e.args == ("m", "")


# ---------------------------------------------------------------------------
# Final invariants and cross-checks
# ---------------------------------------------------------------------------

def test_getopt_triple_dash_opt_name():
    with pytest.raises(GetoptError) as exc:
        getopt_fn(["---"], "", ["alpha"])
    assert exc.value.opt == "-"


def test_getopt_and_gnu_agree_on_pure_options():
    args = ["-a", "-b", "val"]
    assert getopt_fn(args, "ab:") == gnu_getopt(args, "ab:")


def test_getopt_and_gnu_agree_on_terminator():
    args = ["-a", "--", "x"]
    assert getopt_fn(args, "a") == gnu_getopt(args, "a")


def test_getopt_order_preserved():
    opts, _ = getopt_fn(["-b", "-a", "-b"], "ab")
    assert opts == [("-b", ""), ("-a", ""), ("-b", "")]


def test_gnu_getopt_order_preserved_with_intermix():
    opts, args = gnu_getopt(["x", "-a", "y", "-b"], "ab")
    assert opts == [("-a", ""), ("-b", "")]
    assert args == ["x", "y"]


def test_getopt_long_value_empty_when_flag():
    opts, _ = getopt_fn(["--flag"], "", ["flag"])
    assert opts[0][1] == ""


def test_getopt_short_value_empty_when_flag():
    opts, _ = getopt_fn(["-f"], "f")
    assert opts[0][1] == ""


def test_getopt_long_name_prefixed_with_double_dash():
    opts, _ = getopt_fn(["--alpha"], "", ["alpha"])
    assert opts[0][0] == "--alpha"


def test_getopt_short_name_prefixed_with_single_dash():
    opts, _ = getopt_fn(["-a"], "a")
    assert opts[0][0] == "-a"


def test_getopt_longopts_list_not_required_to_be_sorted():
    opts, _ = getopt_fn(["--beta"], "", ["alpha", "beta", "gamma"])
    assert opts == [("--beta", "")]


def test_getopt_shortopts_with_colon_only():
    # ':' alone is not a valid option letter
    with pytest.raises(GetoptError):
        getopt_fn(["-:"], ":")


def test_getopt_long_consumes_terminator_as_arg():
    # '--' is consumed as the argument value, not treated as terminator
    opts, args = getopt_fn(["--alpha", "--"], "", ["alpha="])
    assert opts == [("--alpha", "--")]
    assert args == []


def test_gnu_getopt_long_consumes_terminator_as_arg():
    opts, args = gnu_getopt(["--alpha", "--"], "", ["alpha="])
    assert opts == [("--alpha", "--")]
    assert args == []


def test_getopt_returns_new_lists_each_call():
    a1 = getopt_fn(["-a"], "a")
    a2 = getopt_fn(["-a"], "a")
    assert a1 == a2
    assert a1 is not a2
    assert a1[0] is not a2[0]


def test_getopt_error_opt_attribute_set_on_unknown_long():
    with pytest.raises(GetoptError) as exc:
        getopt_fn(["--unknown"], "", ["alpha"])
    assert exc.value.opt == "unknown"
    assert exc.value.msg == "option --unknown not recognized"


def test_getopt_error_msg_format_short():
    with pytest.raises(GetoptError) as exc:
        getopt_fn(["-z"], "a")
    assert exc.value.msg == "option -z not recognized"


def test_getopt_error_msg_format_missing_short_arg():
    with pytest.raises(GetoptError) as exc:
        getopt_fn(["-a"], "a:")
    assert exc.value.msg == "option -a requires argument"


def test_getopt_error_msg_format_missing_long_arg():
    with pytest.raises(GetoptError) as exc:
        getopt_fn(["--alpha"], "", ["alpha="])
    assert exc.value.msg == "option --alpha requires argument"


def test_getopt_error_msg_format_long_no_arg():
    with pytest.raises(GetoptError) as exc:
        getopt_fn(["--alpha=v"], "", ["alpha"])
    assert exc.value.msg == "option --alpha must not have an argument"


def test_getopt_error_msg_format_ambiguous():
    with pytest.raises(GetoptError) as exc:
        getopt_fn(["--a"], "", ["alpha", "alpine"])
    assert exc.value.msg == "option --a not a unique prefix"
