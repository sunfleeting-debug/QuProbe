"""Deterministic pytest unit tests for the installed stdlib `getopt` module.

These tests import the real installed `getopt` package (never the local
read-only reference source file).
"""

import pytest

import getopt
from getopt import GetoptError, error, getopt as getopt_fn, gnu_getopt


@pytest.fixture(autouse=True)
def _isolate_posixly_correct(monkeypatch):
    """Keep GNU-scanning tests deterministic regardless of the host env."""
    monkeypatch.delenv("POSIXLY_CORRECT", raising=False)
    yield


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------

def test_all_exports():
    assert set(getopt.__all__) == {"GetoptError", "error", "getopt", "gnu_getopt"}


def test_public_names_are_importable():
    assert callable(getopt.getopt)
    assert callable(getopt.gnu_getopt)
    assert issubclass(getopt.GetoptError, Exception)


def test_error_is_backward_compatible_alias():
    assert error is GetoptError


# ---------------------------------------------------------------------------
# GetoptError
# ---------------------------------------------------------------------------

def test_getopt_error_attributes_and_str():
    exc = GetoptError("boom")
    assert exc.msg == "boom"
    assert exc.opt == ""
    assert str(exc) == "boom"
    assert exc.args == ("boom", "")


def test_getopt_error_with_opt():
    exc = GetoptError("bad option", "x")
    assert exc.msg == "bad option"
    assert exc.opt == "x"
    assert str(exc) == "bad option"
    assert exc.args == ("bad option", "x")


def test_getopt_error_class_defaults_documented():
    # Class-level defaults exist even though instances set their own.
    assert GetoptError.opt == ""
    assert GetoptError.msg == ""


def test_getopt_error_is_raisable_and_catchable():
    with pytest.raises(GetoptError) as info:
        raise GetoptError("nope", "z")
    assert info.value.opt == "z"


def test_old_style_error_name_catches_new_error():
    with pytest.raises(error):
        raise GetoptError("same class")


# ---------------------------------------------------------------------------
# getopt: trivial / no-option behaviour
# ---------------------------------------------------------------------------

def test_empty_args_returns_empty():
    assert getopt_fn([], "") == ([], [])
    assert getopt_fn([], "abc") == ([], [])


def test_empty_args_with_longopts():
    assert getopt_fn([], "a", ["alpha"]) == ([], [])


def test_non_option_args_returned_unchanged():
    assert getopt_fn(["foo", "bar"], "a") == ([], ["foo", "bar"])


def test_single_dash_is_operand():
    # A lone '-' is a conventional stdin operand, not an option.
    assert getopt_fn(["-"], "a") == ([], ["-"])


def test_single_dash_then_more_operands():
    assert getopt_fn(["-", "-a"], "a") == ([], ["-", "-a"])


def test_stops_at_first_non_option():
    assert getopt_fn(["-a", "-b", "foo", "-c"], "abc") == (
        [("-a", ""), ("-b", "")],
        ["foo", "-c"],
    )


def test_stops_at_first_operand_before_options():
    assert getopt_fn(["foo", "-a"], "a") == ([], ["foo", "-a"])


# ---------------------------------------------------------------------------
# getopt: short options
# ---------------------------------------------------------------------------

def test_single_short_flag():
    assert getopt_fn(["-a"], "a") == ([("-a", "")], [])


def test_bundled_short_flags():
    assert getopt_fn(["-abc"], "abc") == ([("-a", ""), ("-b", ""), ("-c", "")], [])


def test_separate_short_flags_order_preserved():
    assert getopt_fn(["-b", "-a", "-b"], "ab") == (
        [("-b", ""), ("-a", ""), ("-b", "")],
        [],
    )


def test_short_option_with_attached_argument():
    assert getopt_fn(["-afile"], "a:") == ([("-a", "file")], [])


def test_short_option_with_separate_argument():
    assert getopt_fn(["-a", "file"], "a:") == ([("-a", "file")], [])


def test_short_option_takes_rest_of_bundle_as_argument():
    assert getopt_fn(["-abc"], "a:") == ([("-a", "bc")], [])
    assert getopt_fn(["-abc"], "ab:c") == ([("-a", ""), ("-b", "c")], [])


def test_required_argument_may_look_like_an_option():
    assert getopt_fn(["-a", "-b"], "a:") == ([("-a", "-b")], [])


def test_option_with_empty_string_argument():
    assert getopt_fn(["-a", ""], "a:") == ([("-a", "")], [])


def test_short_options_not_in_spec_raise():
    with pytest.raises(GetoptError) as info:
        getopt_fn(["-x"], "ab")
    assert info.value.opt == "x"
    assert "not recognized" in info.value.msg


def test_short_option_missing_required_argument_raises():
    with pytest.raises(GetoptError) as info:
        getopt_fn(["-a"], "a:")
    assert info.value.opt == "a"
    assert str(info.value) == "option -a requires argument"


def test_unknown_short_reported_before_later_missing_arg():
    with pytest.raises(GetoptError) as info:
        getopt_fn(["-x"], "a:")
    assert info.value.opt == "x"


def test_leading_colon_in_shortopts_is_tolerated():
    # POSIX-style short option strings may start with ':'.
    assert getopt_fn(["-a"], ":a") == ([("-a", "")], [])
    assert getopt_fn(["-a", "v"], ":a:") == ([("-a", "v")], [])


def test_colon_is_never_an_option_letter():
    with pytest.raises(GetoptError) as info:
        getopt_fn(["-:"], ":a")
    assert info.value.opt == ":"


# ---------------------------------------------------------------------------
# getopt: '--' terminator
# ---------------------------------------------------------------------------

def test_double_dash_terminates_option_scanning():
    assert getopt_fn(["--", "-a"], "a") == ([], ["-a"])


def test_double_dash_alone_yields_nothing():
    assert getopt_fn(["--"], "a") == ([], [])


def test_double_dash_keeps_remaining_operands_in_order():
    assert getopt_fn(["-a", "--", "x", "-b", "--"], "ab") == ([("-a", "")], ["x", "-b", "--"])


def test_double_dash_after_operand_is_not_special():
    # Options stop at 'x', so '--' is just a trailing operand.
    assert getopt_fn(["x", "--", "-a"], "a") == ([], ["x", "--", "-a"])


# ---------------------------------------------------------------------------
# getopt: long options
# ---------------------------------------------------------------------------

def test_long_flag():
    assert getopt_fn(["--alpha"], "", ["alpha"]) == ([("--alpha", "")], [])


def test_long_option_with_equals_argument():
    assert getopt_fn(["--alpha=value"], "", ["alpha="]) == ([("--alpha", "value")], [])


def test_long_option_with_separate_argument():
    assert getopt_fn(["--alpha", "value"], "", ["alpha="]) == ([("--alpha", "value")], [])


def test_long_option_empty_equals_argument():
    assert getopt_fn(["--alpha="], "", ["alpha="]) == ([("--alpha", "")], [])


def test_long_option_argument_may_look_like_option():
    assert getopt_fn(["--alpha", "--beta"], "", ["alpha=", "beta"]) == (
        [("--alpha", "--beta")],
        [],
    )


def test_long_flag_with_equals_is_rejected():
    with pytest.raises(GetoptError) as info:
        getopt_fn(["--alpha=1"], "", ["alpha"])
    assert info.value.opt == "alpha"
    assert str(info.value) == "option --alpha must not have an argument"


def test_long_option_missing_argument_raises():
    with pytest.raises(GetoptError) as info:
        getopt_fn(["--alpha"], "", ["alpha="])
    assert info.value.opt == "alpha"
    assert str(info.value) == "option --alpha requires argument"


def test_unknown_long_option_raises():
    with pytest.raises(GetoptError) as info:
        getopt_fn(["--beta"], "", ["alpha"])
    assert info.value.opt == "beta"
    assert str(info.value) == "option --beta not recognized"


def test_long_option_unrecognized_when_no_longopts_given():
    with pytest.raises(GetoptError) as info:
        getopt_fn(["--alpha"], "")
    assert info.value.opt == "alpha"


def test_long_option_unique_prefix_is_expanded():
    assert getopt_fn(["--al"], "", ["alpha"]) == ([("--alpha", "")], [])
    assert getopt_fn(["--al", "v"], "", ["alpha="]) == ([("--alpha", "v")], [])


def test_long_option_unique_prefix_of_argument_option():
    assert getopt_fn(["--al=v"], "", ["alpha="]) == ([("--alpha", "v")], [])


def test_long_option_ambiguous_prefix_raises():
    with pytest.raises(GetoptError) as info:
        getopt_fn(["--al"], "", ["alpha", "alpine"])
    assert info.value.opt == "al"
    assert str(info.value) == "option --al not a unique prefix"


def test_long_option_exact_match_wins_over_argument_variant():
    # Exact match beats the "name=" variant and any other continuation.
    assert getopt_fn(["--alpha"], "", ["alpha", "alpha=", "alphabet"]) == (
        [("--alpha", "")],
        [],
    )


def test_long_option_exact_flag_match_rejects_equals_argument():
    # An exact match is preferred even when an 'alpha=' variant also exists,
    # so supplying '=x' to the flag form is an error.
    with pytest.raises(GetoptError) as info:
        getopt_fn(["--alpha=x"], "", ["alpha", "alpha=", "alphabet"])
    assert info.value.opt == "alpha"
    assert str(info.value) == "option --alpha must not have an argument"


def test_long_option_exact_argument_match_used_when_only_arg_form():
    assert getopt_fn(["--alpha=x"], "", ["alpha=", "alphabet"]) == (
        [("--alpha", "x")],
        [],
    )


def test_long_option_prefix_that_is_exact_but_not_arg_form():
    # '--alph' is a unique prefix of 'alpha=' only; argument required.
    assert getopt_fn(["--alph", "z"], "", ["alpha="]) == ([("--alpha", "z")], [])


def test_long_option_empty_name_with_longopts_raises():
    with pytest.raises(GetoptError):
        getopt_fn(["--=x"], "", ["alpha"])


def test_long_option_empty_name_without_longopts_raises():
    with pytest.raises(GetoptError) as info:
        getopt_fn(["--=x"], "", [])
    assert info.value.opt == ""
    assert str(info.value) == "option -- not recognized"


def test_bare_double_dash_is_terminator_not_an_option():
    assert getopt_fn(["--"], "", []) == ([], [])


def test_long_option_after_short_option():
    assert getopt_fn(["-a", "--beta=1"], "a", ["beta="]) == (
        [("-a", ""), ("--beta", "1")],
        [],
    )


# ---------------------------------------------------------------------------
# getopt: longopts container handling
# ---------------------------------------------------------------------------

def test_longopts_as_string_is_single_option():
    assert getopt_fn(["--alpha"], "", "alpha") == ([("--alpha", "")], [])
    assert getopt_fn(["--alpha", "v"], "", "alpha=") == ([("--alpha", "v")], [])


def test_longopts_as_tuple_works():
    assert getopt_fn(["--beta"], "", ("alpha", "beta")) == ([("--beta", "")], [])


def test_longopts_as_generator_is_consumed():
    opts, rest = getopt_fn(["--alpha"], "", (o for o in ["alpha"]))
    assert opts == [("--alpha", "")]
    assert rest == []


def test_getopt_does_not_mutate_longopts_list():
    longopts = ["alpha", "beta="]
    snapshot = list(longopts)
    getopt_fn(["--alpha"], "", longopts)
    assert longopts == snapshot


def test_default_longopts_is_empty():
    assert getopt_fn(["-a"], "a") == ([("-a", "")], [])


# ---------------------------------------------------------------------------
# gnu_getopt
# ---------------------------------------------------------------------------

def test_gnu_getopt_intermixes_options_and_operands():
    assert gnu_getopt(["-a", "foo", "-b", "bar"], "ab") == (
        [("-a", ""), ("-b", "")],
        ["foo", "bar"],
    )


def test_gnu_getopt_operands_come_first():
    assert gnu_getopt(["foo", "-b"], "ab") == ([("-b", "")], ["foo"])


def test_gnu_getopt_operand_order_preserved():
    assert gnu_getopt(["one", "-a", "two", "three"], "a") == (
        [("-a", "")],
        ["one", "two", "three"],
    )


def test_gnu_getopt_long_options_intermixed():
    assert gnu_getopt(["x", "--alpha=1", "y"], "", ["alpha="]) == (
        [("--alpha", "1")],
        ["x", "y"],
    )


def test_gnu_getopt_double_dash_terminator():
    assert gnu_getopt(["-a", "--", "-b", "x"], "ab") == ([("-a", "")], ["-b", "x"])


def test_gnu_getopt_double_dash_after_operands():
    assert gnu_getopt(["x", "--", "-a"], "a") == ([], ["x", "-a"])


def test_gnu_getopt_single_dash_is_operand():
    assert gnu_getopt(["-", "-a"], "a") == ([("-a", "")], ["-"])


def test_gnu_getopt_plus_prefix_stops_at_operand():
    assert gnu_getopt(["-a", "foo", "-b"], "+ab") == ([("-a", "")], ["foo", "-b"])


def test_gnu_getopt_plus_prefix_removed_from_shortopts():
    assert gnu_getopt(["-a", "-b"], "+ab") == ([("-a", ""), ("-b", "")], [])


def test_gnu_getopt_plus_alone_in_shortopts():
    assert gnu_getopt(["foo", "-a"], "+") == ([], ["foo", "-a"])


def test_gnu_getopt_posixly_correct_env(monkeypatch):
    monkeypatch.setenv("POSIXLY_CORRECT", "1")
    assert gnu_getopt(["-a", "foo", "-b"], "ab") == ([("-a", "")], ["foo", "-b"])


def test_gnu_getopt_posixly_correct_empty_value_is_falsy(monkeypatch):
    # os.environ.get() returns '' which is falsy, so GNU intermixing applies.
    monkeypatch.setenv("POSIXLY_CORRECT", "")
    assert gnu_getopt(["-a", "foo", "-b"], "ab") == (
        [("-a", ""), ("-b", "")],
        ["foo"],
    )


def test_gnu_getopt_no_posixly_correct_env(monkeypatch):
    monkeypatch.delenv("POSIXLY_CORRECT", raising=False)
    assert gnu_getopt(["-a", "foo", "-b"], "ab") == (
        [("-a", ""), ("-b", "")],
        ["foo"],
    )


def test_gnu_getopt_empty_args():
    assert gnu_getopt([], "ab") == ([], [])


def test_gnu_getopt_short_option_arguments():
    assert gnu_getopt(["-a", "val", "-b"], "a:b") == (
        [("-a", "val"), ("-b", "")],
        [],
    )


def test_gnu_getopt_missing_argument_raises():
    with pytest.raises(GetoptError) as info:
        gnu_getopt(["-a"], "a:")
    assert info.value.opt == "a"


def test_gnu_getopt_unknown_option_raises():
    with pytest.raises(GetoptError) as info:
        gnu_getopt(["-x"], "a")
    assert info.value.opt == "x"


def test_gnu_getopt_string_longopts():
    assert gnu_getopt(["foo", "--alpha"], "", "alpha") == ([("--alpha", "")], ["foo"])


def test_gnu_getopt_does_not_mutate_longopts():
    longopts = ["alpha=", "beta"]
    snapshot = list(longopts)
    gnu_getopt(["--alpha=1"], "", longopts)
    assert longopts == snapshot


# ---------------------------------------------------------------------------
# Lower-level helpers (covered directly for branch coverage)
# ---------------------------------------------------------------------------

def test_long_has_args_flag():
    assert getopt.long_has_args("alpha", ["alpha"]) == (False, "alpha")


def test_long_has_args_argument_option():
    assert getopt.long_has_args("alpha", ["alpha="]) == (True, "alpha")


def test_long_has_args_exact_beats_arg_form():
    assert getopt.long_has_args("alpha", ["alpha", "alpha="]) == (False, "alpha")


def test_long_has_args_unique_prefix():
    assert getopt.long_has_args("al", ["alpha", "beta"]) == (False, "alpha")
    assert getopt.long_has_args("al", ["alpha=", "beta"]) == (True, "alpha")


def test_long_has_args_unknown():
    with pytest.raises(GetoptError):
        getopt.long_has_args("nope", ["alpha"])


def test_long_has_args_ambiguous():
    with pytest.raises(GetoptError):
        getopt.long_has_args("al", ["alpha", "alpine"])


def test_short_has_arg_true():
    assert getopt.short_has_arg("a", "a:") is True
    assert getopt.short_has_arg("a", "ba:") is True


def test_short_has_arg_false():
    assert getopt.short_has_arg("a", "a") is False
    assert getopt.short_has_arg("a", "ab") is False


def test_short_has_arg_unknown():
    with pytest.raises(GetoptError) as info:
        getopt.short_has_arg("z", "ab")
    assert info.value.opt == "z"
    assert str(info.value) == "option -z not recognized"


def test_do_shorts_returns_args_and_opts():
    opts, args = getopt.do_shorts([], "ab", "ab", ["rest"])
    assert opts == [("-a", ""), ("-b", "")]
    assert args == ["rest"]


def test_do_shorts_consumes_next_arg():
    opts, args = getopt.do_shorts([], "a", "a:", ["value", "rest"])
    assert opts == [("-a", "value")]
    assert args == ["rest"]


def test_do_shorts_attached_argument():
    opts, args = getopt.do_shorts([], "avalue", "a:", [])
    assert opts == [("-a", "value")]
    assert args == []


def test_do_shorts_missing_argument():
    with pytest.raises(GetoptError):
        getopt.do_shorts([], "a", "a:", [])


def test_do_longs_flag():
    opts, args = getopt.do_longs([], "alpha", ["alpha"], [])
    assert opts == [("--alpha", "")]
    assert args == []


def test_do_longs_attached_argument():
    opts, args = getopt.do_longs([], "alpha=v", ["alpha="], ["rest"])
    assert opts == [("--alpha", "v")]
    assert args == ["rest"]


def test_do_longs_separate_argument():
    opts, args = getopt.do_longs([], "alpha", ["alpha="], ["v", "rest"])
    assert opts == [("--alpha", "v")]
    assert args == ["rest"]


def test_do_longs_missing_argument():
    with pytest.raises(GetoptError):
        getopt.do_longs([], "alpha", ["alpha="], [])


def test_do_longs_unexpected_argument():
    with pytest.raises(GetoptError):
        getopt.do_longs([], "alpha=v", ["alpha"], [])


def test_do_longs_appends_to_existing_opts():
    opts, args = getopt.do_longs([("-a", "")], "beta", ["beta"], [])
    assert opts == [("-a", ""), ("--beta", "")]
    assert args == []


def test_do_shorts_appends_to_existing_opts():
    opts, args = getopt.do_shorts([("--x", "")], "a", "a", [])
    assert opts == [("--x", ""), ("-a", "")]
    assert args == []


def test_do_shorts_empty_optstring_is_noop():
    assert getopt.do_shorts([], "", "ab", ["x"]) == ([], ["x"])


# ---------------------------------------------------------------------------
# Invariant-style checks
# ---------------------------------------------------------------------------

def test_short_flag_value_is_always_empty_string():
    opts, _ = getopt_fn(["-a", "-b", "-c"], "abc")
    assert all(value == "" for _, value in opts)


def test_option_tokens_are_prefixed_with_dash():
    opts, _ = getopt_fn(["-a", "--beta"], "a", ["beta"])
    assert [o for o, _ in opts] == ["-a", "--beta"]


def test_combined_result_is_partition_of_relevant_arguments():
    argv = ["-a", "--beta=2", "--", "tail", "-x"]
    opts, rest = getopt_fn(argv, "a", ["beta="])
    assert opts == [("-a", ""), ("--beta", "2")]
    assert rest == ["tail", "-x"]


def test_gnu_getopt_operands_are_exactly_the_non_options():
    argv = ["p", "-a", "q", "--beta", "r"]
    opts, rest = gnu_getopt(argv, "a", ["beta="])
    assert opts == [("-a", ""), ("--beta", "r")]
    assert rest == ["p", "q"]


def test_getopt_stops_so_rest_is_suffix_of_input():
    argv = ["-a", "-b", "operand", "-c"]
    opts, rest = getopt_fn(argv, "abc")
    assert rest == argv[len(argv) - len(rest):]


# ---------------------------------------------------------------------------
# Refinement pass: additional edge cases and invariants
# ---------------------------------------------------------------------------

def test_getopt_does_not_mutate_args_list():
    args = ["-a", "value"]
    snapshot = list(args)
    getopt_fn(args, "a:")
    assert args == snapshot


def test_gnu_getopt_does_not_mutate_args_list():
    args = ["operand", "-a"]
    snapshot = list(args)
    gnu_getopt(args, "a")
    assert args == snapshot


def test_empty_string_argument_stops_getopt_parsing():
    assert getopt_fn(["", "-a"], "a") == ([], ["", "-a"])


def test_empty_string_is_operand_for_gnu_getopt():
    assert gnu_getopt(["", "-a"], "a") == ([("-a", "")], [""])


def test_missing_long_argument_reports_full_expanded_name():
    with pytest.raises(GetoptError) as info:
        getopt_fn(["--al"], "", ["alpha="])
    assert info.value.opt == "alpha"
    assert str(info.value) == "option --alpha requires argument"


def test_short_bundle_containing_dash_is_unknown_option():
    with pytest.raises(GetoptError) as info:
        getopt_fn(["-a--beta"], "a", ["beta"])
    assert info.value.opt == "-"


def test_digit_can_be_a_short_option():
    assert getopt_fn(["-1"], "1") == ([("-1", "")], [])


def test_duplicate_longopts_entries_allow_exact_match():
    assert getopt_fn(["--alpha"], "", ["alpha", "alpha"]) == ([("--alpha", "")], [])


def test_long_has_args_exact_match_is_order_independent():
    assert getopt.long_has_args("alpha", ["alpha=", "alpha"]) == (False, "alpha")
    assert getopt.long_has_args("alpha", ["alpha", "alpha="]) == (False, "alpha")


def test_gnu_getopt_plus_matches_posix_getopt():
    argv = ["-a", "operand", "-b"]
    assert gnu_getopt(argv, "+ab") == getopt_fn(argv, "ab")


def test_gnu_getopt_plus_with_long_options():
    assert gnu_getopt(["--alpha=1", "x", "--beta"], "+", ["alpha=", "beta"]) == (
        [("--alpha", "1")],
        ["x", "--beta"],
    )


def test_trailing_double_dash_after_option_is_discarded():
    assert getopt_fn(["-a", "--"], "a") == ([("-a", "")], [])


def test_gnu_getopt_double_dash_alone_yields_nothing():
    assert gnu_getopt(["--"], "a") == ([], [])


def test_return_types_are_lists_of_tuples():
    opts, rest = getopt_fn(["-a", "x"], "a")
    assert isinstance(opts, list) and isinstance(rest, list)
    assert all(isinstance(pair, tuple) and len(pair) == 2 for pair in opts)

    gopts, grest = gnu_getopt(["-a", "x"], "a")
    assert isinstance(gopts, list) and isinstance(grest, list)
    assert all(isinstance(pair, tuple) and len(pair) == 2 for pair in gopts)


def test_long_option_value_preserves_embedded_equals():
    assert getopt_fn(["--alpha=a=b=c"], "", ["alpha="]) == (
        [("--alpha", "a=b=c")],
        [],
    )


def test_short_attached_argument_preserves_equals_sign():
    assert getopt_fn(["-a=x"], "a:") == ([("-a", "=x")], [])


def test_do_longs_attached_argument_wins_over_following_args():
    opts, args = getopt.do_longs([], "alpha=x", ["alpha="], ["y"])
    assert opts == [("--alpha", "x")]
    assert args == ["y"]


def test_do_shorts_bundle_ending_in_missing_argument():
    with pytest.raises(GetoptError) as info:
        getopt.do_shorts([], "ab", "ab:", [])
    assert info.value.opt == "b"


def test_repeated_long_option_occurrences_are_kept():
    assert getopt_fn(["--a=1", "--a=2"], "", ["a="]) == (
        [("--a", "1"), ("--a", "2")],
        [],
    )


def test_required_argument_consumes_double_dash_as_value():
    assert getopt_fn(["-a", "--"], "a:") == ([("-a", "--")], [])
    assert gnu_getopt(["-a", "--"], "a:") == ([("-a", "--")], [])


def test_long_has_args_empty_name_against_empty_entry():
    assert getopt.long_has_args("", [""]) == (False, "")


def test_long_option_empty_name_with_empty_longopts_entry_rejects_value():
    with pytest.raises(GetoptError) as info:
        getopt_fn(["--=x"], "", [""])
    assert info.value.opt == ""
    assert str(info.value) == "option -- must not have an argument"


def test_long_option_unique_prefix_of_flag_reports_flag_semantics():
    # 'al' uniquely identifies the flag 'alpha', so '=x' must be rejected.
    with pytest.raises(GetoptError) as info:
        getopt_fn(["--al=x"], "", ["alpha"])
    assert info.value.opt == "alpha"


def test_gnu_getopt_returns_operands_in_original_relative_order():
    argv = ["first", "--alpha", "mid", "-a", "last"]
    opts, rest = gnu_getopt(argv, "a", ["alpha"])
    assert opts == [("--alpha", ""), ("-a", "")]
    assert rest == ["first", "mid", "last"]


def test_getopt_and_gnu_getopt_agree_when_no_operands_present():
    argv = ["-a", "--beta=2", "-c"]
    assert getopt_fn(argv, "ac", ["beta="]) == gnu_getopt(argv, "ac", ["beta="])
