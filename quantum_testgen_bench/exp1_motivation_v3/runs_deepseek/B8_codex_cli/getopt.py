"""Deterministic pytest unit tests for the stdlib `getopt` module.

All symbols are imported from the real installed `getopt` package.
"""

import random

import pytest

import getopt as getopt_mod
from getopt import GetoptError, error, getopt, gnu_getopt


# --------------------------------------------------------------------------
# Module surface / exception class
# --------------------------------------------------------------------------

def test_public_names_exported():
    assert set(getopt_mod.__all__) == {"GetoptError", "error", "getopt", "gnu_getopt"}


def test_error_is_getopt_error_alias():
    assert error is GetoptError
    assert issubclass(GetoptError, Exception)


def test_getopt_error_default_attributes():
    exc = GetoptError("boom")
    assert exc.msg == "boom"
    assert exc.opt == ""
    assert str(exc) == "boom"


def test_getopt_error_with_opt_attribute():
    exc = GetoptError("bad option", "x")
    assert exc.msg == "bad option"
    assert exc.opt == "x"
    assert str(exc) == "bad option"
    # Exception.__init__(msg, opt) is called, so .args is a 2-tuple
    assert exc.args == ("bad option", "x")


def test_getopt_error_class_level_defaults():
    # class attributes exist as defaults
    assert GetoptError.opt == ""
    assert GetoptError.msg == ""


def test_getopt_error_raisable_and_catchable():
    with pytest.raises(GetoptError) as ei:
        raise GetoptError("nope", "z")
    assert ei.value.opt == "z"
    # backward-compatible name catches it as well
    with pytest.raises(error):
        raise GetoptError("nope", "z")


# --------------------------------------------------------------------------
# short_has_arg
# --------------------------------------------------------------------------

def test_short_has_arg_simple_flags():
    assert getopt_mod.short_has_arg("a", "abc") is False
    assert getopt_mod.short_has_arg("c", "abc") is False


def test_short_has_arg_requires_argument():
    assert getopt_mod.short_has_arg("a", "a:") is True
    assert getopt_mod.short_has_arg("b", "ab:") is True


def test_short_has_arg_last_char_colon_is_not_an_option():
    # a trailing ':' never matches a literal ':' option character
    with pytest.raises(GetoptError) as ei:
        getopt_mod.short_has_arg(":", "ab:")
    assert ei.value.opt == ":"


def test_short_has_arg_leading_colon_support():
    # ':a' means option 'a' takes no argument (POSIX leading-colon handling)
    assert getopt_mod.short_has_arg("a", ":a") is False
    assert getopt_mod.short_has_arg("b", ":ab:") is True


def test_short_has_arg_unknown_option_raises():
    with pytest.raises(GetoptError) as ei:
        getopt_mod.short_has_arg("z", "abc")
    assert ei.value.opt == "z"
    assert "not recognized" in str(ei.value)


def test_short_has_arg_empty_shortopts_raises():
    with pytest.raises(GetoptError) as ei:
        getopt_mod.short_has_arg("a", "")
    assert ei.value.opt == "a"


# --------------------------------------------------------------------------
# long_has_args
# --------------------------------------------------------------------------

def test_long_has_args_exact_match_no_arg():
    assert getopt_mod.long_has_args("alpha", ["alpha", "beta="]) == (False, "alpha")


def test_long_has_args_exact_match_with_arg():
    assert getopt_mod.long_has_args("alpha", ["alpha="]) == (True, "alpha")


def test_long_has_args_unique_prefix_no_arg():
    assert getopt_mod.long_has_args("al", ["alpha", "beta"]) == (False, "alpha")


def test_long_has_args_unique_prefix_with_arg():
    assert getopt_mod.long_has_args("al", ["alpha=", "beta"]) == (True, "alpha")


def test_long_has_args_unrecognized():
    with pytest.raises(GetoptError) as ei:
        getopt_mod.long_has_args("gamma", ["alpha", "beta"])
    assert ei.value.opt == "gamma"
    assert "not recognized" in str(ei.value)


def test_long_has_args_ambiguous_prefix():
    with pytest.raises(GetoptError) as ei:
        getopt_mod.long_has_args("a", ["alpha", "alpine"])
    assert ei.value.opt == "a"
    assert "not a unique prefix" in str(ei.value)


def test_long_has_args_empty_longopts_raises():
    with pytest.raises(GetoptError):
        getopt_mod.long_has_args("anything", [])


def test_long_has_args_exact_match_wins_over_prefix_ambiguity():
    # exact "a" present alongside other "a*" names -> no ambiguity
    assert getopt_mod.long_has_args("a", ["a", "alpha"]) == (False, "a")


def test_long_has_args_exact_with_equals_wins():
    assert getopt_mod.long_has_args("alpha", ["alpha=", "alphabeta"]) == (True, "alpha")


# --------------------------------------------------------------------------
# do_shorts
# --------------------------------------------------------------------------

def test_do_shorts_basic_flags():
    opts, args = getopt_mod.do_shorts([], "abc", "abc", [])
    assert opts == [("-a", ""), ("-b", ""), ("-c", "")]
    assert args == []


def test_do_shorts_appends_to_existing_opts():
    opts, args = getopt_mod.do_shorts([("-z", "")], "a", "a", [])
    assert opts == [("-z", ""), ("-a", "")]
    assert args == []


def test_do_shorts_option_with_attached_argument():
    opts, args = getopt_mod.do_shorts([], "abc", "a:", [])
    assert opts == [("-a", "bc")]
    assert args == []


def test_do_shorts_option_with_separate_argument():
    opts, args = getopt_mod.do_shorts([], "a", "a:", ["value", "rest"])
    assert opts == [("-a", "value")]
    assert args == ["rest"]


def test_do_shorts_mixed_flags_and_args():
    # "ab" with "a" taking an argument: the rest of the cluster ("b") is the arg
    opts, args = getopt_mod.do_shorts([], "ab", "a:b", ["x"])
    assert opts == [("-a", "b")]
    assert args == ["x"]


def test_getopt_consumes_following_args_sequentially():
    opts, args = getopt(["-a", "one", "-b", "two", "three"], "a:b:")
    assert opts == [("-a", "one"), ("-b", "two")]
    assert args == ["three"]


def test_do_shorts_missing_argument_raises():
    with pytest.raises(GetoptError) as ei:
        getopt_mod.do_shorts([], "a", "a:", [])
    assert ei.value.opt == "a"
    assert "requires argument" in str(ei.value)


def test_do_shorts_unknown_option_raises():
    with pytest.raises(GetoptError) as ei:
        getopt_mod.do_shorts([], "z", "a", [])
    assert ei.value.opt == "z"


def test_do_shorts_empty_optstring_is_noop():
    assert getopt_mod.do_shorts([], "", "abc", []) == ([], [])


# --------------------------------------------------------------------------
# do_longs
# --------------------------------------------------------------------------

def test_do_longs_flag_no_argument():
    opts, args = getopt_mod.do_longs([], "alpha", ["alpha"], [])
    assert opts == [("--alpha", "")]
    assert args == []


def test_do_longs_attached_argument_with_equals():
    opts, args = getopt_mod.do_longs([], "alpha=value", ["alpha="], [])
    assert opts == [("--alpha", "value")]
    assert args == []


def test_do_longs_separate_argument():
    opts, args = getopt_mod.do_longs([], "alpha", ["alpha="], ["value", "tail"])
    assert opts == [("--alpha", "value")]
    assert args == ["tail"]


def test_do_longs_empty_argument_after_equals_allowed():
    opts, args = getopt_mod.do_longs([], "alpha=", ["alpha="], [])
    assert opts == [("--alpha", "")]


def test_do_longs_missing_required_argument_raises():
    with pytest.raises(GetoptError) as ei:
        getopt_mod.do_longs([], "alpha", ["alpha="], [])
    assert ei.value.opt == "alpha"
    assert "requires argument" in str(ei.value)


def test_do_longs_argument_not_allowed_raises():
    with pytest.raises(GetoptError) as ei:
        getopt_mod.do_longs([], "alpha=value", ["alpha"], [])
    assert ei.value.opt == "alpha"
    assert "must not have an argument" in str(ei.value)


def test_do_longs_unknown_option_raises():
    with pytest.raises(GetoptError) as ei:
        getopt_mod.do_longs([], "nope", ["alpha"], [])
    assert ei.value.opt == "nope"


# --------------------------------------------------------------------------
# getopt() - short options
# --------------------------------------------------------------------------

def test_getopt_empty_args():
    assert getopt([], "abc") == ([], [])


def test_getopt_no_options():
    assert getopt(["foo", "bar"], "abc") == ([], ["foo", "bar"])


def test_getopt_single_flag():
    assert getopt(["-a"], "a") == ([("-a", "")], [])


def test_getopt_grouped_flags():
    assert getopt(["-abc"], "abc") == ([("-a", ""), ("-b", ""), ("-c", "")], [])


def test_getopt_stops_at_first_non_option():
    assert getopt(["-a", "file", "-b"], "ab") == ([("-a", "")], ["file", "-b"])


def test_getopt_returns_trailing_args_slice():
    opts, args = getopt(["-a", "x", "y", "z"], "a")
    assert opts == [("-a", "")]
    assert args == ["x", "y", "z"]


def test_getopt_option_argument_attached():
    assert getopt(["-avalue"], "a:") == ([("-a", "value")], [])


def test_getopt_option_argument_separate():
    assert getopt(["-a", "value"], "a:") == ([("-a", "value")], [])


def test_getopt_multiple_occurrences_preserved_in_order():
    opts, args = getopt(["-a", "-b", "-a"], "ab")
    assert opts == [("-a", ""), ("-b", ""), ("-a", "")]
    assert args == []


def test_getopt_repeated_option_with_arguments():
    opts, args = getopt(["-o", "1", "-o", "2"], "o:")
    assert opts == [("-o", "1"), ("-o", "2")]
    assert args == []


def test_getopt_double_dash_terminates_option_scanning():
    opts, args = getopt(["-a", "--", "-b", "c"], "ab")
    assert opts == [("-a", "")]
    assert args == ["-b", "c"]


def test_getopt_double_dash_alone():
    assert getopt(["--"], "a") == ([], [])


def test_getopt_lone_dash_is_not_an_option():
    assert getopt(["-", "a"], "a") == ([], ["-", "a"])


def test_getopt_unknown_dash_option_raises():
    with pytest.raises(GetoptError) as ei:
        getopt(["-x"], "a")
    assert ei.value.opt == "x"


def test_getopt_unknown_short_option_raises():
    with pytest.raises(GetoptError) as ei:
        getopt(["-z"], "ab")
    assert ei.value.opt == "z"


def test_getopt_missing_short_argument_raises():
    with pytest.raises(GetoptError) as ei:
        getopt(["-a"], "a:")
    assert ei.value.opt == "a"


def test_getopt_short_option_argument_can_look_like_option():
    assert getopt(["-a", "-b"], "a:") == ([("-a", "-b")], [])


def test_getopt_option_argument_can_be_dash_dash():
    assert getopt(["-a", "--"], "a:") == ([("-a", "--")], [])


# --------------------------------------------------------------------------
# getopt() - long options
# --------------------------------------------------------------------------

def test_getopt_long_flag():
    assert getopt(["--alpha"], "", ["alpha"]) == ([("--alpha", "")], [])


def test_getopt_long_with_equals():
    assert getopt(["--alpha=beta"], "", ["alpha="]) == ([("--alpha", "beta")], [])


def test_getopt_long_with_separate_argument():
    assert getopt(["--alpha", "beta"], "", ["alpha="]) == ([("--alpha", "beta")], [])


def test_getopt_long_abbreviation():
    assert getopt(["--al=x"], "", ["alpha="]) == ([("--alpha", "x")], [])


def test_getopt_long_abbreviation_flag():
    assert getopt(["--al"], "", ["alpha"]) == ([("--alpha", "")], [])


def test_getopt_mixed_long_and_short():
    # scanning stops at the first non-option ("b"); "-c" is left in args
    opts, args = getopt(["-a", "--beta", "b", "-c"], "ac:", ["beta"])
    assert opts == [("-a", ""), ("--beta", "")]
    assert args == ["b", "-c"]


def test_getopt_mixed_long_and_short_all_options_first():
    opts, args = getopt(["-a", "--beta", "-c", "b", "tail"], "ac:", ["beta"])
    assert opts == [("-a", ""), ("--beta", ""), ("-c", "b")]
    assert args == ["tail"]


def test_getopt_longopts_accepts_plain_string():
    assert getopt(["--alpha"], "", "alpha") == ([("--alpha", "")], [])


def test_getopt_longopts_accepts_tuple():
    assert getopt(["--alpha"], "", ("alpha",)) == ([("--alpha", "")], [])


def test_getopt_longopts_accepts_generator():
    assert getopt(["--alpha"], "", (x for x in ["alpha"])) == ([("--alpha", "")], [])


def test_getopt_long_unknown_option_raises():
    with pytest.raises(GetoptError) as ei:
        getopt(["--nope"], "", ["alpha"])
    assert ei.value.opt == "nope"


def test_getopt_long_missing_argument_raises():
    with pytest.raises(GetoptError) as ei:
        getopt(["--alpha"], "", ["alpha="])
    assert ei.value.opt == "alpha"


def test_getopt_long_unexpected_argument_raises():
    with pytest.raises(GetoptError) as ei:
        getopt(["--alpha=x"], "", ["alpha"])
    assert ei.value.opt == "alpha"


def test_getopt_long_ambiguous_prefix_raises():
    with pytest.raises(GetoptError) as ei:
        getopt(["--al"], "", ["alpha", "alpine"])
    assert ei.value.opt == "al"


def test_getopt_empty_long_option_name_matches_unique_prefix():
    # "--=x" has an empty name; with exactly one candidate it resolves to it,
    # and providing an argument to a no-arg option is an error.
    with pytest.raises(GetoptError) as ei:
        getopt(["--=x"], "", ["alpha"])
    assert ei.value.opt == "alpha"
    assert "must not have an argument" in str(ei.value)


def test_getopt_bare_double_dash_is_terminator_not_empty_option():
    # "--" alone is the terminator even when long options are declared
    assert getopt(["--"], "", ["alpha", "beta"]) == ([], [])
    assert getopt(["--", "--alpha"], "", ["alpha"]) == ([], ["--alpha"])


def test_getopt_long_option_stops_option_scanning_after_nonoption():
    opts, args = getopt(["--alpha", "z", "--beta"], "", ["alpha", "beta"])
    assert opts == [("--alpha", "")]
    assert args == ["z", "--beta"]


def test_getopt_does_not_mutate_input_args_list():
    args_in = ["-a", "b", "c"]
    snapshot = list(args_in)
    getopt(args_in, "a")
    assert args_in == snapshot


# --------------------------------------------------------------------------
# gnu_getopt() - intermixing
# --------------------------------------------------------------------------

def test_gnu_getopt_intermixes_options_and_args():
    opts, args = gnu_getopt(["-a", "file1", "-b", "file2"], "ab")
    assert opts == [("-a", ""), ("-b", "")]
    assert args == ["file1", "file2"]


def test_gnu_getopt_preserves_prog_arg_order():
    opts, args = gnu_getopt(["x", "y", "-a", "z"], "a")
    assert opts == [("-a", "")]
    assert args == ["x", "y", "z"]


def test_gnu_getopt_empty_args():
    assert gnu_getopt([], "abc") == ([], [])


def test_gnu_getopt_only_non_options():
    assert gnu_getopt(["foo", "bar"], "abc") == ([], ["foo", "bar"])


def test_gnu_getopt_double_dash_stops_and_keeps_remainder():
    opts, args = gnu_getopt(["-a", "--", "-b", "x"], "ab")
    assert opts == [("-a", "")]
    assert args == ["-b", "x"]


def test_gnu_getopt_double_dash_keeps_leading_nonoptions():
    opts, args = gnu_getopt(["f", "--", "-a"], "a")
    assert opts == []
    assert args == ["f", "-a"]


def test_gnu_getopt_lone_dash_is_prog_arg():
    assert gnu_getopt(["-", "-a"], "a") == ([("-a", "")], ["-"])


def test_gnu_getopt_long_and_short_intermixed():
    opts, args = gnu_getopt(["file", "--alpha=x", "-b"], "b", ["alpha="])
    assert opts == [("--alpha", "x"), ("-b", "")]
    assert args == ["file"]


def test_gnu_getopt_plus_prefix_forces_posix_mode():
    opts, args = gnu_getopt(["-a", "file", "-b"], "+ab")
    assert opts == [("-a", "")]
    assert args == ["file", "-b"]


def test_gnu_getopt_plus_prefix_stripped_from_shortopts():
    # '+' is consumed as a mode marker, not treated as an option letter
    assert gnu_getopt(["-a"], "+a") == ([("-a", "")], [])
    opts, args = gnu_getopt(["-a", "-b", "file"], "+ab")
    assert opts == [("-a", ""), ("-b", "")]
    assert args == ["file"]


def test_gnu_getopt_posixly_correct_env(monkeypatch):
    monkeypatch.setenv("POSIXLY_CORRECT", "1")
    opts, args = gnu_getopt(["-a", "file", "-b"], "ab")
    assert opts == [("-a", "")]
    assert args == ["file", "-b"]


def test_gnu_getopt_without_posixly_correct(monkeypatch):
    monkeypatch.delenv("POSIXLY_CORRECT", raising=False)
    opts, args = gnu_getopt(["-a", "file", "-b"], "ab")
    assert opts == [("-a", ""), ("-b", "")]
    assert args == ["file"]


def test_gnu_getopt_longopts_as_string():
    assert gnu_getopt(["--alpha"], "", "alpha") == ([("--alpha", "")], [])


def test_gnu_getopt_unknown_option_raises():
    with pytest.raises(GetoptError) as ei:
        gnu_getopt(["-z"], "ab")
    assert ei.value.opt == "z"


def test_gnu_getopt_missing_argument_raises():
    with pytest.raises(GetoptError) as ei:
        gnu_getopt(["--alpha"], "", ["alpha="])
    assert ei.value.opt == "alpha"


def test_gnu_getopt_does_not_mutate_input():
    args_in = ["-a", "x", "y"]
    snapshot = list(args_in)
    gnu_getopt(args_in, "a")
    assert args_in == snapshot


def test_gnu_getopt_handles_repeated_calls_deterministically():
    first = gnu_getopt(["-a", "m", "-b"], "ab")
    second = gnu_getopt(["-a", "m", "-b"], "ab")
    assert first == second


# --------------------------------------------------------------------------
# Invariants
# --------------------------------------------------------------------------

def test_options_have_leading_dash_prefix():
    opts, _ = getopt(["-a", "--beta=x"], "a", ["beta="])
    for name, _value in opts:
        assert name.startswith("-")


def test_option_values_are_strings():
    opts, _ = getopt(["-a", "-b", "--g=1"], "ab", ["g="])
    for _name, value in opts:
        assert isinstance(value, str)


def test_shortopt_without_argument_yields_empty_string_value():
    opts, _ = getopt(["-a"], "a")
    assert opts[0][1] == ""


def test_long_option_names_are_fully_expanded():
    opts, _ = getopt(["--bet=1"], "", ["alpha=", "beta="])
    assert opts == [("--beta", "1")]


def test_pairs_are_tuples():
    opts, args = getopt(["-a"], "a")
    assert isinstance(opts, list)
    assert isinstance(opts[0], tuple)
    assert isinstance(args, list)


# --------------------------------------------------------------------------
# Refinement pass: additional edge cases and behavioural invariants
# --------------------------------------------------------------------------

def test_shortopts_colon_only_after_real_option():
    assert getopt_mod.short_has_arg("a", "a:b") is True
    assert getopt_mod.short_has_arg("b", "a:b") is False
    # the ":" itself is never a valid option character
    with pytest.raises(GetoptError):
        getopt_mod.short_has_arg(":", "a:b")


def test_short_has_arg_returns_bool_type():
    assert getopt_mod.short_has_arg("a", "ab") is False
    assert getopt_mod.short_has_arg("b", "ab:") is True


def test_leading_colon_shortopts_parsed_without_argument():
    # getopt() has no POSIX "leading colon" special mode: "a" needs no argument
    assert getopt(["-a"], ":a") == ([("-a", "")], [])
    assert getopt_mod.short_has_arg("a", ":a") is False


def test_unknown_short_option_in_a_cluster_still_raises():
    with pytest.raises(GetoptError) as ei:
        getopt(["-abz"], "ab")
    assert ei.value.opt == "z"


def test_missing_argument_in_cluster_raises():
    with pytest.raises(GetoptError) as ei:
        getopt(["-ab"], "ab:")
    assert ei.value.opt == "b"
    assert "requires argument" in str(ei.value)


def test_option_argument_can_contain_equals_sign():
    assert getopt(["-a", "k=v"], "a:") == ([("-a", "k=v")], [])


def test_long_option_value_may_contain_equals_sign():
    assert getopt(["--alpha=a=b=c"], "", ["alpha="]) == ([("--alpha", "a=b=c")], [])


def test_long_option_separate_value_is_not_split():
    opts, args = getopt(["--alpha", "x=y"], "", ["alpha="])
    assert opts == [("--alpha", "x=y")]
    assert args == []


def test_long_option_equals_with_empty_value_plus_trailing_args():
    opts, args = getopt(["--alpha=", "f"], "", ["alpha="])
    assert opts == [("--alpha", "")]
    assert args == ["f"]


def test_unicode_option_names_and_values():
    opts, args = getopt(["--\u03b1\u03b2=\u4e2d\u6587"], "", ["\u03b1\u03b2="])
    assert opts == [("--\u03b1\u03b2", "\u4e2d\u6587")]
    assert args == []


def test_empty_string_argument_is_a_non_option():
    assert getopt(["", "-a"], "a") == ([], ["", "-a"])


def test_gnu_getopt_empty_string_is_a_prog_arg():
    opts, args = gnu_getopt(["", "-a"], "a")
    assert opts == [("-a", "")]
    assert args == [""]


def test_gnu_getopt_posixly_correct_empty_value_is_falsy(monkeypatch):
    # an empty POSIXLY_CORRECT value does not enable POSIX mode
    monkeypatch.setenv("POSIXLY_CORRECT", "")
    opts, args = gnu_getopt(["-a", "file", "-b"], "ab")
    assert opts == [("-a", ""), ("-b", "")]
    assert args == ["file"]


def test_gnu_getopt_plus_prefix_with_posixly_correct_env(monkeypatch):
    monkeypatch.setenv("POSIXLY_CORRECT", "1")
    opts, args = gnu_getopt(["-a", "file", "-b"], "+ab")
    assert opts == [("-a", "")]
    assert args == ["file", "-b"]


def test_gnu_getopt_multiple_non_option_runs_kept_in_order():
    opts, args = gnu_getopt(["p", "-a", "q", "r", "--beta", "s"], "a", ["beta"])
    assert opts == [("-a", ""), ("--beta", "")]
    assert args == ["p", "q", "r", "s"]


def test_gnu_getopt_long_option_argument_not_treated_as_prog_arg():
    opts, args = gnu_getopt(["--alpha", "value", "file"], "", ["alpha="])
    assert opts == [("--alpha", "value")]
    assert args == ["file"]


def test_gnu_getopt_double_dash_after_prog_args():
    opts, args = gnu_getopt(["f", "-a", "--", "-b"], "ab")
    assert opts == [("-a", "")]
    assert args == ["f", "-b"]


def test_do_longs_accumulates_into_passed_list():
    opts, args = getopt_mod.do_longs([("--prev", "1")], "alpha", ["alpha"], [])
    assert opts == [("--prev", "1"), ("--alpha", "")]
    assert args == []


def test_do_shorts_returns_args_untouched_when_no_cluster():
    assert getopt_mod.do_shorts([], "", "abc", ["keep"]) == ([], ["keep"])


def test_do_shorts_multiple_clusters_via_getopt():
    opts, args = getopt(["-ab", "-c", "v"], "abc:")
    assert opts == [("-a", ""), ("-b", ""), ("-c", "v")]
    assert args == []


def test_error_message_mentions_option_name():
    with pytest.raises(GetoptError) as ei:
        getopt(["--alpha"], "", ["alpha="])
    assert "--alpha" in str(ei.value)
    with pytest.raises(GetoptError) as ei:
        getopt(["-z"], "ab")
    assert "-z" in str(ei.value)


def test_getopt_error_pickle_roundtrip_preserves_attributes():
    import pickle
    exc = GetoptError("boom", "x")
    restored = pickle.loads(pickle.dumps(exc))
    assert isinstance(restored, GetoptError)
    assert restored.msg == "boom"
    assert restored.opt == "x"
    assert str(restored) == "boom"


def test_getopt_error_raise_from_getopt_is_catchable_as_error_alias():
    with pytest.raises(error) as ei:
        getopt(["--nope"], "", [])
    assert isinstance(ei.value, GetoptError)


def test_getopt_accepts_tuple_args():
    opts, args = getopt(("-a", "x"), "a")
    assert opts == [("-a", "")]
    assert list(args) == ["x"]


def test_result_pairs_are_immutable_tuples():
    opts, _ = getopt(["-a", "--b=1"], "a", ["b="])
    for pair in opts:
        assert isinstance(pair, tuple)
        assert len(pair) == 2


def test_short_and_long_option_order_is_preserved():
    opts, _ = getopt(["--beta", "-a", "--alpha=x"], "a", ["alpha=", "beta"])
    assert opts == [("--beta", ""), ("-a", ""), ("--alpha", "x")]


def test_randomised_short_option_round_trip_is_deterministic():
    rng = random.Random(20240101)
    flags = ["-a", "-d"]
    arg_opts = ["-b", "-c"]
    for _ in range(40):
        expected = []
        argv = []
        for _ in range(rng.randint(0, 12)):
            if rng.random() < 0.5:
                flag = rng.choice(flags)
                expected.append((flag, ""))
                argv.append(flag)
            else:
                opt = rng.choice(arg_opts)
                value = "v%d" % rng.randrange(1000)
                expected.append((opt, value))
                argv.extend([opt, value])
        opts, args = getopt(list(argv), "ab:c:d")
        assert opts == expected
        assert args == []


def test_randomised_long_option_round_trip_is_deterministic():
    rng = random.Random(99)
    spec = ["alpha", "beta=", "gamma="]
    for _ in range(40):
        expected = []
        argv = []
        for _ in range(rng.randint(0, 8)):
            name = rng.choice(spec)
            if name.endswith("="):
                base = name[:-1]
                value = "x%d" % rng.randrange(100)
                style = rng.choice(["equals", "separate"])
                if style == "equals":
                    argv.append("--{}={}".format(base, value))
                else:
                    argv.extend(["--" + base, value])
                expected.append(("--" + base, value))
            else:
                argv.append("--" + name)
                expected.append(("--" + name, ""))
        opts, args = getopt(list(argv), "", spec)
        assert opts == expected
        assert args == []


def test_randomised_gnu_getopt_preserves_non_option_order():
    rng = random.Random(7)
    for _ in range(40):
        flags_expected = []
        prog_expected = []
        argv = []
        for i in range(rng.randint(0, 10)):
            if rng.random() < 0.5:
                argv.append("-a")
                flags_expected.append(("-a", ""))
            else:
                token = "f%d" % i
                argv.append(token)
                prog_expected.append(token)
        opts, args = gnu_getopt(list(argv), "a")
        assert opts == flags_expected
        assert args == prog_expected


def test_getopt_is_deterministic_across_repeated_calls():
    sample = ["-a", "x", "--beta=1", "--", "-c"]
    results = [getopt(list(sample), "ac", ["beta="]) for _ in range(5)]
    assert all(r == results[0] for r in results)


def test_getopt_output_args_is_a_list():
    _, args = getopt(["-a", "x", "y"], "a")
    assert isinstance(args, list)
    assert args == ["x", "y"]


# --------------------------------------------------------------------------
# Final refinement pass: defaults, keyword calls, remaining branches
# --------------------------------------------------------------------------

def test_getopt_accepts_keyword_arguments():
    assert getopt(args=["-a"], shortopts="a") == ([("-a", "")], [])
    assert getopt(args=["--alpha"], shortopts="", longopts=["alpha"]) == (
        [("--alpha", "")], [])


def test_longopts_default_is_not_mutated_by_calls():
    # calling repeatedly must not accumulate state in the default argument
    for _ in range(3):
        opts, args = getopt(["-a", "rest"], "a")
        assert opts == [("-a", "")]
        assert args == ["rest"]


def test_longopts_declared_both_with_and_without_equals():
    # exact name match wins, so no argument is accepted
    assert getopt(["--alpha"], "", ["alpha", "alpha="]) == ([("--alpha", "")], [])
    with pytest.raises(GetoptError) as ei:
        getopt(["--alpha=1"], "", ["alpha", "alpha="])
    assert ei.value.opt == "alpha"


def test_gnu_getopt_plus_only_shortopts_becomes_empty():
    with pytest.raises(GetoptError) as ei:
        gnu_getopt(["-a"], "+")
    assert ei.value.opt == "a"
    assert gnu_getopt([], "+") == ([], [])


def test_gnu_getopt_prog_args_is_list_type():
    _opts, args = gnu_getopt(["a", "b"], "x")
    assert isinstance(args, list)
    assert args == ["a", "b"]


def test_gnu_getopt_option_argument_consumed_even_if_dash_leading():
    opts, args = gnu_getopt(["-a", "-x", "f"], "a:")
    assert opts == [("-a", "-x")]
    assert args == ["f"]


def test_getopt_returns_fresh_lists_each_call():
    first_opts, first_args = getopt(["-a"], "a")
    first_opts.append(("sentinel", ""))
    second_opts, second_args = getopt(["-a"], "a")
    assert second_opts == [("-a", "")]
    assert second_args == []


def test_long_option_prefix_that_matches_only_longer_option_with_equals():
    # "--alp" must expand to "alpha" and take the following argument
    assert getopt(["--alp", "v"], "", ["alpha="]) == ([("--alpha", "v")], [])


def test_long_option_prefix_shared_with_two_names_is_ambiguous_only_when_needed():
    longopts = ["alpha", "alphabet"]
    assert getopt(["--alpha"], "", longopts) == ([("--alpha", "")], [])
    with pytest.raises(GetoptError) as ei:
        getopt(["--alph"], "", longopts)
    assert ei.value.opt == "alph"


def test_getopt_long_option_requires_argument_even_with_empty_string_value():
    # an explicit empty string is still a valid argument
    assert getopt(["--alpha", ""], "", ["alpha="]) == ([("--alpha", "")], [])
    assert getopt(["--alpha", ""], "", ["alpha="])[1] == []


def test_do_shorts_and_do_longs_are_exposed_module_functions():
    for name in ("do_shorts", "do_longs", "short_has_arg", "long_has_args"):
        assert callable(getattr(getopt_mod, name))


def test_getopt_whitespace_only_option_is_unknown():
    with pytest.raises(GetoptError) as ei:
        getopt(["-- "], "", ["alpha"])
    assert ei.value.opt == " "


def test_gnu_getopt_long_then_short_after_prog_arg():
    opts, args = gnu_getopt(["f", "--alpha=1", "-b", "-a"], "ab", ["alpha="])
    assert opts == [("--alpha", "1"), ("-b", ""), ("-a", "")]
    assert args == ["f"]


def test_combined_short_cluster_with_trailing_arg_option():
    opts, args = getopt(["-ab", "value"], "a:b")
    assert opts == [("-a", "b")]
    assert args == ["value"]


def test_gnu_getopt_stops_only_at_double_dash_in_posix_mode():
    opts, args = gnu_getopt(["-a", "x", "-b"], "+ab")
    assert opts == [("-a", "")]
    assert args == ["x", "-b"]
