"""Comprehensive pytest suite for the stdlib getopt module."""

import pytest
import getopt


class TestModuleSurface:
    def test_all_exports(self):
        assert set(getopt.__all__) == {"GetoptError", "error", "getopt", "gnu_getopt"}

    def test_error_is_getopterror_alias(self):
        assert getopt.error is getopt.GetoptError

    def test_functions_callable(self):
        assert callable(getopt.getopt)
        assert callable(getopt.gnu_getopt)
        assert callable(getopt.do_longs)
        assert callable(getopt.do_shorts)
        assert callable(getopt.long_has_args)
        assert callable(getopt.short_has_arg)


class TestGetoptError:
    def test_is_exception_subclass(self):
        assert issubclass(getopt.GetoptError, Exception)

    def test_default_attributes(self):
        e = getopt.GetoptError("boom")
        assert e.msg == "boom"
        assert e.opt == ""
        assert str(e) == "boom"
        assert e.args == ("boom", "")

    def test_with_opt(self):
        e = getopt.GetoptError("bad", "x")
        assert e.msg == "bad"
        assert e.opt == "x"
        assert str(e) == "bad"
        assert e.args == ("bad", "x")

    def test_class_level_defaults(self):
        assert getopt.GetoptError.opt == ""
        assert getopt.GetoptError.msg == ""

    def test_can_be_raised_and_caught_as_error_alias(self):
        with pytest.raises(getopt.error) as ei:
            raise getopt.GetoptError("nope", "z")
        assert ei.value.opt == "z"
        assert str(ei.value) == "nope"


class TestGetoptShort:
    def test_no_args(self):
        assert getopt.getopt([], "abc") == ([], [])

    def test_single_flag(self):
        assert getopt.getopt(["-a"], "abc") == ([("-a", "")], [])

    def test_multiple_flags_separate(self):
        assert getopt.getopt(["-a", "-b"], "abc") == ([("-a", ""), ("-b", "")], [])

    def test_bundled_flags(self):
        assert getopt.getopt(["-abc"], "abc") == ([("-a", ""), ("-b", ""), ("-c", "")], [])

    def test_option_with_inline_argument(self):
        assert getopt.getopt(["-avalue"], "a:") == ([("-a", "value")], [])

    def test_option_with_separate_argument(self):
        assert getopt.getopt(["-a", "value"], "a:") == ([("-a", "value")], [])

    def test_bundled_flags_then_option_with_argument(self):
        assert getopt.getopt(["-bca", "val"], "a:bc") == ([("-b", ""), ("-c", ""), ("-a", "val")], [])

    def test_trailing_non_option_args_preserved(self):
        assert getopt.getopt(["-a", "x", "y", "z"], "a") == ([("-a", "")], ["x", "y", "z"])

    def test_stops_at_first_non_option(self):
        opts, args = getopt.getopt(["foo", "-a"], "a")
        assert opts == []
        assert args == ["foo", "-a"]

    def test_repeated_option_preserved_in_order(self):
        assert getopt.getopt(["-a", "-a"], "a") == ([("-a", ""), ("-a", "")], [])

    def test_multiple_arguments_for_repeated_options(self):
        opts, args = getopt.getopt(["-o", "1", "-o", "2", "rest"], "o:")
        assert opts == [("-o", "1"), ("-o", "2")]
        assert args == ["rest"]

    def test_colon_leading_optspec(self):
        assert getopt.getopt(["-a"], ":a") == ([("-a", "")], [])

    def test_argument_that_looks_like_option(self):
        assert getopt.getopt(["-a", "-b"], "a:") == ([("-a", "-b")], [])

    def test_argument_can_be_empty_string(self):
        assert getopt.getopt(["-a", ""], "a:") == ([("-a", "")], [])

    def test_bundled_with_argument_consumes_rest(self):
        assert getopt.getopt(["-ab", "rest"], "a:b") == ([("-a", "b")], ["rest"])

    def test_lone_dash_is_a_non_option_argument(self):
        opts, args = getopt.getopt(["-", "-a"], "a")
        assert opts == []
        assert args == ["-", "-a"]

    def test_lone_dash_alone_stops_parsing(self):
        assert getopt.getopt(["-"], "a") == ([], ["-"])

    def test_dashdash_terminates_option_parsing(self):
        opts, args = getopt.getopt(["-a", "--", "-b", "x"], "ab")
        assert opts == [("-a", "")]
        assert args == ["-b", "x"]

    def test_dashdash_leading(self):
        assert getopt.getopt(["--", "-a"], "a") == ([], ["-a"])

    def test_dashdash_is_removed_from_result(self):
        assert getopt.getopt(["--"], "a") == ([], [])

    def test_dashdash_followed_by_args(self):
        assert getopt.getopt(["--", "a", "b"], "a") == ([], ["a", "b"])

    def test_opts_are_tuples(self):
        opts, _ = getopt.getopt(["-a", "1"], "a:")
        assert opts == [("-a", "1")]
        assert isinstance(opts[0], tuple)


class TestGetoptShortErrors:
    def test_unknown_short_option(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.getopt(["-x"], "abc")
        assert ei.value.opt == "x"
        assert ei.value.msg == "option -x not recognized"

    def test_unknown_short_in_bundle(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.getopt(["-ax"], "a")
        assert ei.value.opt == "x"

    def test_missing_argument_end_of_list(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.getopt(["-a"], "a:")
        assert ei.value.opt == "a"
        assert ei.value.msg == "option -a requires argument"

    def test_missing_argument_bundled(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.getopt(["-ba"], "a:b")
        assert ei.value.opt == "a"

    def test_colon_only_optspec_a_is_a_flag(self):
        # ':' only signals an argument when it directly follows an option letter
        assert getopt.getopt(["-a"], "::a") == ([("-a", "")], [])


class TestGetoptLong:
    def test_simple_long_flag(self):
        assert getopt.getopt(["--alpha"], "", ["alpha"]) == ([("--alpha", "")], [])

    def test_long_option_with_argument_separate(self):
        assert getopt.getopt(["--alpha", "val"], "", ["alpha="]) == ([("--alpha", "val")], [])

    def test_long_option_with_argument_inline(self):
        assert getopt.getopt(["--alpha=val"], "", ["alpha="]) == ([("--alpha", "val")], [])

    def test_long_option_inline_empty_argument(self):
        assert getopt.getopt(["--alpha="], "", ["alpha="]) == ([("--alpha", "")], [])

    def test_abbreviated_unique_long_flag(self):
        assert getopt.getopt(["--alph"], "", ["alpha"]) == ([("--alpha", "")], [])

    def test_abbreviated_unique_long_with_arg(self):
        assert getopt.getopt(["--alph=v"], "", ["alpha="]) == ([("--alpha", "v")], [])

    def test_double_dash_used_as_terminator(self):
        opts, args = getopt.getopt(["--", "--alpha"], "", ["alpha"])
        assert opts == []
        assert args == ["--alpha"]

    def test_mixing_short_and_long(self):
        opts, args = getopt.getopt(["-a", "--beta", "x", "--gamma=7"], "a", ["beta=", "gamma="])
        assert opts == [("-a", ""), ("--beta", "x"), ("--gamma", "7")]
        assert args == []

    def test_longopts_as_plain_string(self):
        assert getopt.getopt(["--alpha"], "", "alpha") == ([("--alpha", "")], [])

    def test_longopts_as_tuple(self):
        assert getopt.getopt(["--alpha"], "", ("alpha",)) == ([("--alpha", "")], [])

    def test_longopts_not_mutated(self):
        original = ["alpha=", "beta"]
        copy = list(original)
        getopt.getopt(["--alpha", "x"], "", original)
        assert original == copy

    def test_long_option_argument_looking_like_option(self):
        assert getopt.getopt(["--alpha", "--beta"], "", ["alpha=", "beta"]) == ([("--alpha", "--beta")], [])

    def test_stops_at_non_option_before_long(self):
        opts, args = getopt.getopt(["x", "--alpha"], "", ["alpha"])
        assert opts == []
        assert args == ["x", "--alpha"]

    def test_long_exact_match_preferred_over_prefix(self):
        assert getopt.getopt(["--beta"], "", ["beta", "beta="]) == ([("--beta", "")], [])

    def test_long_option_with_equals_in_value(self):
        assert getopt.getopt(["--alpha=a=b"], "", ["alpha="]) == ([("--alpha", "a=b")], [])


class TestGetoptLongErrors:
    def test_unknown_long_option(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.getopt(["--unknown"], "", ["alpha"])
        assert ei.value.opt == "unknown"
        assert ei.value.msg == "option --unknown not recognized"

    def test_no_long_options_provided(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.getopt(["--alpha"], "", [])
        assert ei.value.opt == "alpha"

    def test_ambiguous_prefix(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.getopt(["--a"], "", ["alpha", "abeta"])
        assert ei.value.opt == "a"
        assert ei.value.msg == "option --a not a unique prefix"

    def test_missing_long_argument(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.getopt(["--alpha"], "", ["alpha="])
        assert ei.value.opt == "alpha"
        assert ei.value.msg == "option --alpha requires argument"

    def test_long_flag_given_argument_is_error(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.getopt(["--alpha=x"], "", ["alpha"])
        assert ei.value.opt == "alpha"
        assert ei.value.msg == "option --alpha must not have an argument"

    def test_long_prefix_ambiguity_with_equal(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.getopt(["--al"], "", ["alpha=", "alpine="])
        assert ei.value.opt == "al"


class TestGnuGetopt:
    def test_intermixed_option_and_non_option(self):
        opts, args = getopt.gnu_getopt(["-a", "x", "-b", "y"], "ab")
        assert opts == [("-a", ""), ("-b", "")]
        assert args == ["x", "y"]

    def test_only_non_options(self):
        assert getopt.gnu_getopt(["x", "y"], "ab") == ([], ["x", "y"])

    def test_only_options(self):
        assert getopt.gnu_getopt(["-a", "-b"], "ab") == ([("-a", ""), ("-b", "")], [])

    def test_empty_args(self):
        assert getopt.gnu_getopt([], "ab") == ([], [])

    def test_dashdash_stops_parsing_keeps_rest(self):
        opts, args = getopt.gnu_getopt(["-a", "--", "-b", "x"], "ab")
        assert opts == [("-a", "")]
        assert args == ["-b", "x"]

    def test_plus_prefix_makes_options_first(self):
        opts, args = getopt.gnu_getopt(["-a", "x", "-b"], "+ab")
        assert opts == [("-a", "")]
        assert args == ["x", "-b"]

    def test_plus_prefix_stripped_from_shortopts(self):
        opts, _ = getopt.gnu_getopt(["-a"], "+ab")
        assert opts == [("-a", "")]

    def test_long_options_intermixed(self):
        opts, args = getopt.gnu_getopt(["x", "--alpha", "y"], "", ["alpha"])
        assert opts == [("--alpha", "")]
        assert args == ["x", "y"]

    def test_long_option_with_arg_intermixed(self):
        opts, args = getopt.gnu_getopt(["x", "--alpha", "v"], "", ["alpha="])
        assert opts == [("--alpha", "v")]
        assert args == ["x"]

    def test_lone_dash_is_non_option(self):
        opts, args = getopt.gnu_getopt(["-", "-a"], "a")
        assert opts == [("-a", "")]
        assert args == ["-"]

    def test_longopts_as_string(self):
        assert getopt.gnu_getopt(["--alpha"], "", "alpha") == ([("--alpha", "")], [])

    def test_longopts_not_mutated(self):
        original = ["alpha=", "beta"]
        copy = list(original)
        getopt.gnu_getopt(["--beta"], "", original)
        assert original == copy

    def test_unknown_short_option_error(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.gnu_getopt(["-x"], "ab")
        assert ei.value.opt == "x"

    def test_missing_argument_error(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.gnu_getopt(["-a"], "a:")
        assert ei.value.opt == "a"

    def test_unknown_long_error(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.gnu_getopt(["--nope"], "", ["alpha"])
        assert ei.value.opt == "nope"


class TestGnuGetoptPosixlyCorrect:
    def test_posixly_correct_env_stops_at_first_non_option(self, monkeypatch):
        monkeypatch.setenv("POSIXLY_CORRECT", "1")
        opts, args = getopt.gnu_getopt(["-a", "x", "-b"], "ab")
        assert opts == [("-a", "")]
        assert args == ["x", "-b"]

    def test_posixly_correct_env_unset_allows_intermixing(self, monkeypatch):
        monkeypatch.delenv("POSIXLY_CORRECT", raising=False)
        opts, args = getopt.gnu_getopt(["-a", "x", "-b"], "ab")
        assert opts == [("-a", ""), ("-b", "")]
        assert args == ["x"]

    def test_posixly_correct_empty_string_is_falsy(self, monkeypatch):
        monkeypatch.setenv("POSIXLY_CORRECT", "")
        opts, args = getopt.gnu_getopt(["-a", "x", "-b"], "ab")
        assert opts == [("-a", ""), ("-b", "")]
        assert args == ["x"]

    def test_plus_prefix_beats_env(self, monkeypatch):
        monkeypatch.delenv("POSIXLY_CORRECT", raising=False)
        opts, args = getopt.gnu_getopt(["-a", "x", "-b"], "+ab")
        assert opts == [("-a", "")]
        assert args == ["x", "-b"]


class TestLongHasArgs:
    def test_exact_flag(self):
        assert getopt.long_has_args("alpha", ["alpha"]) == (False, "alpha")

    def test_exact_with_equals(self):
        assert getopt.long_has_args("alpha", ["alpha="]) == (True, "alpha")

    def test_unique_prefix_flag(self):
        assert getopt.long_has_args("alph", ["alpha"]) == (False, "alpha")

    def test_unique_prefix_with_equals(self):
        assert getopt.long_has_args("alph", ["alpha="]) == (True, "alpha")

    def test_not_recognized(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.long_has_args("zzz", ["alpha"])
        assert ei.value.msg == "option --zzz not recognized"

    def test_ambiguous(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.long_has_args("a", ["alpha", "abeta"])
        assert ei.value.msg == "option --a not a unique prefix"

    def test_empty_longopts(self):
        with pytest.raises(getopt.GetoptError):
            getopt.long_has_args("alpha", [])

    def test_exact_preferred_over_prefix_variant(self):
        assert getopt.long_has_args("beta", ["beta", "beta="]) == (False, "beta")

    def test_equals_variant_when_flag_absent(self):
        assert getopt.long_has_args("beta", ["beta=", "betamax"]) == (True, "beta")

    def test_exact_equals_full_match(self):
        assert getopt.long_has_args("beta", ["beta="]) == (True, "beta")


class TestShortHasArg:
    def test_flag(self):
        assert getopt.short_has_arg("a", "abc") is False

    def test_requires_arg(self):
        assert getopt.short_has_arg("a", "a:") is True

    def test_middle_option(self):
        # In "ab:c", the colon follows 'b', so 'b' takes an argument and 'c'
        # is an ordinary flag.
        assert getopt.short_has_arg("b", "ab:c") is True
        assert getopt.short_has_arg("c", "ab:c") is False

    def test_not_recognized(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.short_has_arg("z", "abc")
        assert ei.value.opt == "z"
        assert ei.value.msg == "option -z not recognized"

    def test_colon_never_matches_as_option(self):
        with pytest.raises(getopt.GetoptError):
            getopt.short_has_arg(":", "a:")

    def test_returns_bool(self):
        assert getopt.short_has_arg("a", "a") is False
        assert getopt.short_has_arg("a", "a:") is True

    def test_empty_shortopts(self):
        with pytest.raises(getopt.GetoptError):
            getopt.short_has_arg("a", "")


class TestDoShortsLongsDirect:
    def test_do_shorts_simple(self):
        opts, args = getopt.do_shorts([], "abc", "abc", [])
        assert opts == [("-a", ""), ("-b", ""), ("-c", "")]
        assert args == []

    def test_do_shorts_with_arg_from_args(self):
        opts, args = getopt.do_shorts([], "a", "a:", ["value"])
        assert opts == [("-a", "value")]
        assert args == []

    def test_do_shorts_appends_to_existing(self):
        opts, _ = getopt.do_shorts([("-z", "")], "a", "az", [])
        assert opts == [("-z", ""), ("-a", "")]

    def test_do_shorts_empty_optstring(self):
        opts, args = getopt.do_shorts([], "", "ab", [])
        assert opts == []
        assert args == []

    def test_do_longs_simple(self):
        opts, args = getopt.do_longs([], "alpha", ["alpha"], [])
        assert opts == [("--alpha", "")]
        assert args == []

    def test_do_longs_with_inline_arg(self):
        opts, args = getopt.do_longs([], "alpha=v", ["alpha="], [])
        assert opts == [("--alpha", "v")]
        assert args == []

    def test_do_longs_with_separate_arg(self):
        opts, args = getopt.do_longs([], "alpha", ["alpha="], ["v"])
        assert opts == [("--alpha", "v")]
        assert args == []

    def test_do_longs_appends_to_existing(self):
        opts, _ = getopt.do_longs([("--z", "")], "alpha", ["alpha"], [])
        assert opts == [("--z", ""), ("--alpha", "")]


class TestAdditionalEdgeCases:
    def test_getopt_accepts_tuple_args(self):
        # Slicing the trailing arguments preserves the input sequence type.
        opts, args = getopt.getopt(("-a", "-b", "x"), "ab")
        assert opts == [("-a", ""), ("-b", "")]
        assert args == ("x",)

    def test_getopt_args_not_mutated(self):
        original = ["-a", "x"]
        copy = list(original)
        getopt.getopt(original, "a")
        assert original == copy

    def test_gnu_args_not_mutated(self):
        original = ["-a", "x", "-b"]
        copy = list(original)
        getopt.gnu_getopt(original, "ab")
        assert original == copy

    def test_mixed_bundle_with_unknown_after_known(self):
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.getopt(["-abz"], "ab")
        assert ei.value.opt == "z"

    def test_mixed_bundle_then_accepted(self):
        assert getopt.getopt(["-ab"], "ab") == ([("-a", ""), ("-b", "")], [])

    def test_long_option_empty_value_via_separate_empty_string(self):
        assert getopt.getopt(["--alpha", ""], "", ["alpha="]) == ([("--alpha", "")], [])

    def test_long_option_prefix_of_multiple_with_equals(self):
        # --alp matches only alpha and alphabeta prefixed; alpha and alphabeta
        with pytest.raises(getopt.GetoptError) as ei:
            getopt.getopt(["--alp"], "", ["alpha", "alphabeta"])
        assert ei.value.opt == "alp"

    def test_long_option_single_letter_prefix_unique(self):
        assert getopt.getopt(["--b"], "", ["beta"]) == ([("--beta", "")], [])

    def test_gnu_dashdash_at_end(self):
        opts, args = getopt.gnu_getopt(["x", "--"], "a")
        assert opts == []
        assert args == ["x"]

    def test_gnu_dashdash_removed(self):
        assert getopt.gnu_getopt(["--"], "a") == ([], [])

    def test_gnu_multiple_non_options_preserved(self):
        opts, args = getopt.gnu_getopt(["a", "b", "-c", "d"], "c")
        assert opts == [("-c", "")]
        assert args == ["a", "b", "d"]

    def test_short_option_arg_is_dashdash_literal(self):
        assert getopt.getopt(["-a", "--"], "a:") == ([("-a", "--")], [])

    def test_short_option_arg_is_lone_dash(self):
        assert getopt.getopt(["-a", "-"], "a:") == ([("-a", "-")], [])

    def test_getopt_stops_at_dashdash_and_returns_remaining(self):
        opts, args = getopt.getopt(["--", "-a", "b"], "a")
        assert opts == []
        assert args == ["-a", "b"]

    def test_gnu_long_abbrev_with_separate_arg(self):
        assert getopt.gnu_getopt(["--alph", "v"], "", ["alpha="]) == ([("--alpha", "v")], [])

    def test_do_shorts_multiple_options_one_with_arg(self):
        opts, args = getopt.do_shorts([], "ab", "a:b", ["v"])
        assert opts == [("-a", "b")]
        assert args == ["v"]

    def test_do_shorts_error_unknown(self):
        with pytest.raises(getopt.GetoptError):
            getopt.do_shorts([], "z", "ab", [])

    def test_do_longs_error_missing_arg(self):
        with pytest.raises(getopt.GetoptError):
            getopt.do_longs([], "alpha", ["alpha="], [])

    def test_result_opts_is_a_list(self):
        opts, args = getopt.getopt(["-a"], "a")
        assert isinstance(opts, list)
        assert isinstance(args, list)

    def test_gnu_result_types(self):
        opts, args = getopt.gnu_getopt(["-a", "x"], "a")
        assert isinstance(opts, list)
        assert isinstance(args, list)
        assert isinstance(opts[0], tuple)


class TestFinalRefinements:
    def test_getopt_order_of_opts_matches_input(self):
        opts, _ = getopt.getopt(["-c", "-a", "-b"], "abc")
        assert opts == [("-c", ""), ("-a", ""), ("-b", "")]

    def test_getopt_short_arg_then_trailing_args(self):
        opts, args = getopt.getopt(["-a", "v", "x", "-b"], "a:")
        assert opts == [("-a", "v")]
        assert args == ["x", "-b"]

    def test_gnu_first_option_after_many_non_options(self):
        opts, args = getopt.gnu_getopt(["a", "b", "c", "-x"], "x")
        assert opts == [("-x", "")]
        assert args == ["a", "b", "c"]

    def test_gnu_order_preserved_with_intermix(self):
        opts, args = getopt.gnu_getopt(["a", "-x", "b", "-y"], "xy")
        assert opts == [("-x", ""), ("-y", "")]
        assert args == ["a", "b"]

    def test_long_and_short_same_result_shape(self):
        short_opts, _ = getopt.getopt(["-a", "1"], "a:")
        long_opts, _ = getopt.getopt(["--alpha", "1"], "", ["alpha="])
        assert short_opts == [("-a", "1")]
        assert long_opts == [("--alpha", "1")]

    def test_long_abbreviation_returns_full_name(self):
        # abbreviations are expanded to the canonical long option name
        opts, _ = getopt.getopt(["--alp"], "", ["alpha"])
        assert opts == [("--alpha", "")]

    def test_getopterror_str_is_msg_not_repr(self):
        e = getopt.GetoptError("the message", "o")
        assert str(e) == "the message"
        assert "the message" in repr(e)

    def test_getopterror_catchable_as_generic_exception(self):
        try:
            getopt.getopt(["-z"], "a")
        except Exception as exc:  # noqa: BLE001
            assert isinstance(exc, getopt.GetoptError)
        else:  # pragma: no cover
            raise AssertionError("expected an exception")

    def test_multiple_long_options_sequence(self):
        opts, args = getopt.getopt(
            ["--alpha", "--beta", "v", "--gamma=z"], "", ["alpha", "beta=", "gamma="]
        )
        assert opts == [("--alpha", ""), ("--beta", "v"), ("--gamma", "z")]
        assert args == []

    def test_empty_shortopts_rejects_any_short(self):
        with pytest.raises(getopt.GetoptError):
            getopt.getopt(["-a"], "")

    def test_getopt_with_dashdash_only_returns_empty(self):
        assert getopt.getopt(["--"], "") == ([], [])

    def test_gnu_getopt_returns_lists_when_input_list(self):
        opts, args = getopt.gnu_getopt(["-a", "b"], "a")
        assert type(opts) is list
        assert type(args) is list
