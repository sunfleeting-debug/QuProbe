"""Comprehensive, deterministic unit tests for the installed ``json.decoder``.

These tests import exclusively from the real installed module (never from the
read-only copy ``target_source_readonly.py``) and exercise the public API as
well as the module-level helpers.
"""

import math
import pickle
import re
from collections import OrderedDict
from decimal import Decimal

import pytest

import json
from json import decoder as dec
from json.decoder import (
    BACKSLASH,
    FLAGS,
    HEXDIGITS,
    JSONArray,
    JSONDecodeError,
    JSONDecoder,
    JSONObject,
    NaN,
    NegInf,
    PosInf,
    STRINGCHUNK,
    WHITESPACE,
    WHITESPACE_STR,
    _CONSTANTS,
    _decode_uXXXX,
    py_scanstring,
    scanstring,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def decode(s, **kwargs):
    """Decode ``s`` with a fresh :class:`JSONDecoder`."""
    return JSONDecoder(**kwargs).decode(s)


def scan_once():
    """Return a fresh decoder's ``scan_once`` callable."""
    return JSONDecoder().scan_once


def parse_object(s, end=1, strict=True, object_hook=None,
                 object_pairs_hook=None, memo=None):
    """Call the module-level :func:`JSONObject` directly."""
    return JSONObject((s, end), strict, scan_once(), object_hook,
                      object_pairs_hook, memo)


def parse_array(s, end=1):
    """Call the module-level :func:`JSONArray` directly."""
    return JSONArray((s, end), scan_once())


def decode_error(s, **kwargs):
    """Decode ``s`` expecting a :class:`JSONDecodeError`; return the error."""
    with pytest.raises(JSONDecodeError) as excinfo:
        decode(s, **kwargs)
    return excinfo.value


# --------------------------------------------------------------------------- #
# Module surface and constants
# --------------------------------------------------------------------------- #
class TestModuleSurface:
    def test_all_exports(self):
        assert dec.__all__ == ["JSONDecoder", "JSONDecodeError"]

    def test_public_symbols_are_present(self):
        for name in ("JSONDecoder", "JSONDecodeError", "JSONObject",
                     "JSONArray", "py_scanstring", "scanstring",
                     "_decode_uXXXX", "c_scanstring", "scanner"):
            assert hasattr(dec, name), name

    def test_scanstring_picks_fast_implementation_when_available(self):
        if dec.c_scanstring is not None:
            assert dec.scanstring is dec.c_scanstring
        else:
            assert dec.scanstring is dec.py_scanstring

    def test_constant_values(self):
        assert isinstance(NaN, float) and math.isnan(NaN)
        assert PosInf == float("inf")
        assert NegInf == float("-inf")
        assert PosInf > 0 > NegInf

    def test_constants_mapping(self):
        assert set(_CONSTANTS) == {"-Infinity", "Infinity", "NaN"}
        assert _CONSTANTS["NaN"] is NaN
        assert _CONSTANTS["Infinity"] is PosInf
        assert _CONSTANTS["-Infinity"] is NegInf

    def test_backslash_mapping(self):
        assert BACKSLASH == {
            '"': '"', "\\": "\\", "/": "/",
            "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t",
        }

    def test_whitespace_string(self):
        assert WHITESPACE_STR == " \t\n\r"
        assert set(WHITESPACE_STR) == {" ", "\t", "\n", "\r"}

    def test_whitespace_pattern(self):
        match = WHITESPACE.match
        assert match("  \t\n\rxyz").end() == 5
        assert match("").end() == 0
        assert match("abc").end() == 0

    def test_flags_value(self):
        assert FLAGS == re.VERBOSE | re.MULTILINE | re.DOTALL

    def test_hexdigits_pattern(self):
        assert HEXDIGITS.match("00AF").group() == "00AF"
        assert HEXDIGITS.match("beef").group() == "beef"
        assert HEXDIGITS.match("0fF3").group() == "0fF3"
        assert HEXDIGITS.match("00FG") is None
        assert HEXDIGITS.match("0") is None
        # It is a match (not fullmatch) pattern anchored at the given position.
        assert HEXDIGITS.match("xx1234", 2).group() == "1234"

    def test_stringchunk_pattern(self):
        match = STRINGCHUNK.match
        content, terminator = match('hello"').groups()
        assert content == "hello"
        assert terminator == '"'
        content, terminator = match("ab\\cd").groups()
        assert content == "ab"
        assert terminator == "\\"
        content, terminator = match("ab\x01cd").groups()
        assert content == "ab"
        assert terminator == "\x01"

    def test_json_module_reuses_the_same_classes(self):
        assert json.JSONDecoder is JSONDecoder
        assert json.JSONDecodeError is JSONDecodeError

    def test_json_loads_uses_installed_decoder(self):
        assert json.loads('{"a": [1, 2.5, true, null]}') == {
            "a": [1, 2.5, True, None]
        }


# --------------------------------------------------------------------------- #
# JSONDecodeError
# --------------------------------------------------------------------------- #
class TestJSONDecodeError:
    def test_is_value_error(self):
        assert issubclass(JSONDecodeError, ValueError)
        assert isinstance(JSONDecodeError("m", "doc", 0), ValueError)

    def test_attributes(self):
        err = JSONDecodeError("bad thing", "abcdef", 3)
        assert err.msg == "bad thing"
        assert err.doc == "abcdef"
        assert err.pos == 3
        assert err.lineno == 1
        assert err.colno == 4

    def test_message_format(self):
        err = JSONDecodeError("bad thing", "abcdef", 3)
        assert str(err) == "bad thing: line 1 column 4 (char 3)"
        assert err.args == ("bad thing: line 1 column 4 (char 3)",)

    def test_lineno_and_colno_multiline(self):
        doc = "abc\ndefg\nhi"
        err = JSONDecodeError("oops", doc, 6)  # points at 'e' on line 2
        assert err.lineno == 2
        assert err.colno == 3
        assert "line 2 column 3 (char 6)" in str(err)

    def test_position_at_newline(self):
        doc = "ab\ncd"
        err = JSONDecodeError("oops", doc, 2)  # the newline itself
        assert err.lineno == 1
        assert err.colno == 3

    def test_position_at_start(self):
        err = JSONDecodeError("oops", "abc", 0)
        assert err.lineno == 1
        assert err.colno == 1

    def test_position_at_end(self):
        doc = "abc"
        err = JSONDecodeError("oops", doc, 3)
        assert err.lineno == 1
        assert err.colno == 4

    def test_reduce_round_trips_constructor_arguments(self):
        err = JSONDecodeError("m", "doc", 1)
        cls, args = err.__reduce__()
        assert cls is JSONDecodeError
        assert args == ("m", "doc", 1)

    def test_pickle_roundtrip(self):
        err = JSONDecodeError("m", "a\nb", 2)
        restored = pickle.loads(pickle.dumps(err))
        assert isinstance(restored, JSONDecodeError)
        assert restored.msg == err.msg
        assert restored.doc == err.doc
        assert restored.pos == err.pos
        assert restored.lineno == err.lineno
        assert restored.colno == err.colno
        assert str(restored) == str(err)

    def test_repr_contains_the_message(self):
        err = JSONDecodeError("a unique marker", "{}", 1)
        assert "a unique marker" in repr(err)

    def test_can_be_raised_and_caught_as_value_error(self):
        with pytest.raises(ValueError) as excinfo:
            raise JSONDecodeError("boom", "x", 0)
        assert excinfo.value.msg == "boom"


# --------------------------------------------------------------------------- #
# _decode_uXXXX
# --------------------------------------------------------------------------- #
class TestDecodeUXXXX:
    def test_decodes_value(self):
        assert _decode_uXXXX('"\\u0041"', 2) == 0x41

    def test_decodes_lower_and_upper_hex(self):
        assert _decode_uXXXX('"\\u00e9"', 2) == 0xE9
        assert _decode_uXXXX('"\\uABCD"', 2) == 0xABCD
        assert _decode_uXXXX('"\\uabcd"', 2) == 0xABCD

    def test_zero(self):
        assert _decode_uXXXX('"\\u0000"', 2) == 0

    def test_invalid_escape_raises_with_position(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            _decode_uXXXX('"\\uZZZZ"', 2)
        err = excinfo.value
        assert err.msg == "Invalid \\uXXXX escape"
        assert err.pos == 2
        assert err.doc == '"\\uZZZZ"'

    def test_too_few_digits_raises(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            _decode_uXXXX('"\\u12"', 2)
        assert excinfo.value.msg == "Invalid \\uXXXX escape"


# --------------------------------------------------------------------------- #
# py_scanstring (the pure-Python implementation)
# --------------------------------------------------------------------------- #
class TestPyScanstring:
    def test_simple_string(self):
        assert py_scanstring('"hello"', 1) == ("hello", 7)

    def test_empty_string(self):
        assert py_scanstring('""', 1) == ("", 2)

    def test_end_index_points_after_closing_quote(self):
        value, end = py_scanstring('"ab"rest', 1)
        assert value == "ab"
        assert end == 4
        assert '"ab"rest'[end:] == "rest"

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ('"\\""', '"'),
            ('"\\\\"', "\\"),
            ('"\\/"', "/"),
            ('"\\b"', "\b"),
            ('"\\f"', "\f"),
            ('"\\n"', "\n"),
            ('"\\r"', "\r"),
            ('"\\t"', "\t"),
        ],
    )
    def test_simple_escapes(self, raw, expected):
        assert py_scanstring(raw, 1) == (expected, len(raw))

    def test_multiple_escapes_in_one_string(self):
        raw = '"a\\n\\tb\\\\c"'
        assert py_scanstring(raw, 1)[0] == "a\n\tb\\c"

    def test_unicode_escape(self):
        assert py_scanstring('"\\u0041"', 1) == ("A", 8)

    def test_unicode_escape_lowercase(self):
        assert py_scanstring('"\\u00e9"', 1) == ("é", 8)

    def test_surrogate_pair_combines(self):
        value, end = py_scanstring('"\\ud83d\\ude00"', 1)
        assert value == "\U0001f600"
        assert end == 14

    def test_lone_high_surrogate_is_kept(self):
        value, end = py_scanstring('"\\ud83d"', 1)
        assert value == "\ud83d"
        assert end == 8

    def test_high_surrogate_followed_by_non_low_surrogate(self):
        value, _ = py_scanstring('"\\ud83dX"', 1)
        assert value == "\ud83dX"

    def test_high_surrogate_followed_by_another_escape(self):
        value, _ = py_scanstring('"\\ud83d\\u0041"', 1)
        assert value == "\ud83dA"

    def test_low_surrogate_alone_is_kept(self):
        value, _ = py_scanstring('"\\udc00"', 1)
        assert value == "\udc00"

    def test_strict_rejects_control_character(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            py_scanstring('"a\x01b"', 1)
        err = excinfo.value
        assert err.msg.startswith("Invalid control character")
        assert err.pos == 2

    def test_strict_rejects_newline_in_string(self):
        with pytest.raises(JSONDecodeError):
            py_scanstring('"a\nb"', 1)

    def test_non_strict_allows_control_character(self):
        assert py_scanstring('"a\x01b"', 1, strict=False) == ("a\x01b", 5)

    def test_non_strict_allows_newline(self):
        value, end = py_scanstring('"a\nb"', 1, strict=False)
        assert value == "a\nb"
        assert end == 5

    def test_unterminated_without_quote(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            py_scanstring('"abc', 1)
        assert excinfo.value.msg == "Unterminated string starting at"

    def test_unterminated_with_trailing_backslash(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            py_scanstring('"abc\\', 1)
        assert excinfo.value.msg == "Unterminated string starting at"

    def test_invalid_escape(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            py_scanstring('"\\x"', 1)
        assert excinfo.value.msg == "Invalid \\escape: 'x'"
        assert excinfo.value.pos == 2

    def test_invalid_unicode_escape(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            py_scanstring('"\\uZZZZ"', 1)
        assert excinfo.value.msg == "Invalid \\uXXXX escape"

    def test_backslash_before_quote_does_not_terminate(self):
        # The escaped quote must be consumed, not treated as the terminator.
        assert py_scanstring('"a\\"b"', 1) == ('a"b', 6)

    def test_empty_content_before_escape(self):
        assert py_scanstring('"\\n"', 1) == ("\n", 4)

    def test_long_string_with_many_chunks(self):
        raw = '"' + ("ab\\n" * 100) + '"'
        value, end = py_scanstring(raw, 1)
        assert value == "ab\n" * 100
        assert end == len(raw)


class TestScanstringEquivalence:
    """The selected ``scanstring`` should agree with the Python version."""

    @pytest.mark.parametrize(
        "raw",
        [
            '""',
            '"hello"',
            '"\\n\\t\\\\\\""',
            '"\\u0041\\u00e9"',
            '"\\ud83d\\ude00"',
            '"caf\u00e9 \u2603"',
            '"a/b"',
        ],
    )
    def test_values_match(self, raw):
        assert scanstring(raw, 1) == py_scanstring(raw, 1)

    @pytest.mark.parametrize("raw", ['"abc', '"\\x"', '"\\uZZZZ"'])
    def test_errors_match_type_and_message(self, raw):
        with pytest.raises(JSONDecodeError) as py_err:
            py_scanstring(raw, 1)
        with pytest.raises(JSONDecodeError) as c_err:
            scanstring(raw, 1)
        # The C accelerator may use a shortened form of the escape message,
        # but the leading description must agree.
        prefix = py_err.value.msg.split(":")[0]
        assert c_err.value.msg.startswith(prefix)


# --------------------------------------------------------------------------- #
# JSONObject
# --------------------------------------------------------------------------- #
class TestJSONObject:
    def test_empty_object(self):
        assert parse_object("{}") == ({}, 2)

    def test_empty_object_with_whitespace(self):
        assert parse_object("{   }") == ({}, 5)
        assert parse_object("{\n\t}") == ({}, 4)

    def test_single_pair(self):
        assert parse_object('{"a": 1}') == ({"a": 1}, 8)

    def test_whitespace_variations(self):
        expected = {"a": 1, "b": [2], "c": None}
        text = '{ "a" :1 ,\n "b"\t: [ 2 ] , "c" : null }'
        assert parse_object(text) == (expected, len(text))

    def test_empty_object_with_hook(self):
        result, end = parse_object("{}", object_hook=lambda o: {"hooked": o})
        assert result == {"hooked": {}}
        assert end == 2

    def test_object_hook_applied_to_pairs(self):
        result, _ = parse_object('{"a": 1}', object_hook=lambda o: {"hooked": o})
        assert result == {"hooked": {"a": 1}}

    def test_object_pairs_hook_on_empty_object(self):
        result, _ = parse_object(
            "{}", object_pairs_hook=lambda pairs: ("pairs", pairs)
        )
        assert result == ("pairs", [])

    def test_object_pairs_hook_receives_ordered_pairs(self):
        result, _ = parse_object(
            '{"b": 1, "a": 2}',
            object_pairs_hook=lambda pairs: list(pairs),
        )
        assert result == [("b", 1), ("a", 2)]

    def test_object_pairs_hook_takes_priority(self):
        result, _ = parse_object(
            '{"a": 1}',
            object_hook=lambda o: "object_hook",
            object_pairs_hook=lambda pairs: "pairs_hook",
        )
        assert result == "pairs_hook"

        result, _ = parse_object(
            "{}",
            object_hook=lambda o: "object_hook",
            object_pairs_hook=lambda pairs: "pairs_hook",
        )
        assert result == "pairs_hook"

    def test_memo_interning(self):
        memo = {}
        result, _ = parse_object('{"key": 1, "key": 2}', memo=memo)
        assert result == {"key": 2}
        assert memo == {"key": "key"}

    def test_memo_is_created_when_omitted(self):
        # Should not raise even though no memo was supplied.
        assert parse_object('{"a": 1}')[0] == {"a": 1}

    def test_nested_structures(self):
        result, end = parse_object('{"a": [1, {"b": 2}]}')
        assert result == {"a": [1, {"b": 2}]}
        assert end == len('{"a": [1, {"b": 2}]}')

    def test_duplicate_keys_last_wins(self):
        assert parse_object('{"a": 1, "a": 2}')[0] == {"a": 2}

    def test_error_expecting_property_name(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            parse_object("{1}")
        assert excinfo.value.msg == (
            "Expecting property name enclosed in double quotes"
        )
        assert excinfo.value.pos == 1

    def test_error_expecting_colon(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            parse_object('{"a" 1}')
        assert excinfo.value.msg == "Expecting ':' delimiter"

    def test_error_expecting_value(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            parse_object('{"a": }')
        assert excinfo.value.msg == "Expecting value"

    def test_error_expecting_comma(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            parse_object('{"a": 1 "b": 2}')
        assert excinfo.value.msg == "Expecting ',' delimiter"

    def test_error_trailing_comma(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            parse_object('{"a": 1,}')
        assert excinfo.value.msg == (
            "Illegal trailing comma before end of object"
        )

    def test_error_trailing_comma_with_whitespace(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            parse_object('{"a": 1, }')
        assert excinfo.value.msg == (
            "Illegal trailing comma before end of object"
        )

    def test_error_missing_closing_brace(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            parse_object('{"a": 1')
        assert excinfo.value.msg == "Expecting ',' delimiter"

    def test_error_after_comma_missing_key(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            parse_object('{"a": 1, 2}')
        assert excinfo.value.msg == (
            "Expecting property name enclosed in double quotes"
        )


# --------------------------------------------------------------------------- #
# JSONArray
# --------------------------------------------------------------------------- #
class TestJSONArray:
    def test_empty_array(self):
        assert parse_array("[]") == ([], 2)

    def test_empty_array_with_whitespace(self):
        assert parse_array("[   ]") == ([], 5)
        assert parse_array("[\n\t]") == ([], 4)

    def test_single_value(self):
        assert parse_array("[1]") == ([1], 3)

    def test_multiple_values(self):
        assert parse_array("[1, 2, 3]") == ([1, 2, 3], 9)

    def test_whitespace_heavy(self):
        text = "[ 1 ,\n 2\t, 3 ]"
        assert parse_array(text) == ([1, 2, 3], len(text))

    def test_nested_arrays_and_objects(self):
        result, end = parse_array('[[1], {"a": 2}, []]')
        assert result == [[1], {"a": 2}, []]
        assert end == len('[[1], {"a": 2}, []]')

    def test_various_value_types(self):
        result, _ = parse_array('[null, true, false, 1, 2.5, "s"]')
        assert result[:3] == [None, True, False]
        assert result[3] == 1 and isinstance(result[3], int)
        assert result[4] == 2.5 and isinstance(result[4], float)
        assert result[5] == "s"

    def test_error_expecting_value(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            parse_array("[,]")
        assert excinfo.value.msg == "Expecting value"

    def test_error_expecting_comma(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            parse_array("[1 2]")
        assert excinfo.value.msg == "Expecting ',' delimiter"

    def test_error_trailing_comma(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            parse_array("[1,]")
        assert excinfo.value.msg == "Illegal trailing comma before end of array"

    def test_error_trailing_comma_with_whitespace(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            parse_array("[1, 2, ]")
        assert excinfo.value.msg == "Illegal trailing comma before end of array"

    def test_error_missing_closing_bracket(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            parse_array("[1")
        assert excinfo.value.msg == "Expecting ',' delimiter"


# --------------------------------------------------------------------------- #
# JSONDecoder construction / defaults
# --------------------------------------------------------------------------- #
class TestJSONDecoderConstruction:
    def test_defaults(self):
        decoder = JSONDecoder()
        assert decoder.object_hook is None
        assert decoder.object_pairs_hook is None
        assert decoder.parse_float is float
        assert decoder.parse_int is int
        assert decoder.parse_constant.__self__ is _CONSTANTS
        assert decoder.parse_constant.__name__ == "__getitem__"
        assert math.isnan(decoder.parse_constant("NaN"))
        assert decoder.strict is True
        assert decoder.parse_object is JSONObject
        assert decoder.parse_array is JSONArray
        assert decoder.parse_string is scanstring
        assert decoder.memo == {}

    def test_keyword_only_arguments(self):
        with pytest.raises(TypeError):
            JSONDecoder(None)
        with pytest.raises(TypeError):
            JSONDecoder(lambda o: o)

    def test_hooks_and_parsers_are_stored(self):
        hook = lambda o: o
        pairs_hook = lambda p: p
        parser = lambda s: s
        constant = lambda s: s
        decoder = JSONDecoder(
            object_hook=hook,
            object_pairs_hook=pairs_hook,
            parse_float=parser,
            parse_int=parser,
            parse_constant=constant,
            strict=False,
        )
        assert decoder.object_hook is hook
        assert decoder.object_pairs_hook is pairs_hook
        assert decoder.parse_float is parser
        assert decoder.parse_int is parser
        assert decoder.parse_constant is constant
        assert decoder.strict is False

    def test_instances_are_independent(self):
        first = JSONDecoder()
        second = JSONDecoder()
        assert first.memo is not second.memo
        assert first.scan_once is not second.scan_once

    def test_falsy_parsers_fall_back_to_defaults(self):
        decoder = JSONDecoder(parse_float=None, parse_int=None,
                              parse_constant=None)
        assert decoder.parse_float is float
        assert decoder.parse_int is int
        assert decoder.parse_constant.__self__ is _CONSTANTS
        assert decoder.parse_constant.__name__ == "__getitem__"


# --------------------------------------------------------------------------- #
# JSONDecoder decoding behavior
# --------------------------------------------------------------------------- #
class TestJSONDecoderDecode:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("{}", {}),
            ('{"a": 1}', {"a": 1}),
            ("[]", []),
            ("[1, 2, 3]", [1, 2, 3]),
            ('"text"', "text"),
            ("123", 123),
            ("-7", -7),
            ("1.5", 1.5),
            ("1e3", 1000.0),
            ("-0.25", -0.25),
            ("true", True),
            ("false", False),
            ("null", None),
        ],
    )
    def test_basic_translations(self, text, expected):
        result = decode(text)
        assert result == expected
        assert type(result) is type(expected)

    def test_int_vs_float_types(self):
        assert type(decode("1")) is int
        assert type(decode("1.0")) is float
        assert type(decode("1e0")) is float

    def test_large_integer(self):
        assert decode("123456789012345678901234567890") == (
            123456789012345678901234567890
        )

    def test_leading_and_trailing_whitespace(self):
        assert decode('  \n\t {"a": 1} \r\n ') == {"a": 1}

    def test_nan_constant(self):
        result = decode("NaN")
        assert isinstance(result, float) and math.isnan(result)

    def test_infinity_constants(self):
        assert decode("Infinity") == float("inf")
        assert decode("-Infinity") == float("-inf")

    def test_negative_zero(self):
        result = decode("-0")
        assert result == 0
        assert type(result) is int

    def test_nested_document(self):
        text = '{"a": [1, {"b": [true, false, null]}], "c": {"d": 2}}'
        assert decode(text) == {
            "a": [1, {"b": [True, False, None]}],
            "c": {"d": 2},
        }

    def test_duplicate_keys_last_wins(self):
        assert decode('{"a": 1, "a": 2}') == {"a": 2}

    def test_unescaped_unicode(self):
        assert decode('"caf\u00e9"') == "caf\u00e9"

    def test_escaped_unicode(self):
        assert decode('"\\u0041\\u00e9"') == "Aé"

    def test_surrogate_pair(self):
        assert decode('"\\ud83d\\ude00"') == "\U0001f600"

    def test_escaped_solidus(self):
        assert decode('"a\\/b"') == "a/b"

    def test_empty_string_value(self):
        assert decode('""') == ""

    def test_empty_containers(self):
        assert decode("{}") == {}
        assert decode("[]") == []
        assert decode('{"a": {}, "b": []}') == {"a": {}, "b": []}


class TestJSONDecoderHooks:
    def test_object_hook(self):
        class Point:
            def __init__(self, d):
                self.x = d["x"]
                self.y = d["y"]

        def hook(d):
            return Point(d)

        result = decode('{"x": 1, "y": 2}', object_hook=hook)
        assert isinstance(result, Point)
        assert (result.x, result.y) == (1, 2)

    def test_object_hook_applies_to_nested_objects(self):
        seen = []

        def hook(d):
            seen.append(dict(d))
            return d

        decode('{"a": {"b": 1}}', object_hook=hook)
        assert {"b": 1} in seen
        assert {"a": {"b": 1}} in seen

    def test_object_hook_on_empty_object(self):
        result = decode("{}", object_hook=lambda d: {"wrapped": d})
        assert result == {"wrapped": {}}

    def test_object_pairs_hook_preserves_order(self):
        result = decode(
            '{"b": 1, "a": 2, "c": 3}',
            object_pairs_hook=lambda pairs: pairs,
        )
        assert result == [("b", 1), ("a", 2), ("c", 3)]

    def test_object_pairs_hook_with_ordered_dict(self):
        result = decode(
            '{"z": 1, "a": 2}',
            object_pairs_hook=OrderedDict,
        )
        assert isinstance(result, OrderedDict)
        assert list(result) == ["z", "a"]

    def test_object_pairs_hook_priority_over_object_hook(self):
        result = decode(
            '{"a": 1}',
            object_hook=lambda d: "object",
            object_pairs_hook=lambda pairs: "pairs",
        )
        assert result == "pairs"

    def test_parse_float(self):
        result = decode("1.5", parse_float=Decimal)
        assert result == Decimal("1.5")
        assert isinstance(result, Decimal)

    def test_parse_float_receives_raw_string(self):
        captured = []
        decode("[1.50, 2.25]", parse_float=lambda s: captured.append(s) or s)
        assert captured == ["1.50", "2.25"]

    def test_parse_int(self):
        result = decode("21", parse_int=lambda s: int(s) * 2)
        assert result == 42

    def test_parse_int_receives_raw_string(self):
        captured = []
        decode("[10, -3]", parse_int=lambda s: captured.append(s) or int(s))
        assert captured == ["10", "-3"]

    def test_parse_constant(self):
        mapping = {"NaN": "nan", "Infinity": "inf", "-Infinity": "-inf"}
        assert decode("NaN", parse_constant=mapping.__getitem__) == "nan"
        assert decode("Infinity", parse_constant=mapping.__getitem__) == "inf"
        assert decode("-Infinity",
                      parse_constant=mapping.__getitem__) == "-inf"

    def test_parse_constant_can_reject(self):
        def reject(value):
            raise ValueError("rejected: " + value)

        with pytest.raises(ValueError) as excinfo:
            decode("NaN", parse_constant=reject)
        assert "rejected: NaN" in str(excinfo.value)

    def test_parse_hooks_apply_to_nested_values(self):
        result = decode(
            '{"n": 1, "f": 2.5, "s": [3, 4.5]}',
            parse_int=lambda s: ("i", int(s)),
            parse_float=lambda s: ("f", float(s)),
        )
        assert result == {
            "n": ("i", 1),
            "f": ("f", 2.5),
            "s": [("i", 3), ("f", 4.5)],
        }


class TestJSONDecoderStrict:
    def test_strict_default_rejects_control_character(self):
        err = decode_error('"a\x01b"')
        assert err.msg.startswith("Invalid control character")

    def test_strict_default_rejects_raw_newline(self):
        with pytest.raises(JSONDecodeError):
            decode('"a\nb"')

    def test_strict_false_allows_control_character(self):
        assert decode('"a\x01b"', strict=False) == "a\x01b"

    def test_strict_false_allows_newline_and_tab(self):
        assert decode('"a\nb\tc"', strict=False) == "a\nb\tc"

    def test_strict_false_still_rejects_bad_escape(self):
        with pytest.raises(JSONDecodeError):
            decode('"\\x"', strict=False)

    def test_escaped_control_characters_allowed_when_strict(self):
        assert decode('"\\u0001"') == "\x01"
        assert decode('"\\n"') == "\n"


class TestJSONDecoderErrors:
    def test_empty_input(self):
        err = decode_error("")
        assert err.msg == "Expecting value"
        assert err.pos == 0

    def test_whitespace_only_input(self):
        err = decode_error("   ")
        assert err.msg == "Expecting value"
        assert err.pos == 3

    def test_extra_data(self):
        err = decode_error("{} {}")
        assert err.msg == "Extra data"
        assert err.pos == 3

    def test_extra_data_after_scalar(self):
        err = decode_error("1 2")
        assert err.msg == "Extra data"

    def test_extra_data_after_string(self):
        err = decode_error('"a" "b"')
        assert err.msg == "Extra data"

    def test_error_expecting_property_name(self):
        err = decode_error("{1}")
        assert err.msg == "Expecting property name enclosed in double quotes"
        assert err.pos == 1

    def test_error_expecting_colon(self):
        err = decode_error('{"a" 1}')
        assert err.msg == "Expecting ':' delimiter"

    def test_error_expecting_value_in_object(self):
        err = decode_error('{"a": }')
        assert err.msg == "Expecting value"

    def test_error_expecting_comma_in_object(self):
        err = decode_error('{"a": 1 "b": 2}')
        assert err.msg == "Expecting ',' delimiter"

    def test_object_trailing_comma(self):
        err = decode_error('{"a": 1,}')
        assert err.msg == "Illegal trailing comma before end of object"

    def test_array_trailing_comma(self):
        err = decode_error("[1,]")
        assert err.msg == "Illegal trailing comma before end of array"

    def test_error_expecting_comma_in_array(self):
        err = decode_error("[1 2]")
        assert err.msg == "Expecting ',' delimiter"

    def test_error_expecting_value_in_array(self):
        err = decode_error("[,]")
        assert err.msg == "Expecting value"

    def test_unterminated_string(self):
        err = decode_error('"abc')
        assert err.msg == "Unterminated string starting at"

    def test_invalid_escape(self):
        err = decode_error('"\\x"')
        # The exact suffix depends on whether the C accelerator is in use.
        assert err.msg.startswith("Invalid \\escape")

    def test_invalid_unicode_escape(self):
        err = decode_error('"\\uZZZZ"')
        assert err.msg == "Invalid \\uXXXX escape"

    def test_bare_word(self):
        err = decode_error("nul")
        assert err.msg == "Expecting value"

    def test_error_doc_and_position_are_recorded(self):
        text = '{"a": }'
        err = decode_error(text)
        assert err.doc == text
        assert text[err.pos] == "}"
        assert err.lineno == 1
        assert err.colno == err.pos + 1

    def test_multiline_error_line_numbers(self):
        text = '{\n  "a": 1,\n  "b" 2\n}'
        err = decode_error(text)
        assert err.lineno == 3
        assert err.colno == 7

    def test_catchable_as_value_error_via_decoder(self):
        with pytest.raises(ValueError):
            decode("{invalid")

    def test_decode_bytes_raises_type_error(self):
        with pytest.raises(TypeError):
            JSONDecoder().decode(b"{}")

    def test_raw_decode_bytes_raises_type_error(self):
        with pytest.raises(TypeError):
            JSONDecoder().raw_decode(b"{}")


class TestRawDecode:
    def test_returns_value_and_end_index(self):
        decoder = JSONDecoder()
        assert decoder.raw_decode("{}") == ({}, 2)
        assert decoder.raw_decode("[1, 2]") == ([1, 2], 6)
        assert decoder.raw_decode("123") == (123, 3)

    def test_ignores_trailing_data(self):
        decoder = JSONDecoder()
        assert decoder.raw_decode("{} trailing") == ({}, 2)
        assert decoder.raw_decode("[1] rest") == ([1], 3)
        assert decoder.raw_decode('"a" b"') == ("a", 3)

    def test_accepts_start_index(self):
        decoder = JSONDecoder()
        text = 'xx{"a": 1}'
        result, end = decoder.raw_decode(text, 2)
        assert result == {"a": 1}
        assert end == len(text)

    def test_start_index_inside_whitespace(self):
        decoder = JSONDecoder()
        assert decoder.raw_decode(" [1]", 1) == ([1], 4)

    def test_leading_whitespace_is_not_skipped(self):
        decoder = JSONDecoder()
        err = None
        with pytest.raises(JSONDecodeError) as excinfo:
            decoder.raw_decode(" [1]")
        err = excinfo.value
        assert err.msg == "Expecting value"
        assert err.pos == 0

    def test_number_prefix(self):
        decoder = JSONDecoder()
        assert decoder.raw_decode("123abc") == (123, 3)

    def test_empty_input(self):
        with pytest.raises(JSONDecodeError) as excinfo:
            JSONDecoder().raw_decode("")
        assert excinfo.value.msg == "Expecting value"

    def test_can_be_used_repeatedly(self):
        decoder = JSONDecoder()
        text = '{"a": 1} [2, 3] "x"'
        pos = 0
        results = []
        while pos < len(text):
            while pos < len(text) and text[pos] in WHITESPACE_STR:
                pos += 1
            if pos >= len(text):
                break
            value, pos = decoder.raw_decode(text, pos)
            results.append(value)
        assert results == [{"a": 1}, [2, 3], "x"]

    def test_hooks_applied_in_raw_decode(self):
        decoder = JSONDecoder(object_hook=lambda d: {"wrapped": d})
        assert decoder.raw_decode('{"a": 1}')[0] == {"wrapped": {"a": 1}}


class TestDecoderReuseAndState:
    def test_decoder_can_decode_multiple_documents(self):
        decoder = JSONDecoder()
        assert decoder.decode("{}") == {}
        assert decoder.decode("[1]") == [1]
        assert decoder.decode("null") is None

    def test_memo_starts_empty_and_hooks_do_not_leak(self):
        decoder = JSONDecoder()
        assert decoder.memo == {}
        decoder.decode('{"a": 1}')
        assert decoder.memo == {}

    def test_two_decoders_with_different_hooks_are_independent(self):
        first = JSONDecoder(object_hook=lambda d: "first")
        second = JSONDecoder(object_hook=lambda d: "second")
        assert first.decode("{}") == "first"
        assert second.decode("{}") == "second"
        assert first.decode("{}") == "first"


# --------------------------------------------------------------------------- #
# Additional edge cases
# --------------------------------------------------------------------------- #
class TestNumberSyntax:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("0", 0),
            ("-0", 0),
            ("1e-3", 1e-3),
            ("1E+3", 1000.0),
            ("-2.5E2", -250.0),
            ("0.0", 0.0),
            ("123456789.123456789", 123456789.123456789),
        ],
    )
    def test_valid_numbers(self, text, expected):
        assert decode(text) == expected

    @pytest.mark.parametrize(
        "text, msg",
        [
            ("+1", "Expecting value"),
            (".5", "Expecting value"),
            ("-", "Expecting value"),
            ("01", "Extra data"),
            ("1.", "Extra data"),
            ("1e", "Extra data"),
            ("1e+", "Extra data"),
            ("Infinityx", "Extra data"),
            ("NaNx", "Extra data"),
            ("truex", "Extra data"),
            ("nullx", "Extra data"),
        ],
    )
    def test_invalid_numbers_and_literals(self, text, msg):
        assert decode_error(text).msg == msg

    def test_parse_constant_not_called_for_numbers(self):
        calls = []
        decode("[1, 2.5, -3e2]", parse_constant=lambda s: calls.append(s))
        assert calls == []

    def test_parse_int_not_called_for_floats(self):
        calls = []
        decode("[1, 2.5, 3e2]",
               parse_int=lambda s: calls.append(s) or int(s))
        assert calls == ["1"]


class TestMoreEdgeCases:
    def test_utf8_bom_is_rejected(self):
        err = decode_error("\ufeff{}")
        assert err.msg == "Expecting value"
        assert err.pos == 0

    def test_extra_data_after_object(self):
        err = decode_error('{"a": 1}{}')
        assert err.msg == "Extra data"
        assert err.pos == 8

    def test_json_loads_constants(self):
        assert math.isnan(json.loads("NaN"))
        assert json.loads("Infinity") == float("inf")
        assert json.loads("-Infinity") == float("-inf")

    def test_empty_document_error(self):
        err = JSONDecodeError("oops", "", 0)
        assert err.lineno == 1
        assert err.colno == 1
        assert err.doc == ""

    def test_colno_after_last_newline(self):
        err = JSONDecodeError("oops", "a\nbc", 4)
        assert err.lineno == 2
        assert err.colno == 3

    def test_memo_preserves_existing_entry_identity(self):
        existing = "memoized-key"
        memo = {"key": existing}
        result, _ = parse_object('{"key": 1}', memo=memo)
        # The memoized value replaces the freshly scanned key string.
        assert result == {existing: 1}
        assert next(iter(result)) is existing
        assert memo["key"] is existing

    def test_memo_shared_across_multiple_keys(self):
        memo = {}
        result, _ = parse_object('{"a": 1, "b": 2, "a": 3}', memo=memo)
        assert result == {"a": 3, "b": 2}
        assert memo == {"a": "a", "b": "b"}

    def test_unicode_escape_followed_by_content(self):
        assert py_scanstring('"\\u0041BC"', 1) == ("ABC", 10)

    def test_consecutive_strings_positions(self):
        text = '"a""b"'
        first, end = py_scanstring(text, 1)
        assert (first, end) == ("a", 3)
        # ``end`` points at the next opening quote; scanstring wants the
        # index just past it.
        second, end2 = py_scanstring(text, end + 1)
        assert (second, end2) == ("b", 6)

    def test_object_key_with_escapes(self):
        assert decode('{"a\\nb": 1}') == {"a\nb": 1}

    def test_object_key_with_unicode_escape(self):
        assert decode('{"\\u0041": 1}') == {"A": 1}

    def test_hook_receives_plain_dict(self):
        seen = []
        decode('{"a": {"b": 1}}', object_hook=lambda d: seen.append(d) or d)
        assert all(isinstance(item, dict) for item in seen)
        assert {"b": 1} in seen

    def test_pairs_hook_receives_list_of_tuples(self):
        captured = []

        def hook(pairs):
            captured.append(pairs)
            return pairs

        decode('{"a": 1}', object_pairs_hook=hook)
        assert captured == [[("a", 1)]]
        assert isinstance(captured[0], list)
        assert all(isinstance(pair, tuple) for pair in captured[0])

    def test_decode_does_not_mutate_input(self):
        text = '  {"a": [1, 2]}  '
        original = text
        decode(text)
        assert text == original

    def test_raw_decode_end_index_is_int(self):
        _, end = JSONDecoder().raw_decode('{"a": 1}')
        assert type(end) is int

    @pytest.mark.parametrize(
        "text, msg, pos",
        [
            ("[1,", "Expecting value", 3),
            ('{"a":1,', "Expecting property name enclosed in double quotes", 7),
            ("[", "Expecting value", 1),
            ("{", "Expecting property name enclosed in double quotes", 1),
        ],
    )
    def test_truncated_documents(self, text, msg, pos):
        err = decode_error(text)
        assert err.msg == msg
        assert err.pos == pos

    def test_scanstring_strict_control_character_prefix(self):
        for func in (py_scanstring, scanstring):
            with pytest.raises(JSONDecodeError) as excinfo:
                func('"a\x01b"', 1)
            assert excinfo.value.msg.startswith("Invalid control character")

    def test_py_and_c_scanstring_agree_on_non_strict_control_char(self):
        assert py_scanstring('"a\x01b"', 1, strict=False) == ("a\x01b", 5)
        assert scanstring('"a\x01b"', 1, False) == ("a\x01b", 5)

    @pytest.mark.parametrize(
        "text, expected",
        [
            ("123abc", (123, 3)),
            ("1.5xyz", (1.5, 3)),
            ("truefalse", (True, 4)),
            ('"abc"rest', ("abc", 5)),
            ('{"a": 1}rest', ({"a": 1}, 8)),
            ("[1, 2]rest", ([1, 2], 6)),
        ],
    )
    def test_raw_decode_stops_at_value_boundary(self, text, expected):
        assert JSONDecoder().raw_decode(text) == expected

