"""Deterministic pytest suite for the installed `json.decoder` module."""
import math
import re

import pytest

import json
from json import decoder
from json.decoder import (
    JSONDecoder,
    JSONDecodeError,
    JSONObject,
    JSONArray,
    py_scanstring,
    _decode_uXXXX,
    scanstring,
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def py_decoder(**kwargs):
    """A JSONDecoder forced to use the pure-Python scanstring path."""
    d = JSONDecoder(**kwargs)
    d.parse_string = py_scanstring
    return d


class PyJSONDecoder(JSONDecoder):
    """Subclass pinned to the Python scanner so subclass hooks are exercised."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.parse_string = py_scanstring


# --------------------------------------------------------------------------
# Module level constants
# --------------------------------------------------------------------------
class TestModuleConstants:
    def test_all(self):
        assert decoder.__all__ == ["JSONDecoder", "JSONDecodeError"]

    def test_flags(self):
        assert decoder.FLAGS == re.VERBOSE | re.MULTILINE | re.DOTALL

    def test_constants(self):
        assert math.isnan(decoder._CONSTANTS["NaN"])
        assert decoder._CONSTANTS["Infinity"] == float("inf")
        assert decoder._CONSTANTS["-Infinity"] == float("-inf")
        assert math.isnan(decoder.NaN)
        assert decoder.PosInf == float("inf")
        assert decoder.NegInf == float("-inf")

    def test_backslash_table(self):
        assert decoder.BACKSLASH == {
            '"': '"', "\\": "\\", "/": "/",
            "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t",
        }

    def test_whitespace_str(self):
        assert decoder.WHITESPACE_STR == " \t\n\r"

    def test_regexes(self):
        assert decoder.HEXDIGITS.match("00ff").group() == "00ff"
        assert decoder.STRINGCHUNK.match('abc"').groups() == ("abc", '"')

    def test_scanstring_callable(self):
        assert callable(scanstring)
        assert callable(py_scanstring)


# --------------------------------------------------------------------------
# JSONDecodeError
# --------------------------------------------------------------------------
class TestJSONDecodeError:
    def test_is_value_error(self):
        assert issubclass(JSONDecodeError, ValueError)

    def test_attributes_single_line(self):
        err = JSONDecodeError("bad", "abcdef", 3)
        assert err.msg == "bad"
        assert err.doc == "abcdef"
        assert err.pos == 3
        assert err.lineno == 1
        assert err.colno == 4
        assert str(err) == "bad: line 1 column 4 (char 3)"

    def test_attributes_multiline(self):
        doc = "abc\ndef\nghij"
        err = JSONDecodeError("boom", doc, 9)
        assert err.lineno == 3
        assert err.colno == 2
        assert str(err) == "boom: line 3 column 2 (char 9)"

    def test_pos_zero(self):
        err = JSONDecodeError("x", "hello", 0)
        assert err.lineno == 1
        assert err.colno == 1

    def test_pos_at_newline(self):
        err = JSONDecodeError("x", "a\nb", 1)
        assert err.lineno == 1
        assert err.colno == 2

    def test_reduce_roundtrip(self):
        err = JSONDecodeError("m", "doc", 2)
        cls, args = err.__reduce__()
        assert cls is JSONDecodeError
        assert args == ("m", "doc", 2)
        new = cls(*args)
        assert new.msg == err.msg and new.doc == err.doc and new.pos == err.pos

    def test_can_be_caught_as_value_error(self):
        with pytest.raises(ValueError):
            raise JSONDecodeError("m", "d", 0)


# --------------------------------------------------------------------------
# _decode_uXXXX
# --------------------------------------------------------------------------
class TestDecodeUXXXX:
    def test_valid(self):
        assert _decode_uXXXX("u0041", 0) == 0x41
        assert _decode_uXXXX("u00e9", 0) == 0xE9
        assert _decode_uXXXX("uFFFF", 0) == 0xFFFF
        assert _decode_uXXXX("uabcd", 0) == 0xABCD

    def test_with_offset(self):
        assert _decode_uXXXX("xxu0041", 2) == 0x41

    def test_invalid_raises(self):
        with pytest.raises(JSONDecodeError) as ei:
            _decode_uXXXX("uZZZZ", 0)
        assert ei.value.msg == "Invalid \\uXXXX escape"
        assert ei.value.pos == 0

    def test_truncated_raises(self):
        with pytest.raises(JSONDecodeError):
            _decode_uXXXX("u12", 0)


# --------------------------------------------------------------------------
# py_scanstring (exercise the pure-Python scanner directly)
# --------------------------------------------------------------------------
class TestPyScanstring:
    def test_simple(self):
        assert py_scanstring('abc"rest', 1) == ("abc", 4)

    def test_empty(self):
        assert py_scanstring('"rest', 1) == ("", 1)

    def test_all_escapes(self):
        s = '"\\"\\\\\\/\\b\\f\\n\\r\\t"x'
        out, end = py_scanstring(s, 1)
        assert out == '"\\/\b\f\n\r\t'
        assert end == len(s) - 1

    def test_unicode_escape(self):
        assert py_scanstring('\\u0041"', 1) == ("A", 7)

    def test_unicode_surrogate_pair(self):
        s = '\\ud83d\\ude00"'
        out, end = py_scanstring(s, 1)
        assert out == "\U0001f600"
        assert end == len(s)

    def test_lone_surrogate(self):
        out, end = py_scanstring('\\ud83d"', 1)
        assert out == "\ud83d"

    def test_high_surrogate_not_followed(self):
        out, _ = py_scanstring('\\ud83dA"', 1)
        assert out == "\ud83dA"

    def test_invalid_escape(self):
        with pytest.raises(JSONDecodeError) as ei:
            py_scanstring('\\q"', 1)
        assert ei.value.msg == "Invalid \\escape: 'q'"

    def test_unterminated(self):
        with pytest.raises(JSONDecodeError) as ei:
            py_scanstring("abc", 0)
        assert ei.value.msg == "Unterminated string starting at"

    def test_trailing_backslash_unterminated(self):
        with pytest.raises(JSONDecodeError) as ei:
            py_scanstring('ab\\', 1)
        assert ei.value.msg == "Unterminated string starting at"

    def test_invalid_control_char_strict(self):
        with pytest.raises(JSONDecodeError) as ei:
            py_scanstring("a\x01b\"", 1)
        assert "Invalid control character" in ei.value.msg

    def test_control_char_non_strict(self):
        out, _ = py_scanstring("a\x01b\"", 1, strict=False)
        assert out == "a\x01b"

    def test_unicode_escape_in_sequence(self):
        out, end = py_scanstring('\\u0041\\u0042"', 1)
        assert out == "AB"
        assert end == len('\\u0041\\u0042"')

    def test_escaped_quote(self):
        out, end = py_scanstring('a\\"b"', 1)
        assert out == 'a"b'
        assert end == len('a\\"b"')

    def test_matches_c_scanstring_where_available(self):
        c = decoder.c_scanstring
        if c is None:
            pytest.skip("no C scanstring")
        samples = ['abc"', '\\n\\t"', '\\u00e9"', '\\ud83d\\ude00"', 'a\\"b"']
        for s in samples:
            assert py_scanstring(s, 1) == c(s, 1)

