import math
import re
import pytest

from json.decoder import (
    JSONDecoder,
    JSONDecodeError,
    JSONObject,
    JSONArray,
    py_scanstring,
    scanstring,
    _decode_uXXXX,
    _CONSTANTS,
    BACKSLASH,
    WHITESPACE,
    WHITESPACE_STR,
    HEXDIGITS,
    STRINGCHUNK,
    NaN,
    PosInf,
    NegInf,
)


# ---------------------------------------------------------------------------
# JSONDecodeError
# ---------------------------------------------------------------------------

def test_jsondecodeerror_is_valueerror():
    err = JSONDecodeError("msg", "doc", 0)
    assert isinstance(err, ValueError)


def test_jsondecodeerror_attributes():
    doc = "line1\nline2\nline3"
    pos = doc.index("line3")
    err = JSONDecodeError("bad", doc, pos)
    assert err.msg == "bad"
    assert err.doc == doc
    assert err.pos == pos
    assert err.lineno == 3
    assert err.colno == 1


def test_jsondecodeerror_colno_midline():
    doc = "abcdef\nghijkl"
    pos = doc.index("j")
    err = JSONDecodeError("oops", doc, pos)
    assert err.lineno == 2
    assert err.colno == 4


def test_jsondecodeerror_str_message():
    err = JSONDecodeError("bad", "abc", 1)
    assert "bad" in str(err)
    assert "line 1 column 2 (char 1)" in str(err)


def test_jsondecodeerror_reduce_roundtrip():
    err = JSONDecodeError("bad", "abc", 1)
    cls, args = err.__reduce__()
    assert cls is JSONDecodeError
    assert args == ("bad", "abc", 1)
    err2 = cls(*args)
    assert err2.msg == err.msg
    assert err2.doc == err.doc
    assert err2.pos == err.pos


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

def test_constants_values():
    assert math.isnan(_CONSTANTS["NaN"])
    assert _CONSTANTS["Infinity"] == float("inf")
    assert _CONSTANTS["-Infinity"] == float("-inf")


def test_module_level_constants():
    assert math.isnan(NaN)
    assert PosInf == float("inf")
    assert NegInf == float("-inf")


def test_backslash_mapping():
    assert BACKSLASH['"'] == '"'
    assert BACKSLASH['\\'] == '\\'
    assert BACKSLASH['/'] == '/'
    assert BACKSLASH['b'] == '\b'
    assert BACKSLASH['f'] == '\f'
    assert BACKSLASH['n'] == '\n'
    assert BACKSLASH['r'] == '\r'
    assert BACKSLASH['t'] == '\t'


def test_whitespace_str():
    assert set(WHITESPACE_STR) == {' ', '\t', '\n', '\r'}


# ---------------------------------------------------------------------------
# _decode_uXXXX
# ---------------------------------------------------------------------------

def test_decode_uxxxx_basic():
    # pos points at the 'u'; hex digits start at pos+1
    assert _decode_uXXXX('"\\u0041"', 2) == 0x41


def test_decode_uxxxx_lowercase():
    assert _decode_uXXXX('"\\u00ff"', 2) == 0xff


def test_decode_uxxxx_invalid_raises():
    with pytest.raises(JSONDecodeError):
        _decode_uXXXX('"\\uZZZZ"', 2)


# ---------------------------------------------------------------------------
# py_scanstring
# ---------------------------------------------------------------------------

def test_py_scanstring_simple():
    s = '"hello"'
    result, end = py_scanstring(s, 1)
    assert result == "hello"
    assert end == len(s)


def test_py_scanstring_empty():
    s = '""'
    result, end = py_scanstring(s, 1)
    assert result == ""
    assert end == 2


def test_py_scanstring_escapes():
    s = '"a\\nb\\tc"'
    result, end = py_scanstring(s, 1)
    assert result == "a\nb\tc"
    assert end == len(s)


def test_py_scanstring_unicode_escape():
    s = '"\\u0041\\u0042"'
    result, end = py_scanstring(s, 1)
    assert result == "AB"
    assert end == len(s)


def test_py_scanstring_surrogate_pair():
    s = '"\\ud83d\\ude00"'
    result, end = py_scanstring(s, 1)
    assert result == "\U0001f600"
    assert end == len(s)


def test_py_scanstring_unterminated():
    with pytest.raises(JSONDecodeError):
        py_scanstring('"abc', 1)


def test_py_scanstring_invalid_escape():
    with pytest.raises(JSONDecodeError):
        py_scanstring('"\\x"', 1)


def test_py_scanstring_control_char_strict():
    with pytest.raises(JSONDecodeError):
        py_scanstring('"a\x01b"', 1, strict=True)


def test_py_scanstring_control_char_non_strict():
    result, end = py_scanstring('"a\x01b"', 1, strict=False)
    assert result == "a\x01b"


def test_py_scanstring_trailing_backslash():
    with pytest.raises(JSONDecodeError):
        py_scanstring('"abc\\', 1)


def test_scanstring_alias_callable():
    assert callable(scanstring)
    result, end = scanstring('"hi"', 1)
    assert result == "hi"


# ---------------------------------------------------------------------------
# JSONDecoder basic decoding
# ---------------------------------------------------------------------------

def test_decoder_simple_object():
    d = JSONDecoder()
    assert d.decode('{"a": 1, "b": 2}') == {"a": 1, "b": 2}


def test_decoder_simple_array():
    d = JSONDecoder()
    assert d.decode('[1, 2, 3]') == [1, 2, 3]


def test_decoder_nested():
    d = JSONDecoder()
    assert d.decode('{"a": [1, {"b": 2}]}') == {"a": [1, {"b": 2}]}


def test_decoder_string():
    d = JSONDecoder()
    assert d.decode('"hello"') == "hello"


def test_decoder_number():
    d = JSONDecoder()
    assert d.decode('42') == 42
    assert d.decode('3.14') == 3.14


def test_decoder_true_false_null():
    d = JSONDecoder()
    assert d.decode('true') is True
    assert d.decode('false') is False
    assert d.decode('null') is None


def test_decoder_whitespace():
    d = JSONDecoder()
    assert d.decode('  \t\n {"a": 1} \r\n ') == {"a": 1}


def test_decoder_empty_object():
    d = JSONDecoder()
    assert d.decode('{}') == {}


def test_decoder_empty_array():
    d = JSONDecoder()
    assert d.decode('[]') == []


def test_decoder_extra_data_raises():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        d.decode('{} {}')


def test_decoder_invalid_raises():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        d.decode('{invalid}')


def test_decoder_nan_infinity():
    d = JSONDecoder()
    assert math.isnan(d.decode('NaN'))
    assert d.decode('Infinity') == float('inf')
    assert d.decode('-Infinity') == float('-inf')


# ---------------------------------------------------------------------------
# JSONDecoder hooks
# ---------------------------------------------------------------------------

def test_decoder_object_hook():
    d = JSONDecoder(object_hook=lambda o: {"wrapped": o})
    assert d.decode('{"a": 1}') == {"wrapped": {"a": 1}}


def test_decoder_object_pairs_hook():
    d = JSONDecoder(object_pairs_hook=lambda pairs: list(pairs))
    assert d.decode('{"a": 1, "b": 2}') == [("a", 1), ("b", 2)]


def test_decoder_parse_float():
    d = JSONDecoder(parse_float=lambda s: ("F", s))
    assert d.decode('1.5') == ("F", "1.5")


def test_decoder_parse_int():
    d = JSONDecoder(parse_int=lambda s: ("I", s))
    assert d.decode('42') == ("I", "42")


def test_decoder_parse_constant():
    d = JSONDecoder(parse_constant=lambda s: ("C", s))
    assert d.decode('NaN') == ("C", "NaN")
    assert d.decode('Infinity') == ("C", "Infinity")
    assert d.decode('-Infinity') == ("C", "-Infinity")


def test_decoder_strict_false_control_chars():
    d = JSONDecoder(strict=False)
    assert d.decode('"a\x01b"') == "a\x01b"


def test_decoder_strict_true_control_chars():
    d = JSONDecoder(strict=True)
    with pytest.raises(JSONDecodeError):
        d.decode('"a\x01b"')


# ---------------------------------------------------------------------------
# raw_decode
# ---------------------------------------------------------------------------

def test_raw_decode_returns_end():
    d = JSONDecoder()
    obj, end = d.raw_decode('{"a": 1} trailing')
    assert obj == {"a": 1}
    assert end == len('{"a": 1}')


def test_raw_decode_with_idx():
    d = JSONDecoder()
    obj, end = d.raw_decode('xxx[1,2]', idx=3)
    assert obj == [1, 2]
    assert end == len('xxx[1,2]')


def test_raw_decode_invalid():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        d.raw_decode('invalid')


# ---------------------------------------------------------------------------
# JSONObject / JSONArray direct
# ---------------------------------------------------------------------------

def _make_scan_once(decoder):
    return decoder.scan_once


def test_jsonobject_empty():
    d = JSONDecoder()
    result, end = JSONObject(('{}', 1), True, d.scan_once, None, None)
    assert result == {}
    assert end == 2


def test_jsonobject_simple():
    d = JSONDecoder()
    result, end = JSONObject(('{"a": 1}', 1), True, d.scan_once, None, None)
    assert result == {"a": 1}
    assert end == len('{"a": 1}')


def test_jsonobject_missing_colon():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONObject(('{"a" 1}', 1), True, d.scan_once, None, None)


def test_jsonobject_trailing_comma():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONObject(('{"a": 1,}', 1), True, d.scan_once, None, None)


def test_jsonobject_bad_key():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONObject(('{a: 1}', 1), True, d.scan_once, None, None)


def test_jsonarray_empty():
    d = JSONDecoder()
    result, end = JSONArray(('[]', 1), d.scan_once)
    assert result == []
    assert end == 2


def test_jsonarray_simple():
    d = JSONDecoder()
    result, end = JSONArray(('[1, 2, 3]', 1), d.scan_once)
    assert result == [1, 2, 3]
    assert end == len('[1, 2, 3]')


def test_jsonarray_trailing_comma():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONArray(('[1, 2,]', 1), d.scan_once)


def test_jsonarray_missing_comma():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONArray(('[1 2]', 1), d.scan_once)


# ---------------------------------------------------------------------------
# Regexes
# ---------------------------------------------------------------------------

def test_hexdigits_regex():
    assert HEXDIGITS.match("0041") is not None
    assert HEXDIGITS.match("00ff") is not None
    assert HEXDIGITS.match("ZZZZ") is None


def test_stringchunk_regex():
    m = STRINGCHUNK.match('abc"', 0)
    assert m is not None
    content, terminator = m.groups()
    assert content == "abc"
    assert terminator == '"'


def test_whitespace_regex():
    m = WHITESPACE.match("  \t\n\rx", 0)
    assert m is not None
    assert m.end() == 5


# ---------------------------------------------------------------------------
# Decoder attributes
# ---------------------------------------------------------------------------

def test_decoder_default_attributes():
    d = JSONDecoder()
    assert d.object_hook is None
    assert d.object_pairs_hook is None
    assert d.strict is True
    assert d.parse_float is float
    assert d.parse_int is int
    assert d.parse_object is JSONObject
    assert d.parse_array is JSONArray
    assert d.parse_string is scanstring
    assert isinstance(d.memo, dict)


def test_decoder_custom_attributes():
    oh = lambda o: o
    oph = lambda p: p
    pf = lambda s: s
    pi = lambda s: s
    pc = lambda s: s
    d = JSONDecoder(object_hook=oh, object_pairs_hook=oph,
                    parse_float=pf, parse_int=pi, parse_constant=pc,
                    strict=False)
    assert d.object_hook is oh
    assert d.object_pairs_hook is oph
    assert d.parse_float is pf
    assert d.parse_int is pi
    assert d.parse_constant is pc
    assert d.strict is False


# ---------------------------------------------------------------------------
# Memoization of keys
# ---------------------------------------------------------------------------

def test_decoder_duplicate_keys_last_wins():
    d = JSONDecoder()
    result = d.decode('{"key": 1, "key": 2}')
    assert result == {"key": 2}


# ---------------------------------------------------------------------------
# Unicode / escapes through decoder
# ---------------------------------------------------------------------------

def test_decoder_unicode_escape():
    d = JSONDecoder()
    assert d.decode('"\\u00e9"') == "\u00e9"


def test_decoder_surrogate_pair():
    d = JSONDecoder()
    assert d.decode('"\\ud83d\\ude00"') == "\U0001f600"


def test_decoder_invalid_unicode_escape():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        d.decode('"\\uZZZZ"')


def test_decoder_invalid_escape():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        d.decode('"\\q"')


# ---------------------------------------------------------------------------
# Error positions
# ---------------------------------------------------------------------------

def test_error_position_extra_data():
    d = JSONDecoder()
    try:
        d.decode('{} extra')
    except JSONDecodeError as e:
        assert e.pos == 3
    else:
        pytest.fail("expected JSONDecodeError")


def test_error_position_invalid_value():
    d = JSONDecoder()
    try:
        d.decode('nul')
    except JSONDecodeError as e:
        assert e.pos >= 0
    else:
        pytest.fail("expected JSONDecodeError")