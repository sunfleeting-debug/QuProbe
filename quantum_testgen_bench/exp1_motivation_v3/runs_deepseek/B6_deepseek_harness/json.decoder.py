"""Deterministic pytest unit tests for the installed ``json.decoder`` module.

These tests import from the real installed package (``json.decoder``) only.
"""

import math
import pickle
import re
from decimal import Decimal

import pytest

import json.decoder as decoder
from json import scanner as json_scanner


# ---------------------------------------------------------------------------
# Helpers and shared fixtures
# ---------------------------------------------------------------------------

STRICT_SCANSTRING_FUNCS = [decoder.py_scanstring]
if decoder.c_scanstring is not None:
    STRICT_SCANSTRING_FUNCS.append(decoder.c_scanstring)


@pytest.fixture
def dec():
    return decoder.JSONDecoder()


def expect_decode_error(callable_, message, pos, exact=True):
    """Assert callable_ raises JSONDecodeError with the given msg/pos.

    ``exact=False`` only requires ``message`` to be a prefix of the actual
    message, which keeps decode-level assertions valid for both the C and
    the pure-Python scanner (their detail suffixes differ).
    """
    with pytest.raises(decoder.JSONDecodeError) as excinfo:
        callable_()
    err = excinfo.value
    if exact:
        assert err.msg == message
    else:
        assert err.msg.startswith(message)
    if pos is not None:
        assert err.pos == pos
    return err


# ---------------------------------------------------------------------------
# Module level constants and private helpers
# ---------------------------------------------------------------------------

def test_all_exports():
    assert decoder.__all__ == ["JSONDecoder", "JSONDecodeError"]


def test_flags_value():
    assert decoder.FLAGS == re.VERBOSE | re.MULTILINE | re.DOTALL


def test_nan_and_infinities():
    assert math.isnan(decoder.NaN)
    assert decoder.PosInf == math.inf
    assert decoder.NegInf == -math.inf


def test_constants_mapping():
    assert set(decoder._CONSTANTS) == {"-Infinity", "Infinity", "NaN"}
    assert decoder._CONSTANTS["-Infinity"] == decoder.NegInf
    assert decoder._CONSTANTS["Infinity"] == decoder.PosInf
    assert math.isnan(decoder._CONSTANTS["NaN"])


def test_backslash_lookup_table():
    assert decoder.BACKSLASH == {
        '"': '"', "\\": "\\", "/": "/",
        "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t",
    }


def test_whitespace_str():
    assert decoder.WHITESPACE_STR == " \t\n\r"


def test_whitespace_regex_matches_only_whitespace():
    match = decoder.WHITESPACE.match(" \t\n\rx")
    assert match.group() == " \t\n\r"
    assert decoder.WHITESPACE.match("x").group() == ""


def test_hexdigits_regex():
    assert decoder.HEXDIGITS.fullmatch("0041").group() == "0041"
    assert decoder.HEXDIGITS.fullmatch("aBcD").group() == "aBcD"
    assert decoder.HEXDIGITS.match("004") is None
    # match() only needs the first four hex digits.
    assert decoder.HEXDIGITS.match("00412").group() == "0041"
    assert decoder.HEXDIGITS.match("ZZZZ") is None


def test_stringchunk_regex_groups():
    match = decoder.STRINGCHUNK.match('ab"cd')
    assert match.groups() == ("ab", '"')
    match = decoder.STRINGCHUNK.match("ab\\cd")
    assert match.groups() == ("ab", "\\")
    match = decoder.STRINGCHUNK.match("a\nb")
    assert match.groups() == ("a", "\n")


def test_scanstring_binding_identity():
    # scanstring must be either the C accelerator or the pure-python fallback.
    assert decoder.scanstring in (decoder.py_scanstring, decoder.c_scanstring)
    if decoder.c_scanstring is not None:
        assert decoder.scanstring is decoder.c_scanstring
    else:
        assert decoder.scanstring is decoder.py_scanstring


# ---------------------------------------------------------------------------
# JSONDecodeError
# ---------------------------------------------------------------------------

def test_jsondecodeerror_single_line_attributes():
    err = decoder.JSONDecodeError("boom", "abcdef", 3)
    assert err.msg == "boom"
    assert err.doc == "abcdef"
    assert err.pos == 3
    assert err.lineno == 1
    assert err.colno == 4
    assert str(err) == "boom: line 1 column 4 (char 3)"
    assert err.args == ("boom: line 1 column 4 (char 3)",)


def test_jsondecodeerror_is_valueerror():
    err = decoder.JSONDecodeError("boom", "abc", 0)
    assert isinstance(err, ValueError)
    with pytest.raises(ValueError):
        raise err


def test_jsondecodeerror_multiline_line_and_column():
    doc = "line1\nline2"
    err = decoder.JSONDecodeError("bad", doc, 6)
    assert err.lineno == 2
    assert err.colno == 1
    assert str(err) == "bad: line 2 column 1 (char 6)"


def test_jsondecodeerror_position_on_newline_char():
    doc = "ab\ncd"
    err = decoder.JSONDecodeError("bad", doc, 2)
    assert err.lineno == 1
    assert err.colno == 3


def test_jsondecodeerror_pos_at_end_of_multiline_doc():
    doc = "a\nb\nc"
    err = decoder.JSONDecodeError("bad", doc, len(doc))
    assert err.lineno == 3
    assert err.colno == 2
    assert str(err) == "bad: line 3 column 2 (char 5)"


def test_jsondecodeerror_reduce():
    err = decoder.JSONDecodeError("msg", "doc", 2)
    cls, args = err.__reduce__()
    assert cls is decoder.JSONDecodeError
    assert args == ("msg", "doc", 2)


def test_jsondecodeerror_pickle_roundtrip():
    err = decoder.JSONDecodeError("msg", "a\nb", 3)
    restored = pickle.loads(pickle.dumps(err))
    assert type(restored) is decoder.JSONDecodeError
    assert restored.msg == err.msg
    assert restored.doc == err.doc
    assert restored.pos == err.pos
    assert restored.lineno == err.lineno
    assert restored.colno == err.colno
    assert str(restored) == str(err)


# ---------------------------------------------------------------------------
# _decode_uXXXX
# ---------------------------------------------------------------------------

def test_decode_uxxxx_basic():
    # pos points at the 'u' introduced by the caller in scanstring.
    assert decoder._decode_uXXXX('"\\u0041"', 2) == 0x41


def test_decode_uxxxx_is_case_insensitive():
    assert decoder._decode_uXXXX('"\\uAbCd"', 2) == 0xABCD
    assert decoder._decode_uXXXX('"\\uabcd"', 2) == 0xABCD


def test_decode_uxxxx_missing_digits_raises():
    expect_decode_error(
        lambda: decoder._decode_uXXXX('"\\u12"', 2),
        "Invalid \\uXXXX escape",
        2,
    )


def test_decode_uxxxx_non_hex_raises():
    expect_decode_error(
        lambda: decoder._decode_uXXXX('"\\uZZZZ"', 2),
        "Invalid \\uXXXX escape",
        2,
    )


def test_decode_uxxxx_wrong_position_raises():
    expect_decode_error(
        lambda: decoder._decode_uXXXX('"\\u0041"', 1),
        "Invalid \\uXXXX escape",
        1,
    )


# ---------------------------------------------------------------------------
# py_scanstring
# ---------------------------------------------------------------------------

def test_py_scanstring_plain_string():
    assert decoder.py_scanstring('"hello"', 1) == ("hello", 7)


def test_py_scanstring_empty_string():
    assert decoder.py_scanstring('""', 1) == ("", 2)


def test_py_scanstring_returns_index_after_closing_quote():
    s = '"abc" trailing'
    value, end = decoder.py_scanstring(s, 1)
    assert value == "abc"
    assert s[end] == " "


def test_py_scanstring_all_simple_escapes():
    s = r'"\"\\\/\b\f\n\r\t"'
    value, end = decoder.py_scanstring(s, 1)
    assert value == '"\\/\b\f\n\r\t'
    assert end == len(s)


def test_py_scanstring_unicode_escape():
    value, end = decoder.py_scanstring(r'"\u0041\u00e9"', 1)
    assert value == "A\u00e9"
    assert end == len(r'"\u0041\u00e9"')


def test_py_scanstring_surrogate_pair():
    s = r'"\ud834\udd1e"'
    value, end = decoder.py_scanstring(s, 1)
    assert value == "\U0001D11E"
    assert end == len(s)


def test_py_scanstring_lone_high_surrogate_preserved():
    value, end = decoder.py_scanstring(r'"\ud83d"', 1)
    assert value == "\ud83d"
    assert end == len(r'"\ud83d"')


def test_py_scanstring_lone_low_surrogate_preserved():
    value, _ = decoder.py_scanstring(r'"\udc00"', 1)
    assert value == "\udc00"


def test_py_scanstring_high_surrogate_not_followed_by_low():
    s = r'"\ud83d\u0041"'
    value, end = decoder.py_scanstring(s, 1)
    assert value == "\ud83dA"
    assert end == len(s)


def test_py_scanstring_high_surrogate_followed_by_literal():
    value, _ = decoder.py_scanstring(r'"\ud83dx"', 1)
    assert value == "\ud83dx"


def test_py_scanstring_unterminated_raises():
    expect_decode_error(
        lambda: decoder.py_scanstring('"abc', 1),
        "Unterminated string starting at",
        0,
    )


def test_py_scanstring_unterminated_after_backslash_raises():
    # A trailing backslash with nothing after it must not raise IndexError.
    expect_decode_error(
        lambda: decoder.py_scanstring('"abc\\', 1),
        "Unterminated string starting at",
        0,
    )


def test_py_scanstring_invalid_escape_raises():
    expect_decode_error(
        lambda: decoder.py_scanstring(r'"\x"', 1),
        "Invalid \\escape: 'x'",
        2,
    )


def test_py_scanstring_invalid_unicode_escape_raises():
    expect_decode_error(
        lambda: decoder.py_scanstring(r'"\uZZZZ"', 1),
        "Invalid \\uXXXX escape",
        2,
    )


def test_py_scanstring_control_character_strict_raises():
    expect_decode_error(
        lambda: decoder.py_scanstring('"a\nb"', 1),
        "Invalid control character '\\n' at",
        2,
    )


def test_py_scanstring_null_control_character_strict_raises():
    expect_decode_error(
        lambda: decoder.py_scanstring('"a\x00b"', 1),
        "Invalid control character '\\x00' at",
        2,
    )


def test_py_scanstring_control_character_non_strict_allowed():
    s = '"a\nb"'
    value, end = decoder.py_scanstring(s, 1, False)
    assert value == "a\nb"
    assert end == len(s)


def test_py_scanstring_multiple_control_chars_non_strict():
    s = '"a\tb\nc\x00d"'
    value, end = decoder.py_scanstring(s, 1, False)
    assert value == "a\tb\nc\x00d"
    assert end == len(s)


def test_py_scanstring_mixed_content_and_escapes():
    s = r'"pre\tmid\u0041post"'
    value, end = decoder.py_scanstring(s, 1)
    assert value == "pre\tmidApost"
    assert end == len(s)


# ---------------------------------------------------------------------------
# C / Python scanstring consistency
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("func", STRICT_SCANSTRING_FUNCS, ids=lambda f: f.__name__)
@pytest.mark.parametrize(
    "text",
    [
        '""',
        '"abc"',
        r'"\n\t\\\/\""',
        r'"\u0041\u00e9"',
        r'"\ud834\udd1e"',
        r'"\ud83d"',
        '"literal \u2603 snowman"',
    ],
)
def test_scanstring_implementations_agree_on_valid_input(func, text):
    assert func(text, 1) == decoder.py_scanstring(text, 1)


@pytest.mark.parametrize("func", STRICT_SCANSTRING_FUNCS, ids=lambda f: f.__name__)
@pytest.mark.parametrize(
    "text",
    ['"abc', '"abc\\', r'"\x"', r'"\uZZZZ"', '"a\nb"'],
)
def test_scanstring_implementations_both_reject_invalid_input(func, text):
    with pytest.raises(decoder.JSONDecodeError):
        func(text, 1)


# ---------------------------------------------------------------------------
# JSONArray
# ---------------------------------------------------------------------------

def test_jsonarray_empty(dec):
    assert decoder.JSONArray(("[]", 1), dec.scan_once) == ([], 2)


def test_jsonarray_empty_with_whitespace(dec):
    assert decoder.JSONArray(("[  ]", 1), dec.scan_once) == ([], 4)


def test_jsonarray_single_value(dec):
    assert decoder.JSONArray(("[1]", 1), dec.scan_once) == ([1], 3)


def test_jsonarray_multiple_values_and_whitespace(dec):
    assert decoder.JSONArray(("[ 1 , 2 ,3 ]", 1), dec.scan_once) == ([1, 2, 3], 12)


def test_jsonarray_nested(dec):
    value, end = decoder.JSONArray(("[[1, 2], []]", 1), dec.scan_once)
    assert value == [[1, 2], []]
    assert end == 12


def test_jsonarray_trailing_comma_raises(dec):
    expect_decode_error(
        lambda: decoder.JSONArray(("[1,]", 1), dec.scan_once),
        "Illegal trailing comma before end of array",
        2,
    )


def test_jsonarray_trailing_comma_with_whitespace_raises(dec):
    expect_decode_error(
        lambda: decoder.JSONArray(("[1,  ]", 1), dec.scan_once),
        "Illegal trailing comma before end of array",
        2,
    )


def test_jsonarray_missing_comma_raises(dec):
    expect_decode_error(
        lambda: decoder.JSONArray(("[1 2]", 1), dec.scan_once),
        "Expecting ',' delimiter",
        3,
    )


def test_jsonarray_expecting_value_raises(dec):
    expect_decode_error(
        lambda: decoder.JSONArray(("[,]", 1), dec.scan_once),
        "Expecting value",
        1,
    )


def test_jsonarray_unterminated_raises(dec):
    with pytest.raises(decoder.JSONDecodeError):
        decoder.JSONArray(("[1", 1), dec.scan_once)


def test_jsonarray_stopiteration_converted_to_decode_error():
    seen = []

    def scan_once(s, idx):
        seen.append(idx)
        raise StopIteration(idx)

    err = expect_decode_error(
        lambda: decoder.JSONArray(("[  x", 2), scan_once),
        "Expecting value",
        3,
    )
    assert seen == [3]
    assert isinstance(err, ValueError)


# ---------------------------------------------------------------------------
# JSONObject
# ---------------------------------------------------------------------------

def test_jsonobject_empty(dec):
    assert decoder.JSONObject(("{}", 1), True, dec.scan_once, None, None) == ({}, 2)


def test_jsonobject_empty_with_whitespace(dec):
    assert decoder.JSONObject(("{   }", 1), True, dec.scan_once, None, None) == ({}, 5)


def test_jsonobject_single_pair(dec):
    assert decoder.JSONObject(('{"a": 1}', 1), True, dec.scan_once, None, None) == (
        {"a": 1},
        8,
    )


def test_jsonobject_multiple_pairs_and_whitespace(dec):
    s = '{ "a" : 1 , "b" : [2, 3] }'
    value, end = decoder.JSONObject((s, 1), True, dec.scan_once, None, None)
    assert value == {"a": 1, "b": [2, 3]}
    assert end == len(s)


def test_jsonobject_nested_objects(dec):
    s = '{"a": {"b": {"c": 1}}}'
    value, end = decoder.JSONObject((s, 1), True, dec.scan_once, None, None)
    assert value == {"a": {"b": {"c": 1}}}
    assert end == len(s)


def test_jsonobject_object_hook(dec):
    def hook(obj):
        return ("hooked", obj)

    value, end = decoder.JSONObject(
        ('{"a": 1}', 1), True, dec.scan_once, hook, None
    )
    assert value == ("hooked", {"a": 1})
    assert end == 8


def test_jsonobject_object_pairs_hook(dec):
    def pairs_hook(pairs):
        return pairs

    value, end = decoder.JSONObject(
        ('{"a": 1, "b": 2}', 1), True, dec.scan_once, None, pairs_hook
    )
    assert value == [("a", 1), ("b", 2)]
    assert end == 16


def test_jsonobject_object_pairs_hook_wins_over_object_hook(dec):
    calls = []

    def pairs_hook(pairs):
        calls.append("pairs")
        return dict(pairs)

    def object_hook(obj):
        calls.append("object")
        return obj

    value, _ = decoder.JSONObject(
        ('{"a": 1}', 1), True, dec.scan_once, object_hook, pairs_hook
    )
    assert value == {"a": 1}
    assert calls == ["pairs"]


def test_jsonobject_empty_object_pairs_hook(dec):
    value, end = decoder.JSONObject(("{}", 1), True, dec.scan_once, None, list)
    assert value == []
    assert end == 2


def test_jsonobject_empty_object_hook(dec):
    value, end = decoder.JSONObject(
        ("{}", 1), True, dec.scan_once, lambda o: "empty", None
    )
    assert value == "empty"
    assert end == 2


def test_jsonobject_key_separator_requires_colon(dec):
    expect_decode_error(
        lambda: decoder.JSONObject(('{"a" 1}', 1), True, dec.scan_once, None, None),
        "Expecting ':' delimiter",
        5,
    )


def test_jsonobject_requires_comma_between_pairs(dec):
    expect_decode_error(
        lambda: decoder.JSONObject(
            ('{"a": 1 "b": 2}', 1), True, dec.scan_once, None, None
        ),
        "Expecting ',' delimiter",
        8,
    )


def test_jsonobject_trailing_comma_raises(dec):
    expect_decode_error(
        lambda: decoder.JSONObject(('{"a": 1,}', 1), True, dec.scan_once, None, None),
        "Illegal trailing comma before end of object",
        7,
    )


def test_jsonobject_trailing_comma_with_whitespace_raises(dec):
    expect_decode_error(
        lambda: decoder.JSONObject(
            ('{"a": 1,   }', 1), True, dec.scan_once, None, None
        ),
        "Illegal trailing comma before end of object",
        7,
    )


def test_jsonobject_non_string_key_raises(dec):
    expect_decode_error(
        lambda: decoder.JSONObject(("{a: 1}", 1), True, dec.scan_once, None, None),
        "Expecting property name enclosed in double quotes",
        1,
    )


def test_jsonobject_numeric_key_raises(dec):
    expect_decode_error(
        lambda: decoder.JSONObject(("{1: 2}", 1), True, dec.scan_once, None, None),
        "Expecting property name enclosed in double quotes",
        1,
    )


def test_jsonobject_double_comma_raises(dec):
    expect_decode_error(
        lambda: decoder.JSONObject(
            ('{"a": 1,, "b": 2}', 1), True, dec.scan_once, None, None
        ),
        "Expecting property name enclosed in double quotes",
        8,
    )


def test_jsonobject_missing_value_raises(dec):
    expect_decode_error(
        lambda: decoder.JSONObject(('{"a":}', 1), True, dec.scan_once, None, None),
        "Expecting value",
        5,
    )


def test_jsonobject_stopiteration_converted_to_decode_error():
    def scan_once(s, idx):
        raise StopIteration(idx)

    err = expect_decode_error(
        lambda: decoder.JSONObject(('{"k": }', 1), True, scan_once, None, None),
        "Expecting value",
        6,
    )
    assert isinstance(err, ValueError)


def test_jsonobject_memo_interning():
    d = decoder.JSONDecoder()
    sentinel = "".join(["unique", "_key", "_string", "_xyz"])
    memo = {sentinel: sentinel}
    value, _ = decoder.JSONObject(
        ('{"unique_key_string_xyz": 1}', 1), True, d.scan_once, None, None, memo
    )
    (key,) = value
    assert key == sentinel
    assert key is sentinel


def test_jsonobject_default_memo_is_fresh_per_call(dec):
    first, _ = decoder.JSONObject(
        ('{"a": 1}', 1), True, dec.scan_once, None, None, None
    )
    second, _ = decoder.JSONObject(
        ('{"a": 2}', 1), True, dec.scan_once, None, None, None
    )
    assert first == {"a": 1}
    assert second == {"a": 2}


# ---------------------------------------------------------------------------
# JSONDecoder construction and defaults
# ---------------------------------------------------------------------------

def test_jsondecoder_default_attributes():
    d = decoder.JSONDecoder()
    assert d.object_hook is None
    assert d.object_pairs_hook is None
    assert d.parse_float is float
    assert d.parse_int is int
    assert d.strict is True
    assert d.parse_object is decoder.JSONObject
    assert d.parse_array is decoder.JSONArray
    assert d.parse_string is decoder.scanstring
    assert d.memo == {}
    assert callable(d.scan_once)


def test_jsondecoder_default_parse_constant_behavior():
    d = decoder.JSONDecoder()
    assert d.parse_constant("Infinity") == math.inf
    assert d.parse_constant("-Infinity") == -math.inf
    assert math.isnan(d.parse_constant("NaN"))
    with pytest.raises(KeyError):
        d.parse_constant("unknown")


def test_jsondecoder_accepts_keyword_options():
    d = decoder.JSONDecoder(
        object_hook=lambda o: o,
        object_pairs_hook=None,
        parse_float=Decimal,
        parse_int=float,
        parse_constant=str,
        strict=False,
    )
    assert d.parse_float is Decimal
    assert d.parse_int is float
    assert d.parse_constant is str
    assert d.strict is False


def test_jsondecoder_requires_keyword_arguments():
    with pytest.raises(TypeError):
        decoder.JSONDecoder(None)


# ---------------------------------------------------------------------------
# JSONDecoder.decode / raw_decode behavior
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("null", None),
        ("true", True),
        ("false", False),
        ("0", 0),
        ("-1", -1),
        ("42", 42),
        ("1.5", 1.5),
        ("-2.25", -2.25),
        ("1e3", 1000.0),
        ("1E+3", 1000.0),
        ("1e-3", 0.001),
        ('"text"', "text"),
        ("[]", []),
        ("{}", {}),
        ("[1, 2, 3]", [1, 2, 3]),
        ('{"a": 1}', {"a": 1}),
        ('{"a": [1, {"b": null}], "c": false}', {"a": [1, {"b": None}], "c": False}),
        ("123456789012345678901234567890", 123456789012345678901234567890),
    ],
)
def test_decode_primitive_and_container_values(dec, text, expected):
    result = dec.decode(text)
    assert result == expected
    assert type(result) is type(expected)


def test_decode_nan_infinity(dec):
    assert math.isnan(dec.decode("NaN"))
    assert dec.decode("Infinity") == math.inf
    assert dec.decode("-Infinity") == -math.inf


def test_decode_strips_surrounding_whitespace(dec):
    assert dec.decode('  \t\n {"a": 1} \r\n ') == {"a": 1}


def test_decode_unicode_escapes(dec):
    assert dec.decode(r'"\u0041\u00e9"') == "A\u00e9"


def test_decode_surrogate_pair(dec):
    assert dec.decode(r'"\ud834\udd1e"') == "\U0001D11E"


def test_decode_duplicate_keys_last_wins(dec):
    assert dec.decode('{"a": 1, "a": 2}') == {"a": 2}


def test_jsonobject_populates_passed_memo(dec):
    memo = {}
    decoder.JSONObject(('{"a": 1, "b": 2}', 1), True, dec.scan_once, None, None, memo)
    assert memo == {"a": "a", "b": "b"}


def test_jsonobject_memo_shared_across_parses(dec):
    memo = {}
    first, _ = decoder.JSONObject(
        ('{"shared_key_name": 1}', 1), True, dec.scan_once, None, None, memo
    )
    second, _ = decoder.JSONObject(
        ('{"shared_key_name": 2}', 1), True, dec.scan_once, None, None, memo
    )
    (first_key,) = first
    (second_key,) = second
    assert first_key is second_key
    assert memo == {"shared_key_name": "shared_key_name"}


def test_decode_extra_data_raises(dec):
    expect_decode_error(lambda: dec.decode("1 2"), "Extra data", 2)


def test_decode_extra_data_after_object(dec):
    expect_decode_error(lambda: dec.decode("{} {}"), "Extra data", 3)


def test_decode_empty_string_raises(dec):
    expect_decode_error(lambda: dec.decode(""), "Expecting value", 0)


def test_decode_whitespace_only_raises(dec):
    expect_decode_error(lambda: dec.decode("   "), "Expecting value", 3)


@pytest.mark.parametrize(
    "text, message, pos",
    [
        ("01", "Extra data", 1),
        ("1.", "Extra data", 1),
        (".1", "Expecting value", 0),
        ("+1", "Expecting value", 0),
        ("--1", "Expecting value", 0),
        ("- 1", "Expecting value", 0),
        ("Infinityx", "Extra data", 8),
        ("[{]", "Expecting property name enclosed in double quotes", 2),
        ('{"a": }', "Expecting value", 6),
        ('{"a": 1,}', "Illegal trailing comma before end of object", 7),
        ("[1,]", "Illegal trailing comma before end of array", 2),
        ("[1 2]", "Expecting ',' delimiter", 3),
        ('{"a": 1 "b": 2}', "Expecting ',' delimiter", 8),
        ('{"a" 1}', "Expecting ':' delimiter", 5),
        ("{a: 1}", "Expecting property name enclosed in double quotes", 1),
    ],
)
def test_decode_error_messages_and_positions(dec, text, message, pos):
    expect_decode_error(lambda: dec.decode(text), message, pos)


def test_decode_multiline_error_line_number(dec):
    with pytest.raises(decoder.JSONDecodeError) as excinfo:
        dec.decode('{\n  "a": 1\n  "b": 2\n}')
    err = excinfo.value
    assert err.lineno == 3
    assert err.msg == "Expecting ',' delimiter"


@pytest.mark.parametrize("bad_input", [b"1", bytearray(b"1"), 1, None, [1]])
def test_decode_rejects_non_string_input(dec, bad_input):
    with pytest.raises(TypeError):
        dec.decode(bad_input)


def test_raw_decode_returns_value_and_end(dec):
    obj, end = dec.raw_decode("[1, 2] trailing")
    assert obj == [1, 2]
    assert end == 6


def test_raw_decode_does_not_require_full_consumption(dec):
    obj, end = dec.raw_decode("123abc", 0)
    assert obj == 123
    assert end == 3


def test_raw_decode_with_offset(dec):
    obj, end = dec.raw_decode("xx[1]", 2)
    assert obj == [1]
    assert end == 5


def test_raw_decode_expecting_value_raises(dec):
    expect_decode_error(lambda: dec.raw_decode(""), "Expecting value", 0)


def test_decode_and_raw_decode_agree_on_prefix(dec):
    text = '{"a": [1, 2, 3]} leftover'
    obj, end = dec.raw_decode(text)
    assert obj == {"a": [1, 2, 3]}
    assert text[:end] == '{"a": [1, 2, 3]}'


# ---------------------------------------------------------------------------
# JSONDecoder hooks and numeric parsers
# ---------------------------------------------------------------------------

def test_decode_parse_float_decimal():
    d = decoder.JSONDecoder(parse_float=Decimal)
    result = d.decode('{"value": 1.25}')
    assert result == {"value": Decimal("1.25")}
    assert isinstance(result["value"], Decimal)


def test_decode_parse_int_override():
    d = decoder.JSONDecoder(parse_int=float)
    result = d.decode("[1, 2]")
    assert result == [1.0, 2.0]
    assert all(isinstance(v, float) for v in result)


def test_decode_parse_constant_override():
    d = decoder.JSONDecoder(parse_constant=lambda name: name.upper())
    assert d.decode("[NaN, Infinity, -Infinity]") == [
        "NAN",
        "INFINITY",
        "-INFINITY",
    ]


def test_decode_parse_constant_can_reject():
    def reject(name):
        raise ValueError("constants are not allowed: %s" % name)

    d = decoder.JSONDecoder(parse_constant=reject)
    with pytest.raises(ValueError, match="constants are not allowed: NaN"):
        d.decode("NaN")


def test_decode_object_hook():
    d = decoder.JSONDecoder(object_hook=lambda obj: ("obj", obj))
    assert d.decode("{}") == ("obj", {})
    assert d.decode('{"a": 1}') == ("obj", {"a": 1})


def test_decode_object_hook_applied_innermost_first():
    seen = []

    def hook(obj):
        seen.append(dict(obj))
        obj["hooked"] = True
        return obj

    d = decoder.JSONDecoder(object_hook=hook)
    result = d.decode('{"outer": {"inner": 1}}')
    assert result == {"outer": {"inner": 1, "hooked": True}, "hooked": True}
    assert seen == [{"inner": 1}, {"outer": {"inner": 1, "hooked": True}}]


def test_decode_object_pairs_hook():
    d = decoder.JSONDecoder(object_pairs_hook=lambda pairs: pairs)
    assert d.decode('{"a": 1, "b": 2}') == [("a", 1), ("b", 2)]
    assert d.decode("{}") == []


def test_decode_object_pairs_hook_takes_priority():
    calls = []
    d = decoder.JSONDecoder(
        object_hook=lambda o: calls.append("object") or o,
        object_pairs_hook=lambda p: calls.append("pairs") or dict(p),
    )
    assert d.decode('{"a": 1}') == {"a": 1}
    assert calls == ["pairs"]


def test_decode_strict_false_allows_control_characters():
    d = decoder.JSONDecoder(strict=False)
    assert d.decode('"a\nb\tc"') == "a\nb\tc"


def test_decode_strict_true_rejects_control_characters(dec):
    with pytest.raises(decoder.JSONDecodeError) as excinfo:
        dec.decode('"a\nb"')
    assert "Invalid control character" in excinfo.value.msg


def test_decode_strict_false_still_validates_escapes():
    d = decoder.JSONDecoder(strict=False)
    expect_decode_error(
        lambda: d.decode(r'"\q"'), "Invalid \\escape", None, exact=False
    )


# ---------------------------------------------------------------------------
# scanner integration
# ---------------------------------------------------------------------------

def test_scanner_exposes_make_scanner_variants():
    assert callable(json_scanner.make_scanner)
    assert callable(json_scanner.py_make_scanner)
    assert json_scanner.make_scanner is json_scanner.c_make_scanner or (
        json_scanner.c_make_scanner is None
    )


def test_py_make_scanner_matches_decoder_results():
    d = decoder.JSONDecoder()
    py_scan_once = json_scanner.py_make_scanner(d)
    text = '{"a": [1, 2.5, true, null], "b": "x"}'
    assert py_scan_once(text, 0) == d.scan_once(text, 0)


def test_scanner_number_regex():
    match = json_scanner.NUMBER_RE.match("1.5e+3rest")
    assert match is not None
    assert match.group(0) == "1.5e+3"
    assert match.groups() == ("1", ".5", "e+3")


def test_decoder_scan_once_returns_value_and_index(dec):
    value, end = dec.scan_once('  [1, 2]', 2)
    assert value == [1, 2]
    assert end == 8
