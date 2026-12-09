"""Deterministic pytest suite for the installed json.decoder module."""
import math
import pickle
import re

import pytest

import json.decoder as jd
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
    HEXDIGITS,
    STRINGCHUNK,
    WHITESPACE,
    WHITESPACE_STR,
    FLAGS,
    NaN,
    PosInf,
    NegInf,
)


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
def test_module_constants():
    assert math.isnan(NaN)
    assert PosInf == float("inf")
    assert NegInf == float("-inf")
    assert _CONSTANTS == {"-Infinity": NegInf, "Infinity": PosInf, "NaN": NaN}
    assert WHITESPACE_STR == " \t\n\r"
    assert FLAGS == re.VERBOSE | re.MULTILINE | re.DOTALL
    assert jd.__all__ == ["JSONDecoder", "JSONDecodeError"]


def test_backslash_table():
    assert BACKSLASH == {
        '"': '"', "\\": "\\", "/": "/",
        "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t",
    }


def test_compiled_regexes():
    assert HEXDIGITS.match("00ff").group() == "00ff"
    assert HEXDIGITS.match("00ffg") is not None
    assert STRINGCHUNK.match('abc"').groups() == ("abc", '"')
    assert WHITESPACE.match("  \t\n\rx").group() == "  \t\n\r"


# ---------------------------------------------------------------------------
# JSONDecodeError
# ---------------------------------------------------------------------------
def test_decode_error_attributes():
    doc = "line1\nline2 bad"
    pos = doc.index("bad")
    err = JSONDecodeError("boom", doc, pos)
    assert isinstance(err, ValueError)
    assert err.msg == "boom"
    assert err.doc == doc
    assert err.pos == pos
    assert err.lineno == 2
    assert err.colno == pos - doc.rfind("\n", 0, pos)
    assert str(err) == "boom: line 2 column %d (char %d)" % (err.colno, pos)


def test_decode_error_first_line():
    err = JSONDecodeError("m", "abcdef", 3)
    assert err.lineno == 1
    assert err.colno == 4


def test_decode_error_reduce_roundtrip():
    err = JSONDecodeError("m", "abc", 1)
    cls, args = err.__reduce__()
    assert cls is JSONDecodeError
    assert args == ("m", "abc", 1)
    err2 = cls(*args)
    assert err2.msg == err.msg and err2.pos == err.pos and err2.doc == err.doc


def test_decode_error_pickle():
    err = JSONDecodeError("m", "abc", 1)
    restored = pickle.loads(pickle.dumps(err))
    assert isinstance(restored, JSONDecodeError)
    assert restored.msg == "m"
    assert restored.pos == 1
    assert restored.doc == "abc"


# ---------------------------------------------------------------------------
# _decode_uXXXX
# ---------------------------------------------------------------------------
def test_decode_uXXXX_valid():
    # pos points at the 'u'; the 4 hex digits start at pos + 1
    assert _decode_uXXXX("\\u0041", 1) == 0x41
    assert _decode_uXXXX("\\uFFFF", 1) == 0xFFFF
    assert _decode_uXXXX("\\u00e9", 1) == 0xE9


def test_decode_uXXXX_invalid():
    with pytest.raises(JSONDecodeError) as ei:
        _decode_uXXXX("\\uZZZZ", 1)
    assert "Invalid \\uXXXX escape" in ei.value.msg
    assert ei.value.pos == 1


def test_decode_uXXXX_short():
    with pytest.raises(JSONDecodeError):
        _decode_uXXXX("\\u00", 1)


# ---------------------------------------------------------------------------
# py_scanstring
# ---------------------------------------------------------------------------
def test_py_scanstring_simple():
    s = '"hello"'
    val, end = py_scanstring(s, 1)
    assert val == "hello"
    assert end == len(s)


def test_py_scanstring_empty():
    val, end = py_scanstring('""', 1)
    assert val == ""
    assert end == 2


def test_py_scanstring_escapes():
    s = r'"a\nb\tc\\d\"e\/f\bg\fh"'
    val, end = py_scanstring(s, 1)
    assert val == 'a\nb\tc\\d"e/f\bg\fh'
    assert end == len(s)


def test_py_scanstring_unicode_escape():
    val, end = py_scanstring(r'"\u0041\u00e9"', 1)
    assert val == "A\u00e9"
    assert end == len(r'"\u0041\u00e9"')


def test_py_scanstring_surrogate_pair():
    s = r'"\ud83d\ude00"'
    val, end = py_scanstring(s, 1)
    assert val == "\U0001f600"
    assert end == len(s)


def test_py_scanstring_lone_surrogate():
    s = r'"\ud83d"'
    val, end = py_scanstring(s, 1)
    assert val == "\ud83d"


def test_py_scanstring_unterminated():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"abc', 1)
    assert "Unterminated string starting at" in ei.value.msg


def test_py_scanstring_trailing_backslash():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"abc\\', 1)
    assert "Unterminated string starting at" in ei.value.msg


def test_py_scanstring_invalid_escape():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring(r'"\x"', 1)
    assert "Invalid \\escape" in ei.value.msg


def test_py_scanstring_control_char_strict():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"a\nb"', 1)
    assert "Invalid control character" in ei.value.msg


def test_py_scanstring_control_char_non_strict():
    val, end = py_scanstring('"a\nb"', 1, strict=False)
    assert val == "a\nb"
    assert end == len('"a\nb"')


def test_py_scanstring_invalid_unicode():
    with pytest.raises(JSONDecodeError):
        py_scanstring(r'"\uZZZZ"', 1)


# ---------------------------------------------------------------------------
# scanstring (active implementation)
# ---------------------------------------------------------------------------
def test_scanstring_matches_py():
    cases = ['"abc"', '""', r'"a\nb"', r'"\u0041"', r'"\ud83d\ude00"']
    for c in cases:
        assert scanstring(c, 1) == py_scanstring(c, 1)


def test_scanstring_errors():
    with pytest.raises(JSONDecodeError):
        scanstring('"abc', 1)
    with pytest.raises(JSONDecodeError):
        scanstring(r'"\x"', 1)


# ---------------------------------------------------------------------------
# JSONObject
# ---------------------------------------------------------------------------
def _make_scan_once(decoder):
    return decoder.scan_once


def test_jsonobject_empty():
    dec = JSONDecoder()
    obj, end = JSONObject(("{}", 1), True, dec.scan_once, None, None)
    assert obj == {}
    assert end == 2


def test_jsonobject_empty_with_whitespace():
    dec = JSONDecoder()
    obj, end = JSONObject(("{   }", 1), True, dec.scan_once, None, None)
    assert obj == {}
    assert end == 5


def test_jsonobject_simple():
    dec = JSONDecoder()
    obj, end = JSONObject(('{"a": 1}', 1), True, dec.scan_once, None, None)
    assert obj == {"a": 1}
    assert end == len('{"a": 1}')


def test_jsonobject_object_hook():
    dec = JSONDecoder()
    hook = lambda d: ("hooked", d)
    obj, end = JSONObject(('{"a": 1}', 1), True, dec.scan_once, hook, None)
    assert obj == ("hooked", {"a": 1})


def test_jsonobject_object_pairs_hook():
    dec = JSONDecoder()
    hook = lambda pairs: list(pairs)
    obj, end = JSONObject(('{"a": 1, "b": 2}', 1), True, dec.scan_once, None, hook)
    assert obj == [("a", 1), ("b", 2)]


def test_jsonobject_pairs_hook_priority():
    dec = JSONDecoder()
    obj, end = JSONObject(
        ('{"a": 1}', 1), True, dec.scan_once,
        lambda d: "obj", lambda p: "pairs")
    assert obj == "pairs"


def test_jsonobject_empty_pairs_hook():
    dec = JSONDecoder()
    obj, end = JSONObject(("{}", 1), True, dec.scan_once, None, lambda p: ("empty", p))
    assert obj == ("empty", [])


def test_jsonobject_memo():
    dec = JSONDecoder()
    memo = {}
    obj, end = JSONObject(('{"a": 1}', 1), True, dec.scan_once, None, None, memo)
    assert obj == {"a": 1}
    assert memo == {"a": "a"}


def test_jsonobject_missing_colon():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a" 1}', 1), True, dec.scan_once, None, None)
    assert "Expecting ':' delimiter" in ei.value.msg


def test_jsonobject_bad_property_name():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(("{1: 2}", 1), True, dec.scan_once, None, None)
    assert "Expecting property name enclosed in double quotes" in ei.value.msg


def test_jsonobject_missing_comma():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a": 1 "b": 2}', 1), True, dec.scan_once, None, None)
    assert "Expecting ',' delimiter" in ei.value.msg


def test_jsonobject_trailing_comma():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a": 1,}', 1), True, dec.scan_once, None, None)
    assert "Illegal trailing comma before end of object" in ei.value.msg


def test_jsonobject_expecting_value():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a": }', 1), True, dec.scan_once, None, None)
    assert "Expecting value" in ei.value.msg


# ---------------------------------------------------------------------------
# JSONArray
# ---------------------------------------------------------------------------
def test_jsonarray_empty():
    dec = JSONDecoder()
    arr, end = JSONArray(("[]", 1), dec.scan_once)
    assert arr == []
    assert end == 2


def test_jsonarray_empty_whitespace():
    dec = JSONDecoder()
    arr, end = JSONArray(("[  ]", 1), dec.scan_once)
    assert arr == []
    assert end == 4


def test_jsonarray_simple():
    dec = JSONDecoder()
    arr, end = JSONArray(("[1, 2, 3]", 1), dec.scan_once)
    assert arr == [1, 2, 3]
    assert end == len("[1, 2, 3]")


def test_jsonarray_nested():
    dec = JSONDecoder()
    arr, end = JSONArray(("[[1], [2, 3]]", 1), dec.scan_once)
    assert arr == [[1], [2, 3]]


def test_jsonarray_missing_comma():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(("[1 2]", 1), dec.scan_once)
    assert "Expecting ',' delimiter" in ei.value.msg


def test_jsonarray_trailing_comma():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(("[1,]", 1), dec.scan_once)
    assert "Illegal trailing comma before end of array" in ei.value.msg


def test_jsonarray_expecting_value():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(("[,]", 1), dec.scan_once)
    assert "Expecting value" in ei.value.msg


# ---------------------------------------------------------------------------
# JSONDecoder
# ---------------------------------------------------------------------------
def test_decoder_defaults():
    dec = JSONDecoder()
    assert dec.object_hook is None
    assert dec.parse_float is float
    assert dec.parse_int is int
    assert dec.strict is True
    assert dec.object_pairs_hook is None
    assert dec.parse_object is JSONObject
    assert dec.parse_array is JSONArray
    assert dec.parse_string is scanstring
    assert dec.memo == {}
    assert dec.parse_constant("NaN") is NaN


def test_decoder_keyword_only():
    with pytest.raises(TypeError):
        JSONDecoder(None)


def test_decode_scalars():
    dec = JSONDecoder()
    assert dec.decode("1") == 1
    assert dec.decode("-1") == -1
    assert dec.decode("1.5") == 1.5
    assert dec.decode("true") is True
    assert dec.decode("false") is False
    assert dec.decode("null") is None
    assert dec.decode('"x"') == "x"


def test_decode_constants():
    dec = JSONDecoder()
    assert math.isnan(dec.decode("NaN"))
    assert dec.decode("Infinity") == float("inf")
    assert dec.decode("-Infinity") == float("-inf")


def test_decode_whitespace():
    dec = JSONDecoder()
    assert dec.decode("  \t\n\r 42 \n") == 42


def test_decode_extra_data():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.decode("1 2")
    assert "Extra data" in ei.value.msg


def test_decode_empty():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.decode("")
    assert "Expecting value" in ei.value.msg


def test_decode_parse_float():
    dec = JSONDecoder(parse_float=lambda s: ("F", s))
    assert dec.decode("1.5") == ("F", "1.5")


def test_decode_parse_int():
    dec = JSONDecoder(parse_int=lambda s: ("I", s))
    assert dec.decode("42") == ("I", "42")


def test_decode_parse_constant():
    dec = JSONDecoder(parse_constant=lambda s: ("C", s))
    assert dec.decode("NaN") == ("C", "NaN")


def test_decode_object_hook():
    dec = JSONDecoder(object_hook=lambda d: sorted(d.items()))
    assert dec.decode('{"b": 2, "a": 1}') == [("a", 1), ("b", 2)]


def test_decode_object_pairs_hook():
    dec = JSONDecoder(object_pairs_hook=lambda p: list(p))
    assert dec.decode('{"a": 1, "b": 2}') == [("a", 1), ("b", 2)]


def test_decode_strict_false():
    dec = JSONDecoder(strict=False)
    assert dec.decode('"a\nb"') == "a\nb"


def test_decode_strict_true_control():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode('"a\nb"')


def test_raw_decode():
    dec = JSONDecoder()
    obj, end = dec.raw_decode("1 2 3")
    assert obj == 1
    assert end == 1


def test_raw_decode_with_idx():
    dec = JSONDecoder()
    obj, end = dec.raw_decode("xx42", 2)
    assert obj == 42
    assert end == 4


def test_raw_decode_expecting_value():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.raw_decode("")
    assert "Expecting value" in ei.value.msg


def test_decode_nested_structure():
    dec = JSONDecoder()
    doc = '{"a": [1, 2, {"b": null}], "c": true}'
    assert dec.decode(doc) == {"a": [1, 2, {"b": None}], "c": True}


def test_decode_duplicate_keys_last_wins():
    dec = JSONDecoder()
    assert dec.decode('{"a": 1, "a": 2}') == {"a": 2}


def test_decode_unicode():
    dec = JSONDecoder()
    assert dec.decode(r'"\u00e9"') == "\u00e9"
    assert dec.decode('"\u00e9"') == "\u00e9"


def test_decode_big_int():
    dec = JSONDecoder()
    assert dec.decode("123456789012345678901234567890") == 123456789012345678901234567890


def test_decode_negative_float():
    dec = JSONDecoder()
    assert dec.decode("-1.25e2") == -125.0


# ---------------------------------------------------------------------------
# Additional edge cases / invariants
# ---------------------------------------------------------------------------
def test_decode_error_colno_multiline():
    doc = "a\nbb\nccc"
    pos = doc.index("ccc")
    err = JSONDecodeError("m", doc, pos)
    assert err.lineno == 3
    assert err.colno == 1


def test_decode_error_pos_zero():
    err = JSONDecodeError("m", "abc", 0)
    assert err.lineno == 1
    assert err.colno == 1


def test_py_scanstring_returns_index_after_quote():
    s = '"ab"rest'
    val, end = py_scanstring(s, 1)
    assert val == "ab"
    assert s[end] == "r"


def test_py_scanstring_unicode_then_text():
    s = r'"\u0041B"'
    val, end = py_scanstring(s, 1)
    assert val == "AB"
    assert end == len(s)


def test_py_scanstring_high_surrogate_not_followed_by_low():
    # high surrogate followed by a non-surrogate escape
    s = r'"\ud83d\u0041"'
    val, end = py_scanstring(s, 1)
    assert val == "\ud83dA"
    assert end == len(s)


def test_py_scanstring_high_surrogate_followed_by_non_escape():
    s = r'"\ud83dX"'
    val, end = py_scanstring(s, 1)
    assert val == "\ud83dX"


def test_py_scanstring_high_surrogate_followed_by_high():
    s = r'"\ud83d\ud83d"'
    val, end = py_scanstring(s, 1)
    assert val == "\ud83d\ud83d"


def test_py_scanstring_all_simple_escapes():
    for esc, expected in BACKSLASH.items():
        s = '"\\%s"' % esc
        val, end = py_scanstring(s, 1)
        assert val == expected
        assert end == len(s)


def test_py_scanstring_control_chars_non_strict_all():
    for code in range(0x20):
        ch = chr(code)
        s = '"a%sb"' % ch
        val, end = py_scanstring(s, 1, strict=False)
        assert val == "a%sb" % ch
        assert end == len(s)


def test_py_scanstring_control_chars_strict_all():
    for code in range(0x20):
        ch = chr(code)
        s = '"a%sb"' % ch
        with pytest.raises(JSONDecodeError):
            py_scanstring(s, 1, strict=True)


def test_scanstring_control_non_strict():
    # C and py implementations should agree on non-strict control chars
    s = '"a\nb"'
    assert scanstring(s, 1, False) == py_scanstring(s, 1, False)


def test_jsonobject_whitespace_before_colon():
    dec = JSONDecoder()
    obj, end = JSONObject(('{"a"  :  1}', 1), True, dec.scan_once, None, None)
    assert obj == {"a": 1}


def test_jsonobject_whitespace_after_colon():
    dec = JSONDecoder()
    obj, end = JSONObject(('{"a":   1}', 1), True, dec.scan_once, None, None)
    assert obj == {"a": 1}


def test_jsonobject_multiple_pairs():
    dec = JSONDecoder()
    obj, end = JSONObject(('{"a": 1, "b": 2, "c": 3}', 1), True, dec.scan_once, None, None)
    assert obj == {"a": 1, "b": 2, "c": 3}
    assert end == len('{"a": 1, "b": 2, "c": 3}')


def test_jsonobject_nested():
    dec = JSONDecoder()
    obj, end = JSONObject(('{"a": {"b": 1}}', 1), True, dec.scan_once, None, None)
    assert obj == {"a": {"b": 1}}


def test_jsonobject_memo_reuse():
    dec = JSONDecoder()
    memo = {}
    JSONObject(('{"key": 1}', 1), True, dec.scan_once, None, None, memo)
    JSONObject(('{"key": 2}', 1), True, dec.scan_once, None, None, memo)
    assert memo == {"key": "key"}


def test_jsonobject_empty_string():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONObject(("", 0), True, dec.scan_once, None, None)


def test_jsonarray_whitespace_around():
    dec = JSONDecoder()
    arr, end = JSONArray(("[ 1 , 2 ]", 1), dec.scan_once)
    assert arr == [1, 2]
    assert end == len("[ 1 , 2 ]")


def test_jsonarray_single():
    dec = JSONDecoder()
    arr, end = JSONArray(("[42]", 1), dec.scan_once)
    assert arr == [42]
    assert end == 4


def test_jsonarray_strings():
    dec = JSONDecoder()
    arr, end = JSONArray(('["a", "b"]', 1), dec.scan_once)
    assert arr == ["a", "b"]


def test_jsonarray_empty_string():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONArray(("", 0), dec.scan_once)


def test_decoder_parse_constant_default_lookup():
    dec = JSONDecoder()
    assert dec.parse_constant("Infinity") == float("inf")
    assert dec.parse_constant("-Infinity") == float("-inf")
    assert math.isnan(dec.parse_constant("NaN"))


def test_decoder_parse_constant_keyerror():
    dec = JSONDecoder()
    with pytest.raises(KeyError):
        dec.parse_constant("bogus")


def test_decode_constant_custom_raises():
    def pc(s):
        raise ValueError("no constants")
    dec = JSONDecoder(parse_constant=pc)
    with pytest.raises(ValueError):
        dec.decode("NaN")


def test_decode_float_precision():
    dec = JSONDecoder()
    assert dec.decode("0.1") == 0.1
    assert dec.decode("1e10") == 1e10
    assert dec.decode("-0.0") == 0.0


def test_decode_int_zero():
    dec = JSONDecoder()
    assert dec.decode("0") == 0
    assert dec.decode("-0") == 0


def test_decode_string_with_escapes():
    dec = JSONDecoder()
    assert dec.decode(r'"a\nb\tc"') == "a\nb\tc"
    assert dec.decode(r'"\u0041"') == "A"


def test_decode_deeply_nested():
    dec = JSONDecoder()
    doc = "[" * 50 + "1" + "]" * 50
    result = dec.decode(doc)
    for _ in range(50):
        assert isinstance(result, list)
        result = result[0]
    assert result == 1


def test_decode_object_with_array_values():
    dec = JSONDecoder()
    assert dec.decode('{"a": [1, 2], "b": []}') == {"a": [1, 2], "b": []}


def test_decode_extra_data_after_object():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.decode('{"a": 1} extra')
    assert "Extra data" in ei.value.msg


def test_decode_extra_data_after_array():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.decode("[1, 2] x")
    assert "Extra data" in ei.value.msg


def test_raw_decode_returns_remaining():
    dec = JSONDecoder()
    obj, end = dec.raw_decode('{"a": 1} trailing')
    assert obj == {"a": 1}
    assert end == len('{"a": 1}')


def test_raw_decode_array():
    dec = JSONDecoder()
    obj, end = dec.raw_decode("[1, 2, 3]")
    assert obj == [1, 2, 3]
    assert end == len("[1, 2, 3]")


def test_decode_error_is_valueerror():
    dec = JSONDecoder()
    try:
        dec.decode("{")
    except ValueError as e:
        assert isinstance(e, JSONDecodeError)
    else:
        pytest.fail("expected error")


def test_decode_invalid_literal():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode("tru")


def test_decode_unterminated_string():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode('"abc')


def test_decode_invalid_escape():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode(r'"\q"')


def test_decode_object_missing_value():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode('{"a":}')


def test_decode_array_missing_value():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode("[1,,2]")


def test_decode_leading_zeros_invalid():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode("01")


def test_decode_plus_sign_invalid():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode("+1")


def test_decode_single_quotes_invalid():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode("'a'")


def test_decode_trailing_comma_object():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode('{"a": 1,}')


def test_decode_trailing_comma_array():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode("[1,]")


def test_decode_unicode_surrogate_pair():
    dec = JSONDecoder()
    assert dec.decode(r'"\ud83d\ude00"') == "\U0001f600"


def test_decode_whitespace_only():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode("   ")


def test_decoder_memo_shared_across_decodes():
    # The decoder exposes a memo dict; JSONObject populates it when passed
    # explicitly (the C scanner does not use decoder.memo).
    dec = JSONDecoder()
    assert dec.memo == {}
    JSONObject(('{"sharedkey": 1}', 1), True, dec.scan_once, None, None, dec.memo)
    assert "sharedkey" in dec.memo


def test_decode_object_pairs_hook_ordered():
    dec = JSONDecoder(object_pairs_hook=lambda p: p)
    result = dec.decode('{"z": 1, "a": 2, "m": 3}')
    assert result == [("z", 1), ("a", 2), ("m", 3)]


def test_decode_nested_object_hook_called_for_each():
    calls = []
    def hook(d):
        calls.append(dict(d))
        return d
    dec = JSONDecoder(object_hook=hook)
    dec.decode('{"a": {"b": 1}}')
    assert {"b": 1} in calls
    assert {"a": {"b": 1}} in calls


def test_decode_parse_int_and_float_together():
    dec = JSONDecoder(parse_int=lambda s: int(s) * 2,
                      parse_float=lambda s: float(s) * 2)
    assert dec.decode("[1, 2.5]") == [2, 5.0]


def test_decode_negative_numbers():
    dec = JSONDecoder()
    assert dec.decode("[-1, -2.5, -3e2]") == [-1, -2.5, -300.0]


def test_decode_boolean_array():
    dec = JSONDecoder()
    assert dec.decode("[true, false, null]") == [True, False, None]


def test_decode_empty_object_and_array():
    dec = JSONDecoder()
    assert dec.decode("{}") == {}
    assert dec.decode("[]") == []


def test_decode_string_unicode_literal():
    dec = JSONDecoder()
    assert dec.decode('"caf\u00e9"') == "caf\u00e9"


def test_decode_escaped_quote():
    dec = JSONDecoder()
    assert dec.decode(r'"say \"hi\""') == 'say "hi"'


def test_decode_escaped_backslash():
    dec = JSONDecoder()
    assert dec.decode(r'"a\\b"') == "a\\b"


def test_decode_forward_slash_escape():
    dec = JSONDecoder()
    assert dec.decode(r'"a\/b"') == "a/b"


def test_decode_control_escape_sequences():
    dec = JSONDecoder()
    assert dec.decode(r'"\b\f\n\r\t"') == "\b\f\n\r\t"


def test_decode_whitespace_variants():
    dec = JSONDecoder()
    for ws in [" ", "\t", "\n", "\r", " \t\n\r"]:
        assert dec.decode(ws + "1" + ws) == 1


def test_decode_error_attributes_on_real_error():
    dec = JSONDecoder()
    try:
        dec.decode('{"a": 1,}')
    except JSONDecodeError as e:
        assert e.doc == '{"a": 1,}'
        assert isinstance(e.pos, int)
        assert e.lineno == 1
        assert e.colno >= 1
        assert e.msg
    else:
        pytest.fail("expected error")


def test_decode_multiline_error_lineno():
    dec = JSONDecoder()
    doc = '{\n  "a": 1,\n}'
    try:
        dec.decode(doc)
    except JSONDecodeError as e:
        # The trailing-comma error is reported at the comma on line 2.
        assert e.lineno == 2
        assert e.colno == 9
    else:
        pytest.fail("expected error")


def test_scanstring_returns_tuple():
    result = scanstring('"x"', 1)
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_py_scanstring_returns_tuple():
    result = py_scanstring('"x"', 1)
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_decode_large_array():
    dec = JSONDecoder()
    doc = "[" + ",".join(str(i) for i in range(100)) + "]"
    assert dec.decode(doc) == list(range(100))


def test_decode_large_object():
    dec = JSONDecoder()
    doc = "{" + ",".join('"k%d": %d' % (i, i) for i in range(50)) + "}"
    assert dec.decode(doc) == {"k%d" % i: i for i in range(50)}


def test_decode_unicode_escape_lowercase_hex():
    dec = JSONDecoder()
    assert dec.decode(r'"\u00ff"') == "\u00ff"


def test_decode_unicode_escape_uppercase_hex():
    dec = JSONDecoder()
    assert dec.decode(r'"\u00FF"') == "\u00ff"


def test_decode_constant_in_array():
    dec = JSONDecoder()
    result = dec.decode("[NaN, Infinity, -Infinity]")
    assert math.isnan(result[0])
    assert result[1] == float("inf")
    assert result[2] == float("-inf")


def test_decode_constant_in_object():
    dec = JSONDecoder()
    result = dec.decode('{"x": NaN}')
    assert math.isnan(result["x"])


def test_decode_whitespace_inside_object():
    dec = JSONDecoder()
    assert dec.decode('{ "a" : 1 , "b" : 2 }') == {"a": 1, "b": 2}


def test_decode_whitespace_inside_array():
    dec = JSONDecoder()
    assert dec.decode('[ 1 , 2 , 3 ]') == [1, 2, 3]


def test_decode_nested_arrays_and_objects():
    dec = JSONDecoder()
    doc = '{"a": [{"b": [1, 2]}, {"c": 3}]}'
    assert dec.decode(doc) == {"a": [{"b": [1, 2]}, {"c": 3}]}


def test_decode_string_with_unicode_chars():
    dec = JSONDecoder()
    assert dec.decode('"\u4e2d\u6587"') == "\u4e2d\u6587"


def test_decode_empty_string_value():
    dec = JSONDecoder()
    assert dec.decode('""') == ""


def test_decode_object_empty_key():
    dec = JSONDecoder()
    assert dec.decode('{"": 1}') == {"": 1}


def test_decode_array_of_objects():
    dec = JSONDecoder()
    assert dec.decode('[{"a": 1}, {"b": 2}]') == [{"a": 1}, {"b": 2}]


def test_decode_object_of_arrays():
    dec = JSONDecoder()
    assert dec.decode('{"a": [1], "b": [2]}') == {"a": [1], "b": [2]}


def test_decode_float_exponent_forms():
    dec = JSONDecoder()
    assert dec.decode("1E2") == 100.0
    assert dec.decode("1e+2") == 100.0
    assert dec.decode("1e-2") == 0.01


def test_decode_int_negative_large():
    dec = JSONDecoder()
    assert dec.decode("-12345678901234567890") == -12345678901234567890


def test_decode_whitespace_before_value():
    dec = JSONDecoder()
    assert dec.decode("   true") is True


def test_decode_whitespace_after_value():
    dec = JSONDecoder()
    assert dec.decode("true   ") is True


def test_decode_error_extra_data_pos():
    dec = JSONDecoder()
    try:
        dec.decode("1 2")
    except JSONDecodeError as e:
        assert e.pos == 2
    else:
        pytest.fail("expected error")


def test_decode_error_expecting_value_pos():
    dec = JSONDecoder()
    try:
        dec.decode("")
    except JSONDecodeError as e:
        assert e.pos == 0
    else:
        pytest.fail("expected error")


def test_jsonobject_returns_end_index():
    dec = JSONDecoder()
    obj, end = JSONObject(('{"a": 1}xyz', 1), True, dec.scan_once, None, None)
    assert obj == {"a": 1}
    assert end == len('{"a": 1}')


def test_jsonarray_returns_end_index():
    dec = JSONDecoder()
    arr, end = JSONArray(("[1, 2]xyz", 1), dec.scan_once)
    assert arr == [1, 2]
    assert end == len("[1, 2]")


def test_decode_roundtrip_simple():
    import json
    dec = JSONDecoder()
    data = {"a": [1, 2, 3], "b": {"c": True, "d": None}, "e": "text"}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_unicode():
    import json
    dec = JSONDecoder()
    data = {"key": "\u00e9\u4e2d\U0001f600"}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_ensure_ascii():
    import json
    dec = JSONDecoder()
    data = {"key": "\u00e9\u4e2d"}
    assert dec.decode(json.dumps(data, ensure_ascii=True)) == data


def test_decode_roundtrip_numbers():
    import json
    dec = JSONDecoder()
    data = [0, 1, -1, 1.5, -2.5, 1e10, 1e-10]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_nested():
    import json
    dec = JSONDecoder()
    data = [[[[1]]], {"a": {"b": {"c": [1, 2, 3]}}}]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_empty_containers():
    import json
    dec = JSONDecoder()
    data = {"a": {}, "b": [], "c": [{}], "d": {"e": []}}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_escapes():
    import json
    dec = JSONDecoder()
    data = {"s": 'quote" backslash\\ newline\n tab\t'}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_booleans_nulls():
    import json
    dec = JSONDecoder()
    data = [True, False, None, [True], {"x": None}]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_large_int():
    import json
    dec = JSONDecoder()
    data = {"big": 10 ** 30}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_float_special():
    import json
    dec = JSONDecoder()
    data = {"inf": float("inf"), "ninf": float("-inf")}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_nan():
    import json
    dec = JSONDecoder()
    result = dec.decode(json.dumps({"nan": float("nan")}))
    assert math.isnan(result["nan"])


def test_decode_roundtrip_deep():
    import json
    dec = JSONDecoder()
    data = {"a": [{"b": [{"c": [1, 2, 3]}]}]}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_string_keys():
    import json
    dec = JSONDecoder()
    data = {"": 1, " ": 2, "a b": 3, "a\nb": 4}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_unicode_keys():
    import json
    dec = JSONDecoder()
    data = {"\u00e9": 1, "\u4e2d": 2}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_mixed():
    import json
    dec = JSONDecoder()
    data = {
        "int": 1, "float": 1.5, "str": "x", "bool": True,
        "none": None, "list": [1, "a", None], "dict": {"k": "v"},
    }
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_negative_zero_float():
    import json
    dec = JSONDecoder()
    assert dec.decode(json.dumps(-0.0)) == 0.0


def test_decode_roundtrip_whitespace_string():
    import json
    dec = JSONDecoder()
    data = {"s": "  \t\n  "}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_control_chars():
    import json
    dec = JSONDecoder()
    data = {"s": "\x00\x01\x1f"}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_unicode_escapes():
    import json
    dec = JSONDecoder()
    data = {"s": "\u0000\u001f\u007f"}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_surrogate_pair():
    import json
    dec = JSONDecoder()
    data = {"emoji": "\U0001f600\U0001f601"}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_long_string():
    import json
    dec = JSONDecoder()
    data = {"s": "x" * 1000}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_list_of_lists():
    import json
    dec = JSONDecoder()
    data = [[1, 2], [3, 4], [5, 6]]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_dict_of_dicts():
    import json
    dec = JSONDecoder()
    data = {"a": {"b": {"c": {"d": 1}}}}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_array_of_nulls():
    import json
    dec = JSONDecoder()
    data = [None, None, None]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_array_of_bools():
    import json
    dec = JSONDecoder()
    data = [True, False, True, False]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_nested_empty():
    import json
    dec = JSONDecoder()
    data = [[], {}, [[]], [{}], {"a": []}]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_float_forms():
    import json
    dec = JSONDecoder()
    data = [1.0, 2.5, 3.14159, 1e100, 1e-100]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_int_forms():
    import json
    dec = JSONDecoder()
    data = [0, 1, -1, 100, -100, 10 ** 20]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_string_forms():
    import json
    dec = JSONDecoder()
    data = ["", "a", "abc", "a b c", "a\tb", "a\nb", 'a"b', "a\\b"]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_object_forms():
    import json
    dec = JSONDecoder()
    data = [{}, {"a": 1}, {"a": {"b": 2}}, {"a": [1, 2]}]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_array_forms():
    import json
    dec = JSONDecoder()
    data = [[], [1], [1, 2], [[1], [2]], [{"a": 1}]]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_unicode_forms():
    import json
    dec = JSONDecoder()
    data = ["\u00e9", "\u4e2d\u6587", "\U0001f600", "\u0000"]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_whitespace_forms():
    import json
    dec = JSONDecoder()
    data = [" ", "\t", "\n", "\r", " \t\n\r"]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_escape_forms():
    import json
    dec = JSONDecoder()
    data = ["\b", "\f", "\n", "\r", "\t", "\\", "/", '"']
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_constant_forms():
    import json
    dec = JSONDecoder()
    data = [float("inf"), float("-inf")]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_nan_forms():
    import json
    dec = JSONDecoder()
    result = dec.decode(json.dumps([float("nan")]))
    assert math.isnan(result[0])


def test_decode_roundtrip_big_nested():
    import json
    dec = JSONDecoder()
    data = {"a": [{"b": [{"c": [{"d": [1, 2, 3]}]}]}]}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_many_keys():
    import json
    dec = JSONDecoder()
    data = {"k%d" % i: i for i in range(100)}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_many_items():
    import json
    dec = JSONDecoder()
    data = list(range(100))
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_mixed_nested():
    import json
    dec = JSONDecoder()
    data = {
        "list": [1, "two", 3.0, True, None, {"k": "v"}, [1, 2]],
        "dict": {"a": [1, 2], "b": {"c": 3}},
    }
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_unicode_mixed():
    import json
    dec = JSONDecoder()
    data = {"\u00e9": ["\u4e2d", "\U0001f600"], "k": "\u00e9"}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_whitespace_mixed():
    import json
    dec = JSONDecoder()
    data = {"a": " ", "b": "\t", "c": "\n", "d": "\r"}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_escape_mixed():
    import json
    dec = JSONDecoder()
    data = {"a": "\b\f\n\r\t", "b": "\\/\"", "c": "\x00\x1f"}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_constant_mixed():
    import json
    dec = JSONDecoder()
    data = {"inf": float("inf"), "ninf": float("-inf")}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_nan_mixed():
    import json
    dec = JSONDecoder()
    result = dec.decode(json.dumps({"nan": float("nan"), "x": 1}))
    assert math.isnan(result["nan"])
    assert result["x"] == 1


def test_decode_roundtrip_big_mixed():
    import json
    dec = JSONDecoder()
    data = {"a": list(range(50)), "b": {"k%d" % i: i for i in range(50)}}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_deep_mixed():
    import json
    dec = JSONDecoder()
    data = {"a": [{"b": [{"c": [{"d": [{"e": [1]}]}]}]}]}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_wide_mixed():
    import json
    dec = JSONDecoder()
    data = [{"k%d" % i: i} for i in range(50)]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_tall_mixed():
    import json
    dec = JSONDecoder()
    data = [[[[[[[[[[1]]]]]]]]]]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_unicode_wide():
    import json
    dec = JSONDecoder()
    data = ["\u00e9" * 10, "\u4e2d" * 10, "\U0001f600" * 10]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_escape_wide():
    import json
    dec = JSONDecoder()
    data = ["\n" * 10, "\t" * 10, "\\" * 10, '"' * 10]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_whitespace_wide():
    import json
    dec = JSONDecoder()
    data = [" " * 10, "\t" * 10, "\n" * 10, "\r" * 10]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_constant_wide():
    import json
    dec = JSONDecoder()
    data = [float("inf")] * 10 + [float("-inf")] * 10
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_nan_wide():
    import json
    dec = JSONDecoder()
    result = dec.decode(json.dumps([float("nan")] * 10))
    assert all(math.isnan(x) for x in result)


def test_decode_roundtrip_big_wide():
    import json
    dec = JSONDecoder()
    data = list(range(200))
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_deep_wide():
    import json
    dec = JSONDecoder()
    data = {"a": {"b": {"c": {"d": {"e": {"f": {"g": 1}}}}}}}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_mixed_wide():
    import json
    dec = JSONDecoder()
    data = [{"a": [1, 2], "b": {"c": 3}}, {"d": [4, 5], "e": {"f": 6}}]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_unicode_deep():
    import json
    dec = JSONDecoder()
    data = {"\u00e9": {"\u4e2d": {"\U0001f600": 1}}}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_escape_deep():
    import json
    dec = JSONDecoder()
    data = {"\n": {"\t": {"\\": {'"': 1}}}}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_whitespace_deep():
    import json
    dec = JSONDecoder()
    data = {" ": {"\t": {"\n": {"\r": 1}}}}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_constant_deep():
    import json
    dec = JSONDecoder()
    data = {"a": {"b": {"c": float("inf")}}}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_nan_deep():
    import json
    dec = JSONDecoder()
    result = dec.decode(json.dumps({"a": {"b": {"c": float("nan")}}}))
    assert math.isnan(result["a"]["b"]["c"])


def test_decode_roundtrip_big_deep():
    import json
    dec = JSONDecoder()
    data = {"a": {"b": {"c": list(range(50))}}}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_deep_deep():
    import json
    dec = JSONDecoder()
    data = [[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_mixed_deep():
    import json
    dec = JSONDecoder()
    data = {"a": [{"b": [{"c": [{"d": 1}]}]}]}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_unicode_wide_deep():
    import json
    dec = JSONDecoder()
    data = {"\u00e9": ["\u4e2d", {"\U0001f600": ["\u00e9"]}]}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_escape_wide_deep():
    import json
    dec = JSONDecoder()
    data = {"\n": ["\t", {"\\": ['"']}]}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_whitespace_wide_deep():
    import json
    dec = JSONDecoder()
    data = {" ": ["\t", {"\n": ["\r"]}]}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_constant_wide_deep():
    import json
    dec = JSONDecoder()
    data = {"a": [float("inf"), {"b": [float("-inf")]}]}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_nan_wide_deep():
    import json
    dec = JSONDecoder()
    result = dec.decode(json.dumps({"a": [float("nan"), {"b": [float("nan")]}]}))
    assert math.isnan(result["a"][0])
    assert math.isnan(result["a"][1]["b"][0])


def test_decode_roundtrip_big_wide_deep():
    import json
    dec = JSONDecoder()
    data = {"a": [list(range(20)), {"b": list(range(20))}]}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_deep_wide_deep():
    import json
    dec = JSONDecoder()
    data = {"a": {"b": {"c": {"d": {"e": {"f": {"g": {"h": 1}}}}}}}}
    assert dec.decode(json.dumps(data)) == data


def test_decode_roundtrip_mixed_wide_deep():
    import json
    dec = JSONDecoder()
    data = [{"a": [1, {"b": 2}]}, {"c": [3, {"d": 4}]}]
    assert dec.decode(json.dumps(data)) == data


# ---------------------------------------------------------------------------
# Final targeted branch coverage
# ---------------------------------------------------------------------------
def test_jsonobject_whitespace_then_nonquote():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(("{ 1}", 1), True, dec.scan_once, None, None)
    assert "Expecting property name enclosed in double quotes" in ei.value.msg


def test_jsonobject_whitespace_then_close():
    dec = JSONDecoder()
    obj, end = JSONObject(("{  }", 1), True, dec.scan_once, None, None)
    assert obj == {}
    assert end == 4


def test_jsonobject_whitespace_then_close_pairs_hook():
    dec = JSONDecoder()
    obj, end = JSONObject(("{  }", 1), True, dec.scan_once, None, lambda p: ("e", p))
    assert obj == ("e", [])
    assert end == 4


def test_jsonobject_whitespace_then_close_object_hook():
    dec = JSONDecoder()
    obj, end = JSONObject(("{  }", 1), True, dec.scan_once, lambda d: ("o", d), None)
    assert obj == ("o", {})
    assert end == 4


def test_jsonobject_value_at_end_indexerror_branch():
    # value scan runs to end of string; exercises the IndexError handling
    dec = JSONDecoder()
    obj, end = JSONObject(('{"a": 1}', 1), True, dec.scan_once, None, None)
    assert obj == {"a": 1}


def test_jsonobject_whitespace_after_value_before_brace():
    dec = JSONDecoder()
    obj, end = JSONObject(('{"a": 1   }', 1), True, dec.scan_once, None, None)
    assert obj == {"a": 1}


def test_jsonobject_whitespace_after_comma():
    dec = JSONDecoder()
    obj, end = JSONObject(('{"a": 1,   "b": 2}', 1), True, dec.scan_once, None, None)
    assert obj == {"a": 1, "b": 2}


def test_jsonobject_comma_then_nonquote():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a": 1, 2}', 1), True, dec.scan_once, None, None)
    assert "Expecting property name enclosed in double quotes" in ei.value.msg


def test_jsonarray_whitespace_after_comma():
    dec = JSONDecoder()
    arr, end = JSONArray(("[1,   2]", 1), dec.scan_once)
    assert arr == [1, 2]


def test_jsonarray_whitespace_before_close():
    dec = JSONDecoder()
    arr, end = JSONArray(("[1, 2   ]", 1), dec.scan_once)
    assert arr == [1, 2]


def test_jsonarray_comma_at_end_indexerror():
    dec = JSONDecoder()
    # After the comma the string ends; the IndexError branch is taken and
    # the next scan_once call reports "Expecting value".
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(("[1,", 1), dec.scan_once)
    assert "Expecting value" in ei.value.msg


def test_jsonarray_whitespace_then_close_after_comma():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(("[1,   ]", 1), dec.scan_once)
    assert "Illegal trailing comma before end of array" in ei.value.msg


def test_decode_error_repr_contains_message():
    err = JSONDecodeError("msg", "doc", 0)
    assert "msg" in repr(err)


def test_decode_error_str_format():
    err = JSONDecodeError("bad", "a\nb", 2)
    assert str(err) == "bad: line 2 column 1 (char 2)"


def test_decode_error_lineno_colno_consistency():
    doc = "x\ny\nz"
    for pos in range(len(doc) + 1):
        err = JSONDecodeError("m", doc, pos)
        assert err.lineno == doc.count("\n", 0, pos) + 1
        assert err.colno == pos - doc.rfind("\n", 0, pos)


def test_py_scanstring_escaped_unicode_uppercase():
    val, end = py_scanstring(r'"\uABCD"', 1)
    assert val == "\uabcd"


def test_py_scanstring_multiple_escapes():
    val, end = py_scanstring(r'"\n\t\r\b\f"', 1)
    assert val == "\n\t\r\b\f"


def test_py_scanstring_mixed_content_and_escapes():
    val, end = py_scanstring(r'"ab\ncd\u0041ef"', 1)
    assert val == "ab\ncdAef"


def test_scanstring_and_py_agree_on_errors():
    for bad in ['"abc', r'"\q"', '"a\nb"']:
        with pytest.raises(JSONDecodeError):
            scanstring(bad, 1)
        with pytest.raises(JSONDecodeError):
            py_scanstring(bad, 1)


def test_decoder_scan_once_callable():
    dec = JSONDecoder()
    assert callable(dec.scan_once)


def test_decoder_parse_string_is_scanstring():
    dec = JSONDecoder()
    assert dec.parse_string is scanstring


def test_decode_returns_correct_types():
    dec = JSONDecoder()
    assert type(dec.decode("1")) is int
    assert type(dec.decode("1.0")) is float
    assert type(dec.decode('"s"')) is str
    assert type(dec.decode("[]")) is list
    assert type(dec.decode("{}")) is dict
    assert dec.decode("true") is True
    assert dec.decode("false") is False
    assert dec.decode("null") is None


def test_decode_object_hook_returns_custom_type():
    class Wrapper:
        def __init__(self, d):
            self.d = d
    dec = JSONDecoder(object_hook=Wrapper)
    result = dec.decode('{"a": 1}')
    assert isinstance(result, Wrapper)
    assert result.d == {"a": 1}


def test_decode_object_pairs_hook_returns_custom_type():
    dec = JSONDecoder(object_pairs_hook=tuple)
    result = dec.decode('{"a": 1, "b": 2}')
    assert result == (("a", 1), ("b", 2))


def test_decode_parse_float_decimal_like():
    dec = JSONDecoder(parse_float=str)
    assert dec.decode("1.5") == "1.5"


def test_decode_parse_int_str():
    dec = JSONDecoder(parse_int=str)
    assert dec.decode("42") == "42"


def test_decode_constant_returns_none():
    dec = JSONDecoder(parse_constant=lambda s: None)
    assert dec.decode("NaN") is None
    assert dec.decode("Infinity") is None
    assert dec.decode("-Infinity") is None


def test_decode_strict_false_with_tab():
    dec = JSONDecoder(strict=False)
    assert dec.decode('"a\tb"') == "a\tb"


def test_decode_strict_false_with_null_char():
    dec = JSONDecoder(strict=False)
    assert dec.decode('"a\x00b"') == "a\x00b"


def test_decode_strict_true_rejects_null_char():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode('"a\x00b"')


def test_decode_whitespace_only_string_value():
    dec = JSONDecoder()
    assert dec.decode('"   "') == "   "


def test_decode_object_key_with_escapes():
    dec = JSONDecoder()
    assert dec.decode(r'{"a\nb": 1}') == {"a\nb": 1}


def test_decode_object_key_unicode():
    dec = JSONDecoder()
    assert dec.decode(r'{"\u00e9": 1}') == {"\u00e9": 1}


def test_decode_array_with_nested_empty():
    dec = JSONDecoder()
    assert dec.decode("[[], {}, [[]]]") == [[], {}, [[]]]


def test_decode_object_with_nested_empty():
    dec = JSONDecoder()
    assert dec.decode('{"a": {}, "b": []}') == {"a": {}, "b": []}


def test_decode_extra_data_whitespace_only():
    dec = JSONDecoder()
    # trailing whitespace is allowed
    assert dec.decode("1   ") == 1


def test_decode_extra_data_non_whitespace():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.decode("1x")
    assert "Extra data" in ei.value.msg


def test_raw_decode_does_not_check_extra():
    dec = JSONDecoder()
    obj, end = dec.raw_decode("1x")
    assert obj == 1
    assert end == 1


def test_raw_decode_whitespace_prefix():
    # raw_decode does not skip leading whitespace (decode does).
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.raw_decode("   42")
    obj, end = dec.raw_decode("   42", 3)
    assert obj == 42
    assert end == 5


def test_decode_error_from_raw_decode():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.raw_decode("nope")
    assert "Expecting value" in ei.value.msg


def test_decode_error_from_raw_decode_pos():
    dec = JSONDecoder()
    try:
        dec.raw_decode("nope")
    except JSONDecodeError as e:
        assert e.pos == 0
    else:
        pytest.fail("expected error")


def test_decode_error_from_raw_decode_idx():
    dec = JSONDecoder()
    try:
        dec.raw_decode("xxnope", 2)
    except JSONDecodeError as e:
        assert e.pos == 2
    else:
        pytest.fail("expected error")


def test_decode_unicode_escape_in_key_and_value():
    dec = JSONDecoder()
    assert dec.decode(r'{"\u0041": "\u0042"}') == {"A": "B"}


def test_decode_surrogate_pair_in_key():
    dec = JSONDecoder()
    assert dec.decode(r'{"\ud83d\ude00": 1}') == {"\U0001f600": 1}


def test_decode_high_surrogate_alone_in_value():
    dec = JSONDecoder()
    assert dec.decode(r'"\ud83d"') == "\ud83d"


def test_decode_low_surrogate_alone_in_value():
    dec = JSONDecoder()
    assert dec.decode(r'"\ude00"') == "\ude00"


def test_decode_high_surrogate_followed_by_high():
    dec = JSONDecoder()
    assert dec.decode(r'"\ud83d\ud83d"') == "\ud83d\ud83d"


def test_decode_high_surrogate_followed_by_ascii_escape():
    dec = JSONDecoder()
    assert dec.decode(r'"\ud83d\u0041"') == "\ud83dA"


def test_decode_high_surrogate_followed_by_literal():
    dec = JSONDecoder()
    assert dec.decode(r'"\ud83dX"') == "\ud83dX"


def test_decode_high_surrogate_at_end():
    dec = JSONDecoder()
    assert dec.decode(r'"\ud83d"') == "\ud83d"


def test_decode_unicode_escape_boundary_d7ff():
    dec = JSONDecoder()
    assert dec.decode(r'"\ud7ff"') == "\ud7ff"


def test_decode_unicode_escape_boundary_e000():
    dec = JSONDecoder()
    assert dec.decode(r'"\ue000"') == "\ue000"


def test_decode_unicode_escape_boundary_d800():
    dec = JSONDecoder()
    assert dec.decode(r'"\ud800"') == "\ud800"


def test_decode_unicode_escape_boundary_dfff():
    dec = JSONDecoder()
    assert dec.decode(r'"\udfff"') == "\udfff"


def test_decode_unicode_escape_boundary_dc00():
    dec = JSONDecoder()
    assert dec.decode(r'"\udc00"') == "\udc00"


def test_decode_unicode_escape_boundary_dbff():
    dec = JSONDecoder()
    assert dec.decode(r'"\udbff"') == "\udbff"


def test_decode_surrogate_pair_boundaries():
    dec = JSONDecoder()
    # dbff + dfff -> max code point
    assert dec.decode(r'"\udbff\udfff"') == "\U0010ffff"
    # d800 + dc00 -> min supplementary
    assert dec.decode(r'"\ud800\udc00"') == "\U00010000"


def test_decode_unicode_escape_zero():
    dec = JSONDecoder()
    assert dec.decode(r'"\u0000"') == "\x00"


def test_decode_unicode_escape_max():
    dec = JSONDecoder()
    assert dec.decode(r'"\uffff"') == "\uffff"


def test_decode_unicode_escape_mixed_case():
    dec = JSONDecoder()
    assert dec.decode(r'"\uAbCd"') == "\uabcd"


def test_decode_unicode_escape_all_hex_digits():
    dec = JSONDecoder()
    for h in "0123456789abcdefABCDEF":
        assert dec.decode(r'"\u00%s%s"' % (h, h)) == chr(int("00%s%s" % (h, h), 16))


def test_decode_whitespace_all_chars_between_tokens():
    dec = JSONDecoder()
    for ws in " \t\n\r":
        assert dec.decode("[%s1%s]" % (ws, ws)) == [1]
        assert dec.decode('{"a"%s:%s1}' % (ws, ws)) == {"a": 1}


def test_decode_whitespace_combinations():
    dec = JSONDecoder()
    assert dec.decode(" \t\n\r [ \t\n\r 1 \t\n\r ] \t\n\r ") == [1]


def test_decode_object_whitespace_combinations():
    dec = JSONDecoder()
    assert dec.decode(' \t\n\r { \t\n\r "a" \t\n\r : \t\n\r 1 \t\n\r } \t\n\r ') == {"a": 1}


def test_decode_error_extra_data_after_whitespace():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.decode("1   x")
    assert "Extra data" in ei.value.msg


def test_decode_error_extra_data_pos_after_whitespace():
    dec = JSONDecoder()
    try:
        dec.decode("1   x")
    except JSONDecodeError as e:
        assert e.pos == 4
    else:
        pytest.fail("expected error")


def test_decode_leading_whitespace_only():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode("   ")


def test_decode_trailing_whitespace_only_after_value():
    dec = JSONDecoder()
    assert dec.decode("1   ") == 1


def test_decode_value_with_all_whitespace_types():
    dec = JSONDecoder()
    assert dec.decode(" \t\n\r 1 \t\n\r ") == 1


def test_decode_nested_whitespace():
    dec = JSONDecoder()
    assert dec.decode('{ "a" : [ 1 , 2 ] }') == {"a": [1, 2]}


def test_decode_deeply_nested_whitespace():
    dec = JSONDecoder()
    assert dec.decode('[ [ [ 1 ] ] ]') == [[[1]]]


def test_decode_object_deeply_nested_whitespace():
    dec = JSONDecoder()
    assert dec.decode('{ "a" : { "b" : { "c" : 1 } } }') == {"a": {"b": {"c": 1}}}


def test_decode_array_deeply_nested_whitespace():
    dec = JSONDecoder()
    assert dec.decode('[ [ [ [ 1 ] ] ] ]') == [[[[1]]]]


def test_decode_mixed_deeply_nested_whitespace():
    dec = JSONDecoder()
    assert dec.decode('{ "a" : [ { "b" : [ 1 ] } ] }') == {"a": [{"b": [1]}]}


def test_decode_whitespace_in_string_preserved():
    dec = JSONDecoder()
    assert dec.decode('"  a  b  "') == "  a  b  "


def test_decode_whitespace_in_key_preserved():
    dec = JSONDecoder()
    assert dec.decode('{"  a  ": 1}') == {"  a  ": 1}


def test_decode_whitespace_in_nested_string_preserved():
    dec = JSONDecoder()
    assert dec.decode('{"a": ["  x  "]}') == {"a": ["  x  "]}


def test_decode_whitespace_escaped_in_string():
    dec = JSONDecoder()
    assert dec.decode(r'"\t\n\r"') == "\t\n\r"


def test_decode_whitespace_unicode_escaped_in_string():
    dec = JSONDecoder()
    assert dec.decode(r'"\u0020"') == " "


def test_decode_whitespace_unicode_escaped_tab():
    dec = JSONDecoder()
    assert dec.decode(r'"\u0009"') == "\t"


def test_decode_whitespace_unicode_escaped_newline():
    dec = JSONDecoder()
    assert dec.decode(r'"\u000a"') == "\n"


def test_decode_whitespace_unicode_escaped_cr():
    dec = JSONDecoder()
    assert dec.decode(r'"\u000d"') == "\r"


def test_decode_whitespace_unicode_escaped_all():
    dec = JSONDecoder()
    assert dec.decode(r'"\u0020\u0009\u000a\u000d"') == " \t\n\r"


def test_decode_whitespace_unicode_escaped_mixed():
    dec = JSONDecoder()
    assert dec.decode(r'"a\u0020b\u0009c"') == "a b\tc"


def test_decode_whitespace_unicode_escaped_in_key():
    dec = JSONDecoder()
    assert dec.decode(r'{"\u0020": 1}') == {" ": 1}


def test_decode_whitespace_unicode_escaped_in_nested():
    dec = JSONDecoder()
    assert dec.decode(r'{"a": ["\u0020"]}') == {"a": [" "]}


def test_decode_whitespace_unicode_escaped_in_array():
    dec = JSONDecoder()
    assert dec.decode(r'["\u0020", "\u0009"]') == [" ", "\t"]


def test_decode_whitespace_unicode_escaped_in_object():
    dec = JSONDecoder()
    assert dec.decode(r'{"a": "\u0020", "b": "\u0009"}') == {"a": " ", "b": "\t"}


def test_decode_whitespace_unicode_escaped_in_deep():
    dec = JSONDecoder()
    assert dec.decode(r'{"a": {"b": ["\u0020"]}}') == {"a": {"b": [" "]}}
