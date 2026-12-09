"""High-quality deterministic pytest suite for json.decoder."""

import math
import pickle
import re

import pytest

from json import decoder as jd
from json.decoder import (
    JSONDecoder,
    JSONDecodeError,
    JSONObject,
    JSONArray,
    py_scanstring,
    _decode_uXXXX,
    scanstring,
    BACKSLASH,
    _CONSTANTS,
    WHITESPACE_STR,
    FLAGS,
    NaN,
    PosInf,
    NegInf,
)


def test_module_exports():
    assert set(jd.__all__) == {"JSONDecoder", "JSONDecodeError"}


def test_constant_floats():
    assert math.isnan(NaN)
    assert PosInf == float("inf")
    assert NegInf == float("-inf")
    assert _CONSTANTS == {"-Infinity": NegInf, "Infinity": PosInf, "NaN": NaN}


def test_backslash_table():
    assert BACKSLASH == {
        '"': '"', "\\": "\\", "/": "/",
        "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t",
    }


def test_whitespace_str():
    assert WHITESPACE_STR == " \t\n\r"


def test_flags_are_set():
    assert FLAGS & re.VERBOSE
    assert FLAGS & re.MULTILINE
    assert FLAGS & re.DOTALL


def test_error_message_single_line():
    err = JSONDecodeError("Expecting value", "abc", 1)
    assert err.msg == "Expecting value"
    assert err.doc == "abc"
    assert err.pos == 1
    assert err.lineno == 1
    assert err.colno == 2
    assert str(err) == "Expecting value: line 1 column 2 (char 1)"


def test_error_is_valueerror():
    assert issubclass(JSONDecodeError, ValueError)
    err = JSONDecodeError("bad", "x", 0)
    assert isinstance(err, ValueError)


@pytest.mark.parametrize(
    "doc,pos,lineno,colno",
    [
        ("a\nbc", 0, 1, 1),
        ("a\nbc", 2, 2, 1),
        ("a\nbc", 3, 2, 2),
        ("\n\n\n", 3, 4, 1),
        ("", 0, 1, 1),
    ],
)
def test_error_line_col_position(doc, pos, lineno, colno):
    err = JSONDecodeError("m", doc, pos)
    assert err.lineno == lineno
    assert err.colno == colno
    assert ("line %d column %d (char %d)" % (lineno, colno, pos)) in str(err)


def test_error_reduce_roundtrip():
    err = JSONDecodeError("msg", "doc\nhere", 3)
    cls, args = err.__reduce__()
    assert cls is JSONDecodeError
    assert args == ("msg", "doc\nhere", 3)
    restored = pickle.loads(pickle.dumps(err))
    assert restored.msg == err.msg
    assert restored.doc == err.doc
    assert restored.pos == err.pos
    assert str(restored) == str(err)


def test_decode_uxxxx_basic():
    assert _decode_uXXXX('\\u0041"', 0) == 0x41
    assert _decode_uXXXX('\\uFFFF"', 0) == 0xFFFF
    assert _decode_uXXXX('\\uabcd"', 0) == 0xABCD


def test_decode_uxxxx_too_short_raises():
    with pytest.raises(JSONDecodeError) as ei:
        _decode_uXXXX('\\u12', 0)
    assert ei.value.msg == "Invalid \\uXXXX escape"


def test_decode_uxxxx_non_hex_raises():
    with pytest.raises(JSONDecodeError) as ei:
        _decode_uXXXX('\\uZZZZ', 0)
    assert ei.value.msg == "Invalid \\uXXXX escape"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('"hi"', "hi"),
        ('""', ""),
        ('"a\nb"', "a\nb"),
        ('"a\tb"', "a\tb"),
        ('"a\\b"', "a\b"),
        ('"a\\"b"', 'a"b'),
        ('"a\/b"', "a/b"),
        ('"\u0041"', "A"),
        ('"\u00e9"', "\u00e9"),
    ],
)
def test_py_scanstring_escapes(raw, expected):
    value, end = py_scanstring(raw, 1)
    assert value == expected
    assert end == len(raw)


def test_py_scanstring_surrogate_pair():
    raw = '"\ud83d\ude00"'
    value, end = py_scanstring(raw, 1)
    assert value == "\U0001f600"
    assert end == len(raw)


def test_py_scanstring_lone_high_surrogate():
    value, _ = py_scanstring('"\ud83d"', 1)
    assert value == "\ud83d"


def test_py_scanstring_high_surrogate_followed_by_nonlow():
    value, _ = py_scanstring('"\ud83d\u0041"', 1)
    assert value == "\ud83dA"


def test_py_scanstring_unterminated():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"abc', 1)
    assert ei.value.msg == "Unterminated string starting at"
    assert ei.value.pos == 0


def test_py_scanstring_control_char_strict():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"a\nb"', 1)
    assert "Invalid control character" in ei.value.msg


def test_py_scanstring_control_char_non_strict():
    raw = '"a\nb"'
    value, end = py_scanstring(raw, 1, strict=False)
    assert value == "a\nb"
    assert end == len(raw)


def test_py_scanstring_invalid_escape():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"\\x"', 1)
    assert ei.value.msg == "Invalid \\escape: 'x'"


def test_py_scanstring_backslash_at_end():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"\\', 1)
    assert ei.value.msg == "Unterminated string starting at"


def test_scanstring_binding_is_callable():
    assert callable(scanstring)
    value, end = scanstring('"x"', 1)
    assert value == "x" and end == 3


dec = JSONDecoder()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("null", None),
        ("true", True),
        ("false", False),
        ("0", 0),
        ("-1", -1),
        ("1.5", 1.5),
        ("1e3", 1000.0),
        ('"hello"', "hello"),
        ("[]", []),
        ("{}", {}),
        ("[1, 2, 3]", [1, 2, 3]),
        ('{"a": 1, "b": [2, 3]}', {"a": 1, "b": [2, 3]}),
        ('  {"a" : 1}  ', {"a": 1}),
        ("[1,  [2, [3]]]", [1, [2, [3]]]),
        ('{"nested": {"x": {"y": null}}}', {"nested": {"x": {"y": None}}}),
    ],
)
def test_decoder_basic_values(text, expected):
    assert dec.decode(text) == expected


def test_decode_nan_infinity():
    assert math.isnan(dec.decode("NaN"))
    assert dec.decode("Infinity") == float("inf")
    assert dec.decode("-Infinity") == float("-inf")
    vals = dec.decode("[NaN, Infinity, -Infinity]")
    assert math.isnan(vals[0])
    assert vals[1] == float("inf")
    assert vals[2] == float("-inf")


def test_raw_decode_returns_end_index():
    obj, end = dec.raw_decode("[1, 2] trailing")
    assert obj == [1, 2]
    assert end == 6


def test_raw_decode_with_idx():
    obj, end = dec.raw_decode("xx[1]", idx=2)
    assert obj == [1]
    assert end == 5


def test_decode_extra_data():
    with pytest.raises(JSONDecodeError) as ei:
        dec.decode("[1] [2]")
    assert ei.value.msg == "Extra data"


@pytest.mark.parametrize(
    "text,msg",
    [
        ("", "Expecting value"),
        ("  ", "Expecting value"),
        ("{", "Expecting property name enclosed in double quotes"),
        ("{,}", "Expecting property name enclosed in double quotes"),
        ('{"a"}', "Expecting ':' delimiter"),
        ('{"a": }', "Expecting value"),
        ('{"a": 1 "b": 2}', "Expecting ',' delimiter"),
        ('{"a": 1,}', "Illegal trailing comma before end of object"),
        ('{"a": 1,,}', "Expecting property name enclosed in double quotes"),
        ("[1,]", "Illegal trailing comma before end of array"),
        ("[1 2]", "Expecting ',' delimiter"),
        ("[", "Expecting value"),
        ("[1,", "Expecting value"),
        ("tru", "Expecting value"),
        ("nul", "Expecting value"),
    ],
)
def test_decode_errors(text, msg):
    with pytest.raises(JSONDecodeError) as ei:
        dec.decode(text)
    assert ei.value.msg == msg


def test_decode_strict_false_allows_control_chars():
    d = JSONDecoder(strict=False)
    assert d.decode('"a\nb"') == "a\nb"
    with pytest.raises(JSONDecodeError):
        dec.decode('"a\nb"')


def test_decode_deeply_nested():
    text = "[" * 50 + "]" * 50
    result = dec.decode(text)
    depth = 0
    cur = result
    while isinstance(cur, list):
        depth += 1
        cur = cur[0] if cur else None
    assert depth == 50


def test_object_hook():
    d = JSONDecoder(object_hook=lambda o: ("OBJ", o))
    assert d.decode('{"a": 1}') == ("OBJ", {"a": 1})


def test_object_pairs_hook_takes_priority():
    calls = []

    def pairs_hook(pairs):
        calls.append("pairs")
        return dict(pairs)

    def obj_hook(obj):
        calls.append("obj")
        return obj

    d = JSONDecoder(object_pairs_hook=pairs_hook, object_hook=obj_hook)
    result = d.decode('{"a": 1, "b": 2}')
    assert result == {"a": 1, "b": 2}
    assert calls == ["pairs"]


def test_object_pairs_hook_empty_object():
    d = JSONDecoder(object_pairs_hook=lambda p: list(p))
    assert d.decode("{}") == []


def test_parse_float_called():
    seen = []

    def pf(s):
        seen.append(s)
        return ("F", s)

    d = JSONDecoder(parse_float=pf)
    assert d.decode("1.5") == ("F", "1.5")
    assert seen == ["1.5"]


def test_parse_int_called():
    d = JSONDecoder(parse_int=lambda s: ("I", s))
    assert d.decode("42") == ("I", "42")


def test_parse_constant_called():
    seen = []

    def pc(s):
        seen.append(s)
        return s

    d = JSONDecoder(parse_constant=pc)
    assert d.decode("NaN") == "NaN"
    assert d.decode("[Infinity, -Infinity]") == ["Infinity", "-Infinity"]
    assert seen == ["NaN", "Infinity", "-Infinity"]


def test_parse_constant_can_raise():
    def pc(s):
        raise ValueError("no constants")

    d = JSONDecoder(parse_constant=pc)
    with pytest.raises(ValueError):
        d.decode("NaN")


def test_jsonobject_direct_empty():
    result, end = JSONObject(("{}", 1), True, dec.scan_once, None, None)
    assert result == {}
    assert end == 2


def test_jsonobject_direct_empty_with_hook():
    result, end = JSONObject(
        ("{ }", 1), True, dec.scan_once, lambda o: tuple(sorted(o.items())), None
    )
    assert result == ()
    assert end == 3


def test_jsonobject_direct_pairs_hook():
    result, end = JSONObject(
        ('{"a": 1}', 1), True, dec.scan_once, None, lambda p: list(p)
    )
    assert result == [("a", 1)]
    assert end == len('{"a": 1}')


def test_jsonobject_duplicate_keys_last_wins():
    assert dec.decode('{"a": 1, "a": 2}') == {"a": 2}


def test_jsonobject_key_memo_shared():
    result = dec.decode('{"key": {"key": 1}}')
    assert result == {"key": {"key": 1}}


def test_jsonarray_direct_empty():
    result, end = JSONArray(("[]", 1), dec.scan_once)
    assert result == []
    assert end == 2


def test_jsonarray_direct_values():
    result, end = JSONArray(("[1, 2]", 1), dec.scan_once)
    assert result == [1, 2]
    assert end == 6
