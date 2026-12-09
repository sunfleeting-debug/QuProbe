"""Comprehensive pytest suite for the installed ``json.decoder`` module.

Every symbol under test is imported from the real installed ``json.decoder``
package (never from the read-only reference snapshot).  Tests are fast,
deterministic and self-contained.
"""

import math
import pickle
import re

import pytest

import json
import json.decoder as decoder
from json.decoder import (
    JSONDecoder,
    JSONDecodeError,
    JSONObject,
    JSONArray,
    py_scanstring,
    scanstring,
    _decode_uXXXX,
)


# ---------------------------------------------------------------------------
# Module level constants / regexes
# ---------------------------------------------------------------------------

class TestModuleConstants:
    def test_all_exports(self):
        assert set(decoder.__all__) == {"JSONDecoder", "JSONDecodeError"}

    def test_flags_value(self):
        assert decoder.FLAGS == (re.VERBOSE | re.MULTILINE | re.DOTALL)

    def test_whitespace_str_exact(self):
        assert decoder.WHITESPACE_STR == " \t\n\r"

    def test_whitespace_regex_matches_only_ws(self):
        assert decoder.WHITESPACE.match("  \t\n\rXYZ").end() == 5
        assert decoder.WHITESPACE.match("").end() == 0
        assert decoder.WHITESPACE.match("abc").end() == 0

    def test_backslash_table(self):
        assert decoder.BACKSLASH == {
            '"': '"', "\\": "\\", "/": "/",
            "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t",
        }

    def test_hexdigits_regex(self):
        assert decoder.HEXDIGITS.match("00ff", 0).group() == "00ff"
        assert decoder.HEXDIGITS.match("0aF9", 0).group() == "0aF9"
        assert decoder.HEXDIGITS.match("xyz", 0) is None
        assert decoder.HEXDIGITS.match("abc", 0) is None  # needs exactly 4

    def test_null_float_constants(self):
        assert decoder.PosInf == float("inf")
        assert decoder.NegInf == float("-inf")
        assert math.isnan(decoder.NaN)

    def test_constants_mapping(self):
        c = decoder._CONSTANTS
        assert set(c) == {"-Infinity", "Infinity", "NaN"}
        assert c["Infinity"] is decoder.PosInf
        assert c["-Infinity"] is decoder.NegInf
        assert math.isnan(c["NaN"])

    def test_scanstring_alias(self):
        # A fast C implementation may or may not be available; the alias must
        # always point at exactly one of them.
        assert scanstring is decoder.c_scanstring or scanstring is py_scanstring
        if decoder.c_scanstring is not None:
            assert scanstring is decoder.c_scanstring
        else:
            assert scanstring is py_scanstring


# ---------------------------------------------------------------------------
# JSONDecodeError
# ---------------------------------------------------------------------------

class TestJSONDecodeError:
    def test_is_value_error_subclass(self):
        assert issubclass(JSONDecodeError, ValueError)

    def test_attributes_single_line(self):
        doc = '{"a": 1}'
        err = JSONDecodeError("boom", doc, 4)
        assert err.msg == "boom"
        assert err.doc == doc
        assert err.pos == 4
        assert err.lineno == 1
        assert err.colno == 5

    def test_message_format(self):
        err = JSONDecodeError("boom", "abcdef", 3)
        assert str(err) == "boom: line 1 column 4 (char 3)"
        assert err.args == ("boom: line 1 column 4 (char 3)",)

    def test_line_and_column_multiline(self):
        doc = "line1\nline2\nline3"
        pos = doc.index("2")
        err = JSONDecodeError("bad", doc, pos)
        assert err.lineno == 2
        assert err.colno == 5
        assert err.pos == pos

    def test_first_line_colno(self):
        err = JSONDecodeError("bad", "abcdef", 0)
        assert err.lineno == 1
        assert err.colno == 1

    def test_third_line(self):
        doc = "a\nbb\nccc"
        err = JSONDecodeError("x", doc, doc.index("ccc"))
        assert err.lineno == 3
        assert err.colno == 1

    def test_reduce_roundtrip(self):
        doc = "some doc\nwith newline"
        err = JSONDecodeError("msg", doc, 7)
        cls, args = err.__reduce__()
        assert cls is JSONDecodeError
        assert args == ("msg", doc, 7)
        clone = cls(*args)
        assert (clone.msg, clone.doc, clone.pos) == (err.msg, err.doc, err.pos)

    def test_pickle_roundtrip(self):
        err = JSONDecodeError("oops", "xx\nyy", 4)
        cloned = pickle.loads(pickle.dumps(err))
        assert (cloned.msg, cloned.doc, cloned.pos) == (err.msg, err.doc, err.pos)
        assert cloned.lineno == err.lineno and cloned.colno == err.colno

    def test_raised_errors_are_value_errors(self):
        with pytest.raises(JSONDecodeError) as ei:
            JSONDecoder().decode("")
        assert isinstance(ei.value, ValueError)
        assert ei.value.pos == 0


# ---------------------------------------------------------------------------
# _decode_uXXXX -- ``pos`` is the index of the 'u' character
# ---------------------------------------------------------------------------

class TestDecodeUXXXX:
    def test_basic(self):
        assert _decode_uXXXX("u0041", 0) == 0x41
        assert _decode_uXXXX("u00e9", 0) == 0xE9
        assert _decode_uXXXX("uFFFF", 0) == 0xFFFF
        assert _decode_uXXXX("u0000", 0) == 0

    def test_case_insensitive(self):
        assert _decode_uXXXX("uabCD", 0) == 0xABCD

    def test_in_full_document_offset(self):
        # Inside "\\u0041" the 'u' sits at index 1.
        assert _decode_uXXXX("\\u0041", 1) == 0x41
        assert _decode_uXXXX("xxu0041", 2) == 0x41

    def test_invalid_raises(self):
        with pytest.raises(JSONDecodeError) as ei:
            _decode_uXXXX("uZZZZ", 0)
        assert ei.value.msg == "Invalid \\uXXXX escape"
        assert ei.value.pos == 0

    def test_too_short_raises(self):
        with pytest.raises(JSONDecodeError):
            _decode_uXXXX("u12", 0)

    def test_offset_preserved_in_error(self):
        with pytest.raises(JSONDecodeError) as ei:
            _decode_uXXXX("xxuZZZZ", 2)
        assert ei.value.pos == 2


# ---------------------------------------------------------------------------
# py_scanstring
# ---------------------------------------------------------------------------

class TestPyScanstring:
    def test_simple(self):
        assert py_scanstring('"hello"', 1) == ("hello", 7)

    def test_empty(self):
        assert py_scanstring('""', 1) == ("", 2)

    def test_trailing_text_not_consumed(self):
        assert py_scanstring('"ab" rest', 1) == ("ab", 4)

    def test_all_simple_escapes(self):
        s = '"\\"\\\\\\/\\b\\f\\n\\r\\t"'
        assert py_scanstring(s, 1) == ('"\\/\b\f\n\r\t', len(s))

    def test_unicode_escape(self):
        assert py_scanstring('"\\u0041\\u00e9"', 1) == ("A\u00e9", 14)

    def test_surrogate_pair_combined(self):
        s = '"\\ud83d\\ude00"'
        assert py_scanstring(s, 1) == ("\U0001f600", len(s))

    def test_lone_high_surrogate_preserved(self):
        s = '"\\ud83d"'
        assert py_scanstring(s, 1) == ("\ud83d", len(s))

    def test_high_surrogate_followed_by_plain_char(self):
        s = '"\\ud83dX"'
        assert py_scanstring(s, 1) == ("\ud83dX", len(s))

    def test_high_surrogate_followed_by_non_low_escape(self):
        s = '"\\ud83d\\u0041"'
        assert py_scanstring(s, 1) == ("\ud83dA", len(s))

    def test_unterminated(self):
        with pytest.raises(JSONDecodeError) as ei:
            py_scanstring('"abc', 1)
        assert "Unterminated string starting at" in ei.value.msg
        assert ei.value.pos == 0

    def test_backslash_at_end_is_unterminated(self):
        with pytest.raises(JSONDecodeError) as ei:
            py_scanstring('"\\', 1)
        assert "Unterminated string starting at" in ei.value.msg

    def test_invalid_escape(self):
        with pytest.raises(JSONDecodeError) as ei:
            py_scanstring('"\\q"', 1)
        assert ei.value.msg.startswith("Invalid \\escape")
        assert "'q'" in ei.value.msg

    def test_invalid_unicode_escape(self):
        with pytest.raises(JSONDecodeError) as ei:
            py_scanstring('"\\u12"', 1)
        assert ei.value.msg == "Invalid \\uXXXX escape"

    def test_control_character_rejected_in_strict(self):
        with pytest.raises(JSONDecodeError) as ei:
            py_scanstring('"a\x01b"', 1)
        assert ei.value.msg.startswith("Invalid control character")

    def test_control_character_allowed_when_not_strict(self):
        s = '"a\x01b"'
        assert py_scanstring(s, 1, strict=False) == ("a\x01b", len(s))

    def test_tab_allowed_non_strict(self):
        s = '"a\tb"'
        assert py_scanstring(s, 1, strict=False) == ("a\tb", len(s))

    def test_terminator_index_is_after_quote(self):
        _, end = py_scanstring('"x"', 1)
        assert end == 3 == len('"x"')

    def test_multiple_escapes_and_text(self):
        assert py_scanstring('"a\\nb\\tc"', 1) == ("a\nb\tc", 9)


# ---------------------------------------------------------------------------
# JSONObject -- the end offset points just *after* the opening brace
# ---------------------------------------------------------------------------

class TestJSONObject:
    def test_empty_object(self):
        so = JSONDecoder().scan_once
        assert JSONObject(("{}", 1), True, so, None, None) == ({}, 2)

    def test_empty_object_with_whitespace(self):
        s = "{   }"
        so = JSONDecoder().scan_once
        assert JSONObject((s, 1), True, so, None, None) == ({}, len(s))

    def test_simple_pairs(self):
        s = '{"a": 1, "b": 2}'
        so = JSONDecoder().scan_once
        assert JSONObject((s, 1), True, so, None, None) == ({"a": 1, "b": 2}, len(s))

    def test_no_space_after_colon(self):
        s = '{"a":1}'
        so = JSONDecoder().scan_once
        assert JSONObject((s, 1), True, so, None, None) == ({"a": 1}, len(s))

    def test_object_hook_empty(self):
        so = JSONDecoder().scan_once
        obj, _ = JSONObject(("{}", 1), True, so, lambda d: ("h", d), None)
        assert obj == ("h", {})

    def test_object_hook(self):
        so = JSONDecoder().scan_once
        hook = lambda d: tuple(sorted(d.items()))
        obj, _ = JSONObject(('{"a": 1, "b": 2}', 1), True, so, hook, None)
        assert obj == (("a", 1), ("b", 2))

    def test_object_pairs_hook_empty(self):
        so = JSONDecoder().scan_once
        obj, _ = JSONObject(("{}", 1), True, so, None, lambda p: ("p", list(p)))
        assert obj == ("p", [])

    def test_object_pairs_hook(self):
        so = JSONDecoder().scan_once
        obj, _ = JSONObject(
            ('{"a": 1, "b": 2}', 1), True, so, None,
            lambda pairs: list(pairs),
        )
        assert obj == [("a", 1), ("b", 2)]

    def test_object_pairs_hook_takes_priority(self):
        so = JSONDecoder().scan_once
        obj, _ = JSONObject(
            ('{"a": 1}', 1), True, so,
            lambda d: "object_hook", lambda pairs: "pairs_hook",
        )
        assert obj == "pairs_hook"

    def test_memo_reuses_key_objects(self):
        so = JSONDecoder().scan_once
        memo = {}
        obj, _ = JSONObject(('{"key": 1, "key": 2}', 1), True, so, None, None, memo)
        assert obj == {"key": 2}
        assert list(memo) == ["key"]

    def test_missing_property_name(self):
        so = JSONDecoder().scan_once
        with pytest.raises(JSONDecodeError) as ei:
            JSONObject(("{a: 1}", 1), True, so, None, None)
        assert "Expecting property name" in ei.value.msg

    def test_missing_colon(self):
        so = JSONDecoder().scan_once
        with pytest.raises(JSONDecodeError) as ei:
            JSONObject(('{"a" 1}', 1), True, so, None, None)
        assert ei.value.msg == "Expecting ':' delimiter"

    def test_missing_value(self):
        so = JSONDecoder().scan_once
        with pytest.raises(JSONDecodeError) as ei:
            JSONObject(('{"a":}', 1), True, so, None, None)
        assert ei.value.msg == "Expecting value"

    def test_missing_comma_delimiter(self):
        so = JSONDecoder().scan_once
        with pytest.raises(JSONDecodeError) as ei:
            JSONObject(('{"a": 1 "b": 2}', 1), True, so, None, None)
        assert "Expecting ',' delimiter" in ei.value.msg

    def test_trailing_comma(self):
        so = JSONDecoder().scan_once
        with pytest.raises(JSONDecodeError) as ei:
            JSONObject(('{"a": 1,}', 1), True, so, None, None)
        assert "Illegal trailing comma" in ei.value.msg

    def test_strict_propagates_to_strings(self):
        so = JSONDecoder().scan_once
        with pytest.raises(JSONDecodeError):
            JSONObject(('{"a\x01": 1}', 1), True, so, None, None)
        obj, _ = JSONObject(('{"a\x01": 1}', 1), False, so, None, None)
        assert obj == {"a\x01": 1}


# ---------------------------------------------------------------------------
# JSONArray -- the end offset points just *after* the opening bracket
# ---------------------------------------------------------------------------

class TestJSONArray:
    def test_empty_array(self):
        so = JSONDecoder().scan_once
        assert JSONArray(("[]", 1), so) == ([], 2)

    def test_empty_array_whitespace(self):
        s = "[  ]"
        so = JSONDecoder().scan_once
        assert JSONArray((s, 1), so) == ([], len(s))

    def test_values(self):
        s = "[1, 2, 3]"
        so = JSONDecoder().scan_once
        assert JSONArray((s, 1), so) == ([1, 2, 3], len(s))

    def test_nested(self):
        s = "[[1], [2, [3]]]"
        so = JSONDecoder().scan_once
        assert JSONArray((s, 1), so) == ([[1], [2, [3]]], len(s))

    def test_missing_value(self):
        so = JSONDecoder().scan_once
        with pytest.raises(JSONDecodeError) as ei:
            JSONArray(("[,]", 1), so)
        assert ei.value.msg == "Expecting value"

    def test_missing_comma(self):
        so = JSONDecoder().scan_once
        with pytest.raises(JSONDecodeError) as ei:
            JSONArray(("[1 2]", 1), so)
        assert "Expecting ',' delimiter" in ei.value.msg

    def test_trailing_comma(self):
        so = JSONDecoder().scan_once
        with pytest.raises(JSONDecodeError) as ei:
            JSONArray(("[1,]", 1), so)
        assert "Illegal trailing comma" in ei.value.msg


# ---------------------------------------------------------------------------
# JSONDecoder construction and defaults
# ---------------------------------------------------------------------------

class TestJSONDecoderDefaults:
    def test_kwargs_only(self):
        with pytest.raises(TypeError):
            JSONDecoder(True)

    def test_default_parsers(self):
        dec = JSONDecoder()
        assert dec.parse_float is float
        assert dec.parse_int is int
        assert dec.parse_constant == decoder._CONSTANTS.__getitem__
        assert dec.object_hook is None
        assert dec.object_pairs_hook is None
        assert dec.strict is True
        assert dec.memo == {}
        assert dec.parse_object is JSONObject
        assert dec.parse_array is JSONArray
        assert dec.parse_string is scanstring

    def test_default_parse_constant_returns_constants(self):
        dec = JSONDecoder()
        assert dec.parse_constant("NaN") is decoder.NaN
        assert dec.parse_constant("Infinity") is decoder.PosInf
        assert dec.parse_constant("-Infinity") is decoder.NegInf

    def test_custom_parsers_stored(self):
        f = lambda s: ("f", s)
        i = lambda s: ("i", s)
        c = lambda s: ("c", s)
        dec = JSONDecoder(parse_float=f, parse_int=i, parse_constant=c, strict=False)
        assert dec.parse_float is f
        assert dec.parse_int is i
        assert dec.parse_constant is c
        assert dec.strict is False

    def test_falsy_parser_falls_back_to_default(self):
        # ``parse_float or float`` means a falsy value is replaced.
        dec = JSONDecoder(parse_float=None, parse_int=0, parse_constant=None)
        assert dec.parse_float is float
        assert dec.parse_int is int
        assert dec.parse_constant == decoder._CONSTANTS.__getitem__

    def test_independent_memo_per_instance(self):
        a, b = JSONDecoder(), JSONDecoder()
        assert a.memo is not b.memo


# ---------------------------------------------------------------------------
# JSONDecoder.decode / raw_decode behaviour
# ---------------------------------------------------------------------------

class TestJSONDecoderDecode:
    def test_scalar_translations(self):
        dec = JSONDecoder()
        assert dec.decode("true") is True
        assert dec.decode("false") is False
        assert dec.decode("null") is None
        assert dec.decode("123") == 123
        assert isinstance(dec.decode("123"), int)
        assert dec.decode("1.5") == 1.5
        assert isinstance(dec.decode("1.5"), float)
        assert dec.decode('"s"') == "s"
        assert dec.decode("[]") == []
        assert dec.decode("{}") == {}

    def test_json_org_table_example(self):
        dec = JSONDecoder()
        doc = ('{"object": {"a": 1}, "array": [1, 2.5], "string": "x", '
               '"int": 7, "real": 2.5, "true": true, "false": false, "null": null}')
        assert dec.decode(doc) == {
            "object": {"a": 1}, "array": [1, 2.5], "string": "x",
            "int": 7, "real": 2.5, "true": True, "false": False, "null": None,
        }

    def test_whitespace_trimmed(self):
        assert JSONDecoder().decode("  \t\n\r [1]  \n ") == [1]

    def test_numbers(self):
        dec = JSONDecoder()
        assert dec.decode("-0") == 0
        assert dec.decode("0") == 0
        assert dec.decode("1e3") == 1000.0
        assert dec.decode("-1.5e-2") == -0.015
        assert dec.decode("123456789012345678901234567890") == 123456789012345678901234567890

    def test_nan_infinity(self):
        dec = JSONDecoder()
        assert math.isnan(dec.decode("NaN"))
        assert dec.decode("Infinity") == float("inf")
        assert dec.decode("-Infinity") == float("-inf")

    def test_unicode_and_escapes(self):
        dec = JSONDecoder()
        assert dec.decode('"\\u00e9"') == "\u00e9"
        assert dec.decode('"\\n\\t"') == "\n\t"
        assert dec.decode('"\\ud83d\\ude00"') == "\U0001f600"
        assert dec.decode('"\\/"') == "/"

    def test_nested_structure(self):
        doc = '{"a": [1, {"b": null}], "c": true}'
        assert JSONDecoder().decode(doc) == {"a": [1, {"b": None}], "c": True}

    def test_object_hook(self):
        dec = JSONDecoder(object_hook=lambda d: {"wrapped": d})
        assert dec.decode('{"a": 1}') == {"wrapped": {"a": 1}}

    def test_object_pairs_hook(self):
        dec = JSONDecoder(object_pairs_hook=lambda pairs: dict(pairs))
        assert dec.decode('{"a": 1, "b": 2}') == {"a": 1, "b": 2}

    def test_object_pairs_hook_duplicate_keys(self):
        dec = JSONDecoder(object_pairs_hook=lambda pairs: pairs)
        assert dec.decode('{"a": 1, "a": 2}') == [("a", 1), ("a", 2)]

    def test_object_pairs_hook_beats_object_hook(self):
        dec = JSONDecoder(object_hook=lambda d: "obj", object_pairs_hook=lambda p: "pairs")
        assert dec.decode("{}") == "pairs"
        assert dec.decode('{"a": 1}') == "pairs"

    def test_parse_float(self):
        dec = JSONDecoder(parse_float=lambda s: ("F", s))
        assert dec.decode("[1.5]") == [("F", "1.5")]

    def test_parse_int(self):
        dec = JSONDecoder(parse_int=lambda s: ("I", s))
        assert dec.decode("[42]") == [("I", "42")]

    def test_parse_int_receives_raw_text(self):
        seen = []
        dec = JSONDecoder(parse_int=lambda s: seen.append(s) or int(s))
        assert dec.decode("-17") == -17
        assert seen == ["-17"]

    def test_parse_constant(self):
        dec = JSONDecoder(parse_constant=lambda s: f"<{s}>")
        assert dec.decode("[NaN, Infinity, -Infinity]") == ["<NaN>", "<Infinity>", "<-Infinity>"]

    def test_parse_constant_can_raise(self):
        def boom(s):
            raise ValueError("no")
        dec = JSONDecoder(parse_constant=boom)
        with pytest.raises(ValueError):
            dec.decode("NaN")

    def test_strict_false_allows_control_chars(self):
        dec = JSONDecoder(strict=False)
        assert dec.decode('"a\tb"') == "a\tb"
        with pytest.raises(JSONDecodeError):
            JSONDecoder().decode('"a\tb"')

    def test_nested_objects_and_arrays(self):
        doc = '{"x": [[1, 2], [3, {"y": []}]], "z": {}}'
        assert JSONDecoder().decode(doc) == {"x": [[1, 2], [3, {"y": []}]], "z": {}}

    def test_extra_data(self):
        with pytest.raises(JSONDecodeError) as ei:
            JSONDecoder().decode("[1] x")
        assert ei.value.msg == "Extra data"
        assert ei.value.pos == 4

    def test_extra_data_after_scalar(self):
        with pytest.raises(JSONDecodeError) as ei:
            JSONDecoder().decode("1 2")
        assert ei.value.msg == "Extra data"

    def test_empty_document(self):
        with pytest.raises(JSONDecodeError) as ei:
            JSONDecoder().decode("")
        assert ei.value.msg == "Expecting value"
        assert ei.value.pos == 0

    def test_whitespace_only_document(self):
        with pytest.raises(JSONDecodeError) as ei:
            JSONDecoder().decode("   ")
        assert ei.value.msg == "Expecting value"

    def test_non_string_raises_type_error(self):
        with pytest.raises(TypeError):
            JSONDecoder().decode(b"{}")

    def test_raw_decode_returns_end(self):
        obj, end = JSONDecoder().raw_decode("[1, 2] trailing")
        assert obj == [1, 2]
        assert end == 6

    def test_raw_decode_idx(self):
        obj, end = JSONDecoder().raw_decode("xx[1]yy", 2)
        assert obj == [1]
        assert end == 5

    def test_raw_decode_does_not_require_full_consumption(self):
        assert JSONDecoder().raw_decode("123abc") == (123, 3)

    def test_raw_decode_error(self):
        with pytest.raises(JSONDecodeError) as ei:
            JSONDecoder().raw_decode("nope")
        assert ei.value.msg == "Expecting value"

    def test_decode_multiline_error_positions(self):
        doc = '{\n  "a": 1,\n  "b": :\n}'
        with pytest.raises(JSONDecodeError) as ei:
            JSONDecoder().decode(doc)
        assert ei.value.lineno >= 1
        assert ei.value.pos >= 0
        assert 0 <= ei.value.pos <= len(doc)

    def test_reuse_decoder_instance(self):
        dec = JSONDecoder()
        assert dec.decode("[1]") == [1]
        assert dec.decode("[2]") == [2]
        assert dec.decode('{"x": [3]}') == {"x": [3]}

    def test_deeply_nested(self):
        depth = 100
        doc = "[" * depth + "]" * depth
        result = JSONDecoder().decode(doc)
        for _ in range(depth - 1):
            assert isinstance(result, list) and len(result) == 1
            result = result[0]
        assert result == []


# ---------------------------------------------------------------------------
# Round-trip invariants against json.dumps / json.loads
# ---------------------------------------------------------------------------

class TestRoundTrip:
    @pytest.mark.parametrize(
        "value",
        [
            None, True, False, 0, -1, 12345678901234567890, 1.5, -2.5e10,
            "", "simple", "unicode: \u00e9\u4e2d\U0001f600",
            "\n\t\"\\", [], [1, 2, 3], {}, {"a": 1},
            {"nested": {"list": [1, {"deep": None}]}},
            [[[[]]]], {"": ""},
        ],
    )
    def test_dumps_then_decoder(self, value):
        text = json.dumps(value)
        assert JSONDecoder().decode(text) == value

    def test_default_decoder_matches_json_loads(self):
        docs = ['{"a": [1, 2.5, null, true]}', '[[], {}, "", 0]', '"\\u00e9"']
        for doc in docs:
            assert JSONDecoder().decode(doc) == json.loads(doc)

    def test_decoder_round_trip_through_dumps(self):
        data = {"list": [1, "two", 3.0, None, True], "nested": {"k": "v"}}
        text = json.dumps(data)
        assert json.dumps(JSONDecoder().decode(text)) == text


# ---------------------------------------------------------------------------
# Refinement pass: module integration + extra edge cases
# ---------------------------------------------------------------------------

class TestJsonModuleIntegration:
    def test_json_reexports_same_objects(self):
        assert json.JSONDecoder is decoder.JSONDecoder
        assert json.JSONDecodeError is decoder.JSONDecodeError

    def test_submodules_present(self):
        assert decoder.re is re
        assert hasattr(decoder.scanner, "make_scanner")

    def test_parse_string_is_scanstring(self):
        assert JSONDecoder().parse_string is scanstring

    def test_module_scanstring_callable(self):
        assert scanstring('"ab"', 1) == ("ab", 4)


class TestScannerIntegration:
    def test_scan_once_returns_pair(self):
        obj, end = JSONDecoder().scan_once('{"a": 1} rest', 0)
        assert obj == {"a": 1}
        assert end == 8

    def test_scan_once_scalar(self):
        assert JSONDecoder().scan_once("42", 0) == (42, 2)

    def test_make_scanner_produces_working_callable(self):
        dec = JSONDecoder()
        scan = decoder.scanner.make_scanner(dec)
        assert scan("[1, 2]", 0) == ([1, 2], 6)

    def test_decode_uses_scanner_consistently(self):
        dec = JSONDecoder()
        # The scanner stored on the decoder must drive decode/raw_decode.
        assert dec.decode("[10]") == [10]
        obj, end = dec.raw_decode("[10]")
        assert (obj, end) == ([10], 4)


class TestAdditionalEdgeCases:
    def test_escaped_nul_allowed_in_strict(self):
        assert JSONDecoder().decode('"\\u0000"') == "\x00"

    def test_escaped_control_allowed_in_strict(self):
        assert JSONDecoder().decode('"\\u0001"') == "\x01"

    def test_lone_surrogate_decodes(self):
        assert JSONDecoder().decode('"\\ud800"') == "\ud800"

    def test_key_escapes_decoded(self):
        assert JSONDecoder().decode('{"\\u0041": 1}') == {"A": 1}

    def test_trailing_whitespace_ok(self):
        assert JSONDecoder().decode("[1]  \t\n ") == [1]

    def test_leading_whitespace_before_raw_decode_idx(self):
        obj, end = JSONDecoder().raw_decode("   [1]", 3)
        assert obj == [1] and end == 6

    def test_control_char_in_key_rejected(self):
        with pytest.raises(JSONDecodeError) as ei:
            JSONDecoder().decode('{"a\x01": 1}')
        assert ei.value.msg.startswith("Invalid control character")

    def test_parse_constant_missing_key_raises(self):
        with pytest.raises(KeyError):
            JSONDecoder().parse_constant("Foo")

    def test_object_hook_visits_nested_bottom_up(self):
        order = []
        dec = JSONDecoder(object_hook=lambda o: order.append(dict(o)) or dict(o))
        assert dec.decode('{"a": {"b": {}}}') == {"a": {"b": {}}}
        assert order == [{}, {"b": {}}, {"a": {"b": {}}}]

    def test_object_hook_applies_to_every_object(self):
        dec = JSONDecoder(object_hook=lambda d: "X")
        assert dec.decode('[[{"a": 1}]]') == [["X"]]

    def test_parse_float_decimal(self):
        import decimal
        dec = JSONDecoder(parse_float=decimal.Decimal)
        result = dec.decode("[1.25]")
        assert result == [decimal.Decimal("1.25")]
        assert isinstance(result[0], decimal.Decimal)

    def test_parse_int_not_used_for_floats(self):
        calls = []
        dec = JSONDecoder(parse_int=lambda s: calls.append(s) or int(s))
        assert dec.decode("[1.5]") == [1.5]
        assert calls == []

    def test_parse_float_not_used_for_ints(self):
        calls = []
        dec = JSONDecoder(parse_float=lambda s: calls.append(s) or float(s))
        assert dec.decode("[7]") == [7]
        assert calls == []

    def test_decoder_instances_do_not_share_state(self):
        a, b = JSONDecoder(), JSONDecoder()
        assert a.decode('{"k": 1}') == {"k": 1}
        assert b.decode("[]") == []
        assert a is not b

    def test_decode_returns_independent_objects(self):
        dec = JSONDecoder()
        first = dec.decode("[]")
        second = dec.decode("[]")
        assert first == second and first is not second

    def test_error_pos_at_end_of_document(self):
        doc = '{"a": '
        with pytest.raises(JSONDecodeError) as ei:
            JSONDecoder().decode(doc)
        assert ei.value.pos == len(doc)

    def test_nan_and_infinity_repr_roundtrip(self):
        dec = JSONDecoder()
        assert math.isnan(json.loads(json.dumps(dec.decode("NaN"))))
        assert json.loads(json.dumps(dec.decode("Infinity"))) == float("inf")
        assert json.loads(json.dumps(dec.decode("-Infinity"))) == float("-inf")

    def test_extra_data_scalar_position(self):
        with pytest.raises(JSONDecodeError) as ei:
            JSONDecoder().decode("1 2")
        assert ei.value.pos == 2

    def test_whitespace_only_raw_decode(self):
        with pytest.raises(JSONDecodeError):
            JSONDecoder().raw_decode("\t\n ")

    def test_decode_object_then_array_same_decoder(self):
        dec = JSONDecoder()
        assert dec.decode('{"a": [1, {"b": 2}]}') == {"a": [1, {"b": 2}]}
        assert dec.decode('[{"a": [1, {"b": 2}]}]') == [{"a": [1, {"b": 2}]}]

    def test_empty_string_key_and_value(self):
        assert JSONDecoder().decode('{"": ""}') == {"": ""}

    def test_large_integer_precision_preserved(self):
        big = 2 ** 200
        assert JSONDecoder().decode(str(big)) == big

    def test_object_pairs_hook_single_pair_is_list(self):
        dec = JSONDecoder(object_pairs_hook=lambda pairs: pairs)
        assert dec.decode('{"only": 1}') == [("only", 1)]

    def test_deeply_nested_closing_mismatch(self):
        with pytest.raises(JSONDecodeError):
            JSONDecoder().decode("[[1]")

    def test_mismatched_bracket_raises(self):
        with pytest.raises(JSONDecodeError):
            JSONDecoder().decode("[1}")

    def test_duplicate_keys_last_wins_default(self):
        assert JSONDecoder().decode('{"a": 1, "a": 2}') == {"a": 2}

    def test_very_long_string(self):
        payload = "x" * 10000
        text = '"' + payload + '"'
        assert JSONDecoder().decode(text) == payload
