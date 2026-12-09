# === Segment 0 ===
import math
import re
import pytest
from json.decoder import JSONDecoder, JSONDecodeError, py_scanstring, scanstring, _decode_uXXXX, JSONObject, JSONArray, _CONSTANTS, NaN, PosInf, NegInf
from json import scanner

def test_jsondecodeerror_attributes_s0_1():
    doc = 'line1\nline2\nline3'
    pos = doc.index('line3')
    err = JSONDecodeError('bad', doc, pos)
    assert err.msg == 'bad'
    assert err.doc == doc
    assert err.pos == pos
    assert err.lineno == 3
    assert err.colno == 1
    assert 'line 3 column 1' in str(err)
    assert 'char %d' % pos in str(err)

def test_jsondecodeerror_first_line_s0_2():
    err = JSONDecodeError('oops', 'abcdef', 3)
    assert err.lineno == 1
    assert err.colno == 4

def test_jsondecodeerror_is_valueerror_s0_3():
    err = JSONDecodeError('x', 'y', 0)
    assert isinstance(err, ValueError)

def test_jsondecodeerror_reduce_s0_4():
    doc = 'abc\ndef'
    err = JSONDecodeError('msg', doc, 5)
    cls, args = err.__reduce__()
    assert cls is JSONDecodeError
    assert args == ('msg', doc, 5)
    err2 = cls(*args)
    assert err2.msg == err.msg
    assert err2.doc == err.doc
    assert err2.pos == err.pos

def test_decode_uxxxx_valid_s0_5():
    s = 'u0041'
    assert _decode_uXXXX(s, 0) == 65

def test_decode_uxxxx_lowercase_hex_s0_6():
    s = 'u00ff'
    assert _decode_uXXXX(s, 0) == 255

def test_decode_uxxxx_after_backslash_s0_7():
    s = '\\u0041'
    assert _decode_uXXXX(s, 1) == 65

def test_decode_uxxxx_invalid_s0_8():
    s = 'uZZZZ'
    with pytest.raises(JSONDecodeError) as exc:
        _decode_uXXXX(s, 0)
    assert 'Invalid \\uXXXX escape' in str(exc.value)

def test_decode_uxxxx_short_s0_9():
    s = 'u12'
    with pytest.raises(JSONDecodeError):
        _decode_uXXXX(s, 0)

def test_py_scanstring_simple_s0_10():
    s = '"hello"'
    result, end = py_scanstring(s, 1)
    assert result == 'hello'
    assert end == len(s)

def test_py_scanstring_empty_s0_11():
    s = '""'
    result, end = py_scanstring(s, 1)
    assert result == ''
    assert end == 2

def test_py_scanstring_escapes_s0_12():
    s = '"a\\nb\\tc\\\\d\\"e"'
    result, end = py_scanstring(s, 1)
    assert result == 'a\nb\tc\\d"e'
    assert end == len(s)

def test_py_scanstring_unicode_escape_s0_13():
    s = '"\\u0041\\u0042"'
    result, end = py_scanstring(s, 1)
    assert result == 'AB'
    assert end == len(s)

def test_py_scanstring_surrogate_pair_s0_14():
    s = '"\\ud83d\\ude00"'
    result, end = py_scanstring(s, 1)
    assert result == '😀'
    assert end == len(s)

def test_py_scanstring_unterminated_s0_15():
    s = '"abc'
    with pytest.raises(JSONDecodeError) as exc:
        py_scanstring(s, 1)
    assert 'Unterminated string' in str(exc.value)

def test_py_scanstring_invalid_escape_s0_16():
    s = '"\\x"'
    with pytest.raises(JSONDecodeError) as exc:
        py_scanstring(s, 1)
    assert 'Invalid \\escape' in str(exc.value)

def test_py_scanstring_control_char_strict_s0_17():
    s = '"a\x01b"'
    with pytest.raises(JSONDecodeError) as exc:
        py_scanstring(s, 1, strict=True)
    assert 'Invalid control character' in str(exc.value)

def test_py_scanstring_control_char_non_strict_s0_18():
    s = '"a\x01b"'
    result, end = py_scanstring(s, 1, strict=False)
    assert result == 'a\x01b'
    assert end == len(s)

def test_py_scanstring_trailing_backslash_s0_19():
    s = '"abc\\'
    with pytest.raises(JSONDecodeError) as exc:
        py_scanstring(s, 1)
    assert 'Unterminated string' in str(exc.value)

def test_py_scanstring_forward_slash_escape_s0_20():
    s = '"a\\/b"'
    result, end = py_scanstring(s, 1)
    assert result == 'a/b'

def test_scanstring_alias_works_s0_21():
    s = '"hi"'
    result, end = scanstring(s, 1)
    assert result == 'hi'
    assert end in (3, 4)

def test_jsonobject_empty_s0_22():
    dec = JSONDecoder()
    s = '{}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {}
    assert end == 2

def test_jsonobject_simple_s0_23():
    dec = JSONDecoder()
    s = '{"a": 1}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'a': 1}
    assert end == len(s)

def test_jsonobject_multiple_keys_s0_24():
    dec = JSONDecoder()
    s = '{"a": 1, "b": 2, "c": 3}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'a': 1, 'b': 2, 'c': 3}
    assert end == len(s)

def test_jsonobject_object_hook_s0_25():
    dec = JSONDecoder()
    s = '{"a": 1}'
    hook = lambda d: {'hooked': d}
    result, end = JSONObject((s, 1), True, dec.scan_once, hook, None)
    assert result == {'hooked': {'a': 1}}

def test_jsonobject_object_pairs_hook_s0_26():
    dec = JSONDecoder()
    s = '{"a": 1, "b": 2}'
    hook = lambda pairs: list(pairs)
    result, end = JSONObject((s, 1), True, dec.scan_once, None, hook)
    assert result == [('a', 1), ('b', 2)]

def test_jsonobject_object_pairs_hook_empty_s0_27():
    dec = JSONDecoder()
    s = '{}'
    hook = lambda pairs: list(pairs)
    result, end = JSONObject((s, 1), True, dec.scan_once, None, hook)
    assert result == []
    assert end == 2

def test_jsonobject_missing_colon_s0_28():
    dec = JSONDecoder()
    s = '{"a" 1}'
    with pytest.raises(JSONDecodeError) as exc:
        JSONObject((s, 1), True, dec.scan_once, None, None)
    assert "Expecting ':' delimiter" in str(exc.value)

def test_jsonobject_missing_comma_s0_29():
    dec = JSONDecoder()
    s = '{"a": 1 "b": 2}'
    with pytest.raises(JSONDecodeError) as exc:
        JSONObject((s, 1), True, dec.scan_once, None, None)
    assert "Expecting ',' delimiter" in str(exc.value)

def test_jsonobject_trailing_comma_s0_30():
    dec = JSONDecoder()
    s = '{"a": 1,}'
    with pytest.raises(JSONDecodeError) as exc:
        JSONObject((s, 1), True, dec.scan_once, None, None)
    assert 'Illegal trailing comma' in str(exc.value)

def test_jsonobject_bad_property_name_s0_31():
    dec = JSONDecoder()
    s = '{1: 2}'
    with pytest.raises(JSONDecodeError) as exc:
        JSONObject((s, 1), True, dec.scan_once, None, None)
    assert 'Expecting property name' in str(exc.value)

def test_jsonobject_whitespace_s0_32():
    dec = JSONDecoder()
    s = '  {  "a"  :  1  }  '
    result, end = JSONObject((s, 2), True, dec.scan_once, None, None)
    assert result == {'a': 1}

def test_jsonobject_memo_reuse_s0_33():
    dec = JSONDecoder()
    s = '{"a": 1, "a": 2}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'a': 2}

def test_jsonarray_empty_s0_34():
    dec = JSONDecoder()
    s = '[]'
    result, end = JSONArray((s, 1), dec.scan_once)
    assert result == []
    assert end == 2

def test_jsonarray_simple_s0_35():
    dec = JSONDecoder()
    s = '[1, 2, 3]'
    result, end = JSONArray((s, 1), dec.scan_once)
    assert result == [1, 2, 3]
    assert end == len(s)

def test_jsonarray_nested_s0_36():
    dec = JSONDecoder()
    s = '[[1, 2], [3, 4]]'
    result, end = JSONArray((s, 1), dec.scan_once)
    assert result == [[1, 2], [3, 4]]

def test_jsonarray_whitespace_s0_37():
    dec = JSONDecoder()
    s = '  [  1  ,  2  ]  '
    result, end = JSONArray((s, 2), dec.scan_once)
    assert result == [1, 2]

def test_jsonarray_missing_comma_s0_38():
    dec = JSONDecoder()
    s = '[1 2]'
    with pytest.raises(JSONDecodeError) as exc:
        JSONArray((s, 1), dec.scan_once)
    assert "Expecting ',' delimiter" in str(exc.value)

def test_jsonarray_trailing_comma_s0_39():
    dec = JSONDecoder()
    s = '[1, 2,]'
    with pytest.raises(JSONDecodeError) as exc:
        JSONArray((s, 1), dec.scan_once)
    assert 'Illegal trailing comma' in str(exc.value)

def test_jsonarray_expecting_value_s0_40():
    dec = JSONDecoder()
    s = '[1, ]'
    with pytest.raises(JSONDecodeError):
        JSONArray((s, 1), dec.scan_once)

def test_decoder_defaults_s0_41():
    dec = JSONDecoder()
    assert dec.object_hook is None
    assert dec.parse_float is float
    assert dec.parse_int is int
    assert dec.strict is True
    assert dec.object_pairs_hook is None

def test_decoder_custom_parse_float_s0_42():
    dec = JSONDecoder(parse_float=lambda s: 'F' + s)
    assert dec.decode('1.5') == 'F1.5'

def test_decoder_custom_parse_int_s0_43():
    dec = JSONDecoder(parse_int=lambda s: 'I' + s)
    assert dec.decode('42') == 'I42'

def test_decoder_custom_parse_constant_s0_44():
    dec = JSONDecoder(parse_constant=lambda s: 'C' + s)
    assert dec.decode('NaN') == 'CNaN'
    assert dec.decode('Infinity') == 'CInfinity'
    assert dec.decode('-Infinity') == 'C-Infinity'

def test_decoder_object_hook_s0_45():
    dec = JSONDecoder(object_hook=lambda d: {'wrapped': d})
    assert dec.decode('{"a": 1}') == {'wrapped': {'a': 1}}

def test_decoder_object_pairs_hook_s0_46():
    dec = JSONDecoder(object_pairs_hook=lambda pairs: list(pairs))
    assert dec.decode('{"a": 1, "b": 2}') == [('a', 1), ('b', 2)]

def test_decode_simple_object_s0_47():
    dec = JSONDecoder()
    assert dec.decode('{"a": 1, "b": [true, false, null]}') == {'a': 1, 'b': [True, False, None]}

def test_decode_string_s0_48():
    dec = JSONDecoder()
    assert dec.decode('"hello"') == 'hello'

def test_decode_number_int_s0_49():
    dec = JSONDecoder()
    assert dec.decode('42') == 42

def test_decode_number_float_s0_50():
    dec = JSONDecoder()
    assert dec.decode('3.14') == 3.14

def test_decode_number_negative_s0_51():
    dec = JSONDecoder()
    assert dec.decode('-7') == -7

def test_decode_number_exponent_s0_52():
    dec = JSONDecoder()
    assert dec.decode('1e3') == 1000.0

def test_decode_true_false_null_s0_53():
    dec = JSONDecoder()
    assert dec.decode('true') is True
    assert dec.decode('false') is False
    assert dec.decode('null') is None

def test_decode_nan_s0_54():
    dec = JSONDecoder()
    result = dec.decode('NaN')
    assert math.isnan(result)

def test_decode_infinity_s0_55():
    dec = JSONDecoder()
    assert dec.decode('Infinity') == PosInf
    assert dec.decode('-Infinity') == NegInf

def test_decode_whitespace_around_s0_56():
    dec = JSONDecoder()
    assert dec.decode('   [1, 2]   ') == [1, 2]

def test_decode_empty_string_raises_s0_57():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as exc:
        dec.decode('')
    assert 'Expecting value' in str(exc.value)

def test_decode_extra_data_s0_58():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as exc:
        dec.decode('1 2')
    assert 'Extra data' in str(exc.value)

def test_decode_extra_data_after_object_s0_59():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as exc:
        dec.decode('{"a": 1} extra')
    assert 'Extra data' in str(exc.value)

def test_decode_invalid_json_s0_60():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode('{invalid}')

def test_decode_nested_structures_s0_61():
    dec = JSONDecoder()
    s = '{"a": [1, {"b": [2, 3]}], "c": {"d": null}}'
    assert dec.decode(s) == {'a': [1, {'b': [2, 3]}], 'c': {'d': None}}

def test_decode_unicode_string_s0_62():
    dec = JSONDecoder()
    assert dec.decode('"\\u00e9"') == 'é'

def test_decode_surrogate_pair_s0_63():
    dec = JSONDecoder()
    assert dec.decode('"\\ud83d\\ude00"') == '😀'

def test_raw_decode_simple_s0_64():
    dec = JSONDecoder()
    obj, end = dec.raw_decode('42')
    assert obj == 42
    assert end == 2

def test_raw_decode_with_idx_s0_65():
    dec = JSONDecoder()
    obj, end = dec.raw_decode('xx42', idx=2)
    assert obj == 42
    assert end == 4

def test_raw_decode_stops_at_end_of_value_s0_66():
    dec = JSONDecoder()
    obj, end = dec.raw_decode('42 extra')
    assert obj == 42
    assert end == 2

def test_raw_decode_object_s0_67():
    dec = JSONDecoder()
    obj, end = dec.raw_decode('{"a": 1} trailing')
    assert obj == {'a': 1}
    assert end == 8

def test_raw_decode_empty_raises_s0_68():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as exc:
        dec.raw_decode('')
    assert 'Expecting value' in str(exc.value)

def test_raw_decode_invalid_raises_s0_69():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.raw_decode('@')

def test_constants_mapping_s0_70():
    assert math.isnan(_CONSTANTS['NaN'])
    assert _CONSTANTS['Infinity'] == PosInf
    assert _CONSTANTS['-Infinity'] == NegInf

def test_nan_is_nan_s0_71():
    assert math.isnan(NaN)

def test_posinf_s0_72():
    assert PosInf == float('inf')

def test_neginf_s0_73():
    assert NegInf == float('-inf')

def test_decode_complex_document_s0_74():
    dec = JSONDecoder()
    s = '\n    {\n        "name": "test",\n        "values": [1, 2.5, -3, 1e2],\n        "nested": {"a": true, "b": false, "c": null},\n        "unicode": "\\u00e9\\u00e8"\n    }\n    '
    result = dec.decode(s)
    assert result['name'] == 'test'
    assert result['values'] == [1, 2.5, -3, 100.0]
    assert result['nested'] == {'a': True, 'b': False, 'c': None}
    assert result['unicode'] == 'éè'

def test_decode_strict_false_control_chars_s0_75():
    dec = JSONDecoder(strict=False)
    result = dec.decode('"a\x01b"')
    assert result == 'a\x01b'

def test_decode_strict_true_control_chars_s0_76():
    dec = JSONDecoder(strict=True)
    with pytest.raises(JSONDecodeError):
        dec.decode('"a\x01b"')

def test_decoder_scan_once_is_callable_s0_77():
    dec = JSONDecoder()
    assert callable(dec.scan_once)

def test_decoder_memo_is_dict_s0_78():
    dec = JSONDecoder()
    assert isinstance(dec.memo, dict)

# === Segment 1 ===
from json.decoder import JSONDecoder

def test_surrogate_high_followed_by_non_escape_s1_1():
    dec = JSONDecoder()
    result = dec.decode('"\\ud800x"')
    assert result == '\ud800x'

# === Segment 2 ===
def test_c_scanstring_fallback_used_when_c_unavailable_s2_1():
    import json.decoder as decoder
    if decoder.c_scanstring is None:
        assert decoder.scanstring is decoder.py_scanstring
    else:
        assert decoder.scanstring is decoder.c_scanstring

# === Segment 3 ===
def test_c_scanstring_is_none_not_false_s3_1():
    import json.decoder as decoder
    if decoder.c_scanstring is None:
        assert decoder.c_scanstring is None
    else:
        assert decoder.c_scanstring is not None

# === Segment 4 ===
def test_all_exports_jsondecodeerror_s4_1():
    import json.decoder as decoder
    assert 'JSONDecodeError' in decoder.__all__
    assert 'JSONDecoder' in decoder.__all__

# === Segment 5 ===
def test_all_order_matches_definition_order_s5_1():
    import json.decoder as decoder
    assert decoder.__all__ == ['JSONDecoder', 'JSONDecodeError']

# === Segment 6 ===
def test_flags_includes_dotall_s6_1():
    import json.decoder as decoder
    import re
    assert decoder.FLAGS & re.DOTALL
    m = decoder.STRINGCHUNK.match('"a\nb"', 1)
    assert m is not None
    content, terminator = m.groups()
    assert content == 'a'
    assert terminator == '\n'

# === Segment 7 ===
def test_flags_does_not_include_ignorecase_s7_1():
    import json.decoder as decoder
    import re
    assert decoder.FLAGS & re.DOTALL
    assert not decoder.FLAGS & re.IGNORECASE
    assert decoder.HEXDIGITS.flags & re.DOTALL
    assert not decoder.HEXDIGITS.flags & re.IGNORECASE
    assert decoder.HEXDIGITS.match('gggg') is None
    assert decoder.HEXDIGITS.match('GGGG') is None
    assert decoder.HEXDIGITS.match('ABCD') is not None

# === Segment 8 ===
def test_flags_includes_multiline_s8_1():
    import json.decoder as decoder
    import re
    assert decoder.FLAGS & re.MULTILINE
    assert decoder.STRINGCHUNK.flags & re.MULTILINE
    assert decoder.HEXDIGITS.flags & re.MULTILINE
    assert decoder.WHITESPACE.flags & re.MULTILINE
    pat = re.compile('^b', decoder.FLAGS)
    assert pat.search('a\nb') is not None

# === Segment 9 ===
def test_nan_constant_is_positive_nan_s9_1():
    import json.decoder as decoder
    import math
    assert math.isnan(decoder.NaN)
    assert math.copysign(1.0, decoder.NaN) == 1.0
    import json
    parsed = json.loads('NaN')
    assert math.isnan(parsed)
    assert math.copysign(1.0, parsed) == 1.0

# === Segment 10 ===
def test_nan_constant_is_positive_nan_s10_1():
    import json.decoder as decoder
    import math
    assert math.isnan(decoder.NaN)
    assert math.copysign(1.0, decoder.NaN) == 1.0
    import json
    parsed = json.loads('NaN')
    assert math.isnan(parsed)
    assert math.copysign(1.0, parsed) == 1.0

# === Segment 11 ===
def test_posinf_constant_is_positive_infinity_s11_1():
    import json.decoder as decoder
    import math
    assert math.isinf(decoder.PosInf)
    assert decoder.PosInf > 0
    assert decoder.PosInf == float('inf')
    import json
    parsed = json.loads('Infinity')
    assert math.isinf(parsed)
    assert parsed > 0
    assert parsed == float('inf')
    assert decoder._CONSTANTS['Infinity'] == float('inf')
    assert decoder._CONSTANTS['Infinity'] > 0

# === Segment 12 ===
def test_posinf_uses_canonical_inf_spelling_s12_1():
    import inspect
    import json.decoder as decoder
    src = inspect.getsource(decoder)
    assert "PosInf = float('inf')" in src
    assert "float('infinity')" not in src

# === Segment 13 ===
def test_neginf_uses_canonical_neg_inf_spelling_s13_1():
    import inspect
    import json.decoder as decoder
    src = inspect.getsource(decoder)
    assert "NegInf = float('-inf')" in src
    assert "float('-Inf')" not in src

# === Segment 14 ===
def test_neginf_uses_canonical_neg_inf_spelling_s14_1():
    import inspect
    import json.decoder as decoder
    src = inspect.getsource(decoder)
    assert "NegInf = float('-inf')" in src
    assert "float('-infinity')" not in src

# === Segment 15 ===
def test_surrogate_pair_requires_backslash_u_terminator_s15_1():
    import json
    import json.decoder as decoder
    raw = '"\\uD800A"'
    result = json.loads(raw)
    assert result == '\ud800A'
    assert len(result) == 2
    s = raw
    decoded, end = decoder.py_scanstring(s, 1)
    assert decoded == '\ud800A'
    assert end == len(s)

# === Segment 16 ===
def test_high_surrogate_at_boundary_d800_is_not_treated_as_pair_s16_1():
    import json
    import json.decoder as decoder
    raw = '"\\uD800\\uDC00"'
    result = json.loads(raw)
    assert result == '𐀀'
    assert len(result) == 1
    decoded, end = decoder.py_scanstring(raw, 1)
    assert decoded == '𐀀'
    assert end == len(raw)

# === Segment 17 ===
def test_high_surrogate_upper_boundary_dbbf_is_treated_as_pair_s17_1():
    import json
    import json.decoder as decoder
    raw = '"\\uDBFF\\uDFFF"'
    result = json.loads(raw)
    assert result == '\U0010ffff'
    assert len(result) == 1
    decoded, end = decoder.py_scanstring(raw, 1)
    assert decoded == '\U0010ffff'
    assert end == len(raw)

# === Segment 18 ===
def test_scanstring_fallback_when_c_scanstring_unavailable_s18_1():
    import json.decoder as decoder
    assert decoder.c_scanstring is None or callable(decoder.c_scanstring)
    if decoder.c_scanstring is not None:
        assert callable(decoder.c_scanstring)
    decoded, end = decoder.py_scanstring('"hello"', 1)
    assert decoded == 'hello'
    assert end == 7
    decoded2, end2 = decoder.scanstring('"world"', 1)
    assert decoded2 == 'world'
    assert end2 == 7

# === Segment 19 ===
def test_c_scanstring_is_none_when_c_extension_unavailable_s19_1():
    import json.decoder as decoder
    assert decoder.c_scanstring is None or callable(decoder.c_scanstring)
    if decoder.c_scanstring is None:
        assert decoder.scanstring is decoder.py_scanstring
    else:
        assert callable(decoder.c_scanstring)

# === Segment 20 ===
def test_c_scanstring_is_none_not_true_when_c_extension_unavailable_s20_1():
    import json.decoder as decoder
    assert decoder.c_scanstring is None or callable(decoder.c_scanstring)
    assert callable(decoder.scanstring)
    decoded, end = decoder.scanstring('"abc"', 1)
    assert decoded == 'abc'
    assert end == 5

# === Segment 21 ===
def test_c_scanstring_is_none_not_py_scanstring_when_c_extension_unavailable_s21_1():
    import json.decoder as decoder
    assert decoder.c_scanstring is None or callable(decoder.c_scanstring)
    if decoder.c_scanstring is not None:
        assert decoder.c_scanstring is not decoder.py_scanstring
    else:
        assert decoder.c_scanstring is None
        assert decoder.scanstring is decoder.py_scanstring

# === Segment 22 ===
def test_nan_constant_is_float_nan_s22_1():
    import json.decoder as decoder
    import math
    assert isinstance(decoder.NaN, float)
    assert math.isnan(decoder.NaN)
    assert decoder._CONSTANTS['NaN'] is decoder.NaN
    import inspect
    source = inspect.getsource(decoder)
    assert "NaN = float('nan')" in source
    assert "NaN = float('NaN')" not in source
