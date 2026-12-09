# === Segment 0 ===
import math
import re
import pytest
from json.decoder import JSONDecoder, JSONDecodeError, py_scanstring, scanstring, _decode_uXXXX, JSONObject, JSONArray, WHITESPACE, WHITESPACE_STR, BACKSLASH, _CONSTANTS

def test_json_decode_error_attributes_s0_1_s0_1():
    doc = 'line1\nline2 abc'
    pos = doc.index('abc')
    err = JSONDecodeError('bad thing', doc, pos)
    assert err.msg == 'bad thing'
    assert err.doc == doc
    assert err.pos == pos
    assert err.lineno == 2
    assert err.colno == pos - doc.rfind('\n', 0, pos)
    assert isinstance(err, ValueError)

def test_json_decode_error_message_format_s0_2_s0_2():
    doc = 'abc'
    err = JSONDecodeError('oops', doc, 1)
    assert 'oops' in str(err)
    assert 'line 1 column 2 (char 1)' in str(err)

def test_json_decode_error_reduce_roundtrip_s0_3_s0_3():
    doc = 'hello\nworld'
    err = JSONDecodeError('msg', doc, 3)
    cls, args = err.__reduce__()
    assert cls is JSONDecodeError
    assert args == ('msg', doc, 3)
    err2 = cls(*args)
    assert err2.msg == err.msg
    assert err2.doc == err.doc
    assert err2.pos == err.pos

def test_decode_uXXXX_valid_s0_4_s0_4():
    assert _decode_uXXXX('u0041', 0) == 65
    assert _decode_uXXXX('u00e9', 0) == 233
    assert _decode_uXXXX('uFFFF', 0) == 65535
    assert _decode_uXXXX('\\u0041', 1) == 65

def test_decode_uXXXX_invalid_raises_s0_5_s0_5():
    with pytest.raises(JSONDecodeError):
        _decode_uXXXX('uZZZZ', 0)

def test_py_scanstring_simple_s0_6_s0_6():
    s = '"hello"'
    result, end = py_scanstring(s, 1)
    assert result == 'hello'
    assert end == len(s)

def test_py_scanstring_escapes_s0_7_s0_7():
    s = '"a\\nb\\tc\\\\d\\"e"'
    result, end = py_scanstring(s, 1)
    assert result == 'a\nb\tc\\d"e'
    assert end == len(s)

def test_py_scanstring_unicode_escape_s0_8_s0_8():
    s = '"\\u0041\\u00e9"'
    result, end = py_scanstring(s, 1)
    assert result == 'Aé'
    assert end == len(s)

def test_py_scanstring_surrogate_pair_s0_9_s0_9():
    s = '"\\ud83d\\ude00"'
    result, end = py_scanstring(s, 1)
    assert result == '😀'
    assert end == len(s)

def test_py_scanstring_unterminated_s0_10_s0_10():
    with pytest.raises(JSONDecodeError):
        py_scanstring('"abc', 1)

def test_py_scanstring_invalid_escape_s0_11_s0_11():
    with pytest.raises(JSONDecodeError):
        py_scanstring('"\\x"', 1)

def test_py_scanstring_control_char_strict_s0_12_s0_12():
    with pytest.raises(JSONDecodeError):
        py_scanstring('"a\x01b"', 1, strict=True)

def test_py_scanstring_control_char_non_strict_s0_13_s0_13():
    result, end = py_scanstring('"a\x01b"', 1, strict=False)
    assert result == 'a\x01b'
    assert end == len('"a\x01b"')

def test_scanstring_alias_callable_s0_14_s0_14():
    result, end = scanstring('"hi"', 1)
    assert result == 'hi'
    assert end == 4

def _make_scan_once(decoder):
    return decoder.scan_once

def test_json_object_empty_s0_15_s0_15():
    dec = JSONDecoder()
    obj, end = JSONObject(('{}', 1), True, dec.scan_once, None, None)
    assert obj == {}
    assert end == 2

def test_json_object_simple_s0_16_s0_16():
    dec = JSONDecoder()
    s = '{"a": 1, "b": 2}'
    obj, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert obj == {'a': 1, 'b': 2}
    assert end == len(s)

def test_json_object_nested_s0_17_s0_17():
    dec = JSONDecoder()
    s = '{"a": {"b": [1, 2, 3]}}'
    obj, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert obj == {'a': {'b': [1, 2, 3]}}
    assert end == len(s)

def test_json_object_hook_s0_18_s0_18():
    dec = JSONDecoder()
    s = '{"a": 1}'
    obj, end = JSONObject((s, 1), True, dec.scan_once, lambda d: {'hooked': d}, None)
    assert obj == {'hooked': {'a': 1}}

def test_json_object_pairs_hook_s0_19_s0_19():
    dec = JSONDecoder()
    s = '{"a": 1, "b": 2}'
    obj, end = JSONObject((s, 1), True, dec.scan_once, None, lambda pairs: list(pairs))
    assert obj == [('a', 1), ('b', 2)]

def test_json_object_missing_colon_s0_20_s0_20():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONObject(('{"a" 1}', 1), True, dec.scan_once, None, None)

def test_json_object_missing_comma_s0_21_s0_21():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONObject(('{"a": 1 "b": 2}', 1), True, dec.scan_once, None, None)

def test_json_object_trailing_comma_s0_22_s0_22():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONObject(('{"a": 1,}', 1), True, dec.scan_once, None, None)

def test_json_object_bad_key_s0_23_s0_23():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONObject(('{a: 1}', 1), True, dec.scan_once, None, None)

def test_json_array_empty_s0_24_s0_24():
    dec = JSONDecoder()
    arr, end = JSONArray(('[]', 1), dec.scan_once)
    assert arr == []
    assert end == 2

def test_json_array_simple_s0_25_s0_25():
    dec = JSONDecoder()
    s = '[1, 2, 3]'
    arr, end = JSONArray((s, 1), dec.scan_once)
    assert arr == [1, 2, 3]
    assert end == len(s)

def test_json_array_nested_s0_26_s0_26():
    dec = JSONDecoder()
    s = '[[1, 2], {"a": 3}]'
    arr, end = JSONArray((s, 1), dec.scan_once)
    assert arr == [[1, 2], {'a': 3}]
    assert end == len(s)

def test_json_array_missing_comma_s0_27_s0_27():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONArray(('[1 2]', 1), dec.scan_once)

def test_json_array_trailing_comma_s0_28_s0_28():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONArray(('[1, 2,]', 1), dec.scan_once)

def test_decoder_defaults_s0_29_s0_29():
    dec = JSONDecoder()
    assert dec.object_hook is None
    assert dec.parse_float is float
    assert dec.parse_int is int
    assert dec.strict is True
    assert dec.object_pairs_hook is None
    assert dec.memo == {}

def test_decoder_decode_scalars_s0_30_s0_30():
    dec = JSONDecoder()
    assert dec.decode('null') is None
    assert dec.decode('true') is True
    assert dec.decode('false') is False
    assert dec.decode('42') == 42
    assert dec.decode('3.14') == 3.14
    assert dec.decode('"hello"') == 'hello'

def test_decoder_decode_constants_s0_31_s0_31():
    dec = JSONDecoder()
    assert math.isnan(dec.decode('NaN'))
    assert dec.decode('Infinity') == float('inf')
    assert dec.decode('-Infinity') == float('-inf')

def test_decoder_decode_containers_s0_32_s0_32():
    dec = JSONDecoder()
    assert dec.decode('[]') == []
    assert dec.decode('{}') == {}
    assert dec.decode('[1, 2, {"a": [true, null]}]') == [1, 2, {'a': [True, None]}]

def test_decoder_decode_whitespace_s0_33_s0_33():
    dec = JSONDecoder()
    assert dec.decode('  \t\n  [1, 2]  \r\n ') == [1, 2]

def test_decoder_decode_extra_data_s0_34_s0_34():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as excinfo:
        dec.decode('[1, 2] garbage')
    assert 'Extra data' in str(excinfo.value)

def test_decoder_decode_empty_raises_s0_35_s0_35():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode('')

def test_decoder_parse_int_s0_36_s0_36():
    dec = JSONDecoder(parse_int=lambda s: int(s) * 2)
    assert dec.decode('21') == 42

def test_decoder_parse_float_s0_37_s0_37():
    dec = JSONDecoder(parse_float=lambda s: float(s) + 1.0)
    assert dec.decode('1.5') == 2.5

def test_decoder_parse_constant_s0_38_s0_38():
    dec = JSONDecoder(parse_constant=lambda s: 'CONST:' + s)
    assert dec.decode('NaN') == 'CONST:NaN'
    assert dec.decode('Infinity') == 'CONST:Infinity'
    assert dec.decode('-Infinity') == 'CONST:-Infinity'

def test_decoder_object_hook_s0_39_s0_39():
    dec = JSONDecoder(object_hook=lambda d: {'wrapped': d})
    assert dec.decode('{"a": 1}') == {'wrapped': {'a': 1}}

def test_decoder_object_pairs_hook_s0_40_s0_40():
    dec = JSONDecoder(object_pairs_hook=lambda pairs: list(pairs))
    assert dec.decode('{"a": 1, "b": 2}') == [('a', 1), ('b', 2)]

def test_decoder_strict_false_allows_control_chars_s0_41_s0_41():
    dec = JSONDecoder(strict=False)
    assert dec.decode('"a\x01b"') == 'a\x01b'

def test_decoder_strict_true_rejects_control_chars_s0_42_s0_42():
    dec = JSONDecoder(strict=True)
    with pytest.raises(JSONDecodeError):
        dec.decode('"a\x01b"')

def test_decoder_memo_reuses_keys_s0_43_s0_43():
    dec = JSONDecoder()
    s = '{"key": 1, "key": 2}'
    obj, end = JSONObject((s, 1), True, dec.scan_once, None, None, memo=dec.memo)
    assert obj == {'key': 2}
    assert 'key' in dec.memo

def test_raw_decode_returns_end_index_s0_44_s0_44():
    dec = JSONDecoder()
    obj, end = dec.raw_decode('[1, 2] trailing')
    assert obj == [1, 2]
    assert end == len('[1, 2]')

def test_raw_decode_with_idx_s0_45_s0_45():
    dec = JSONDecoder()
    s = '   [1, 2]'
    obj, end = dec.raw_decode(s, idx=3)
    assert obj == [1, 2]
    assert end == len(s)

def test_raw_decode_empty_raises_s0_46_s0_46():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.raw_decode('')

def test_raw_decode_invalid_raises_s0_47_s0_47():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.raw_decode('not json')

def test_constants_mapping_s0_48_s0_48():
    assert math.isnan(_CONSTANTS['NaN'])
    assert _CONSTANTS['Infinity'] == float('inf')
    assert _CONSTANTS['-Infinity'] == float('-inf')

def test_backslash_mapping_s0_49_s0_49():
    assert BACKSLASH['"'] == '"'
    assert BACKSLASH['\\'] == '\\'
    assert BACKSLASH['/'] == '/'
    assert BACKSLASH['b'] == '\x08'
    assert BACKSLASH['f'] == '\x0c'
    assert BACKSLASH['n'] == '\n'
    assert BACKSLASH['r'] == '\r'
    assert BACKSLASH['t'] == '\t'

def test_whitespace_regex_s0_50_s0_50():
    assert WHITESPACE.match(' \t\n\r').end() == 4
    assert WHITESPACE.match('abc').end() == 0
    assert WHITESPACE_STR == ' \t\n\r'
import math
import re
import pytest
from json import decoder
from json.decoder import JSONDecoder, JSONDecodeError, py_scanstring, scanstring, _decode_uXXXX, JSONObject, JSONArray

def test_decode_error_attributes_and_message_s1_1_s0_51():
    doc = 'line1\nline2\nbad'
    pos = doc.index('bad')
    err = JSONDecodeError('boom', doc, pos)
    assert err.msg == 'boom'
    assert err.doc == doc
    assert err.pos == pos
    assert err.lineno == 3
    assert err.colno == 1
    assert 'line 3 column 1' in str(err)
    assert isinstance(err, ValueError)

def test_decode_error_reduce_roundtrip_s1_2_s0_52():
    doc = 'abc\ndef'
    err = JSONDecodeError('oops', doc, 5)
    cls, args = err.__reduce__()
    assert cls is JSONDecodeError
    assert args == ('oops', doc, 5)
    err2 = cls(*args)
    assert err2.msg == err.msg
    assert err2.doc == err.doc
    assert err2.pos == err.pos

def test_decode_error_colno_after_newline_s1_3_s0_53():
    doc = 'a\nbbbb'
    err = JSONDecodeError('x', doc, 4)
    assert err.lineno == 2
    assert err.colno == 3

def test_decode_uXXXX_valid_s1_4_s0_54():
    assert _decode_uXXXX('\\u0041', 1) == 65
    assert _decode_uXXXX('\\uFFFF', 1) == 65535
    assert _decode_uXXXX('\\uabcd', 1) == 43981

def test_decode_uXXXX_invalid_raises_s1_5_s0_55():
    with pytest.raises(JSONDecodeError) as ei:
        _decode_uXXXX('\\uZZZZ', 1)
    assert 'Invalid \\uXXXX escape' in ei.value.msg

def test_decode_uXXXX_short_raises_s1_6_s0_56():
    with pytest.raises(JSONDecodeError):
        _decode_uXXXX('\\u12', 1)

def test_py_scanstring_simple_s1_7_s0_57():
    s = '"hello"'
    result, end = py_scanstring(s, 1)
    assert result == 'hello'
    assert end == len(s)

def test_py_scanstring_escapes_s1_8_s0_58():
    s = '"a\\nb\\tc\\\\d\\"e"'
    result, end = py_scanstring(s, 1)
    assert result == 'a\nb\tc\\d"e'
    assert end == len(s)

def test_py_scanstring_unicode_escape_s1_9_s0_59():
    s = '"\\u0041\\u0042"'
    result, end = py_scanstring(s, 1)
    assert result == 'AB'
    assert end == len(s)

def test_py_scanstring_surrogate_pair_s1_10_s0_60():
    s = '"\\ud83d\\ude00"'
    result, end = py_scanstring(s, 1)
    assert result == '😀'
    assert end == len(s)

def test_py_scanstring_unterminated_s1_11_s0_61():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"abc', 1)
    assert 'Unterminated string' in ei.value.msg

def test_py_scanstring_invalid_escape_s1_12_s0_62():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"\\x"', 1)
    assert 'Invalid \\escape' in ei.value.msg

def test_py_scanstring_control_char_strict_s1_13_s0_63():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"a\x01b"', 1, strict=True)
    assert 'Invalid control character' in ei.value.msg

def test_py_scanstring_control_char_non_strict_s1_14_s0_64():
    result, end = py_scanstring('"a\x01b"', 1, strict=False)
    assert result == 'a\x01b'
    assert end == len('"a\x01b"')

def test_py_scanstring_trailing_backslash_s1_15_s0_65():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"abc\\', 1)
    assert 'Unterminated string' in ei.value.msg

def test_jsonobject_empty_s1_16_s0_66():
    dec = JSONDecoder()
    result, end = JSONObject(('{}', 1), True, dec.scan_once, None, None)
    assert result == {}
    assert end == 2

def test_jsonobject_simple_s1_17_s0_67():
    dec = JSONDecoder()
    result, end = JSONObject(('{"a": 1}', 1), True, dec.scan_once, None, None)
    assert result == {'a': 1}
    assert end == len('{"a": 1}')

def test_jsonobject_object_hook_s1_18_s0_68():
    dec = JSONDecoder()
    hook = lambda d: {'wrapped': d}
    result, end = JSONObject(('{"a": 1}', 1), True, dec.scan_once, hook, None)
    assert result == {'wrapped': {'a': 1}}

def test_jsonobject_object_pairs_hook_s1_19_s0_69():
    dec = JSONDecoder()
    hook = lambda pairs: list(pairs)
    result, end = JSONObject(('{"a": 1, "b": 2}', 1), True, dec.scan_once, None, hook)
    assert result == [('a', 1), ('b', 2)]

def test_jsonobject_pairs_hook_empty_s1_20_s0_70():
    dec = JSONDecoder()
    hook = lambda pairs: ('pairs', pairs)
    result, end = JSONObject(('{}', 1), True, dec.scan_once, None, hook)
    assert result == ('pairs', [])

def test_jsonobject_missing_colon_s1_21_s0_71():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a" 1}', 1), True, dec.scan_once, None, None)
    assert "Expecting ':' delimiter" in ei.value.msg

def test_jsonobject_missing_comma_s1_22_s0_72():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a": 1 "b": 2}', 1), True, dec.scan_once, None, None)
    assert "Expecting ',' delimiter" in ei.value.msg

def test_jsonobject_trailing_comma_s1_23_s0_73():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a": 1,}', 1), True, dec.scan_once, None, None)
    assert 'Illegal trailing comma' in ei.value.msg

def test_jsonobject_bad_property_name_s1_24_s0_74():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{1: 2}', 1), True, dec.scan_once, None, None)
    assert 'Expecting property name' in ei.value.msg

def test_jsonobject_memo_reuse_s1_25_s0_75():
    dec = JSONDecoder()
    memo = {}
    JSONObject(('{"key": 1}', 1), True, dec.scan_once, None, None, memo=memo)
    assert 'key' in memo
    assert memo['key'] == 'key'

def test_jsonarray_empty_s1_26_s0_76():
    dec = JSONDecoder()
    result, end = JSONArray(('[]', 1), dec.scan_once)
    assert result == []
    assert end == 2

def test_jsonarray_simple_s1_27_s0_77():
    dec = JSONDecoder()
    result, end = JSONArray(('[1, 2, 3]', 1), dec.scan_once)
    assert result == [1, 2, 3]
    assert end == len('[1, 2, 3]')

def test_jsonarray_trailing_comma_s1_28_s0_78():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(('[1, 2,]', 1), dec.scan_once)
    assert 'Illegal trailing comma' in ei.value.msg

def test_jsonarray_missing_comma_s1_29_s0_79():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(('[1 2]', 1), dec.scan_once)
    assert "Expecting ',' delimiter" in ei.value.msg

def test_jsonarray_expecting_value_s1_30_s0_80():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(('[,]', 1), dec.scan_once)
    assert 'Expecting value' in ei.value.msg

def test_decoder_defaults_s1_31_s0_81():
    dec = JSONDecoder()
    assert dec.object_hook is None
    assert dec.object_pairs_hook is None
    assert dec.strict is True
    assert dec.parse_float is float
    assert dec.parse_int is int

def test_decoder_parse_float_s1_32_s0_82():
    dec = JSONDecoder(parse_float=lambda s: ('F', s))
    assert dec.decode('1.5') == ('F', '1.5')

def test_decoder_parse_int_s1_33_s0_83():
    dec = JSONDecoder(parse_int=lambda s: ('I', s))
    assert dec.decode('42') == ('I', '42')

def test_decoder_parse_constant_s1_34_s0_84():
    dec = JSONDecoder(parse_constant=lambda s: ('C', s))
    assert dec.decode('NaN') == ('C', 'NaN')
    assert dec.decode('Infinity') == ('C', 'Infinity')
    assert dec.decode('-Infinity') == ('C', '-Infinity')

def test_decoder_constants_default_s1_35_s0_85():
    dec = JSONDecoder()
    assert math.isnan(dec.decode('NaN'))
    assert dec.decode('Infinity') == float('inf')
    assert dec.decode('-Infinity') == float('-inf')

def test_decoder_extra_data_s1_36_s0_86():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.decode('1 2')
    assert 'Extra data' in ei.value.msg

def test_decoder_whitespace_around_s1_37_s0_87():
    dec = JSONDecoder()
    assert dec.decode('  \t\n 42 \r\n ') == 42

def test_decoder_empty_string_s1_38_s0_88():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.decode('')
    assert 'Expecting value' in ei.value.msg

def test_decoder_raw_decode_with_idx_s1_39_s0_89():
    dec = JSONDecoder()
    obj, end = dec.raw_decode('xx[1, 2]yy', idx=2)
    assert obj == [1, 2]
    assert end == 8

def test_decoder_raw_decode_stop_iteration_s1_40_s0_90():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.raw_decode('')
    assert 'Expecting value' in ei.value.msg

def test_decoder_strict_false_control_chars_s1_41_s0_91():
    dec = JSONDecoder(strict=False)
    assert dec.decode('"a\x01b"') == 'a\x01b'

def test_decoder_strict_true_control_chars_s1_42_s0_92():
    dec = JSONDecoder(strict=True)
    with pytest.raises(JSONDecodeError):
        dec.decode('"a\x01b"')

def test_decoder_nested_structures_s1_43_s0_93():
    dec = JSONDecoder()
    doc = '{"a": [1, {"b": [true, false, null]}], "c": "x"}'
    assert dec.decode(doc) == {'a': [1, {'b': [True, False, None]}], 'c': 'x'}

def test_decoder_object_pairs_hook_preserves_order_s1_44_s0_94():
    dec = JSONDecoder(object_pairs_hook=lambda p: p)
    result = dec.decode('{"z": 1, "a": 2, "m": 3}')
    assert result == [('z', 1), ('a', 2), ('m', 3)]

def test_decoder_object_hook_called_s1_45_s0_95():
    calls = []

    def hook(d):
        calls.append(d)
        return d
    dec = JSONDecoder(object_hook=hook)
    dec.decode('{"a": {"b": 1}}')
    assert len(calls) == 2

def test_decoder_unicode_surrogate_pair_s1_46_s0_96():
    dec = JSONDecoder()
    assert dec.decode('"\\ud83d\\ude00"') == '😀'

def test_decoder_invalid_unicode_escape_s1_47_s0_97():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.decode('"\\uZZZZ"')
    assert 'Invalid \\uXXXX escape' in ei.value.msg

def test_decoder_scanstring_is_module_scanstring_s1_48_s0_98():
    dec = JSONDecoder()
    assert dec.parse_string is scanstring

def test_decoder_memo_populated_via_jsonobject_s1_49_s0_99():
    dec = JSONDecoder()
    memo = {}
    JSONObject(('{"shared_key": 1}', 1), True, dec.scan_once, None, None, memo=memo)
    assert 'shared_key' in memo
    assert memo['shared_key'] == 'shared_key'

def test_decoder_illegal_trailing_comma_object_s1_50_s0_100():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.decode('{"a": 1,}')
    assert 'Illegal trailing comma' in ei.value.msg

def test_decoder_illegal_trailing_comma_array_s1_51_s0_101():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.decode('[1, 2,]')
    assert 'Illegal trailing comma' in ei.value.msg

def test_decoder_whitespace_only_s1_52_s0_102():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode('   \n\t  ')

def test_decoder_negative_number_s1_53_s0_103():
    dec = JSONDecoder()
    assert dec.decode('-3.14') == -3.14

def test_decoder_exponent_s1_54_s0_104():
    dec = JSONDecoder()
    assert dec.decode('1e3') == 1000.0
    assert dec.decode('1E-2') == 0.01

def test_decoder_deeply_nested_s1_55_s0_105():
    dec = JSONDecoder()
    doc = '[' * 50 + '1' + ']' * 50
    result = dec.decode(doc)
    for _ in range(50):
        assert isinstance(result, list)
        result = result[0]
    assert result == 1

# === Segment 1 ===
import pytest
from json.decoder import JSONDecoder, _CONSTANTS

def test_decoder_parse_constant_unknown_key_raises_keyerror_s1_1():
    dec = JSONDecoder()
    with pytest.raises(KeyError):
        dec.parse_constant('NotAConstant')
