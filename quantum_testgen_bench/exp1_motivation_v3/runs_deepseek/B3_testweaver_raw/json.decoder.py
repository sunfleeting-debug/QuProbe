# === Segment 0 ===
import math
import pytest
from json.decoder import JSONDecoder, JSONDecodeError, JSONObject, JSONArray, py_scanstring, scanstring, _decode_uXXXX, _CONSTANTS

def test_decode_integer_s0_1():
    assert JSONDecoder().decode('42') == 42

def test_decode_negative_integer_s0_2():
    assert JSONDecoder().decode('-17') == -17

def test_decode_float_s0_3():
    assert JSONDecoder().decode('3.5') == 3.5

def test_decode_exponent_float_s0_4():
    assert JSONDecoder().decode('1e3') == 1000.0

def test_decode_true_false_null_s0_5():
    dec = JSONDecoder()
    assert dec.decode('true') is True
    assert dec.decode('false') is False
    assert dec.decode('null') is None

def test_decode_string_simple_s0_6():
    assert JSONDecoder().decode('"hello"') == 'hello'

def test_decode_string_with_escapes_s0_7():
    assert JSONDecoder().decode('"a\\nb\\tc"') == 'a\nb\tc'

def test_decode_string_with_unicode_escape_s0_8():
    assert JSONDecoder().decode('"\\u0041"') == 'A'

def test_decode_string_with_surrogate_pair_s0_9():
    assert JSONDecoder().decode('"\\ud83d\\ude00"') == '😀'

def test_decode_empty_string_s0_10():
    assert JSONDecoder().decode('""') == ''

def test_decode_empty_array_s0_11():
    assert JSONDecoder().decode('[]') == []

def test_decode_array_of_values_s0_12():
    assert JSONDecoder().decode('[1, 2, 3]') == [1, 2, 3]

def test_decode_nested_array_s0_13():
    assert JSONDecoder().decode('[[1], [2, [3]]]') == [[1], [2, [3]]]

def test_decode_empty_object_s0_14():
    assert JSONDecoder().decode('{}') == {}

def test_decode_simple_object_s0_15():
    assert JSONDecoder().decode('{"a": 1, "b": 2}') == {'a': 1, 'b': 2}

def test_decode_nested_object_s0_16():
    doc = '{"a": {"b": {"c": [1, 2, 3]}}}'
    assert JSONDecoder().decode(doc) == {'a': {'b': {'c': [1, 2, 3]}}}

def test_decode_object_with_whitespace_s0_17():
    assert JSONDecoder().decode('  {  "a"  :  1  }  ') == {'a': 1}

def test_decode_array_with_whitespace_s0_18():
    assert JSONDecoder().decode('  [ 1 , 2 , 3 ]  ') == [1, 2, 3]

def test_decode_nan_constant_s0_19():
    result = JSONDecoder().decode('NaN')
    assert isinstance(result, float)
    assert math.isnan(result)

def test_decode_infinity_constant_s0_20():
    assert JSONDecoder().decode('Infinity') == float('inf')

def test_decode_negative_infinity_constant_s0_21():
    assert JSONDecoder().decode('-Infinity') == float('-inf')

def test_object_hook_s0_22():

    def hook(d):
        return sorted(d.items())
    dec = JSONDecoder(object_hook=hook)
    assert dec.decode('{"b": 2, "a": 1}') == [('a', 1), ('b', 2)]

def test_object_pairs_hook_s0_23():

    def pairs_hook(pairs):
        return pairs
    dec = JSONDecoder(object_pairs_hook=pairs_hook)
    assert dec.decode('{"a": 1, "b": 2}') == [('a', 1), ('b', 2)]

def test_object_pairs_hook_empty_object_s0_24():
    dec = JSONDecoder(object_pairs_hook=lambda pairs: pairs)
    assert dec.decode('{}') == []

def test_parse_float_custom_s0_25():
    dec = JSONDecoder(parse_float=lambda s: ('F', s))
    assert dec.decode('1.5') == ('F', '1.5')

def test_parse_int_custom_s0_26():
    dec = JSONDecoder(parse_int=lambda s: ('I', s))
    assert dec.decode('42') == ('I', '42')

def test_parse_constant_custom_s0_27():
    dec = JSONDecoder(parse_constant=lambda s: 'CONST:' + s)
    assert dec.decode('NaN') == 'CONST:NaN'
    assert dec.decode('Infinity') == 'CONST:Infinity'
    assert dec.decode('-Infinity') == 'CONST:-Infinity'

def test_raw_decode_returns_end_index_s0_28():
    obj, end = JSONDecoder().raw_decode('123abc')
    assert obj == 123
    assert end == 3

def test_raw_decode_with_idx_s0_29():
    obj, end = JSONDecoder().raw_decode('xx[1, 2]', idx=2)
    assert obj == [1, 2]
    assert end == 8

def test_raw_decode_leading_whitespace_not_skipped_s0_30():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().raw_decode('   1')

def test_decode_extra_data_raises_s0_31():
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONDecoder().decode('1 2')
    assert 'Extra data' in str(excinfo.value)

def test_decode_empty_string_raises_s0_32():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('')

def test_decode_invalid_token_raises_s0_33():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('tru')

def test_decode_unterminated_string_raises_s0_34():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('"abc')

def test_decode_invalid_escape_raises_s0_35():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('"\\x"')

def test_decode_invalid_unicode_escape_raises_s0_36():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('"\\uZZZZ"')

def test_decode_object_missing_colon_raises_s0_37():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('{"a" 1}')

def test_decode_object_missing_comma_raises_s0_38():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('{"a": 1 "b": 2}')

def test_decode_array_missing_comma_raises_s0_39():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('[1 2]')

def test_decode_object_trailing_comma_raises_s0_40():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('{"a": 1,}')

def test_decode_array_trailing_comma_raises_s0_41():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('[1, 2,]')

def test_decode_object_unquoted_key_raises_s0_42():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('{a: 1}')

def test_decode_control_character_strict_raises_s0_43():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('"a\x01b"')

def test_decode_control_character_non_strict_allowed_s0_44():
    dec = JSONDecoder(strict=False)
    assert dec.decode('"a\x01b"') == 'a\x01b'

def test_json_decode_error_attributes_s0_45():
    doc = '{"a": 1,\n "b": }'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONDecoder().decode(doc)
    err = excinfo.value
    assert err.doc == doc
    assert isinstance(err.pos, int)
    assert err.lineno == 2
    assert err.colno >= 1
    assert err.msg

def test_json_decode_error_is_value_error_s0_46():
    assert issubclass(JSONDecodeError, ValueError)

def test_json_decode_error_reduce_roundtrip_s0_47():
    doc = 'bad'
    err = JSONDecodeError('msg', doc, 1)
    cls, args = err.__reduce__()
    assert cls is JSONDecodeError
    assert args == ('msg', doc, 1)
    err2 = cls(*args)
    assert err2.msg == err.msg
    assert err2.doc == err.doc
    assert err2.pos == err.pos

def test_py_scanstring_simple_s0_48():
    s = '"hello"'
    result, end = py_scanstring(s, 1)
    assert result == 'hello'
    assert end == len(s)

def test_py_scanstring_with_escapes_s0_49():
    s = '"a\\nb"'
    result, end = py_scanstring(s, 1)
    assert result == 'a\nb'
    assert end == len(s)

def test_py_scanstring_unicode_escape_s0_50():
    s = '"\\u0041"'
    result, end = py_scanstring(s, 1)
    assert result == 'A'
    assert end == len(s)

def test_py_scanstring_unterminated_raises_s0_51():
    with pytest.raises(JSONDecodeError):
        py_scanstring('"abc', 1)

def test_py_scanstring_invalid_escape_raises_s0_52():
    with pytest.raises(JSONDecodeError):
        py_scanstring('"\\q"', 1)

def test_scanstring_matches_py_scanstring_s0_53():
    samples = ['"hello"', '"a\\nb\\tc"', '"\\u0041\\u0042"', '"\\ud83d\\ude00"', '""']
    for s in samples:
        assert scanstring(s, 1) == py_scanstring(s, 1)

def test_decode_uXXXX_valid_s0_54():
    assert _decode_uXXXX('\\u0041', 1) == 65

def test_decode_uXXXX_invalid_raises_s0_55():
    with pytest.raises(JSONDecodeError):
        _decode_uXXXX('\\uZZZZ', 1)

def test_json_object_direct_s0_56():
    dec = JSONDecoder()
    result, end = JSONObject(('{"a": 1}', 1), True, dec.scan_once, None, None)
    assert result == {'a': 1}
    assert end == len('{"a": 1}')

def test_json_object_empty_direct_s0_57():
    dec = JSONDecoder()
    result, end = JSONObject(('{}', 1), True, dec.scan_once, None, None)
    assert result == {}
    assert end == 2

def test_json_array_direct_s0_58():
    dec = JSONDecoder()
    result, end = JSONArray(('[1, 2, 3]', 1), dec.scan_once)
    assert result == [1, 2, 3]
    assert end == len('[1, 2, 3]')

def test_json_array_empty_direct_s0_59():
    dec = JSONDecoder()
    result, end = JSONArray(('[]', 1), dec.scan_once)
    assert result == []
    assert end == 2

def test_constants_mapping_s0_60():
    assert math.isnan(_CONSTANTS['NaN'])
    assert _CONSTANTS['Infinity'] == float('inf')
    assert _CONSTANTS['-Infinity'] == float('-inf')

def test_decode_complex_document_s0_61():
    doc = '{"name": "test", "values": [1, 2.5, true, false, null], "nested": {"x": [{"y": 1}]}}'
    expected = {'name': 'test', 'values': [1, 2.5, True, False, None], 'nested': {'x': [{'y': 1}]}}
    assert JSONDecoder().decode(doc) == expected

def test_decoder_reusable_s0_62():
    dec = JSONDecoder()
    assert dec.decode('[1, 2]') == [1, 2]
    assert dec.decode('{"a": 1}') == {'a': 1}
    assert dec.decode('true') is True

# === Segment 1 ===
import math
import pickle
import re
import pytest
from json.decoder import JSONDecoder, JSONDecodeError, JSONObject, JSONArray, py_scanstring, _decode_uXXXX, _CONSTANTS, scanstring

def test_decode_error_lineno_colno_multiline_s1_1():
    doc = 'line1\nline2\nline3'
    pos = doc.index('line3')
    err = JSONDecodeError('boom', doc, pos)
    assert err.lineno == 3
    assert err.colno == 1
    assert err.pos == pos
    assert err.msg == 'boom'
    assert err.doc is doc
    assert 'line 3 column 1' in str(err)

def test_decode_error_colno_after_newline_s1_2():
    doc = 'abc\ndefgh'
    pos = doc.index('g')
    err = JSONDecodeError('x', doc, pos)
    assert err.lineno == 2
    assert err.colno == 4

def test_decode_error_reduce_roundtrip_s1_3():
    doc = 'hello\nworld'
    err = JSONDecodeError('msg', doc, 7)
    cls, args = err.__reduce__()
    assert cls is JSONDecodeError
    assert args == ('msg', doc, 7)
    err2 = cls(*args)
    assert err2.msg == err.msg
    assert err2.doc == err.doc
    assert err2.pos == err.pos
    assert err2.lineno == err.lineno
    assert err2.colno == err.colno

def test_decode_error_is_value_error_s1_4():
    err = JSONDecodeError('m', 'd', 0)
    assert isinstance(err, ValueError)

def test_decode_error_pickle_roundtrip_s1_5():
    err = JSONDecodeError('m', 'a\nb', 2)
    restored = pickle.loads(pickle.dumps(err))
    assert restored.msg == err.msg
    assert restored.doc == err.doc
    assert restored.pos == err.pos
    assert str(restored) == str(err)

def test_decode_uXXXX_valid_s1_6():
    assert _decode_uXXXX('\\u0041', 0) == 65
    assert _decode_uXXXX('\\uFFFF', 0) == 65535
    assert _decode_uXXXX('\\uabcd', 0) == 43981

def test_decode_uXXXX_invalid_raises_s1_7():
    with pytest.raises(JSONDecodeError) as ei:
        _decode_uXXXX('\\uZZZZ', 0)
    assert 'Invalid \\uXXXX escape' in ei.value.msg

def test_decode_uXXXX_short_raises_s1_8():
    with pytest.raises(JSONDecodeError):
        _decode_uXXXX('\\u12', 0)

def test_py_scanstring_basic_s1_9():
    s = '"hello"'
    result, end = py_scanstring(s, 1)
    assert result == 'hello'
    assert end == len(s)

def test_py_scanstring_escapes_s1_10():
    s = '"a\\nb\\tc\\\\d\\"e"'
    result, end = py_scanstring(s, 1)
    assert result == 'a\nb\tc\\d"e'
    assert end == len(s)

def test_py_scanstring_unicode_escape_s1_11():
    s = '"\\u0041\\u0042"'
    result, end = py_scanstring(s, 1)
    assert result == 'AB'
    assert end == len(s)

def test_py_scanstring_surrogate_pair_s1_12():
    s = '"\\ud83d\\ude00"'
    result, end = py_scanstring(s, 1)
    assert result == '😀'
    assert end == len(s)

def test_py_scanstring_lone_high_surrogate_s1_13():
    s = '"\\ud83d"'
    result, end = py_scanstring(s, 1)
    assert result == '\ud83d'
    assert end == len(s)

def test_py_scanstring_unterminated_s1_14():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"abc', 1)
    assert 'Unterminated string' in ei.value.msg

def test_py_scanstring_unterminated_after_backslash_s1_15():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"abc\\', 1)
    assert 'Unterminated string' in ei.value.msg

def test_py_scanstring_invalid_escape_s1_16():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"\\x"', 1)
    assert 'Invalid \\escape' in ei.value.msg

def test_py_scanstring_control_char_strict_s1_17():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"a\x01b"', 1, strict=True)
    assert 'Invalid control character' in ei.value.msg

def test_py_scanstring_control_char_non_strict_s1_18():
    result, end = py_scanstring('"a\x01b"', 1, strict=False)
    assert result == 'a\x01b'
    assert end == len('"a\x01b"')

def test_py_scanstring_empty_s1_19():
    result, end = py_scanstring('""', 1)
    assert result == ''
    assert end == 2

def test_py_scanstring_forward_slash_escape_s1_20():
    result, end = py_scanstring('"a\\/b"', 1)
    assert result == 'a/b'

def _make_scan_once(decoder):
    return decoder.scan_once

def test_jsonobject_empty_with_pairs_hook_s1_21():
    dec = JSONDecoder(object_pairs_hook=lambda pairs: ('pairs', pairs))
    scan_once = dec.scan_once
    result, end = JSONObject(('{}', 1), True, scan_once, None, dec.object_pairs_hook)
    assert result == ('pairs', [])
    assert end == 2

def test_jsonobject_empty_with_object_hook_s1_22():
    dec = JSONDecoder(object_hook=lambda d: ('obj', d))
    scan_once = dec.scan_once
    result, end = JSONObject(('{}', 1), True, scan_once, dec.object_hook, None)
    assert result == ('obj', {})
    assert end == 2

def test_jsonobject_empty_plain_s1_23():
    dec = JSONDecoder()
    result, end = JSONObject(('{}', 1), True, dec.scan_once, None, None)
    assert result == {}
    assert end == 2

def test_jsonobject_whitespace_before_close_s1_24():
    dec = JSONDecoder()
    result, end = JSONObject(('{   }', 1), True, dec.scan_once, None, None)
    assert result == {}
    assert end == 6

def test_jsonobject_missing_colon_s1_25():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a" 1}', 1), True, dec.scan_once, None, None)
    assert "Expecting ':' delimiter" in ei.value.msg

def test_jsonobject_missing_comma_s1_26():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a": 1 "b": 2}', 1), True, dec.scan_once, None, None)
    assert "Expecting ',' delimiter" in ei.value.msg

def test_jsonobject_trailing_comma_s1_27():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a": 1,}', 1), True, dec.scan_once, None, None)
    assert 'Illegal trailing comma' in ei.value.msg

def test_jsonobject_expecting_property_name_s1_28():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{1: 2}', 1), True, dec.scan_once, None, None)
    assert 'Expecting property name' in ei.value.msg

def test_jsonobject_expecting_value_s1_29():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a": }', 1), True, dec.scan_once, None, None)
    assert 'Expecting value' in ei.value.msg

def test_jsonobject_memo_reuse_s1_30():
    dec = JSONDecoder()
    memo = {}
    result, _ = JSONObject(('{"key": 1}', 1), True, dec.scan_once, None, None, memo=memo)
    assert result == {'key': 1}
    assert 'key' in memo

def test_jsonobject_pairs_hook_ordering_s1_31():
    seen = []

    def hook(pairs):
        seen.append(list(pairs))
        return dict(pairs)
    dec = JSONDecoder(object_pairs_hook=hook)
    result, _ = JSONObject(('{"a": 1, "b": 2}', 1), True, dec.scan_once, None, hook)
    assert result == {'a': 1, 'b': 2}
    assert seen == [[('a', 1), ('b', 2)]]

def test_jsonarray_empty_s1_32():
    dec = JSONDecoder()
    result, end = JSONArray(('[]', 1), dec.scan_once)
    assert result == []
    assert end == 2

def test_jsonarray_whitespace_empty_s1_33():
    dec = JSONDecoder()
    result, end = JSONArray(('[   ]', 1), dec.scan_once)
    assert result == []
    assert end == 6

def test_jsonarray_missing_comma_s1_34():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(('[1 2]', 1), dec.scan_once)
    assert "Expecting ',' delimiter" in ei.value.msg

def test_jsonarray_trailing_comma_s1_35():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(('[1,]', 1), dec.scan_once)
    assert 'Illegal trailing comma' in ei.value.msg

def test_jsonarray_expecting_value_s1_36():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(('[,]', 1), dec.scan_once)
    assert 'Expecting value' in ei.value.msg

def test_jsonarray_nested_s1_37():
    dec = JSONDecoder()
    result, end = JSONArray(('[[1,2],[3]]', 1), dec.scan_once)
    assert result == [[1, 2], [3]]
    assert end == len('[[1,2],[3]]')

def test_decoder_parse_float_custom_s1_38():
    dec = JSONDecoder(parse_float=lambda s: ('F', s))
    assert dec.decode('1.5') == ('F', '1.5')

def test_decoder_parse_int_custom_s1_39():
    dec = JSONDecoder(parse_int=lambda s: ('I', s))
    assert dec.decode('42') == ('I', '42')

def test_decoder_parse_constant_custom_s1_40():
    dec = JSONDecoder(parse_constant=lambda s: ('C', s))
    assert dec.decode('NaN') == ('C', 'NaN')
    assert dec.decode('Infinity') == ('C', 'Infinity')
    assert dec.decode('-Infinity') == ('C', '-Infinity')

def test_decoder_parse_constant_default_nan_s1_41():
    dec = JSONDecoder()
    result = dec.decode('NaN')
    assert isinstance(result, float)
    assert math.isnan(result)

def test_decoder_parse_constant_default_inf_s1_42():
    dec = JSONDecoder()
    assert dec.decode('Infinity') == float('inf')
    assert dec.decode('-Infinity') == float('-inf')

def test_decoder_object_hook_s1_43():
    dec = JSONDecoder(object_hook=lambda d: {'wrapped': d})
    assert dec.decode('{"a": 1}') == {'wrapped': {'a': 1}}

def test_decoder_object_pairs_hook_s1_44():
    dec = JSONDecoder(object_pairs_hook=lambda pairs: list(pairs))
    assert dec.decode('{"a": 1, "b": 2}') == [('a', 1), ('b', 2)]

def test_decoder_strict_false_control_char_s1_45():
    dec = JSONDecoder(strict=False)
    assert dec.decode('"a\x01b"') == 'a\x01b'

def test_decoder_strict_true_control_char_s1_46():
    dec = JSONDecoder(strict=True)
    with pytest.raises(JSONDecodeError):
        dec.decode('"a\x01b"')

def test_decode_extra_data_s1_47():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.decode('1 2')
    assert 'Extra data' in ei.value.msg

def test_decode_leading_whitespace_s1_48():
    dec = JSONDecoder()
    assert dec.decode('   \n\t 42  ') == 42

def test_raw_decode_returns_end_index_s1_49():
    dec = JSONDecoder()
    obj, end = dec.raw_decode('42 rest')
    assert obj == 42
    assert end == 2

def test_raw_decode_with_idx_s1_50():
    dec = JSONDecoder()
    obj, end = dec.raw_decode('xx42', idx=2)
    assert obj == 42
    assert end == 4

def test_raw_decode_expecting_value_s1_51():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.raw_decode('')
    assert 'Expecting value' in ei.value.msg

def test_decode_empty_string_s1_52():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode('')

def test_decode_only_whitespace_s1_53():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        dec.decode('   ')

def test_scanstring_alias_works_s1_54():
    result, end = scanstring('"hi"', 1)
    assert result == 'hi'
    assert end == 4

def test_constants_mapping_s1_55():
    assert math.isnan(_CONSTANTS['NaN'])
    assert _CONSTANTS['Infinity'] == float('inf')
    assert _CONSTANTS['-Infinity'] == float('-inf')

def test_decode_nested_structures_s1_56():
    dec = JSONDecoder()
    doc = '{"a": [1, 2, {"b": [true, false, null]}], "c": "x"}'
    result = dec.decode(doc)
    assert result == {'a': [1, 2, {'b': [True, False, None]}], 'c': 'x'}

def test_decode_unicode_surrogate_in_document_s1_57():
    dec = JSONDecoder()
    result = dec.decode('"\\ud83d\\ude00"')
    assert result == '😀'

def test_decode_deeply_nested_arrays_s1_58():
    dec = JSONDecoder()
    doc = '[' * 50 + ']' * 50
    result = dec.decode(doc)
    for _ in range(50):
        assert isinstance(result, list)
        result = result[0] if result else None
    assert result is None

# === Segment 2 ===
import json
import pytest
from json.decoder import JSONDecoder, JSONDecodeError

def test_decode_raises_jsondecodeerror_on_invalid_input_s2_1():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('{invalid json')

def test_decode_raises_jsondecodeerror_on_trailing_data_s2_2():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('42 43')

def test_decode_raises_jsondecodeerror_on_unterminated_string_s2_3():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('"unterminated')

def test_decode_raises_jsondecodeerror_on_bad_escape_s2_4():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('"\\x"')

# === Segment 3 ===
import importlib
import sys

def test_json_decoder_imports_scanner_s3_1():
    """Execute json.decoder line 5: `from json import scanner`."""
    sys.modules.pop('json.decoder', None)
    module = importlib.import_module('json.decoder')
    assert hasattr(module, 'scanner')
    assert module.scanner is importlib.import_module('json.scanner')

# === Segment 4 ===
import importlib
import sys
import builtins

def test_json_decoder_c_scanstring_fallback_to_none_s4_1(monkeypatch):
    """Execute json.decoder line 9: `c_scanstring = None`."""
    sys.modules.pop('json.decoder', None)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == '_json':
            raise ImportError('simulated missing _json')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', fake_import)
    module = importlib.import_module('json.decoder')
    assert module.c_scanstring is None

# === Segment 5 ===
import pytest
from json.decoder import _decode_uXXXX

def test_decode_uXXXX_invalid_hex_raises_s5_1():
    with pytest.raises(ValueError):
        _decode_uXXXX('"\\uZZZZ"', 1)

# === Segment 6 ===
import pytest
from json.decoder import JSONDecoder, JSONDecodeError

def test_decode_string_with_whitespace_after_escape_s6_1():
    assert JSONDecoder().decode('"a\\nb"') == 'a\nb'

def test_decode_string_escape_then_unicode_s6_2():
    assert JSONDecoder().decode('"\\n\\t\\r"') == '\n\t\r'

def test_decode_string_escape_followed_by_plain_chars_s6_3():
    assert JSONDecoder().decode('"prefix\\nsuffix"') == 'prefix\nsuffix'

def test_decode_string_escaped_quote_then_more_s6_4():
    assert JSONDecoder().decode('"a\\"b"') == 'a"b'

def test_decode_string_escaped_backslash_then_more_s6_5():
    assert JSONDecoder().decode('"a\\\\b"') == 'a\\b'

def test_decode_string_unicode_escape_then_more_s6_6():
    assert JSONDecoder().decode('"\\u0041BC"') == 'ABC'

def test_decode_string_surrogate_pair_then_more_s6_7():
    assert JSONDecoder().decode('"\\ud83d\\ude00!"') == '😀!'

# === Segment 7 ===
import pytest
from json.decoder import JSONDecoder, JSONDecodeError

def test_decode_whitespace_only_raises_s7_1():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('   ')

def test_decode_empty_string_raises_s7_2():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('')

def test_decode_whitespace_then_value_s7_3():
    assert JSONDecoder().decode('   42') == 42

def test_decode_whitespace_around_value_s7_4():
    assert JSONDecoder().decode('  [1, 2, 3]  ') == [1, 2, 3]

def test_decode_trailing_whitespace_only_after_value_s7_5():
    assert JSONDecoder().decode('"x"   ') == 'x'

def test_decode_whitespace_only_tabs_newlines_s7_6():
    with pytest.raises(JSONDecodeError):
        JSONDecoder().decode('\t\n\r ')

# === Segment 8 ===
import pytest
from json.decoder import JSONDecoder

def test_object_hook_is_called_for_object_s8_1():
    seen = []

    def hook(pairs):
        seen.append(pairs)
        return dict(pairs)
    decoder = JSONDecoder(object_hook=hook)
    result = decoder.decode('{"a": 1, "b": 2}')
    assert result == {'a': 1, 'b': 2}
    assert seen == [{'a': 1, 'b': 2}]

def test_object_hook_transforms_result_s8_2():

    def hook(pairs):
        return {'wrapped': dict(pairs)}
    decoder = JSONDecoder(object_hook=hook)
    assert decoder.decode('{"x": 10}') == {'wrapped': {'x': 10}}

def test_object_hook_nested_objects_s8_3():
    calls = []

    def hook(pairs):
        calls.append(dict(pairs))
        return dict(pairs)
    decoder = JSONDecoder(object_hook=hook)
    result = decoder.decode('{"outer": {"inner": 1}}')
    assert result == {'outer': {'inner': 1}}
    assert calls == [{'inner': 1}, {'outer': {'inner': 1}}]

def test_object_hook_not_called_for_arrays_s8_4():
    calls = []

    def hook(pairs):
        calls.append(pairs)
        return dict(pairs)
    decoder = JSONDecoder(object_hook=hook)
    assert decoder.decode('[1, 2, 3]') == [1, 2, 3]
    assert calls == []

# === Segment 9 ===
import pytest
from json.decoder import JSONDecoder, JSONDecodeError

def test_decode_string_with_whitespace_after_escape_s9_1():
    assert JSONDecoder().decode('"a\\nb"') == 'a\nb'

def test_decode_string_with_multiple_escapes_and_trailing_text_s9_2():
    assert JSONDecoder().decode('"\\tfoo\\nbar"') == '\tfoo\nbar'

def test_decode_string_escape_followed_by_unicode_escape_s9_3():
    assert JSONDecoder().decode('"\\n\\u0041"') == '\nA'

def test_decode_string_escape_followed_by_quote_s9_4():
    assert JSONDecoder().decode('"\\n"') == '\n'

def test_decode_string_escape_followed_by_whitespace_s9_5():
    assert JSONDecoder().decode('"\\n "') == '\n '

def test_decode_string_escape_followed_by_high_surrogate_pair_s9_6():
    assert JSONDecoder().decode('"\\n\\ud83d\\ude00"') == '\n😀'

def test_decode_string_escape_followed_by_unicode_escape_uppercase_s9_7():
    assert JSONDecoder().decode('"\\t\\u00E9"') == '\té'

def test_decode_string_escape_followed_by_escaped_backslash_s9_8():
    assert JSONDecoder().decode('"\\n\\\\"') == '\n\\'

def test_decode_string_escape_followed_by_escaped_quote_s9_9():
    assert JSONDecoder().decode('"\\n\\""') == '\n"'

def test_decode_string_escape_followed_by_escaped_slash_s9_10():
    assert JSONDecoder().decode('"\\n\\/"') == '\n/'
