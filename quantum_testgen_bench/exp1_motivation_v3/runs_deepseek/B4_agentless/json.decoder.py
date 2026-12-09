# === Segment 0 ===
import pickle
import re
import sys
import math
import pytest
from json import decoder
from json.decoder import JSONDecodeError, JSONDecoder, JSONObject, JSONArray, py_scanstring, scanstring, _decode_uXXXX, _CONSTANTS, NaN, PosInf, NegInf, BACKSLASH, HEXDIGITS, STRINGCHUNK, WHITESPACE, WHITESPACE_STR, FLAGS

def _scan_once_for(dec):
    return dec.scan_once

def _call_JSONObject(s, end, strict=True, scan_once=None, object_hook=None, object_pairs_hook=None, memo=None):
    if scan_once is None:
        dec = JSONDecoder(object_hook=object_hook, object_pairs_hook=object_pairs_hook)
        scan_once = dec.scan_once
    return JSONObject((s, end), strict, scan_once, object_hook, object_pairs_hook, memo)

def test_module_constants_exist_and_types_s0_1():
    assert isinstance(_CONSTANTS, dict)
    assert set(_CONSTANTS) == {'-Infinity', 'Infinity', 'NaN'}
    assert math.isnan(_CONSTANTS['NaN'])
    assert _CONSTANTS['Infinity'] == math.inf
    assert _CONSTANTS['-Infinity'] == -math.inf
    assert math.isnan(NaN)
    assert PosInf == math.inf
    assert NegInf == -math.inf
    assert BACKSLASH['"'] == '"'
    assert BACKSLASH['\\'] == '\\'
    assert BACKSLASH['/'] == '/'
    assert BACKSLASH['b'] == '\x08'
    assert BACKSLASH['f'] == '\x0c'
    assert BACKSLASH['n'] == '\n'
    assert BACKSLASH['r'] == '\r'
    assert BACKSLASH['t'] == '\t'
    assert set(BACKSLASH) == {'"', '\\', '/', 'b', 'f', 'n', 'r', 't'}
    assert WHITESPACE_STR == ' \t\n\r'
    assert HEXDIGITS.match('aBcD') is not None
    assert STRINGCHUNK.match('abc"') is not None
    assert WHITESPACE.match('   ').end() == 3
    assert FLAGS == re.VERBOSE | re.MULTILINE | re.DOTALL

def test_scanstring_alias_is_behaviorally_identical_s0_2():
    cases = [('"abc"', 1), ('""', 1), ('"a\\nb"', 1), ('"\\u0041"', 1), ('"\\uD83D\\uDE00"', 1), ('"\\/"', 1)]
    for s, end in cases:
        assert scanstring(s, end) == py_scanstring(s, end)

def test_decode_error_pos_zero_s0_3():
    e = JSONDecodeError('msg', 'abcdef', 0)
    assert e.msg == 'msg'
    assert e.doc == 'abcdef'
    assert e.pos == 0
    assert e.lineno == 1
    assert e.colno == 1
    assert str(e) == 'msg: line 1 column 1 (char 0)'
    assert isinstance(e, ValueError)

def test_decode_error_at_newline_boundary_s0_4():
    doc = 'ab\ncd\nef'
    e = JSONDecodeError('m', doc, 2)
    assert e.lineno == 1
    assert e.colno == 3
    e2 = JSONDecodeError('m', doc, 3)
    assert e2.lineno == 2
    assert e2.colno == 1
    e3 = JSONDecodeError('m', doc, 5)
    assert e3.lineno == 2
    assert e3.colno == 3

def test_decode_error_at_end_of_doc_s0_5():
    doc = 'hello'
    e = JSONDecodeError('m', doc, len(doc))
    assert e.lineno == 1
    assert e.colno == len(doc) + 1
    assert str(e) == 'm: line 1 column 6 (char 5)'

def test_decode_error_pos_past_end_does_not_crash_s0_6():
    doc = 'hi'
    e = JSONDecodeError('m', doc, 100)
    assert e.pos == 100
    assert e.lineno == 1
    assert e.colno == 101

def test_decode_error_pickle_roundtrip_s0_7():
    e = JSONDecodeError('bad', 'a\nb\nc', 3)
    e2 = pickle.loads(pickle.dumps(e))
    assert isinstance(e2, JSONDecodeError)
    assert e2.msg == e.msg
    assert e2.doc == e.doc
    assert e2.pos == e.pos
    assert e2.lineno == e.lineno
    assert e2.colno == e.colno
    assert str(e2) == str(e)

def test_decode_error_reduce_shape_s0_8():
    e = JSONDecodeError('m', 'doc', 1)
    cls, args = e.__reduce__()
    assert cls is JSONDecodeError
    assert args == ('m', 'doc', 1)

def test_decode_uXXXX_valid_s0_9():
    assert _decode_uXXXX('\\u0041', 1) == 65
    assert _decode_uXXXX('\\u00e9', 1) == 233
    assert _decode_uXXXX('\\uD83D', 1) == 55357

def test_decode_uXXXX_mixed_case_s0_10():
    assert _decode_uXXXX('\\uaBcD', 1) == 43981
    assert _decode_uXXXX('\\uFf00', 1) == 65280

def test_decode_uXXXX_invalid_non_hex_s0_11():
    with pytest.raises(JSONDecodeError) as ei:
        _decode_uXXXX('\\uZZZZ', 1)
    assert ei.value.msg == 'Invalid \\uXXXX escape'
    assert ei.value.pos == 1

def test_decode_uXXXX_too_short_s0_12():
    with pytest.raises(JSONDecodeError) as ei:
        _decode_uXXXX('\\u12', 1)
    assert ei.value.msg == 'Invalid \\uXXXX escape'

def test_decode_uXXXX_pos_beyond_end_s0_13():
    with pytest.raises(JSONDecodeError) as ei:
        _decode_uXXXX('\\u', 1)
    assert ei.value.msg == 'Invalid \\uXXXX escape'

def test_decode_uXXXX_at_offset_s0_14():
    s = 'xxxx\\u0041'
    assert _decode_uXXXX(s, 5) == 65

def test_py_scanstring_empty_s0_15():
    assert py_scanstring('""', 1) == ('', 2)

def test_py_scanstring_all_simple_escapes_s0_16():
    assert py_scanstring('"\\""', 1) == ('"', 4)
    assert py_scanstring('"\\\\"', 1) == ('\\', 4)
    assert py_scanstring('"\\/"', 1) == ('/', 4)
    assert py_scanstring('"\\b"', 1) == ('\x08', 4)
    assert py_scanstring('"\\f"', 1) == ('\x0c', 4)
    assert py_scanstring('"\\n"', 1) == ('\n', 4)
    assert py_scanstring('"\\r"', 1) == ('\r', 4)
    assert py_scanstring('"\\t"', 1) == ('\t', 4)

def test_py_scanstring_unicode_bmp_s0_17():
    assert py_scanstring('"\\u0041"', 1) == ('A', 8)
    assert py_scanstring('"\\u00e9"', 1) == ('é', 8)

def test_py_scanstring_surrogate_pair_s0_18():
    s = '"\\uD83D\\uDE00"'
    result, end = py_scanstring(s, 1)
    assert result == '😀'
    assert end == len(s)

def test_py_scanstring_lone_high_surrogate_not_followed_by_u_s0_19():
    s = '"\\uD800"'
    result, end = py_scanstring(s, 1)
    assert result == '\ud800'
    assert end == len(s)

def test_py_scanstring_high_surrogate_followed_by_non_low_s0_20():
    s = '"\\uD800\\u0041"'
    result, end = py_scanstring(s, 1)
    assert result == '\ud800A'
    assert end == len(s)

def test_py_scanstring_strict_control_char_s0_21():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"a\x00b"', 1, strict=True)
    assert 'Invalid control character' in ei.value.msg
    assert ei.value.pos == 3

def test_py_scanstring_unterminated_s0_22():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"abc', 1)
    assert ei.value.msg == 'Unterminated string starting at'
    assert ei.value.pos == 0

def test_py_scanstring_trailing_backslash_eof_s0_23():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"abc\\', 1)
    assert ei.value.msg == 'Unterminated string starting at'
    assert ei.value.pos == 0

def test_py_scanstring_invalid_escape_s0_24():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"\\x"', 1)
    assert ei.value.msg == "Invalid \\escape: 'x'"

def test_py_scanstring_begin_invariant_error_position_s0_25():
    for s in ['"abc', '"a\\', '"\\x"']:
        with pytest.raises(JSONDecodeError) as ei:
            py_scanstring(s, 1)
        if 'Unterminated' in ei.value.msg:
            assert ei.value.pos == 0

def test_py_scanstring_unicode_escape_invalid_s0_26():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"\\uZZZZ"', 1)
    assert 'Invalid \\uXXXX escape' in ei.value.msg

def test_py_scanstring_high_surrogate_bad_second_escape_s0_27():
    with pytest.raises(JSONDecodeError):
        py_scanstring('"\\uD800\\uZZZZ"', 1)

def test_py_scanstring_high_surrogate_then_eof_second_s0_28():
    with pytest.raises(JSONDecodeError):
        py_scanstring('"\\uD800\\u', 1)

def test_py_scanstring_multiple_chunks_s0_29():
    s = '"a\\nb\\tc"'
    assert py_scanstring(s, 1) == ('a\nb\tc', len(s))

def test_jsonobject_empty_s0_30():
    dec = JSONDecoder()
    result, end = JSONObject(('{}', 1), True, dec.scan_once, None, None)
    assert result == {}
    assert end == 2

def test_jsonobject_empty_with_whitespace_s0_31():
    dec = JSONDecoder()
    result, end = JSONObject(('{   }', 1), True, dec.scan_once, None, None)
    assert result == {}
    assert end == 5

def test_jsonobject_simple_s0_32():
    dec = JSONDecoder()
    s = '{"a": 1, "b": 2}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'a': 1, 'b': 2}
    assert end == len(s)

def test_jsonobject_object_hook_s0_33():
    dec = JSONDecoder(object_hook=lambda d: ('HOOK', d))
    result, end = JSONObject(('{"a": 1}', 1), True, dec.scan_once, dec.object_hook, None)
    assert result == ('HOOK', {'a': 1})

def test_jsonobject_object_pairs_hook_s0_34():
    dec = JSONDecoder(object_pairs_hook=lambda pairs: list(pairs))
    result, end = JSONObject(('{"a": 1, "b": 2}', 1), True, dec.scan_once, None, dec.object_pairs_hook)
    assert result == [('a', 1), ('b', 2)]

def test_jsonobject_object_pairs_hook_empty_s0_35():
    dec = JSONDecoder(object_pairs_hook=lambda pairs: ('P', pairs))
    result, end = JSONObject(('{}', 1), True, dec.scan_once, None, dec.object_pairs_hook)
    assert result == ('P', [])
    assert end == 2

def test_jsonobject_object_hook_empty_s0_36():
    dec = JSONDecoder(object_hook=lambda d: ('H', d))
    result, end = JSONObject(('{}', 1), True, dec.scan_once, dec.object_hook, None)
    assert result == ('H', {})
    assert end == 2

def test_jsonobject_missing_colon_s0_37():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a" 1}', 1), True, dec.scan_once, None, None)
    assert ei.value.msg == "Expecting ':' delimiter"

def test_jsonobject_expecting_property_name_s0_38():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{1: 2}', 1), True, dec.scan_once, None, None)
    assert 'Expecting property name enclosed in double quotes' in ei.value.msg

def test_jsonobject_expecting_comma_s0_39():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a": 1 "b": 2}', 1), True, dec.scan_once, None, None)
    assert ei.value.msg == "Expecting ',' delimiter"

def test_jsonobject_illegal_trailing_comma_s0_40():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a": 1,}', 1), True, dec.scan_once, None, None)
    assert 'Illegal trailing comma' in ei.value.msg

def test_jsonobject_expecting_value_s0_41():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a": }', 1), True, dec.scan_once, None, None)
    assert ei.value.msg == 'Expecting value'

def test_jsonobject_memo_reuse_s0_42():
    dec = JSONDecoder()
    memo = {}
    s1 = '{"key": 1}'
    r1, _ = JSONObject((s1, 1), True, dec.scan_once, None, None, memo)
    s2 = '{"key": 2}'
    r2, _ = JSONObject((s2, 1), True, dec.scan_once, None, None, memo)
    assert r1 == {'key': 1}
    assert r2 == {'key': 2}
    assert 'key' in memo

def test_jsonobject_whitespace_after_colon_s0_43():
    dec = JSONDecoder()
    s = '{"a" :   1}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'a': 1}
    assert end == len(s)

def test_jsonobject_whitespace_before_brace_s0_44():
    dec = JSONDecoder()
    s = '{"a": 1   }'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'a': 1}
    assert end == len(s)

def test_jsonobject_nested_s0_45():
    dec = JSONDecoder()
    s = '{"a": {"b": [1, 2, 3]}}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'a': {'b': [1, 2, 3]}}
    assert end == len(s)

def test_jsonarray_empty_s0_46():
    dec = JSONDecoder()
    result, end = JSONArray(('[]', 1), dec.scan_once)
    assert result == []
    assert end == 2

def test_jsonarray_empty_with_whitespace_s0_47():
    dec = JSONDecoder()
    result, end = JSONArray(('[   ]', 1), dec.scan_once)
    assert result == []
    assert end == 5

def test_jsonarray_simple_s0_48():
    dec = JSONDecoder()
    s = '[1, 2, 3]'
    result, end = JSONArray((s, 1), dec.scan_once)
    assert result == [1, 2, 3]
    assert end == len(s)

def test_jsonarray_expecting_comma_s0_49():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(('[1 2]', 1), dec.scan_once)
    assert ei.value.msg == "Expecting ',' delimiter"

def test_jsonarray_illegal_trailing_comma_s0_50():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(('[1,]', 1), dec.scan_once)
    assert 'Illegal trailing comma' in ei.value.msg

def test_jsonarray_expecting_value_s0_51():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(('[,]', 1), dec.scan_once)
    assert ei.value.msg == 'Expecting value'

def test_jsonarray_nested_s0_52():
    dec = JSONDecoder()
    s = '[[1, 2], [3, [4, 5]]]'
    result, end = JSONArray((s, 1), dec.scan_once)
    assert result == [[1, 2], [3, [4, 5]]]
    assert end == len(s)

def test_jsonarray_whitespace_after_comma_s0_53():
    dec = JSONDecoder()
    s = '[1,   2]'
    result, end = JSONArray((s, 1), dec.scan_once)
    assert result == [1, 2]
    assert end == len(s)

def test_decoder_keyword_only_s0_54():
    with pytest.raises(TypeError):
        JSONDecoder(None)

def test_decoder_decode_simple_s0_55():
    assert JSONDecoder().decode('{"a": [1, 2, 3]}') == {'a': [1, 2, 3]}

def test_decoder_decode_extra_data_s0_56():
    with pytest.raises(JSONDecodeError) as ei:
        JSONDecoder().decode('1 2')
    assert ei.value.msg == 'Extra data'

def test_decoder_decode_leading_trailing_whitespace_s0_57():
    assert JSONDecoder().decode('  \n\t{"a": 1}  \n') == {'a': 1}

def test_decoder_decode_empty_string_s0_58():
    with pytest.raises(JSONDecodeError) as ei:
        JSONDecoder().decode('')
    assert ei.value.msg == 'Expecting value'

def test_decoder_decode_only_whitespace_s0_59():
    with pytest.raises(JSONDecodeError) as ei:
        JSONDecoder().decode('   ')
    assert ei.value.msg == 'Expecting value'

def test_decoder_raw_decode_basic_s0_60():
    dec = JSONDecoder()
    obj, end = dec.raw_decode('{"a": 1} trailing')
    assert obj == {'a': 1}
    assert end == 8

def test_decoder_raw_decode_idx_s0_61():
    dec = JSONDecoder()
    obj, end = dec.raw_decode('xxx[1, 2]yyy', idx=3)
    assert obj == [1, 2]
    assert end == 9

def test_decoder_raw_decode_expecting_value_s0_62():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.raw_decode('xyz')
    assert ei.value.msg == 'Expecting value'

def test_decoder_decode_constants_s0_63():
    dec = JSONDecoder()
    assert math.isnan(dec.decode('NaN'))
    assert dec.decode('Infinity') == math.inf
    assert dec.decode('-Infinity') == -math.inf

def test_decoder_parse_constant_override_s0_64():
    dec = JSONDecoder(parse_constant=lambda c: ('C', c))
    assert dec.decode('NaN') == ('C', 'NaN')

def test_decoder_parse_int_override_s0_65():
    dec = JSONDecoder(parse_int=lambda s: ('I', s))
    assert dec.decode('42') == ('I', '42')

def test_decoder_parse_float_override_s0_66():
    dec = JSONDecoder(parse_float=lambda s: ('F', s))
    assert dec.decode('3.14') == ('F', '3.14')

def test_decoder_object_hook_s0_67():
    dec = JSONDecoder(object_hook=lambda d: {'wrapped': d})
    assert dec.decode('{"a": 1}') == {'wrapped': {'a': 1}}

def test_decoder_object_pairs_hook_s0_68():
    dec = JSONDecoder(object_pairs_hook=lambda p: list(p))
    assert dec.decode('{"a": 1, "b": 2}') == [('a', 1), ('b', 2)]

def test_decoder_strict_false_control_char_s0_69():
    dec = JSONDecoder(strict=False)
    assert dec.decode('"a\x00b"') == 'a\x00b'

def test_decoder_strict_true_control_char_s0_70():
    dec = JSONDecoder(strict=True)
    with pytest.raises(JSONDecodeError):
        dec.decode('"a\x00b"')

@pytest.mark.parametrize('value', [{}, [], {'a': 1, 'b': [1, 2, 3]}, {'nested': {'deep': {'deeper': [True, False, None]}}}, 'hello', 'with "quotes"', 'with \\ backslash', 'with \n newline', 'unicode: éèê', 'astral: 😀', 123, -456, 3.14, True, False, None])
def test_roundtrip_via_json_s0_71(value):
    import json
    encoded = json.dumps(value)
    assert JSONDecoder().decode(encoded) == value

def test_roundtrip_surrogate_pair_astral_s0_72():
    import json
    s = json.dumps('😀')
    assert JSONDecoder().decode(s) == '😀'

def test_roundtrip_nested_structures_s0_73():
    import json
    value = {'list': [1, [2, [3, [4]]]], 'dict': {'a': {'b': {'c': 'd'}}}, 'mixed': [{'x': 1}, [True, None, 's'], 3.14]}
    assert JSONDecoder().decode(json.dumps(value)) == value

def test_roundtrip_with_whitespace_s0_74():
    import json
    value = {'a': [1, 2, 3], 'b': {'c': 'd'}}
    encoded = json.dumps(value, indent=4)
    assert JSONDecoder().decode(encoded) == value

def test_object_whitespace_before_key_after_comma_s0_75():
    dec = JSONDecoder()
    s = '{"a": 1,   "b": 2}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'a': 1, 'b': 2}
    assert end == len(s)

def test_object_whitespace_after_value_before_comma_s0_76():
    dec = JSONDecoder()
    s = '{"a": 1   , "b": 2}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'a': 1, 'b': 2}

def test_object_whitespace_after_value_before_brace_s0_77():
    dec = JSONDecoder()
    s = '{"a": 1   }'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'a': 1}

def test_object_value_at_end_index_error_path_s0_78():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONObject(('{"a": 1', 1), True, dec.scan_once, None, None)

def test_object_whitespace_scan_after_colon_two_chars_s0_79():
    dec = JSONDecoder()
    s = '{"a":   1}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'a': 1}

def test_array_whitespace_after_comma_two_chars_s0_80():
    dec = JSONDecoder()
    s = '[1,   2]'
    result, end = JSONArray((s, 1), dec.scan_once)
    assert result == [1, 2]

def test_array_index_error_path_after_comma_s0_81():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        JSONArray(('[1,', 1), dec.scan_once)

def test_scanstring_high_surrogate_then_low_at_boundary_s0_82():
    s = '"\\uD800\\uDC00"'
    result, end = py_scanstring(s, 1)
    assert result == '𐀀'
    assert end == len(s)

def test_scanstring_high_surrogate_then_high_s0_83():
    s = '"\\uD800\\uD800"'
    result, end = py_scanstring(s, 1)
    assert result == '\ud800\ud800'
    assert end == len(s)

def test_scanstring_low_surrogate_alone_s0_84():
    s = '"\\uDC00"'
    result, end = py_scanstring(s, 1)
    assert result == '\udc00'
    assert end == len(s)

def test_scanstring_multiple_escapes_s0_85():
    s = '"\\n\\t\\r\\\\"'
    result, end = py_scanstring(s, 1)
    assert result == '\n\t\r\\'
    assert end == len(s)

def test_scanstring_unicode_then_text_s0_86():
    s = '"\\u0041BC"'
    result, end = py_scanstring(s, 1)
    assert result == 'ABC'
    assert end == len(s)

def test_decoder_decode_extra_data_at_end_s0_87():
    with pytest.raises(JSONDecodeError) as ei:
        JSONDecoder().decode('{}x')
    assert ei.value.msg == 'Extra data'
    assert ei.value.pos == 2

def test_decoder_decode_extra_data_whitespace_after_s0_88():
    assert JSONDecoder().decode('{}   ') == {}

def test_decoder_raw_decode_stopiteration_s0_89():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.raw_decode('   ')
    assert ei.value.msg == 'Expecting value'

def test_jsonobject_stopiteration_conversion_s0_90():

    def bad_scan_once(s, end):
        raise StopIteration(5)
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject(('{"a": }', 1), True, bad_scan_once, None, None)
    assert ei.value.msg == 'Expecting value'
    assert ei.value.pos == 5

def test_jsonarray_stopiteration_conversion_s0_91():

    def bad_scan_once(s, end):
        raise StopIteration(3)
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray(('[', 1), bad_scan_once)
    assert ei.value.msg == 'Expecting value'
    assert ei.value.pos == 3

def test_decoder_raw_decode_stopiteration_conversion_s0_92():
    dec = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        dec.raw_decode(' ')
    assert ei.value.msg == 'Expecting value'

def test_decode_error_line_col_multiline_doc_s0_93():
    doc = 'line1\nline2\nline3'
    pos = doc.index('line3')
    e = JSONDecodeError('m', doc, pos)
    assert e.lineno == 3
    assert e.colno == 1

def test_decode_error_colno_after_newline_s0_94():
    doc = 'ab\ncd'
    e = JSONDecodeError('m', doc, 4)
    assert e.lineno == 2
    assert e.colno == 2

def test_decode_error_str_format_s0_95():
    e = JSONDecodeError('bad', 'abc\ndef', 4)
    assert str(e) == 'bad: line 2 column 1 (char 4)'

def test_jsonobject_object_pairs_hook_with_whitespace_only_s0_96():
    dec = JSONDecoder(object_pairs_hook=lambda p: ('P', p))
    result, end = JSONObject(('{  }', 1), True, dec.scan_once, None, dec.object_pairs_hook)
    assert result == ('P', [])
    assert end == 4

def test_jsonobject_object_hook_with_whitespace_only_s0_97():
    dec = JSONDecoder(object_hook=lambda d: ('H', d))
    result, end = JSONObject(('{  }', 1), True, dec.scan_once, dec.object_hook, None)
    assert result == ('H', {})
    assert end == 4

def test_decoder_decode_unicode_escapes_s0_98():
    assert JSONDecoder().decode('"\\u00e9"') == 'é'
    assert JSONDecoder().decode('"\\uD83D\\uDE00"') == '😀'

def test_decoder_decode_bool_null_s0_99():
    assert JSONDecoder().decode('true') is True
    assert JSONDecoder().decode('false') is False
    assert JSONDecoder().decode('null') is None

def test_decoder_decode_numbers_s0_100():
    assert JSONDecoder().decode('0') == 0
    assert JSONDecoder().decode('-1') == -1
    assert JSONDecoder().decode('1.5') == 1.5
    assert JSONDecoder().decode('1e10') == 10000000000.0
    assert JSONDecoder().decode('-1.5e-3') == -0.0015

def test_decoder_decode_deeply_nested_s0_101():
    depth = 50
    s = '[' * depth + ']' * depth
    result = JSONDecoder().decode(s)
    for _ in range(depth):
        assert isinstance(result, list)
        if result:
            result = result[0]
    assert result == []

def test_decoder_decode_object_with_unicode_keys_s0_102():
    dec = JSONDecoder()
    assert dec.decode('{"\\u00e9": 1}') == {'é': 1}

def test_py_scanstring_content_then_escape_s0_103():
    s = '"abc\\ndef"'
    result, end = py_scanstring(s, 1)
    assert result == 'abc\ndef'
    assert end == len(s)

def test_py_scanstring_escape_then_content_s0_104():
    s = '"\\nabc"'
    result, end = py_scanstring(s, 1)
    assert result == '\nabc'
    assert end == len(s)

def test_py_scanstring_only_escape_s0_105():
    s = '"\\n"'
    result, end = py_scanstring(s, 1)
    assert result == '\n'
    assert end == len(s)

def test_jsonobject_key_memoization_identity_s0_106():
    dec = JSONDecoder()
    s = '{"repeated": 1, "repeated": 2}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'repeated': 2}

def test_jsonobject_repeated_keys_pairs_hook_s0_107():
    dec = JSONDecoder(object_pairs_hook=lambda p: p)
    s = '{"a": 1, "a": 2}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, dec.object_pairs_hook)
    assert result == [('a', 1), ('a', 2)]

def test_decoder_decode_string_with_all_escapes_s0_108():
    s = '"\\"\\\\\\/\\b\\f\\n\\r\\t"'
    result = JSONDecoder().decode(s)
    assert result == '"\\/\x08\x0c\n\r\t'

# === Segment 1 ===
import pickle
import re
import pytest
from json.decoder import JSONDecodeError, JSONDecoder, JSONObject, JSONArray, py_scanstring, scanstring, _decode_uXXXX, _CONSTANTS, NaN, PosInf, NegInf, BACKSLASH, HEXDIGITS, STRINGCHUNK, WHITESPACE, WHITESPACE_STR, FLAGS

def test_module_constants_exist_s1_1():
    assert isinstance(FLAGS, int)
    assert isinstance(BACKSLASH, dict)
    assert isinstance(HEXDIGITS, re.Pattern)
    assert isinstance(STRINGCHUNK, re.Pattern)
    assert isinstance(WHITESPACE, re.Pattern)
    assert WHITESPACE_STR == ' \t\n\r'

def test_constants_mapping_s1_2():
    assert _CONSTANTS['-Infinity'] == NegInf
    assert _CONSTANTS['Infinity'] == PosInf
    assert _CONSTANTS['NaN'] != _CONSTANTS['NaN']

def test_nan_is_nan_s1_3():
    assert NaN != NaN

def test_jsondecodeerror_is_valueerror_s1_4():
    assert issubclass(JSONDecodeError, ValueError)

def test_jsondecodeerror_pos_zero_s1_5():
    e = JSONDecodeError('msg', 'abcdef', 0)
    assert e.msg == 'msg'
    assert e.doc == 'abcdef'
    assert e.pos == 0
    assert e.lineno == 1
    assert e.colno == 1
    assert str(e) == 'msg: line 1 column 1 (char 0)'

def test_jsondecodeerror_colno_after_newline_s1_6():
    doc = 'abc\ndef'
    e = JSONDecodeError('bad', doc, 4)
    assert e.lineno == 2
    assert e.colno == 1
    assert str(e) == 'bad: line 2 column 1 (char 4)'

def test_jsondecodeerror_multiple_lines_s1_7():
    doc = 'a\nb\nc\nd'
    e = JSONDecodeError('x', doc, 6)
    assert e.lineno == 4
    assert e.colno == 1

def test_jsondecodeerror_pos_at_end_of_doc_s1_8():
    doc = 'abc'
    e = JSONDecodeError('x', doc, 3)
    assert e.lineno == 1
    assert e.colno == 4

def test_jsondecodeerror_pos_past_end_does_not_crash_s1_9():
    doc = 'abc'
    e = JSONDecodeError('x', doc, 100)
    assert e.pos == 100
    assert e.lineno == 1

def test_jsondecodeerror_pos_on_newline_char_s1_10():
    doc = 'ab\ncd'
    e = JSONDecodeError('x', doc, 2)
    assert e.lineno == 1
    assert e.colno == 3

def test_jsondecodeerror_pickle_roundtrip_s1_11():
    e = JSONDecodeError('oops', 'line1\nline2', 7)
    e2 = pickle.loads(pickle.dumps(e))
    assert e2.msg == e.msg
    assert e2.doc == e.doc
    assert e2.pos == e.pos
    assert e2.lineno == e.lineno
    assert e2.colno == e.colno
    assert str(e2) == str(e)

def test_jsondecodeerror_reduce_s1_12():
    e = JSONDecodeError('m', 'd', 2)
    cls, args = e.__reduce__()
    assert cls is JSONDecodeError
    assert args == ('m', 'd', 2)

def test_jsondecodeerror_empty_doc_s1_13():
    e = JSONDecodeError('m', '', 0)
    assert e.lineno == 1
    assert e.colno == 1

def test_decode_uXXXX_valid_s1_14():
    assert _decode_uXXXX('"\\u0041"', 2) == 65
    assert _decode_uXXXX('\\u00e9', 1) == 233

def test_decode_uXXXX_mixed_case_s1_15():
    assert _decode_uXXXX('\\uaBcD', 1) == 43981

def test_decode_uXXXX_all_hex_digits_s1_16():
    assert _decode_uXXXX('\\uFFFF', 1) == 65535
    assert _decode_uXXXX('\\u0000', 1) == 0

def test_decode_uXXXX_invalid_non_hex_s1_17():
    with pytest.raises(JSONDecodeError) as ei:
        _decode_uXXXX('\\uZZZZ', 1)
    assert 'Invalid \\uXXXX escape' in str(ei.value)

def test_decode_uXXXX_too_short_s1_18():
    with pytest.raises(JSONDecodeError) as ei:
        _decode_uXXXX('\\u00', 1)
    assert 'Invalid \\uXXXX escape' in str(ei.value)

def test_decode_uXXXX_pos_beyond_end_s1_19():
    with pytest.raises(JSONDecodeError):
        _decode_uXXXX('\\u', 1)

def test_decode_uXXXX_empty_string_s1_20():
    with pytest.raises(JSONDecodeError):
        _decode_uXXXX('', 0)

def test_scanstring_empty_string_s1_21():
    result, end = py_scanstring('""', 1)
    assert result == ''
    assert end == 2

def test_scanstring_plain_content_s1_22():
    result, end = py_scanstring('"hello"', 1)
    assert result == 'hello'
    assert end == 7

def test_scanstring_returns_correct_end_s1_23():
    s = '"abc"rest'
    result, end = py_scanstring(s, 1)
    assert result == 'abc'
    assert s[end] == 'r'

@pytest.mark.parametrize('escape,expected', [('\\"', '"'), ('\\\\', '\\'), ('\\/', '/'), ('\\b', '\x08'), ('\\f', '\x0c'), ('\\n', '\n'), ('\\r', '\r'), ('\\t', '\t')])
def test_scanstring_simple_escapes_s1_24(escape, expected):
    s = '"' + escape + '"'
    result, end = py_scanstring(s, 1)
    assert result == expected
    assert end == len(s)

def test_scanstring_unicode_bmp_s1_25():
    s = '"\\u0041"'
    result, end = py_scanstring(s, 1)
    assert result == 'A'
    assert end == len(s)

def test_scanstring_surrogate_pair_s1_26():
    s = '"\\uD800\\uDC00"'
    result, end = py_scanstring(s, 1)
    assert result == chr(65536)
    assert end == len(s)

def test_scanstring_surrogate_pair_end_advance_s1_27():
    s = '"\\uD83D\\uDE00"'
    result, end = py_scanstring(s, 1)
    assert result == chr(128512)
    assert end == 14

def test_scanstring_lone_high_surrogate_not_followed_by_u_s1_28():
    s = '"\\uD800x"'
    result, end = py_scanstring(s, 1)
    assert result == chr(55296) + 'x'
    assert end == len(s)

def test_scanstring_high_surrogate_followed_by_non_low_s1_29():
    s = '"\\uD800\\u0041"'
    result, end = py_scanstring(s, 1)
    assert result == chr(55296) + 'A'
    assert end == len(s)

def test_scanstring_high_surrogate_followed_by_u_but_invalid_low_s1_30():
    s = '"\\uD800\\uD800"'
    result, end = py_scanstring(s, 1)
    assert result == chr(55296) + chr(55296)
    assert end == len(s)

def test_scanstring_strict_control_char_raises_s1_31():
    s = '"\x00"'
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring(s, 1, strict=True)
    assert 'Invalid control character' in str(ei.value)

def test_scanstring_strict_control_char_newline_s1_32():
    s = '"\n"'
    with pytest.raises(JSONDecodeError):
        py_scanstring(s, 1, strict=True)

def test_scanstring_non_strict_control_char_appended_s1_33():
    s = '"\x00"'
    result, end = py_scanstring(s, 1, strict=False)
    assert result == '\x00'
    assert end == len(s)

def test_scanstring_unterminated_string_s1_34():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"abc', 1)
    assert 'Unterminated string starting at' in str(ei.value)
    assert ei.value.pos == 0

def test_scanstring_trailing_backslash_at_eof_s1_35():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"abc\\', 1)
    assert 'Unterminated string starting at' in str(ei.value)

def test_scanstring_invalid_escape_s1_36():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"\\x"', 1)
    assert 'Invalid \\escape' in str(ei.value)
    assert ei.value.pos == 2

def test_scanstring_invalid_escape_position_s1_37():
    s = '"a\\q"'
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring(s, 1)
    assert ei.value.pos == 3

def test_scanstring_begin_invariant_on_unterminated_s1_38():
    s = 'xx"abc'
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring(s, 3)
    assert ei.value.pos == 2

def test_scanstring_invalid_u_escape_s1_39():
    with pytest.raises(JSONDecodeError) as ei:
        py_scanstring('"\\uZZZZ"', 1)
    assert 'Invalid \\uXXXX escape' in str(ei.value)

def test_scanstring_multiple_escapes_s1_40():
    s = '"a\\nb\\tc"'
    result, end = py_scanstring(s, 1)
    assert result == 'a\nb\tc'
    assert end == len(s)

def test_scanstring_alias_behavior_s1_41():
    s = '"hello\\nworld"'
    r1, e1 = py_scanstring(s, 1)
    r2, e2 = scanstring(s, 1)
    assert r1 == r2
    assert e1 == e2

def test_scanstring_unicode_escape_end_index_s1_42():
    s = '"\\u0041"'
    _, end = py_scanstring(s, 1)
    assert end == 8

def test_jsonobject_empty_object_s1_43():
    dec = JSONDecoder()
    s = '{}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {}
    assert end == 2

def test_jsonobject_simple_pair_s1_44():
    dec = JSONDecoder()
    s = '{"a": 1}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'a': 1}
    assert end == len(s)

def test_jsonobject_multiple_pairs_s1_45():
    dec = JSONDecoder()
    s = '{"a": 1, "b": 2}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'a': 1, 'b': 2}
    assert end == len(s)

def test_jsonobject_whitespace_after_brace_s1_46():
    dec = JSONDecoder()
    s = '{   }'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {}
    assert end == len(s)

def test_jsonobject_expecting_property_name_s1_47():
    dec = JSONDecoder()
    s = '{1: 2}'
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject((s, 1), True, dec.scan_once, None, None)
    assert 'Expecting property name' in str(ei.value)

def test_jsonobject_expecting_colon_s1_48():
    dec = JSONDecoder()
    s = '{"a" 1}'
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject((s, 1), True, dec.scan_once, None, None)
    assert "Expecting ':' delimiter" in str(ei.value)

def test_jsonobject_expecting_comma_s1_49():
    dec = JSONDecoder()
    s = '{"a": 1 "b": 2}'
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject((s, 1), True, dec.scan_once, None, None)
    assert "Expecting ',' delimiter" in str(ei.value)

def test_jsonobject_illegal_trailing_comma_s1_50():
    dec = JSONDecoder()
    s = '{"a": 1,}'
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject((s, 1), True, dec.scan_once, None, None)
    assert 'Illegal trailing comma' in str(ei.value)

def test_jsonobject_object_hook_s1_51():
    dec = JSONDecoder()
    s = '{"a": 1}'
    hook = lambda d: {'hooked': d}
    result, end = JSONObject((s, 1), True, dec.scan_once, hook, None)
    assert result == {'hooked': {'a': 1}}

def test_jsonobject_object_pairs_hook_s1_52():
    dec = JSONDecoder()
    s = '{"a": 1}'
    hook = lambda pairs: list(pairs)
    result, end = JSONObject((s, 1), True, dec.scan_once, None, hook)
    assert result == [('a', 1)]

def test_jsonobject_empty_object_pairs_hook_s1_53():
    dec = JSONDecoder()
    s = '{}'
    hook = lambda pairs: ('empty', list(pairs))
    result, end = JSONObject((s, 1), True, dec.scan_once, None, hook)
    assert result == ('empty', [])

def test_jsonobject_duplicate_keys_last_wins_s1_54():
    dec = JSONDecoder()
    s = '{"a": 1, "a": 2}'
    result, end = JSONObject((s, 1), True, dec.scan_once, None, None)
    assert result == {'a': 2}

def test_jsonobject_expecting_value_s1_55():
    dec = JSONDecoder()
    s = '{"a": }'
    with pytest.raises(JSONDecodeError) as ei:
        JSONObject((s, 1), True, dec.scan_once, None, None)
    assert 'Expecting value' in str(ei.value)

def test_jsonobject_memo_reuse_s1_56():
    dec = JSONDecoder()
    memo = {}
    s = '{"a": 1}'
    JSONObject((s, 1), True, dec.scan_once, None, None, memo)
    assert 'a' in memo

def test_jsonarray_empty_s1_57():
    dec = JSONDecoder()
    s = '[]'
    result, end = JSONArray((s, 1), dec.scan_once)
    assert result == []
    assert end == 2

def test_jsonarray_simple_s1_58():
    dec = JSONDecoder()
    s = '[1, 2, 3]'
    result, end = JSONArray((s, 1), dec.scan_once)
    assert result == [1, 2, 3]
    assert end == len(s)

def test_jsonarray_whitespace_s1_59():
    dec = JSONDecoder()
    s = '[   1  ,  2  ]'
    result, end = JSONArray((s, 1), dec.scan_once)
    assert result == [1, 2]
    assert end == len(s)

def test_jsonarray_expecting_comma_s1_60():
    dec = JSONDecoder()
    s = '[1 2]'
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray((s, 1), dec.scan_once)
    assert "Expecting ',' delimiter" in str(ei.value)

def test_jsonarray_illegal_trailing_comma_s1_61():
    dec = JSONDecoder()
    s = '[1,]'
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray((s, 1), dec.scan_once)
    assert 'Illegal trailing comma' in str(ei.value)

def test_jsonarray_expecting_value_s1_62():
    dec = JSONDecoder()
    s = '[,]'
    with pytest.raises(JSONDecodeError) as ei:
        JSONArray((s, 1), dec.scan_once)
    assert 'Expecting value' in str(ei.value)

def test_jsonarray_nested_s1_63():
    dec = JSONDecoder()
    s = '[[1], [2, 3]]'
    result, end = JSONArray((s, 1), dec.scan_once)
    assert result == [[1], [2, 3]]

def test_decoder_defaults_s1_64():
    d = JSONDecoder()
    assert d.parse_float is float
    assert d.parse_int is int
    assert d.strict is True
    assert d.object_hook is None
    assert d.object_pairs_hook is None
    assert d.parse_constant == _CONSTANTS.__getitem__

def test_decoder_keyword_only_s1_65():
    with pytest.raises(TypeError):
        JSONDecoder(None)

def test_decoder_decode_simple_s1_66():
    d = JSONDecoder()
    assert d.decode('{"a": 1}') == {'a': 1}
    assert d.decode('[1, 2, 3]') == [1, 2, 3]
    assert d.decode('"hello"') == 'hello'
    assert d.decode('42') == 42
    assert d.decode('true') is True
    assert d.decode('false') is False
    assert d.decode('null') is None

def test_decoder_decode_extra_data_s1_67():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        d.decode('1 2')
    assert 'Extra data' in str(ei.value)

def test_decoder_decode_extra_data_position_s1_68():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        d.decode('{} {}')
    assert ei.value.pos == 3

def test_decoder_decode_trailing_whitespace_ok_s1_69():
    d = JSONDecoder()
    assert d.decode('1   ') == 1
    assert d.decode('  {}  ') == {}

def test_decoder_decode_empty_string_s1_70():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        d.decode('')
    assert 'Expecting value' in str(ei.value)

def test_decoder_decode_whitespace_only_s1_71():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        d.decode('   ')

def test_decoder_decode_invalid_s1_72():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        d.decode('{invalid}')

def test_decoder_parse_int_s1_73():
    d = JSONDecoder(parse_int=lambda s: int(s) * 2)
    assert d.decode('21') == 42

def test_decoder_parse_float_s1_74():
    d = JSONDecoder(parse_float=lambda s: 0.0)
    assert d.decode('3.14') == 0.0

def test_decoder_parse_constant_s1_75():
    d = JSONDecoder(parse_constant=lambda s: 'CONST:' + s)
    assert d.decode('NaN') == 'CONST:NaN'
    assert d.decode('Infinity') == 'CONST:Infinity'
    assert d.decode('-Infinity') == 'CONST:-Infinity'

def test_decoder_object_hook_s1_76():
    d = JSONDecoder(object_hook=lambda o: {'wrapped': o})
    assert d.decode('{"a": 1}') == {'wrapped': {'a': 1}}

def test_decoder_object_pairs_hook_s1_77():
    d = JSONDecoder(object_pairs_hook=lambda pairs: dict(pairs))
    assert d.decode('{"a": 1}') == {'a': 1}

def test_decoder_strict_false_control_chars_s1_78():
    d = JSONDecoder(strict=False)
    assert d.decode('"a\x01b"') == 'a\x01b'

def test_decoder_strict_true_control_chars_s1_79():
    d = JSONDecoder(strict=True)
    with pytest.raises(JSONDecodeError):
        d.decode('"a\x01b"')

def test_decoder_raw_decode_s1_80():
    d = JSONDecoder()
    obj, end = d.raw_decode('1 2')
    assert obj == 1
    assert end == 1

def test_decoder_raw_decode_with_idx_s1_81():
    d = JSONDecoder()
    obj, end = d.raw_decode('xx42', idx=2)
    assert obj == 42
    assert end == 4

def test_decoder_raw_decode_invalid_s1_82():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        d.raw_decode('abc')

def test_decoder_raw_decode_empty_s1_83():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        d.raw_decode('')

def test_decoder_memo_present_s1_84():
    d = JSONDecoder()
    assert isinstance(d.memo, dict)

def test_decoder_scan_once_present_s1_85():
    d = JSONDecoder()
    assert callable(d.scan_once)

def test_decode_nested_structures_s1_86():
    d = JSONDecoder()
    s = '{"a": [1, {"b": [true, null, "x"]}], "c": {}}'
    assert d.decode(s) == {'a': [1, {'b': [True, None, 'x']}], 'c': {}}

def test_decode_deeply_nested_array_s1_87():
    d = JSONDecoder()
    s = '[' * 50 + ']' * 50
    result = d.decode(s)
    for _ in range(50):
        assert isinstance(result, list)
        result = result[0] if result else None

def test_decode_unicode_escapes_s1_88():
    d = JSONDecoder()
    assert d.decode('"\\u00e9"') == 'é'
    assert d.decode('"\\uD83D\\uDE00"') == '😀'

def test_decode_negative_numbers_s1_89():
    d = JSONDecoder()
    assert d.decode('-1') == -1
    assert d.decode('-1.5') == -1.5

def test_decode_exponent_s1_90():
    d = JSONDecoder()
    assert d.decode('1e3') == 1000.0
    assert d.decode('1E3') == 1000.0
    assert d.decode('1e-3') == 0.001

def test_decode_constant_nan_s1_91():
    d = JSONDecoder()
    result = d.decode('NaN')
    assert result != result

def test_decode_constant_infinity_s1_92():
    d = JSONDecoder()
    assert d.decode('Infinity') == float('inf')
    assert d.decode('-Infinity') == float('-inf')

def test_decode_string_with_all_escapes_s1_93():
    d = JSONDecoder()
    s = '"\\"\\\\\\/\\b\\f\\n\\r\\t"'
    assert d.decode(s) == '"\\/\x08\x0c\n\r\t'

def test_decode_empty_object_and_array_s1_94():
    d = JSONDecoder()
    assert d.decode('{}') == {}
    assert d.decode('[]') == []

def test_decode_trailing_comma_object_error_s1_95():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        d.decode('{"a": 1,}')
    assert 'Illegal trailing comma' in str(ei.value)

def test_decode_trailing_comma_array_error_s1_96():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError) as ei:
        d.decode('[1,]')
    assert 'Illegal trailing comma' in str(ei.value)

def test_decode_single_quote_invalid_s1_97():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        d.decode("'a'")

def test_decode_unquoted_key_invalid_s1_98():
    d = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        d.decode('{a: 1}')

def test_error_attributes_accessible_s1_99():
    d = JSONDecoder()
    try:
        d.decode('{bad}')
    except JSONDecodeError as e:
        assert isinstance(e.msg, str)
        assert isinstance(e.doc, str)
        assert isinstance(e.pos, int)
        assert isinstance(e.lineno, int)
        assert isinstance(e.colno, int)
    else:
        pytest.fail('expected JSONDecodeError')
