# === Segment 0 ===
import pytest
from json.decoder import py_scanstring, JSONDecodeError

def test_simple_string_s0_1():
    s = '"hello"'
    result, end = py_scanstring(s, 1)
    assert result == 'hello'
    assert end == len(s)

def test_empty_string_s0_2():
    s = '""'
    result, end = py_scanstring(s, 1)
    assert result == ''
    assert end == 2

def test_escaped_quote_s0_3():
    s = '"a\\"b"'
    result, end = py_scanstring(s, 1)
    assert result == 'a"b'
    assert end == len(s)

def test_escaped_backslash_s0_4():
    s = '"a\\\\b"'
    result, end = py_scanstring(s, 1)
    assert result == 'a\\b'
    assert end == len(s)

def test_common_escapes_s0_5():
    s = '"\\n\\t\\r\\b\\f\\/"'
    result, end = py_scanstring(s, 1)
    assert result == '\n\t\r\x08\x0c/'
    assert end == len(s)

def test_unicode_escape_s0_6():
    s = '"\\u0041"'
    result, end = py_scanstring(s, 1)
    assert result == 'A'
    assert end == len(s)

def test_unicode_surrogate_pair_s0_7():
    s = '"\\ud83d\\ude00"'
    result, end = py_scanstring(s, 1)
    assert result == '😀'
    assert end == len(s)

def test_lone_high_surrogate_s0_8():
    s = '"\\ud83d"'
    result, end = py_scanstring(s, 1)
    assert result == '\ud83d'
    assert end == len(s)

def test_unterminated_string_s0_9():
    s = '"abc'
    with pytest.raises(JSONDecodeError):
        py_scanstring(s, 1)

def test_unterminated_escape_s0_10():
    s = '"abc\\'
    with pytest.raises(JSONDecodeError):
        py_scanstring(s, 1)

def test_invalid_escape_s0_11():
    s = '"\\x"'
    with pytest.raises(JSONDecodeError):
        py_scanstring(s, 1)

def test_invalid_control_char_strict_s0_12():
    s = '"a\x01b"'
    with pytest.raises(JSONDecodeError):
        py_scanstring(s, 1, strict=True)

def test_control_char_non_strict_s0_13():
    s = '"a\x01b"'
    result, end = py_scanstring(s, 1, strict=False)
    assert result == 'a\x01b'
    assert end == len(s)

def test_multiple_chunks_s0_14():
    inner = 'a' * 1000
    s = '"' + inner + '"'
    result, end = py_scanstring(s, 1)
    assert result == inner
    assert end == len(s)

def test_end_index_after_quote_s0_15():
    s = '"abc"rest'
    result, end = py_scanstring(s, 1)
    assert result == 'abc'
    assert end == 5
    assert s[end:] == 'rest'

def test_unicode_escape_followed_by_non_surrogate_s0_16():
    s = '"\\u0041\\u0042"'
    result, end = py_scanstring(s, 1)
    assert result == 'AB'
    assert end == len(s)

def test_high_surrogate_followed_by_non_low_surrogate_s0_17():
    s = '"\\ud83d\\u0041"'
    result, end = py_scanstring(s, 1)
    assert result == '\ud83dA'
    assert end == len(s)

# === Segment 1 ===
import pytest
from json.decoder import JSONDecodeError

def test_json_decode_error_basic_attributes_s1_1():
    msg = 'Expecting value'
    doc = '{"a": 1, "b": }'
    pos = 13
    err = JSONDecodeError(msg, doc, pos)
    assert err.msg == msg
    assert err.doc == doc
    assert err.pos == pos
    assert err.lineno == 1
    assert err.colno == pos + 1
    assert str(err) == 'Expecting value: line 1 column 14 (char 13)'

def test_json_decode_error_is_value_error_s1_2():
    err = JSONDecodeError('msg', 'doc', 0)
    assert isinstance(err, ValueError)

def test_json_decode_error_multiline_lineno_colno_s1_3():
    doc = 'line1\nline2\nline3'
    pos = 12
    err = JSONDecodeError('bad', doc, pos)
    assert err.lineno == 3
    assert err.colno == 1
    assert str(err) == 'bad: line 3 column 1 (char 12)'

def test_json_decode_error_colno_mid_line_s1_4():
    doc = 'abc\ndefgh\nij'
    pos = 6
    err = JSONDecodeError('oops', doc, pos)
    assert err.lineno == 2
    assert err.colno == 3
    assert str(err) == 'oops: line 2 column 3 (char 6)'

def test_json_decode_error_pos_zero_s1_5():
    doc = 'hello'
    err = JSONDecodeError('start', doc, 0)
    assert err.lineno == 1
    assert err.colno == 1
    assert str(err) == 'start: line 1 column 1 (char 0)'

def test_json_decode_error_pos_at_end_s1_6():
    doc = 'abc'
    pos = 3
    err = JSONDecodeError('end', doc, pos)
    assert err.lineno == 1
    assert err.colno == 4
    assert str(err) == 'end: line 1 column 4 (char 3)'

def test_json_decode_error_empty_doc_s1_7():
    err = JSONDecodeError('empty', '', 0)
    assert err.lineno == 1
    assert err.colno == 1
    assert str(err) == 'empty: line 1 column 1 (char 0)'

def test_json_decode_error_reduce_roundtrip_s1_8():
    msg = 'Expecting value'
    doc = '{"a": 1, "b": }'
    pos = 13
    err = JSONDecodeError(msg, doc, pos)
    cls, args = err.__reduce__()
    assert cls is JSONDecodeError
    assert args == (msg, doc, pos)
    err2 = cls(*args)
    assert err2.msg == err.msg
    assert err2.doc == err.doc
    assert err2.pos == err.pos
    assert err2.lineno == err.lineno
    assert err2.colno == err.colno
    assert str(err2) == str(err)

def test_json_decode_error_pickle_roundtrip_s1_9():
    import pickle
    err = JSONDecodeError('bad', 'a\nb\nc', 3)
    restored = pickle.loads(pickle.dumps(err))
    assert isinstance(restored, JSONDecodeError)
    assert restored.msg == err.msg
    assert restored.doc == err.doc
    assert restored.pos == err.pos
    assert restored.lineno == err.lineno
    assert restored.colno == err.colno
    assert str(restored) == str(err)

def test_json_decode_error_raise_and_catch_s1_10():
    with pytest.raises(JSONDecodeError) as excinfo:
        raise JSONDecodeError('Expecting value', 'x', 0)
    assert excinfo.value.msg == 'Expecting value'
    assert excinfo.value.doc == 'x'
    assert excinfo.value.pos == 0
    assert excinfo.value.lineno == 1
    assert excinfo.value.colno == 1

def test_json_decode_error_caught_as_value_error_s1_11():
    with pytest.raises(ValueError):
        raise JSONDecodeError('msg', 'doc', 0)

# === Segment 2 ===
import pytest
from json.decoder import JSONDecoder
from json import JSONDecodeError

def test_decode_basic_types_s2_1():
    decoder = JSONDecoder()
    assert decoder.decode('null') is None
    assert decoder.decode('true') is True
    assert decoder.decode('false') is False
    assert decoder.decode('123') == 123
    assert decoder.decode('-4.5') == -4.5
    assert decoder.decode('"hello"') == 'hello'

def test_decode_containers_s2_2():
    decoder = JSONDecoder()
    assert decoder.decode('[]') == []
    assert decoder.decode('{}') == {}
    assert decoder.decode('[1, 2, 3]') == [1, 2, 3]
    assert decoder.decode('{"a": 1, "b": [2, 3]}') == {'a': 1, 'b': [2, 3]}

def test_decode_whitespace_handling_s2_3():
    decoder = JSONDecoder()
    assert decoder.decode('   42   ') == 42
    assert decoder.decode('\n\t[1, 2]\n') == [1, 2]
    assert decoder.decode(' \t\r\n {"k": "v"} \t\r\n ') == {'k': 'v'}

def test_decode_extra_data_raises_s2_4():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        decoder.decode('1 2')
    with pytest.raises(JSONDecodeError):
        decoder.decode('{}[]')
    with pytest.raises(JSONDecodeError):
        decoder.decode('true false')

def test_decode_invalid_json_raises_s2_5():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        decoder.decode('')
    with pytest.raises(JSONDecodeError):
        decoder.decode('{')
    with pytest.raises(JSONDecodeError):
        decoder.decode('nul')

def test_decode_unicode_and_escapes_s2_6():
    decoder = JSONDecoder()
    assert decoder.decode('"\\u00e9"') == 'é'
    assert decoder.decode('"\\n\\t"') == '\n\t'
    assert decoder.decode('"\\"quoted\\""') == '"quoted"'

def test_decode_nested_structures_s2_7():
    decoder = JSONDecoder()
    s = '{"a": [1, {"b": [true, false, null]}], "c": {"d": 1.5}}'
    expected = {'a': [1, {'b': [True, False, None]}], 'c': {'d': 1.5}}
    assert decoder.decode(s) == expected

def test_decode_returns_correct_end_handling_s2_8():
    decoder = JSONDecoder()
    assert decoder.decode('123   ') == 123
    with pytest.raises(JSONDecodeError) as exc_info:
        decoder.decode('123x')
    assert exc_info.value.pos == 3

# === Segment 3 ===
import pytest
from json.decoder import JSONDecoder
from json import JSONDecodeError

def test_raw_decode_simple_object_s3_1():
    decoder = JSONDecoder()
    obj, end = decoder.raw_decode('{"a": 1}')
    assert obj == {'a': 1}
    assert end == 8

def test_raw_decode_with_trailing_data_s3_2():
    decoder = JSONDecoder()
    obj, end = decoder.raw_decode('{"a": 1} trailing')
    assert obj == {'a': 1}
    assert end == 8

def test_raw_decode_with_idx_s3_3():
    decoder = JSONDecoder()
    s = '   {"a": 1}'
    obj, end = decoder.raw_decode(s, 3)
    assert obj == {'a': 1}
    assert end == 11

def test_raw_decode_array_s3_4():
    decoder = JSONDecoder()
    obj, end = decoder.raw_decode('[1, 2, 3]')
    assert obj == [1, 2, 3]
    assert end == 9

def test_raw_decode_string_s3_5():
    decoder = JSONDecoder()
    obj, end = decoder.raw_decode('"hello"')
    assert obj == 'hello'
    assert end == 7

def test_raw_decode_number_s3_6():
    decoder = JSONDecoder()
    obj, end = decoder.raw_decode('42')
    assert obj == 42
    assert end == 2

def test_raw_decode_true_s3_7():
    decoder = JSONDecoder()
    obj, end = decoder.raw_decode('true')
    assert obj is True
    assert end == 4

def test_raw_decode_false_s3_8():
    decoder = JSONDecoder()
    obj, end = decoder.raw_decode('false')
    assert obj is False
    assert end == 5

def test_raw_decode_null_s3_9():
    decoder = JSONDecoder()
    obj, end = decoder.raw_decode('null')
    assert obj is None
    assert end == 4

def test_raw_decode_empty_string_raises_s3_10():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        decoder.raw_decode('')

def test_raw_decode_invalid_raises_s3_11():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        decoder.raw_decode('{invalid}')

def test_raw_decode_whitespace_only_raises_s3_12():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        decoder.raw_decode('   ')

def test_raw_decode_nested_s3_13():
    decoder = JSONDecoder()
    s = '{"a": [1, {"b": 2}], "c": null}'
    obj, end = decoder.raw_decode(s)
    assert obj == {'a': [1, {'b': 2}], 'c': None}
    assert end == len(s)

def test_raw_decode_idx_at_end_raises_s3_14():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        decoder.raw_decode('123', 3)

def test_raw_decode_returns_tuple_s3_15():
    decoder = JSONDecoder()
    result = decoder.raw_decode('1')
    assert isinstance(result, tuple)
    assert len(result) == 2

# === Segment 4 ===
import importlib
import json.decoder
from json.decoder import JSONDecoder, JSONDecodeError

def test_decoder_try_import_s4_1():
    """
    Ensure the module-level try/except block in json.decoder (line 6) is executed.

    The try/except attempts to import the C-accelerated scanstring.  Re-importing
    (reloading) the module forces the interpreter to re-execute all top-level
    statements, including the `try:` at line 6, and verifies the resulting
    module state is consistent.
    """
    importlib.reload(json.decoder)
    assert json.decoder.c_scanstring is None or callable(json.decoder.c_scanstring)
    assert hasattr(json.decoder, 'JSONDecoder')
    assert hasattr(json.decoder, 'JSONDecodeError')
    decoder = json.decoder.JSONDecoder()
    assert decoder.decode('{"a": 1}') == {'a': 1}
    assert decoder.decode('[1, 2, 3]') == [1, 2, 3]
    assert json.decoder.JSONDecoder is not JSONDecoder
    assert json.decoder.JSONDecodeError is not JSONDecodeError
    assert issubclass(json.decoder.JSONDecodeError, ValueError)

# === Segment 5 ===
import pytest
from json.decoder import JSONObject, JSONDecoder

def test_jsonobject_reaches_while_true_s5_1():
    """
    Test that JSONObject reaches the `while True:` loop (line 167)
    by providing a string where the first character after the opening
    brace is a double quote, so the initial `if nextchar != '"'` block
    is skipped and execution proceeds to the loop.
    """
    s = '{"a": 1}'
    end = 1
    decoder = JSONDecoder()
    scan_once = decoder.scan_once
    result, new_end = JSONObject((s, end), True, scan_once, None, None)
    assert result == {'a': 1}
    assert new_end == len(s)

# === Segment 6 ===
import pytest
from json.decoder import JSONArray

def test_jsonarray_reaches_line_229_with_closing_bracket_s6_1():
    """
    Test that JSONArray reaches line 229 (`if nextchar == ']':`)
    when the input starts with a closing bracket.
    """

    def scan_once(s, idx):
        raise AssertionError('scan_once should not be called for an empty array')
    values, end = JSONArray((']', 0), scan_once)
    assert values == []
    assert end == 1
    values, end = JSONArray(('   ]', 0), scan_once)
    assert values == []
    assert end == 4
    values, end = JSONArray(('\t\n]', 0), scan_once)
    assert values == []
    assert end == 3

# === Segment 7 ===
import pytest
from json.decoder import JSONArray

def test_jsonarray_reaches_line_251_s7_1():
    """
    Test that JSONArray reaches line 251: `if s[end] in _ws:`
    
    To reach line 251, we need:
    1. A valid array with at least one element
    2. After the element, a comma
    3. After the comma, at least one whitespace character (line 249 True)
    4. After that whitespace, another character (line 251 reached)
    
    Input: '[1, 	2]'
    - Position 0: '['
    - Position 1: '1' (first value)
    - Position 2: ','
    - Position 3: ' ' (first whitespace after comma)
    - Position 4: '	' (second whitespace after comma)
    - Position 5: '2' (second value)
    - Position 6: ']'
    """

    def mock_scan_once(s, end):
        return (s[end], end + 1)
    s = '[1, \t2]'
    end = 1
    result, new_end = JSONArray((s, end), mock_scan_once)
    assert result == ['1', '2']
    assert new_end == 7

def test_jsonarray_reaches_line_251_with_multiple_whitespace_s7_2():
    """
    Test that JSONArray reaches line 251 with multiple whitespace characters.
    
    Input: '[1,   	
2]'
    - Position 0: '['
    - Position 1: '1' (first value)
    - Position 2: ','
    - Position 3: ' ' (first whitespace after comma)
    - Position 4: ' ' (second whitespace after comma)
    - Position 5: '	' (third whitespace after comma)
    - Position 6: '
' (fourth whitespace after comma)
    - Position 7: '2' (second value)
    - Position 8: ']'
    """

    def mock_scan_once(s, end):
        return (s[end], end + 1)
    s = '[1,   \t\n2]'
    end = 1
    result, new_end = JSONArray((s, end), mock_scan_once)
    assert result == ['1', '2']
    assert new_end == 10

# === Segment 8 ===
import json
from json.decoder import JSONObject, JSONDecoder

def test_jsonobject_multiple_spaces_after_colon_s8_1():
    """Reach line 182: two consecutive whitespace chars after ':' in an object."""
    decoder = JSONDecoder()
    s = '{"a":  1}'
    result, end = JSONObject((s, 1), True, decoder.scan_once, None, None)
    assert result == {'a': 1}
    assert end == len(s)

def test_jsonobject_multiple_tabs_after_colon_s8_2():
    """Reach line 182 with tab whitespace characters."""
    decoder = JSONDecoder()
    s = '{"key":\t\t"value"}'
    result, end = JSONObject((s, 1), True, decoder.scan_once, None, None)
    assert result == {'key': 'value'}
    assert end == len(s)

def test_jsonobject_multiple_newlines_after_colon_s8_3():
    """Reach line 182 with newline whitespace characters."""
    decoder = JSONDecoder()
    s = '{"a":\n\n1}'
    result, end = JSONObject((s, 1), True, decoder.scan_once, None, None)
    assert result == {'a': 1}
    assert end == len(s)

def test_json_loads_multiple_whitespace_after_colon_s8_4():
    """End-to-end check via json.loads for multiple whitespace after ':'."""
    assert json.loads('{"a":  1}') == {'a': 1}
    assert json.loads('{"a": \t 1}') == {'a': 1}
    assert json.loads('{"a":\n\n1}') == {'a': 1}
    assert json.loads('{"a":\r\n\r\n1}') == {'a': 1}

# === Segment 9 ===
import pytest
from json.decoder import JSONObject

def test_jsonobject_empty_object_executes_line_156_s9_1():
    """JSONObject must execute line 156 when nextchar is '}'.

    Line 156 is: if object_pairs_hook is not None:
    This line is reached when the input is an empty object '}'.
    """
    result, end = JSONObject(('}', 0), True, None, None, None)
    assert result == {}
    assert end == 1

    def hook(pairs):
        return {'hooked': pairs}
    result, end = JSONObject(('}', 0), True, None, None, hook)
    assert result == {'hooked': []}
    assert end == 1

# === Segment 10 ===
import pytest
from json.decoder import JSONObject

def test_jsonobject_empty_object_executes_line_161_s10_1():
    """JSONObject must execute line 161 when nextchar is '}',
    object_pairs_hook is None, and object_hook is not None.

    Line 161 is: pairs = object_hook(pairs)
    This line is reached when the input is an empty object '}',
    object_pairs_hook is None (so we don't return early at line 158),
    and object_hook is not None (so the condition at line 160 is True).
    """

    def hook(d):
        assert d == {}
        return {'hooked': d}
    result, end = JSONObject(('}', 0), True, None, hook, None)
    assert result == {'hooked': {}}
    assert end == 1
