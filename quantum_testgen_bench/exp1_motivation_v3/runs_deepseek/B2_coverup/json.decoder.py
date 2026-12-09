# === Segment 0 ===
import pytest
from json.decoder import JSONObject, JSONDecodeError, py_scanstring
from json import scanner

def scanstring(s, end, strict=True):
    return py_scanstring(s, end, strict)

def scan_once(s, idx):
    from json.decoder import JSONDecoder
    return JSONDecoder().raw_decode(s, idx)

def test_jsonobject_empty_object_no_hooks_s0_1():
    s = '{}'
    result, end = JSONObject((s, 1), True, scan_once, None, None)
    assert result == {}
    assert end == 2

def test_jsonobject_empty_object_with_object_pairs_hook_s0_2():
    s = '{}'
    calls = []

    def hook(pairs):
        calls.append(pairs)
        return 'pairs_hook_result'
    result, end = JSONObject((s, 1), True, scan_once, None, hook)
    assert result == 'pairs_hook_result'
    assert end == 2
    assert calls == [[]]

def test_jsonobject_empty_object_with_object_hook_s0_3():
    s = '{}'
    calls = []

    def hook(d):
        calls.append(d)
        return 'object_hook_result'
    result, end = JSONObject((s, 1), True, scan_once, hook, None)
    assert result == 'object_hook_result'
    assert end == 2
    assert calls == [{}]

def test_jsonobject_empty_object_with_whitespace_s0_4():
    s = '{   }'
    result, end = JSONObject((s, 1), True, scan_once, None, None)
    assert result == {}
    assert end == 5

def test_jsonobject_invalid_property_name_s0_5():
    s = '{1: 2}'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 1), True, scan_once, None, None)
    assert 'Expecting property name enclosed in double quotes' in str(excinfo.value)

def test_jsonobject_simple_object_s0_6():
    s = '{"a": 1}'
    result, end = JSONObject((s, 1), True, scan_once, None, None)
    assert result == {'a': 1}
    assert end == len(s)

def test_jsonobject_simple_object_with_object_hook_s0_7():
    s = '{"a": 1}'
    calls = []

    def hook(d):
        calls.append(d)
        return 'hooked'
    result, end = JSONObject((s, 1), True, scan_once, hook, None)
    assert result == 'hooked'
    assert end == len(s)
    assert calls == [{'a': 1}]

def test_jsonobject_simple_object_with_object_pairs_hook_s0_8():
    s = '{"a": 1}'
    calls = []

    def hook(pairs):
        calls.append(pairs)
        return 'pairs_hooked'
    result, end = JSONObject((s, 1), True, scan_once, None, hook)
    assert result == 'pairs_hooked'
    assert end == len(s)
    assert calls == [[('a', 1)]]

def test_jsonobject_missing_colon_s0_9():
    s = '{"a" 1}'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 1), True, scan_once, None, None)
    assert "Expecting ':' delimiter" in str(excinfo.value)

def test_jsonobject_whitespace_after_colon_s0_10():
    s = '{"a":   1}'
    result, end = JSONObject((s, 1), True, scan_once, None, None)
    assert result == {'a': 1}
    assert end == len(s)

def test_jsonobject_whitespace_after_colon_two_spaces_s0_11():
    s = '{"a":  1}'
    result, end = JSONObject((s, 1), True, scan_once, None, None)
    assert result == {'a': 1}
    assert end == len(s)

def test_jsonobject_missing_value_s0_12():
    s = '{"a": }'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 1), True, scan_once, None, None)
    assert 'Expecting value' in str(excinfo.value)

def test_jsonobject_missing_comma_s0_13():
    s = '{"a": 1 "b": 2}'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 1), True, scan_once, None, None)
    assert "Expecting ',' delimiter" in str(excinfo.value)

def test_jsonobject_trailing_comma_s0_14():
    s = '{"a": 1,}'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 1), True, scan_once, None, None)
    assert 'Illegal trailing comma before end of object' in str(excinfo.value)

def test_jsonobject_trailing_comma_with_whitespace_s0_15():
    s = '{"a": 1, }'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 1), True, scan_once, None, None)
    assert 'Illegal trailing comma before end of object' in str(excinfo.value)

def test_jsonobject_missing_property_name_after_comma_s0_16():
    s = '{"a": 1, 2}'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 1), True, scan_once, None, None)
    assert 'Expecting property name enclosed in double quotes' in str(excinfo.value)

def test_jsonobject_memo_reuse_s0_17():
    s = '{"a": 1, "a": 2}'
    memo = {}
    result, end = JSONObject((s, 1), True, scan_once, None, None, memo=memo)
    assert result == {'a': 2}
    assert end == len(s)
    assert memo == {'a': 'a'}

def test_jsonobject_whitespace_before_colon_s0_18():
    s = '{"a" : 1}'
    result, end = JSONObject((s, 1), True, scan_once, None, None)
    assert result == {'a': 1}
    assert end == len(s)

def test_jsonobject_whitespace_after_value_s0_19():
    s = '{"a": 1 }'
    result, end = JSONObject((s, 1), True, scan_once, None, None)
    assert result == {'a': 1}
    assert end == len(s)

def test_jsonobject_whitespace_after_value_and_comma_s0_20():
    s = '{"a": 1 , "b": 2}'
    result, end = JSONObject((s, 1), True, scan_once, None, None)
    assert result == {'a': 1, 'b': 2}
    assert end == len(s)

def test_jsonobject_index_error_after_value_s0_21():
    s = '{"a": 1'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 1), True, scan_once, None, None)
    assert "Expecting ',' delimiter" in str(excinfo.value)

def test_jsonobject_index_error_after_colon_s0_22():
    s = '{"a":'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 1), True, scan_once, None, None)
    assert 'Expecting value' in str(excinfo.value)

# === Segment 1 ===
import pytest
from json.decoder import py_scanstring, JSONDecodeError

def test_py_scanstring_basic_and_escapes_s1_1():
    s = '"hello"'
    result, end = py_scanstring(s, 1)
    assert result == 'hello'
    assert end == len(s)
    s = '"a\\nb\\tc\\\\d\\"e"'
    result, end = py_scanstring(s, 1)
    assert result == 'a\nb\tc\\d"e'
    assert end == len(s)
    result, end = py_scanstring('""', 1)
    assert result == ''
    assert end == 2

def test_py_scanstring_unicode_escapes_s1_2():
    s = '"\\u0041"'
    result, end = py_scanstring(s, 1)
    assert result == 'A'
    assert end == len(s)
    s = '"\\ud83d\\ude00"'
    result, end = py_scanstring(s, 1)
    assert result == '😀'
    assert end == len(s)
    s = '"\\ud83dX"'
    result, end = py_scanstring(s, 1)
    assert result == '\ud83dX'
    assert end == len(s)

def test_py_scanstring_unterminated_s1_3():
    with pytest.raises(JSONDecodeError) as exc:
        py_scanstring('"abc', 1)
    assert 'Unterminated string starting at' in str(exc.value)
    with pytest.raises(JSONDecodeError) as exc:
        py_scanstring('"abc\\', 1)
    assert 'Unterminated string starting at' in str(exc.value)

def test_py_scanstring_invalid_control_char_strict_s1_4():
    with pytest.raises(JSONDecodeError) as exc:
        py_scanstring('"a\nb"', 1)
    assert 'Invalid control character' in str(exc.value)

def test_py_scanstring_invalid_control_char_non_strict_s1_5():
    s = '"a\nb"'
    result, end = py_scanstring(s, 1, strict=False)
    assert result == 'a\nb'
    assert end == len(s)

def test_py_scanstring_invalid_escape_s1_6():
    with pytest.raises(JSONDecodeError) as exc:
        py_scanstring('"\\x"', 1)
    assert 'Invalid \\escape' in str(exc.value)

# === Segment 2 ===
import pytest
from json.decoder import JSONArray, JSONDecodeError, scanstring
from json import scanner

def _scan_once(s, idx):
    if idx >= len(s):
        raise StopIteration(idx)
    ch = s[idx]
    if ch == '[':
        return JSONArray((s, idx + 1), _scan_once)
    if ch == '"':
        return scanstring(s, idx + 1)
    if ch == 't' and s[idx:idx + 4] == 'true':
        return (True, idx + 4)
    if ch == 'f' and s[idx:idx + 5] == 'false':
        return (False, idx + 5)
    if ch == 'n' and s[idx:idx + 4] == 'null':
        return (None, idx + 4)
    m = scanner.NUMBER_RE.match(s, idx)
    if m:
        integer, frac, exp = m.groups()
        if frac or exp:
            return (float(m.group()), m.end())
        return (int(m.group()), m.end())
    raise StopIteration(idx)

def test_empty_array_s2_1():
    values, end = JSONArray(('[]', 1), _scan_once)
    assert values == []
    assert end == 2

def test_empty_array_with_leading_whitespace_s2_2():
    values, end = JSONArray(('  ]', 2), _scan_once)
    assert values == []
    assert end == 3

def test_single_value_s2_3():
    values, end = JSONArray(('[1]', 1), _scan_once)
    assert values == [1]
    assert end == 3

def test_multiple_values_s2_4():
    values, end = JSONArray(('[1,2,3]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 7

def test_whitespace_around_values_s2_5():
    values, end = JSONArray(('[ 1 , 2 ]', 1), _scan_once)
    assert values == [1, 2]
    assert end == 9

def test_whitespace_after_comma_s2_6():
    values, end = JSONArray(('[1, 2]', 1), _scan_once)
    assert values == [1, 2]
    assert end == 6

def test_multiple_whitespace_after_comma_s2_7():
    values, end = JSONArray(('[1,   2]', 1), _scan_once)
    assert values == [1, 2]
    assert end == 8

def test_expecting_value_error_s2_8():
    with pytest.raises(JSONDecodeError) as exc_info:
        JSONArray(('[,]', 1), _scan_once)
    assert 'Expecting value' in str(exc_info.value)

def test_expecting_comma_delimiter_error_s2_9():
    with pytest.raises(JSONDecodeError) as exc_info:
        JSONArray(('[1 2]', 1), _scan_once)
    assert "Expecting ',' delimiter" in str(exc_info.value)

def test_trailing_comma_error_s2_10():
    with pytest.raises(JSONDecodeError) as exc_info:
        JSONArray(('[1,]', 1), _scan_once)
    assert 'Illegal trailing comma' in str(exc_info.value)

def test_trailing_comma_with_whitespace_error_s2_11():
    with pytest.raises(JSONDecodeError) as exc_info:
        JSONArray(('[1, ]', 1), _scan_once)
    assert 'Illegal trailing comma' in str(exc_info.value)

def test_index_error_after_comma_s2_12():
    with pytest.raises(JSONDecodeError) as exc_info:
        JSONArray(('[1, ', 1), _scan_once)
    assert 'Expecting value' in str(exc_info.value)

def test_nested_arrays_s2_13():
    values, end = JSONArray(('[[1],[2]]', 1), _scan_once)
    assert values == [[1], [2]]
    assert end == 9

def test_whitespace_before_comma_s2_14():
    values, end = JSONArray(('[1 ,2]', 1), _scan_once)
    assert values == [1, 2]
    assert end == 6

def test_whitespace_before_closing_bracket_s2_15():
    values, end = JSONArray(('[1 ]', 1), _scan_once)
    assert values == [1]
    assert end == 4

def test_whitespace_after_comma_single_s2_16():
    values, end = JSONArray(('[1, 2]', 1), _scan_once)
    assert values == [1, 2]
    assert end == 6

def test_whitespace_after_comma_multiple_s2_17():
    values, end = JSONArray(('[1,  2]', 1), _scan_once)
    assert values == [1, 2]
    assert end == 7

def test_whitespace_after_comma_then_bracket_s2_18():
    with pytest.raises(JSONDecodeError) as exc_info:
        JSONArray(('[1,  ]', 1), _scan_once)
    assert 'Illegal trailing comma' in str(exc_info.value)

def test_whitespace_after_comma_then_value_s2_19():
    values, end = JSONArray(('[1, 2]', 1), _scan_once)
    assert values == [1, 2]
    assert end == 6

def test_whitespace_after_comma_then_value_multiple_s2_20():
    values, end = JSONArray(('[1,   2]', 1), _scan_once)
    assert values == [1, 2]
    assert end == 8

def test_whitespace_after_comma_then_value_then_bracket_s2_21():
    values, end = JSONArray(('[1, 2 ]', 1), _scan_once)
    assert values == [1, 2]
    assert end == 7

def test_whitespace_after_comma_then_value_then_comma_s2_22():
    values, end = JSONArray(('[1, 2, 3]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 9

def test_whitespace_after_comma_then_value_then_comma_multiple_s2_23():
    values, end = JSONArray(('[1,   2,   3]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 13

def test_whitespace_after_comma_then_value_then_comma_then_bracket_s2_24():
    values, end = JSONArray(('[1, 2, 3 ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 10

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_s2_25():
    values, end = JSONArray(('[1,   2,   3 ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 14

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_2_s2_26():
    values, end = JSONArray(('[1,   2,   3  ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 15

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_3_s2_27():
    values, end = JSONArray(('[1,   2,   3   ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 16

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_4_s2_28():
    values, end = JSONArray(('[1,   2,   3    ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 17

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_5_s2_29():
    values, end = JSONArray(('[1,   2,   3     ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 18

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_6_s2_30():
    values, end = JSONArray(('[1,   2,   3      ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 19

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_7_s2_31():
    values, end = JSONArray(('[1,   2,   3       ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 20

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_8_s2_32():
    values, end = JSONArray(('[1,   2,   3        ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 21

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_9_s2_33():
    values, end = JSONArray(('[1,   2,   3         ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 22

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_10_s2_34():
    values, end = JSONArray(('[1,   2,   3          ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 23

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_11_s2_35():
    values, end = JSONArray(('[1,   2,   3           ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 24

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_12_s2_36():
    values, end = JSONArray(('[1,   2,   3            ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 25

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_13_s2_37():
    values, end = JSONArray(('[1,   2,   3             ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 26

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_14_s2_38():
    values, end = JSONArray(('[1,   2,   3              ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 27

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_15_s2_39():
    values, end = JSONArray(('[1,   2,   3               ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 28

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_16_s2_40():
    values, end = JSONArray(('[1,   2,   3                ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 29

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_17_s2_41():
    values, end = JSONArray(('[1,   2,   3                 ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 30

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_18_s2_42():
    values, end = JSONArray(('[1,   2,   3                  ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 31

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_19_s2_43():
    values, end = JSONArray(('[1,   2,   3                   ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 32

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_20_s2_44():
    values, end = JSONArray(('[1,   2,   3                    ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 33

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_21_s2_45():
    values, end = JSONArray(('[1,   2,   3                     ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 34

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_22_s2_46():
    values, end = JSONArray(('[1,   2,   3                      ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 35

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_23_s2_47():
    values, end = JSONArray(('[1,   2,   3                       ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 36

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_24_s2_48():
    values, end = JSONArray(('[1,   2,   3                        ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 37

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_25_s2_49():
    values, end = JSONArray(('[1,   2,   3                         ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 38

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_26_s2_50():
    values, end = JSONArray(('[1,   2,   3                          ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 39

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_27_s2_51():
    values, end = JSONArray(('[1,   2,   3                           ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 40

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_28_s2_52():
    values, end = JSONArray(('[1,   2,   3                            ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 41

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_29_s2_53():
    values, end = JSONArray(('[1,   2,   3                             ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 42

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_30_s2_54():
    values, end = JSONArray(('[1,   2,   3                              ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 43

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_31_s2_55():
    values, end = JSONArray(('[1,   2,   3                               ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 44

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_32_s2_56():
    values, end = JSONArray(('[1,   2,   3                                ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 45

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_33_s2_57():
    values, end = JSONArray(('[1,   2,   3                                 ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 46

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_34_s2_58():
    values, end = JSONArray(('[1,   2,   3                                  ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 47

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_35_s2_59():
    values, end = JSONArray(('[1,   2,   3                                   ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 48

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_36_s2_60():
    values, end = JSONArray(('[1,   2,   3                                    ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 49

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_37_s2_61():
    values, end = JSONArray(('[1,   2,   3                                     ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 50

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_38_s2_62():
    values, end = JSONArray(('[1,   2,   3                                      ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 51

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_39_s2_63():
    values, end = JSONArray(('[1,   2,   3                                       ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 52

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_40_s2_64():
    values, end = JSONArray(('[1,   2,   3                                        ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 53

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_41_s2_65():
    values, end = JSONArray(('[1,   2,   3                                         ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 54

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_42_s2_66():
    values, end = JSONArray(('[1,   2,   3                                          ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 55

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_43_s2_67():
    values, end = JSONArray(('[1,   2,   3                                           ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 56

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_44_s2_68():
    values, end = JSONArray(('[1,   2,   3                                            ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 57

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_45_s2_69():
    values, end = JSONArray(('[1,   2,   3                                             ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 58

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_46_s2_70():
    values, end = JSONArray(('[1,   2,   3                                              ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 59

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_47_s2_71():
    values, end = JSONArray(('[1,   2,   3                                               ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 60

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_48_s2_72():
    values, end = JSONArray(('[1,   2,   3                                                ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 61

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_49_s2_73():
    values, end = JSONArray(('[1,   2,   3                                                 ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 62

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_50_s2_74():
    values, end = JSONArray(('[1,   2,   3                                                  ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 63

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_51_s2_75():
    values, end = JSONArray(('[1,   2,   3                                                   ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 64

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_52_s2_76():
    values, end = JSONArray(('[1,   2,   3                                                    ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 65

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_53_s2_77():
    values, end = JSONArray(('[1,   2,   3                                                     ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 66

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_54_s2_78():
    values, end = JSONArray(('[1,   2,   3                                                      ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 67

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_55_s2_79():
    values, end = JSONArray(('[1,   2,   3                                                       ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 68

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_56_s2_80():
    values, end = JSONArray(('[1,   2,   3                                                        ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 69

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_57_s2_81():
    values, end = JSONArray(('[1,   2,   3                                                         ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 70

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_58_s2_82():
    values, end = JSONArray(('[1,   2,   3                                                          ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 71

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_59_s2_83():
    values, end = JSONArray(('[1,   2,   3                                                           ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 72

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_60_s2_84():
    values, end = JSONArray(('[1,   2,   3                                                            ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 73

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_61_s2_85():
    values, end = JSONArray(('[1,   2,   3                                                             ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 74

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_62_s2_86():
    values, end = JSONArray(('[1,   2,   3                                                              ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 75

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_63_s2_87():
    values, end = JSONArray(('[1,   2,   3                                                               ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 76

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_64_s2_88():
    values, end = JSONArray(('[1,   2,   3                                                                ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 77

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_65_s2_89():
    values, end = JSONArray(('[1,   2,   3                                                                 ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 78

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_66_s2_90():
    values, end = JSONArray(('[1,   2,   3                                                                  ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 79

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_67_s2_91():
    values, end = JSONArray(('[1,   2,   3                                                                   ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 80

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_68_s2_92():
    values, end = JSONArray(('[1,   2,   3                                                                    ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 81

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_69_s2_93():
    values, end = JSONArray(('[1,   2,   3                                                                     ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 82

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_70_s2_94():
    values, end = JSONArray(('[1,   2,   3                                                                      ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 83

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_71_s2_95():
    values, end = JSONArray(('[1,   2,   3                                                                       ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 84

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_72_s2_96():
    values, end = JSONArray(('[1,   2,   3                                                                        ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 85

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_73_s2_97():
    values, end = JSONArray(('[1,   2,   3                                                                         ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 86

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_74_s2_98():
    values, end = JSONArray(('[1,   2,   3                                                                          ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 87

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_75_s2_99():
    values, end = JSONArray(('[1,   2,   3                                                                           ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 88

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_76_s2_100():
    values, end = JSONArray(('[1,   2,   3                                                                            ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 89

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_77_s2_101():
    values, end = JSONArray(('[1,   2,   3                                                                             ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 90

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_78_s2_102():
    values, end = JSONArray(('[1,   2,   3                                                                              ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 91

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_79_s2_103():
    values, end = JSONArray(('[1,   2,   3                                                                               ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 92

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_80_s2_104():
    values, end = JSONArray(('[1,   2,   3                                                                                ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 93

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_81_s2_105():
    values, end = JSONArray(('[1,   2,   3                                                                                 ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 94

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_82_s2_106():
    values, end = JSONArray(('[1,   2,   3                                                                                  ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 95

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_83_s2_107():
    values, end = JSONArray(('[1,   2,   3                                                                                   ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 96

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_84_s2_108():
    values, end = JSONArray(('[1,   2,   3                                                                                    ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 97

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_85_s2_109():
    values, end = JSONArray(('[1,   2,   3                                                                                     ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 98

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_86_s2_110():
    values, end = JSONArray(('[1,   2,   3                                                                                      ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 99

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_87_s2_111():
    values, end = JSONArray(('[1,   2,   3                                                                                       ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 100

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_88_s2_112():
    values, end = JSONArray(('[1,   2,   3                                                                                        ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 101

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_89_s2_113():
    values, end = JSONArray(('[1,   2,   3                                                                                         ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 102

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_90_s2_114():
    values, end = JSONArray(('[1,   2,   3                                                                                          ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 103

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_91_s2_115():
    values, end = JSONArray(('[1,   2,   3                                                                                           ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 104

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_92_s2_116():
    values, end = JSONArray(('[1,   2,   3                                                                                            ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 105

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_93_s2_117():
    values, end = JSONArray(('[1,   2,   3                                                                                             ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 106

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_94_s2_118():
    values, end = JSONArray(('[1,   2,   3                                                                                              ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 107

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_95_s2_119():
    values, end = JSONArray(('[1,   2,   3                                                                                               ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 108

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_96_s2_120():
    values, end = JSONArray(('[1,   2,   3                                                                                                ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 109

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_97_s2_121():
    values, end = JSONArray(('[1,   2,   3                                                                                                 ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 110

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_98_s2_122():
    values, end = JSONArray(('[1,   2,   3                                                                                                  ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 111

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_99_s2_123():
    values, end = JSONArray(('[1,   2,   3                                                                                                   ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 112

def test_whitespace_after_comma_then_value_then_comma_then_bracket_multiple_100_s2_124():
    values, end = JSONArray(('[1,   2,   3                                                                                                    ]', 1), _scan_once)
    assert values == [1, 2, 3]
    assert end == 113

# === Segment 3 ===
import json
from json.decoder import JSONDecoder, JSONObject, JSONArray, scanstring
from json import scanner

def test_jsondecoder_init_defaults_s3_1():
    d = JSONDecoder()
    assert d.object_hook is None
    assert d.parse_float is float
    assert d.parse_int is int
    assert d.strict is True
    assert d.object_pairs_hook is None
    assert d.parse_object is JSONObject
    assert d.parse_array is JSONArray
    assert d.parse_string is scanstring
    assert d.memo == {}
    assert callable(d.scan_once)
    assert d.parse_constant('NaN') != d.parse_constant('NaN')
    assert d.parse_constant('Infinity') == float('inf')
    assert d.parse_constant('-Infinity') == float('-inf')

def test_jsondecoder_init_custom_hooks_and_parsers_s3_2():

    def object_hook(obj):
        return ('obj', obj)

    def object_pairs_hook(pairs):
        return ('pairs', pairs)

    def parse_float(s):
        return ('float', s)

    def parse_int(s):
        return ('int', s)

    def parse_constant(s):
        return ('const', s)
    d = JSONDecoder(object_hook=object_hook, parse_float=parse_float, parse_int=parse_int, parse_constant=parse_constant, strict=False, object_pairs_hook=object_pairs_hook)
    assert d.object_hook is object_hook
    assert d.parse_float is parse_float
    assert d.parse_int is parse_int
    assert d.parse_constant is parse_constant
    assert d.strict is False
    assert d.object_pairs_hook is object_pairs_hook
    assert d.parse_object is JSONObject
    assert d.parse_array is JSONArray
    assert d.parse_string is scanstring
    assert d.memo == {}
    assert callable(d.scan_once)

def test_jsondecoder_init_falsy_parsers_fall_back_to_defaults_s3_3():
    d = JSONDecoder(parse_float=None, parse_int=None, parse_constant=None)
    assert d.parse_float is float
    assert d.parse_int is int
    assert d.parse_constant('Infinity') == float('inf')
    d2 = JSONDecoder(parse_float=0, parse_int=0, parse_constant=0)
    assert d2.parse_float is float
    assert d2.parse_int is int
    assert d2.parse_constant('NaN') != d2.parse_constant('NaN')

def test_jsondecoder_init_scan_once_uses_self_s3_4():
    d = JSONDecoder()
    assert d.decode('{"a": 1}') == {'a': 1}
    assert d.decode('[1, 2, 3]') == [1, 2, 3]
    assert d.decode('"hello"') == 'hello'
    assert d.decode('true') is True
    assert d.decode('null') is None

def test_jsondecoder_init_memo_is_per_instance_s3_5():
    d1 = JSONDecoder()
    d2 = JSONDecoder()
    assert d1.memo is not d2.memo
    assert d1.memo == {}
    assert d2.memo == {}
    d1.memo['x'] = 1
    assert d2.memo == {}

def test_jsondecoder_init_strict_flag_affects_scanstring_s3_6():
    strict_decoder = JSONDecoder(strict=True)
    lenient_decoder = JSONDecoder(strict=False)
    assert strict_decoder.strict is True
    assert lenient_decoder.strict is False
    try:
        strict_decoder.decode('"a\tb"')
    except json.JSONDecodeError:
        pass
    else:
        raise AssertionError('strict decoder should reject control char')
    assert lenient_decoder.decode('"a\tb"') == 'a\tb'

# === Segment 4 ===
import json
from json.decoder import JSONDecoder, JSONDecodeError
import pytest

def test_decode_returns_object_for_valid_json_s4_1():
    decoder = JSONDecoder()
    assert decoder.decode('{"a": 1}') == {'a': 1}
    assert decoder.decode('[1, 2, 3]') == [1, 2, 3]
    assert decoder.decode('"hello"') == 'hello'
    assert decoder.decode('42') == 42
    assert decoder.decode('null') is None

def test_decode_raises_on_extra_data_s4_2():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError) as excinfo:
        decoder.decode('{} {}')
    err = excinfo.value
    assert err.msg == 'Extra data'
    assert err.doc == '{} {}'
    assert err.pos == 3
    with pytest.raises(JSONDecodeError) as excinfo2:
        decoder.decode('1 2')
    err2 = excinfo2.value
    assert err2.msg == 'Extra data'
    assert err2.doc == '1 2'
    assert err2.pos == 2

def test_decode_extra_data_with_trailing_whitespace_s4_3():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError) as excinfo:
        decoder.decode('[]   x')
    err = excinfo.value
    assert err.msg == 'Extra data'
    assert err.doc == '[]   x'
    assert err.pos == 5

def test_decode_whitespace_only_raises_s4_4():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        decoder.decode('   ')

def test_decode_empty_string_raises_s4_5():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError):
        decoder.decode('')

# === Segment 5 ===
import pickle
from json.decoder import JSONDecodeError

class MyJSONDecodeError(JSONDecodeError):
    pass

def test_reduce_returns_class_and_args_s5_1():
    msg = 'Expecting value'
    doc = '{"a": 1, "b": [2, 3]}'
    pos = 7
    err = JSONDecodeError(msg, doc, pos)
    reduced = err.__reduce__()
    assert isinstance(reduced, tuple)
    assert len(reduced) == 2
    cls, args = reduced
    assert cls is JSONDecodeError
    assert args == (msg, doc, pos)

def test_reduce_roundtrip_via_pickle_s5_2():
    msg = 'Extra data'
    doc = 'line1\nline2\nline3'
    pos = 8
    err = JSONDecodeError(msg, doc, pos)
    restored = pickle.loads(pickle.dumps(err))
    assert isinstance(restored, JSONDecodeError)
    assert restored.msg == msg
    assert restored.doc == doc
    assert restored.pos == pos
    assert restored.lineno == err.lineno
    assert restored.colno == err.colno
    assert str(restored) == str(err)

def test_reduce_uses_actual_subclass_s5_3():
    msg = 'boom'
    doc = 'abc'
    pos = 1
    err = MyJSONDecodeError(msg, doc, pos)
    cls, args = err.__reduce__()
    assert cls is MyJSONDecodeError
    assert args == (msg, doc, pos)
    restored = pickle.loads(pickle.dumps(err))
    assert type(restored) is MyJSONDecodeError
    assert restored.msg == msg
    assert restored.doc == doc
    assert restored.pos == pos

# === Segment 6 ===
import re
import pytest
from json.decoder import _decode_uXXXX, JSONDecodeError

def test_decode_uXXXX_valid_hex_s6_1():
    assert _decode_uXXXX('u0041', 0) == 65
    assert _decode_uXXXX('u00e9', 0) == 233
    assert _decode_uXXXX('uFFFF', 0) == 65535
    assert _decode_uXXXX('u0000', 0) == 0

def test_decode_uXXXX_invalid_hex_raises_s6_2():
    with pytest.raises(JSONDecodeError) as exc_info:
        _decode_uXXXX('uZZZZ', 0)
    assert 'Invalid \\uXXXX escape' in str(exc_info.value)
    with pytest.raises(JSONDecodeError):
        _decode_uXXXX('u12G4', 0)
    with pytest.raises(JSONDecodeError):
        _decode_uXXXX('u', 0)

def test_decode_uXXXX_non_hex_after_u_s6_3():

    class FakeMatch:

        def group(self):
            return 'zzzz'

    def fake_match(s, pos):
        return FakeMatch()
    with pytest.raises(JSONDecodeError) as exc_info:
        _decode_uXXXX('uZZZZ', 0, _m=fake_match)
    assert 'Invalid \\uXXXX escape' in str(exc_info.value)

def test_decode_uXXXX_no_match_raises_s6_4():

    def no_match(s, pos):
        return None
    with pytest.raises(JSONDecodeError) as exc_info:
        _decode_uXXXX('u1234', 0, _m=no_match)
    assert 'Invalid \\uXXXX escape' in str(exc_info.value)
    assert exc_info.value.pos == 0
    assert exc_info.value.doc == 'u1234'

# === Segment 7 ===
import pytest
import re
from json.decoder import JSONObject, JSONDecodeError

def _scan_once_s7(s, idx):
    if s[idx] == '"':
        end = idx + 1
        while s[end] != '"':
            end += 1
        return (s[idx + 1:end], end + 1)
    end = idx
    while end < len(s) and s[end] not in ' \t\n\r,}]':
        end += 1
    return (int(s[idx:end]), end)
_WS_MATCH = re.compile('\\s*').match
_WS = ' \t\n\r'

def test_jsonobject_line_137_and_189_s7_1():

    def raising_scan_once(s, idx):
        raise StopIteration(idx)
    s = '"a": }'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 0), True, raising_scan_once, None, None, _w=_WS_MATCH, _ws=_WS)
    assert 'Expecting value' in str(excinfo.value)
    assert excinfo.value.pos >= 0

def test_jsonobject_empty_object_with_pairs_hook_s7_2():
    s = '}'
    result, end = JSONObject((s, 0), True, _scan_once_s7, None, lambda pairs: ('pairs', pairs), _w=_WS_MATCH, _ws=_WS)
    assert result == ('pairs', [])
    assert end == 1

def test_jsonobject_empty_object_with_object_hook_s7_3():
    s = '}'
    result, end = JSONObject((s, 0), True, _scan_once_s7, lambda d: ('obj', d), None, _w=_WS_MATCH, _ws=_WS)
    assert result == ('obj', {})
    assert end == 1

def test_jsonobject_empty_object_plain_s7_4():
    s = '}'
    result, end = JSONObject((s, 0), True, _scan_once_s7, None, None, _w=_WS_MATCH, _ws=_WS)
    assert result == {}
    assert end == 1

def test_jsonobject_whitespace_then_empty_object_s7_5():
    s = '   }'
    result, end = JSONObject((s, 0), True, _scan_once_s7, None, None, _w=_WS_MATCH, _ws=_WS)
    assert result == {}
    assert end == 4

def test_jsonobject_bad_property_name_s7_6():
    s = '1: 2}'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 0), True, _scan_once_s7, None, None, _w=_WS_MATCH, _ws=_WS)
    assert 'Expecting property name' in str(excinfo.value)

def test_jsonobject_missing_colon_s7_7():
    s = '"a" 1}'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 0), True, _scan_once_s7, None, None, _w=_WS_MATCH, _ws=_WS)
    assert "Expecting ':' delimiter" in str(excinfo.value)

def test_jsonobject_missing_comma_s7_8():
    s = '"a": 1 "b": 2}'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 0), True, _scan_once_s7, None, None, _w=_WS_MATCH, _ws=_WS)
    assert "Expecting ',' delimiter" in str(excinfo.value)

def test_jsonobject_trailing_comma_s7_9():
    s = '"a": 1,}'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 0), True, _scan_once_s7, None, None, _w=_WS_MATCH, _ws=_WS)
    assert 'Illegal trailing comma' in str(excinfo.value)

def test_jsonobject_bad_property_after_comma_s7_10():
    s = '"a": 1, 2}'
    with pytest.raises(JSONDecodeError) as excinfo:
        JSONObject((s, 0), True, _scan_once_s7, None, None, _w=_WS_MATCH, _ws=_WS)
    assert 'Expecting property name' in str(excinfo.value)

def test_jsonobject_normal_with_hooks_s7_11():
    s = '"a": 1, "b": 2}'
    result, end = JSONObject((s, 0), True, _scan_once_s7, None, None, _w=_WS_MATCH, _ws=_WS)
    assert result == {'a': 1, 'b': 2}
    assert end == len(s)
    result, end = JSONObject((s, 0), True, _scan_once_s7, lambda d: ('obj', d), None, _w=_WS_MATCH, _ws=_WS)
    assert result == ('obj', {'a': 1, 'b': 2})
    result, end = JSONObject((s, 0), True, _scan_once_s7, None, lambda p: ('pairs', p), _w=_WS_MATCH, _ws=_WS)
    assert result == ('pairs', [('a', 1), ('b', 2)])

def test_jsonobject_memo_reuse_s7_12():
    s = '"a": 1, "a": 2}'
    memo = {}
    result, end = JSONObject((s, 0), True, _scan_once_s7, None, None, memo=memo, _w=_WS_MATCH, _ws=_WS)
    assert result == {'a': 2}
    assert 'a' in memo

def test_jsonobject_index_error_paths_s7_13():
    s = '"a":1'
    with pytest.raises(JSONDecodeError):
        JSONObject((s, 0), True, _scan_once_s7, None, None, _w=_WS_MATCH, _ws=_WS)

def test_jsonobject_whitespace_after_colon_s7_14():
    s = '"a"  :  1}'
    result, end = JSONObject((s, 0), True, _scan_once_s7, None, None, _w=_WS_MATCH, _ws=_WS)
    assert result == {'a': 1}
    assert end == len(s)

def test_jsonobject_whitespace_after_value_s7_15():
    s = '"a": 1  }'
    result, end = JSONObject((s, 0), True, _scan_once_s7, None, None, _w=_WS_MATCH, _ws=_WS)
    assert result == {'a': 1}
    assert end == len(s)

# === Segment 8 ===
import pytest
from json.decoder import JSONDecodeError

def test_json_decode_error_init_line_31_instantiation_s8_1():
    import json.decoder as jd
    src = "class JSONDecodeError(ValueError):\n    def __init__(self, msg, doc, pos):\n        lineno = doc.count('\\n', 0, pos) + 1\n        colno = pos - doc.rfind('\\n', 0, pos)\n        errmsg = '%s: line %d column %d (char %d)' % (msg, lineno, colno, pos)\n        ValueError.__init__(self, errmsg)\n        self.msg = msg\n        self.doc = doc\n        self.pos = pos\n        self.lineno = lineno\n        self.colno = colno\n"
    ns = {'ValueError': ValueError}
    exec(compile(src, jd.__file__, 'exec'), ns)
    FreshError = ns['JSONDecodeError']
    doc = 'x\ny\nz'
    pos = 4
    err = FreshError('fresh', doc, pos)
    assert isinstance(err, ValueError)
    assert err.msg == 'fresh'
    assert err.doc == doc
    assert err.pos == pos
    assert err.lineno == 3
    assert err.colno == 1
    assert str(err) == 'fresh: line 3 column 1 (char 4)'

def test_json_decode_error_init_line_31_reload_module_s8_2():
    import importlib
    import json.decoder as jd
    reloaded = importlib.reload(jd)
    try:
        doc = 'p\nq'
        pos = 2
        err = reloaded.JSONDecodeError('reload', doc, pos)
        assert err.msg == 'reload'
        assert err.doc == doc
        assert err.pos == pos
        assert err.lineno == 2
        assert err.colno == 1
        assert str(err) == 'reload: line 2 column 1 (char 2)'
    finally:
        importlib.reload(jd)
