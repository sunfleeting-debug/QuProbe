# === Segment 0 ===
import json.decoder
import pytest
from json.decoder import py_scanstring, JSONDecodeError

def test_scanstring_simple_s0_1():
    s = '"hello"'
    result, end = py_scanstring(s, 1)
    assert result == 'hello'
    assert end == len(s)

def test_scanstring_unterminated_s0_2():
    with pytest.raises(JSONDecodeError) as exc:
        py_scanstring('"abc', 1)
    assert 'Unterminated string starting at' in str(exc.value)

def test_scanstring_invalid_control_char_strict_s0_3():
    with pytest.raises(JSONDecodeError) as exc:
        py_scanstring('"a\x01b"', 1)
    assert 'Invalid control character' in str(exc.value)

def test_scanstring_control_char_non_strict_s0_4():
    result, end = py_scanstring('"a\x01b"', 1, strict=False)
    assert result == 'a\x01b'
    assert end == len('"a\x01b"')

def test_scanstring_escape_at_end_index_error_s0_5():
    with pytest.raises(JSONDecodeError) as exc:
        py_scanstring('"abc\\', 1)
    assert 'Unterminated string starting at' in str(exc.value)

def test_scanstring_invalid_escape_s0_6():
    with pytest.raises(JSONDecodeError) as exc:
        py_scanstring('"a\\xb"', 1)
    assert 'Invalid \\escape' in str(exc.value)

def test_scanstring_valid_escape_s0_7():
    result, end = py_scanstring('"a\\nb"', 1)
    assert result == 'a\nb'
    assert end == len('"a\\nb"')

def test_scanstring_unicode_escape_s0_8():
    result, end = py_scanstring('"\\u0041"', 1)
    assert result == 'A'
    assert end == len('"\\u0041"')

def test_scanstring_surrogate_pair_s0_9():
    s = '"\\ud83d\\ude00"'
    result, end = py_scanstring(s, 1)
    assert result == '😀'
    assert end == len(s)

def test_scanstring_high_surrogate_not_followed_by_low_s0_10():
    s = '"\\ud83d\\u0041"'
    result, end = py_scanstring(s, 1)
    assert result == '\ud83dA'
    assert end == len(s)

def test_scanstring_high_surrogate_followed_by_non_escape_s0_11():
    s = '"\\ud83dA"'
    result, end = py_scanstring(s, 1)
    assert result == '\ud83dA'
    assert end == len(s)

# === Segment 1 ===
import json.decoder
import pytest

def test_json_decode_error_attributes_s1_1():
    doc = 'line one\nline two\nline three'
    pos = doc.index('two')
    err = json.decoder.JSONDecodeError('bad value', doc, pos)
    assert err.msg == 'bad value'
    assert err.doc == doc
    assert err.pos == pos
    assert err.lineno == 2
    assert err.colno == pos - doc.rfind('\n', 0, pos)
    assert isinstance(err, ValueError)
    assert str(err) == 'bad value: line 2 column %d (char %d)' % (err.colno, pos)

def test_json_decode_error_reduce_s1_2():
    doc = 'a\nb\nc'
    pos = 3
    err = json.decoder.JSONDecodeError('oops', doc, pos)
    cls, args = err.__reduce__()
    assert cls is json.decoder.JSONDecodeError
    assert args == ('oops', doc, pos)
    restored = cls(*args)
    assert restored.msg == err.msg
    assert restored.doc == err.doc
    assert restored.pos == err.pos
    assert restored.lineno == err.lineno
    assert restored.colno == err.colno

def test_json_decode_error_roundtrip_via_pickle_s1_3():
    import pickle
    doc = 'x\ny\nz'
    err = json.decoder.JSONDecodeError('msg', doc, 2)
    restored = pickle.loads(pickle.dumps(err))
    assert restored.msg == err.msg
    assert restored.doc == err.doc
    assert restored.pos == err.pos
    assert restored.lineno == err.lineno
    assert restored.colno == err.colno

# === Segment 2 ===
import json
import json.decoder
import pytest

def test_jsondecoder_init_defaults_s2_1():
    decoder = json.decoder.JSONDecoder()
    assert decoder.object_hook is None
    assert decoder.parse_float is float
    assert decoder.parse_int is int
    assert decoder.parse_constant == json.decoder._CONSTANTS.__getitem__
    assert decoder.strict is True
    assert decoder.object_pairs_hook is None
    assert decoder.parse_object is json.decoder.JSONObject
    assert decoder.parse_array is json.decoder.JSONArray
    assert decoder.parse_string is json.decoder.scanstring
    assert decoder.memo == {}
    assert decoder.scan_once is not None

def test_jsondecoder_init_custom_s2_2():

    def object_hook(obj):
        return obj

    def object_pairs_hook(pairs):
        return dict(pairs)

    def parse_float(s):
        return float(s)

    def parse_int(s):
        return int(s)

    def parse_constant(s):
        return s
    decoder = json.decoder.JSONDecoder(object_hook=object_hook, parse_float=parse_float, parse_int=parse_int, parse_constant=parse_constant, strict=False, object_pairs_hook=object_pairs_hook)
    assert decoder.object_hook is object_hook
    assert decoder.parse_float is parse_float
    assert decoder.parse_int is parse_int
    assert decoder.parse_constant is parse_constant
    assert decoder.strict is False
    assert decoder.object_pairs_hook is object_pairs_hook
    assert decoder.parse_object is json.decoder.JSONObject
    assert decoder.parse_array is json.decoder.JSONArray
    assert decoder.parse_string is json.decoder.scanstring
    assert decoder.memo == {}
    assert decoder.scan_once is not None

def test_jsondecoder_init_scan_once_uses_decoder_s2_3():
    decoder = json.decoder.JSONDecoder()
    assert decoder.scan_once is not None
    assert decoder.scan_once('123', 0) == (123, 3)

# === Segment 3 ===
import json
import pytest
from json.decoder import JSONDecoder, JSONDecodeError

def test_decode_returns_object_for_valid_json_s3_1():
    decoder = JSONDecoder()
    assert decoder.decode('{"a": 1}') == {'a': 1}
    assert decoder.decode('[1, 2, 3]') == [1, 2, 3]
    assert decoder.decode('  "hello"  ') == 'hello'

def test_decode_raises_on_extra_data_s3_2():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError) as excinfo:
        decoder.decode('{"a": 1} trailing')
    assert excinfo.value.msg == 'Extra data'
    assert excinfo.value.pos == len('{"a": 1} ')

def test_decode_raises_on_extra_data_after_scalar_s3_3():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError) as excinfo:
        decoder.decode('1 2')
    assert excinfo.value.msg == 'Extra data'
    assert excinfo.value.pos == 2

def test_decode_raises_on_extra_data_with_whitespace_s3_4():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError) as excinfo:
        decoder.decode('true false')
    assert excinfo.value.msg == 'Extra data'
    assert excinfo.value.pos == len('true ')

def test_decode_raises_on_empty_string_s3_5():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError) as excinfo:
        decoder.decode('')
    assert excinfo.value.msg == 'Expecting value'
    assert excinfo.value.pos == 0

def test_decode_raises_on_whitespace_only_s3_6():
    decoder = JSONDecoder()
    with pytest.raises(JSONDecodeError) as excinfo:
        decoder.decode('   ')
    assert excinfo.value.msg == 'Expecting value'
    assert excinfo.value.pos == 3

def test_decode_uses_default_whitespace_matcher_s3_7(monkeypatch):
    import json.decoder as decoder_mod
    calls = []
    original_match = decoder_mod.WHITESPACE.match

    def tracking_match(s, pos=0):
        calls.append(pos)
        return original_match(s, pos)

    class TrackingWhitespace:
        match = staticmethod(tracking_match)
    monkeypatch.setattr(decoder_mod, 'WHITESPACE', TrackingWhitespace)
    decoder = JSONDecoder()
    result = decoder.decode('  [1]  ', _w=TrackingWhitespace.match)
    assert result == [1]
    assert calls == [0, 5]

# === Segment 4 ===
import json.decoder
import pytest

def test_decode_uXXXX_invalid_hex_s4_1(monkeypatch):

    class FakeMatch:

        def group(self):
            return 'zzzz'

    def fake_match(s, pos):
        return FakeMatch()
    monkeypatch.setattr(json.decoder, 'HEXDIGITS', type('H', (), {'match': staticmethod(fake_match)}))
    with pytest.raises(json.decoder.JSONDecodeError) as excinfo:
        json.decoder._decode_uXXXX('\\uzzzz', 0)
    assert 'Invalid \\uXXXX escape' in str(excinfo.value)
    assert excinfo.value.pos == 0

def test_decode_uXXXX_no_match_s4_2(monkeypatch):

    def fake_match(s, pos):
        return None
    monkeypatch.setattr(json.decoder, 'HEXDIGITS', type('H', (), {'match': staticmethod(fake_match)}))
    with pytest.raises(json.decoder.JSONDecodeError) as excinfo:
        json.decoder._decode_uXXXX('\\u', 0)
    assert 'Invalid \\uXXXX escape' in str(excinfo.value)
    assert excinfo.value.pos == 0

# === Segment 5 ===
import re
import pytest
import json.decoder as decoder

def test_decode_uXXXX_valueerror_branch_s5_1():
    """Cover line 60, line 66 and branch 63->65.

    Pass a custom matcher (_m) that matches a 4-char sequence which is NOT
    valid hex, so int(esc.group(), 16) raises ValueError, hitting the
    except block. _m must be passed explicitly because the default is bound
    at function-definition time and cannot be monkeypatched.
    """
    fake_hexdigits = re.compile('\\w{4}')
    s = '\\uzzzz'
    pos = 1
    assert fake_hexdigits.match(s, pos + 1) is not None
    with pytest.raises(ValueError):
        int(fake_hexdigits.match(s, pos + 1).group(), 16)
    with pytest.raises(decoder.JSONDecodeError) as excinfo:
        decoder._decode_uXXXX(s, pos, fake_hexdigits.match)
    err = excinfo.value
    assert err.msg == 'Invalid \\uXXXX escape'
    assert err.doc == s
    assert err.pos == pos
    assert err.lineno == 1
    assert err.colno == pos + 1

def test_decode_uXXXX_valueerror_branch_via_scanstring_s5_2(monkeypatch):
    """Exercise the same branch through py_scanstring for realism.

    py_scanstring calls _decode_uXXXX without _m, so we monkeypatch the
    module-level HEXDIGITS *and* the bound default via a wrapper is not
    possible; instead we call py_scanstring with a patched HEXDIGITS and
    rely on _decode_uXXXX's default. Since the default is bound at def time,
    we instead patch the function's __defaults__ to point at the fake match.
    """
    fake_hexdigits = re.compile('\\w{4}')
    monkeypatch.setattr(decoder._decode_uXXXX, '__defaults__', (fake_hexdigits.match,))
    s = '"\\uzzzz"'
    with pytest.raises(decoder.JSONDecodeError) as excinfo:
        decoder.py_scanstring(s, 1)
    err = excinfo.value
    assert err.msg == 'Invalid \\uXXXX escape'
    assert err.doc == s

def test_decode_uXXXX_valid_hex_s5_3():
    """Cover the normal success path (line 63 return)."""
    s = '\\u0041'
    assert decoder._decode_uXXXX(s, 1) == 65

def test_decode_uXXXX_no_match_s5_4():
    """Cover the esc is None path (no match -> raise)."""
    s = '\\uZZZZ'
    with pytest.raises(decoder.JSONDecodeError) as excinfo:
        decoder._decode_uXXXX(s, 1)
    assert excinfo.value.msg == 'Invalid \\uXXXX escape'
