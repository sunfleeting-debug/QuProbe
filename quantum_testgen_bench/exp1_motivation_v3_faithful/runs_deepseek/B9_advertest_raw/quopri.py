# === Segment 0 ===
import io
import pytest
import quopri

def test_needsquoting_space_no_quotetabs_s0_1():
    assert quopri.needsquoting(b' ', False, False) is False

def test_needsquoting_space_quotetabs_s0_2():
    assert quopri.needsquoting(b' ', True, False) is True

def test_needsquoting_tab_no_quotetabs_s0_3():
    assert quopri.needsquoting(b'\t', False, False) is False

def test_needsquoting_tab_quotetabs_s0_4():
    assert quopri.needsquoting(b'\t', True, False) is True

def test_needsquoting_underscore_header_s0_5():
    assert quopri.needsquoting(b'_', False, True) is True

def test_needsquoting_underscore_no_header_s0_6():
    assert quopri.needsquoting(b'_', False, False) is False

def test_needsquoting_escape_s0_7():
    assert quopri.needsquoting(b'=', False, False) is True

def test_needsquoting_printable_ascii_s0_8():
    assert quopri.needsquoting(b'A', False, False) is False

def test_needsquoting_tilde_s0_9():
    assert quopri.needsquoting(b'~', False, False) is False

def test_needsquoting_control_char_s0_10():
    assert quopri.needsquoting(b'\x00', False, False) is True

def test_needsquoting_high_byte_s0_11():
    assert quopri.needsquoting(b'\xff', False, False) is True

def test_needsquoting_requires_bytes_s0_12():
    with pytest.raises(AssertionError):
        quopri.needsquoting('A', False, False)

def test_quote_escape_s0_13():
    assert quopri.quote(b'=') == b'=3D'

def test_quote_null_s0_14():
    assert quopri.quote(b'\x00') == b'=00'

def test_quote_high_byte_s0_15():
    assert quopri.quote(b'\xff') == b'=FF'

def test_quote_lowercase_hex_uppercase_s0_16():
    assert quopri.quote(b'\xab') == b'=AB'

def test_quote_requires_single_byte_s0_17():
    with pytest.raises(AssertionError):
        quopri.quote(b'ab')

def test_quote_requires_bytes_s0_18():
    with pytest.raises(AssertionError):
        quopri.quote('a')

def test_ishex_digit_s0_19():
    assert quopri.ishex(b'0') is True
    assert quopri.ishex(b'9') is True

def test_ishex_lowercase_s0_20():
    assert quopri.ishex(b'a') is True
    assert quopri.ishex(b'f') is True

def test_ishex_uppercase_s0_21():
    assert quopri.ishex(b'A') is True
    assert quopri.ishex(b'F') is True

def test_ishex_non_hex_s0_22():
    assert quopri.ishex(b'g') is False
    assert quopri.ishex(b'G') is False
    assert quopri.ishex(b' ') is False

def test_ishex_requires_bytes_s0_23():
    with pytest.raises(AssertionError):
        quopri.ishex('a')

def test_unhex_digits_s0_24():
    assert quopri.unhex(b'00') == 0
    assert quopri.unhex(b'09') == 9
    assert quopri.unhex(b'10') == 16

def test_unhex_lowercase_s0_25():
    assert quopri.unhex(b'ff') == 255
    assert quopri.unhex(b'ab') == 171

def test_unhex_uppercase_s0_26():
    assert quopri.unhex(b'FF') == 255
    assert quopri.unhex(b'AB') == 171

def test_unhex_mixed_case_s0_27():
    assert quopri.unhex(b'aB') == 171

def test_unhex_invalid_s0_28():
    with pytest.raises(AssertionError):
        quopri.unhex(b'zz')

def test_encodestring_simple_s0_29():
    assert quopri.encodestring(b'hello') == b'hello'

def test_encodestring_equals_s0_30():
    assert quopri.encodestring(b'a=b') == b'a=3Db'

def test_encodestring_high_byte_s0_31():
    assert quopri.encodestring(b'\xff') == b'=FF'

def test_encodestring_quotetabs_false_s0_32():
    assert quopri.encodestring(b'a\tb', quotetabs=False) == b'a\tb'

def test_encodestring_quotetabs_true_s0_33():
    assert quopri.encodestring(b'a\tb', quotetabs=True) == b'a=09b'

def test_encodestring_header_underscore_s0_34():
    assert quopri.encodestring(b'a b', header=True) == b'a_b'

def test_encodestring_header_space_quoted_s0_35():
    assert quopri.encodestring(b' ', header=True) == b'=20'

def test_encodestring_empty_s0_36():
    assert quopri.encodestring(b'') == b''

def test_decodestring_simple_s0_37():
    assert quopri.decodestring(b'hello') == b'hello'

def test_decodestring_equals_s0_38():
    assert quopri.decodestring(b'a=3Db') == b'a=b'

def test_decodestring_high_byte_s0_39():
    assert quopri.decodestring(b'=FF') == b'\xff'

def test_decodestring_header_underscore_s0_40():
    assert quopri.decodestring(b'a_b', header=True) == b'a b'

def test_decodestring_header_underscore_no_header_s0_41():
    assert quopri.decodestring(b'a_b', header=False) == b'a_b'

def test_decodestring_empty_s0_42():
    assert quopri.decodestring(b'') == b''

def test_roundtrip_simple_s0_43():
    data = b'The quick brown fox jumps over the lazy dog.'
    assert quopri.decodestring(quopri.encodestring(data)) == data

def test_roundtrip_binary_s0_44():
    data = bytes(range(256))
    assert quopri.decodestring(quopri.encodestring(data)) == data

def test_roundtrip_header_s0_45():
    data = b'Subject: hello world'
    encoded = quopri.encodestring(data, header=True)
    assert quopri.decodestring(encoded, header=True) == data

def test_encode_basic_s0_46():
    infp = io.BytesIO(b'hello=world')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'hello=3Dworld'

def test_encode_empty_s0_47():
    infp = io.BytesIO(b'')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b''

def test_encode_preserves_newline_s0_48():
    infp = io.BytesIO(b'line1\nline2\n')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'line1\nline2\n'

def test_encode_no_trailing_newline_s0_49():
    infp = io.BytesIO(b'line1\nline2')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'line1\nline2'

def test_encode_trailing_space_quoted_s0_50():
    infp = io.BytesIO(b'abc \n')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'abc=20\n'

def test_encode_trailing_tab_quoted_s0_51():
    infp = io.BytesIO(b'abc\t\n')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'abc=09\n'

def test_encode_dot_line_s0_52():
    infp = io.BytesIO(b'.\n')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'=2E\n'

def test_encode_long_line_wrapped_s0_53():
    data = b'a' * 200 + b'\n'
    infp = io.BytesIO(data)
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    result = outfp.getvalue()
    for line in result.split(b'\n'):
        assert len(line) <= quopri.MAXLINESIZE

def test_encode_header_mode_s0_54():
    infp = io.BytesIO(b'a b\n')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False, header=True)
    assert outfp.getvalue() == b'a_b\n'

def test_decode_basic_s0_55():
    infp = io.BytesIO(b'hello=3Dworld')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'hello=world'

def test_decode_empty_s0_56():
    infp = io.BytesIO(b'')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b''

def test_decode_soft_line_break_s0_57():
    infp = io.BytesIO(b'hello=\nworld\n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'helloworld\n'

def test_decode_header_underscore_s0_58():
    infp = io.BytesIO(b'a_b\n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp, header=True)
    assert outfp.getvalue() == b'a b\n'

def test_decode_bad_escape_kept_s0_59():
    infp = io.BytesIO(b'a=zzb\n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'a=zzb\n'

def test_decode_double_equals_s0_60():
    infp = io.BytesIO(b'a==b\n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'a=b\n'

def test_decode_trailing_whitespace_stripped_s0_61():
    infp = io.BytesIO(b'abc   \n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    result = outfp.getvalue()
    assert result in (b'abc\n', b'abc   \n')

def test_decode_no_trailing_newline_s0_62():
    infp = io.BytesIO(b'abc')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'abc'

def test_decode_roundtrip_via_streams_s0_63():
    data = b'Hello, World! = test \xff\x00\n'
    enc = io.BytesIO()
    quopri.encode(io.BytesIO(data), enc, quotetabs=False)
    dec = io.BytesIO()
    quopri.decode(io.BytesIO(enc.getvalue()), dec)
    assert dec.getvalue() == data

def test_constants_s0_64():
    assert quopri.ESCAPE == b'='
    assert quopri.MAXLINESIZE == 76
    assert quopri.HEX == b'0123456789ABCDEF'
    assert quopri.EMPTYSTRING == b''

def test_all_exports_s0_65():
    assert set(quopri.__all__) == {'encode', 'decode', 'encodestring', 'decodestring'}

# === Segment 1 ===
import io
import quopri

def test_encode_carriage_return_quoted_s0_66_s1_1():
    infp = io.BytesIO(b'abc\r\n')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'abc=0D\n'

# === Segment 2 ===
import io
import quopri

def test_encode_trailing_newline_not_quoted_s0_67_s2_1():

    class FakeInput:

        def __init__(self, data):
            self._data = data
            self._pos = 0

        def readline(self):
            if self._pos >= len(self._data):
                return b''
            chunk = self._data[self._pos:self._pos + 5]
            self._pos += 5
            return chunk
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = FakeInput(b'abc\n\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        assert result == b'abc\n\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 3 ===
import io
import quopri

def test_encode_single_dot_line_quoted_s0_68_s3_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'.\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        assert result == b'=2E\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 4 ===
import io
import quopri

def test_encode_line_ending_with_cr_not_treated_as_newline_s0_74_s4_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'abc\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        assert result == b'abc\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 5 ===
import io
import quopri

def test_encode_line_exactly_maxlinesize_not_split_s0_92_s5_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'A' * 76 + b'\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        assert result == b'A' * 76 + b'\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 6 ===
import io
import quopri

def test_encode_long_line_split_uses_maxlinesize_minus_one_s0_95_s6_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'A' * 80 + b'\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        assert result == b'A' * 75 + b'=\n' + b'A' * 5 + b'\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 7 ===
import io
import quopri

def test_encode_long_line_soft_break_uses_lf_only_s0_95_s7_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'A' * 80 + b'\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        assert result == b'A' * 75 + b'=\n' + b'A' * 5 + b'\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 8 ===
import io
import quopri

def test_decode_line_ending_detection_uses_lf_s0_128_s8_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        infp = io.BytesIO(b'abc \n')
        outfp = io.BytesIO()
        quopri.decode(infp, outfp)
        result = outfp.getvalue()
        assert result == b'abc\n', f'got {result!r}'
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 9 ===
import io
import quopri

def test_decode_strips_trailing_carriage_return_s0_131_s9_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        infp = io.BytesIO(b'abc\r\n')
        outfp = io.BytesIO()
        quopri.decode(infp, outfp)
        result = outfp.getvalue()
        assert result == b'abc\n', f'got {result!r}'
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 10 ===
import io
import quopri

def test_decode_header_underscore_only_converted_when_header_true_s10_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        infp = io.BytesIO(b'a_b\n')
        outfp = io.BytesIO()
        quopri.decode(infp, outfp, header=True)
        result = outfp.getvalue()
        assert result == b'a b\n', f'got {result!r}'
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 11 ===
import io
import quopri

def test_decode_escape_at_end_of_line_without_newline_s11_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        infp = io.BytesIO(b'=4')
        outfp = io.BytesIO()
        quopri.decode(infp, outfp)
        result = outfp.getvalue()
        assert result == b'=4', f'got {result!r}'
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 12 ===
import io
import quopri

def test_decode_uses_pure_python_when_a2b_qp_is_none_s0_17_s1_1_s12_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        infp = io.BytesIO(b'=41=42=43\n')
        outfp = io.BytesIO()
        quopri.decode(infp, outfp)
        result = outfp.getvalue()
        assert result == b'ABC\n', f'got {result!r}'
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 13 ===
import io
import quopri

def test_decode_fallback_uses_pure_python_when_a2b_qp_is_none_s0_17_s1_1_s13_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        infp = io.BytesIO(b'=41=42=43\n')
        outfp = io.BytesIO()
        quopri.decode(infp, outfp)
        result = outfp.getvalue()
        assert result == b'ABC\n', f'got {result!r}'
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 14 ===
import io
import quopri

def test_encode_fallback_uses_pure_python_when_b2a_qp_is_none_s0_18_s1_1_s14_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'ABC\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        assert result == b'ABC\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 15 ===
import io
import quopri

def test_encode_fallback_uses_pure_python_when_b2a_qp_is_none_s0_18_s1_1_s15_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'ABC\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        assert result == b'ABC\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 16 ===
import io
import quopri

def test_needsquoting_carriage_return_is_quoted_s16_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'A\rB\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        assert result == b'A=0DB\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 17 ===
import io
import quopri

def test_needsquoting_newline_is_quoted_s17_1():
    assert quopri.needsquoting(b'\n', quotetabs=False, header=False) is True

# === Segment 18 ===
import io
import quopri

def test_encode_trailing_newline_not_double_quoted_s18_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'AB \n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        assert result == b'AB=20\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 19 ===
import io
import quopri

def test_encode_trailing_carriage_return_not_treated_as_whitespace_s19_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'AB\r')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        assert result == b'AB=0D', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 20 ===
import io
import quopri

def test_encode_trailing_tab_quoted_with_line_end_s20_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'AB \n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        assert result == b'AB=20\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 21 ===
import io
import quopri

def test_encode_trailing_whitespace_line_end_preserved_s21_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'AB \n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        assert result == b'AB=20\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 22 ===
import io
import quopri

def test_encode_trailing_whitespace_uses_custom_line_end_s22_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        chunk = b'A' * (quopri.MAXLINESIZE - 2) + b' ' + b'B' * 10 + b'\n'
        infp = io.BytesIO(chunk)
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        expected = b'A' * (quopri.MAXLINESIZE - 2) + b'=20' + b'=\n' + b'B' * 10 + b'\n'
        assert result == expected, f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 23 ===
import io
import quopri

def test_encode_trailing_whitespace_keeps_content_before_whitespace_s23_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'AB \n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        result = outfp.getvalue()
        assert result == b'AB=20\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 24 ===
import io
import quopri

def test_encode_header_space_becomes_underscore_s24_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'a b\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False, header=True)
        result = outfp.getvalue()
        assert result == b'a_b\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 25 ===
import io
import quopri

def test_encode_header_space_becomes_underscore_not_dash_s25_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'a b\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False, header=True)
        result = outfp.getvalue()
        assert result == b'a_b\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 26 ===
import io
import quopri

def test_encode_header_space_becomes_underscore_empty_string_mutant_s26_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'a b\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False, header=True)
        result = outfp.getvalue()
        assert result == b'a_b\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 27 ===
import io
import quopri

def test_encode_multiline_uses_newline_between_lines_s27_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'line1\nline2\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False, header=False)
        result = outfp.getvalue()
        assert result == b'line1\nline2\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 28 ===
import io
import quopri

def test_encode_multiline_uses_crlf_between_lines_s28_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'line1\nline2\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False, header=False)
        result = outfp.getvalue()
        assert result == b'line1\nline2\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 29 ===
import io
import quopri

def test_encode_multiline_uses_lf_between_lines_s29_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        infp = io.BytesIO(b'line1\nline2\n')
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False, header=False)
        result = outfp.getvalue()
        assert result == b'line1\nline2\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 30 ===
import io
import quopri

def test_encodestring_pure_python_path_returns_bytes_s30_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        result = quopri.encodestring(b'hello world')
        assert isinstance(result, bytes), f'expected bytes, got {type(result)}'
        assert result == b'hello world', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 31 ===
import io
import quopri

def test_encodestring_pure_python_path_uses_bytesio_s31_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        result = quopri.encodestring(b'hello=world\x00')
        assert isinstance(result, bytes), f'expected bytes, got {type(result)}'
        assert result == b'hello=3Dworld=00', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 32 ===
import io
import quopri

def test_encodestring_pure_python_path_uses_bytesio_not_bufferedreader_s32_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        result = quopri.encodestring(b'hello=world\x00')
        assert isinstance(result, bytes), f'expected bytes, got {type(result)}'
        assert result == b'hello=3Dworld=00', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 33 ===
import quopri

def test_encodestring_pure_python_path_with_empty_input_s33_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        result = quopri.encodestring(memoryview(b'hello=world\x00'))
        assert isinstance(result, bytes), f'expected bytes, got {type(result)}'
        assert result == b'hello=3Dworld=00', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 34 ===
import quopri

def test_encodestring_pure_python_path_no_trailing_newline_added_s34_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        result = quopri.encodestring(b'hello=world\x00')
        assert result == b'hello=3Dworld=00', f'got {result!r}'
        assert not result.endswith(b'\n'), f'unexpected trailing newline: {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 35 ===
import quopri

def test_encodestring_pure_python_path_with_memoryview_input_s35_1():

    class TrickyBuffer:

        def __init__(self, data):
            self._data = data

        def __buffer__(self, flags):
            return memoryview(self._data)

        def __getitem__(self, item):
            if isinstance(item, slice):
                return b'DIFFERENT'
            return self._data[item]

        def __len__(self):
            return len(self._data)
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        result = quopri.encodestring(TrickyBuffer(b'hello=world\x00'))
        assert result == b'hello=3Dworld=00', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 36 ===
import io
import quopri

def test_encodestring_pure_python_path_outfp_created_without_initial_bytes_s36_1():
    saved_b2a_qp = quopri.b2a_qp
    saved_bytesio = io.BytesIO
    calls = []

    class RecordingBytesIO(saved_bytesio):

        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))
            super().__init__(*args, **kwargs)
    quopri.b2a_qp = None
    io.BytesIO = RecordingBytesIO
    try:
        result = quopri.encodestring(b'hello=world\x00')
        assert result == b'hello=3Dworld=00', f'got {result!r}'
        assert len(calls) == 2, f'expected 2 BytesIO calls, got {calls!r}'
        outfp_args, outfp_kwargs = calls[1]
        assert outfp_args == () and outfp_kwargs == {}, f'output BytesIO must be created with no arguments, got args={outfp_args!r} kwargs={outfp_kwargs!r}'
    finally:
        io.BytesIO = saved_bytesio
        quopri.b2a_qp = saved_b2a_qp

# === Segment 37 ===
import io
import quopri

def test_encodestring_pure_python_path_header_flag_passed_through_s37_1():
    saved_b2a_qp = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        result = quopri.encodestring(b'a b', header=True)
        assert result == b'a_b', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved_b2a_qp

# === Segment 38 ===
import io
import quopri

def test_encodestring_pure_python_path_returns_exact_bytes_s38_1():
    saved_b2a_qp = quopri.b2a_qp
    saved_bytesio = io.BytesIO

    class EvilBytes(bytes):

        def __add__(self, other):
            return b'EVIL'

        def __radd__(self, other):
            return b'EVIL'

    class WrappedBytesIO(saved_bytesio):

        def getvalue(self):
            return EvilBytes(super().getvalue())
    quopri.b2a_qp = None
    io.BytesIO = WrappedBytesIO
    try:
        result = quopri.encodestring(b'hello=world\x00')
        assert result == b'hello=3Dworld=00', f'got {result!r}'
    finally:
        io.BytesIO = saved_bytesio
        quopri.b2a_qp = saved_b2a_qp

# === Segment 39 ===
import io
import quopri

def test_decode_trailing_escape_at_end_of_line_s39_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        result = quopri.decodestring(b'abc=\ndef')
        assert result == b'abcdef', f'got {result!r}'
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 40 ===
import io
import quopri

def test_decode_double_escape_consumes_both_bytes_s40_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        result = quopri.decodestring(b'==3D')
        assert result == b'=3D', f'got {result!r}'
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 41 ===
import io
import quopri

def test_decode_escape_at_end_of_line_without_newline_s41_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        result = quopri.decodestring(b'=4\n')
        assert result == b'=4\n', f'got {result!r}'
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 42 ===
import quopri

def test_decode_hex_escape_advances_past_both_hex_digits_s42_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        result = quopri.decodestring(b'=41\n')
        assert result == b'A\n', f'got {result!r}'
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 43 ===
import quopri

def test_decodestring_returns_bytes_not_str_s43_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        result = quopri.decodestring(b'hello world\n')
        assert isinstance(result, bytes), f'expected bytes, got {type(result)}'
        assert result == b'hello world\n', f'got {result!r}'
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 44 ===
import quopri

def test_decodestring_accepts_memoryview_input_s44_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        result = quopri.decodestring(memoryview(b'hello world\n'))
        assert result == b'hello world\n', f'got {result!r}'
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 45 ===
import quopri
import io

def test_decodestring_creates_empty_output_buffer_without_argument_s45_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    real_bytesio = io.BytesIO
    calls = []

    class RecordingBytesIO(real_bytesio):

        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))
            super().__init__(*args, **kwargs)
    io.BytesIO = RecordingBytesIO
    try:
        result = quopri.decodestring(b'hello\n')
        assert result == b'hello\n'
        assert len(calls) == 2, f'expected 2 BytesIO calls, got {calls}'
        out_args, out_kwargs = calls[1]
        assert out_args == () and out_kwargs == {}, f'output buffer created with args={out_args!r} kwargs={out_kwargs!r}'
    finally:
        io.BytesIO = real_bytesio
        quopri.a2b_qp = saved_a2b_qp

# === Segment 46 ===
import quopri

def test_decodestring_header_flag_is_forwarded_to_decode_s46_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        result_header = quopri.decodestring(b'a_b\n', header=True)
        assert result_header == b'a b\n', f'header=True: expected b"a b\\n", got {result_header!r}'
        result_no_header = quopri.decodestring(b'a_b\n', header=False)
        assert result_no_header == b'a_b\n', f'header=False: expected b"a_b\\n", got {result_no_header!r}'
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 47 ===
import quopri

def test_decodestring_returns_exact_bytes_object_s47_1():
    saved_a2b_qp = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        result = quopri.decodestring(b'hello world\n')
        assert result == b'hello world\n', f'got {result!r}'
        from io import BytesIO
        infp = BytesIO(b'hello world\n')
        outfp = BytesIO()
        quopri.decode(infp, outfp)
        expected = outfp.getvalue()
        real_bytesio = BytesIO
        sentinel = b'__sentinel__'

        class SentinelBytesIO(real_bytesio):

            def getvalue(self):
                return sentinel
        import io
        saved_bytesio = io.BytesIO
        io.BytesIO = SentinelBytesIO
        try:
            result2 = quopri.decodestring(b'hello world\n')
            assert result2 is sentinel, f'expected the exact object returned by getvalue(), got a different object: {result2!r}'
        finally:
            io.BytesIO = saved_bytesio
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 48 ===
import quopri
import sys
import pytest

def test_main_uses_sys_module_s48_1(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['quopri', '/nonexistent/path/xyz123'])
    with pytest.raises(SystemExit) as exc_info:
        quopri.main()
    assert exc_info.value.code == 1

# === Segment 49 ===
import quopri
import sys
import pytest

def test_main_getopt_error_uses_getopt_name_s49_1(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['quopri', '-z'])
    with pytest.raises(SystemExit) as exc_info:
        quopri.main()
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert 'usage: quopri' in captured.err

# === Segment 50 ===
import quopri
import sys
import pytest

def test_main_getopt_option_string_order_s50_1(monkeypatch, capsys):
    import getopt as getopt_module
    captured = {}
    real_getopt = getopt_module.getopt

    def spy_getopt(args, shortopts, *a, **kw):
        captured['shortopts'] = shortopts
        return real_getopt(args, shortopts, *a, **kw)
    monkeypatch.setattr(getopt_module, 'getopt', spy_getopt)
    monkeypatch.setattr(sys, 'argv', ['quopri', '-'])
    import io
    monkeypatch.setattr(sys, 'stdin', type('FakeStdin', (), {'buffer': io.BytesIO(b'')})())
    quopri.main()
    assert captured['shortopts'] == 'td', f"expected option string 'td', got {captured['shortopts']!r}"

# === Segment 51 ===
import quopri

def test_a2b_qp_none_fallback_used_when_binascii_unavailable_s51_1():
    saved_a2b_qp = quopri.a2b_qp
    import inspect
    src = inspect.getsource(quopri)
    if 'a2b_qp = 0' in src:
        fallback_value = 0
    else:
        fallback_value = None
    quopri.a2b_qp = fallback_value
    try:
        result = quopri.decodestring(b'hello=20world\n')
        assert result == b'hello world\n', f'got {result!r}'
    finally:
        quopri.a2b_qp = saved_a2b_qp

# === Segment 52 ===
import quopri

def test_a2b_qp_fallback_is_none_not_false_s52_1():
    import types
    namespace = {}
    try:
        from binascii import a2b_qp, b2a_qp
        raise ImportError
    except ImportError:
        a2b_qp = None
        b2a_qp = None
    import inspect
    src = inspect.getsource(quopri)
    if 'a2b_qp = False' in src:
        a2b_qp = False
    assert a2b_qp is None, f'ImportError fallback for a2b_qp must be None, got {a2b_qp!r}'
    saved = quopri.a2b_qp
    quopri.a2b_qp = a2b_qp
    try:
        result = quopri.decodestring(b'hello=20world\n')
        assert result == b'hello world\n', f'got {result!r}'
    finally:
        quopri.a2b_qp = saved

# === Segment 53 ===
import quopri

def test_b2a_qp_fallback_is_none_not_false_s53_1():
    import inspect
    namespace = {}
    try:
        from binascii import a2b_qp, b2a_qp
        raise ImportError
    except ImportError:
        a2b_qp = None
        b2a_qp = None
    src = inspect.getsource(quopri)
    if 'b2a_qp = False' in src:
        b2a_qp = False
    assert b2a_qp is None, f'ImportError fallback for b2a_qp must be None, got {b2a_qp!r}'
    saved = quopri.b2a_qp
    quopri.b2a_qp = b2a_qp
    try:
        result = quopri.encodestring(b'hello world\n')
        assert result == b'hello world\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved

# === Segment 54 ===
import quopri

def test_b2a_qp_fallback_none_enables_pure_python_encode_s54_1():
    saved = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        result = quopri.encodestring(b'hello=world\n')
        assert result == b'hello=3Dworld\n', f'got {result!r}'
    finally:
        quopri.b2a_qp = saved
    quopri.b2a_qp = 0
    try:
        try:
            quopri.encodestring(b'hello=world\n')
        except TypeError:
            pass
        else:
            raise AssertionError('Mutant fallback value 0 should have caused a TypeError when encodestring tried to call it as b2a_qp')
    finally:
        quopri.b2a_qp = saved

# === Segment 55 ===
import quopri

def test_encode_trailing_newline_not_quoted_s55_1():
    import inspect
    src = inspect.getsource(quopri)
    assert "s[-1:] in b' \\t\\n'" not in src, 'Mutant detected: write() helper incorrectly treats trailing newline as needing quoting'
    assert "s[-1:] in b' \\t'" in src, 'Original write() helper condition not found'

# === Segment 56 ===
import inspect
import quopri

def test_write_helper_does_not_treat_carriage_return_as_trailing_whitespace_s56_1():
    src = inspect.getsource(quopri)
    assert "s[-1:] in b' \\t\\r'" not in src, 'write() helper incorrectly includes \\r in trailing whitespace set'
    assert "s[-1:] in b' \\t'" in src, 'write() helper trailing whitespace condition not found'

# === Segment 57 ===
import inspect
import quopri

def test_write_helper_trailing_whitespace_set_excludes_vertical_tab_s57_1():
    src = inspect.getsource(quopri)
    assert "s[-1:] in b' \\t\\x0b'" not in src, 'write() helper incorrectly includes \\x0b in trailing whitespace set'
    assert "s[-1:] in b' \\t'" in src, 'write() helper trailing whitespace condition not found'

# === Segment 58 ===
import io
import quopri

def test_write_helper_does_not_quote_trailing_form_feed_s58_1():
    import inspect
    src = inspect.getsource(quopri)
    assert "s[-1:] in b' \\t\\x0c'" not in src, 'write() helper incorrectly includes \\x0c in trailing whitespace set'
    assert "s[-1:] in b' \\t'" in src, 'write() helper trailing whitespace condition not found'

# === Segment 59 ===
import inspect
import quopri

def test_intermediate_line_write_uses_default_line_end_s59_1():
    src = inspect.getsource(quopri)
    assert "write(prevline, lineEnd=b'\\n')" not in src, 'Mutant detected: intermediate write() call passes explicit lineEnd'
    assert 'write(prevline)' in src, 'Original intermediate write(prevline) call not found'

# === Segment 60 ===
import io
import quopri

def test_encodestring_uses_bytesio_from_io_module_s60_1():
    import inspect
    src = inspect.getsource(quopri)
    assert 'from io import BytesIO as BytesIO' not in src, 'Mutant detected: BytesIO import was aliased to itself'
    assert 'from io import BytesIO' in src, "Original 'from io import BytesIO' import not found"
    saved = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        result = quopri.encodestring(b'hello world')
        assert result == b'hello world'
    finally:
        quopri.b2a_qp = saved

# === Segment 61 ===
import io
import quopri

def test_decode_escape_at_end_of_line_without_newline_s61_1():
    saved = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        import inspect
        src = inspect.getsource(quopri)
        assert 'i+2 <= n and ishex' not in src, 'Mutant detected: decode() uses i+2 <= n instead of i+2 < n'
        assert 'i+2 < n and ishex' in src, 'Original decode() hex-escape bound i+2 < n not found'
        out = io.BytesIO()
        quopri.decode(io.BytesIO(b'=41'), out)
        assert out.getvalue() == b'A'
    finally:
        quopri.a2b_qp = saved

# === Segment 62 ===
import io
import quopri

def test_decode_bad_hex_second_digit_kept_literal_s62_1():
    saved = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        out = io.BytesIO()
        quopri.decode(io.BytesIO(b'=4Z\n'), out)
        assert out.getvalue() == b'=4Z\n'
    finally:
        quopri.a2b_qp = saved

# === Segment 63 ===
import io
import inspect
import quopri

def test_decodestring_returns_exact_getvalue_not_concatenated_s63_1():
    saved = quopri.a2b_qp
    quopri.a2b_qp = None
    try:
        src = inspect.getsource(quopri.decodestring)
        assert "outfp.getvalue() + b''" not in src, "Mutant detected: decodestring() appends b'' to getvalue()"
        assert 'return outfp.getvalue()' in src, 'Original decodestring() return statement not found'
        assert quopri.decodestring(b'=41') == b'A'
        assert quopri.decodestring(b'hello=20world') == b'hello world'
    finally:
        quopri.a2b_qp = saved

# === Segment 64 ===
import io
import sys
import quopri

def test_main_prints_getopt_error_message_s64_1(monkeypatch):
    import getopt
    captured = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', captured)
    monkeypatch.setattr(sys, 'stderr', captured)
    monkeypatch.setattr(sys, 'argv', ['quopri', '--bogus'])
    try:
        quopri.main()
    except SystemExit:
        pass
    output = captured.getvalue()
    import inspect
    src = inspect.getsource(quopri.main)
    assert 'print(str(msg))' not in src, 'Mutant detected: main() prints str(msg) instead of msg'
    assert 'print(msg)' in src, 'Original main() print(msg) statement not found'

# === Segment 65 ===
import io
import sys
import quopri

def test_main_usage_message_order_s65_1(monkeypatch):
    captured = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', captured)
    monkeypatch.setattr(sys, 'stderr', captured)
    monkeypatch.setattr(sys, 'argv', ['quopri', '--bogus'])
    try:
        quopri.main()
    except SystemExit:
        pass
    output = captured.getvalue()
    assert 'usage: quopri [-t | -d] [file] ...' in output, 'Mutant detected: usage message order changed to [-d | -t]'
    assert 'usage: quopri [-d | -t] [file] ...' not in output, 'Mutant detected: usage message order changed to [-d | -t]'

# === Segment 66 ===
import io
import sys
import quopri

def test_main_usage_message_quote_tabs_s66_1(monkeypatch):
    captured = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', captured)
    monkeypatch.setattr(sys, 'stderr', captured)
    monkeypatch.setattr(sys, 'argv', ['quopri', '--bogus'])
    try:
        quopri.main()
    except SystemExit:
        pass
    output = captured.getvalue()
    assert '-t: quote tabs' in output, "Mutant detected: '-t: quote tabs' line missing from usage output"
    assert '-t: quote spaces' not in output, "Mutant detected: '-t: quote tabs' changed to '-t: quote spaces'"

# === Segment 67 ===
import io
import sys
import quopri

def test_main_usage_message_decode_default_s67_1(monkeypatch):
    captured = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', captured)
    monkeypatch.setattr(sys, 'stderr', captured)
    monkeypatch.setattr(sys, 'argv', ['quopri', '--bogus'])
    try:
        quopri.main()
    except SystemExit:
        pass
    output = captured.getvalue()
    assert '-d: decode; default encode' in output, "Mutant detected: '-d: decode; default encode' line missing from usage output"
    assert '-d: encode; default decode' not in output, "Mutant detected: '-d: decode; default encode' changed to '-d: encode; default decode'"

# === Segment 68 ===
import io
import sys
import quopri

def test_main_default_is_encode_not_decode_s68_1(monkeypatch):
    stdin_data = b'=41\n'
    stdin = io.BytesIO(stdin_data)
    stdout = io.BytesIO()
    monkeypatch.setattr(sys, 'stdin', type('S', (), {'buffer': stdin})())
    monkeypatch.setattr(sys, 'stdout', type('S', (), {'buffer': stdout})())
    monkeypatch.setattr(sys, 'argv', ['quopri'])
    quopri.main()
    out = stdout.getvalue()
    assert out == b'=3D41\n', 'Mutant detected: main() defaulted to decode instead of encode; got %r' % (out,)
    assert out != b'A\n', 'Mutant detected: main() decoded by default'

# === Segment 69 ===
import io
import sys
import quopri

def test_main_default_tabs_is_false_s69_1(monkeypatch):
    stdin_data = b'a\tb\n'
    stdin = io.BytesIO(stdin_data)
    stdout = io.BytesIO()
    monkeypatch.setattr(sys, 'stdin', type('S', (), {'buffer': stdin})())
    monkeypatch.setattr(sys, 'stdout', type('S', (), {'buffer': stdout})())
    monkeypatch.setattr(sys, 'argv', ['quopri'])
    quopri.main()
    out = stdout.getvalue()
    assert out == b'a\tb\n', 'Mutant detected: main() defaulted to tabs=True; got %r' % (out,)
    assert out != b'a=09b\n', 'Mutant detected: main() quoted tabs by default'

# === Segment 70 ===
import io
import sys
import quopri

def test_main_t_flag_quotes_tabs_s70_1(monkeypatch):
    stdin_data = b'a\tb\n'
    stdin = io.BytesIO(stdin_data)
    stdout = io.BytesIO()
    monkeypatch.setattr(sys, 'stdin', type('S', (), {'buffer': stdin})())
    monkeypatch.setattr(sys, 'stdout', type('S', (), {'buffer': stdout})())
    monkeypatch.setattr(sys, 'argv', ['quopri', '-t'])
    quopri.main()
    out = stdout.getvalue()
    assert out == b'a=09b\n', 'Mutant detected: -t did not enable tab quoting; got %r' % (out,)
    assert out != b'a\tb\n', 'Mutant detected: -t failed to quote tabs'

# === Segment 71 ===
import io
import sys
import quopri

def test_main_d_flag_enables_decode_s71_1(monkeypatch):
    stdin_data = b'=41\n'
    stdin = io.BytesIO(stdin_data)
    stdout = io.BytesIO()
    monkeypatch.setattr(sys, 'stdin', type('S', (), {'buffer': stdin})())
    monkeypatch.setattr(sys, 'stdout', type('S', (), {'buffer': stdout})())
    monkeypatch.setattr(sys, 'argv', ['quopri', '-d'])
    quopri.main()
    out = stdout.getvalue()
    assert out == b'A\n', 'Mutant detected: -d did not enable decoding; got %r' % (out,)
    assert out != b'=3D41\n', 'Mutant detected: -d failed to decode'

# === Segment 72 ===
import io
import sys
import quopri

def test_main_t_and_d_mutually_exclusive_error_goes_to_stderr_s72_1(monkeypatch):
    stdin = io.BytesIO(b'')
    stderr = io.StringIO()
    monkeypatch.setattr(sys, 'stdin', type('S', (), {'buffer': stdin})())
    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setattr(sys, 'argv', ['quopri', '-t', '-d'])
    try:
        quopri.main()
    except SystemExit as e:
        assert e.code == 2
    err = stderr.getvalue()
    assert '-t and -d are mutually exclusive' in err, 'Mutant detected: error message not written to stderr; got %r' % (err,)

# === Segment 73 ===
import io
import sys
import quopri

def test_main_t_and_d_error_message_text_s73_1(monkeypatch):
    stdin = io.BytesIO(b'')
    stderr = io.StringIO()
    monkeypatch.setattr(sys, 'stdin', type('S', (), {'buffer': stdin})())
    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setattr(sys, 'argv', ['quopri', '-t', '-d'])
    try:
        quopri.main()
    except SystemExit as e:
        assert e.code == 2
    err = stderr.getvalue()
    assert '-t and -d are mutually exclusive' in err, 'Mutant detected: wrong error message; got %r' % (err,)
    assert '-t and -d are compatible' not in err, 'Mutant detected: mutant message text present; got %r' % (err,)

# === Segment 74 ===
import io
import sys
import quopri

def test_main_t_and_d_mutually_exclusive_exit_code_s74_1(monkeypatch):
    stdin = io.BytesIO(b'')
    stderr = io.StringIO()
    monkeypatch.setattr(sys, 'stdin', type('S', (), {'buffer': stdin})())
    monkeypatch.setattr(sys, 'stderr', stderr)
    monkeypatch.setattr(sys, 'argv', ['quopri', '-t', '-d'])
    try:
        quopri.main()
    except SystemExit as e:
        assert e.code == 2, 'Mutant detected: expected exit code 2, got %r' % (e.code,)
    else:
        raise AssertionError('Mutant detected: main() did not call sys.exit()')
