# === Segment 0 ===
import io
import pytest
import quopri

def test_encodestring_plain_ascii_s0_1_s0_1_s0_1():
    assert quopri.encodestring(b'hello world') == b'hello world'

def test_encodestring_equals_sign_s0_2_s0_2_s0_2():
    assert quopri.encodestring(b'a=b') == b'a=3Db'

def test_encodestring_non_ascii_bytes_s0_3_s0_3_s0_3():
    assert quopri.encodestring(b'\x00\xff') == b'=00=FF'

def test_encodestring_high_bytes_s0_4_s0_4_s0_4():
    assert quopri.encodestring(bytes([128, 129])) == b'=80=81'

def test_encodestring_keeps_printable_s0_5_s0_5_s0_5():
    data = b'abcXYZ0123!@#$%^&*()'
    assert quopri.encodestring(data) == data

def test_encodestring_quotes_trailing_space_when_quotetabs_s0_6_s0_6_s0_6():
    assert quopri.encodestring(b'a b', quotetabs=True) == b'a=20b'

def test_encodestring_does_not_quote_space_by_default_s0_7_s0_7_s0_7():
    assert quopri.encodestring(b'a b') == b'a b'

def test_encodestring_header_underscore_for_space_s0_8_s0_8_s0_8():
    assert quopri.encodestring(b'a b', header=True) == b'a_b'

def test_encodestring_header_quotes_underscore_s0_9_s0_9_s0_9():
    assert quopri.encodestring(b'a_b', header=True) == b'a=5Fb'

def test_encodestring_line_wrapping_s0_10_s0_10_s0_10():
    data = b'a' * 200
    out = quopri.encodestring(data)
    for line in out.split(b'\n'):
        assert len(line) <= 76
    assert b'=\n' in out

def test_encodestring_soft_break_roundtrip_s0_11_s0_11_s0_11():
    data = b'x' * 200
    assert quopri.decodestring(quopri.encodestring(data)) == data

def test_decodestring_basic_s0_12_s0_12_s0_12():
    assert quopri.decodestring(b'hello=20world') == b'hello world'

def test_decodestring_hex_upper_and_lower_s0_13_s0_13_s0_13():
    assert quopri.decodestring(b'=41=42=43') == b'ABC'
    assert quopri.decodestring(b'=61=62=63') == b'abc'

def test_decodestring_escaped_equals_s0_14_s0_14_s0_14():
    assert quopri.decodestring(b'a=3Db') == b'a=b'

def test_decodestring_soft_line_break_s0_15_s0_15_s0_15():
    assert quopri.decodestring(b'abc=\ndef') == b'abcdef'

def test_decodestring_header_underscore_s0_16_s0_16_s0_16():
    assert quopri.decodestring(b'a_b', header=True) == b'a b'

def test_decodestring_header_underscore_not_decoded_without_header_s0_17_s0_17_s0_17():
    assert quopri.decodestring(b'a_b') == b'a_b'

def test_decodestring_bad_escape_left_alone_s0_18_s0_18_s0_18():
    assert quopri.decodestring(b'a=XYb') == b'a=XYb'

def test_decodestring_trailing_equals_s0_19_s0_19_s0_19():
    assert quopri.decodestring(b'abc=') == b'abc'

def test_roundtrip_random_bytes_s0_20_s0_20_s0_20():
    data = bytes(range(256))
    assert quopri.decodestring(quopri.encodestring(data)) == data

def test_roundtrip_with_quotetabs_s0_21_s0_21_s0_21():
    data = b'a\tb c\n'
    assert quopri.decodestring(quopri.encodestring(data, quotetabs=True)) == data

def test_encode_to_stream_s0_22_s0_22_s0_22():
    inp = io.BytesIO(b'a=b')
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs=False)
    assert out.getvalue() == b'a=3Db'

def test_decode_from_stream_s0_23_s0_23_s0_23():
    inp = io.BytesIO(b'a=3Db')
    out = io.BytesIO()
    quopri.decode(inp, out)
    assert out.getvalue() == b'a=b'

def test_encode_decode_stream_roundtrip_s0_24_s0_24_s0_24():
    data = b'Hello, world! \x00\xff\n'
    inp = io.BytesIO(data)
    mid = io.BytesIO()
    quopri.encode(inp, mid, quotetabs=False)
    mid.seek(0)
    out = io.BytesIO()
    quopri.decode(mid, out)
    assert out.getvalue() == data

def test_encode_stream_header_mode_s0_25_s0_25_s0_25():
    inp = io.BytesIO(b'a b')
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs=False, header=True)
    assert out.getvalue() == b'a_b'

def test_decode_stream_header_mode_s0_26_s0_26_s0_26():
    inp = io.BytesIO(b'a_b')
    out = io.BytesIO()
    quopri.decode(inp, out, header=True)
    assert out.getvalue() == b'a b'

def test_encode_multiline_stream_s0_27_s0_27_s0_27():
    inp = io.BytesIO(b'line1\nline2\n')
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs=False)
    assert out.getvalue() == b'line1\nline2\n'

def test_encode_trailing_space_quoted_s0_28_s0_28_s0_28():
    inp = io.BytesIO(b'abc \n')
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs=False)
    assert out.getvalue() == b'abc=20\n'

def test_encode_trailing_tab_quoted_s0_29_s0_29_s0_29():
    inp = io.BytesIO(b'abc\t\n')
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs=False)
    assert out.getvalue() == b'abc=09\n'

def test_encode_lone_dot_line_s0_30_s0_30_s0_30():
    inp = io.BytesIO(b'.\n')
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs=False)
    assert out.getvalue() == b'=2E\n'

def test_needsquoting_plain_letter_s0_31_s0_31_s0_31():
    assert quopri.needsquoting(b'a', quotetabs=False, header=False) is False

def test_needsquoting_equals_s0_32_s0_32_s0_32():
    assert quopri.needsquoting(b'=', quotetabs=False, header=False) is True

def test_needsquoting_space_default_s0_33_s0_33_s0_33():
    assert quopri.needsquoting(b' ', quotetabs=False, header=False) is False

def test_needsquoting_space_quotetabs_s0_34_s0_34_s0_34():
    assert quopri.needsquoting(b' ', quotetabs=True, header=False) is True

def test_needsquoting_tab_quotetabs_s0_35_s0_35_s0_35():
    assert quopri.needsquoting(b'\t', quotetabs=True, header=False) is True

def test_needsquoting_underscore_header_s0_36_s0_36_s0_36():
    assert quopri.needsquoting(b'_', quotetabs=False, header=True) is True

def test_needsquoting_underscore_no_header_s0_37_s0_37_s0_37():
    assert quopri.needsquoting(b'_', quotetabs=False, header=False) is False

def test_needsquoting_control_char_s0_38_s0_38_s0_38():
    assert quopri.needsquoting(b'\x00', quotetabs=False, header=False) is True

def test_needsquoting_high_byte_s0_39_s0_39_s0_39():
    assert quopri.needsquoting(b'\xff', quotetabs=False, header=False) is True

def test_needsquoting_tilde_s0_40_s0_40_s0_40():
    assert quopri.needsquoting(b'~', quotetabs=False, header=False) is False

def test_quote_equals_s0_41_s0_41_s0_41():
    assert quopri.quote(b'=') == b'=3D'

def test_quote_null_s0_42_s0_42_s0_42():
    assert quopri.quote(b'\x00') == b'=00'

def test_quote_high_byte_s0_43_s0_43_s0_43():
    assert quopri.quote(b'\xff') == b'=FF'

def test_quote_space_s0_44_s0_44_s0_44():
    assert quopri.quote(b' ') == b'=20'

def test_ishex_digits_s0_45_s0_45_s0_45():
    for c in b'0123456789':
        assert quopri.ishex(bytes((c,)))

def test_ishex_lowercase_s0_46_s0_46_s0_46():
    for c in b'abcdef':
        assert quopri.ishex(bytes((c,)))

def test_ishex_uppercase_s0_47_s0_47_s0_47():
    for c in b'ABCDEF':
        assert quopri.ishex(bytes((c,)))

def test_ishex_non_hex_s0_48_s0_48_s0_48():
    for c in b'gGzZ! ':
        assert not quopri.ishex(bytes((c,)))

def test_unhex_single_digit_s0_49_s0_49_s0_49():
    assert quopri.unhex(b'0') == 0
    assert quopri.unhex(b'9') == 9

def test_unhex_uppercase_s0_50_s0_50_s0_50():
    assert quopri.unhex(b'FF') == 255
    assert quopri.unhex(b'A0') == 160

def test_unhex_lowercase_s0_51_s0_51_s0_51():
    assert quopri.unhex(b'ff') == 255
    assert quopri.unhex(b'a0') == 160

def test_unhex_mixed_case_s0_52_s0_52_s0_52():
    assert quopri.unhex(b'aB') == 171

def test_module_constants_s0_53_s0_53_s0_53():
    assert quopri.ESCAPE == b'='
    assert quopri.MAXLINESIZE == 76
    assert quopri.HEX == b'0123456789ABCDEF'
    assert quopri.EMPTYSTRING == b''

def test_all_exports_s0_54_s0_54_s0_54():
    assert set(quopri.__all__) == {'encode', 'decode', 'encodestring', 'decodestring'}
import io
import pytest
import quopri

def test_needsquoting_space_default_s1_1_s0_55_s0_55():
    assert quopri.needsquoting(b' ', False, False) is False

def test_needsquoting_tab_default_s1_2_s0_56_s0_56():
    assert quopri.needsquoting(b'\t', False, False) is False

def test_needsquoting_space_quotetabs_s1_3_s0_57_s0_57():
    assert quopri.needsquoting(b' ', True, False) is True

def test_needsquoting_tab_quotetabs_s1_4_s0_58_s0_58():
    assert quopri.needsquoting(b'\t', True, False) is True

def test_needsquoting_underscore_header_s1_5_s0_59_s0_59():
    assert quopri.needsquoting(b'_', False, True) is True

def test_needsquoting_underscore_no_header_s1_6_s0_60_s0_60():
    assert quopri.needsquoting(b'_', False, False) is False

def test_needsquoting_escape_s1_7_s0_61_s0_61():
    assert quopri.needsquoting(b'=', False, False) is True

def test_needsquoting_high_byte_s1_8_s0_62_s0_62():
    assert quopri.needsquoting(b'\xff', False, False) is True

def test_needsquoting_control_char_s1_9_s0_63_s0_63():
    assert quopri.needsquoting(b'\x00', False, False) is True

def test_needsquoting_tilde_s1_10_s0_64_s0_64():
    assert quopri.needsquoting(b'~', False, False) is False

def test_needsquoting_requires_bytes_s1_11_s0_65_s0_65():
    with pytest.raises(AssertionError):
        quopri.needsquoting('a', False, False)

def test_quote_escape_s1_12_s0_66_s0_66():
    assert quopri.quote(b'=') == b'=3D'

def test_quote_null_s1_13_s0_67_s0_67():
    assert quopri.quote(b'\x00') == b'=00'

def test_quote_high_s1_14_s0_68_s0_68():
    assert quopri.quote(b'\xff') == b'=FF'

def test_quote_requires_single_byte_s1_15_s0_69_s0_69():
    with pytest.raises(AssertionError):
        quopri.quote(b'ab')

def test_quote_requires_bytes_s1_16_s0_70_s0_70():
    with pytest.raises(AssertionError):
        quopri.quote('a')

def test_ishex_digits_s1_17_s0_71_s0_71():
    for c in b'0123456789abcdefABCDEF':
        assert quopri.ishex(bytes((c,)))

def test_ishex_non_hex_s1_18_s0_72_s0_72():
    for c in b'gGzZ /':
        assert not quopri.ishex(bytes((c,)))

def test_ishex_requires_bytes_s1_19_s0_73_s0_73():
    with pytest.raises(AssertionError):
        quopri.ishex('a')

def test_unhex_lowercase_s1_20_s0_74_s0_74():
    assert quopri.unhex(b'ff') == 255

def test_unhex_uppercase_s1_21_s0_75_s0_75():
    assert quopri.unhex(b'FF') == 255

def test_unhex_mixed_s1_22_s0_76_s0_76():
    assert quopri.unhex(b'3d') == 61

def test_unhex_invalid_raises_s1_23_s0_77_s0_77():
    with pytest.raises(AssertionError):
        quopri.unhex(b'zz')

def test_encodestring_plain_s1_24_s0_78_s0_78():
    assert quopri.encodestring(b'hello') == b'hello'

def test_encodestring_equals_s1_25_s0_79_s0_79():
    assert quopri.encodestring(b'a=b') == b'a=3Db'

def test_encodestring_high_byte_s1_26_s0_80_s0_80():
    assert quopri.encodestring(b'\xff') == b'=FF'

def test_encodestring_quotetabs_s1_27_s0_81_s0_81():
    assert quopri.encodestring(b'a\tb', quotetabs=True) == b'a=09b'

def test_encodestring_no_quotetabs_s1_28_s0_82_s0_82():
    assert quopri.encodestring(b'a\tb', quotetabs=False) == b'a\tb'

def test_encodestring_header_underscore_s1_29_s0_83_s0_83():
    assert quopri.encodestring(b'a b', header=True) == b'a_b'

def test_encodestring_header_space_quoted_s1_30_s0_84_s0_84():
    assert quopri.encodestring(b' ', header=True) == b'=20'

def test_encodestring_empty_s1_31_s0_85_s0_85():
    assert quopri.encodestring(b'') == b''

def test_encodestring_long_line_wraps_s1_32_s0_86_s0_86():
    data = b'a' * 200
    out = quopri.encodestring(data)
    for line in out.split(b'\n'):
        assert len(line) <= quopri.MAXLINESIZE

def test_encodestring_trailing_space_quoted_s1_33_s0_87_s0_87():
    out = quopri.encodestring(b'abc ')
    assert out.endswith(b'=20')

def test_encodestring_trailing_tab_quoted_s1_34_s0_88_s0_88():
    out = quopri.encodestring(b'abc\t')
    assert out.endswith(b'=09')

def test_decodestring_plain_s1_35_s0_89_s0_89():
    assert quopri.decodestring(b'hello') == b'hello'

def test_decodestring_equals_hex_s1_36_s0_90_s0_90():
    assert quopri.decodestring(b'a=3Db') == b'a=b'

def test_decodestring_lowercase_hex_s1_37_s0_91_s0_91():
    assert quopri.decodestring(b'=ff') == b'\xff'

def test_decodestring_uppercase_hex_s1_38_s0_92_s0_92():
    assert quopri.decodestring(b'=FF') == b'\xff'

def test_decodestring_soft_line_break_s1_39_s0_93_s0_93():
    assert quopri.decodestring(b'abc=\ndef') == b'abcdef'

def test_decodestring_double_equals_s1_40_s0_94_s0_94():
    assert quopri.decodestring(b'==') == b'='

def test_decodestring_bad_escape_kept_s1_41_s0_95_s0_95():
    assert quopri.decodestring(b'=X') == b'=X'

def test_decodestring_header_underscore_s1_42_s0_96_s0_96():
    assert quopri.decodestring(b'a_b', header=True) == b'a b'

def test_decodestring_no_header_underscore_s1_43_s0_97_s0_97():
    assert quopri.decodestring(b'a_b', header=False) == b'a_b'

def test_decodestring_empty_s1_44_s0_98_s0_98():
    assert quopri.decodestring(b'') == b''

def test_decodestring_trailing_whitespace_preserved_s1_45_s0_99_s0_99():
    assert quopri.decodestring(b'abc   \n') == b'abc   \n'

def test_decodestring_roundtrip_s1_46_s0_100_s0_100():
    original = b'The quick brown fox = jumps over \xff\x00\xfe'
    encoded = quopri.encodestring(original)
    assert quopri.decodestring(encoded) == original

def test_decodestring_roundtrip_header_s1_47_s0_101_s0_101():
    original = b'Subject: hello world'
    encoded = quopri.encodestring(original, header=True)
    assert quopri.decodestring(encoded, header=True) == original

def test_encode_stream_roundtrip_s1_48_s0_102_s0_102():
    src = b'line one\nline two with = sign\n'
    infp = io.BytesIO(src)
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    encoded = outfp.getvalue()
    infp2 = io.BytesIO(encoded)
    outfp2 = io.BytesIO()
    quopri.decode(infp2, outfp2)
    assert outfp2.getvalue() == src

def test_encode_stream_header_s1_49_s0_103_s0_103():
    infp = io.BytesIO(b'a b c')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False, header=True)
    assert outfp.getvalue() == b'a_b_c'

def test_decode_stream_header_s1_50_s0_104_s0_104():
    infp = io.BytesIO(b'a_b_c')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp, header=True)
    assert outfp.getvalue() == b'a b c'

def test_encode_stream_empty_s1_51_s0_105_s0_105():
    infp = io.BytesIO(b'')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b''

def test_decode_stream_empty_s1_52_s0_106_s0_106():
    infp = io.BytesIO(b'')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b''

def test_encode_stream_no_trailing_newline_s1_53_s0_107_s0_107():
    infp = io.BytesIO(b'abc')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'abc'

def test_encode_stream_preserves_newline_s1_54_s0_108_s0_108():
    infp = io.BytesIO(b'abc\n')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'abc\n'

def test_encode_stream_dot_line_s1_55_s0_109_s0_109():
    infp = io.BytesIO(b'.\n')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'=2E\n'

def test_decode_stream_partial_last_line_s1_56_s0_110_s0_110():
    infp = io.BytesIO(b'abc=3D')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'abc='

def test_decode_stream_soft_break_at_end_s1_57_s0_111_s0_111():
    infp = io.BytesIO(b'abc=\n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'abc'

def test_constants_s1_58_s0_112_s0_112():
    assert quopri.ESCAPE == b'='
    assert quopri.MAXLINESIZE == 76
    assert quopri.HEX == b'0123456789ABCDEF'
    assert quopri.EMPTYSTRING == b''

def test_all_exports_s1_59_s0_113_s0_113():
    for name in ('encode', 'decode', 'encodestring', 'decodestring'):
        assert name in quopri.__all__
        assert hasattr(quopri, name)
import io
import sys
import quopri

def test_main_encode_quotetabs_flag_s1_1_s0_114(monkeypatch):
    src = b'a\tb\n'
    stdin = io.BytesIO(src)
    stdout = io.BytesIO()
    monkeypatch.setattr(sys, 'argv', ['quopri', '-t'])
    monkeypatch.setattr(sys, 'stdin', type('S', (), {'buffer': stdin})())
    monkeypatch.setattr(sys, 'stdout', type('S', (), {'buffer': stdout})())
    quopri.main()
    assert stdout.getvalue() == b'a=09b\n'

# === Segment 1 ===
import io
import quopri

def test_decodestring_header_flag_fallback_s1_1(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    assert quopri.decodestring(b'a_b_c', header=True) == b'a b c'
    assert quopri.decodestring(b'a_b_c', header=False) == b'a_b_c'
