# === Segment 0 ===
import io
import sys
import pytest
import quopri

def _force_fallback(monkeypatch):
    monkeypatch.setattr(quopri, 'b2a_qp', None)
    monkeypatch.setattr(quopri, 'a2b_qp', None)

def _force_fast(monkeypatch):
    if quopri.b2a_qp is None or quopri.a2b_qp is None:
        pytest.skip('binascii fast path not available')

def test_module_constants_s0_1():
    assert quopri.ESCAPE == b'='
    assert quopri.MAXLINESIZE == 76
    assert quopri.HEX == b'0123456789ABCDEF'
    assert quopri.EMPTYSTRING == b''

@pytest.mark.parametrize('c,quotetabs,header,expected', [(b' ', True, False, True), (b' ', False, False, False), (b'\t', True, False, True), (b'\t', False, False, False), (b'_', False, True, True), (b'_', False, False, False), (b'_', True, True, True), (b'=', False, False, True), (b'=', True, True, True), (b'\x00', False, False, True), (b'\x1f', False, False, True), (b'\x7f', False, False, True), (b'\xff', False, False, True), (b'A', False, False, False), (b'~', False, False, False), (b' ', False, True, False), (b'\t', False, True, False)])
def test_needsquoting_s0_2(c, quotetabs, header, expected):
    assert quopri.needsquoting(c, quotetabs, header) is expected

def test_needsquoting_boundaries_s0_3():
    assert quopri.needsquoting(b' ', False, False) is False
    assert quopri.needsquoting(b'~', False, False) is False
    assert quopri.needsquoting(b'\x1f', False, False) is True
    assert quopri.needsquoting(b'\x7f', False, False) is True

def test_needsquoting_asserts_bytes_s0_4():
    with pytest.raises(AssertionError):
        quopri.needsquoting('A', False, False)
    with pytest.raises(AssertionError):
        quopri.needsquoting(65, False, False)

@pytest.mark.parametrize('c,expected', [(b'\x00', b'=00'), (b'\xff', b'=FF'), (b'\n', b'=0A'), (b'\x0b', b'=0B'), (b'\x7f', b'=7F'), (b'=', b'=3D'), (b' ', b'=20')])
def test_quote_s0_5(c, expected):
    assert quopri.quote(c) == expected

def test_quote_uppercase_hex_s0_6():
    for i in range(256):
        c = bytes((i,))
        out = quopri.quote(c)
        assert out[0:1] == b'='
        assert out[1:2] in b'0123456789ABCDEF'
        assert out[2:3] in b'0123456789ABCDEF'
        assert out == b'=' + bytes((quopri.HEX[i // 16], quopri.HEX[i % 16]))

def test_quote_asserts_s0_7():
    with pytest.raises(AssertionError):
        quopri.quote(b'ab')
    with pytest.raises(AssertionError):
        quopri.quote(b'')
    with pytest.raises(AssertionError):
        quopri.quote('a')

@pytest.mark.parametrize('c,expected', [(b'0', True), (b'9', True), (b'a', True), (b'f', True), (b'A', True), (b'F', True), (b'g', False), (b'G', False), (b'/', False), (b':', False), (b'@', False), (b'`', False), (b'\x00', False), (b'\xff', False)])
def test_ishex_s0_8(c, expected):
    assert quopri.ishex(c) is expected

def test_ishex_asserts_bytes_s0_9():
    with pytest.raises(AssertionError):
        quopri.ishex('a')
    with pytest.raises(AssertionError):
        quopri.ishex(97)

@pytest.mark.parametrize('s,expected', [(b'00', 0), (b'0A', 10), (b'0a', 10), (b'FF', 255), (b'ff', 255), (b'Ff', 255), (b'10', 16), (b'7f', 127), (b'80', 128), (b'0', 0), (b'F', 15), (b'ABC', 2748)])
def test_unhex_s0_10(s, expected):
    assert quopri.unhex(s) == expected

def test_unhex_non_hex_asserts_s0_11():
    with pytest.raises(AssertionError):
        quopri.unhex(b'0G')
    with pytest.raises(AssertionError):
        quopri.unhex(b'ZZ')
    with pytest.raises(AssertionError):
        quopri.unhex(b'=')
    with pytest.raises(AssertionError):
        quopri.unhex(b'0 ')

def test_encodestring_fallback_s0_12(monkeypatch):
    _force_fallback(monkeypatch)
    assert quopri.encodestring(b'hello world') == b'hello world'
    assert quopri.encodestring(b'hello=world') == b'hello=3Dworld'
    assert quopri.encodestring(b'\x00\xff') == b'=00=FF'

def test_encodestring_fast_s0_13(monkeypatch):
    _force_fast(monkeypatch)
    assert quopri.encodestring(b'hello world') == b'hello world'
    assert quopri.encodestring(b'hello=world') == b'hello=3Dworld'
    assert quopri.encodestring(b'\x00\xff') == b'=00=FF'

def test_encodestring_quotetabs_s0_14(monkeypatch):
    _force_fallback(monkeypatch)
    assert quopri.encodestring(b'a\tb', quotetabs=False) == b'a\tb'
    assert quopri.encodestring(b'a\tb', quotetabs=True) == b'a=09b'

def test_encodestring_header_s0_15(monkeypatch):
    _force_fallback(monkeypatch)
    assert quopri.encodestring(b'a b', header=True) == b'a_b'
    assert quopri.encodestring(b'a_b', header=True) == b'a=5Fb'
    assert quopri.encodestring(b'a b', header=False) == b'a b'

def test_decodestring_fallback_s0_16(monkeypatch):
    _force_fallback(monkeypatch)
    assert quopri.decodestring(b'hello world') == b'hello world'
    assert quopri.decodestring(b'hello=3Dworld') == b'hello=world'
    assert quopri.decodestring(b'=00=FF') == b'\x00\xff'

def test_decodestring_fast_s0_17(monkeypatch):
    _force_fast(monkeypatch)
    assert quopri.decodestring(b'hello world') == b'hello world'
    assert quopri.decodestring(b'hello=3Dworld') == b'hello=world'
    assert quopri.decodestring(b'=00=FF') == b'\x00\xff'

def test_decodestring_header_s0_18(monkeypatch):
    _force_fallback(monkeypatch)
    assert quopri.decodestring(b'a_b', header=True) == b'a b'
    assert quopri.decodestring(b'a_b', header=False) == b'a_b'

def test_roundtrip_fallback_s0_19(monkeypatch):
    _force_fallback(monkeypatch)
    for data in [b'', b'hello', b'hello world', b'\x00\x01\xff', b'a=b', b'line1\nline2\n', b'trailing space ', b'trailing tab\t', b'.', b'..', b'=3D']:
        enc = quopri.encodestring(data)
        dec = quopri.decodestring(enc)
        assert dec == data

def test_roundtrip_fast_s0_20(monkeypatch):
    _force_fast(monkeypatch)
    for data in [b'', b'hello', b'hello world', b'\x00\x01\xff', b'a=b', b'line1\nline2\n', b'trailing space ', b'trailing tab\t', b'.', b'..', b'=3D']:
        enc = quopri.encodestring(data)
        dec = quopri.decodestring(enc)
        assert dec == data

def _encode_fallback(monkeypatch, data, quotetabs=False, header=False):
    _force_fallback(monkeypatch)
    infp = io.BytesIO(data)
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs, header)
    return outfp.getvalue()

def test_encode_empty_s0_21(monkeypatch):
    assert _encode_fallback(monkeypatch, b'') == b''

def test_encode_no_trailing_newline_s0_22(monkeypatch):
    assert _encode_fallback(monkeypatch, b'hello') == b'hello'

def test_encode_with_trailing_newline_s0_23(monkeypatch):
    assert _encode_fallback(monkeypatch, b'hello\n') == b'hello\n'

def test_encode_trailing_space_s0_24(monkeypatch):
    assert _encode_fallback(monkeypatch, b'hello \n') == b'hello=20\n'
    assert _encode_fallback(monkeypatch, b'hello ') == b'hello=20'

def test_encode_trailing_tab_s0_25(monkeypatch):
    assert _encode_fallback(monkeypatch, b'hello\t\n') == b'hello=09\n'
    assert _encode_fallback(monkeypatch, b'hello\t') == b'hello=09'

def test_encode_dot_line_s0_26(monkeypatch):
    assert _encode_fallback(monkeypatch, b'.\n') == b'=2E\n'
    assert _encode_fallback(monkeypatch, b'.') == b'=2E'

def test_encode_dot_not_alone_s0_27(monkeypatch):
    assert _encode_fallback(monkeypatch, b'..\n') == b'..\n'
    assert _encode_fallback(monkeypatch, b'.a\n') == b'.a\n'

def test_encode_equals_s0_28(monkeypatch):
    assert _encode_fallback(monkeypatch, b'a=b\n') == b'a=3Db\n'

def test_encode_nonprintable_s0_29(monkeypatch):
    assert _encode_fallback(monkeypatch, b'\x00\n') == b'=00\n'
    assert _encode_fallback(monkeypatch, b'\xff\n') == b'=FF\n'

def test_encode_quotetabs_s0_30(monkeypatch):
    assert _encode_fallback(monkeypatch, b'a\tb\n', quotetabs=False) == b'a\tb\n'
    assert _encode_fallback(monkeypatch, b'a\tb\n', quotetabs=True) == b'a=09b\n'

def test_encode_header_s0_31(monkeypatch):
    assert _encode_fallback(monkeypatch, b'a b\n', header=True) == b'a_b\n'
    assert _encode_fallback(monkeypatch, b'a_b\n', header=True) == b'a=5Fb\n'
    assert _encode_fallback(monkeypatch, b'a b\n', header=False) == b'a b\n'

def test_encode_line_split_exactly_76_s0_32(monkeypatch):
    data = b'a' * 76 + b'\n'
    out = _encode_fallback(monkeypatch, data)
    assert out == b'a' * 76 + b'\n'

def test_encode_line_split_77_s0_33(monkeypatch):
    data = b'a' * 77 + b'\n'
    out = _encode_fallback(monkeypatch, data)
    assert out == b'a' * 75 + b'=\n' + b'a' * 2 + b'\n'

def test_encode_line_split_152_s0_34(monkeypatch):
    data = b'a' * 152 + b'\n'
    out = _encode_fallback(monkeypatch, data)
    expected = b'a' * 75 + b'=\n' + b'a' * 75 + b'=\n' + b'a' * 2 + b'\n'
    assert out == expected

def test_encode_line_split_no_trailing_newline_s0_35(monkeypatch):
    data = b'a' * 77
    out = _encode_fallback(monkeypatch, data)
    assert out == b'a' * 75 + b'=\n' + b'a' * 2

def test_encode_multiple_lines_s0_36(monkeypatch):
    data = b'line1\nline2\n'
    out = _encode_fallback(monkeypatch, data)
    assert out == b'line1\nline2\n'

def test_encode_multiple_lines_no_final_newline_s0_37(monkeypatch):
    data = b'line1\nline2'
    out = _encode_fallback(monkeypatch, data)
    assert out == b'line1\nline2'

def test_encode_soft_break_after_quoted_s0_38(monkeypatch):
    data = b'=' * 38 + b'\n'
    out = _encode_fallback(monkeypatch, data)
    assert quopri.decodestring(out) == data

def _decode_fallback(monkeypatch, data, header=False):
    _force_fallback(monkeypatch)
    infp = io.BytesIO(data)
    outfp = io.BytesIO()
    quopri.decode(infp, outfp, header)
    return outfp.getvalue()

def test_decode_empty_s0_39(monkeypatch):
    assert _decode_fallback(monkeypatch, b'') == b''

def test_decode_plain_s0_40(monkeypatch):
    assert _decode_fallback(monkeypatch, b'hello\n') == b'hello\n'

def test_decode_no_trailing_newline_s0_41(monkeypatch):
    assert _decode_fallback(monkeypatch, b'hello') == b'hello'

def test_decode_hex_s0_42(monkeypatch):
    assert _decode_fallback(monkeypatch, b'=00=FF\n') == b'\x00\xff\n'

def test_decode_lowercase_hex_s0_43(monkeypatch):
    assert _decode_fallback(monkeypatch, b'=0a=ff\n') == b'\n\xff\n'

def test_decode_equals_escape_s0_44(monkeypatch):
    assert _decode_fallback(monkeypatch, b'==\n') == b'=\n'

def test_decode_bad_escape_zz_s0_45(monkeypatch):
    assert _decode_fallback(monkeypatch, b'=ZZ\n') == b'=ZZ\n'

def test_decode_bad_escape_a_s0_46(monkeypatch):
    assert _decode_fallback(monkeypatch, b'=A\n') == b'=A\n'

def test_decode_bad_escape_z_s0_47(monkeypatch):
    assert _decode_fallback(monkeypatch, b'=Z\n') == b'=Z\n'

def test_decode_soft_line_break_s0_48(monkeypatch):
    assert _decode_fallback(monkeypatch, b'hello=\nworld\n') == b'helloworld\n'

def test_decode_soft_line_break_no_final_newline_s0_49(monkeypatch):
    assert _decode_fallback(monkeypatch, b'hello=\nworld') == b'helloworld'

def test_decode_trailing_whitespace_stripped_s0_50(monkeypatch):
    assert _decode_fallback(monkeypatch, b'hello \n') == b'hello\n'
    assert _decode_fallback(monkeypatch, b'hello\t\n') == b'hello\n'
    assert _decode_fallback(monkeypatch, b'hello\r\n') == b'hello\n'
    assert _decode_fallback(monkeypatch, b'hello \t\r\n') == b'hello\n'

def test_decode_header_underscore_s0_51(monkeypatch):
    assert _decode_fallback(monkeypatch, b'a_b\n', header=True) == b'a b\n'
    assert _decode_fallback(monkeypatch, b'a_b\n', header=False) == b'a_b\n'

def test_decode_partial_line_s0_52(monkeypatch):
    assert _decode_fallback(monkeypatch, b'hello') == b'hello'
    assert _decode_fallback(monkeypatch, b'=41') == b'A'

def test_decode_multiple_lines_s0_53(monkeypatch):
    assert _decode_fallback(monkeypatch, b'a\nb\nc\n') == b'a\nb\nc\n'

def test_decode_multiple_lines_no_final_newline_s0_54(monkeypatch):
    assert _decode_fallback(monkeypatch, b'a\nb\nc') == b'a\nb\nc'

def test_decode_soft_break_then_partial_s0_55(monkeypatch):
    assert _decode_fallback(monkeypatch, b'a=\nb') == b'ab'

def test_decode_equals_at_end_no_newline_s0_56(monkeypatch):
    assert _decode_fallback(monkeypatch, b'a=') == b'a='

def test_decode_equals_at_end_with_newline_s0_57(monkeypatch):
    assert _decode_fallback(monkeypatch, b'a=\n') == b'a'

def test_encode_file_like_s0_58(monkeypatch):
    _force_fallback(monkeypatch)
    infp = io.BytesIO(b'hello=world\n')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, False)
    assert outfp.getvalue() == b'hello=3Dworld\n'

def test_decode_file_like_s0_59(monkeypatch):
    _force_fallback(monkeypatch)
    infp = io.BytesIO(b'hello=3Dworld\n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'hello=world\n'

def test_encode_fast_path_s0_60(monkeypatch):
    _force_fast(monkeypatch)
    infp = io.BytesIO(b'hello=world\n')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, False)
    assert outfp.getvalue() == b'hello=3Dworld\n'

def test_decode_fast_path_s0_61(monkeypatch):
    _force_fast(monkeypatch)
    infp = io.BytesIO(b'hello=3Dworld\n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'hello=world\n'

def test_main_usage_error_s0_62(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['quopri', '-x'])
    with pytest.raises(SystemExit) as exc:
        quopri.main()
    assert exc.value.code == 2

def test_main_mutually_exclusive_s0_63(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['quopri', '-t', '-d'])
    with pytest.raises(SystemExit) as exc:
        quopri.main()
    assert exc.value.code == 2

def test_main_open_failure_s0_64(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['quopri', '/nonexistent/file/xyz'])
    with pytest.raises(SystemExit) as exc:
        quopri.main()
    assert exc.value.code == 1

def test_main_encode_stdin_s0_65(monkeypatch, capsys):
    _force_fallback(monkeypatch)
    monkeypatch.setattr(sys, 'argv', ['quopri'])
    monkeypatch.setattr(sys, 'stdin', io.TextIOWrapper(io.BytesIO(b'hello=world\n')))
    out = io.BytesIO()
    monkeypatch.setattr(sys, 'stdout', io.TextIOWrapper(out))
    quopri.main()
    out.seek(0)
    assert out.read() == b'hello=3Dworld\n'

def test_main_decode_stdin_s0_66(monkeypatch, capsys):
    _force_fallback(monkeypatch)
    monkeypatch.setattr(sys, 'argv', ['quopri', '-d'])
    monkeypatch.setattr(sys, 'stdin', io.TextIOWrapper(io.BytesIO(b'hello=3Dworld\n')))
    out = io.BytesIO()
    monkeypatch.setattr(sys, 'stdout', io.TextIOWrapper(out))
    quopri.main()
    out.seek(0)
    assert out.read() == b'hello=world\n'

def test_main_encode_file_s0_67(monkeypatch, tmp_path):
    _force_fallback(monkeypatch)
    p = tmp_path / 'input.txt'
    p.write_bytes(b'hello=world\n')
    monkeypatch.setattr(sys, 'argv', ['quopri', str(p)])
    out = io.BytesIO()
    monkeypatch.setattr(sys, 'stdout', io.TextIOWrapper(out))
    quopri.main()
    out.seek(0)
    assert out.read() == b'hello=3Dworld\n'

def test_main_decode_file_s0_68(monkeypatch, tmp_path):
    _force_fallback(monkeypatch)
    p = tmp_path / 'input.txt'
    p.write_bytes(b'hello=3Dworld\n')
    monkeypatch.setattr(sys, 'argv', ['quopri', '-d', str(p)])
    out = io.BytesIO()
    monkeypatch.setattr(sys, 'stdout', io.TextIOWrapper(out))
    quopri.main()
    out.seek(0)
    assert out.read() == b'hello=world\n'

def test_main_quotetabs_s0_69(monkeypatch, tmp_path):
    _force_fallback(monkeypatch)
    p = tmp_path / 'input.txt'
    p.write_bytes(b'a\tb\n')
    monkeypatch.setattr(sys, 'argv', ['quopri', '-t', str(p)])
    out = io.BytesIO()
    monkeypatch.setattr(sys, 'stdout', io.TextIOWrapper(out))
    quopri.main()
    out.seek(0)
    assert out.read() == b'a=09b\n'

def test_all_exports_s0_70():
    assert set(quopri.__all__) == {'encode', 'decode', 'encodestring', 'decodestring'}
