# === Segment 0 ===
import sys
import io
import pytest
import quopri

def test_main_getopt_error_s0_1(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['quopri', '-x'])
    with pytest.raises(SystemExit) as exc:
        quopri.main()
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert 'usage: quopri' in err
    assert '-t: quote tabs' in err
    assert '-d: decode; default encode' in err

def test_main_tabs_and_deco_mutually_exclusive_s0_2(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['quopri', '-t', '-d'])
    with pytest.raises(SystemExit) as exc:
        quopri.main()
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert '-t and -d are mutually exclusive' in err

def test_main_encode_stdin_s0_3(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['quopri'])
    monkeypatch.setattr(sys, 'stdin', type('F', (), {'buffer': io.BytesIO(b'hello world')})())
    quopri.main()
    out, err = capsys.readouterr()
    assert out == 'hello world'

def test_main_decode_stdin_s0_4(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['quopri', '-d'])
    monkeypatch.setattr(sys, 'stdin', type('F', (), {'buffer': io.BytesIO(b'hello=20world')})())
    quopri.main()
    out, err = capsys.readouterr()
    assert out == 'hello world'

def test_main_encode_file_s0_5(monkeypatch, capsys, tmp_path):
    p = tmp_path / 'in.txt'
    p.write_bytes(b'hello world')
    monkeypatch.setattr(sys, 'argv', ['quopri', str(p)])
    quopri.main()
    out, err = capsys.readouterr()
    assert out == 'hello world'

def test_main_decode_file_s0_6(monkeypatch, capsys, tmp_path):
    p = tmp_path / 'in.txt'
    p.write_bytes(b'hello=20world')
    monkeypatch.setattr(sys, 'argv', ['quopri', '-d', str(p)])
    quopri.main()
    out, err = capsys.readouterr()
    assert out == 'hello world'

def test_main_open_error_s0_7(monkeypatch, capsys, tmp_path):
    missing = tmp_path / 'does_not_exist.txt'
    monkeypatch.setattr(sys, 'argv', ['quopri', str(missing)])
    with pytest.raises(SystemExit) as exc:
        quopri.main()
    assert exc.value.code == 1
    out, err = capsys.readouterr()
    assert "can't open" in err

# === Segment 1 ===
import quopri
import io

def test_decode_fallback_no_a2b_qp_s1_1(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    data = b'hello=20world\n'
    inp = io.BytesIO(data)
    out = io.BytesIO()
    quopri.decode(inp, out)
    assert out.getvalue() == b'hello world\n'

def test_decode_fallback_header_underscore_s1_2(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    inp = io.BytesIO(b'a_b\n')
    out = io.BytesIO()
    quopri.decode(inp, out, header=True)
    assert out.getvalue() == b'a b\n'

def test_decode_fallback_trailing_whitespace_stripped_s1_3(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    inp = io.BytesIO(b'abc   \n')
    out = io.BytesIO()
    quopri.decode(inp, out)
    assert out.getvalue() == b'abc\n'

def test_decode_fallback_soft_line_break_s1_4(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    inp = io.BytesIO(b'abc=\ndef\n')
    out = io.BytesIO()
    quopri.decode(inp, out)
    assert out.getvalue() == b'abcdef\n'

def test_decode_fallback_escaped_escape_s1_5(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    inp = io.BytesIO(b'a==b\n')
    out = io.BytesIO()
    quopri.decode(inp, out)
    assert out.getvalue() == b'a=b\n'

def test_decode_fallback_hex_escape_s1_6(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    inp = io.BytesIO(b'=41=42\n')
    out = io.BytesIO()
    quopri.decode(inp, out)
    assert out.getvalue() == b'AB\n'

def test_decode_fallback_bad_escape_s1_7(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    inp = io.BytesIO(b'=zz\n')
    out = io.BytesIO()
    quopri.decode(inp, out)
    assert out.getvalue() == b'=zz\n'

def test_decode_fallback_partial_at_eof_s1_8(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    inp = io.BytesIO(b'abc=')
    out = io.BytesIO()
    quopri.decode(inp, out)
    assert out.getvalue() == b'abc='

def test_decode_fallback_partial_then_final_s1_9(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    inp = io.BytesIO(b'ab=\ncd')
    out = io.BytesIO()
    quopri.decode(inp, out)
    assert out.getvalue() == b'abcd'

# === Segment 2 ===
import quopri
import pytest

def test_unhex_lowercase_hex_letters_s2_1():
    assert quopri.unhex(b'a') == 10
    assert quopri.unhex(b'f') == 15
    assert quopri.unhex(b'1a') == 26
    assert quopri.unhex(b'ff') == 255

def test_unhex_uppercase_hex_letters_s2_2():
    assert quopri.unhex(b'A') == 10
    assert quopri.unhex(b'F') == 15
    assert quopri.unhex(b'1A') == 26
    assert quopri.unhex(b'FF') == 255

def test_unhex_invalid_digit_asserts_s2_3():
    with pytest.raises(AssertionError):
        quopri.unhex(b'g')
    with pytest.raises(AssertionError):
        quopri.unhex(b'Z')
    with pytest.raises(AssertionError):
        quopri.unhex(b'!')

# === Segment 3 ===
import quopri

def test_needsquoting_space_tab_quotetabs_true_s3_1():
    assert quopri.needsquoting(b' ', True, False) is True
    assert quopri.needsquoting(b'\t', True, False) is True

def test_needsquoting_space_tab_quotetabs_false_s3_2():
    assert quopri.needsquoting(b' ', False, False) is False
    assert quopri.needsquoting(b'\t', False, False) is False

def test_needsquoting_underscore_header_true_s3_3():
    assert quopri.needsquoting(b'_', False, True) is True

def test_needsquoting_underscore_header_false_s3_4():
    assert quopri.needsquoting(b'_', False, False) is False

def test_needsquoting_escape_s3_5():
    assert quopri.needsquoting(quopri.ESCAPE, False, False) is True

def test_needsquoting_printable_ascii_s3_6():
    assert quopri.needsquoting(b'A', False, False) is False
    assert quopri.needsquoting(b'~', False, False) is False

def test_needsquoting_non_printable_s3_7():
    assert quopri.needsquoting(b'\x00', False, False) is True
    assert quopri.needsquoting(b'\x7f', False, False) is True

# === Segment 4 ===
import quopri

def test_encodestring_fallback_s4_1(monkeypatch):
    monkeypatch.setattr(quopri, 'b2a_qp', None)
    result = quopri.encodestring(b'hello world')
    assert result == b'hello world'

def test_encodestring_fallback_quotetabs_header_s4_2(monkeypatch):
    monkeypatch.setattr(quopri, 'b2a_qp', None)
    result = quopri.encodestring(b'a\tb', quotetabs=True, header=True)
    assert result == b'a=09b'

def test_encodestring_normal_path_s4_3():
    result = quopri.encodestring(b'hello world')
    assert result == b'hello world'

# === Segment 5 ===
import quopri
import binascii
import pytest

def test_decodestring_fallback_path_s5_1(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    result = quopri.decodestring(b'=41=3D')
    assert result == b'A='
    result_header = quopri.decodestring(b'=41=3D', header=True)
    assert result_header == b'A='

def test_decodestring_fallback_roundtrip_s5_2(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    original = b'Hello, World! = test'
    encoded = quopri.encodestring(original)
    decoded = quopri.decodestring(encoded)
    assert decoded == original

def test_decodestring_normal_path_s5_3():
    assert quopri.a2b_qp is not None
    assert quopri.decodestring(b'=41=3D') == b'A='

# === Segment 6 ===
import io
import quopri

def _run(monkeypatch, data, quotetabs=False, header=False):
    monkeypatch.setattr(quopri, 'b2a_qp', None)
    inp = io.BytesIO(data)
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs, header)
    return out.getvalue()

def test_fallback_trailing_space_and_tab_s6_1(monkeypatch):
    result = _run(monkeypatch, b'hello \n')
    assert result == b'hello=20\n'
    result = _run(monkeypatch, b'hello\t\n')
    assert result == b'hello=09\n'

def test_fallback_dot_line_s6_2(monkeypatch):
    result = _run(monkeypatch, b'.\n')
    assert result == b'=2E\n'

def test_fallback_strips_newline_s6_3(monkeypatch):
    result = _run(monkeypatch, b'abc\n')
    assert result == b'abc\n'

def test_fallback_header_space_s6_4(monkeypatch):
    result = _run(monkeypatch, b'a b\n', header=True)
    assert result == b'a_b\n'

def test_fallback_prevline_written_s6_5(monkeypatch):
    result = _run(monkeypatch, b'one\ntwo\n')
    assert result == b'one\ntwo\n'

def test_fallback_soft_line_break_s6_6(monkeypatch):
    long_line = b'a' * 100
    result = _run(monkeypatch, long_line + b'\n')
    assert result.startswith(b'a' * 75 + b'=\n')
    assert result == b'a' * 75 + b'=\n' + b'a' * 25 + b'\n'

def test_fallback_empty_input_s6_7(monkeypatch):
    result = _run(monkeypatch, b'')
    assert result == b''
