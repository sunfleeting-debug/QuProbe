# === Segment 0 ===
import sys
import io
import pytest
import quopri

class _FakeStdout:

    def __init__(self, buf):
        self.buffer = buf
        self._text = io.TextIOWrapper(buf, encoding='latin-1')

    def write(self, s):
        return self._text.write(s)

    def flush(self):
        self._text.flush()

def _run_main(monkeypatch, argv, stdin_bytes=b''):
    """Helper: run quopri.main() with given argv and stdin, capturing stdout/stderr."""
    monkeypatch.setattr(sys, 'argv', ['quopri'] + argv)
    fake_stdin = io.BytesIO(stdin_bytes)
    fake_stdin.buffer = fake_stdin
    monkeypatch.setattr(sys, 'stdin', fake_stdin)
    out = io.BytesIO()
    fake_stdout = _FakeStdout(out)
    monkeypatch.setattr(sys, 'stdout', fake_stdout)
    err = io.StringIO()
    monkeypatch.setattr(sys, 'stderr', err)
    return (out, err)

def test_main_getopt_error_s0_1(monkeypatch):
    out, err = _run_main(monkeypatch, ['-x'])
    with pytest.raises(SystemExit) as exc:
        quopri.main()
    assert exc.value.code == 2
    assert 'usage: quopri' in err.getvalue()
    assert '-t: quote tabs' in err.getvalue()
    assert '-d: decode; default encode' in err.getvalue()

def test_main_tabs_and_deco_mutually_exclusive_s0_2(monkeypatch):
    out, err = _run_main(monkeypatch, ['-t', '-d'])
    with pytest.raises(SystemExit) as exc:
        quopri.main()
    assert exc.value.code == 2
    assert '-t and -d are mutually exclusive' in err.getvalue()

def test_main_encode_stdin_s0_3(monkeypatch):
    out, err = _run_main(monkeypatch, [], stdin_bytes=b'hello world\n')
    quopri.main()
    assert out.getvalue() == b'hello world\n'

def test_main_encode_stdin_with_tabs_s0_4(monkeypatch):
    out, err = _run_main(monkeypatch, ['-t'], stdin_bytes=b'a\tb\n')
    quopri.main()
    assert out.getvalue() == b'a=09b\n'

def test_main_decode_stdin_s0_5(monkeypatch):
    out, err = _run_main(monkeypatch, ['-d'], stdin_bytes=b'a=09b\n')
    quopri.main()
    assert out.getvalue() == b'a\tb\n'

def test_main_encode_file_s0_6(monkeypatch, tmp_path):
    p = tmp_path / 'in.txt'
    p.write_bytes(b'hello world\n')
    out, err = _run_main(monkeypatch, [str(p)])
    quopri.main()
    assert out.getvalue() == b'hello world\n'

def test_main_decode_file_s0_7(monkeypatch, tmp_path):
    p = tmp_path / 'in.txt'
    p.write_bytes(b'a=09b\n')
    out, err = _run_main(monkeypatch, ['-d', str(p)])
    quopri.main()
    assert out.getvalue() == b'a\tb\n'

def test_main_cant_open_file_s0_8(monkeypatch, tmp_path):
    missing = tmp_path / 'does_not_exist.txt'
    out, err = _run_main(monkeypatch, [str(missing)])
    with pytest.raises(SystemExit) as exc:
        quopri.main()
    assert exc.value.code == 1
    assert "can't open" in err.getvalue()

def test_main_cant_open_then_continue_s0_9(monkeypatch, tmp_path):
    missing = tmp_path / 'missing.txt'
    good = tmp_path / 'good.txt'
    good.write_bytes(b'hello\n')
    out, err = _run_main(monkeypatch, [str(missing), str(good)])
    with pytest.raises(SystemExit) as exc:
        quopri.main()
    assert exc.value.code == 1
    assert "can't open" in err.getvalue()
    assert out.getvalue() == b'hello\n'

# === Segment 1 ===
import io
import quopri

def _force_pure_python(monkeypatch):
    monkeypatch.setattr(quopri, 'b2a_qp', None)

def test_encode_pure_python_trailing_space_and_tab_s1_1(monkeypatch):
    _force_pure_python(monkeypatch)
    inp = io.BytesIO(b'a \nb\t\n')
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs=False, header=False)
    assert out.getvalue() == b'a=20\nb=09\n'

def test_encode_pure_python_dot_line_s1_2(monkeypatch):
    _force_pure_python(monkeypatch)
    inp = io.BytesIO(b'.\n')
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs=False, header=False)
    assert out.getvalue() == b'=2E\n'

def test_encode_pure_python_header_space_to_underscore_s1_3(monkeypatch):
    _force_pure_python(monkeypatch)
    inp = io.BytesIO(b'a b\n')
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs=False, header=True)
    assert out.getvalue() == b'a_b\n'

def test_encode_pure_python_soft_line_breaks_s1_4(monkeypatch):
    _force_pure_python(monkeypatch)
    inp = io.BytesIO(b'a' * 80 + b'\n')
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs=False, header=False)
    expected = b'a' * 75 + b'=\n' + b'a' * 5 + b'\n'
    assert out.getvalue() == expected

def test_encode_pure_python_no_trailing_newline_s1_5(monkeypatch):
    _force_pure_python(monkeypatch)
    inp = io.BytesIO(b'abc')
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs=False, header=False)
    assert out.getvalue() == b'abc'

def test_encode_pure_python_prevline_flush_and_final_s1_6(monkeypatch):
    _force_pure_python(monkeypatch)
    inp = io.BytesIO(b'one\ntwo\nthree')
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs=False, header=False)
    assert out.getvalue() == b'one\ntwo\nthree'

def test_encode_pure_python_quotetabs_true_s1_7(monkeypatch):
    _force_pure_python(monkeypatch)
    inp = io.BytesIO(b'a\tb\n')
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs=True, header=False)
    assert out.getvalue() == b'a=09b\n'

def test_encode_pure_python_empty_input_s1_8(monkeypatch):
    _force_pure_python(monkeypatch)
    inp = io.BytesIO(b'')
    out = io.BytesIO()
    quopri.encode(inp, out, quotetabs=False, header=False)
    assert out.getvalue() == b''

# === Segment 2 ===
import pytest
import quopri

def test_unhex_digits_s2_1():
    assert quopri.unhex(b'0') == 0
    assert quopri.unhex(b'9') == 9
    assert quopri.unhex(b'10') == 16
    assert quopri.unhex(b'123') == 291

def test_unhex_lowercase_s2_2():
    assert quopri.unhex(b'a') == 10
    assert quopri.unhex(b'f') == 15
    assert quopri.unhex(b'ff') == 255
    assert quopri.unhex(b'deadbeef') == 3735928559

def test_unhex_uppercase_s2_3():
    assert quopri.unhex(b'A') == 10
    assert quopri.unhex(b'F') == 15
    assert quopri.unhex(b'FF') == 255
    assert quopri.unhex(b'DEADBEEF') == 3735928559

def test_unhex_mixed_case_s2_4():
    assert quopri.unhex(b'0aA') == 170
    assert quopri.unhex(b'AbC') == 2748

def test_unhex_invalid_asserts_s2_5():
    with pytest.raises(AssertionError):
        quopri.unhex(b'g')
    with pytest.raises(AssertionError):
        quopri.unhex(b'0g')
    with pytest.raises(AssertionError):
        quopri.unhex(b' ')
    with pytest.raises(AssertionError):
        quopri.unhex(b'0x10')

# === Segment 3 ===
import quopri
import pytest

def test_encodestring_uses_b2a_qp_when_available_s3_1(monkeypatch):
    calls = []

    def fake_b2a_qp(s, quotetabs=False, header=False):
        calls.append((s, quotetabs, header))
        return b'FAKE:' + s
    monkeypatch.setattr(quopri, 'b2a_qp', fake_b2a_qp)
    result = quopri.encodestring(b'hello world', quotetabs=True, header=True)
    assert result == b'FAKE:hello world'
    assert calls == [(b'hello world', True, True)]

def test_encodestring_fallback_path_s3_2(monkeypatch):
    monkeypatch.setattr(quopri, 'b2a_qp', None)
    result = quopri.encodestring(b'hello world')
    assert isinstance(result, bytes)
    assert result == b'hello world'
    result_tabs = quopri.encodestring(b'a\tb', quotetabs=True)
    assert result_tabs == b'a=09b'
    result_no_tabs = quopri.encodestring(b'a\tb', quotetabs=False)
    assert result_no_tabs == b'a\tb'
    result_header = quopri.encodestring(b'a ', header=True)
    assert result_header == b'a_'
    result_no_header = quopri.encodestring(b'a ', header=False)
    assert result_no_header == b'a=20'

# === Segment 4 ===
import quopri
import pytest

def test_decodestring_with_a2b_qp_s4_1(monkeypatch):
    calls = []

    def fake_a2b_qp(s, header=False):
        calls.append((s, header))
        return b'FAKE'
    monkeypatch.setattr(quopri, 'a2b_qp', fake_a2b_qp)
    result = quopri.decodestring(b'=41', header=True)
    assert result == b'FAKE'
    assert calls == [(b'=41', True)]

def test_decodestring_without_a2b_qp_s4_2(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    result = quopri.decodestring(b'=41=42=43')
    assert result == b'ABC'

def test_decodestring_without_a2b_qp_header_s4_3(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    result = quopri.decodestring(b'=41=42=43', header=True)
    assert result == b'ABC'

def test_decodestring_without_a2b_qp_empty_s4_4(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    result = quopri.decodestring(b'')
    assert result == b''

# === Segment 5 ===
import quopri

def test_needsquoting_underscore_header_true_s5_1():
    assert quopri.needsquoting(b'_', quotetabs=False, header=True) is True

def test_needsquoting_underscore_header_false_s5_2():
    assert quopri.needsquoting(b'_', quotetabs=False, header=False) is False

def test_needsquoting_underscore_quotetabs_irrelevant_s5_3():
    assert quopri.needsquoting(b'_', quotetabs=True, header=True) is True
    assert quopri.needsquoting(b'_', quotetabs=True, header=False) is False

def test_needsquoting_space_and_tab_s5_4():
    assert quopri.needsquoting(b' ', quotetabs=False, header=False) is False
    assert quopri.needsquoting(b' ', quotetabs=True, header=False) is True
    assert quopri.needsquoting(b'\t', quotetabs=False, header=False) is False
    assert quopri.needsquoting(b'\t', quotetabs=True, header=False) is True

def test_needsquoting_escape_and_nonprintable_s5_5():
    assert quopri.needsquoting(b'=', quotetabs=False, header=False) is True
    assert quopri.needsquoting(b'\x00', quotetabs=False, header=False) is True
    assert quopri.needsquoting(b'\x7f', quotetabs=False, header=False) is True

def test_needsquoting_printable_ascii_s5_6():
    assert quopri.needsquoting(b'A', quotetabs=False, header=False) is False
    assert quopri.needsquoting(b'~', quotetabs=False, header=False) is False
    assert quopri.needsquoting(b'!', quotetabs=False, header=False) is False

# === Segment 6 ===
import io
import quopri
import pytest

@pytest.fixture
def force_python_fallback(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)

def test_decode_soft_line_break_and_trailing_whitespace_s6_1(force_python_fallback):
    data = b'abc=  \ndef\n'
    out = io.BytesIO()
    quopri.decode(io.BytesIO(data), out)
    assert out.getvalue() == b'abcdef\n'

def test_decode_trailing_whitespace_stripped_s6_2(force_python_fallback):
    data = b'hello \t\r\nworld\n'
    out = io.BytesIO()
    quopri.decode(io.BytesIO(data), out)
    assert out.getvalue() == b'hello\nworld\n'

def test_decode_header_underscore_s6_3(force_python_fallback):
    data = b'a_b\n'
    out = io.BytesIO()
    quopri.decode(io.BytesIO(data), out, header=True)
    assert out.getvalue() == b'a b\n'

def test_decode_plain_characters_s6_4(force_python_fallback):
    data = b'plain text\n'
    out = io.BytesIO()
    quopri.decode(io.BytesIO(data), out)
    assert out.getvalue() == b'plain text\n'

def test_decode_escaped_escape_s6_5(force_python_fallback):
    data = b'a==b\n'
    out = io.BytesIO()
    quopri.decode(io.BytesIO(data), out)
    assert out.getvalue() == b'a=b\n'

def test_decode_hex_escape_s6_6(force_python_fallback):
    data = b'=41=42\n'
    out = io.BytesIO()
    quopri.decode(io.BytesIO(data), out)
    assert out.getvalue() == b'AB\n'

def test_decode_bad_escape_sequence_s6_7(force_python_fallback):
    data = b'a=zzb\n'
    out = io.BytesIO()
    quopri.decode(io.BytesIO(data), out)
    assert out.getvalue() == b'a=zzb\n'

def test_decode_soft_break_at_end_of_line_s6_8(force_python_fallback):
    data = b'abc=\ndef\n'
    out = io.BytesIO()
    quopri.decode(io.BytesIO(data), out)
    assert out.getvalue() == b'abcdef\n'

def test_decode_partial_line_no_newline_s6_9(force_python_fallback):
    data = b'abc'
    out = io.BytesIO()
    quopri.decode(io.BytesIO(data), out)
    assert out.getvalue() == b'abc'

def test_decode_soft_break_at_end_of_partial_line_s6_10(force_python_fallback):
    data = b'abc='
    out = io.BytesIO()
    quopri.decode(io.BytesIO(data), out)
    assert out.getvalue() == b'abc='

def test_decode_multiple_lines_and_reset_s6_11(force_python_fallback):
    data = b'line1\nline2\nline3\n'
    out = io.BytesIO()
    quopri.decode(io.BytesIO(data), out)
    assert out.getvalue() == b'line1\nline2\nline3\n'

def test_decode_header_underscore_and_hex_s6_12(force_python_fallback):
    data = b'a_b=41\n'
    out = io.BytesIO()
    quopri.decode(io.BytesIO(data), out, header=True)
    assert out.getvalue() == b'a bA\n'

def test_decode_empty_input_s6_13(force_python_fallback):
    out = io.BytesIO()
    quopri.decode(io.BytesIO(b''), out)
    assert out.getvalue() == b''

def test_decode_only_newline_s6_14(force_python_fallback):
    out = io.BytesIO()
    quopri.decode(io.BytesIO(b'\n'), out)
    assert out.getvalue() == b'\n'

def test_decode_trailing_whitespace_only_line_s6_15(force_python_fallback):
    data = b'   \n'
    out = io.BytesIO()
    quopri.decode(io.BytesIO(data), out)
    assert out.getvalue() == b'\n'

def test_decode_escape_at_end_of_line_with_trailing_ws_s6_16(force_python_fallback):
    data = b'abc= \t\n'
    out = io.BytesIO()
    quopri.decode(io.BytesIO(data), out)
    assert out.getvalue() == b'abc'
