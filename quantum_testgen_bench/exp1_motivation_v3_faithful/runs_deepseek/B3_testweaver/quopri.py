# === Segment 0 ===
import io
import sys
import types
import pytest
import quopri

def _run_main(monkeypatch, argv, stdin_bytes=b''):
    """Helper: run quopri.main() with given argv and stdin, capturing output."""
    monkeypatch.setattr(sys, 'argv', ['quopri'] + argv)
    fake_stdin = types.SimpleNamespace(buffer=io.BytesIO(stdin_bytes))
    monkeypatch.setattr(sys, 'stdin', fake_stdin)
    out_buf = io.BytesIO()
    fake_stdout = types.SimpleNamespace(buffer=out_buf)
    monkeypatch.setattr(sys, 'stdout', fake_stdout)
    err_buf = io.StringIO()
    monkeypatch.setattr(sys, 'stderr', err_buf)
    quopri.main()
    return (out_buf.getvalue(), err_buf.getvalue())

def test_main_encode_stdin_s0_1(monkeypatch):
    data = b'Hello world=foo\n'
    out, err = _run_main(monkeypatch, [], stdin_bytes=data)
    assert out == quopri.encodestring(data)
    assert err == ''

def test_main_encode_with_tabs_s0_2(monkeypatch):
    data = b'a\tb\n'
    out, err = _run_main(monkeypatch, ['-t'], stdin_bytes=data)
    assert out == quopri.encodestring(data, quotetabs=True)
    assert err == ''

def test_main_decode_stdin_s0_3(monkeypatch):
    encoded = quopri.encodestring(b'Hello world=foo\n')
    out, err = _run_main(monkeypatch, ['-d'], stdin_bytes=encoded)
    assert out == b'Hello world=foo\n'
    assert err == ''

def test_main_encode_file_s0_4(monkeypatch, tmp_path):
    data = b'Some text with = sign\n'
    p = tmp_path / 'input.txt'
    p.write_bytes(data)
    out, err = _run_main(monkeypatch, [str(p)])
    assert out == quopri.encodestring(data)
    assert err == ''

def test_main_decode_file_s0_5(monkeypatch, tmp_path):
    data = b'Some text with = sign\n'
    encoded = quopri.encodestring(data)
    p = tmp_path / 'encoded.txt'
    p.write_bytes(encoded)
    out, err = _run_main(monkeypatch, ['-d', str(p)])
    assert out == data
    assert err == ''

def test_main_multiple_files_s0_6(monkeypatch, tmp_path):
    d1 = b'first\n'
    d2 = b'second\n'
    p1 = tmp_path / 'a.txt'
    p2 = tmp_path / 'b.txt'
    p1.write_bytes(d1)
    p2.write_bytes(d2)
    out, err = _run_main(monkeypatch, [str(p1), str(p2)])
    assert out == quopri.encodestring(d1) + quopri.encodestring(d2)
    assert err == ''

def test_main_missing_file_s0_7(monkeypatch, tmp_path):
    missing = tmp_path / 'does_not_exist.txt'
    with pytest.raises(SystemExit) as excinfo:
        _run_main(monkeypatch, [str(missing)])
    assert excinfo.value.code == 1

def test_main_missing_file_continues_s0_8(monkeypatch, tmp_path):
    missing = tmp_path / 'nope.txt'
    good = tmp_path / 'good.txt'
    good.write_bytes(b'ok\n')
    with pytest.raises(SystemExit) as excinfo:
        _run_main(monkeypatch, [str(missing), str(good)])
    assert excinfo.value.code == 1

def test_main_t_and_d_mutually_exclusive_s0_9(monkeypatch):
    with pytest.raises(SystemExit) as excinfo:
        _run_main(monkeypatch, ['-t', '-d'], stdin_bytes=b'x')
    assert excinfo.value.code == 2

def test_main_invalid_option_s0_10(monkeypatch):
    with pytest.raises(SystemExit) as excinfo:
        _run_main(monkeypatch, ['-x'], stdin_bytes=b'x')
    assert excinfo.value.code == 2

def test_main_dash_means_stdin_s0_11(monkeypatch):
    data = b'dash input\n'
    out, err = _run_main(monkeypatch, ['-'], stdin_bytes=data)
    assert out == quopri.encodestring(data)
    assert err == ''

# === Segment 1 ===
import io
import quopri

def test_encode_basic_s1_1():
    input_data = b'Hello, World!\n'
    input_file = io.BytesIO(input_data)
    output_file = io.BytesIO()
    quopri.encode(input_file, output_file, quotetabs=False)
    assert output_file.getvalue() == b'Hello, World!\n'

def test_encode_quotetabs_true_s1_2():
    input_data = b'Hello\tWorld\n'
    input_file = io.BytesIO(input_data)
    output_file = io.BytesIO()
    quopri.encode(input_file, output_file, quotetabs=True)
    assert output_file.getvalue() == b'Hello=09World\n'

def test_encode_quotetabs_false_s1_3():
    input_data = b'Hello\tWorld\n'
    input_file = io.BytesIO(input_data)
    output_file = io.BytesIO()
    quopri.encode(input_file, output_file, quotetabs=False)
    assert output_file.getvalue() == b'Hello\tWorld\n'

def test_encode_trailing_space_s1_4():
    input_data = b'Hello \n'
    input_file = io.BytesIO(input_data)
    output_file = io.BytesIO()
    quopri.encode(input_file, output_file, quotetabs=False)
    assert output_file.getvalue() == b'Hello=20\n'

def test_encode_trailing_tab_s1_5():
    input_data = b'Hello\t\n'
    input_file = io.BytesIO(input_data)
    output_file = io.BytesIO()
    quopri.encode(input_file, output_file, quotetabs=False)
    assert output_file.getvalue() == b'Hello=09\n'

def test_encode_header_true_s1_6():
    input_data = b'Hello World\n'
    input_file = io.BytesIO(input_data)
    output_file = io.BytesIO()
    quopri.encode(input_file, output_file, quotetabs=False, header=True)
    assert output_file.getvalue() == b'Hello_World\n'

def test_encode_header_false_s1_7():
    input_data = b'Hello World\n'
    input_file = io.BytesIO(input_data)
    output_file = io.BytesIO()
    quopri.encode(input_file, output_file, quotetabs=False, header=False)
    assert output_file.getvalue() == b'Hello World\n'

def test_encode_non_ascii_s1_8():
    input_data = b'\xe9\n'
    input_file = io.BytesIO(input_data)
    output_file = io.BytesIO()
    quopri.encode(input_file, output_file, quotetabs=False)
    assert output_file.getvalue() == b'=E9\n'

def test_encode_empty_input_s1_9():
    input_file = io.BytesIO(b'')
    output_file = io.BytesIO()
    quopri.encode(input_file, output_file, quotetabs=False)
    assert output_file.getvalue() == b''

def test_encode_no_trailing_newline_s1_10():
    input_data = b'Hello'
    input_file = io.BytesIO(input_data)
    output_file = io.BytesIO()
    quopri.encode(input_file, output_file, quotetabs=False)
    assert output_file.getvalue() == b'Hello'

def test_encode_multiple_lines_s1_11():
    input_data = b'Line1\nLine2\nLine3\n'
    input_file = io.BytesIO(input_data)
    output_file = io.BytesIO()
    quopri.encode(input_file, output_file, quotetabs=False)
    assert output_file.getvalue() == b'Line1\nLine2\nLine3\n'

def test_encode_long_line_soft_break_s1_12():
    input_data = b'A' * 100 + b'\n'
    input_file = io.BytesIO(input_data)
    output_file = io.BytesIO()
    quopri.encode(input_file, output_file, quotetabs=False)
    result = output_file.getvalue()
    assert result.endswith(b'\n')
    assert b'=\n' in result

def test_encode_header_with_trailing_space_s1_13():
    input_data = b'Hello \n'
    input_file = io.BytesIO(input_data)
    output_file = io.BytesIO()
    quopri.encode(input_file, output_file, quotetabs=False, header=True)
    assert output_file.getvalue() == b'Hello_\n'

# === Segment 2 ===
import pytest
from quopri import unhex

def test_unhex_single_digits_s2_1():
    assert unhex(b'0') == 0
    assert unhex(b'1') == 1
    assert unhex(b'9') == 9
    assert unhex(b'a') == 10
    assert unhex(b'f') == 15
    assert unhex(b'A') == 10
    assert unhex(b'F') == 15

def test_unhex_multiple_digits_s2_2():
    assert unhex(b'00') == 0
    assert unhex(b'0a') == 10
    assert unhex(b'10') == 16
    assert unhex(b'ff') == 255
    assert unhex(b'FF') == 255
    assert unhex(b'Ff') == 255
    assert unhex(b'fF') == 255
    assert unhex(b'100') == 256
    assert unhex(b'dead') == 57005
    assert unhex(b'DEAD') == 57005
    assert unhex(b'DeAd') == 57005
    assert unhex(b'1234567890abcdef') == 1311768467294899695

def test_unhex_empty_string_s2_3():
    assert unhex(b'') == 0

def test_unhex_invalid_digit_raises_s2_4():
    with pytest.raises(AssertionError):
        unhex(b'g')
    with pytest.raises(AssertionError):
        unhex(b'G')
    with pytest.raises(AssertionError):
        unhex(b'0g')
    with pytest.raises(AssertionError):
        unhex(b' 1')
    with pytest.raises(AssertionError):
        unhex(b'1 ')
    with pytest.raises(AssertionError):
        unhex(b'0x1')

def test_unhex_accepts_bytes_like_s2_5():
    assert unhex(bytearray(b'ff')) == 255
    assert unhex(bytearray(b'0A')) == 10

# === Segment 3 ===
import quopri

def test_encodestring_basic_s3_1():
    result = quopri.encodestring(b'Hello World')
    assert result == b'Hello World'

def test_encodestring_equals_sign_s3_2():
    result = quopri.encodestring(b'a=b')
    assert result == b'a=3Db'

def test_encodestring_non_ascii_s3_3():
    result = quopri.encodestring(b'\xe9')
    assert result == b'=E9'

def test_encodestring_returns_bytes_s3_4():
    result = quopri.encodestring(b'test')
    assert isinstance(result, bytes)

def test_encodestring_empty_s3_5():
    result = quopri.encodestring(b'')
    assert result == b''

def test_encodestring_quotetabs_false_s3_6():
    result = quopri.encodestring(b'a\tb', quotetabs=False)
    assert result == b'a\tb'

def test_encodestring_quotetabs_true_s3_7():
    result = quopri.encodestring(b'a\tb', quotetabs=True)
    assert result == b'a=09b'

def test_encodestring_header_false_s3_8():
    result = quopri.encodestring(b'a b', header=False)
    assert result == b'a b'

def test_encodestring_header_true_s3_9():
    result = quopri.encodestring(b'a b', header=True)
    assert result == b'a_b'

def test_encodestring_trailing_whitespace_s3_10():
    result = quopri.encodestring(b'abc ')
    assert result == b'abc=20'

def test_encodestring_trailing_tab_s3_11():
    result = quopri.encodestring(b'abc\t')
    assert result == b'abc=09'

def test_encodestring_line_wrapping_s3_12():
    data = b'a' * 100
    result = quopri.encodestring(data)
    assert b'=\n' in result
    assert quopri.decodestring(result) == data

def test_encodestring_roundtrip_s3_13():
    data = b'Hello, World! = test \xe9\xff'
    encoded = quopri.encodestring(data)
    assert quopri.decodestring(encoded) == data

def test_encodestring_control_chars_s3_14():
    result = quopri.encodestring(b'\x00\x01\x02')
    assert result == b'=00=01=02'

def test_encodestring_high_bytes_s3_15():
    result = quopri.encodestring(bytes(range(128, 256)))
    decoded = quopri.decodestring(result)
    assert decoded == bytes(range(128, 256))

# === Segment 4 ===
import quopri
import pytest

def test_decodestring_basic_s4_1():
    assert quopri.decodestring(b'hello=20world') == b'hello world'

def test_decodestring_soft_line_break_s4_2():
    assert quopri.decodestring(b'hello=\nworld') == b'helloworld'

def test_decodestring_hex_escape_s4_3():
    assert quopri.decodestring(b'a=3Db') == b'a=b'

def test_decodestring_plain_text_s4_4():
    assert quopri.decodestring(b'plain text') == b'plain text'

def test_decodestring_empty_s4_5():
    assert quopri.decodestring(b'') == b''

def test_decodestring_header_true_s4_6():
    assert quopri.decodestring(b'hello_world', header=True) == b'hello world'

def test_decodestring_header_false_underscore_s4_7():
    assert quopri.decodestring(b'hello_world') == b'hello_world'

def test_decodestring_header_true_hex_s4_8():
    assert quopri.decodestring(b'a=3Db', header=True) == b'a=b'

def test_decodestring_multiple_escapes_s4_9():
    assert quopri.decodestring(b'=41=42=43') == b'ABC'

def test_decodestring_lowercase_hex_s4_10():
    assert quopri.decodestring(b'=41=42=43') == b'ABC'
    assert quopri.decodestring(b'=61=62=63') == b'abc'

def test_decodestring_trailing_equals_s4_11():
    result = quopri.decodestring(b'abc=')
    assert result == b'abc'

def test_decodestring_invalid_escape_s4_12():
    result = quopri.decodestring(b'abc=ZZ')
    assert result == b'abc=ZZ'

def test_decodestring_roundtrip_s4_13():
    original = b'Hello, World! This is a test with = and _ and \n newlines.'
    encoded = quopri.encodestring(original)
    decoded = quopri.decodestring(encoded)
    assert decoded == original

def test_decodestring_roundtrip_header_s4_14():
    original = b'Hello World'
    encoded = quopri.encodestring(original, header=True)
    decoded = quopri.decodestring(encoded, header=True)
    assert decoded == original

def test_decodestring_binary_data_s4_15():
    original = bytes(range(256))
    encoded = quopri.encodestring(original)
    decoded = quopri.decodestring(encoded)
    assert decoded == original

def test_decodestring_equals_at_end_of_line_s4_16():
    assert quopri.decodestring(b'line1=\nline2') == b'line1line2'

def test_decodestring_crlf_soft_break_s4_17():
    assert quopri.decodestring(b'line1=\r\nline2') == b'line1line2'

def test_decodestring_header_underscore_and_hex_s4_18():
    assert quopri.decodestring(b'a_b=3Dc', header=True) == b'a b=c'

# === Segment 5 ===
import pytest
from quopri import needsquoting, ESCAPE

def test_needsquoting_space_and_tab_s5_1():
    assert needsquoting(b' ', False, False) is False
    assert needsquoting(b' ', True, False) is True
    assert needsquoting(b'\t', False, False) is False
    assert needsquoting(b'\t', True, False) is True
    assert needsquoting(b' ', False, True) is False
    assert needsquoting(b' ', True, True) is True
    assert needsquoting(b'\t', False, True) is False
    assert needsquoting(b'\t', True, True) is True

def test_needsquoting_underscore_s5_2():
    assert needsquoting(b'_', False, False) is False
    assert needsquoting(b'_', True, False) is False
    assert needsquoting(b'_', False, True) is True
    assert needsquoting(b'_', True, True) is True

def test_needsquoting_escape_character_s5_3():
    assert needsquoting(ESCAPE, False, False) is True
    assert needsquoting(ESCAPE, True, False) is True
    assert needsquoting(ESCAPE, False, True) is True
    assert needsquoting(ESCAPE, True, True) is True

def test_needsquoting_printable_ascii_s5_4():
    for i in range(33, 127):
        c = bytes([i])
        if c == b'_' or c == ESCAPE:
            continue
        assert needsquoting(c, False, False) is False
        assert needsquoting(c, True, False) is False
        assert needsquoting(c, False, True) is False
        assert needsquoting(c, True, True) is False

def test_needsquoting_non_printable_s5_5():
    for i in list(range(0, 32)) + list(range(127, 256)):
        c = bytes([i])
        if c in (b' ', b'\t'):
            continue
        assert needsquoting(c, False, False) is True
        assert needsquoting(c, True, False) is True
        assert needsquoting(c, False, True) is True
        assert needsquoting(c, True, True) is True

def test_needsquoting_asserts_bytes_s5_6():
    with pytest.raises(AssertionError):
        needsquoting('a', False, False)
    with pytest.raises(AssertionError):
        needsquoting(65, False, False)

# === Segment 6 ===
import pytest
from quopri import quote, ESCAPE, HEX

def test_quote_returns_bytes_s6_1():
    result = quote(b'A')
    assert isinstance(result, bytes)

def test_quote_length_is_three_s6_2():
    assert len(quote(b'A')) == 3

def test_quote_starts_with_escape_s6_3():
    assert quote(b'A').startswith(ESCAPE)

def test_quote_uppercase_a_s6_4():
    assert quote(b'A') == ESCAPE + b'41'

def test_quote_lowercase_a_s6_5():
    assert quote(b'a') == ESCAPE + b'61'

def test_quote_null_byte_s6_6():
    assert quote(b'\x00') == ESCAPE + b'00'

def test_quote_max_byte_s6_7():
    assert quote(b'\xff') == ESCAPE + b'FF'

def test_quote_space_s6_8():
    assert quote(b' ') == ESCAPE + b'20'

def test_quote_newline_s6_9():
    assert quote(b'\n') == ESCAPE + b'0A'

def test_quote_equals_sign_s6_10():
    assert quote(b'=') == ESCAPE + b'3D'

def test_quote_hex_digits_are_uppercase_s6_11():
    for i in range(256):
        c = bytes((i,))
        result = quote(c)
        hex_part = result[len(ESCAPE):]
        assert hex_part == hex_part.upper()
        assert all((b in HEX for b in hex_part))

def test_quote_all_bytes_roundtrip_s6_12():
    for i in range(256):
        c = bytes((i,))
        result = quote(c)
        assert result == ESCAPE + bytes((HEX[i // 16], HEX[i % 16]))

def test_quote_rejects_str_s6_13():
    with pytest.raises((AssertionError, TypeError)):
        quote('A')

def test_quote_rejects_multibyte_s6_14():
    with pytest.raises(AssertionError):
        quote(b'AB')

def test_quote_rejects_empty_s6_15():
    with pytest.raises(AssertionError):
        quote(b'')

def test_quote_rejects_int_s6_16():
    with pytest.raises((AssertionError, TypeError)):
        quote(65)

# === Segment 7 ===
import pytest
from quopri import ishex

def test_ishex_digits_s7_1():
    for c in b'0123456789':
        assert ishex(bytes([c])) is True

def test_ishex_lowercase_hex_letters_s7_2():
    for c in b'abcdef':
        assert ishex(bytes([c])) is True

def test_ishex_uppercase_hex_letters_s7_3():
    for c in b'ABCDEF':
        assert ishex(bytes([c])) is True

def test_ishex_non_hex_letters_s7_4():
    for c in b'ghijklmnopqrstuvwxyzGHIJKLMNOPQRSTUVWXYZ':
        assert ishex(bytes([c])) is False

def test_ishex_boundary_values_s7_5():
    assert ishex(b'/') is False
    assert ishex(b':') is False
    assert ishex(b'`') is False
    assert ishex(b'g') is False
    assert ishex(b'@') is False
    assert ishex(b'G') is False

def test_ishex_whitespace_and_punctuation_s7_6():
    for c in b' \t\n\r.,;:!?-_=+*/\\|':
        assert ishex(bytes([c])) is False

def test_ishex_high_bytes_s7_7():
    for value in (128, 255, 0):
        assert ishex(bytes([value])) is False

def test_ishex_requires_bytes_s7_8():
    with pytest.raises(AssertionError):
        ishex('a')
    with pytest.raises(AssertionError):
        ishex(97)
    with pytest.raises(AssertionError):
        ishex(bytearray(b'a'))

def test_ishex_multibyte_input_s7_9():
    assert ishex(b'ab') is True
    assert ishex(b'') is False

# === Segment 8 ===
import quopri
from io import BytesIO
from unittest.mock import patch

def test_encode_fallback_write_trailing_space_s8_1():
    """
    Test that encode's fallback write function (line 62) handles a line
    ending in a space by encoding the trailing space as =20.

    The fallback path is only taken when b2a_qp is None, so we patch it.
    """
    with patch.object(quopri, 'b2a_qp', None):
        infp = BytesIO(b'hello \n')
        outfp = BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        assert outfp.getvalue() == b'hello=20\n'

def test_encode_fallback_write_trailing_tab_s8_2():
    """
    Test that encode's fallback write function (line 62) handles a line
    ending in a tab by encoding the trailing tab as =09.
    """
    with patch.object(quopri, 'b2a_qp', None):
        infp = BytesIO(b'hello\t\n')
        outfp = BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        assert outfp.getvalue() == b'hello=09\n'

def test_encode_fallback_write_no_trailing_whitespace_s8_3():
    """
    Sanity check: a line without trailing whitespace should not be
    modified by the trailing-whitespace branch of write.
    """
    with patch.object(quopri, 'b2a_qp', None):
        infp = BytesIO(b'hello\n')
        outfp = BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        assert outfp.getvalue() == b'hello\n'

# === Segment 9 ===
import quopri
from io import BytesIO
import pytest

@pytest.mark.parametrize('ws', [b' ', b'\t', b'\r'])
def test_decode_reaches_trailing_whitespace_strip_s9_1(monkeypatch, ws):
    """
    Force the pure-Python fallback path in quopri.decode (by disabling
    binascii.a2b_qp) and feed a line that ends with '\\n' preceded by a
    whitespace character. This guarantees execution of the target line:

        while n > 0 and line[n-1:n] in b" \\t\\r":

    The trailing whitespace before the newline must be stripped, so the
    decoded output is just the payload plus a single '\\n'.
    """
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    input_data = b'hello' + ws + b'\n'
    infp = BytesIO(input_data)
    outfp = BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'hello\n'

# === Segment 10 ===
import io
import quopri

def test_decode_reaches_line_141_s10_1(monkeypatch):
    """
    Force the fallback implementation of quopri.decode (by disabling a2b_qp)
    and feed it a line that ends with a lone '=' escape character.

    This drives execution to line 141:
        elif i+1 == n and not partial:

    Because the '=' is the last character before the newline, the code sets
    partial = 1 and breaks out of the inner loop.  Since there is no following
    line, the partial data is never flushed, so the output must be empty.
    """
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    infp = io.BytesIO(b'=\n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b''

# === Segment 11 ===
import quopri
from io import BytesIO
from unittest.mock import patch

def test_encode_reaches_write_prevline_s11_1():
    """
    Test that quopri.encode reaches line 88: write(prevline).

    Line 88 is only reachable when:
      1. b2a_qp is None (so the C fast-path at line 53-57 is skipped and the
         pure-Python fallback implementation is used).
      2. The input contains at least two lines, so that on the second
         iteration of the `while line := input.readline():` loop, `prevline`
         is no longer None and the `if prevline is not None:` guard at line 87
         evaluates to True.

    We patch quopri.b2a_qp to None to force the fallback path, feed two
    lines of input, and assert the output contains both lines in order.
    """
    with patch.object(quopri, 'b2a_qp', None):
        input_data = b'line one\nline two\n'
        infp = BytesIO(input_data)
        outfp = BytesIO()
        quopri.encode(infp, outfp, quotetabs=False, header=False)
        result = outfp.getvalue()
        assert result == b'line one\nline two\n'

# === Segment 12 ===
import quopri

def test_encodestring_fallback_path_reaches_line_108_s12_1():
    """Force the pure-Python fallback path in encodestring by setting b2a_qp to None."""
    original_b2a_qp = quopri.b2a_qp
    try:
        quopri.b2a_qp = None
        result = quopri.encodestring(b'hello world')
        assert result == b'hello world'
        assert isinstance(result, bytes)
        result2 = quopri.encodestring(b'hello=world')
        assert result2 == b'hello=3Dworld'
        original = b'some text with = and \t tab'
        encoded = quopri.encodestring(original)
        assert quopri.decodestring(encoded) == original
    finally:
        quopri.b2a_qp = original_b2a_qp

# === Segment 13 ===
import quopri
from io import BytesIO

def test_decode_double_escape_s13_1(monkeypatch):
    """Test that decode handles '==' (escaped equals) correctly.

    This test forces the manual decoding path (by setting a2b_qp to None)
    and verifies that line 144 is executed when encountering '=='.
    """
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    input_data = b'=3D==\n'
    infp = BytesIO(input_data)
    outfp = BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'==\n'

def test_decode_double_escape_simple_s13_2(monkeypatch):
    """Simplest case: '==' alone on a line decodes to '='."""
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    infp = BytesIO(b'==\n')
    outfp = BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'=\n'

# === Segment 14 ===
import quopri
from io import BytesIO
from unittest.mock import patch

def test_encode_fallback_write_dot_s14_1():
    """
    Test that encode's fallback write function (line 65) handles a line
    consisting of a single period by encoding it as =2E.

    The fallback path is only taken when b2a_qp is None, so we patch it.
    Line 65 is the body of the `elif s == b'.':` branch, so we need the
    write() function to be called with s == b'.'. This happens when the
    input contains a line that is exactly b'.' (after stripping the
    trailing newline).
    """
    with patch.object(quopri, 'b2a_qp', None):
        infp = BytesIO(b'.\n')
        outfp = BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        assert outfp.getvalue() == b'=2E\n'

# === Segment 15 ===
import quopri
from io import BytesIO
from unittest.mock import patch

def test_encode_header_space_becomes_underscore_s15_1():
    """
    Test that encode's fallback write function replaces spaces with
    underscores when header=True (line 83: outline.append(b'_')).

    The fallback path is only taken when b2a_qp is None, so we patch it.
    With header=True, a space character ' ' should be encoded as '_'.
    """
    with patch.object(quopri, 'b2a_qp', None):
        infp = BytesIO(b'hello world\n')
        outfp = BytesIO()
        quopri.encode(infp, outfp, quotetabs=False, header=True)
        assert outfp.getvalue() == b'hello_world\n'

# === Segment 16 ===
import quopri
from io import BytesIO
from unittest.mock import patch

def test_encode_fallback_write_long_line_s16_1():
    """
    Test that encode's fallback write function executes the soft line break
    branch (line 95) when a line exceeds MAXLINESIZE (76 bytes).

    The fallback path is only taken when b2a_qp is None, so we patch it.
    A line of 80 'a' characters exceeds MAXLINESIZE, forcing the while loop
    at line 92 to execute line 95, which writes the first 75 characters
    followed by a soft line break '=
'.
    """
    with patch.object(quopri, 'b2a_qp', None):
        infp = BytesIO(b'a' * 80 + b'\n')
        outfp = BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        expected = b'a' * 75 + b'=\n' + b'a' * 5 + b'\n'
        assert outfp.getvalue() == expected

# === Segment 17 ===
import quopri
from io import BytesIO
import pytest

def test_decode_reaches_partial_flag_s17_1(monkeypatch):
    """
    Force the pure-Python fallback path in quopri.decode (by disabling
    binascii.a2b_qp) and feed a line that does NOT end with '\\n'.
    This makes the condition on line 128 false, so the else branch on
    line 133 is taken and the target line 134 (`partial = 1`) executes.
    """
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    input_data = b'hello'
    infp = BytesIO(input_data)
    outfp = BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'hello'

# === Segment 18 ===
import quopri
from io import BytesIO
import pytest

def test_decode_header_underscore_reaches_line_138_s18_1(monkeypatch):
    """
    Execute line 138 in quopri.decode:

        new = new + b' '; i = i+1

    This line is only reached when:
      * the pure-Python fallback path is taken (a2b_qp is None), and
      * the current character is b'_' AND header is True.

    The closest existing test case never reaches line 138 because it
    calls decode() with the default header=False and its input contains
    no underscore characters.  Here we pass header=True and feed a line
    containing an underscore so the target branch is taken.
    """
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    input_data = b'a_b\n'
    infp = BytesIO(input_data)
    outfp = BytesIO()
    quopri.decode(infp, outfp, header=True)
    assert outfp.getvalue() == b'a b\n'

# === Segment 19 ===
import quopri
from io import BytesIO

def test_decode_bad_escape_s19_1(monkeypatch):
    """Test that decode handles a bad escape sequence (line 148).

    A '=' followed by a non-hex, non-'=' character is a bad escape
    sequence. The '=' should be left in place (line 148 executes).
    """
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    input_data = b'=Z\n'
    infp = BytesIO(input_data)
    outfp = BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'=Z\n'

# === Segment 20 ===
import quopri

def test_decodestring_fallback_path_s20_1(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    result = quopri.decodestring(b'Hello=20World=21')
    assert result == b'Hello World!'
