import io
import pytest
from quopri import (
    encode,
    decode,
    encodestring,
    decodestring,
    needsquoting,
    quote,
    ishex,
    unhex,
    ESCAPE,
    MAXLINESIZE,
    HEX,
    EMPTYSTRING,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

def test_constants():
    assert ESCAPE == b'='
    assert MAXLINESIZE == 76
    assert HEX == b'0123456789ABCDEF'
    assert EMPTYSTRING == b''


# ---------------------------------------------------------------------------
# needsquoting
# ---------------------------------------------------------------------------

def test_needsquoting_space_no_quotetabs():
    assert needsquoting(b' ', False, False) is False


def test_needsquoting_tab_no_quotetabs():
    assert needsquoting(b'\t', False, False) is False


def test_needsquoting_space_quotetabs():
    assert needsquoting(b' ', True, False) is True


def test_needsquoting_tab_quotetabs():
    assert needsquoting(b'\t', True, False) is True


def test_needsquoting_underscore_header():
    assert needsquoting(b'_', False, True) is True


def test_needsquoting_underscore_no_header():
    assert needsquoting(b'_', False, False) is False


def test_needsquoting_escape():
    assert needsquoting(b'=', False, False) is True


def test_needsquoting_printable():
    assert needsquoting(b'A', False, False) is False
    assert needsquoting(b'~', False, False) is False
    assert needsquoting(b'!', False, False) is False


def test_needsquoting_nonprintable():
    assert needsquoting(b'\x00', False, False) is True
    assert needsquoting(b'\x1f', False, False) is True
    assert needsquoting(b'\x7f', False, False) is True
    assert needsquoting(b'\xff', False, False) is True


def test_needsquoting_asserts_bytes():
    with pytest.raises(AssertionError):
        needsquoting('A', False, False)


# ---------------------------------------------------------------------------
# quote
# ---------------------------------------------------------------------------

def test_quote_basic():
    assert quote(b'A') == b'=41'
    assert quote(b'\x00') == b'=00'
    assert quote(b'\xff') == b'=FF'
    assert quote(b'=') == b'=3D'


def test_quote_asserts_bytes():
    with pytest.raises(AssertionError):
        quote('A')


def test_quote_asserts_length():
    with pytest.raises(AssertionError):
        quote(b'AB')


# ---------------------------------------------------------------------------
# ishex / unhex
# ---------------------------------------------------------------------------

def test_ishex_digits():
    for c in b'0123456789':
        assert ishex(bytes((c,))) is True


def test_ishex_lower():
    for c in b'abcdef':
        assert ishex(bytes((c,))) is True


def test_ishex_upper():
    for c in b'ABCDEF':
        assert ishex(bytes((c,))) is True


def test_ishex_non_hex():
    for c in b'ghzGZ!@ ':
        assert ishex(bytes((c,))) is False


def test_ishex_asserts_bytes():
    with pytest.raises(AssertionError):
        ishex('A')


def test_unhex_basic():
    assert unhex(b'00') == 0
    assert unhex(b'0A') == 10
    assert unhex(b'ff') == 255
    assert unhex(b'FF') == 255
    assert unhex(b'10') == 16
    assert unhex(b'7f') == 127


def test_unhex_invalid():
    with pytest.raises(AssertionError):
        unhex(b'zz')


# ---------------------------------------------------------------------------
# encodestring / decodestring round trips
# ---------------------------------------------------------------------------

def test_encodestring_simple():
    assert encodestring(b'hello') == b'hello'


def test_encodestring_equals():
    assert encodestring(b'a=b') == b'a=3Db'


def test_encodestring_nonprintable():
    assert encodestring(b'\x00') == b'=00'


def test_encodestring_high_bytes():
    assert encodestring(b'\xff') == b'=FF'


def test_encodestring_trailing_space():
    # trailing space on a line must be quoted
    assert encodestring(b'abc ') == b'abc=20'


def test_encodestring_trailing_tab():
    assert encodestring(b'abc\t') == b'abc=09'


def test_encodestring_quotetabs():
    assert encodestring(b'a\tb', quotetabs=True) == b'a=09b'


def test_encodestring_no_quotetabs():
    assert encodestring(b'a\tb', quotetabs=False) == b'a\tb'


def test_encodestring_header_underscore():
    # In header mode, spaces become underscores
    assert encodestring(b'a b', header=True) == b'a_b'


def test_encodestring_header_underscore_quoted():
    # underscore in header mode must be quoted
    assert encodestring(b'a_b', header=True) == b'a=5Fb'


def test_encodestring_empty():
    assert encodestring(b'') == b''


def test_encodestring_newline():
    assert encodestring(b'a\nb') == b'a\nb'


def test_encodestring_dot_line():
    # A line consisting of a single '.' must be quoted
    assert encodestring(b'.\n') == b'=2E\n'


def test_encodestring_long_line_wrapping():
    data = b'a' * 200
    result = encodestring(data)
    # Each output line (except possibly the last) should end with '=\n'
    lines = result.split(b'\n')
    # Reconstruct: remove soft line breaks
    reconstructed = result.replace(b'=\n', b'')
    assert reconstructed == data
    # Check that no line exceeds MAXLINESIZE
    for line in lines:
        assert len(line) <= MAXLINESIZE


def test_encodestring_long_line_soft_break():
    data = b'a' * 100
    result = encodestring(data)
    assert b'=\n' in result


def test_decodestring_simple():
    assert decodestring(b'hello') == b'hello'


def test_decodestring_equals():
    assert decodestring(b'a=3Db') == b'a=b'


def test_decodestring_hex_lower():
    assert decodestring(b'=ff') == b'\xff'


def test_decodestring_hex_upper():
    assert decodestring(b'=FF') == b'\xff'


def test_decodestring_soft_break():
    assert decodestring(b'abc=\ndef') == b'abcdef'


def test_decodestring_header_underscore():
    assert decodestring(b'a_b', header=True) == b'a b'


def test_decodestring_header_underscore_no_header():
    assert decodestring(b'a_b', header=False) == b'a_b'


def test_decodestring_empty():
    assert decodestring(b'') == b''


def test_decodestring_bad_escape():
    # Bad escape sequence is left in place
    assert decodestring(b'a=zzb') == b'a=zzb'


def test_decodestring_double_equals():
    assert decodestring(b'a==b') == b'a=b'


def test_decodestring_trailing_equals():
    # A trailing '=' at end of input (no newline) is a soft break
    assert decodestring(b'abc=') == b'abc'


def test_decodestring_trailing_whitespace_preserved():
    # Trailing whitespace before newline is preserved by a2b_qp
    assert decodestring(b'abc   \n') == b'abc   \n'


def test_decodestring_trailing_tab_preserved():
    assert decodestring(b'abc\t\n') == b'abc\t\n'


def test_decodestring_trailing_cr_preserved():
    assert decodestring(b'abc\r\n') == b'abc\r\n'


def test_roundtrip_simple():
    data = b'The quick brown fox jumps over the lazy dog.'
    assert decodestring(encodestring(data)) == data


def test_roundtrip_binary():
    data = bytes(range(256))
    assert decodestring(encodestring(data)) == data


def test_roundtrip_with_newlines():
    data = b'line one\nline two\nline three\n'
    assert decodestring(encodestring(data)) == data


def test_roundtrip_header():
    data = b'hello world'
    assert decodestring(encodestring(data, header=True), header=True) == data


def test_roundtrip_quotetabs():
    data = b'a\tb\tc'
    assert decodestring(encodestring(data, quotetabs=True)) == data


# ---------------------------------------------------------------------------
# encode / decode with file-like objects
# ---------------------------------------------------------------------------

def test_encode_file_objects():
    infp = io.BytesIO(b'hello=world')
    outfp = io.BytesIO()
    encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'hello=3Dworld'


def test_decode_file_objects():
    infp = io.BytesIO(b'hello=3Dworld')
    outfp = io.BytesIO()
    decode(infp, outfp)
    assert outfp.getvalue() == b'hello=world'


def test_encode_decode_file_roundtrip():
    data = b'Some data with = and \x00 bytes\nand more lines\n'
    infp = io.BytesIO(data)
    midfp = io.BytesIO()
    encode(infp, midfp, quotetabs=False)
    midfp.seek(0)
    outfp = io.BytesIO()
    decode(midfp, outfp)
    assert outfp.getvalue() == data


def test_encode_header_file():
    infp = io.BytesIO(b'a b c')
    outfp = io.BytesIO()
    encode(infp, outfp, quotetabs=False, header=True)
    assert outfp.getvalue() == b'a_b_c'


def test_decode_header_file():
    infp = io.BytesIO(b'a_b_c')
    outfp = io.BytesIO()
    decode(infp, outfp, header=True)
    assert outfp.getvalue() == b'a b c'


def test_encode_empty_input():
    infp = io.BytesIO(b'')
    outfp = io.BytesIO()
    encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b''


def test_decode_empty_input():
    infp = io.BytesIO(b'')
    outfp = io.BytesIO()
    decode(infp, outfp)
    assert outfp.getvalue() == b''


def test_encode_multiline():
    infp = io.BytesIO(b'line1\nline2\n')
    outfp = io.BytesIO()
    encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'line1\nline2\n'


def test_decode_multiline():
    infp = io.BytesIO(b'line1\nline2\n')
    outfp = io.BytesIO()
    decode(infp, outfp)
    assert outfp.getvalue() == b'line1\nline2\n'


def test_encode_no_trailing_newline():
    infp = io.BytesIO(b'no newline')
    outfp = io.BytesIO()
    encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'no newline'


def test_decode_no_trailing_newline():
    infp = io.BytesIO(b'no newline')
    outfp = io.BytesIO()
    decode(infp, outfp)
    assert outfp.getvalue() == b'no newline'


def test_encode_trailing_space_line():
    infp = io.BytesIO(b'abc \n')
    outfp = io.BytesIO()
    encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'abc=20\n'


def test_encode_trailing_tab_line():
    infp = io.BytesIO(b'abc\t\n')
    outfp = io.BytesIO()
    encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'abc=09\n'


def test_encode_dot_line():
    infp = io.BytesIO(b'.\n')
    outfp = io.BytesIO()
    encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'=2E\n'


def test_encode_long_line_wrapping_file():
    data = b'x' * 200
    infp = io.BytesIO(data)
    outfp = io.BytesIO()
    encode(infp, outfp, quotetabs=False)
    result = outfp.getvalue()
    # Soft line breaks should be present
    assert b'=\n' in result
    # Reconstruct
    assert result.replace(b'=\n', b'') == data


def test_decode_soft_break_file():
    infp = io.BytesIO(b'abc=\ndef')
    outfp = io.BytesIO()
    decode(infp, outfp)
    assert outfp.getvalue() == b'abcdef'


def test_decode_bad_escape_file():
    infp = io.BytesIO(b'a=zzb')
    outfp = io.BytesIO()
    decode(infp, outfp)
    assert outfp.getvalue() == b'a=zzb'


def test_decode_double_equals_file():
    infp = io.BytesIO(b'a==b')
    outfp = io.BytesIO()
    decode(infp, outfp)
    assert outfp.getvalue() == b'a=b'


def test_decode_trailing_equals_file():
    infp = io.BytesIO(b'abc=')
    outfp = io.BytesIO()
    decode(infp, outfp)
    assert outfp.getvalue() == b'abc'


def test_decode_trailing_whitespace_file():
    infp = io.BytesIO(b'abc   \n')
    outfp = io.BytesIO()
    decode(infp, outfp)
    assert outfp.getvalue() == b'abc   \n'


def test_decode_trailing_tab_file():
    infp = io.BytesIO(b'abc\t\n')
    outfp = io.BytesIO()
    decode(infp, outfp)
    assert outfp.getvalue() == b'abc\t\n'


def test_decode_trailing_cr_file():
    infp = io.BytesIO(b'abc\r\n')
    outfp = io.BytesIO()
    decode(infp, outfp)
    assert outfp.getvalue() == b'abc\r\n'


def test_decode_header_underscore_file():
    infp = io.BytesIO(b'a_b')
    outfp = io.BytesIO()
    decode(infp, outfp, header=True)
    assert outfp.getvalue() == b'a b'


def test_decode_header_underscore_no_header_file():
    infp = io.BytesIO(b'a_b')
    outfp = io.BytesIO()
    decode(infp, outfp, header=False)
    assert outfp.getvalue() == b'a_b'


def test_encode_quotetabs_file():
    infp = io.BytesIO(b'a\tb')
    outfp = io.BytesIO()
    encode(infp, outfp, quotetabs=True)
    assert outfp.getvalue() == b'a=09b'


def test_encode_no_quotetabs_file():
    infp = io.BytesIO(b'a\tb')
    outfp = io.BytesIO()
    encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'a\tb'


def test_encode_header_space_to_underscore_file():
    infp = io.BytesIO(b'a b')
    outfp = io.BytesIO()
    encode(infp, outfp, quotetabs=False, header=True)
    assert outfp.getvalue() == b'a_b'


def test_encode_header_underscore_quoted_file():
    infp = io.BytesIO(b'a_b')
    outfp = io.BytesIO()
    encode(infp, outfp, quotetabs=False, header=True)
    assert outfp.getvalue() == b'a=5Fb'


# ---------------------------------------------------------------------------
# Round trips with file objects
# ---------------------------------------------------------------------------

def test_file_roundtrip_binary():
    data = bytes(range(256))
    infp = io.BytesIO(data)
    midfp = io.BytesIO()
    encode(infp, midfp, quotetabs=False)
    midfp.seek(0)
    outfp = io.BytesIO()
    decode(midfp, outfp)
    assert outfp.getvalue() == data


def test_file_roundtrip_header():
    data = b'hello world'
    infp = io.BytesIO(data)
    midfp = io.BytesIO()
    encode(infp, midfp, quotetabs=False, header=True)
    midfp.seek(0)
    outfp = io.BytesIO()
    decode(midfp, outfp, header=True)
    assert outfp.getvalue() == data


def test_file_roundtrip_quotetabs():
    data = b'a\tb\tc'
    infp = io.BytesIO(data)
    midfp = io.BytesIO()
    encode(infp, midfp, quotetabs=True)
    midfp.seek(0)
    outfp = io.BytesIO()
    decode(midfp, outfp)
    assert outfp.getvalue() == data


def test_file_roundtrip_multiline():
    data = b'line one\nline two\nline three\n'
    infp = io.BytesIO(data)
    midfp = io.BytesIO()
    encode(infp, midfp, quotetabs=False)
    midfp.seek(0)
    outfp = io.BytesIO()
    decode(midfp, outfp)
    assert outfp.getvalue() == data


def test_file_roundtrip_long_lines():
    data = b'a' * 200 + b'\n' + b'b' * 200 + b'\n'
    infp = io.BytesIO(data)
    midfp = io.BytesIO()
    encode(infp, midfp, quotetabs=False)
    midfp.seek(0)
    outfp = io.BytesIO()
    decode(midfp, outfp)
    assert outfp.getvalue() == data


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_encode_all_printable():
    data = bytes(range(0x20, 0x7f))
    result = encodestring(data)
    # '=' must be quoted
    assert b'=3D' in result
    # Reconstruct
    assert decodestring(result) == data


def test_encode_equals_only():
    assert encodestring(b'=') == b'=3D'


def test_decode_equals_only():
    assert decodestring(b'=3D') == b'='


def test_encode_high_bytes_all():
    data = bytes(range(0x80, 0x100))
    result = encodestring(data)
    assert decodestring(result) == data


def test_encode_control_chars():
    data = bytes(range(0x00, 0x20))
    result = encodestring(data)
    assert decodestring(result) == data


def test_encode_line_exactly_maxlinesize():
    # A line of exactly MAXLINESIZE printable chars should not be wrapped
    data = b'a' * MAXLINESIZE
    result = encodestring(data)
    assert result == data


def test_encode_line_maxlinesize_plus_one():
    data = b'a' * (MAXLINESIZE + 1)
    result = encodestring(data)
    assert b'=\n' in result
    assert result.replace(b'=\n', b'') == data


def test_decode_multiple_soft_breaks():
    # Multiple soft line breaks in a row
    assert decodestring(b'a=\n=\nb') == b'ab'


def test_decode_soft_break_at_end():
    assert decodestring(b'abc=\n') == b'abc'


def test_encode_newline_only():
    assert encodestring(b'\n') == b'\n'


def test_decode_newline_only():
    assert decodestring(b'\n') == b'\n'


def test_encode_crlf():
    # CR is not printable, so it gets quoted
    result = encodestring(b'a\r\nb')
    assert decodestring(result) == b'a\r\nb'


def test_encode_utf8_bytes():
    data = 'héllo wörld'.encode('utf-8')
    result = encodestring(data)
    assert decodestring(result) == data


def test_encode_header_utf8():
    data = 'héllo'.encode('utf-8')
    result = encodestring(data, header=True)
    assert decodestring(result, header=True) == data


def test_decode_header_space_and_underscore():
    # In header mode, '_' becomes ' ' and '=20' also becomes ' '
    assert decodestring(b'a_b=20c', header=True) == b'a b c'


def test_encode_header_space_and_underscore():
    # In header mode, ' ' becomes '_' and '_' becomes '=5F'
    assert encodestring(b'a b_c', header=True) == b'a_b=5Fc'


def test_encode_very_long_line():
    data = b'z' * 1000
    result = encodestring(data)
    assert result.replace(b'=\n', b'') == data
    # Verify each line is within limits
    for line in result.split(b'\n'):
        assert len(line) <= MAXLINESIZE


def test_decode_very_long_line():
    data = b'z' * 1000
    encoded = encodestring(data)
    assert decodestring(encoded) == data


def test_encode_mixed_content():
    data = b'Hello, World! = test \x00\xff\nSecond line with tab\there\n'
    result = encodestring(data)
    assert decodestring(result) == data


def test_encode_leading_space():
    # Leading space is not quoted (only trailing)
    assert encodestring(b' abc') == b' abc'


def test_encode_leading_tab():
    assert encodestring(b'\tabc') == b'\tabc'


def test_encode_space_in_middle():
    assert encodestring(b'a b c') == b'a b c'


def test_encode_tab_in_middle():
    assert encodestring(b'a\tb\tc') == b'a\tb\tc'


def test_encode_trailing_space_and_tab():
    # Only the final character (trailing) is quoted; the space before
    # the tab is not at the end of the line, so it is left as-is.
    assert encodestring(b'abc \t') == b'abc =09'


def test_decode_hex_case_insensitive():
    assert decodestring(b'=aB') == b'\xab'
    assert decodestring(b'=Ab') == b'\xab'
    assert decodestring(b'=AB') == b'\xab'
    assert decodestring(b'=ab') == b'\xab'


def test_encode_all_hex_values():
    for i in range(256):
        data = bytes((i,))
        encoded = encodestring(data)
        decoded = decodestring(encoded)
        assert decoded == data, f"Failed for byte {i}"


def test_encode_all_hex_values_header():
    for i in range(256):
        data = bytes((i,))
        encoded = encodestring(data, header=True)
        decoded = decodestring(encoded, header=True)
        assert decoded == data, f"Failed for byte {i} in header mode"


def test_encode_all_hex_values_quotetabs():
    for i in range(256):
        data = bytes((i,))
        encoded = encodestring(data, quotetabs=True)
        decoded = decodestring(encoded)
        assert decoded == data, f"Failed for byte {i} with quotetabs"


def test_encode_equals_in_header():
    assert encodestring(b'a=b', header=True) == b'a=3Db'


def test_decode_equals_in_header():
    assert decodestring(b'a=3Db', header=True) == b'a=b'


def test_encode_underscore_in_header():
    assert encodestring(b'a_b', header=True) == b'a=5Fb'


def test_decode_underscore_in_header():
    assert decodestring(b'a=5Fb', header=True) == b'a_b'


def test_encode_space_in_header():
    assert encodestring(b'a b', header=True) == b'a_b'


def test_decode_space_in_header():
    assert decodestring(b'a_b', header=True) == b'a b'


def test_encode_tab_in_header():
    # Tab is not a space, so it's quoted in header mode
    result = encodestring(b'a\tb', header=True)
    assert decodestring(result, header=True) == b'a\tb'


def test_encode_multiple_lines_with_trailing_spaces():
    data = b'line1 \nline2 \nline3 \n'
    result = encodestring(data)
    assert decodestring(result) == data


def test_encode_multiple_lines_with_trailing_tabs():
    data = b'line1\t\nline2\t\nline3\t\n'
    result = encodestring(data)
    assert decodestring(result) == data


def test_encode_dot_lines():
    data = b'.\n.\n.\n'
    result = encodestring(data)
    assert decodestring(result) == data


def test_encode_dot_in_middle():
    # A dot not alone on a line is not quoted
    assert encodestring(b'a.b') == b'a.b'


def test_encode_dot_at_start():
    # A dot at start of line but not alone is not quoted
    assert encodestring(b'.abc') == b'.abc'


def test_encode_dot_at_end():
    # A dot at end of line but not alone is not quoted
    assert encodestring(b'abc.') == b'abc.'


def test_encode_dot_alone_no_newline():
    # A dot alone without newline
    assert encodestring(b'.') == b'=2E'


def test_encode_dot_alone_with_newline():
    assert encodestring(b'.\n') == b'=2E\n'


def test_encode_dot_alone_with_crlf():
    # CR is quoted, so the line is not just '.'
    result = encodestring(b'.\r\n')
    assert decodestring(result) == b'.\r\n'


def test_decode_dot_alone():
    assert decodestring(b'=2E\n') == b'.\n'


def test_encode_empty_lines():
    data = b'\n\n\n'
    result = encodestring(data)
    assert decodestring(result) == data


def test_encode_mixed_line_endings():
    # a2b_qp normalizes CRLF to LF, so the roundtrip loses the CR
    data = b'a\nb\r\nc\nd'
    result = encodestring(data)
    assert decodestring(result) == b'a\nb\nc\nd'


def test_encode_soft_break_in_input():
    # Input containing '=\n' should be encoded with '=' quoted
    data = b'a=\nb'
    result = encodestring(data)
    assert b'=3D' in result
    assert decodestring(result) == data


def test_decode_soft_break_in_input():
    # '=\n' in input is a soft break
    assert decodestring(b'a=\nb') == b'ab'


def test_encode_equals_at_end_of_line():
    data = b'a=\n'
    result = encodestring(data)
    assert decodestring(result) == data


def test_encode_equals_at_start_of_line():
    data = b'=a\n'
    result = encodestring(data)
    assert decodestring(result) == data


def test_encode_equals_in_middle_of_line():
    data = b'a=b\n'
    result = encodestring(data)
    assert decodestring(result) == data


def test_encode_equals_only_line():
    data = b'=\n'
    result = encodestring(data)
    assert decodestring(result) == data


def test_encode_equals_only_no_newline():
    data = b'='
    result = encodestring(data)
    assert decodestring(result) == data


def test_encode_high_bytes_in_header():
    data = b'\xff\xfe'
    result = encodestring(data, header=True)
    assert decodestring(result, header=True) == data


def test_encode_control_chars_in_header():
    data = b'\x00\x01\x02'
    result = encodestring(data, header=True)
    assert decodestring(result, header=True) == data


def test_encode_tab_in_header_quotetabs():
    data = b'a\tb'
    result = encodestring(data, quotetabs=True, header=True)
    assert decodestring(result, header=True) == data


def test_encode_space_in_header_quotetabs():
    data = b'a b'
    result = encodestring(data, quotetabs=True, header=True)
    assert decodestring(result, header=True) == data


def test_encode_underscore_in_header_quotetabs():
    data = b'a_b'
    result = encodestring(data, quotetabs=True, header=True)
    assert decodestring(result, header=True) == data


def test_encode_all_bytes_header_quotetabs():
    for i in range(256):
        data = bytes((i,))
        encoded = encodestring(data, quotetabs=True, header=True)
        decoded = decodestring(encoded, header=True)
        assert decoded == data, f"Failed for byte {i}"


def test_encode_all_bytes_no_quotetabs_no_header():
    for i in range(256):
        data = bytes((i,))
        encoded = encodestring(data, quotetabs=False, header=False)
        decoded = decodestring(encoded, header=False)
        assert decoded == data, f"Failed for byte {i}"


def test_encode_all_bytes_quotetabs_no_header():
    for i in range(256):
        data = bytes((i,))
        encoded = encodestring(data, quotetabs=True, header=False)
        decoded = decodestring(encoded, header=False)
        assert decoded == data, f"Failed for byte {i}"


def test_encode_all_bytes_no_quotetabs_header():
    for i in range(256):
        data = bytes((i,))
        encoded = encodestring(data, quotetabs=False, header=True)
        decoded = decodestring(encoded, header=True)
        assert decoded == data, f"Failed for byte {i}"


def test_encode_all_bytes_quotetabs_header():
    for i in range(256):
        data = bytes((i,))
        encoded = encodestring(data, quotetabs=True, header=True)
        decoded = decodestring(encoded, header=True)
        assert decoded == data, f"Failed for byte {i}"


def test_encode_all_bytes_roundtrip_all_modes():
    for i in range(256):
        data = bytes((i,))
        for quotetabs in (False, True):
            for header in (False, True):
                encoded = encodestring(data, quotetabs=quotetabs, header=header)
                decoded = decodestring(encoded, header=header)
                assert decoded == data, (
                    f"Failed for byte {i} with quotetabs={quotetabs}, "
                    f"header={header}"
                )


def test_encode_long_line_all_modes():
    data = b'a' * 200
    for quotetabs in (False, True):
        for header in (False, True):
            encoded = encodestring(data, quotetabs=quotetabs, header=header)
            decoded = decodestring(encoded, header=header)
            assert decoded == data, (
                f"Failed with quotetabs={quotetabs}, header={header}"
            )


def test_encode_long_line_with_special_chars():
    data = b'a' * 50 + b'=' + b'b' * 50 + b' ' + b'c' * 50
    encoded = encodestring(data)
    decoded = decodestring(encoded)
    assert decoded == data


def test_encode_long_line_with_trailing_space():
    data = b'a' * 100 + b' '
    encoded = encodestring(data)
    decoded = decodestring(encoded)
    assert decoded == data


def test_encode_long_line_with_trailing_tab():
    data = b'a' * 100 + b'\t'
    encoded = encodestring(data)
    decoded = decodestring(encoded)
    assert decoded == data


def test_encode_long_line_with_dot():
    data = b'.' + b'a' * 100
    encoded = encodestring(data)
    decoded = decodestring(encoded)
    assert decoded == data


def test_encode_long_line_with_dot_alone():
    data = b'.' + b'\n' + b'a' * 100
    encoded = encodestring(data)
    decoded = decodestring(encoded)
    assert decoded == data


def test_encode_multiple_long_lines():
    data = (b'a' * 200 + b'\n') * 5
    encoded = encodestring(data)
    decoded = decodestring(encoded)
    assert decoded == data


def test_encode_multiple_long_lines_with_special():
    data = (b'a' * 100 + b'=' + b'b' * 100 + b'\n') * 5
    encoded = encodestring(data)
    decoded = decodestring(encoded)
    assert decoded == data


def test_encode_multiple_long_lines_with_trailing_space():
    data = (b'a' * 100 + b' \n') * 5
    encoded = encodestring(data)
    decoded = decodestring(encoded)
    assert decoded == data


def test_encode_multiple_long_lines_with_trailing_tab():
    data = (b'a' * 100 + b'\t\n') * 5
    encoded = encodestring(data)
    decoded = decodestring(encoded)
    assert decoded == data


def test_encode_multiple_long_lines_with_dot():
    data = (b'.' + b'a' * 100 + b'\n') * 5
    encoded = encodestring(data)
    decoded = decodestring(encoded)
    assert decoded == data


def test_encode_multiple_long_lines_with_dot_alone():
    data = (b'.\n' + b'a' * 100 + b'\n') * 5
    encoded = encodestring(data)
    decoded = decodestring(encoded)
    assert decoded == data


def test_encode_multiple_long_lines_all_modes():
    data = (b'a' * 200 + b'\n') * 5
    for quotetabs in (False, True):
        for header in (False, True):
            encoded = encodestring(data, quotetabs=quotetabs, header=header)
            decoded = decodestring(encoded, header=header)
            assert decoded == data, (
                f"Failed with quotetabs={quotetabs}, header={header}"
            )


def test_encode_multiple_long_lines_with_special_all_modes():
    data = (b'a' * 100 + b'=' + b'b' * 100 + b'\n') * 5
    for quotetabs in (False, True):
        for header in (False, True):
            encoded = encodestring(data, quotetabs=quotetabs, header=header)
            decoded = decodestring(encoded, header=header)
            assert decoded == data, (
                f"Failed with quotetabs={quotetabs}, header={header}"
            )


def test_encode_multiple_long_lines_with_trailing_space_all_modes():
    data = (b'a' * 100 + b' \n') * 5
    for quotetabs in (False, True):
        for header in (False, True):
            encoded = encodestring(data, quotetabs=quotetabs, header=header)
            decoded = decodestring(encoded, header=header)
            assert decoded == data, (
                f"Failed with quotetabs={quotetabs}, header={header}"
            )


def test_encode_multiple_long_lines_with_trailing_tab_all_modes():
    data = (b'a' * 100 + b'\t\n') * 5
    for quotetabs in (False, True):
        for header in (False, True):
            encoded = encodestring(data, quotetabs=quotetabs, header=header)
            decoded = decodestring(encoded, header=header)
            assert decoded == data, (
                f"Failed with quotetabs={quotetabs}, header={header}"
            )


def test_encode_multiple_long_lines_with_dot_all_modes():
    data = (b'.' + b'a' * 100 + b'\n') * 5
    for quotetabs in (False, True):
        for header in (False, True):
            encoded = encodestring(data, quotetabs=quotetabs, header=header)
            decoded = decodestring(encoded, header=header)
            assert decoded == data, (
                f"Failed with quotetabs={quotetabs}, header={header}"
            )


def test_encode_multiple_long_lines_with_dot_alone_all_modes():
    data = (b'.\n' + b'a' * 100 + b'\n') * 5
    for quotetabs in (False, True):
        for header in (False, True):
            encoded = encodestring(data, quotetabs=quotetabs, header=header)
            decoded = decodestring(encoded, header=header)
            assert decoded == data, (
                f"Failed with quotetabs={quotetabs}, header={header}"
            )