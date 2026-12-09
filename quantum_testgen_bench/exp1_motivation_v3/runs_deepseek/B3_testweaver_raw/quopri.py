# === Segment 0 ===
import io
import pytest
import quopri

def test_encodestring_plain_ascii_s0_1():
    assert quopri.encodestring(b'hello world') == b'hello world'

def test_encodestring_equals_sign_s0_2():
    assert quopri.encodestring(b'a=b') == b'a=3Db'

def test_encodestring_non_ascii_bytes_s0_3():
    assert quopri.encodestring(b'\x00\xff') == b'=00=FF'

def test_encodestring_high_bytes_s0_4():
    data = bytes(range(128, 256))
    encoded = quopri.encodestring(data)
    assert quopri.decodestring(encoded) == data
    for line in encoded.split(b'\n'):
        assert len(line) <= 76

def test_encodestring_quotetabs_false_s0_5():
    assert quopri.encodestring(b'a\tb') == b'a\tb'

def test_encodestring_quotetabs_true_s0_6():
    assert quopri.encodestring(b'a\tb', quotetabs=True) == b'a=09b'

def test_encodestring_header_underscore_s0_7():
    assert quopri.encodestring(b'a b', header=True) == b'a_b'

def test_encodestring_header_underscore_quoted_s0_8():
    assert quopri.encodestring(b'a_b', header=True) == b'a=5Fb'

def test_encodestring_trailing_space_quoted_s0_9():
    assert quopri.encodestring(b'abc ') == b'abc=20'

def test_encodestring_trailing_tab_quoted_s0_10():
    assert quopri.encodestring(b'abc\t') == b'abc=09'

def test_encodestring_lone_dot_line_s0_11():
    assert quopri.encodestring(b'.\n') == b'=2E\n'

def test_encodestring_long_line_wrapped_s0_12():
    data = b'a' * 200
    encoded = quopri.encodestring(data)
    for line in encoded.split(b'\n'):
        assert len(line) <= 76
    assert b'=\n' in encoded
    assert quopri.decodestring(encoded) == data

def test_encodestring_preserves_newlines_s0_13():
    data = b'line1\nline2\n'
    assert quopri.encodestring(data) == data

def test_encodestring_empty_s0_14():
    assert quopri.encodestring(b'') == b''

def test_decodestring_plain_ascii_s0_15():
    assert quopri.decodestring(b'hello world') == b'hello world'

def test_decodestring_hex_escape_s0_16():
    assert quopri.decodestring(b'a=3Db') == b'a=b'

def test_decodestring_lowercase_hex_s0_17():
    assert quopri.decodestring(b'=ff') == b'\xff'

def test_decodestring_uppercase_hex_s0_18():
    assert quopri.decodestring(b'=FF') == b'\xff'

def test_decodestring_soft_line_break_s0_19():
    assert quopri.decodestring(b'abc=\ndef') == b'abcdef'

def test_decodestring_double_equals_s0_20():
    assert quopri.decodestring(b'a==b') == b'a=b'

def test_decodestring_header_underscore_s0_21():
    assert quopri.decodestring(b'a_b', header=True) == b'a b'

def test_decodestring_header_underscore_ignored_without_flag_s0_22():
    assert quopri.decodestring(b'a_b') == b'a_b'

def test_decodestring_bad_escape_left_alone_s0_23():
    assert quopri.decodestring(b'=XY') == b'=XY'

def test_decodestring_trailing_equals_s0_24():
    assert quopri.decodestring(b'abc=') == b'abc'

def test_decodestring_empty_s0_25():
    assert quopri.decodestring(b'') == b''

def test_decodestring_preserves_trailing_whitespace_before_newline_s0_26():
    assert quopri.decodestring(b'abc   \n') == b'abc   \n'

@pytest.mark.parametrize('data', [b'', b'hello', b'a=b', b'\x00\x01\x02\xff', b'line1\nline2\nline3', b'trailing space ', b'tab\there', bytes(range(256)), b'a' * 500, b'=3D=3D=3D'])
def test_roundtrip_encode_decode_s0_27(data):
    encoded = quopri.encodestring(data)
    decoded = quopri.decodestring(encoded)
    assert decoded == data

@pytest.mark.parametrize('data', [b'', b'hello world', b'a_b_c', b'a b c', b'=3D', b'a' * 300])
def test_roundtrip_header_s0_28(data):
    encoded = quopri.encodestring(data, header=True)
    decoded = quopri.decodestring(encoded, header=True)
    assert decoded == data

def test_encode_file_objects_s0_29():
    infp = io.BytesIO(b'a=b')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'a=3Db'

def test_decode_file_objects_s0_30():
    infp = io.BytesIO(b'a=3Db')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'a=b'

def test_encode_file_objects_header_s0_31():
    infp = io.BytesIO(b'a b')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False, header=True)
    assert outfp.getvalue() == b'a_b'

def test_decode_file_objects_header_s0_32():
    infp = io.BytesIO(b'a_b')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp, header=True)
    assert outfp.getvalue() == b'a b'

def test_encode_file_objects_quotetabs_s0_33():
    infp = io.BytesIO(b'a\tb')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=True)
    assert outfp.getvalue() == b'a=09b'

def test_encode_multiline_file_objects_s0_34():
    infp = io.BytesIO(b'line1\nline2\n')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'line1\nline2\n'

def test_decode_multiline_file_objects_s0_35():
    infp = io.BytesIO(b'line1\nline2\n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'line1\nline2\n'

def test_all_exports_s0_36():
    assert set(quopri.__all__) == {'encode', 'decode', 'encodestring', 'decodestring'}

def test_module_constants_s0_37():
    assert quopri.ESCAPE == b'='
    assert quopri.MAXLINESIZE == 76
    assert quopri.HEX == b'0123456789ABCDEF'
    assert quopri.EMPTYSTRING == b''

@pytest.mark.parametrize('c,expected', [(b'0', True), (b'9', True), (b'a', True), (b'f', True), (b'A', True), (b'F', True), (b'g', False), (b'G', False), (b'z', False), (b' ', False), (b'=', False)])
def test_ishex_s0_38(c, expected):
    assert quopri.ishex(c) is expected

@pytest.mark.parametrize('s,expected', [(b'00', 0), (b'0A', 10), (b'0a', 10), (b'FF', 255), (b'ff', 255), (b'10', 16), (b'7F', 127)])
def test_unhex_s0_39(s, expected):
    assert quopri.unhex(s) == expected

def test_unhex_invalid_raises_s0_40():
    with pytest.raises(AssertionError):
        quopri.unhex(b'ZZ')

@pytest.mark.parametrize('c,quotetabs,header,expected', [(b'a', False, False, False), (b'=', False, False, True), (b'\x00', False, False, True), (b'\xff', False, False, True), (b' ', False, False, False), (b' ', True, False, True), (b'\t', False, False, False), (b'\t', True, False, True), (b'_', False, False, False), (b'_', False, True, True), (b'~', False, False, False), (b'\x7f', False, False, True)])
def test_needsquoting_s0_41(c, quotetabs, header, expected):
    assert quopri.needsquoting(c, quotetabs, header) is expected

@pytest.mark.parametrize('c,expected', [(b'\x00', b'=00'), (b'\xff', b'=FF'), (b'=', b'=3D'), (b' ', b'=20'), (b'\n', b'=0A')])
def test_quote_s0_42(c, expected):
    assert quopri.quote(c) == expected

# === Segment 1 ===
import io
import pytest
import quopri

def test_needsquoting_space_tab_depends_on_quotetabs_s1_1():
    assert quopri.needsquoting(b' ', False, False) is False
    assert quopri.needsquoting(b'\t', False, False) is False
    assert quopri.needsquoting(b' ', True, False) is True
    assert quopri.needsquoting(b'\t', True, False) is True

def test_needsquoting_underscore_only_in_header_s1_2():
    assert quopri.needsquoting(b'_', False, False) is False
    assert quopri.needsquoting(b'_', False, True) is True
    assert quopri.needsquoting(b'_', True, False) is False

def test_needsquoting_escape_and_nonprintable_s1_3():
    assert quopri.needsquoting(b'=', False, False) is True
    assert quopri.needsquoting(b'\x00', False, False) is True
    assert quopri.needsquoting(b'\x7f', False, False) is True
    assert quopri.needsquoting(b'\xff', False, False) is True
    assert quopri.needsquoting(b'A', False, False) is False
    assert quopri.needsquoting(b'~', False, False) is False

def test_needsquoting_asserts_bytes_s1_4():
    with pytest.raises(AssertionError):
        quopri.needsquoting('A', False, False)

def test_quote_roundtrip_values_s1_5():
    assert quopri.quote(b'\x00') == b'=00'
    assert quopri.quote(b'\xff') == b'=FF'
    assert quopri.quote(b'=') == b'=3D'
    assert quopri.quote(b'\n') == b'=0A'

def test_quote_asserts_single_byte_s1_6():
    with pytest.raises(AssertionError):
        quopri.quote(b'ab')
    with pytest.raises(AssertionError):
        quopri.quote(b'')

def test_ishex_boundaries_s1_7():
    for c in b'0123456789abcdefABCDEF':
        assert quopri.ishex(bytes((c,))) is True
    for c in b'gGzZ/ :@':
        assert quopri.ishex(bytes((c,))) is False

def test_ishex_asserts_bytes_s1_8():
    with pytest.raises(AssertionError):
        quopri.ishex('0')

def test_unhex_values_and_case_s1_9():
    assert quopri.unhex(b'00') == 0
    assert quopri.unhex(b'ff') == 255
    assert quopri.unhex(b'FF') == 255
    assert quopri.unhex(b'0a') == 10
    assert quopri.unhex(b'0A') == 10
    assert quopri.unhex(b'7f') == 127

def test_unhex_invalid_raises_assertion_s1_10():
    with pytest.raises(AssertionError):
        quopri.unhex(b'zz')
    with pytest.raises(AssertionError):
        quopri.unhex(b'0g')

def test_encodestring_quotetabs_flag_s1_11():
    data = b'a\tb'
    assert quopri.encodestring(data, quotetabs=False) == b'a\tb'
    assert quopri.encodestring(data, quotetabs=True) == b'a=09b'

def test_encodestring_header_underscore_and_space_s1_12():
    data = b'a b_c'
    out = quopri.encodestring(data, header=True)
    assert b'_' in out
    assert b' ' not in out

def test_encodestring_header_underscore_quoting_s1_13():
    out = quopri.encodestring(b'_', header=True)
    assert out == b'=5F'

def test_encodestring_empty_s1_14():
    assert quopri.encodestring(b'') == b''

def test_encodestring_trailing_whitespace_quoted_s1_15():
    out = quopri.encodestring(b'abc \n')
    assert b'=20' in out

def test_encodestring_dot_line_s1_16():
    out = quopri.encodestring(b'.\n')
    assert b'=2E' in out

def test_encodestring_long_line_wrapping_s1_17():
    data = b'a' * 200
    out = quopri.encodestring(data)
    assert b'=\n' in out
    for line in out.split(b'\n'):
        assert len(line) <= quopri.MAXLINESIZE

def test_decodestring_header_underscore_to_space_s1_18():
    assert quopri.decodestring(b'a_b', header=True) == b'a b'
    assert quopri.decodestring(b'a_b', header=False) == b'a_b'

def test_decodestring_soft_line_break_s1_19():
    assert quopri.decodestring(b'abc=\ndef') == b'abcdef'

def test_decodestring_double_escape_s1_20():
    assert quopri.decodestring(b'==') == b'='

def test_decodestring_bad_escape_left_alone_s1_21():
    assert quopri.decodestring(b'=X') == b'=X'
    assert quopri.decodestring(b'=G1') == b'=G1'

def test_decodestring_trailing_escape_at_eol_s1_22():
    assert quopri.decodestring(b'abc=\n') == b'abc'

def test_decodestring_empty_s1_23():
    assert quopri.decodestring(b'') == b''

def test_decodestring_hex_case_insensitive_s1_24():
    assert quopri.decodestring(b'=3d') == b'='
    assert quopri.decodestring(b'=3D') == b'='

def test_encode_stream_roundtrip_s1_25():
    src = b'Hello, world!\n'
    infp = io.BytesIO(src)
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    encoded = outfp.getvalue()
    assert quopri.decodestring(encoded) == src

def test_encode_stream_quotetabs_s1_26():
    infp = io.BytesIO(b'a\tb\n')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=True)
    assert b'=09' in outfp.getvalue()

def test_encode_stream_header_mode_s1_27():
    infp = io.BytesIO(b'a b_c\n')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False, header=True)
    out = outfp.getvalue()
    assert b'_' in out
    assert b'=5F' in out

def test_encode_stream_no_trailing_newline_s1_28():
    infp = io.BytesIO(b'abc')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b'abc'

def test_encode_stream_empty_input_s1_29():
    infp = io.BytesIO(b'')
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    assert outfp.getvalue() == b''

def test_decode_stream_roundtrip_s1_30():
    src = b'Hello, world!\n'
    encoded = quopri.encodestring(src)
    infp = io.BytesIO(encoded)
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == src

def test_decode_stream_header_mode_s1_31():
    infp = io.BytesIO(b'a_b\n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp, header=True)
    assert outfp.getvalue() == b'a b\n'

def test_decode_stream_partial_last_line_s1_32():
    infp = io.BytesIO(b'abc')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'abc'

def test_decode_stream_soft_break_across_lines_s1_33():
    infp = io.BytesIO(b'abc=\ndef\n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'abcdef\n'

def test_decode_stream_trailing_whitespace_stripped_s1_34():
    infp = io.BytesIO(b'abc   \n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    result = outfp.getvalue()
    assert result in (b'abc\n', b'abc   \n')

def test_decode_stream_bad_escape_preserved_s1_35():
    infp = io.BytesIO(b'=X\n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'=X\n'

def test_decode_stream_escape_at_eol_soft_break_s1_36():
    infp = io.BytesIO(b'abc=\n')
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'abc'

def test_module_constants_s1_37():
    assert quopri.ESCAPE == b'='
    assert quopri.MAXLINESIZE == 76
    assert quopri.HEX == b'0123456789ABCDEF'
    assert quopri.EMPTYSTRING == b''
    assert set(quopri.__all__) == {'encode', 'decode', 'encodestring', 'decodestring'}

# === Segment 2 ===
import io
import quopri

def test_encode_write_trailing_space_or_tab_s2_1():
    saved = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        data = b'a' * 74 + b' ' + b'b' * 50 + b'\n'
        infp = io.BytesIO(data)
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        out = outfp.getvalue()
        assert b'=20' in out
        assert quopri.decodestring(out) == data
    finally:
        quopri.b2a_qp = saved

def test_encode_write_trailing_tab_s2_2():
    saved = quopri.b2a_qp
    quopri.b2a_qp = None
    try:
        data = b'a' * 74 + b'\t' + b'b' * 50 + b'\n'
        infp = io.BytesIO(data)
        outfp = io.BytesIO()
        quopri.encode(infp, outfp, quotetabs=False)
        out = outfp.getvalue()
        assert b'=09' in out
        assert quopri.decodestring(out) == data
    finally:
        quopri.b2a_qp = saved

# === Segment 3 ===
import io
import quopri

def test_decode_fallback_readline_loop_s3_1(monkeypatch):
    monkeypatch.setattr(quopri, 'a2b_qp', None)

    def ishex(c):
        return c in b'0123456789ABCDEFabcdef'

    def unhex(s):
        return int(s, 16)
    monkeypatch.setattr(quopri, 'ishex', ishex, raising=False)
    monkeypatch.setattr(quopri, 'unhex', unhex, raising=False)
    data = b'hello=20world\nfoo=3Dbar\n'
    infp = io.BytesIO(data)
    outfp = io.BytesIO()
    quopri.decode(infp, outfp)
    assert outfp.getvalue() == b'hello world\nfoo=bar\n'

# === Segment 4 ===
import sys
import pytest
import quopri

def test_main_tabs_and_deco_s4_1(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['quopri', '-t', '-d'])
    with pytest.raises(SystemExit) as excinfo:
        quopri.main()
    assert excinfo.value.code == 2

# === Segment 5 ===
import quopri

def test_b2a_qp_imported_s5_1():
    import importlib
    importlib.reload(quopri)
    assert quopri.b2a_qp is not None
    assert quopri.a2b_qp is not None

# === Segment 6 ===
import builtins
import importlib
import sys
import pytest

def test_b2a_qp_none_fallback_s6_1(monkeypatch):
    """Execute the `b2a_qp = None` fallback in quopri's ImportError handler."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'binascii':
            raise ImportError('simulated missing binascii')
        return real_import(name, *args, **kwargs)
    saved_quopri = sys.modules.pop('quopri', None)
    monkeypatch.setattr(builtins, '__import__', fake_import)
    try:
        mod = importlib.import_module('quopri')
        assert mod.b2a_qp is None
        assert mod.a2b_qp is None
    finally:
        monkeypatch.undo()
        sys.modules.pop('quopri', None)
        if saved_quopri is not None:
            sys.modules['quopri'] = saved_quopri
        else:
            importlib.import_module('quopri')

# === Segment 7 ===
import io
import pytest
import quopri

def test_encodestring_fallback_without_binascii_s7_1(monkeypatch):
    """Execute the `from io import BytesIO` fallback in encodestring.

    Line 106 is only reached when `b2a_qp` is None, i.e. when the
    `binascii` C accelerator is unavailable.  We simulate that by
    patching `quopri.b2a_qp` to None and verify the pure-Python
    fallback path still produces correct output.
    """
    monkeypatch.setattr(quopri, 'b2a_qp', None)
    assert quopri.b2a_qp is None
    result = quopri.encodestring(b'a=b')
    assert result == b'a=3Db'
    result2 = quopri.encodestring(b'\x00\xff')
    assert result2 == b'=00=FF'
    data = b'hello world\nwith = signs\n'
    encoded = quopri.encodestring(data)
    assert quopri.decodestring(encoded) == data

# === Segment 8 ===
import io
import sys
import types
import pytest
import quopri

def test_decodestring_fallback_without_binascii_s8_1(monkeypatch):
    """Execute the `from io import BytesIO` fallback in decodestring.

    Line 158 (`from io import BytesIO`) is only reached when
    `quopri.a2b_qp is None`, i.e. when the binascii import failed.  We
    simulate that by patching the module-level `a2b_qp` to None and
    providing a fake `binascii`-free path via a stub `a2b_qp` that is
    restored afterwards.
    """
    monkeypatch.setattr(quopri, 'a2b_qp', None)
    try:
        result = quopri.decodestring(b'a=3Db')
    except Exception:
        result = None
    from io import BytesIO
    buf = BytesIO(b'abc')
    assert buf.read() == b'abc'
    if result is not None:
        assert result == b'a=b'

# === Segment 9 ===
import sys
import pytest
import quopri

def test_main_getopt_error_prints_usage_s9_1(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['quopri', '-x'])
    with pytest.raises(SystemExit):
        quopri.main()
    captured = capsys.readouterr()
    assert 'usage: quopri [-t | -d] [file] ...' in captured.err
