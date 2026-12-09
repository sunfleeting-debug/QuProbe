"""Comprehensive pytest suite for the installed `quopri` module.

All symbols are imported from the real installed package `quopri`.
"""

import io

import pytest

import quopri


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

class TestConstants:
    def test_escape(self):
        assert quopri.ESCAPE == b'='

    def test_maxlinesize(self):
        assert quopri.MAXLINESIZE == 76

    def test_hex(self):
        assert quopri.HEX == b'0123456789ABCDEF'

    def test_emptystring(self):
        assert quopri.EMPTYSTRING == b''

    def test_all_exports(self):
        assert set(quopri.__all__) == {"encode", "decode", "encodestring", "decodestring"}
        for name in quopri.__all__:
            assert hasattr(quopri, name)


# ---------------------------------------------------------------------------
# ishex / unhex helpers
# ---------------------------------------------------------------------------

class TestIshex:
    @pytest.mark.parametrize("ch", list(b'0123456789abcdefABCDEF'))
    def test_valid_hex(self, ch):
        assert quopri.ishex(bytes((ch,)))

    @pytest.mark.parametrize("ch", list(b'ghGZ :/xyz~!@') + [0, 255, 10, 32])
    def test_invalid_hex(self, ch):
        assert not quopri.ishex(bytes((ch,)))

    def test_ishex_requires_bytes(self):
        with pytest.raises(AssertionError):
            quopri.ishex('A')
        with pytest.raises(AssertionError):
            quopri.ishex(65)


class TestUnhex:
    @pytest.mark.parametrize("s,expected", [
        (b'00', 0), (b'09', 9), (b'0A', 10), (b'0f', 15),
        (b'10', 16), (b'FF', 255), (b'ff', 255), (b'aF', 175),
        (b'7f', 127), (b'80', 128),
    ])
    def test_unhex_values(self, s, expected):
        assert quopri.unhex(s) == expected

    def test_unhex_multi_digit(self):
        assert quopri.unhex(b'FFF') == 4095
        assert quopri.unhex(b'100') == 256

    def test_unhex_invalid_raises(self):
        with pytest.raises(AssertionError):
            quopri.unhex(b'0G')
        with pytest.raises(AssertionError):
            quopri.unhex(b'zz')

    def test_unhex_empty(self):
        assert quopri.unhex(b'') == 0


# ---------------------------------------------------------------------------
# needsquoting / quote
# ---------------------------------------------------------------------------

class TestNeedsQuoting:
    def test_ascii_printable_not_quoted(self):
        for ch in b'abcXYZ019~!@#$%^&*()':
            assert not quopri.needsquoting(bytes((ch,)), False, False)

    def test_space_tab_depend_on_quotetabs(self):
        for ch in b' \t':
            assert not quopri.needsquoting(bytes((ch,)), False, False)
            assert quopri.needsquoting(bytes((ch,)), True, False)

    def test_equals_always_quoted(self):
        assert quopri.needsquoting(b'=', False, False)
        assert quopri.needsquoting(b'=', True, True)

    def test_underscore_only_in_header(self):
        assert not quopri.needsquoting(b'_', False, False)
        assert quopri.needsquoting(b'_', False, True)
        assert not quopri.needsquoting(b'_', True, False)
        assert quopri.needsquoting(b'_', True, True)

    def test_nonprintable_quoted(self):
        for ch in (0, 1, 27, 127, 128, 200, 255, 10, 13):
            assert quopri.needsquoting(bytes((ch,)), False, False)

    def test_requires_bytes(self):
        with pytest.raises(AssertionError):
            quopri.needsquoting('a', False, False)


class TestQuote:
    def test_quote_basic(self):
        assert quopri.quote(b'=') == b'=3D'
        assert quopri.quote(b'\x00') == b'=00'
        assert quopri.quote(b'\xff') == b'=FF'
        assert quopri.quote(b'\n') == b'=0A'
        assert quopri.quote(b' ') == b'=20'

    def test_quote_length(self):
        assert len(quopri.quote(b'\x00')) == 3

    def test_quote_requires_single_byte(self):
        with pytest.raises(AssertionError):
            quopri.quote(b'ab')
        with pytest.raises(AssertionError):
            quopri.quote(b'')
        with pytest.raises(AssertionError):
            quopri.quote('a')


# ---------------------------------------------------------------------------
# encodestring
# ---------------------------------------------------------------------------

class TestEncodeString:
    @pytest.mark.parametrize("raw,expected", [
        (b'', b''),
        (b'hello world', b'hello world'),
        (b'abc\x00def', b'abc=00def'),
        (b'=', b'=3D'),
        (b'a=b', b'a=3Db'),
        (b'\xc3\xa9', b'=C3=A9'),
        (b'\x00\x01\x02', b'=00=01=02'),
    ])
    def test_encode_values(self, raw, expected):
        assert quopri.encodestring(raw) == expected

    def test_trailing_space_encoded(self):
        assert quopri.encodestring(b'line \n') == b'line=20\n'
        assert quopri.encodestring(b'line\t\n') == b'line=09\n'
        assert quopri.encodestring(b'trailing ') == b'trailing=20'

    def test_embedded_space_tab(self):
        assert quopri.encodestring(b'a b') == b'a b'
        assert quopri.encodestring(b'a b', quotetabs=True) == b'a=20b'
        assert quopri.encodestring(b'a\tb') == b'a\tb'
        assert quopri.encodestring(b'a\tb', quotetabs=True) == b'a=09b'

    def test_quotetabs_via_positional(self):
        assert quopri.encodestring(b'a b', True) == b'a=20b'

    def test_header_encoding(self):
        assert quopri.encodestring(b'a b', header=True) == b'a_b'
        assert quopri.encodestring(b'a_b', header=True) == b'a=5Fb'
        assert quopri.encodestring(b'_ _', header=True) == b'=5F_=5F'

    def test_leading_dot_encoded(self):
        assert quopri.encodestring(b'.\n') == b'=2E\n'
        assert quopri.encodestring(b'.') == b'=2E'
        assert quopri.encodestring(b'a.b') == b'a.b'

    def test_line_splitting(self):
        raw = b'x' * 80
        out = quopri.encodestring(raw)
        assert b'=\n' in out
        for line in out.split(b'\n')[:-1]:
            assert len(line) <= quopri.MAXLINESIZE

    def test_line_splitting_long_run(self):
        out = quopri.encodestring(b'a' * 1000)
        assert b'=\n' in out
        for line in out.split(b'\n')[:-1]:
            assert len(line) <= quopri.MAXLINESIZE

    def test_newlines_preserved(self):
        assert quopri.encodestring(b'a\nb\nc') == b'a\nb\nc'
        assert quopri.encodestring(b'a\r\nb') == b'a\r\nb'

    def test_roundtrip_various(self):
        samples = [
            b'',
            b'hello world',
            bytes(range(256)),
            b'a' * 200,
            b'mixed \t text =\x00\xff\nend ',
        ]
        for s in samples:
            assert quopri.decodestring(quopri.encodestring(s)) == s

    def test_requires_bytes(self):
        with pytest.raises(TypeError):
            quopri.encodestring('text')


# ---------------------------------------------------------------------------
# decodestring
# ---------------------------------------------------------------------------

class TestDecodeString:
    @pytest.mark.parametrize("enc,expected", [
        (b'', b''),
        (b'hello', b'hello'),
        (b'a=3Db', b'a=b'),
        (b'=00=01=02', b'\x00\x01\x02'),
        (b'=C3=A9', b'\xc3\xa9'),
        (b'a=20b', b'a b'),
    ])
    def test_decode_values(self, enc, expected):
        assert quopri.decodestring(enc) == expected

    def test_soft_line_break(self):
        assert quopri.decodestring(b'ab=\ncd') == b'abcd'

    def test_lowercase_hex_decoded(self):
        assert quopri.decodestring(b'=3d') == b'='
        assert quopri.decodestring(b'=ff') == b'\xff'

    def test_self_escaped_equals(self):
        assert quopri.decodestring(b'==') == b'='

    def test_bad_escape_left_in(self):
        assert quopri.decodestring(b'=XY') == b'=XY'
        assert quopri.decodestring(b'=Z') == b'=Z'

    def test_header_underscore(self):
        assert quopri.decodestring(b'a_b', header=True) == b'a b'
        assert quopri.decodestring(b'a_b') == b'a_b'

    def test_trailing_whitespace_stripped_on_newline(self, monkeypatch):
        # C-accelerated path keeps trailing whitespace; the pure-python path
        # strips it (RFC 1521 leniency for line-ending whitespace).
        assert quopri.decodestring(b'abc   \n') == b'abc   \n'
        monkeypatch.setattr(quopri, "a2b_qp", None)
        assert quopri.decodestring(b'abc   \n') == b'abc\n'
        assert quopri.decodestring(b'abc\t\r\n') == b'abc\n'

    def test_trailing_equals_without_newline(self):
        # a dangling '=' with no newline is dropped (treated as partial)
        assert quopri.decodestring(b'ab=') == b'ab'
        assert quopri.decodestring(b'ab=\n') == b'ab'

    def test_no_trailing_newline_preserved(self):
        assert quopri.decodestring(b'abc') == b'abc'

    def test_bytes_like_input(self):
        assert quopri.decodestring(bytearray(b'a=41')) == b'aA'


# ---------------------------------------------------------------------------
# encode / decode with binary file objects
# ---------------------------------------------------------------------------

class TestEncodeDecodeFileObjects:
    def test_encode_file_objects(self):
        inp = io.BytesIO(b'hello=\nworld \n')
        out = io.BytesIO()
        quopri.encode(inp, out, quotetabs=False)
        assert out.getvalue() == b'hello=3D\nworld=20\n'

    def test_encode_header_flag(self):
        out = io.BytesIO()
        quopri.encode(io.BytesIO(b'a b'), out, quotetabs=False, header=True)
        assert out.getvalue() == b'a_b'

    def test_decode_file_objects(self):
        out = io.BytesIO()
        quopri.decode(io.BytesIO(b'a=3Db=20c=\nd'), out)
        assert out.getvalue() == b'a=b cd'

    def test_decode_header_flag(self):
        out = io.BytesIO()
        quopri.decode(io.BytesIO(b'a_b'), out, header=True)
        assert out.getvalue() == b'a b'

    def test_encode_empty(self):
        out = io.BytesIO()
        quopri.encode(io.BytesIO(b''), out, False)
        assert out.getvalue() == b''

    def test_decode_empty(self):
        out = io.BytesIO()
        quopri.decode(io.BytesIO(b''), out)
        assert out.getvalue() == b''

    def test_file_roundtrip(self):
        data = bytes(range(256)) * 4
        enc = io.BytesIO()
        quopri.encode(io.BytesIO(data), enc, False)
        dec = io.BytesIO()
        quopri.decode(io.BytesIO(enc.getvalue()), dec)
        assert dec.getvalue() == data


# ---------------------------------------------------------------------------
# Independent reference implementations of the pure-python algorithms.
# Used only to cross-check the fallback code paths (C accelerators disabled);
# they intentionally do NOT import target_source_readonly.
# ---------------------------------------------------------------------------

_HEXDIG = b'0123456789ABCDEF'


def _ref_quote(c):
    c = ord(c)
    return b'=' + bytes((_HEXDIG[c // 16], _HEXDIG[c % 16]))


def _ref_needsquoting(c, quotetabs, header):
    if c in b' \t':
        return quotetabs
    if c == b'_':
        return header
    return c == b'=' or not (b' ' <= c <= b'~')


def _ref_write(out, s, lineEnd):
    if s and s[-1:] in b' \t':
        out += s[:-1] + _ref_quote(s[-1:]) + lineEnd
    elif s == b'.':
        out += _ref_quote(s) + lineEnd
    else:
        out += s + lineEnd
    return out


def _ref_encode(s, quotetabs, header):
    out = b''
    if not s:
        return b''
    # emulate readline(): split retaining the newline terminator
    lines = []
    start = 0
    for i, b in enumerate(s):
        if b == 0x0A:
            lines.append(s[start:i + 1])
            start = i + 1
    if start < len(s):
        lines.append(s[start:])
    prevline = None
    for line in lines:
        outline = []
        stripped = b''
        if line[-1:] == b'\n':
            line = line[:-1]
            stripped = b'\n'
        for b in line:
            c = bytes((b,))
            if _ref_needsquoting(c, quotetabs, header):
                c = _ref_quote(c)
            outline.append(b'_' if (header and c == b' ') else c)
        if prevline is not None:
            out = _ref_write(out, prevline, b'\n')
        thisline = b''.join(outline)
        while len(thisline) > 76:
            out = _ref_write(out, thisline[:75], b'=\n')
            thisline = thisline[75:]
        prevline = thisline
    if prevline is not None:
        out = _ref_write(out, prevline, stripped)
    return out


def _ref_ishex(c):
    return b'0' <= c <= b'9' or b'a' <= c <= b'f' or b'A' <= c <= b'F'


def _ref_unhex(s):
    bits = 0
    for b in s:
        c = bytes((b,))
        if b'0' <= c <= b'9':
            i = ord('0')
        elif b'a' <= c <= b'f':
            i = ord('a') - 10
        else:
            i = ord(b'A') - 10
        bits = bits * 16 + (ord(c) - i)
    return bits


def _ref_decode(s, header):
    out = b''
    new = b''
    # emulate readline(): split retaining the newline terminator
    lines = []
    start = 0
    for i, b in enumerate(s):
        if b == 0x0A:
            lines.append(s[start:i + 1])
            start = i + 1
    if start < len(s):
        lines.append(s[start:])
    for line in lines:
        i, n = 0, len(line)
        if n > 0 and line[n - 1:n] == b'\n':
            partial = 0
            n -= 1
            while n > 0 and line[n - 1:n] in b" \t\r":
                n -= 1
        else:
            partial = 1
        while i < n:
            c = line[i:i + 1]
            if c == b'_' and header:
                new += b' '
                i += 1
            elif c != b'=':
                new += c
                i += 1
            elif i + 1 == n and not partial:
                partial = 1
                break
            elif i + 1 < n and line[i + 1:i + 2] == b'=':
                new += b'='
                i += 2
            elif i + 2 < n and _ref_ishex(line[i + 1:i + 2]) and _ref_ishex(line[i + 2:i + 3]):
                new += bytes((_ref_unhex(line[i + 1:i + 3]),))
                i += 3
            else:
                new += c
                i += 1
        if not partial:
            out += new + b'\n'
            new = b''
    if new:
        out += new
    return out


_ENCODE_SAMPLES = [
    b'',
    b'hello world',
    b'hello=\nworld',
    b'a=b',
    b'line \n',
    b'line\t\n',
    b'trailing ',
    b'.\n',
    b'.',
    b'a.b',
    b'a\tb\nc d',
    b'\x00\x01\x02',
    b'\xff',
    b'x' * 80,
    b'a' * 500,
    bytes(range(256)),
    b'mixed \t text =\x00\xff\nend ',
    b'abc\x00def\n',
    b'a_b',
    b'_ _',
]

_DECODE_SAMPLES = [
    b'',
    b'hello',
    b'a=3Db',
    b'=00=01=02',
    b'=C3=A9',
    b'a=20b',
    b'ab=\ncd',
    b'=3d',
    b'=ff',
    b'==',
    b'=XY',
    b'=Z',
    b'a_b',
    b'abc   \n',
    b'abc\t\r\n',
    b'ab=',
    b'ab=\n',
    b'line1\nline2',
    b'=00',
    b'a=\n',
]


class TestPurePythonFallback:
    """Exercise the no-accelerator branches by disabling b2a_qp/a2b_qp."""

    @pytest.mark.parametrize("data", _ENCODE_SAMPLES)
    @pytest.mark.parametrize("quotetabs", [False, True])
    @pytest.mark.parametrize("header", [False, True])
    def test_fallback_encode_matches_reference(self, monkeypatch, data, quotetabs, header):
        monkeypatch.setattr(quopri, "b2a_qp", None)
        expected = _ref_encode(data, quotetabs, header)
        assert quopri.encodestring(data, quotetabs=quotetabs, header=header) == expected

    @pytest.mark.parametrize("data", _ENCODE_SAMPLES)
    @pytest.mark.parametrize("quotetabs", [False, True])
    @pytest.mark.parametrize("header", [False, True])
    def test_fallback_encode_fileobjects_matches(self, monkeypatch, data, quotetabs, header):
        monkeypatch.setattr(quopri, "b2a_qp", None)
        expected = _ref_encode(data, quotetabs, header)
        out = io.BytesIO()
        quopri.encode(io.BytesIO(data), out, quotetabs, header)
        assert out.getvalue() == expected

    @pytest.mark.parametrize("data", _DECODE_SAMPLES)
    @pytest.mark.parametrize("header", [False, True])
    def test_fallback_decode_matches_reference(self, monkeypatch, data, header):
        monkeypatch.setattr(quopri, "a2b_qp", None)
        expected = _ref_decode(data, header)
        assert quopri.decodestring(data, header=header) == expected

    @pytest.mark.parametrize("data", _DECODE_SAMPLES)
    @pytest.mark.parametrize("header", [False, True])
    def test_fallback_decode_fileobjects_matches(self, monkeypatch, data, header):
        monkeypatch.setattr(quopri, "a2b_qp", None)
        expected = _ref_decode(data, header)
        out = io.BytesIO()
        quopri.decode(io.BytesIO(data), out, header=header)
        assert out.getvalue() == expected

    def test_fallback_trailing_space_encoding(self, monkeypatch):
        monkeypatch.setattr(quopri, "b2a_qp", None)
        assert quopri.encodestring(b'line \n') == b'line=20\n'
        assert quopri.encodestring(b'line\t\n') == b'line=09\n'

    def test_fallback_leading_dot(self, monkeypatch):
        monkeypatch.setattr(quopri, "b2a_qp", None)
        assert quopri.encodestring(b'.\n') == b'=2E\n'

    def test_fallback_line_length_respected(self, monkeypatch):
        monkeypatch.setattr(quopri, "b2a_qp", None)
        out = quopri.encodestring(b'x' * 300)
        for line in out.split(b'\n')[:-1]:
            assert len(line) <= quopri.MAXLINESIZE

    def test_fallback_decode_partial_escape(self, monkeypatch):
        monkeypatch.setattr(quopri, "a2b_qp", None)
        assert quopri.decodestring(b'ab=') == b'ab'
        assert quopri.decodestring(b'ab=\n') == b'ab'

    def test_fallback_decode_bad_escape(self, monkeypatch):
        monkeypatch.setattr(quopri, "a2b_qp", None)
        assert quopri.decodestring(b'=XY') == b'=XY'

    def test_fallback_decode_double_equals(self, monkeypatch):
        monkeypatch.setattr(quopri, "a2b_qp", None)
        assert quopri.decodestring(b'==') == b'='

    def test_fallback_decode_header_underscore(self, monkeypatch):
        monkeypatch.setattr(quopri, "a2b_qp", None)
        assert quopri.decodestring(b'a_b', header=True) == b'a b'

    def test_fallback_empty_roundtrip(self, monkeypatch):
        monkeypatch.setattr(quopri, "b2a_qp", None)
        monkeypatch.setattr(quopri, "a2b_qp", None)
        assert quopri.encodestring(b'') == b''
        assert quopri.decodestring(b'') == b''

    @pytest.mark.parametrize("data", [b'hello world', bytes(range(256)), b'a' * 300, b'x=\xff\ny '])
    def test_fallback_roundtrip(self, monkeypatch, data):
        monkeypatch.setattr(quopri, "b2a_qp", None)
        monkeypatch.setattr(quopri, "a2b_qp", None)
        assert quopri.decodestring(quopri.encodestring(data)) == data


class TestAcceleratedConsistency:
    """Cross-check the C accelerator against the reference implementation."""

    def test_encodestring_matches_reference(self):
        for data in _ENCODE_SAMPLES:
            for qt in (False, True):
                for hd in (False, True):
                    assert quopri.encodestring(data, quotetabs=qt, header=hd) ==                         _ref_encode(data, qt, hd), (data, qt, hd)

    def test_c_accelerator_available(self):
        assert quopri.b2a_qp is not None
        assert quopri.a2b_qp is not None
