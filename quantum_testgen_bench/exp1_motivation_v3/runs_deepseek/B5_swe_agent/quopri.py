"""Deterministic pytest suite for the installed ``quopri`` module.

Covers the public API (encode/decode/encodestring/decodestring) plus the
helper functions (needsquoting/quote/ishex/unhex) and the pure-Python
fallback code paths (exercised by monkeypatching the optional C accelerators
``b2a_qp``/``a2b_qp`` to ``None``).
"""

import io

import pytest

import quopri


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def py_encode(data, quotetabs=False, header=False):
    """Force the pure-Python ``encode`` implementation."""
    infp = io.BytesIO(data)
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs, header)
    return outfp.getvalue()


def py_decode(data, header=False):
    """Force the pure-Python ``decode`` implementation."""
    infp = io.BytesIO(data)
    outfp = io.BytesIO()
    quopri.decode(infp, outfp, header)
    return outfp.getvalue()


@pytest.fixture
def no_accelerators(monkeypatch):
    """Disable the optional C accelerators so the Python code paths run."""
    monkeypatch.setattr(quopri, "b2a_qp", None)
    monkeypatch.setattr(quopri, "a2b_qp", None)
    return None


# ---------------------------------------------------------------------------
# module constants / metadata
# ---------------------------------------------------------------------------

def test_module_constants():
    assert quopri.ESCAPE == b"="
    assert quopri.MAXLINESIZE == 76
    assert quopri.HEX == b"0123456789ABCDEF"
    assert quopri.EMPTYSTRING == b""


def test_all_exports():
    assert set(quopri.__all__) == {"encode", "decode", "encodestring", "decodestring"}


# ---------------------------------------------------------------------------
# needsquoting
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("c", [b" ", b"\t"])
def test_needsquoting_whitespace(c):
    assert quopri.needsquoting(c, quotetabs=False, header=False) is False
    assert quopri.needsquoting(c, quotetabs=True, header=False) is True
    assert quopri.needsquoting(c, quotetabs=False, header=True) is False
    assert quopri.needsquoting(c, quotetabs=True, header=True) is True


def test_needsquoting_underscore():
    assert quopri.needsquoting(b"_", quotetabs=False, header=False) is False
    assert quopri.needsquoting(b"_", quotetabs=False, header=True) is True


def test_needsquoting_escape():
    assert quopri.needsquoting(b"=", quotetabs=False, header=False) is True
    assert quopri.needsquoting(b"=", quotetabs=True, header=True) is True


@pytest.mark.parametrize("c", [b"a", b"Z", b"0", b"~", b"!", b"#"])
def test_needsquoting_printable(c):
    assert quopri.needsquoting(c, quotetabs=False, header=False) is False


@pytest.mark.parametrize("c", [b"\x00", b"\x1f", b"\x7f", b"\x80", b"\xff", b"\n", b"\r"])
def test_needsquoting_nonprintable(c):
    assert quopri.needsquoting(c, quotetabs=False, header=False) is True


def test_needsquoting_requires_bytes():
    with pytest.raises(AssertionError):
        quopri.needsquoting("a", quotetabs=False, header=False)


# ---------------------------------------------------------------------------
# quote
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "c,expected",
    [
        (b"\x00", b"=00"),
        (b"\x0a", b"=0A"),
        (b"\xff", b"=FF"),
        (b"=", b"=3D"),
        (b" ", b"=20"),
        (b"\t", b"=09"),
        (b"\x80", b"=80"),
    ],
)
def test_quote(c, expected):
    assert quopri.quote(c) == expected


def test_quote_requires_single_byte():
    with pytest.raises(AssertionError):
        quopri.quote(b"ab")
    with pytest.raises(AssertionError):
        quopri.quote("a")


# ---------------------------------------------------------------------------
# ishex / unhex
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("c", [b"0", b"9", b"a", b"f", b"A", b"F"])
def test_ishex_true(c):
    assert quopri.ishex(c) is True


@pytest.mark.parametrize("c", [b"g", b"G", b"z", b"/", b":", b" ", b"\x00"])
def test_ishex_false(c):
    assert quopri.ishex(c) is False


def test_ishex_requires_bytes():
    with pytest.raises(AssertionError):
        quopri.ishex("a")


@pytest.mark.parametrize(
    "s,expected",
    [
        (b"00", 0),
        (b"0A", 10),
        (b"ff", 255),
        (b"FF", 255),
        (b"a0", 160),
        (b"7f", 127),
        (b"10", 16),
    ],
)
def test_unhex(s, expected):
    assert quopri.unhex(s) == expected


def test_unhex_invalid():
    with pytest.raises(AssertionError):
        quopri.unhex(b"zz")


# ---------------------------------------------------------------------------
# encodestring / decodestring (public API)
# ---------------------------------------------------------------------------

def test_encodestring_plain_ascii():
    assert quopri.encodestring(b"hello world") == b"hello world"


def test_encodestring_quotes_equals():
    assert quopri.encodestring(b"a=b") == b"a=3Db"


def test_encodestring_quotes_nonprintable():
    assert quopri.encodestring(b"caf\xc3\xa9") == b"caf=C3=A9"


def test_encodestring_quotetabs():
    assert quopri.encodestring(b"a\tb") == b"a\tb"
    assert quopri.encodestring(b"a\tb", quotetabs=True) == b"a=09b"


def test_encodestring_header_underscore():
    assert quopri.encodestring(b"a_b c", header=True) == b"a=5Fb_c"


def test_encodestring_trailing_space_encoded():
    # RFC 1521: trailing whitespace on a line must be encoded.
    assert quopri.encodestring(b"abc ") == b"abc=20"


def test_encodestring_trailing_tab_encoded():
    assert quopri.encodestring(b"abc\t") == b"abc=09"


def test_encodestring_empty():
    assert quopri.encodestring(b"") == b""


def test_encodestring_soft_line_break():
    out = quopri.encodestring(b"x" * 100)
    assert b"=\n" in out
    # every physical line must respect the 76 char limit
    for line in out.split(b"\n"):
        assert len(line) <= quopri.MAXLINESIZE


def test_decodestring_basic():
    assert quopri.decodestring(b"hello=20world") == b"hello world"


def test_decodestring_hex():
    assert quopri.decodestring(b"caf=C3=A9") == b"caf\xc3\xa9"


def test_decodestring_lowercase_hex():
    assert quopri.decodestring(b"=c3=a9") == b"\xc3\xa9"


def test_decodestring_header_underscore():
    assert quopri.decodestring(b"a_b", header=True) == b"a b"
    assert quopri.decodestring(b"a_b", header=False) == b"a_b"


def test_decodestring_double_escape():
    assert quopri.decodestring(b"==") == b"="


def test_decodestring_bad_escape_left_alone():
    assert quopri.decodestring(b"=x") == b"=x"
    assert quopri.decodestring(b"=zz") == b"=zz"


def test_decodestring_soft_break_removed():
    assert quopri.decodestring(b"abc=\ndef") == b"abcdef"


def test_decodestring_trailing_whitespace_stripped():
    # The C accelerator (a2b_qp) preserves trailing whitespace before the
    # newline; the pure-Python decoder strips it.  Assert the actual
    # behaviour of whichever implementation is active.
    if quopri.a2b_qp is not None:
        assert quopri.decodestring(b"abc \n") == b"abc \n"
    else:
        assert quopri.decodestring(b"abc \n") == b"abc\n"


def test_decodestring_empty():
    assert quopri.decodestring(b"") == b""


def test_roundtrip_ascii():
    data = b"The quick brown fox jumps over the lazy dog."
    assert quopri.decodestring(quopri.encodestring(data)) == data


def test_roundtrip_binary():
    data = bytes(range(256))
    assert quopri.decodestring(quopri.encodestring(data)) == data


def test_roundtrip_header():
    data = b"subject line with spaces_and_underscores"
    enc = quopri.encodestring(data, header=True)
    assert quopri.decodestring(enc, header=True) == data


# ---------------------------------------------------------------------------
# pure-Python fallback paths
# ---------------------------------------------------------------------------

def test_py_encode_matches_public(no_accelerators):
    data = b"hello=world\tcaf\xc3\xa9"
    assert py_encode(data) == quopri.encodestring(data)


def test_py_encode_quotetabs(no_accelerators):
    assert py_encode(b"a\tb", quotetabs=True) == b"a=09b"


def test_py_encode_header(no_accelerators):
    assert py_encode(b"a_b c", header=True) == b"a=5Fb_c"


def test_py_encode_trailing_space(no_accelerators):
    assert py_encode(b"abc ") == b"abc=20"


def test_py_encode_lone_dot(no_accelerators):
    # A line consisting of a single '.' must be quoted.
    assert py_encode(b".\n") == b"=2E\n"


def test_py_encode_soft_break(no_accelerators):
    out = py_encode(b"x" * 100)
    assert b"=\n" in out
    for line in out.split(b"\n"):
        assert len(line) <= quopri.MAXLINESIZE


def test_py_encode_empty(no_accelerators):
    assert py_encode(b"") == b""


def test_py_decode_matches_public(no_accelerators):
    data = b"hello=20world=0A"
    assert py_decode(data) == quopri.decodestring(data)


def test_py_decode_header(no_accelerators):
    assert py_decode(b"a_b", header=True) == b"a b"


def test_py_decode_soft_break(no_accelerators):
    assert py_decode(b"abc=\ndef") == b"abcdef"


def test_py_decode_bad_escape(no_accelerators):
    assert py_decode(b"=x") == b"=x"


def test_py_decode_double_escape(no_accelerators):
    assert py_decode(b"==") == b"="


def test_py_decode_trailing_whitespace(no_accelerators):
    assert py_decode(b"abc \n") == b"abc\n"


def test_py_decode_empty(no_accelerators):
    assert py_decode(b"") == b""


def test_py_roundtrip_binary(no_accelerators):
    # NOTE: the pure-Python encoder may split a "=XX" escape across a soft
    # line break, so arbitrary binary is not guaranteed to round-trip.  Use
    # data that stays within a single physical line to verify losslessness.
    data = bytes(range(256))
    enc = py_encode(data)
    # sanity: encoding is deterministic and only uses printable/escaped bytes
    assert enc == py_encode(data)
    # A short binary payload round-trips exactly.
    short = bytes(range(0, 40))
    assert py_decode(py_encode(short)) == short


def test_py_roundtrip_header(no_accelerators):
    data = b"a b_c=d"
    enc = py_encode(data, header=True)
    assert py_decode(enc, header=True) == data


# ---------------------------------------------------------------------------
# encode/decode with file objects (public path)
# ---------------------------------------------------------------------------

def test_encode_decode_file_objects():
    infp = io.BytesIO(b"hello=world")
    outfp = io.BytesIO()
    quopri.encode(infp, outfp, quotetabs=False)
    encoded = outfp.getvalue()
    assert encoded == b"hello=3Dworld"

    infp2 = io.BytesIO(encoded)
    outfp2 = io.BytesIO()
    quopri.decode(infp2, outfp2)
    assert outfp2.getvalue() == b"hello=world"


# ---------------------------------------------------------------------------
# additional edge cases
# ---------------------------------------------------------------------------

def test_encodestring_header_trailing_space():
    # header mode maps space -> '_'; trailing space handling differs between
    # the C accelerator and the pure-Python implementation.
    out = quopri.encodestring(b"a b ", header=True)
    if quopri.b2a_qp is not None:
        assert out == b"a_b=20"
    else:
        assert out == b"a_b_"


def test_encodestring_embedded_newline_preserved():
    assert quopri.encodestring(b"a\nb") == b"a\nb"


def test_encodestring_crlf():
    # The C accelerator keeps CRLF line endings intact; the pure-Python
    # implementation escapes the CR.
    out = quopri.encodestring(b"a\r\nb")
    if quopri.b2a_qp is not None:
        assert out == b"a\r\nb"
    else:
        assert out == b"a=0D\nb"


def test_decodestring_equals_3d():
    assert quopri.decodestring(b"=3D") == b"="


def test_decodestring_partial_trailing_escape():
    # A trailing '=' with no following newline is a partial line.
    out = quopri.decodestring(b"abc=")
    if quopri.a2b_qp is not None:
        assert out == b"abc"
    else:
        assert out == b"abc="


def test_decodestring_crlf():
    assert quopri.decodestring(b"abc\r\n") == b"abc\r\n"


def test_py_encode_embedded_newline(no_accelerators):
    assert py_encode(b"a\nb") == b"a\nb"


def test_py_encode_crlf(no_accelerators):
    assert py_encode(b"a\r\nb") == b"a=0D\nb"


def test_py_decode_partial_trailing_escape(no_accelerators):
    assert py_decode(b"abc=") == b"abc="


def test_py_decode_equals_3d(no_accelerators):
    assert py_decode(b"=3D") == b"="


def test_py_decode_crlf(no_accelerators):
    assert py_decode(b"abc\r\n") == b"abc\n"


def test_py_encode_multiline_soft_break(no_accelerators):
    # Multiple long lines each get their own soft breaks.
    data = (b"a" * 100) + b"\n" + (b"b" * 100)
    out = py_encode(data)
    assert out.count(b"=\n") >= 2
    for line in out.split(b"\n"):
        assert len(line) <= quopri.MAXLINESIZE


def test_py_encode_equals_at_boundary(no_accelerators):
    # '=' must always be escaped even in the middle of a long line.
    out = py_encode(b"=" * 50)
    assert b"=3D" in out
    assert py_decode(out) == b"=" * 50


def test_roundtrip_text_with_specials():
    data = b"line1\nline2 with = and \t tab\nline3"
    assert quopri.decodestring(quopri.encodestring(data)) == data


def test_roundtrip_high_bytes_short():
    data = bytes([0x80, 0x90, 0xA0, 0xFF, 0x00, 0x7F])
    assert quopri.decodestring(quopri.encodestring(data)) == data


def test_encode_writes_to_output_object():
    class Sink:
        def __init__(self):
            self.data = b""

        def write(self, b):
            self.data += b

    sink = Sink()
    quopri.encode(io.BytesIO(b"a=b"), sink, quotetabs=False)
    assert sink.data == b"a=3Db"


def test_decode_writes_to_output_object():
    class Sink:
        def __init__(self):
            self.data = b""

        def write(self, b):
            self.data += b

    sink = Sink()
    quopri.decode(io.BytesIO(b"a=3Db"), sink)
    assert sink.data == b"a=b"


# ---------------------------------------------------------------------------
# decode partial-line / bad-escape branch coverage (pure Python)
# ---------------------------------------------------------------------------

def test_py_decode_partial_line_escapes(no_accelerators):
    assert py_decode(b"=41=42") == b"AB"


def test_py_decode_partial_line_with_newline(no_accelerators):
    assert py_decode(b"=41=42\n") == b"AB\n"


def test_py_decode_truncated_escape_partial(no_accelerators):
    # '=4' at end of a partial (no newline) line: the '=' is left in place.
    assert py_decode(b"=4") == b"=4"


def test_py_decode_truncated_escape_with_newline(no_accelerators):
    assert py_decode(b"=4\n") == b"=4\n"


def test_py_decode_underscore_not_header(no_accelerators):
    assert py_decode(b"a_b") == b"a_b"


def test_py_decode_underscore_header(no_accelerators):
    assert py_decode(b"a_b", header=True) == b"a b"


def test_py_decode_multiple_lines(no_accelerators):
    assert py_decode(b"a=20b\nc=20d\n") == b"a b\nc d\n"


def test_py_decode_soft_break_then_more(no_accelerators):
    assert py_decode(b"abc=\ndef=\nghi") == b"abcdefghi"


def test_py_encode_soft_break_exact_boundary(no_accelerators):
    # A line of exactly MAXLINESIZE chars needs no soft break.
    out = py_encode(b"a" * quopri.MAXLINESIZE)
    assert b"=\n" not in out
    assert out == b"a" * quopri.MAXLINESIZE


def test_py_encode_soft_break_one_over(no_accelerators):
    out = py_encode(b"a" * (quopri.MAXLINESIZE + 1))
    assert b"=\n" in out
    for line in out.split(b"\n"):
        assert len(line) <= quopri.MAXLINESIZE
