"""Comprehensive pytest suite for the installed ``quopri`` module.

The tests import the real installed package (never ``target_source_readonly``)
and exercise the public API, the helper functions, RFC 1521/1522 behavioural
invariants, malformed input handling, the binary file-object interface, the
pure-Python fallback branches, and the command line entry point.

Everything here is deterministic and self-contained: no network, no external
files, and any randomness uses a fixed seed.
"""

import io
import random
import sys
import types

import pytest

import quopri


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

PRINTABLE = frozenset(range(0x21, 0x7F))


@pytest.fixture
def pure_encode(monkeypatch):
    """Force the pure-Python encoding path (b2a_qp unavailable)."""
    monkeypatch.setattr(quopri, "b2a_qp", None)
    return quopri


@pytest.fixture
def pure_decode(monkeypatch):
    """Force the pure-Python decoding path (a2b_qp unavailable)."""
    monkeypatch.setattr(quopri, "a2b_qp", None)
    return quopri


@pytest.fixture
def pure_python(monkeypatch):
    """Force both pure-Python code paths."""
    monkeypatch.setattr(quopri, "b2a_qp", None)
    monkeypatch.setattr(quopri, "a2b_qp", None)
    return quopri


def run_main(monkeypatch, argv, stdin_bytes=b""):
    """Invoke ``quopri.main`` in-process with captured binary stdio."""
    fake_stdin = types.SimpleNamespace(buffer=io.BytesIO(stdin_bytes))
    fake_stdout = types.SimpleNamespace(buffer=io.BytesIO())
    fake_stderr = io.StringIO()
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "stdin", fake_stdin)
    monkeypatch.setattr(sys, "stdout", fake_stdout)
    monkeypatch.setattr(sys, "stderr", fake_stderr)
    return fake_stdout, fake_stderr


FIXED_CORPUS = [
    b"",
    b"a",
    b"abc",
    b"hello world",
    b"Now's the time for all good men",
    b"line one\nline two",
    b"line one\nline two\n",
    b"trailing space \n",
    b"trailing tab\t\n",
    b"a=3Db literal equals",
    b"caf\xc3\xa9",
    b"\x00\x01\x02\x7f\x80\xff",
    b"." ,
    b"..",
    b"a.b",
    b"\t",
    b"a\tb",
    b"a b",
    b" ",
    b"  ",
    b"x" * 76,
    b"x" * 77,
    b"x" * 200,
    b"\n",
    b"a\n\nb\n",
]


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------

class TestModuleSurface:
    def test_all_exports(self):
        assert set(quopri.__all__) == {
            "encode",
            "decode",
            "encodestring",
            "decodestring",
        }

    def test_public_callables_exist(self):
        for name in quopri.__all__:
            assert callable(getattr(quopri, name))

    def test_module_constants(self):
        assert quopri.ESCAPE == b"="
        assert quopri.MAXLINESIZE == 76
        assert quopri.HEX == b"0123456789ABCDEF"
        assert quopri.EMPTYSTRING == b""

    def test_helpers_exist(self):
        for name in ("needsquoting", "quote", "ishex", "unhex", "main"):
            assert callable(getattr(quopri, name))


# ---------------------------------------------------------------------------
# needsquoting
# ---------------------------------------------------------------------------

class TestNeedsQuoting:
    @pytest.mark.parametrize("quotetabs", [False, True])
    @pytest.mark.parametrize("header", [False, True])
    def test_matches_reference_rule_for_every_byte(self, quotetabs, header):
        for value in range(256):
            c = bytes((value,))
            expected = (
                quotetabs
                if c in b" \t"
                else (header if c == b"_" else (c == b"=" or not (b" " <= c <= b"~")))
            )
            assert quopri.needsquoting(c, quotetabs, header) is expected, (
                value,
                quotetabs,
                header,
            )

    def test_whitespace(self):
        assert quopri.needsquoting(b" ", False, False) is False
        assert quopri.needsquoting(b"\t", False, False) is False
        assert quopri.needsquoting(b" ", True, False) is True
        assert quopri.needsquoting(b"\t", True, False) is True

    def test_underscore_only_quoted_in_headers(self):
        assert quopri.needsquoting(b"_", False, False) is False
        assert quopri.needsquoting(b"_", False, True) is True

    def test_equals_always_quoted(self):
        assert quopri.needsquoting(b"=", False, False) is True
        assert quopri.needsquoting(b"=", True, True) is True

    def test_printable_ascii_not_quoted(self):
        for value in range(0x21, 0x7F):
            c = bytes((value,))
            if c in (b"=",):
                continue
            assert quopri.needsquoting(c, False, False) is False

    def test_non_printable_always_quoted(self):
        for value in list(range(0x00, 0x20)) + list(range(0x7F, 0x100)):
            c = bytes((value,))
            if c in b" \t":
                continue
            assert quopri.needsquoting(c, False, False) is True

    def test_non_bytes_rejected(self):
        with pytest.raises(AssertionError):
            quopri.needsquoting("a", False, False)


# ---------------------------------------------------------------------------
# quote
# ---------------------------------------------------------------------------

class TestQuote:
    def test_examples(self):
        assert quopri.quote(b"\x00") == b"=00"
        assert quopri.quote(b"A") == b"=41"
        assert quopri.quote(b"=") == b"=3D"
        assert quopri.quote(b"\xff") == b"=FF"

    def test_uppercase_two_digit_hex_for_all_bytes(self):
        for value in range(256):
            expected = b"=" + bytes(
                (quopri.HEX[value // 16], quopri.HEX[value % 16])
            )
            assert quopri.quote(bytes((value,))) == expected

    def test_exactly_three_bytes(self):
        assert len(quopri.quote(b"Z")) == 3
        assert quopri.quote(b"Z").startswith(b"=")

    def test_requires_single_byte(self):
        with pytest.raises(AssertionError):
            quopri.quote(b"ab")
        with pytest.raises(AssertionError):
            quopri.quote(b"")

    def test_requires_bytes(self):
        with pytest.raises(AssertionError):
            quopri.quote("a")


# ---------------------------------------------------------------------------
# ishex / unhex
# ---------------------------------------------------------------------------

class TestHexHelpers:
    def test_ishex_accepts_all_hex_digits(self):
        for c in b"0123456789abcdefABCDEF":
            assert quopri.ishex(bytes((c,))) is True

    def test_ishex_exhaustive(self):
        allowed = set(b"0123456789abcdefABCDEF")
        for value in range(256):
            assert quopri.ishex(bytes((value,))) is (value in allowed)

    def test_ishex_rejects_non_hex(self):
        for c in b"gG/:\x00 ~":
            assert quopri.ishex(bytes((c,))) is False

    def test_ishex_requires_bytes(self):
        with pytest.raises(AssertionError):
            quopri.ishex("a")

    def test_unhex_values(self):
        assert quopri.unhex(b"00") == 0
        assert quopri.unhex(b"0a") == 10
        assert quopri.unhex(b"FF") == 255
        assert quopri.unhex(b"ff") == 255
        assert quopri.unhex(b"7f") == 127

    def test_unhex_mixed_case(self):
        assert quopri.unhex(b"aB") == quopri.unhex(b"Ab") == 0xAB

    def test_unhex_single_digit(self):
        assert quopri.unhex(b"F") == 15
        assert quopri.unhex(b"0") == 0

    def test_unhex_all_byte_pairs(self):
        for hi in b"0123456789abcdef":
            for lo in b"0123456789ABCDEF":
                expected = int(bytes((hi, lo)), 16)
                assert quopri.unhex(bytes((hi, lo))) == expected

    def test_unhex_rejects_non_hex(self):
        with pytest.raises(AssertionError):
            quopri.unhex(b"zz")


# ---------------------------------------------------------------------------
# encodestring (default / binascii-backed behaviour)
# ---------------------------------------------------------------------------

class TestEncodeString:
    def test_returns_bytes(self):
        assert isinstance(quopri.encodestring(b"abc"), bytes)

    def test_plain_ascii_unchanged(self):
        assert quopri.encodestring(b"abc") == b"abc"
        assert quopri.encodestring(b"hello world") == b"hello world"

    def test_empty(self):
        assert quopri.encodestring(b"") == b""

    def test_equals_is_quoted(self):
        assert quopri.encodestring(b"=") == b"=3D"
        assert quopri.encodestring(b"a=b") == b"a=3Db"

    def test_high_bytes_quoted_uppercase(self):
        assert quopri.encodestring(b"caf\xc3\xa9") == b"caf=C3=A9"

    def test_control_bytes_quoted(self):
        assert quopri.encodestring(b"\x00\x01") == b"=00=01"

    def test_trailing_space_is_quoted(self):
        assert quopri.encodestring(b"a ") == b"a=20"
        assert quopri.encodestring(b"a \n") == b"a=20\n"

    def test_trailing_tab_is_quoted(self):
        assert quopri.encodestring(b"a\t\n") == b"a=09\n"

    def test_embedded_whitespace_not_quoted_by_default(self):
        assert quopri.encodestring(b"a b") == b"a b"
        assert quopri.encodestring(b"a\tb") == b"a\tb"

    def test_quotetabs_quotes_embedded_tabs(self):
        assert quopri.encodestring(b"a\tb", quotetabs=True) == b"a=09b"

    def test_quotetabs_quotes_embedded_spaces(self):
        assert quopri.encodestring(b"a b", quotetabs=True) == b"a=20b"

    def test_lone_dot_is_encoded(self):
        assert quopri.encodestring(b".") == b"=2E"

    def test_dot_within_line_not_encoded(self):
        assert quopri.encodestring(b"a.b") == b"a.b"
        assert quopri.encodestring(b"..") == b".."

    def test_dot_only_line_is_encoded(self):
        assert quopri.encodestring(b"a\n.\nb") == b"a\n=2E\nb"
        assert quopri.encodestring(b".\n.\n") == b"=2E\n=2E\n"

    def test_newlines_preserved(self):
        assert quopri.encodestring(b"a\nb") == b"a\nb"
        assert quopri.encodestring(b"a\nb\n") == b"a\nb\n"

    def test_trailing_space_only_line_is_quoted(self):
        assert quopri.encodestring(b"a\n \nb") == b"a\n=20\nb"

    def test_single_byte_stay_set_matches_rule(self):
        # A lone CR is treated as a line terminator by binascii, in addition to
        # the printable characters and newline that survive unquoted.
        expected = (PRINTABLE - {ord("."), ord("=")}) | {0x0A, 0x0D}
        actual = {
            value
            for value in range(256)
            if quopri.encodestring(bytes((value,))) == bytes((value,))
        }
        assert actual == expected

    @pytest.mark.parametrize("data", FIXED_CORPUS)
    def test_roundtrip(self, data):
        assert quopri.decodestring(quopri.encodestring(data)) == data

    def test_random_roundtrip_and_line_length(self):
        rng = random.Random(20240607)
        for _ in range(100):
            # Bare CR is a line terminator for the binascii encoder and gets
            # normalised by the decoder, so it is excluded from the strict
            # byte-for-byte roundtrip.
            data = bytes(
                b
                for b in (rng.randrange(256) for _ in range(rng.randrange(0, 400)))
                if b != 0x0D
            )
            encoded = quopri.encodestring(data)
            assert quopri.decodestring(encoded) == data
            for line in encoded.split(b"\n"):
                # A soft-break segment can gain two bytes when its final
                # whitespace byte is expanded to an "=XX" escape.
                assert len(line) <= quopri.MAXLINESIZE + 2

    def test_whitespace_free_lines_respect_maxlinesize(self):
        for length in range(0, 250):
            encoded = quopri.encodestring(b"x" * length)
            for line in encoded.split(b"\n"):
                assert len(line) <= quopri.MAXLINESIZE

    def test_no_encoded_line_ends_with_raw_whitespace(self):
        rng = random.Random(99)
        for _ in range(50):
            data = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 300)))
            for line in quopri.encodestring(data).split(b"\n"):
                assert line[-1:] not in (b" ", b"\t")


# ---------------------------------------------------------------------------
# Header (RFC 1522) encoding
# ---------------------------------------------------------------------------

class TestHeaderEncoding:
    def test_space_becomes_underscore(self):
        assert quopri.encodestring(b"a b", header=True) == b"a_b"
        assert quopri.encodestring(b"a  b", header=True) == b"a__b"

    def test_underscore_is_escaped(self):
        assert quopri.encodestring(b"a_b", header=True) == b"a=5Fb"

    def test_header_roundtrip(self):
        for data in [b"a b", b"a_b", b" _ ", b"a  b", b"plain", b"tab\there"]:
            encoded = quopri.encodestring(data, header=True)
            assert quopri.decodestring(encoded, header=True) == data

    def test_header_off_leaves_underscore(self):
        assert quopri.encodestring(b"a_b") == b"a_b"


# ---------------------------------------------------------------------------
# Line length / soft line breaks
# ---------------------------------------------------------------------------

class TestLineLength:
    @pytest.mark.parametrize("length", [0, 1, 75, 76, 77, 78, 151, 152, 153, 300])
    def test_lines_never_exceed_maxlinesize(self, length):
        encoded = quopri.encodestring(b"x" * length)
        for line in encoded.split(b"\n"):
            assert len(line) <= quopri.MAXLINESIZE

    def test_long_line_gets_soft_break(self):
        encoded = quopri.encodestring(b"x" * 100)
        assert b"=\n" in encoded
        assert quopri.decodestring(encoded) == b"x" * 100

    def test_short_line_has_no_soft_break(self):
        assert b"=\n" not in quopri.encodestring(b"x" * 10)

    def test_soft_break_stitching(self):
        assert quopri.decodestring(b"abc=\ndef") == b"abcdef"
        assert quopri.decodestring(b"abc=\r\ndef") == b"abcdef"

    def test_hard_equals_not_confused_with_soft_break(self):
        assert quopri.decodestring(b"abc=3D\ndef") == b"abc=\ndef"


# ---------------------------------------------------------------------------
# decodestring (default / binascii-backed behaviour)
# ---------------------------------------------------------------------------

class TestDecodeString:
    def test_returns_bytes(self):
        assert isinstance(quopri.decodestring(b"=41"), bytes)

    def test_plain_text_unchanged(self):
        assert quopri.decodestring(b"abc") == b"abc"

    def test_empty(self):
        assert quopri.decodestring(b"") == b""

    def test_hex_escape_uppercase(self):
        assert quopri.decodestring(b"=41") == b"A"
        assert quopri.decodestring(b"=4A") == b"J"

    def test_hex_escape_lowercase(self):
        assert quopri.decodestring(b"=4a") == b"J"
        assert quopri.decodestring(b"=3d") == b"="

    def test_hex_escape_high_byte(self):
        assert quopri.decodestring(b"=C3=A9") == b"\xc3\xa9"

    def test_escaped_equals_roundtrip(self):
        assert quopri.decodestring(b"a=3Db") == b"a=b"
        assert quopri.decodestring(b"a=3Db=3Dc") == b"a=b=c"

    def test_embedded_escapes(self):
        assert quopri.decodestring(b"=00=01") == b"\x00\x01"

    def test_double_escape_is_literal_equals(self):
        assert quopri.decodestring(b"==") == b"="

    def test_malformed_escapes_preserved(self):
        assert quopri.decodestring(b"=ZZ") == b"=ZZ"
        assert quopri.decodestring(b"=G1") == b"=G1"
        assert quopri.decodestring(b"=3G") == b"=3G"
        assert quopri.decodestring(b"=4") == b"=4"
        assert quopri.decodestring(b"x=\x00") == b"x=\x00"

    def test_trailing_equals_handling(self):
        assert quopri.decodestring(b"a=") == b"a"
        assert quopri.decodestring(b"=") == b""
        assert quopri.decodestring(b"abc=3D") == b"abc="

    def test_trailing_space_before_newline_not_treated_as_escape(self):
        assert quopri.decodestring(b"a= \n") == b"a= \n"

    def test_soft_break_at_end_of_line(self):
        assert quopri.decodestring(b"a=\n") == b"a"

    def test_header_underscore_decoding(self):
        assert quopri.decodestring(b"a_b", header=True) == b"a b"
        assert quopri.decodestring(b"a_b", header=False) == b"a_b"
        assert quopri.decodestring(b"a=5Fb", header=True) == b"a_b"

    @pytest.mark.parametrize("data", FIXED_CORPUS)
    def test_encode_decode_identity(self, data):
        assert quopri.decodestring(quopri.encodestring(data)) == data


# ---------------------------------------------------------------------------
# Binary file-object API: encode() / decode()
# ---------------------------------------------------------------------------

class TestFileObjectAPI:
    @pytest.mark.parametrize("data", FIXED_CORPUS)
    def test_encode_matches_encodestring(self, data):
        out = io.BytesIO()
        result = quopri.encode(io.BytesIO(data), out, False)
        assert result is None
        assert out.getvalue() == quopri.encodestring(data)

    @pytest.mark.parametrize("data", FIXED_CORPUS)
    def test_decode_matches_decodestring(self, data):
        encoded = quopri.encodestring(data)
        out = io.BytesIO()
        result = quopri.decode(io.BytesIO(encoded), out)
        assert result is None
        assert out.getvalue() == quopri.decodestring(encoded)

    def test_encode_decode_roundtrip_through_files(self):
        data = b"Some text with = and \t and high \xff bytes\nsecond line\n"
        encoded = io.BytesIO()
        quopri.encode(io.BytesIO(data), encoded, False)
        decoded = io.BytesIO()
        quopri.decode(io.BytesIO(encoded.getvalue()), decoded)
        assert decoded.getvalue() == data

    def test_encode_quotetabs_flag(self):
        out = io.BytesIO()
        quopri.encode(io.BytesIO(b"a\tb"), out, True)
        assert out.getvalue() == b"a=09b"

    def test_encode_header_flag(self):
        out = io.BytesIO()
        quopri.encode(io.BytesIO(b"a b"), out, False, header=True)
        assert out.getvalue() == b"a_b"

    def test_decode_header_flag(self):
        out = io.BytesIO()
        quopri.decode(io.BytesIO(b"a_b"), out, header=True)
        assert out.getvalue() == b"a b"

    def test_encode_requires_quotetabs_argument(self):
        with pytest.raises(TypeError):
            quopri.encode(io.BytesIO(b"x"), io.BytesIO())

    def test_encode_empty_input_writes_nothing(self):
        out = io.BytesIO()
        quopri.encode(io.BytesIO(b""), out, False)
        assert out.getvalue() == b""

    def test_decode_empty_input_writes_nothing(self):
        out = io.BytesIO()
        quopri.decode(io.BytesIO(b""), out)
        assert out.getvalue() == b""


# ---------------------------------------------------------------------------
# Pure-Python fallback branches (b2a_qp / a2b_qp unavailable)
# ---------------------------------------------------------------------------

class TestPurePythonEncode:
    def test_plain_ascii(self, pure_encode):
        assert pure_encode.encodestring(b"abc") == b"abc"

    def test_empty(self, pure_encode):
        assert pure_encode.encodestring(b"") == b""

    def test_equals_quoted(self, pure_encode):
        assert pure_encode.encodestring(b"a=b") == b"a=3Db"

    def test_high_bytes(self, pure_encode):
        assert pure_encode.encodestring(b"caf\xc3\xa9") == b"caf=C3=A9"

    def test_trailing_space_quoted(self, pure_encode):
        assert pure_encode.encodestring(b"a ") == b"a=20"
        assert pure_encode.encodestring(b"a \n") == b"a=20\n"

    def test_trailing_tab_quoted(self, pure_encode):
        assert pure_encode.encodestring(b"a\t\n") == b"a=09\n"

    def test_embedded_whitespace_untouched(self, pure_encode):
        assert pure_encode.encodestring(b"a b") == b"a b"
        assert pure_encode.encodestring(b"a\tb") == b"a\tb"

    def test_quotetabs_flag(self, pure_encode):
        assert pure_encode.encodestring(b"a\tb", quotetabs=True) == b"a=09b"

    def test_lone_dot_encoded(self, pure_encode):
        assert pure_encode.encodestring(b".") == b"=2E"
        assert pure_encode.encodestring(b"a\n.\nb") == b"a\n=2E\nb"

    def test_carriage_return_is_quoted(self, pure_encode):
        # The fallback does not special-case CR as a line terminator.
        assert pure_encode.encodestring(b"\r") == b"=0D"
        assert pure_encode.encodestring(b"a\rb") == b"a=0Db"

    def test_newline_preserved(self, pure_encode):
        assert pure_encode.encodestring(b"a\nb") == b"a\nb"
        assert pure_encode.encodestring(b"\n") == b"\n"

    def test_single_byte_stay_set_matches_rule(self, pure_encode):
        expected = (PRINTABLE - {ord("."), ord("=")}) | {0x0A}
        actual = {
            value
            for value in range(256)
            if pure_encode.encodestring(bytes((value,))) == bytes((value,))
        }
        assert actual == expected

    def test_line_length_limit(self, pure_encode):
        encoded = pure_encode.encodestring(b"x" * 200)
        for line in encoded.split(b"\n"):
            assert len(line) <= pure_encode.MAXLINESIZE
        assert b"=\n" in encoded
        assert pure_encode.decodestring(encoded) == b"x" * 200

    def test_file_api_uses_fallback(self, pure_encode):
        out = io.BytesIO()
        pure_encode.encode(io.BytesIO(b"a=b\n"), out, False)
        assert out.getvalue() == b"a=3Db\n"


class TestPurePythonDecode:
    def test_plain_text(self, pure_decode):
        assert pure_decode.decodestring(b"abc") == b"abc"

    def test_hex_escapes(self, pure_decode):
        assert pure_decode.decodestring(b"=41") == b"A"
        assert pure_decode.decodestring(b"=4a") == b"J"

    def test_escaped_equals(self, pure_decode):
        assert pure_decode.decodestring(b"a=3Db") == b"a=b"

    def test_double_escape(self, pure_decode):
        assert pure_decode.decodestring(b"==") == b"="

    def test_malformed_escape_preserved(self, pure_decode):
        assert pure_decode.decodestring(b"=ZZ") == b"=ZZ"
        assert pure_decode.decodestring(b"=4") == b"=4"

    def test_trailing_equals_is_preserved(self, pure_decode):
        # Divergence from the binascii backend, which drops the lone '='.
        assert pure_decode.decodestring(b"a=") == b"a="

    def test_soft_break_at_end_of_line(self, pure_decode):
        assert pure_decode.decodestring(b"a=\n") == b"a"

    def test_trailing_whitespace_stripped(self, pure_decode):
        assert pure_decode.decodestring(b"x \n") == b"x\n"
        assert pure_decode.decodestring(b"x\t\r\n") == b"x\n"

    def test_carriage_return_normalized(self, pure_decode):
        assert pure_decode.decodestring(b"x\r\n") == b"x\n"

    def test_escaped_byte_before_newline(self, pure_decode):
        assert pure_decode.decodestring(b"=41 \n") == b"A\n"

    def test_header_underscore(self, pure_decode):
        assert pure_decode.decodestring(b"a_b", header=True) == b"a b"
        assert pure_decode.decodestring(b"a_b", header=False) == b"a_b"

    def test_multiline_output(self, pure_decode):
        assert pure_decode.decodestring(b"a\nb\n") == b"a\nb\n"

    def test_file_api_uses_fallback(self, pure_decode):
        out = io.BytesIO()
        pure_decode.decode(io.BytesIO(b"a=3Db\n"), out)
        assert out.getvalue() == b"a=b\n"


class TestMixedBackends:
    def test_pure_encode_default_decode(self, pure_encode):
        data = b"line with = and \xff\n"
        assert quopri.decodestring(pure_encode.encodestring(data)) == data

    def test_default_encode_pure_decode(self, pure_decode):
        data = b"line with = and \xff\n"
        assert pure_decode.decodestring(quopri.encodestring(data)) == data


# ---------------------------------------------------------------------------
# Command line interface: main()
# ---------------------------------------------------------------------------

class TestMainCli:
    def test_default_encodes_stdin(self, monkeypatch):
        stdout, _ = run_main(monkeypatch, ["quopri"], b"a=b\n")
        quopri.main()
        assert stdout.buffer.getvalue() == b"a=3Db\n"

    def test_explicit_dash_reads_stdin(self, monkeypatch):
        stdout, _ = run_main(monkeypatch, ["quopri", "-"], b"a=b\n")
        quopri.main()
        assert stdout.buffer.getvalue() == b"a=3Db\n"

    def test_decode_flag(self, monkeypatch):
        stdout, _ = run_main(monkeypatch, ["quopri", "-d"], b"a=3Db\n")
        quopri.main()
        assert stdout.buffer.getvalue() == b"a=b\n"

    def test_quote_tabs_flag(self, monkeypatch):
        stdout, _ = run_main(monkeypatch, ["quopri", "-t"], b"a\tb\n")
        quopri.main()
        assert stdout.buffer.getvalue() == b"a=09b\n"

    def test_tabs_and_decode_mutually_exclusive(self, monkeypatch):
        _, stderr = run_main(monkeypatch, ["quopri", "-t", "-d"], b"")
        with pytest.raises(SystemExit) as excinfo:
            quopri.main()
        assert excinfo.value.code == 2
        assert "-t and -d are mutually exclusive" in stderr.getvalue()

    def test_unknown_option_exits_with_usage(self, monkeypatch):
        _, stderr = run_main(monkeypatch, ["quopri", "-z"], b"")
        with pytest.raises(SystemExit) as excinfo:
            quopri.main()
        assert excinfo.value.code == 2
        assert "usage: quopri" in stderr.getvalue()

    def test_unopenable_file_reports_error_and_exits(self, monkeypatch):
        _, stderr = run_main(monkeypatch, ["quopri", "__missing_quopri_file__.bin"], b"")
        with pytest.raises(SystemExit) as excinfo:
            quopri.main()
        assert excinfo.value.code == 1
        assert "__missing_quopri_file__.bin" in stderr.getvalue()


# ---------------------------------------------------------------------------
# Stronger cross-cutting invariants
# ---------------------------------------------------------------------------

class TestStrongerInvariants:
    def test_all_bytes_roundtrip(self):
        data = bytes(range(256))
        assert quopri.decodestring(quopri.encodestring(data)) == data

    def test_exhaustive_hex_escape_decoding(self):
        hexdigits = b"0123456789ABCDEF"
        for value in range(256):
            upper = b"=" + bytes((hexdigits[value // 16], hexdigits[value % 16]))
            lower = upper.lower()
            assert quopri.decodestring(upper) == bytes((value,))
            assert quopri.decodestring(lower) == bytes((value,))

    def test_full_alphabet_encoding_only_leaves_safe_bytes(self):
        encoded = quopri.encodestring(bytes(range(256)))
        assert quopri.decodestring(encoded) == bytes(range(256))
        for line in encoded.split(b"\n"):
            assert line[-1:] not in (b" ", b"\t")

    def test_first_physical_line_is_full_width(self):
        encoded = quopri.encodestring(b"x" * 200)
        first = encoded.split(b"\n")[0]
        assert first == b"x" * 75 + b"="
        assert len(first) == quopri.MAXLINESIZE

    def test_every_non_final_physical_line_is_a_soft_break(self):
        encoded = quopri.encodestring(b"y" * 500)
        lines = encoded.split(b"\n")
        assert len(lines) > 2
        assert all(line.endswith(b"=") for line in lines[:-1])

    @pytest.mark.parametrize("data", FIXED_CORPUS)
    def test_header_roundtrip_over_corpus(self, data):
        encoded = quopri.encodestring(data, header=True)
        assert quopri.decodestring(encoded, header=True) == data

    def test_multiline_decoding_preserves_line_structure(self):
        assert quopri.decodestring(b"one\ntwo\nthree\n") == b"one\ntwo\nthree\n"
        assert quopri.decodestring(b"one\ntwo") == b"one\ntwo"

    def test_unhex_folds_multiple_digits(self):
        assert quopri.unhex(b"4142") == 0x4142
        assert quopri.unhex(b"00") == 0

    def test_hex_helpers_empty_input(self):
        assert quopri.ishex(b"") is False
        assert quopri.unhex(b"") == 0

    def test_uppercase_and_lowercase_escapes_are_equivalent(self):
        assert quopri.decodestring(b"=C3=A9") == quopri.decodestring(b"=c3=a9")

    def test_escaped_newline_is_a_literal_newline(self):
        assert quopri.decodestring(b"=0A") == b"\n"
        assert quopri.decodestring(b"=0D") == b"\r"

    def test_pure_decode_extra_escapes(self, pure_decode):
        assert pure_decode.decodestring(b"=0D\n") == b"\r\n"
        assert pure_decode.decodestring(b"a=3d") == b"a="
        assert pure_decode.decodestring(b"=41=42") == b"AB"

    def test_pure_quotetabs_quotes_spaces(self, pure_encode):
        assert pure_encode.encodestring(b"a b", quotetabs=True) == b"a=20b"


# ---------------------------------------------------------------------------
# Backend selection / delegation
# ---------------------------------------------------------------------------

class TestBackendDelegation:
    def test_encodestring_delegates_to_b2a_qp(self, monkeypatch):
        seen = {}

        def fake(data, quotetabs=False, header=False):
            seen["args"] = (data, quotetabs, header)
            return b"<encoded>"

        monkeypatch.setattr(quopri, "b2a_qp", fake)
        assert quopri.encodestring(b"abc", quotetabs=True, header=True) == b"<encoded>"
        assert seen["args"] == (b"abc", True, True)

    def test_encode_delegates_to_b2a_qp(self, monkeypatch):
        seen = {}

        def fake(data, quotetabs=False, header=False):
            seen["args"] = (data, quotetabs, header)
            return b"<encoded>"

        monkeypatch.setattr(quopri, "b2a_qp", fake)
        out = io.BytesIO()
        quopri.encode(io.BytesIO(b"abc"), out, True, header=True)
        assert out.getvalue() == b"<encoded>"
        assert seen["args"] == (b"abc", True, True)

    def test_decodestring_delegates_to_a2b_qp(self, monkeypatch):
        seen = {}

        def fake(data, header=False):
            seen["args"] = (data, header)
            return b"<decoded>"

        monkeypatch.setattr(quopri, "a2b_qp", fake)
        assert quopri.decodestring(b"=41", header=True) == b"<decoded>"
        assert seen["args"] == (b"=41", True)

    def test_decode_delegates_to_a2b_qp(self, monkeypatch):
        seen = {}

        def fake(data, header=False):
            seen["args"] = (data, header)
            return b"<decoded>"

        monkeypatch.setattr(quopri, "a2b_qp", fake)
        out = io.BytesIO()
        quopri.decode(io.BytesIO(b"=41"), out, header=True)
        assert out.getvalue() == b"<decoded>"
        assert seen["args"] == (b"=41", True)

    def test_encodestring_falls_back_when_b2a_qp_missing(self, monkeypatch):
        monkeypatch.setattr(quopri, "b2a_qp", None)
        assert quopri.encodestring(b"a=b") == b"a=3Db"

    def test_decodestring_falls_back_when_a2b_qp_missing(self, monkeypatch):
        monkeypatch.setattr(quopri, "a2b_qp", None)
        assert quopri.decodestring(b"a=3Db") == b"a=b"

    def test_header_lone_space_binascii(self):
        # The binascii encoder always quotes a trailing space, even in headers.
        assert quopri.encodestring(b" ", header=True) == b"=20"

    def test_header_lone_space_pure_python(self, pure_encode):
        # The fallback maps the space to an underscore before the trailing
        # whitespace check runs.
        assert pure_encode.encodestring(b" ", header=True) == b"_"

    def test_encode_does_not_close_streams(self):
        inp = io.BytesIO(b"a=b")
        out = io.BytesIO()
        quopri.encode(inp, out, False)
        assert not inp.closed and not out.closed
        assert inp.read() == b""

    def test_decode_does_not_close_streams(self):
        inp = io.BytesIO(b"a=3Db")
        out = io.BytesIO()
        quopri.decode(inp, out)
        assert not inp.closed and not out.closed
        assert inp.read() == b""

    def test_pure_encode_multiple_lines(self, pure_encode):
        assert pure_encode.encodestring(b"one\ntwo\n") == b"one\ntwo\n"

    def test_pure_encode_trailing_space_only_line(self, pure_encode):
        assert pure_encode.encodestring(b"a\n \nb") == b"a\n=20\nb"

    def test_pure_encode_soft_break_stitching_roundtrip(self, pure_python):
        data = b"x" * 300
        assert pure_python.decodestring(pure_python.encodestring(data)) == data
