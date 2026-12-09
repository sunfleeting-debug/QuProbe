"""Comprehensive, deterministic pytest suite for the stdlib ``quopri`` module.

The module under test is the *installed* ``quopri`` package.  These tests never
import the read-only reference copy (``target_source_readonly``); they only use
the real ``quopri`` module and, for the CLI, a subprocess invoking
``python -m quopri``.
"""

import io
import random
import subprocess
import sys

import pytest

import quopri


# ---------------------------------------------------------------------------
# Module-level metadata and constants
# ---------------------------------------------------------------------------
class TestModuleSurface:
    def test_public_api_is_exactly_the_documented_set(self):
        assert set(quopri.__all__) == {"encode", "decode", "encodestring", "decodestring"}
        for name in quopri.__all__:
            assert callable(getattr(quopri, name))

    def test_constants(self):
        assert quopri.ESCAPE == b"="
        assert quopri.MAXLINESIZE == 76
        assert quopri.HEX == b"0123456789ABCDEF"
        assert quopri.EMPTYSTRING == b""

    def test_hex_table_has_sixteen_distinct_symbols(self):
        assert len(quopri.HEX) == 16
        assert len(set(quopri.HEX)) == 16
        # Each nybble maps to a distinct printable ASCII byte.
        assert all(0x30 <= b <= 0x46 for b in quopri.HEX)


# ---------------------------------------------------------------------------
# Low-level helpers: quote / needsquoting / ishex / unhex
# ---------------------------------------------------------------------------
class TestQuote:
    @pytest.mark.parametrize(
        "byte, expected",
        [(0x00, b"=00"), (0x7A, b"=7A"), (0xFF, b"=FF"), (0x0A, b"=0A"), (0x20, b"=20")],
    )
    def test_quote_single_byte(self, byte, expected):
        raw = bytes((byte,))
        result = quopri.quote(raw)
        assert result == expected
        # Every quoted form is an escape byte followed by two hex digits.
        assert result.startswith(quopri.ESCAPE)
        assert len(result) == 3
        assert all(quopri.ishex(bytes((c,))) for c in result[1:])

    def test_quote_uses_uppercase_hex(self):
        assert quopri.quote(b"\xaf") == b"=AF"

    @pytest.mark.parametrize("bad", [b"", b"ab", b"abc"])
    def test_quote_rejects_wrong_length(self, bad):
        with pytest.raises(AssertionError):
            quopri.quote(bad)

    def test_quote_rejects_non_bytes(self):
        with pytest.raises(AssertionError):
            quopri.quote("a")


class TestNeedsQuoting:
    def test_space_and_tab_depend_on_quotetabs(self):
        assert quopri.needsquoting(b" ", False, False) is False
        assert quopri.needsquoting(b" ", True, False) is True
        assert quopri.needsquoting(b"\t", False, False) is False
        assert quopri.needsquoting(b"\t", True, False) is True

    def test_underscore_depends_on_header(self):
        assert quopri.needsquoting(b"_", False, False) is False
        assert quopri.needsquoting(b"_", False, True) is True

    def test_equals_is_always_quoted(self):
        assert quopri.needsquoting(b"=", False, False) is True
        assert quopri.needsquoting(b"=", True, True) is True

    def test_plain_printable_bytes_are_not_quoted(self):
        for b in range(0x21, 0x7F):
            raw = bytes((b,))
            if raw in (b"=", b"_"):
                continue
            assert quopri.needsquoting(raw, False, False) is False

    def test_control_and_high_bytes_are_quoted(self):
        # Tab and space are governed by quotetabs, so they are excluded here.
        controls = [b for b in range(0x00, 0x20) if b not in (0x09,)]
        for b in controls + list(range(0x7F, 0x100)):
            raw = bytes((b,))
            assert quopri.needsquoting(raw, False, False) is True, b

    def test_quotetabs_does_not_affect_non_whitespace(self):
        assert quopri.needsquoting(b"A", True, False) is False
        assert quopri.needsquoting(b"\n", True, False) is True

    def test_requires_bytes(self):
        with pytest.raises(AssertionError):
            quopri.needsquoting(" ", False, False)


class TestHexHelpers:
    def test_ishex_accepts_all_valid_digits(self):
        for c in b"0123456789abcdefABCDEF":
            assert quopri.ishex(bytes((c,))) is True

    @pytest.mark.parametrize("c", [b"g", b"G", b"/", b":", b" ", b"\x00", b"z"])
    def test_ishex_rejects_invalid(self, c):
        assert quopri.ishex(c) is False

    def test_ishex_requires_bytes(self):
        with pytest.raises(AssertionError):
            quopri.ishex("a")

    @pytest.mark.parametrize(
        "text, value",
        [(b"00", 0), (b"0f", 15), (b"FF", 255), (b"ff", 255), (b"10", 16), (b"aB", 0xAB), (b"7", 7)],
    )
    def test_unhex_values(self, text, value):
        assert quopri.unhex(text) == value

    def test_unhex_matches_int_base16(self):
        for text in (b"00", b"7f", b"80", b"FF", b"1a2b", b"0000"):
            assert quopri.unhex(text) == int(text, 16)

    def test_unhex_rejects_non_hex(self):
        with pytest.raises(AssertionError):
            quopri.unhex(b"g0")


# ---------------------------------------------------------------------------
# encodestring
# ---------------------------------------------------------------------------
class TestEncodeString:
    def test_empty_input(self):
        assert quopri.encodestring(b"") == b""

    def test_plain_ascii_is_untouched(self):
        assert quopri.encodestring(b"hello world") == b"hello world"

    def test_equals_sign_is_quoted(self):
        assert quopri.encodestring(b"=") == b"=3D"
        assert quopri.encodestring(b"a=b") == b"a=3Db"

    def test_high_bytes_are_quoted(self):
        assert quopri.encodestring(b"\x00\x01\xff") == b"=00=01=FF"

    def test_preserves_embedded_newlines(self):
        assert quopri.encodestring(b"a\nb\n") == b"a\nb\n"
        assert quopri.encodestring(b"a\nb") == b"a\nb"

    def test_trailing_space_and_tab_always_quoted(self):
        assert quopri.encodestring(b"x ") == b"x=20"
        assert quopri.encodestring(b"x\t") == b"x=09"
        assert quopri.encodestring(b"  ") == b" =20"

    def test_embedded_space_not_quoted_by_default(self):
        assert quopri.encodestring(b"a b") == b"a b"

    def test_quotetabs_encodes_embedded_tabs_and_spaces(self):
        assert quopri.encodestring(b"a b\tc", quotetabs=True) == b"a=20b=09c"

    def test_header_encodes_space_as_underscore_and_underscore_as_escape(self):
        assert quopri.encodestring(b"a b", header=True) == b"a_b"
        assert quopri.encodestring(b"a_b", header=True) == b"a=5Fb"
        assert quopri.encodestring(b"hello world_foo", header=True) == b"hello_world=5Ffoo"

    def test_accepts_bytearray_and_memoryview_like_bytes(self):
        # b2a_qp accepts buffer objects; both should equal the bytes result.
        assert quopri.encodestring(bytearray(b"\x00a")) == quopri.encodestring(b"\x00a")

    def test_long_line_is_soft_wrapped_with_equals(self):
        encoded = quopri.encodestring(b"a" * 200)
        assert b"=\n" in encoded
        # Reassembling the soft breaks must recover the original.
        assert quopri.decodestring(encoded) == b"a" * 200

    def test_no_physical_line_exceeds_maxlinesize(self):
        for payload in (b"a" * 200, bytes(range(256)) * 3, b"x " * 100):
            encoded = quopri.encodestring(payload)
            for line in encoded.split(b"\n"):
                assert len(line) <= quopri.MAXLINESIZE

    def test_encoded_uses_only_safe_characters_per_line(self):
        encoded = quopri.encodestring(bytes(range(256)))
        # Each physical line holds printable ASCII (plus "=" escapes); a bare
        # carriage return may survive as part of a CR line ending.
        for line in encoded.split(b"\n"):
            assert all(0x20 <= b <= 0x7E or b == 0x0D for b in line)

    def test_dot_at_line_start_is_quoted(self):
        assert quopri.encodestring(b".") == b"=2E"


# ---------------------------------------------------------------------------
# decodestring
# ---------------------------------------------------------------------------
class TestDecodeString:
    def test_empty_input(self):
        assert quopri.decodestring(b"") == b""

    def test_plain_ascii_passthrough(self):
        assert quopri.decodestring(b"hello world") == b"hello world"

    def test_escaped_space_and_hex(self):
        assert quopri.decodestring(b"a=20b") == b"a b"
        assert quopri.decodestring(b"=00=01=FF") == b"\x00\x01\xFF"
        assert quopri.decodestring(b"=3D") == b"="

    def test_hex_accepts_lower_and_upper_case(self):
        assert quopri.decodestring(b"=3d") == b"="
        assert quopri.decodestring(b"=3D") == b"="
        assert quopri.decodestring(b"=ff") == b"\xff"

    def test_soft_line_break_is_removed(self):
        assert quopri.decodestring(b"a=\nb") == b"ab"

    def test_double_escape_is_literal_equals(self):
        assert quopri.decodestring(b"a==b") == b"a=b"
        assert quopri.decodestring(b"==") == b"="

    def test_bad_escape_sequences_are_left_intact(self):
        assert quopri.decodestring(b"a=zb") == b"a=zb"
        assert quopri.decodestring(b"=g0") == b"=g0"
        assert quopri.decodestring(b"=0") == b"=0"

    def test_trailing_escape_without_newline_is_dropped(self):
        assert quopri.decodestring(b"abc=") == b"abc"

    def test_trailing_escape_before_newline_consumes_newline(self):
        assert quopri.decodestring(b"abc=\ndef") == b"abcdef"

    def test_header_mode_decodes_underscore_as_space(self):
        assert quopri.decodestring(b"a_b", header=True) == b"a b"
        assert quopri.decodestring(b"a=5Fb", header=True) == b"a_b"

    def test_header_mode_off_keeps_underscore(self):
        assert quopri.decodestring(b"a_b", header=False) == b"a_b"

    def test_non_escaping_input_preserves_trailing_newline(self):
        assert quopri.decodestring(b"foo\n") == b"foo\n"


# ---------------------------------------------------------------------------
# Streaming encode / decode with binary file objects
# ---------------------------------------------------------------------------
class TestStreaming:
    def test_encode_writes_to_output_file(self):
        out = io.BytesIO()
        quopri.encode(io.BytesIO(b"hello world"), out, quotetabs=False)
        assert out.getvalue() == b"hello world"

    def test_encode_returns_none(self):
        out = io.BytesIO()
        assert quopri.encode(io.BytesIO(b"x"), out, quotetabs=False) is None

    def test_encode_matches_encodestring(self):
        payload = b"some = text with\x00 high bytes and a trailing space "
        out = io.BytesIO()
        quopri.encode(io.BytesIO(payload), out, quotetabs=False)
        assert out.getvalue() == quopri.encodestring(payload)

    def test_encode_header_flag_matches_encodestring(self):
        out = io.BytesIO()
        quopri.encode(io.BytesIO(b"a b_c"), out, quotetabs=False, header=True)
        assert out.getvalue() == quopri.encodestring(b"a b_c", header=True)

    def test_decode_writes_to_output_file(self):
        out = io.BytesIO()
        quopri.decode(io.BytesIO(b"hello=20world"), out)
        assert out.getvalue() == b"hello world"

    def test_decode_matches_decodestring(self):
        payload = b"a=3Db=20c=\nd=zz"
        out = io.BytesIO()
        quopri.decode(io.BytesIO(payload), out)
        assert out.getvalue() == quopri.decodestring(payload)

    def test_decode_header_flag_matches_decodestring(self):
        out = io.BytesIO()
        quopri.decode(io.BytesIO(b"a_b"), out, header=True)
        assert out.getvalue() == quopri.decodestring(b"a_b", header=True)

    def test_encode_then_decode_through_streams(self):
        payload = b"line one\nline two with = and \xff bytes\n"
        enc = io.BytesIO()
        quopri.encode(io.BytesIO(payload), enc, quotetabs=False)
        dec = io.BytesIO()
        quopri.decode(io.BytesIO(enc.getvalue()), dec)
        assert dec.getvalue() == payload


# ---------------------------------------------------------------------------
# Round-trip invariants (deterministic property style)
# ---------------------------------------------------------------------------
class TestRoundTrip:
    @pytest.mark.parametrize("quotetabs", [False, True])
    def test_random_bytes_roundtrip(self, quotetabs):
        rnd = random.Random(20240101)
        for _ in range(150):
            data = bytes(rnd.randrange(256) for _ in range(rnd.randint(0, 64)))
            encoded = quopri.encodestring(data, quotetabs=quotetabs)
            assert quopri.decodestring(encoded) == data

    def test_random_bytes_roundtrip_header(self):
        rnd = random.Random(4242)
        for _ in range(150):
            data = bytes(rnd.randrange(256) for _ in range(rnd.randint(0, 48)))
            encoded = quopri.encodestring(data, header=True)
            assert quopri.decodestring(encoded, header=True) == data

    def test_text_and_newlines_roundtrip(self):
        samples = [
            b"",
            b"The quick brown fox jumps over the lazy dog.",
            b"a=b=c",
            b"trailing space ",
            b"trailing tab\t",
            b"\r\n",
            b"line1\nline2\nline3",
            b"caf\xc3\xa9 \xe2\x9c\x93",
            bytes(range(256)),
        ]
        for s in samples:
            assert quopri.decodestring(quopri.encodestring(s)) == s

    def test_long_payload_roundtrip(self):
        data = (b"0123456789abcdef" * 40) + b" tail trailing space "
        assert quopri.decodestring(quopri.encodestring(data)) == data

    def test_all_single_bytes_roundtrip(self):
        for b in range(256):
            raw = bytes((b,))
            assert quopri.decodestring(quopri.encodestring(raw)) == raw, b

    def test_idempotent_decoding_of_plain_ascii(self):
        for s in (b"", b"abc", b"hello world", b"x" * 100):
            assert quopri.decodestring(s) == s


# ---------------------------------------------------------------------------
# CLI (``python -m quopri``)
# ---------------------------------------------------------------------------
def _run_cli(args, stdin=b""):
    return subprocess.run(
        [sys.executable, "-m", "quopri", *args],
        input=stdin,
        capture_output=True,
    )


class TestCommandLine:
    def test_default_action_is_encode_from_stdin(self):
        result = _run_cli([], stdin=b"a=b")
        assert result.returncode == 0
        assert result.stdout == b"a=3Db"

    def test_decode_flag(self):
        result = _run_cli(["-d"], stdin=b"a=3Db")
        assert result.returncode == 0
        assert result.stdout == b"a=b"

    def test_quote_tabs_flag(self):
        result = _run_cli(["-t"], stdin=b"a b")
        assert result.returncode == 0
        assert result.stdout == b"a=20b"

    def test_tabs_and_decode_are_mutually_exclusive(self):
        result = _run_cli(["-t", "-d"], stdin=b"x")
        assert result.returncode == 2
        assert b"mutually exclusive" in result.stderr

    def test_unknown_option_reports_usage(self):
        result = _run_cli(["-x"], stdin=b"x")
        assert result.returncode == 2
        assert b"usage" in result.stderr.lower()

    def test_missing_file_reports_error_and_nonzero_status(self):
        result = _run_cli(["definitely_missing_file_xyz"], stdin=b"")
        assert result.returncode == 1
        assert b"can't open" in result.stderr

    def test_encode_decode_roundtrip_via_cli(self):
        enc = _run_cli([], stdin=b"hello world with = sign")
        assert enc.returncode == 0
        dec = _run_cli(["-d"], stdin=enc.stdout)
        assert dec.returncode == 0
        assert dec.stdout == b"hello world with = sign"


# ---------------------------------------------------------------------------
# Encoding length boundaries and combined flags
# ---------------------------------------------------------------------------
class TestLineLengthBoundaries:
    def test_line_at_max_length_has_no_soft_break(self):
        encoded = quopri.encodestring(b"a" * quopri.MAXLINESIZE)
        assert b"=\n" not in encoded
        assert len(encoded) == quopri.MAXLINESIZE

    def test_line_over_max_length_gets_soft_break(self):
        encoded = quopri.encodestring(b"a" * (quopri.MAXLINESIZE + 1))
        assert b"=\n" in encoded
        assert quopri.decodestring(encoded) == b"a" * (quopri.MAXLINESIZE + 1)

    @pytest.mark.parametrize("n", [1, 40, 75, 76, 77, 152, 153, 154])
    def test_every_physical_line_is_bounded(self, n):
        encoded = quopri.encodestring(b"b" * n)
        assert all(len(line) <= quopri.MAXLINESIZE for line in encoded.split(b"\n"))

    def test_soft_break_marker_is_the_escape_byte(self):
        encoded = quopri.encodestring(b"c" * 200)
        for line in encoded.split(b"\n")[:-1]:
            assert line.endswith(quopri.ESCAPE)
            assert len(line) == quopri.MAXLINESIZE

    def test_quotetabs_and_header_combined(self):
        assert quopri.encodestring(b"a b\tc_d", quotetabs=True, header=True) == (
            b"a=20b=09c=5Fd"
        )


class TestDecodeEdgeCases:
    def test_single_trailing_hex_digit_is_not_decoded(self):
        assert quopri.decodestring(b"a=4") == b"a=4"
        assert quopri.decodestring(b"a=4g") == b"a=4g"

    def test_escape_at_line_end_without_newline(self):
        # An "=" at the very end of the stream with no newline is dropped.
        assert quopri.decodestring(b"abc=") == b"abc"

    def test_only_escape_byte(self):
        assert quopri.decodestring(b"=") == b""

    def test_hex_escape_of_escape_byte(self):
        assert quopri.decodestring(b"=3D") == b"="
        assert quopri.decodestring(b"=3d") == b"="

    def test_multiple_soft_breaks_collapse(self):
        assert quopri.decodestring(b"a=\nb=\nc") == b"abc"


# ---------------------------------------------------------------------------
# CLI with real on-disk input files (self-created temp files only)
# ---------------------------------------------------------------------------
class TestCommandLineFiles:
    def test_encode_from_file_argument(self, tmp_path):
        path = tmp_path / "input.bin"
        path.write_bytes(b"a=b file input\x00")
        result = _run_cli([str(path)])
        assert result.returncode == 0
        assert result.stdout == b"a=3Db file input=00"

    def test_decode_from_file_argument(self, tmp_path):
        path = tmp_path / "encoded.bin"
        path.write_bytes(b"a=3Db file input=00")
        result = _run_cli(["-d", str(path)])
        assert result.returncode == 0
        assert result.stdout == b"a=b file input\x00"

    def test_multiple_files_processed_in_order(self, tmp_path):
        p1 = tmp_path / "one.bin"
        p2 = tmp_path / "two.bin"
        p1.write_bytes(b"a=")
        p2.write_bytes(b"b=")
        result = _run_cli([str(p1), str(p2)])
        assert result.returncode == 0
        assert result.stdout == b"a=3Db=3D"

    def test_partial_failure_still_processes_valid_files(self, tmp_path):
        good = tmp_path / "good.bin"
        good.write_bytes(b"ok=")
        result = _run_cli([str(good), "no_such_file_zzz"])
        assert result.returncode == 1
        assert result.stdout == b"ok=3D"
        assert b"can't open" in result.stderr

    def test_file_roundtrip_via_cli(self, tmp_path):
        original = b"round trip = data\nwith\xff bytes \n"
        path = tmp_path / "rt.bin"
        path.write_bytes(original)
        enc = _run_cli([str(path)])
        assert enc.returncode == 0
        enc_path = tmp_path / "rt.enc"
        enc_path.write_bytes(enc.stdout)
        dec = _run_cli(["-d", str(enc_path)])
        assert dec.returncode == 0
        assert dec.stdout == original


# ---------------------------------------------------------------------------
# Pure-Python fallback branches (binascii helpers disabled via monkeypatch)
# ---------------------------------------------------------------------------
SAFE_ENCODE_INPUTS = [
    b"",
    b"hello world",
    b"a=b",
    b"x ",
    b"x\t",
    b"\x00\xff",
    b"a b_c",
    b"line1\nline2\n",
    b"caf\xc3\xa9",
    b".",
    b"=3D",
]

# Inputs whose header encoding is identical between the two implementations
# (the pure-Python header path leaves a trailing space as "_" instead of "=20").
HEADER_SAFE_INPUTS = [b"", b"hello world", b"a=b", b"\x00\xff", b"a_b", b"a b c"]


class TestPurePythonFallback:
    """Exercise the non-binascii code paths that ship inside the module."""

    def test_pure_python_encode_matches_binascii_for_short_lines(self, monkeypatch):
        expected = {
            (d, qt, hd): quopri.encodestring(d, quotetabs=qt, header=hd)
            for d in SAFE_ENCODE_INPUTS
            for qt in (False, True)
            for hd in (False, True)
            if not (hd and d.endswith((b" ", b"\t")))
        }
        monkeypatch.setattr(quopri, "b2a_qp", None)
        for (d, qt, hd), want in expected.items():
            assert quopri.encodestring(d, quotetabs=qt, header=hd) == want

    def test_pure_python_encode_matches_binascii_header_safe_inputs(self, monkeypatch):
        expected = {d: quopri.encodestring(d, header=True) for d in HEADER_SAFE_INPUTS}
        monkeypatch.setattr(quopri, "b2a_qp", None)
        for d, want in expected.items():
            assert quopri.encodestring(d, header=True) == want

    def test_pure_python_encode_quotes_repr_cases(self, monkeypatch):
        monkeypatch.setattr(quopri, "b2a_qp", None)
        assert quopri.encodestring(b"=") == b"=3D"
        assert quopri.encodestring(b"\x00\x01\xff") == b"=00=01=FF"
        assert quopri.encodestring(b"a=b") == b"a=3Db"
        assert quopri.encodestring(b"x\t") == b"x=09"
        assert quopri.encodestring(b"a b\tc", quotetabs=True) == b"a=20b=09c"

    def test_pure_python_encode_soft_wraps_long_lines(self, monkeypatch):
        monkeypatch.setattr(quopri, "b2a_qp", None)
        encoded = quopri.encodestring(b"a" * 300)
        assert b"=\n" in encoded
        assert all(len(line) <= quopri.MAXLINESIZE for line in encoded.split(b"\n"))
        assert quopri.decodestring(encoded) == b"a" * 300

    def test_pure_python_decode_basic(self, monkeypatch):
        monkeypatch.setattr(quopri, "a2b_qp", None)
        assert quopri.decodestring(b"") == b""
        assert quopri.decodestring(b"hello world") == b"hello world"
        assert quopri.decodestring(b"a=20b") == b"a b"
        assert quopri.decodestring(b"=3D") == b"="
        assert quopri.decodestring(b"=ff") == b"\xff"

    def test_pure_python_decode_special_escape_forms(self, monkeypatch):
        monkeypatch.setattr(quopri, "a2b_qp", None)
        assert quopri.decodestring(b"a==b") == b"a=b"
        assert quopri.decodestring(b"==") == b"="
        assert quopri.decodestring(b"a=zb") == b"a=zb"
        assert quopri.decodestring(b"=g0") == b"=g0"

    def test_pure_python_decode_soft_line_break(self, monkeypatch):
        monkeypatch.setattr(quopri, "a2b_qp", None)
        assert quopri.decodestring(b"a=\nb") == b"ab"
        assert quopri.decodestring(b"abc=\ndef") == b"abcdef"

    def test_pure_python_decode_trailing_escape_is_kept_without_newline(self, monkeypatch):
        # The fallback keeps an "=" that ends a line lacking a newline.
        monkeypatch.setattr(quopri, "a2b_qp", None)
        assert quopri.decodestring(b"abc=") == b"abc="

    def test_pure_python_decode_header_underscore(self, monkeypatch):
        monkeypatch.setattr(quopri, "a2b_qp", None)
        assert quopri.decodestring(b"a_b", header=True) == b"a b"
        assert quopri.decodestring(b"a_b", header=False) == b"a_b"

    def test_pure_python_streaming_roundtrip(self, monkeypatch):
        monkeypatch.setattr(quopri, "b2a_qp", None)
        monkeypatch.setattr(quopri, "a2b_qp", None)
        payload = b"streaming = path with\x00 bytes\n"
        enc = io.BytesIO()
        quopri.encode(io.BytesIO(payload), enc, quotetabs=False)
        dec = io.BytesIO()
        quopri.decode(io.BytesIO(enc.getvalue()), dec)
        assert dec.getvalue() == payload

    def test_pure_python_roundtrip_plain_text(self, monkeypatch):
        monkeypatch.setattr(quopri, "b2a_qp", None)
        monkeypatch.setattr(quopri, "a2b_qp", None)
        for d in (b"", b"hello = world", b"a b_c", b"caf\xc3\xa9", b"x "):
            enc = quopri.encodestring(d)
            assert quopri.decodestring(enc) == d

    def test_both_paths_agree_on_basic_roundtrip(self, monkeypatch):
        samples = [b"", b"plain", b"a=b", b"tab\there", b"caf\xc3\xa9!", b"x "]
        default = {d: quopri.encodestring(d) for d in samples}
        monkeypatch.setattr(quopri, "b2a_qp", None)
        fallback = {d: quopri.encodestring(d) for d in samples}
        monkeypatch.setattr(quopri, "a2b_qp", None)
        for d in samples:
            assert fallback[d] == default[d]
            assert quopri.decodestring(fallback[d]) == d


# ---------------------------------------------------------------------------
# Robustness / no-surprise invariants
# ---------------------------------------------------------------------------
class TestRobustness:
    def test_encode_is_total_over_all_byte_values(self):
        rnd = random.Random(7)
        for _ in range(200):
            data = bytes(rnd.randrange(256) for _ in range(rnd.randint(0, 80)))
            # Encoding must never raise and must always produce bytes.
            assert isinstance(quopri.encodestring(data), bytes)

    def test_decode_is_total_over_all_byte_values(self):
        rnd = random.Random(11)
        for _ in range(200):
            data = bytes(rnd.randrange(256) for _ in range(rnd.randint(0, 80)))
            assert isinstance(quopri.decodestring(data), bytes)

    def test_decode_returns_none(self):
        out = io.BytesIO()
        assert quopri.decode(io.BytesIO(b"x"), out) is None

    def test_encodestring_default_flags(self):
        data = b"a b\tc=d"
        assert quopri.encodestring(data) == quopri.encodestring(data, False, False)

    def test_decodestring_default_flags(self):
        data = b"a_b=c"
        assert quopri.decodestring(data) == quopri.decodestring(data, False)

    def test_encode_does_not_add_trailing_newline(self):
        out = io.BytesIO()
        quopri.encode(io.BytesIO(b"no trailing newline"), out, quotetabs=False)
        assert not out.getvalue().endswith(b"\n")

    def test_encode_preserves_single_trailing_newline(self):
        out = io.BytesIO()
        quopri.encode(io.BytesIO(b"line\n"), out, quotetabs=False)
        assert out.getvalue() == b"line\n"
