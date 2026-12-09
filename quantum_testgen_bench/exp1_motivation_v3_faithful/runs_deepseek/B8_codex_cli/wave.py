"""Deterministic pytest suite for the stdlib ``wave`` module.

All symbols are imported from the *real installed* ``wave`` package.
``target_source_readonly.py`` is only a reference copy and is never imported.
"""

import io
import struct
import wave
import warnings

import pytest

from wave import (
    Error,
    Wave_read,
    Wave_write,
    _Chunk,
    _byteswap,
    _wave_params,
)

wave_open = wave.open


# ---------------------------------------------------------------------------
# Helpers for building / inspecting raw WAVE byte streams.
# ---------------------------------------------------------------------------

def chunk(name, payload):
    """A WAVE chunk, little-endian size (no automatic alignment padding)."""
    return name + struct.pack("<L", len(payload)) + payload


def fmt_payload(tag=1, channels=2, framerate=8000, bits=16, extra=b""):
    byterate = framerate * channels * (bits // 8)
    blockalign = channels * (bits // 8)
    return (
        struct.pack("<HHLLHH", tag, channels, framerate, byterate, blockalign, bits)
        + extra
    )


def riff(*chunks):
    body = b"WAVE" + b"".join(chunks)
    return b"RIFF" + struct.pack("<L", len(body)) + body


def build_wave_bytes(channels=2, sampwidth=2, framerate=8000, frames=b"", tag=1,
                     extra=b""):
    bits = sampwidth * 8
    return riff(
        chunk(b"fmt ", fmt_payload(tag, channels, framerate, bits, extra)),
        chunk(b"data", frames),
    )


def write_wave(channels=1, sampwidth=1, framerate=8000, frames=b"", nframes=None):
    buf = io.BytesIO()
    w = wave_open(buf, "wb")
    w.setnchannels(channels)
    w.setsampwidth(sampwidth)
    w.setframerate(framerate)
    if nframes is not None:
        w.setnframes(nframes)
    w.writeframes(frames)
    w.close()
    return buf.getvalue()


def new_writer():
    """A Wave_write over a BytesIO with *no* parameters set yet."""
    return wave_open(io.BytesIO(), "wb")


class NonSeekable:
    """A read-only, non-seekable stream wrapper (no tell/seek)."""

    def __init__(self, data):
        self._buf = io.BytesIO(data)

    def read(self, n=-1):
        return self._buf.read(n)


def le_chunk_stream(raw):
    """Wrap raw chunk bytes in a little-endian _Chunk (matches Wave_read)."""
    return _Chunk(io.BytesIO(raw), bigendian=False)


# ---------------------------------------------------------------------------
# Module-level attributes and helpers.
# ---------------------------------------------------------------------------

def test_all_exports():
    assert wave.__all__ == ["open", "Error", "Wave_read", "Wave_write"]


def test_error_is_exception_subclass():
    assert issubclass(Error, Exception)
    assert not issubclass(Error, OSError)


def test_format_constants():
    assert wave.WAVE_FORMAT_PCM == 0x0001
    assert wave.WAVE_FORMAT_EXTENSIBLE == 0xFFFE


def test_ksdataformat_subtype_pcm_bytes():
    expected = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x008\x9bq"
    assert wave.KSDATAFORMAT_SUBTYPE_PCM == expected
    assert len(wave.KSDATAFORMAT_SUBTYPE_PCM) == 16


def test_array_fmts_table():
    assert wave._array_fmts == (None, "b", "h", None, "i")


def test_wave_params_namedtuple():
    assert _wave_params._fields == (
        "nchannels",
        "sampwidth",
        "framerate",
        "nframes",
        "comptype",
        "compname",
    )
    p = _wave_params(1, 2, 3, 4, "NONE", "not compressed")
    assert p.nchannels == 1 and p[0] == 1
    assert p.compname == "not compressed"
    assert p == (1, 2, 3, 4, "NONE", "not compressed")


# ---------------------------------------------------------------------------
# _byteswap
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "data,width,expected",
    [
        (b"", 1, b""),
        (b"", 4, b""),
        (b"\x01\x02", 1, b"\x01\x02"),
        (b"\x01\x02\x03\x04", 2, b"\x02\x01\x04\x03"),
        (b"\x01\x02\x03\x04", 4, b"\x04\x03\x02\x01"),
        (bytes(range(8)), 4, b"\x03\x02\x01\x00\x07\x06\x05\x04"),
    ],
)
def test_byteswap(data, width, expected):
    assert _byteswap(data, width) == expected


def test_byteswap_returns_bytes_and_is_involution():
    original = bytes(range(16))
    once = _byteswap(original, 4)
    assert isinstance(once, bytes)
    assert _byteswap(once, 4) == original


def test_byteswap_accepts_bytearray_input_and_copies():
    src = bytearray(b"\x01\x02\x03\x04")
    out = _byteswap(src, 2)
    assert out == b"\x02\x01\x04\x03"
    assert src == bytearray(b"\x01\x02\x03\x04")  # untouched


# ---------------------------------------------------------------------------
# _Chunk
# ---------------------------------------------------------------------------

def test_chunk_reads_name_and_size():
    ch = le_chunk_stream(b"abcd" + struct.pack("<L", 5) + b"hello")
    assert ch.getname() == b"abcd"
    assert ch.chunksize == 5
    assert ch.closed is False
    assert ch.align is True
    assert ch.seekable is True


def test_chunk_bigendian_size():
    ch = _Chunk(io.BytesIO(b"abcd" + struct.pack(">L", 7) + b"xxxxxxx"),
                bigendian=True)
    assert ch.chunksize == 7


def test_chunk_inclheader_subtracts_header():
    payload = b"payload!"
    raw = b"DATA" + struct.pack("<L", len(payload) + 8) + payload
    ch = _Chunk(io.BytesIO(raw), bigendian=False, inclheader=True)
    assert ch.chunksize == len(payload)
    assert ch.read() == payload


def test_chunk_short_name_raises_eof():
    with pytest.raises(EOFError):
        _Chunk(io.BytesIO(b"ab"))


def test_chunk_empty_stream_raises_eof():
    with pytest.raises(EOFError):
        _Chunk(io.BytesIO(b""))


def test_chunk_truncated_size_raises_eof():
    with pytest.raises(EOFError):
        _Chunk(io.BytesIO(b"abcd\x01\x02"))


def test_chunk_read_all_and_partial():
    ch = le_chunk_stream(b"DATA" + struct.pack("<L", 6) + b"abcdef")
    assert ch.read(2) == b"ab"
    assert ch.tell() == 2
    assert ch.read(100) == b"cdef"
    assert ch.tell() == 6
    assert ch.read(1) == b""


def test_chunk_read_negative_size_reads_rest():
    ch = le_chunk_stream(b"DATA" + struct.pack("<L", 4) + b"wxyz")
    assert ch.read(-1) == b"wxyz"
    assert ch.tell() == 4


def test_chunk_seek_variants():
    ch = le_chunk_stream(b"DATA" + struct.pack("<L", 8) + b"01234567")
    ch.seek(3)
    assert ch.tell() == 3
    ch.seek(2, 1)  # relative to current
    assert ch.tell() == 5
    assert ch.read() == b"567"
    ch.seek(-2, 2)  # relative to end of chunk
    assert ch.tell() == 6
    assert ch.read() == b"67"


def test_chunk_seek_out_of_range_raises_runtime():
    ch = le_chunk_stream(b"DATA" + struct.pack("<L", 4) + b"abcd")
    with pytest.raises(RuntimeError):
        ch.seek(-1)
    with pytest.raises(RuntimeError):
        ch.seek(5)


def test_chunk_skip_seekable_advances_to_next_chunk():
    raw = b"NAME" + struct.pack("<L", 4) + b"abcd" + b"NEXT"
    ch = le_chunk_stream(raw)
    ch.skip()
    assert ch.tell() == 4
    assert ch.file.read(4) == b"NEXT"


def test_chunk_alignment_reads_padding_byte():
    # Odd chunksize with align=True should consume one padding byte.
    raw = b"NAME" + struct.pack("<L", 3) + b"abc" + b"X" + b"TAIL"
    ch = le_chunk_stream(raw)
    assert ch.read() == b"abc"
    assert ch.tell() == 4  # 3 bytes + 1 pad
    assert ch.file.read(4) == b"TAIL"


def test_chunk_no_alignment_keeps_position():
    raw = b"NAME" + struct.pack("<L", 3) + b"abc" + b"X" + b"TAIL"
    ch = _Chunk(io.BytesIO(raw), bigendian=False, align=False)
    assert ch.read() == b"abc"
    assert ch.tell() == 3
    assert ch.file.read(4) == b"XTAI"


def test_chunk_close_is_idempotent_and_blocks_io():
    ch = le_chunk_stream(b"DATA" + struct.pack("<L", 4) + b"abcd")
    ch.close()
    assert ch.closed is True
    ch.close()  # idempotent, no error
    with pytest.raises(ValueError):
        ch.read(1)
    with pytest.raises(ValueError):
        ch.tell()
    with pytest.raises(ValueError):
        ch.seek(0)
    with pytest.raises(ValueError):
        ch.skip()


def test_chunk_non_seekable_stream():
    ch = _Chunk(NonSeekable(b"DATA" + struct.pack("<L", 5) + b"12345"),
                bigendian=False)
    assert ch.seekable is False
    with pytest.raises(OSError):
        ch.seek(0)
    ch.skip()
    assert ch.tell() == 5


def test_chunk_non_seekable_skip_partial_reads():
    ch = _Chunk(NonSeekable(b"DATA" + struct.pack("<L", 6) + b"abcdef"),
                bigendian=False)
    assert ch.read(2) == b"ab"
    ch.skip()
    assert ch.tell() == 6


# ---------------------------------------------------------------------------
# wave.open
# ---------------------------------------------------------------------------

def test_open_invalid_mode_raises():
    with pytest.raises(Error):
        wave_open(io.BytesIO(), "q")
    with pytest.raises(Error):
        wave_open(io.BytesIO(), "r+")


@pytest.mark.parametrize("mode", ["r", "rb"])
def test_open_read_modes_return_wave_read(mode):
    data = write_wave(frames=b"\x00")
    r = wave_open(io.BytesIO(data), mode)
    assert isinstance(r, Wave_read)
    r.close()


@pytest.mark.parametrize("mode", ["w", "wb"])
def test_open_write_modes_return_wave_write(mode):
    w = wave_open(io.BytesIO(), mode)
    assert isinstance(w, Wave_write)
    w._file = None  # silence __del__ without valid params


def test_open_defaults_to_rb_without_mode_attribute():
    data = write_wave(frames=b"\x00")
    r = wave_open(io.BytesIO(data))  # BytesIO has no .mode
    assert isinstance(r, Wave_read)
    r.close()


def test_open_uses_mode_attribute_of_file_object(tmp_path):
    path = tmp_path / "sample.wav"
    path.write_bytes(write_wave(channels=1, sampwidth=2, framerate=4000,
                                frames=b"\x01\x02" * 3))
    with open(path, "rb") as fh:
        r = wave_open(fh)  # mode inferred from fh.mode == "rb"
        assert isinstance(r, Wave_read)
        assert r.getnframes() == 3
        assert r.readframes(3) == b"\x01\x02" * 3


def test_open_write_uses_mode_attribute(tmp_path):
    path = tmp_path / "out.wav"
    with open(path, "wb") as fh:
        w = wave_open(fh)  # inferred "wb"
        assert isinstance(w, Wave_write)
        w._file = None


def test_open_path_string_reads_file(tmp_path):
    path = tmp_path / "from_path.wav"
    path.write_bytes(write_wave(channels=1, sampwidth=2, framerate=4000,
                                frames=b"\x01\x02" * 4))
    r = wave_open(str(path), "rb")
    assert isinstance(r, Wave_read)
    assert r.getframerate() == 4000
    assert r.readframes(4) == b"\x01\x02" * 4
    r.close()
    assert r._i_opened_the_file is None


def test_open_path_string_invalid_raises_and_leaves_no_handle(tmp_path):
    path = tmp_path / "junk.wav"
    path.write_bytes(b"NOTAWAVEFILE")
    with pytest.raises(Error):
        wave_open(str(path), "rb")


# ---------------------------------------------------------------------------
# Wave_read: happy path
# ---------------------------------------------------------------------------

def test_wave_read_basic_metadata():
    frames = b"\x01\x00\x02\x00\x03\x00\x04\x00"  # 2 frames, 2ch, 2 bytes
    data = build_wave_bytes(channels=2, sampwidth=2, framerate=44100,
                            frames=frames)
    r = wave_open(io.BytesIO(data), "rb")
    assert r.getnchannels() == 2
    assert r.getsampwidth() == 2
    assert r.getframerate() == 44100
    assert r.getnframes() == 2
    assert r.getcomptype() == "NONE"
    assert r.getcompname() == "not compressed"
    with pytest.warns(DeprecationWarning):
        assert r.getmarkers() is None
    params = r.getparams()
    assert isinstance(params, _wave_params)
    assert params == (2, 2, 44100, 2, "NONE", "not compressed")
    r.close()


def test_wave_read_getfp_returns_chunk():
    data = build_wave_bytes(frames=b"\x00\x00")
    r = wave_open(io.BytesIO(data), "rb")
    assert isinstance(r.getfp(), _Chunk)
    assert r.getfp().getname() == b"RIFF"
    r.close()


def test_wave_read_getmark_raises():
    data = build_wave_bytes(frames=b"\x00\x00")
    r = wave_open(io.BytesIO(data), "rb")
    with pytest.warns(DeprecationWarning):
        with pytest.raises(Error):
            r.getmark(0)
    r.close()


def test_wave_read_readframes_sequence():
    frames = bytes(range(16))  # 8 frames of 1 channel * 2 bytes
    data = build_wave_bytes(channels=1, sampwidth=2, framerate=8000, frames=frames)
    r = wave_open(io.BytesIO(data), "rb")
    assert r.tell() == 0
    assert r.readframes(0) == b""
    assert r.tell() == 0
    assert r.readframes(3) == frames[:6]
    assert r.tell() == 3
    assert r.readframes(100) == frames[6:]
    assert r.tell() == 8
    assert r.readframes(1) == b""
    r.close()


def test_wave_read_readframes_negative_reads_rest():
    frames = bytes(range(8))
    data = build_wave_bytes(channels=1, sampwidth=1, framerate=8000, frames=frames)
    r = wave_open(io.BytesIO(data), "rb")
    assert r.readframes(2) == frames[:2]
    assert r.readframes(-1) == frames[2:]
    assert r.tell() == 8
    r.close()


def test_wave_read_setpos_and_rewind():
    frames = bytes(range(16))  # 8 one-channel 2-byte frames
    data = build_wave_bytes(channels=1, sampwidth=2, framerate=8000, frames=frames)
    r = wave_open(io.BytesIO(data), "rb")
    r.setpos(4)
    assert r.tell() == 4
    assert r.readframes(2) == frames[8:12]
    r.rewind()
    assert r.tell() == 0
    assert r.readframes(1) == frames[:2]
    r.close()


def test_wave_read_setpos_boundaries():
    data = build_wave_bytes(frames=b"\x00\x00\x00\x00")  # 1 frame
    r = wave_open(io.BytesIO(data), "rb")
    r.setpos(1)  # exactly nframes is allowed
    assert r.readframes(1) == b""
    r.setpos(0)
    with pytest.raises(Error):
        r.setpos(-1)
    with pytest.raises(Error):
        r.setpos(2)
    r.close()


def test_wave_read_context_manager_closes():
    data = build_wave_bytes(frames=b"\x00\x00\x00\x00")  # 1 frame
    with wave_open(io.BytesIO(data), "rb") as r:
        assert r.getnframes() == 1
    assert r._file is None


def test_wave_read_close_idempotent():
    data = build_wave_bytes(frames=b"\x00\x00")
    r = wave_open(io.BytesIO(data), "rb")
    r.close()
    r.close()
    assert r._file is None


# ---------------------------------------------------------------------------
# Wave_read: error conditions
# ---------------------------------------------------------------------------

def test_wave_read_not_riff():
    with pytest.raises(Error, match="RIFF"):
        wave_open(io.BytesIO(b"XXXX" + struct.pack("<L", 4) + b"WAVE"), "rb")


def test_wave_read_not_wave():
    body = b"AVI " + b"\x00" * 4
    raw = b"RIFF" + struct.pack("<L", len(body)) + body
    with pytest.raises(Error, match="not a WAVE"):
        wave_open(io.BytesIO(raw), "rb")


def test_wave_read_data_before_fmt():
    raw = riff(chunk(b"data", b"\x00\x00"), chunk(b"fmt ", fmt_payload()))
    with pytest.raises(Error, match="data chunk before fmt chunk"):
        wave_open(io.BytesIO(raw), "rb")


def test_wave_read_missing_chunks():
    raw = riff(chunk(b"JUNK", b"whatever"))
    with pytest.raises(Error, match="missing"):
        wave_open(io.BytesIO(raw), "rb")


def test_wave_read_missing_data_chunk_only_fmt():
    raw = riff(chunk(b"fmt ", fmt_payload()))
    with pytest.raises(Error, match="missing"):
        wave_open(io.BytesIO(raw), "rb")


def test_wave_read_unknown_format_tag():
    raw = riff(chunk(b"fmt ", fmt_payload(tag=2)), chunk(b"data", b""))
    with pytest.raises(Error, match="unknown format"):
        wave_open(io.BytesIO(raw), "rb")


def test_wave_read_bad_sample_width():
    raw = riff(chunk(b"fmt ", fmt_payload(bits=0)), chunk(b"data", b""))
    with pytest.raises(Error, match="bad sample width"):
        wave_open(io.BytesIO(raw), "rb")


def test_wave_read_bad_channel_count():
    raw = riff(chunk(b"fmt ", fmt_payload(channels=0)), chunk(b"data", b""))
    with pytest.raises(Error, match="bad # of channels"):
        wave_open(io.BytesIO(raw), "rb")


def test_wave_read_truncated_fmt_chunk():
    raw = riff(chunk(b"fmt ", b"\x01\x00\x02"), chunk(b"data", b""))
    with pytest.raises(EOFError):
        wave_open(io.BytesIO(raw), "rb")


def test_wave_read_skips_unknown_chunk_before_fmt():
    raw = riff(
        chunk(b"JUNK", b"skip me!"),  # even length: no alignment padding needed
        chunk(b"fmt ", fmt_payload(channels=1, bits=8)),
        chunk(b"data", b"\x01\x02"),
    )
    r = wave_open(io.BytesIO(raw), "rb")
    assert r.getnchannels() == 1
    assert r.readframes(2) == b"\x01\x02"
    r.close()


# ---------------------------------------------------------------------------
# Wave_read: WAVE_FORMAT_EXTENSIBLE
# ---------------------------------------------------------------------------

def _extensible_extra(subformat, bits=16, channels=2):
    return struct.pack("<HHL", 22, bits, 3) + subformat


def test_wave_read_extensible_pcm():
    extra = _extensible_extra(wave.KSDATAFORMAT_SUBTYPE_PCM)
    raw = riff(
        chunk(b"fmt ", fmt_payload(tag=wave.WAVE_FORMAT_EXTENSIBLE, extra=extra)),
        chunk(b"data", b"\x00\x00\x00\x00"),
    )
    r = wave_open(io.BytesIO(raw), "rb")
    assert r.getcomptype() == "NONE"
    assert r.getsampwidth() == 2
    assert r.getnframes() == 1
    r.close()


def test_wave_read_extensible_bad_subformat():
    extra = _extensible_extra(b"\x00" * 16)
    raw = riff(
        chunk(b"fmt ", fmt_payload(tag=wave.WAVE_FORMAT_EXTENSIBLE, extra=extra)),
        chunk(b"data", b"\x00\x00"),
    )
    with pytest.raises(Error, match="unknown extended format"):
        wave_open(io.BytesIO(raw), "rb")


def test_wave_read_extensible_truncated_subformat():
    extra = struct.pack("<HHL", 22, 16, 3) + b"\x00" * 8  # only 8 of 16 bytes
    raw = riff(
        chunk(b"fmt ", fmt_payload(tag=wave.WAVE_FORMAT_EXTENSIBLE, extra=extra)),
        chunk(b"data", b"\x00\x00"),
    )
    with pytest.raises(EOFError):
        wave_open(io.BytesIO(raw), "rb")


# ---------------------------------------------------------------------------
# Wave_write: configuration surface
# ---------------------------------------------------------------------------

def test_wave_write_defaults_and_getters_error_before_set():
    w = new_writer()
    with pytest.raises(Error):
        w.getnchannels()
    with pytest.raises(Error):
        w.getsampwidth()
    with pytest.raises(Error):
        w.getframerate()
    with pytest.raises(Error):
        w.getparams()
    assert w.tell() == 0
    assert w.getnframes() == 0
    w._file = None


def test_wave_write_set_get_channels():
    w = new_writer()
    assert w.setnchannels(2) is None
    assert w.getnchannels() == 2
    with pytest.raises(Error):
        w.setnchannels(0)
    with pytest.raises(Error):
        w.setnchannels(-3)
    w._file = None


def test_wave_write_set_get_sampwidth():
    w = new_writer()
    for width in (1, 2, 3, 4):
        w.setsampwidth(width)
        assert w.getsampwidth() == width
    with pytest.raises(Error):
        w.setsampwidth(0)
    with pytest.raises(Error):
        w.setsampwidth(5)
    w._file = None


def test_wave_write_set_get_framerate_rounds():
    w = new_writer()
    w.setframerate(44000.6)
    assert w.getframerate() == 44001
    w.setframerate(8000)
    assert w.getframerate() == 8000
    with pytest.raises(Error):
        w.setframerate(0)
    with pytest.raises(Error):
        w.setframerate(-1)
    w._file = None


def test_wave_write_setnframes_and_getparams():
    w = new_writer()
    w.setparams((1, 2, 8000, 123, "NONE", "not compressed"))
    assert w.getnchannels() == 1
    assert w.getsampwidth() == 2
    assert w.getframerate() == 8000
    assert w.getparams() == (1, 2, 8000, 123, "NONE", "not compressed")
    assert w.getcomptype() == "NONE"
    assert w.getcompname() == "not compressed"
    w._file = None


def test_wave_write_setcomptype_validation():
    w = new_writer()
    w.setcomptype("NONE", "not compressed")
    assert w.getcomptype() == "NONE"
    with pytest.raises(Error):
        w.setcomptype("ULAW", "mu-law")
    w._file = None


def test_wave_write_params_frozen_after_write():
    w = new_writer()
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframesraw(b"\x00")
    for call in [
        lambda: w.setnchannels(2),
        lambda: w.setsampwidth(2),
        lambda: w.setframerate(16000),
        lambda: w.setnframes(5),
        lambda: w.setcomptype("NONE", "x"),
        lambda: w.setparams((1, 1, 8000, 0, "NONE", "y")),
    ]:
        with pytest.raises(Error, match="cannot change parameters"):
            call()
    w.close()


def test_wave_write_getmarkers_and_marks():
    w = new_writer()
    with pytest.warns(DeprecationWarning):
        assert w.getmarkers() is None
    with pytest.warns(DeprecationWarning):
        with pytest.raises(Error):
            w.getmark(0)
    with pytest.warns(DeprecationWarning):
        with pytest.raises(Error):
            w.setmark(0, 0, "name")
    w._file = None


# ---------------------------------------------------------------------------
# Wave_write: writing frames
# ---------------------------------------------------------------------------

def test_wave_write_header_requires_params():
    w = new_writer()
    with pytest.raises(Error, match="# channels not specified"):
        w.writeframesraw(b"\x00")
    w.setnchannels(1)
    with pytest.raises(Error, match="sample width not specified"):
        w.writeframesraw(b"\x00")
    w.setsampwidth(1)
    with pytest.raises(Error, match="sampling rate not specified"):
        w.writeframesraw(b"\x00")
    w._file = None


def test_wave_write_tell_and_nframes_track_written_frames():
    buf = io.BytesIO()
    w = wave_open(buf, "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(b"\x00\x00\x01\x00")  # 2 frames
    assert w.tell() == 2
    assert w.getnframes() == 2
    w.writeframesraw(bytearray(b"\x02\x00"))
    assert w.tell() == 3
    w.close()


def test_wave_write_accepts_memoryview_and_bytearray():
    buf = io.BytesIO()
    w = wave_open(buf, "wb")
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframesraw(memoryview(b"\x01\x02\x03"))
    w.writeframesraw(bytearray(b"\x04\x05"))
    assert w.tell() == 5
    w.close()
    r = wave_open(io.BytesIO(buf.getvalue()), "rb")
    assert r.readframes(5) == b"\x01\x02\x03\x04\x05"


def test_wave_write_writeframes_patches_header_when_mismatched():
    buf = io.BytesIO()
    w = wave_open(buf, "wb")
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.setnframes(100)  # intentionally wrong, must be patched
    w.writeframes(b"\x01\x02\x03")
    w.close()
    r = wave_open(io.BytesIO(buf.getvalue()), "rb")
    assert r.getnframes() == 3
    assert r.readframes(3) == b"\x01\x02\x03"


def test_wave_write_close_patches_and_is_idempotent():
    buf = io.BytesIO()
    w = wave_open(buf, "wb")
    w.setnchannels(2)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframesraw(b"\x01\x02\x03\x04")  # 2 stereo frames
    w.close()
    assert w._file is None
    w.close()  # idempotent
    r = wave_open(io.BytesIO(buf.getvalue()), "rb")
    assert r.getnchannels() == 2
    assert r.getnframes() == 2
    assert r.readframes(2) == b"\x01\x02\x03\x04"


def test_wave_write_context_manager_patches_header():
    buf = io.BytesIO()
    with wave_open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframesraw(b"\x01\x00\x02\x00")
    r = wave_open(io.BytesIO(buf.getvalue()), "rb")
    assert r.getnframes() == 2
    assert r.readframes(2) == b"\x01\x00\x02\x00"


def test_wave_write_writeframes_empty_patches_header():
    buf = io.BytesIO()
    w = wave_open(buf, "wb")
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframesraw(b"\x01\x02")
    w.writeframes(b"")  # should patch header to length 2
    w.close()
    r = wave_open(io.BytesIO(buf.getvalue()), "rb")
    assert r.getnframes() == 2


# ---------------------------------------------------------------------------
# Round-trips across representative formats
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("sampwidth", [1, 2, 4])
def test_roundtrip_frames_are_preserved(channels, sampwidth):
    framesize = channels * sampwidth
    frames = bytes((i * 7 + 3) % 256 for i in range(framesize * 5))
    data = write_wave(channels=channels, sampwidth=sampwidth, framerate=22050,
                      frames=frames, nframes=5)
    r = wave_open(io.BytesIO(data), "rb")
    assert r.getnchannels() == channels
    assert r.getsampwidth() == sampwidth
    assert r.getframerate() == 22050
    assert r.getnframes() == 5
    assert r.readframes(5) == frames
    r.close()


def test_roundtrip_odd_sized_data_reports_partial_frame():
    # 3 bytes for a 2-byte mono frame => 1 full frame + 1 trailing byte.
    data = write_wave(channels=1, sampwidth=2, framerate=8000, frames=b"\x01\x02\x03")
    r = wave_open(io.BytesIO(data), "rb")
    assert r.getnframes() == 1
    # readframes returns every byte in the data chunk, including the remainder.
    assert r.readframes(10) == b"\x01\x02\x03"
    assert r.tell() == 1
    r.close()


def test_roundtrip_through_real_file(tmp_path):
    path = tmp_path / "rt.wav"
    frames = b"\x10\x20\x30\x40"
    with wave_open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(11025)
        w.writeframes(frames)
    with wave_open(str(path), "rb") as r:
        assert r.getframerate() == 11025
        assert r.readframes(4) == frames


def test_written_header_is_valid_riff_wave():
    data = write_wave(channels=1, sampwidth=2, framerate=8000,
                      frames=b"\x00\x00\x00\x00")
    assert data[:4] == b"RIFF"
    assert data[8:12] == b"WAVE"
    assert data[12:16] == b"fmt "
    riff_size = struct.unpack_from("<L", data, 4)[0]
    assert riff_size == len(data) - 8
    idx = data.find(b"data")
    assert idx != -1
    data_size = struct.unpack_from("<L", data, idx + 4)[0]
    assert data_size == 4


# ---------------------------------------------------------------------------
# Refinement pass: additional edge cases and behavioral invariants.
# ---------------------------------------------------------------------------

class _ModeFile(io.BytesIO):
    """BytesIO that advertises a ``mode`` attribute like a real file object."""


def test_open_infers_write_mode_from_binary_mode_attribute():
    f = _ModeFile()
    f.mode = "wb"
    w = wave_open(f)  # no explicit mode -> taken from f.mode
    assert isinstance(w, Wave_write)
    w._file = None


def test_open_infers_read_mode_from_binary_mode_attribute():
    f = _ModeFile(write_wave(frames=b"\x00"))
    f.mode = "rb"
    r = wave_open(f)
    assert isinstance(r, Wave_read)
    assert r.getnframes() == 1
    r.close()


def test_chunk_getname_returns_bytes():
    ch = le_chunk_stream(b"abcd" + struct.pack("<L", 0))
    assert isinstance(ch.getname(), bytes)
    assert ch.getname() == b"abcd"


def test_chunk_read_never_crosses_chunk_boundary():
    raw = (b"DATA" + struct.pack("<L", 2) + b"ab"
           + b"NEXT" + struct.pack("<L", 2) + b"cd")
    ch = le_chunk_stream(raw)
    assert ch.read(100) == b"ab"          # clamped to chunk size
    assert ch.read(100) == b""            # next chunk is not leaked
    assert ch.file.read(4) == b"NEXT"


def test_wave_read_seek_backwards_within_data():
    frames = bytes(range(12))
    data = build_wave_bytes(channels=1, sampwidth=1, framerate=8000, frames=frames)
    r = wave_open(io.BytesIO(data), "rb")
    assert r.readframes(6) == frames[:6]
    r.setpos(2)
    assert r.readframes(3) == frames[2:5]
    assert r.tell() == 5
    r.close()


def test_wave_read_getparams_stable_across_reads():
    frames = bytes(range(8))
    data = build_wave_bytes(channels=1, sampwidth=1, framerate=8000, frames=frames)
    r = wave_open(io.BytesIO(data), "rb")
    before = r.getparams()
    r.readframes(4)
    assert r.getparams() == before
    r.close()


def test_wave_read_ignores_trailing_chunk_after_data():
    raw = riff(
        chunk(b"fmt ", fmt_payload(channels=1, bits=8)),
        chunk(b"data", b"\x01\x02"),
        chunk(b"LIST", b"info"),
    )
    r = wave_open(io.BytesIO(raw), "rb")
    assert r.getnchannels() == 1
    assert r.readframes(2) == b"\x01\x02"
    r.close()


def test_wave_read_extensible_8bit_sample_width():
    extra = _extensible_extra(wave.KSDATAFORMAT_SUBTYPE_PCM, bits=8)
    raw = riff(
        chunk(b"fmt ", fmt_payload(tag=wave.WAVE_FORMAT_EXTENSIBLE, bits=8, extra=extra)),
        chunk(b"data", b"\x01\x02"),
    )
    r = wave_open(io.BytesIO(raw), "rb")
    assert r.getsampwidth() == 1
    assert r.getnchannels() == 2
    assert r.getnframes() == 1  # 2 channels * 1 byte => 1 frame from 2 bytes
    assert r.readframes(1) == b"\x01\x02"
    r.close()


def test_wave_write_header_written_only_once():
    buf = io.BytesIO()
    w = wave_open(buf, "wb")
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframesraw(b"\x00\x00")
    w.writeframesraw(b"\x01\x01")
    w.close()
    data = buf.getvalue()
    assert data.count(b"RIFF") == 1
    assert data.count(b"fmt ") == 1


def test_wave_write_preset_nframes_matches_written_data():
    buf = io.BytesIO()
    w = wave_open(buf, "wb")
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.setnframes(3)
    w.writeframesraw(b"\x01\x02\x03")
    w.close()
    data = buf.getvalue()
    idx = data.find(b"data")
    assert struct.unpack_from("<L", data, idx + 4)[0] == 3
    r = wave_open(io.BytesIO(data), "rb")
    assert r.getnframes() == 3
    r.close()


def test_wave_write_partial_frame_not_counted_in_tell():
    buf = io.BytesIO()
    w = wave_open(buf, "wb")
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(b"\x00\x00\x00")  # 3 bytes: less than one 4-byte frame
    assert w.tell() == 0
    w.close()
    data = buf.getvalue()
    idx = data.find(b"data")
    assert struct.unpack_from("<L", data, idx + 4)[0] == 3


def test_wave_write_getparams_reflects_nframes_before_writing():
    w = new_writer()
    w.setparams((2, 2, 44100, 64, "NONE", "not compressed"))
    params = w.getparams()
    assert params.nframes == 64
    assert params.nchannels == 2
    assert params.framerate == 44100
    w._file = None


def test_error_messages_are_informative():
    with pytest.raises(Error) as exc:
        wave_open(io.BytesIO(), "nope")
    assert "mode must be" in str(exc.value)
