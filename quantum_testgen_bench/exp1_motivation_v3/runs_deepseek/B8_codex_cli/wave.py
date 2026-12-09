"""Comprehensive, deterministic pytest suite for the stdlib ``wave`` module.

All symbols are imported from the real installed ``wave`` package; this file
never imports ``target_source_readonly``.
"""

import array
import io
import os
import struct
import sys
import uuid
import warnings

import pytest

import wave


# --------------------------------------------------------------------------
# Helpers: build raw WAVE byte streams deterministically.
# --------------------------------------------------------------------------

def make_wave_bytes(nchannels=1, sampwidth=2, framerate=8000, data=b"",
                    fmt_tag=wave.WAVE_FORMAT_PCM, subformat=None,
                    bits_override=None):
    """Construct a canonical RIFF/WAVE stream.

    ``sampwidth`` is in bytes; ``bits_override`` lets tests force an odd bit
    count (e.g. 0) to exercise sample-width validation.
    """
    bits = sampwidth * 8 if bits_override is None else bits_override
    blockalign = nchannels * sampwidth
    byterate = framerate * blockalign
    fmt = struct.pack("<HHLLH", fmt_tag, nchannels, framerate, byterate,
                      blockalign)
    fmt += struct.pack("<H", bits)
    if fmt_tag == wave.WAVE_FORMAT_EXTENSIBLE:
        if subformat is None:
            subformat = wave.KSDATAFORMAT_SUBTYPE_PCM
        fmt += struct.pack("<HHL", 22, bits, 0)
        fmt += subformat
    fmt_chunk = b"fmt " + struct.pack("<L", len(fmt)) + fmt
    if len(fmt) % 2:
        fmt_chunk += b"\x00"
    data_chunk = b"data" + struct.pack("<L", len(data)) + data
    if len(data) % 2:
        data_chunk += b"\x00"
    body = b"WAVE" + fmt_chunk + data_chunk
    return b"RIFF" + struct.pack("<L", len(body)) + body


def written_wave_bytes(nchannels, sampwidth, framerate, frames,
                       comptype="NONE", compname="not compressed"):
    """Return the bytes of a WAVE file produced by the writer itself."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(nchannels)
        w.setsampwidth(sampwidth)
        w.setframerate(framerate)
        w.setcomptype(comptype, compname)
        w.writeframes(frames)
    return buf.getvalue()


def _safe_close(w):
    """Close a writer, tolerating Error raised for unset parameters.

    A Wave_write with incomplete parameters raises from close() (and thus from
    __del__); this keeps such tests quiet and deterministic.
    """
    try:
        w.close()
    except wave.Error:
        pass


# --------------------------------------------------------------------------
# Module-level constants, exports and helpers.
# --------------------------------------------------------------------------

def test_all_exports():
    assert wave.__all__ == ["open", "Error", "Wave_read", "Wave_write"]


def test_error_is_exception_subclass():
    assert issubclass(wave.Error, Exception)
    assert wave.Error is not OSError


def test_format_constants():
    assert wave.WAVE_FORMAT_PCM == 0x0001
    assert wave.WAVE_FORMAT_EXTENSIBLE == 0xFFFE
    assert wave.KSDATAFORMAT_SUBTYPE_PCM == uuid.UUID(
        "00000001-0000-0010-8000-00aa00389b71").bytes_le
    assert len(wave.KSDATAFORMAT_SUBTYPE_PCM) == 16


def test_array_fmts_table():
    fmts = wave._array_fmts
    assert fmts[1] == "b"
    assert fmts[2] == "h"
    assert fmts[4] == "i"
    assert fmts[0] is None
    assert fmts[3] is None


def test_wave_params_namedtuple():
    p = wave._wave_params(1, 2, 8000, 4, "NONE", "not compressed")
    assert p._fields == ("nchannels", "sampwidth", "framerate", "nframes",
                         "comptype", "compname")
    assert p.nchannels == 1 and p.nframes == 4
    assert p[0] == 1 and p[-1] == "not compressed"
    assert tuple(p) == (1, 2, 8000, 4, "NONE", "not compressed")


# --------------------------------------------------------------------------
# _byteswap
# --------------------------------------------------------------------------

def test_byteswap_empty():
    assert wave._byteswap(b"", 2) == b""


def test_byteswap_single_width():
    assert wave._byteswap(b"\x01\x02\x03\x04", 1) == b"\x01\x02\x03\x04"


def test_byteswap_pairs():
    assert wave._byteswap(b"\x01\x02\x03\x04", 2) == b"\x02\x01\x04\x03"


def test_byteswap_three_byte_width():
    assert wave._byteswap(b"\x01\x02\x03\x04\x05\x06", 3) == \
        b"\x03\x02\x01\x06\x05\x04"


def test_byteswap_returns_bytes_type():
    out = wave._byteswap(bytearray(b"\x01\x02"), 2)
    assert isinstance(out, bytes)


def test_byteswap_is_involution():
    data = bytes(range(8))
    assert wave._byteswap(wave._byteswap(data, 4), 4) == data


# --------------------------------------------------------------------------
# _Chunk
# --------------------------------------------------------------------------

def _chunk_bytes(name, payload, size=None):
    n = len(payload) if size is None else size
    return name + struct.pack("<L", n) + payload


def test_chunk_basic_read_and_tell():
    raw = _chunk_bytes(b"data", b"abcdef") + b"\x00"
    c = wave._Chunk(io.BytesIO(raw), bigendian=False)
    assert c.getname() == b"data"
    assert c.chunksize == 6
    assert c.tell() == 0
    assert c.read(2) == b"ab"
    assert c.tell() == 2
    assert c.read(100) == b"cdef"   # clamped to chunk size
    assert c.tell() == 6


def test_chunk_read_returns_empty_past_end():
    raw = _chunk_bytes(b"data", b"ab")
    c = wave._Chunk(io.BytesIO(raw), bigendian=False)
    assert c.read() == b"ab"
    assert c.read() == b""
    assert c.read(5) == b""


def test_chunk_read_negative_reads_rest():
    raw = _chunk_bytes(b"data", b"abcd")
    c = wave._Chunk(io.BytesIO(raw), bigendian=False)
    assert c.read(1) == b"a"
    assert c.read(-1) == b"bcd"


def test_chunk_alignment_pads_odd_chunk():
    raw = _chunk_bytes(b"data", b"abc") + b"\x00PAD"
    f = io.BytesIO(raw)
    c = wave._Chunk(f, bigendian=False)
    assert c.read() == b"abc"
    # Alignment consumes the single pad byte.
    assert f.read(1) == b"P"


def test_chunk_no_alignment_when_align_false():
    raw = _chunk_bytes(b"data", b"abc") + b"XYZ"
    f = io.BytesIO(raw)
    c = wave._Chunk(f, align=False, bigendian=False)
    assert c.read() == b"abc"
    assert f.read(1) == b"X"


def test_chunk_bigendian_size_field():
    raw = b"data" + struct.pack(">L", 4) + b"abcd"
    c = wave._Chunk(io.BytesIO(raw), bigendian=True)
    assert c.chunksize == 4


def test_chunk_inclheader_subtracts_header():
    raw = _chunk_bytes(b"data", b"abcd", size=12)
    c = wave._Chunk(io.BytesIO(raw), bigendian=False, inclheader=True)
    assert c.chunksize == 4


def test_chunk_truncated_name_raises_eof():
    with pytest.raises(EOFError):
        wave._Chunk(io.BytesIO(b"da"), bigendian=False)


def test_chunk_truncated_size_raises_eof():
    with pytest.raises(EOFError):
        wave._Chunk(io.BytesIO(b"data\x01"), bigendian=False)


def test_chunk_seek_whence_and_bounds():
    raw = _chunk_bytes(b"data", b"abcdefgh")
    c = wave._Chunk(io.BytesIO(raw), bigendian=False)
    c.seek(2, 0)
    assert c.tell() == 2
    c.seek(1, 1)
    assert c.tell() == 3
    c.seek(-1, 2)
    assert c.tell() == 7
    assert c.read() == b"h"
    with pytest.raises(RuntimeError):
        c.seek(-1, 0)
    with pytest.raises(RuntimeError):
        c.seek(c.chunksize + 1, 0)


def test_chunk_skip_seekable_moves_to_next():
    raw = _chunk_bytes(b"data", b"abcd") + b"NEXT"
    f = io.BytesIO(raw)
    c = wave._Chunk(f, bigendian=False)
    c.read(1)
    c.skip()
    assert c.tell() == 4
    assert f.read(4) == b"NEXT"


def test_chunk_close_marks_closed_and_idempotent():
    raw = _chunk_bytes(b"data", b"abcd") + b"NEXT"
    c = wave._Chunk(io.BytesIO(raw), bigendian=False)
    c.close()
    assert c.closed is True
    c.close()  # idempotent
    with pytest.raises(ValueError):
        c.read(1)
    with pytest.raises(ValueError):
        c.tell()
    with pytest.raises(ValueError):
        c.seek(0)


class _Unseekable:
    """File-like wrapper whose tell() always fails."""

    def __init__(self, data):
        self._buf = io.BytesIO(data)
        self.read_calls = 0

    def read(self, n=-1):
        self.read_calls += 1
        return self._buf.read(n)

    def tell(self):
        raise OSError("no tell")


def test_chunk_unseekable_detected():
    raw = _chunk_bytes(b"data", b"abcd")
    c = wave._Chunk(_Unseekable(raw), bigendian=False)
    assert c.seekable is False
    with pytest.raises(OSError):
        c.seek(0)


def test_chunk_unseekable_skip_reads_through():
    raw = _chunk_bytes(b"data", b"abcd") + b"NEXT"
    f = _Unseekable(raw)
    c = wave._Chunk(f, bigendian=False)
    c.skip()
    assert c.tell() == 4
    assert f.read(4) == b"NEXT"


def test_chunk_unseekable_skip_raises_eof_when_short():
    raw = _chunk_bytes(b"data", b"abcdef", size=10)  # claims more than present
    c = wave._Chunk(_Unseekable(raw), bigendian=False)
    with pytest.raises(EOFError):
        c.skip()


# --------------------------------------------------------------------------
# open()
# --------------------------------------------------------------------------

def test_open_invalid_mode_raises(tmp_path):
    p = tmp_path / "x.wav"
    p.write_bytes(b"")
    with pytest.raises(wave.Error):
        wave.open(str(p), "x")


def test_open_read_str_mode_variants(tmp_path):
    raw = make_wave_bytes(data=b"\x00\x00")
    p = tmp_path / "a.wav"
    p.write_bytes(raw)
    for mode in ("r", "rb"):
        w = wave.open(str(p), mode)
        assert isinstance(w, wave.Wave_read)
        assert w.getnframes() == 1
        w.close()


def test_open_write_str_mode_variants(tmp_path):
    for mode in ("w", "wb"):
        p = tmp_path / ("out_%s.wav" % mode)
        w = wave.open(str(p), mode)
        assert isinstance(w, wave.Wave_write)
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00")
        w.close()
        assert p.read_bytes()[:4] == b"RIFF"


def test_open_mode_inferred_from_file_object_attribute(tmp_path):
    raw = make_wave_bytes(data=b"\x00\x00")
    p = tmp_path / "b.wav"
    p.write_bytes(raw)
    with open(str(p), "rb") as f:
        assert f.mode == "rb"
        w = wave.open(f)          # mode taken from f.mode
        assert isinstance(w, wave.Wave_read)
        assert w.getnchannels() == 1


def test_open_buffer_defaults_to_read():
    buf = io.BytesIO(make_wave_bytes(data=b"\x01\x02"))
    w = wave.open(buf)            # BytesIO has no .mode -> 'rb'
    assert isinstance(w, wave.Wave_read)
    assert w.getsampwidth() == 2


def test_open_missing_file_raises_filenotfound(tmp_path):
    with pytest.raises(FileNotFoundError):
        wave.open(str(tmp_path / "nope.wav"), "rb")


# --------------------------------------------------------------------------
# Wave_read
# --------------------------------------------------------------------------

def test_wave_read_params_and_getparams():
    raw = make_wave_bytes(nchannels=2, sampwidth=2, framerate=44100,
                          data=b"\x00" * 8)
    w = wave.open(io.BytesIO(raw), "rb")
    assert w.getnchannels() == 2
    assert w.getsampwidth() == 2
    assert w.getframerate() == 44100
    assert w.getnframes() == 2
    assert w.getcomptype() == "NONE"
    assert w.getcompname() == "not compressed"
    assert w.getparams() == wave._wave_params(2, 2, 44100, 2, "NONE",
                                              "not compressed")
    assert w.getparams() == (2, 2, 44100, 2, "NONE", "not compressed")


def test_wave_read_getfp_returns_chunk():
    raw = make_wave_bytes(data=b"\x00\x00")
    w = wave.open(io.BytesIO(raw), "rb")
    fp = w.getfp()
    assert isinstance(fp, wave._Chunk)
    # getfp returns the outer RIFF-level chunk reader.
    assert fp.getname() == b"RIFF"
    assert fp.tell() >= 4


def test_wave_read_readframes_and_tell():
    frames = b"".join(struct.pack("<h", i) for i in range(5))
    raw = make_wave_bytes(nchannels=1, sampwidth=2, framerate=8000, data=frames)
    w = wave.open(io.BytesIO(raw), "rb")
    assert w.tell() == 0
    first = w.readframes(2)
    assert first == frames[:4]
    assert w.tell() == 2
    rest = w.readframes(100)      # clamped to remaining
    assert rest == frames[4:]
    assert w.tell() == 5
    assert w.readframes(1) == b""


def test_wave_read_readframes_zero_returns_empty():
    raw = make_wave_bytes(data=b"\x00\x00\x00\x00")
    w = wave.open(io.BytesIO(raw), "rb")
    assert w.readframes(0) == b""
    assert w.tell() == 0


def test_wave_read_setpos_and_rewind():
    frames = bytes(range(8))
    raw = make_wave_bytes(nchannels=1, sampwidth=1, framerate=8000, data=frames)
    w = wave.open(io.BytesIO(raw), "rb")
    w.readframes(3)
    assert w.tell() == 3
    w.setpos(5)
    assert w.tell() == 5
    assert w.readframes(3) == frames[5:8]
    w.rewind()
    assert w.tell() == 0
    assert w.readframes(2) == frames[:2]


def test_wave_read_setpos_out_of_range():
    raw = make_wave_bytes(data=b"\x00\x00")
    w = wave.open(io.BytesIO(raw), "rb")
    with pytest.raises(wave.Error):
        w.setpos(-1)
    with pytest.raises(wave.Error):
        w.setpos(w.getnframes() + 1)
    w.setpos(0)  # boundary ok
    w.setpos(w.getnframes())  # boundary ok


def test_wave_read_readframes_24bit():
    frames = bytes(range(9))
    raw = make_wave_bytes(nchannels=1, sampwidth=3, framerate=8000, data=frames)
    w = wave.open(io.BytesIO(raw), "rb")
    assert w.getsampwidth() == 3
    assert w.getnframes() == 3
    assert w.readframes(1) == frames[:3]
    assert w.tell() == 1


def test_wave_read_extensible_pcm_accepted():
    raw = make_wave_bytes(nchannels=1, sampwidth=2, data=b"\x00\x00",
                          fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE)
    w = wave.open(io.BytesIO(raw), "rb")
    assert w.getsampwidth() == 2
    assert w.getcomptype() == "NONE"


def test_wave_read_extensible_unknown_subformat_rejected():
    bad = bytes(16)  # not the PCM GUID
    raw = make_wave_bytes(nchannels=1, sampwidth=2, data=b"\x00\x00",
                          fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE, subformat=bad)
    with pytest.raises(wave.Error):
        wave.open(io.BytesIO(raw), "rb")


def test_wave_read_unknown_format_tag_rejected():
    raw = make_wave_bytes(data=b"\x00\x00", fmt_tag=0x1234)
    with pytest.raises(wave.Error):
        wave.open(io.BytesIO(raw), "rb")


def test_wave_read_bad_sample_width():
    raw = make_wave_bytes(data=b"", bits_override=0)
    with pytest.raises(wave.Error):
        wave.open(io.BytesIO(raw), "rb")


def test_wave_read_bad_channel_count():
    raw = make_wave_bytes(nchannels=0, data=b"")
    with pytest.raises(wave.Error):
        wave.open(io.BytesIO(raw), "rb")


def test_wave_read_not_riff():
    with pytest.raises(wave.Error):
        wave.open(io.BytesIO(b"XXXX" + b"\x00" * 16), "rb")


def test_wave_read_not_wave():
    body = b"XXXX" + b"\x00" * 8
    raw = b"RIFF" + struct.pack("<L", len(body)) + body
    with pytest.raises(wave.Error):
        wave.open(io.BytesIO(raw), "rb")


def test_wave_read_data_before_fmt():
    data_chunk = b"data" + struct.pack("<L", 0)
    body = b"WAVE" + data_chunk
    raw = b"RIFF" + struct.pack("<L", len(body)) + body
    with pytest.raises(wave.Error):
        wave.open(io.BytesIO(raw), "rb")


def test_wave_read_missing_chunks():
    body = b"WAVE"
    raw = b"RIFF" + struct.pack("<L", len(body)) + body
    with pytest.raises(wave.Error):
        wave.open(io.BytesIO(raw), "rb")


def test_wave_read_truncated_fmt_chunk():
    fmt = struct.pack("<HH", wave.WAVE_FORMAT_PCM, 1)  # too short
    body = b"WAVE" + b"fmt " + struct.pack("<L", len(fmt)) + fmt
    raw = b"RIFF" + struct.pack("<L", len(body)) + body
    with pytest.raises(EOFError):
        wave.open(io.BytesIO(raw), "rb")


def test_wave_read_getmarkers_warns_and_returns_none():
    raw = make_wave_bytes(data=b"\x00\x00")
    w = wave.open(io.BytesIO(raw), "rb")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert w.getmarkers() is None
    assert any(issubclass(c.category, DeprecationWarning) for c in caught)


def test_wave_read_getmark_raises_with_warning():
    raw = make_wave_bytes(data=b"\x00\x00")
    w = wave.open(io.BytesIO(raw), "rb")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(wave.Error):
            w.getmark(1)
    assert any(issubclass(c.category, DeprecationWarning) for c in caught)


def test_wave_read_context_manager_and_close():
    raw = make_wave_bytes(data=b"\x00\x00")
    with wave.open(io.BytesIO(raw), "rb") as w:
        assert w.getnchannels() == 1
    assert w.getfp() is None       # closed
    w.close()                      # idempotent


def test_wave_read_convert_hook_applied():
    frames = b"\x01\x02\x03\x04"
    raw = make_wave_bytes(nchannels=1, sampwidth=2, data=frames)
    w = wave.open(io.BytesIO(raw), "rb")
    w._convert = lambda data: data[::-1]
    assert w.readframes(2) == frames[::-1]


def test_wave_read_from_str_path(tmp_path):
    p = tmp_path / "read.wav"
    p.write_bytes(make_wave_bytes(data=b"\x00\x00"))
    w = wave.open(str(p), "rb")
    assert w.getnframes() == 1
    w.close()


# --------------------------------------------------------------------------
# Wave_write
# --------------------------------------------------------------------------

def test_wave_write_setters_and_getters():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(2)
    w.setsampwidth(4)
    w.setframerate(22050)
    w.setnframes(7)
    assert w.getnchannels() == 2
    assert w.getsampwidth() == 4
    assert w.getframerate() == 22050
    # getnframes() reports frames actually *written*, not the header value.
    assert w.getnframes() == 0
    w.setcomptype("NONE", "not compressed")
    assert w.getparams()[3] == 7
    w.writeframes(b"\x00" * (4 * 2 * 3))   # 3 stereo frames
    assert w.getnframes() == 3
    w.close()
    assert w._file is None


def test_wave_write_framerate_rounds():
    w = wave.Wave_write(io.BytesIO())
    w.setframerate(8000.4)
    assert w.getframerate() == 8000
    w.setframerate(8000.6)
    assert w.getframerate() == 8001
    _safe_close(w)


def test_wave_write_setcomptype_and_getters():
    w = wave.Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.setcomptype("NONE", "not compressed")
    assert w.getcomptype() == "NONE"
    assert w.getcompname() == "not compressed"
    w.close()


def test_wave_write_unsupported_comptype():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error):
        w.setcomptype("ULAW", "mu-law")
    _safe_close(w)


def test_wave_write_getparams_before_complete():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error):
        w.getparams()
    _safe_close(w)


def test_wave_write_setparams_roundtrip():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    assert w.getparams() == (1, 2, 8000, 0, "NONE", "not compressed")
    w.writeframes(b"\x00\x00\x00\x00")
    w.close()


def test_wave_write_getter_errors_when_unset():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error):
        w.getnchannels()
    with pytest.raises(wave.Error):
        w.getsampwidth()
    with pytest.raises(wave.Error):
        w.getframerate()
    _safe_close(w)


def test_wave_write_bad_parameter_values():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error):
        w.setnchannels(0)
    with pytest.raises(wave.Error):
        w.setsampwidth(0)
    with pytest.raises(wave.Error):
        w.setsampwidth(5)
    with pytest.raises(wave.Error):
        w.setframerate(0)
    _safe_close(w)


def test_wave_write_tell_tracks_frames():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    assert w.tell() == 0
    w.writeframesraw(b"\x00\x00" * 3)
    assert w.tell() == 3
    w.writeframes(b"\x00\x00")
    assert w.tell() == 4
    w.close()


def test_wave_write_cannot_change_params_after_writing():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframesraw(b"\x00\x00")
    with pytest.raises(wave.Error):
        w.setnchannels(2)
    with pytest.raises(wave.Error):
        w.setsampwidth(1)
    with pytest.raises(wave.Error):
        w.setframerate(16000)
    with pytest.raises(wave.Error):
        w.setnframes(5)
    with pytest.raises(wave.Error):
        w.setcomptype("NONE", "x")
    with pytest.raises(wave.Error):
        w.setparams((1, 2, 8000, 0, "NONE", "x"))
    w.close()


def test_wave_write_header_errors_when_params_missing():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error):
        w.writeframesraw(b"\x00\x00")
    _safe_close(w)


def test_wave_write_ensure_header_reports_missing_sampwidth():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    with pytest.raises(wave.Error):
        w.writeframesraw(b"\x00\x00")
    _safe_close(w)


def test_wave_write_ensure_header_reports_missing_framerate():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    with pytest.raises(wave.Error):
        w.writeframesraw(b"\x00\x00")
    _safe_close(w)


def test_wave_write_setnframes_and_auto_patch():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    # deliberately wrong nframes -> header must be patched on close
    w.setnframes(99)
    w.writeframes(b"\x00\x00" * 4)
    w.close()
    r = wave.open(io.BytesIO(buf.getvalue()), "rb")
    assert r.getnframes() == 4
    assert r.readframes(4) == b"\x00\x00" * 4


def test_wave_write_writeframes_empty_patches_header():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframes(b"\x00\x00" * 2)
    w.writeframes(b"")            # triggers patch logic
    w.close()
    r = wave.open(io.BytesIO(buf.getvalue()), "rb")
    assert r.getnframes() == 2


def test_wave_write_accepts_bytearray_and_memoryview():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframes(bytearray(b"\x01\x02"))
    w.writeframes(memoryview(b"\x03\x04"))
    w.writeframes(array.array("h", [5, 6]))  # non-bytes path
    w.close()
    r = wave.open(io.BytesIO(buf.getvalue()), "rb")
    assert r.getnframes() == 4


def test_wave_write_convert_hook_applied():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
    w._convert = lambda data: bytes(b ^ 0xFF for b in data)
    w.writeframesraw(b"\x00\x01")
    w.close()
    r = wave.open(io.BytesIO(buf.getvalue()), "rb")
    assert r.readframes(2) == b"\xff\xfe"


def test_wave_write_marks_unsupported():
    w = wave.Wave_write(io.BytesIO())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(wave.Error):
            w.setmark(1, 0, "name")
    assert any(issubclass(c.category, DeprecationWarning) for c in caught)

    w2 = wave.Wave_write(io.BytesIO())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(wave.Error):
            w2.getmark(1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert w2.getmarkers() is None
    assert any(issubclass(c.category, DeprecationWarning) for c in caught)
    _safe_close(w)
    _safe_close(w2)


def test_wave_write_context_manager_closes():
    buf = io.BytesIO()
    with wave.Wave_write(buf) as w:
        w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        w.writeframes(b"\x00\x00")
    assert w._file is None
    r = wave.open(io.BytesIO(buf.getvalue()), "rb")
    assert r.getnframes() == 1


def test_wave_write_close_without_params_raises():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error):
        w.close()
    assert w._file is None


# --------------------------------------------------------------------------
# Round-trip and file-level behaviour.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("nchannels,sampwidth,framerate,nsamples", [
    (1, 1, 8000, 4),
    (1, 2, 44100, 8),
    (2, 2, 48000, 6),
    (1, 3, 8000, 5),
    (2, 4, 22050, 10),
])
def test_roundtrip_various_formats(tmp_path, nchannels, sampwidth, framerate,
                                   nsamples):
    frames = bytes(range(1, nsamples * nchannels * sampwidth + 1))
    p = tmp_path / "rt.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(nchannels)
        w.setsampwidth(sampwidth)
        w.setframerate(framerate)
        w.setnframes(nsamples)
        w.setcomptype("NONE", "not compressed")
        w.writeframes(frames)
    assert p.stat().st_size >= 44
    with wave.open(str(p), "rb") as r:
        assert r.getnchannels() == nchannels
        assert r.getsampwidth() == sampwidth
        assert r.getframerate() == framerate
        assert r.getnframes() == nsamples
        assert r.readframes(nsamples) == frames


def test_roundtrip_from_writer_bytes_helper():
    frames = b"\x01\x02\x03\x04\x05\x06\x07\x08"
    raw = written_wave_bytes(2, 2, 32000, frames)
    assert raw[:4] == b"RIFF"
    assert raw[8:12] == b"WAVE"
    r = wave.open(io.BytesIO(raw), "rb")
    assert r.getparams() == (2, 2, 32000, 2, "NONE", "not compressed")
    assert r.readframes(r.getnframes()) == frames


def test_write_unaligned_tail_is_dropped():
    # A write whose length is not a whole number of frames keeps only full
    # frames in the reported frame count.
    frames = b"\x01\x02\x03\x04\x05\x06"   # 1 full 4-byte frame + 2B
    raw = written_wave_bytes(2, 2, 32000, frames)
    r = wave.open(io.BytesIO(raw), "rb")
    assert r.getnframes() == 1
    assert r.readframes(r.getnframes()) == frames[:4]


def test_open_returns_distinct_instances():
    raw = make_wave_bytes(data=b"\x00\x00")
    a = wave.open(io.BytesIO(raw), "rb")
    b = wave.open(io.BytesIO(raw), "rb")
    assert a is not b
    assert isinstance(a, wave.Wave_read) and isinstance(b, wave.Wave_read)


def test_roundtrip_reopen_and_seek(tmp_path):
    frames = bytes(range(12))
    p = tmp_path / "seek.wav"
    with wave.open(str(p), "wb") as w:
        w.setparams((1, 1, 8000, len(frames), "NONE", "not compressed"))
        w.writeframes(frames)
    with wave.open(str(p), "rb") as r:
        assert r.readframes(4) == frames[0:4]
        r.setpos(8)
        assert r.readframes(4) == frames[8:12]
        r.rewind()
        assert r.readframes(2) == frames[0:2]
        assert r.tell() == 2


def test_written_header_fields_are_consistent(tmp_path):
    p = tmp_path / "hdr.wav"
    with wave.open(str(p), "wb") as w:
        w.setparams((2, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(b"\x00\x00\x00\x00" * 3)   # 3 stereo frames
    raw = p.read_bytes()
    assert raw[0:4] == b"RIFF"
    assert raw[8:12] == b"WAVE"
    assert raw[12:16] == b"fmt "
    assert raw[36:40] == b"data"
    riff_size = struct.unpack_from("<L", raw, 4)[0]
    assert riff_size == len(raw) - 8
    data_size = struct.unpack_from("<L", raw, 40)[0]
    assert data_size == 12
    fmt_tag, nch, rate, byterate, blockalign = struct.unpack_from("<HHLLH", raw, 20)
    assert fmt_tag == wave.WAVE_FORMAT_PCM
    assert (nch, rate, blockalign, byterate) == (2, 16000, 4, 64000)


# ==========================================================================
# Refinement pass: additional edge cases and behavioral invariants.
# ==========================================================================

class _SinkNoTell:
    """Write-only sink exposing no tell()/seek() (non-seekable output)."""

    def __init__(self):
        self.data = bytearray()

    def write(self, b):
        self.data += bytes(b)
        return len(b)

    def flush(self):
        pass


def test_wave_write_to_sink_without_tell():
    sink = _SinkNoTell()
    w = wave.Wave_write(sink)
    w.setparams((1, 2, 8000, 4, "NONE", "not compressed"))
    w.writeframes(b"\x01\x02" * 4)
    w.close()
    raw = bytes(sink.data)
    assert raw[:4] == b"RIFF"
    assert raw[8:12] == b"WAVE"
    r = wave.open(io.BytesIO(raw), "rb")
    assert r.getnframes() == 4
    assert r.readframes(4) == b"\x01\x02" * 4


def test_wave_read_unseekable_initial_read_then_rewind_fails():
    frames = bytes(range(8))
    raw = make_wave_bytes(nchannels=1, sampwidth=1, framerate=8000, data=frames)
    w = wave.open(_Unseekable(raw), "rb")
    assert w.readframes(4) == frames[:4]      # no seek needed initially
    assert w.tell() == 4
    w.rewind()                                # forces a seek on next read
    with pytest.raises(OSError):
        w.readframes(1)


def test_wave_read_skips_unknown_chunks():
    fmt = struct.pack("<HHLLH", wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 1)
    fmt += struct.pack("<H", 8)
    fmt_chunk = b"fmt " + struct.pack("<L", len(fmt)) + fmt
    extra = b"LIST" + struct.pack("<L", 4) + b"abcd"
    data = bytes(range(4))
    data_chunk = b"data" + struct.pack("<L", len(data)) + data
    body = b"WAVE" + fmt_chunk + extra + data_chunk
    raw = b"RIFF" + struct.pack("<L", len(body)) + body
    w = wave.open(io.BytesIO(raw), "rb")
    assert w.getnframes() == 4
    assert w.readframes(4) == data
    w.close()


def test_wave_read_extensible_truncated_subformat():
    fmt = struct.pack("<HHLLH", wave.WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    fmt += struct.pack("<H", 16)
    fmt += struct.pack("<HHL", 22, 16, 0) + b"\x00" * 10   # short GUID
    fmt_chunk = b"fmt " + struct.pack("<L", len(fmt)) + fmt
    data_chunk = b"data" + struct.pack("<L", 0)
    body = b"WAVE" + fmt_chunk + data_chunk
    raw = b"RIFF" + struct.pack("<L", len(body)) + body
    with pytest.raises(EOFError):
        wave.open(io.BytesIO(raw), "rb")


def test_wave_open_bytes_mode_rejected():
    raw = make_wave_bytes(data=b"\x00\x00")
    with pytest.raises(wave.Error):
        wave.open(io.BytesIO(raw), b"rb")


@pytest.mark.parametrize("mode", ["x", "a", "r+", "rb+", "w+", "ab"])
def test_wave_open_invalid_modes(mode):
    with pytest.raises(wave.Error):
        wave.open(io.BytesIO(b""), mode)


def test_wave_write_close_is_idempotent():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframes(b"\x00\x00")
    w.close()
    w.close()  # second close is a no-op
    r = wave.open(io.BytesIO(buf.getvalue()), "rb")
    assert r.getnframes() == 1


def test_wave_read_close_is_idempotent():
    raw = make_wave_bytes(data=b"\x00\x00")
    w = wave.open(io.BytesIO(raw), "rb")
    w.close()
    w.close()


def test_wave_write_without_setnframes_uses_actual_count():
    buf = io.BytesIO()
    with wave.Wave_write(buf) as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        # nframes deliberately left unset
        w.writeframes(b"\x00\x00" * 5)
    r = wave.open(io.BytesIO(buf.getvalue()), "rb")
    assert r.getnframes() == 5
    assert r.tell() == 0
    assert len(r.readframes(5)) == 10


def test_readframes_returns_bytes_and_tracks_stereo_pos():
    frames = b"".join(struct.pack("<hh", i, -i) for i in range(4))  # 4 stereo
    raw = make_wave_bytes(nchannels=2, sampwidth=2, framerate=48000, data=frames)
    w = wave.open(io.BytesIO(raw), "rb")
    chunk = w.readframes(2)
    assert isinstance(chunk, bytes)
    assert chunk == frames[:8]
    assert w.tell() == 2
    w.setpos(3)
    assert w.readframes(1) == frames[12:16]
    assert w.tell() == 4
    assert w.readframes(1) == b""


def test_getparams_namedtuple_field_access():
    raw = make_wave_bytes(nchannels=2, sampwidth=3, framerate=96000,
                          data=b"\x00" * 6)
    w = wave.open(io.BytesIO(raw), "rb")
    p = w.getparams()
    assert isinstance(p, wave._wave_params)
    assert (p.nchannels, p.sampwidth, p.framerate) == (2, 3, 96000)
    assert p.comptype == "NONE"
    assert p.comptype == w.getcomptype()
    assert p.nframes == w.getnframes()


def test_wave_write_writeframesraw_updates_tell_and_getnframes():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframesraw(b"\x00\x00" * 7)
    assert w.tell() == 7
    assert w.getnframes() == 7
    w.writeframesraw(b"\x00\x00" * 3)
    assert w.tell() == 10
    w.close()


def test_byteswap_branch_roundtrip_bigendian(monkeypatch):
    # Force the ``sys.byteorder == 'big'`` branch in both reader and writer.
    monkeypatch.setattr(sys, "byteorder", "big")
    buf = io.BytesIO()
    with wave.Wave_write(buf) as w:
        w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        w.writeframes(b"\x01\x02\x03\x04")
    # Writer stored byte-swapped samples; raw payload differs from input.
    assert buf.getvalue()[-4:] == b"\x02\x01\x04\x03"
    r = wave.open(io.BytesIO(buf.getvalue()), "rb")
    assert r.readframes(2) == b"\x01\x02\x03\x04"   # swapped back on read


def test_byteswap_odd_length_raises_indexerror():
    # _byteswap assumes a multiple of ``width``; documenting the edge.
    with pytest.raises(IndexError):
        wave._byteswap(b"\x01\x02\x03\x04\x05", 2)


def test_chunk_skip_after_full_read_is_noop():
    raw = _chunk_bytes(b"data", b"abc") + b"\x00" + b"NEXT"
    f = io.BytesIO(raw)
    c = wave._Chunk(f, bigendian=False)
    assert c.read() == b"abc"
    assert c.tell() == 4              # 3 data bytes + 1 alignment pad
    assert f.read(1) == b"N"          # pad already consumed during read
    c.skip()                          # nothing left to skip (no-op)
    assert f.read(3) == b"EXT"
