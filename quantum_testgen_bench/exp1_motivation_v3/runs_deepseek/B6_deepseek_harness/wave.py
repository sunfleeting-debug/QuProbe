"""Comprehensive, deterministic pytest suite for the installed ``wave`` module.

The suite only imports the real installed package ``wave`` (never
``target_source_readonly``).  It exercises private helpers, the chunk parser,
the reader, the writer and the module level ``open`` factory.
"""

import builtins
import io
import struct
import sys
import warnings

import pytest

import wave

WAVE_FORMAT_PCM = 0x0001
WAVE_FORMAT_EXTENSIBLE = 0xFFFE
KSDATAFORMAT_SUBTYPE_PCM = (
    b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x008\x9bq"
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def fmt_payload(nchannels=1, sampwidth=2, framerate=8000, format_tag=WAVE_FORMAT_PCM,
                bits=None):
    if bits is None:
        bits = sampwidth * 8
    block_align = nchannels * sampwidth
    byte_rate = framerate * block_align
    return struct.pack(
        "<HHLLH", format_tag, nchannels, framerate, byte_rate, block_align
    ) + struct.pack("<H", bits)


def build_wav(nchannels=1, sampwidth=2, framerate=8000, frames=b"",
              format_tag=WAVE_FORMAT_PCM, extra_fmt=b"", data_size=None,
              bits=None):
    fmt = fmt_payload(nchannels, sampwidth, framerate, format_tag, bits) + extra_fmt
    if data_size is None:
        data_size = len(frames)
    body = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<L", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<L", data_size)
        + frames
    )
    return b"RIFF" + struct.pack("<L", len(body)) + body


def extensible_wav(subformat=KSDATAFORMAT_SUBTYPE_PCM, nchannels=1, sampwidth=2,
                   framerate=8000, frames=b"\x01\x02", short=False):
    base = fmt_payload(nchannels, sampwidth, framerate, WAVE_FORMAT_EXTENSIBLE)
    tail = struct.pack("<HHL", 22, sampwidth * 8, 0)
    if short:
        tail += subformat[:8]
    else:
        tail += subformat
    return build_wav(nchannels, sampwidth, framerate, frames,
                     format_tag=WAVE_FORMAT_EXTENSIBLE, extra_fmt=tail)


class ModeBytesIO(io.BytesIO):
    """BytesIO that reports a ``mode`` attribute like a real file object."""

    def __init__(self, *args, mode="rb", **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = mode


class NonSeekableReader:
    """Minimal read-only, non-seekable binary stream."""

    def __init__(self, data):
        self._buf = io.BytesIO(data)

    def read(self, size=-1):
        return self._buf.read(size)

    def tell(self):
        raise OSError("not seekable")

    def seek(self, *args):
        raise OSError("not seekable")

    def close(self):
        self._buf.close()


class NonSeekableWriter:
    """Minimal write-only, non-seekable binary stream."""

    def __init__(self):
        self.buf = bytearray()

    def write(self, data):
        self.buf += bytes(data)
        return len(data)

    def flush(self):
        pass

    def close(self):
        pass


# ---------------------------------------------------------------------------
# module surface
# ---------------------------------------------------------------------------

def test_module_exports_and_error_type():
    assert wave.__all__ == ["open", "Error", "Wave_read", "Wave_write"]
    assert issubclass(wave.Error, Exception)
    assert issubclass(wave.Wave_read, object)
    assert issubclass(wave.Wave_write, object)


def test_wave_params_namedtuple_fields():
    params = wave._wave_params(1, 2, 8000, 4, "NONE", "not compressed")
    assert params._fields == (
        "nchannels", "sampwidth", "framerate", "nframes", "comptype", "compname"
    )
    assert tuple(params) == (1, 2, 8000, 4, "NONE", "not compressed")


# ---------------------------------------------------------------------------
# _byteswap
# ---------------------------------------------------------------------------

def test_byteswap_width_two():
    assert wave._byteswap(b"\x01\x02\x03\x04", 2) == b"\x02\x01\x04\x03"


def test_byteswap_width_four():
    assert wave._byteswap(b"\x01\x02\x03\x04\x05\x06\x07\x08", 4) == (
        b"\x04\x03\x02\x01\x08\x07\x06\x05"
    )


def test_byteswap_width_one_is_identity():
    assert wave._byteswap(b"\x01\x02\x03", 1) == b"\x01\x02\x03"


def test_byteswap_empty():
    assert wave._byteswap(b"", 2) == b""


# ---------------------------------------------------------------------------
# _Chunk
# ---------------------------------------------------------------------------

def make_chunk_file(name=b"abcd", size=4, payload=b"", bigendian=False,
                    inclheader=False, align=True, extra=b""):
    raw = name + struct.pack("<L", size) + payload + extra
    return wave._Chunk(io.BytesIO(raw), align=align, bigendian=bigendian,
                       inclheader=inclheader)


def test_chunk_name_and_size_little_endian():
    chunk = make_chunk_file(name=b"data", size=4)
    assert chunk.getname() == b"data"
    assert chunk.chunksize == 4
    assert chunk.size_read == 0
    assert chunk.tell() == 0
    assert not chunk.closed


def test_chunk_bigendian_size():
    raw = b"RIFF" + struct.pack(">L", 0x01020304)
    chunk = wave._Chunk(io.BytesIO(raw), bigendian=True)
    assert chunk.chunksize == 0x01020304


def test_chunk_inclheader_subtracts_eight():
    chunk = make_chunk_file(name=b"data", size=12, inclheader=True)
    assert chunk.chunksize == 4


def test_chunk_short_name_raises_eof():
    with pytest.raises(EOFError):
        wave._Chunk(io.BytesIO(b"abc"))


def test_chunk_short_size_raises_eof():
    with pytest.raises(EOFError):
        wave._Chunk(io.BytesIO(b"abcd\x01\x02"))


def test_chunk_read_all_and_size_read():
    chunk = make_chunk_file(name=b"data", size=4, payload=b"wxyz")
    assert chunk.read() == b"wxyz"
    assert chunk.tell() == 4
    assert chunk.read() == b""


def test_chunk_read_clamps_to_remaining():
    chunk = make_chunk_file(name=b"data", size=4, payload=b"wxyz")
    assert chunk.read(2) == b"wx"
    assert chunk.tell() == 2
    assert chunk.read(100) == b"yz"
    assert chunk.tell() == 4


def test_chunk_read_after_chunksize_returns_empty_without_reading():
    chunk = make_chunk_file(name=b"data", size=4, payload=b"wxyz")
    assert chunk.read(4) == b"wxyz"
    assert chunk.read(4) == b""


def test_chunk_odd_size_alignment_consumes_pad_byte():
    raw = b"data" + struct.pack("<L", 3) + b"abc" + b"\x00" + b"next"
    f = io.BytesIO(raw)
    chunk = wave._Chunk(f, bigendian=False, align=True)
    assert chunk.read() == b"abc"
    assert chunk.tell() == 4  # 3 data bytes + 1 alignment byte
    assert f.read(4) == b"next"


def test_chunk_odd_size_no_alignment_leaves_pad_byte():
    raw = b"data" + struct.pack("<L", 3) + b"abc" + b"\x00" + b"next"
    f = io.BytesIO(raw)
    chunk = wave._Chunk(f, bigendian=False, align=False)
    assert chunk.read() == b"abc"
    assert f.read(1) == b"\x00"


def test_chunk_seek_whence_start():
    chunk = make_chunk_file(name=b"data", size=4, payload=b"wxyz")
    chunk.seek(2, 0)
    assert chunk.tell() == 2
    assert chunk.read() == b"yz"


def test_chunk_seek_whence_current():
    chunk = make_chunk_file(name=b"data", size=4, payload=b"wxyz")
    chunk.read(1)
    chunk.seek(2, 1)
    assert chunk.tell() == 3
    assert chunk.read() == b"z"


def test_chunk_seek_whence_end():
    chunk = make_chunk_file(name=b"data", size=4, payload=b"wxyz")
    chunk.seek(-2, 2)
    assert chunk.tell() == 2
    assert chunk.read() == b"yz"


def test_chunk_seek_out_of_range_raises_runtime_error():
    chunk = make_chunk_file(name=b"data", size=4, payload=b"wxyz")
    with pytest.raises(RuntimeError):
        chunk.seek(5, 0)
    with pytest.raises(RuntimeError):
        chunk.seek(-1, 0)


def test_chunk_seek_on_closed_raises_value_error():
    chunk = make_chunk_file(name=b"data", size=4, payload=b"wxyz")
    chunk.close()
    with pytest.raises(ValueError):
        chunk.seek(0)
    with pytest.raises(ValueError):
        chunk.tell()
    with pytest.raises(ValueError):
        chunk.read()
    with pytest.raises(ValueError):
        chunk.skip()


def test_chunk_seek_non_seekable_raises_oserror():
    chunk = wave._Chunk(NonSeekableReader(b"data" + struct.pack("<L", 2) + b"ab"))
    assert chunk.seekable is False
    with pytest.raises(OSError):
        chunk.seek(1)


def test_chunk_close_skips_remaining_and_is_idempotent():
    f = io.BytesIO(b"data" + struct.pack("<L", 4) + b"wxyz" + b"after")
    chunk = wave._Chunk(f, bigendian=False)
    chunk.close()
    assert chunk.closed is True
    assert f.read(5) == b"after"
    # second close is a no-op
    chunk.close()
    assert chunk.closed is True


def test_chunk_skip_uses_seek_when_seekable():
    f = io.BytesIO(b"data" + struct.pack("<L", 4) + b"wxyz" + b"after")
    chunk = wave._Chunk(f, bigendian=False)
    chunk.skip()
    assert chunk.size_read == 4
    assert f.read(5) == b"after"


def test_chunk_skip_non_seekable_reads_loop():
    chunk = wave._Chunk(
        NonSeekableReader(b"data" + struct.pack("<L", 4) + b"wxyz" + b"after"),
        bigendian=False,
    )
    chunk.skip()
    assert chunk.size_read == 4
    assert chunk.closed is False


def test_chunk_skip_odd_aligned_non_seekable():
    chunk = wave._Chunk(
        NonSeekableReader(b"data" + struct.pack("<L", 3) + b"abc" + b"\x00"),
        bigendian=False,
    )
    chunk.skip()
    # skip() adds the alignment byte when align is set
    assert chunk.size_read == 4


# ---------------------------------------------------------------------------
# Wave_read: happy paths
# ---------------------------------------------------------------------------

def test_read_basic_parameters():
    data = build_wav(nchannels=2, sampwidth=2, framerate=44100, frames=b"\x00" * 16)
    r = wave.Wave_read(io.BytesIO(data))
    assert r.getnchannels() == 2
    assert r.getsampwidth() == 2
    assert r.getframerate() == 44100
    assert r.getnframes() == 4
    assert r.getcomptype() == "NONE"
    assert r.getcompname() == "not compressed"
    r.close()


def test_read_getparams_matches_getters():
    data = build_wav(nchannels=1, sampwidth=1, framerate=8000, frames=b"abcd")
    r = wave.Wave_read(io.BytesIO(data))
    params = r.getparams()
    assert isinstance(params, wave._wave_params)
    assert params == wave._wave_params(1, 1, 8000, 4, "NONE", "not compressed")
    assert params.nchannels == r.getnchannels()
    assert params.nframes == r.getnframes()
    r.close()


def test_read_getfp_returns_chunk():
    data = build_wav(frames=b"ab")
    r = wave.Wave_read(io.BytesIO(data))
    assert isinstance(r.getfp(), wave._Chunk)
    r.close()


def test_read_readframes_partial_and_position():
    frames = b"\x00\x01\x02\x03\x04\x05\x06\x07"
    r = wave.Wave_read(io.BytesIO(build_wav(sampwidth=2, frames=frames)))
    assert r.tell() == 0
    assert r.readframes(2) == frames[:4]
    assert r.tell() == 2
    assert r.readframes(2) == frames[4:]
    assert r.tell() == 4
    assert r.readframes(1) == b""
    r.close()


def test_read_readframes_zero_returns_empty():
    r = wave.Wave_read(io.BytesIO(build_wav(frames=b"abcd")))
    assert r.readframes(0) == b""
    assert r.tell() == 0
    r.close()


def test_read_readframes_more_than_available():
    r = wave.Wave_read(io.BytesIO(build_wav(sampwidth=2, frames=b"\x01\x02\x03\x04")))
    assert r.readframes(1000) == b"\x01\x02\x03\x04"
    assert r.tell() == 2
    assert r.readframes(1) == b""
    r.close()


def test_read_nframes_floored_when_data_not_multiple_of_framesize():
    r = wave.Wave_read(io.BytesIO(build_wav(sampwidth=2, frames=b"\x01\x02\x03\x04\x05")))
    assert r.getnframes() == 2
    # chunk reads clamp to the data chunk size, so the trailing half frame is returned
    assert r.readframes(10) == b"\x01\x02\x03\x04\x05"
    assert r.tell() == 2
    r.close()


def test_read_rewind_resets_position():
    r = wave.Wave_read(io.BytesIO(build_wav(sampwidth=1, frames=b"abcd")))
    assert r.readframes(2) == b"ab"
    r.rewind()
    assert r.tell() == 0
    assert r.readframes(2) == b"ab"
    r.close()


def test_read_setpos_and_read_from_position():
    r = wave.Wave_read(io.BytesIO(build_wav(sampwidth=1, frames=b"abcdef")))
    r.setpos(4)
    assert r.tell() == 4
    assert r.readframes(2) == b"ef"
    r.setpos(0)
    assert r.readframes(1) == b"a"
    r.close()


def test_read_setpos_out_of_range_raises():
    r = wave.Wave_read(io.BytesIO(build_wav(sampwidth=1, frames=b"abcd")))
    with pytest.raises(wave.Error):
        r.setpos(-1)
    with pytest.raises(wave.Error):
        r.setpos(5)
    r.close()


def test_read_setpos_at_end_is_allowed():
    r = wave.Wave_read(io.BytesIO(build_wav(sampwidth=1, frames=b"abcd")))
    r.setpos(4)
    assert r.tell() == 4
    assert r.readframes(1) == b""
    r.close()


def test_read_odd_data_chunk_alignment_does_not_leak_into_reads():
    # data chunk of 3 mono 8-bit frames, followed by an aligned chunk.
    fmt = fmt_payload(1, 1, 8000)
    body = (
        b"WAVE"
        + b"fmt " + struct.pack("<L", len(fmt)) + fmt
        + b"data" + struct.pack("<L", 3) + b"abc"
        + b"junk" + struct.pack("<L", 2) + b"hi"
    )
    data = b"RIFF" + struct.pack("<L", len(body)) + body
    r = wave.Wave_read(io.BytesIO(data))
    assert r.getnframes() == 3
    assert r.readframes(3) == b"abc"
    assert r.readframes(1) == b""
    r.close()


def test_read_convert_hook_is_applied():
    r = wave.Wave_read(io.BytesIO(build_wav(sampwidth=1, frames=b"abcd")))
    r._convert = lambda d: bytes(reversed(d))
    assert r.readframes(2) == b"ba"
    assert r.tell() == 2
    r.close()


def test_read_from_path_closes_opened_file(tmp_path):
    p = tmp_path / "sample.wav"
    p.write_bytes(build_wav(sampwidth=1, frames=b"abcd"))
    r = wave.open(str(p), "rb")
    opened = r._i_opened_the_file
    assert opened is not None
    assert not opened.closed
    r.close()
    assert opened.closed
    assert r.getnframes() == 4


def test_read_context_manager_closes(tmp_path):
    p = tmp_path / "ctx.wav"
    p.write_bytes(build_wav(sampwidth=1, frames=b"abcd"))
    with wave.open(str(p), "rb") as r:
        assert r.readframes(4) == b"abcd"
    assert r.getfp() is None


def test_read_close_is_idempotent():
    r = wave.Wave_read(io.BytesIO(build_wav(frames=b"ab")))
    r.close()
    r.close()
    assert r._file is None


# ---------------------------------------------------------------------------
# Wave_read: error conditions
# ---------------------------------------------------------------------------

def test_read_not_riff_raises():
    with pytest.raises(wave.Error, match="RIFF"):
        wave.Wave_read(io.BytesIO(b"XXXX" + struct.pack("<L", 4) + b"WAVE"))


def test_read_not_wave_raises():
    with pytest.raises(wave.Error, match="WAVE"):
        wave.Wave_read(io.BytesIO(b"RIFF" + struct.pack("<L", 4) + b"AVI "))


def test_read_empty_file_raises_eof():
    with pytest.raises(EOFError):
        wave.Wave_read(io.BytesIO(b""))


def test_read_missing_chunks_raises():
    body = b"WAVE"
    data = b"RIFF" + struct.pack("<L", len(body)) + body
    with pytest.raises(wave.Error, match="missing"):
        wave.Wave_read(io.BytesIO(data))


def test_read_data_before_fmt_raises():
    body = b"WAVE" + b"data" + struct.pack("<L", 2) + b"ab"
    data = b"RIFF" + struct.pack("<L", len(body)) + body
    with pytest.raises(wave.Error, match="data chunk before fmt"):
        wave.Wave_read(io.BytesIO(data))


def test_read_unknown_format_tag_raises():
    data = build_wav(format_tag=0x0002, frames=b"ab")
    with pytest.raises(wave.Error, match="unknown format"):
        wave.Wave_read(io.BytesIO(data))


def test_read_truncated_fmt_chunk_raises_eof():
    fmt = b"\x01\x00\x01\x00"  # too short for the 14-byte unpack
    body = b"WAVE" + b"fmt " + struct.pack("<L", len(fmt)) + fmt
    data = b"RIFF" + struct.pack("<L", len(body)) + body
    with pytest.raises(EOFError):
        wave.Wave_read(io.BytesIO(data))


def test_read_bad_sample_width_raises():
    data = build_wav(sampwidth=2, bits=0, frames=b"ab")
    with pytest.raises(wave.Error, match="bad sample width"):
        wave.Wave_read(io.BytesIO(data))


def test_read_bad_channels_raises():
    data = build_wav(nchannels=0, frames=b"ab")
    with pytest.raises(wave.Error, match="bad # of channels"):
        wave.Wave_read(io.BytesIO(data))


def test_read_extensible_pcm_subformat_accepted():
    data = extensible_wav()
    r = wave.Wave_read(io.BytesIO(data))
    assert r.getnchannels() == 1
    assert r.getsampwidth() == 2
    assert r.getnframes() == 1
    assert r.getcomptype() == "NONE"
    r.close()


def test_read_extensible_unknown_subformat_raises():
    data = extensible_wav(subformat=b"\x00" * 16)
    with pytest.raises(wave.Error, match="unknown extended format"):
        wave.Wave_read(io.BytesIO(data))


def test_read_extensible_short_subformat_raises_eof():
    data = extensible_wav(subformat=KSDATAFORMAT_SUBTYPE_PCM, short=True)
    with pytest.raises(EOFError):
        wave.Wave_read(io.BytesIO(data))


def test_read_non_seekable_first_read_works_but_rewind_fails():
    data = build_wav(sampwidth=1, frames=b"abcd")
    r = wave.Wave_read(NonSeekableReader(data))
    assert r.getnframes() == 4
    assert r.readframes(4) == b"abcd"
    r.rewind()
    with pytest.raises(OSError):
        r.readframes(1)
    r.close()


def test_read_getmarkers_warns_and_returns_none():
    r = wave.Wave_read(io.BytesIO(build_wav(frames=b"ab")))
    with pytest.warns(DeprecationWarning):
        assert r.getmarkers() is None
    r.close()


def test_read_getmark_warns_and_raises():
    r = wave.Wave_read(io.BytesIO(build_wav(frames=b"ab")))
    with pytest.warns(DeprecationWarning):
        with pytest.raises(wave.Error, match="no marks"):
            r.getmark(1)
    r.close()


# ---------------------------------------------------------------------------
# Wave_write: parameters
# ---------------------------------------------------------------------------

def test_write_set_and_get_params():
    w = wave.Wave_write(io.BytesIO())
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(44100)
    w.setnframes(10)
    w.setcomptype("NONE", "not compressed")
    assert w.getnchannels() == 2
    assert w.getsampwidth() == 2
    assert w.getframerate() == 44100
    assert w.getcomptype() == "NONE"
    assert w.getcompname() == "not compressed"
    assert w.getparams() == wave._wave_params(
        2, 2, 44100, 10, "NONE", "not compressed"
    )
    w.close()


def test_write_getnframes_reflects_frames_written():
    w = wave.Wave_write(io.BytesIO())
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    assert w.getnframes() == 0
    w.writeframes(b"\x00\x00" * 3)
    assert w.getnframes() == 3
    assert w.tell() == 3
    w.close()


def test_write_framerate_is_rounded_to_int():
    w = wave.Wave_write(io.BytesIO())
    try:
        w.setframerate(8000.6)
        assert w.getframerate() == 8001
    finally:
        w._file = None


def test_write_setparams_accepts_tuple_and_list():
    for params in [(1, 1, 8000, 0, "NONE", "not compressed"),
                   [2, 2, 16000, 0, "NONE", "not compressed"]]:
        w = wave.Wave_write(io.BytesIO())
        w.setparams(params)
        assert w.getparams()[:4] == tuple(params[:4])
        w.close()


def test_write_getters_raise_before_set():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match="channels not set"):
        w.getnchannels()
    with pytest.raises(wave.Error, match="sample width not set"):
        w.getsampwidth()
    with pytest.raises(wave.Error, match="frame rate not set"):
        w.getframerate()
    with pytest.raises(wave.Error, match="not all parameters set"):
        w.getparams()
    w._file = None


def test_write_bad_values_raise():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match="bad # of channels"):
        w.setnchannels(0)
    with pytest.raises(wave.Error, match="bad sample width"):
        w.setsampwidth(0)
    with pytest.raises(wave.Error, match="bad sample width"):
        w.setsampwidth(5)
    with pytest.raises(wave.Error, match="bad frame rate"):
        w.setframerate(0)
    with pytest.raises(wave.Error, match="bad frame rate"):
        w.setframerate(-1)
    with pytest.raises(wave.Error, match="unsupported compression"):
        w.setcomptype("ULAW", "mu-law")
    w._file = None


def test_write_cannot_change_params_after_data():
    w = wave.Wave_write(io.BytesIO())
    w.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
    w.writeframesraw(b"a")
    for call in (
        lambda: w.setnchannels(2),
        lambda: w.setsampwidth(2),
        lambda: w.setframerate(16000),
        lambda: w.setnframes(5),
        lambda: w.setcomptype("NONE", "x"),
        lambda: w.setparams((2, 2, 16000, 0, "NONE", "x")),
    ):
        with pytest.raises(wave.Error, match="after starting to write"):
            call()
    w.close()


def test_write_markers_warn_and_raise():
    w = wave.Wave_write(io.BytesIO())
    with pytest.warns(DeprecationWarning):
        assert w.getmarkers() is None
    with pytest.warns(DeprecationWarning):
        with pytest.raises(wave.Error, match="no marks"):
            w.getmark(1)
    with pytest.warns(DeprecationWarning):
        with pytest.raises(wave.Error, match="not supported"):
            w.setmark(1, 0, "name")
    w._file = None


# ---------------------------------------------------------------------------
# Wave_write: output and header handling
# ---------------------------------------------------------------------------

def test_write_roundtrip_to_bytesio():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
    frames = struct.pack("<4h", 1, -1, 2, -2)
    w.writeframes(frames)
    w.close()
    raw = buf.getvalue()
    assert raw[:4] == b"RIFF"
    assert raw[8:12] == b"WAVE"
    r = wave.Wave_read(io.BytesIO(raw))
    assert r.getparams()[:4] == (2, 2, 44100, 2)
    assert r.readframes(2) == frames
    r.close()


def test_write_header_patched_to_actual_size():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 1, 8000, 100, "NONE", "not compressed"))  # wrong nframes
    w.writeframes(b"abcd")
    w.close()
    raw = buf.getvalue()
    # RIFF size = 36 + data length (4)
    assert struct.unpack_from("<L", raw, 4)[0] == 36 + 4
    # data chunk size
    assert struct.unpack_from("<L", raw, 40)[0] == 4
    r = wave.Wave_read(io.BytesIO(raw))
    assert r.getnframes() == 4
    assert r.readframes(4) == b"abcd"
    r.close()


def test_writeframesraw_does_not_patch_but_close_does():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 1, 8000, 50, "NONE", "not compressed"))
    w.writeframesraw(b"abcd")
    # header still advertises 50 frames at this point
    assert struct.unpack_from("<L", buf.getvalue(), 40)[0] == 50
    w.close()
    assert struct.unpack_from("<L", buf.getvalue(), 40)[0] == 4


def test_write_preset_correct_nframes_needs_no_patch():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 1, 8000, 4, "NONE", "not compressed"))
    w.writeframes(b"abcd")
    assert struct.unpack_from("<L", buf.getvalue(), 40)[0] == 4
    assert w._datalength == w._datawritten
    w.close()


def test_write_nframes_computed_from_first_raw_write():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframesraw(b"\x00\x00" * 2)
    # nframes was derived from the initial data size
    assert struct.unpack_from("<L", buf.getvalue(), 40)[0] == 4
    assert w.getnframes() == 2
    w.close()


def test_write_non_multiple_frame_data_patches_full_byte_length():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframes(b"\x01\x02\x03")  # 1.5 frames
    w.close()
    assert struct.unpack_from("<L", buf.getvalue(), 40)[0] == 3
    r = wave.Wave_read(io.BytesIO(buf.getvalue()))
    assert r.getnframes() == 1
    r.close()


def test_write_empty_frames_writes_header():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
    w.writeframes(b"")
    w.close()
    assert buf.getvalue()[:4] == b"RIFF"
    r = wave.Wave_read(io.BytesIO(buf.getvalue()))
    assert r.getnframes() == 0
    assert r.readframes(1) == b""
    r.close()


def test_write_accepts_bytearray_and_memoryview():
    for payload in (bytearray(b"abcd"), memoryview(b"abcd")):
        buf = io.BytesIO()
        w = wave.Wave_write(buf)
        w.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
        w.writeframes(payload)
        w.close()
        r = wave.Wave_read(io.BytesIO(buf.getvalue()))
        assert r.readframes(4) == b"abcd"
        r.close()


def test_write_convert_hook_is_applied():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
    w._convert = lambda d: bytes(reversed(bytes(d)))
    w.writeframes(b"abcd")
    w.close()
    raw = buf.getvalue()
    assert raw.endswith(b"dcba")


def test_write_to_path_and_read_back(tmp_path):
    p = tmp_path / "out.wav"
    with wave.open(str(p), "wb") as w:
        w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        w.writeframes(b"\x10\x00\x20\x00")
    with wave.open(str(p), "rb") as r:
        assert r.getframerate() == 8000
        assert r.readframes(2) == b"\x10\x00\x20\x00"


def test_write_non_seekable_with_exact_nframes():
    out = NonSeekableWriter()
    w = wave.Wave_write(out)
    w.setparams((1, 1, 8000, 4, "NONE", "not compressed"))
    w.writeframes(b"abcd")
    w.close()
    assert w._form_length_pos is None
    r = wave.Wave_read(io.BytesIO(bytes(out.buf)))
    assert r.readframes(4) == b"abcd"
    r.close()


def test_write_missing_params_raise_on_first_write():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match="# channels not specified"):
        w.writeframes(b"a")
    w.setnchannels(1)
    with pytest.raises(wave.Error, match="sample width not specified"):
        w.writeframes(b"a")
    w.setsampwidth(1)
    with pytest.raises(wave.Error, match="sampling rate not specified"):
        w.writeframes(b"a")
    w._file = None


def test_write_close_without_params_raises_and_releases_file():
    w = wave.Wave_write(io.BytesIO())
    with pytest.raises(wave.Error, match="# channels not specified"):
        w.close()
    assert w._file is None
    w.close()  # now a no-op


def test_write_close_is_idempotent():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
    w.writeframes(b"a")
    w.close()
    w.close()
    assert w._file is None


def test_write_context_manager_closes():
    buf = io.BytesIO()
    with wave.Wave_write(buf) as w:
        w.setparams((1, 1, 8000, 1, "NONE", "not compressed"))
        w.writeframes(b"a")
    assert w._file is None
    assert buf.getvalue()[:4] == b"RIFF"


# ---------------------------------------------------------------------------
# module level open()
# ---------------------------------------------------------------------------

def test_open_default_mode_for_plain_file_object():
    data = build_wav(sampwidth=1, frames=b"abcd")
    r = wave.open(io.BytesIO(data))
    assert isinstance(r, wave.Wave_read)
    r.close()


def test_open_uses_mode_attribute_of_file_object():
    buf = ModeBytesIO(mode="wb")
    w = wave.open(buf)
    assert isinstance(w, wave.Wave_write)
    w.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
    w.writeframes(b"a")
    w.close()
    assert buf.getvalue()[:4] == b"RIFF"


def test_open_read_modes():
    data = build_wav(sampwidth=1, frames=b"abcd")
    assert isinstance(wave.open(io.BytesIO(data), "r"), wave.Wave_read)
    assert isinstance(wave.open(io.BytesIO(data), "rb"), wave.Wave_read)


def test_open_write_modes():
    for mode in ("w", "wb"):
        w = wave.open(io.BytesIO(), mode)
        assert isinstance(w, wave.Wave_write)
        w._file = None


def test_open_invalid_mode_raises():
    with pytest.raises(wave.Error, match="mode must be"):
        wave.open(io.BytesIO(b""), "a")


def test_open_from_path_with_mode_roundtrip(tmp_path):
    p = tmp_path / "round.wav"
    w = wave.open(str(p), "wb")
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframes(b"hello")
    w.close()
    r = wave.open(str(p), "rb")
    assert r.getnframes() == 5
    assert r.readframes(5) == b"hello"
    r.close()


# ---------------------------------------------------------------------------
# refinement: additional edge cases and invariants
# ---------------------------------------------------------------------------

class TellOnlyReader:
    """Seekable per tell(), but seek() fails so skip() must fall back to reads."""

    def __init__(self, data):
        self._buf = io.BytesIO(data)

    def read(self, size=-1):
        return self._buf.read(size)

    def tell(self):
        return self._buf.tell()

    def seek(self, *args):
        raise OSError("seek disabled")


class NoneModeBytesIO(io.BytesIO):
    mode = None


def test_byteswap_width_three():
    assert wave._byteswap(b"\x01\x02\x03\x04\x05\x06", 3) == b"\x03\x02\x01\x06\x05\x04"


def test_chunk_skip_falls_back_to_reads_when_seek_raises():
    chunk = wave._Chunk(
        TellOnlyReader(b"data" + struct.pack("<L", 4) + b"wxyz" + b"after"),
        bigendian=False,
    )
    assert chunk.seekable is True
    chunk.skip()
    assert chunk.size_read == 4


def test_read_enter_returns_self_and_exit_closes():
    r = wave.Wave_read(io.BytesIO(build_wav(frames=b"ab")))
    entered = r.__enter__()
    assert entered is r
    r.__exit__(None, None, None)
    assert r._file is None


def test_read_close_does_not_close_external_file_object():
    buf = io.BytesIO(build_wav(sampwidth=1, frames=b"abcd"))
    r = wave.Wave_read(buf)
    r.close()
    assert not buf.closed
    buf.close()


def test_read_builtin_file_close_does_not_close_external_handle(tmp_path):
    p = tmp_path / "ext.wav"
    p.write_bytes(build_wav(sampwidth=1, frames=b"abcd"))
    f = builtins.open(p, "rb")
    try:
        r = wave.Wave_read(f)
        r.close()
        assert not f.closed
    finally:
        f.close()


def test_read_skips_unknown_chunks_before_fmt_and_data():
    fmt = fmt_payload(1, 1, 8000)
    body = (
        b"WAVE"
        + b"LIST" + struct.pack("<L", 4) + b"info"
        + b"fmt " + struct.pack("<L", len(fmt)) + fmt
        + b"data" + struct.pack("<L", 4) + b"abcd"
    )
    data = b"RIFF" + struct.pack("<L", len(body)) + body
    r = wave.Wave_read(io.BytesIO(data))
    assert r.getnframes() == 4
    assert r.readframes(4) == b"abcd"
    r.close()


def test_read_setpos_then_read_uses_correct_offset():
    r = wave.Wave_read(io.BytesIO(build_wav(sampwidth=2, frames=b"\x00\x00\x01\x00\x02\x00")))
    r.setpos(1)
    assert r.readframes(1) == b"\x01\x00"
    r.setpos(2)
    assert r.readframes(1) == b"\x02\x00"
    r.close()


def test_read_getfp_tell_and_size_reflect_data_chunk():
    r = wave.Wave_read(io.BytesIO(build_wav(sampwidth=1, frames=b"abcd")))
    fp = r.getfp()
    assert fp.getname() == b"RIFF"
    assert fp.tell() >= 12
    r.close()


def test_write_header_field_values():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
    w.writeframes(b"\x00" * 8)
    w.close()
    raw = buf.getvalue()
    assert raw[12:16] == b"fmt "
    assert struct.unpack_from("<L", raw, 16)[0] == 16
    tag, ch, fr, byterate, blockalign, bits = struct.unpack_from(
        "<HHLLHH", raw, 20
    )
    assert (tag, ch, fr, byterate, blockalign, bits) == (1, 2, 44100, 176400, 4, 16)
    assert raw[36:40] == b"data"
    assert struct.unpack_from("<L", raw, 40)[0] == 8


def test_write_multiple_writeframes_accumulate():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
    w.writeframes(b"ab")
    w.writeframes(b"cd")
    assert w.tell() == 4
    assert w.getnframes() == 4
    w.close()
    r = wave.Wave_read(io.BytesIO(buf.getvalue()))
    assert r.readframes(10) == b"abcd"
    r.close()


def test_write_ensure_header_written_is_idempotent():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
    w.writeframesraw(b"a")
    first_size = buf.tell()
    w._ensure_header_written(999)
    assert buf.tell() == first_size
    w.close()


def test_write_accepts_array_module_buffer():
    import array

    samples = array.array("h", [100, -100, 200, -200])
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframes(samples)
    w.close()
    r = wave.Wave_read(io.BytesIO(buf.getvalue()))
    assert r.getnframes() == 4
    assert r.readframes(4) == samples.tobytes()
    r.close()


def test_write_builtin_file_object_is_flushed_but_not_closed(tmp_path):
    p = tmp_path / "fh.wav"
    f = builtins.open(p, "wb")
    try:
        w = wave.open(f)
        assert isinstance(w, wave.Wave_write)
        w.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
        w.writeframes(b"abcd")
        w.close()
        assert not f.closed
    finally:
        f.close()
    with wave.open(str(p), "rb") as r:
        assert r.readframes(4) == b"abcd"


def test_open_mode_none_attribute_falls_through_to_error():
    with pytest.raises(wave.Error, match="mode must be"):
        wave.open(NoneModeBytesIO(build_wav()))


def test_open_roundtrip_multichannel_sample_values():
    frames = struct.pack("<6h", 1, 2, 3, -1, -2, -3)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((2, 2, 22050, 0, "NONE", "not compressed"))
        w.writeframes(frames)
    with wave.open(io.BytesIO(buf.getvalue()), "rb") as r:
        assert r.getparams() == wave._wave_params(
            2, 2, 22050, 3, "NONE", "not compressed"
        )
        assert r.readframes(3) == frames
        assert r.tell() == 3


# ---------------------------------------------------------------------------
# refinement 2: boundary values and more invariants
# ---------------------------------------------------------------------------

def test_chunk_read_with_explicit_negative_size():
    chunk = make_chunk_file(name=b"data", size=4, payload=b"wxyz")
    assert chunk.read(-1) == b"wxyz"
    assert chunk.tell() == 4


def test_read_zero_length_data_chunk():
    r = wave.Wave_read(io.BytesIO(build_wav(frames=b"")))
    assert r.getnframes() == 0
    assert r.readframes(1) == b""
    assert r.tell() == 0
    r.close()


def test_write_no_data_with_preset_nframes_patches_to_zero():
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, 1, 8000, 10, "NONE", "not compressed"))
    w.close()
    assert struct.unpack_from("<L", buf.getvalue(), 40)[0] == 0
    r = wave.Wave_read(io.BytesIO(buf.getvalue()))
    assert r.getnframes() == 0
    r.close()


@pytest.mark.parametrize("sampwidth", [1, 2, 3, 4])
def test_write_read_roundtrip_all_sample_widths(sampwidth):
    frames = bytes(range(sampwidth * 3))
    buf = io.BytesIO()
    w = wave.Wave_write(buf)
    w.setparams((1, sampwidth, 8000, 0, "NONE", "not compressed"))
    w.writeframes(frames)
    w.close()
    r = wave.Wave_read(io.BytesIO(buf.getvalue()))
    assert r.getsampwidth() == sampwidth
    assert r.getnframes() == 3
    assert r.readframes(3) == frames
    r.close()


def test_write_boundary_parameter_values_accepted():
    w = wave.Wave_write(io.BytesIO())
    try:
        w.setnchannels(1)
        w.setsampwidth(4)
        w.setframerate(1)
        w.setnframes(0)
        w.setcomptype("NONE", "")
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 4
        assert w.getframerate() == 1
        assert w.getcompname() == ""
    finally:
        w._file = None


def test_open_path_modes_without_binary_suffix(tmp_path):
    p = tmp_path / "plain.wav"
    with wave.open(str(p), "w") as w:
        w.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
        w.writeframes(b"xyz")
    with wave.open(str(p), "r") as r:
        assert r.readframes(3) == b"xyz"


def test_read_two_channel_frame_accounting():
    # 2 channels, 2-byte samples -> 4 bytes per frame
    frames = struct.pack("<4h", 1, 2, 3, 4)
    r = wave.Wave_read(io.BytesIO(build_wav(nchannels=2, sampwidth=2, frames=frames)))
    assert r.getnframes() == 2
    assert r.readframes(1) == frames[:4]
    assert r.tell() == 1
    assert r.readframes(1) == frames[4:]
    assert r.tell() == 2
    r.close()


def test_write_getparams_after_setparams_roundtrips():
    w = wave.Wave_write(io.BytesIO())
    params = wave._wave_params(1, 2, 8000, 7, "NONE", "not compressed")
    try:
        w.setparams(params)
        assert w.getparams() == params
    finally:
        w._file = None
