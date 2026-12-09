import io
import os
import struct
import sys
import tempfile
import warnings

import pytest

import wave
from wave import (
    Error,
    Wave_read,
    Wave_write,
    WAVE_FORMAT_PCM,
    WAVE_FORMAT_EXTENSIBLE,
    KSDATAFORMAT_SUBTYPE_PCM,
    _wave_params,
    _byteswap,
    _Chunk,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_wave_bytes(nchannels=1, sampwidth=2, framerate=8000, nframes=4,
                    data=None, fmt_tag=WAVE_FORMAT_PCM):
    """Build a minimal valid WAVE file as bytes."""
    if data is None:
        data = b"\x00" * (nframes * nchannels * sampwidth)
    block_align = nchannels * sampwidth
    byte_rate = framerate * block_align
    fmt = struct.pack(
        "<HHLLHH",
        fmt_tag, nchannels, framerate, byte_rate, block_align, sampwidth * 8,
    )
    chunks = b"fmt " + struct.pack("<L", len(fmt)) + fmt
    chunks += b"data" + struct.pack("<L", len(data)) + data
    riff = b"RIFF" + struct.pack("<L", 4 + len(chunks)) + b"WAVE" + chunks
    return riff


def write_wave_file(path, **kwargs):
    with open(path, "wb") as f:
        f.write(make_wave_bytes(**kwargs))


def safe_close(w):
    """Close a Wave_write, ignoring errors from incomplete params."""
    try:
        w.close()
    except Error:
        pass


# ---------------------------------------------------------------------------
# Module-level constants / helpers
# ---------------------------------------------------------------------------

def test_module_all():
    assert set(wave.__all__) == {"open", "Error", "Wave_read", "Wave_write"}


def test_error_is_exception():
    assert issubclass(Error, Exception)


def test_wave_format_constants():
    assert WAVE_FORMAT_PCM == 0x0001
    assert WAVE_FORMAT_EXTENSIBLE == 0xFFFE


def test_ksdataformat_subtype_pcm_length():
    assert len(KSDATAFORMAT_SUBTYPE_PCM) == 16


def test_wave_params_namedtuple_fields():
    p = _wave_params(1, 2, 3, 4, "NONE", "not compressed")
    assert p.nchannels == 1
    assert p.sampwidth == 2
    assert p.framerate == 3
    assert p.nframes == 4
    assert p.comptype == "NONE"
    assert p.compname == "not compressed"


def test_byteswap_width2():
    data = b"\x01\x02\x03\x04"
    assert _byteswap(data, 2) == b"\x02\x01\x04\x03"


def test_byteswap_width4():
    data = b"\x01\x02\x03\x04\x05\x06\x07\x08"
    assert _byteswap(data, 4) == b"\x04\x03\x02\x01\x08\x07\x06\x05"


def test_byteswap_width1():
    data = b"\x01\x02\x03"
    assert _byteswap(data, 1) == data


def test_byteswap_empty():
    assert _byteswap(b"", 2) == b""


# ---------------------------------------------------------------------------
# _Chunk
# ---------------------------------------------------------------------------

def test_chunk_basic_read():
    payload = b"abcdef"
    raw = b"TEST" + struct.pack("<L", len(payload)) + payload
    c = _Chunk(io.BytesIO(raw), bigendian=False)
    assert c.getname() == b"TEST"
    assert c.chunksize == 6
    assert c.read() == payload
    assert c.read() == b""


def test_chunk_eof_on_short_name():
    with pytest.raises(EOFError):
        _Chunk(io.BytesIO(b"AB"), bigendian=False)


def test_chunk_eof_on_short_size():
    with pytest.raises(EOFError):
        _Chunk(io.BytesIO(b"TEST\x01\x02"), bigendian=False)


def test_chunk_inclheader():
    payload = b"abcdef"
    raw = b"TEST" + struct.pack("<L", len(payload) + 8) + payload
    c = _Chunk(io.BytesIO(raw), bigendian=False, inclheader=True)
    assert c.chunksize == len(payload)


def test_chunk_tell_and_seek():
    payload = b"abcdef"
    raw = b"TEST" + struct.pack("<L", len(payload)) + payload
    c = _Chunk(io.BytesIO(raw), bigendian=False)
    assert c.tell() == 0
    c.read(2)
    assert c.tell() == 2
    c.seek(0)
    assert c.tell() == 0
    c.seek(1, 1)
    assert c.tell() == 1
    c.seek(-1, 2)
    assert c.tell() == len(payload) - 1


def test_chunk_seek_out_of_range():
    raw = b"TEST" + struct.pack("<L", 4) + b"abcd"
    c = _Chunk(io.BytesIO(raw), bigendian=False)
    with pytest.raises(RuntimeError):
        c.seek(-1)
    with pytest.raises(RuntimeError):
        c.seek(5)


def test_chunk_read_after_close():
    raw = b"TEST" + struct.pack("<L", 4) + b"abcd"
    c = _Chunk(io.BytesIO(raw), bigendian=False)
    c.close()
    with pytest.raises(ValueError):
        c.read(1)
    with pytest.raises(ValueError):
        c.tell()
    with pytest.raises(ValueError):
        c.seek(0)


def test_chunk_align_odd_size():
    payload = b"abcde"  # odd
    raw = b"TEST" + struct.pack("<L", len(payload)) + payload + b"\x00"
    bio = io.BytesIO(raw)
    c = _Chunk(bio, bigendian=False, align=True)
    assert c.read() == payload
    # After reading odd chunk, one padding byte consumed.
    assert bio.read(1) == b""


def test_chunk_skip():
    payload = b"abcdef"
    raw = b"TEST" + struct.pack("<L", len(payload)) + payload
    c = _Chunk(io.BytesIO(raw), bigendian=False)
    c.skip()
    assert c.read() == b""


def test_chunk_skip_odd_align():
    payload = b"abcde"
    raw = b"TEST" + struct.pack("<L", len(payload)) + payload + b"\x00"
    bio = io.BytesIO(raw)
    c = _Chunk(bio, bigendian=False, align=True)
    c.skip()
    assert bio.read(1) == b""


def test_chunk_close_idempotent():
    raw = b"TEST" + struct.pack("<L", 4) + b"abcd"
    c = _Chunk(io.BytesIO(raw), bigendian=False)
    c.close()
    c.close()  # should not raise


# ---------------------------------------------------------------------------
# Wave_read
# ---------------------------------------------------------------------------

def test_wave_read_from_bytesio():
    data = make_wave_bytes(nchannels=2, sampwidth=2, framerate=44100, nframes=10)
    w = Wave_read(io.BytesIO(data))
    assert w.getnchannels() == 2
    assert w.getsampwidth() == 2
    assert w.getframerate() == 44100
    assert w.getnframes() == 10
    assert w.getcomptype() == "NONE"
    assert w.getcompname() == "not compressed"
    w.close()


def test_wave_read_getparams():
    data = make_wave_bytes(nchannels=1, sampwidth=1, framerate=8000, nframes=5)
    w = Wave_read(io.BytesIO(data))
    p = w.getparams()
    assert isinstance(p, _wave_params)
    assert p.nchannels == 1
    assert p.sampwidth == 1
    assert p.framerate == 8000
    assert p.nframes == 5
    w.close()


def test_wave_read_readframes():
    payload = bytes(range(8))
    data = make_wave_bytes(nchannels=1, sampwidth=1, framerate=8000,
                           nframes=8, data=payload)
    w = Wave_read(io.BytesIO(data))
    assert w.readframes(4) == payload[:4]
    assert w.tell() == 4
    assert w.readframes(4) == payload[4:]
    assert w.tell() == 8
    assert w.readframes(1) == b""
    w.close()


def test_wave_read_readframes_zero():
    data = make_wave_bytes(nframes=4)
    w = Wave_read(io.BytesIO(data))
    assert w.readframes(0) == b""
    w.close()


def test_wave_read_rewind():
    payload = bytes(range(8))
    data = make_wave_bytes(nchannels=1, sampwidth=1, framerate=8000,
                           nframes=8, data=payload)
    w = Wave_read(io.BytesIO(data))
    w.readframes(4)
    w.rewind()
    assert w.tell() == 0
    assert w.readframes(4) == payload[:4]
    w.close()


def test_wave_read_setpos():
    payload = bytes(range(8))
    data = make_wave_bytes(nchannels=1, sampwidth=1, framerate=8000,
                           nframes=8, data=payload)
    w = Wave_read(io.BytesIO(data))
    w.setpos(4)
    assert w.tell() == 4
    assert w.readframes(2) == payload[4:6]
    w.close()


def test_wave_read_setpos_out_of_range():
    data = make_wave_bytes(nframes=4)
    w = Wave_read(io.BytesIO(data))
    with pytest.raises(Error):
        w.setpos(-1)
    with pytest.raises(Error):
        w.setpos(5)
    w.close()


def test_wave_read_bad_riff_id():
    data = b"XXXX" + struct.pack("<L", 4) + b"WAVE"
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_wave_read_not_wave():
    data = b"RIFF" + struct.pack("<L", 4) + b"XXXX"
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_wave_read_missing_fmt():
    # RIFF/WAVE with only a data chunk
    payload = b"\x00\x00"
    chunks = b"data" + struct.pack("<L", len(payload)) + payload
    data = b"RIFF" + struct.pack("<L", 4 + len(chunks)) + b"WAVE" + chunks
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_wave_read_data_before_fmt():
    payload = b"\x00\x00"
    chunks = b"data" + struct.pack("<L", len(payload)) + payload
    chunks += b"fmt " + struct.pack("<L", 16) + struct.pack(
        "<HHLLHH", WAVE_FORMAT_PCM, 1, 8000, 16000, 2, 16)
    data = b"RIFF" + struct.pack("<L", 4 + len(chunks)) + b"WAVE" + chunks
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_wave_read_unknown_format():
    data = make_wave_bytes(fmt_tag=0x1234)
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_wave_read_bad_sample_width():
    # sampwidth bits = 0 -> sampwidth bytes = 0
    fmt = struct.pack("<HHLLHH", WAVE_FORMAT_PCM, 1, 8000, 16000, 2, 0)
    chunks = b"fmt " + struct.pack("<L", len(fmt)) + fmt
    chunks += b"data" + struct.pack("<L", 0)
    data = b"RIFF" + struct.pack("<L", 4 + len(chunks)) + b"WAVE" + chunks
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_wave_read_bad_nchannels():
    fmt = struct.pack("<HHLLHH", WAVE_FORMAT_PCM, 0, 8000, 0, 0, 16)
    chunks = b"fmt " + struct.pack("<L", len(fmt)) + fmt
    chunks += b"data" + struct.pack("<L", 0)
    data = b"RIFF" + struct.pack("<L", 4 + len(chunks)) + b"WAVE" + chunks
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_wave_read_extensible_pcm():
    # Build an extensible fmt chunk with PCM subformat.
    base = struct.pack("<HHLLH", WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    base += struct.pack("<H", 16)  # sampwidth bits
    base += struct.pack("<HHL", 22, 16, 0)  # cbSize, validbits, channelmask
    base += KSDATAFORMAT_SUBTYPE_PCM
    chunks = b"fmt " + struct.pack("<L", len(base)) + base
    chunks += b"data" + struct.pack("<L", 0)
    data = b"RIFF" + struct.pack("<L", 4 + len(chunks)) + b"WAVE" + chunks
    w = Wave_read(io.BytesIO(data))
    assert w.getnchannels() == 1
    assert w.getsampwidth() == 2
    w.close()


def test_wave_read_extensible_unknown_subformat():
    base = struct.pack("<HHLLH", WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2)
    base += struct.pack("<H", 16)
    base += struct.pack("<HHL", 22, 16, 0)
    base += b"\x00" * 16  # not PCM
    chunks = b"fmt " + struct.pack("<L", len(base)) + base
    chunks += b"data" + struct.pack("<L", 0)
    data = b"RIFF" + struct.pack("<L", 4 + len(chunks)) + b"WAVE" + chunks
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_wave_read_context_manager():
    data = make_wave_bytes(nframes=4)
    with Wave_read(io.BytesIO(data)) as w:
        assert w.getnframes() == 4


def test_wave_read_from_filename(tmp_path):
    path = tmp_path / "test.wav"
    write_wave_file(str(path), nframes=4)
    w = Wave_read(str(path))
    assert w.getnframes() == 4
    w.close()


def test_wave_read_getmarkers_deprecated():
    data = make_wave_bytes(nframes=4)
    w = Wave_read(io.BytesIO(data))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert w.getmarkers() is None
    w.close()


def test_wave_read_getmark_deprecated():
    data = make_wave_bytes(nframes=4)
    w = Wave_read(io.BytesIO(data))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Error):
            w.getmark(0)
    w.close()


def test_wave_read_getfp():
    data = make_wave_bytes(nframes=4)
    w = Wave_read(io.BytesIO(data))
    assert w.getfp() is not None
    w.close()


# ---------------------------------------------------------------------------
# Wave_write
# ---------------------------------------------------------------------------

def test_wave_write_basic_roundtrip():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.setnframes(4)
    w.writeframes(b"\x00\x01\x02\x03\x04\x05\x06\x07")
    w.close()

    buf.seek(0)
    r = Wave_read(buf)
    assert r.getnchannels() == 1
    assert r.getsampwidth() == 2
    assert r.getframerate() == 8000
    assert r.getnframes() == 4
    assert r.readframes(4) == b"\x00\x01\x02\x03\x04\x05\x06\x07"
    r.close()


def test_wave_write_setparams():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setparams((2, 2, 44100, 0, "NONE", "not compressed"))
    assert w.getnchannels() == 2
    assert w.getsampwidth() == 2
    assert w.getframerate() == 44100
    w.close()


def test_wave_write_getparams_not_all_set():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error):
        w.getparams()
    safe_close(w)


def test_wave_write_getparams():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    p = w.getparams()
    assert p.nchannels == 1
    assert p.sampwidth == 2
    assert p.framerate == 8000
    w.close()


def test_wave_write_bad_nchannels():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error):
        w.setnchannels(0)
    safe_close(w)


def test_wave_write_bad_sampwidth():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error):
        w.setsampwidth(0)
    with pytest.raises(Error):
        w.setsampwidth(5)
    safe_close(w)


def test_wave_write_bad_framerate():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error):
        w.setframerate(0)
    with pytest.raises(Error):
        w.setframerate(-1)
    safe_close(w)


def test_wave_write_bad_comptype():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error):
        w.setcomptype("BAD", "bad")
    safe_close(w)


def test_wave_write_getnchannels_unset():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error):
        w.getnchannels()
    safe_close(w)


def test_wave_write_getsampwidth_unset():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error):
        w.getsampwidth()
    safe_close(w)


def test_wave_write_getframerate_unset():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error):
        w.getframerate()
    safe_close(w)


def test_wave_write_change_after_data():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframes(b"\x00\x00")
    with pytest.raises(Error):
        w.setnchannels(2)
    with pytest.raises(Error):
        w.setsampwidth(1)
    with pytest.raises(Error):
        w.setframerate(16000)
    with pytest.raises(Error):
        w.setnframes(10)
    with pytest.raises(Error):
        w.setcomptype("NONE", "x")
    with pytest.raises(Error):
        w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.close()


def test_wave_write_missing_params():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error):
        w.writeframes(b"\x00\x00")
    safe_close(w)


def test_wave_write_tell():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    assert w.tell() == 0
    w.writeframes(b"\x00\x00\x00\x00")
    assert w.tell() == 2
    w.close()


def test_wave_write_writeframesraw():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframesraw(b"\x00\x00\x00\x00")
    assert w.tell() == 2
    w.close()


def test_wave_write_bytearray():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframes(bytearray(b"\x00\x00\x00\x00"))
    w.close()
    buf.seek(0)
    r = Wave_read(buf)
    assert r.getnframes() == 2
    r.close()


def test_wave_write_memoryview():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframes(memoryview(b"\x00\x00\x00\x00"))
    w.close()
    buf.seek(0)
    r = Wave_read(buf)
    assert r.getnframes() == 2
    r.close()


def test_wave_write_context_manager():
    buf = io.BytesIO()
    with Wave_write(buf) as w:
        w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        w.writeframes(b"\x00\x00")
    buf.seek(0)
    r = Wave_read(buf)
    assert r.getnframes() == 1
    r.close()


def test_wave_write_to_filename(tmp_path):
    path = tmp_path / "out.wav"
    w = Wave_write(str(path))
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframes(b"\x00\x00\x00\x00")
    w.close()

    r = Wave_read(str(path))
    assert r.getnframes() == 2
    r.close()


def test_wave_write_setmark_deprecated():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Error):
            w.setmark(0, 0, "x")
    safe_close(w)


def test_wave_write_getmark_deprecated():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Error):
            w.getmark(0)
    safe_close(w)


def test_wave_write_getmarkers_deprecated():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert w.getmarkers() is None
    safe_close(w)


def test_wave_write_getcomptype_compname():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setcomptype("NONE", "not compressed")
    assert w.getcomptype() == "NONE"
    assert w.getcompname() == "not compressed"
    safe_close(w)


def test_wave_write_framerate_rounding():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setframerate(8000.6)
    assert w.getframerate() == 8001
    safe_close(w)


# ---------------------------------------------------------------------------
# open()
# ---------------------------------------------------------------------------

def test_open_read_mode():
    data = make_wave_bytes(nframes=4)
    w = wave.open(io.BytesIO(data), "rb")
    assert isinstance(w, Wave_read)
    w.close()


def test_open_write_mode():
    buf = io.BytesIO()
    w = wave.open(buf, "wb")
    assert isinstance(w, Wave_write)
    safe_close(w)


def test_open_invalid_mode():
    with pytest.raises(Error):
        wave.open(io.BytesIO(b""), "x")


def test_open_default_mode_from_file():
    data = make_wave_bytes(nframes=4)
    bio = io.BytesIO(data)
    # BytesIO has no 'mode' attribute -> defaults to 'rb'
    w = wave.open(bio)
    assert isinstance(w, Wave_read)
    w.close()


def test_open_filename_read(tmp_path):
    path = tmp_path / "test.wav"
    write_wave_file(str(path), nframes=4)
    w = wave.open(str(path), "rb")
    assert isinstance(w, Wave_read)
    assert w.getnframes() == 4
    w.close()


def test_open_filename_write(tmp_path):
    path = tmp_path / "out.wav"
    w = wave.open(str(path), "wb")
    assert isinstance(w, Wave_write)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframes(b"\x00\x00")
    w.close()

    r = wave.open(str(path), "rb")
    assert r.getnframes() == 1
    r.close()


def test_open_read_mode_r():
    data = make_wave_bytes(nframes=4)
    w = wave.open(io.BytesIO(data), "r")
    assert isinstance(w, Wave_read)
    w.close()


def test_open_write_mode_w():
    buf = io.BytesIO()
    w = wave.open(buf, "w")
    assert isinstance(w, Wave_write)
    safe_close(w)


# ---------------------------------------------------------------------------
# Round-trip with multiple channels / widths
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nchannels,sampwidth", [(1, 1), (1, 2), (2, 2), (2, 4)])
def test_roundtrip_params(nchannels, sampwidth):
    nframes = 8
    payload = bytes(range(nframes * nchannels * sampwidth))
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setparams((nchannels, sampwidth, 8000, nframes, "NONE", "not compressed"))
    w.writeframes(payload)
    w.close()

    buf.seek(0)
    r = Wave_read(buf)
    assert r.getnchannels() == nchannels
    assert r.getsampwidth() == sampwidth
    assert r.getnframes() == nframes
    assert r.readframes(nframes) == payload
    r.close()


def test_roundtrip_patch_header():
    """Write fewer frames than declared; header should be patched on close."""
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setparams((1, 2, 8000, 100, "NONE", "not compressed"))
    w.writeframes(b"\x00\x00\x00\x00")  # only 2 frames
    w.close()

    buf.seek(0)
    r = Wave_read(buf)
    assert r.getnframes() == 2
    r.close()


def test_roundtrip_no_nframes_declared():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
    w.writeframes(b"\x00\x00\x00\x00")
    w.close()

    buf.seek(0)
    r = Wave_read(buf)
    assert r.getnframes() == 2
    r.close()