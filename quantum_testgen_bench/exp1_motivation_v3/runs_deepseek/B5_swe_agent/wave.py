"""Deterministic pytest unit tests for the stdlib ``wave`` module."""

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
    _Chunk,
    _byteswap,
    _wave_params,
    open as wave_open,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_wave_bytes(nchannels=1, sampwidth=2, framerate=8000, nframes=4,
                    comptype=b'NONE', compname=b'not compressed',
                    data=None, fmt_tag=wave.WAVE_FORMAT_PCM):
    """Build a minimal in-memory WAVE file and return its bytes."""
    if data is None:
        data = bytes(range(nframes * nchannels * sampwidth))
    block_align = nchannels * sampwidth
    byte_rate = framerate * block_align
    fmt = struct.pack('<HHLLHH', fmt_tag, nchannels, framerate,
                      byte_rate, block_align, sampwidth * 8)
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<L', len(data)) + data
    riff = b'WAVE' + chunks
    return b'RIFF' + struct.pack('<L', len(riff)) + riff


def write_wave_file(path, **kwargs):
    with open(path, 'wb') as fh:
        fh.write(make_wave_bytes(**kwargs))


# ---------------------------------------------------------------------------
# Module-level constants / helpers
# ---------------------------------------------------------------------------

def test_module_constants():
    assert wave.WAVE_FORMAT_PCM == 0x0001
    assert wave.WAVE_FORMAT_EXTENSIBLE == 0xFFFE
    assert wave.KSDATAFORMAT_SUBTYPE_PCM == (
        b'\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x008\x9bq'
    )
    assert wave.__all__ == ["open", "Error", "Wave_read", "Wave_write"]


def test_error_is_exception():
    assert issubclass(Error, Exception)


def test_wave_params_namedtuple():
    p = _wave_params(1, 2, 3, 4, 'NONE', 'not compressed')
    assert p.nchannels == 1
    assert p.sampwidth == 2
    assert p.framerate == 3
    assert p.nframes == 4
    assert p.comptype == 'NONE'
    assert p.compname == 'not compressed'
    assert tuple(p) == (1, 2, 3, 4, 'NONE', 'not compressed')


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_byteswap_roundtrip(width):
    data = bytes(range(width * 4))
    swapped = _byteswap(data, width)
    assert len(swapped) == len(data)
    assert _byteswap(swapped, width) == data


def test_byteswap_known_values():
    assert _byteswap(b'\x01\x02', 2) == b'\x02\x01'
    assert _byteswap(b'\x01\x02\x03\x04', 2) == b'\x02\x01\x04\x03'
    assert _byteswap(b'\x01\x02\x03\x04', 4) == b'\x04\x03\x02\x01'
    assert _byteswap(b'', 2) == b''


# ---------------------------------------------------------------------------
# open() dispatch
# ---------------------------------------------------------------------------

def test_open_read_mode(tmp_path):
    p = tmp_path / "a.wav"
    write_wave_file(str(p))
    with wave_open(str(p), 'rb') as w:
        assert isinstance(w, Wave_read)
    with wave_open(str(p), 'r') as w:
        assert isinstance(w, Wave_read)


def test_open_write_mode(tmp_path):
    p = tmp_path / "b.wav"
    with wave_open(str(p), 'wb') as w:
        assert isinstance(w, Wave_write)
        w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    p2 = tmp_path / "c.wav"
    with wave_open(str(p2), 'w') as w:
        assert isinstance(w, Wave_write)
        w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))


def test_open_bad_mode(tmp_path):
    p = tmp_path / "d.wav"
    with pytest.raises(Error):
        wave_open(str(p), 'x')


def test_open_default_mode_from_file_object(tmp_path):
    p = tmp_path / "e.wav"
    write_wave_file(str(p))
    with open(str(p), 'rb') as fh:
        w = wave_open(fh)
        assert isinstance(w, Wave_read)
        w.close()


def test_open_default_mode_no_mode_attr():
    bio = io.BytesIO(make_wave_bytes())
    w = wave_open(bio)
    assert isinstance(w, Wave_read)
    w.close()


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def test_read_params(tmp_path):
    p = tmp_path / "r.wav"
    write_wave_file(str(p), nchannels=2, sampwidth=2, framerate=44100, nframes=10)
    with wave_open(str(p), 'rb') as w:
        assert w.getnchannels() == 2
        assert w.getsampwidth() == 2
        assert w.getframerate() == 44100
        assert w.getnframes() == 10
        assert w.getcomptype() == 'NONE'
        assert w.getcompname() == 'not compressed'
        params = w.getparams()
        assert params == _wave_params(2, 2, 44100, 10, 'NONE', 'not compressed')


def test_read_frames(tmp_path):
    data = bytes(range(16))
    p = tmp_path / "rf.wav"
    write_wave_file(str(p), nchannels=1, sampwidth=1, framerate=8000,
                    nframes=16, data=data)
    with wave_open(str(p), 'rb') as w:
        assert w.readframes(4) == data[:4]
        assert w.tell() == 4
        assert w.readframes(4) == data[4:8]
        assert w.tell() == 8
        # read past end returns remaining
        assert w.readframes(100) == data[8:]
        assert w.tell() == 16
        assert w.readframes(1) == b''


def test_readframes_zero(tmp_path):
    p = tmp_path / "z.wav"
    write_wave_file(str(p))
    with wave_open(str(p), 'rb') as w:
        assert w.readframes(0) == b''
        assert w.tell() == 0


def test_rewind_and_setpos(tmp_path):
    data = bytes(range(16))
    p = tmp_path / "s.wav"
    write_wave_file(str(p), nchannels=1, sampwidth=1, framerate=8000,
                    nframes=16, data=data)
    with wave_open(str(p), 'rb') as w:
        w.readframes(8)
        assert w.tell() == 8
        w.rewind()
        assert w.tell() == 0
        assert w.readframes(2) == data[:2]
        w.setpos(10)
        assert w.tell() == 10
        assert w.readframes(2) == data[10:12]


def test_setpos_out_of_range(tmp_path):
    p = tmp_path / "o.wav"
    write_wave_file(str(p), nframes=4)
    with wave_open(str(p), 'rb') as w:
        with pytest.raises(Error):
            w.setpos(-1)
        with pytest.raises(Error):
            w.setpos(5)
        # boundary ok
        w.setpos(4)
        assert w.tell() == 4


def test_getfp(tmp_path):
    p = tmp_path / "g.wav"
    write_wave_file(str(p))
    with wave_open(str(p), 'rb') as w:
        assert isinstance(w.getfp(), _Chunk)


def test_read_context_manager(tmp_path):
    p = tmp_path / "cm.wav"
    write_wave_file(str(p))
    with wave_open(str(p), 'rb') as w:
        assert w.getnchannels() == 1
    # after exit, file closed
    assert w._file is None


def test_read_not_riff():
    bio = io.BytesIO(b'XXXX' + struct.pack('<L', 4) + b'WAVE')
    with pytest.raises(Error):
        Wave_read(bio)


def test_read_not_wave():
    bio = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'XXXX')
    with pytest.raises(Error):
        Wave_read(bio)


def test_read_missing_chunks():
    # RIFF/WAVE with no fmt/data
    bio = io.BytesIO(b'RIFF' + struct.pack('<L', 4) + b'WAVE')
    with pytest.raises(Error):
        Wave_read(bio)


def test_read_data_before_fmt():
    data = b'\x00\x00'
    chunks = b'data' + struct.pack('<L', len(data)) + data
    riff = b'WAVE' + chunks
    bio = io.BytesIO(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    with pytest.raises(Error):
        Wave_read(bio)


def test_read_unknown_format():
    bio = io.BytesIO(make_wave_bytes(fmt_tag=0x1234))
    with pytest.raises(Error):
        Wave_read(bio)


def test_read_bad_sample_width():
    # sampwidth bits = 0 -> sampwidth bytes = 0
    fmt = struct.pack('<HHLLHH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 1, 0)
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<L', 0)
    riff = b'WAVE' + chunks
    bio = io.BytesIO(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    with pytest.raises(Error):
        Wave_read(bio)


def test_read_bad_nchannels():
    fmt = struct.pack('<HHLLHH', wave.WAVE_FORMAT_PCM, 0, 8000, 8000, 1, 8)
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<L', 0)
    riff = b'WAVE' + chunks
    bio = io.BytesIO(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    with pytest.raises(Error):
        Wave_read(bio)


def test_read_extensible_pcm():
    fmt = struct.pack('<HHLLHH', wave.WAVE_FORMAT_EXTENSIBLE, 1, 8000,
                      16000, 2, 16)
    fmt += struct.pack('<HHL', 22, 16, 0)
    fmt += wave.KSDATAFORMAT_SUBTYPE_PCM
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<L', 0)
    riff = b'WAVE' + chunks
    bio = io.BytesIO(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    w = Wave_read(bio)
    assert w.getsampwidth() == 2
    assert w.getnchannels() == 1


def test_read_extensible_unknown_subformat():
    fmt = struct.pack('<HHLLHH', wave.WAVE_FORMAT_EXTENSIBLE, 1, 8000,
                      16000, 2, 16)
    fmt += struct.pack('<HHL', 22, 16, 0)
    fmt += b'\x00' * 16
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<L', 0)
    riff = b'WAVE' + chunks
    bio = io.BytesIO(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    with pytest.raises(Error):
        Wave_read(bio)


def test_getmarkers_deprecated(tmp_path):
    p = tmp_path / "m.wav"
    write_wave_file(str(p))
    with wave_open(str(p), 'rb') as w:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert w.getmarkers() is None
            with pytest.raises(Error):
                w.getmark(0)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def test_write_roundtrip(tmp_path):
    p = tmp_path / "w.wav"
    data = bytes(range(20))
    with wave_open(str(p), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(data)
    with wave_open(str(p), 'rb') as r:
        assert r.getnchannels() == 1
        assert r.getsampwidth() == 1
        assert r.getframerate() == 8000
        assert r.getnframes() == 20
        assert r.readframes(20) == data


def test_write_setparams_and_getparams(tmp_path):
    p = tmp_path / "sp.wav"
    with wave_open(str(p), 'wb') as w:
        w.setparams((2, 2, 44100, 0, 'NONE', 'not compressed'))
        assert w.getnchannels() == 2
        assert w.getsampwidth() == 2
        assert w.getframerate() == 44100
        assert w.getcomptype() == 'NONE'
        assert w.getcompname() == 'not compressed'
        params = w.getparams()
        assert params.nchannels == 2
        assert params.sampwidth == 2
        assert params.framerate == 44100


def test_write_tell_and_nframes(tmp_path):
    p = tmp_path / "t.wav"
    with wave_open(str(p), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        assert w.tell() == 0
        w.writeframesraw(b'\x00\x00' * 5)
        assert w.tell() == 5
        assert w.getnframes() == 5


def test_write_setnframes(tmp_path):
    p = tmp_path / "nf.wav"
    with wave_open(str(p), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.setnframes(10)
        w.writeframes(b'\x00' * 10)
    with wave_open(str(p), 'rb') as r:
        assert r.getnframes() == 10


def test_write_bytearray_and_memoryview(tmp_path):
    p = tmp_path / "ba.wav"
    with wave_open(str(p), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(bytearray(b'\x01\x02\x03'))
        w.writeframes(memoryview(b'\x04\x05'))
    with wave_open(str(p), 'rb') as r:
        assert r.readframes(5) == b'\x01\x02\x03\x04\x05'


def test_write_bad_nchannels(tmp_path):
    p = tmp_path / "bn.wav"
    w = wave_open(str(p), 'wb')
    with pytest.raises(Error):
        w.setnchannels(0)
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.close()


def test_write_bad_sampwidth(tmp_path):
    p = tmp_path / "bs.wav"
    w = wave_open(str(p), 'wb')
    with pytest.raises(Error):
        w.setsampwidth(0)
    with pytest.raises(Error):
        w.setsampwidth(5)
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.close()


def test_write_bad_framerate(tmp_path):
    p = tmp_path / "bf.wav"
    w = wave_open(str(p), 'wb')
    with pytest.raises(Error):
        w.setframerate(0)
    with pytest.raises(Error):
        w.setframerate(-1)
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.close()


def test_write_framerate_rounding(tmp_path):
    p = tmp_path / "fr.wav"
    w = wave_open(str(p), 'wb')
    w.setframerate(8000.6)
    assert w.getframerate() == 8001
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.close()


def test_write_bad_comptype(tmp_path):
    p = tmp_path / "bc.wav"
    w = wave_open(str(p), 'wb')
    with pytest.raises(Error):
        w.setcomptype('ULAW', 'mu-law')
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.close()


def test_write_getters_unset(tmp_path):
    p = tmp_path / "gu.wav"
    w = wave_open(str(p), 'wb')
    with pytest.raises(Error):
        w.getnchannels()
    with pytest.raises(Error):
        w.getsampwidth()
    with pytest.raises(Error):
        w.getframerate()
    with pytest.raises(Error):
        w.getparams()
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.close()


def test_write_change_after_write(tmp_path):
    p = tmp_path / "cw.wav"
    with wave_open(str(p), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframesraw(b'\x00')
        with pytest.raises(Error):
            w.setnchannels(2)
        with pytest.raises(Error):
            w.setsampwidth(2)
        with pytest.raises(Error):
            w.setframerate(9000)
        with pytest.raises(Error):
            w.setnframes(5)
        with pytest.raises(Error):
            w.setcomptype('NONE', 'x')
        with pytest.raises(Error):
            w.setparams((1, 1, 8000, 0, 'NONE', 'x'))


def test_write_missing_params(tmp_path):
    p = tmp_path / "mp.wav"
    w = wave_open(str(p), 'wb')
    with pytest.raises(Error):
        w.writeframesraw(b'\x00')
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.close()


def test_write_marks_deprecated(tmp_path):
    p = tmp_path / "mk.wav"
    w = wave_open(str(p), 'wb')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Error):
            w.setmark(0, 0, 'x')
        with pytest.raises(Error):
            w.getmark(0)
        assert w.getmarkers() is None
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.close()


def test_write_context_manager_closes(tmp_path):
    p = tmp_path / "cc.wav"
    with wave_open(str(p), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(b'\x00' * 4)
    assert w._file is None
    assert os.path.exists(str(p))


def test_write_patch_header(tmp_path):
    # write fewer frames than declared -> header patched on close
    p = tmp_path / "ph.wav"
    with wave_open(str(p), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.setnframes(100)
        w.writeframes(b'\x00' * 10)
    with wave_open(str(p), 'rb') as r:
        assert r.getnframes() == 10


def test_write_empty_close(tmp_path):
    p = tmp_path / "ec.wav"
    w = wave_open(str(p), 'wb')
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.close()
    with wave_open(str(p), 'rb') as r:
        assert r.getnframes() == 0


def test_write_to_bytesio():
    bio = io.BytesIO()
    w = Wave_write(bio)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x01\x00\x02\x00')
    w.close()
    bio.seek(0)
    r = Wave_read(bio)
    assert r.getnframes() == 2
    assert r.readframes(2) == b'\x01\x00\x02\x00'


# ---------------------------------------------------------------------------
# _Chunk
# ---------------------------------------------------------------------------

def test_chunk_basic():
    payload = b'abcdefgh'
    bio = io.BytesIO(b'TEST' + struct.pack('<L', len(payload)) + payload)
    c = _Chunk(bio, bigendian=False)
    assert c.getname() == b'TEST'
    assert c.chunksize == 8
    assert c.read(4) == b'abcd'
    assert c.tell() == 4
    assert c.read() == b'efgh'
    assert c.read(1) == b''


def test_chunk_seek():
    payload = b'abcdefgh'
    bio = io.BytesIO(b'TEST' + struct.pack('<L', len(payload)) + payload)
    c = _Chunk(bio, bigendian=False)
    c.seek(2)
    assert c.tell() == 2
    assert c.read(2) == b'cd'
    c.seek(0, 0)
    assert c.read(1) == b'a'
    c.seek(1, 1)
    assert c.tell() == 2
    c.seek(0, 2)
    assert c.tell() == 8


def test_chunk_seek_out_of_range():
    bio = io.BytesIO(b'TEST' + struct.pack('<L', 4) + b'abcd')
    c = _Chunk(bio, bigendian=False)
    with pytest.raises(RuntimeError):
        c.seek(-1)
    with pytest.raises(RuntimeError):
        c.seek(5)


def test_chunk_eof_on_short_name():
    bio = io.BytesIO(b'AB')
    with pytest.raises(EOFError):
        _Chunk(bio, bigendian=False)


def test_chunk_eof_on_short_size():
    bio = io.BytesIO(b'ABCD' + b'\x01')
    with pytest.raises(EOFError):
        _Chunk(bio, bigendian=False)


def test_chunk_inclheader():
    bio = io.BytesIO(b'TEST' + struct.pack('<L', 12) + b'abcd')
    c = _Chunk(bio, bigendian=False, inclheader=True)
    assert c.chunksize == 4


def test_chunk_close_and_use_after_close():
    bio = io.BytesIO(b'TEST' + struct.pack('<L', 4) + b'abcd')
    c = _Chunk(bio, bigendian=False)
    c.close()
    assert c.closed
    with pytest.raises(ValueError):
        c.read(1)
    with pytest.raises(ValueError):
        c.tell()
    with pytest.raises(ValueError):
        c.seek(0)
    with pytest.raises(ValueError):
        c.skip()


def test_chunk_skip():
    bio = io.BytesIO(b'TEST' + struct.pack('<L', 4) + b'abcd' + b'NEXT')
    c = _Chunk(bio, bigendian=False)
    c.skip()
    assert bio.read(4) == b'NEXT'


def test_chunk_alignment_odd():
    # odd chunksize with align -> reads one extra padding byte
    bio = io.BytesIO(b'TEST' + struct.pack('<L', 3) + b'abc' + b'P' + b'NEXT')
    c = _Chunk(bio, bigendian=False, align=True)
    assert c.read() == b'abc'
    assert bio.read(4) == b'NEXT'


def test_chunk_bigendian():
    bio = io.BytesIO(b'TEST' + struct.pack('>L', 4) + b'abcd')
    c = _Chunk(bio, bigendian=True)
    assert c.chunksize == 4


def test_chunk_nonseekable():
    class NoSeek:
        def __init__(self, data):
            self._bio = io.BytesIO(data)
        def read(self, n=-1):
            return self._bio.read(n)
        def tell(self):
            raise OSError("no tell")
    ns = NoSeek(b'TEST' + struct.pack('<L', 4) + b'abcd')
    c = _Chunk(ns, bigendian=False)
    assert c.seekable is False
    with pytest.raises(OSError):
        c.seek(0)
    # skip falls back to reading
    c.skip()
    assert c.size_read == 4


# ---------------------------------------------------------------------------
# Additional edge cases / refinement
# ---------------------------------------------------------------------------

def test_chunk_read_larger_than_remaining():
    bio = io.BytesIO(b'TEST' + struct.pack('<L', 4) + b'abcd')
    c = _Chunk(bio, bigendian=False)
    assert c.read(100) == b'abcd'
    assert c.tell() == 4


def test_chunk_skip_nonseekable_eof():
    class NS:
        def __init__(self, data):
            self.b = io.BytesIO(data)
        def read(self, n=-1):
            return self.b.read(n)
        def tell(self):
            raise OSError("no tell")
    # claims 10 bytes but only 4 available
    ns = NS(b'TEST' + struct.pack('<L', 10) + b'abcd')
    c = _Chunk(ns, bigendian=False)
    with pytest.raises(EOFError):
        c.skip()


def test_chunk_close_idempotent():
    bio = io.BytesIO(b'TEST' + struct.pack('<L', 4) + b'abcd')
    c = _Chunk(bio, bigendian=False)
    c.close()
    c.close()  # no error
    assert c.closed


def test_readframes_with_convert(tmp_path):
    data = bytes(range(4))
    p = tmp_path / "cv.wav"
    write_wave_file(str(p), nchannels=1, sampwidth=1, framerate=8000,
                    nframes=4, data=data)
    with wave_open(str(p), 'rb') as w:
        w._convert = lambda d: d[::-1]
        assert w.readframes(4) == data[::-1]


def test_read_nonseekable_stream():
    class NS:
        def __init__(self, data):
            self.b = io.BytesIO(data)
        def read(self, n=-1):
            return self.b.read(n)
        def close(self):
            pass
    data = bytes(range(8))
    raw = make_wave_bytes(nchannels=1, sampwidth=1, framerate=8000,
                          nframes=8, data=data)
    r = Wave_read(NS(raw))
    assert r.readframes(4) == data[:4]
    assert r.readframes(4) == data[4:]


def test_write_array_data():
    import array
    bio = io.BytesIO()
    w = Wave_write(bio)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.writeframesraw(array.array('h', [1, 2, 3]))
    w.close()
    bio.seek(0)
    r = Wave_read(bio)
    assert r.getnframes() == 3
    assert r.readframes(3) == b'\x01\x00\x02\x00\x03\x00'


def test_writeframes_patches_header(tmp_path):
    p = tmp_path / "wp.wav"
    with wave_open(str(p), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(b'\x00' * 3)
        # writeframes patches header each call
        w.writeframes(b'\x00' * 2)
    with wave_open(str(p), 'rb') as r:
        assert r.getnframes() == 5


def test_writeframesraw_no_patch(tmp_path):
    p = tmp_path / "wr.wav"
    with wave_open(str(p), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframesraw(b'\x00' * 3)
        # header written with declared length derived from first write
        assert w._datalength == 3
        assert w._datawritten == 3
        assert w._headerwritten is True
    with wave_open(str(p), 'rb') as r:
        assert r.getnframes() == 3


def test_write_multichannel_roundtrip(tmp_path):
    p = tmp_path / "mc.wav"
    data = bytes(range(24))
    with wave_open(str(p), 'wb') as w:
        w.setparams((2, 2, 22050, 0, 'NONE', 'not compressed'))
        w.writeframes(data)
    with wave_open(str(p), 'rb') as r:
        assert r.getnchannels() == 2
        assert r.getsampwidth() == 2
        assert r.getnframes() == 6
        assert r.readframes(6) == data


def test_write_sampwidth_4_roundtrip(tmp_path):
    p = tmp_path / "sw4.wav"
    data = bytes(range(16))
    with wave_open(str(p), 'wb') as w:
        w.setparams((1, 4, 8000, 0, 'NONE', 'not compressed'))
        w.writeframes(data)
    with wave_open(str(p), 'rb') as r:
        assert r.getsampwidth() == 4
        assert r.readframes(4) == data


def test_write_sampwidth_3_roundtrip(tmp_path):
    p = tmp_path / "sw3.wav"
    data = bytes(range(12))
    with wave_open(str(p), 'wb') as w:
        w.setparams((1, 3, 8000, 0, 'NONE', 'not compressed'))
        w.writeframes(data)
    with wave_open(str(p), 'rb') as r:
        assert r.getsampwidth() == 3
        assert r.readframes(4) == data


def test_write_file_object_not_closed_by_wave(tmp_path):
    p = tmp_path / "fo.wav"
    fh = open(str(p), 'wb')
    w = Wave_write(fh)
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(b'\x00' * 2)
    w.close()
    # wave did not open the file, so it should not close it
    assert not fh.closed
    fh.close()


def test_read_file_object_not_closed_by_wave(tmp_path):
    p = tmp_path / "ro.wav"
    write_wave_file(str(p))
    fh = open(str(p), 'rb')
    r = Wave_read(fh)
    r.close()
    assert not fh.closed
    fh.close()


def test_read_opened_file_closed_by_wave(tmp_path):
    p = tmp_path / "oc.wav"
    write_wave_file(str(p))
    r = wave_open(str(p), 'rb')
    inner = r._i_opened_the_file
    r.close()
    assert inner.closed


def test_read_bad_file_cleanup(tmp_path):
    p = tmp_path / "bad.wav"
    with open(str(p), 'wb') as fh:
        fh.write(b'NOTAWAVEFILE')
    with pytest.raises(Error):
        wave_open(str(p), 'rb')


def test_getparams_returns_namedtuple(tmp_path):
    p = tmp_path / "nt.wav"
    write_wave_file(str(p))
    with wave_open(str(p), 'rb') as w:
        params = w.getparams()
        assert isinstance(params, tuple)
        assert params._fields == ('nchannels', 'sampwidth', 'framerate',
                                  'nframes', 'comptype', 'compname')


def test_read_extra_chunk_before_data(tmp_path):
    # include an unknown chunk between fmt and data
    data = bytes(range(4))
    fmt = struct.pack('<HHLLHH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 1, 8)
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    chunks += b'JUNK' + struct.pack('<L', 4) + b'junk'
    chunks += b'data' + struct.pack('<L', len(data)) + data
    riff = b'WAVE' + chunks
    bio = io.BytesIO(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    r = Wave_read(bio)
    assert r.getnframes() == 4
    assert r.readframes(4) == data


def test_read_odd_sized_extra_chunk(tmp_path):
    # odd-sized JUNK chunk requires padding byte handling
    data = bytes(range(4))
    fmt = struct.pack('<HHLLHH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 1, 8)
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    chunks += b'JUNK' + struct.pack('<L', 3) + b'junk'[:3] + b'\x00'
    chunks += b'data' + struct.pack('<L', len(data)) + data
    riff = b'WAVE' + chunks
    bio = io.BytesIO(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    r = Wave_read(bio)
    assert r.readframes(4) == data


def test_read_odd_data_chunk_alignment():
    # odd data chunk size; reading to end consumes padding
    data = b'\x01\x02\x03'
    fmt = struct.pack('<HHLLHH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 1, 8)
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<L', len(data)) + data + b'\x00'
    riff = b'WAVE' + chunks
    bio = io.BytesIO(b'RIFF' + struct.pack('<L', len(riff)) + riff)
    r = Wave_read(bio)
    assert r.getnframes() == 3
    assert r.readframes(3) == data


def test_write_then_read_via_bytesio_roundtrip():
    bio = io.BytesIO()
    w = Wave_write(bio)
    w.setparams((2, 2, 44100, 0, 'NONE', 'not compressed'))
    payload = bytes(range(40))
    w.writeframes(payload)
    w.close()
    bio.seek(0)
    r = Wave_read(bio)
    assert r.getparams() == _wave_params(2, 2, 44100, 10, 'NONE',
                                         'not compressed')
    assert r.readframes(10) == payload


def test_double_close_write(tmp_path):
    p = tmp_path / "dc.wav"
    w = wave_open(str(p), 'wb')
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(b'\x00')
    w.close()
    w.close()  # idempotent


def test_double_close_read(tmp_path):
    p = tmp_path / "dcr.wav"
    write_wave_file(str(p))
    r = wave_open(str(p), 'rb')
    r.close()
    r.close()  # idempotent


def test_setpos_then_read(tmp_path):
    data = bytes(range(20))
    p = tmp_path / "st.wav"
    write_wave_file(str(p), nchannels=1, sampwidth=1, framerate=8000,
                    nframes=20, data=data)
    with wave_open(str(p), 'rb') as w:
        w.setpos(5)
        assert w.readframes(3) == data[5:8]
        assert w.tell() == 8
        w.setpos(0)
        assert w.readframes(2) == data[:2]


def test_rewind_after_partial_read(tmp_path):
    data = bytes(range(10))
    p = tmp_path / "rw.wav"
    write_wave_file(str(p), nchannels=1, sampwidth=1, framerate=8000,
                    nframes=10, data=data)
    with wave_open(str(p), 'rb') as w:
        w.readframes(5)
        w.rewind()
        assert w.tell() == 0
        assert w.readframes(10) == data


def test_write_negative_nframes_allowed():
    # setnframes accepts any value (no validation at set time)
    bio = io.BytesIO()
    w = Wave_write(bio)
    w.setparams((1, 1, 8000, 0, 'NONE', 'not compressed'))
    w.setnframes(-5)
    assert w._nframes == -5
    # writing the header with a negative length fails at struct.pack time
    with pytest.raises(struct.error):
        w.writeframesraw(b'\x00')
    # avoid __del__ re-raising during garbage collection
    w._file = None


def test_open_mode_from_file_object_mode_attr(tmp_path):
    p = tmp_path / "ma.wav"
    write_wave_file(str(p))
    with open(str(p), 'rb') as fh:
        assert fh.mode == 'rb'
        w = wave_open(fh)
        assert isinstance(w, Wave_read)
        w.close()
