"""Comprehensive pytest suite for the installed `wave` module.

Imports always come from the real installed package `wave`.
"""

import io
import struct
import sys
import warnings

import pytest

import wave
from wave import Error, Wave_read, Wave_write


def make_wav_bytes(nchannels=1, sampwidth=1, framerate=8000, nframes=None,
                   data=b'', fmt_tag=wave.WAVE_FORMAT_PCM, extra_fmt=b''):
    """Build raw WAV file bytes."""
    block_align = nchannels * sampwidth
    avg_bytes = framerate * block_align
    fmt_body = struct.pack('<HHLLH', fmt_tag, nchannels, framerate,
                           avg_bytes, block_align)
    fmt_body += struct.pack('<H', sampwidth * 8)
    fmt_body += extra_fmt
    chunks = b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
    chunks += b'data' + struct.pack('<L', len(data)) + data
    return b'RIFF' + struct.pack('<L', 4 + len(chunks)) + b'WAVE' + chunks


def write_simple_wav(path, nchannels=2, sampwidth=2, framerate=8000, nframes=10):
    frames = bytes((i + 1) % 256 for i in range(nframes * nchannels * sampwidth))
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(nchannels)
        w.setsampwidth(sampwidth)
        w.setframerate(framerate)
        w.writeframes(frames)
    return frames


def close_quietly(w):
    """Close a writer, ignoring errors raised before params were set."""
    try:
        w.close()
    except Exception:
        pass


@pytest.fixture
def wav_path(tmp_path):
    return tmp_path / "test.wav"


def test_module_all():
    assert set(wave.__all__) == {"open", "Error", "Wave_read", "Wave_write"}


def test_error_is_exception():
    assert issubclass(wave.Error, Exception)
    assert issubclass(Error, Exception)


def test_format_constants():
    assert wave.WAVE_FORMAT_PCM == 0x0001
    assert wave.WAVE_FORMAT_EXTENSIBLE == 0xFFFE
    assert wave.KSDATAFORMAT_SUBTYPE_PCM == (
        b'\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x008\x9bq'
    )


def test_array_fmts():
    assert wave._array_fmts == (None, 'b', 'h', None, 'i')


def test_wave_params_namedtuple():
    p = wave._wave_params(1, 2, 3, 4, 'NONE', 'not compressed')
    assert p.nchannels == 1
    assert p.sampwidth == 2
    assert p.framerate == 3
    assert p.nframes == 4
    assert p.comptype == 'NONE'
    assert p.compname == 'not compressed'
    assert p._fields == ('nchannels', 'sampwidth', 'framerate',
                         'nframes', 'comptype', 'compname')


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_byteswap(width):
    data = bytes(range(width * 3))
    swapped = wave._byteswap(data, width)
    assert wave._byteswap(swapped, width) == data
    for i in range(0, len(data), width):
        assert swapped[i:i + width] == data[i:i + width][::-1]


def test_byteswap_empty():
    assert wave._byteswap(b'', 2) == b''


def test_open_invalid_mode(wav_path):
    with pytest.raises(Error):
        wave.open(str(wav_path), 'x')


def test_open_read_bad_file(tmp_path):
    p = tmp_path / "bad.bin"
    p.write_bytes(b"NOTAWAVE FILE")
    with pytest.raises(Error):
        wave.open(str(p), 'rb')


def test_open_accepts_file_object(wav_path):
    write_simple_wav(wav_path)
    with open(str(wav_path), 'rb') as f:
        r = wave.open(f, 'rb')
        assert r.getnchannels() == 2
        r.close()


def test_open_default_mode_from_fileobj(wav_path):
    write_simple_wav(wav_path)
    with open(str(wav_path), 'rb') as f:
        r = wave.open(f)
        assert r.getnchannels() == 2
        r.close()


def test_open_default_mode_path_is_read(tmp_path):
    p = tmp_path / "empty.wav"
    p.write_bytes(b'')
    with pytest.raises((Error, EOFError)):
        wave.open(str(p))


def test_write_set_and_get(wav_path):
    w = wave.open(str(wav_path), 'wb')
    try:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        assert w.getnchannels() == 2
        assert w.getsampwidth() == 2
        assert w.getframerate() == 44100
        w.setnframes(0)
        w.setcomptype('NONE', 'not compressed')
        assert w.getcomptype() == 'NONE'
        assert w.getcompname() == 'not compressed'
    finally:
        w.close()


def test_write_getparams_not_set():
    w = Wave_write(io.BytesIO())
    try:
        with pytest.raises(Error):
            w.getparams()
    finally:
        close_quietly(w)


def test_write_getters_not_set():
    w = Wave_write(io.BytesIO())
    try:
        with pytest.raises(Error):
            w.getnchannels()
        with pytest.raises(Error):
            w.getsampwidth()
        with pytest.raises(Error):
            w.getframerate()
    finally:
        close_quietly(w)


def test_write_bad_channels(wav_path):
    w = wave.open(str(wav_path), 'wb')
    try:
        with pytest.raises(Error):
            w.setnchannels(0)
        with pytest.raises(Error):
            w.setnchannels(-1)
    finally:
        close_quietly(w)


@pytest.mark.parametrize("sw", [0, -1, 5, 8])
def test_write_bad_sampwidth(wav_path, sw):
    w = wave.open(str(wav_path), 'wb')
    try:
        with pytest.raises(Error):
            w.setsampwidth(sw)
    finally:
        close_quietly(w)


def test_write_bad_framerate(wav_path):
    w = wave.open(str(wav_path), 'wb')
    try:
        with pytest.raises(Error):
            w.setframerate(0)
        with pytest.raises(Error):
            w.setframerate(-10)
    finally:
        close_quietly(w)


def test_write_framerate_rounds(wav_path):
    w = wave.open(str(wav_path), 'wb')
    try:
        w.setframerate(44100.6)
        assert w.getframerate() == 44101
    finally:
        close_quietly(w)


def test_write_bad_comptype(wav_path):
    w = wave.open(str(wav_path), 'wb')
    try:
        with pytest.raises(Error):
            w.setcomptype('ULAW', 'something')
    finally:
        close_quietly(w)


def test_write_params_after_writing(wav_path):
    w = wave.open(str(wav_path), 'wb')
    try:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b'\x00\x00')
        with pytest.raises(Error):
            w.setnchannels(2)
        with pytest.raises(Error):
            w.setsampwidth(1)
        with pytest.raises(Error):
            w.setframerate(16000)
        with pytest.raises(Error):
            w.setnframes(5)
        with pytest.raises(Error):
            w.setcomptype('NONE', 'not compressed')
        with pytest.raises(Error):
            w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    finally:
        w.close()


def test_setparams_full(wav_path):
    w = wave.open(str(wav_path), 'wb')
    try:
        w.setparams((1, 2, 22050, 0, 'NONE', 'not compressed'))
        assert w.getparams() == wave._wave_params(1, 2, 22050, 0,
                                                  'NONE', 'not compressed')
    finally:
        w.close()


def test_write_no_channels_specified():
    w = Wave_write(io.BytesIO())
    try:
        with pytest.raises(Error):
            w.writeframesraw(b'abc')
    finally:
        close_quietly(w)


def test_write_no_sampwidth_specified():
    w = Wave_write(io.BytesIO())
    try:
        w.setnchannels(1)
        with pytest.raises(Error):
            w.writeframesraw(b'abc')
    finally:
        close_quietly(w)


def test_write_no_framerate_specified():
    w = Wave_write(io.BytesIO())
    try:
        w.setnchannels(1)
        w.setsampwidth(1)
        with pytest.raises(Error):
            w.writeframesraw(b'abc')
    finally:
        close_quietly(w)


@pytest.mark.parametrize("nchannels,sampwidth,framerate", [
    (1, 1, 8000),
    (2, 2, 44100),
    (1, 4, 22050),
    (2, 3, 16000),
])
def test_roundtrip(wav_path, nchannels, sampwidth, framerate):
    nframes = 17
    frames = bytes((i * 7) % 256 for i in range(nframes * nchannels * sampwidth))
    with wave.open(str(wav_path), 'wb') as w:
        w.setnchannels(nchannels)
        w.setsampwidth(sampwidth)
        w.setframerate(framerate)
        w.writeframes(frames)

    with wave.open(str(wav_path), 'rb') as r:
        assert r.getnchannels() == nchannels
        assert r.getsampwidth() == sampwidth
        assert r.getframerate() == framerate
        assert r.getnframes() == nframes
        assert r.getcomptype() == 'NONE'
        assert r.getcompname() == 'not compressed'
        assert r.readframes(nframes) == frames
        assert r.getparams() == wave._wave_params(
            nchannels, sampwidth, framerate, nframes,
            'NONE', 'not compressed')


def test_roundtrip_with_nframes_preset(wav_path):
    nframes = 10
    frames = b'\x01\x02' * nframes
    with wave.open(str(wav_path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.setnframes(nframes)
        w.writeframesraw(frames)
    with wave.open(str(wav_path), 'rb') as r:
        assert r.getnframes() == nframes
        assert r.readframes(nframes) == frames


def test_writeframesraw_tell(wav_path):
    w = wave.open(str(wav_path), 'wb')
    try:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        assert w.tell() == 0
        w.writeframesraw(b'\x00' * 8)
        assert w.tell() == 4
    finally:
        w.close()


def test_write_bytearray_and_memoryview(wav_path):
    frames = b'\x01\x02\x03\x04'
    for data in (bytearray(frames), memoryview(frames)):
        with wave.open(str(wav_path), 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(data)
        with wave.open(str(wav_path), 'rb') as r:
            assert r.readframes(2) == frames


def test_write_uses_nframes_from_data_when_unset(wav_path):
    with wave.open(str(wav_path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b'\x00' * 20)
    with wave.open(str(wav_path), 'rb') as r:
        assert r.getnframes() == 10


def test_write_empty_frames(wav_path):
    with wave.open(str(wav_path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b'')
    with wave.open(str(wav_path), 'rb') as r:
        assert r.getnframes() == 0
        assert r.readframes(1) == b''


def test_read_tell_setpos_rewind(wav_path):
    frames = write_simple_wav(wav_path, nchannels=1, sampwidth=1, nframes=10)
    with wave.open(str(wav_path), 'rb') as r:
        assert r.tell() == 0
        first = r.readframes(4)
        assert first == frames[:4]
        assert r.tell() == 4
        r.rewind()
        assert r.tell() == 0
        assert r.readframes(2) == frames[:2]
        r.setpos(5)
        assert r.tell() == 5
        assert r.readframes(2) == frames[5:7]


def test_read_setpos_out_of_range(wav_path):
    write_simple_wav(wav_path, nframes=5)
    with wave.open(str(wav_path), 'rb') as r:
        with pytest.raises(Error):
            r.setpos(-1)
        with pytest.raises(Error):
            r.setpos(6)


def test_read_readframes_zero(wav_path):
    write_simple_wav(wav_path, nframes=5)
    with wave.open(str(wav_path), 'rb') as r:
        assert r.readframes(0) == b''
        assert r.tell() == 0


def test_read_past_end(wav_path):
    write_simple_wav(wav_path, nchannels=1, sampwidth=1, nframes=3)
    with wave.open(str(wav_path), 'rb') as r:
        assert len(r.readframes(100)) == 3
        assert r.readframes(1) == b''


def test_read_getfp(wav_path):
    write_simple_wav(wav_path)
    with wave.open(str(wav_path), 'rb') as r:
        chunk = r.getfp()
        assert chunk.getname() == b'RIFF'


def test_read_context_manager(wav_path):
    write_simple_wav(wav_path)
    with wave.open(str(wav_path), 'rb') as r:
        assert isinstance(r, Wave_read)
        assert r._file is not None
    assert r._file is None


def test_write_context_manager(wav_path):
    with wave.open(str(wav_path), 'wb') as w:
        assert isinstance(w, Wave_write)
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
    assert w._file is None


def test_read_getmarkers_deprecated(wav_path):
    write_simple_wav(wav_path)
    with wave.open(str(wav_path), 'rb') as r:
        with pytest.warns(DeprecationWarning):
            assert r.getmarkers() is None


def test_read_getmark_error(wav_path):
    write_simple_wav(wav_path)
    with wave.open(str(wav_path), 'rb') as r:
        with pytest.warns(DeprecationWarning):
            with pytest.raises(Error):
                r.getmark(0)


def test_write_marks_deprecated():
    w = Wave_write(io.BytesIO())
    try:
        with pytest.warns(DeprecationWarning):
            with pytest.raises(Error):
                w.setmark(1, 2, 'x')
        with pytest.warns(DeprecationWarning):
            with pytest.raises(Error):
                w.getmark(1)
        with pytest.warns(DeprecationWarning):
            assert w.getmarkers() is None
    finally:
        close_quietly(w)


def test_read_not_riff():
    with pytest.raises(Error):
        Wave_read(io.BytesIO(b'XXXX' + b'\x00' * 40))


def test_read_not_wave():
    data = b'RIFF' + struct.pack('<L', 4) + b'FMT ' + b'\x00' * 10
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_read_missing_fmt_or_data():
    data = b'RIFF' + struct.pack('<L', 4) + b'WAVE'
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_read_data_before_fmt():
    body = b'data' + struct.pack('<L', 4) + b'\x00\x00\x00\x00'
    data = b'RIFF' + struct.pack('<L', 4 + len(body)) + b'WAVE' + body
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_read_unknown_format():
    body = (b'fmt ' + struct.pack('<L', 16)
            + struct.pack('<HHLLHH', 0x1234, 1, 8000, 8000, 1, 8)
            + b'data' + struct.pack('<L', 0))
    data = b'RIFF' + struct.pack('<L', 4 + len(body)) + b'WAVE' + body
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_read_bad_sample_width():
    body = (b'fmt ' + struct.pack('<L', 16)
            + struct.pack('<HHLLHH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 0, 0)
            + b'data' + struct.pack('<L', 0))
    data = b'RIFF' + struct.pack('<L', 4 + len(body)) + b'WAVE' + body
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_read_bad_num_channels():
    body = (b'fmt ' + struct.pack('<L', 16)
            + struct.pack('<HHLLHH', wave.WAVE_FORMAT_PCM, 0, 8000, 8000, 0, 8)
            + b'data' + struct.pack('<L', 0))
    data = b'RIFF' + struct.pack('<L', 4 + len(body)) + b'WAVE' + body
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_read_extensible_pcm():
    extra = (struct.pack('<HHL', 22, 16, 3)
             + wave.KSDATAFORMAT_SUBTYPE_PCM)
    data = make_wav_bytes(nchannels=1, sampwidth=2, framerate=8000,
                          data=b'\x00\x01\x00\x02',
                          fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE,
                          extra_fmt=extra)
    with Wave_read(io.BytesIO(data)) as r:
        assert r.getsampwidth() == 2
        assert r.getnchannels() == 1


def test_read_extensible_unknown_subformat():
    extra = struct.pack('<HHL', 22, 16, 3) + b'\x00' * 16
    data = make_wav_bytes(nchannels=1, sampwidth=2, framerate=8000,
                          data=b'', fmt_tag=wave.WAVE_FORMAT_EXTENSIBLE,
                          extra_fmt=extra)
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))


def test_read_sampwidth_round_up():
    body = (b'fmt ' + struct.pack('<L', 16)
            + struct.pack('<HHLLHH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 1, 12)
            + b'data' + struct.pack('<L', 2) + b'\x00\x00')
    data = b'RIFF' + struct.pack('<L', 4 + len(body)) + b'WAVE' + body
    with Wave_read(io.BytesIO(data)) as r:
        assert r.getsampwidth() == 2


def test_chunk_basics():
    payload = b'fmt ' + struct.pack('<L', 4) + b'ABCD'
    f = io.BytesIO(payload)
    c = wave._Chunk(f, bigendian=False)
    assert c.getname() == b'fmt '
    assert c.chunksize == 4
    assert c.tell() == 0
    assert c.read(2) == b'AB'
    assert c.tell() == 2
    assert c.read() == b'CD'
    assert c.read(1) == b''
    c.close()


def test_chunk_eof_on_short_name():
    with pytest.raises(EOFError):
        wave._Chunk(io.BytesIO(b'ab'))


def test_chunk_eof_on_short_size():
    with pytest.raises(EOFError):
        wave._Chunk(io.BytesIO(b'abcd'))


def test_chunk_inclheader():
    payload = b'data' + struct.pack('<L', 10) + b'1234567890'
    f = io.BytesIO(payload)
    c = wave._Chunk(f, bigendian=False, inclheader=True)
    assert c.chunksize == 2
    assert c.read() == b'12'


def test_chunk_align_reads_pad_byte():
    payload = b'data' + struct.pack('<L', 3) + b'abc' + b'X' + b'NEXT'
    f = io.BytesIO(payload)
    c = wave._Chunk(f, align=True, bigendian=False)
    assert c.read() == b'abc'
    assert f.read(4) == b'NEXT'


def test_chunk_seek_and_errors():
    payload = b'data' + struct.pack('<L', 4) + b'abcd'
    c = wave._Chunk(io.BytesIO(payload), bigendian=False)
    c.seek(0, 0)
    assert c.tell() == 0
    c.seek(1, 1)
    assert c.tell() == 1
    c.seek(0, 2)
    assert c.tell() == 4
    with pytest.raises(RuntimeError):
        c.seek(5, 0)
    with pytest.raises(RuntimeError):
        c.seek(-1, 0)
    c.close()
    with pytest.raises(ValueError):
        c.seek(0, 0)
    with pytest.raises(ValueError):
        c.tell()
    with pytest.raises(ValueError):
        c.read(1)


def test_chunk_skip_rest():
    payload = b'data' + struct.pack('<L', 4) + b'abcd' + b'NEXT'
    f = io.BytesIO(payload)
    c = wave._Chunk(f, bigendian=False)
    c.read(1)
    c.skip()
    assert f.read(4) == b'NEXT'
    c.close()


# ---------------------------------------------------------------------------
# Refinement: internal hooks, patching, and non-seekable/odd cases
# ---------------------------------------------------------------------------

class _NonSeekable:
    """File-like object without tell()/seek()."""

    def __init__(self, data):
        self._buf = io.BytesIO(data)

    def read(self, n=-1):
        return self._buf.read(n)

    def close(self):
        self._buf.close()


def test_chunk_nonseekable():
    payload = b'data' + struct.pack('<L', 4) + b'abcd'
    c = wave._Chunk(_NonSeekable(payload), bigendian=False)
    assert c.seekable is False
    assert c.read(2) == b'ab'
    with pytest.raises(OSError):
        c.seek(0, 0)
    c.skip()  # falls back to read loop


def test_chunk_skip_nonseekable():
    payload = b'data' + struct.pack('<L', 4) + b'abcd' + b'NEXT'
    f = _NonSeekable(payload)
    c = wave._Chunk(f, bigendian=False)
    c.read(1)
    c.skip()
    assert f.read(4) == b'NEXT'


def test_read_convert_hook(wav_path):
    write_simple_wav(wav_path, nchannels=1, sampwidth=1, nframes=4)
    with wave.open(str(wav_path), 'rb') as r:
        r._convert = lambda b: bytes(x + 1 for x in b)
        assert r.readframes(4) == bytes((2, 3, 4, 5))


def test_write_convert_hook(wav_path):
    with wave.open(str(wav_path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w._convert = lambda b: bytes(x * 2 for x in b)
        w.writeframes(b'\x01\x02\x03')
    with wave.open(str(wav_path), 'rb') as r:
        assert r.readframes(3) == b'\x02\x04\x06'


def test_readframes_consistency_in_chunks(wav_path):
    frames = write_simple_wav(wav_path, nchannels=1, sampwidth=1, nframes=20)
    with wave.open(str(wav_path), 'rb') as r:
        collected = b''
        while True:
            part = r.readframes(3)
            if not part:
                break
            collected += part
        assert collected == frames


def test_writeframesraw_then_writeframes_patches(wav_path):
    w = wave.open(str(wav_path), 'wb')
    try:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframesraw(b'\x01\x02\x03\x04')  # 2 frames, header not patched yet
        w.writeframes(b'\x05\x06')             # triggers patch
    finally:
        w.close()
    with wave.open(str(wav_path), 'rb') as r:
        assert r.getnframes() == 3
        assert r.readframes(3) == b'\x01\x02\x03\x04\x05\x06'


def test_close_patches_header_when_nframes_wrong(wav_path):
    w = wave.open(str(wav_path), 'wb')
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.setnframes(100)  # wrong on purpose
    w.writeframesraw(b'\x00' * 10)
    w.close()  # must patch header down to actual size
    with wave.open(str(wav_path), 'rb') as r:
        assert r.getnframes() == 5


def test_read_extra_chunks_skipped(wav_path):
    # fmt, then a LIST chunk, then data
    fmt = (b'fmt ' + struct.pack('<L', 16)
           + struct.pack('<HHLLHH', wave.WAVE_FORMAT_PCM, 1, 8000, 8000, 1, 8))
    lst = b'LIST' + struct.pack('<L', 5) + b'INFOo' + b'\x00'  # odd -> pad byte
    data = b'data' + struct.pack('<L', 4) + b'\x01\x02\x03\x04'
    body = fmt + lst + data
    raw = b'RIFF' + struct.pack('<L', 4 + len(body)) + b'WAVE' + body
    with Wave_read(io.BytesIO(raw)) as r:
        assert r.getnframes() == 4
        assert r.readframes(4) == b'\x01\x02\x03\x04'


def test_read_header_layout(wav_path):
    write_simple_wav(wav_path, nchannels=1, sampwidth=2, framerate=8000,
                     nframes=3)
    raw = wav_path.read_bytes()
    assert raw[:4] == b'RIFF'
    assert raw[8:12] == b'WAVE'
    assert raw[12:16] == b'fmt '
    riff_size = struct.unpack_from('<L', raw, 4)[0]
    assert riff_size == len(raw) - 8
    # data chunk location: search for b'data'
    di = raw.index(b'data')
    dlen = struct.unpack_from('<L', raw, di + 4)[0]
    assert dlen == 3 * 2


def test_write_to_bytesio_patching():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(2)
    w.setsampwidth(1)
    w.setframerate(11025)
    w.writeframes(b'\x01\x02\x03\x04')
    w.close()
    data = buf.getvalue()
    assert data[:4] == b'RIFF'
    with Wave_read(io.BytesIO(data)) as r:
        assert r.getnchannels() == 2
        assert r.getsampwidth() == 1
        assert r.getframerate() == 11025
        assert r.getnframes() == 2
        assert r.readframes(2) == b'\x01\x02\x03\x04'


def test_read_file_closed_by_context_manager(tmp_path):
    p = tmp_path / "cm.wav"
    write_simple_wav(p)
    r = wave.open(str(p), 'rb')
    r.close()
    assert r._file is None
    # close is idempotent
    r.close()


def test_open_wave_read_write_types(wav_path):
    write_simple_wav(wav_path)
    r = wave.open(str(wav_path), 'r')
    assert isinstance(r, Wave_read)
    r.close()
    w = wave.open(str(wav_path), 'w')
    assert isinstance(w, Wave_write)
    close_quietly(w)
