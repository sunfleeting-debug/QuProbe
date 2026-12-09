# === Segment 0 ===
import io
import os
import struct
import sys
import tempfile
import uuid
import warnings
import pytest
import wave
from wave import Error, Wave_read, Wave_write, _Chunk, _wave_params

def make_wav_bytes(nchannels=1, sampwidth=1, framerate=8000, nframes=4, data=None, fmt_first=True, extra_chunk=False):
    """Build a valid RIFF/WAVE byte string."""
    if data is None:
        data = bytes(range(nframes * nchannels * sampwidth))
    datalen = len(data)
    blockalign = nchannels * sampwidth
    fmt = struct.pack('<HHLLHH', 1, nchannels, framerate, framerate * blockalign, blockalign, sampwidth * 8)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    data_chunk = b'data' + struct.pack('<L', datalen) + data
    if datalen & 1:
        data_chunk += b'\x00'
    body = b'WAVE'
    if extra_chunk:
        body += b'junk' + struct.pack('<L', 2) + b'ab\x00\x00'
    if fmt_first:
        body += fmt_chunk + data_chunk
    else:
        body += data_chunk + fmt_chunk
    riff = b'RIFF' + struct.pack('<L', len(body)) + body
    return riff

def write_wav_file(path, nchannels=1, sampwidth=1, framerate=8000, nframes=4, data=None):
    b = make_wav_bytes(nchannels, sampwidth, framerate, nframes, data)
    with open(path, 'wb') as f:
        f.write(b)
    return b

def _chunk_le(data, **kwargs):
    """Construct a _Chunk reading little-endian sizes (like Wave_read does)."""
    return _Chunk(io.BytesIO(data), bigendian=False, **kwargs)

class _NonSeekableReader:
    """A file-like object that supports read() but not tell()/seek()."""

    def __init__(self, data):
        self._d = io.BytesIO(data)

    def read(self, n=-1):
        return self._d.read(n)

    def tell(self):
        raise OSError('no tell')

    def seek(self, *a):
        raise OSError('no seek')

class _ReadExhaustingReader:
    """Returns header bytes once, then empty reads."""

    def __init__(self, header):
        self._header = header
        self._pos = 0

    def read(self, n=-1):
        if self._pos >= len(self._header):
            return b''
        if n < 0:
            n = len(self._header) - self._pos
        chunk = self._header[self._pos:self._pos + n]
        self._pos += len(chunk)
        return chunk

    def tell(self):
        raise OSError('no tell')

    def seek(self, *a):
        raise OSError('no seek')

def _build_riff_with_fmt(fmt_bytes, data=b''):
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_bytes)) + fmt_bytes
    data_chunk = b'data' + struct.pack('<L', len(data)) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    return b'RIFF' + struct.pack('<L', len(body)) + body

def test_open_mode_inference_from_file_object_s0_1(tmp_path):
    p = tmp_path / 'a.wav'
    write_wav_file(str(p))
    with open(str(p), 'rb') as f:
        r = wave.open(f)
        assert isinstance(r, Wave_read)
        assert r.getnchannels() == 1
        r.close()

def test_open_default_rb_for_path_s0_2(tmp_path):
    p = tmp_path / 'a.wav'
    write_wav_file(str(p))
    r = wave.open(str(p))
    assert isinstance(r, Wave_read)
    r.close()

def test_open_write_modes_s0_3(tmp_path):
    p = str(tmp_path / 'out.wav')
    for mode in ('w', 'wb'):
        w = wave.open(p, mode)
        assert isinstance(w, Wave_write)
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(b'\x00\x01\x02\x03')
        w.close()

def test_open_invalid_mode_raises_s0_4():
    with pytest.raises(Error):
        wave.open(io.BytesIO(), 'x')
    with pytest.raises(Error):
        wave.open(io.BytesIO(), 'r+')

def test_open_read_modes_s0_5(tmp_path):
    p = str(tmp_path / 'a.wav')
    write_wav_file(p)
    for mode in ('r', 'rb'):
        r = wave.open(p, mode)
        assert isinstance(r, Wave_read)
        r.close()

def test_chunk_short_name_raises_eof_s0_6():
    with pytest.raises(EOFError):
        _Chunk(io.BytesIO(b'abc'))

def test_chunk_struct_error_on_size_s0_7():
    with pytest.raises(EOFError):
        _Chunk(io.BytesIO(b'RIFF\x00\x00'))

def test_chunk_inclheader_subtracts_8_s0_8():
    data = b'RIFF' + struct.pack('<L', 100) + b'\x00' * 100
    c = _chunk_le(data, inclheader=True)
    assert c.chunksize == 92

def test_chunk_not_seekable_when_tell_raises_s0_9():
    data = b'RIFF' + struct.pack('<L', 4) + b'data'
    c = _Chunk(_NonSeekableReader(data), bigendian=False)
    assert c.seekable is False

def test_chunk_seek_closed_raises_valueerror_s0_10():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = _chunk_le(data)
    c.close()
    with pytest.raises(ValueError):
        c.seek(0)

def test_chunk_seek_not_seekable_raises_oserror_s0_11():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = _Chunk(_NonSeekableReader(data), bigendian=False)
    with pytest.raises(OSError):
        c.seek(0)

def test_chunk_seek_whence_s0_12():
    data = b'RIFF' + struct.pack('<L', 10) + b'0123456789'
    c = _chunk_le(data)
    c.seek(3)
    assert c.tell() == 3
    c.seek(2, 1)
    assert c.tell() == 5
    c.seek(-1, 2)
    assert c.tell() == 9

def test_chunk_seek_out_of_range_raises_runtimeerror_s0_13():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = _chunk_le(data)
    with pytest.raises(RuntimeError):
        c.seek(5)
    with pytest.raises(RuntimeError):
        c.seek(-1)

def test_chunk_read_closed_raises_s0_14():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = _chunk_le(data)
    c.close()
    with pytest.raises(ValueError):
        c.read(1)

def test_chunk_read_past_end_returns_empty_s0_15():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = _chunk_le(data)
    assert c.read(4) == b'abcd'
    assert c.read(1) == b''

def test_chunk_read_negative_reads_rest_s0_16():
    data = b'RIFF' + struct.pack('<L', 6) + b'abcdef'
    c = _chunk_le(data)
    assert c.read(-1) == b'abcdef'

def test_chunk_read_clamps_to_remaining_s0_17():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = _chunk_le(data)
    assert c.read(100) == b'abcd'

def test_chunk_read_odd_size_alignment_consumes_pad_s0_18():
    payload = b'abc' + b'\x00' + b'NEXT'
    data = b'RIFF' + struct.pack('<L', 3) + payload
    f = io.BytesIO(data)
    c = _Chunk(f, bigendian=False)
    assert c.read(3) == b'abc'
    assert c.size_read == 4
    assert f.read(4) == b'NEXT'

def test_chunk_skip_seekable_fast_path_s0_19():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd' + b'EFGH'
    f = io.BytesIO(data)
    c = _Chunk(f, bigendian=False)
    c.skip()
    assert f.read(4) == b'EFGH'

def test_chunk_skip_odd_alignment_s0_20():
    data = b'RIFF' + struct.pack('<L', 3) + b'abc\x00' + b'EFGH'
    f = io.BytesIO(data)
    c = _Chunk(f, bigendian=False)
    c.skip()
    assert f.read(4) == b'EFGH'

def test_chunk_skip_non_seekable_fallback_s0_21():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = _Chunk(_NonSeekableReader(data), bigendian=False)
    c.skip()
    assert c.size_read == 4

def test_chunk_skip_empty_read_raises_eof_s0_22():
    header = b'RIFF' + struct.pack('<L', 4)
    c = _Chunk(_ReadExhaustingReader(header), bigendian=False)
    with pytest.raises(EOFError):
        c.skip()

def test_read_not_riff_s0_23():
    data = b'XXXX' + struct.pack('<L', 4) + b'WAVE'
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))

def test_read_not_wave_s0_24():
    data = b'RIFF' + struct.pack('<L', 4) + b'XXXX'
    with pytest.raises(Error):
        Wave_read(io.BytesIO(data))

def test_read_data_before_fmt_s0_25():
    b = make_wav_bytes(fmt_first=False)
    with pytest.raises(Error):
        Wave_read(io.BytesIO(b))

def test_read_missing_data_chunk_s0_26():
    fmt = struct.pack('<HHLLHH', 1, 1, 8000, 8000, 1, 8)
    body = b'WAVE' + b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    riff = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(Error):
        Wave_read(io.BytesIO(riff))

def test_read_missing_fmt_chunk_s0_27():
    body = b'WAVE' + b'data' + struct.pack('<L', 0)
    riff = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(Error):
        Wave_read(io.BytesIO(riff))

def test_read_nframes_truncation_s0_28():
    nchannels, sampwidth = (2, 2)
    framesize = nchannels * sampwidth
    data = b'\x00' * (framesize * 3 + 1)
    b = make_wav_bytes(nchannels=nchannels, sampwidth=sampwidth, data=data)
    r = Wave_read(io.BytesIO(b))
    assert r.getnframes() == 3

def test_fmt_chunk_short_raises_eof_s0_29():
    b = _build_riff_with_fmt(b'\x01\x00')
    with pytest.raises(EOFError):
        Wave_read(io.BytesIO(b))

def test_fmt_unknown_format_tag_s0_30():
    fmt = struct.pack('<HHLLHH', 999, 1, 8000, 8000, 1, 8)
    b = _build_riff_with_fmt(fmt)
    with pytest.raises(Error):
        Wave_read(io.BytesIO(b))

def test_fmt_short_sampwidth_raises_eof_s0_31():
    fmt = struct.pack('<HHLLH', 1, 1, 8000, 8000, 1)
    b = _build_riff_with_fmt(fmt)
    with pytest.raises(EOFError):
        Wave_read(io.BytesIO(b))

def test_fmt_zero_sampwidth_s0_32():
    fmt = struct.pack('<HHLLHH', 1, 1, 8000, 8000, 1, 0)
    b = _build_riff_with_fmt(fmt)
    with pytest.raises(Error):
        Wave_read(io.BytesIO(b))

def test_fmt_zero_channels_s0_33():
    fmt = struct.pack('<HHLLHH', 1, 0, 8000, 8000, 1, 8)
    b = _build_riff_with_fmt(fmt)
    with pytest.raises(Error):
        Wave_read(io.BytesIO(b))

def test_fmt_extensible_short_subformat_s0_34():
    fmt = struct.pack('<HHLLHH', 65534, 1, 8000, 8000, 1, 8)
    fmt += struct.pack('<HHL', 22, 8, 0)
    fmt += b'\x00' * 8
    b = _build_riff_with_fmt(fmt)
    with pytest.raises(EOFError):
        Wave_read(io.BytesIO(b))

def test_fmt_extensible_non_pcm_guid_s0_35():
    bad_guid = b'\x00' * 16
    fmt = struct.pack('<HHLLHH', 65534, 1, 8000, 8000, 1, 8)
    fmt += struct.pack('<HHL', 22, 8, 0)
    fmt += bad_guid
    b = _build_riff_with_fmt(fmt)
    with pytest.raises(Error):
        Wave_read(io.BytesIO(b))

def test_fmt_extensible_pcm_guid_ok_s0_36():
    fmt = struct.pack('<HHLLHH', 65534, 1, 8000, 8000, 1, 8)
    fmt += struct.pack('<HHL', 22, 8, 0)
    fmt += wave.KSDATAFORMAT_SUBTYPE_PCM
    b = _build_riff_with_fmt(fmt, data=b'\x01\x02')
    r = Wave_read(io.BytesIO(b))
    assert r.getnchannels() == 1
    assert r.getsampwidth() == 1

def test_read_setpos_out_of_range_s0_37():
    b = make_wav_bytes(nframes=4)
    r = Wave_read(io.BytesIO(b))
    with pytest.raises(Error):
        r.setpos(-1)
    with pytest.raises(Error):
        r.setpos(5)
    r.setpos(4)
    assert r.tell() == 4

def test_read_readframes_zero_s0_38():
    b = make_wav_bytes()
    r = Wave_read(io.BytesIO(b))
    assert r.readframes(0) == b''

def test_read_readframes_advances_soundpos_s0_39():
    b = make_wav_bytes(nchannels=2, sampwidth=2, nframes=4)
    r = Wave_read(io.BytesIO(b))
    data = r.readframes(2)
    assert len(data) == 2 * 2 * 2
    assert r.tell() == 2

def test_read_setpos_and_read_s0_40():
    b = make_wav_bytes(nframes=8, data=bytes(range(8)))
    r = Wave_read(io.BytesIO(b))
    r.setpos(4)
    assert r.readframes(2) == bytes([4, 5])
    assert r.tell() == 6

def test_read_rewind_s0_41():
    b = make_wav_bytes(nframes=4, data=b'abcd')
    r = Wave_read(io.BytesIO(b))
    r.readframes(2)
    r.rewind()
    assert r.tell() == 0
    assert r.readframes(2) == b'ab'

def test_read_getparams_and_getters_s0_42():
    b = make_wav_bytes(nchannels=2, sampwidth=2, framerate=44100, nframes=3)
    r = Wave_read(io.BytesIO(b))
    p = r.getparams()
    assert isinstance(p, _wave_params)
    assert p == _wave_params(2, 2, 44100, 3, 'NONE', 'not compressed')
    assert r.getcomptype() == 'NONE'
    assert r.getcompname() == 'not compressed'
    assert r.getfp() is r._file

def test_read_context_manager_s0_43():
    b = make_wav_bytes()
    with Wave_read(io.BytesIO(b)) as r:
        assert r.getnchannels() == 1
    assert r._file is None

def test_read_close_idempotent_s0_44():
    b = make_wav_bytes()
    r = Wave_read(io.BytesIO(b))
    r.close()
    r.close()

def test_read_deprecated_getmarkers_s0_45():
    b = make_wav_bytes()
    r = Wave_read(io.BytesIO(b))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert r.getmarkers() is None

def test_read_deprecated_getmark_s0_46():
    b = make_wav_bytes()
    r = Wave_read(io.BytesIO(b))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(Error):
            r.getmark(0)

def test_read_from_path_and_close_s0_47(tmp_path):
    p = str(tmp_path / 'a.wav')
    write_wav_file(p)
    r = Wave_read(p)
    assert r._i_opened_the_file is not None
    r.close()
    assert r._i_opened_the_file is None

def test_read_from_path_error_closes_file_s0_48(tmp_path):
    p = str(tmp_path / 'bad.wav')
    with open(p, 'wb') as f:
        f.write(b'XXXX' + struct.pack('<L', 4) + b'WAVE')
    with pytest.raises(Error):
        Wave_read(p)

def test_write_setters_after_datawritten_raise_s0_49():
    w = Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframesraw(b'\x00\x01')
    with pytest.raises(Error):
        w.setnchannels(2)
    with pytest.raises(Error):
        w.setsampwidth(2)
    with pytest.raises(Error):
        w.setframerate(16000)
    with pytest.raises(Error):
        w.setnframes(5)
    with pytest.raises(Error):
        w.setcomptype('NONE', 'x')
    with pytest.raises(Error):
        w.setparams((1, 1, 8000, 5, 'NONE', 'x'))

def test_write_setnchannels_invalid_s0_50():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error):
        w.setnchannels(0)
    with pytest.raises(Error):
        w.setnchannels(-1)

def test_write_setsampwidth_invalid_s0_51():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error):
        w.setsampwidth(0)
    with pytest.raises(Error):
        w.setsampwidth(5)

def test_write_setframerate_invalid_s0_52():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error):
        w.setframerate(0)
    with pytest.raises(Error):
        w.setframerate(-1)

def test_write_setframerate_rounds_s0_53():
    w = Wave_write(io.BytesIO())
    w.setframerate(8000.4)
    assert w.getframerate() == 8000
    w.setframerate(8000.6)
    assert w.getframerate() == 8001

def test_write_setcomptype_invalid_s0_54():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error):
        w.setcomptype('MP3', 'x')

def test_write_getters_unset_s0_55():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error):
        w.getnchannels()
    with pytest.raises(Error):
        w.getsampwidth()
    with pytest.raises(Error):
        w.getframerate()
    with pytest.raises(Error):
        w.getparams()

def test_write_getnframes_returns_written_s0_56():
    w = Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.setnframes(100)
    assert w.getnframes() == 0
    w.writeframesraw(b'\x00\x01\x02')
    assert w.getnframes() == 3

def test_write_tell_s0_57():
    w = Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    assert w.tell() == 0
    w.writeframesraw(b'\x00\x01')
    assert w.tell() == 2

def test_write_ensure_header_missing_params_s0_58():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error):
        w.writeframesraw(b'')
    w.setnchannels(1)
    with pytest.raises(Error):
        w.writeframesraw(b'')
    w.setsampwidth(1)
    with pytest.raises(Error):
        w.writeframesraw(b'')

def test_write_roundtrip_bytesio_s0_59():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(44100)
    w.setcomptype('NONE', 'not compressed')
    data = struct.pack('<8h', *range(8))
    w.writeframes(data)
    w.close()
    buf.seek(0)
    r = Wave_read(buf)
    assert r.getnchannels() == 2
    assert r.getsampwidth() == 2
    assert r.getframerate() == 44100
    assert r.getnframes() == 4
    assert r.readframes(4) == data

def test_write_roundtrip_path_s0_60(tmp_path):
    p = str(tmp_path / 'rt.wav')
    data = bytes(range(16))
    with Wave_write(p) as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(data)
    with Wave_read(p) as r:
        assert r.getnframes() == 16
        assert r.readframes(16) == data

def test_write_roundtrip_via_open_s0_61(tmp_path):
    p = str(tmp_path / 'rt2.wav')
    data = bytes(range(20))
    with wave.open(p, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(data)
    with wave.open(p, 'rb') as r:
        assert r.getnchannels() == 2
        assert r.getsampwidth() == 2
        assert r.getframerate() == 22050
        assert r.readframes(r.getnframes()) == data

def test_write_setparams_and_getparams_s0_62():
    w = Wave_write(io.BytesIO())
    w.setparams((1, 2, 8000, 10, 'NONE', 'not compressed'))
    p = w.getparams()
    assert p == _wave_params(1, 2, 8000, 10, 'NONE', 'not compressed')

def test_write_patch_header_when_actual_differs_s0_63():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.setnframes(100)
    w.writeframes(b'\x00\x01\x02\x03')
    w.close()
    buf.seek(0)
    r = Wave_read(buf)
    assert r.getnframes() == 4
    assert r.readframes(4) == b'\x00\x01\x02\x03'

def test_write_writeframesraw_accepts_bytearray_s0_64():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframesraw(bytearray(b'\x00\x01'))
    w.close()
    buf.seek(0)
    r = Wave_read(buf)
    assert r.readframes(2) == b'\x00\x01'

def test_write_writeframesraw_accepts_memoryview_s0_65():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframesraw(memoryview(b'\x00\x01'))
    w.close()
    buf.seek(0)
    r = Wave_read(buf)
    assert r.readframes(2) == b'\x00\x01'

def test_write_close_idempotent_s0_66():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.close()
    w.close()

def test_write_deprecated_methods_s0_67():
    w = Wave_write(io.BytesIO())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(Error):
            w.setmark(0, 0, 'x')
        with pytest.raises(Error):
            w.getmark(0)
        assert w.getmarkers() is None

def test_write_context_manager_s0_68():
    buf = io.BytesIO()
    with Wave_write(buf) as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(b'\x00')
    assert w._file is None

def test_write_from_path_error_closes_s0_69(tmp_path):

    class BadFile:

        def __init__(self):
            self.closed = False

        def write(self, data):
            raise OSError('boom')

        def tell(self):
            return 0

        def seek(self, *a):
            pass

        def flush(self):
            pass

        def close(self):
            self.closed = True
    w = Wave_write.__new__(Wave_write)
    w._i_opened_the_file = None
    with pytest.raises(OSError):
        w.initfp(BadFile())
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframesraw(b'\x00')

def test_write_nframes_auto_from_initlength_s0_70():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframes(b'\x00\x01\x02')
    w.close()
    buf.seek(0)
    r = Wave_read(buf)
    assert r.getnframes() == 3

def test_write_roundtrip_multichannel_multibyte_s0_71(tmp_path):
    p = str(tmp_path / 'mc.wav')
    nchannels, sampwidth = (3, 4)
    nframes = 5
    data = bytes(range(nframes * nchannels * sampwidth))
    with wave.open(p, 'wb') as w:
        w.setnchannels(nchannels)
        w.setsampwidth(sampwidth)
        w.setframerate(48000)
        w.writeframes(data)
    with wave.open(p, 'rb') as r:
        assert r.getnchannels() == nchannels
        assert r.getsampwidth() == sampwidth
        assert r.getnframes() == nframes
        assert r.readframes(nframes) == data

def test_write_odd_data_length_padding_s0_72(tmp_path):
    p = str(tmp_path / 'odd.wav')
    data = b'\x01\x02\x03'
    with wave.open(p, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(data)
    with wave.open(p, 'rb') as r:
        assert r.getnframes() == 3
        assert r.readframes(3) == data

def test_write_patchheader_noop_when_equal_s0_73():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.setnframes(2)
    w.writeframes(b'\x00\x01')
    w._patchheader()
    w.close()

def test_double_roundtrip_s0_74(tmp_path):
    p1 = str(tmp_path / 'a.wav')
    p2 = str(tmp_path / 'b.wav')
    data = bytes(range(40))
    with wave.open(p1, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(data)
    with wave.open(p1, 'rb') as r:
        params = r.getparams()
        read_data = r.readframes(r.getnframes())
    with wave.open(p2, 'wb') as w:
        w.setparams(params)
        w.writeframes(read_data)
    with wave.open(p2, 'rb') as r:
        assert r.getparams() == params
        assert r.readframes(r.getnframes()) == data

def test_readframes_partial_then_rest_s0_75():
    b = make_wav_bytes(nchannels=1, sampwidth=1, nframes=10, data=bytes(range(10)))
    r = Wave_read(io.BytesIO(b))
    first = r.readframes(4)
    second = r.readframes(6)
    assert first == bytes(range(4))
    assert second == bytes(range(4, 10))
    assert r.tell() == 10

def test_readframes_beyond_end_s0_76():
    b = make_wav_bytes(nframes=4, data=b'abcd')
    r = Wave_read(io.BytesIO(b))
    assert r.readframes(100) == b'abcd'
    assert r.tell() == 4
    assert r.readframes(1) == b''

def test_readframes_after_setpos_seek_s0_77():
    b = make_wav_bytes(nframes=8, data=bytes(range(8)))
    r = Wave_read(io.BytesIO(b))
    r.readframes(2)
    r.setpos(6)
    assert r.readframes(2) == bytes([6, 7])

def test_wave_params_namedtuple_fields_s0_78():
    p = _wave_params(1, 2, 3, 4, 'NONE', 'x')
    assert p.nchannels == 1
    assert p.sampwidth == 2
    assert p.framerate == 3
    assert p.nframes == 4
    assert p.comptype == 'NONE'
    assert p.compname == 'x'
    assert tuple(p) == (1, 2, 3, 4, 'NONE', 'x')

def test_byteswap_helper_s0_79():
    assert wave._byteswap(b'\x01\x02\x03\x04', 2) == b'\x02\x01\x04\x03'
    assert wave._byteswap(b'\x01\x02\x03\x04', 4) == b'\x04\x03\x02\x01'
    assert wave._byteswap(b'\x01\x02', 1) == b'\x01\x02'

def test_read_close_then_getfp_none_s0_80():
    b = make_wav_bytes()
    r = Wave_read(io.BytesIO(b))
    r.close()
    assert r._file is None

def test_read_del_does_not_raise_s0_81():
    b = make_wav_bytes()
    r = Wave_read(io.BytesIO(b))
    r.__del__()
    r.__del__()

def test_read_invalid_path_raises_s0_82():
    with pytest.raises(FileNotFoundError):
        Wave_read('/nonexistent/path/to/file.wav')

def test_write_to_path_creates_file_s0_83(tmp_path):
    p = str(tmp_path / 'new.wav')
    w = Wave_write(p)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframes(b'\x00\x01')
    w.close()
    assert os.path.exists(p)

def test_write_empty_data_s0_84():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(1)
    w.setframerate(8000)
    w.writeframes(b'')
    w.close()
    buf.seek(0)
    r = Wave_read(buf)
    assert r.getnframes() == 0
    assert r.readframes(0) == b''

def test_write_close_without_params_raises_s0_85():
    buf = io.BytesIO()
    w = Wave_write(buf)
    with pytest.raises(Error):
        w.close()

def test_read_extra_junk_chunk_alignment_s0_86():
    fmt = struct.pack('<HHLLHH', 1, 1, 8000, 8000, 1, 8)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    junk_chunk = b'junk' + struct.pack('<L', 3) + b'abc\x00'
    data_chunk = b'data' + struct.pack('<L', 4) + b'\x00\x01\x02\x03'
    body = b'WAVE' + fmt_chunk + junk_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<L', len(body)) + body
    r = Wave_read(io.BytesIO(riff))
    assert r.readframes(4) == b'\x00\x01\x02\x03'

# === Segment 1 ===
import io
import struct
import sys
import uuid
import builtins
import pytest
import wave
from wave import Error, Wave_read, Wave_write, _Chunk, _wave_params, WAVE_FORMAT_PCM, WAVE_FORMAT_EXTENSIBLE, KSDATAFORMAT_SUBTYPE_PCM, open as wave_open

def _make_pcm_wave(nchannels=1, sampwidth=2, framerate=8000, nframes=4, data=None, comptype=b'NONE', extra_fmt=b''):
    """Build a minimal valid PCM WAVE byte string."""
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    blockalign = nchannels * sampwidth
    byterate = framerate * blockalign
    fmt = struct.pack('<HHLLHH', WAVE_FORMAT_PCM, nchannels, framerate, byterate, blockalign, sampwidth * 8)
    fmt += extra_fmt
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    if len(fmt) & 1:
        chunks += b'\x00'
    chunks += b'data' + struct.pack('<L', len(data)) + data
    if len(data) & 1:
        chunks += b'\x00'
    body = b'WAVE' + chunks
    return b'RIFF' + struct.pack('<L', len(body)) + body

def _make_extensible_wave(subformat=KSDATAFORMAT_SUBTYPE_PCM, nchannels=1, sampwidth=2, framerate=8000, nframes=4, data=None, short_subformat=False):
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    blockalign = nchannels * sampwidth
    byterate = framerate * blockalign
    fmt = struct.pack('<HHLLHH', WAVE_FORMAT_EXTENSIBLE, nchannels, framerate, byterate, blockalign, sampwidth * 8)
    fmt += struct.pack('<HHL', 22, sampwidth * 8, 4)
    if short_subformat:
        fmt += subformat[:8]
    else:
        fmt += subformat
    chunks = b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    if len(fmt) & 1:
        chunks += b'\x00'
    chunks += b'data' + struct.pack('<L', len(data)) + data
    if len(data) & 1:
        chunks += b'\x00'
    body = b'WAVE' + chunks
    return b'RIFF' + struct.pack('<L', len(body)) + body

def _close_write(w):
    """Close a Wave_write, ignoring errors from unset params."""
    try:
        w.close()
    except Error:
        pass

def test_open_invalid_mode_raises_s1_1():
    with pytest.raises(Error):
        wave_open(io.BytesIO(b''), 'x')

def test_open_invalid_mode_raises_other_s1_2():
    with pytest.raises(Error):
        wave_open(io.BytesIO(b''), 'r+')

def test_open_default_mode_rb_s1_3():
    data = _make_pcm_wave()
    r = wave_open(io.BytesIO(data))
    assert isinstance(r, Wave_read)
    r.close()

def test_open_mode_r_s1_4():
    data = _make_pcm_wave()
    r = wave_open(io.BytesIO(data), 'r')
    assert isinstance(r, Wave_read)
    r.close()

def test_open_mode_wb_s1_5():
    w = wave_open(io.BytesIO(), 'wb')
    assert isinstance(w, Wave_write)
    _close_write(w)

def test_open_mode_w_s1_6():
    w = wave_open(io.BytesIO(), 'w')
    assert isinstance(w, Wave_write)
    _close_write(w)

def test_open_mode_inferred_from_file_mode_s1_7():
    data = _make_pcm_wave()
    f = io.BytesIO(data)
    f.mode = 'rb'
    r = wave_open(f)
    assert isinstance(r, Wave_read)
    r.close()

def test_open_mode_inferred_write_s1_8():
    f = io.BytesIO()
    f.mode = 'wb'
    w = wave_open(f)
    assert isinstance(w, Wave_write)
    _close_write(w)

def test_chunk_short_name_raises_eof_s1_9():
    with pytest.raises(EOFError):
        _Chunk(io.BytesIO(b'abc'))

def test_chunk_empty_name_raises_eof_s1_10():
    with pytest.raises(EOFError):
        _Chunk(io.BytesIO(b''))

def test_chunk_short_size_raises_eof_s1_11():
    with pytest.raises(EOFError):
        _Chunk(io.BytesIO(b'RIFF\x01\x02'))

def test_chunk_inclheader_subtracts_8_s1_12():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 20) + b'\x00' * 20)
    c = _Chunk(buf, inclheader=True)
    assert c.chunksize == 12

def test_chunk_not_seekable_when_tell_raises_s1_13():

    class NoTell(io.BytesIO):

        def tell(self):
            raise OSError('no tell')
    buf = NoTell(b'RIFF' + struct.pack('>L', 0))
    c = _Chunk(buf)
    assert c.seekable is False

def test_chunk_seekable_when_tell_works_s1_14():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 0))
    c = _Chunk(buf)
    assert c.seekable is True

def test_chunk_seek_closed_raises_value_error_s1_15():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 0))
    c = _Chunk(buf)
    c.close()
    with pytest.raises(ValueError):
        c.seek(0)

def test_chunk_seek_not_seekable_raises_oserror_s1_16():

    class NoTell(io.BytesIO):

        def tell(self):
            raise OSError('no tell')
    buf = NoTell(b'RIFF' + struct.pack('>L', 4) + b'\x00' * 4)
    c = _Chunk(buf)
    with pytest.raises(OSError):
        c.seek(0)

def test_chunk_seek_out_of_range_raises_runtime_error_s1_17():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 4) + b'\x00' * 4)
    c = _Chunk(buf)
    with pytest.raises(RuntimeError):
        c.seek(100)
    with pytest.raises(RuntimeError):
        c.seek(-1)

def test_chunk_seek_whence_1_s1_18():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 4) + b'abcd')
    c = _Chunk(buf)
    c.read(2)
    c.seek(1, 1)
    assert c.tell() == 3

def test_chunk_seek_whence_2_s1_19():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 4) + b'abcd')
    c = _Chunk(buf)
    c.seek(-1, 2)
    assert c.tell() == 3

def test_chunk_tell_closed_raises_value_error_s1_20():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 0))
    c = _Chunk(buf)
    c.close()
    with pytest.raises(ValueError):
        c.tell()

def test_chunk_read_closed_raises_value_error_s1_21():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 0))
    c = _Chunk(buf)
    c.close()
    with pytest.raises(ValueError):
        c.read(1)

def test_chunk_read_past_end_returns_empty_s1_22():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 2) + b'ab')
    c = _Chunk(buf)
    assert c.read(2) == b'ab'
    assert c.read(1) == b''

def test_chunk_read_negative_reads_rest_s1_23():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 4) + b'abcd')
    c = _Chunk(buf)
    assert c.read(-1) == b'abcd'

def test_chunk_read_clamps_to_remaining_s1_24():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 2) + b'abcd')
    c = _Chunk(buf)
    assert c.read(100) == b'ab'
    assert c.tell() == 2

def test_chunk_read_odd_size_consumes_pad_s1_25():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 3) + b'abc' + b'\x00' + b'Z')
    c = _Chunk(buf)
    assert c.read(3) == b'abc'
    assert buf.read(1) == b'Z'

def test_chunk_skip_closed_raises_value_error_s1_26():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 0))
    c = _Chunk(buf)
    c.close()
    with pytest.raises(ValueError):
        c.skip()

def test_chunk_skip_seekable_fast_path_s1_27():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 4) + b'abcd' + b'X')
    c = _Chunk(buf)
    c.skip()
    assert buf.read(1) == b'X'

def test_chunk_skip_not_seekable_reads_s1_28():

    class NoTell(io.BytesIO):

        def tell(self):
            raise OSError('no tell')
    buf = NoTell(b'RIFF' + struct.pack('>L', 4) + b'abcd' + b'X')
    c = _Chunk(buf)
    c.skip()
    assert buf.read(1) == b'X'

def test_chunk_getname_s1_29():
    buf = io.BytesIO(b'RIFF' + struct.pack('>L', 0))
    c = _Chunk(buf)
    assert c.getname() == b'RIFF'

def test_read_not_riff_s1_30():
    buf = io.BytesIO(b'XXXX' + struct.pack('<L', 0))
    with pytest.raises(Error, match='RIFF'):
        Wave_read(buf)

def test_read_not_wave_s1_31():
    body = b'XXXX' + struct.pack('<L', 0)
    buf = io.BytesIO(b'RIFF' + struct.pack('<L', len(body)) + body)
    with pytest.raises(Error, match='WAVE'):
        Wave_read(buf)

def test_read_data_before_fmt_s1_32():
    data = b'\x00\x00\x00\x00'
    body = b'WAVE' + b'data' + struct.pack('<L', len(data)) + data
    buf = io.BytesIO(b'RIFF' + struct.pack('<L', len(body)) + body)
    with pytest.raises(Error, match='data chunk before fmt'):
        Wave_read(buf)

def test_read_missing_fmt_and_data_s1_33():
    body = b'WAVE'
    buf = io.BytesIO(b'RIFF' + struct.pack('<L', len(body)) + body)
    with pytest.raises(Error, match='fmt chunk and/or data chunk missing'):
        Wave_read(buf)

def test_read_missing_data_s1_34():
    fmt = struct.pack('<HHLLHH', WAVE_FORMAT_PCM, 1, 8000, 16000, 2, 16)
    body = b'WAVE' + b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    buf = io.BytesIO(b'RIFF' + struct.pack('<L', len(body)) + body)
    with pytest.raises(Error, match='fmt chunk and/or data chunk missing'):
        Wave_read(buf)

def test_read_nframes_truncation_s1_35():
    data = _make_pcm_wave(nchannels=1, sampwidth=2, nframes=0, data=b'\x00' * 5)
    r = Wave_read(io.BytesIO(data))
    assert r.getnframes() == 2
    r.close()

def test_fmt_chunk_short_raises_eof_s1_36():
    fmt = b'\x01\x00\x01\x00'
    body = b'WAVE' + b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    body += b'data' + struct.pack('<L', 0)
    buf = io.BytesIO(b'RIFF' + struct.pack('<L', len(body)) + body)
    with pytest.raises(EOFError):
        Wave_read(buf)

def test_fmt_chunk_unknown_format_tag_s1_37():
    fmt = struct.pack('<HHLLHH', 4660, 1, 8000, 16000, 2, 16)
    body = b'WAVE' + b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    body += b'data' + struct.pack('<L', 0)
    buf = io.BytesIO(b'RIFF' + struct.pack('<L', len(body)) + body)
    with pytest.raises(Error, match='unknown format'):
        Wave_read(buf)

def test_fmt_chunk_short_sampwidth_raises_eof_s1_38():
    fmt = struct.pack('<HHLLH', WAVE_FORMAT_PCM, 1, 8000, 16000, 2)
    body = b'WAVE' + b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    body += b'data' + struct.pack('<L', 0)
    buf = io.BytesIO(b'RIFF' + struct.pack('<L', len(body)) + body)
    with pytest.raises(EOFError):
        Wave_read(buf)

def test_fmt_chunk_bad_sample_width_s1_39():
    fmt = struct.pack('<HHLLHH', WAVE_FORMAT_PCM, 1, 8000, 16000, 2, 0)
    body = b'WAVE' + b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    body += b'data' + struct.pack('<L', 0)
    buf = io.BytesIO(b'RIFF' + struct.pack('<L', len(body)) + body)
    with pytest.raises(Error, match='bad sample width'):
        Wave_read(buf)

def test_fmt_chunk_bad_num_channels_s1_40():
    fmt = struct.pack('<HHLLHH', WAVE_FORMAT_PCM, 0, 8000, 16000, 2, 16)
    body = b'WAVE' + b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    body += b'data' + struct.pack('<L', 0)
    buf = io.BytesIO(b'RIFF' + struct.pack('<L', len(body)) + body)
    with pytest.raises(Error, match='bad # of channels'):
        Wave_read(buf)

def test_fmt_chunk_extensible_short_subformat_raises_eof_s1_41():
    data = _make_extensible_wave(short_subformat=True)
    with pytest.raises(EOFError):
        Wave_read(io.BytesIO(data))

def test_fmt_chunk_extensible_non_pcm_guid_s1_42():
    bad = uuid.UUID('12345678-1234-5678-1234-567812345678').bytes_le
    data = _make_extensible_wave(subformat=bad)
    with pytest.raises(Error, match='unknown extended format'):
        Wave_read(io.BytesIO(data))

def test_fmt_chunk_extensible_pcm_ok_s1_43():
    data = _make_extensible_wave()
    r = Wave_read(io.BytesIO(data))
    assert r.getnchannels() == 1
    assert r.getsampwidth() == 2
    r.close()

def test_fmt_chunk_extensible_short_extra_raises_eof_s1_44():
    fmt = struct.pack('<HHLLHH', WAVE_FORMAT_EXTENSIBLE, 1, 8000, 16000, 2, 16)
    fmt += b'\x00\x00\x00\x00'
    body = b'WAVE' + b'fmt ' + struct.pack('<L', len(fmt)) + fmt
    body += b'data' + struct.pack('<L', 0)
    buf = io.BytesIO(b'RIFF' + struct.pack('<L', len(body)) + body)
    with pytest.raises(EOFError):
        Wave_read(buf)

def test_read_params_s1_45():
    data = _make_pcm_wave(nchannels=2, sampwidth=1, framerate=44100, nframes=3)
    r = Wave_read(io.BytesIO(data))
    assert r.getnchannels() == 2
    assert r.getsampwidth() == 1
    assert r.getframerate() == 44100
    assert r.getnframes() == 3
    assert r.getcomptype() == 'NONE'
    assert r.getcompname() == 'not compressed'
    p = r.getparams()
    assert isinstance(p, _wave_params)
    assert p == (2, 1, 44100, 3, 'NONE', 'not compressed')
    r.close()

def test_read_setpos_out_of_range_s1_46():
    data = _make_pcm_wave(nframes=4)
    r = Wave_read(io.BytesIO(data))
    with pytest.raises(Error, match='position not in range'):
        r.setpos(-1)
    with pytest.raises(Error, match='position not in range'):
        r.setpos(5)
    r.close()

def test_read_setpos_boundary_s1_47():
    data = _make_pcm_wave(nframes=4)
    r = Wave_read(io.BytesIO(data))
    r.setpos(0)
    assert r.tell() == 0
    r.setpos(4)
    assert r.tell() == 4
    r.close()

def test_read_readframes_zero_s1_48():
    data = _make_pcm_wave(nframes=4)
    r = Wave_read(io.BytesIO(data))
    assert r.readframes(0) == b''
    r.close()

def test_read_readframes_advances_soundpos_s1_49():
    data = _make_pcm_wave(nchannels=1, sampwidth=2, nframes=4)
    r = Wave_read(io.BytesIO(data))
    out = r.readframes(2)
    assert len(out) == 4
    assert r.tell() == 2
    r.close()

def test_read_readframes_rewind_s1_50():
    data = _make_pcm_wave(nchannels=1, sampwidth=2, nframes=4)
    r = Wave_read(io.BytesIO(data))
    r.readframes(4)
    assert r.tell() == 4
    r.rewind()
    assert r.tell() == 0
    r.close()

def test_read_context_manager_s1_51():
    data = _make_pcm_wave()
    with Wave_read(io.BytesIO(data)) as r:
        assert r.getnchannels() == 1

def test_read_getfp_s1_52():
    data = _make_pcm_wave()
    r = Wave_read(io.BytesIO(data))
    fp = r.getfp()
    assert fp is not None
    r.close()

def test_read_deprecated_getmarkers_s1_53():
    data = _make_pcm_wave()
    r = Wave_read(io.BytesIO(data))
    with pytest.warns(DeprecationWarning):
        assert r.getmarkers() is None
    r.close()

def test_read_deprecated_getmark_s1_54():
    data = _make_pcm_wave()
    r = Wave_read(io.BytesIO(data))
    with pytest.warns(DeprecationWarning):
        with pytest.raises(Error, match='no marks'):
            r.getmark(0)
    r.close()

def test_read_close_idempotent_s1_55():
    data = _make_pcm_wave()
    r = Wave_read(io.BytesIO(data))
    r.close()
    r.close()

def test_write_getnchannels_unset_s1_56():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error, match='number of channels not set'):
        w.getnchannels()
    _close_write(w)

def test_write_getsampwidth_unset_s1_57():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error, match='sample width not set'):
        w.getsampwidth()
    _close_write(w)

def test_write_getframerate_unset_s1_58():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error, match='frame rate not set'):
        w.getframerate()
    _close_write(w)

def test_write_getparams_unset_s1_59():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error, match='not all parameters set'):
        w.getparams()
    _close_write(w)

def test_write_setnchannels_bad_s1_60():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error, match='bad # of channels'):
        w.setnchannels(0)
    with pytest.raises(Error, match='bad # of channels'):
        w.setnchannels(-1)
    _close_write(w)

def test_write_setsampwidth_bad_s1_61():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error, match='bad sample width'):
        w.setsampwidth(0)
    with pytest.raises(Error, match='bad sample width'):
        w.setsampwidth(5)
    _close_write(w)

def test_write_setframerate_bad_s1_62():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error, match='bad frame rate'):
        w.setframerate(0)
    with pytest.raises(Error, match='bad frame rate'):
        w.setframerate(-1)
    _close_write(w)

def test_write_setframerate_rounds_s1_63():
    w = Wave_write(io.BytesIO())
    w.setframerate(8000.4)
    assert w.getframerate() == 8000
    _close_write(w)

def test_write_setcomptype_bad_s1_64():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error, match='unsupported compression type'):
        w.setcomptype('XYZ', 'xyz')
    _close_write(w)

def test_write_setters_after_data_s1_65():
    w = Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(b'\x00\x00')
    with pytest.raises(Error, match='cannot change parameters'):
        w.setnchannels(2)
    with pytest.raises(Error, match='cannot change parameters'):
        w.setsampwidth(1)
    with pytest.raises(Error, match='cannot change parameters'):
        w.setframerate(44100)
    with pytest.raises(Error, match='cannot change parameters'):
        w.setnframes(10)
    with pytest.raises(Error, match='cannot change parameters'):
        w.setcomptype('NONE', 'not compressed')
    with pytest.raises(Error, match='cannot change parameters'):
        w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.close()

def test_write_getparams_roundtrip_s1_66():
    w = Wave_write(io.BytesIO())
    w.setparams((2, 2, 44100, 0, 'NONE', 'not compressed'))
    p = w.getparams()
    assert p.nchannels == 2
    assert p.sampwidth == 2
    assert p.framerate == 44100
    assert p.comptype == 'NONE'
    _close_write(w)

def test_write_getnframes_returns_written_s1_67():
    w = Wave_write(io.BytesIO())
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(b'\x00\x00\x00\x00')
    assert w.getnframes() == 2
    w.close()

def test_write_tell_s1_68():
    w = Wave_write(io.BytesIO())
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    assert w.tell() == 0
    w.writeframes(b'\x00\x00\x00\x00')
    assert w.tell() == 2
    w.close()

def test_write_missing_channels_s1_69():
    w = Wave_write(io.BytesIO())
    w.setsampwidth(2)
    w.setframerate(8000)
    with pytest.raises(Error, match='# channels not specified'):
        w.writeframesraw(b'\x00\x00')
    _close_write(w)

def test_write_missing_sampwidth_s1_70():
    w = Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setframerate(8000)
    with pytest.raises(Error, match='sample width not specified'):
        w.writeframesraw(b'\x00\x00')
    _close_write(w)

def test_write_missing_framerate_s1_71():
    w = Wave_write(io.BytesIO())
    w.setnchannels(1)
    w.setsampwidth(2)
    with pytest.raises(Error, match='sampling rate not specified'):
        w.writeframesraw(b'\x00\x00')
    _close_write(w)

def test_write_close_without_params_raises_s1_72():
    w = Wave_write(io.BytesIO())
    with pytest.raises(Error):
        w.close()

def test_write_roundtrip_s1_73():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(b'\x01\x02\x03\x04')
    w.close()
    buf.seek(0)
    r = Wave_read(buf)
    assert r.getnchannels() == 1
    assert r.getsampwidth() == 2
    assert r.getframerate() == 8000
    assert r.getnframes() == 2
    assert r.readframes(2) == b'\x01\x02\x03\x04'
    r.close()

def test_write_writeframesraw_accepts_bytearray_s1_74():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.writeframesraw(bytearray(b'\x00\x00'))
    w.close()

def test_write_writeframesraw_accepts_memoryview_s1_75():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.writeframesraw(memoryview(b'\x00\x00'))
    w.close()

def test_write_context_manager_s1_76():
    buf = io.BytesIO()
    with Wave_write(buf) as w:
        w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
        w.writeframes(b'\x00\x00')

def test_write_deprecated_setmark_s1_77():
    w = Wave_write(io.BytesIO())
    with pytest.warns(DeprecationWarning):
        with pytest.raises(Error, match='setmark'):
            w.setmark(0, 0, 'x')
    _close_write(w)

def test_write_deprecated_getmark_s1_78():
    w = Wave_write(io.BytesIO())
    with pytest.warns(DeprecationWarning):
        with pytest.raises(Error, match='no marks'):
            w.getmark(0)
    _close_write(w)

def test_write_deprecated_getmarkers_s1_79():
    w = Wave_write(io.BytesIO())
    with pytest.warns(DeprecationWarning):
        assert w.getmarkers() is None
    _close_write(w)

def test_write_close_idempotent_s1_80():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(b'\x00\x00')
    w.close()
    w.close()

def test_open_path_read_s1_81(tmp_path):
    p = tmp_path / 'test.wav'
    p.write_bytes(_make_pcm_wave())
    r = wave_open(str(p))
    assert r.getnchannels() == 1
    r.close()

def test_open_path_write_s1_82(tmp_path):
    p = tmp_path / 'out.wav'
    w = wave_open(str(p), 'wb')
    w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
    w.writeframes(b'\x00\x00')
    w.close()
    r = wave_open(str(p))
    assert r.getnframes() == 1
    r.close()

def test_open_path_read_invalid_s1_83(tmp_path):
    p = tmp_path / 'bad.wav'
    p.write_bytes(b'not a wave file')
    with pytest.raises(Error):
        wave_open(str(p))

def test_byteswap_helper_s1_84():
    from wave import _byteswap
    assert _byteswap(b'\x01\x02\x03\x04', 2) == b'\x02\x01\x04\x03'
    assert _byteswap(b'\x01', 1) == b'\x01'

def test_readframes_bigendian_byteswap_s1_85(monkeypatch):
    data = _make_pcm_wave(nchannels=1, sampwidth=2, nframes=2, data=b'\x01\x02\x03\x04')
    monkeypatch.setattr(sys, 'byteorder', 'big')
    r = Wave_read(io.BytesIO(data))
    out = r.readframes(2)
    assert out == b'\x02\x01\x04\x03'
    r.close()

def test_readframes_bigendian_sampwidth1_no_byteswap_s1_86(monkeypatch):
    data = _make_pcm_wave(nchannels=1, sampwidth=1, nframes=2, data=b'\x01\x02')
    monkeypatch.setattr(sys, 'byteorder', 'big')
    r = Wave_read(io.BytesIO(data))
    out = r.readframes(2)
    assert out == b'\x01\x02'
    r.close()

# === Segment 2 ===
import io
import os
import struct
import sys
import tempfile
import uuid
import pytest
import wave
from wave import Error, Wave_read, Wave_write, _wave_params, _Chunk

def make_wav_bytes_s2(nchannels=1, sampwidth=2, framerate=8000, nframes=4, comptype=b'NONE', compname=b'not compressed', data=None, fmt_tag=1, extra_fmt=b''):
    """Build a minimal RIFF/WAVE byte string."""
    if data is None:
        data = b'\x00' * (nframes * nchannels * sampwidth)
    block_align = nchannels * sampwidth
    avg_bytes = framerate * block_align
    fmt_body = struct.pack('<HHLLH', fmt_tag, nchannels, framerate, avg_bytes, block_align)
    fmt_body += struct.pack('<H', sampwidth * 8)
    fmt_body += extra_fmt
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
    data_chunk = b'data' + struct.pack('<L', len(data)) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    riff = b'RIFF' + struct.pack('<L', len(body)) + body
    return riff

def make_extensible_wav(subformat=wave.KSDATAFORMAT_SUBTYPE_PCM, nchannels=1, sampwidth=2, framerate=8000, nframes=4):
    data = b'\x00' * (nframes * nchannels * sampwidth)
    block_align = nchannels * sampwidth
    avg_bytes = framerate * block_align
    fmt_body = struct.pack('<HHLLH', 65534, nchannels, framerate, avg_bytes, block_align)
    fmt_body += struct.pack('<H', sampwidth * 8)
    fmt_body += struct.pack('<HHL', 22, sampwidth * 8, 0)
    fmt_body += subformat
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
    data_chunk = b'data' + struct.pack('<L', len(data)) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    return b'RIFF' + struct.pack('<L', len(body)) + body

def make_write(buf=None):
    """Create a Wave_write with all required params set."""
    if buf is None:
        buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    return w

def make_chunk(data, **kwargs):
    """Create a _Chunk reading little-endian sizes."""
    kwargs.setdefault('bigendian', False)
    return _Chunk(io.BytesIO(data), **kwargs)

def test_open_read_mode_rb_s2_1():
    b = make_wav_bytes_s2()
    r = wave.open(io.BytesIO(b), 'rb')
    assert isinstance(r, Wave_read)
    r.close()

def test_open_read_mode_r_s2_2():
    b = make_wav_bytes_s2()
    r = wave.open(io.BytesIO(b), 'r')
    assert isinstance(r, Wave_read)
    r.close()

def test_open_write_mode_wb_s2_3():
    w = wave.open(io.BytesIO(), 'wb')
    assert isinstance(w, Wave_write)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.close()

def test_open_write_mode_w_s2_4():
    w = wave.open(io.BytesIO(), 'w')
    assert isinstance(w, Wave_write)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.close()

def test_open_invalid_mode_s2_5():
    with pytest.raises(Error):
        wave.open(io.BytesIO(), 'x')

def test_open_mode_none_defaults_rb_s2_6():
    b = make_wav_bytes_s2()
    r = wave.open(io.BytesIO(b))
    assert isinstance(r, Wave_read)
    r.close()

def test_open_mode_none_uses_file_mode_s2_7():
    b = make_wav_bytes_s2()
    f = io.BytesIO(b)
    f.mode = 'rb'
    r = wave.open(f)
    assert isinstance(r, Wave_read)
    r.close()

def test_open_path_string_read_s2_8(tmp_path):
    p = tmp_path / 'a.wav'
    p.write_bytes(make_wav_bytes_s2())
    r = wave.open(str(p), 'rb')
    assert isinstance(r, Wave_read)
    assert r.getnchannels() == 1
    r.close()

def test_open_path_string_write_s2_9(tmp_path):
    p = tmp_path / 'b.wav'
    w = wave.open(str(p), 'wb')
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x00' * 8)
    w.close()
    assert p.exists()

def test_wave_params_fields_s2_10():
    assert _wave_params._fields == ('nchannels', 'sampwidth', 'framerate', 'nframes', 'comptype', 'compname')

def test_wave_params_construction_s2_11():
    p = _wave_params(1, 2, 8000, 4, 'NONE', 'not compressed')
    assert p.nchannels == 1
    assert p.sampwidth == 2
    assert p.framerate == 8000
    assert p.nframes == 4
    assert p.comptype == 'NONE'
    assert p.compname == 'not compressed'

def test_chunk_short_name_raises_eof_s2_12():
    with pytest.raises(EOFError):
        make_chunk(b'abc')

def test_chunk_short_size_raises_eof_s2_13():
    with pytest.raises(EOFError):
        make_chunk(b'RIFF')

def test_chunk_inclheader_subtracts_8_s2_14():
    data = b'RIFF' + struct.pack('<L', 20) + b'\x00' * 12
    c = make_chunk(data, inclheader=True)
    assert c.chunksize == 12

def test_chunk_getname_s2_15():
    data = b'RIFF' + struct.pack('<L', 0)
    c = make_chunk(data)
    assert c.getname() == b'RIFF'

def test_chunk_tell_initial_zero_s2_16():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = make_chunk(data)
    assert c.tell() == 0

def test_chunk_read_all_s2_17():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = make_chunk(data)
    assert c.read() == b'abcd'
    assert c.read() == b''

def test_chunk_read_clamped_s2_18():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = make_chunk(data)
    assert c.read(100) == b'abcd'

def test_chunk_read_size_negative_reads_rest_s2_19():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = make_chunk(data)
    assert c.read(-1) == b'abcd'

def test_chunk_read_after_closed_raises_s2_20():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = make_chunk(data)
    c.close()
    with pytest.raises(ValueError):
        c.read(1)

def test_chunk_tell_after_closed_raises_s2_21():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = make_chunk(data)
    c.close()
    with pytest.raises(ValueError):
        c.tell()

def test_chunk_seek_after_closed_raises_s2_22():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = make_chunk(data)
    c.close()
    with pytest.raises(ValueError):
        c.seek(0)

def test_chunk_seek_out_of_range_raises_runtime_s2_23():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = make_chunk(data)
    with pytest.raises(RuntimeError):
        c.seek(100)
    with pytest.raises(RuntimeError):
        c.seek(-1)

def test_chunk_seek_whence_1_s2_24():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = make_chunk(data)
    c.read(2)
    c.seek(1, 1)
    assert c.tell() == 3
    assert c.read() == b'd'

def test_chunk_seek_whence_2_s2_25():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = make_chunk(data)
    c.seek(-1, 2)
    assert c.tell() == 3
    assert c.read() == b'd'

def test_chunk_odd_size_alignment_consumes_pad_s2_26():
    data = b'RIFF' + struct.pack('<L', 3) + b'abc' + b'P' + b'ZZ'
    c = make_chunk(data)
    assert c.read() == b'abc'
    assert c.tell() == 4
    assert c.file.read() == b'ZZ'

def test_chunk_skip_seekable_s2_27():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd' + b'ZZ'
    c = make_chunk(data)
    c.skip()
    assert c.file.read() == b'ZZ'

def test_chunk_skip_odd_alignment_s2_28():
    data = b'RIFF' + struct.pack('<L', 3) + b'abc' + b'P' + b'ZZ'
    c = make_chunk(data)
    c.skip()
    assert c.file.read() == b'ZZ'

def test_chunk_skip_after_closed_raises_s2_29():
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = make_chunk(data)
    c.close()
    with pytest.raises(ValueError):
        c.skip()

def test_chunk_not_seekable_s2_30():

    class NoTell:

        def __init__(self, data):
            self._buf = io.BytesIO(data)

        def read(self, n=-1):
            return self._buf.read(n)

        def seek(self, *a):
            raise OSError('no seek')
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd'
    c = _Chunk(NoTell(data), bigendian=False)
    assert c.seekable is False
    with pytest.raises(OSError):
        c.seek(0)

def test_chunk_skip_non_seekable_read_loop_s2_31():

    class NoTell:

        def __init__(self, data):
            self._buf = io.BytesIO(data)

        def read(self, n=-1):
            return self._buf.read(n)

        def seek(self, *a):
            raise OSError('no seek')
    data = b'RIFF' + struct.pack('<L', 4) + b'abcd' + b'ZZ'
    c = _Chunk(NoTell(data), bigendian=False)
    c.skip()
    assert c.file.read() == b'ZZ'

def test_chunk_skip_non_seekable_empty_read_raises_eof_s2_32():

    class NoTell:

        def __init__(self, data):
            self._buf = io.BytesIO(data)

        def read(self, n=-1):
            return self._buf.read(n)

        def seek(self, *a):
            raise OSError('no seek')
    data = b'RIFF' + struct.pack('<L', 4)
    c = _Chunk(NoTell(data), bigendian=False)
    with pytest.raises(EOFError):
        c.skip()

def test_read_not_riff_s2_33():
    b = b'XXXX' + struct.pack('<L', 0)
    with pytest.raises(Error, match='RIFF'):
        Wave_read(io.BytesIO(b))

def test_read_not_wave_s2_34():
    body = b'XXXX'
    b = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(Error, match='WAVE'):
        Wave_read(io.BytesIO(b))

def test_read_data_before_fmt_s2_35():
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + data_chunk
    b = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(Error, match='data chunk before fmt chunk'):
        Wave_read(io.BytesIO(b))

def test_read_missing_fmt_and_data_s2_36():
    body = b'WAVE'
    b = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(Error, match='fmt chunk and/or data chunk missing'):
        Wave_read(io.BytesIO(b))

def test_read_missing_data_s2_37():
    fmt_body = struct.pack('<HHLLH', 1, 1, 8000, 16000, 2) + struct.pack('<H', 16)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
    body = b'WAVE' + fmt_chunk
    b = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(Error, match='fmt chunk and/or data chunk missing'):
        Wave_read(io.BytesIO(b))

def test_read_nframes_truncation_s2_38():
    b = make_wav_bytes_s2(nchannels=1, sampwidth=2, framerate=8000, data=b'\x00' * 5)
    r = Wave_read(io.BytesIO(b))
    assert r.getnframes() == 2
    r.close()

def test_read_params_s2_39():
    b = make_wav_bytes_s2(nchannels=2, sampwidth=2, framerate=44100, nframes=10)
    r = Wave_read(io.BytesIO(b))
    assert r.getnchannels() == 2
    assert r.getsampwidth() == 2
    assert r.getframerate() == 44100
    assert r.getnframes() == 10
    assert r.getcomptype() == 'NONE'
    assert r.getcompname() == 'not compressed'
    p = r.getparams()
    assert p == _wave_params(2, 2, 44100, 10, 'NONE', 'not compressed')
    r.close()

def test_read_getfp_returns_chunk_s2_40():
    b = make_wav_bytes_s2()
    r = Wave_read(io.BytesIO(b))
    assert isinstance(r.getfp(), _Chunk)
    r.close()

def test_read_context_manager_s2_41():
    b = make_wav_bytes_s2()
    with Wave_read(io.BytesIO(b)) as r:
        assert r.getnchannels() == 1
    assert r._file is None

def test_read_fmt_short_raises_eof_s2_42():
    fmt_body = b'\x01\x00'
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    b = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(EOFError):
        Wave_read(io.BytesIO(b))

def test_read_fmt_unknown_format_tag_s2_43():
    b = make_wav_bytes_s2(fmt_tag=4660)
    with pytest.raises(Error, match='unknown format'):
        Wave_read(io.BytesIO(b))

def test_read_fmt_short_sampwidth_raises_eof_s2_44():
    fmt_body = struct.pack('<HHLLH', 1, 1, 8000, 16000, 2)
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
    data_chunk = b'data' + struct.pack('<L', 0)
    body = b'WAVE' + fmt_chunk + data_chunk
    b = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(EOFError):
        Wave_read(io.BytesIO(b))

def test_read_fmt_zero_sampwidth_s2_45():
    b = make_wav_bytes_s2(sampwidth=0)
    with pytest.raises(Error, match='bad sample width'):
        Wave_read(io.BytesIO(b))

def test_read_fmt_zero_channels_s2_46():
    b = make_wav_bytes_s2(nchannels=0)
    with pytest.raises(Error, match='bad # of channels'):
        Wave_read(io.BytesIO(b))

def test_read_extensible_pcm_ok_s2_47():
    b = make_extensible_wav()
    r = Wave_read(io.BytesIO(b))
    assert r.getnchannels() == 1
    assert r.getsampwidth() == 2
    r.close()

def test_read_extensible_short_subformat_raises_eof_s2_48():
    data = b'\x00' * 4
    block_align = 2
    avg_bytes = 8000 * block_align
    fmt_body = struct.pack('<HHLLH', 65534, 1, 8000, avg_bytes, block_align)
    fmt_body += struct.pack('<H', 16)
    fmt_body += struct.pack('<HHL', 22, 16, 0)
    fmt_body += b'\x01\x00\x00\x00'
    fmt_chunk = b'fmt ' + struct.pack('<L', len(fmt_body)) + fmt_body
    data_chunk = b'data' + struct.pack('<L', len(data)) + data
    body = b'WAVE' + fmt_chunk + data_chunk
    b = b'RIFF' + struct.pack('<L', len(body)) + body
    with pytest.raises(EOFError):
        Wave_read(io.BytesIO(b))

def test_read_extensible_non_pcm_raises_error_s2_49():
    bad_guid = b'\x00' * 16
    b = make_extensible_wav(subformat=bad_guid)
    with pytest.raises(Error, match='unknown extended format'):
        Wave_read(io.BytesIO(b))

def test_setpos_negative_raises_s2_50():
    b = make_wav_bytes_s2(nframes=4)
    r = Wave_read(io.BytesIO(b))
    with pytest.raises(Error, match='position not in range'):
        r.setpos(-1)
    r.close()

def test_setpos_too_large_raises_s2_51():
    b = make_wav_bytes_s2(nframes=4)
    r = Wave_read(io.BytesIO(b))
    with pytest.raises(Error, match='position not in range'):
        r.setpos(5)
    r.close()

def test_setpos_valid_and_tell_s2_52():
    b = make_wav_bytes_s2(nframes=4)
    r = Wave_read(io.BytesIO(b))
    r.setpos(2)
    assert r.tell() == 2
    r.close()

def test_readframes_zero_returns_empty_s2_53():
    b = make_wav_bytes_s2(nframes=4)
    r = Wave_read(io.BytesIO(b))
    assert r.readframes(0) == b''
    r.close()

def test_readframes_advances_soundpos_s2_54():
    b = make_wav_bytes_s2(nchannels=1, sampwidth=2, nframes=4)
    r = Wave_read(io.BytesIO(b))
    data = r.readframes(2)
    assert len(data) == 4
    assert r.tell() == 2
    r.close()

def test_readframes_rewind_s2_55():
    b = make_wav_bytes_s2(nchannels=1, sampwidth=2, nframes=4)
    r = Wave_read(io.BytesIO(b))
    r.readframes(2)
    r.rewind()
    assert r.tell() == 0
    data = r.readframes(2)
    assert len(data) == 4
    r.close()

def test_readframes_setpos_then_read_s2_56():
    data = bytes(range(8))
    b = make_wav_bytes_s2(nchannels=1, sampwidth=1, nframes=8, data=data)
    r = Wave_read(io.BytesIO(b))
    r.setpos(4)
    assert r.readframes(2) == data[4:6]
    r.close()

def test_readframes_beyond_end_returns_available_s2_57():
    data = b'\x01\x02\x03\x04'
    b = make_wav_bytes_s2(nchannels=1, sampwidth=1, nframes=4, data=data)
    r = Wave_read(io.BytesIO(b))
    out = r.readframes(100)
    assert out == data
    r.close()

def test_read_getmarkers_returns_none_s2_58():
    b = make_wav_bytes_s2()
    r = Wave_read(io.BytesIO(b))
    with pytest.warns(DeprecationWarning):
        assert r.getmarkers() is None
    r.close()

def test_read_getmark_raises_error_s2_59():
    b = make_wav_bytes_s2()
    r = Wave_read(io.BytesIO(b))
    with pytest.warns(DeprecationWarning):
        with pytest.raises(Error, match='no marks'):
            r.getmark(0)
    r.close()

def test_write_getparams_after_set_s2_60():
    w = Wave_write(io.BytesIO())
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(44100)
    w.setnframes(100)
    w.setcomptype('NONE', 'not compressed')
    p = w.getparams()
    assert p == _wave_params(2, 2, 44100, 100, 'NONE', 'not compressed')
    w.close()

def test_write_setparams_s2_61():
    w = Wave_write(io.BytesIO())
    w.setparams((1, 2, 8000, 4, 'NONE', 'not compressed'))
    assert w.getnchannels() == 1
    assert w.getsampwidth() == 2
    assert w.getframerate() == 8000
    assert w.getcomptype() == 'NONE'
    w.close()

def test_write_setter_after_data_raises_s2_62():
    w = make_write()
    w.writeframesraw(b'\x00\x00')
    with pytest.raises(Error, match='cannot change parameters'):
        w.setnchannels(2)
    with pytest.raises(Error, match='cannot change parameters'):
        w.setsampwidth(1)
    with pytest.raises(Error, match='cannot change parameters'):
        w.setframerate(16000)
    with pytest.raises(Error, match='cannot change parameters'):
        w.setnframes(10)
    with pytest.raises(Error, match='cannot change parameters'):
        w.setcomptype('NONE', 'x')
    with pytest.raises(Error, match='cannot change parameters'):
        w.setparams((1, 2, 8000, 4, 'NONE', 'x'))
    w.close()

def test_write_getnframes_returns_written_s2_63():
    w = make_write()
    w.setnframes(100)
    assert w.getnframes() == 0
    w.writeframesraw(b'\x00' * 4)
    assert w.getnframes() == 2
    w.close()

def test_write_tell_returns_frames_written_s2_64():
    w = make_write()
    assert w.tell() == 0
    w.writeframesraw(b'\x00' * 4)
    assert w.tell() == 2
    w.close()

def test_write_roundtrip_s2_65():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    data = struct.pack('<4h', 1, 2, 3, 4)
    w.writeframes(data)
    w.close()
    buf.seek(0)
    r = Wave_read(buf)
    assert r.getnchannels() == 1
    assert r.getsampwidth() == 2
    assert r.getframerate() == 8000
    assert r.getnframes() == 4
    assert r.readframes(4) == data
    r.close()

def test_write_roundtrip_multichannel_s2_66():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(44100)
    data = struct.pack('<8h', *range(8))
    w.writeframes(data)
    w.close()
    buf.seek(0)
    r = Wave_read(buf)
    assert r.getnchannels() == 2
    assert r.getnframes() == 4
    assert r.readframes(4) == data
    r.close()

def test_write_writeframes_patches_header_s2_67():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframes(b'\x00' * 4)
    assert w._datalength == 4
    w.close()

def test_write_setnframes_used_in_header_s2_68():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.setnframes(10)
    w.writeframesraw(b'\x00' * 4)
    assert w._datalength == 20
    w.close()

def test_write_memoryview_input_s2_69():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(memoryview(b'\x00' * 4))
    assert w._datawritten == 4
    w.close()

def test_write_bytearray_input_s2_70():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.writeframesraw(bytearray(b'\x00' * 4))
    assert w._datawritten == 4
    w.close()

def test_write_context_manager_s2_71():
    buf = io.BytesIO()
    with Wave_write(buf) as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b'\x00' * 4)
    assert w._file is None

def test_write_close_idempotent_s2_72():
    buf = io.BytesIO()
    w = Wave_write(buf)
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    w.close()
    w.close()

def test_path_roundtrip_s2_73(tmp_path):
    p = tmp_path / 'test.wav'
    w = wave.open(str(p), 'wb')
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(8000)
    data = struct.pack('<4h', 10, 20, 30, 40)
    w.writeframes(data)
    w.close()
    r = wave.open(str(p), 'rb')
    assert r.getnframes() == 4
    assert r.readframes(4) == data
    r.close()

def test_path_read_nonexistent_raises_s2_74():
    with pytest.raises(FileNotFoundError):
        wave.open('/nonexistent/path/xyz.wav', 'rb')

def test_byteswap_2byte_s2_75():
    data = b'\x01\x02\x03\x04'
    assert wave._byteswap(data, 2) == b'\x02\x01\x04\x03'

def test_byteswap_4byte_s2_76():
    data = b'\x01\x02\x03\x04'
    assert wave._byteswap(data, 4) == b'\x04\x03\x02\x01'

def test_byteswap_1byte_s2_77():
    data = b'\x01\x02\x03\x04'
    assert wave._byteswap(data, 1) == data

def test_error_is_exception_s2_78():
    assert issubclass(Error, Exception)

def test_error_instantiation_s2_79():
    e = Error('msg')
    assert str(e) == 'msg'

def test_all_exports_s2_80():
    assert set(wave.__all__) == {'open', 'Error', 'Wave_read', 'Wave_write'}
